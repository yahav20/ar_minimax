"""Lower-bound minimax tree for two-machine scheduling under budgeted uncertainty
(v1: alpha-beta pruning, U_i computed once; v2: Leaf with one loop over D_a, d_last from the remaining budget;
v3: filtering of the remaining durations D_i^rem).

Notation follows the paper (Cohen, Postek, Shtern), Sec. 6.1.

Indexing conventions (as in src/ub_minimax.py):
  - Tasks are numbered 1..n, as in the paper.
  - Positions in the lists S, F are 0-based (Python): the paper's S[k] is S[k-1] here.

Floating point: every feasibility comparison uses the tolerance EPS: the duration sets D_i and the two conditions
of FilterDurations (order and budget).
The alpha-beta comparisons (alpha >= beta) are exact: they compare values of the tree, not feasibility.

Alpha-beta (v1): every node receives the window (alpha, beta) from its parent. A min node (Scheduler) lowers beta,
a max node (Adversary, Duration, Leaf) raises alpha, after each child; when alpha >= beta the node returns its
current value (cutoff) and its remaining children are not visited. A PRUNED child changes neither alpha nor beta.
The root is called with (-inf, +inf). t_0 is the same as without alpha-beta (v0); after a cutoff, the value of a
node is only a bound, and only the visited children are passed to the log.

Leaf (v2): the adversary chooses delta_a for the task a that was already running; the last started task `last`
receives the remaining budget, u_last = min(1, Gamma^rem - u_a), so delta_last = d0_last + d_bar_last * u_last need
not be in D_last.

Filtering (v3): every running task i except `last` carries the list D_rem_i of its remaining durations, the values
of D_i that are still possible. The list is filtered by the budget when the task starts (Scheduler), and by the order
and the budget when the other running task completes (Duration). A branch whose list becomes empty is pruned before
it is opened. Duration and Leaf loop over the lists without further checks. The running tasks and their lists are
passed as separate arguments. s and d are written in place (each value is written before it is read); the lists
are new for every branch.
"""

import time

from ub_minimax import solve_ub

# Version of this implementation (recorded in every benchmark run).
CODE_VERSION = "lb_minimax v3 (alpha-beta, U once, leaf: one loop over D_rem_a, d_last from the remaining budget, filtering of D_rem)"

# Numerical tolerance, equal to Gurobi's default FeasibilityTol.
EPS = 1e-6

INF = float("inf")


# ---------------------------------------------------------------------------
# Algorithm 1: CollectValues -- the finite duration sets D_i from UB.
# ---------------------------------------------------------------------------

class _CollectLog:
    """Log object given to solve_ub: keeps the LP solution d^sigma of every optimal leaf (sigma in L*)."""

    def __init__(self):
        self.d_vectors = []  # one dict {task: d_i} per optimal leaf

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        pass  # internal nodes of UB are not needed here

    def leaf(self, leaf_id, parent_id, S, F, status, t, d_values, u_values):
        if d_values is not None:  # None = infeasible leaf (pruned): it gives no vector
            self.d_vectors.append(d_values)


def values_from_vectors(tasks, d_vectors):
    """D_i = {d^sigma_i : sigma in L*} for every task i, from the LP solutions d^sigma of the optimal UB leaves.

    Ascending order, without duplicates (EPS): the values are sorted, and a value is kept only if it is larger
    than the last kept value by more than EPS; so of a group of values within EPS, the smallest is kept.
    Returns D as a dict {task: list of values}.
    """
    D = {}
    for i in tasks:
        X = sorted(d_sigma[i] for d_sigma in d_vectors)
        D[i] = [X[0]]
        for x in X[1:]:
            if x > D[i][-1] + EPS:
                D[i].append(x)
    return D


def collect_values(env, d0, d_bar, Gamma):
    """Algorithm 1: run UB and return the sets D_i (values_from_vectors)."""
    log = _CollectLog()
    solve_ub(env, d0, d_bar, Gamma, log)  # Algorithm 1, line 2: run UB
    return values_from_vectors(d0, log.d_vectors)


# ---------------------------------------------------------------------------
# The tree (Algorithms 2-5).
#   sigma = (S, F): S, F are tuples of tasks (0-based positions).
#   s: dict {task: start time}; d: dict {task: duration of a completed task}. Both are written in place.
#   G_rem: the remaining budget Gamma^rem.
#   D_rem_i: list of the remaining durations of a running task i (ascending), passed together with i.
#   A value is a float t_sigma, or PRUNED.
#   alpha, beta: the alpha-beta window of the node.
# ---------------------------------------------------------------------------

PRUNED = "PRUNED"


class LowerBoundTree:
    """Holds the instance, the sets D_i, the counters and the log of one run; one method per function."""

    def __init__(self, d0, d_bar, D, log):
        self.n = len(d0)
        self.d0 = d0
        self.d_bar = d_bar
        self.D = D
        # U_i(delta) = (delta - d0_i) / d_bar_i for every delta in D_i (Algorithm 2: once per run).
        self.U = {i: {delta: (delta - d0[i]) / d_bar[i] for delta in D[i]} for i in D}
        self.log = log
        self.next_id = 0  # one id sequence for nodes and leaves (node_id / leaf_id / parent_id in the logs)
        self.stats = {
            "scheduler_nodes": 0,
            "adversary_nodes": 0,
            "duration_nodes": 0,
            "leaves": 0,
            "scheduler_nodes_pruned": 0,
            "adversary_nodes_pruned": 0,
            "duration_nodes_pruned": 0,
            "start_pruned_filter": 0,  # Scheduler: a child pruned because a started task has an empty list
            "duration_pruned_filter": 0,  # Duration: a value delta pruned because the list of g became empty
            "leaf_values": 0,  # values delta_a evaluated in the leaves
            # alpha-beta, counted apart from the pruning above. A cutoff is counted only when at least one child
            # is skipped; *_skipped = the children not visited (for a leaf: the values delta_a).
            "scheduler_cutoffs": 0,
            "scheduler_skipped": 0,
            "adversary_cutoffs": 0,
            "adversary_skipped": 0,
            "duration_cutoffs": 0,
            "duration_skipped": 0,
            "leaf_cutoffs": 0,
            "leaf_skipped_values": 0,
            "wall_time": 0.0,
            "collect_time": 0.0,
        }

    def new_id(self):
        node_id = self.next_id
        self.next_id += 1
        return node_id

    # ----- FilterDurations (Algorithm 5): the durations of task i that are still possible -----
    def filter_durations(self, i, D_in, s_i, tau_new, B):
        """The values delta of D_in (ascending) with which task i completes at or after tau_new (order) and uses
        at most the budget B; both comparisons with tolerance EPS."""
        D_out = []
        for delta in D_in:  # ascending order
            if s_i + delta >= tau_new - EPS and self.U[i][delta] <= B + EPS:  # order and budget
                D_out.append(delta)
        return D_out

    # ----- Scheduler (Algorithm 2): min node, sigma in D -----
    # g, D_rem_g: the task still running and its list (None at the root).
    def scheduler(self, S, F, s, d, G_rem, g, D_rem_g, alpha, beta, parent_id, decision):
        node_id = self.new_id()
        self.stats["scheduler_nodes"] += 1
        if len(S) == 0:
            # Root: both machines idle, start a pair [i, j], i < j (lexicographic order).
            C = [(i, j) for i in range(1, self.n + 1) for j in range(i + 1, self.n + 1)]
            tau = 0.0
        else:
            # One machine idle (freed by F[|F|]): start one task k (ascending order).
            C = [(k,) for k in range(1, self.n + 1) if k not in S]
            tau = s[F[-1]] + d[F[-1]]
        if len(S) == self.n - 1:
            # One task left: it is the last task; it gets no list, and the child is a leaf (Algorithm 4).
            (last,) = C[0]
            s[last] = tau
            t = self.leaf(S + (last,), F, s, d, G_rem, g, D_rem_g, alpha, beta, node_id)  # g is task a of the leaf
            self.log.node(node_id, parent_id, "D", S, F, decision, t, [((last,), t)])
            return t
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (decision, value) of every child that was visited, for the log
        for index, c in enumerate(C):
            D_rem_new = {}  # the lists of the tasks of c
            for k in c:
                s[k] = tau  # the new tasks start now, at time tau
                D_rem_new[k] = self.filter_durations(k, self.D[k], tau, tau, G_rem)  # Algorithm 5
            empty = [k for k in c if len(D_rem_new[k]) == 0]
            if empty:  # pruned: a started task has no possible duration
                self.stats["start_pruned_filter"] += 1
                for k in empty:
                    self.log.pruned(node_id, k, None, "start")
                continue
            if len(S) == 0:  # root: c = [i, j], both tasks are new
                (i, j) = c
                v = self.adversary(S + c, F, s, d, G_rem, i, D_rem_new[i], j, D_rem_new[j], alpha, beta, node_id, c)
            else:  # c = [k]: g is still running, k is new
                (k,) = c
                v = self.adversary(S + c, F, s, d, G_rem, g, D_rem_g, k, D_rem_new[k], alpha, beta, node_id, c)
            children.append((c, v))
            if v != PRUNED and (t == PRUNED or v < t):
                t = v
            if t != PRUNED:  # alpha-beta; a pruned child changes nothing
                beta = min(beta, t)
                if alpha >= beta:  # cutoff
                    skipped = len(C) - index - 1
                    if skipped > 0:
                        self.stats["scheduler_cutoffs"] += 1
                        self.stats["scheduler_skipped"] += skipped
                    break
        if t == PRUNED:
            self.stats["scheduler_nodes_pruned"] += 1
        self.log.node(node_id, parent_id, "D", S, F, decision, t, children)
        return t

    # ----- Adversary (Algorithm 2): max node, sigma in N; which running task completes next -----
    # x, D_rem_x, y, D_rem_y: the two running tasks and their lists.
    def adversary(self, S, F, s, d, G_rem, x, D_rem_x, y, D_rem_y, alpha, beta, parent_id, decision):
        node_id = self.new_id()
        self.stats["adversary_nodes"] += 1
        lists = {x: D_rem_x, y: D_rem_y}
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (decision = the task that completes next, value), for the log
        running = sorted((x, y))
        for index, f in enumerate(running):  # f completes next (ascending order)
            g = y if f == x else x  # g keeps running
            v = self.duration(S, F, f, g, s, d, G_rem, lists[f], lists[g], alpha, beta, node_id)
            children.append((f, v))
            if v != PRUNED and (t == PRUNED or v > t):
                t = v
            if t != PRUNED:  # alpha-beta; a pruned child changes nothing
                alpha = max(alpha, t)
                if alpha >= beta:  # cutoff
                    skipped = len(running) - index - 1
                    if skipped > 0:
                        self.stats["adversary_cutoffs"] += 1
                        self.stats["adversary_skipped"] += skipped
                    break
        if t == PRUNED:
            self.stats["adversary_nodes_pruned"] += 1
        self.log.node(node_id, parent_id, "N", S, F, decision, t, children)
        return t

    # ----- Duration (Algorithm 3): max node, N^d; the adversary chooses the duration of task f -----
    # f completes, g keeps running; D_rem_f, D_rem_g: their lists.
    def duration(self, S, F, f, g, s, d, G_rem, D_rem_f, D_rem_g, alpha, beta, parent_id):
        node_id = self.new_id()
        self.stats["duration_nodes"] += 1
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (delta, value) of every child that was visited, for the log
        for k, delta in enumerate(D_rem_f):  # ascending order; already filtered
            u_f = self.U[f][delta]
            D_rem_g_new = self.filter_durations(g, D_rem_g, s[g], s[f] + delta, G_rem - u_f)  # Algorithm 5
            if len(D_rem_g_new) == 0:  # pruned: g has no possible duration
                self.stats["duration_pruned_filter"] += 1
                self.log.pruned(node_id, f, delta, "filter")
                continue
            d[f] = delta
            v = self.scheduler(S, F + (f,), s, d, G_rem - u_f, g, D_rem_g_new, alpha, beta, node_id, delta)
            children.append((delta, v))
            if v != PRUNED and (t == PRUNED or v > t):
                t = v
            if t != PRUNED:  # alpha-beta; a pruned child changes nothing
                alpha = max(alpha, t)
                if alpha >= beta:  # cutoff
                    skipped = len(D_rem_f) - k - 1
                    if skipped > 0:
                        self.stats["duration_cutoffs"] += 1
                        self.stats["duration_skipped"] += skipped
                    break
        if t == PRUNED:
            self.stats["duration_nodes_pruned"] += 1
        self.log.node(node_id, parent_id, "Nd", S, F, f, t, children)
        return t

    # ----- Leaf (Algorithm 4): sigma in L, all tasks started, two tasks running -----
    # a, D_rem_a: the task already running and its list (never empty); the last task is S[n].
    def leaf(self, S, F, s, d, G_rem, a, D_rem_a, alpha, beta, parent_id):
        leaf_id = self.new_id()
        self.stats["leaves"] += 1
        last = S[-1]  # the last started task, S[n]; it started at tau (s_last = tau)
        t = -INF  # best value so far
        best_pair = None  # (delta_a, delta_last) of the best value, for the log
        values = 0
        for k_a, delta_a in enumerate(D_rem_a):  # ascending order; already filtered
            values += 1
            r = G_rem - self.U[a][delta_a]  # budget left for last
            u_last = min(1.0, r)  # last receives the remaining budget
            delta_last = self.d0[last] + self.d_bar[last] * u_last  # need not be in D_last
            v = max(s[a] + delta_a, s[last] + delta_last)  # makespan
            if v > t:
                t = v
                best_pair = (delta_a, delta_last)
            alpha = max(alpha, t)  # alpha-beta: the leaf is a max node
            if alpha >= beta:  # cutoff
                skipped = len(D_rem_a) - k_a - 1
                if skipped > 0:
                    self.stats["leaf_cutoffs"] += 1
                    self.stats["leaf_skipped_values"] += skipped
                break
        self.stats["leaf_values"] += values
        self.log.leaf(leaf_id, parent_id, S, F, a, last, t, best_pair, values)
        return t


def solve_lb_tree(d0, d_bar, Gamma, D, log):
    """t_0 of the tree (Algorithms 2-5) for given sets D_i, without Algorithm 1. Returns t_0 and the counters
    (wall_time = the tree only; collect_time = 0.0)."""
    tree = LowerBoundTree(d0, d_bar, D, log)
    start = time.perf_counter()
    t0 = tree.scheduler((), (), {}, {}, Gamma, None, None, -INF, INF, None, None)  # root: g = none; window (-inf, +inf)
    tree.stats["wall_time"] = time.perf_counter() - start
    return t0, tree.stats


def solve_lb(env, d0, d_bar, Gamma, log):
    """t_0: the lower bound (Algorithm 2, last two lines). Returns t_0, the counters and the sets D_i."""
    start = time.perf_counter()
    D = collect_values(env, d0, d_bar, Gamma)  # Algorithm 1
    collect_time = time.perf_counter() - start
    tree = LowerBoundTree(d0, d_bar, D, log)
    start = time.perf_counter()
    t0 = tree.scheduler((), (), {}, {}, Gamma, None, None, -INF, INF, None, None)  # root: g = none; window (-inf, +inf)
    tree.stats["wall_time"] = time.perf_counter() - start
    tree.stats["collect_time"] = collect_time
    return t0, tree.stats, D
