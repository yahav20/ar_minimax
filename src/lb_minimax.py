"""Lower-bound minimax tree for two-machine scheduling under budgeted uncertainty
(v1: alpha-beta pruning, U_i computed once; v2: Leaf with two pointers, chosen by leaf_mode).

Notation follows the paper (Cohen, Postek, Shtern), Sec. 6.1.

Indexing conventions (as in src/ub_minimax.py):
  - Tasks are numbered 1..n, as in the paper.
  - Positions in the lists S, F are 0-based (Python): the paper's S[k] is S[k-1] here.

Floating point: every comparison uses the tolerance EPS: the duration sets D_i, the budget check and the order check.
The alpha-beta comparisons (alpha >= beta) are exact: they compare values of the tree, not feasibility.

Alpha-beta (v1): every node receives the window (alpha, beta) from its parent. A min node (Scheduler) lowers beta,
a max node (Adversary, Duration, Leaf) raises alpha, after each child; when alpha >= beta the node returns its
current value (cutoff) and its remaining children are not visited. A PRUNED child changes neither alpha nor beta.
The root is called with (-inf, +inf). t_0 is the same as without alpha-beta (v0); after a cutoff, the value of a
node is only a bound, and only the visited children are passed to the log.

leaf_mode (given to every run, no default): "all_pairs" = Leaf (Algorithm 4, every pair (delta_a, delta_b)),
"two_pointers" = LeafTwoPointers (Algorithm 5). Both give the same value of every leaf; on ties the reported
pair may differ.
"""

import time

from ub_minimax import solve_ub

# Version of this implementation (recorded in every benchmark run).
CODE_VERSION = "lb_minimax v2 (alpha-beta, U once, two-pointer leaf)"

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
# The tree (Algorithms 2-4).
#   sigma = (S, F): S, F are tuples of tasks (0-based positions).
#   s: dict {task: start time} of the started tasks; d: dict {task: duration} of the completed tasks.
#   G_rem: the remaining budget Gamma^rem.
#   A value is a float t_sigma, or PRUNED.
#   alpha, beta: the alpha-beta window of the node (v1).
# ---------------------------------------------------------------------------

PRUNED = "PRUNED"


class LowerBoundTree:
    """Holds the instance, the sets D_i, the counters and the log of one run; one method per node type."""

    def __init__(self, d0, d_bar, D, leaf_mode, log):
        if leaf_mode not in ("all_pairs", "two_pointers"):
            raise ValueError(f"leaf_mode must be 'all_pairs' or 'two_pointers', got {leaf_mode!r}")
        self.leaf_mode = leaf_mode
        self.n = len(d0)
        self.d0 = d0
        self.d_bar = d_bar
        self.D = D
        # U_i[k] = (D_i[k] - d0_i) / d_bar_i, the u-value of every duration in D_i, in the same order.
        # Computed once per run (Algorithm 2) and used by Duration and Leaf.
        self.U = {i: [(delta - d0[i]) / d_bar[i] for delta in D[i]] for i in D}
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
            "leaves_pruned": 0,
            "duration_pruned_budget": 0,
            "duration_pruned_order": 0,
            "pairs": 0,
            "pairs_pruned_budget": 0,
            "pairs_pruned_order": 0,
            # alpha-beta (v1), counted apart from the budget/order pruning above. A cutoff is counted only when
            # at least one child is skipped; *_skipped = the children not visited (for a leaf: the pairs).
            "scheduler_cutoffs": 0,
            "scheduler_skipped": 0,
            "adversary_cutoffs": 0,
            "adversary_skipped": 0,
            "duration_cutoffs": 0,
            "duration_skipped": 0,
            "leaf_cutoffs": 0,
            "leaf_skipped_pairs": 0,
            "pointer_moves": 0,  # LeafTwoPointers (v2) only
            "wall_time": 0.0,
            "collect_time": 0.0,
        }

    def new_id(self):
        node_id = self.next_id
        self.next_id += 1
        return node_id

    # ----- Scheduler (Algorithm 2): min node, sigma in D -----
    def scheduler(self, S, F, s, d, G_rem, alpha, beta, parent_id, decision):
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
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (decision, value) of every child, for the log
        for index, c in enumerate(C):
            s_child = dict(s)  # copy of the start times
            for k in c:
                s_child[k] = tau  # the new tasks start now, at time tau
            v = self.adversary(S + c, F, s_child, d, G_rem, alpha, beta, node_id, c)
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
    def adversary(self, S, F, s, d, G_rem, alpha, beta, parent_id, decision):
        if len(S) == self.n:
            # All tasks started: no scheduler decision is left; sigma is a leaf (Algorithm 4).
            if self.leaf_mode == "all_pairs":
                return self.leaf(S, F, s, d, G_rem, alpha, beta, parent_id)  # Algorithm 4
            return self.leaf_two_pointers(S, F, s, d, G_rem, alpha, beta, parent_id)  # Algorithm 5
        node_id = self.new_id()
        self.stats["adversary_nodes"] += 1
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (decision = the task that completes next, value), for the log
        running = sorted(set(S) - set(F))
        for index, f in enumerate(running):  # running task f completes next (ascending order)
            v = self.duration(S, F, f, s, d, G_rem, alpha, beta, node_id)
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
    def duration(self, S, F, f, s, d, G_rem, alpha, beta, parent_id):
        node_id = self.new_id()
        self.stats["duration_nodes"] += 1
        if len(F) == 0:  # previous completion time tau
            tau = 0.0
        else:
            tau = s[F[-1]] + d[F[-1]]
        t = PRUNED  # best value so far; PRUNED = no feasible child yet
        children = []  # (delta, value) of every child that was not pruned here, for the log
        for k, delta in enumerate(self.D[f]):  # ascending order
            u_f = self.U[f][k]  # computed once per run
            if G_rem - u_f < -EPS:  # pruned: budget exceeded
                self.stats["duration_pruned_budget"] += 1
                self.log.pruned(node_id, f, delta, "budget")
                continue
            if s[f] + delta < tau - EPS:  # pruned: f completes before F[|F|]
                self.stats["duration_pruned_order"] += 1
                self.log.pruned(node_id, f, delta, "order")
                continue
            d_child = dict(d)  # copy of the durations, with d_f = delta
            d_child[f] = delta
            v = self.scheduler(S, F + (f,), s, d_child, G_rem - u_f, alpha, beta, node_id, delta)  # a machine is idle
            children.append((delta, v))
            if v != PRUNED and (t == PRUNED or v > t):
                t = v
            if t != PRUNED:  # alpha-beta; a pruned child changes nothing
                alpha = max(alpha, t)
                if alpha >= beta:  # cutoff
                    skipped = len(self.D[f]) - k - 1
                    if skipped > 0:
                        self.stats["duration_cutoffs"] += 1
                        self.stats["duration_skipped"] += skipped
                    break
        if t == PRUNED:
            self.stats["duration_nodes_pruned"] += 1
        self.log.node(node_id, parent_id, "Nd", S, F, f, t, children)
        return t

    # ----- Leaf (Algorithm 4): sigma in L, all tasks started, two tasks running -----
    def leaf(self, S, F, s, d, G_rem, alpha, beta, parent_id):
        leaf_id = self.new_id()
        self.stats["leaves"] += 1
        tau = s[F[-1]] + d[F[-1]]  # previous completion; F is not empty since n >= 3
        b = S[-1]  # the last started task, S[n]; it started at tau (s_b = tau)
        (a,) = set(S) - set(F) - {b}  # the task that was already running (s_a <= tau)
        t = PRUNED  # best value so far; PRUNED = no feasible pair yet
        best_pair = None  # (delta_a, delta_b) of the best value, for the log
        pairs = pruned_budget = pruned_order = 0
        cutoff = False
        for k_a, delta_a in enumerate(self.D[a]):  # ascending order
            for k_b, delta_b in enumerate(self.D[b]):  # ascending order
                pairs += 1
                u_a = self.U[a][k_a]  # computed once per run
                u_b = self.U[b][k_b]
                if G_rem - u_a - u_b < -EPS:  # pruned: budget exceeded
                    pruned_budget += 1
                    continue
                if s[a] + delta_a < tau - EPS:  # pruned: a completes before F[|F|]
                    pruned_order += 1
                    continue
                v = max(s[a] + delta_a, s[b] + delta_b)  # makespan
                if t == PRUNED or v > t:
                    t = v
                    best_pair = (delta_a, delta_b)
                alpha = max(alpha, t)  # alpha-beta: the leaf is a max node
                if alpha >= beta:  # cutoff
                    cutoff = True
                    break
            if cutoff:
                break
        if cutoff:
            skipped = len(self.D[a]) * len(self.D[b]) - pairs
            if skipped > 0:
                self.stats["leaf_cutoffs"] += 1
                self.stats["leaf_skipped_pairs"] += skipped
        self.stats["pairs"] += pairs
        self.stats["pairs_pruned_budget"] += pruned_budget
        self.stats["pairs_pruned_order"] += pruned_order
        if t == PRUNED:
            self.stats["leaves_pruned"] += 1
        self.log.leaf(leaf_id, parent_id, S, F, a, b, t, best_pair, pairs, pruned_budget, pruned_order)
        return t

    # ----- LeafTwoPointers (Algorithm 5, v2): the value of Leaf with two pointers, sigma in L -----
    # Counters of the leaf, with the meaning they have here (one pair per delta_a):
    #   pairs: pairs evaluated, one per delta_a that reaches the makespan line;
    #   pruned_order: values of delta_a skipped by the order check;
    #   pruned_budget: values of delta_a not visited because of the break (k = 0), the current one included;
    #   pointer_moves (stats only): steps of the pointer k to the left;
    #   leaf_skipped_pairs (cutoff): values of delta_a not visited after the cutoff.
    def leaf_two_pointers(self, S, F, s, d, G_rem, alpha, beta, parent_id):
        leaf_id = self.new_id()
        self.stats["leaves"] += 1
        tau = s[F[-1]] + d[F[-1]]  # previous completion; F is not empty since n >= 3
        b = S[-1]  # the last started task, S[n]; it started at tau (s_b = tau)
        (a,) = set(S) - set(F) - {b}  # the task that was already running (s_a <= tau)
        k = len(self.D[b]) - 1  # pointer to the largest delta_b (0-based: the paper's k = |D_b|)
        t = PRUNED  # best value so far; PRUNED = no feasible pair yet
        best_pair = None  # (delta_a, delta_b) of the best value, for the log
        pairs = pruned_budget = pruned_order = pointer_moves = 0
        for k_a, delta_a in enumerate(self.D[a]):  # ascending order
            if s[a] + delta_a < tau - EPS:  # pruned: a completes before F[|F|]; k does not move
                pruned_order += 1
                continue
            r = G_rem - self.U[a][k_a]  # budget left for b; U_a is computed once per run
            while k >= 0 and r - self.U[b][k] < -EPS:  # D_b[k] exceeds the budget
                k -= 1
                pointer_moves += 1
            if k < 0:  # the paper's k = 0: no delta_b fits, nor for any larger delta_a (smaller r)
                pruned_budget = len(self.D[a]) - k_a
                break
            pairs += 1
            delta_b = self.D[b][k]
            v = max(s[a] + delta_a, s[b] + delta_b)  # makespan of the best pair for this delta_a
            if t == PRUNED or v > t:
                t = v
                best_pair = (delta_a, delta_b)
            alpha = max(alpha, t)  # alpha-beta: the leaf is a max node
            if alpha >= beta:  # cutoff
                skipped = len(self.D[a]) - k_a - 1
                if skipped > 0:
                    self.stats["leaf_cutoffs"] += 1
                    self.stats["leaf_skipped_pairs"] += skipped
                break
        self.stats["pairs"] += pairs
        self.stats["pairs_pruned_budget"] += pruned_budget
        self.stats["pairs_pruned_order"] += pruned_order
        self.stats["pointer_moves"] += pointer_moves
        if t == PRUNED:
            self.stats["leaves_pruned"] += 1
        self.log.leaf(leaf_id, parent_id, S, F, a, b, t, best_pair, pairs, pruned_budget, pruned_order)
        return t


def solve_lb_tree(d0, d_bar, Gamma, D, leaf_mode, log):
    """t_0 of the tree (Algorithms 2-4) for given sets D_i, without Algorithm 1. Returns t_0 and the counters
    (wall_time = the tree only; collect_time = 0.0)."""
    tree = LowerBoundTree(d0, d_bar, D, leaf_mode, log)
    start = time.perf_counter()
    t0 = tree.scheduler((), (), {}, {}, Gamma, -INF, INF, None, None)  # root window (-inf, +inf)
    tree.stats["wall_time"] = time.perf_counter() - start
    return t0, tree.stats


def solve_lb(env, d0, d_bar, Gamma, leaf_mode, log):
    """t_0: the lower bound (Algorithm 2, last two lines). Returns t_0, the counters and the sets D_i."""
    start = time.perf_counter()
    D = collect_values(env, d0, d_bar, Gamma)  # Algorithm 1
    collect_time = time.perf_counter() - start
    tree = LowerBoundTree(d0, d_bar, D, leaf_mode, log)
    start = time.perf_counter()
    t0 = tree.scheduler((), (), {}, {}, Gamma, -INF, INF, None, None)  # root window (-inf, +inf)
    tree.stats["wall_time"] = time.perf_counter() - start
    tree.stats["collect_time"] = collect_time
    return t0, tree.stats, D
