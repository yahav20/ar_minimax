"""Upper-bound minimax tree for two-machine scheduling under budgeted uncertainty (pseudocode v0).

Spec: docs/pseudocode.tex. Notation follows the paper (Cohen, Postek, Shtern), Sec. 6.1.

Indexing conventions:
  - Tasks are numbered 1..n, as in the paper.
  - Positions in the lists S, F, J1, J2 are 0-based (Python): the paper's S[k] is S[k-1] here.
  - Vectors over tasks (rows of E_sigma, e_sigma, start-time coefficients) are numpy arrays of
    length n; task i is column i-1 (columns d_1, ..., d_n).
"""

import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

# Version of this implementation (recorded in every benchmark run).
# v0 tree, built incrementally (docs/pseudocode_update_notes.md).
CODE_VERSION = "ub_minimax v0-incremental"

# ---------------------------------------------------------------------------
# The single LP model of the tree (incremental approach, docs/pseudocode_update_notes.md, item 1).
# Built once before the recursion; Scheduler/Adversary later add and remove the order rows.
# ---------------------------------------------------------------------------

def build_uncertainty_model(env, d0, d_bar, Gamma):
    """Create the LP model with the variables d, u and the constraints of U (the same in every leaf).

    U: d_i = d0_i + d_bar_i * u_i,  0 <= u_i <= 1  (i = 1..n),  sum_i u_i <= Gamma.
    d_i is a free variable (lb = -inf), defined only by its equality; 0 <= u_i <= 1 are variable bounds.
    Returns the model and the variable dicts d, u keyed by task i = 1..n.
    """
    n = len(d0)
    tasks = range(1, n + 1)
    model = gp.Model(env=env)
    d = model.addVars(tasks, lb=-GRB.INFINITY, name="d")
    u = model.addVars(tasks, lb=0.0, ub=1.0, name="u")
    for i in tasks:
        model.addConstr(d[i] == d0[i] + d_bar[i] * u[i], name=f"duration[{i}]")
    model.addConstr(u.sum() <= Gamma, name="budget")
    return model, d, u


# ---------------------------------------------------------------------------
# The tree (Algorithm 1, incremental version: docs/pseudocode_update_notes.md, items 2-4).
#   sigma = (S, F): S, F are tuples of tasks (0-based positions).
#   C: dict {task: LinExpr}, the completion-time expression s_i + d_i of every started task.
#   A value is a float t_sigma, or PRUNED.
# ---------------------------------------------------------------------------

PRUNED = "PRUNED"


class UpperBoundTree:
    """Holds the single LP model, the counters and the log of one run; Scheduler/Adversary/Leaf are methods."""

    def __init__(self, env, d0, d_bar, Gamma, log):
        self.n = len(d0)
        self.model, self.d, self.u = build_uncertainty_model(env, d0, d_bar, Gamma)
        self.log = log
        self.next_id = 0  # one id sequence for nodes and leaves (node_id / leaf_id / parent_id in the logs)
        self.stats = {
            "leaves": 0,
            "leaves_optimal": 0,
            "leaves_infeasible": 0,
            "scheduler_nodes": 0,
            "adversary_nodes": 0,
            "scheduler_nodes_pruned": 0,
            "adversary_nodes_pruned": 0,
            "wall_time": 0.0,
            "lp_time": 0.0,
            "simplex_iterations": 0,
        }

    def new_id(self):
        node_id = self.next_id
        self.next_id += 1
        return node_id

    # ----- Scheduler: min node, sigma in D -----
    def scheduler(self, S, F, C, parent_id, decision):
        node_id = self.new_id()
        self.stats["scheduler_nodes"] += 1
        children = []  # (decision, value) of every child
        if len(S) == 0:
            # Root: both machines idle, start a pair [i, j], i < j (lexicographic order).
            # Both start at time 0, so their completion times are d_i and d_j.
            for i in range(1, self.n + 1):
                for j in range(i + 1, self.n + 1):
                    C_child = {i: gp.LinExpr(self.d[i]), j: gp.LinExpr(self.d[j])}
                    v = self.adversary((i, j), F, C_child, node_id, (i, j))
                    children.append(((i, j), v))
        else:
            # One machine idle (freed by the last completed task F[-1]): start one task k (ascending order).
            # k starts at the completion time of F[-1]: s_k + d_k = (s_{F[-1]} + d_{F[-1]}) + d_k.
            for k in range(1, self.n + 1):
                if k in S:
                    continue
                C_child = dict(C)
                C_child[k] = C[F[-1]] + self.d[k]
                v = self.adversary(S + (k,), F, C_child, node_id, (k,))
                children.append(((k,), v))
        V = [v for (_, v) in children if v != PRUNED]
        if len(V) == 0:
            t = PRUNED  # all children pruned
            self.stats["scheduler_nodes_pruned"] += 1
        else:
            t = min(V)
        self.log.node(node_id, parent_id, "D", S, F, decision, t, children)
        return t

    # ----- Adversary: max node, sigma in N -----
    def adversary(self, S, F, C, parent_id, decision):
        node_id = self.new_id()
        self.stats["adversary_nodes"] += 1
        i, j = sorted(set(S) - set(F))  # the two running tasks, ascending
        children = []  # (decision = the task that finishes next, value)
        for a, b in ((i, j), (j, i)):
            # "a finishes next": a finishes no later than b, which runs on the other machine.
            row = self.model.addConstr(C[a] <= C[b])
            if len(S) == self.n:
                # All tasks started: the leaf (S, [F, a, b]); b is the last task F[n].
                v = self.leaf(S, F + (a, b), C[b], node_id)
            else:
                v = self.scheduler(S, F + (a,), C, node_id, a)
            self.model.remove(row)
            children.append((a, v))
        V = [v for (_, v) in children if v != PRUNED]
        if len(V) == 0:
            t = PRUNED  # all children pruned
            self.stats["adversary_nodes_pruned"] += 1
        else:
            t = max(V)
        self.log.node(node_id, parent_id, "N", S, F, decision, t, children)
        return t

    # ----- Leaf: solve the LP max e_sigma^T d s.t. E_sigma d <= 0, d in U -----
    def leaf(self, S, F, makespan, parent_id):
        """The model now holds exactly the n-1 rows of E_sigma; makespan = s_{F[n]} + d_{F[n]} = e_sigma^T d."""
        leaf_id = self.new_id()
        self.stats["leaves"] += 1
        self.model.setObjective(makespan, GRB.MAXIMIZE)
        self.model.optimize()
        self.stats["lp_time"] += self.model.Runtime
        self.stats["simplex_iterations"] += self.model.IterCount
        status = self.model.Status
        if status == GRB.OPTIMAL:
            self.stats["leaves_optimal"] += 1
            t = self.model.ObjVal
            d_values = {i: self.d[i].X for i in self.d}
            u_values = {i: self.u[i].X for i in self.u}
        elif status == GRB.INFEASIBLE:
            self.stats["leaves_infeasible"] += 1
            t = PRUNED
            d_values = None
            u_values = None
        else:
            raise RuntimeError(f"Unexpected Gurobi status {status} at leaf S={S}, F={F}")
        self.log.leaf(leaf_id, parent_id, S, F, status, t, d_values, u_values)
        return t


def solve_ub(env, d0, d_bar, Gamma, log):
    """t_0 = Scheduler(([], [])): the upper bound. Returns t_0 and the counters."""
    tree = UpperBoundTree(env, d0, d_bar, Gamma, log)
    start = time.perf_counter()
    t0 = tree.scheduler((), (), {}, None, None)
    tree.stats["wall_time"] = time.perf_counter() - start
    tree.model.dispose()
    return t0, tree.stats


# ---------------------------------------------------------------------------
# Leaf structure from sigma (Algorithm 2, steps (a), (b), (d), (f)); no solver involved.
# Not used by the incremental tree above; kept as the reference for tests.
# The leaf is sigma = (S, F) with |S| = |F| = n.
# ---------------------------------------------------------------------------

def machine_lists(S, F):
    """Alg. 2 (a): the ordered lists J1, J2 of the tasks processed on machine 1 and machine 2."""
    n = len(S)
    J1 = [S[0]]
    J2 = [S[1]]
    # Paper: for k = 3..n, S[k] starts when F[k-2] completes, on its machine.
    # 0-based: for k = 2..n-1, S[k] starts when F[k-2] completes.
    for k in range(2, n):
        if F[k - 2] in J1:
            J1.append(S[k])
        else:
            J2.append(S[k])
    return J1, J2


def start_time_coefficients(J1, J2):
    """Alg. 2 (b): s_i = sum of d_j over the tasks j before i on its machine.

    Returns a dict s with s[i] = coefficient vector of s_i over (d_1, ..., d_n).
    """
    n = len(J1) + len(J2)
    s = {}
    for J in (J1, J2):
        for position, i in enumerate(J):
            s[i] = np.zeros(n)
            for j in J[:position]:  # the tasks before i in J
                s[i][j - 1] = 1.0
    return s


def unit_vector(i, n):
    """Coefficient vector of d_i over (d_1, ..., d_n)."""
    e = np.zeros(n)
    e[i - 1] = 1.0
    return e


def order_rows(S, F, s):
    """Alg. 2 (d): the n-1 rows of E_sigma (order constraints E_sigma d <= 0).

    Row k (paper k = 1..n-1; 0-based k = 0..n-2): when F[k] completes, i is the other running task,
    and the row is s_{F[k]} + d_{F[k]} - (s_i + d_i) <= 0.
    """
    n = len(S)
    E = np.zeros((n - 1, n))
    for k in range(n - 1):
        # Paper: R_k = {S[1..k+1]} \ {F[1..k-1]}; 0-based: S[0..k+1] minus F[0..k-1].
        R_k = set(S[:k + 2]) - set(F[:k])
        (i,) = R_k - {F[k]}  # the task running on the other machine
        f = F[k]
        E[k] = (s[f] + unit_vector(f, n)) - (s[i] + unit_vector(i, n))
    return E


def objective_vector(J1, J2, F):
    """Alg. 2 (f): e_sigma = indicator of the machine list J* that contains F[n] (the last task)."""
    n = len(J1) + len(J2)
    if F[-1] in J1:
        J_star = J1
    else:
        J_star = J2
    e = np.zeros(n)
    for j in J_star:
        e[j - 1] = 1.0
    return e


def leaf_lp_reference(env, d0, d_bar, Gamma, S, F):
    """Reference LeafLP (Algorithm 2 of the current pseudocode): a fresh LP built from sigma = (S, F) alone.

    Not used by the incremental tree; tests compare its value with the incremental tree at every leaf.
    Returns t_sigma, or PRUNED if the LP is infeasible.
    """
    n = len(d0)
    J1, J2 = machine_lists(S, F)                 # (a)
    s = start_time_coefficients(J1, J2)          # (b)
    E = order_rows(S, F, s)                      # (d)
    e = objective_vector(J1, J2, F)              # (f)
    model, d, u = build_uncertainty_model(env, d0, d_bar, Gamma)   # (c), (e)
    d_list = [d[i] for i in range(1, n + 1)]     # column i-1 = d_i
    for k in range(n - 1):
        model.addConstr(gp.LinExpr(E[k].tolist(), d_list) <= 0)
    model.setObjective(gp.LinExpr(e.tolist(), d_list), GRB.MAXIMIZE)
    model.optimize()                             # (g)
    status = model.Status
    if status == GRB.OPTIMAL:
        t = model.ObjVal
    elif status == GRB.INFEASIBLE:
        t = PRUNED
    else:
        raise RuntimeError(f"Unexpected Gurobi status {status} at leaf S={S}, F={F}")
    model.dispose()
    return t
