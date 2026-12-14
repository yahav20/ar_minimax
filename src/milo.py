r"""Exact MILO formulation (P) of the adversary problem, m = 2 (paper Sec. 6.1.2, p. 25-27).

Notation follows the paper (Cohen, Postek, Shtern):
  sigma = (S, F)   a state; S, F are tuples of tasks (0-based positions, paper S[k] = code S[k-1]).
  D, N, L          scheduler states, adversary states, end states (leaves), Table 4.
  t_sigma          optimal worst-case makespan of state sigma; t_0 = t at the root ([], []).
  d_sigma, u_sigma the adversary's duration vector of leaf sigma (one per leaf), d_sigma in U.
  z_sigma          binary of leaf sigma, constraints (5), (6).
  w_{sigma,delta}  binary of the max-reformulation of (3) (p. 27).
  E_sigma, e_sigma order rows and makespan vector of leaf sigma (built by the module-2 functions
                   of src/ub_minimax.py: cross-machine rows).

(P):  max t_0
      s.t. t_sigma <= t_delta                                  for all delta in Children(sigma), sigma in D   (2)
           t_sigma <= t_delta + M3 w_{sigma,delta}              for all delta in Children(sigma), sigma in N\L (3)
           sum_delta w_{sigma,delta} <= |Children(sigma)| - 1   for all sigma in N\L                           (3)
           d_sigma(i) = d_delta(i)   for all i in F, (S, F) = A(sigma, delta), sigma, delta in L               (4)
           t_sigma = e_sigma^T d_sigma - z_sigma M              for all sigma in L                             (5)
           E_sigma d_sigma <= z_sigma M                         for all sigma in L                             (6)
           z_sigma in {0,1}, d_sigma in U                       for all sigma in L
      U = {d : d_i = d0_i + d_bar_i u_i, u_i in [0,1], sum_i u_i <= Gamma}   (Sec. 4.3, Assumption 1)

Deviation from the paper (user's decision, 2026-12-13, docs/milo_assumptions.md, I1): the paper uses the same M
in (3) and in (5)-(6). Here (3) uses M3 = 2M. With M3 = M, a leaf with z_delta = 1 gives in (3), for w = 1,
t_sigma <= e_delta^T d_delta, which can bound t_sigma. Every t value lies in [-M, M], so M3 = 2M makes (3) with
w = 1 non-binding.

"""

import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from ub_minimax import machine_lists, start_time_coefficients, order_rows, objective_vector

# Version of this implementation (recorded in every benchmark run).
CODE_VERSION = "milo v1"  # v1: M3 = 2M in (3) (I1); v0 used M in (3), as in the paper

# Gurobi parameters set on the MILO model (on top of the Env parameters of src/utils.py).
# Assumption A7: exact optimum, tight integrality because of the big-M.
# FeasibilityTol and OptimalityTol 1e-9: with the default 1e-6, small violations add up along a
# root-to-leaf path and t_0 can exceed the upper bound by about 1e-5.
MILO_PARAMS = {"MIPGap": 0.0, "IntFeasTol": 1e-9, "FeasibilityTol": 1e-9, "OptimalityTol": 1e-9}


# ---------------------------------------------------------------------------
# The scenario tree of Table 4 (p. 25) and Figure 2 (p. 24), m = 2.
#   D: |S| = 0, |F| = 0 (root) and |S| = k, |F| = k-1 for k = 2..n-2.
#   N: |S| = k, |F| = k-2 for k = 2..n-1.
#   L: |S| = |F| = n.
# Every node is a dict: id, type ("D", "N" or "L"), S, F, parent, decision (edge label into it), children (ids).
# ---------------------------------------------------------------------------

def build_tree(n):
    """All states of the tree, as a list indexed by node id (root = 0)."""
    nodes = []

    def add(node_type, S, F, parent, decision):
        node = {"id": len(nodes), "type": node_type, "S": S, "F": F,
                "parent": parent, "decision": decision, "children": []}
        nodes.append(node)
        if parent is not None:
            nodes[parent]["children"].append(node["id"])
        return node["id"]

    def expand_D(sigma_id):
        S, F = nodes[sigma_id]["S"], nodes[sigma_id]["F"]
        if len(S) == 0:
            # Root: the states that follow have |S| = 2 (p. 25): start an unordered pair [i, j], i < j (Figure 2).
            for i in range(1, n + 1):
                for j in range(i + 1, n + 1):
                    expand_N(add("N", (i, j), (), sigma_id, ("start", (i, j))))
        else:
            # One machine idle: start one task k not yet started (ascending order).
            for k in range(1, n + 1):
                if k not in S:
                    expand_N(add("N", S + (k,), F, sigma_id, ("start", (k,))))

    def expand_N(sigma_id):
        S, F = nodes[sigma_id]["S"], nodes[sigma_id]["F"]
        a, b = sorted(set(S) - set(F))  # the two running tasks, ascending
        if len(S) < n - 1:
            # The adversary decides which running task finishes next; the child is a scheduler state.
            for x in (a, b):
                expand_D(add("D", S, F + (x,), sigma_id, ("finish", x)))
        else:
            # |S| = n-1, |F| = n-3: the children are the end states |S| = |F| = n (p. 25).
            # x finishes next, the last task k starts automatically on the freed machine,
            # then the adversary decides the order of the two running tasks y and k.
            (k,) = set(range(1, n + 1)) - set(S)
            for x in (a, b):
                (y,) = {a, b} - {x}
                for last_two in ((y, k), (k, y)):
                    add("L", S + (k,), F + (x,) + last_two, sigma_id, ("finish", (x,) + last_two))

    expand_D(add("D", (), (), None, None))
    return nodes


def leaves_below(nodes, node_id):
    """The ids of all leaves in the subtree of node_id."""
    node = nodes[node_id]
    if node["type"] == "L":
        return [node_id]
    result = []
    for c in node["children"]:
        result.extend(leaves_below(nodes, c))
    return result


def nonanticipativity_pairs(nodes):
    """Constraint (4): the triples (sigma, delta, F) with sigma, delta in L and (S, F) = A(sigma, delta).

    Assumption A1: A(sigma, delta) is the deepest common ancestor of sigma and delta that is in D.
    For a D state A with children N states nu, the leaf pairs whose deepest common D-ancestor is A are
    the pairs in different groups, where a group is the set of leaves below one child of some nu.
    """
    triples = []
    for A in nodes:
        if A["type"] != "D" or len(A["F"]) == 0:
            continue  # the root has F = []: no equalities
        groups = []
        for nu in A["children"]:
            for c in nodes[nu]["children"]:
                groups.append(leaves_below(nodes, c))
        for g in range(len(groups)):
            for h in range(g + 1, len(groups)):
                for sigma in groups[g]:
                    for delta in groups[h]:
                        triples.append((sigma, delta, A["F"]))
    return triples


def leaf_structure(S, F):
    """E_sigma and e_sigma of leaf sigma = (S, F) (Sec. 6.1.1; module-2 functions of src/ub_minimax.py)."""
    J1, J2 = machine_lists(S, F)
    s = start_time_coefficients(J1, J2)
    E = order_rows(S, F, s)
    e = objective_vector(J1, J2, F)
    return E, e


def big_M(d0, d_bar):
    """Assumption A3: M = sum_i (d0_i + d_bar_i)."""
    return sum(d0[i] + d_bar[i] for i in d0)


def big_M3(M):
    """I1 (deviation from the paper): the big-M of the max-reformulation (3) is M3 = 2M."""
    return 2 * M


# ---------------------------------------------------------------------------
# The MILO model (P)
# ---------------------------------------------------------------------------

def build_milo(env, d0, d_bar, Gamma, nodes, M, M3):
    """Build (P) on the tree `nodes`: M in (5), (6); M3 in (3). Returns the model and the variable dicts."""
    n = len(d0)
    tasks = range(1, n + 1)
    model = gp.Model(env=env)
    for name, value in MILO_PARAMS.items():
        model.setParam(name, value)

    # t_sigma for every state; free (Assumption A6).
    t = {node["id"]: model.addVar(lb=-GRB.INFINITY, name=f"t[{node['id']}]") for node in nodes}

    d, u, z = {}, {}, {}
    w = {}
    for node in nodes:
        sigma = node["id"]
        if node["type"] == "D":
            # (2): t_sigma = min over children, as t_sigma <= t_delta (p. 27).
            for delta in node["children"]:
                model.addConstr(t[sigma] <= t[delta], name=f"min[{sigma},{delta}]")
        elif node["type"] == "N":
            # (3): t_sigma = max over children, with binaries w and big-M (p. 27); M3 instead of M (I1).
            for delta in node["children"]:
                w[sigma, delta] = model.addVar(vtype=GRB.BINARY, name=f"w[{sigma},{delta}]")
                model.addConstr(t[sigma] <= t[delta] + M3 * w[sigma, delta], name=f"max[{sigma},{delta}]")
            model.addConstr(gp.quicksum(w[sigma, delta] for delta in node["children"])
                            <= len(node["children"]) - 1, name=f"maxsum[{sigma}]")
        else:
            # Leaf sigma in L: d_sigma in U, z_sigma, (5), (6).
            d[sigma] = model.addVars(tasks, lb=-GRB.INFINITY, name=f"d[{sigma}]")
            u[sigma] = model.addVars(tasks, lb=0.0, ub=1.0, name=f"u[{sigma}]")
            for i in tasks:
                model.addConstr(d[sigma][i] == d0[i] + d_bar[i] * u[sigma][i], name=f"duration[{sigma},{i}]")
            model.addConstr(u[sigma].sum() <= Gamma, name=f"budget[{sigma}]")
            z[sigma] = model.addVar(vtype=GRB.BINARY, name=f"z[{sigma}]")
            E, e = leaf_structure(node["S"], node["F"])
            d_list = [d[sigma][i] for i in tasks]  # column i-1 = d_i
            model.addConstr(t[sigma] == gp.LinExpr(e.tolist(), d_list) - M * z[sigma], name=f"makespan[{sigma}]")  # (5)
            for k in range(n - 1):
                model.addConstr(gp.LinExpr(E[k].tolist(), d_list) <= M * z[sigma], name=f"order[{sigma},{k}]")    # (6)

    # (4): non-anticipativity.
    triples = nonanticipativity_pairs(nodes)
    for (sigma, delta, F) in triples:
        for i in F:
            model.addConstr(d[sigma][i] == d[delta][i], name=f"nonant[{sigma},{delta},{i}]")

    model.setObjective(t[0], GRB.MAXIMIZE)
    return model, {"t": t, "d": d, "u": u, "z": z, "w": w}, len(triples)


def solve_milo(env, d0, d_bar, Gamma, log, time_limit=None):
    """Solve (P). Returns t_0 and the counters; the solution of every node and leaf is passed to log.

    time_limit (seconds, optional): Gurobi TimeLimit. If it is reached, stats["status"] = "TIME_LIMIT",
    t_0 is the best solution found (a lower bound on (P)) and stats["obj_bound"] is an upper bound;
    if no solution was found, t_0 is None and nothing is logged. Any other non-optimal status stops with an error.
    """
    n = len(d0)
    start = time.perf_counter()
    nodes = build_tree(n)
    M = big_M(d0, d_bar)
    M3 = big_M3(M)
    model, var, n_pairs = build_milo(env, d0, d_bar, Gamma, nodes, M, M3)
    if time_limit is not None:
        model.setParam("TimeLimit", time_limit)
    model.update()
    build_time = time.perf_counter() - start

    model.optimize()
    status = model.Status
    if status == GRB.OPTIMAL:
        status_name = "OPTIMAL"
    elif status == GRB.TIME_LIMIT:
        status_name = "TIME_LIMIT"
    else:
        raise RuntimeError(f"Unexpected Gurobi status {status} for the MILO")
    if model.SolCount == 0:  # TIME_LIMIT without any solution
        stats = {"status": status_name, "M": M, "M3": M3, "leaves": sum(1 for node in nodes if node["type"] == "L"),
                 "leaves_z1": None, "scheduler_nodes": sum(1 for node in nodes if node["type"] == "D"),
                 "adversary_nodes": sum(1 for node in nodes if node["type"] == "N"),
                 "nonanticipativity_pairs": n_pairs, "num_vars": model.NumVars, "num_bin_vars": model.NumBinVars,
                 "num_constrs": model.NumConstrs, "mip_gap": None, "obj_bound": model.ObjBound,
                 "node_count": model.NodeCount, "simplex_iterations": model.IterCount,
                 "build_time": build_time, "solve_time": model.Runtime, "wall_time": time.perf_counter() - start}
        model.dispose()
        return None, stats
    t0 = model.ObjVal

    t, d, u, z, w = var["t"], var["d"], var["u"], var["z"], var["w"]
    for node in nodes:
        sigma = node["id"]
        if node["type"] == "L":
            log.leaf(sigma, node["parent"], node["S"], node["F"], z[sigma].X, t[sigma].X,
                     {i: d[sigma][i].X for i in d[sigma]}, {i: u[sigma][i].X for i in u[sigma]})
        else:
            children = []
            for delta in node["children"]:
                w_value = w[sigma, delta].X if node["type"] == "N" else None
                children.append((nodes[delta]["decision"], t[delta].X, w_value))
            log.node(sigma, node["parent"], node["type"], node["S"], node["F"], node["decision"],
                     t[sigma].X, children)

    stats = {
        "status": status_name,
        "M": M,
        "M3": M3,
        "leaves": sum(1 for node in nodes if node["type"] == "L"),
        "leaves_z1": sum(1 for sigma in z if z[sigma].X > 0.5),
        "scheduler_nodes": sum(1 for node in nodes if node["type"] == "D"),
        "adversary_nodes": sum(1 for node in nodes if node["type"] == "N"),
        "nonanticipativity_pairs": n_pairs,
        "num_vars": model.NumVars,
        "num_bin_vars": model.NumBinVars,
        "num_constrs": model.NumConstrs,
        "mip_gap": model.MIPGap,
        "obj_bound": model.ObjBound,
        "node_count": model.NodeCount,
        "simplex_iterations": model.IterCount,
        "build_time": build_time,
        "solve_time": model.Runtime,
        "wall_time": time.perf_counter() - start,
    }
    model.dispose()
    return t0, stats
