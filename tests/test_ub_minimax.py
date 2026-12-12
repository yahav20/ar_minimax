"""Tests of src/ub_minimax.py against the worked example of docs/pseudocode.tex (n = 4)."""

import numpy as np
from gurobipy import GRB

from utils import make_env
from ub_minimax import (build_uncertainty_model, machine_lists, start_time_coefficients,
                        order_rows, objective_vector)

# Worked example instance (pseudocode.tex, Sec. "Instance")
D0 = {1: 2, 2: 3, 3: 3, 4: 4}
D_BAR = {1: 1, 2: 3, 3: 2, 4: 2}
GAMMA = 2.5


def test_uncertainty_model_size():
    # 4 variables d + 4 variables u; 4 duration equalities + 1 budget constraint.
    model, d, u = build_uncertainty_model(make_env(), D0, D_BAR, GAMMA)
    model.update()
    assert model.NumVars == 8
    assert model.NumConstrs == 5


def test_uncertainty_model_budget():
    # No order rows yet: max sum_i d_i spends the budget on the largest d_bar: 3 + 2 + 0.5*2 = 6,
    # so the optimum is sum d0 (12) + 6 = 18.
    model, d, u = build_uncertainty_model(make_env(), D0, D_BAR, GAMMA)
    model.setObjective(d.sum(), GRB.MAXIMIZE)
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    assert abs(model.ObjVal - 18.0) < 1e-9


# Leaf sigma_L = ([2,4,3,1], [2,4,1,3])  (pseudocode.tex, Sec. "Leaf LPs")
S_L = [2, 4, 3, 1]
F_L = [2, 4, 1, 3]

# Leaf sigma_L' = ([2,4,3,1], [2,4,3,1])
S_L2 = [2, 4, 3, 1]
F_L2 = [2, 4, 3, 1]


def test_machine_lists_sigma_L():
    J1, J2 = machine_lists(S_L, F_L)
    assert J1 == [2, 3]
    assert J2 == [4, 1]


def test_start_times_sigma_L():
    # Completion times in the document: s_2+d_2 = d_2, s_3+d_3 = d_2+d_3, s_4+d_4 = d_4, s_1+d_1 = d_4+d_1.
    # Hence s_2 = 0, s_3 = d_2, s_4 = 0, s_1 = d_4 (columns d_1..d_4).
    J1, J2 = machine_lists(S_L, F_L)
    s = start_time_coefficients(J1, J2)
    assert np.array_equal(s[2], [0, 0, 0, 0])
    assert np.array_equal(s[3], [0, 1, 0, 0])
    assert np.array_equal(s[4], [0, 0, 0, 0])
    assert np.array_equal(s[1], [0, 0, 0, 1])


def test_E_sigma_L():
    J1, J2 = machine_lists(S_L, F_L)
    s = start_time_coefficients(J1, J2)
    E = order_rows(S_L, F_L, s)
    expected = [[0, 1, 0, -1],
                [0, -1, -1, 1],
                [1, -1, -1, 1]]
    assert np.array_equal(E, expected)


def test_e_sigma_L():
    J1, J2 = machine_lists(S_L, F_L)
    assert np.array_equal(objective_vector(J1, J2, F_L), [0, 1, 1, 0])


def test_E_sigma_L2():
    J1, J2 = machine_lists(S_L2, F_L2)
    assert J1 == [2, 3]
    assert J2 == [4, 1]
    s = start_time_coefficients(J1, J2)
    E = order_rows(S_L2, F_L2, s)
    expected = [[0, 1, 0, -1],
                [0, -1, -1, 1],
                [-1, 1, 1, -1]]
    assert np.array_equal(E, expected)


def test_e_sigma_L2():
    J1, J2 = machine_lists(S_L2, F_L2)
    assert np.array_equal(objective_vector(J1, J2, F_L2), [1, 0, 0, 1])


# ---------------------------------------------------------------------------
# The incremental tree (solve_ub) on the worked example
# ---------------------------------------------------------------------------

from ub_minimax import solve_ub, PRUNED


class RecordingLog:
    """Test log: keeps every node and leaf row in memory, keyed by (S, F)."""

    def __init__(self):
        self.nodes = {}
        self.leaves = {}

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        self.nodes[(S, F)] = {"type": node_type, "t": t, "children": dict(children)}

    def leaf(self, leaf_id, parent_id, S, F, status, t, d_values, u_values):
        self.leaves[(S, F)] = {"t": t, "d": d_values}


def run_example():
    log = RecordingLog()
    t0, stats = solve_ub(make_env(), D0, D_BAR, GAMMA, log)
    return t0, stats, log


def close(a, b):
    return abs(a - b) < 1e-9


def test_example_root_value_and_counts():
    t0, stats, log = run_example()
    assert close(t0, 10.4)
    assert stats["leaves"] == 96
    assert stats["leaves_infeasible"] == 42
    assert stats["leaves_optimal"] == 54
    # Full tree for n = 4: D nodes 1 + 12 + 48, N nodes 6 + 24 + 48.
    assert stats["scheduler_nodes"] == 61
    assert stats["adversary_nodes"] == 78


def test_example_branch_values():
    # pseudocode.tex, "Backing up the values (bottom-up)".
    _, _, log = run_example()
    root = log.nodes[((), ())]
    assert close(root["children"][(2, 4)], 10.4)
    assert close(root["children"][(2, 3)], 10.8)
    for pair in [(1, 2), (1, 3), (1, 4), (3, 4)]:
        assert close(root["children"][pair], 11.0)
    sigma1 = log.nodes[((2, 4), ())]
    assert close(sigma1["children"][2], 10.4) and close(sigma1["children"][4], 10.4)
    sigma2 = log.nodes[((2, 4), (2,))]
    assert close(sigma2["children"][(3,)], 10.4) and close(sigma2["children"][(1,)], 11.0)
    sigma3 = log.nodes[((2, 4, 3), (2,))]
    assert close(sigma3["children"][4], 10.4) and close(sigma3["children"][3], 9.0)
    sigma5 = log.nodes[((2, 4, 3, 1), (2, 4))]
    assert close(sigma5["children"][1], 10.4) and close(sigma5["children"][3], 9.0)


def test_example_leaves_below_sigma2():
    # pseudocode.tex, table of the 8 leaves below sigma_2 = ([2,4],[2]).
    _, _, log = run_example()
    expected = {
        ((2, 4, 1, 3), (2, 4, 1, 3)): 11.0,
        ((2, 4, 1, 3), (2, 4, 3, 1)): 8.4,
        ((2, 4, 1, 3), (2, 1, 4, 3)): 11.0,
        ((2, 4, 1, 3), (2, 1, 3, 4)): PRUNED,
        ((2, 4, 3, 1), (2, 4, 3, 1)): 9.0,
        ((2, 4, 3, 1), (2, 4, 1, 3)): 10.4,
        ((2, 4, 3, 1), (2, 3, 4, 1)): 9.0,
        ((2, 4, 3, 1), (2, 3, 1, 4)): PRUNED,
    }
    for sigma, value in expected.items():
        t = log.leaves[sigma]["t"]
        if value == PRUNED:
            assert t == PRUNED
        else:
            assert close(t, value)
    # sigma_L: the LP solution d = (2, 5.4, 5, 5.4) is the unique optimum (d_2 = 5.4 in the table).
    d = log.leaves[((2, 4, 3, 1), (2, 4, 1, 3))]["d"]
    assert close(d[2], 5.4)


# ---------------------------------------------------------------------------
# Incremental tree vs. the reference LeafLP (fresh LP per leaf), random instances
# n = 5, seeds 0..4, Gamma = 0.3 n.
# ---------------------------------------------------------------------------

import pytest

from instance import generate_instance
from ub_minimax import leaf_lp_reference


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_incremental_matches_reference(seed):
    n = 5
    Gamma = 0.3 * n
    d0, d_bar = generate_instance(n, seed)
    env = make_env()
    log = RecordingLog()
    solve_ub(env, d0, d_bar, Gamma, log)
    # Full tree for n = 5: C(5,2) * 3! * 2^4 = 960 leaves.
    assert len(log.leaves) == 960
    for (S, F), row in log.leaves.items():
        t_ref = leaf_lp_reference(env, d0, d_bar, Gamma, S, F)
        if t_ref == PRUNED:
            assert row["t"] == PRUNED, (S, F)
        else:
            assert row["t"] != PRUNED, (S, F)
            assert abs(row["t"] - t_ref) < 1e-6, (S, F, row["t"], t_ref)
