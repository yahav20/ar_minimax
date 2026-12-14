"""Tests of src/lb_minimax.py against the worked example of docs/pseudocode/lb_minimax.tex (n = 4)."""

import pytest

from utils import make_env
from lb_minimax import collect_values, solve_lb, LowerBoundTree, PRUNED

# Worked example instance (lb_minimax.tex, Sec. "Instance and duration sets"; the same as in UB)
D0 = {1: 2, 2: 3, 3: 3, 4: 4}
D_BAR = {1: 1, 2: 3, 3: 2, 4: 2}
GAMMA = 2.5


def close(a, b):
    return abs(a - b) < 1e-9


class RecordingLog:
    """Test log: keeps every node, leaf and pruned row in memory, keyed by node_id / leaf_id."""

    def __init__(self):
        self.nodes = {}
        self.leaves = {}
        self.pruned_rows = []

    def node(self, node_id, parent_id, node_type, S, F, decision, t, children):
        self.nodes[node_id] = {"parent": parent_id, "type": node_type, "S": S, "F": F,
                               "decision": decision, "t": t, "children": children}

    def leaf(self, leaf_id, parent_id, S, F, a, b, t, best_pair, pairs, pruned_budget, pruned_order):
        self.leaves[leaf_id] = {"parent": parent_id, "S": S, "F": F, "a": a, "b": b, "t": t,
                                "best_pair": best_pair, "pairs": pairs,
                                "pruned_budget": pruned_budget, "pruned_order": pruned_order}

    def pruned(self, node_id, f, delta, reason):
        self.pruned_rows.append((node_id, f, delta, reason))

    def child(self, parent_id, decision):
        """The node whose parent is parent_id and whose edge label is decision (a float is matched by close)."""
        found = []
        for node_id, row in self.nodes.items():
            if row["parent"] != parent_id:
                continue
            dec = row["decision"]
            if isinstance(decision, float):
                if isinstance(dec, float) and close(dec, decision):
                    found.append(node_id)
            elif dec == decision:
                found.append(node_id)
        assert len(found) == 1
        return found[0]

    def leaf_below(self, parent_id):
        found = [leaf_id for leaf_id, row in self.leaves.items() if row["parent"] == parent_id]
        assert len(found) == 1
        return self.leaves[found[0]]


def values(children):
    """{decision: value} of a children list, decisions that are floats rounded for lookup."""
    return {(round(c, 6) if isinstance(c, float) else c): v for c, v in children}


@pytest.fixture(scope="module")
def example():
    log = RecordingLog()
    t0, stats, D = solve_lb(make_env(), D0, D_BAR, GAMMA, log)
    return t0, stats, D, log


# ---------------------------------------------------------------------------
# Algorithm 1: CollectValues
# ---------------------------------------------------------------------------

def test_collect_values():
    # lb_minimax.tex, table of D_i.
    D = collect_values(make_env(), D0, D_BAR, GAMMA)
    expected = {1: [2, 3], 2: [3, 4, 4.8, 5.4, 6], 3: [3, 4, 4.8, 5], 4: [4, 5, 5.4, 6]}
    for i in expected:
        assert len(D[i]) == len(expected[i])
        assert all(close(x, y) for x, y in zip(D[i], expected[i]))


# ---------------------------------------------------------------------------
# The whole tree (solve_lb)
# ---------------------------------------------------------------------------

def test_example_root_value_and_counts(example):
    # lb_minimax.tex: t_0 = 10.4; 512 leaves, 304 pruned; Duration: 144 pruned by the order, none by the
    # budget; 5968 pairs, 2032 pruned by the budget, 2444 by the order.
    t0, stats, _, _ = example
    assert close(t0, 10.4)
    assert stats["leaves"] == 512
    assert stats["leaves_pruned"] == 304
    assert stats["duration_pruned_budget"] == 0
    assert stats["duration_pruned_order"] == 144
    assert stats["pairs"] == 5968
    assert stats["pairs_pruned_budget"] == 2032
    assert stats["pairs_pruned_order"] == 2444


def test_example_branch(example):
    # lb_minimax.tex, "Step by step" and "Backing up the values (bottom-up)".
    _, _, _, log = example
    # Step 1: root sigma_0
    root = log.child(None, None)
    r = values(log.nodes[root]["children"])
    assert close(r[(2, 4)], 10.4) and close(r[(2, 3)], 10.8)
    for pair in [(1, 2), (1, 3), (1, 4), (3, 4)]:
        assert close(r[pair], 11.0)
    # Step 2: sigma_1 = ([2,4],[]), N
    sigma1 = log.child(root, (2, 4))
    v = values(log.nodes[sigma1]["children"])
    assert close(v[2], 10.4) and close(v[4], 10.4)
    # Step 3: sigma_1, N^d, f = 2
    dur2 = log.child(sigma1, 2)
    v = values(log.nodes[dur2]["children"])
    assert close(v[3.0], 9.0) and close(v[4.0], 9.0) and close(v[4.8], 9.8)
    assert close(v[5.4], 10.4) and close(v[6.0], 10.0)
    # Step 4: sigma_2 = ([2,4],[2]), D
    sigma2 = log.child(dur2, 5.4)
    v = values(log.nodes[sigma2]["children"])
    assert close(v[(1,)], 10.4) and close(v[(3,)], 10.4)
    # Step 5: sigma_3 = ([2,4,1],[2]), N
    sigma3 = log.child(sigma2, (1,))
    v = values(log.nodes[sigma3]["children"])
    assert v[1] == PRUNED and close(v[4], 10.4)
    # Step 6: sigma_3, N^d, f = 4: d_4 = 4 and 5 pruned by the order (not in the children list)
    dur4 = log.child(sigma3, 4)
    v = values(log.nodes[dur4]["children"])
    assert set(v) == {5.4, 6.0}
    assert close(v[5.4], 10.4) and close(v[6.0], 10.0)
    pruned_here = sorted((delta, reason) for node_id, f, delta, reason in log.pruned_rows if node_id == dur4)
    assert pruned_here == [(4.0, "order"), (5.0, "order")]
    # Step 7: sigma_4 = ([2,4,1],[2,4]), D, forced
    sigma4 = log.child(dur4, 5.4)
    v = values(log.nodes[sigma4]["children"])
    assert list(v) == [(3,)] and close(v[(3,)], 10.4)
    # Step 8: the leaf sigma_L = ([2,4,1,3],[2,4])
    leaf = log.leaf_below(sigma4)
    assert leaf["S"] == (2, 4, 1, 3) and leaf["F"] == (2, 4)
    assert leaf["a"] == 1 and leaf["b"] == 3
    assert close(leaf["t"], 10.4)
    assert close(leaf["best_pair"][0], 2.0) and close(leaf["best_pair"][1], 5.0)
    assert (leaf["pairs"], leaf["pruned_budget"], leaf["pruned_order"]) == (8, 3, 0)


def test_example_pruned_below_1_finishes(example):
    # lb_minimax.tex, "Pruning in the branch": below "1 finishes" at sigma_3, task 3 starts at 7.4 or 8.4
    # and task 4 completes at most at 6: every pair of the leaf is pruned by the order.
    _, _, _, log = example
    root = log.child(None, None)
    sigma1 = log.child(root, (2, 4))
    sigma2 = log.child(log.child(sigma1, 2), 5.4)
    sigma3 = log.child(sigma2, (1,))
    dur1 = log.child(sigma3, 1)
    assert log.nodes[dur1]["t"] == PRUNED
    for d1 in (2.0, 3.0):
        sched = log.child(dur1, d1)
        assert log.nodes[sched]["t"] == PRUNED
        leaf = log.leaf_below(sched)
        assert leaf["t"] == PRUNED and leaf["a"] == 4 and leaf["b"] == 3
        assert leaf["pruned_order"] > 0


# ---------------------------------------------------------------------------
# Leaf (Algorithm 4) alone, on the leaf sigma_L of the document
# ---------------------------------------------------------------------------

def test_leaf_sigma_L_table():
    # lb_minimax.tex, table of the leaf sigma_L: G_rem = 1.0, s_1 = s_3 = 5.4, tau = 5.4.
    D = {1: [2.0, 3.0], 2: [3.0, 4.0, 4.8, 5.4, 6.0], 3: [3.0, 4.0, 4.8, 5.0], 4: [4.0, 5.0, 5.4, 6.0]}
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D, log)
    t = tree.leaf((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 5.4, 3: 5.4}, {2: 5.4, 4: 5.4}, 1.0, None)
    assert close(t, 10.4)
    (row,) = log.leaves.values()
    assert row["best_pair"] == (2.0, 5.0)
    assert (row["pairs"], row["pruned_budget"], row["pruned_order"]) == (8, 3, 0)
