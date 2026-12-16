"""Tests of src/lb_minimax.py (alpha-beta; leaf_mode all_pairs / two_pointers) against a worked example (n = 4)
and the values of v0."""

import pytest

from utils import make_env
from instance import generate_instance
from lb_minimax import collect_values, solve_lb, LowerBoundTree, PRUNED, INF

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
    t0, stats, D = solve_lb(make_env(), D0, D_BAR, GAMMA, "all_pairs", log)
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
    # Worked example with alpha-beta, table "Size of the tree and counters": t_0 = 10.4 (as in v0);
    # 284 scheduler, 61 adversary, 107 duration nodes, 253 leaves, 2715 pairs (v0: 558, 96, 192, 512, 5968);
    # cutoffs (skipped): scheduler 5 (5), adversary 15 (15), duration 17 (26), leaf 17 (81 pairs).
    t0, stats, _, _ = example
    assert close(t0, 10.4)
    assert (stats["scheduler_nodes"], stats["adversary_nodes"], stats["duration_nodes"]) == (284, 61, 107)
    assert stats["leaves"] == 253
    assert stats["pairs"] == 2715
    assert (stats["scheduler_cutoffs"], stats["scheduler_skipped"]) == (5, 5)
    assert (stats["adversary_cutoffs"], stats["adversary_skipped"]) == (15, 15)
    assert (stats["duration_cutoffs"], stats["duration_skipped"]) == (17, 26)
    assert (stats["leaf_cutoffs"], stats["leaf_skipped_pairs"]) == (17, 81)


def test_example_branch(example):
    # Worked example, "Step by step" and "Backing up the values (bottom-up)". With alpha-beta the values on
    # this (optimal) branch are the v0 values; at the root, {3,4} returns 10.4, a bound (v0: 11.0).
    _, _, _, log = example
    # Step 1: root sigma_0
    root = log.child(None, None)
    r = values(log.nodes[root]["children"])
    assert close(r[(2, 4)], 10.4) and close(r[(2, 3)], 10.8)
    for pair in [(1, 2), (1, 3), (1, 4)]:
        assert close(r[pair], 11.0)
    assert close(r[(3, 4)], 10.4)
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
    tree = LowerBoundTree(D0, D_BAR, D, "all_pairs", log)
    t = tree.leaf((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 5.4, 3: 5.4}, {2: 5.4, 4: 5.4}, 1.0, -INF, INF, None)
    assert close(t, 10.4)
    (row,) = log.leaves.values()
    assert row["best_pair"] == (2.0, 5.0)
    assert (row["pairs"], row["pruned_budget"], row["pruned_order"]) == (8, 3, 0)


# ---------------------------------------------------------------------------
# Alpha-beta (v1): the cutoffs of the worked example, and t_0 equal to v0
# ---------------------------------------------------------------------------

def test_example_cutoff_at_d2_6(example):
    # Worked example, "A branch with a cutoff": d_2 = 6 receives (10.4, 10.8); "start 1" returns 10, so
    # beta = 10 <= alpha = 10.4 and "start 3" is not visited (not in the children list).
    _, _, _, log = example
    root = log.child(None, None)
    dur2 = log.child(log.child(root, (2, 4)), 2)
    d6 = log.child(dur2, 6.0)
    children = log.nodes[d6]["children"]
    assert [c for c, _ in children] == [(1,)]
    assert close(children[0][1], 10.0) and close(log.nodes[d6]["t"], 10.0)


def test_example_cutoffs_at_root(example):
    # Worked example, table "The root": {1,3}, {1,4}, {3,4} visit only their first child ("1 finishes",
    # "1 finishes", "3 finishes"); {1,2}, {2,3}, {2,4} visit both.
    _, _, _, log = example
    root = log.child(None, None)
    visited = {pair: [c for c, _ in log.nodes[log.child(root, pair)]["children"]]
               for pair in [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]}
    assert visited == {(1, 2): [1, 2], (1, 3): [1], (1, 4): [1], (2, 3): [2, 3], (2, 4): [2, 4], (3, 4): [3]}


def test_leaf_cutoff():
    # Worked example, "A cutoff in a leaf": {2,4}, d_2 = 4.8, start 1, 4 finishes, d_4 = 6, start 3.
    # tau = 6, a = 1 (s_1 = 4.8), b = 3 (s_3 = 6), G_rem = 2.5 - 0.6 - 1 = 0.9, window (10.4, 10.8):
    # pairs (2,3), (2,4), (2,4.8) give 9, 10, 10.8; alpha = 10.8 >= beta, the other 5 pairs are skipped.
    D = {1: [2.0, 3.0], 2: [3.0, 4.0, 4.8, 5.4, 6.0], 3: [3.0, 4.0, 4.8, 5.0], 4: [4.0, 5.0, 5.4, 6.0]}
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D, "all_pairs", log)
    t = tree.leaf((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 4.8, 3: 6.0}, {2: 4.8, 4: 6.0},
                  2.5 - 0.6 - 1.0, 10.4, 10.8, None)
    assert close(t, 10.8)
    (row,) = log.leaves.values()
    assert row["pairs"] == 3 and row["best_pair"] == (2.0, 4.8)
    assert (tree.stats["leaf_cutoffs"], tree.stats["leaf_skipped_pairs"]) == (1, 5)


# ---------------------------------------------------------------------------
# LeafTwoPointers (Algorithm 5, v2) alone, on the same two leaves
# ---------------------------------------------------------------------------

def test_leaf_two_pointers_sigma_L_table():
    # lb_minimax.tex, "The same leaf with two pointers": value 10.4 at (2, 5); 2 pairs, 3 pointer moves.
    D = {1: [2.0, 3.0], 2: [3.0, 4.0, 4.8, 5.4, 6.0], 3: [3.0, 4.0, 4.8, 5.0], 4: [4.0, 5.0, 5.4, 6.0]}
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D, "two_pointers", log)
    t = tree.leaf_two_pointers((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 5.4, 3: 5.4}, {2: 5.4, 4: 5.4}, 1.0,
                               -INF, INF, None)
    assert close(t, 10.4)
    (row,) = log.leaves.values()
    assert row["best_pair"] == (2.0, 5.0)
    assert (row["pairs"], row["pruned_budget"], row["pruned_order"]) == (2, 0, 0)
    assert tree.stats["pointer_moves"] == 3


def test_leaf_two_pointers_cutoff():
    # The leaf of test_leaf_cutoff, window (10.4, 10.8): delta_1 = 2 with the pointer at d_3 = 4.8 (one move)
    # gives 10.8 >= beta; delta_1 = 3 is skipped.
    D = {1: [2.0, 3.0], 2: [3.0, 4.0, 4.8, 5.4, 6.0], 3: [3.0, 4.0, 4.8, 5.0], 4: [4.0, 5.0, 5.4, 6.0]}
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D, "two_pointers", log)
    t = tree.leaf_two_pointers((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 4.8, 3: 6.0}, {2: 4.8, 4: 6.0},
                               2.5 - 0.6 - 1.0, 10.4, 10.8, None)
    assert close(t, 10.8)
    (row,) = log.leaves.values()
    assert row["pairs"] == 1 and row["best_pair"] == (2.0, 4.8)
    assert tree.stats["pointer_moves"] == 1
    assert (tree.stats["leaf_cutoffs"], tree.stats["leaf_skipped_pairs"]) == (1, 1)


# t_0 of v0 (the tree without alpha-beta), n = 4, recorded before alpha-beta was added: {Gamma: {seed: t_0}}.
V0_T0_N4 = {
    0.0: {0: 1.3102272059107631, 1: 2.974895036491251, 2: 1.6470289071291326, 3: 1.8851549014650404, 4: 2.9633289509347858, 5: 2.708624121096292, 6: 1.874726920442035, 7: 2.861484198014735, 8: 2.68137659546454, 9: 2.8232962426463075, 10: 2.300039282150892, 11: 1.397355995391074, 12: 1.8988305914329067, 13: 3.3660192360611623, 14: 3.1140729864952164, 15: 2.170585238940217, 16: 1.679765022259744, 17: 2.111490979537316, 18: 1.7202652348440317, 19: 1.859151755151737},
    1.0: {0: 5.395251377992098, 1: 5.163350867527792, 2: 4.337079753864628, 3: 4.069772844782241, 4: 5.984178955075093, 5: 4.014069081848886, 6: 6.060992719710378, 7: 6.185118104283877, 8: 5.083740232862024, 9: 6.8119594502705905, 10: 5.405118885640854, 11: 5.696861951142028, 12: 3.8448928702121914, 13: 6.462757102556623, 14: 6.402752395286159, 15: 4.382700333128235, 16: 5.0461938503104085, 17: 4.001075577780648, 18: 5.710560426048401, 19: 5.478259518724915},
    1.5: {0: 5.865747151546797, 1: 6.1008991600625375, 2: 4.770113773965583, 3: 4.069772844782241, 4: 5.984178955075093, 5: 4.523608767254313, 6: 6.060992719710378, 7: 6.431622598937821, 8: 6.179543113646945, 9: 8.242884514589015, 10: 6.574197113360955, 11: 5.696861951142028, 12: 4.25491451556657, 13: 6.462757102556623, 14: 7.440371960132369, 15: 5.188084898750604, 16: 5.929059884455761, 17: 4.761322094395556, 18: 6.0247462581659965, 19: 5.478259518724915},
    2.0: {0: 6.94450691843151, 1: 6.81462501442836, 2: 5.479141852307802, 3: 4.446361358558695, 4: 6.679778069726766, 5: 4.8898541139251215, 6: 6.900171090699751, 7: 7.488262886018085, 8: 6.800321227022087, 9: 9.260855215371679, 10: 7.527713650665445, 11: 5.696861951142028, 12: 4.808394859952304, 13: 7.06055440314643, 14: 8.37017854999634, 15: 5.980464173909178, 16: 7.012730909154149, 17: 5.349824426979814, 18: 6.9301499781237865, 19: 6.102049691411455},
    2.5: {0: 8.023266685316223, 1: 7.528350868794184, 2: 5.98949948205598, 3: 4.861090519935296, 4: 7.55196133874061, 5: 5.071984334760179, 6: 7.907733228923989, 7: 7.8021579363355045, 8: 7.610564246574005, 9: 10.408943418809812, 10: 8.481230187969937, 11: 5.696861951142028, 12: 5.259396649680943, 13: 7.116999749530865, 14: 9.299985139860308, 15: 6.388765469381992, 16: 8.096401933852537, 17: 6.003864452646239, 18: 7.8304664691859385, 19: 7.043711957297909},
    3.0: {0: 8.991032741137989, 1: 8.087690340754552, 2: 6.305299798930895, 3: 4.861090519935296, 4: 7.984156791159067, 5: 5.174403269324402, 6: 8.158135403503596, 7: 7.865057932521163, 8: 8.03491200428622, 9: 11.406994427557118, 10: 9.137345751820227, 11: 5.696861951142028, 12: 5.519506449049686, 13: 7.172395882016797, 14: 10.19186441276007, 15: 6.783694061083208, 16: 8.986975202246153, 17: 6.291319778215497, 18: 8.670064377200632, 19: 7.590510797235307},
}


class _NoLog:
    def node(self, *args):
        pass

    def leaf(self, *args):
        pass

    def pruned(self, *args):
        pass


@pytest.mark.parametrize("leaf_mode", ["all_pairs", "two_pointers"])
def test_t0_equals_v0_n4(leaf_mode):
    # Alpha-beta and the two-pointer leaf must not change t_0: exact equality with v0 for n = 4, every Gamma,
    # seeds 0..19.
    env = make_env()
    for Gamma, by_seed in V0_T0_N4.items():
        for seed, t0_v0 in by_seed.items():
            d0, d_bar = generate_instance(4, seed)
            t0, _, _ = solve_lb(env, d0, d_bar, Gamma, leaf_mode, _NoLog())
            assert t0 == t0_v0, (Gamma, seed, t0, t0_v0)


# ---------------------------------------------------------------------------
# Leaf (Algorithm 4) and LeafTwoPointers (Algorithm 5) give the same value at every leaf
# ---------------------------------------------------------------------------

class _CompareTree(LowerBoundTree):
    """At every leaf reached by the tree, evaluates both leaf functions with the full window (-inf, +inf) and
    records the two values; then continues as LeafTwoPointers with the window of the node. The full window is
    used for the comparison because after a cutoff the value of a leaf is only a bound, which may differ."""

    def __init__(self, *args):
        super().__init__(*args)
        self.compared = []  # (t of Leaf, t of LeafTwoPointers) of every leaf

    def leaf_two_pointers(self, S, F, s, d, G_rem, alpha, beta, parent_id):
        t_all = LowerBoundTree.leaf(self, S, F, s, d, G_rem, -INF, INF, parent_id)
        t_two = LowerBoundTree.leaf_two_pointers(self, S, F, s, d, G_rem, -INF, INF, parent_id)
        self.compared.append((t_all, t_two))
        return LowerBoundTree.leaf_two_pointers(self, S, F, s, d, G_rem, alpha, beta, parent_id)


def test_leaf_modes_equal_at_every_leaf():
    # n = 5, seeds 0..4, Gamma = 1.5: exact equality of the two leaf values (or both PRUNED) at every leaf.
    env = make_env()
    for seed in range(5):
        d0, d_bar = generate_instance(5, seed)
        D = collect_values(env, d0, d_bar, 1.5)
        tree = _CompareTree(d0, d_bar, D, "two_pointers", _NoLog())
        tree.scheduler((), (), {}, {}, 1.5, -INF, INF, None, None)
        assert len(tree.compared) > 0
        for t_all, t_two in tree.compared:
            assert t_all == t_two, (seed, t_all, t_two)
