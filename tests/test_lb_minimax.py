"""Tests of src/lb_minimax.py (v3: alpha-beta; Leaf with one loop over D_rem_a, d_last from the remaining budget;
filtering of the remaining durations D_rem) against the worked example (n = 4, Gamma = 2.5), and t_0 between t_0 of
v1 and t_0 of UB."""

import pytest

from utils import make_env
from instance import generate_instance
from ub_minimax import solve_ub
from lb_minimax import collect_values, solve_lb, solve_lb_tree, LowerBoundTree, PRUNED, INF, EPS

# Worked example instance (the same as in the UB tests)
D0 = {1: 2, 2: 3, 3: 3, 4: 4}
D_BAR = {1: 1, 2: 3, 3: 2, 4: 2}
GAMMA = 2.5
# Its duration sets D_i, as written in the worked example (exact decimal values). The tree tests use these values:
# the LP of UB returns e.g. 5.3999999999999995 for 5.4, and with it ties in the exact alpha-beta comparison
# (10.399999999999999 vs 10.4) fall differently, so the counters would differ slightly from the worked example.
D_EXAMPLE = {1: [2.0, 3.0], 2: [3.0, 4.0, 4.8, 5.4, 6.0], 3: [3.0, 4.0, 4.8, 5.0], 4: [4.0, 5.0, 5.4, 6.0]}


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

    def leaf(self, leaf_id, parent_id, S, F, a, last, t, best_pair, values):
        self.leaves[leaf_id] = {"parent": parent_id, "S": S, "F": F, "a": a, "last": last, "t": t,
                                "best_pair": best_pair, "values": values}

    def pruned(self, node_id, task, delta, reason):
        self.pruned_rows.append((node_id, task, delta, reason))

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
    t0, stats = solve_lb_tree(D0, D_BAR, GAMMA, D_EXAMPLE, log)
    return t0, stats, log


# ---------------------------------------------------------------------------
# Algorithm 1: CollectValues
# ---------------------------------------------------------------------------

def test_collect_values():
    # Worked example, table of D_i.
    D = collect_values(make_env(), D0, D_BAR, GAMMA)
    for i in D_EXAMPLE:
        assert len(D[i]) == len(D_EXAMPLE[i])
        assert all(close(x, y) for x, y in zip(D[i], D_EXAMPLE[i]))


def test_solve_lb_root_value():
    # The whole algorithm (CollectValues + tree) on the example: t_0 = 10.4.
    t0, _, _ = solve_lb(make_env(), D0, D_BAR, GAMMA, RecordingLog())
    assert close(t0, 10.4)


# ---------------------------------------------------------------------------
# Algorithm 5: FilterDurations
# ---------------------------------------------------------------------------

def test_filter_durations():
    tree = LowerBoundTree(D0, D_BAR, D_EXAMPLE, RecordingLog())
    # Task 2 completes with d_2 = 5.4 (u_2 = 0.8): task 4 (s_4 = 0) must complete at or after 5.4, u_4 <= 1.7.
    assert tree.filter_durations(4, [4.0, 5.0, 5.4, 6.0], 0.0, 5.4, 2.5 - 0.8) == [5.4, 6.0]
    # Then task 1 completes at 7.4: no value of {5.4, 6} lets task 4 complete that late.
    assert tree.filter_durations(4, [5.4, 6.0], 0.0, 7.4, 1.7) == []
    # Task 4 completes with d_4 = 6 (u_4 = 1): budget 0.7 left, d_1 = 3 (u_1 = 1) is removed.
    assert tree.filter_durations(1, [2.0, 3.0], 5.4, 6.0, 0.7) == [2.0]
    # Start of a task: only the budget can remove a value (s_k = tau).
    assert tree.filter_durations(1, [2.0, 3.0], 5.4, 5.4, 1.7) == [2.0, 3.0]
    # Tolerance EPS: 2.5 - 0.8 - 0.7 = 0.9999999999999996 in floating point; u_1 = 1 is still kept.
    assert tree.filter_durations(1, [2.0, 3.0], 5.4, 5.4, 2.5 - 0.8 - 0.7) == [2.0, 3.0]


# ---------------------------------------------------------------------------
# The whole tree on the worked example
# ---------------------------------------------------------------------------

def test_example_root_value_and_counts(example):
    # Worked example, "Size of the tree and counters" (with alpha-beta): t_0 = 10.4; 140 scheduler, 50 adversary,
    # 85 duration nodes, 115 leaves, 334 values delta_a evaluated, 105 values delta pruned by the filtering, no leaf
    # and no start pruned; cutoffs (skipped): scheduler 4 (4), adversary 15 (15), duration 18 (27), leaf 7 (11).
    t0, stats, _ = example
    assert close(t0, 10.4)
    assert (stats["scheduler_nodes"], stats["adversary_nodes"], stats["duration_nodes"]) == (140, 50, 85)
    assert stats["leaves"] == 115
    assert stats["leaf_values"] == 334
    assert stats["duration_pruned_filter"] == 105
    assert stats["start_pruned_filter"] == 0
    assert (stats["scheduler_cutoffs"], stats["scheduler_skipped"]) == (4, 4)
    assert (stats["adversary_cutoffs"], stats["adversary_skipped"]) == (15, 15)
    assert (stats["duration_cutoffs"], stats["duration_skipped"]) == (18, 27)
    assert (stats["leaf_cutoffs"], stats["leaf_skipped_values"]) == (7, 11)


def test_example_branch(example):
    # Worked example, "Step by step" and "Backing up the values (bottom-up)". At the root, {3,4} returns 10.8, a
    # bound (exact value 11.0). At sigma_3, f = 4, d_4 = 6 gives 10.4: budget 0.7 left, D_rem_1 = {2}, task 3
    # receives u_3 = 0.7, d_3 = 4.4, completes at 6 + 4.4 = 10.4.
    _, _, log = example
    # Step 1: root sigma_0
    root = log.child(None, None)
    r = values(log.nodes[root]["children"])
    assert close(r[(2, 4)], 10.4) and close(r[(2, 3)], 10.8)
    for pair in [(1, 2), (1, 3), (1, 4)]:
        assert close(r[pair], 11.0)
    assert close(r[(3, 4)], 10.8)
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
    # Step 6: sigma_3, N^d, f = 4: only 5.4 and 6 are tried (4 and 5 were removed from D_rem_4 when d_2 = 5.4)
    dur4 = log.child(sigma3, 4)
    v = values(log.nodes[dur4]["children"])
    assert set(v) == {5.4, 6.0}
    assert close(v[5.4], 10.4) and close(v[6.0], 10.4)
    assert [row for row in log.pruned_rows if row[0] == dur4] == []
    # Step 7: sigma_4 = ([2,4,1],[2,4]), D, the last task 3 starts (forced)
    sigma4 = log.child(dur4, 5.4)
    v = values(log.nodes[sigma4]["children"])
    assert list(v) == [(3,)] and close(v[(3,)], 10.4)
    # Step 8: the leaf sigma_L = ([2,4,1,3],[2,4])
    leaf = log.leaf_below(sigma4)
    assert leaf["S"] == (2, 4, 1, 3) and leaf["F"] == (2, 4)
    assert leaf["a"] == 1 and leaf["last"] == 3
    assert close(leaf["t"], 10.4)
    assert close(leaf["best_pair"][0], 2.0) and close(leaf["best_pair"][1], 5.0)
    assert leaf["values"] == 2


def test_example_1_finishes_pruned_by_filtering(example):
    # Worked example, "Filtering in the branch": at sigma_3, "1 finishes" with d_1 = 2 or 3 (completion 7.4 or 8.4)
    # leaves task 4 (s_4 = 0, D_rem_4 = {5.4, 6}) no duration: both values are pruned in Duration, no node is opened.
    _, _, log = example
    root = log.child(None, None)
    sigma2 = log.child(log.child(log.child(root, (2, 4)), 2), 5.4)
    sigma3 = log.child(sigma2, (1,))
    dur1 = log.child(sigma3, 1)
    assert log.nodes[dur1]["t"] == PRUNED
    assert log.nodes[dur1]["children"] == []
    assert [(task, delta, reason) for node_id, task, delta, reason in log.pruned_rows if node_id == dur1] == \
        [(1, 2.0, "filter"), (1, 3.0, "filter")]


# ---------------------------------------------------------------------------
# Leaf (Algorithm 4) alone
# ---------------------------------------------------------------------------

def test_leaf_sigma_L_table():
    # Worked example, table of the leaf sigma_L: G_rem = 1.0, s_1 = s_3 = 5.4, D_rem_1 = {2, 3};
    # d_1 = 2: u_3 = 1, d_3 = 5, makespan 10.4; d_1 = 3: u_3 = 0, d_3 = 3, makespan 8.4.
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D_EXAMPLE, log)
    t = tree.leaf((2, 4, 1, 3), (2, 4), {2: 0.0, 4: 0.0, 1: 5.4, 3: 5.4}, {2: 5.4, 4: 5.4}, 1.0,
                  1, [2.0, 3.0], -INF, INF, None)
    assert close(t, 10.4)
    (row,) = log.leaves.values()
    assert row["a"] == 1 and row["last"] == 3
    assert close(row["best_pair"][0], 2.0) and close(row["best_pair"][1], 5.0)
    assert row["values"] == 2


# ---------------------------------------------------------------------------
# Alpha-beta: the cutoffs of the worked example
# ---------------------------------------------------------------------------

def test_example_cutoff_at_d2_6(example):
    # Worked example, "A branch with a cutoff": d_2 = 6 receives (10.4, 10.8); "start 1" returns 10, so
    # beta = 10 <= alpha = 10.4 and "start 3" is not visited (not in the children list).
    _, _, log = example
    root = log.child(None, None)
    dur2 = log.child(log.child(root, (2, 4)), 2)
    d6 = log.child(dur2, 6.0)
    children = log.nodes[d6]["children"]
    assert [c for c, _ in children] == [(1,)]
    assert close(children[0][1], 10.0) and close(log.nodes[d6]["t"], 10.0)


def test_example_cutoffs_at_root(example):
    # Worked example, table "The root": {1,3}, {1,4}, {3,4} visit only their first child ("1 finishes",
    # "1 finishes", "3 finishes"); {1,2}, {2,3}, {2,4} visit both.
    _, _, log = example
    root = log.child(None, None)
    visited = {pair: [c for c, _ in log.nodes[log.child(root, pair)]["children"]]
               for pair in [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]}
    assert visited == {(1, 2): [1, 2], (1, 3): [1], (1, 4): [1], (2, 3): [2, 3], (2, 4): [2, 4], (3, 4): [3]}


def test_leaf_cutoff():
    # Worked example, "A cutoff in a leaf": {2,4}, 4 finishes, d_4 = 5, start 1, 2 finishes, d_2 = 6, start 3.
    # a = 1 (s_1 = 5), last = 3 (s_3 = 6), G_rem = 2.5 - 0.5 - 1 = 1, D_rem_1 = {2, 3}, window (10.4, 10.8):
    # d_1 = 2: u_3 = 1, d_3 = 5, makespan 6 + 5 = 11; alpha = 11 >= beta, d_1 = 3 is skipped.
    log = RecordingLog()
    tree = LowerBoundTree(D0, D_BAR, D_EXAMPLE, log)
    t = tree.leaf((2, 4, 1, 3), (4, 2), {2: 0.0, 4: 0.0, 1: 5.0, 3: 6.0}, {4: 5.0, 2: 6.0}, 2.5 - 0.5 - 1.0,
                  1, [2.0, 3.0], 10.4, 10.8, None)
    assert close(t, 11.0)
    (row,) = log.leaves.values()
    assert row["values"] == 1
    assert close(row["best_pair"][0], 2.0) and close(row["best_pair"][1], 5.0)
    assert (tree.stats["leaf_cutoffs"], tree.stats["leaf_skipped_values"]) == (1, 1)


# t_0 of v1 (alpha-beta, Leaf over all pairs of D_a x D_b), n = 4, {Gamma: {seed: t_0}}; recorded with v0 (the tree
# without alpha-beta), and v1 gave exactly the same values.
V1_T0_N4 = {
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


def test_t0_between_v1_and_ub_n4():
    # Since v2 the last task receives the remaining budget instead of the largest fitting value of D_last, so at
    # every leaf the value is >= v1, and its scenarios are still in U, so t_0 <= t_0 of UB. The filtering (v3)
    # removes only infeasible durations and does not change t_0. Checked with tolerance EPS for n = 4, every Gamma,
    # seeds 0..19.
    env = make_env()
    for Gamma, by_seed in V1_T0_N4.items():
        for seed, t0_v1 in by_seed.items():
            d0, d_bar = generate_instance(4, seed)
            t0, _, _ = solve_lb(env, d0, d_bar, Gamma, _NoLog())
            t0_ub, _ = solve_ub(env, d0, d_bar, Gamma, _NoLog())
            assert t0_v1 - EPS <= t0 <= t0_ub + EPS, (Gamma, seed, t0_v1, t0, t0_ub)
