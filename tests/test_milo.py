"""Tests of src/milo.py: the tree of Table 4 / Figure 2 and the size of (P) (paper Sec. 6.1, App. C)."""

import pytest

from milo import build_tree, nonanticipativity_pairs, build_milo, big_M, big_M3, solve_milo
from utils import make_env

# Worked example instance (ub_minimax.tex, Sec. "Instance")
D0 = {1: 2, 2: 3, 3: 3, 4: 4}
D_BAR = {1: 1, 2: 3, 3: 2, 4: 2}
GAMMA = 2.5


def count(nodes, node_type):
    return sum(1 for node in nodes if node["type"] == node_type)


@pytest.mark.parametrize("n, D, N, L", [(4, 13, 30, 96), (5, 141, 310, 960)])
def test_tree_sizes(n, D, N, L):
    nodes = build_tree(n)
    assert (count(nodes, "D"), count(nodes, "N"), count(nodes, "L")) == (D, N, L)


@pytest.mark.parametrize("n", [4, 5])
def test_tree_states_match_table_4(n):
    # Table 4 (p. 25): D has (|S|,|F|) = (0,0), (k,k-1) for k = 2..n-2; N has (k,k-2) for k = 2..n-1; L has (n,n).
    expected = {"D": {(0, 0)} | {(k, k - 1) for k in range(2, n - 1)},
                "N": {(k, k - 2) for k in range(2, n)},
                "L": {(n, n)}}
    nodes = build_tree(n)
    for node_type in "DNL":
        assert {(len(x["S"]), len(x["F"])) for x in nodes if x["type"] == node_type} == expected[node_type]


def test_figure_2_children_of_last_adversary_state():
    # Figure 2 (p. 24): ([1,2,3],[1]) has the four leaves [1,3,2,4], [1,3,4,2], [1,2,3,4], [1,2,4,3].
    nodes = build_tree(4)
    (sigma,) = [x for x in nodes if x["type"] == "N" and x["S"] == (1, 2, 3) and x["F"] == (1,)]
    leaves = {nodes[c]["F"] for c in sigma["children"]}
    assert leaves == {(1, 3, 2, 4), (1, 3, 4, 2), (1, 2, 3, 4), (1, 2, 4, 3)}
    assert all(nodes[c]["S"] == (1, 2, 3, 4) for c in sigma["children"])


def test_nonanticipativity_example_page_25():
    # p. 25: leaves ([1,2,3,4],[1,3,2,4]) and ([1,2,3,4],[1,3,4,2]) must share d_1 (F of A = [1]).
    nodes = build_tree(4)
    leaf_id = {x["F"]: x["id"] for x in nodes if x["type"] == "L" and x["S"] == (1, 2, 3, 4)}
    a, b = leaf_id[(1, 3, 2, 4)], leaf_id[(1, 3, 4, 2)]
    triples = [(s, t, F) for (s, t, F) in nonanticipativity_pairs(nodes) if {s, t} == {a, b}]
    assert len(triples) == 1
    assert triples[0][2] == (1,)


def test_number_of_binaries():
    # w: one per child of every N state = |D| + |L| - 1 (App. C, p. 45); z: one per leaf.
    nodes = build_tree(4)
    model, var, _ = build_milo(make_env(), D0, D_BAR, GAMMA, nodes, big_M(D0, D_BAR), big_M3(big_M(D0, D_BAR)))
    model.update()
    assert len(var["w"]) == count(nodes, "D") + count(nodes, "L") - 1
    assert model.NumBinVars == len(var["w"]) + count(nodes, "L")


class _NoLog:
    def node(self, *args):
        pass

    def leaf(self, *args):
        pass


def test_worked_example_value_with_M3():
    # I1: with M3 = 2M in (3), the worked example gives t_0 = 10.4 (= the UB of ub_minimax.tex).
    # With M3 = M (paper as written) it gave 5.0, below the nominal makespan.
    t0, stats = solve_milo(make_env(), D0, D_BAR, GAMMA, _NoLog())
    assert abs(t0 - 10.4) < 1e-6
    assert stats["M3"] == 2 * stats["M"]
