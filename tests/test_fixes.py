"""
Unit tests validating the fixes applied in branch fixes/python311-optimizations.

Each test is labelled with the fix number it covers.
"""
import sys
import random
from unittest.mock import MagicMock
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Stub heavy optional dependencies so tests run without gensim installed
# ---------------------------------------------------------------------------
for _mod in ('gensim', 'gensim.models', 'gensim.models.word2vec'):
    sys.modules.setdefault(_mod, MagicMock())

# ---------------------------------------------------------------------------
# Fix 3 — --OPT flags: action='store_true' instead of type=bool
# ---------------------------------------------------------------------------

class TestOptFlags:
    """--OPT1/2/3 must default to False and be set only when the flag is present."""

    def _parse(self, extra_args, monkeypatch):
        monkeypatch.setattr(sys, 'argv', ['main.py', '--input', 'x', '--output', 'y'] + extra_args)
        import importlib, main
        importlib.reload(main)           # reload so module-level state is fresh
        return main.parse_args()

    def test_defaults_are_false(self, monkeypatch):
        args = self._parse([], monkeypatch)
        assert args.OPT1 is False
        assert args.OPT2 is False
        assert args.OPT3 is False

    def test_opt1_enabled(self, monkeypatch):
        args = self._parse(['--OPT1'], monkeypatch)
        assert args.OPT1 is True
        assert args.OPT2 is False

    def test_opt2_opt3_enabled(self, monkeypatch):
        args = self._parse(['--OPT2', '--OPT3'], monkeypatch)
        assert args.OPT2 is True
        assert args.OPT3 is True
        assert args.OPT1 is False

    def test_old_broken_usage_raises(self, monkeypatch):
        """With action='store_true', passing a value is an error."""
        with pytest.raises(SystemExit):
            self._parse(['--OPT1', 'False'], monkeypatch)


# ---------------------------------------------------------------------------
# Fix 7 — vetor_marcacao: list → set  (BFS memory)
# ---------------------------------------------------------------------------

from algorithms_distances import getDegreeLists, getCompactDegreeLists


def _star_graph(center, leaves):
    """Undirected star graph as adjacency dict."""
    g = {center: list(leaves)}
    for l in leaves:
        g[l] = [center]
    return g


class TestGetDegreeLists:
    """BFS degree-list extraction — correctness and non-contiguous node IDs."""

    def test_star_layer0(self):
        # Node 0 is the center connected to nodes 1-4
        g = _star_graph(0, [1, 2, 3, 4])
        result = getDegreeLists(g, root=0, calcUntilLayer=None)
        # Layer 0: just the root, degree 4
        assert 0 in result
        assert result[0].tolist() == [4.0]

    def test_star_layer1(self):
        g = _star_graph(0, [1, 2, 3, 4])
        result = getDegreeLists(g, root=0, calcUntilLayer=None)
        # Layer 1: 4 leaf nodes each with degree 1
        assert 1 in result
        assert sorted(result[1].tolist()) == [1.0, 1.0, 1.0, 1.0]

    def test_calcuntillayer_limits_depth(self):
        g = _star_graph(0, [1, 2, 3])
        result = getDegreeLists(g, root=0, calcUntilLayer=0)
        assert 0 in result
        assert 1 not in result          # depth limited to layer 0

    def test_non_contiguous_node_ids(self):
        """Old code allocated list of size max_id+1; this would require ~800 MB
        for ids {0, 99999}.  With set-based visited it's O(n)."""
        g = {0: [99999], 99999: [0]}
        result = getDegreeLists(g, root=0, calcUntilLayer=None)
        assert 0 in result
        assert result[0].tolist() == [1.0]   # root degree = 1

    def test_chain_graph(self):
        # 0 — 1 — 2 — 3
        g = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}
        result = getDegreeLists(g, root=0, calcUntilLayer=None)
        assert 0 in result
        # layer 0: node 0 has degree 1
        assert result[0].tolist() == [1.0]
        # layer 1: node 1 has degree 2
        assert result[1].tolist() == [2.0]


class TestGetCompactDegreeLists:
    """Compact (degree, frequency) variant."""

    def test_star_layer0(self):
        g = _star_graph(0, [1, 2, 3])
        result = getCompactDegreeLists(g, root=0, maxDegree=3, calcUntilLayer=None)
        assert 0 in result
        # Layer 0: degree=3 appears once → [(3, 1)]
        assert result[0].tolist() == [[3, 1]]

    def test_star_layer1(self):
        g = _star_graph(0, [1, 2, 3])
        result = getCompactDegreeLists(g, root=0, maxDegree=3, calcUntilLayer=None)
        assert 1 in result
        # Layer 1: degree=1 appears 3 times → [(1, 3)]
        assert result[1].tolist() == [[1, 3]]

    def test_non_contiguous_node_ids(self):
        g = {0: [50000], 50000: [0]}
        result = getCompactDegreeLists(g, root=0, maxDegree=1, calcUntilLayer=None)
        assert 0 in result


# ---------------------------------------------------------------------------
# Fix 4 + 5 — deterministic walk ordering and RNG seeding
# ---------------------------------------------------------------------------

from algorithms_distances import alias_setup
from algorithms import alias_draw, exec_ramdom_walks_for_chunck


def _minimal_walk_inputs(n_nodes=3, n_layers=1):
    """Build the minimal graph/alias structures needed for random walk tests."""
    # Complete graph on n_nodes nodes, single layer
    graphs = {}
    alias_j = {}
    alias_q = {}
    amount_neighbours = {}

    for layer in range(n_layers):
        graphs[layer] = {}
        alias_j[layer] = {}
        alias_q[layer] = {}
        amount_neighbours[layer] = {}

        for v in range(n_nodes):
            neighbors = [u for u in range(n_nodes) if u != v]
            graphs[layer][v] = neighbors
            probs = [1.0 / len(neighbors)] * len(neighbors)
            J, q = alias_setup(probs)
            alias_j[layer][v] = J
            alias_q[layer][v] = q
            amount_neighbours[layer][v] = len(neighbors)

    return graphs, alias_j, alias_q, amount_neighbours


class TestRandomWalkSeeding:
    """Same seed must produce identical walks (Fix 5)."""

    def test_same_seed_same_walks(self):
        graphs, aj, aq, an = _minimal_walk_inputs(n_nodes=4)
        vertices = [0, 1, 2, 3]
        walk1 = exec_ramdom_walks_for_chunck(vertices, graphs, aj, aq, walk_length=10, amount_neighbours=an, seed=42)
        walk2 = exec_ramdom_walks_for_chunck(vertices, graphs, aj, aq, walk_length=10, amount_neighbours=an, seed=42)
        assert [list(w) for w in walk1] == [list(w) for w in walk2]

    def test_different_seed_different_walks(self):
        graphs, aj, aq, an = _minimal_walk_inputs(n_nodes=4)
        vertices = [0, 1, 2, 3]
        walk1 = exec_ramdom_walks_for_chunck(vertices, graphs, aj, aq, walk_length=20, amount_neighbours=an, seed=0)
        walk2 = exec_ramdom_walks_for_chunck(vertices, graphs, aj, aq, walk_length=20, amount_neighbours=an, seed=99)
        # With different seeds walks should differ (with overwhelming probability)
        assert [list(w) for w in walk1] != [list(w) for w in walk2]

    def test_walk_length_respected(self):
        graphs, aj, aq, an = _minimal_walk_inputs(n_nodes=3)
        walks = exec_ramdom_walks_for_chunck([0], graphs, aj, aq, walk_length=15, amount_neighbours=an, seed=1)
        assert len(walks[0]) == 15

    def test_walk_stays_in_graph(self):
        graphs, aj, aq, an = _minimal_walk_inputs(n_nodes=5)
        walks = exec_ramdom_walks_for_chunck([0, 1, 2, 3, 4], graphs, aj, aq, walk_length=30, amount_neighbours=an, seed=7)
        node_set = set(range(5))
        for walk in walks:
            assert all(v in node_set for v in walk)


# ---------------------------------------------------------------------------
# Pure utility functions
# ---------------------------------------------------------------------------

from algorithms_distances import cost, cost_min, cost_max
from algorithms import prob_moveup
from utils import partition


class TestCostFunctions:
    """Fix 7 also exercises the distance functions used inside BFS loops."""

    def test_cost_equal_values(self):
        # cost(a, a) = (a+eps)/(a+eps) - 1 = 0
        assert cost(5, 5) == pytest.approx(0.0)

    def test_cost_symmetric(self):
        assert cost(2, 7) == pytest.approx(cost(7, 2))

    def test_cost_positive(self):
        assert cost(1, 3) > 0

    def test_cost_min_and_max_are_symmetric(self):
        a, b = (3, 2), (1, 4)
        assert cost_min(a, b) == pytest.approx(cost_min(b, a))
        assert cost_max(a, b) == pytest.approx(cost_max(b, a))


class TestProbMoveup:
    def test_range(self):
        for n in [0, 1, 5, 50, 1000]:
            p = prob_moveup(n)
            assert 0.0 < p < 1.0

    def test_monotone(self):
        # More neighbours → higher probability to move up
        assert prob_moveup(10) > prob_moveup(1)


class TestPartition:
    def test_even(self):
        parts = partition(list(range(10)), 5)
        assert len(parts) == 5
        assert all(len(p) == 2 for p in parts)

    def test_uneven(self):
        parts = partition(list(range(7)), 3)
        assert len(parts) == 3
        assert sum(len(p) for p in parts) == 7

    def test_single_part(self):
        lst = list(range(5))
        parts = partition(lst, 1)
        assert len(parts) == 1
        assert parts[0] == lst

    def test_more_parts_than_elements(self):
        parts = partition([1, 2], 5)
        assert sum(len(p) for p in parts) == 2


class TestAliasMethod:
    """alias_setup + alias_draw must sample from the correct distribution."""

    def test_uniform_distribution(self):
        probs = [0.25, 0.25, 0.25, 0.25]
        J, q = alias_setup(probs)
        np.random.seed(0)
        samples = [alias_draw(J, q) for _ in range(20000)]
        counts = np.bincount(samples, minlength=4)
        # Each bucket should hold ~5000 ± 10 %
        assert all(4000 < c < 6000 for c in counts)

    def test_deterministic_single_outcome(self):
        probs = [1.0]
        J, q = alias_setup(probs)
        for _ in range(100):
            assert alias_draw(J, q) == 0

    def test_skewed_distribution(self):
        probs = [0.9, 0.1]
        J, q = alias_setup(probs)
        np.random.seed(1)
        samples = [alias_draw(J, q) for _ in range(10000)]
        counts = np.bincount(samples, minlength=2)
        # outcome 0 should appear ~90 % of the time
        assert counts[0] > counts[1] * 5
