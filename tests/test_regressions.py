"""Regression tests for sparse labels, numeric stability and bounded walks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import algorithms as walks
import algorithms_distances as distances
import graph
import utils


@pytest.mark.parametrize('compact', [False, True])
def test_bfs_sparse_signed_labels(compact):
    adjacency = {-10: [10**12], 10**12: [-10, 5], 5: [10**12], 7: []}
    if compact:
        result = distances.getCompactDegreeLists(adjacency, -10, 2, None)
        expected = [[[1, 1]], [[2, 1]], [[1, 1]]]
    else:
        result = distances.getDegreeLists(adjacency, -10, None)
        expected = [[1], [2], [1]]
    for layer, values in enumerate(expected):
        np.testing.assert_array_equal(result[layer], values)


def test_bfs_does_not_expand_past_limit():
    class Boundary(list):
        def __iter__(self):
            raise AssertionError('Expanded beyond requested depth')
    assert len(distances.getDegreeLists({1: Boundary([2])}, 1, 0)) == 1


def test_edgelist_preserves_edges_and_directed_sinks(tmp_path):
    source = tmp_path / 'graph.txt'
    source.write_text('# comment\n\n1 2\n1\n3\n')
    assert graph.load_edgelist(source, undirected=False) == {1: [2], 2: [], 3: []}


def test_stable_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')
    monkeypatch.setattr(distances, 'isPickle', lambda name: (tmp_path / (name + '.pickle')).exists())
    utils.saveVariableOnDisk({1: [2, 3], 2: [1], 3: [1]}, 'graphs-layer-0')
    utils.saveVariableOnDisk({(1, 2): 1000., (1, 3): 1001.}, 'weights_distances-layer-0')
    distances.generate_distances_network_part3()
    weights = utils.restoreVariableFromDisk('distances_nets_weights-layer-0')
    np.testing.assert_allclose(weights[1], [1 / (1 + np.exp(-1)), 1 / (1 + np.exp(1))])
    for probabilities in weights.values():
        assert np.isfinite(probabilities).all()
        assert sum(probabilities) == pytest.approx(1)


@pytest.mark.parametrize('workers', [1, 2])
def test_walk_pipeline(tmp_path, monkeypatch, workers):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')
    state = ({0: {1: [2], 2: [1]}}, {0: {1: [0], 2: [0]}},
             {0: {1: [1.], 2: [1.]}}, {0: {1: 0, 2: 0}})
    for name, value in zip(('distances_nets_graphs', 'nets_weights_alias_method_j',
                            'nets_weights_alias_method_q', 'amount_neighbours'), state):
        utils.saveVariableOnDisk(value, name)
    walks.generate_random_walks(3, 8, workers, [1, 2, 99])
    paths = [list(map(int, line.split())) for line in Path('random_walks.txt').read_text().splitlines()]
    assert len(paths) == 9
    assert all(len(path) == 8 for path in paths)
    assert sum(path == [99] * 8 for path in paths) == 3
    for path in paths:
        if path[0] != 99:
            assert all(a != b for a, b in zip(path, path[1:]))


def test_boolean_options():
    from main import parse_bool
    assert parse_bool('False') is False
    assert parse_bool('true') is True


def test_compact_bfs_matches_expanded_degrees():
    adjacency = {0: [1, 2], 1: [0, 2], 2: [0, 1, 3], 3: [2], 4: []}
    for vertex in adjacency:
        expanded = distances.getDegreeLists(adjacency, vertex, None)
        compact = distances.getCompactDegreeLists(adjacency, vertex, 3, None)
        assert expanded.keys() == compact.keys()
        for layer in expanded:
            values = np.repeat(compact[layer][:, 0], compact[layer][:, 1])
            np.testing.assert_array_equal(expanded[layer], values)


def test_lazy_all_pairs_matches_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')
    degree_lists = {i: {0: np.array([i + 1.]), 1: np.array([1., 2.])} for i in range(4)}
    vertices = list(degree_lists)
    explicit = [[j for j in vertices if j > i] for i in vertices]
    distances.calc_distances_all(vertices, explicit, degree_lists, 1)
    distances.calc_distances_all(vertices, None, degree_lists, 2)
    assert utils.restoreVariableFromDisk('distances-1') == utils.restoreVariableFromDisk('distances-2')


@pytest.mark.parametrize('optimized', [False, True])
def test_cli_embeddings_end_to_end(tmp_path, optimized):
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / 'src', tmp_path / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path / 'pickles').mkdir()
    (tmp_path / 'tiny.edgelist').write_text('1 2\n2 3\n3 1\n4\n')
    command = [sys.executable, 'src/main.py', '--input', 'tiny.edgelist',
               '--output', 'result.emb', '--workers', '2', '--num-walks', '2',
               '--walk-length', '5', '--dimensions', '4', '--iter', '1']
    if optimized:
        command += ['--OPT1', 'true', '--OPT2', 'true', '--OPT3', 'true', '--until-layer', '1']
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=60)
    lines = (tmp_path / 'result.emb').read_text().splitlines()
    assert lines[0] == '4 4'
    assert {int(line.split()[0]) for line in lines[1:]} == {1, 2, 3, 4}
    assert all(np.isfinite(list(map(float, line.split()[1:]))).all() for line in lines[1:])
