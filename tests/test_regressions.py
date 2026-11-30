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
@pytest.mark.parametrize('workers', [1, 2])
def test_cli_embeddings_end_to_end(tmp_path, optimized, workers):
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / 'src', tmp_path / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    (tmp_path / 'pickles').mkdir()
    (tmp_path / 'tiny.edgelist').write_text('1 2\n2 3\n3 1\n4\n')
    command = [sys.executable, 'src/main.py', '--input', 'tiny.edgelist',
               '--output', 'result.emb', '--workers', str(workers), '--num-walks', '2',
               '--walk-length', '5', '--dimensions', '4', '--iter', '1']
    if optimized:
        command += ['--OPT1', 'true', '--OPT2', 'true', '--OPT3', 'true', '--until-layer', '1']
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=60)
    lines = (tmp_path / 'result.emb').read_text().splitlines()
    assert lines[0] == '4 4'
    assert {int(line.split()[0]) for line in lines[1:]} == {1, 2, 3, 4}
    assert all(np.isfinite(list(map(float, line.split()[1:]))).all() for line in lines[1:])


@pytest.mark.parametrize('size', [500000, 500001])
def test_large_graph_does_not_disable_workers(monkeypatch, size):
    import struc2vec

    class SizedGraph(dict):
        def __len__(self):
            return size

    model = struc2vec.Graph.__new__(struc2vec.Graph)
    model.G = SizedGraph({1: [2], 2: [1]})
    model.workers = 4
    calls = []
    monkeypatch.setattr(struc2vec, 'generate_random_walks', lambda *args: calls.append(args))
    model.simulate_walks(3, 10)
    assert calls == [(3, 10, 4, [1, 2])]


def test_large_graph_compatibility_entry_preserves_workers(monkeypatch):
    calls = []
    monkeypatch.setattr(walks, 'generate_random_walks', lambda *args: calls.append(args))
    walks.generate_random_walks_large_graphs(3, 10, 4, [1, 2])
    assert calls == [(3, 10, 4, [1, 2])]


@pytest.mark.parametrize('compact', [False, True])
def test_parallel_bfs_matches_serial(tmp_path, monkeypatch, compact):
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')
    adjacency = {0: [1, 2], 1: [0, 2], 2: [0, 1, 3], 3: [2], 4: []}
    name = 'compactDegreeList' if compact else 'degreeList'
    function = distances.exec_bfs_compact if compact else distances.exec_bfs
    function(adjacency, 1, 2)
    expected = utils.restoreVariableFromDisk(name)
    function(adjacency, 2, 2)
    actual = utils.restoreVariableFromDisk(name)
    assert expected.keys() == actual.keys()
    for vertex in expected:
        assert expected[vertex].keys() == actual[vertex].keys()
        for layer in expected[vertex]:
            np.testing.assert_array_equal(expected[vertex][layer], actual[vertex][layer])


def test_single_worker_bfs_does_not_start_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')

    def forbidden_pool(*args, **kwargs):
        raise AssertionError('A serial BFS must not start a process pool')

    monkeypatch.setattr(distances, 'ProcessPoolExecutor', forbidden_pool)
    distances.exec_bfs_compact({1: []}, 1, 0)
    np.testing.assert_array_equal(utils.restoreVariableFromDisk('compactDegreeList')[1][0], [[0, 1]])


def test_import_main_does_not_open_log(tmp_path):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-c',
                    'import sys; sys.path.insert(0, sys.argv[1]); import main',
                    str(root / 'src')], cwd=tmp_path, check=True, timeout=30)
    assert not (tmp_path / 'struc2vec.log').exists()


_REAL_WALK_BATCH = walks._walk_batch


def _record_walk_process(task):
    import os
    (Path(os.environ['STRUC2VEC_TEST_PROBE']) / str(os.getpid())).touch()
    return _REAL_WALK_BATCH(task)


def test_walk_batches_execute_in_two_processes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(utils, 'folder_pickles', str(tmp_path) + '/')
    probe = tmp_path / 'pids'
    probe.mkdir()
    monkeypatch.setenv('STRUC2VEC_TEST_PROBE', str(probe))
    monkeypatch.setattr(walks, '_walk_batch', _record_walk_process)
    state = ({0: {1: [2], 2: [1]}}, {0: {1: [0], 2: [0]}},
             {0: {1: [1.], 2: [1.]}}, {0: {1: 0, 2: 0}})
    for name, value in zip(('distances_nets_graphs', 'nets_weights_alias_method_j',
                            'nets_weights_alias_method_q', 'amount_neighbours'), state):
        utils.saveVariableOnDisk(value, name)
    walks.generate_random_walks(1, 1000, 2, [1, 2] * 256)
    assert len(list(probe.iterdir())) == 2
    with open('random_walks.txt') as output:
        assert sum(1 for _ in output) == 512
