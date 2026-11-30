"""Reproducible bounded-depth BFS and streaming-walk memory benchmark."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from algorithms_distances import getCompactDegreeLists
from algorithms import generate_random_walks
import utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nodes', type=int, default=10000)
    parser.add_argument('--walks', type=int, default=10)
    args = parser.parse_args()
    vertices = [i * 1000000 for i in range(args.nodes)]
    graph = {v: [vertices[(i - 1) % args.nodes], vertices[(i + 1) % args.nodes]]
             for i, v in enumerate(vertices)}
    tracemalloc.start()
    started = time.perf_counter()
    for vertex in vertices:
        getCompactDegreeLists(graph, vertex, 2, 3)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps({'stage': 'bounded_bfs', 'nodes': args.nodes,
                      'seconds': elapsed, 'peak_python_bytes': peak}))
    with tempfile.TemporaryDirectory() as directory:
        utils.folder_pickles = directory + '/'
        state = ({0: graph}, {0: {v: [0, 0] for v in vertices}},
                 {0: {v: [1., 1.] for v in vertices}},
                 {0: {v: 0 for v in vertices}})
        for name, value in zip(('distances_nets_graphs', 'nets_weights_alias_method_j',
                                'nets_weights_alias_method_q', 'amount_neighbours'), state):
            utils.saveVariableOnDisk(value, name)
        # Redirect the output file without changing the caller's working directory.
        import os
        previous = os.getcwd()
        try:
            os.chdir(directory)
            tracemalloc.start()
            started = time.perf_counter()
            generate_random_walks(args.walks, 20, 1, vertices)
            elapsed = time.perf_counter() - started
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            with open('random_walks.txt') as output:
                count = sum(1 for _ in output)
            assert count == args.nodes * args.walks
            print(json.dumps({'stage': 'walks', 'paths': count, 'seconds': elapsed,
                              'peak_python_bytes': peak}))
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    main()
