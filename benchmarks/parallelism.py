"""Compare stage timings across worker counts against a committed baseline.

Each run gets a separate source tree, cache and output directory. Timings include
worker startup, IPC and disk I/O. No tracemalloc instrumentation is used.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

RUNNER = r'''
import json
import sys
import time
sys.path.insert(0, 'src')
import main
main.args = main.parse_args()
args = main.args
started = time.perf_counter()
results = {}
def measure(name, function):
    start = time.perf_counter()
    function()
    results[name] = time.perf_counter() - start
G = main.struc2vec.Graph(main.read_graph(), args.directed, args.workers, args.until_layer)
measure('bfs', G.preprocess_neighbors_with_bfs_compact)
measure('vectors', G.create_vectors)
measure('distances', lambda: G.calc_distances(compactDegree=True))
measure('network', G.create_distances_network)
measure('parameters', G.preprocess_parameters_random_walk)
measure('walks', lambda: G.simulate_walks(args.num_walks, args.walk_length))
measure('embedding', main.learn_embeddings)
results['total'] = time.perf_counter() - started
print(json.dumps(results))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-ref', default='a30aafb')
    parser.add_argument('--nodes', type=int, default=1000)
    parser.add_argument('--walks', type=int, default=10)
    parser.add_argument('--walk-length', type=int, default=80)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for version in ('baseline', 'working'):
        for workers in args.workers:
            for repeat in range(args.repeats):
                with tempfile.TemporaryDirectory() as directory:
                    work = Path(directory)
                    (work / 'src').mkdir()
                    (work / 'pickles').mkdir()
                    for source in (root / 'src').glob('*.py'):
                        destination = work / 'src' / source.name
                        if version == 'baseline':
                            destination.write_bytes(subprocess.check_output(
                                ['git', 'show', f'{args.baseline_ref}:src/{source.name}'], cwd=root))
                        else:
                            shutil.copyfile(source, destination)
                    # Cycle with reproducible short/long chords: varying local structure.
                    edges = {(min(i, (i + 1) % args.nodes), max(i, (i + 1) % args.nodes))
                             for i in range(args.nodes)}
                    for i in range(args.nodes):
                        for offset in (7, 31):
                            if i % (3 if offset == 7 else 5) == 0:
                                j = (i + offset) % args.nodes
                                edges.add((min(i, j), max(i, j)))
                    (work / 'graph.edgelist').write_text(''.join(f'{a} {b}\n' for a, b in sorted(edges)))
                    command = [sys.executable, '-c', RUNNER, '--input', 'graph.edgelist',
                               '--output', 'result.emb', '--workers', str(workers),
                               '--OPT1', 'true', '--OPT2', 'true', '--OPT3', 'true',
                               '--until-layer', '3', '--num-walks', str(args.walks),
                               '--walk-length', str(args.walk_length), '--dimensions', '16', '--iter', '1']
                    result = subprocess.run(command, cwd=work, capture_output=True, text=True,
                                            check=True, timeout=600)
                    timings = json.loads(result.stdout.strip().splitlines()[-1])
                    print(json.dumps(dict(version=version, workers=workers, repeat=repeat,
                                          nodes=args.nodes, **timings)), flush=True)


if __name__ == '__main__':
    main()
