# struc2vec

This repository provides a reference implementation of *struc2vec* as described in the paper:<br>
> struc2vec: Learning Node Representations from Structural Identity.<br>
> Leonardo F. R. Ribeiro, Pedro H. P. Saverese, Daniel R. Figueiredo.<br>
> Knowledge Discovery and Data Mining, SigKDD, 2017.<br>

The *struc2vec* algorithm learns continuous representations for nodes in any graph. *struc2vec* captures structural equivalence between nodes.  

Before executing *struc2vec*, it is necessary to install the packages from the `requirements.txt` file:
<br/>
```{bash}
python3 -m venv venv
source venv/bin/activate
(venv) pip install -r requirements.txt
```

### Update
Python 3 version: https://github.com/sebkaz/struc2vec/tree/master
Changes in Word2Vec parameterization. 


### Basic Usage

#### Example
To run *struc2vec* on Mirrored Zachary's karate club network, execute the following command from the project home directory:<br/>
	``python src/main.py --input graph/karate-mirrored.edgelist --output emb/karate-mirrored.emb``

#### Options

To activate optimization 1, use the following option:
``--OPT1 true``
<br/>
To activate optimization 2:
``--OPT2 true``
<br/>
To activate optimization 3:
``--OPT3 true``
<br/>

To run *struc2vec* on Barbell network, using all optimizations, execute the following command from the project home directory:
<br/>
``python src/main.py --input graph/barbell.edgelist --output emb/barbell.emb --num-walks 20 --walk-length 80 --window-size 5 --dimensions 2 --OPT1 True --OPT2 True --OPT3 True --until-layer 6``


You can check out the other options available to use with *struc2vec* using:<br/>
	``python src/main.py --help``

#### Input
The supported input format is an edgelist:

	node1_id_int node2_id_int
		

#### Output
The output file has *n+1* lines for a graph with *n* vertices. 
The first line has the following format:

	num_of_nodes dim_of_representation

The next *n* lines are as follows:
	
	node_id dim1 dim2 ... dimd

where dim1, ... , dimd is the *d*-dimensional representation learned by *struc2vec*.

### Updated to PYTHON 3.11 

### Miscellaneous

Please send any questions you might have about the code and/or the algorithm to <leonardofribeiro@gmail.com>.

*Note:* This is only a reference implementation of the framework *struc2vec*.

### Scaling and regression tests

Use Python 3.11 with the pinned dependencies. The obsolete Python 2 `futures`
backport is not needed: `concurrent.futures` is part of Python 3.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python benchmarks/scaling.py --nodes 10000 --walks 10
```

For larger graphs, enable the existing compact degree sequences, candidate
selection, and a bounded BFS depth explicitly:

```bash
.venv/bin/python src/main.py --input graph/karate-mirrored.edgelist \
  --output emb/example.emb --OPT1 true --OPT2 true --OPT3 true \
  --until-layer 3 --workers 2
```

The depth is inclusive (`0` keeps only the root). OPT2 and the chosen depth
change which comparisons are performed; choose them according to the required
structural scale. Without OPT2, pairwise distance computation and the multilayer
network remain quadratic in the number of vertices. Unbounded BFS can also
retain quadratic amounts of degree data. These changes do not make the exact
all-pairs algorithm suitable for arbitrary graph sizes.

BFS now uses visited vertex IDs rather than an array indexed by the largest ID,
so sparse and negative integer labels are supported. Walk output is streamed;
parallel workers receive the transition network once on initialization and
return bounded batches. The transition network itself still resides in memory
and is copied to each worker on spawn-based platforms. Vertices absent from the
structural transition network produce constant walks to retain their vocabulary
entries. Walk order and embeddings are stochastic.

Transition weights use a shifted exponential to avoid all-zero probabilities at
large finite distances. This preserves normalized transition probabilities.
The edgelist loader accepts blank lines and comments and retains directed sinks.
Intermediate caches are still shared in `pickles/`: run one pipeline at a time
per checkout. `random_walks.txt` is overwritten on each run.

Measured on macOS, Python 3.11, using `tracemalloc` (Python allocations only):

| Workload | Time | Peak Python allocation |
| --- | ---: | ---: |
| Bounded compact BFS, 10,000-node cycle, all roots, depth 3 | 0.36 s | 5 KB |
| 10,000 walks, length 20, one worker | 1.78 s | 7.29 MB |
| 100,000 walks, length 20, one worker | 14.30 s | 7.29 MB |
| Bounded compact BFS, 100,000-node cycle, all roots, depth 3 | 4.82 s | 5.8 KB |
| 100,000 walks on 100,000 nodes, length 20, one worker | 22.68 s | 83.30 MB |

BFS allocation measurements exclude the already-built input graph; walk
measurements include loading transition caches. These are stage benchmarks,
not end-to-end embedding benchmarks or total process RSS measurements.

### Process parallelism

`--workers N` controls process parallelism for BFS, distances and walks, and
Word2Vec's training workers. There is no longer a graph-size threshold that
silently forces walks to one process. `generate_random_walks_large_graphs` remains
available as a compatibility entry point and honors the requested worker count.
Use `--workers 1` explicitly when minimizing copies of the transition network is
more important than CPU parallelism.

The coordinator runs in the caller instead of starting a process whose only job
is to start more processes. Serial BFS and distance calculations skip pool
startup. Parallel BFS initializes the graph once per worker and distributes
several chunks per worker; all-pairs distances interleave roots to balance the
triangular workload. OPT2 preparation reads the full degree cache once instead
of once per partition. The network assembly and walk-parameter stages are still
serial; removing their one-task pools reduces overhead without making them
parallel.

Logging is configured only by the CLI entry point, so spawned workers do not
truncate the log by importing `main`. Per-root, per-pair and per-walk timings are
available at DEBUG level rather than being written for every item by default.

A reproducible comparison against commit `a30aafb`:

```bash
.venv/bin/python benchmarks/parallelism.py --nodes 2000 --walks 20 --repeats 2
```

The benchmark uses the same deterministic cycle-with-chords graph for each run,
OPT1/2/3, depth 3, 20 walks per node of length 80, 16 dimensions and one training
epoch. Each run has an isolated source tree and cache. Times below are means of
two runs on macOS / Python 3.11 and cover graph loading through embedding
training, including process startup and disk I/O, excluding initial module
imports. Raw per-stage measurements are in
[`benchmarks/parallelism-2000.jsonl`](benchmarks/parallelism-2000.jsonl).

| Workers | Previous commit | Updated pipeline | Time reduction |
| ---: | ---: | ---: | ---: |
| 1 | 18.90 s | 16.79 s | 11.1% |
| 2 | 12.78 s | 10.67 s | 16.5% |
| 4 | 10.79 s | 8.03 s | 25.6% |

On this workload, four workers run the updated pipeline about 2.09 times as fast
as one worker. This is not linear scaling: pool startup, serialization and serial
stages remain. In particular, the shallow BFS in this benchmark is faster with
one worker than with four because each individual traversal is inexpensive.
These measurements do not constitute an end-to-end test of a 500,000-node graph.
The threshold regression test checks dispatch at 500,000 and 500,001 vertices;
a separate integration test records process IDs to confirm that walk batches
actually execute in two worker processes.
