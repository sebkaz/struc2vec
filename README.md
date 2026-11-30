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
