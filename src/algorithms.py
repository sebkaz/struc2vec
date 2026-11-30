# -*- coding: utf-8 -*-
from time import time
from collections import deque
import numpy as np
import math,random,logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from collections import defaultdict

from utils import *


def generate_parameters_random_walk(workers):

    logging.info('Loading distances_nets from disk...')

    sum_weights = {}
    amount_edges = {}
    
    layer = 0
    while(isPickle('distances_nets_weights-layer-'+str(layer))):
        logging.info('Executing layer {}...'.format(layer))            
        weights = restoreVariableFromDisk('distances_nets_weights-layer-'+str(layer))
    
        for k,list_weights in weights.items():
            if(layer not in sum_weights):
                sum_weights[layer] = 0
            if(layer not in amount_edges):
                amount_edges[layer] = 0

            for w in list_weights:
                sum_weights[layer] += w
                amount_edges[layer] += 1
        
        logging.info('Layer {} executed.'.format(layer))
        layer += 1

    average_weight = {}
    for layer in list(sum_weights.keys()):
        average_weight[layer] = sum_weights[layer] / amount_edges[layer]

    logging.info("Saving average_weights on disk...")
    saveVariableOnDisk(average_weight,'average_weight')

    amount_neighbours = {}

    layer = 0
    while(isPickle('distances_nets_weights-layer-'+str(layer))):
        logging.info('Executing layer {}...'.format(layer))            
        weights = restoreVariableFromDisk('distances_nets_weights-layer-'+str(layer))

        amount_neighbours[layer] = {}

        for k,list_weights in weights.items():
            cont_neighbours = 0
            for w in list_weights:
                if(w > average_weight[layer]):
                    cont_neighbours += 1
            amount_neighbours[layer][k] = cont_neighbours

        logging.info('Layer {} executed.'.format(layer))
        layer += 1

    logging.info("Saving amount_neighbours on disk...")
    saveVariableOnDisk(amount_neighbours,'amount_neighbours')

def chooseNeighbor(v,graphs,alias_method_j,alias_method_q,layer):
    v_list = graphs[layer][v]

    idx = alias_draw(alias_method_j[layer][v],alias_method_q[layer][v])
    v = v_list[idx]

    return v


def exec_random_walk(graphs,alias_method_j,alias_method_q,v,walk_length,amount_neighbours):
    if walk_length < 1:
        raise ValueError("walk_length must be positive")
    if v not in graphs.get(0, {}) or not graphs[0][v]:
        return deque([v] * walk_length)
    original_v = v
    t0 = time()
    initialLayer = 0
    layer = initialLayer


    path = deque()
    path.append(v)

    while len(path) < walk_length:
        r = random.random()

        if(r < 0.3):
                v = chooseNeighbor(v,graphs,alias_method_j,alias_method_q,layer)
                path.append(v)

        else:
            r = random.random()
            limiar_moveup = prob_moveup(amount_neighbours[layer][v])
            if(r > limiar_moveup):
                if(layer > initialLayer):
                    layer = layer - 1           
            else:
                if((layer + 1) in graphs and v in graphs[layer + 1]):
                    layer = layer + 1

    t1 = time()
    logging.debug('RW - vertex %s. Time: %ss', original_v, t1 - t0)

    return path


def exec_ramdom_walks_for_chunck(vertices,graphs,alias_method_j,alias_method_q,walk_length,amount_neighbours):
    walks = deque()
    for v in vertices:
        walks.append(exec_random_walk(graphs,alias_method_j,alias_method_q,v,walk_length,amount_neighbours))
    return walks

def _walk_batch(task):
    vertices, walk_length = task
    return exec_ramdom_walks_for_chunck(vertices, *_walk_state[:3],
                                       walk_length, _walk_state[3])


def _init_walk_worker(graphs, alias_j, alias_q, neighbours):
    global _walk_state
    _walk_state = (graphs, alias_j, alias_q, neighbours)


def generate_random_walks_large_graphs(num_walks, walk_length, workers, vertices):
    """Compatibility entry point; honor workers with bounded walk batches."""
    return generate_random_walks(num_walks, walk_length, workers, vertices)


def generate_random_walks(num_walks, walk_length, workers, vertices):
    """Write bounded batches; initialize graph state only once per worker."""
    if min(num_walks, walk_length, workers) < 1:
        raise ValueError("Walk counts, length and workers must be positive")
    state = tuple(restoreVariableFromDisk(name) for name in (
        'distances_nets_graphs', 'nets_weights_alias_method_j',
        'nets_weights_alias_method_q', 'amount_neighbours'))
    vertices = list(vertices)
    # Bound returned paths by token count, even for unusually long walks.
    batch_size = max(1, min(256, 65536 // walk_length))
    with open('random_walks.txt', 'w') as output:
        if workers == 1:
            for _ in range(num_walks):
                random.shuffle(vertices)
                for vertex in vertices:
                    walk = exec_random_walk(*state[:3], vertex, walk_length, state[3])
                    output.write(' '.join(map(str, walk)) + '\n')
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_walk_worker,
                                     initargs=state) as executor:
                for _ in range(num_walks):
                    random.shuffle(vertices)
                    # Submit at most workers batches, avoiding an unbounded future queue.
                    for start in range(0, len(vertices), batch_size * workers):
                        tasks = [(vertices[i:i + batch_size], walk_length)
                                 for i in range(start, min(start + batch_size * workers,
                                                          len(vertices)), batch_size)]
                        for walks in executor.map(_walk_batch, tasks):
                            for walk in walks:
                                output.write(' '.join(map(str, walk)) + '\n')


def save_random_walks(walks):
    with open('random_walks.txt', 'w') as output:
        for walk in walks:
            output.write(' '.join(map(str, walk)) + '\n')


def prob_moveup(amount_neighbours):
    x = math.log(amount_neighbours + math.e)
    p = (x / ( x + 1))
    return p



def alias_draw(J, q):
    '''
    Draw sample from a non-uniform discrete distribution using alias sampling.
    '''
    K = len(J)

    kk = int(np.floor(np.random.rand()*K))
    if np.random.rand() < q[kk]:
        return kk
    else:
        return J[kk]
