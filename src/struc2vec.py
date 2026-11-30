# -*- coding: utf-8 -*-

import numpy as np
import random,sys,logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
from time import time
from collections import deque

from utils import *
from algorithms import *
from algorithms_distances import *
import graph


class Graph():
	def __init__(self, g, is_directed, workers, untilLayer = None):

		logging.info(" - Converting graph to dict...")
		if workers < 1:
			raise ValueError("workers must be positive")
		if untilLayer is not None and untilLayer < 0:
			raise ValueError("untilLayer must be nonnegative")
		self.G = g.gToDict()
		logging.info("Graph converted.")

		self.num_vertices = g.number_of_nodes()
		self.num_edges = g.number_of_edges()
		self.is_directed = is_directed
		self.workers = workers
		self.calcUntilLayer = untilLayer
		logging.info('Graph - Number of vertices: {}'.format(self.num_vertices))
		logging.info('Graph - Number of edges: {}'.format(self.num_edges))


	def preprocess_neighbors_with_bfs(self):
		exec_bfs(self.G,self.workers,self.calcUntilLayer)


	def preprocess_neighbors_with_bfs_compact(self):
		exec_bfs_compact(self.G,self.workers,self.calcUntilLayer)


	def preprocess_degree_lists(self):
		preprocess_degreeLists()


	def create_vectors(self):
		logging.info("Creating degree vectors...")
		degrees = {}
		degrees_sorted = set()
		G = self.G
		for v in list(G.keys()):
			degree = len(G[v])
			degrees_sorted.add(degree)
			if(degree not in degrees):
				degrees[degree] = {}
				degrees[degree]['vertices'] = deque() 
			degrees[degree]['vertices'].append(v)
		degrees_sorted = np.array(list(degrees_sorted),dtype='int')
		degrees_sorted = np.sort(degrees_sorted)

		l = len(degrees_sorted)
		for index, degree in enumerate(degrees_sorted):
			if(index > 0):
				degrees[degree]['before'] = degrees_sorted[index - 1]
			if(index < (l - 1)):
				degrees[degree]['after'] = degrees_sorted[index + 1]
		logging.info("Degree vectors created.")
		logging.info("Saving degree vectors...")
		saveVariableOnDisk(degrees,'degrees_vector')


	def calc_distances_all_vertices(self,compactDegree = False):

		logging.info("Using compactDegree: {}".format(compactDegree))
		if(self.calcUntilLayer):
			logging.info("Calculations until layer: {}".format(self.calcUntilLayer))

		futures = {}

		count_calc = 0

		vertices = list(reversed(sorted(self.G.keys())))

		if(compactDegree):
		    logging.info("Recovering degreeList from disk...")
		    degreeList = restoreVariableFromDisk('compactDegreeList')
		else:
		    logging.info("Recovering compactDegreeList from disk...")
		    degreeList = restoreVariableFromDisk('degreeList')

		parts = self.workers
		# Interleave roots to balance the triangular all-pairs workload.
		chunks = [vertices[index::parts] for index in range(parts)]
		if self.workers == 1:
			calc_distances_all(vertices, None, degreeList, 1, compactDegree=compactDegree)
			return

		t0 = time()

		with ProcessPoolExecutor(max_workers = self.workers) as executor:

			part = 1
			for c in chunks:
				logging.info("Executing part {}...".format(part))
				# Generate candidate pairs lazily inside each worker.
				list_v = None
				job = executor.submit(calc_distances_all, c, list_v, degreeList,part, compactDegree = compactDegree)
				futures[job] = part
				part += 1


			logging.info("Receiving results...")

			for job in as_completed(futures):
				job.result()
				r = futures[job]
				logging.info("Part {} Completed.".format(r))
		
		logging.info('Distances calculated.')
		t1 = time()
		logging.info('Time : {}m'.format((t1-t0)/60))
		
		return


	def calc_distances(self, compactDegree = False):

		logging.info("Using compactDegree: {}".format(compactDegree))
		if(self.calcUntilLayer):
			logging.info("Calculations until layer: {}".format(self.calcUntilLayer))

		futures = {}
		#distances = {}

		count_calc = 0

		G = self.G
		vertices = list(G.keys())

		parts = self.workers
		chunks = partition(vertices,parts)

		logging.info("Split degree List...")
		degree_list = restoreVariableFromDisk('compactDegreeList' if compactDegree else 'degreeList')
		degrees = restoreVariableFromDisk('degrees_vector')
		for part, c in enumerate(chunks, 1):
			splitDegreeList(part, c, G, compactDegree, degree_list, degrees)
		del degree_list, degrees

		if self.workers == 1:
			calc_distances(1, compactDegree=compactDegree)
			return

		with ProcessPoolExecutor(max_workers = self.workers) as executor:

			part = 1
			for c in chunks:
				logging.info("Executing part {}...".format(part))
				job = executor.submit(calc_distances, part, compactDegree = compactDegree)
				futures[job] = part
				part += 1

			logging.info("Receiving results...")
			for job in as_completed(futures):
				job.result()
				r = futures[job]
				logging.info("Part {} completed.".format(r))


		return

	def consolide_distances(self):

		distances = {}

		parts = self.workers
		for part in range(1,parts + 1):
			d = restoreVariableFromDisk('distances-'+str(part))
			preprocess_consolides_distances(distances)
			distances.update(d)


		preprocess_consolides_distances(distances)
		saveVariableOnDisk(distances,'distances')


	def create_distances_network(self):
		generate_distances_network(self.workers)


	def preprocess_parameters_random_walk(self):
		generate_parameters_random_walk(self.workers)


	def simulate_walks(self, num_walks, walk_length):
		# Bounded batches support parallel walks at every graph size.
		generate_random_walks(num_walks, walk_length, self.workers, list(self.G))
