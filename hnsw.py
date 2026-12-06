"""Simplified HNSW index (own implementation; no FAISS/hnswlib).

Construction: every vector gets a random max level (fixed seed). It is inserted in layers
0..level and connected (bidirectionally) to its M nearest existing vectors of each layer
(exhaustive neighbour selection). Neighbour lists that grow beyond a cap are pruned to the
closest ones. Query: greedy descent through the upper layers, then best-first search with
a visited set and a priority queue (beam width ef) on layer 0.
Vectors are expected to be L2-normalised, so distance = 1 - dot product.
"""
import heapq
import math
import random

import numpy as np


class HNSW:
    def __init__(self, dim, M=8, ef_construction=None, seed=42):
        self.dim, self.M, self.seed = dim, M, seed
        self.mL = 1.0 / math.log(max(M, 2))
        self.rng = random.Random(seed)
        self.vectors = []                 # list of 1-D numpy arrays, index = node id
        self.levels = []                  # max level of each node
        self.graph = []                   # graph[layer] = {node: [neighbours]}
        self.entry_point = None
        self.max_level = -1
        self.dist_computations = 0        # hardware-independent cost counter

    # ---------- helpers ----------
    def _random_level(self):
        return int(-math.log(1.0 - self.rng.random()) * self.mL)

    def _dist(self, a, b):
        self.dist_computations += 1
        return 1.0 - float(np.dot(a, b))

    def _cap(self, layer):
        return 2 * self.M if layer == 0 else self.M

    # ---------- construction ----------
    def add(self, vector):
        v = np.asarray(vector, dtype=np.float64)
        node = len(self.vectors)
        level = self._random_level()
        self.vectors.append(v)
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for layer in range(level + 1):
            existing = list(self.graph[layer].keys())     # nodes already present at this layer
            self.graph[layer][node] = []
            if not existing:
                continue
            ds = [(self._dist(v, self.vectors[o]), o) for o in existing]
            nearest = [o for _, o in heapq.nsmallest(self.M, ds)]
            self.graph[layer][node] = list(nearest)
            for o in nearest:                              # bidirectional links
                nb = self.graph[layer][o]
                nb.append(node)
                if len(nb) > self._cap(layer):             # simple pruning: keep closest
                    nb.sort(key=lambda x: self._dist(self.vectors[o], self.vectors[x]))
                    del nb[self._cap(layer):]
        if level > self.max_level:
            self.max_level, self.entry_point = level, node
        return node

    def build(self, matrix):
        for row in matrix:
            self.add(row)
        return self

    # ---------- query ----------
    def search(self, query, k=10, ef=50, trace=None):
        """Return [(node_id, cosine_similarity)] best first. `trace` (list) collects events."""
        if self.entry_point is None:
            return []
        q = np.asarray(query, dtype=np.float64)
        ef = max(ef, k)
        ep = self.entry_point
        ep_d = self._dist(q, self.vectors[ep])
        if trace is not None:
            trace.append(f"entry point = node {ep} (top layer {self.max_level}), dist={ep_d:.4f}")
        for layer in range(self.max_level, 0, -1):         # greedy descent
            improved = True
            while improved:
                improved = False
                for nb in self.graph[layer].get(ep, []):
                    d = self._dist(q, self.vectors[nb])
                    if d < ep_d:
                        ep, ep_d, improved = nb, d, True
            if trace is not None:
                trace.append(f"layer {layer}: greedy search settled on node {ep} (dist={ep_d:.4f})"
                             f" -> descend to layer {layer - 1}")
        # layer 0: best-first search with visited set + priority queue
        visited = {ep}
        candidates = [(ep_d, ep)]                          # min-heap
        results = [(-ep_d, ep)]                            # max-heap (negated)
        expanded = 0
        while candidates:
            d, c = heapq.heappop(candidates)
            if d > -results[0][0] and len(results) >= ef:
                break
            expanded += 1
            for nb in self.graph[0].get(c, []):
                if nb in visited:
                    continue
                visited.add(nb)
                dn = self._dist(q, self.vectors[nb])
                if len(results) < ef or dn < -results[0][0]:
                    heapq.heappush(candidates, (dn, nb))
                    heapq.heappush(results, (-dn, nb))
                    if len(results) > ef:
                        heapq.heappop(results)
        best = sorted(((-nd, n) for nd, n in results))[:k]
        if trace is not None:
            trace.append(f"layer 0: ef={ef}, expanded {expanded} nodes, visited {len(visited)}")
            trace.append("final candidates (node ids, best first): "
                         + str([n for _, n in best]))
        return [(int(n), 1.0 - d) for d, n in best]
