from __future__ import annotations

from dataclasses import dataclass
from typing import List, Set

import networkx as nx
import numpy as np


@dataclass
class UnderlayNetwork:

    num_nodes: int
    graph: nx.Graph
    coords: np.ndarray
    adj: List[List[int]]
    edge_latency: dict
    alive: np.ndarray
    min_latency_ms: float
    max_latency_ms: float

    @classmethod
    def build(
        cls,
        num_nodes: int = 1450,
        avg_degree: int = 6,
        rewire_prob: float = 0.30,
        min_latency_ms: float = 5.0,
        max_latency_ms: float = 45.0,
        seed: int = 42,
    ) -> "UnderlayNetwork":
        rng = np.random.default_rng(seed)

        graph = nx.connected_watts_strogatz_graph(
            n=num_nodes, k=avg_degree, p=rewire_prob, tries=100, seed=seed
        )

        coords = rng.uniform(0.0, 1.0, size=(num_nodes, 2))

        adj: List[List[int]] = [[] for _ in range(num_nodes)]
        edge_latency: dict = {}

        max_dist = np.sqrt(2.0)
        span = max_latency_ms - min_latency_ms

        for u, v in graph.edges():
            adj[u].append(v)
            adj[v].append(u)
            dist = float(np.linalg.norm(coords[u] - coords[v]))
            jitter = float(rng.uniform(-2.0, 2.0))
            lat = np.clip(
                min_latency_ms + (dist / max_dist) * span + jitter,
                min_latency_ms,
                max_latency_ms,
            )
            key = (u, v) if u < v else (v, u)
            edge_latency[key] = float(lat)
            graph[u][v]["latency_ms"] = float(lat)

        alive = np.ones(num_nodes, dtype=bool)
        return cls(
            num_nodes=num_nodes,
            graph=graph,
            coords=coords,
            adj=adj,
            edge_latency=edge_latency,
            alive=alive,
            min_latency_ms=min_latency_ms,
            max_latency_ms=max_latency_ms,
        )

    def link_latency_ms(self, u: int, v: int) -> float:
        """Односторонняя задержка между узлами u и v (мс)."""
        if u == v:
            return 0.5
        key = (u, v) if u < v else (v, u)
        if key in self.edge_latency:
            return self.edge_latency[key]
        dist = float(np.linalg.norm(self.coords[u] - self.coords[v]))
        span = self.max_latency_ms - self.min_latency_ms
        return float(self.min_latency_ms + 1.35 * (dist / np.sqrt(2.0)) * span)

    def alive_nodes(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def fail_nodes(self, node_ids: List[int] | Set[int]) -> None:
        for nid in node_ids:
            self.alive[nid] = False

    def revive_nodes(self, node_ids: List[int] | Set[int]) -> None:
        for nid in node_ids:
            self.alive[nid] = True
