from __future__ import annotations

from typing import Dict, List, Set

import numpy as np

from src.chord import LookupResult
from src.network import UnderlayNetwork


class PingPongOverlay:

    def __init__(
        self,
        net: UnderlayNetwork,
        ers_ttls: List[int] | None = None,
        ring_retry_penalty_ms: float = 55.0,
        lookup_timeout_ms: float = 1200.0,
        fail_threshold: int = 2,
        seed: int = 42,
    ) -> None:
        self.net = net
        self.ers_ttls = ers_ttls or [2, 4, 8]
        self.ring_retry_penalty_ms = ring_retry_penalty_ms
        self.lookup_timeout_ms = lookup_timeout_ms
        self.fail_threshold = fail_threshold
        self.rng = np.random.default_rng(seed + 202)

        n = net.num_nodes
        self.alive: List[bool] = [bool(x) for x in net.alive]
        self.neighbors: List[List[int]] = [list(nb) for nb in net.adj]
        self.neighbor_lats: List[List[float]] = [
            [net.link_latency_ms(u, v) for v in self.neighbors[u]] for u in range(n)
        ]
        self.target_degree: List[int] = [len(nb) for nb in self.neighbors]
        self.missed_pings: List[Dict[int, int]] = [{} for _ in range(n)]

        self.active_owners: List[Set[int]] = [{u} for u in range(n)]
        self.backup_for: List[Set[int]] = [set() for _ in range(n)]
        self.owner_backups: List[List[int]] = [[] for _ in range(n)]

        for u in range(n):
            backups = self.neighbors[u][:2]
            self.owner_backups[u] = list(backups)
            for b in backups:
                self.backup_for[b].add(u)

    def state_sizes(self) -> List[int]:
        return [
            len(self.neighbors[u])
            for u in range(self.net.num_nodes)
            if self.alive[u]
        ]

    def on_node_fail(self, u: int) -> None:
        self.alive[u] = False

    def _add_link(self, u: int, v: int) -> bool:
        if u == v or v in self.neighbors[u]:
            return False
        if len(self.neighbors[v]) >= self.target_degree[v] + 1:
            return False
        lat = self.net.link_latency_ms(u, v)
        self.neighbors[u].append(v)
        self.neighbor_lats[u].append(lat)
        if u not in self.neighbors[v]:
            self.neighbors[v].append(u)
            self.neighbor_lats[v].append(lat)
        return True

    def on_node_join(self, u: int) -> int:
        self.alive[u] = True
        self.missed_pings[u].clear()
        self.active_owners[u].add(u)

        for b in self.owner_backups[u]:
            self.active_owners[b].discard(u)

        self.neighbors[u] = []
        self.neighbor_lats[u] = []
        msgs = 0

        for v in self.net.adj[u]:
            if len(self.neighbors[u]) >= self.target_degree[u]:
                break
            if self.alive[v] and self._add_link(u, v):
                self.missed_pings[v].pop(u, None)
                msgs += 2

        need = self.target_degree[u] - len(self.neighbors[u])
        if need > 0:
            pool = [
                i
                for i in range(self.net.num_nodes)
                if self.alive[i]
                and i != u
                and i not in self.neighbors[u]
                and len(self.neighbors[i]) < self.target_degree[i] + 1
            ]
            if pool:
                chosen = self.rng.choice(
                    pool, size=min(need, len(pool)), replace=False
                ).tolist()
                for v in chosen:
                    if self._add_link(u, int(v)):
                        msgs += 2

        return msgs

    def ping_node(self, u: int) -> int:
        if not self.alive[u]:
            return 0

        msgs = 0
        dead_confirmed: List[int] = []
        kept_nbs: List[int] = []
        kept_lats: List[float] = []
        missed_u = self.missed_pings[u]

        for v, lat in zip(self.neighbors[u], self.neighbor_lats[u]):
            if self.alive[v]:
                msgs += 2
                missed_u.pop(v, None)
                kept_nbs.append(v)
                kept_lats.append(lat)
            else:
                msgs += 1
                cnt = missed_u.get(v, 0) + 1
                if cnt >= self.fail_threshold:
                    dead_confirmed.append(v)
                    missed_u.pop(v, None)
                else:
                    missed_u[v] = cnt
                    kept_nbs.append(v)
                    kept_lats.append(lat)

        if not dead_confirmed:
            return msgs

        self.neighbors[u] = kept_nbs
        self.neighbor_lats[u] = kept_lats

        for d in dead_confirmed:
            if d in self.backup_for[u]:
                self.active_owners[u].add(d)

        if len(self.neighbors[u]) < self.target_degree[u]:
            nb_set = set(self.neighbors[u])
            nb_set.add(u)
            for nb in list(self.neighbors[u]):
                if len(self.neighbors[u]) >= self.target_degree[u]:
                    break
                for cand in self.neighbors[nb]:
                    if len(self.neighbors[u]) >= self.target_degree[u]:
                        break
                    if self.alive[cand] and cand not in nb_set:
                        if self._add_link(u, cand):
                            nb_set.add(cand)
                            msgs += 2

        return msgs

    def lookup(self, src: int, target_owner: int) -> LookupResult:
        alive = self.alive
        if not alive[src]:
            return LookupResult(False, 0, self.lookup_timeout_ms, 0)

        active_owners = self.active_owners
        if target_owner in active_owners[src]:
            return LookupResult(True, 0, 0.5, 0)

        neighbors = self.neighbors
        neighbor_lats = self.neighbor_lats
        timeout_ms = self.lookup_timeout_ms

        total_messages = 0
        elapsed_ms = 0.0

        for ttl in self.ers_ttls:
            visited: Set[int] = {src}
            frontier = [(src, -1, 0.0)]
            best_arrival_ms = float("inf")
            best_hops = 0

            for depth in range(1, ttl + 1):
                next_frontier = []
                for u, parent, u_lat in frontier:
                    u_nbs = neighbors[u]
                    u_lats = neighbor_lats[u]
                    for idx in range(len(u_nbs)):
                        v = u_nbs[idx]
                        if v == parent:
                            continue
                        total_messages += 1
                        if not alive[v]:
                            continue
                        if v not in visited:
                            visited.add(v)
                            arr = u_lat + u_lats[idx]
                            if target_owner in active_owners[v]:
                                if arr < best_arrival_ms:
                                    best_arrival_ms = arr
                                    best_hops = depth
                            next_frontier.append((v, u, arr))

                if best_hops > 0:
                    total_messages += best_hops
                    total_lat = elapsed_ms + 2.0 * best_arrival_ms
                    if total_lat <= timeout_ms:
                        return LookupResult(True, best_hops, total_lat, total_messages)
                    return LookupResult(False, best_hops, timeout_ms, total_messages)

                if not next_frontier:
                    break
                frontier = next_frontier

            elapsed_ms += ttl * self.ring_retry_penalty_ms
            if elapsed_ms >= timeout_ms:
                return LookupResult(False, 0, timeout_ms, total_messages)

        return LookupResult(False, 0, min(elapsed_ms, timeout_ms), total_messages)
