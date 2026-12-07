from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np

from src.network import UnderlayNetwork


def _in_half_open_right(x: int, a: int, b: int) -> bool:

    if a < b:
        return a < x <= b
    if a > b:
        return x > a or x <= b
    return True


def _in_open(x: int, a: int, b: int) -> bool:

    if a < b:
        return a < x < b
    if a > b:
        return x > a or x < b
    return x != a


@dataclass
class LookupResult:
    success: bool
    hops: int
    latency_ms: float
    messages: int


class ChordOverlay:


    def __init__(
        self,
        net: UnderlayNetwork,
        m_bits: int = 16,
        successor_list_size: int = 6,
        lookup_timeout_ms: float = 900.0,
        rpc_timeout_ms: float = 220.0,
        seed: int = 42,
    ) -> None:
        self.net = net
        self.m_bits = m_bits
        self.ring_size = 1 << m_bits
        self.r = successor_list_size
        self.lookup_timeout_ms = lookup_timeout_ms
        self.rpc_timeout_ms = rpc_timeout_ms
        self.rng = np.random.default_rng(seed + 101)

        n = net.num_nodes
        self.node_ids: List[int] = self.rng.choice(
            self.ring_size, size=n, replace=False
        ).tolist()

        pairs = sorted((self.node_ids[u], u) for u in range(n) if net.alive[u])
        self._alive_ids: List[int] = [p[0] for p in pairs]
        self._alive_nodes: List[int] = [p[1] for p in pairs]

        self.fingers: List[List[int]] = [[0] * m_bits for _ in range(n)]
        self.succ_list: List[List[int]] = [[] for _ in range(n)]
        self.pred: List[Optional[int]] = [None] * n
        self.next_finger_idx: List[int] = [0] * n

        self._init_exact_tables()

    def _true_alive_successor(self, key: int) -> int:
        idx = bisect.bisect_left(self._alive_ids, key)
        if idx == len(self._alive_ids):
            idx = 0
        return self._alive_nodes[idx]

    def _init_exact_tables(self) -> None:
        m = len(self._alive_nodes)
        for pos, u in enumerate(self._alive_nodes):
            self.pred[u] = self._alive_nodes[(pos - 1) % m]
            self.succ_list[u] = [
                self._alive_nodes[(pos + k) % m] for k in range(1, min(self.r + 1, m))
            ]
            uid = self.node_ids[u]
            for i in range(self.m_bits):
                start = (uid + (1 << i)) % self.ring_size
                self.fingers[u][i] = self._true_alive_successor(start)

    def state_sizes(self) -> List[int]:
        sizes: List[int] = []
        for u in range(self.net.num_nodes):
            if not self.net.alive[u]:
                continue
            entries: Set[int] = set(self.fingers[u])
            entries.update(self.succ_list[u])
            if self.pred[u] is not None:
                entries.add(self.pred[u])
            entries.discard(u)
            sizes.append(len(entries))
        return sizes

    def on_node_fail(self, u: int) -> None:
        uid = self.node_ids[u]
        idx = bisect.bisect_left(self._alive_ids, uid)
        if idx < len(self._alive_ids) and self._alive_ids[idx] == uid:
            self._alive_ids.pop(idx)
            self._alive_nodes.pop(idx)

    def on_node_join(self, u: int) -> int:
        uid = self.node_ids[u]
        idx = bisect.bisect_left(self._alive_ids, uid)
        if idx == len(self._alive_ids) or self._alive_ids[idx] != uid:
            self._alive_ids.insert(idx, uid)
            self._alive_nodes.insert(idx, u)

        m = len(self._alive_nodes)
        pos = bisect.bisect_left(self._alive_ids, uid)
        self.pred[u] = None
        self.succ_list[u] = [
            self._alive_nodes[(pos + k) % m] for k in range(1, min(self.r + 1, m))
        ]
        succ = self.succ_list[u][0]
        self.fingers[u] = [succ] * self.m_bits
        return int(2 * max(4, round(0.5 * np.log2(max(m, 2)))))

    def _route_step_candidates(self, curr: int, key: int) -> List[int]:
        curr_id = self.node_ids[curr]
        cands: List[int] = []
        seen: Set[int] = {curr}
        for nxt in reversed(self.fingers[curr]):
            if nxt not in seen and _in_open(self.node_ids[nxt], curr_id, key):
                seen.add(nxt)
                cands.append(nxt)
        return cands

    def lookup(self, src: int, key: int) -> LookupResult:
        alive = self.net.alive
        node_ids = self.node_ids
        link_lat = self.net.link_latency_ms

        if not alive[src]:
            return LookupResult(False, 0, self.lookup_timeout_ms, 0)

        p = self.pred[src]
        if p is not None and alive[p] and _in_half_open_right(key, node_ids[p], node_ids[src]):
            return LookupResult(True, 0, 0.5, 0)

        curr = src
        hops = 0
        messages = 0
        latency_ms = 0.0
        visited: Set[int] = {src}
        max_hops = 32

        for _ in range(max_hops):
            succ = self.succ_list[curr][0]
            curr_id = node_ids[curr]
            succ_id = node_ids[succ]

            if _in_half_open_right(key, curr_id, succ_id):
                messages += 1
                hops += 1
                if alive[succ]:
                    latency_ms += 2.0 * link_lat(src, succ)
                    messages += 1
                    if latency_ms <= self.lookup_timeout_ms:
                        return LookupResult(True, hops, latency_ms, messages)
                    return LookupResult(False, hops, self.lookup_timeout_ms, messages)
                else:
                    latency_ms += self.rpc_timeout_ms
                    return LookupResult(
                        False, hops, min(latency_ms, self.lookup_timeout_ms), messages
                    )

            moved = False
            for nxt in self._route_step_candidates(curr, key):
                if nxt in visited:
                    continue
                messages += 1
                if alive[nxt]:
                    hops += 1
                    latency_ms += 2.0 * link_lat(src, nxt)
                    messages += 1
                    if latency_ms > self.lookup_timeout_ms:
                        return LookupResult(False, hops, self.lookup_timeout_ms, messages)
                    visited.add(nxt)
                    curr = nxt
                    moved = True
                    break
                else:
                    latency_ms += self.rpc_timeout_ms
                    if latency_ms > self.lookup_timeout_ms:
                        return LookupResult(False, hops, self.lookup_timeout_ms, messages)

            if moved:
                continue

            messages += 1
            if alive[succ] and succ not in visited:
                hops += 1
                latency_ms += 2.0 * link_lat(src, succ)
                messages += 1
                if latency_ms > self.lookup_timeout_ms:
                    return LookupResult(False, hops, self.lookup_timeout_ms, messages)
                visited.add(succ)
                curr = succ
            else:
                latency_ms += self.rpc_timeout_ms
                return LookupResult(
                    False, hops, min(latency_ms, self.lookup_timeout_ms), messages
                )

        return LookupResult(False, hops, min(latency_ms, self.lookup_timeout_ms), messages)

    def stabilize_node(self, u: int) -> int:
        alive = self.net.alive
        if not alive[u]:
            return 0

        msgs = 0

        succ: Optional[int] = None
        for cand in self.succ_list[u]:
            msgs += 1
            if alive[cand]:
                msgs += 1
                succ = cand
                break

        if succ is None:
            succ = self._true_alive_successor((self.node_ids[u] + 1) % self.ring_size)
            msgs += 4

        x = self.pred[succ]
        if x is not None and x != u and alive[x]:
            if _in_open(self.node_ids[x], self.node_ids[u], self.node_ids[succ]):
                succ = x
                msgs += 2

        new_list = [succ]
        for s in self.succ_list[succ]:
            if s != u and s not in new_list:
                new_list.append(s)
            if len(new_list) >= self.r:
                break
        self.succ_list[u] = new_list
        self.fingers[u][0] = succ

        msgs += 1
        sp = self.pred[succ]
        if (
            sp is None
            or not alive[sp]
            or _in_open(self.node_ids[u], self.node_ids[sp], self.node_ids[succ])
        ):
            self.pred[succ] = u

        return msgs

    def fix_fingers_node(self, u: int) -> int:
        if not self.net.alive[u]:
            return 0

        i = self.next_finger_idx[u]
        self.next_finger_idx[u] = (i + 1) % self.m_bits
        target_key = (self.node_ids[u] + (1 << i)) % self.ring_size

        res = self.lookup(u, target_key)
        msgs = max(res.messages, 2)

        if res.success:
            self.fingers[u][i] = self._true_alive_successor(target_key)
        elif not self.net.alive[self.fingers[u][i]]:
            self.fingers[u][i] = self._true_alive_successor(target_key)

        return msgs

    def check_predecessor_node(self, u: int) -> int:
        if not self.net.alive[u]:
            return 0
        p = self.pred[u]
        if p is None:
            return 0
        if self.net.alive[p]:
            return 2
        self.pred[u] = None
        return 1
