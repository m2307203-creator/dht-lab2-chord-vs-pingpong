import networkx as nx
import numpy as np

from src.chord import ChordOverlay
from src.network import UnderlayNetwork
from src.pingpong import PingPongOverlay


def test_stable_chord_and_pingpong():
    net = UnderlayNetwork.build(num_nodes=1450, avg_degree=6, rewire_prob=0.30, seed=42)
    diameter = nx.diameter(net.graph)
    print(f"\n[Graph] Диаметр сети (N=1450): {diameter}")
    assert diameter <= 8, f"Диаметр {diameter} превышает макс. TTL=8"

    chord = ChordOverlay(net, seed=42)
    pp = PingPongOverlay(net, ers_ttls=[2, 4, 8], seed=42)

    rng = np.random.default_rng(123)
    n_samples = 500
    srcs = rng.integers(0, net.num_nodes, size=n_samples)
    keys = rng.integers(0, chord.ring_size, size=n_samples)
    owners = rng.integers(0, net.num_nodes, size=n_samples)

    c_res = [chord.lookup(int(s), int(k)) for s, k in zip(srcs, keys)]
    p_res = [pp.lookup(int(s), int(o)) for s, o in zip(srcs, owners)]

    c_sr = np.mean([r.success for r in c_res])
    p_sr = np.mean([r.success for r in p_res])
    c_hops = np.mean([r.hops for r in c_res if r.success])
    p_hops = np.mean([r.hops for r in p_res if r.success])
    c_msgs = np.mean([r.messages for r in c_res if r.success])
    p_msgs = np.mean([r.messages for r in p_res if r.success])

    print(
        f"[Stable Chord]    SR={c_sr*100:.1f}%, Hops={c_hops:.2f}, "
        f"Msgs={c_msgs:.1f}, State={np.mean(chord.state_sizes()):.2f}"
    )
    print(
        f"[Stable PingPong] SR={p_sr*100:.1f}%, Hops={p_hops:.2f}, "
        f"Msgs={p_msgs:.1f}, State={np.mean(pp.state_sizes()):.2f}"
    )

    assert c_sr >= 0.99
    assert p_sr >= 0.98
    assert 4.0 <= c_hops <= 7.0
    assert c_msgs < p_msgs


def test_mass_failure_and_recovery():
    net = UnderlayNetwork.build(num_nodes=1450, avg_degree=6, rewire_prob=0.30, seed=42)
    chord = ChordOverlay(net, seed=42)
    pp = PingPongOverlay(net, ers_ttls=[2, 4, 8], seed=42)

    rng = np.random.default_rng(99)
    failed = rng.choice(net.num_nodes, size=58, replace=False).tolist()  # 4%
    net.fail_nodes(failed)
    for u in failed:
        chord.on_node_fail(u)
        pp.on_node_fail(u)

    alive = net.alive_nodes()
    srcs = rng.choice(alive, size=400)
    keys = rng.integers(0, chord.ring_size, size=400)
    owners = rng.integers(0, net.num_nodes, size=400)

    c_drop = np.mean([chord.lookup(int(s), int(k)).success for s, k in zip(srcs, keys)])
    p_drop = np.mean([pp.lookup(int(s), int(o)).success for s, o in zip(srcs, owners)])

    for _ in range(2):
        for u in alive:
            chord.stabilize_node(int(u))
            chord.fix_fingers_node(int(u))
            pp.ping_node(int(u))

    c_rec = np.mean([chord.lookup(int(s), int(k)).success for s, k in zip(srcs, keys)])
    p_rec = np.mean([pp.lookup(int(s), int(o)).success for s, o in zip(srcs, owners)])

    print(f"\n[Recovery Chord]    до={c_drop*100:.1f}% -> после={c_rec*100:.1f}%")
    print(f"[Recovery PingPong] до={p_drop*100:.1f}% -> после={p_rec*100:.1f}%")

    assert c_rec > c_drop and c_rec >= 0.97
    assert p_rec > p_drop and p_rec >= 0.97
