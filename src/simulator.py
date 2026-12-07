from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.chord import ChordOverlay
from src.metrics import compute_window_series, summarize_experiment
from src.network import UnderlayNetwork
from src.pingpong import PingPongOverlay


def run_single_simulation(
    cfg: Dict[str, Any],
    algorithm: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    exp_name = cfg["experiment_name"]
    seed = int(cfg["seed"])
    net_cfg = cfg["network"]
    sim_cfg = cfg["simulation"]
    churn_cfg = cfg["churn"]

    num_nodes = int(net_cfg["num_nodes"])
    duration_s = float(sim_cfg["duration_s"])
    total_secs = int(duration_s)
    window_s = float(sim_cfg["window_s"])
    num_lookups = int(sim_cfg["num_lookups"])
    lookup_timeout_ms = float(sim_cfg["lookup_timeout_ms"])
    rpc_timeout_ms = float(sim_cfg["rpc_timeout_ms"])

    net = UnderlayNetwork.build(
        num_nodes=num_nodes,
        avg_degree=int(net_cfg["avg_degree"]),
        rewire_prob=float(net_cfg["rewire_prob"]),
        min_latency_ms=float(net_cfg["min_edge_latency_ms"]),
        max_latency_ms=float(net_cfg["max_edge_latency_ms"]),
        seed=seed,
    )

    if algorithm == "chord":
        c_cfg = cfg["chord"]
        overlay = ChordOverlay(
            net=net,
            m_bits=int(c_cfg["m_bits"]),
            successor_list_size=int(c_cfg["successor_list_size"]),
            lookup_timeout_ms=lookup_timeout_ms,
            rpc_timeout_ms=rpc_timeout_ms,
            seed=seed,
        )
        stab_iv = int(round(float(c_cfg["stabilize_interval_s"])))
        fix_iv = int(round(float(c_cfg["fix_fingers_interval_s"])))
        pred_iv = int(round(float(c_cfg["check_pred_interval_s"])))
    elif algorithm == "pingpong":
        p_cfg = cfg["pingpong"]
        overlay = PingPongOverlay(
            net=net,
            ers_ttls=list(p_cfg["ers_ttls"]),
            ring_retry_penalty_ms=float(p_cfg["ring_retry_penalty_ms"]),
            lookup_timeout_ms=lookup_timeout_ms,
            seed=seed,
        )
        ping_iv = int(round(float(p_cfg["ping_interval_s"])))
    else:
        raise ValueError(f"Неизвестный алгоритм: {algorithm}")

    initial_state_sizes = np.array(overlay.state_sizes(), dtype=float)

    req_rng = np.random.default_rng(seed + 777)
    lookup_times = np.sort(req_rng.uniform(0.0, duration_s, size=num_lookups))
    lookup_secs = np.minimum(lookup_times.astype(int), total_secs - 1)
    lookup_keys_chord = req_rng.integers(0, 1 << int(cfg["chord"]["m_bits"]), size=num_lookups)
    lookup_owners_pp = req_rng.integers(0, num_nodes, size=num_lookups)

    sec_to_lookups: List[List[int]] = [[] for _ in range(total_secs)]
    for idx, sec in enumerate(lookup_secs):
        sec_to_lookups[int(sec)].append(idx)

    churn_rng = np.random.default_rng(seed + 999)
    mode = churn_cfg["mode"]
    fail_rate = float(churn_cfg.get("failure_rate", 0.0))
    burst_count = int(round(num_nodes * fail_rate))

    t_fail_marker: Optional[float] = None
    next_churn_t = np.full(num_nodes, np.inf, dtype=float)

    if mode == "churn":
        mean_life = float(churn_cfg["mean_lifetime_s"])
        mean_down = mean_life * fail_rate / max(1.0 - fail_rate, 1e-6)
        next_churn_t = churn_rng.exponential(mean_life, size=num_nodes)
        t_fail_marker = float(churn_cfg.get("recovery_burst_time_s", 900.0))
        burst_sec = int(t_fail_marker)
    elif mode == "mass_failure":
        t_fail_marker = float(churn_cfg.get("mass_failure_time_s", 900.0))
        burst_sec = int(t_fail_marker)
    else:
        burst_sec = -1

    phase_rng = np.random.default_rng(seed + 333)
    node_phases = phase_rng.integers(0, 1000, size=num_nodes)

    lookup_records: List[Dict[str, Any]] = []
    maint_records: List[Dict[str, Any]] = []

    pbar = tqdm(range(total_secs), desc=f"{exp_name} | {algorithm:8s}", leave=True)
    for sec in pbar:
        maint_msgs = 0

        if sec == burst_sec and burst_count > 0:
            alive_now = net.alive_nodes()
            k = min(burst_count, len(alive_now))
            victims = churn_rng.choice(alive_now, size=k, replace=False).tolist()
            net.fail_nodes(victims)
            for u in victims:
                overlay.on_node_fail(u)
                if mode == "churn":
                    next_churn_t[u] = float(sec) + 180.0

        if mode == "churn":
            due = np.flatnonzero(next_churn_t <= float(sec))
            for u_raw in due:
                u = int(u_raw)
                if net.alive[u]:
                    net.fail_nodes([u])
                    overlay.on_node_fail(u)
                    next_churn_t[u] = float(sec) + float(churn_rng.exponential(mean_down))
                else:
                    net.revive_nodes([u])
                    maint_msgs += overlay.on_node_join(u)
                    next_churn_t[u] = float(sec) + float(churn_rng.exponential(mean_life))

        if algorithm == "chord":
            for u in range(num_nodes):
                if not net.alive[u]:
                    continue
                ph = int(node_phases[u])
                if (sec + ph) % stab_iv == 0:
                    maint_msgs += overlay.stabilize_node(u)
                if (sec + ph) % fix_iv == 0:
                    maint_msgs += overlay.fix_fingers_node(u)
                if (sec + ph) % pred_iv == 0:
                    maint_msgs += overlay.check_predecessor_node(u)
        else:
            for u in range(num_nodes):
                if not net.alive[u]:
                    continue
                if (sec + int(node_phases[u])) % ping_iv == 0:
                    maint_msgs += overlay.ping_node(u)

        alive_nodes_arr = net.alive_nodes()
        alive_cnt = len(alive_nodes_arr)
        maint_records.append(
            {
                "time_s": float(sec),
                "alive_nodes": alive_cnt,
                "maintenance_msgs": maint_msgs,
                "overhead_msgs_per_node_s": maint_msgs / max(alive_cnt, 1),
            }
        )

        req_indices = sec_to_lookups[sec]
        if req_indices and alive_cnt > 0:
            srcs = req_rng.choice(alive_nodes_arr, size=len(req_indices))
            for req_idx, src_raw in zip(req_indices, srcs):
                src = int(src_raw)
                if algorithm == "chord":
                    res = overlay.lookup(src, int(lookup_keys_chord[req_idx]))
                else:
                    res = overlay.lookup(src, int(lookup_owners_pp[req_idx]))

                lookup_records.append(
                    {
                        "lookup_id": req_idx,
                        "time_s": float(lookup_times[req_idx]),
                        "src": src,
                        "success": bool(res.success),
                        "hops": int(res.hops),
                        "latency_ms": float(res.latency_ms),
                        "messages": int(res.messages),
                    }
                )

    lookups_df = pd.DataFrame(lookup_records)
    maint_df = pd.DataFrame(maint_records)
    window_df = compute_window_series(lookups_df, maint_df, duration_s, window_s)
    summary = summarize_experiment(
        experiment_name=exp_name,
        algorithm=algorithm,
        lookups_df=lookups_df,
        maint_df=maint_df,
        state_sizes=initial_state_sizes,
        t_fail=t_fail_marker,
    )
    return lookups_df, window_df, summary
