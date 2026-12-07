from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def compute_window_series(
    lookups_df: pd.DataFrame,
    maint_df: pd.DataFrame,
    duration_s: float,
    window_s: float,
) -> pd.DataFrame:
    n_windows = int(np.ceil(duration_s / window_s))
    rows = []

    l_times = lookups_df["time_s"].to_numpy()
    l_succ = lookups_df["success"].to_numpy(dtype=bool)
    l_hops = lookups_df["hops"].to_numpy(dtype=float)
    l_lat = lookups_df["latency_ms"].to_numpy(dtype=float)
    l_msgs = lookups_df["messages"].to_numpy(dtype=float)

    m_times = maint_df["time_s"].to_numpy()
    m_rate = maint_df["overhead_msgs_per_node_s"].to_numpy(dtype=float)
    m_alive = maint_df["alive_nodes"].to_numpy(dtype=float)

    for w in range(n_windows):
        t0 = w * window_s
        t1 = min((w + 1) * window_s, duration_s)
        mask_l = (l_times >= t0) & (l_times < t1)
        mask_m = (m_times >= t0) & (m_times < t1)

        n_req = int(mask_l.sum())
        succ_mask = mask_l & l_succ

        sr = float(l_succ[mask_l].mean() * 100.0) if n_req > 0 else np.nan
        hops_mean = float(l_hops[succ_mask].mean()) if succ_mask.any() else np.nan
        lat_mean = float(l_lat[succ_mask].mean()) if succ_mask.any() else np.nan
        msgs_mean = float(l_msgs[succ_mask].mean()) if succ_mask.any() else np.nan
        ovh_mean = float(m_rate[mask_m].mean()) if mask_m.any() else 0.0
        alive_mean = float(m_alive[mask_m].mean()) if mask_m.any() else np.nan

        rows.append(
            {
                "window_idx": w,
                "time_start_s": t0,
                "time_mid_s": 0.5 * (t0 + t1),
                "time_end_s": t1,
                "num_lookups": n_req,
                "success_rate_pct": sr,
                "hop_count_mean": hops_mean,
                "latency_ms_mean": lat_mean,
                "messages_per_lookup_mean": msgs_mean,
                "maintenance_overhead_msgs_node_s": ovh_mean,
                "alive_nodes_mean": alive_mean,
            }
        )

    return pd.DataFrame(rows)


def compute_recovery_time(
    lookups_df: pd.DataFrame,
    t_fail: Optional[float],
    eval_window_s: float = 10.0,
    sustain_s: int = 10,
    tolerance_pp: float = 1.5,
) -> float:
    if t_fail is None:
        return float("nan")

    times = lookups_df["time_s"].to_numpy()
    succ = lookups_df["success"].to_numpy(dtype=float) * 100.0

    # Базовый уровень успешности на отрезке [t_fail - 300, t_fail)
    base_mask = (times >= max(0.0, t_fail - 300.0)) & (times < t_fail)
    if not base_mask.any():
        return float("nan")
    baseline_sr = float(succ[base_mask].mean())
    threshold = max(0.0, baseline_sr - tolerance_pp)

    max_t = float(times.max())
    t_grid = np.arange(t_fail, max_t - eval_window_s, 1.0)
    if len(t_grid) == 0:
        return float("nan")

    rolling_sr = np.empty(len(t_grid), dtype=float)
    for idx, t in enumerate(t_grid):
        m = (times >= t) & (times < t + eval_window_s)
        rolling_sr[idx] = float(succ[m].mean()) if m.any() else baseline_sr

    below = np.flatnonzero(rolling_sr < threshold)
    if len(below) == 0:
        return 0.0

    first_drop = int(below[0])
    for i in range(first_drop + 1, len(t_grid) - sustain_s + 1):
        if np.all(rolling_sr[i : i + sustain_s] >= threshold):
            return float(t_grid[i] - t_fail)

    return float(max_t - t_fail)


def summarize_experiment(
    experiment_name: str,
    algorithm: str,
    lookups_df: pd.DataFrame,
    maint_df: pd.DataFrame,
    state_sizes: np.ndarray,
    t_fail: Optional[float],
) -> Dict[str, Any]:
    succ_df = lookups_df[lookups_df["success"]]
    sr_pct = float(lookups_df["success"].mean() * 100.0)

    def _stats(series: pd.Series) -> tuple[float, float, float, float]:
        if len(series) == 0:
            return (np.nan, np.nan, np.nan, np.nan)
        arr = series.to_numpy(dtype=float)
        return (
            float(np.mean(arr)),
            float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            float(np.median(arr)),
            float(np.percentile(arr, 95)),
        )

    h_mean, h_std, h_med, h_p95 = _stats(succ_df["hops"])
    l_mean, l_std, l_med, l_p95 = _stats(succ_df["latency_ms"])
    m_mean, m_std, m_med, m_p95 = _stats(succ_df["messages"])

    s_mean = float(np.mean(state_sizes))
    s_std = float(np.std(state_sizes, ddof=1)) if len(state_sizes) > 1 else 0.0

    ovh_mean = float(maint_df["overhead_msgs_per_node_s"].mean())
    ovh_std = float(maint_df["overhead_msgs_per_node_s"].std(ddof=1))
    rec_time = compute_recovery_time(lookups_df, t_fail)

    return {
        "experiment": experiment_name,
        "algorithm": algorithm,
        "num_lookups": len(lookups_df),
        "success_rate_pct": round(sr_pct, 2),
        "hop_count_mean": round(h_mean, 3),
        "hop_count_std": round(h_std, 3),
        "hop_count_median": round(h_med, 3),
        "hop_count_p95": round(h_p95, 3),
        "latency_ms_mean": round(l_mean, 2),
        "latency_ms_std": round(l_std, 2),
        "latency_ms_median": round(l_med, 2),
        "latency_ms_p95": round(l_p95, 2),
        "messages_mean": round(m_mean, 2),
        "messages_std": round(m_std, 2),
        "messages_median": round(m_med, 2),
        "messages_p95": round(m_p95, 2),
        "state_size_mean": round(s_mean, 2),
        "state_size_std": round(s_std, 2),
        "maintenance_overhead_mean": round(ovh_mean, 4),
        "maintenance_overhead_std": round(ovh_std, 4),
        "recovery_time_s": round(rec_time, 1) if not np.isnan(rec_time) else np.nan,
    }
