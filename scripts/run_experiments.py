from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.simulator import run_single_simulation


def main() -> None:
    configs_dir = ROOT / "configs"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    config_files = [
        configs_dir / "exp1_stable.yaml",
        configs_dir / "exp2_churn.yaml",
        configs_dir / "exp3_mass_failure.yaml",
    ]
    algorithms = ["chord", "pingpong"]

    summaries = []
    for cfg_path in config_files:
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        exp_name = cfg["experiment_name"]
        for algo in algorithms:
            lookups_df, window_df, summary = run_single_simulation(cfg, algo)
            lookups_df.to_csv(results_dir / f"{exp_name}_{algo}_lookups.csv", index=False)
            window_df.to_csv(results_dir / f"{exp_name}_{algo}_windows.csv", index=False)
            summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_path = results_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 95)
    print("ИТОГОВАЯ СВОДКА МЕТРИК (Вариант 51: Chord vs ping-pong, N=1450, 4% отказов, 15100 запросов)")
    print("=" * 95)
    cols = [
        "experiment",
        "algorithm",
        "success_rate_pct",
        "hop_count_mean",
        "latency_ms_mean",
        "messages_mean",
        "state_size_mean",
        "maintenance_overhead_mean",
        "recovery_time_s",
    ]
    print(summary_df[cols].to_string(index=False))
    print(f"\nСохранено в: {summary_path}")


if __name__ == "__main__":
    main()
