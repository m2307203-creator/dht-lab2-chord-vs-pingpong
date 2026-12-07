from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)

EXP_ORDER = ["exp1_stable", "exp2_churn", "exp3_mass_failure"]
EXP_LABELS = {
    "exp1_stable": "Эксп. 1:\nСтабильная сеть",
    "exp2_churn": "Эксп. 2:\nСеть с отказами (churn)",
    "exp3_mass_failure": "Эксп. 3:\nМассовый отказ (t=900 с)",
}
ALGO_LABELS = {"chord": "Chord (DHT)", "pingpong": "ping-pong"}
PALETTE = {"Chord (DHT)": "#1f77b4", "ping-pong": "#ff7f0e"}


def load_all_lookups() -> pd.DataFrame:
    frames = []
    for exp in EXP_ORDER:
        for algo in ["chord", "pingpong"]:
            df = pd.read_csv(RESULTS_DIR / f"{exp}_{algo}_lookups.csv")
            df["experiment"] = exp
            df["experiment_label"] = EXP_LABELS[exp]
            df["algorithm"] = algo
            df["algo_label"] = ALGO_LABELS[algo]
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def plot_boxplot_metric(
    df_succ: pd.DataFrame,
    column: str,
    ylabel: str,
    title: str,
    filename: str,
    log_scale: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.boxplot(
        data=df_succ,
        x="experiment_label",
        y=column,
        hue="algo_label",
        palette=PALETTE,
        showfliers=False,
        width=0.58,
        ax=ax,
    )
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.legend(title="Алгоритм", frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_state_size(summary_df: pd.DataFrame) -> None:
    df1 = summary_df[summary_df["experiment"] == "exp1_stable"].copy()
    df1["algo_label"] = df1["algorithm"].map(ALGO_LABELS)

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    colors = [PALETTE[lbl] for lbl in df1["algo_label"]]
    bars = ax.bar(
        df1["algo_label"],
        df1["state_size_mean"],
        yerr=df1["state_size_std"],
        capsize=7,
        width=0.45,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
    )
    for bar, mean_v, std_v in zip(bars, df1["state_size_mean"], df1["state_size_std"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_v + std_v + 0.5,
            f"{mean_v:.2f} ± {std_v:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylabel("Количество записей на узел (State Size)")
    ax.set_title(
        "Размер таблицы маршрутизации (Эксперимент 1, N = 1450)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylim(0, max(df1["state_size_mean"] + df1["state_size_std"]) * 1.25)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_state_size_bar.png", dpi=300)
    plt.close(fig)


def plot_churn_bars(summary_df: pd.DataFrame) -> None:
    df_dyn = summary_df[summary_df["experiment"].isin(["exp2_churn", "exp3_mass_failure"])].copy()
    df_dyn["exp_short"] = df_dyn["experiment"].map(
        {"exp2_churn": "Эксп. 2 (churn)", "exp3_mass_failure": "Эксп. 3 (масс. отказ)"}
    )
    df_dyn["algo_label"] = df_dyn["algorithm"].map(ALGO_LABELS)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # 1. Success Rate
    sns.barplot(
        data=df_dyn,
        x="exp_short",
        y="success_rate_pct",
        hue="algo_label",
        palette=PALETTE,
        ax=axes[0],
        edgecolor="black",
        linewidth=0.7,
    )
    axes[0].set_title("Доля успешных поисков (Success Rate)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Success Rate, %")
    axes[0].set_ylim(85, 102)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f%%", padding=3, fontsize=9)

    # 2. Maintenance Overhead
    sns.barplot(
        data=df_dyn,
        x="exp_short",
        y="maintenance_overhead_mean",
        hue="algo_label",
        palette=PALETTE,
        ax=axes[1],
        edgecolor="black",
        linewidth=0.7,
    )
    axes[1].set_title("Стоимость поддержки (Maintenance Overhead)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Сообщ. / узел / сек")
    axes[1].set_ylim(0, df_dyn["maintenance_overhead_mean"].max() * 1.25)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", padding=3, fontsize=9)

    # 3. Recovery Time
    sns.barplot(
        data=df_dyn,
        x="exp_short",
        y="recovery_time_s",
        hue="algo_label",
        palette=PALETTE,
        ax=axes[2],
        edgecolor="black",
        linewidth=0.7,
    )
    axes[2].set_title("Время восстановления (Recovery Time)", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Время, с")
    axes[2].set_ylim(0, df_dyn["recovery_time_s"].max() * 1.28)
    for container in axes[2].containers:
        axes[2].bar_label(container, fmt="%.1f с", padding=3, fontsize=9)

    for ax in axes:
        ax.legend(title="Алгоритм", frameon=True, fontsize=9)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)

    fig.suptitle(
        "Сравнение отказоустойчивости Chord и ping-pong (Вариант 51: N=1450, 4% отказов)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_churn_metrics_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(
    exp_name: str,
    title: str,
    filename: str,
    summary_df: pd.DataFrame,
    v_line_t: float | None = None,
    v_label: str = "",
) -> None:
    w_chord = pd.read_csv(RESULTS_DIR / f"{exp_name}_chord_windows.csv")
    w_pp = pd.read_csv(RESULTS_DIR / f"{exp_name}_pingpong_windows.csv")

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.2), sharex=True)

    metrics_cfg = [
        ("success_rate_pct", "Success Rate, %", "Доля успешных поисков во времени"),
        ("latency_ms_mean", "Latency, мс", "Средняя задержка поиска во времени"),
        (
            "maintenance_overhead_msgs_node_s",
            "Сообщ. / узел / с",
            "Служебный трафик поддержки (Maintenance Overhead)",
        ),
    ]

    for ax, (col, ylabel, sub_title) in zip(axes, metrics_cfg):
        ax.plot(
            w_chord["time_mid_s"],
            w_chord[col],
            label="Chord (DHT)",
            color=PALETTE["Chord (DHT)"],
            linewidth=2.0,
        )
        ax.plot(
            w_pp["time_mid_s"],
            w_pp[col],
            label="ping-pong",
            color=PALETTE["ping-pong"],
            linewidth=2.0,
            alpha=0.9,
        )
        if v_line_t is not None:
            ax.axvline(
                v_line_t,
                color="crimson",
                linestyle="--",
                linewidth=1.5,
                label=v_label if col == "success_rate_pct" else None,
            )
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        if col == "success_rate_pct":
            ax.set_title(sub_title, fontsize=11, fontweight="bold", pad=30)
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.18),
                ncol=3,
                frameon=True,
                fontsize=9.5,
            )
        else:
            ax.set_title(sub_title, fontsize=11, fontweight="bold")
            ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    if v_line_t is not None:
        rec_c = float(
            summary_df.loc[
                (summary_df["experiment"] == exp_name) & (summary_df["algorithm"] == "chord"),
                "recovery_time_s",
            ].iloc[0]
        )
        rec_p = float(
            summary_df.loc[
                (summary_df["experiment"] == exp_name) & (summary_df["algorithm"] == "pingpong"),
                "recovery_time_s",
            ].iloc[0]
        )
        axes[0].axvspan(v_line_t, v_line_t + max(rec_c, rec_p), color="crimson", alpha=0.12)
        axes[0].annotate(
            f"Recovery Time:\nChord: {rec_c:.1f} с\nping-pong: {rec_p:.1f} с",
            xy=(v_line_t + 10, axes[0].get_ylim()[0] + 0.15 * (axes[0].get_ylim()[1] - axes[0].get_ylim()[0])),
            xytext=(v_line_t + 120, axes[0].get_ylim()[0] + 0.18 * (axes[0].get_ylim()[1] - axes[0].get_ylim()[0])),
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="crimson", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="crimson"),
        )

    axes[-1].set_xlabel("Время моделирования, с")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hop_distribution_exp1(df_succ: pd.DataFrame) -> None:
    df1 = df_succ[df_succ["experiment"] == "exp1_stable"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bins = np.arange(-0.5, max(int(df1["hops"].max()), 12) + 1.5, 1.0)
    for algo, label in ALGO_LABELS.items():
        vals = df1.loc[df1["algorithm"] == algo, "hops"]
        ax.hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"{label} (средн. = {vals.mean():.2f})",
            color=PALETTE[label],
            edgecolor="black",
            linewidth=0.7,
        )
    ax.axvline(0.5 * np.log2(1450), color="#0d3b66", linestyle=":", linewidth=2.0, label=r"Теория Chord: $\frac{1}{2}\log_2(1450) \approx 5.25$")
    ax.set_xlabel("Количество хопов (Hop Count)")
    ax.set_ylabel("Доля запросов (плотность)")
    ax.set_title("Распределение числа хопов в стабильной сети (Эксперимент 1)", fontsize=12, fontweight="bold")
    ax.set_xticks(range(0, max(int(df1["hops"].max()), 12) + 1))
    ax.legend(frameon=True)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_exp1_hop_distribution.png", dpi=300)
    plt.close(fig)


def export_markdown_tables(summary_df: pd.DataFrame) -> None:
    lines = [
        "# Сводные таблицы результатов (Вариант 51: Chord vs ping-pong, N=1450, 4%, 15100 запросов)\n",
        "| Эксперимент | Алгоритм | Success Rate (%) | Hop Count (Mean ± Std) | Hop Med / P95 | Latency, мс (Mean ± Std) | Lat Med / P95 | Messages/Lookup (Mean ± Std) | State Size (Mean ± Std) | Maint. Overhead (msg/node/s) | Recovery Time (с) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in summary_df.iterrows():
        rec_str = "—" if pd.isna(r["recovery_time_s"]) else f"{r['recovery_time_s']:.1f}"
        lines.append(
            f"| {r['experiment']} | {ALGO_LABELS[r['algorithm']]} "
            f"| {r['success_rate_pct']:.2f} "
            f"| {r['hop_count_mean']:.2f} ± {r['hop_count_std']:.2f} "
            f"| {r['hop_count_median']:.1f} / {r['hop_count_p95']:.1f} "
            f"| {r['latency_ms_mean']:.1f} ± {r['latency_ms_std']:.1f} "
            f"| {r['latency_ms_median']:.1f} / {r['latency_ms_p95']:.1f} "
            f"| {r['messages_mean']:.1f} ± {r['messages_std']:.1f} "
            f"| {r['state_size_mean']:.2f} ± {r['state_size_std']:.2f} "
            f"| {r['maintenance_overhead_mean']:.4f} ± {r['maintenance_overhead_std']:.4f} "
            f"| {rec_str} |"
        )
    out_path = RESULTS_DIR / "report_tables.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nТаблицы сохранены в: {out_path}")


def main() -> None:
    summary_df = pd.read_csv(RESULTS_DIR / "summary_metrics.csv")
    all_lookups = load_all_lookups()
    df_succ = all_lookups[all_lookups["success"]].copy()

    plot_boxplot_metric(
        df_succ,
        "hops",
        "Количество хопов (Hop Count)",
        "Сравнение количества хопов (Chord vs ping-pong, Эксп. 1–3)",
        "fig1_hop_count_boxplot.png",
    )
    plot_boxplot_metric(
        df_succ,
        "latency_ms",
        "Задержка поиска (Lookup Latency), мс",
        "Сравнение задержки поиска (Chord vs ping-pong, Эксп. 1–3)",
        "fig2_latency_boxplot.png",
    )
    plot_boxplot_metric(
        df_succ,
        "messages",
        "Сообщений на поиск (Messages per Lookup, лог. шкала)",
        "Сравнение сетевого трафика на один поиск (Chord vs ping-pong, Эксп. 1–3)",
        "fig3_messages_per_lookup.png",
        log_scale=True,
    )

    plot_state_size(summary_df)
    plot_churn_bars(summary_df)

    plot_timeseries(
        "exp2_churn",
        "Эксперимент 2 (Сеть с отказами / churn): динамика метрик во времени",
        "fig6_exp2_timeseries.png",
        summary_df,
        v_line_t=900.0,
        v_label="Контрольный всплеск отказов 4% (t=900 с)",
    )
    plot_timeseries(
        "exp3_mass_failure",
        "Эксперимент 3 (Массовый отказ 4% узлов в середине): динамика и восстановление",
        "fig7_exp3_mass_failure_timeseries.png",
        summary_df,
        v_line_t=900.0,
        v_label="Массовый отказ 4% узлов (t=900 с)",
    )

    plot_hop_distribution_exp1(df_succ)

    export_markdown_tables(summary_df)
    print("\nСгенерированы графики в figures/:")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f" - {p.name}")


if __name__ == "__main__":
    main()
