from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_JSON = (
    REPO_ROOT
    / "data"
    / "Output"
    / "Paper_Evidence"
    / "02_Lemmatisation_Table6_Figure3_100x"
    / "results_100x_comparison.json"
)
OUT_DIR = REPO_ROOT / "figures"
OUT_PNG = OUT_DIR / "Figure3_LemmInflect_PTB_100x.png"
OUT_SVG = OUT_DIR / "Figure3_LemmInflect_PTB_100x.svg"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    gentle_rows = payload["datasets"]["gentle"]
    by_key = {r["model_key"]: r for r in gentle_rows}

    order = ["lemminflect_ptb", "spacy_sm", "nltk_wn", "stanza_corenlp"]
    labels = ["S1", "S2", "S3", "S4"]

    acc = [by_key[k]["accuracy"]["accuracy_ci_pct"] for k in order]
    tok_s = [by_key[k]["tokens_per_second"] for k in order]
    ms_line = [(by_key[k]["mean_seconds"] * 1000.0) / by_key[k]["num_lines"] for k in order]
    cpu = [by_key[k]["avg_cpu_pct_1core"] for k in order]
    ram = [by_key[k]["peak_rss_mb"] for k in order]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["savefig.dpi"] = 600

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(10.4, 4.1), dpi=600)
    fig.patch.set_facecolor("white")
    x = list(range(len(labels)))

    # Panel (A): Accuracy (%) & Throughput (tokens/s)
    blue_c = "#3B6E9C"
    blue_edge = "#274B6B"
    red_c = "#D64024"
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.8)
    bars1 = ax1.bar(
        x,
        acc,
        width=0.45,
        color=blue_c,
        edgecolor=blue_edge,
        linewidth=0.7,
        zorder=2,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ymin_a, ymax_a = 92.0, 99.8
    ax1.set_ylim(ymin_a, ymax_a)
    ax1.set_ylabel("Accuracy (%)", color=blue_c, fontsize=11, fontweight="bold")
    ax1.tick_params(axis="both", labelsize=10, width=1.1, length=4.5)
    ax1.tick_params(axis="y", labelcolor=blue_c)
    ax1.spines["top"].set_visible(False)
    ax1.set_title("(A)", loc="left", fontsize=12, fontweight="bold", pad=8)

    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for b, val in zip(bars1, acc):
        ax1.text(
            b.get_x() + b.get_width() / 2.0,
            val + (ymax_a - ymin_a) * 0.016,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color="#204466",
            path_effects=halo,
            zorder=4,
        )

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        tok_s,
        color=red_c,
        marker="o",
        markersize=7.0,
        markeredgecolor="white",
        markeredgewidth=0.9,
        linewidth=2.3,
        zorder=5,
    )
    ax2.set_ylim(0, 32000)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax2.set_ylabel("Throughput (tokens/s)", color=red_c, fontsize=11, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=red_c, labelsize=10, width=1.1, length=4.5)
    ax2.spines["top"].set_visible(False)
    ax2.set_zorder(ax1.get_zorder() + 1)
    ax2.patch.set_visible(False)

    # Panel (B): Per-line Latency (ms/line), Avg. CPU (% 1 core), Peak RAM (MiB)
    green_c = "#458F56"
    green_edge = "#2E633A"
    purple_c = "#7C2D8C"
    orange_c = "#C85A17"

    ax3.set_axisbelow(True)
    ax3.yaxis.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.8)
    bars2 = ax3.bar(
        x,
        ms_line,
        width=0.45,
        color=green_c,
        edgecolor=green_edge,
        linewidth=0.7,
        zorder=2,
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax3.set_ylim(0.0, 2.2)
    ax3.set_ylabel("Proc. time (ms/line)", color=green_c, fontsize=11, fontweight="bold")
    ax3.tick_params(axis="both", labelsize=10, width=1.1, length=4.5)
    ax3.tick_params(axis="y", labelcolor=green_c)
    ax3.spines["top"].set_visible(False)
    ax3.set_title("(B)", loc="left", fontsize=12, fontweight="bold", pad=8)

    for b, val in zip(bars2, ms_line):
        ax3.text(
            b.get_x() + b.get_width() / 2.0,
            val - 0.075,
            f"{val:.3f}",
            ha="center",
            va="top",
            fontsize=9.5,
            color="white",
            fontweight="bold",
            zorder=4,
        )

    ax4 = ax3.twinx()
    ax4.plot(
        x,
        cpu,
        color=purple_c,
        marker="^",
        markersize=7.2,
        markeredgecolor="white",
        markeredgewidth=0.9,
        linewidth=2.1,
        linestyle="-",
        zorder=4,
    )
    ax4.plot(
        x,
        ram,
        color=orange_c,
        marker="s",
        markersize=6.6,
        markeredgecolor="white",
        markeredgewidth=0.9,
        linewidth=2.1,
        linestyle="--",
        zorder=4,
    )
    ax4.set_ylim(0, 900)
    ax4.set_ylabel("CPU (% 1 core) / Peak memory (MiB)", color="black", fontsize=11, fontweight="bold")
    ax4.tick_params(axis="y", labelsize=10, width=1.1, length=4.5)
    ax4.spines["top"].set_visible(False)

    handles = [
        Patch(facecolor=blue_c, edgecolor=blue_edge, linewidth=0.7, label="Accuracy (%)"),
        Line2D([0], [0], color=red_c, marker="o", markeredgecolor="white", markeredgewidth=0.8, linewidth=2.2, markersize=6.8, label="Throughput (tokens/s)"),
        Patch(facecolor=green_c, edgecolor=green_edge, linewidth=0.7, label="Proc. time (ms/line)"),
        Line2D([0], [0], color=purple_c, marker="^", markeredgecolor="white", markeredgewidth=0.8, linewidth=2.0, markersize=7.0, label="Avg. CPU (% 1 core)"),
        Line2D([0], [0], color=orange_c, marker="s", markeredgecolor="white", markeredgewidth=0.8, linewidth=2.0, linestyle="--", markersize=6.4, label="Peak memory (MiB)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=1.0,
        fontsize=9.5,
        columnspacing=1.2,
        handletextpad=0.5,
        bbox_to_anchor=(0.5, -0.015),
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1], w_pad=2.2)
    fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_SVG, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUT_PNG} (600 DPI) and {OUT_SVG} (vector SVG)")


if __name__ == "__main__":
    main()
