"""Create report figures and machine-readable tables from measured M6 outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from experiments.final_evaluation import MODES, OUT, read

NAMES = ["Popularity", "Content", "User KNN", "Hybrid", "Hybrid + MMR"]
COLORS = ["#687483", "#8562A3", "#217F9D", "#DA7533", "#09735A"]


def canvas(title, subtitle, columns, height=5):
    fig, axes = plt.subplots(1, columns, figsize=(12, height), squeeze=False)
    fig.subplots_adjust(top=.75, bottom=.18, left=.14, right=.96, wspace=.32)
    fig.text(.045, .91, title, weight="bold", fontsize=18, color="#132E43")
    fig.text(.045, .835, subtitle, color="#475A67", fontsize=11)
    for ax in axes[0]:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=10)
    return fig, axes[0]


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=180, facecolor="white")
    plt.close(fig)


def figures():
    quality, perf = read(OUT / "quality.json"), read(OUT / "performance.json")
    warm = pd.DataFrame(quality["warm"]["metrics"]).T.loc[list(MODES)]
    warm.to_csv(OUT / "test_metrics.csv")
    fig, axes = canvas("Relevance and reach across 5,551 researchers",
                       "Held-out bookmarks  /  16,980 eligible catalog entries before known-paper exclusion", 3)
    for i, (ax, metric, title) in enumerate(zip(axes, ["ndcg", "coverage", "ild"],
                                               ["NDCG@10", "Catalog coverage", "Intra-list diversity@10"])):
        bars = ax.barh(NAMES, warm[metric], height=.55, color=COLORS)
        ax.bar_label(bars, fmt="{:.2%}" if i == 1 else "{:.4f}", padding=5, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, warm[metric].max() * 1.44)
        ax.set_title(title, fontsize=12, loc="left", pad=9)
        ax.grid(axis="x", color="#E2E8EC")
        if i:
            ax.tick_params(labelleft=False)
        if i == 1:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "quality")
    cold = pd.concat({k: pd.DataFrame(quality[f"cold_{k}"]["metrics"]).T
                      for k in quality["protocol"]["seeds"]}, names=["seeds", "model"])
    cold.to_csv(OUT / "cold_metrics.csv")
    fig, axes = canvas("What changes when a new researcher supplies papers?",
                       "1,110 simulated new researchers  /  4,441 reference researchers  /  targets exclude seeds", 2, 5.6)
    fig.subplots_adjust(left=.09, bottom=.24)
    for ax, metric, title in zip(axes, ["ndcg", "recall"], ["NDCG@10", "Recall@10"]):
        for mode, name, color, marker in zip(MODES, NAMES, COLORS, "os^DX"):
            y = cold.xs(mode, level="model")[metric]
            ax.plot(y.index, y, color=color, label=name, marker=marker, lw=2)
        ax.grid(axis="y", color="#E2E8EC")
        ax.set_xticks(y.index)
        ax.set_xlabel("Seed papers")
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(.5, .015))
    save(fig, "cold_start")
    sizes = list(perf["scales"].values())
    labels = [f"{s['shape'][0]:,} users\n{s['shape'][1]:,} papers" for s in sizes]
    times = pd.concat({label.replace("\n", ", "): pd.DataFrame(s["modes"]).T
                       for label, s in zip(labels, sizes)}, names=["scale", "model"])
    times.to_csv(OUT / "benchmark_metrics.csv")
    fig, axes = canvas("Ranking cost as the catalog and reference cohort grow",
                       "One request at a time  /  100 profiles × 3 passes per model and scale  /  logarithmic axes", 2, 6)
    fig.subplots_adjust(left=.095, bottom=.23, wspace=.28)
    for ax, metric, title in zip(axes, ["p95_ms", "requests_per_second"],
                                 ["95th percentile latency (ms)", "Throughput (requests per second)"]):
        for mode, name, color, marker in zip(MODES, NAMES, COLORS, "os^DX"):
            ax.plot(range(3), [s["modes"][mode][metric] for s in sizes],
                    color=color, label=name, marker=marker, lw=2)
        ax.set_yscale("log")
        ax.set_xticks(range(3), labels)
        ax.margins(x=.12, y=.12)
        ax.grid(axis="y", color="#E2E8EC", which="both")
        ax.set_title(title, loc="left", fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(.5, .015))
    save(fig, "scalability")


if __name__ == "__main__":
    figures()
