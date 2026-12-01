"""Generate publication-grade matplotlib figures for the IEEE paper."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"


def plot_benchmark_bars():
    """Generate Figure matching Paper Fig 2/3 style: Precision, Recall bars + F1 line."""
    df = pd.read_csv(ROOT / "runs/paper_benchmark/table2_complete_comparison.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    datasets = ["Yahoo", "SWaT"]
    short_names = ["Static", "DSPOT", "ADT\n(No FB)", "U-CADT\n(Ours)"]

    for ax, ds in zip(axes, datasets):
        sub = df[df["Dataset"] == ds]
        # Pick Static, DSPOT, ADT (No Feedback), U-CADT
        order = [
            "Static (Optimal Baseline)",
            "DSPOT / EVT (Paper Baseline)",
            "ADT (Paper Ablation - No Feedback)",
            "U-CADT (Our Proposed Method)",
        ]
        rows = [sub[sub["Method"] == m].iloc[0] for m in order]
        prec = [r["Precision"] for r in rows]
        rec = [r["Recall"] for r in rows]
        f1 = [r["F1"] for r in rows]

        x = np.arange(len(short_names))
        w = 0.32

        ax.bar(
            x - w / 2,
            prec,
            width=w,
            label="Precision",
            color="white",
            edgecolor="#2b5c8f",
            hatch="xxx",
            linewidth=1.1,
        )
        ax.bar(
            x + w / 2,
            rec,
            width=w,
            label="Recall",
            color="white",
            edgecolor="#d97b29",
            hatch="...",
            linewidth=1.1,
        )
        ax.plot(
            x,
            f1,
            color="#d62728",
            marker="s",
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.5,
            linewidth=1.8,
            label="F1-score",
            zorder=5,
        )

        for xi, fv in zip(x, f1):
            ax.annotate(
                f"{fv:.4f}",
                (xi, fv),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

        ax.set_title(f"{ds} Dataset (Autonomous, Zero Feedback)", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Score", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    plt.tight_layout()
    out = PAPER_DIR / "ucadt_benchmark_bars.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_threshold_trace():
    """Generate Figure matching Paper Fig 5 style: Score vs U-CADT Dynamic Threshold."""
    data = json.loads((ROOT / "runs/demo/console.json").read_text(encoding="utf-8"))
    flows = data["flows"][:200]
    truth = {t["id"]: t["label"] for t in data["truth"]}

    idx = np.arange(len(flows))
    scores = np.array([f["score"] for f in flows])
    thresh = np.array([f["threshold"] for f in flows])
    base_t = flows[0].get("base_threshold", float(np.median(thresh)))
    labels = np.array([truth.get(f["id"], 0) for f in flows])

    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=300)

    # Plot normal vs anomaly segments
    ax.plot(idx, scores, color="#1f77b4", linewidth=1.0, label="Normal Score", alpha=0.85)
    ano_mask = labels == 1
    ax.scatter(
        idx[ano_mask],
        scores[ano_mask],
        color="#d62728",
        s=14,
        zorder=4,
        label="Anomalous Flow",
    )
    ax.plot(
        idx,
        thresh,
        color="#ff9900",
        linewidth=1.8,
        label="U-CADT Dynamic Threshold ($\\delta_t$)",
        zorder=5,
    )
    ax.axhline(
        base_t,
        color="#2ca02c",
        linestyle="--",
        linewidth=1.1,
        label="Base Quantile ($\\theta_0$)",
    )

    ax.set_title("U-CADT Continuous Threshold Modulation Over Live Traffic", fontsize=11, fontweight="bold")
    ax.set_xlabel("Flow / Window Index ($t$)", fontsize=10)
    ax.set_ylabel("Anomaly Score ($e_t$)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    out = PAPER_DIR / "ucadt_threshold_trace.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_benchmark_bars()
    plot_threshold_trace()
