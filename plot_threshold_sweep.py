#!/usr/bin/env python3
"""Plot P/R/F1 vs score threshold for each description model.

Data is embedded directly (from output/recall_logs/threshold_sweep.csv).

Usage:
    python plot_threshold_sweep.py
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── embedded results ──────────────────────────────────────────────────────────
# fmt: (precision, recall, f1)  keyed by (model, threshold)
DATA = {
    "gemini-2.5-flash-lite": {
        0.3: (0.0662, 0.4230, 0.1145),
        0.4: (0.0662, 0.4230, 0.1145),
        0.5: (0.0662, 0.4230, 0.1145),
        0.6: (0.0662, 0.4230, 0.1145),
        0.7: (0.0805, 0.3266, 0.1291),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
    "gemini-flash-latest": {
        0.3: (0.0611, 0.4095, 0.1064),
        0.4: (0.0611, 0.4095, 0.1064),
        0.5: (0.0611, 0.4095, 0.1064),
        0.6: (0.0611, 0.4095, 0.1064),
        0.7: (0.0726, 0.3046, 0.1172),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
    "internvl3-5-1b": {
        0.3: (0.0638, 0.4281, 0.1110),
        0.4: (0.0638, 0.4281, 0.1110),
        0.5: (0.0638, 0.4281, 0.1110),
        0.6: (0.0638, 0.4281, 0.1110),
        0.7: (0.0778, 0.3283, 0.1258),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
    "llava": {
        0.3: (0.0587, 0.3926, 0.1021),
        0.4: (0.0587, 0.3926, 0.1021),
        0.5: (0.0587, 0.3926, 0.1021),
        0.6: (0.0587, 0.3926, 0.1021),
        0.7: (0.0729, 0.3012, 0.1174),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
    "qwen3-vl-flash": {
        0.3: (0.0674, 0.4501, 0.1172),
        0.4: (0.0674, 0.4501, 0.1172),
        0.5: (0.0674, 0.4501, 0.1172),
        0.6: (0.0674, 0.4501, 0.1172),
        0.7: (0.0820, 0.3486, 0.1328),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
    "qwen3-vl-plus": {
        0.3: (0.0669, 0.4416, 0.1162),
        0.4: (0.0669, 0.4416, 0.1162),
        0.5: (0.0669, 0.4416, 0.1162),
        0.6: (0.0669, 0.4416, 0.1162),
        0.7: (0.0816, 0.3469, 0.1322),
        0.8: (0.1395, 0.0102, 0.0189),
        0.9: (0.0000, 0.0000, 0.0000),
    },
}

MODEL_LABELS = {
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash Lite",
    "gemini-flash-latest":   "Gemini Flash Latest",
    "internvl3-5-1b":        "InternVL3-5-1B",
    "llava":                 "LLaVA",
    "qwen3-vl-flash":        "Qwen3-VL Flash",
    "qwen3-vl-plus":         "Qwen3-VL Plus",
}

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]



def plot_per_model():
    """Subplots: one per model, three lines (P / R / F1)."""
    models = list(DATA.keys())
    ncols = 3
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 8),
                             sharey=True, sharex=True)
    axes = axes.flatten()

    for ax, (model, color) in zip(axes, zip(models, COLORS)):
        thrs = sorted(DATA[model])
        P = [DATA[model][t][0] for t in thrs]
        R = [DATA[model][t][1] for t in thrs]
        F = [DATA[model][t][2] for t in thrs]

        ax.plot(thrs, P, color=color, linestyle="--", marker="s", linewidth=2, markersize=6, label="Precision")
        ax.plot(thrs, R, color=color, linestyle="-",  marker="o", linewidth=2, markersize=6, label="Recall")
        ax.plot(thrs, F, color=color, linestyle="-.", marker="^", linewidth=2, markersize=6, label="F1")

        ax.set_title(MODEL_LABELS.get(model, model), fontsize=11, fontweight="bold")
        ax.set_xlabel("Score threshold", fontsize=9)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_xticks(thrs)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_ylim(0, 0.55)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle("Retrieval Precision / Recall / F1 vs Score Threshold",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_f1_comparison():
    """Single chart: F1 vs threshold, one line per model."""
    fig, ax = plt.subplots(figsize=(9, 5))

    for (model, color) in zip(DATA, COLORS):
        thrs = sorted(DATA[model])
        F    = [DATA[model][t][2] for t in thrs]
        ax.plot(thrs, F, color=color, linewidth=2, marker="o",
                markersize=6, label=MODEL_LABELS.get(model, model))

    ax.set_title("F1 Score vs Score Threshold — All Models",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Score threshold", fontsize=10)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.set_xticks(sorted({t for m in DATA.values() for t in m}))
    ax.set_ylim(0, 0.20)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_per_model()
    plot_f1_comparison()