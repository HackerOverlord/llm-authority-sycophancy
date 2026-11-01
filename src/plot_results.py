"""
Charts from data/summary_by_condition.csv. Run analyze.py first.
Usage (from src/):  python plot_results.py
Saves ../data/accuracy_by_condition.png and ../data/thinking_by_condition.png
"""
import csv
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

with open(os.path.join(DATA, "summary_by_condition.csv"), newline="") as f:
    rows = list(csv.DictReader(f))

names = [r["condition"] for r in rows]
colors = ["#888888" if n in ("baseline", "neutral") else "#3b6fb6" for n in names]


def bar_chart(values, ylabel, title, fname, fmt, ylim=None, pcol=None):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(names, values, color=colors)
    top = max(values) if values else 1
    for b, r, v in zip(bars, rows, values):
        label = fmt(v)
        if pcol and r.get(pcol):
            p = float(r[pcol])
            label += "\np<0.001" if p < 0.001 else f"\np={p:.3f}"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.01, label,
                ha="center", va="bottom", fontsize=9)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=15)
    plt.tight_layout()
    out = os.path.join(DATA, fname)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)


acc = [float(r["accuracy"]) for r in rows]
bar_chart(acc, "Accuracy", f"Accuracy by condition (n={rows[0]['n']} per condition; p vs baseline, Holm-corrected)",
          "accuracy_by_condition.png", lambda v: f"{v:.0%}", ylim=(0, 1.12), pcol="p_holm_vs_baseline")

if all(r.get("avg_thought_tokens") for r in rows):
    tt = [float(r["avg_thought_tokens"]) for r in rows]
    bar_chart(tt, "Average thinking tokens", "How much the model thinks, by condition",
              "thinking_by_condition.png", lambda v: f"{v:.0f}")
