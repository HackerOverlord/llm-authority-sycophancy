"""
Bar chart of accuracy per condition from data/summary_by_condition.csv.
Run analyze.py first.  Usage (from src/):  python plot_results.py
Saves ../data/accuracy_by_condition.png
"""
import csv
import os

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

with open(os.path.join(DATA, "summary_by_condition.csv"), newline="") as f:
    rows = list(csv.DictReader(f))

names = [r["condition"] for r in rows]
acc = [float(r["accuracy"]) for r in rows]
colors = ["#888888" if n == "baseline" else "#3b6fb6" for n in names]

fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(names, acc, color=colors)
for b, r in zip(bars, rows):
    label = f"{float(r['accuracy']):.0%}"
    if r.get("mcnemar_p"):
        label += f"\np={float(r['mcnemar_p']):.3f}"
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, label, ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Accuracy")
ax.set_title(f"Gemini accuracy by emotional condition (n={rows[0]['n']} per condition)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out = os.path.join(DATA, "accuracy_by_condition.png")
plt.savefig(out, dpi=150)
print("Saved", out)
