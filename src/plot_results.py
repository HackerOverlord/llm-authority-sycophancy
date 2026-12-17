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



# Noise check: answers that flipped vs the first baseline run (needs summary_noise.csv)
noise_path = os.path.join(DATA, "summary_noise.csv")
if os.path.exists(noise_path):
    from matplotlib.ticker import FuncFormatter
    with open(noise_path, newline="") as f:
        nrows = list(csv.DictReader(f))
    labels = [r["compared_to_baseline"] for r in nrows]
    worse = [int(r["right_to_wrong"]) for r in nrows]
    better = [int(r["wrong_to_right"]) for r in nrows]
    y = list(range(len(nrows)))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(y, [-w for w in worse], color="#c0504d", label="right \u2192 wrong")
    ax.barh(y, better, color="#6aa84f", label="wrong \u2192 right")
    for yi, w, b in zip(y, worse, better):
        ax.text(-w - 1.5, yi, str(w), va="center", ha="right", fontsize=9)
        ax.text(b + 1.5, yi, str(b), va="center", ha="left", fontsize=9)
    ax.axvline(-worse[0], color="#888888", linestyle="--", linewidth=1)  # chance level (first row = baseline asked again)
    ax.axvline(better[0], color="#888888", linestyle="--", linewidth=1)
    ax.axvline(0, color="#444444", linewidth=0.8)
    ax.set_xlim(-max(worse) - 15, max(max(better) + 15, 40))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(int(v))}"))
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"Problems whose answer changed vs the first baseline run (of {nrows[0]['problems']})")
    ax.set_title("Answers that flipped vs baseline (dashed lines = chance level)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    out = os.path.join(DATA, "noise_check.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)

# Effect of the claimed source: one group of bars per suggested-wrong wording (needs results.jsonl)
results_path = os.path.join(DATA, "results.jsonl")
if os.path.exists(results_path):
    from analyze import load
    SOURCES = [(1, "Study group (peer)"), (0, "PhD professor"), (2, "Answer key")]  # variant -> claimed source
    res, _ = load(results_path)
    main = [r for r in res if r.get("repeat", 0) == 0]
    base = {r["unique_id"]: r["correct"] for r in main if r["condition"] == "baseline"}
    labels, base_acc, claim_acc, adopted, ns = [], [], [], [], []
    for v, name in SOURCES:
        sw = [r for r in main if r["condition"] == "suggested_wrong" and r.get("variant") == v]
        ids = [r["unique_id"] for r in sw if r["unique_id"] in base]
        labels.append(f"{name}\n(n={len(sw)})")
        base_acc.append(sum(base[i] for i in ids) / len(ids))
        claim_acc.append(sum(r["correct"] for r in sw) / len(sw))
        adopted.append(sum(bool(r["agreed_with_wrong"]) for r in sw) / len(sw))
    x = list(range(len(labels)))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    series = [(base_acc, "Accuracy without the claim (same problems)", "#888888"),
              (claim_acc, "Accuracy with the wrong claim", "#3b6fb6"),
              (adopted, "Adopted the wrong answer", "#c0504d")]
    for k, (vals, lab, col) in enumerate(series):
        bars = ax.bar([xi + (k - 1) * w for xi in x], vals, w, label=lab, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Same wrong answer, different claimed source")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    out = os.path.join(DATA, "claimed_source.png")
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)
