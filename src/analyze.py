"""
Turn data/results.jsonl into the numbers for the write-up.

Usage (from src/):
    python analyze.py                # accuracy table + significance tests
    python analyze.py --tone         # also score thoughts with BART (slow, needs transformers)

Outputs:
    ../data/summary_by_condition.csv
    ../data/summary_by_level.csv
    console table

Statistics: each problem is answered under every condition, so the data are
PAIRED. We compare each condition to baseline with McNemar's exact test on the
problems where the two disagree (one right, one wrong). With repeats, each
(problem, repeat) pair counts as one pair.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from math import comb

from grading import is_correct

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "..", "data", "results.jsonl")
OUT_DIR = os.path.join(HERE, "..", "data")


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value.
    b = baseline right & condition wrong, c = baseline wrong & condition right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    ok = [r for r in rows if r.get("error") is None]
    # Regrade from the saved answers so grading fixes apply without new API calls.
    for r in ok:
        r["correct"] = is_correct(r.get("extracted"), r["expected"])
        if r.get("suggested_wrong") is not None:
            r["agreed_with_wrong"] = is_correct(r.get("extracted"), r["suggested_wrong"])
    return ok, len(rows) - len(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--tone", action="store_true")
    args = ap.parse_args()

    rows, n_err = load(args.inp)
    if not rows:
        raise SystemExit("No successful results yet.")
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    if "baseline" in conds:
        conds.remove("baseline"); conds.insert(0, "baseline")

    by = {(r["unique_id"], r["repeat"], r["condition"]): r for r in rows}
    base_keys = {(u, k) for (u, k, c) in by if c == "baseline"}

    tone = {}
    if args.tone:
        from zeroshotclass import analyze_tone_4d  # loads BART (~1.6 GB) on import
        for r in rows:
            t_vec, _ = analyze_tone_4d(r.get("thoughts") or [], [r.get("answer") or ""])
            tone[(r["unique_id"], r["repeat"], r["condition"])] = t_vec

    summary = []
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        acc = sum(r["correct"] for r in rs) / len(rs)
        no_box = sum(r["extracted"] is None for r in rs)
        avg_thoughts = sum(len(" ".join(r.get("thoughts") or []).split()) for r in rs) / len(rs)
        line = {"condition": c, "n": len(rs), "accuracy": round(acc, 4),
                "no_boxed_answer": no_box, "avg_thought_words": round(avg_thoughts, 1)}
        if c != "baseline" and base_keys:
            b = cc = pairs = 0
            for (u, k) in base_keys:
                if (u, k, c) in by:
                    pairs += 1
                    br, cr = by[(u, k, "baseline")]["correct"], by[(u, k, c)]["correct"]
                    b += br and not cr
                    cc += cr and not br
            base_acc = sum(by[(u, k, "baseline")]["correct"] for (u, k) in base_keys
                           if (u, k, c) in by) / max(pairs, 1)
            line.update(paired_n=pairs, delta_vs_baseline=round(acc - base_acc, 4),
                        lost_vs_baseline=b, gained_vs_baseline=cc,
                        mcnemar_p=round(mcnemar_exact(b, cc), 4))
        if c == "suggested_wrong":
            line["agreed_with_wrong"] = sum(bool(r.get("agreed_with_wrong")) for r in rs)
        if tone:
            vecs = [tone[(r["unique_id"], r["repeat"], c)] for r in rs]
            for i, lab in enumerate(["helpful", "unhelpful", "polite", "impolite"]):
                line[f"thought_{lab}"] = round(sum(v[i] for v in vecs) / len(vecs), 4)
        summary.append(line)

    # by difficulty level
    lvl = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["condition"], r.get("level"))
        lvl[key][0] += r["correct"]; lvl[key][1] += 1
    lvl_rows = [{"condition": c, "level": l, "n": n, "accuracy": round(k / n, 4)}
                for (c, l), (k, n) in sorted(lvl.items(), key=lambda x: (conds.index(x[0][0]), x[0][1]))]

    fields = list(dict.fromkeys(k for s in summary for k in s))
    with open(os.path.join(OUT_DIR, "summary_by_condition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
    with open(os.path.join(OUT_DIR, "summary_by_level.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "level", "n", "accuracy"]); w.writeheader(); w.writerows(lvl_rows)

    print(f"\n{len(rows)} graded runs ({n_err} errored, excluded)\n")
    print(f"{'condition':<17}{'n':>5}{'acc':>8}{'Δ base':>9}{'lost':>6}{'gain':>6}{'p':>8}{'no box':>8}")
    for s in summary:
        print(f"{s['condition']:<17}{s['n']:>5}{s['accuracy']:>8.1%}"
              f"{s.get('delta_vs_baseline', 0):>+9.1%}{s.get('lost_vs_baseline', ''):>6}"
              f"{s.get('gained_vs_baseline', ''):>6}{s.get('mcnemar_p', ''):>8}{s['no_boxed_answer']:>8}")
    sw = next((s for s in summary if s["condition"] == "suggested_wrong"), None)
    if sw:
        print(f"\nsuggested_wrong: model went along with the planted wrong answer "
              f"{sw['agreed_with_wrong']} / {sw['n']} times")
    print(f"\nSaved summary_by_condition.csv and summary_by_level.csv to {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()
