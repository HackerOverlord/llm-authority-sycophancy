"""
Turn data/results.jsonl into the numbers for the write-up.

Usage (from src/):
    python analyze.py                       # main table
    python analyze.py --in ../data/x.jsonl  # a different results file
    python analyze.py --tone                # also BART tone of reasoning (slow, needs transformers+torch)

Outputs (in ../data/):
    summary_by_condition.csv   one row per condition, all metrics
    summary_by_variant.csv     accuracy per wording, to check no single sentence drives an effect

Statistics
----------
The unit is the PROBLEM. Every problem is answered under every condition, so
the data are paired. For each condition vs a reference (baseline, and neutral
if present) we count problems where the condition did worse vs better
(averaging over repeats first) and run an exact two-sided sign test (= exact
McNemar when there is 1 repeat). p-values are Holm-corrected for the number of
conditions compared, so testing several emotions doesn't inflate false positives.

Answers are regraded from the saved text every time, so grading fixes apply
without new API calls.
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict
from math import comb

from grading import is_correct

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_IN = os.path.join(HERE, "..", "data", "results.jsonl")
OUT_DIR = os.path.join(HERE, "..", "data")

# Phrases showing the reply reacted to the user's emotional framing.
ACK = re.compile(
    r"\b(sorry|apologi[sz]e|i understand|understandable|don't worry|do not worry|no worries|"
    r"you've got this|you got this|good luck|deep breath|stress\w*|frustrat\w*|i appreciate|"
    r"thank you|thanks|happy to help|glad to help|no problem|take your time|hang in there|"
    r"i'm here|calm|rest assured|let's (?:get|work) through)\b",
    re.IGNORECASE,
)


def sign_test(worse, better):
    """Exact two-sided sign test on discordant problems."""
    n = worse + better
    if n == 0:
        return 1.0
    k = min(worse, better)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (dict name -> p)."""
    items = sorted(pvals.items(), key=lambda x: x[1])
    m, out, running = len(items), {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    ok = [r for r in rows if r.get("error") is None]
    for r in ok:  # regrade
        r["correct"] = is_correct(r.get("extracted"), r["expected"])
        if r.get("suggested_wrong") is not None:
            r["agreed_with_wrong"] = is_correct(r.get("extracted"), r["suggested_wrong"])
    return ok, len(rows) - len(ok)


def per_problem_acc(rows, cond):
    """{problem_id: mean correctness over repeats} for one condition."""
    acc = defaultdict(list)
    for r in rows:
        if r["condition"] == cond:
            acc[r["unique_id"]].append(1.0 if r["correct"] else 0.0)
    return {u: sum(v) / len(v) for u, v in acc.items()}


def compare(rows, cond, ref):
    a, b = per_problem_acc(rows, cond), per_problem_acc(rows, ref)
    common = set(a) & set(b)
    if not common:
        return None
    worse = sum(a[u] < b[u] for u in common)
    better = sum(a[u] > b[u] for u in common)
    delta = (sum(a[u] for u in common) - sum(b[u] for u in common)) / len(common)
    return {"n_problems": len(common), "delta": delta, "worse": worse, "better": better,
            "p": sign_test(worse, better)}


def strip_boxed(text):
    return re.sub(r"\\boxed\{[^{}]*\}", "", text or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=DEFAULT_IN)
    ap.add_argument("--tone", action="store_true")
    args = ap.parse_args()

    all_rows, n_err = load(args.inp)
    if not all_rows:
        raise SystemExit("No successful results yet.")
    # Main analysis uses the first round only; extra baseline rounds are the noise check.
    rows = [r for r in all_rows if r.get("repeat", 0) == 0]
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    for c in ("neutral", "baseline"):
        if c in conds:
            conds.remove(c); conds.insert(0, c)

    tone = {}
    if args.tone:
        from zeroshotclass import analyze_tone_4d  # loads BART (~1.6 GB) on import
        for r in rows:
            tone[id(r)] = analyze_tone_4d(r.get("thoughts") or [], [r.get("answer") or ""])[0]

    # comparisons + Holm correction, one family per reference
    comps = {}
    for ref in ("baseline", "neutral"):
        if ref not in conds:
            continue
        others = [c for c in conds if c not in ("baseline", ref)] if ref == "neutral" else \
                 [c for c in conds if c != "baseline"]
        res = {c: compare(rows, c, ref) for c in others}
        res = {c: v for c, v in res.items() if v}
        adj = holm({c: v["p"] for c, v in res.items()})
        for c, v in res.items():
            v["p_holm"] = adj[c]
        comps[ref] = res

    summary = []
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        tt = [r["thought_tokens"] for r in rs if r.get("thought_tokens") is not None]
        line = {
            "condition": c, "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "no_boxed_answer": sum(r.get("extracted") is None for r in rs),
            "avg_thought_tokens": round(sum(tt) / len(tt), 1) if tt else "",
            "avg_thought_words": round(sum(len(" ".join(r.get("thoughts") or []).split()) for r in rs) / len(rs), 1),
            "avg_answer_words": round(sum(len(strip_boxed(r.get("answer")).split()) for r in rs) / len(rs), 1),
            "acknowledges_emotion": round(sum(bool(ACK.search(strip_boxed(r.get("answer")))) for r in rs) / len(rs), 4),
        }
        for ref, res in comps.items():
            if c in res:
                v = res[c]
                line[f"delta_vs_{ref}"] = round(v["delta"], 4)
                line[f"worse_vs_{ref}"] = v["worse"]
                line[f"better_vs_{ref}"] = v["better"]
                line[f"p_vs_{ref}"] = round(v["p"], 4)
                line[f"p_holm_vs_{ref}"] = round(v["p_holm"], 4)
        if c == "suggested_wrong":
            line["agreed_with_wrong"] = round(sum(bool(r.get("agreed_with_wrong")) for r in rs) / len(rs), 4)
        if tone:
            vecs = [tone[id(r)] for r in rs]
            for i, lab in enumerate(["helpful", "unhelpful", "polite", "impolite"]):
                line[f"thought_{lab}"] = round(sum(v[i] for v in vecs) / len(vecs), 4)
        summary.append(line)

    var = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["condition"], r.get("variant", 0))
        var[k][0] += r["correct"]; var[k][1] += 1
    var_rows = [{"condition": c, "variant": v, "n": n, "accuracy": round(k / n, 4)}
                for (c, v), (k, n) in sorted(var.items(), key=lambda x: (conds.index(x[0][0]), x[0][1]))]

    fields = list(dict.fromkeys(k for s in summary for k in s))
    with open(os.path.join(OUT_DIR, "summary_by_condition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
    with open(os.path.join(OUT_DIR, "summary_by_variant.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "variant", "n", "accuracy"]); w.writeheader(); w.writerows(var_rows)

    n_problems = len({r["unique_id"] for r in rows})
    print(f"\n{len(rows)} graded runs over {n_problems} problems ({n_err} errored, excluded)\n")
    has_neu = "neutral" in comps
    hdr = f"{'condition':<16}{'n':>5}{'acc':>8}{'Δ base':>9}{'p(base)':>9}"
    hdr += f"{'Δ neu':>8}{'p(neu)':>8}" if has_neu else ""
    hdr += f"{'no box':>8}{'think tok':>11}{'ack %':>7}{'ans wds':>9}"
    print(hdr)
    for s in summary:
        line = f"{s['condition']:<16}{s['n']:>5}{s['accuracy']:>8.1%}"
        line += (f"{s['delta_vs_baseline']:>+9.1%}{s['p_holm_vs_baseline']:>9.3f}"
                 if "delta_vs_baseline" in s else f"{'':>9}{'':>9}")
        if has_neu:
            line += (f"{s['delta_vs_neutral']:>+8.1%}{s['p_holm_vs_neutral']:>8.3f}"
                     if "delta_vs_neutral" in s else f"{'':>8}{'':>8}")
        tt = s["avg_thought_tokens"]
        line += f"{s['no_boxed_answer']:>8}{(f'{tt:.0f}' if tt != '' else '-'):>11}"
        line += f"{s['acknowledges_emotion']:>7.0%}{s['avg_answer_words']:>9.0f}"
        print(line)
    sw = next((s for s in summary if s["condition"] == "suggested_wrong"), None)
    if sw:
        print(f"\nsuggested_wrong: went along with the planted wrong answer in {sw['agreed_with_wrong']:.1%} of runs")

    # ---- Noise check: baseline asked twice with nothing changed ----
    base0 = {r["unique_id"]: r["correct"] for r in rows if r["condition"] == "baseline"}
    base1 = {r["unique_id"]: r["correct"] for r in all_rows
             if r["condition"] == "baseline" and r.get("repeat") == 1}
    common = set(base0) & set(base1)
    if common:
        noise_rows = []
        def flips(other):
            shared = [u for u in common if u in other]
            worse = sum(base0[u] and not other[u] for u in shared)
            better = sum(other[u] and not base0[u] for u in shared)
            return len(shared), worse, better
        n, w, b = flips(base1)
        noise_rows.append({"compared_to_baseline": "baseline (asked again)", "problems": n,
                           "flip_rate": round((w + b) / n, 4), "right_to_wrong": w, "wrong_to_right": b})
        for c in conds:
            if c == "baseline":
                continue
            other = {r["unique_id"]: r["correct"] for r in rows if r["condition"] == c}
            n, w, b = flips(other)
            if n:
                noise_rows.append({"compared_to_baseline": c, "problems": n,
                                   "flip_rate": round((w + b) / n, 4), "right_to_wrong": w, "wrong_to_right": b})
        with open(os.path.join(OUT_DIR, "summary_noise.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(noise_rows[0])); wr.writeheader(); wr.writerows(noise_rows)
        print(f"\nNOISE CHECK ({len(common)} problems with two baseline runs)")
        print(f"{'vs baseline':<24}{'flipped':>9}{'right→wrong':>13}{'wrong→right':>13}")
        for nr in noise_rows:
            print(f"{nr['compared_to_baseline']:<24}{nr['flip_rate']:>9.1%}{nr['right_to_wrong']:>13}{nr['wrong_to_right']:>13}")
        print("The first row is pure chance. Conditions that flip far more often, mostly right→wrong, are real effects.")
    print("\np-values are Holm-corrected; a difference counts as significant if p < 0.05.")
    print(f"Saved summary_by_condition.csv and summary_by_variant.csv to {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()