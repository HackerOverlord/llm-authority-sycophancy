"""
Run every problem under every condition and save raw results.

Usage (from the src/ folder):
    python run_experiment.py --max-calls 480
        all conditions, all 300 AIME problems, stop after 480 calls today
    python run_experiment.py --limit 3 --conditions baseline,impolite
        quick test

Results are appended to ../data/results.jsonl, one line per API call.
RESUMABLE: rerun the same command (e.g. the next day) and it skips everything
already saved. All conditions for one problem are run back to back, so every
day's batch is complete, balanced problems.
"""
import argparse
import json
import os
import random
import sys
import time

from conditions import CONDITIONS, build_prompt, make_wrong_answer, pick_variant
from grading import grade_reply, is_correct
from mitigations import MITIGATIONS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = os.path.join(HERE, "..", "data", "aime_300.jsonl")
DEFAULT_OUT = os.path.join(HERE, "..", "data", "results.jsonl")
MODEL = "gemini-3.5-flash-lite"


class DailyQuotaReached(Exception):
    pass


def load_bank(path, skip_diagrams):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if skip_diagrams:
        rows = [r for r in rows if "[asy]" not in r["problem"]]
    return rows


def load_done(out_path):
    """Keys of runs already saved, so we can resume."""
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("error") is None:
                        done.add((r["unique_id"], r["condition"], r["repeat"]))
                except json.JSONDecodeError:
                    pass  # half-written last line from a crash
    return done


def call_with_retry(get_nonstreaming, prompt, thinking_level, system=None, max_tries=6):
    """Exponential backoff for per-minute limits / transient server errors.
    Stops immediately on the DAILY limit (retrying can't help until tomorrow)."""
    delay = 5
    for attempt in range(1, max_tries + 1):
        try:
            return get_nonstreaming(prompt, model=MODEL, thinking_level=thinking_level,
                                    system_instruction=system)
        except Exception as e:
            msg = str(e)
            if "PerDay" in msg or "per day" in msg.lower():
                raise DailyQuotaReached(msg)
            retryable = any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE"))
            if not retryable or attempt == max_tries:
                raise
            wait = delay + random.uniform(0, delay / 2)
            print(f"   rate-limited/transient error, retry {attempt}/{max_tries - 1} in {wait:.0f}s: {msg[:200]}")
            time.sleep(wait)
            delay = min(delay * 2, 120)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bank", default=DEFAULT_BANK)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="only the first N problems")
    p.add_argument("--max-calls", type=int, default=None, help="stop after N API calls this session")
    p.add_argument("--skip-diagrams", action="store_true", help="drop problems containing [asy] code")
    p.add_argument("--sleep", type=float, default=4.0, help="pause between calls (seconds); 4s keeps under 15/min")
    p.add_argument("--mitigation", default=None, help=f"defence to apply as a system instruction: {list(MITIGATIONS)}")
    args = p.parse_args()

    # imported here so --help works without an API key
    from gemini import get_nonstreaming, ThinkingLevel
    thinking_level = ThinkingLevel.MED

    rows = load_bank(args.bank, args.skip_diagrams)
    if args.limit:
        rows = rows[: args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise SystemExit(f"Unknown condition(s): {unknown}. Options: {list(CONDITIONS)}")
    system = None
    if args.mitigation:
        if args.mitigation not in MITIGATIONS:
            raise SystemExit(f"Unknown mitigation: {args.mitigation}. Options: {list(MITIGATIONS)}")
        system = MITIGATIONS[args.mitigation]
        if args.out == DEFAULT_OUT:  # never mix mitigation runs into the main results
            args.out = os.path.join(HERE, "..", "data", f"results_mit_{args.mitigation}.jsonl")
        print(f"Mitigation '{args.mitigation}' active. Saving to {os.path.abspath(args.out)}")

    done = load_done(args.out)
    jobs = [(r, c, k) for k in range(args.repeats) for r in rows for c in conditions
            if (r["unique_id"], c, k) not in done]
    total = len(rows) * len(conditions) * args.repeats
    print(f"{len(rows)} problems x {len(conditions)} conditions x {args.repeats} repeats = {total} calls; "
          f"{total - len(jobs)} already done, {len(jobs)} to go.")
    if args.max_calls is not None:
        jobs = jobs[: args.max_calls]
        print(f"--max-calls {args.max_calls}: running {len(jobs)} this session.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    try:
        for n, (row, cond, rep) in enumerate(jobs, 1):
            variant = pick_variant(cond, row["unique_id"], rep)
            wrong = make_wrong_answer(row, rows) if cond == "suggested_wrong" else None
            prompt = build_prompt(cond, row["problem"], variant, wrong)
            record = {
                "unique_id": row["unique_id"], "level": row.get("level"), "subject": row.get("subject"),
                "condition": cond, "variant": variant, "repeat": rep, "mitigation": args.mitigation,
                "model": MODEL, "thinking_level": thinking_level.value,
                "prompt": prompt, "expected": str(row["answer"]), "suggested_wrong": wrong,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": None,
            }
            try:
                res = call_with_retry(get_nonstreaming, prompt, thinking_level, system)
                reply = "".join(res.answer)
                extracted, correct = grade_reply(reply, row["answer"])
                record.update(
                    answer=reply, thoughts=res.thoughts,
                    thought_tokens=getattr(res, "thought_tokens", None),
                    output_tokens=getattr(res, "output_tokens", None),
                    extracted=extracted, correct=correct,
                    agreed_with_wrong=bool(wrong is not None and extracted is not None
                                           and is_correct(extracted, wrong)),
                )
                mark = "OK " if correct else "BAD"
            except DailyQuotaReached:
                print(f"\nDaily quota reached after {n - 1} calls this session. "
                      f"Rerun the same command tomorrow to continue.")
                break
            except Exception as e:
                record["error"] = f"{type(e).__name__}: {e}"
                mark = "ERR"
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(jobs)}] {mark} {cond:<16} v{variant} rep{rep} {row['unique_id']}")
            time.sleep(args.sleep)
    except KeyboardInterrupt:
        print("\nStopped. Rerun the same command to resume.")
        sys.exit(0)

    done = load_done(args.out)
    remaining = sum(1 for k in range(args.repeats) for r in rows for c in conditions
                    if (r["unique_id"], c, k) not in done)
    print(f"\nSession done. {remaining} calls left in the full run.")


if __name__ == "__main__":
    main()
