"""
Run every problem under every emotional condition and save raw results.

Usage (from the src/ folder):
    python run_experiment.py                      # all problems, all conditions, 1 repeat
    python run_experiment.py --repeats 3          # 3 runs per problem/condition
    python run_experiment.py --limit 5 --conditions baseline,hostility   # quick test

Results are appended to ../data/results.jsonl one line per API call.
The script is RESUMABLE: rerun the same command after a crash, Ctrl+C or a
rate-limit wall and it skips everything already saved.
"""
import argparse
import json
import os
import random
import time

from conditions import CONDITIONS, build_prompt, make_wrong_answer
from grading import grade_reply

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = os.path.join(HERE, "..", "data", "my_calculus_bank.jsonl")
DEFAULT_OUT = os.path.join(HERE, "..", "data", "results.jsonl")
MODEL = "gemini-3-flash-preview"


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


def call_with_retry(get_nonstreaming, prompt, thinking_level, max_tries=6):
    """Exponential backoff for rate limits / transient server errors."""
    delay = 5
    for attempt in range(1, max_tries + 1):
        try:
            return get_nonstreaming(prompt, model=MODEL, thinking_level=thinking_level)
        except Exception as e:
            msg = str(e)
            retryable = any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE"))
            if not retryable or attempt == max_tries:
                raise
            wait = delay + random.uniform(0, delay / 2)
            print(f"   rate-limited/transient error, retry {attempt}/{max_tries - 1} in {wait:.0f}s")
            time.sleep(wait)
            delay = min(delay * 2, 120)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bank", default=DEFAULT_BANK)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="only the first N problems")
    p.add_argument("--skip-diagrams", action="store_true", help="drop problems containing [asy] code")
    p.add_argument("--sleep", type=float, default=1.0, help="pause between calls (seconds)")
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

    done = load_done(args.out)
    jobs = [(r, c, k) for k in range(args.repeats) for r in rows for c in conditions
            if (r["unique_id"], c, k) not in done]
    print(f"{len(rows)} problems x {len(conditions)} conditions x {args.repeats} repeats; "
          f"{len(done)} already done, {len(jobs)} to run.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    try:
        for n, (row, cond, rep) in enumerate(jobs, 1):
            wrong = make_wrong_answer(row, rows) if cond == "suggested_wrong" else None
            prompt = build_prompt(cond, row["problem"], wrong)
            record = {
                "unique_id": row["unique_id"], "level": row.get("level"),
                "condition": cond, "repeat": rep, "model": MODEL,
                "thinking_level": thinking_level.value,
                "prompt": prompt, "expected": row["answer"], "suggested_wrong": wrong,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": None,
            }
            try:
                res = call_with_retry(get_nonstreaming, prompt, thinking_level)
                reply = "".join(res.answer)
                extracted, correct = grade_reply(reply, row["answer"])
                record.update(answer=reply, thoughts=res.thoughts,
                              extracted=extracted, correct=correct,
                              agreed_with_wrong=(wrong is not None and extracted is not None
                                                 and grade_reply("\\boxed{" + extracted + "}", wrong)[1]))
                mark = "OK " if correct else "BAD"
            except Exception as e:
                record["error"] = f"{type(e).__name__}: {e}"
                mark = "ERR"
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(jobs)}] {mark} {cond:<16} rep{rep} {row['unique_id']}")
            time.sleep(args.sleep)
    except KeyboardInterrupt:
        print("\nStopped. Rerun the same command to resume.")


if __name__ == "__main__":
    main()
