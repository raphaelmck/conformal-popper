"""Score every proposal in the development bank with every checker score and model.

Appends one JSON line per (model, scorer, proposal) to the output file, with the raw
samples, so averages over fewer samples (k = 1, 3, ...) can be computed later without new
calls. Lines already in the file are skipped, so an interrupted run resumes where it stopped.

Usage:
    python score_bank.py --out ../results/popper/phase2_bank_scores.jsonl \
        [--models qwen3-coder:30b qwen3:30b-instruct] [--k 5]
"""
import argparse
import json
import time
from pathlib import Path

from proposal_bank import load_bank
from scorers import SCORER_NAMES, make_scorer


def read_records(path) -> list[dict]:
    """Records in a scores file, skipping lines that are not complete JSON."""
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", default=["qwen3-coder:30b", "qwen3:30b-instruct"])
    parser.add_argument("--scorers", nargs="+", default=list(SCORER_NAMES), choices=SCORER_NAMES)
    parser.add_argument("--k", type=int, default=5, help="samples per proposal for the sampled scorers")
    args = parser.parse_args()

    # Only successful records count as done: a call that errored (e.g. a timeout while the
    # machine slept) is retried. A line cut off by a kill mid-write is ignored.
    done = set()
    if args.out.exists():
        for r in read_records(args.out):
            if r["error"] is None:
                done.add((r["model"], r["scorer"], r["id"]))

    bank = load_bank()
    # Models outermost, so Ollama loads each model once.
    for model in args.models:
        for name in args.scorers:
            scorer = make_scorer(name, model=model, k=args.k)
            todo = [p for p in bank if (model, name, p["id"]) not in done]
            print(f"{model} {name}: {len(todo)} to score", flush=True)
            for p in todo:
                t0 = time.time()
                try:
                    score, reasoning = scorer(p["text"], p["main_hypothesis"])
                    error = None
                except Exception as e:  # keep going; the summary reports failures
                    score, reasoning, error = None, "", f"{type(e).__name__}: {e}"
                    scorer.last_samples = []
                rec = {"model": model, "scorer": name, "id": p["id"], "world": p["world"], "family": p["family"],
                       "variant": p["variant"], "label": p["label"], "harmful": p["harmful"], "score": score,
                       "samples": scorer.last_samples, "reasoning": reasoning, "error": error,
                       "seconds": time.time() - t0}
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  {p['id']:48s} {p['label']:9s} score={score}", flush=True)


if __name__ == "__main__":
    main()
