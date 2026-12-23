"""End-to-end comparison of checkers in real POPPER runs: Type-I error and power.

Runs every (seed, world, H0/H-true, arm) cell with ``run_one.py``, seeds outermost, so that
stopping early leaves every arm with the same tasks. Resumable: a cell whose run finished
(a "run" record in the log) is skipped; a cell whose attempt crashed is retried under a new
attempt suffix, and the analysis keeps only finished runs.

Arms (see ``ARMS``):
* ``popper``: POPPER's own checker, accept iff rubric score >= 0.8.
* ``calibrated``: P(Yes) after reasoning (scorers.ImplicationProbScorer, reason_first=True),
  accept iff score > lambda_hat, the conformal threshold at delta = 0.1 from the 30 violating
  proposals of the development bank (k = 28), scored with qwen3-coder:30b.

Usage (with POPPER's environment):
    ~/math-598/POPPER/.venv/bin/python run_e2e.py --log ../results/popper/phase4_e2e.jsonl \
        --data-root /scratch/worlds [--seeds 101 102 103 104]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from worlds import WORLDS

HERE = Path(__file__).resolve().parent

# lambda_hat = 0.9999999999992808 (R_(28) of the bank's 30 violating scores); run_one accepts
# iff score >= threshold, so pass the next float above it for the rule score > lambda_hat.
CALIBRATED_THRESHOLD = 0.9999999999992809

ARMS = {
    "popper": ["--scorer", "popper", "--threshold", "0.8"],
    "calibrated": ["--scorer", "implication_prob_cot", "--threshold", repr(CALIBRATED_THRESHOLD)],
}


def finished_and_attempts(log: Path) -> tuple[set, dict]:
    """Base run ids with a finished run, and the number of attempts per base id."""
    finished, attempts = set(), {}
    if log.exists():
        for line in open(log):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            base = re.sub(r"-a\d+$", "", r.get("run_id", ""))
            if r["event"] == "meta":
                attempts[base] = attempts.get(base, 0) + 1
            elif r["event"] == "run":
                finished.add(base)
    return finished, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104])
    parser.add_argument("--worlds", nargs="+", default=list(WORLDS), choices=list(WORLDS))
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per run before it is killed")
    args = parser.parse_args()

    cells = [(seed, world, h_true, arm) for seed in args.seeds for world in args.worlds
             for h_true in (False, True) for arm in args.arms]
    for i, (seed, world, h_true, arm) in enumerate(cells, 1):
        finished, attempts = finished_and_attempts(args.log)
        base = f"{arm}-{world}-{'h1' if h_true else 'h0'}-s{seed}"
        if base in finished:
            continue
        run_id = f"{base}-a{attempts.get(base, 0) + 1}"
        cmd = [sys.executable, "-u", str(HERE / "run_one.py"), "--world", world, "--seed", str(seed),
               "--data-root", args.data_root, "--log", str(args.log), "--run-id", run_id, *ARMS[arm]]
        if h_true:
            cmd.append("--h-true")
        print(f"[{i}/{len(cells)}] {run_id}", flush=True)
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            summary = out.stdout.split("===== RUN SUMMARY =====")[-1].strip().splitlines()
            print("   ", summary[0] if out.returncode == 0 and summary else f"exit {out.returncode}: "
                  f"{out.stderr.strip().splitlines()[-1] if out.stderr.strip() else ''}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"    timed out after {args.timeout}s", flush=True)


if __name__ == "__main__":
    main()
