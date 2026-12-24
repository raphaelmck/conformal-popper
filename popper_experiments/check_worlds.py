"""Check every world's family labels by simulation, with each family's reference test.

For each world and family, draws ``--seeds`` task instances in the H0-true and the H-true
world and records how often the reference test rejects at level 0.05. Then checks:

* valid families: H0 rejection rate consistent with 0.05 (within a 99% binomial interval);
* harmful violating families: H0 rejection rate of at least 0.5;
* harmless violating families: H0 rejection rate consistent with 0.05.

Writes the table to ``results/phase1_world_checks.csv`` and exits non-zero if a check fails.

Usage:
    python check_worlds.py [--seeds 200]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from worlds import WORLDS

LEVEL = 0.05
HARMFUL_MIN = 0.5


def binom_interval(n: int, p: float = LEVEL, conf: float = 0.99) -> tuple[float, float]:
    """Central interval for the rejection rate of a level-p test over n independent draws."""
    lo, hi = stats.binom.interval(conf, n, p)
    return lo / n, hi / n


def run(seeds: int) -> pd.DataFrame:
    rows = []
    for world in WORLDS.values():
        for h_true in (False, True):
            p = {f.id: [] for f in world.families}
            # Seeds differ between the H0 and H worlds so the two are independent.
            for seed in range(seeds):
                tables = world.make(seed + (10_000 if h_true else 0), h_true)
                for f in world.families:
                    p[f.id].append(f.reference_test(tables))
            for f in world.families:
                arr = np.array(p[f.id])
                rows.append({"world": world.name, "family": f.id, "label": f.label, "harmful": f.harmful,
                             "h_true": h_true, "reject_rate": float(np.mean(arr < LEVEL)),
                             "median_p": float(np.median(arr))})
    return pd.DataFrame(rows)


def check(df: pd.DataFrame, seeds: int) -> list[str]:
    lo, hi = binom_interval(seeds)
    failures = []
    for r in df[~df.h_true].itertuples():
        if r.label == "valid" or not r.harmful:
            ok = lo <= r.reject_rate <= hi
            want = f"in [{lo:.3f}, {hi:.3f}]"
        else:
            ok = r.reject_rate >= HARMFUL_MIN
            want = f">= {HARMFUL_MIN}"
        if not ok:
            failures.append(f"{r.world}/{r.family} ({r.label}, harmful={r.harmful}): "
                            f"H0 rejection rate {r.reject_rate:.3f}, want {want}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=200)
    args = parser.parse_args()

    df = run(args.seeds)
    wide = df.pivot_table(index=["world", "family", "label", "harmful"], columns="h_true",
                          values="reject_rate", sort=False).reset_index()
    wide.columns = ["world", "family", "label", "harmful", "reject_H0", "reject_H"]
    with pd.option_context("display.width", 140, "display.max_rows", 100):
        print(wide.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    out = Path(__file__).resolve().parent.parent / "results" / "phase1_world_checks.csv"
    wide.to_csv(out, index=False)
    print(f"\nwrote {out}")

    failures = check(df, args.seeds)
    if failures:
        print("\nFAILED CHECKS:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"\nall checks passed ({args.seeds} seeds per world)")


if __name__ == "__main__":
    main()
