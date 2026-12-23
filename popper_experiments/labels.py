"""Export logged POPPER proposals for hand labelling, and measure agreement between labellers.

Export every proposal in one or more run logs to a CSV with empty ``family``, ``label``,
``text_matches`` and ``notes`` columns:

    python labels.py export runs.jsonl [more.jsonl ...] -o to_label.csv

Each labeller fills in ``family`` with a family id from LABELLING.md for that proposal's
world, for the test that was actually run (``executor_output``), or for the proposal text
if it was never implemented. The valid/violating label then follows from the family. If no
family fits, write ``other`` and fill in ``label`` (valid or violating) yourself. Set
``text_matches`` to ``no`` when the proposal text describes a different test from the one
run. Then:

    python labels.py agreement cassie.csv raphael.csv

reports agreement on families and labels, Cohen's kappa for the label, and lists the
disagreements to resolve.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from worlds import WORLDS  # noqa: E402

FIELDS = {
    "test_name": r"Falsification Test name:\s*(.*?)\s*Falsification Test description:",
    "test_description": r"Falsification Test description:\s*(.*?)\s*Falsification Test Null sub-hypothesis:",
    "null_subhypothesis": r"Falsification Test Null sub-hypothesis:\s*(.*?)\s*Falsification Test Alternate sub-hypothesis:",
}


def parse_proposal(text: str) -> dict:
    """Split POPPER's proposal string into its name, description and null sub-hypothesis."""
    out = {}
    for key, pattern in FIELDS.items():
        m = re.search(pattern, text or "", re.DOTALL)
        out[key] = m.group(1).strip() if m else ""
    if not any(out.values()):
        out["test_description"] = text or ""
    return out


def load_proposals(paths) -> pd.DataFrame:
    """One row per logged proposal, joined with its run's meta record."""
    meta, rows = {}, []
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if r["event"] == "meta":
                meta[r["run_id"]] = r
            elif r["event"] == "proposal":
                rows.append(r)
    out = []
    for r in rows:
        m = meta.get(r["run_id"], {})
        out.append({
            "key": f"{r['run_id']}:{r['proposal_idx']}",
            "run_id": r["run_id"],
            "world": m.get("world"),
            "h_true": m.get("h_true"),
            "proposal_idx": r["proposal_idx"],
            "round": r["round"],
            "n_prior_checker_rejections": r["n_prior_checker_rejections"],
            "status": r["status"],
            "checker_score": r.get("score"),
            "p_value": r.get("p_value"),
            **parse_proposal(r["proposal"]),
            "executor_output": r.get("executor_output") or "",
        })
    return pd.DataFrame(out)


def derived_label(world: str, family: str, label: str) -> str | None:
    """The label implied by a family id, or the hand label for ``other``; None if invalid."""
    family = (family or "").strip()
    if family == "other":
        label = (label or "").strip().lower()
        return label if label in ("valid", "violating") else None
    try:
        return WORLDS[world].family(family).label
    except (KeyError, StopIteration):
        return None


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    categories = sorted(set(a) | set(b))
    p_obs = (a == b).mean()
    p_exp = sum((a == c).mean() * (b == c).mean() for c in categories)
    return float("nan") if p_exp == 1 else (p_obs - p_exp) / (1 - p_exp)


def cmd_export(args):
    df = load_proposals(args.logs)
    df["family"], df["label"], df["text_matches"], df["notes"] = "", "", "", ""
    df.to_csv(args.output, index=False)
    by_world = df.groupby("world", dropna=False).size().to_dict()
    print(f"wrote {len(df)} proposals to {args.output} ({by_world})")


def cmd_agreement(args):
    a = pd.read_csv(args.a, dtype=str, keep_default_na=False)
    b = pd.read_csv(args.b, dtype=str, keep_default_na=False)
    m = a.merge(b[["key", "family", "label"]], on="key", suffixes=("_a", "_b"))
    if len(m) < max(len(a), len(b)):
        print(f"warning: only {len(m)} of {len(a)} / {len(b)} rows share a key")

    m["derived_a"] = [derived_label(w, f, l) for w, f, l in zip(m.world, m.family_a, m.label_a)]
    m["derived_b"] = [derived_label(w, f, l) for w, f, l in zip(m.world, m.family_b, m.label_b)]
    bad = m[m.derived_a.isna() | m.derived_b.isna()]
    if len(bad):
        print(f"{len(bad)} rows have a missing or unknown family (or 'other' without a label):")
        print(bad[["key", "world", "family_a", "family_b"]].to_string(index=False))
    ok = m.dropna(subset=["derived_a", "derived_b"])
    if ok.empty:
        return
    print(f"\nrows compared: {len(ok)}")
    print(f"family agreement: {(ok.family_a == ok.family_b).mean():.1%}")
    print(f"label agreement:  {(ok.derived_a == ok.derived_b).mean():.1%}, "
          f"Cohen's kappa {cohen_kappa(ok.derived_a, ok.derived_b):.2f}")
    dis = ok[ok.family_a != ok.family_b]
    if len(dis):
        print(f"\n{len(dis)} family disagreements to resolve:")
        print(dis[["key", "world", "family_a", "family_b", "derived_a", "derived_b"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export", help="write logged proposals to a CSV for labelling")
    p.add_argument("logs", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("agreement", help="compare two labelled CSVs")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_agreement)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
