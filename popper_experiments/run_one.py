"""Run POPPER once with a local Ollama model, logging every proposal.

Either on a synthetic world from ``worlds.py`` (data are generated from the seed):

    ~/math-598/POPPER/.venv/bin/python run_one.py --world tutoring --seed 3 --log runs.jsonl \
        --data-root /path/to/scratch

or on any folder of CSV tables:

    ~/math-598/POPPER/.venv/bin/python run_one.py --data-dir DIR --hypothesis "..." --log runs.jsonl

Run with POPPER's own environment (Python 3.10, POPPER installed from the conformal-checker
branch), not this project's. The agent executes the code it writes with exec() in this
process, so run it from a scratch working directory.

Appends to --log one "meta" line (world, seed, H-true or not, settings), then POPPER's
lines: one per proposal and one per run (see SequentialFalsificationTest.configure).
"""
import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "unused")  # POPPER's local client still requires one

from popper.agent import SequentialFalsificationTest  # noqa: E402
from popper.utils import CustomDataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorers import SCORER_NAMES, make_scorer  # noqa: E402
from worlds import WORLDS  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_argument_group("task: a synthetic world, or a data folder and hypothesis")
    src.add_argument("--world", choices=sorted(WORLDS))
    src.add_argument("--seed", type=int, default=0)
    src.add_argument("--h-true", action="store_true", help="use the H-true version of the world")
    src.add_argument("--data-root", default=".", help="where to write the world's CSV files")
    src.add_argument("--data-dir")
    src.add_argument("--hypothesis")
    parser.add_argument("--log", required=True, help="JSONL file to append records to")
    parser.add_argument("--model", default="qwen3-coder:30b")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--domain", default=None, help="defaults to the world's domain")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-tests", type=int, default=5)
    parser.add_argument("--max-retry", type=int, default=5)
    parser.add_argument("--max-failed", type=int, default=10)
    parser.add_argument("--no-checker", action="store_true", help="disable the relevance checker")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="accept iff score >= threshold (for a conformal rule 'score > lambda', "
                             "pass the next float above lambda)")
    parser.add_argument("--scorer", default="popper", choices=("popper",) + SCORER_NAMES,
                        help="checker score: POPPER's own checker, or one from scorers.py")
    parser.add_argument("--scorer-k", type=int, default=5, help="samples for the sampled scorers")
    parser.add_argument("--scorer-model", default=None, help="model for the scorer (default: --model)")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if bool(args.world) == bool(args.data_dir):
        parser.error("give exactly one of --world or --data-dir")
    if args.data_dir and not args.hypothesis:
        parser.error("--data-dir needs --hypothesis")
    return args


def main():
    args = parse_args()
    if args.world:
        world = WORLDS[args.world]
        tag = f"{world.name}-{'h1' if args.h_true else 'h0'}-s{args.seed}"
        run_id = args.run_id or f"{tag}-{uuid.uuid4().hex[:6]}"
        data_dir = world.write(Path(args.data_root) / run_id, args.seed, args.h_true)
        hypothesis, domain = world.hypothesis, args.domain or world.domain
        meta = {"world": world.name, "seed": args.seed, "h_true": args.h_true,
                "effect": world.h_true_effect if args.h_true else 0.0}
    else:
        run_id = args.run_id or uuid.uuid4().hex[:8]
        data_dir, hypothesis, domain = Path(args.data_dir), args.hypothesis, args.domain or "science"
        meta = {"world": None, "seed": None, "h_true": None, "effect": None}

    with open(args.log, "a") as f:
        f.write(json.dumps({"event": "meta", "run_id": run_id, **meta, "data_dir": str(data_dir),
                            "hypothesis": hypothesis, "domain": domain, "model": args.model,
                            "relevance_checker": not args.no_checker, "threshold": args.threshold,
                            "scorer": args.scorer, "scorer_k": args.scorer_k,
                            "scorer_model": args.scorer_model or args.model,
                            "alpha": args.alpha, "max_tests": args.max_tests,
                            "max_failed": args.max_failed}) + "\n")

    loader = CustomDataLoader(str(data_dir))
    agent = SequentialFalsificationTest(llm=args.model, is_local=True, port=args.port, api_key="ollama")
    agent.configure(
        data=loader,
        alpha=args.alpha,
        aggregate_test="E-value",
        max_num_of_tests=args.max_tests,
        max_retry=args.max_retry,
        max_failed_tests=args.max_failed,
        time_limit=2,
        domain=domain,
        relevance_checker=not args.no_checker,
        relevance_threshold=args.threshold,
        relevance_scorer=None if args.scorer == "popper" else make_scorer(
            args.scorer, model=args.scorer_model or args.model, k=args.scorer_k),
        use_react_agent=True,
        proposal_log_path=args.log,
        run_id=run_id,
    )

    t0 = time.time()
    agent.go(hypothesis)
    elapsed = time.time() - t0

    mine = [r for r in map(json.loads, open(args.log)) if r.get("run_id") == run_id]
    run = next(r for r in mine if r["event"] == "run")
    props = [r for r in mine if r["event"] == "proposal"]
    print("\n===== RUN SUMMARY =====")
    print(f"{run_id}: {elapsed / 60:.1f} min, stop: {run['stop_reason']}, validated: {run['validated']}, "
          f"e-value: {run['e_value']}")
    print(f"proposals: {len(props)}, tests run: {run['n_tests']}, checker rejections: {run['n_checker_rejections']}")
    for p in props:
        t_impl = f"{p['t_impl']:.0f}s" if p.get("t_impl") is not None else "-"
        print(f"  #{p['proposal_idx']} round {p['round']} score {p['score']} {p['status']:<22} "
              f"p={p['p_value']} design {p['t_design']:.0f}s check {p['t_check']:.0f}s impl {t_impl}")


if __name__ == "__main__":
    main()
