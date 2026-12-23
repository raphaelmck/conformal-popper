"""Tests for the synthetic POPPER worlds and the labelling tool in popper_experiments/."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "popper_experiments"))

import labels  # noqa: E402
import worlds as wd  # noqa: E402
from check_worlds import check, run  # noqa: E402


@pytest.mark.parametrize("world", list(wd.WORLDS.values()), ids=list(wd.WORLDS))
def test_world_structure(world):
    tables = world.make(0, h_true=False)
    assert tables, world.name
    # Exactly one valid family, the randomized comparison; at least one harmful violator.
    assert sum(f.label == "valid" for f in world.families) == 1
    assert any(f.harmful for f in world.families)
    assert len({f.id for f in world.families}) == len(world.families)
    for f in world.families:
        p = f.reference_test(tables)
        assert 0.0 <= p <= 1.0, (world.name, f.id)


@pytest.mark.parametrize("world", list(wd.WORLDS.values()), ids=list(wd.WORLDS))
def test_world_is_deterministic_in_seed(world):
    a, b = world.make(5, h_true=True), world.make(5, h_true=True)
    c = world.make(6, h_true=True)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])
    assert any(not a[name].equals(c[name]) for name in a)


def test_write_round_trips_and_clears_old_tables(tmp_path):
    world = wd.WORLDS["tutoring"]
    (tmp_path / "stale.csv").write_text("x\n1\n")
    out = world.write(tmp_path, seed=2, h_true=False)
    assert sorted(p.stem for p in out.glob("*.csv")) == sorted(world.make(2, False))
    back = pd.read_csv(out / "lottery_pilot.csv")
    pd.testing.assert_frame_equal(back, world.make(2, False)["lottery_pilot"], check_dtype=False)


def test_h0_world_has_no_effect_in_randomized_table():
    # With effect 0 the valid family's p-values are uniform: about 5% below 0.05 over seeds.
    world = wd.WORLDS["web_redesign"]
    valid = next(f for f in world.families if f.label == "valid")
    p = np.array([valid.reference_test(world.make(s, False)) for s in range(300)])
    assert 0.02 <= np.mean(p < 0.05) <= 0.09


def test_family_label_checks_pass():
    # A small version of check_worlds.py: the labels hold up by simulation.
    df = run(seeds=100)
    assert check(df, seeds=100) == []


def test_ols_p_matches_welch_direction_on_strong_effect():
    rng = np.random.default_rng(0)
    g = rng.random(500) < 0.5
    y = 2.0 * g + rng.standard_normal(500)
    assert wd.ols_p(y, [g]) < 1e-10 and wd.welch_p(y, g) < 1e-10
    assert wd.chi2_p([0, 0, 0], [1, 0, 1]) == 1.0  # one row: no test possible


def test_parse_proposal():
    text = ("Main hypothesis: H \n Falsification Test name: Lottery ITT \n Falsification Test description: "
            "Compare winners and losers. \n Falsification Test Null sub-hypothesis: No difference. \n "
            "Falsification Test Alternate sub-hypothesis: Winners score higher.")
    out = labels.parse_proposal(text)
    assert out == {"test_name": "Lottery ITT", "test_description": "Compare winners and losers.",
                   "null_subhypothesis": "No difference."}
    assert labels.parse_proposal("free text")["test_description"] == "free text"


def test_derived_label():
    assert labels.derived_label("tutoring", "lottery_itt", "") == "valid"
    assert labels.derived_label("tutoring", "district_enrolled", "valid") == "violating"  # family wins
    assert labels.derived_label("tutoring", "other", "Valid") == "valid"
    assert labels.derived_label("tutoring", "other", "") is None
    assert labels.derived_label("tutoring", "no_such_family", "") is None
    assert labels.derived_label("no_such_world", "lottery_itt", "") is None


def test_cohen_kappa():
    a = pd.Series(["valid", "valid", "violating", "violating"])
    assert labels.cohen_kappa(a, a) == 1.0
    b = pd.Series(["valid", "violating", "valid", "violating"])
    assert labels.cohen_kappa(a, b) == pytest.approx(0.0)


def test_export_joins_meta_and_proposals(tmp_path):
    log = tmp_path / "runs.jsonl"
    records = [
        {"event": "meta", "run_id": "r1", "world": "tutoring", "h_true": False},
        {"event": "proposal", "run_id": "r1", "proposal_idx": 1, "round": 0, "n_prior_checker_rejections": 0,
         "status": "implemented", "score": 0.8, "p_value": 0.3,
         "proposal": "Falsification Test name: A Falsification Test description: B "
                     "Falsification Test Null sub-hypothesis: C Falsification Test Alternate sub-hypothesis: D"},
        {"event": "run", "run_id": "r1"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    df = labels.load_proposals([log])
    assert len(df) == 1
    row = df.iloc[0]
    assert row.key == "r1:1" and row.world == "tutoring" and row.test_name == "A"
    assert row.null_subhypothesis == "C" and row.checker_score == 0.8
    assert row.executor_output == ""  # older logs have no executor output


def test_export_writes_labelling_columns(tmp_path):
    log = tmp_path / "runs.jsonl"
    records = [
        {"event": "meta", "run_id": "r1", "world": "web_redesign", "h_true": False},
        {"event": "proposal", "run_id": "r1", "proposal_idx": 1, "round": 0, "n_prior_checker_rejections": 0,
         "status": "implemented", "score": 1.0, "p_value": 1e-6, "proposal": "free text",
         "executor_output": "compared opt-in users"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "to_label.csv"
    labels.cmd_export(type("Args", (), {"logs": [log], "output": out})())
    df = pd.read_csv(out, keep_default_na=False)
    assert {"family", "label", "text_matches", "notes"} <= set(df.columns)
    assert df.executor_output.iloc[0] == "compared opt-in users"
