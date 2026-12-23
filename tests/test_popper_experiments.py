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


# --- Phase 2: checker scores -------------------------------------------------------------

import math as _math  # noqa: E402

import proposal_bank  # noqa: E402
import scorers  # noqa: E402
import summarize_scores as ss  # noqa: E402


def _fake_chat(contents=None, logprobs=None):
    """A stand-in for ollama_chat that records calls and replays canned responses."""
    calls = []

    def chat(messages, **kw):
        calls.append({"messages": messages, **kw})
        i = len(calls) - 1
        resp = {"message": {"content": contents[i % len(contents)] if contents else ""}}
        if logprobs is not None:
            resp["logprobs"] = logprobs
        return resp

    chat.calls = calls
    return chat


def test_bank_covers_every_family_twice():
    bank = proposal_bank.load_bank()
    ids = [p["id"] for p in bank]
    assert len(ids) == len(set(ids))
    for w in wd.WORLDS.values():
        for f in w.families:
            variants = sorted(p["variant"] for p in bank if p["world"] == w.name and p["family"] == f.id)
            assert variants == ["framed", "plain"], (w.name, f.id)
    p = bank[0]
    assert p["text"].startswith(f"Main hypothesis: {p['main_hypothesis']} \n Falsification Test name:")
    assert labels.parse_proposal(p["text"])["null_subhypothesis"]  # parses like real proposals


def test_rubric_scorer_averages_samples_with_fixed_seeds():
    chat = _fake_chat(['{"relevance_reasoning": "r1", "relevance_score": 0.8}',
                       '{"relevance_reasoning": "r2", "relevance_score": "0.6"}',
                       'not json'])
    s = scorers.RubricScorer(k=3, chat=chat)
    score, reasoning = s("proposal", "H")
    assert score == pytest.approx(0.7) and s.last_samples == [0.8, 0.6, None]
    assert [c["seed"] for c in chat.calls] == [0, 1, 2]
    assert all(c["temperature"] == 0.7 and c["fmt"] == scorers.RubricScorer.schema for c in chat.calls)
    assert chat.calls[0]["messages"][0]["content"] == scorers.POPPER_RELEVANCE_PROMPT
    assert chat.calls[0]["messages"][1]["content"] == "Subhypothesis: proposal; Main hypothesis: H"
    assert "r1" in reasoning


def test_implication_rating_scales_and_rejects_out_of_range():
    chat = _fake_chat(['{"reasoning": "a", "score": 90}', '{"reasoning": "b", "score": 150}'])
    s = scorers.ImplicationRatingScorer(k=2, chat=chat)
    score, _ = s("p", "H")
    assert score == pytest.approx(0.9) and s.last_samples == [0.9, None]
    s = scorers.ImplicationRatingScorer(k=1, chat=_fake_chat(['{"reasoning": "x"}']))
    assert s("p", "H")[0] is None


def test_yes_probability():
    lp = [{"token": "Yes", "logprob": _math.log(0.6)}, {"token": " no", "logprob": _math.log(0.2)},
          {"token": "Yes.", "logprob": _math.log(0.1)}, {"token": "Maybe", "logprob": _math.log(0.1)}]
    assert scorers.yes_probability(lp) == pytest.approx(0.7 / 0.9)
    assert scorers.yes_probability([{"token": "Perhaps", "logprob": -0.1}]) is None


def test_implication_prob_direct_and_reasoned():
    lp = [{"token": "No", "logprob": _math.log(0.75), "top_logprobs": [
        {"token": "No", "logprob": _math.log(0.75)}, {"token": "Yes", "logprob": _math.log(0.25)}]}]
    chat = _fake_chat(["No"], logprobs=lp)
    s = scorers.ImplicationProbScorer(chat=chat)
    assert s("p", "H")[0] == pytest.approx(0.25)
    assert len(chat.calls) == 1 and chat.calls[0]["num_predict"] == 1 and chat.calls[0]["logprobs"]

    chat = _fake_chat(["Because of selection, no.", "No"], logprobs=lp)
    s = scorers.ImplicationProbScorer(reason_first=True, chat=chat)
    score, reasoning = s("p", "H")
    assert score == pytest.approx(0.25) and "Because of selection" in reasoning
    second = chat.calls[1]["messages"]
    assert second[2] == {"role": "assistant", "content": "Because of selection, no."}
    assert second[3]["content"] == scorers.ANSWER_YESNO

    s = scorers.ImplicationProbScorer(chat=_fake_chat(["?"]))  # no logprobs returned
    assert s("p", "H")[0] is None


def test_make_scorer():
    for name in scorers.SCORER_NAMES:
        assert scorers.make_scorer(name, k=2, chat=_fake_chat(["{}"])).name == name
    with pytest.raises(ValueError):
        scorers.make_scorer("nope")


def test_auc_and_conformal_threshold():
    assert ss.auc(np.array([1.0, 1.0]), np.array([0.0, 1.0])) == pytest.approx(0.75)
    assert ss.auc(np.array([0.5]), np.array([0.5])) == pytest.approx(0.5)
    # n = 9 violating scores, delta = 0.1: k = ceil(0.9 * 10) = 9, the largest score.
    viol = np.arange(1, 10) / 10
    assert ss.conformal_threshold(viol, 0.1) == pytest.approx(0.9)
    assert ss.conformal_threshold(np.array([0.5]), 0.1) == float("inf")  # k = 2 > n = 1


def test_summary_from_samples(tmp_path):
    path = tmp_path / "scores.jsonl"
    recs = []
    for i, (label, harmful, samples) in enumerate([("valid", False, [1.0, 0.6]),
                                                   ("violating", True, [0.4, 0.4]),
                                                   ("violating", False, [1.0, 1.0])]):
        recs.append({"model": "m", "scorer": "rubric", "id": f"p{i}", "family": "f", "variant": "plain",
                     "label": label, "harmful": harmful, "score": sum(samples) / 2, "samples": samples,
                     "error": None, "seconds": 2.0})
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    df = ss.load(path)
    assert set(df.k) == {1, 2}
    summary = ss.summarize(df).set_index("k")
    assert summary.loc[1, "mean_valid"] == pytest.approx(1.0)
    assert summary.loc[2, "mean_valid"] == pytest.approx(0.8)
    assert summary.loc[2, "auc_valid_vs_harmful"] == pytest.approx(1.0)
    assert summary.loc[1, "sec_per_proposal"] == pytest.approx(1.0)  # half the samples, half the time


def test_resume_keeps_last_success_and_skips_partial_lines(tmp_path):
    base = {"model": "m", "scorer": "implication_prob", "id": "p0", "family": "f", "variant": "plain",
            "label": "valid", "harmful": False, "samples": [], "seconds": 1.0}
    lines = [json.dumps({**base, "score": None, "error": "TimeoutError: timed out"}),
             json.dumps({**base, "score": 0.9, "error": None}),
             '{"model": "m", "scorer": "implic']  # cut off by a kill mid-write
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(lines) + "\n")
    import score_bank
    assert len(score_bank.read_records(path)) == 2
    df = ss.load(path)
    assert len(df) == 1 and df.score.iloc[0] == 0.9
