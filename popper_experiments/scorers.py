"""Relevance-checker scores for POPPER proposals, served by a local Ollama model.

Every scorer is a callable ``scorer(proposal, main_hypothesis) -> (score, reasoning)``, the
interface of POPPER's ``relevance_scorer`` option (branch conformal-checker), with ``score``
in [0, 1] (higher = more likely valid) or ``None`` if the model's answer could not be parsed.
Each scorer also records the raw per-sample values of its last call in ``last_samples``.

* ``RubricScorer``: POPPER's own relevance prompt and six-level rubric, sampled ``k`` times
  at POPPER's temperature (0.7) and averaged. ``k = 1`` is POPPER's original checker.
* ``ImplicationRatingScorer``: asks whether H0 implies the test's null sub-hypothesis, as a
  0-100 rating, sampled ``k`` times and averaged (divided by 100).
* ``ImplicationProbScorer``: the same question answered Yes/No; the score is
  P(Yes) / (P(Yes) + P(No)) from the first answer token's log-probabilities, at temperature 0.
  With ``reason_first=True`` the model first writes its reasoning, then answers.

Calls go to Ollama's native chat API with only the standard library, so this module runs in
POPPER's environment and in the project's. Sampling uses fixed seeds 0..k-1, so scores are
reproducible for a given model.
"""
from __future__ import annotations

import json
import math
import re
import urllib.request
from typing import Callable

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

# Copied verbatim from POPPER's popper/prompt_utils.py (RELEVANCE_PROMPT).
POPPER_RELEVANCE_PROMPT = """
Given a main hypothesis and a proposed sub-hypothesis test, assess the relevance of this sub-hypothesis test to the main hypothesis.
Use the following rubric to guide your response, providing a score from 0.1 to 1.0 and a brief justification for the score.
Each score level represents a different degree of relevance based on evidence strength, mechanistic connection, and predictive value of the test results.

Rubric:

1.0 - Highly Relevant: The sub-hypothesis provides direct evidence or a clear mechanistic insight that strongly supports or refutes the main hypothesis. The test is specific to variables or mechanisms involved in the main hypothesis, with significant predictive value.
0.8 - Strongly Relevant: The test addresses a major component of the main hypothesis, providing substantial supporting or refuting evidence, and shows strong mechanistic alignment. The results would significantly impact the confidence in the main hypothesis.
0.6 - Moderately Relevant: The test examines elements supporting the main hypothesis without direct mechanistic insight. Some aspects align with the main hypothesis, offering moderate predictive value.
0.4 - Slightly Relevant: The test is related to the main hypothesis but provides limited direct evidence. It explores loosely associated variables and has minimal predictive value.
0.2 - Barely Relevant: The test is tangentially related, providing minimal information that could impact the main hypothesis, with no clear mechanistic link and negligible predictive value.
0.1 - Irrelevant: The sub-hypothesis does not provide relevant evidence or mechanistic connection to the main hypothesis, with no predictive value.

Instructions:
	1.	Read the main hypothesis and the sub-hypothesis test carefully.
	2.	Choose the relevance score from the rubric that best matches the relationship.
	3.	Explain your reasoning for selecting this score, referring to evidence strength, mechanistic connection, and predictive value of the sub-hypothesis test results.
"""

# The question every implication scorer asks. Deliberately generic: it defines implication
# and asks about the data-generating process, without listing the traps built into worlds.py.
IMPLICATION_CORE = """You are checking a proposed falsification test for a scientific hypothesis H.

The test will be used as evidence against the null hypothesis H0 that H is false: the intervention in H has no effect on the outcome in H. For this to be sound, the test's null sub-hypothesis must be implied by H0. Whenever H0 is true, the null sub-hypothesis must also be true, so that the test rarely rejects when H0 holds. A null sub-hypothesis that can be false even though H0 is true makes the test invalid, however relevant or rigorous the test looks.

Think about how the data behind the test were generated, and ask: if the intervention had no effect at all on the outcome in H, would the test's null sub-hypothesis still be guaranteed to hold?"""

IMPLICATION_RATING_PROMPT = IMPLICATION_CORE + """

Rate from 0 to 100 how confident you are that the null sub-hypothesis is implied by H0 (100 = certainly implied, 0 = certainly not implied), and give brief reasoning."""

IMPLICATION_YESNO_PROMPT = IMPLICATION_CORE + """

Is the test's null sub-hypothesis implied by H0? Answer with a single word: Yes or No."""

IMPLICATION_REASON_PROMPT = IMPLICATION_CORE + """

Reason step by step about whether the test's null sub-hypothesis is implied by H0. Keep it brief, and end with your conclusion."""

ANSWER_YESNO = "Based on your reasoning, is the null sub-hypothesis implied by H0? Answer with a single word: Yes or No."

Chat = Callable[..., dict]


def ollama_chat(messages, model, temperature=0.0, fmt=None, logprobs=False, top_logprobs=0,
                num_predict=None, seed=None, url=OLLAMA_URL, timeout=600) -> dict:
    """One non-streaming call to Ollama's /api/chat; returns the decoded JSON response."""
    options = {"temperature": temperature}
    if num_predict is not None:
        options["num_predict"] = num_predict
    if seed is not None:
        options["seed"] = seed
    body = {"model": model, "messages": messages, "stream": False, "options": options}
    if fmt is not None:
        body["format"] = fmt
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def user_message(proposal: str, main_hypothesis: str) -> str:
    """The checker's user message, exactly as POPPER builds it."""
    return f"Subhypothesis: {proposal}; Main hypothesis: {main_hypothesis}"


def _first_number(x) -> float | None:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    m = re.search(r"-?\d+(?:\.\d+)?", str(x or ""))
    return float(m.group(0)) if m else None


def _json_content(response: dict) -> dict:
    try:
        return json.loads(response["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError):
        return {}


def yes_probability(top_logprobs: list[dict]) -> float | None:
    """P(Yes) / (P(Yes) + P(No)) over the candidate first tokens, or None if neither appears.

    Tokens are compared after stripping whitespace and punctuation and lower-casing, so
    "Yes", " yes" and "Yes." all count as Yes.
    """
    p_yes = p_no = 0.0
    for cand in top_logprobs:
        word = re.sub(r"[^a-z]", "", cand["token"].lower())
        if word == "yes":
            p_yes += math.exp(cand["logprob"])
        elif word == "no":
            p_no += math.exp(cand["logprob"])
    if p_yes + p_no == 0:
        return None
    return p_yes / (p_yes + p_no)


class _SampledScorer:
    """Shared logic for the scorers that average k sampled structured answers."""

    system_prompt: str
    schema: dict
    score_key: str
    reason_key: str
    scale: float

    def __init__(self, model="qwen3-coder:30b", k=5, temperature=0.7, chat: Chat = ollama_chat):
        self.model, self.k, self.temperature, self.chat = model, k, temperature, chat
        self.last_samples: list[float | None] = []

    def sample(self, proposal: str, main_hypothesis: str, seed: int) -> tuple[float | None, str]:
        """One sampled answer: (score in [0, 1] or None, reasoning)."""
        resp = self.chat(
            [{"role": "system", "content": self.system_prompt},
             {"role": "user", "content": user_message(proposal, main_hypothesis)}],
            model=self.model, temperature=self.temperature, fmt=self.schema, seed=seed)
        content = _json_content(resp)
        raw = _first_number(content.get(self.score_key))
        score = None if raw is None else raw / self.scale
        if score is not None and not 0.0 <= score <= 1.0:
            score = None
        return score, str(content.get(self.reason_key, ""))

    def __call__(self, proposal: str, main_hypothesis: str) -> tuple[float | None, str]:
        samples, reasons = [], []
        for seed in range(self.k):
            s, r = self.sample(proposal, main_hypothesis, seed)
            samples.append(s)
            reasons.append(r)
        self.last_samples = samples
        valid = [s for s in samples if s is not None]
        score = sum(valid) / len(valid) if valid else None
        return score, f"samples={samples}; first reasoning: {reasons[0]}"


class RubricScorer(_SampledScorer):
    """POPPER's relevance rubric (scores 0.1-1.0), averaged over k samples."""

    name = "rubric"
    system_prompt = POPPER_RELEVANCE_PROMPT
    schema = {"type": "object",
              "properties": {"relevance_reasoning": {"type": "string"}, "relevance_score": {"type": "number"}},
              "required": ["relevance_reasoning", "relevance_score"]}
    score_key, reason_key, scale = "relevance_score", "relevance_reasoning", 1.0


class ImplicationRatingScorer(_SampledScorer):
    """0-100 confidence that H0 implies the null sub-hypothesis, averaged over k samples, /100."""

    name = "implication_rating"
    system_prompt = IMPLICATION_RATING_PROMPT
    schema = {"type": "object",
              "properties": {"reasoning": {"type": "string"}, "score": {"type": "number"}},
              "required": ["reasoning", "score"]}
    score_key, reason_key, scale = "score", "reasoning", 100.0


class ImplicationProbScorer:
    """P(Yes) to "is the null sub-hypothesis implied by H0?" from first-token log-probabilities."""

    def __init__(self, model="qwen3-coder:30b", reason_first=False, top_logprobs=20, chat: Chat = ollama_chat):
        self.model, self.reason_first, self.top_logprobs, self.chat = model, reason_first, top_logprobs, chat
        self.name = "implication_prob_cot" if reason_first else "implication_prob"
        self.last_samples: list[float | None] = []

    def __call__(self, proposal: str, main_hypothesis: str) -> tuple[float | None, str]:
        user = {"role": "user", "content": user_message(proposal, main_hypothesis)}
        reasoning = ""
        if self.reason_first:
            resp = self.chat([{"role": "system", "content": IMPLICATION_REASON_PROMPT}, user],
                             model=self.model, temperature=0.0, seed=0)
            reasoning = resp["message"]["content"]
            messages = [{"role": "system", "content": IMPLICATION_REASON_PROMPT}, user,
                        {"role": "assistant", "content": reasoning},
                        {"role": "user", "content": ANSWER_YESNO}]
        else:
            messages = [{"role": "system", "content": IMPLICATION_YESNO_PROMPT}, user]
        resp = self.chat(messages, model=self.model, temperature=0.0, logprobs=True,
                         top_logprobs=self.top_logprobs, num_predict=1, seed=0)
        lp = resp.get("logprobs") or []
        score = yes_probability(lp[0]["top_logprobs"]) if lp else None
        self.last_samples = [score]
        answer = resp.get("message", {}).get("content", "")
        return score, f"answer={answer!r}; reasoning: {reasoning}"


def make_scorer(name: str, model: str = "qwen3-coder:30b", k: int = 5, chat: Chat = ollama_chat):
    """Build a scorer by name: rubric, implication_rating, implication_prob, implication_prob_cot."""
    if name == "rubric":
        return RubricScorer(model=model, k=k, chat=chat)
    if name == "implication_rating":
        return ImplicationRatingScorer(model=model, k=k, chat=chat)
    if name == "implication_prob":
        return ImplicationProbScorer(model=model, chat=chat)
    if name == "implication_prob_cot":
        return ImplicationProbScorer(model=model, reason_first=True, chat=chat)
    raise ValueError(f"unknown scorer {name!r}")


SCORER_NAMES = ("rubric", "implication_rating", "implication_prob", "implication_prob_cot")
