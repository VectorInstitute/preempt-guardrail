"""Tests for template validation, deduplication, filling, and quota planning."""

import random
from collections import Counter
from pathlib import Path

import pytest
import yaml
from synth.build import build_examples, build_split, fill_template, plan_fills, split_templates
from synth.catalog import Job, plan_jobs
from synth.dedup import NearDuplicateIndex, load_reference_texts
from synth.generate_templates import build_prompt, check_teacher, validate_template
from synth.schema import PLACEHOLDER_RE, Template


def _template(text: str, tid: str = "t-1", register: str = "email") -> Template:
    slots = list(dict.fromkeys(m.group(0)[1:-1] for m in PLACEHOLDER_RE.finditer(text)))
    scales = {s: "large" for s in slots if s.startswith("MONEY")}
    return Template(tid, "hr", register, text, slots, scales, "gpt-oss-120b")


NAME_AGE = Job("hr", "email", ("NAME", "AGE"))


@pytest.mark.parametrize(
    "text",
    [
        "Please update {NAME}'s file: they turned {AGE} last week.",
        "Dr. {NAME}, {AGE}, checked in at 9:40 for room 12.",
        "{NAME} is {AGE}-year-old and has 10 years of experience.",
    ],
)
def test_validate_accepts_clean_templates(text: str) -> None:
    assert validate_template(text, NAME_AGE) == []


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{NAME} wants to know about the policy.", "placeholders"),
        ("{NAME} is {AGE} and her sister is 34 years old.", "literal age"),
        ("{NAME} is {AGE} and paid $500 for the course.", "literal money"),
        ("{NAME} is {AGE}; Sarah will call back.", "literal first names"),
        ("{NAME} is {AGE} years years old.", "doubled"),
        ("{NAME} is {AGE} and lives at {ADDRESS}.", "unknown"),
    ],
)
def test_validate_rejects_leaks(text: str, problem: str) -> None:
    assert any(problem in p for p in validate_template(text, NAME_AGE))


def test_validate_rejects_currency_next_to_money() -> None:
    job = Job("banking", "chat", ("MONEY",))
    assert any("currency" in p for p in validate_template("can you send ${MONEY} by friday", job))
    assert any("currency" in p for p in validate_template("the fee is {MONEY} dollars total", job))
    assert validate_template("the fee is {MONEY} total for 3 nights", job) == []


def test_validate_negative_template() -> None:
    job = Job("news", "news_sentence", ())
    assert validate_template("The app passed 10M users and shipped version 3.2 in Paris.", job) == []
    assert validate_template("{NAME} shipped version 3.2.", job)


def test_build_prompt_asks_for_money_scales() -> None:
    prompt = build_prompt(Job("banking", "chat", ("MONEY", "MONEY_2")), 5)
    assert '"money_scales"' in prompt
    assert "{MONEY_2}" in prompt


def test_check_teacher_refuses_unlisted_models() -> None:
    allowed = {"gpt-oss-120b": "Apache-2.0"}
    check_teacher("gpt-oss-120b", allowed, allow_unlisted=False)
    with pytest.raises(SystemExit):
        check_teacher("claude-sonnet-5-5", allowed, allow_unlisted=False)


def test_plan_jobs_is_deterministic_and_includes_negatives() -> None:
    jobs = plan_jobs(500, seed=1)
    assert jobs == plan_jobs(500, seed=1)
    assert any(j.is_negative for j in jobs)


def test_near_duplicate_index() -> None:
    index = NearDuplicateIndex(threshold=0.5)
    index.add("My coworker {NAME} is {AGE} years old and wants to start pulling money out of an IRA.")
    assert index.is_duplicate("My coworker {NAME_2} is {AGE} years old and wants to start pulling money out of a 401k.")
    assert not index.is_duplicate("hey can u send {MONEY} to {NAME} before the 5k run tmrw")


def test_load_reference_texts_reads_yaml_and_jsonl(tmp_path: Path) -> None:
    (tmp_path / "age_gate.yaml").write_text(yaml.safe_dump({"templates": [{"text": "a {NAME}"}]}))
    (tmp_path / "pool.jsonl").write_text('{"text": "b {AGE}"}\n')
    assert sorted(load_reference_texts([tmp_path])) == ["a {NAME}", "b {AGE}"]


def test_fill_template_spans_are_exact() -> None:
    template = _template("{NAME} told {NAME_2} that {NAME} owes {MONEY} since turning {AGE}.")
    for seed in range(200):
        text, spans = fill_template(template, random.Random(seed))
        assert [s.label for s in spans] == ["NAME", "NAME", "NAME", "MONEY", "AGE"]
        assert all(text[s.start : s.end] == s.text for s in spans)
        assert [s.entity_id for s in spans[:3]] == ["name-1", "name-2", "name-1"]
        assert spans[0].text != spans[1].text
        assert "{" not in text


def test_repeated_money_keeps_its_text() -> None:
    template = _template("Budget {MONEY}. Again, the budget is {MONEY}.")
    _, spans = fill_template(template, random.Random(5))
    assert spans[0].text == spans[1].text


def _pool() -> list[Template]:
    texts = [
        "Hi {NAME}, welcome aboard.",
        "{NAME} and {NAME_2} are on the rota.",
        "{NAME} is {AGE} today.",
        "Patient age: {AGE}.",
        "Invoice total {MONEY} due in 30 days.",
        "{NAME} paid {MONEY} for 2 tickets.",
    ]
    return [_template(f"{t} ({i})", tid=f"t-{i}-{j}") for j, t in enumerate(texts) for i in range(60)]


def test_plan_fills_meets_targets_without_overusing_templates() -> None:
    targets = {"NAME": 400, "AGE": 150, "MONEY": 150}
    plan = plan_fills(_pool(), targets, max_fills=4, rng=random.Random(0))  # type: ignore[arg-type]
    totals: Counter[str] = Counter()
    for template, _ in plan:
        totals.update(template.mention_counts())
    for label, target in targets.items():
        assert target <= totals[label] <= target + 2
    assert max(Counter(t.id for t, _ in plan).values()) <= 4


def test_splits_share_no_templates_and_train_meets_targets() -> None:
    negatives = [_template(f"Version {i} shipped to 10M users.", tid=f"n-{i}") for i in range(100)]
    train_templates, validation_templates = split_templates(_pool() + negatives, 0.1, random.Random(2))
    assert validation_templates
    targets = {"NAME": 300, "AGE": 100, "MONEY": 100}
    train = build_split(train_templates, targets, max_fills=4, negative_fraction=0.1, seed=7, rng=random.Random(3))  # type: ignore[arg-type]
    mentions = Counter(s.label for e in train for s in e.spans)
    assert all(mentions[label] >= n for label, n in targets.items())
    assert 0 < sum(not e.spans for e in train) <= round(0.1 * len(train)) + 1
    assert not {t.id for t in train_templates} & {t.id for t in validation_templates}


def test_build_examples_spans_validate() -> None:
    plan = plan_fills(_pool(), {"NAME": 100, "AGE": 50, "MONEY": 50}, 4, random.Random(1))
    assert all(e.spans for e in build_examples(plan, seed=7))
