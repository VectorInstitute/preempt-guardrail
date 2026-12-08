"""Fill pooled templates into a labeled NER training set that meets per-type quotas.

Quotas count entity mentions, not texts: a text with {NAME} and {AGE} adds one
to each. Templates are drawn so no type overshoots its quota by much, each
template is used at most ``max_fills_per_template`` times, and negatives (no
PII) are added as a fraction of the positive texts. The train/validation split
is by template, so no template appears in both.

Usage (from the ``pii-train/`` directory)::

    uv run --group pii-train python -m synth.build
    uv run --group pii-train python -m synth.build --exclude ../pii-bench/templates
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import version
from pathlib import Path

import yaml

from synth.dedup import NearDuplicateIndex, load_reference_texts
from synth.fillers import Person, choose_name_format, render_name, repeat_name, sample_age, sample_money, sample_person
from synth.generate_templates import load_pool
from synth.schema import ENTITY_TYPES, PLACEHOLDER_RE, EntityType, Example, Span, Template, slot_label


logger = logging.getLogger(__name__)

TRAIN_DIR = Path(__file__).resolve().parent.parent


@dataclass
class _NameSlot:
    person: Person
    first_format: str


@dataclass
class _ItemState:
    names: dict[str, _NameSlot] = field(default_factory=dict)
    values: dict[str, tuple[str, str]] = field(default_factory=dict)


def _new_person(rng: random.Random, taken: set[str]) -> Person:
    person = sample_person(rng)
    for _ in range(10):
        if person.first not in taken and person.last not in taken:
            break
        person = sample_person(rng)
    return person


def fill_template(template: Template, rng: random.Random) -> tuple[str, list[Span]]:
    """Substitute every placeholder and return the text with exact spans.

    A repeated placeholder is the same entity: a repeated {NAME} is usually
    shortened to the first name, and a repeated {AGE} or {MONEY} keeps its text.
    """
    state = _ItemState()
    parts: list[str] = []
    spans: list[Span] = []
    cursor = length = 0

    for match in PLACEHOLDER_RE.finditer(template.text):
        token = match.group(0)[1:-1]
        label = slot_label(token)
        if label == "NAME":
            if token in state.names:
                slot = state.names[token]
                text, fmt = repeat_name(slot.person, slot.first_format, rng)
            else:
                taken = {n for s in state.names.values() for n in (s.person.first, s.person.last)}
                person = _new_person(rng, taken)
                fmt = choose_name_format(rng, template.register)
                if person.native and fmt not in {"first", "last"}:
                    fmt = "full"
                state.names[token] = _NameSlot(person, fmt)
                text = render_name(person, fmt)
        else:
            if token not in state.values:
                scale = template.money_scales.get(token, "medium")
                state.values[token] = sample_age(rng) if label == "AGE" else sample_money(rng, scale)
            text, fmt = state.values[token]

        literal = template.text[cursor : match.start()]
        parts.extend((literal, text))
        length += len(literal)
        index = match.group(2) or "1"
        spans.append(Span(length, length + len(text), label, text, f"{label.lower()}-{index}", fmt))
        length += len(text)
        cursor = match.end()

    parts.append(template.text[cursor:])
    return "".join(parts), spans


def validate_example(example: Example) -> list[str]:
    """Return problems with a built example; empty means valid."""
    problems = [
        f"span {s.start}:{s.end} does not match {s.text!r}"
        for s in example.spans
        if example.text[s.start : s.end] != s.text
    ]
    if PLACEHOLDER_RE.search(example.text):
        problems.append("unfilled placeholder left in text")
    ordered = sorted(example.spans, key=lambda s: s.start)
    if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
        problems.append("overlapping spans")
    return problems


def _signature(template: Template) -> tuple[int, ...]:
    counts = template.mention_counts()
    return tuple(counts[label] for label in ENTITY_TYPES)


def plan_fills(
    templates: list[Template],
    targets: dict[EntityType, int],
    max_fills: int,
    rng: random.Random,
    used: Counter[str] | None = None,
) -> list[tuple[Template, int]]:
    """Choose (template, fill index) pairs until every mention quota is met.

    Templates are grouped by how many of each type they contain. A group is
    eligible only while every type it contains is still under quota, so
    finishing NAME early doesn't keep adding names through NAME+AGE templates.
    ``used`` carries fill counts across calls so a top-up pass continues the
    fill indices and respects ``max_fills``.
    """
    used = Counter() if used is None else used
    groups: defaultdict[tuple[int, ...], list[Template]] = defaultdict(list)
    for template in templates:
        if used[template.id] < max_fills:
            groups[_signature(template)].append(template)
    for members in groups.values():
        rng.shuffle(members)
    deficit = {label: targets.get(label, 0) for label in ENTITY_TYPES}
    plan: list[tuple[Template, int]] = []

    while any(v > 0 for v in deficit.values()):
        weights: dict[tuple[int, ...], float] = {}
        for sig, members in groups.items():
            if not members or any(n and deficit[label] <= 0 for n, label in zip(sig, ENTITY_TYPES)):
                continue
            gain = sum(n * deficit[label] / targets[label] for n, label in zip(sig, ENTITY_TYPES) if deficit[label] > 0)
            if gain > 0:
                weights[sig] = gain * len(members)
        if not weights:
            break
        sig = rng.choices(list(weights), weights=list(weights.values()))[0]
        members = groups[sig]
        template = members[rng.randrange(len(members))]
        plan.append((template, used[template.id]))
        used[template.id] += 1
        if used[template.id] >= max_fills:
            members.remove(template)
        for n, label in zip(sig, ENTITY_TYPES):
            deficit[label] -= n
    return plan


def build_examples(plan: list[tuple[Template, int]], seed: int, seen: set[str] | None = None) -> list[Example]:
    """Fill each planned (template, index) pair, skipping texts already in ``seen``."""
    examples: list[Example] = []
    seen = set() if seen is None else seen
    for template, k in plan:
        item_seed = f"{seed}-{template.id}-{k}"
        text, spans = fill_template(template, random.Random(item_seed))
        if text in seen:
            continue
        seen.add(text)
        example = Example(
            f"{template.id}-{k:02d}", template.id, template.domain, template.register, item_seed, text, spans
        )
        problems = validate_example(example)
        if problems:
            raise ValueError(f"{example.id} failed validation: {problems}")
        examples.append(example)
    return examples


def split_templates(
    templates: list[Template], validation_fraction: float, rng: random.Random
) -> tuple[list[Template], list[Template]]:
    """Hold out a share of templates so no template is filled on both sides."""
    shuffled = sorted(templates, key=lambda t: t.id)
    rng.shuffle(shuffled)
    n_held_out = round(len(shuffled) * validation_fraction)
    return shuffled[n_held_out:], shuffled[:n_held_out]


def build_split(
    templates: list[Template],
    targets: dict[EntityType, int],
    *,
    max_fills: int,
    negative_fraction: float,
    seed: int,
    rng: random.Random,
) -> list[Example]:
    """Fill one split's templates to its mention quotas, plus negatives.

    Duplicate fills are dropped, so short templates such as "Age: {AGE}" can
    leave a type under quota. Top-up passes refill the shortfall.
    """
    positives = [t for t in templates if t.slots]
    negatives = [t for t in templates if not t.slots]
    used: Counter[str] = Counter()
    seen: set[str] = set()
    examples: list[Example] = []
    deficit = dict(targets)
    for _ in range(5):
        plan = plan_fills(positives, deficit, max_fills, rng, used)
        if not plan:
            break
        examples.extend(build_examples(plan, seed, seen))
        mentions = Counter(s.label for e in examples for s in e.spans)
        deficit = {label: n - mentions[label] for label, n in targets.items()}
        if all(v <= 0 for v in deficit.values()):
            break
    short = {label: v for label, v in deficit.items() if v > 0}
    if short:
        logger.warning("pool too small to meet quotas; short by %s. Generate more templates.", short)

    # A negative has no slots, so each template yields exactly one distinct text.
    n_negative = round(len(examples) * negative_fraction)
    rng.shuffle(negatives)
    if len(negatives) < n_negative:
        logger.warning("only %d negative templates, wanted %d; generate more", len(negatives), n_negative)
    examples.extend(build_examples([(t, 0) for t in negatives[:n_negative]], seed, seen))
    rng.shuffle(examples)
    return examples


def summarize(examples: list[Example]) -> dict[str, object]:
    """Count mentions, formats, and negatives for a quick look at coverage."""
    mentions = Counter(s.label for e in examples for s in e.spans)
    formats = Counter(f"{s.label}:{s.surface_format}" for e in examples for s in e.spans)
    return {
        "texts": len(examples),
        "negatives": sum(1 for e in examples if not e.spans),
        "templates": len({e.template_id for e in examples}),
        "mentions": dict(mentions),
        "surface_formats": dict(sorted(formats.items())),
        "domains": dict(Counter(e.domain for e in examples).most_common()),
        "registers": dict(Counter(e.register for e in examples).most_common()),
    }


def _write_jsonl(path: Path, examples: list[Example]) -> None:
    with path.open("w") as f:
        for example in examples:
            f.write(json.dumps(example.to_json(), ensure_ascii=False) + "\n")


def main() -> None:
    """Build train and validation JSONL files plus a provenance manifest."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load((TRAIN_DIR / "config.yaml").read_text())
    build_cfg = config["build"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=Path, default=TRAIN_DIR / config["paths"]["pool"])
    parser.add_argument("--out-dir", type=Path, default=TRAIN_DIR / config["paths"]["out_dir"])
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="Benchmark template files or dirs.")
    parser.add_argument("--seed", type=int, default=build_cfg["seed"])
    args = parser.parse_args()

    templates = load_pool(args.pool)
    if not templates:
        raise SystemExit(f"no templates in {args.pool}; run synth.generate_templates first")
    allowed = config["teacher"]["allowed_models"]
    unlisted = sorted({t.teacher_model for t in templates} - set(allowed))
    if unlisted:
        raise SystemExit(f"pool contains templates from teachers not in allowed_models: {unlisted}")

    reference = NearDuplicateIndex(config["generation"]["near_duplicate_threshold"])
    for text in load_reference_texts(args.exclude):
        reference.add(text)
    before = len(templates)
    templates = [t for t in templates if not reference.is_duplicate(t.text)]
    if before != len(templates):
        logger.info("dropped %d templates close to the benchmark", before - len(templates))

    rng = random.Random(args.seed)
    fraction = build_cfg["validation_fraction"]
    train_templates, validation_templates = split_templates(templates, fraction, rng)
    # Targets are for train; validation gets the same proportions, scaled down.
    targets: dict[EntityType, int] = build_cfg["mention_targets"]
    validation_targets = {label: math.ceil(n * fraction / (1 - fraction)) for label, n in targets.items()}
    build = partial(
        build_split,
        max_fills=build_cfg["max_fills_per_template"],
        negative_fraction=build_cfg["negative_fraction"],
        seed=args.seed,
        rng=rng,
    )
    train = build(train_templates, targets)
    validation = build(validation_templates, validation_targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.out_dir / "train.jsonl", train)
    _write_jsonl(args.out_dir / "validation.jsonl", validation)
    teachers = Counter(t.teacher_model for t in templates)
    manifest = {
        "seed": args.seed,
        "pool": str(args.pool.relative_to(TRAIN_DIR) if args.pool.is_relative_to(TRAIN_DIR) else args.pool),
        "teachers": {model: {"templates": n, "license": allowed[model]} for model, n in teachers.items()},
        "name_source": f"Faker {version('faker')} (MIT)",
        "excluded_reference_templates": len(reference),
        "targets": targets,
        "train": summarize(train),
        "validation": summarize(validation),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    logger.info("train %s", manifest["train"])
    logger.info("validation %d texts -> %s", len(validation), args.out_dir)


if __name__ == "__main__":
    main()
