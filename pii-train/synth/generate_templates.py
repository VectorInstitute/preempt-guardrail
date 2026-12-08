"""Ask the teacher model for placeholder templates and append them to the pool.

The teacher writes wording only. It never writes a concrete name, age, or
amount, so labels come from where the placeholders land after filling.
Templates that leak literal PII, or that are near-duplicates of the pool or of
the benchmark templates, are rejected.

Usage (from the ``pii-train/`` directory)::

    uv run --group pii-train python -m synth.generate_templates
    uv run --group pii-train python -m synth.generate_templates --target-templates 200 \
        --exclude ../pii-bench/templates
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TextIO

import yaml
from dotenv import load_dotenv
from faker.providers.person.en_GB import Provider as GBPersonProvider
from faker.providers.person.en_US import Provider as USPersonProvider

from synth.catalog import DOMAINS, REGISTERS, Job, plan_jobs
from synth.dedup import NearDuplicateIndex, load_reference_texts
from synth.llm import LLMSettings, TeacherClient
from synth.schema import MONEY_SCALES, PLACEHOLDER_RE, MoneyScale, Template, slot_label


logger = logging.getLogger(__name__)

TRAIN_DIR = Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = (
    "You write TEMPLATES for a named-entity-recognition training set. A template is a short, "
    "realistic piece of text with typed placeholders that code will later replace with values. "
    "You never write a real or made-up person's name, age, or money amount yourself.\n"
    "Placeholder rules:\n"
    "- {NAME} becomes a person's name in some form (full name, first name, 'J. Smith'). You may "
    "put a title before it ('Dr. {NAME}') or a possessive after it ('{NAME}'s').\n"
    "- {AGE} becomes only a number such as 42 or forty-two. Write the context yourself: "
    "'{AGE} years old', '{AGE}-year-old', 'aged {AGE}', 'turns {AGE}', 'Age: {AGE}', '{AGE}yo'.\n"
    "- {MONEY} becomes a complete amount including its currency, such as $1,200, EUR 450, "
    "2.5M, 1.200,50 €, or 50 grand. Never write a currency symbol, code, or word right next to it.\n"
    "- {NAME_2} or {MONEY_2} is a different person or amount from {NAME} or {MONEY}.\n"
    "- Outside placeholders, never write a person's name (not even for brands, streets, or "
    "companies), an age, or a money amount. Other numbers are welcome: counts, quantities, "
    "durations, percentages, dates, years, versions, order or room numbers.\n"
    "Return strict JSON only."
)

NEGATIVE_GUIDANCE = (
    "These templates must contain NO placeholders and NO personal names, ages, or money "
    "amounts. Instead each one includes one to three lookalikes that a careless tagger might "
    "mislabel, for example: '10M users', 'a 5k run', '42 pages', 'version 3.2', 'Room 18', "
    "'a 30-year mortgage', '10 years of experience', 'Model X200', 'a 2.5B-parameter model', "
    "'Route 66', a city or country name, a product name."
)

_SCALE_HELP = "small (under $100), medium ($100-$10k), large ($10k-$1M), huge (over $1M)"

# Literal PII outside placeholders. Placeholders are stripped before matching.
_MONEY_LEAK = re.compile(
    r"[$€£¥₹]\s?\d|\b\d[\d,.]*\s?(?:dollars?|bucks|euros?|pounds|yen|rupees|usd|eur|gbp|cad)\b"
    r"|\b(?:usd|eur|gbp|cad|inr|jpy)\s?\d",
    re.IGNORECASE,
)
_AGE_LEAK = re.compile(
    r"\b\d{1,3}\s?-?\s?(?:years?|yrs?)\s?-?\s?old\b|\b\d{1,3}\s?(?:y/o|yo)\b"
    r"|\baged?:?\s\d{1,3}\b|\bturn(?:s|ed|ing)?\s\d{1,3}\b",
    re.IGNORECASE,
)
_CURRENCY_NEXT_TO_MONEY = re.compile(
    r"(?:[$€£¥₹]|\b(?:usd|eur|gbp|cad|inr|jpy))\s?\{MONEY(?:_\d)?\}"
    r"|\{MONEY(?:_\d)?\}\s?(?:dollars?|bucks|euros?|pounds|yen|rupees|usd|eur|gbp|cad|k\b|m\b|million|billion)",
    re.IGNORECASE,
)
_YEARS_NEXT_TO_AGE = re.compile(r"\{AGE(?:_\d)?\}\s?(?:years?|yrs?)\s(?:years?|yrs?)", re.IGNORECASE)
_STRAY_BRACES = re.compile(r"\{(?!(?:NAME|AGE|MONEY)(?:_[2-9])?\})[^}]*\}")
_CAPITALIZED = re.compile(r"\b([A-Z][a-z]+)\b")

# Common first names that are also everyday words; they don't count as leaks.
_NAME_WORDS = frozenset(
    [
        "May",
        "June",
        "April",
        "August",
        "Will",
        "Grant",
        "Rose",
        "Mark",
        "Bill",
        "Summer",
        "Faith",
        "Hope",
        "Joy",
        "Grace",
        "Hunter",
        "Chase",
        "Lane",
        "Dawn",
        "Mercedes",
        "Jordan",
        "Paris",
        "Austin",
        "Dallas",
        "Florence",
        "Victoria",
        "Sydney",
        "Georgia",
        "Virginia",
        "Carolina",
        "Chelsea",
        "Brooklyn",
        "Madison",
        "Jackson",
        "Lincoln",
        "Washington",
        "Monday",
        "Christian",
        "Frank",
        "Sterling",
        "Rich",
        "Penny",
        "Ruby",
        "Pearl",
        "Amber",
        "Crystal",
        "Ivy",
        "Holly",
        "Iris",
        "Lily",
        "Daisy",
        "Violet",
        "Sky",
        "River",
        "Storm",
        "Major",
        "Price",
        "Bob",
        "Gene",
        "Guy",
        "Ray",
        "Sandy",
        "Pat",
        "Max",
        "Wade",
        "Drew",
        "Rob",
        "Sue",
        "Don",
        "Art",
        "Earl",
        "King",
        "Prince",
        "Duke",
    ]
)
_FIRST_NAMES = (frozenset(USPersonProvider.first_names) | frozenset(GBPersonProvider.first_names)) - _NAME_WORDS


def literal_name_leaks(text: str) -> list[str]:
    """Return capitalized words that are common first names."""
    stripped = PLACEHOLDER_RE.sub(" ", text)
    return sorted({word for word in _CAPITALIZED.findall(stripped) if word in _FIRST_NAMES})


def validate_template(text: str, job: Job) -> list[str]:
    """Return problems with a generated template; empty means valid."""
    problems: list[str] = []
    tokens = [m.group(0)[1:-1] for m in PLACEHOLDER_RE.finditer(text)]
    if set(tokens) != set(job.slots):
        problems.append(f"placeholders {sorted(set(tokens))} != required {sorted(job.slots)}")
    if any(tokens.count(t) > 2 for t in set(tokens)):
        problems.append("a placeholder appears more than twice")
    if _STRAY_BRACES.search(text):
        problems.append("unknown {...} placeholder")
    if not 15 <= len(text) <= 400:
        problems.append(f"length {len(text)} outside 15-400 characters")
    stripped = PLACEHOLDER_RE.sub(" ", text)
    if _MONEY_LEAK.search(stripped):
        problems.append("literal money amount outside a placeholder")
    if _AGE_LEAK.search(stripped):
        problems.append("literal age outside a placeholder")
    if _CURRENCY_NEXT_TO_MONEY.search(text):
        problems.append("currency written next to {MONEY}")
    if _YEARS_NEXT_TO_AGE.search(text):
        problems.append("doubled 'years' after {AGE}")
    leaks = literal_name_leaks(text)
    if leaks:
        problems.append(f"literal first names {leaks}")
    return problems


def build_prompt(job: Job, n: int) -> str:
    """Return the user prompt for one generation job."""
    lines = [
        f"Domain: {job.domain} - {DOMAINS[job.domain]}",
        f"Register: {job.register} - {REGISTERS[job.register]}",
    ]
    money_slots = [s for s in job.slots if slot_label(s) == "MONEY"]
    if job.is_negative:
        lines.append(NEGATIVE_GUIDANCE)
    else:
        slots = ", ".join(f"{{{s}}}" for s in job.slots)
        lines.append(
            f"Use exactly these placeholders in every template: {slots}. Each appears once, or twice "
            "when referring back to the same person or amount reads naturally. In about half the "
            "templates, also include one harmless lookalike (a count, duration, version, room number, "
            "city, or product)."
        )
    lines.append(
        f"Write {n} templates that differ in scenario, wording, and length (one line up to three "
        "sentences). Make them sound like real people and real systems, not like a benchmark."
    )
    item_shape = '{"text": "...", "notes": "what varies"'
    if money_slots:
        lines.append(f"For each money placeholder, give the magnitude the sentence implies: {_SCALE_HELP}.")
        scales = ", ".join(f'"{s}": "small|medium|large|huge"' for s in money_slots)
        item_shape += f', "money_scales": {{{scales}}}'
    lines.append(f'Respond with JSON of this exact shape: {{"templates": [{item_shape}}}, ...]}}')
    return "\n".join(lines)


def _parse_scales(raw: Any, job: Job) -> dict[str, MoneyScale]:
    given = raw if isinstance(raw, dict) else {}
    scales: dict[str, MoneyScale] = {}
    for slot in job.slots:
        if slot_label(slot) != "MONEY":
            continue
        value = str(given.get(slot, "medium")).lower()
        scales[slot] = value if value in MONEY_SCALES else "medium"
    return scales


def template_id(text: str) -> str:
    """Return a stable id derived from the template text."""
    return "t-" + hashlib.sha1(text.encode()).hexdigest()[:12]


def run_job(client: TeacherClient, job: Job, n: int, temperature: float) -> tuple[list[Template], int]:
    """Return valid templates for one job and the number rejected."""
    payload = client.complete_json(build_prompt(job, n), system=SYSTEM_PROMPT, temperature=temperature, max_tokens=4096)
    raw_items = payload.get("templates", [])
    accepted: list[Template] = []
    rejected = 0
    for item in raw_items if isinstance(raw_items, list) else []:
        text = str(item.get("text", "")).strip() if isinstance(item, dict) else ""
        problems = validate_template(text, job)
        if problems:
            rejected += 1
            logger.debug("rejected %r: %s", text, problems)
            continue
        slots = list(dict.fromkeys(m.group(0)[1:-1] for m in PLACEHOLDER_RE.finditer(text)))
        accepted.append(
            Template(
                id=template_id(text),
                domain=job.domain,
                register=job.register,
                text=text,
                slots=slots,
                money_scales=_parse_scales(item.get("money_scales"), job),
                teacher_model=client.settings.model,
                notes=str(item.get("notes", "")),
            )
        )
    return accepted, rejected


def load_pool(path: Path) -> list[Template]:
    """Read the template pool, or return an empty list if it doesn't exist."""
    if not path.exists():
        return []
    return [Template.from_json(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def check_teacher(model: str, allowed: dict[str, str], *, allow_unlisted: bool) -> None:
    """Refuse teachers whose license hasn't been cleared for an Apache-2.0 release."""
    if model in allowed or allow_unlisted:
        return
    raise SystemExit(
        f"teacher {model!r} is not in teacher.allowed_models in config.yaml. Add it with its "
        "license once cleared, or pass --allow-unlisted-teacher for a throwaway run."
    )


def main() -> None:
    """Generate templates until the pool reaches the target size."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load((TRAIN_DIR / "config.yaml").read_text())
    teacher_cfg, gen_cfg = config["teacher"], config["generation"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-templates", type=int, default=gen_cfg["target_templates"])
    parser.add_argument("--seed", type=int, default=gen_cfg["seed"])
    parser.add_argument("--pool", type=Path, default=TRAIN_DIR / config["paths"]["pool"])
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="Benchmark template files or dirs.")
    parser.add_argument("--workers", type=int, default=teacher_cfg["workers"])
    parser.add_argument("--allow-unlisted-teacher", action="store_true")
    args = parser.parse_args()

    load_dotenv(TRAIN_DIR / ".env")
    client = TeacherClient(LLMSettings.from_env(default_model=teacher_cfg["default_model"]))
    check_teacher(client.settings.model, teacher_cfg["allowed_models"], allow_unlisted=args.allow_unlisted_teacher)

    threshold = gen_cfg["near_duplicate_threshold"]
    # Load the pool of already-generated templates
    pool = load_pool(args.pool)
    pool_index = NearDuplicateIndex(threshold)
    for template in pool:
        pool_index.add(template.text)
    # Load the reference templates (benchmark templates)
    reference_index = NearDuplicateIndex(threshold)
    for text in load_reference_texts(args.exclude):
        reference_index.add(text)
    logger.info("pool has %d templates; %d reference templates excluded", len(pool), len(reference_index))

    per_job = teacher_cfg["templates_per_job"]
    remaining = args.target_templates - len(pool)
    if remaining <= 0:
        logger.info("pool already at target")
        return
    # Extra jobs absorb rejections; collection stops once the target is reached.
    jobs = plan_jobs(2 * remaining // per_job + args.workers, seed=args.seed + len(pool))
    args.pool.parent.mkdir(parents=True, exist_ok=True)
    with args.pool.open("a") as out, ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, client, job, per_job, teacher_cfg["temperature"]) for job in jobs]
        stats = _collect(futures, out, pool_index, reference_index, args.target_templates)
    logger.info("done: %s", stats)


def _collect(
    futures: list[Future[tuple[list[Template], int]]],
    out: TextIO,
    pool_index: NearDuplicateIndex,
    reference_index: NearDuplicateIndex,
    target: int,
) -> dict[str, int]:
    """Append new, non-duplicate templates as jobs finish, until the target."""
    stats = {"accepted": 0, "invalid": 0, "duplicate": 0, "benchmark": 0}
    for future in as_completed(futures):
        try:
            templates, rejected = future.result()
        except Exception:
            logger.exception("job failed")
            continue
        stats["invalid"] += rejected
        for template in templates:
            if len(pool_index) >= target:
                break
            if reference_index.is_duplicate(template.text):
                stats["benchmark"] += 1
            elif pool_index.is_duplicate(template.text):
                stats["duplicate"] += 1
            else:
                pool_index.add(template.text)
                out.write(json.dumps(template.to_json(), ensure_ascii=False) + "\n")
                stats["accepted"] += 1
        out.flush()
        logger.info("pool %d/%d %s", len(pool_index), target, stats)
        if len(pool_index) >= target:
            for pending in futures:
                pending.cancel()
            break
    return stats


if __name__ == "__main__":
    main()
