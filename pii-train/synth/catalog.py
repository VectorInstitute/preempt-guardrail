"""What the teacher is asked to write: domains, registers, and slot combinations.

A generation job is one (domain, register, slot combo) triple. Spreading jobs
across many domains and registers keeps the training text from looking like
the benchmark's task prompts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


DOMAINS: dict[str, str] = {
    "customer_support": "a customer contacting support about an account, order, or bill",
    "hr": "hiring, onboarding, payroll, performance reviews, or leave requests",
    "healthcare": "clinic intake, appointment notes, prescriptions, or patient messages",
    "insurance": "insurance claims, quotes, policy changes, or beneficiaries",
    "banking": "transfers, loans, card disputes, account statements",
    "real_estate": "rentals, deposits, offers on a house, landlord messages",
    "legal": "contracts, settlements, small-claims disputes, wills",
    "education": "schools, tuition, scholarships, student records, parent emails",
    "travel": "bookings, refunds, itineraries, travel companions",
    "ecommerce": "orders, returns, refunds, marketplace listings",
    "family": "family plans, birthdays, kids, relatives, household budgets",
    "workplace_chat": "coworkers messaging about meetings, expenses, or projects",
    "startup_finance": "fundraising, valuations, revenue, acquisitions, investor updates",
    "news": "local news, business news, court reports, community announcements",
    "sports": "athletes, contracts, prize money, youth leagues",
    "dating_social": "dating profiles, introductions, social posts about people",
    "government": "tax filings, benefits applications, permits, census-style forms",
    "freelance": "invoices, quotes, client payments, gig work",
    "charity": "donations, fundraisers, volunteer sign-ups",
    "personal_finance": "budgeting, savings, debts, splitting bills with friends",
    "retail_receipt": "receipts, price checks, store purchases",
    "events": "weddings, parties, conferences, tickets, guest lists",
}

REGISTERS: dict[str, str] = {
    "chat": "a casual text message or chat line; lowercase, abbreviations, and small typos are fine",
    "email": "a short email or email excerpt",
    "form": "form fields or 'Key: value' lines, possibly several on one line",
    "notes": "terse notes or bullet points someone wrote for themselves",
    "support_ticket": "a customer-support ticket or an agent's reply",
    "social_post": "a social media post or comment",
    "transcript": "a snippet of a spoken transcript or voicemail",
    "news_sentence": "one or two sentences in a news-report style",
    "record": "a CRM, database, or application log record rendered as one line of text",
    "question": "a question someone types into a chatbot or search box",
}

# Weights are tuned so mention counts land near NAME:AGE:MONEY = 2:1:1.
# An empty combo is a negative: no PII at all, only lookalikes. Negatives get
# about a third of the pool because each one is used only once.
SLOT_COMBOS: dict[tuple[str, ...], float] = {
    ("NAME",): 4.0,
    ("NAME", "NAME_2"): 2.0,
    ("NAME", "AGE"): 3.0,
    ("AGE",): 1.5,
    ("MONEY",): 2.5,
    ("NAME", "MONEY"): 3.0,
    ("MONEY", "MONEY_2"): 1.0,
    ("NAME", "AGE", "MONEY"): 1.0,
    ("NAME", "NAME_2", "MONEY"): 1.0,
    ("AGE", "MONEY"): 1.0,
    (): 10.0,
}


@dataclass(frozen=True)
class Job:
    """One request to the teacher for a batch of templates."""

    domain: str
    register: str
    slots: tuple[str, ...]

    @property
    def is_negative(self) -> bool:
        """Return whether the job asks for texts without any PII."""
        return not self.slots


def plan_jobs(n_jobs: int, seed: int) -> list[Job]:
    """Sample generation jobs deterministically from the catalog."""
    rng = random.Random(seed)
    combos = list(SLOT_COMBOS)
    weights = list(SLOT_COMBOS.values())
    domains = list(DOMAINS)
    registers = list(REGISTERS)
    return [
        Job(
            domain=rng.choice(domains),
            register=rng.choice(registers),
            slots=rng.choices(combos, weights=weights)[0],
        )
        for _ in range(n_jobs)
    ]
