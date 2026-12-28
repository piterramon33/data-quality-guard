"""Synthetic daily order exports with the kind of variation real clean data has.

Clean data is not constant, so a guard that never alarms on constant data proves
nothing. These batches vary the way a real feed does:
- fewer orders on weekends, and more in-store sales then;
- the email null rate changes from day to day;
- prices rise about 3% a month;
- the country mix wobbles, and one rare country appears now and then;
- some orders are dated a day or two before the file arrives.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .batch import Batch

COLUMNS = [
    "order_id", "customer_id", "order_date", "country", "channel",
    "quantity", "unit_price", "discount_pct", "amount", "email",
]

COUNTRIES = {"AR": 0.30, "BR": 0.25, "MX": 0.20, "CL": 0.10, "CO": 0.08, "UY": 0.045, "PY": 0.023, "BO": 0.002}
CHANNELS_WEEKDAY = {"web": 0.55, "app": 0.35, "store": 0.10}
CHANNELS_WEEKEND = {"web": 0.50, "app": 0.32, "store": 0.18}
ROWS_BY_WEEKDAY = [500, 520, 510, 530, 560, 330, 270]  # Monday first
FIRST_NAMES = ["juan", "maria", "pedro", "ana", "lucas", "sofia", "diego", "laura", "pablo", "carla", "joao", "paula"]
LAST_NAMES = ["perez", "gomez", "silva", "rodriguez", "lopez", "santos", "fernandez", "diaz", "torres", "rojas"]
DOMAINS = ["gmail.com", "hotmail.com", "outlook.com", "yahoo.com.ar", "empresa.com.ar", "uol.com.br"]
DISCOUNTS = [5, 10, 15, 20, 25]

EPOCH = date(2026, 1, 5)  # a Monday; prices and order numbers count from here
PRICE_GROWTH_PER_MONTH = 0.03


def make_batch(day: date, rng: np.random.Generator) -> Batch:
    """One clean daily export."""
    weekday = day.weekday()
    n = max(20, int(round(rng.normal(ROWS_BY_WEEKDAY[weekday], 0.08 * ROWS_BY_WEEKDAY[weekday]))))
    months = (day - EPOCH).days / 30.4

    country_p = rng.dirichlet(np.array(list(COUNTRIES.values())) * 3000)
    country = rng.choice(list(COUNTRIES), size=n, p=country_p)
    channels = CHANNELS_WEEKEND if weekday >= 5 else CHANNELS_WEEKDAY
    channel_p = rng.dirichlet(np.array(list(channels.values())) * 2000)
    channel = rng.choice(list(channels), size=n, p=channel_p)

    quantity = np.clip(1 + rng.poisson(1.2, size=n), 1, 20)
    unit_price = np.round(np.exp(rng.normal(3.2, 0.6, size=n)) * (1 + PRICE_GROWTH_PER_MONTH) ** months, 2)
    discount = np.where(rng.random(n) < 0.7, 0, rng.choice(DISCOUNTS, size=n))
    amount = np.round(quantity * unit_price * (1 - discount / 100), 2)

    lag = rng.choice([0, 1, 2], size=n, p=[0.93, 0.06, 0.01])
    first_id = (day - EPOCH).days * 10_000 + 1_000_000

    email_null_rate = rng.beta(8, 392)  # about 2%, changing day to day
    emails = []
    for _ in range(n):
        if rng.random() < email_null_rate:
            emails.append("")
            continue
        name = f"{rng.choice(FIRST_NAMES)}.{rng.choice(LAST_NAMES)}"
        if rng.random() < 0.4:
            name += str(rng.integers(1, 999))
        emails.append(f"{name}@{rng.choice(DOMAINS)}")

    columns = {
        "order_id": [f"ORD-{first_id + i:08d}" for i in range(n)],
        "customer_id": [f"C{c}" for c in rng.integers(10_000, 99_999, size=n)],
        "order_date": [(day - timedelta(days=int(l))).isoformat() for l in lag],
        "country": [str(c) for c in country],
        "channel": [str(c) for c in channel],
        "quantity": [str(int(q)) for q in quantity],
        "unit_price": [f"{p:.2f}" for p in unit_price],
        "discount_pct": [str(int(d)) for d in discount],
        "amount": [f"{a:.2f}" for a in amount],
        "email": emails,
    }
    return Batch(day, columns)


def make_batches(start: date, days: int, seed: int) -> list[Batch]:
    """`days` consecutive clean daily batches starting at `start`."""
    rng = np.random.default_rng(seed)
    return [make_batch(start + timedelta(days=i), rng) for i in range(days)]


def history(seed: int = 1) -> list[Batch]:
    """Eight weeks of clean history, the data the guard learns from."""
    return make_batches(EPOCH, 56, seed)
