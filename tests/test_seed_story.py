"""How lab 4's order generator builds its story, on a synthetic catalog of equal categories.

No database: the tests run ``generate_customers`` and ``generate_orders`` over ten categories of
40 products each, so every mechanism shows on its own: segment trends, category targets,
seasonality, customers, statuses and prices. ``test_seed_lab1_catalog.py`` checks the numbers
the README states on lab 1's real catalog.

All growth figures compare January to November 2026 with January to November 2025, and revenue
is ``quantity * unit_price`` over delivered and shipped orders.
"""

import collections
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

NAMED = ("Home & Kitchen", "Sports & Outdoors", "Toys & Games", "Baby Products")
OTHER = ("Books", "Clothing", "Pet Supplies", "Office Products", "Garden", "Electronics")
PER_CATEGORY = 40
UTC = timezone.utc
WINDOW_END = datetime(2026, 12, 1, tzinfo=UTC)
HOLIDAYS = {
    2025: [date(2025, 11, 28), date(2025, 11, 29), date(2025, 11, 30), date(2025, 12, 1)],
    2026: [date(2026, 11, 27), date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30)],
}
CHILD_RUN = """
import hashlib, importlib.util, json, os, random, sys
from decimal import Decimal
lab = sys.argv[1]
sys.path.insert(0, lab)
path = os.path.join(lab, "seed_orders.py")
spec = importlib.util.spec_from_file_location("seed_orders_child", path)
seed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed)
products = [(i, Decimal(p), c) for i, p, c in json.load(sys.stdin)]
rng = random.Random(seed.SEED)
customers = seed.generate_customers(rng)
rows = (customers, *seed.generate_orders(rng, customers, products))
print(hash("lab 4"), hashlib.sha256(repr(rows).encode()).hexdigest())
"""


def build_products(categories=NAMED + OTHER, per_category=PER_CATEGORY):
    """Return ``(id, price, category)`` rows: prices from $8.99, every tenth one above $100."""
    products = []
    for number, category in enumerate(categories):
        for index in range(per_category):
            price = Decimal(8 + (index * 7 + number * 13) % 90) + Decimal("0.99")
            if index % 10 == 9:
                price += 120
            products.append((f"{category[:3].upper()}{number}-{index:03d}", price, category))
    return sorted(products)


@pytest.fixture(scope="module")
def story(story_of):
    return story_of(build_products())


def test_the_order_count_is_exact_and_the_orders_span_the_whole_window(story):
    placed = [story.when[order_id] for order_id in range(1, 20001)]

    assert len(story.orders) == 20000
    assert len(story.customers) == 2000
    assert [row[0] for row in story.orders] == list(range(1, 20001))
    assert placed == sorted(placed)
    assert placed[0].tzinfo is not None
    assert placed[0].astimezone(UTC).date() == date(2025, 1, 1)
    assert placed[-1].astimezone(UTC).date() == date(2026, 11, 30)
    assert {item[0] for item in story.items} == set(story.when)


def test_overall_revenue_grows_modestly(story):
    assert 0.08 <= story.store_growth() <= 0.22


def test_segments_diverge_small_business_most_and_enterprise_shrinks(story):
    growth = story.growth(story.segment_of)

    assert growth["consumer"] - growth["enterprise"] >= 0.08
    assert growth["small_business"] - growth["consumer"] >= 0.08
    assert 0.24 <= growth["small_business"] <= 0.40
    assert 0.08 <= growth["consumer"] <= 0.20
    assert -0.14 <= growth["enterprise"] <= -0.02


def test_enterprise_buys_in_bulk_so_its_revenue_share_exceeds_its_order_share(story):
    quantities = collections.defaultdict(list)
    for item in story.items:
        quantities[story.segment_of(item)].append(item[2])
    revenue = story.revenue(story.segment_of, 2025)
    orders = collections.Counter(story.segment[story.buyer[o]] for o in story.when)

    average = {name: sum(values) / len(values) for name, values in quantities.items()}
    assert average["enterprise"] >= 2 * average["consumer"]
    assert average["small_business"] > average["consumer"]
    revenue_share = revenue["enterprise"] / sum(revenue.values())
    assert revenue_share > Decimal("1.5") * orders["enterprise"] / len(story.when)


def test_each_named_category_grows_by_its_target_and_toys_and_games_with_the_store(story):
    growth = story.growth(story.category_of)
    store = story.store_growth()

    assert growth["Home & Kitchen"] == pytest.approx(0.35, abs=0.04)
    assert growth["Sports & Outdoors"] == pytest.approx(0.25, abs=0.04)
    assert growth["Baby Products"] == pytest.approx(-0.15, abs=0.04)
    assert growth["Toys & Games"] == pytest.approx(store, abs=0.03)


def test_changing_a_named_target_moves_that_category_and_not_the_store(
    lab4_seed, story_of, story, monkeypatch
):
    swapped = {"Home & Kitchen": -0.15, "Sports & Outdoors": 0.25, "Baby Products": 0.35}
    monkeypatch.setattr(lab4_seed, "CATEGORY_GROWTH", swapped)

    changed = story_of(build_products())
    growth = changed.growth(changed.category_of)

    assert growth["Home & Kitchen"] == pytest.approx(-0.15, abs=0.04)
    assert growth["Baby Products"] == pytest.approx(0.35, abs=0.04)
    assert changed.store_growth() == pytest.approx(story.store_growth(), abs=0.02)


def test_named_targets_still_land_when_a_fast_growing_category_dominates_the_catalog(story_of):
    big = build_products(("Home & Kitchen",), 400) + build_products(NAMED[1:] + OTHER)

    lopsided = story_of(sorted(big))
    growth = lopsided.growth(lopsided.category_of)

    assert growth["Home & Kitchen"] == pytest.approx(0.35, abs=0.04)
    assert growth["Baby Products"] == pytest.approx(-0.15, abs=0.04)
    assert growth["Toys & Games"] == pytest.approx(lopsided.store_growth(), abs=0.03)


def test_a_categorys_share_of_lines_moves_by_its_target_against_the_stores_unit_growth(story):
    lines = {year: [i for i in story.items if story.in_period(i[0], year)] for year in (2025, 2026)}
    units = {year: sum(item[2] for item in rows) for year, rows in lines.items()}
    store = units[2026] / units[2025]

    def ratio(category: str) -> float:
        share = {
            year: sum(1 for i in rows if story.category_of(i) == category) / len(rows)
            for year, rows in lines.items()
        }
        return share[2026] / share[2025]

    assert ratio("Toys & Games") == pytest.approx(1.0, abs=0.03)
    assert ratio("Home & Kitchen") == pytest.approx(1.35 / store, abs=0.04)
    assert ratio("Baby Products") == pytest.approx(0.85 / store, abs=0.04)


def test_category_targets_are_seeded_and_their_line_weighted_mean_is_the_store_growth(
    lab4_seed,
):
    sizes = {name: PER_CATEGORY for name in NAMED + OTHER} | {"Books": 400}

    first = lab4_seed.category_trends(random.Random(7), sizes, 0.14)
    second = lab4_seed.category_trends(random.Random(7), sizes, 0.14)

    assert first == second
    assert first["Home & Kitchen"] == 0.35
    assert first["Sports & Outdoors"] == 0.25
    assert first["Baby Products"] == -0.15
    assert first["Toys & Games"] == 0.14
    others = [first[name] for name in OTHER]
    assert len(set(others)) == len(others)
    assert max(others) - min(others) <= 2 * lab4_seed.OTHER_GROWTH_SPREAD
    weights = {name: size**lab4_seed.CATEGORY_SIZE_EXPONENT for name, size in sizes.items()}
    mean = sum(weights[name] * first[name] for name in sizes) / sum(weights.values())
    assert mean == pytest.approx(0.14, abs=1e-12)


def test_named_categories_missing_from_the_catalog_are_ignored(lab4_seed, story_of):
    trends = lab4_seed.category_trends(random.Random(7), {"Books": 40, "Electronics": 40}, 0.14)

    trimmed = story_of(build_products(("Books", "Electronics")))

    assert set(trends) == {"Books", "Electronics"}
    assert len(trimmed.orders) == 20000 and trimmed.items


def test_an_order_never_repeats_a_product_and_keeps_its_lines_when_a_category_is_tiny(
    story_of,
):
    small = [("SOLO-001", Decimal("9.99"), "Solo")] + [
        (f"DUO-00{n}", Decimal("19.99"), "Duo") for n in (1, 2)
    ]
    tiny = story_of(build_products(("Books",)) + small)
    plain = story_of(build_products(("Books",)))

    by_order = collections.defaultdict(list)
    for item in tiny.items:
        by_order[item[0]].append(item[1])
    assert all(len(products) == len(set(products)) for products in by_order.values())
    assert sum(1 for item in tiny.items if item[1] == "SOLO-001") > 0
    assert len(tiny.items) == len(plain.items)


def test_january_and_february_are_the_two_lowest_months_of_2025(story):
    monthly = story.monthly_orders()

    lowest = sorted(range(1, 13), key=lambda month: monthly[(2025, month)])[:2]

    assert sorted(lowest) == [1, 2]


def test_july_bumps_above_june_and_august_in_both_years(story):
    monthly = story.monthly_orders()

    for year in (2025, 2026):
        assert monthly[(year, 7)] > 1.06 * monthly[(year, 6)]
        assert monthly[(year, 7)] > 1.06 * monthly[(year, 8)]


def test_november_is_the_highest_month_of_each_year(story):
    monthly = story.monthly_orders()

    for year, last in ((2025, 12), (2026, 11)):
        busiest = max(range(1, last + 1), key=lambda month: monthly[(year, month)])
        assert busiest == 11


def test_black_friday_to_cyber_monday_are_the_four_busiest_days_at_about_three_times(story):
    daily = story.daily_orders()

    for year, holidays in HOLIDAYS.items():
        in_year = {day: count for day, count in daily.items() if day.year == year}
        busiest = sorted(in_year, key=in_year.get, reverse=True)[:4]
        assert sorted(busiest) == holidays
        november = [
            count
            for day, count in in_year.items()
            if day.month == 11 and day not in holidays
        ]
        ratio = (sum(daily[day] for day in holidays) / 4) / (sum(november) / len(november))
        assert 2.4 <= ratio <= 3.6


def test_about_55_percent_of_customers_signed_up_before_2025_from_2023(story):
    created = [row[3] for row in story.customers]

    early = sum(1 for when in created if when < datetime(2025, 1, 1, tzinfo=UTC)) / len(created)

    assert 0.50 <= early <= 0.60
    assert min(created) >= datetime(2023, 1, 1, tzinfo=UTC)
    assert max(created) <= WINDOW_END


def test_about_15_percent_of_customers_churn_and_place_no_orders_afterwards(story):
    churned = [c for c in story.customers if c.ends_at < story.seed.WINDOW_END]

    assert 0.12 <= len(churned) / len(story.customers) <= 0.18
    ends = {c.customer_id: c.ends_at for c in story.customers}
    assert all(c.ends_at > c.created_at for c in story.customers)
    for order_id, buyer in story.buyer.items():
        assert story.when[order_id] <= ends[buyer]


def test_every_order_falls_between_the_customers_signup_and_end(story):
    created = {row[0]: row[3] for row in story.customers}

    assert all(story.when[o] >= created[story.buyer[o]] for o in story.when)


def test_purchase_frequency_is_heavy_tailed_the_top_tenth_place_30_to_50_percent(story):
    counts = collections.Counter(story.buyer.values())
    ranked = sorted((counts.get(c[0], 0) for c in story.customers), reverse=True)

    top_share = sum(ranked[: len(ranked) // 10]) / sum(ranked)

    assert 0.30 <= top_share <= 0.50


def test_shipped_orders_are_only_in_the_last_14_days_and_most_of_those_are_shipped(story):
    recent_from = WINDOW_END - timedelta(days=14)
    recent = [o for o, placed in story.when.items() if placed >= recent_from]
    older = [o for o, placed in story.when.items() if placed < recent_from]
    shipped = [o for o in recent if story.status[o] == "shipped"]

    assert recent and len(shipped) / len(recent) > 0.6
    assert {story.status[o] for o in recent} <= {"shipped", "delivered", "cancelled"}
    assert all(story.status[o] != "shipped" for o in older)


def test_older_orders_are_delivered_with_about_6_percent_cancelled_and_6_returned(story):
    recent_from = WINDOW_END - timedelta(days=14)
    older = [story.status[o] for o, placed in story.when.items() if placed < recent_from]
    shares = {name: older.count(name) / len(older) for name in set(older)}

    assert set(shares) == {"delivered", "cancelled", "returned"}
    assert 0.045 <= shares["cancelled"] <= 0.075
    assert 0.045 <= shares["returned"] <= 0.075


def test_prices_come_from_the_product_list_and_items_above_100_dollars_sell_singly(story):
    price = {product_id: p for product_id, p, _ in story.products}

    assert all(item[3] == price[item[1]] for item in story.items)
    assert all(item[2] == 1 for item in story.items if item[3] > 100)
    assert any(item[2] > 1 for item in story.items if item[3] <= 100)
    assert any(item[3] > 100 for item in story.items)


def test_generation_is_fast_and_the_same_under_another_hash_seed(lab4_seed):
    categories = [f"Category {number}" for number in range(24)]
    big = [
        (f"B{number:05d}", Decimal(5 + number % 200) + Decimal("0.99"), categories[number % 24])
        for number in range(10002)
    ]
    started = time.perf_counter()
    rng = random.Random(lab4_seed.SEED)
    customers = lab4_seed.generate_customers(rng)
    rows = (customers, *lab4_seed.generate_orders(rng, customers, big))
    elapsed = time.perf_counter() - started
    here = os.environ.get("PYTHONHASHSEED")
    other = "2" if here == "1" else "1"

    child = subprocess.run(
        [sys.executable, "-c", CHILD_RUN, str(Path(lab4_seed.__file__).parent)],
        input=json.dumps([(i, str(p), c) for i, p, c in big]),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": other},
    )
    child_hash, child_digest = child.stdout.split()

    assert elapsed < 10
    assert int(child_hash) != hash("lab 4")
    assert child_digest == hashlib.sha256(repr(rows).encode()).hexdigest()


def test_a_catalog_that_the_named_categories_dominate_still_generates(lab4_seed, story_of):
    sizes = {"Home & Kitchen": 1000, "Books": 1}

    trends = lab4_seed.category_trends(random.Random(7), sizes, 0.14)
    lopsided = story_of(build_products(("Home & Kitchen",), 400) + build_products(("Books",), 1))

    assert trends["Books"] == lab4_seed.LOWEST_TARGET
    assert len(lopsided.orders) == 20000
    assert {lopsided.category_of(item) for item in lopsided.items} == {"Home & Kitchen", "Books"}
