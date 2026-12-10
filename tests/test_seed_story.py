"""The story lab 4's synthetic orders must tell, computed from the generator's output.

No database: the tests build a product list with several products in each named category and a
few others, run ``generate_customers`` and ``generate_orders`` once, and check the properties
the module pages quote. Every assertion is a design band, not an exact number.

All growth figures compare January to November 2026 with January to November 2025, and revenue
is ``quantity * unit_price`` over delivered and shipped orders.
"""

import collections
import random
import time
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

LAB = "04-mcp-data-agent"
NAMED = ("Electronics", "Video Games", "Toys & Games", "Grocery & Gourmet Food")
OTHER = ("Home & Kitchen", "Books", "Clothing", "Pet Supplies", "Office Products", "Garden")
PER_CATEGORY = 40
REVENUE_STATUSES = ("delivered", "shipped")
WINDOW_END = datetime(2026, 12, 1, tzinfo=timezone.utc)
HOLIDAYS = {
    2025: [date(2025, 11, 28), date(2025, 11, 29), date(2025, 11, 30), date(2025, 12, 1)],
    2026: [date(2026, 11, 27), date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30)],
}


def build_products() -> list[tuple[str, Decimal, str]]:
    """Return ``(id, price, category)`` for ``PER_CATEGORY`` products in each category."""
    products = []
    for number, category in enumerate(NAMED + OTHER):
        for index in range(PER_CATEGORY):
            price = Decimal(8 + (index * 7 + number * 13) % 90) + Decimal("0.99")
            products.append((f"{category[:3].upper()}{number}-{index:03d}", price, category))
    return sorted(products)


class Story:
    """One run of the generator with the lookups the tests need."""

    def __init__(self, seed_module, products):
        self.seed = seed_module
        self.products = products
        self.category = {product_id: category for product_id, _, category in products}
        rng = random.Random(seed_module.SEED)
        self.customers = seed_module.generate_customers(rng)
        self.orders, self.items = seed_module.generate_orders(rng, self.customers, products)
        self.segment = {row[0]: row[1] for row in self.customers}
        self.when = {row[0]: row[2] for row in self.orders}
        self.status = {row[0]: row[3] for row in self.orders}
        self.buyer = {row[0]: row[1] for row in self.orders}

    def in_period(self, order_id: int, year: int) -> bool:
        placed = self.when[order_id]
        return placed.year == year and placed.month <= 11

    def revenue(self, key, year: int) -> dict[str, float]:
        """Return revenue per ``key(item)`` over Jan-Nov of ``year``."""
        totals: dict[str, float] = collections.defaultdict(float)
        for item in self.items:
            order_id = item[0]
            if self.status[order_id] in REVENUE_STATUSES and self.in_period(order_id, year):
                totals[key(item)] += float(item[2] * item[3])
        return totals

    def growth(self, key) -> dict[str, float]:
        before, after = self.revenue(key, 2025), self.revenue(key, 2026)
        return {name: after[name] / before[name] - 1 for name in before}

    def daily_orders(self) -> collections.Counter:
        return collections.Counter(self.when[order_id].date() for order_id in self.when)

    def monthly_orders(self) -> collections.Counter:
        return collections.Counter((p.year, p.month) for p in self.when.values())


@pytest.fixture(scope="module")
def story():
    import importlib.util
    import sys
    from pathlib import Path

    lab = Path(__file__).resolve().parent.parent / LAB
    sys.path.insert(0, str(lab))
    try:
        spec = importlib.util.spec_from_file_location("seed_orders_story", lab / "seed_orders.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(lab))
    return Story(module, build_products())


def test_the_order_count_is_exact_and_every_order_is_in_the_window(story):
    seed = story.seed
    placed = sorted(story.when.values())

    assert len(story.orders) == seed.ORDERS == 20000
    assert len(story.customers) == seed.CUSTOMERS == 2000
    assert [row[0] for row in story.orders] == list(range(1, 20001))
    assert placed[0] >= seed.WINDOW_START and placed[-1] <= seed.WINDOW_END
    assert {item[0] for item in story.items} == set(story.when)


def test_overall_revenue_grows_modestly(story):
    before = sum(story.revenue(lambda item: "all", 2025).values())
    after = sum(story.revenue(lambda item: "all", 2026).values())

    assert 0.08 <= after / before - 1 <= 0.22


def test_segments_diverge_small_business_most_and_enterprise_shrinks(story):
    growth = story.growth(lambda item: story.segment[story.buyer[item[0]]])

    assert growth["enterprise"] < 0
    assert growth["consumer"] - growth["enterprise"] >= 0.08
    assert growth["small_business"] - growth["consumer"] >= 0.08
    assert 0.20 <= growth["small_business"] <= 0.42
    assert 0.02 <= growth["consumer"] <= 0.22
    assert -0.18 <= growth["enterprise"] <= -0.01


def test_enterprise_buys_in_bulk_so_its_revenue_share_exceeds_its_order_share(story):
    def segment_of(item):
        return story.segment[story.buyer[item[0]]]

    mean_quantity = collections.defaultdict(list)
    for item in story.items:
        mean_quantity[segment_of(item)].append(item[2])
    revenue = story.revenue(segment_of, 2025)
    orders = collections.Counter(story.segment[story.buyer[o]] for o in story.when)

    average = {name: sum(values) / len(values) for name, values in mean_quantity.items()}
    assert average["enterprise"] >= 2 * average["consumer"]
    assert average["small_business"] > average["consumer"]
    revenue_share = revenue["enterprise"] / sum(revenue.values())
    assert revenue_share > 1.5 * orders["enterprise"] / len(story.when)


def test_the_named_category_trends_live_in_one_constant(story):
    assert story.seed.CATEGORY_TRENDS == {
        "Electronics": 0.35,
        "Video Games": 0.30,
        "Toys & Games": 0.06,
        "Grocery & Gourmet Food": -0.15,
    }


def test_other_categories_get_a_seeded_trend_between_minus_5_and_plus_15_percent(story):
    seed = story.seed
    categories = sorted(set(NAMED + OTHER))

    first = seed.category_trends(random.Random(7), categories)
    second = seed.category_trends(random.Random(7), categories)

    assert first == second
    assert {name: first[name] for name in NAMED} == seed.CATEGORY_TRENDS
    others = [first[name] for name in OTHER]
    assert all(-0.05 <= trend <= 0.15 for trend in others)
    assert len(set(others)) == len(others)


def test_named_categories_missing_from_the_catalog_are_ignored(story):
    seed = story.seed

    trends = seed.category_trends(random.Random(7), ["Books", "Electronics"])
    trimmed = [p for p in story.products if p[2] in ("Books", "Electronics")]
    rng = random.Random(seed.SEED)
    orders, items = seed.generate_orders(rng, seed.generate_customers(rng), trimmed)

    assert set(trends) == {"Books", "Electronics"}
    assert len(orders) == 20000 and items


def test_categories_diverge_electronics_and_video_games_up_grocery_down(story):
    growth = story.growth(lambda item: story.category[item[1]])
    named = {name: growth[name] for name in NAMED}

    assert 0.22 <= named["Electronics"] <= 0.60
    assert 0.18 <= named["Video Games"] <= 0.55
    assert -0.08 <= named["Toys & Games"] <= 0.22
    assert -0.32 <= named["Grocery & Gourmet Food"] <= -0.05
    assert min(named["Electronics"], named["Video Games"]) > named["Toys & Games"] + 0.10
    assert named["Toys & Games"] > named["Grocery & Gourmet Food"] + 0.10


def test_a_categorys_share_of_lines_moves_with_its_trend(story):
    def share(year: int, category: str) -> float:
        lines = [i for i in story.items if story.in_period(i[0], year)]
        return sum(1 for i in lines if story.category[i[1]] == category) / len(lines)

    electronics = share(2026, "Electronics") / share(2025, "Electronics")
    grocery = share(2026, "Grocery & Gourmet Food") / share(2025, "Grocery & Gourmet Food")

    assert electronics > 1.15
    assert grocery < 0.95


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

    early = sum(1 for when in created if when < story.seed.WINDOW_START) / len(created)

    assert 0.50 <= early <= 0.60
    assert min(created) >= datetime(2023, 1, 1, tzinfo=timezone.utc)
    assert max(created) <= story.seed.WINDOW_END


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


def test_item_prices_come_from_the_product_list(story):
    price = {product_id: p for product_id, p, _ in story.products}

    assert all(item[3] == price[item[1]] for item in story.items)
    assert all(1 <= item[2] for item in story.items)


def test_generation_is_seeded_and_fast_on_a_catalog_of_10002_products(story):
    seed = story.seed
    categories = [f"Category {number}" for number in range(24)]
    big = [
        (f"B{number:05d}", Decimal(5 + number % 200) + Decimal("0.99"), categories[number % 24])
        for number in range(10002)
    ]

    def run():
        rng = random.Random(seed.SEED)
        return seed.generate_orders(rng, seed.generate_customers(rng), big)

    started = time.perf_counter()
    first = run()
    elapsed = time.perf_counter() - started

    assert elapsed < 10
    assert run() == first
