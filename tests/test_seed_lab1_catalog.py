"""Lab 4's story on lab 1's real catalog, with no database.

Lab 1's own notebook cell parses ``amazon.csv``, so these tests see the products that
``seed_orders.py`` reads from the ``products`` table. For ``SEED`` they pin the exact revenue and
row counts (CI on Linux proves the rows match macOS), check every figure the README states and
the best sellers, and check that the story is typical: for at least ``SEEDS_REQUIRED`` of the
``SEEDS_CHECKED`` seeds from ``SEED``, each named category lands within ``SEEDS_TOLERANCE`` of
its target.

Growth compares January to November 2026 with January to November 2025, and revenue is
``quantity * unit_price`` over delivered and shipped orders.
"""

import collections
import json
import re
import statistics
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from workshop_common import lake

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "01-pgvector-fundamentals" / "pgvector-fundamentals.ipynb"
README = ROOT / "04-mcp-data-agent" / "README.md"
CSV_READ = 'pd.read_csv(ROOT / "01-pgvector-fundamentals" / "data" / "amazon.csv")'
CENT = Decimal("0.01")
BIG_CATEGORY = 100
SEEDS_CHECKED = 20
SEEDS_REQUIRED = 15
SEEDS_TOLERANCE = 0.07
LOST_STATUSES = ("cancelled", "returned")
HOLIDAYS = {
    2025: [date(2025, 11, 28), date(2025, 11, 29), date(2025, 11, 30), date(2025, 12, 1)],
    2026: [date(2026, 11, 27), date(2026, 11, 28), date(2026, 11, 29), date(2026, 11, 30)],
}
TARGETS = {"Home & Kitchen": 0.35, "Sports & Outdoors": 0.25, "Baby Products": -0.15}

# What SEED gives on lab 1's catalog; the README quotes these.
REVENUE = {2025: Decimal("949318.36"), 2026: Decimal("1111661.14")}
AURORA_ORDERS = 10225
LAKE_LINES = 24441
README_ROW = re.compile(r"^\| (?P<name>[^|]+?) \| (?P<before>\$[\d,]+) \| (?P<after>\$[\d,]+) \| "
                        r"(?P<growth>[+-]\d+)% \|$")
README_NAMES = {
    "Whole store": None,
    "`consumer`": "consumer",
    "`small_business`": "small_business",
    "`enterprise`": "enterprise",
    "Home & Kitchen": "Home & Kitchen",
    "Sports & Outdoors": "Sports & Outdoors",
    "Toys & Games": "Toys & Games",
    "Baby Products": "Baby Products",
}


def lab1_catalog():
    """Run lab 1's parse cell from the notebook and return its ``catalog`` DataFrame."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    found = [source for source in sources if CSV_READ in source]
    assert len(found) == 1, f"expected one cell that reads amazon.csv, found {len(found)}"
    namespace = {"ROOT": ROOT}
    exec(compile(found[0], "lab1-parse-cell", "exec"), namespace)
    return namespace["catalog"]


def priced_products(catalog) -> list[tuple[str, Decimal, str]]:
    """Return what ``SELECT id, price, category FROM products WHERE price IS NOT NULL`` gives.

    ``price`` is ``numeric(10, 2)`` in lab 1's table, so each price is rounded to the cent.
    """
    rows = zip(catalog["id"], catalog["price"], catalog["category"])
    return sorted((i, p.quantize(CENT), c) for i, p, c in rows if p is not None and p == p)


@pytest.fixture(scope="module")
def catalog():
    return lab1_catalog()


@pytest.fixture(scope="module")
def products(catalog):
    return priced_products(catalog)


@pytest.fixture(scope="module")
def real(story_of, products):
    return story_of(products)


def story_problems(story) -> list[str]:
    """Return which parts of the README's story a run breaks (an empty list: it holds)."""
    problems = []
    store = story.store_growth()
    if not 0.08 <= store <= 0.22:
        problems.append(f"store {store:+.1%}")
    segment = story.growth(story.segment_of)
    if not segment["small_business"] > segment["consumer"] > 0 > segment["enterprise"]:
        problems.append("segment order")
    category = story.growth(story.category_of)
    for name, target in {**TARGETS, "Toys & Games": store}.items():
        if abs(category[name] - target) > SEEDS_TOLERANCE:
            problems.append(f"{name} {category[name]:+.1%}")
    daily = story.daily_orders()
    for year, holidays in HOLIDAYS.items():
        in_year = {day: count for day, count in daily.items() if day.year == year}
        if sorted(sorted(in_year, key=in_year.get, reverse=True)[:4]) != holidays:
            problems.append(f"busiest days {year}")
    return problems


def test_lab_1s_parse_gives_the_rows_its_products_table_holds(catalog, products):
    prices = [p for p in catalog["price"] if p is not None and p == p]

    assert len(catalog) == 10002 and catalog["id"].is_unique
    assert (catalog["category"].str.len() > 0).all()
    assert all(p == p.quantize(CENT) and abs(p) < Decimal("1e8") for p in prices)
    assert len(products) == len(prices) == 9837
    assert len({p[2] for p in products}) == 24


def test_seed_gives_the_same_revenue_and_row_counts_everywhere(real):
    split = lake.split_history(real.orders, real.items)

    assert {year: real.total(year) for year in REVENUE} == REVENUE
    assert len(split.orders) == AURORA_ORDERS
    assert len(split.lake_lines) == LAKE_LINES
    assert len(split.orders) + len({line[0] for line in split.lake_lines}) == 20000


def test_the_readme_says_how_the_orders_split_between_aurora_and_the_lake(real):
    split = lake.split_history(real.orders, real.items)
    lake_orders = {line[0] for line in split.lake_lines}
    text = " ".join(README.read_text().split())

    assert {row[2].year for row in split.orders} == {2026}
    assert {line[2].year for line in split.lake_lines} == {2025}
    assert f"{len(split.orders):,} orders from 2026 are in Aurora" in text
    assert f"{len(lake_orders):,} orders from 2025 ({len(split.lake_lines):,} order lines)" in text


def test_the_readme_table_states_seeds_revenue_and_growth(real):
    rows = {}
    for line in README.read_text().splitlines():
        match = README_ROW.match(line)
        if match and match["name"] in README_NAMES:
            rows[match["name"]] = match.groupdict()
    segment = {year: real.revenue(real.segment_of, year) for year in (2025, 2026)}
    category = {year: real.revenue(real.category_of, year) for year in (2025, 2026)}

    assert set(rows) == set(README_NAMES)
    for name, key in README_NAMES.items():
        if key is None:
            before, after = real.total(2025), real.total(2026)
        else:
            source = segment if key in segment[2025] else category
            before, after = source[2025][key], source[2026][key]
        growth = round((after / before - 1) * 100)
        assert rows[name]["before"] == f"${before:,.0f}", name
        assert rows[name]["after"] == f"${after:,.0f}", name
        assert int(rows[name]["growth"]) == growth, name


def lost_gap(story) -> float:
    """Return how much more often the cheapest fifth of settled orders is lost than the dearest.

    Settled orders are those older than the last ``SHIPPING_DAYS``; lost means cancelled or
    returned, and an order's value is the sum of its lines.
    """
    newest = story.seed.WINDOW_END - timedelta(days=story.seed.SHIPPING_DAYS)
    value = collections.defaultdict(Decimal)
    for order_id, _, quantity, price in story.items:
        value[order_id] += quantity * price
    settled = sorted(
        (order_id for order_id, placed in story.when.items() if placed <= newest),
        key=lambda order_id: (value[order_id], order_id),
    )
    fifth = len(settled) // 5

    def lost(orders) -> float:
        return sum(story.status[order_id] in LOST_STATUSES for order_id in orders) / len(orders)

    return lost(settled[:fifth]) - lost(settled[-fifth:])


def test_segments_diverge_and_named_categories_land_within_5_points_of_target(real):
    store = real.store_growth()
    segment = real.growth(real.segment_of)
    category = real.growth(real.category_of)

    assert segment["small_business"] > segment["consumer"] > 0 > segment["enterprise"]
    assert segment["consumer"] == pytest.approx(store, abs=0.03)
    for name, target in {**TARGETS, "Toys & Games": store}.items():
        assert category[name] == pytest.approx(target, abs=0.05), name


def test_enterprise_brings_a_bigger_share_of_revenue_than_of_orders(real):
    orders = collections.Counter(real.segment[customer] for customer in real.buyer.values())
    share_of_orders = orders["enterprise"] / len(real.orders)

    for year in REVENUE:
        revenue = real.revenue(real.segment_of, year)["enterprise"] / real.total(year)
        assert float(revenue) > share_of_orders, year


def test_toys_and_games_holds_two_thirds_of_the_products_and_earns_about_half_the_revenue(real):
    toys = sum(1 for product in real.products if product[2] == "Toys & Games")

    assert toys / len(real.products) == pytest.approx(2 / 3, abs=0.01)
    for year in REVENUE:
        share = real.revenue(real.category_of, year)["Toys & Games"] / real.total(year)
        assert 0.45 <= float(share) <= 0.55, year


def test_of_the_big_categories_home_and_kitchen_and_sports_grow_fastest_and_baby_shrinks(real):
    size = collections.Counter(category for _, _, category in real.products)
    growth = real.growth(real.category_of)

    big = sorted((name for name in size if size[name] >= BIG_CATEGORY), key=growth.get)

    assert big[-2:] == ["Sports & Outdoors", "Home & Kitchen"]
    assert [name for name in big if growth[name] < 0] == ["Baby Products"]


def test_the_other_categories_together_grow_more_slowly_than_the_store(real):
    named = {*TARGETS, "Toys & Games"}
    before, after = (
        sum(amount for name, amount in real.revenue(real.category_of, year).items()
            if name not in named)
        for year in REVENUE
    )

    assert float(after / before - 1) < real.store_growth()


def test_a_category_under_100_products_sells_a_few_hundred_lines_a_year_and_swings_widely(real):
    size = collections.Counter(category for _, _, category in real.products)
    small = {name for name, count in size.items() if count < BIG_CATEGORY}
    lines = collections.Counter(
        (real.category_of(item), real.when[item[0]].year) for item in real.items
    )
    every = real.growth(real.category_of)
    growth = [every[name] for name in small]

    assert max(lines[(name, year)] for name in small for year in REVENUE) <= 400
    assert max(growth) - min(growth) >= 0.30


def test_january_and_february_are_slowest_july_bumps_and_november_is_busiest(real):
    monthly = real.monthly_orders()
    for year in REVENUE:
        months = {month: count for (in_year, month), count in monthly.items() if in_year == year}

        assert set(sorted(months, key=months.get)[:2]) == {1, 2}, year
        assert months[7] > max(months[6], months[8]), year
        assert max(months, key=months.get) == 11, year


def test_black_friday_to_cyber_monday_are_the_four_busiest_days_of_each_year(real):
    assert not [p for p in story_problems(real) if p.startswith("busiest")]


def test_customer_signup_churn_and_the_top_tenths_share_of_orders(real):
    early = sum(1 for c in real.customers if c.created_at.year < 2025) / len(real.customers)
    churned = sum(1 for c in real.customers if c.ends_at < real.seed.WINDOW_END)
    counts = collections.Counter(real.buyer.values())
    ranked = sorted((counts.get(c.customer_id, 0) for c in real.customers), reverse=True)

    assert 0.50 <= early <= 0.60
    assert 0.12 <= churned / len(real.customers) <= 0.18
    assert 0.35 <= sum(ranked[:200]) / sum(ranked) <= 0.45


def test_no_product_is_in_more_than_1_percent_of_orders(real):
    orders_with = collections.Counter(item[1] for item in real.items)

    assert max(orders_with.values()) <= len(real.orders) // 100


def test_the_top_10_products_by_2026_revenue_come_from_big_categories(real):
    size = collections.Counter(category for _, _, category in real.products)
    revenue = real.revenue(lambda item: item[1], 2026)

    top = sorted(revenue, key=revenue.get, reverse=True)[:10]

    assert all(size[real.category[product_id]] >= BIG_CATEGORY for product_id in top)


def test_the_big_categories_take_the_largest_shares_of_order_lines(real):
    size = collections.Counter(category for _, _, category in real.products)
    lines = collections.Counter(real.category_of(item) for item in real.items)
    big = {name for name, count in size.items() if count >= BIG_CATEGORY}

    ranked = [name for name, _ in lines.most_common()]

    assert ranked[0] == "Toys & Games"
    assert set(ranked[: len(big)]) == big


def test_inside_each_big_category_a_best_seller_sells_3_times_a_long_tail_product(real):
    size = collections.Counter(category for _, _, category in real.products)
    lines = collections.Counter(item[1] for item in real.items)

    for name in (name for name, count in size.items() if count >= BIG_CATEGORY):
        ranked = sorted((lines[p[0]] for p in real.products if p[2] == name), reverse=True)
        tenth = len(ranked) // 10
        best_seller = sum(ranked[:tenth]) / tenth
        long_tail = sum(ranked[-5 * tenth :]) / (5 * tenth)

        assert best_seller >= 3 * long_tail, name


def test_an_orders_status_does_not_depend_on_its_value(story_of, products, lab4_seed):
    seeds = range(lab4_seed.SEED, lab4_seed.SEED + SEEDS_CHECKED)

    gaps = [lost_gap(story_of(products, seed)) for seed in seeds]

    assert abs(statistics.mean(gaps)) <= 0.01, gaps


def test_the_story_holds_within_seeds_tolerance_for_seeds_required_of_seeds_checked(
    story_of, products, lab4_seed
):
    broken = {}
    for seed in range(lab4_seed.SEED, lab4_seed.SEED + SEEDS_CHECKED):
        problems = story_problems(story_of(products, seed))
        if problems:
            broken[seed] = problems

    assert SEEDS_CHECKED - len(broken) >= SEEDS_REQUIRED, broken
