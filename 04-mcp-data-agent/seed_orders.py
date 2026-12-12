"""Seed the synthetic ``shop`` schema and the ``analytics`` views the lab 4 agent reads.

Run from the repository root, in a terminal where you ran `source ~/.workshop/pg-env.sh`:

    uv run python 04-mcp-data-agent/seed_orders.py

The orders are synthetic: a seeded random generator makes 2,000 customers and 20,000 orders for
2025-01-01 through 2026-11-30, priced from lab 1's ``products`` table. The same seed gives the
same rows every time. The data tells one story, so the lab's year-over-year questions have
answers worth explaining (January to November 2026 against January to November 2025, revenue
being quantity times unit price over delivered and shipped orders):

- The store grows modestly: about 16% for a typical seed, and 17% for ``SEED`` (the README's
  table). Segments diverge in orders: ``small_business`` about +30%, ``consumer`` about +12%,
  ``enterprise`` about -8% (``SEGMENT_TRENDS``). Enterprise buys in bulk, so its share of revenue
  is larger than its share of orders. Items above $100 are sold one at a time, and demand falls as
  price rises.
- Big categories sell the most, with diminishing returns (a category's weight is its number of
  products to the power 0.8), and inside a category a few best sellers lead and the long tail
  sells little: a product's popularity follows a seeded rank. No product is in more than 1% of
  the orders.
- Categories grow by revenue targets (``CATEGORY_GROWTH``): ``Home & Kitchen`` about +35%,
  ``Sports & Outdoors`` about +25% and ``Baby Products`` about -15%, while ``Toys & Games``, the
  largest category, grows with the store. Every other category draws a target within 5 points
  of the store's growth, and those targets shift down together to give up the share the named
  ones gain (``category_trends``). On lab 1's catalog they shift down, so the rest of the catalog
  taken together grows more slowly than the store. One at a time the other categories vary: a
  category with fewer than about 100 products sells at most a few hundred lines a year, so its
  growth swings widely.
- Seasonality applies in both years: January and February are slow, July has a Prime Day bump,
  November is the busiest month, and Black Friday to Cyber Monday (2025-11-28 to 2025-12-01 and
  2026-11-27 to 2026-11-30) run at three times the surrounding daily rate.
- About 55% of customers signed up before 2025 (from 2023-01-01), the rest during the window;
  about 15% churn and place no orders after an end date; purchase frequency is heavy-tailed, so
  the top 10% of customers place about 40% of the orders.
- Orders are ``shipped`` only in the last 14 days of the window (most of those are); older
  orders are delivered, cancelled (about 6%) or returned (about 6%).

Order sizes, products and quantities come from evenly spread sequences (``_Spread``) rather than
independent draws, so every segment's and category's lines follow the design to within a few lines.
Statuses are independent draws, so whether an order is cancelled or returned does not depend on its
value or its categories. That chance moves a named category's revenue growth by a few points from
seed to seed: the tests check that each named category lands within ``SEEDS_TOLERANCE`` of its
target for at least ``SEEDS_REQUIRED`` of the ``SEEDS_CHECKED`` seeds from ``SEED`` (constants in
``tests/test_seed_lab1_catalog.py``), and within 5 points for ``SEED`` itself.

Orders before 2026-01-01 are history: they go to Amazon S3 as Parquet files (one per quarter of
2025, in the bucket named by ``LAKE_BUCKET``), and Aurora reads them in place through the
``aurora_analytics`` extension as ``analytics.order_lines_history``. Orders from 2026-01-01 stay
in ``shop``. Running the script again drops and recreates ``shop`` and the ``lake`` schema and,
when the ``mcp_reader`` role exists, grants it the six views again (``lake.ANALYTICS_VIEWS``,
never another view in ``analytics``). Before it writes anything it checks its prerequisites,
including that an existing ``mcp_reader`` holds no right beyond Lab 4's grants, and exits 1 with
the fix for each one that is missing.

The ``analytics`` views are the only tables the read-only agent can see. They leave out the
``embedding`` and ``search_vector`` columns of ``products``.
"""

import bisect
import collections
import itertools
import math
import os
import random
import sys
import textwrap
from datetime import date, datetime, timedelta, timezone
from typing import Any, NamedTuple

import boto3
import psycopg
from setup_reader import REMOVE_AND_RERUN, ROLE, bullet, grant_view_access, unsafe_message

from workshop_common import lake
from workshop_common.bedrock import region
from workshop_common.db import connect, table_exists
from workshop_common.redaction import redacted_error
from workshop_common.restart import REFRESH_SETTINGS, RESTART_WITH, restart_with
from workshop_common.tools.analytics import (
    cluster_region,
    missing_views,
    reader_exists,
    reader_rights_problems,
)

SEED = 20261416
CUSTOMERS = 2000
ORDERS = 20000
WINDOW_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 12, 1, tzinfo=timezone.utc) - timedelta(seconds=1)
WINDOW_DAYS = (WINDOW_END.date() - WINDOW_START.date()).days + 1
SIGNUP_START = datetime(2023, 1, 1, tzinfo=timezone.utc)
EARLY_SIGNUP_SHARE = 0.55
CHURN_SHARE = 0.15
ACTIVITY_SIGMA = 0.9
SEGMENTS = ("consumer", "small_business", "enterprise")
SEGMENT_WEIGHTS = (70, 22, 8)
REGIONS = ("north_america", "europe", "asia_pacific", "latin_america")
REGION_WEIGHTS = (40, 30, 20, 10)
SHIPPING_DAYS = 14
RECENT_STATUSES = (("shipped", "delivered", "cancelled"), (80, 12, 8))
SETTLED_STATUSES = (("delivered", "cancelled", "returned"), (88, 6, 6))
MAX_ITEMS_PER_ORDER = 4
QUANTITY_PROFILES = {
    "consumer": ((1, 2, 3, 4, 5), (60, 25, 8, 5, 2)),
    "small_business": ((1, 2, 3, 5, 10), (35, 25, 20, 15, 5)),
    "enterprise": ((3, 5, 8, 10, 12), (25, 30, 25, 15, 5)),
}
SINGLE_UNIT_PRICE = 100
FULL_DEMAND_PRICE = 50.0
MEAN_QUANTITY = {
    segment: sum(q * w for q, w in zip(*profile)) / sum(profile[1])
    for segment, profile in QUANTITY_PROFILES.items()
}

# The story the data tells, Jan-Nov 2026 against Jan-Nov 2025. A segment's orders grow by its
# trend; a category's revenue grows by its target (see category_trends).
SEGMENT_TRENDS = {"consumer": 0.12, "small_business": 0.30, "enterprise": -0.08}
CATEGORY_GROWTH = {
    "Home & Kitchen": 0.35,
    "Sports & Outdoors": 0.25,
    "Baby Products": -0.15,
}
STORE_PACED_CATEGORY = "Toys & Games"
OTHER_GROWTH_SPREAD = 0.05
LOWEST_TARGET = -0.5
CATEGORY_SIZE_EXPONENT = 0.8
POPULARITY_EXPONENT = 0.7
POPULARITY_OFFSET = 10
GOLDEN_STEP = (math.sqrt(5) - 1) / 2
SILVER_STEP = math.sqrt(2) - 1
MONTH_INDEX = (0.82, 0.80, 0.95, 0.97, 1.00, 0.98, 1.12, 0.97, 1.00, 1.05, 1.25, 1.15)
HOLIDAY_DAYS = frozenset(
    {date(2025, 11, 28) + timedelta(days=n) for n in range(4)}
    | {date(2026, 11, 27) + timedelta(days=n) for n in range(4)}
)
HOLIDAY_MULTIPLIER = 3.0
DAY_NOISE_SIGMA = 0.10
SECONDS_PER_DAY = 86400
ROSTER_ATTEMPTS = 200
ITEM_ATTEMPTS = 20
DAYS_PER_YEAR = 365
MISSING_BUCKET_FIX = f"{lake.MISSING_BUCKET_ERROR}. {lake.BUCKET_FIX}"
ANALYTICS_FIX = (
    "The lake needs Aurora PostgreSQL 18.6 or later with `aurora_analytics.enabled = true` in "
    "the cluster parameter group and the `AuroraAnalytics` role on the cluster. The workshop "
    "stack sets both. On the workshop box, ~/.workshop/pg-env.sh points PGHOST at its cluster: "
    + RESTART_WITH.format(command="`source ~/.workshop/pg-env.sh`")
    + ". On a laptop, point PGHOST at the workshop cluster, then start it again the same way."
)
CLUSTER_ARN_FIX = (
    "DB_CLUSTER_ARN is not set to an Aurora cluster ARN, so the lake's Region is unknown. "
    "`workshop-refresh-env` writes it to ~/.workshop/pg-env.sh. "
    + restart_with(REFRESH_SETTINGS)
)
LAKE_NOT_WRITTEN = "The shop tables are seeded, but the lake history is not in Amazon S3 yet."
MISSING_PRODUCTS_FIX = (
    "The products table does not exist. Lab 1 creates it: run "
    "`uv run python 01-pgvector-fundamentals/load_products.py` from the repository root, or run "
    "the Lab 1 notebook. Then run this script again."
)
REGRANT_UNSAFE = (
    f"The orders are seeded, but {ROLE} did not get its grants back, because it has rights that "
    "Lab 4 does not give it:"
)
RERUN_SETUP = "`uv run python 04-mcp-data-agent/setup_reader.py`"
RERUN_SEED = "this script again"
VIEWS_NOT_CREATED = "The seed did not create {views}. Run this script again."

SCHEMA_SQL = """
    DROP SCHEMA IF EXISTS shop CASCADE;
    CREATE SCHEMA shop;
    CREATE TABLE shop.customers (
        customer_id int PRIMARY KEY,
        segment     text NOT NULL,
        region      text NOT NULL,
        created_at  timestamptz NOT NULL
    );
    CREATE TABLE shop.orders (
        order_id    int PRIMARY KEY,
        customer_id int NOT NULL REFERENCES shop.customers (customer_id),
        ordered_at  timestamptz NOT NULL,
        status      text NOT NULL
    );
    CREATE TABLE shop.order_items (
        order_id    int NOT NULL REFERENCES shop.orders (order_id),
        product_id  text NOT NULL REFERENCES public.products (id),
        quantity    int NOT NULL CHECK (quantity > 0),
        unit_price  numeric(10, 2) NOT NULL
    );
"""

INDEX_SQL = """
    CREATE INDEX order_items_order_id ON shop.order_items (order_id);
    CREATE INDEX orders_ordered_at ON shop.orders (ordered_at);
"""

ANALYTICS_SQL = """
    CREATE SCHEMA IF NOT EXISTS analytics;
    CREATE OR REPLACE VIEW analytics.customers AS
        SELECT customer_id, segment, region, created_at FROM shop.customers;
    CREATE OR REPLACE VIEW analytics.orders AS
        SELECT order_id, customer_id, ordered_at, status FROM shop.orders;
    CREATE OR REPLACE VIEW analytics.order_items AS
        SELECT order_id, product_id, quantity, unit_price FROM shop.order_items;
    CREATE OR REPLACE VIEW analytics.products AS
        SELECT id, product_name, category, category_path, price, description, specification,
               image_url, product_url
        FROM public.products;
    CREATE OR REPLACE VIEW analytics.order_lines AS
        SELECT o.order_id, o.ordered_at, o.status, o.customer_id, i.product_id,
               p.product_name, p.category, i.quantity, i.unit_price,
               i.quantity * i.unit_price AS line_revenue
        FROM shop.order_items i
        JOIN shop.orders o ON o.order_id = i.order_id
        JOIN public.products p ON p.id = i.product_id;
"""
HISTORY_VIEW_SQL = """
    CREATE OR REPLACE VIEW analytics.order_lines_history AS
        SELECT order_id, customer_id, ordered_at, status, product_id, quantity, unit_price,
               quantity * unit_price AS line_revenue
        FROM lake.order_lines
"""
HISTORY_COMMENT_SQL = """
    COMMENT ON VIEW analytics.order_lines_history IS
        'Order lines before 2026-01-01, read from Parquet in Amazon S3 through aurora_analytics '
        '(synthetic 2025 history). One row per ordered product, with line_revenue = quantity * '
        'unit_price. Orders from 2026-01-01 are in analytics.orders and analytics.order_items.'
"""
COMMENTS_SQL = """
    COMMENT ON VIEW analytics.order_lines IS
        'One row per ordered product: the order, the product and its category, and '
        'line_revenue = quantity * unit_price. Filter on status to leave out cancelled orders.';
    COMMENT ON COLUMN analytics.orders.status IS
        'delivered, shipped, cancelled or returned';
"""


class Customer(NamedTuple):
    """A generated customer: the four ``shop.customers`` columns plus what drives the orders.

    Attributes:
        customer_id: Primary key.
        segment: One of ``SEGMENTS``.
        region: One of ``REGIONS``.
        created_at: Signup time.
        ends_at: The last moment the customer can order: ``WINDOW_END`` unless the customer churns.
        activity: Relative purchase frequency (heavy-tailed).
    """

    customer_id: int
    segment: str
    region: str
    created_at: datetime
    ends_at: datetime
    activity: float


def _random_time(rng: random.Random, start: datetime, end: datetime) -> datetime:
    return start + timedelta(seconds=rng.randrange(int((end - start).total_seconds()) + 1))


def _signup_time(rng: random.Random) -> datetime:
    if rng.random() < EARLY_SIGNUP_SHARE:
        return _random_time(rng, SIGNUP_START, WINDOW_START - timedelta(seconds=1))
    return _random_time(rng, WINDOW_START, WINDOW_END - timedelta(days=30))


def _churn_time(rng: random.Random, created_at: datetime) -> datetime:
    """Return when a churning customer stops ordering: 10% to 90% of the way to the window end."""
    active_from = max(created_at, WINDOW_START)
    return active_from + (WINDOW_END - active_from) * rng.uniform(0.1, 0.9)


def generate_customers(rng: random.Random) -> list[Customer]:
    """Return the customers: about 55% signed up before 2025, about 15% churn.

    Purchase frequency (``activity``) is log-normal, so a tenth of the customers place roughly
    40% of the orders.

    Args:
        rng: The seeded generator; the only source of randomness.

    Returns:
        ``CUSTOMERS`` customers numbered from 1, each with a segment, region, signup time, the
        end of its activity and its purchase frequency.
    """
    customers = []
    for number in range(1, CUSTOMERS + 1):
        segment = rng.choices(SEGMENTS, SEGMENT_WEIGHTS)[0]
        region = rng.choices(REGIONS, REGION_WEIGHTS)[0]
        created_at = _signup_time(rng)
        churns = rng.random() < CHURN_SHARE
        ends_at = _churn_time(rng, created_at) if churns else WINDOW_END
        activity = rng.lognormvariate(0.0, ACTIVITY_SIGMA)
        customers.append(Customer(number, segment, region, created_at, ends_at, activity))
    return customers


def _category_weight(size: int) -> float:
    """Return a category's share weight: its number of products, with diminishing returns."""
    return size**CATEGORY_SIZE_EXPONENT


def category_trends(
    rng: random.Random, sizes: dict[str, int], store_growth: float
) -> dict[str, float]:
    """Return each category's revenue growth target, January to November 2026 over 2025.

    The named categories take ``CATEGORY_GROWTH``, ``STORE_PACED_CATEGORY`` takes the store's
    growth, and every other category draws a target within ``OTHER_GROWTH_SPREAD`` of it. A
    category's share of order lines moves by ``(1 + target) / (1 + store_growth)`` a year, and
    the shares add up to one, so the targets weighted by share of lines must average
    ``store_growth``: the drawn targets shift together by whatever the named ones add (on lab 1's
    catalog, about six points down), never below ``LOWEST_TARGET``.

    Args:
        rng: The seeded generator. Targets are drawn in sorted category order, so the same seed
            gives the same targets.
        sizes: The number of priced products in each category of the catalog. Named categories
            missing from it are ignored.
        store_growth: The growth the order plan gives the store (see ``_store_growth``).

    Returns:
        The target of every category in ``sizes``.
    """
    targets, drawn = {}, []
    for name in sorted(sizes):
        if name in CATEGORY_GROWTH:
            targets[name] = CATEGORY_GROWTH[name]
        elif name == STORE_PACED_CATEGORY:
            targets[name] = store_growth
        else:
            targets[name] = store_growth + rng.uniform(-OTHER_GROWTH_SPREAD, OTHER_GROWTH_SPREAD)
            drawn.append(name)
    if drawn:
        weights = {name: _category_weight(size) for name, size in sizes.items()}
        excess = sum(weights[name] * (targets[name] - store_growth) for name in targets)
        shift = excess / sum(weights[name] for name in drawn)
        for name in drawn:
            targets[name] = max(LOWEST_TARGET, targets[name] - shift)
    return targets


def _growth_factor(trend: float, day: int) -> float:
    """Return ``(1 + trend) ** (day / 365)``: the same day a year on is ``1 + trend`` times it."""
    return math.exp(math.log(1 + trend) * day / DAYS_PER_YEAR)


def _day_demand(rng: random.Random) -> list[float]:
    """Return a relative order rate per day: month index, holiday multiplier and daily noise."""
    rates = []
    for number in range(WINDOW_DAYS):
        day = (WINDOW_START + timedelta(days=number)).date()
        holiday = HOLIDAY_MULTIPLIER if day in HOLIDAY_DAYS else 1.0
        noise = rng.lognormvariate(0.0, DAY_NOISE_SIGMA)
        rates.append(MONTH_INDEX[day.month - 1] * holiday * noise)
    return rates


def _allocate_orders(rng: random.Random, demand: list[float]) -> list[tuple[int, str]]:
    """Spread exactly ``ORDERS`` over ``(segment, day)`` cells in proportion to their demand.

    A cell's demand is the day's rate times the segment's base weight times the segment's trend.
    Evenly spaced points along the cumulative demand, from one random start, pick the cells. The
    cells run segment by segment, so every run of a segment's days (a year, say) gets its
    expected number of orders to within one.
    """
    cells = [
        (day, segment, rate * weight * _growth_factor(SEGMENT_TRENDS[segment], day))
        for segment, weight in zip(SEGMENTS, SEGMENT_WEIGHTS)
        for day, rate in enumerate(demand)
    ]
    step = sum(cell[2] for cell in cells) / ORDERS
    point = rng.random() * step
    placed: list[tuple[int, str]] = []
    cumulative = 0.0
    for day, segment, weight in cells:
        cumulative += weight
        while len(placed) < ORDERS and point < cumulative:
            placed.append((day, segment))
            point += step
    while len(placed) < ORDERS:
        placed.append(placed[-1])
    return placed


class _Spread:
    """Evenly spread picks: the values ``start + n * step`` modulo 1, from a seeded start.

    Any run of these values (a low-discrepancy sequence) falls in each part of [0, 1) in
    proportion to its length, give or take one value, so picks made through it follow their
    weights over any stretch of time instead of drifting by chance. Kinds of pick that advance
    together use different steps (the golden and silver ratios), so they are not correlated.
    """

    def __init__(self, rng: random.Random, step: float):
        self.value = rng.random()
        self.step = step

    def pick(self, cumulative: list[float]) -> int:
        """Return the index of the next pick, for weights given as running totals."""
        self.value = (self.value + self.step) % 1.0
        index = bisect.bisect(cumulative, self.value * cumulative[-1])
        return min(index, len(cumulative) - 1)


class _Roster:
    """Customers by segment, picked by activity among those active at a given time."""

    def __init__(self, customers: list[Customer]):
        self.members = {name: [c for c in customers if c.segment == name] for name in SEGMENTS}
        self.cumulative = {
            name: list(itertools.accumulate(c.activity for c in members))
            for name, members in self.members.items()
        }

    def pick(self, rng: random.Random, segment: str, when: datetime) -> Customer:
        """Return a customer of ``segment`` who has signed up and not churned by ``when``.

        Draws by activity and rejects customers who are not active, which is a draw by activity
        among the active ones.
        """
        members, cumulative = self.members[segment], self.cumulative[segment]
        for _ in range(ROSTER_ATTEMPTS):
            customer = members[bisect.bisect(cumulative, rng.random() * cumulative[-1])]
            if customer.created_at <= when <= customer.ends_at:
                return customer
        active = [c for c in members if c.created_at <= when <= c.ends_at]
        if not active:
            raise ValueError(f"No {segment} customer is active at {when.isoformat()}.")
        return rng.choices(active, [c.activity for c in active])[0]


def _price_effect(price: Any) -> float:
    """Return how much a price leaves of a product's demand: all of it up to FULL_DEMAND_PRICE."""
    price = float(price)
    return 1.0 if price <= FULL_DEMAND_PRICE else FULL_DEMAND_PRICE / price


def _demand_curve(
    rng: random.Random, products: list[tuple[str, Any, str]]
) -> tuple[list[tuple[str, Any, str]], list[float]]:
    """Return a category's products in price order and the running total of their demand.

    A product's demand is its popularity, ``(rank + POPULARITY_OFFSET) ** -POPULARITY_EXPONENT``
    for a seeded random rank, times its price effect. Price order makes a run of evenly spread
    picks cover cheap and dear products in proportion, so revenue follows the demand too.
    """
    ranked = list(products)
    rng.shuffle(ranked)
    demand = {
        product[0]: (rank + POPULARITY_OFFSET) ** -POPULARITY_EXPONENT * _price_effect(product[1])
        for rank, product in enumerate(ranked, start=1)
    }
    by_price = sorted(products, key=lambda product: (product[1], product[0]))
    return by_price, list(itertools.accumulate(demand[product[0]] for product in by_price))


class _Shelf:
    """The products, picked line by line: a category planned for the day, then a product in it.

    On day ``d`` a category's weight is ``_category_weight(len(products))`` times
    ``(1 + target) ** (d / 365)``, and the day's lines go to the categories in proportion to
    their weights. The targets average the store's growth (``category_trends``), so a category's
    share of lines moves by ``(1 + target) / (1 + store growth)`` a year. Inside a category a few
    products sell most (``_demand_curve``). Each segment has its own evenly spread picks in each
    category, for products and for quantities, so every segment buys each category's products
    and quantities in proportion to their weights.
    """

    def __init__(
        self, rng: random.Random, products: list[tuple[str, Any, str]], store_growth: float
    ):
        by_category: dict[str, list[tuple[str, Any, str]]] = {}
        for product in sorted(products):
            by_category.setdefault(product[2], []).append(product)
        self.names = sorted(by_category)
        self.everything = sorted(products)
        self.products, self.cumulative = {}, {}
        for name in self.names:
            self.products[name], self.cumulative[name] = _demand_curve(rng, by_category[name])
        sizes = {name: len(by_category[name]) for name in self.names}
        self.largest = max(self.names, key=lambda name: (sizes[name], name))
        self.weights = {name: _category_weight(size) for name, size in sizes.items()}
        self.trends = category_trends(rng, sizes, store_growth)
        cells = [(segment, name) for segment in SEGMENTS for name in self.names]
        self.picks = {cell: _Spread(rng, GOLDEN_STEP) for cell in cells}
        self.quantities = {cell: _Spread(rng, SILVER_STEP) for cell in cells}
        self.slots: dict[tuple[int, str], list[str]] = {}

    def plan(self, rng: random.Random, lines: dict[tuple[int, str], int]) -> None:
        """Assign every line of every ``(day, segment)`` cell to a category.

        Each segment keeps its own tally of the lines each category is owed (its expected share
        so far minus the lines it has had), and the most owed category takes the next line, so a
        segment's lines per category never stray more than a line or two from the weights.
        """
        for segment in SEGMENTS:
            owed = {name: rng.random() - 0.5 for name in self.names}
            for day in sorted(day for day, cell in lines if cell == segment):
                self.slots[(day, segment)] = self._assign(rng, owed, day, lines[(day, segment)])

    def _assign(
        self, rng: random.Random, owed: dict[str, float], day: int, count: int
    ) -> list[str]:
        """Return the categories of a day's ``count`` lines, in a random order."""
        weights = [
            self.weights[name] * _growth_factor(self.trends[name], day) for name in self.names
        ]
        total = sum(weights)
        for name, weight in zip(self.names, weights):
            owed[name] += count * weight / total
        chosen = []
        for _ in range(count):
            name = max(owed, key=owed.get)
            owed[name] -= 1
            chosen.append(name)
        rng.shuffle(chosen)
        return chosen

    def next_category(self, day: int, segment: str) -> str:
        """Return the category planned for the next unplaced line of ``(day, segment)``."""
        return self.slots[(day, segment)].pop()

    def product(self, segment: str, category: str) -> tuple[str, Any, str]:
        """Return the segment's next pick among the products of ``category``, by demand."""
        index = self.picks[(segment, category)].pick(self.cumulative[category])
        return self.products[category][index]

    def distinct_product(
        self, segment: str, category: str, taken: dict[str, Any]
    ) -> tuple[str, Any, str] | None:
        """Return a product for a line that the order does not hold yet.

        It comes from ``category`` if one of ``ITEM_ATTEMPTS`` picks is new to the order, else
        from the largest category, else it is the first new product in id order. None only when
        the order already holds every product of the catalog.
        """
        for name in (category, self.largest):
            for _ in range(ITEM_ATTEMPTS):
                product = self.product(segment, name)
                if product[0] not in taken:
                    return product
        return next((product for product in self.everything if product[0] not in taken), None)

    def quantity(self, segment: str, category: str, price: Any) -> int:
        """Return a line's quantity: one above ``SINGLE_UNIT_PRICE``, else from the profile."""
        quantities, weights = QUANTITY_PROFILES[segment]
        index = self.quantities[(segment, category)].pick(list(itertools.accumulate(weights)))
        return 1 if price > SINGLE_UNIT_PRICE else quantities[index]


class _Placed(NamedTuple):
    """One order's slot: when it is placed, which day and segment, and how many lines it has."""

    when: datetime
    day: int
    segment: str
    size: int


def _status(rng: random.Random, placed: datetime) -> str:
    """Draw an order's status on its own: ``shipped`` only in the last ``SHIPPING_DAYS``."""
    recent = placed > WINDOW_END - timedelta(days=SHIPPING_DAYS)
    names, weights = RECENT_STATUSES if recent else SETTLED_STATUSES
    return rng.choices(names, weights)[0]


def _order_items(shelf: _Shelf, order_id: int, placed: _Placed) -> list[tuple[Any, ...]]:
    """Return the item rows of an order: distinct products, each with a segment-typical quantity.

    Each line takes the category planned for it. When ``ITEM_ATTEMPTS`` picks there all find
    products the order already holds (a category of one or two products, planned twice for one
    order), the line takes a product of the largest category instead, so the order keeps all
    its lines.
    """
    chosen: dict[str, tuple[Any, ...]] = {}
    for _ in range(placed.size):
        category = shelf.next_category(placed.day, placed.segment)
        product = shelf.distinct_product(placed.segment, category, chosen)
        if product is None:
            break
        product_id, price, product_category = product
        quantity = shelf.quantity(placed.segment, product_category, price)
        chosen[product_id] = (order_id, product_id, quantity, price)
    return list(chosen.values())


def _place_orders(rng: random.Random) -> list[_Placed]:
    """Return the orders in time order: exact timestamp, day, segment and number of lines.

    Each segment's order sizes come from its own evenly spread picks, so its orders average
    the same number of lines in every stretch of time.
    """
    cells = _allocate_orders(rng, _day_demand(rng))
    times = [
        WINDOW_START + timedelta(days=day, seconds=rng.randrange(SECONDS_PER_DAY))
        for day, _ in cells
    ]
    spreads = {segment: _Spread(rng, GOLDEN_STEP) for segment in SEGMENTS}
    even = list(range(1, MAX_ITEMS_PER_ORDER + 1))
    sizes = [1 + spreads[segment].pick(even) for _, segment in cells]
    return sorted(
        _Placed(when, day, segment, size) for when, (day, segment), size in zip(times, cells, sizes)
    )


def _store_growth(placed: list[_Placed]) -> float:
    """Return the growth the order plan gives the store before any category moves.

    It is the growth of expected units, January to November 2026 over 2025: each order's lines
    times its segment's mean quantity. Seasonality, the holiday calendar and the segments'
    trends are in it, so a category whose share of lines stays put grows by about this much.
    """
    units: dict[int, float] = collections.defaultdict(float)
    for order in placed:
        if order.when.month <= WINDOW_END.month:
            units[order.when.year] += order.size * MEAN_QUANTITY[order.segment]
    return units[WINDOW_END.year] / units[WINDOW_START.year] - 1


def generate_orders(
    rng: random.Random, customers: list[Customer], products: list[tuple[str, Any, str]]
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Return the order rows and the order item rows.

    Orders are spread over the window by seasonality and by each segment's trend (see the module
    docstring) and numbered in time order. An order is placed while its customer is active:
    after signup and before any churn. Each item takes its ``unit_price`` from the product's
    price, and each order's status is drawn on its own (``_status``).

    Args:
        rng: The seeded generator; the only source of randomness.
        customers: The output of ``generate_customers``.
        products: ``(product_id, price, category)`` rows of the priced products, in any order.

    Returns:
        ``(orders, items)``: ``(order_id, customer_id, ordered_at, status)`` rows and
        ``(order_id, product_id, quantity, unit_price)`` rows.
    """
    placed = _place_orders(rng)
    roster = _Roster(customers)
    shelf = _Shelf(rng, products, _store_growth(placed))
    lines_per_cell: dict[tuple[int, str], int] = collections.Counter()
    for order in placed:
        lines_per_cell[(order.day, order.segment)] += order.size
    shelf.plan(rng, lines_per_cell)
    orders: list[tuple[Any, ...]] = []
    items: list[tuple[Any, ...]] = []
    for order_id, order in enumerate(placed, start=1):
        customer = roster.pick(rng, order.segment, order.when)
        orders.append((order_id, customer.customer_id, order.when, _status(rng, order.when)))
        items.extend(_order_items(shelf, order_id, order))
    return orders, items


def _copy(conn: psycopg.Connection, table: str, columns: str, rows: list[tuple[Any, ...]]) -> None:
    with conn.cursor() as cursor, cursor.copy(f"COPY {table} ({columns}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)


def seed(conn: psycopg.Connection) -> tuple[dict[str, int], list[tuple[Any, ...]]]:
    """Drop and recreate ``shop`` with the orders from the cutoff on, plus the ``analytics`` views.

    Returns the local row counts and the order lines before the cutoff, which belong in the lake.
    """
    products = conn.execute(
        "SELECT id, price, category FROM products WHERE price IS NOT NULL ORDER BY id"
    ).fetchall()
    if not products:
        raise SystemExit("products has no row with a price, so there is nothing to order.")
    rng = random.Random(SEED)
    customers = generate_customers(rng)
    split = lake.split_history(*generate_orders(rng, customers, products))
    with conn.transaction():
        conn.execute(SCHEMA_SQL)
        rows = [customer[:4] for customer in customers]
        _copy(conn, "shop.customers", "customer_id, segment, region, created_at", rows)
        _copy(conn, "shop.orders", "order_id, customer_id, ordered_at, status", split.orders)
        _copy(conn, "shop.order_items", "order_id, product_id, quantity, unit_price", split.items)
        conn.execute(INDEX_SQL)
        conn.execute(ANALYTICS_SQL)
        conn.execute(COMMENTS_SQL)
    conn.execute("ANALYZE shop.customers")
    conn.execute("ANALYZE shop.orders")
    conn.execute("ANALYZE shop.order_items")
    counts = {
        "customers": len(customers),
        "orders": len(split.orders),
        "order_items": len(split.items),
    }
    return counts, split.lake_lines


def create_history_view(conn: psycopg.Connection) -> None:
    """Create ``analytics.order_lines_history`` over ``lake.order_lines`` and comment it."""
    conn.execute(HISTORY_VIEW_SQL)
    conn.execute(HISTORY_COMMENT_SQL)


def attach_lake(conn: psycopg.Connection, bucket: str, region: str) -> None:
    """Make the uploaded Parquet files readable: extension, ``lake`` schema, foreign table, view.

    Run as the master user. ``lake`` is dropped and recreated, which also drops the history view
    and its grants; ``regrant_reader`` gives them back.
    """
    statement = lake.foreign_table_sql(bucket, region)
    with conn.transaction():
        conn.execute("CREATE EXTENSION IF NOT EXISTS aurora_analytics")
        conn.execute("DROP SCHEMA IF EXISTS lake CASCADE")
        conn.execute("CREATE SCHEMA lake")
        conn.execute(statement)
        create_history_view(conn)


def lake_row_count(conn: psycopg.Connection) -> int:
    """Return ``count(*)`` of the foreign table: proof that Aurora reads the files in Amazon S3."""
    return conn.execute("SELECT count(*) FROM lake.order_lines").fetchone()[0]


def lake_count_problem(expected: int, found: int) -> str | None:
    """Return a message when Aurora reads a different number of lake lines than were written."""
    if expected == found:
        return None
    return (
        f"The lake holds the wrong number of order lines: expected {expected:,}, read {found:,}. "
        f"Stale objects under s3://<LAKE_BUCKET>/{lake.LAKE_PREFIX} from an earlier run, or a "
        "partial read, are the likely causes. Empty that prefix and run this script again."
    )


def lake_region() -> str | None:
    """Return the Region of the cluster in ``DB_CLUSTER_ARN``, or None when it is not one.

    The workshop stack creates the lake bucket in the cluster's Region, and the foreign table
    must name the bucket's Region, which ``AWS_REGION`` on another machine need not be.
    """
    return cluster_region(os.environ.get("DB_CLUSTER_ARN", ""))


def check_prerequisites(conn: psycopg.Connection, bucket: str) -> tuple[list[str], list[str]]:
    """Return what is missing and the reader's rights beyond Lab 4's grants, each with its fix.

    Nothing is written. The rights come from ``reader_rights_problems``; a reseed that went ahead
    would grant an existing ``mcp_reader`` the new views, so they stop it too.
    """
    problems = []
    if not table_exists(conn, "public.products"):
        problems.append(MISSING_PRODUCTS_FIX)
    if lake_region() is None:
        problems.append(CLUSTER_ARN_FIX)
    if not bucket:
        problems.append(MISSING_BUCKET_FIX)
    else:
        try:
            lake.validate_bucket_name(bucket)
        except ValueError as error:
            problems.append(f"LAKE_BUCKET: {error} {lake.BUCKET_FIX}")
    available = conn.execute(
        "SELECT 1 FROM pg_available_extensions WHERE name = 'aurora_analytics'"
    ).fetchone()
    enabled = conn.execute("SELECT current_setting('aurora_analytics.enabled', true)").fetchone()
    if not available:
        problems.append(f"The aurora_analytics extension is not available here. {ANALYTICS_FIX}")
    elif enabled[0] != "on":
        problems.append(f"aurora_analytics.enabled is not on. {ANALYTICS_FIX}")
    return problems, reader_rights_problems(conn)


def refuse(missing: list[str], rights: list[str]) -> None:
    """Print each problem with its fix, and how to remove the reader's rights; exit 1."""
    print("Nothing was changed. Fix this first:")
    for problem in [*missing, *rights]:
        print(bullet(problem))
    if rights:
        print(REMOVE_AND_RERUN.format(rerun=RERUN_SEED))
    sys.exit(1)


def regrant_reader(conn: psycopg.Connection) -> list[str] | None:
    """Give an existing ``mcp_reader`` its view grants back; return None when it does not exist.

    Recreating ``shop`` drops the ``analytics`` views and with them the role's grants. Only
    ``USAGE`` on ``analytics`` and ``SELECT`` on the six ``lake.ANALYTICS_VIEWS`` are granted; the
    password and the role's other settings are left to ``setup_reader.py``. The role is checked
    again first, because the new tables may carry grants it should not have: when it holds a
    right beyond Lab 4's grants, nothing is granted and the script prints each right with its fix
    and exits 1.
    """
    if not reader_exists(conn):
        return None
    problems = reader_rights_problems(conn)
    if problems:
        print(unsafe_message(REGRANT_UNSAFE, problems, RERUN_SETUP))
        sys.exit(1)
    missing = missing_views(conn)
    if missing:
        print(VIEWS_NOT_CREATED.format(views=", ".join(missing)))
        sys.exit(1)
    with conn.transaction():
        return grant_view_access(conn)


def report(
    counts: dict[str, int], lake_orders: int, lake_lines: int, grants: list[str] | None
) -> None:
    """Print the counts, which source holds what, and the state of the reader's grants."""
    print("Seeded synthetic data (not real customers or orders), random seed", SEED)
    for name, count in counts.items():
        print(f"  shop.{name}: {count:,} rows (orders from 2026-01-01)")
    print(f"  lake.order_lines: {lake_lines:,} rows from {lake_orders:,} orders before 2026-01-01")
    print("    Parquet files in Amazon S3, read in place by aurora_analytics")
    print("    proof: SELECT count(*) FROM lake.order_lines ->", f"{lake_lines:,}")
    views = f"analytics views: {', '.join(lake.ANALYTICS_VIEWS)}"
    print(textwrap.fill(views, width=78, initial_indent="  ", subsequent_indent="    "))
    if grants is None:
        print(f"The role {ROLE} does not exist yet: setup_reader.py is the next step.")
    else:
        print(f"The role {ROLE} exists; granting it the new views again (no password change):")
        for statement in grants:
            print(f"  {statement}")


def main(s3_client=None) -> None:
    """Check, seed, upload the history, attach the lake and print the counts; or exit 1.

    Args:
        s3_client: An S3 client; built for the lab's Region when omitted.
    """
    try:
        aws_region = region()
    except RuntimeError as error:
        print(error)
        sys.exit(1)
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as error:
        print(f"Could not connect to the database: {redacted_error(error)}")
        sys.exit(1)
    bucket = os.environ.get("LAKE_BUCKET", "")
    with conn:
        missing, rights = check_prerequisites(conn, bucket)
        if missing or rights:
            refuse(missing, rights)
        counts, lake_lines = seed(conn)
        files = lake.parquet_files(lake_lines)
        client = s3_client or boto3.client("s3", region_name=aws_region)
        failure = lake.upload_history(client, bucket, files)
        if failure:
            print(f"{failure}\n{LAKE_NOT_WRITTEN}")
            sys.exit(1)
        attach_lake(conn, bucket, lake_region())
        grants = regrant_reader(conn)
        total = lake_row_count(conn)
    mismatch = lake_count_problem(len(lake_lines), total)
    if mismatch:
        print(mismatch)
        sys.exit(1)
    report(counts, len({line[0] for line in lake_lines}), total, grants)


if __name__ == "__main__":
    main()
