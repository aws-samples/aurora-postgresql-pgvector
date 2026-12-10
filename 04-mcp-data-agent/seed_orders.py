"""Seed the synthetic ``shop`` schema and the ``analytics`` views the lab 4 agent reads.

Run from the repository root, in a terminal where you ran `source ~/.workshop/pg-env.sh`:

    uv run python 04-mcp-data-agent/seed_orders.py

The orders are synthetic: a seeded random generator makes 2,000 customers and 20,000 orders for
2025-01-01 through 2026-11-30, priced from lab 1's ``products`` table. The same seed gives the
same rows every time. The data tells one story, so the lab's year-over-year questions have
answers worth explaining (January to November 2026 against January to November 2025, revenue
being quantity times unit price over delivered and shipped orders):

- The store grows modestly, about 15% overall. Segments diverge: ``small_business`` about +30%,
  ``consumer`` about +12%, ``enterprise`` about -8%. Enterprise buys in bulk, so its share of
  revenue is larger than its share of orders. Items above 100 are sold one at a time, and demand
  falls as price rises.
- Categories diverge: ``Electronics`` and ``Video Games`` climb, ``Toys & Games`` grows slowly,
  ``Grocery & Gourmet Food`` declines (``CATEGORY_TRENDS``); every other category gets a seeded
  trend between -5% and +15%. A trend moves a category's share of order lines, so each category
  grows by its trend plus or minus what the store as a whole does: the named trends are targets
  that the store's growth lifts by several points.
- Seasonality applies in both years: January and February are slow, July has a Prime Day bump,
  November is the busiest month, and Black Friday to Cyber Monday (2025-11-28 to 2025-12-01 and
  2026-11-27 to 2026-11-30) run at three times the surrounding daily rate.
- About 55% of customers signed up before 2025 (from 2023-01-01), the rest during the window;
  about 15% churn and place no orders after an end date; purchase frequency is heavy-tailed, so
  the top 10% of customers place about 40% of the orders.
- Orders are ``shipped`` only in the last 14 days of the window (most of those are); older
  orders are delivered, cancelled (about 6%) or returned (about 6%).

Orders before 2026-01-01 are history: they go to Amazon S3 as Parquet files (one per quarter of
2025, in the bucket named by ``LAKE_BUCKET``), and Aurora reads them in place through the
``aurora_analytics`` extension as ``analytics.order_lines_history``. Orders from 2026-01-01 stay
in ``shop``. Running the script again drops and recreates ``shop`` and the ``lake`` schema and,
when the ``mcp_reader`` role exists, grants it the views again. Before it writes anything it
checks its prerequisites and exits 1 with the fix for each one that is missing.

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
from datetime import date, datetime, timedelta, timezone
from typing import Any, NamedTuple

import boto3
import psycopg
from setup_reader import ROLE, grant_view_access, reader_views

from workshop_common import lake
from workshop_common.bedrock import REGION
from workshop_common.db import connect, table_exists

SEED = 20261384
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

# The story the data tells, Jan-Nov 2026 against Jan-Nov 2025. Each trend is a yearly growth rate:
# a segment's orders and a category's share of order lines move along it, smoothly through time.
SEGMENT_TRENDS = {"consumer": 0.12, "small_business": 0.30, "enterprise": -0.08}
CATEGORY_TRENDS = {
    "Electronics": 0.35,
    "Video Games": 0.30,
    "Toys & Games": 0.06,
    "Grocery & Gourmet Food": -0.15,
}
OTHER_TREND_RANGE = (-0.05, 0.15)
CATEGORY_TRAFFIC_EXPONENT = 0.5
MIN_CATEGORY_TRAFFIC = 30.0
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
MISSING_BUCKET_FIX = (
    "LAKE_BUCKET is not set. It names the workshop's lake bucket and `workshop-refresh-env` "
    "writes it to ~/.workshop/pg-env.sh: run `source ~/.workshop/pg-env.sh` in this terminal, "
    "then run this script again."
)
ANALYTICS_FIX = (
    "The lake needs Aurora PostgreSQL 18.6 or later with `aurora_analytics.enabled = true` in "
    "the cluster parameter group and the `AuroraAnalytics` role on the cluster. The workshop "
    "stack sets both: point PGHOST at the workshop cluster and run this script again."
)
MISSING_PRODUCTS_FIX = (
    "The products table does not exist. Finish module 2 first: run the pgvector fundamentals "
    "notebook (01-pgvector-fundamentals), which creates and fills products. Then run this "
    "script again."
)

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


def category_trends(rng: random.Random, categories: list[str]) -> dict[str, float]:
    """Return each category's yearly trend: the named ones, a seeded draw for the rest.

    Named categories absent from ``categories`` are ignored. The others are drawn in sorted
    order, so the same seed gives the same trends.
    """
    return {
        name: CATEGORY_TRENDS[name] if name in CATEGORY_TRENDS else rng.uniform(*OTHER_TREND_RANGE)
        for name in sorted(categories)
    }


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
    """Spread exactly ``ORDERS`` over ``(day, segment)`` cells in proportion to their demand.

    A cell's demand is the day's rate times the segment's base weight times the segment's trend.
    Evenly spaced points along the cumulative demand, from one random start, pick the cells, so
    every cell gets its expected count to within one order.
    """
    cells = [
        (day, segment, rate * weight * _growth_factor(SEGMENT_TRENDS[segment], day))
        for day, rate in enumerate(demand)
        for segment, weight in zip(SEGMENTS, SEGMENT_WEIGHTS)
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


class _Shelf:
    """The products, picked by a category whose weight follows its trend, then a product in it.

    A category's weight on a day is ``len(products) ** 0.5`` (at least ``MIN_CATEGORY_TRAFFIC``)
    times its trend factor, so a small category still sells and a category's share of lines moves
    with its trend. ``plan`` hands out each day's lines to the categories by those weights, so
    the totals follow them closely instead of drifting by chance. Within a category products come
    from a shuffled deck, so every product sells about equally often.
    """

    def __init__(self, rng: random.Random, products: list[tuple[str, Any, str]]):
        by_category: dict[str, list[tuple[str, Any, str]]] = {}
        for product in products:
            by_category.setdefault(product[2], []).append(product)
        self.names = sorted(by_category)
        self.trends = category_trends(rng, self.names)
        self.base = [
            max(MIN_CATEGORY_TRAFFIC, len(by_category[name]) ** CATEGORY_TRAFFIC_EXPONENT)
            for name in self.names
        ]
        self.decks = {name: by_category[name] for name in self.names}
        for deck in self.decks.values():
            rng.shuffle(deck)
        self.positions = dict.fromkeys(self.names, 0)
        self.slots: dict[int, list[str]] = {}

    def plan(self, rng: random.Random, lines_per_day: dict[int, int]) -> None:
        """Assign every line of every day to a category, in proportion to the day's weights.

        Each category tracks how many lines it is owed (its expected share so far minus the lines
        it has had) and the most owed category takes the next line, so a category's total never
        strays more than a line or two from its expectation. The order within a day is shuffled.
        """
        owed = {name: rng.random() - 0.5 for name in self.names}
        for day in sorted(lines_per_day):
            count = lines_per_day[day]
            weights = [
                base * _growth_factor(self.trends[name], day)
                for base, name in zip(self.base, self.names)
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
            self.slots[day] = chosen

    def next_category(self, day: int) -> str:
        """Return the category planned for the next unplaced line of ``day``."""
        return self.slots[day].pop()

    def product(self, rng: random.Random, category: str) -> tuple[str, Any, str]:
        """Return the next product of ``category`` from its deck.

        Demand falls with price: a product above ``FULL_DEMAND_PRICE`` is passed over with
        probability ``1 - FULL_DEMAND_PRICE / price``, so a few catalog outliers do not
        decide a category's revenue.
        """
        deck = self.decks[category]
        while True:
            if self.positions[category] == len(deck):
                rng.shuffle(deck)
                self.positions[category] = 0
            candidate = deck[self.positions[category]]
            self.positions[category] += 1
            price = float(candidate[1])
            if price <= FULL_DEMAND_PRICE or rng.random() < FULL_DEMAND_PRICE / price:
                return candidate


class _Placed(NamedTuple):
    """One order's slot: when it is placed, which day and segment, and how many lines it has."""

    when: datetime
    day: int
    segment: str
    size: int


def _status(rng: random.Random, placed: datetime) -> str:
    recent = placed > WINDOW_END - timedelta(days=SHIPPING_DAYS)
    names, weights = RECENT_STATUSES if recent else SETTLED_STATUSES
    return rng.choices(names, weights)[0]


def _order_items(
    rng: random.Random, shelf: _Shelf, order_id: int, placed: _Placed
) -> list[tuple[Any, ...]]:
    """Return the item rows of an order: distinct products, each with a segment-typical quantity."""
    quantities, weights = QUANTITY_PROFILES[placed.segment]
    chosen: dict[str, tuple[Any, ...]] = {}
    for _ in range(placed.size):
        category = shelf.next_category(placed.day)
        for _ in range(ITEM_ATTEMPTS):
            product_id, price, _category = shelf.product(rng, category)
            if product_id not in chosen:
                quantity = 1 if price > SINGLE_UNIT_PRICE else rng.choices(quantities, weights)[0]
                chosen[product_id] = (order_id, product_id, quantity, price)
                break
    return list(chosen.values())


def _place_orders(rng: random.Random) -> list[_Placed]:
    """Return the orders in time order: exact timestamp, day, segment and number of lines."""
    cells = _allocate_orders(rng, _day_demand(rng))
    times = [
        WINDOW_START + timedelta(days=day, seconds=rng.randrange(SECONDS_PER_DAY))
        for day, _ in cells
    ]
    sizes = [rng.randint(1, MAX_ITEMS_PER_ORDER) for _ in cells]
    return sorted(
        _Placed(when, day, segment, size) for when, (day, segment), size in zip(times, cells, sizes)
    )


def generate_orders(
    rng: random.Random, customers: list[Customer], products: list[tuple[str, Any, str]]
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Return the order rows and the order item rows.

    Orders are spread over the window by seasonality and by each segment's trend (see the module
    docstring), numbered in time order. An order is placed while its customer is active: after
    signup and before any churn. Each item takes its ``unit_price`` from the product's price.

    Args:
        rng: The seeded generator; the only source of randomness.
        customers: The output of ``generate_customers``.
        products: ``(product_id, price, category)`` rows of the priced products.
    """
    placed = _place_orders(rng)
    roster, shelf = _Roster(customers), _Shelf(rng, products)
    lines_per_day: dict[int, int] = collections.Counter()
    for order in placed:
        lines_per_day[order.day] += order.size
    shelf.plan(rng, lines_per_day)
    orders: list[tuple[Any, ...]] = []
    items: list[tuple[Any, ...]] = []
    for order_id, order in enumerate(placed, start=1):
        customer = roster.pick(rng, order.segment, order.when)
        orders.append((order_id, customer.customer_id, order.when, _status(rng, order.when)))
        items.extend(_order_items(rng, shelf, order_id, order))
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


def check_prerequisites(conn: psycopg.Connection, bucket: str) -> list[str]:
    """Return what is missing, each with its fix, without writing anything."""
    problems = []
    if not table_exists(conn, "public.products"):
        problems.append(MISSING_PRODUCTS_FIX)
    if not bucket:
        problems.append(MISSING_BUCKET_FIX)
    else:
        try:
            lake.validate_bucket_name(bucket)
        except ValueError as error:
            problems.append(f"LAKE_BUCKET: {error}")
    available = conn.execute(
        "SELECT 1 FROM pg_available_extensions WHERE name = 'aurora_analytics'"
    ).fetchone()
    enabled = conn.execute("SELECT current_setting('aurora_analytics.enabled', true)").fetchone()
    if not available:
        problems.append(f"The aurora_analytics extension is not available here. {ANALYTICS_FIX}")
    elif enabled[0] != "on":
        problems.append(f"aurora_analytics.enabled is not on. {ANALYTICS_FIX}")
    return problems


def regrant_reader(conn: psycopg.Connection) -> list[str] | None:
    """Give an existing ``mcp_reader`` its view grants back; return None when it does not exist.

    Recreating ``shop`` drops the ``analytics`` views and with them the role's grants. Only
    ``USAGE`` on ``analytics`` and ``SELECT`` on its views are granted; the password and the
    role's other settings are left to ``setup_reader.py``.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,)).fetchone()
    if not exists:
        return None
    with conn.transaction():
        return grant_view_access(conn, reader_views(conn))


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
    print("  analytics views: customers, orders, order_items, products, order_lines,")
    print("    order_lines_history")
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
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as error:
        print(f"Could not connect to the database: {error}")
        sys.exit(1)
    bucket = os.environ.get("LAKE_BUCKET", "")
    with conn:
        problems = check_prerequisites(conn, bucket)
        if problems:
            print("Nothing was changed. Fix this first:")
            for problem in problems:
                print(f"- {problem}")
            sys.exit(1)
        counts, lake_lines = seed(conn)
        files = lake.parquet_files(lake_lines)
        client = s3_client or boto3.client("s3", region_name=REGION)
        failure = lake.upload_history(client, bucket, files)
        if failure:
            print(f"{failure}\nThe shop tables are seeded; run this script again after the fix.")
            sys.exit(1)
        attach_lake(conn, bucket, REGION)
        grants = regrant_reader(conn)
        total = lake_row_count(conn)
    mismatch = lake_count_problem(len(lake_lines), total)
    if mismatch:
        print(mismatch)
        sys.exit(1)
    report(counts, len({line[0] for line in lake_lines}), total, grants)


if __name__ == "__main__":
    main()
