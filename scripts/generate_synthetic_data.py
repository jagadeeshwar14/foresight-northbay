"""Generate the four raw extracts (sales_daily, sku_master, calendar,
inventory_snapshots) matching the schema in Appendix A of the brief.

The official client extracts weren't available in our materials, so this
builds a synthetic dataset with the same schema and the same kind of
messiness a real export has (missing values, duplicates, inconsistent
labels). Not part of the graded pipeline — src/pipeline.py just reads
data/raw/*.csv and doesn't care how those files got there. Seeded for
reproducibility.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

RNG = np.random.default_rng(42)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 0. Time window: 2 years of history, ending last Sunday before "today".
# ---------------------------------------------------------------------------
TODAY = date(2026, 8, 28)
last_sunday = TODAY - timedelta(days=(TODAY.weekday() + 1) % 7)
END_DATE = last_sunday - timedelta(days=7)  # a full Mon-Sun week, one week buffer
START_DATE = END_DATE - timedelta(days=730)
ALL_DATES = pd.date_range(START_DATE, END_DATE, freq="D")

# ---------------------------------------------------------------------------
# 1. sku_master — 200 SKUs across 6 categories
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Furnishings": ["Sofas", "Chairs", "Tables"],
    "Decor": ["Wall Art", "Vases", "Mirrors", "Candles"],
    "Small Appliances": ["Kettles", "Toasters", "Blenders"],
    "Bedding": ["Sheets", "Pillows", "Comforters"],
    "Kitchen & Dining": ["Cookware", "Dinnerware", "Storage"],
    "Lighting": ["Table Lamps", "Floor Lamps", "String Lights"],
}
N_SKUS = 200

cat_choices = list(CATEGORIES.keys())
sku_rows = []
for i in range(1, N_SKUS + 1):
    sku_id = f"SKU-{i:04d}"
    cat = RNG.choice(cat_choices, p=[0.22, 0.20, 0.14, 0.16, 0.16, 0.12])
    subcat = RNG.choice(CATEGORIES[cat])
    # 80% of SKUs are "legacy" (launched well before history starts),
    # 20% launch partway through history -> genuinely sparse history.
    if RNG.random() < 0.8:
        launch_date = START_DATE - timedelta(days=int(RNG.integers(30, 900)))
    else:
        offset = int(RNG.integers(30, 700))
        launch_date = START_DATE + timedelta(days=offset)
    unit_cost = round(float(RNG.uniform(150, 4500)), 2)
    margin = RNG.uniform(1.4, 2.6)
    list_price = round(unit_cost * margin, 2)

    # Deliberate label inconsistency: ~6% of rows get odd casing/spacing.
    cat_label, subcat_label = cat, subcat
    if RNG.random() < 0.06:
        cat_label = cat_label.upper()
    if RNG.random() < 0.06:
        subcat_label = f" {subcat_label.lower()} "

    sku_rows.append(
        dict(
            sku_id=sku_id,
            category=cat_label,
            subcategory=subcat_label,
            launch_date=launch_date,
            unit_cost=unit_cost,
            list_price=list_price,
        )
    )

sku_master = pd.DataFrame(sku_rows)

# A handful of duplicate SKU rows (client extract quirk).
dupes = sku_master.sample(4, random_state=42)
sku_master = pd.concat([sku_master, dupes], ignore_index=True)

sku_master.to_csv(RAW_DIR / "sku_master.csv", index=False)

# ---------------------------------------------------------------------------
# 2. calendar — one row per date
# ---------------------------------------------------------------------------
def season_of(month: int) -> str:
    return {12: "Winter", 1: "Winter", 2: "Winter",
            3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer",
            9: "Fall", 10: "Fall", 11: "Fall"}[month]

HOLIDAYS = set()
for y in range(START_DATE.year, END_DATE.year + 1):
    HOLIDAYS.update({date(y, 1, 1), date(y, 1, 26), date(y, 8, 15),
                      date(y, 10, 2), date(y, 12, 25)})

# Named promo windows (store-wide sales events).
PROMO_WINDOWS = []
for y in range(START_DATE.year, END_DATE.year + 1):
    PROMO_WINDOWS += [
        (date(y, 1, 1), date(y, 1, 7), "New Year Sale"),
        (date(y, 6, 15), date(y, 6, 25), "Summer Clearance"),
        (date(y, 10, 20), date(y, 10, 31), "Festive Season Sale"),
        (date(y, 11, 24), date(y, 11, 29), "Black Friday"),
    ]

def promo_event_of(d: date):
    for start, end, name in PROMO_WINDOWS:
        if start <= d <= end:
            return name
    return np.nan

cal_rows = []
for d in ALL_DATES:
    dd = d.date()
    season = season_of(dd.month)
    if RNG.random() < 0.05:  # inconsistent label noise
        season = season.lower()
    cal_rows.append(
        dict(
            date=dd,
            week=int(dd.isocalendar()[1]),
            month=dd.month,
            season=season,
            is_holiday=int(dd in HOLIDAYS),
            promo_event=promo_event_of(dd),
        )
    )
calendar = pd.DataFrame(cal_rows)
calendar.to_csv(RAW_DIR / "calendar.csv", index=False)

# ---------------------------------------------------------------------------
# 3. sales_daily — one row per SKU per day (from launch, within history)
# ---------------------------------------------------------------------------
promo_date_set = set(calendar.loc[calendar["promo_event"].notna(), "date"])
holiday_date_set = set(calendar.loc[calendar["is_holiday"] == 1, "date"])

sales_frames = []
sku_master_unique = sku_master.drop_duplicates("sku_id")

# Assign each SKU a "popularity" tier so we get genuine top-movers and
# dead stock, not just noise around one mean.
tier_probs = [0.10, 0.55, 0.25, 0.10]  # top-mover, normal, slow, dead
tiers = RNG.choice(["top", "normal", "slow", "dead"], size=len(sku_master_unique), p=tier_probs)
base_demand_map = {"top": (25, 45), "normal": (6, 18), "slow": (1, 5), "dead": (0, 1.2)}

for (idx, sku), tier in zip(sku_master_unique.iterrows(), tiers):
    sku_id = sku["sku_id"]
    launch = pd.Timestamp(sku["launch_date"])
    unit_price = sku["list_price"]
    lo, hi = base_demand_map[tier]
    base = RNG.uniform(lo, hi)
    # weekly seasonality: weekend lift for home/lifestyle categories
    weekday_mult = np.array([0.9, 0.9, 0.95, 1.0, 1.05, 1.3, 1.25])
    # mild upward trend over the 2 years
    trend_per_day = RNG.uniform(-0.0003, 0.0008)

    sku_dates = ALL_DATES[ALL_DATES >= max(launch, ALL_DATES[0])]
    n = len(sku_dates)
    if n == 0:
        continue

    t = np.arange(n)
    seasonal_year = 1 + 0.18 * np.sin(2 * np.pi * (t / 365.25) + RNG.uniform(0, 2 * np.pi))
    wd = np.array([weekday_mult[d.weekday()] for d in sku_dates])
    trend = 1 + trend_per_day * t
    noise = RNG.normal(1.0, 0.22, size=n).clip(0.1, None)

    lam = base * seasonal_year * wd * trend * noise
    promo_flag = np.array([1 if d.date() in promo_date_set else 0 for d in sku_dates])
    holiday_flag = np.array([1 if d.date() in holiday_date_set else 0 for d in sku_dates])
    lam = lam * (1 + 0.6 * promo_flag) * (1 + 0.35 * holiday_flag)
    lam = np.clip(lam, 0, None)

    units_sold = RNG.poisson(lam)
    # Selling price dips slightly on promo days.
    price = np.where(promo_flag == 1, unit_price * RNG.uniform(0.8, 0.9, size=n), unit_price)
    revenue = np.round(units_sold * price, 2)

    sales_frames.append(
        pd.DataFrame(
            dict(
                date=sku_dates.date,
                sku_id=sku_id,
                units_sold=units_sold,
                revenue=revenue,
                unit_price=np.round(price, 2),
                promo_flag=promo_flag,
            )
        )
    )

sales_daily = pd.concat(sales_frames, ignore_index=True)

# --- Deliberate data-quality issues -----------------------------------
# Missing values: ~1.5% of revenue, ~0.8% of unit_price blanked out.
mask = RNG.random(len(sales_daily)) < 0.015
sales_daily.loc[mask, "revenue"] = np.nan
mask2 = RNG.random(len(sales_daily)) < 0.008
sales_daily.loc[mask2, "unit_price"] = np.nan

# Duplicate rows: ~0.4% of rows duplicated (client export glitch).
dupe_rows = sales_daily.sample(frac=0.004, random_state=42)
sales_daily = pd.concat([sales_daily, dupe_rows], ignore_index=True)

sales_daily = sales_daily.sample(frac=1.0, random_state=1).reset_index(drop=True)  # shuffle
sales_daily.to_csv(RAW_DIR / "sales_daily.csv", index=False)

# ---------------------------------------------------------------------------
# 4. inventory_snapshots — weekly stock position per SKU
# ---------------------------------------------------------------------------
snap_dates = pd.date_range(START_DATE, END_DATE, freq="W-SUN")
inv_rows = []

for (idx, sku), tier in zip(sku_master_unique.iterrows(), tiers):
    sku_id = sku["sku_id"]
    launch = pd.Timestamp(sku["launch_date"])
    lo, hi = base_demand_map[tier]
    avg_weekly_demand = ((lo + hi) / 2) * 7
    lead_time = int(RNG.integers(7, 28))
    reorder_point = round(avg_weekly_demand * (lead_time / 7) * RNG.uniform(1.1, 1.6), 0)

    on_hand = max(reorder_point * RNG.uniform(1.0, 2.0), 5)
    on_order = 0

    for snap in snap_dates:
        if snap < launch:
            continue
        weekly_sales = RNG.poisson(max(avg_weekly_demand, 0.1))
        on_hand = max(on_hand - weekly_sales, 0)

        # simple reorder logic: if projected position dips below reorder
        # point, place an order that arrives after lead_time_days
        if on_hand + on_order < reorder_point and on_order == 0:
            on_order = round(avg_weekly_demand * 3, 0)  # ~3 weeks of cover
        elif on_order > 0 and RNG.random() < (7 / max(lead_time, 1)):
            on_hand += on_order
            on_order = 0

        # inject some intentionally overstocked / stocked-out SKUs so the
        # risk-scoring exercise has real signal to find
        if tier == "dead" and RNG.random() < 0.4:
            on_hand += RNG.uniform(20, 60)  # dead stock piling up
        if tier == "top" and RNG.random() < 0.15:
            on_hand = max(on_hand - RNG.uniform(5, 15), 0)  # running hot, near stockout

        inv_rows.append(
            dict(
                date=snap.date(),
                sku_id=sku_id,
                on_hand_units=round(on_hand, 0),
                on_order_units=round(on_order, 0),
                lead_time_days=lead_time,
                reorder_point=reorder_point,
            )
        )

inventory_snapshots = pd.DataFrame(inv_rows)

# Deliberate issues: a few negative on_hand entries (data-entry error),
# a few missing lead_time_days.
neg_idx = inventory_snapshots.sample(frac=0.003, random_state=7).index
inventory_snapshots.loc[neg_idx, "on_hand_units"] *= -1
miss_idx = inventory_snapshots.sample(frac=0.01, random_state=8).index
inventory_snapshots.loc[miss_idx, "lead_time_days"] = np.nan

inventory_snapshots.to_csv(RAW_DIR / "inventory_snapshots.csv", index=False)

# ---------------------------------------------------------------------------
print("Generated raw extracts into", RAW_DIR)
for f in ["sku_master.csv", "calendar.csv", "sales_daily.csv", "inventory_snapshots.csv"]:
    df = pd.read_csv(RAW_DIR / f)
    print(f"  {f:28s} {len(df):>7,} rows  {df.shape[1]} cols")
