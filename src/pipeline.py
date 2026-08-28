"""Ingest the four raw extracts, clean them, and write one analysis-ready
dataset to data/processed/analysis_ready.parquet.

Run: python -m src.pipeline
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("foresight.pipeline")

RAW_FILES = {
    "sales_daily": "sales_daily.csv",
    "sku_master": "sku_master.csv",
    "calendar": "calendar.csv",
    "inventory_snapshots": "inventory_snapshots.csv",
}


def ingest() -> dict[str, pd.DataFrame]:
    tables = {}
    for name, fname in RAW_FILES.items():
        path = RAW_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"missing raw extract: {path}")
        tables[name] = pd.read_csv(path)
        log.info("ingested %-22s %6d rows  %d cols", fname, *tables[name].shape)
    return tables


def validate(tables: dict[str, pd.DataFrame]) -> dict:
    """Log data-quality issues on the raw tables before anything is fixed."""
    issues: dict[str, dict] = {}
    for name, df in tables.items():
        issues[name] = {
            "n_rows": len(df),
            "n_duplicate_rows": int(df.duplicated().sum()),
            "nulls_by_column": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        }

    sm = tables["sku_master"]
    issues["sku_master"]["duplicate_sku_ids"] = int(sm["sku_id"].duplicated().sum())
    issues["sku_master"]["category_label_variants"] = sorted(sm["category"].astype(str).str.strip().unique())

    cal = tables["calendar"]
    issues["calendar"]["season_label_variants"] = sorted(cal["season"].astype(str).str.strip().unique())

    inv = tables["inventory_snapshots"]
    issues["inventory_snapshots"]["negative_on_hand_rows"] = int((inv["on_hand_units"] < 0).sum())

    log.info("validation summary (pre-clean):")
    for name, d in issues.items():
        summary = {k: v for k, v in d.items() if k not in ("category_label_variants", "season_label_variants")}
        log.info("  %s: %s", name, summary)
    return issues


def clean_sku_master(sm: pd.DataFrame) -> pd.DataFrame:
    sm = sm.drop_duplicates(subset="sku_id", keep="first").copy()
    sm["category"] = sm["category"].astype(str).str.strip().str.title()
    sm["subcategory"] = sm["subcategory"].astype(str).str.strip().str.title()
    sm["launch_date"] = pd.to_datetime(sm["launch_date"])
    return sm


def clean_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    cal = cal.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["season"] = cal["season"].astype(str).str.strip().str.title()
    return cal


def clean_sales_daily(sd: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    sd = sd.drop_duplicates().copy()
    sd["date"] = pd.to_datetime(sd["date"])

    # missing price -> fall back to the SKU's list price
    price_lookup = sku_master.set_index("sku_id")["list_price"]
    missing_price = sd["unit_price"].isna()
    sd.loc[missing_price, "unit_price"] = sd.loc[missing_price, "sku_id"].map(price_lookup)

    # missing revenue -> recompute from units * price, once price is filled
    missing_revenue = sd["revenue"].isna()
    sd.loc[missing_revenue, "revenue"] = (
        sd.loc[missing_revenue, "units_sold"] * sd.loc[missing_revenue, "unit_price"]
    )

    bad_units = sd["units_sold"].isna() | (sd["units_sold"] < 0)
    sd = sd.loc[~bad_units].copy()
    sd["promo_flag"] = sd["promo_flag"].fillna(0).astype(int)

    log.info(
        "clean_sales_daily: dropped duplicates, imputed %d prices, %d revenue, dropped %d bad rows",
        int(missing_price.sum()), int(missing_revenue.sum()), int(bad_units.sum()),
    )
    return sd


def clean_inventory_snapshots(inv: pd.DataFrame) -> pd.DataFrame:
    inv = inv.copy()
    inv["date"] = pd.to_datetime(inv["date"])

    n_negative = int((inv["on_hand_units"] < 0).sum())
    inv["on_hand_units"] = inv["on_hand_units"].clip(lower=0)

    # lead time is a supplier property, roughly constant per SKU -> impute
    # from the SKU's own median, falling back to the global median
    global_median = inv["lead_time_days"].median()
    sku_median = inv.groupby("sku_id")["lead_time_days"].transform("median")
    n_missing = int(inv["lead_time_days"].isna().sum())
    inv["lead_time_days"] = inv["lead_time_days"].fillna(sku_median).fillna(global_median)

    log.info(
        "clean_inventory_snapshots: clipped %d negative on_hand, imputed %d lead_time_days",
        n_negative, n_missing,
    )
    return inv


def build_analysis_ready(sales_daily, sku_master, calendar, inventory_snapshots) -> pd.DataFrame:
    df = sales_daily.merge(sku_master, on="sku_id", how="left", validate="many_to_one")
    df = df.merge(calendar, on="date", how="left", validate="many_to_one")

    # inventory is weekly, sales is daily -> carry the last known stock
    # position forward to each sales date
    df = pd.merge_asof(
        df.sort_values("date"),
        inventory_snapshots.sort_values("date"),
        on="date",
        by="sku_id",
        direction="backward",
    )
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)

    n_no_inventory = int(df["on_hand_units"].isna().sum())
    log.info("build_analysis_ready: %d rows before a SKU's first stock snapshot (no inventory yet)", n_no_inventory)
    return df


def write_data_quality_report(pre_issues: dict, analysis_ready: pd.DataFrame) -> None:
    lines = ["# Data-quality findings\n", "Issues found on the raw extracts, before cleaning:\n"]
    for name, d in pre_issues.items():
        lines.append(f"## {name}")
        lines.append(f"- rows: {d['n_rows']:,}")
        lines.append(f"- exact duplicate rows: {d['n_duplicate_rows']:,}")
        if d["nulls_by_column"]:
            lines.append(f"- missing values by column: {d['nulls_by_column']}")
        if "duplicate_sku_ids" in d:
            lines.append(f"- duplicate sku_id rows: {d['duplicate_sku_ids']}")
        if "category_label_variants" in d:
            lines.append(f"- category label variants seen: {d['category_label_variants']}")
        if "season_label_variants" in d:
            lines.append(f"- season label variants seen: {d['season_label_variants']}")
        if "negative_on_hand_rows" in d:
            lines.append(f"- negative on_hand_units rows: {d['negative_on_hand_rows']}")
        lines.append("")

    lines.append("# How each issue was handled\n")
    lines.append(
        "See the clean_* functions in src/pipeline.py for the fix behind each item above.\n"
    )
    lines.append("# Output\n")
    lines.append(
        f"data/processed/analysis_ready.parquet: {len(analysis_ready):,} rows, "
        f"{analysis_ready.shape[1]} columns, one row per (date, sku_id).\n"
    )

    (REPORTS_DIR / "data_quality_findings.md").write_text("\n".join(lines))
    log.info("wrote %s", REPORTS_DIR / "data_quality_findings.md")


def run() -> pd.DataFrame:
    tables = ingest()
    pre_issues = validate(tables)

    sku_master = clean_sku_master(tables["sku_master"])
    calendar = clean_calendar(tables["calendar"])
    sales_daily = clean_sales_daily(tables["sales_daily"], sku_master)
    inventory_snapshots = clean_inventory_snapshots(tables["inventory_snapshots"])

    analysis_ready = build_analysis_ready(sales_daily, sku_master, calendar, inventory_snapshots)

    out_path = PROCESSED_DIR / "analysis_ready.parquet"
    analysis_ready.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows, %d cols)", out_path, *analysis_ready.shape)

    write_data_quality_report(pre_issues, analysis_ready)
    return analysis_ready


if __name__ == "__main__":
    run()
