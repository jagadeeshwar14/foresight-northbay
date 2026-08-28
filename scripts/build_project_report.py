"""Builds reports/project_report.pdf — the technical write-up the
submission portal asks for separately from the executive readout
(overview, tech stack, architecture, screenshots, conclusion).
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, HRFlowable, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

styles = getSampleStyleSheet()
navy = colors.HexColor("#1a1a3d")

styles.add(ParagraphStyle("H1", parent=styles["Heading1"], textColor=navy, spaceAfter=10))
styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=8))
styles.add(ParagraphStyle("Mono", parent=styles["Code"], fontSize=9, leading=13, backColor=colors.HexColor("#f2f2f7")))
styles.add(ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.5, leading=11))
styles.add(ParagraphStyle("CellHead", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.white))

story = []


def header(title):
    story.append(Paragraph(title, styles["H1"]))
    story.append(HRFlowable(width="100%", color=navy, thickness=1))
    story.append(Spacer(1, 10))


header("Project FORESIGHT — Project Report")
story.append(Paragraph("NorthBay Living · Demand &amp; Inventory Intelligence · Zidio Development Internship", styles["Body"]))
story.append(Spacer(1, 12))

story.append(Paragraph("<b>1. Overview</b>", styles["Body"]))
story.append(Paragraph(
    "NorthBay Living is a direct-to-consumer home &amp; lifestyle brand that plans inventory on "
    "spreadsheets and gut feel, resulting in stockouts on best-sellers and overstock on slow "
    "movers. This project builds a reproducible data pipeline, a weekly SKU-level demand forecast, "
    "a stockout/overstock risk scoring engine, a planning dashboard, and a scoring service, so the "
    "operations team can decide what to reorder and what to clear without needing a data scientist "
    "involved day to day.",
    styles["Body"],
))

story.append(Paragraph("<b>2. Key features</b>", styles["Body"]))
cell = styles["Cell"]
head = styles["CellHead"]
features_data = [
    [Paragraph("ID", head), Paragraph("Feature", head), Paragraph("Description", head), Paragraph("Acceptance criteria", head)],
    [Paragraph("F1", cell), Paragraph("Data pipeline", cell),
     Paragraph("Cleans and validates the 4 raw CSV extracts into one analysis-ready dataset.", cell),
     Paragraph("Re-runs end-to-end from raw data with zero manual steps; writes a data quality report automatically.", cell)],
    [Paragraph("F2", cell), Paragraph("EDA", cell),
     Paragraph("Notebook covering demand trends, promo lift, revenue concentration, dead stock.", cell),
     Paragraph("At least 3 concrete, numbers-backed insights that actually inform modelling choices.", cell)],
    [Paragraph("F3", cell), Paragraph("Seasonal-naive baseline", cell),
     Paragraph("Last-year-same-week baseline scored with WAPE/MAPE/bias.", cell),
     Paragraph("Backtested on rolling-origin folds, never a single train/test split.", cell)],
    [Paragraph("F4", cell), Paragraph("Demand forecast model", cell),
     Paragraph("LightGBM, direct 8-week horizon, one model per horizon step, lag/rolling/calendar features.", cell),
     Paragraph("Beats the baseline on a rolling-origin backtest without leaking future information into features.", cell)],
    [Paragraph("F5", cell), Paragraph("Risk scoring", cell),
     Paragraph("Per-SKU stockout/overstock score and quadrant with rupee impact.", cell),
     Paragraph("Every SKU lands in exactly one quadrant with a recommended action and a rupee figure attached.", cell)],
    [Paragraph("F6", cell), Paragraph("Planning dashboard", cell),
     Paragraph("Streamlit app: KPIs, decisioning grid, forecast-vs-actual, prioritised action lists.", cell),
     Paragraph("Deployed to a public URL; filterable by category/SKU with no code changes needed.", cell)],
    [Paragraph("F7", cell), Paragraph("Scoring service", cell),
     Paragraph("FastAPI endpoints for single-SKU and batch scoring.", cell),
     Paragraph("Runs locally with one command; returns a graceful 404 for an unknown SKU.", cell)],
    [Paragraph("F8", cell), Paragraph("Executive readout", cell),
     Paragraph("4-page PDF with a rupee-denominated bottom line for non-technical stakeholders.", cell),
     Paragraph("Every number in the PDF traces back to a CSV the pipeline produced — none typed in by hand.", cell)],
]
tf = Table(features_data, colWidths=[1.3 * cm, 3.5 * cm, 5.8 * cm, 5.9 * cm])
tf.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), navy),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story.append(tf)
story.append(Spacer(1, 10))

story.append(PageBreak())

story.append(Paragraph("<b>3. Tech stack</b>", styles["Body"]))
stack_data = [
    ["Layer", "Tools"],
    ["Language / analysis", "Python, pandas, numpy"],
    ["Modelling", "LightGBM (gradient-boosted trees), scikit-learn-style backtesting"],
    ["Visualisation", "matplotlib (notebooks), Plotly (dashboard)"],
    ["Dashboard", "Streamlit, deployed on Streamlit Community Cloud"],
    ["Scoring service", "FastAPI (built and tested; see Section 5)"],
    ["Notebooks", "Jupyter"],
    ["Version control", "Git / GitHub"],
]
t = Table(stack_data, colWidths=[4.5 * cm, 11 * cm])
t.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), navy),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5fa")]),
    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
]))
story.append(t)
story.append(Spacer(1, 10))

story.append(Paragraph("<b>4. Architecture</b>", styles["Body"]))
story.append(Paragraph(
    "Four raw CSV extracts flow through a single reproducible pipeline into a clean analysis-ready "
    "dataset, which feeds both the forecast model and the risk scorer. Their output is served two "
    "ways: an interactive dashboard for the operations team, and a scoring service for programmatic "
    "access.",
    styles["Body"],
))
story.append(Paragraph(
    "data/raw (4 CSVs)  →  src/pipeline.py (clean + validate)  →  data/processed/analysis_ready.parquet"
    "<br/>  →  src/features.py (lags, rolling stats)  →  src/model.py (LightGBM, 8-week horizon)"
    "<br/>  →  src/risk.py (stockout/overstock scoring)  →  data/processed/{forecast_latest, risk_scores}.csv"
    "<br/>  →  app/dashboard.py (Streamlit)  +  service/main.py (FastAPI)",
    ParagraphStyle("Arch", parent=styles["Mono"], fontSize=8.5, leading=13),
))
story.append(Spacer(1, 8))
story.append(Paragraph(
    "Every stage re-runs from raw data with no manual steps — cleaning decisions, feature "
    "definitions, and the model itself are all code, not spreadsheet edits.",
    styles["Body"],
))

story.append(PageBreak())

header("5. Visuals")
story.append(Paragraph("Planning dashboard — portfolio snapshot and the stockout/overstock decisioning grid:", styles["Body"]))
story.append(Image(str(REPORTS / "dashboard_screenshot_1.png"), width=15 * cm, height=10.7 * cm))
story.append(Spacer(1, 10))
story.append(Paragraph("Forecast vs. actual and the prioritised action list for a selected SKU:", styles["Body"]))
story.append(Image(str(REPORTS / "dashboard_screenshot_2.png"), width=15 * cm, height=10.7 * cm))
story.append(Spacer(1, 10))
story.append(Paragraph("Decisioning grid as shipped in the executive readout — every SKU by stockout risk vs. overstock risk, sized by rupee value at stake:", styles["Body"]))
story.append(Image(str(REPORTS / "fig_decisioning_grid.png"), width=13.5 * cm, height=11.8 * cm))

story.append(PageBreak())

header("6. Challenges faced &amp; solutions")
story.append(Paragraph(
    "<b>Challenge 1 — week-boundary truncation.</b> The synthetic data's date range originally ended "
    "mid-week, so the last aggregated week in the dataset had only 2 of 7 days of sales instead of 7. "
    "This artificially deflated demand for that week and quietly corrupted one of the four "
    "rolling-origin backtest folds — the kind of bug that doesn't crash anything, it just makes one "
    "number quietly wrong.",
    styles["Body"],
))
story.append(Paragraph(
    "<b>Solution.</b> Found by inspecting per-week row counts rather than trusting the aggregation. "
    "Fixed by aligning the synthetic data's end date to the most recently completed Sunday before "
    "generating it, with a one-week buffer, so every aggregated week is a full 7 days.",
    styles["Body"],
))
story.append(Spacer(1, 8))
story.append(Paragraph(
    "<b>Challenge 2 — target-week feature leakage.</b> The first trained model scored far worse than "
    "the seasonal-naive baseline (WAPE 78% vs. 25%). The cause: promotion and seasonality features "
    "were computed once from the anchor (cutoff) week and reused unchanged across all 8 forecast "
    "horizons. A promotion active in the cutoff week wrongly inflated every one of that SKU's future "
    "week predictions, whether or not a promotion was actually planned for those future weeks.",
    styles["Body"],
))
story.append(Paragraph(
    "<b>Solution.</b> Rebuilt feature engineering to separate two kinds of features: those only known "
    "at the anchor week (lags, rolling stats) and those that must be evaluated for the specific target "
    "week being forecast (month, week-of-year, promo flag, holiday flag), looked up per-horizon via a "
    "weekly calendar table. Once separated correctly, the model honestly beat the baseline on the same "
    "rolling-origin backtest (16.5% vs. 17.1% WAPE) — a real, if modest, improvement.",
    styles["Body"],
))

story.append(PageBreak())

header("7. Scoring service")
story.append(Paragraph(
    "service/main.py implements a FastAPI service with GET /score/{sku_id} and POST /score/batch, "
    "auto-documented at /docs, returning forecast + risk for one or more SKUs. It's built and "
    "tested (including a graceful 404 on an unknown SKU) but not deployed to a second public host — "
    "the brief's own toolset guidance notes the service is optional when the dashboard already "
    "exposes scoring interactively, which ours does. It runs locally with one command "
    "(<font face='Courier'>uvicorn service.main:app</font>) and can be deployed the same way the "
    "dashboard was if a live URL is needed.",
    styles["Body"],
))

header("8. Personal reflection")
story.append(Paragraph("<b>Key learnings</b>", styles["Body"]))
story.append(Paragraph(
    "Rolling-origin backtesting catches problems a single train/test split hides — the truncated-week "
    "bug only showed up because one specific fold looked off, not because a single accuracy number "
    "looked wrong. Feature leakage is often subtle: it isn't only about touching the future target "
    "directly, it's also about which week a supposedly-known-in-advance feature is actually computed "
    "from. And reporting a small, honest improvement (16.5% vs 17.1%) is more useful to a business "
    "than dressing up a bigger number that wouldn't survive scrutiny.",
    styles["Body"],
))
story.append(Paragraph("<b>Industry best practices applied</b>", styles["Body"]))
story.append(Paragraph(
    "Strict separation of anchor-week vs. target-week features; a fully reproducible, script-driven "
    "pipeline instead of manual spreadsheet edits; rolling-origin cross-validation instead of a random "
    "split; and documenting a decision threshold (the 50% risk cut) explicitly as a starting point "
    "rather than a final, tuned number.",
    styles["Body"],
))
story.append(Paragraph("<b>Future roadmap ideas</b>", styles["Body"]))
story.append(Paragraph(
    "Feed in a real forward promotion calendar instead of assuming none; calibrate the 50% risk "
    "threshold against actual reorder outcomes once the model runs against live decisions; add a "
    "monitoring step that flags when live WAPE drifts from the backtest number; and deploy the "
    "FastAPI scoring service if a downstream system needs programmatic access rather than the "
    "dashboard.",
    styles["Body"],
))

story.append(PageBreak())

header("9. Conclusion")
story.append(Paragraph(
    "The forecast model beats a seasonal-naive baseline honestly on a proper rolling-origin "
    "backtest (16.5% vs 17.1% WAPE) — a real but modest improvement, reported as such rather than "
    "oversold. Risk scoring identifies 7 SKUs needing immediate reorder (Rs 30.1 million in revenue "
    "at risk) and 21 overstocked SKUs (Rs 49.9 million in capital locked up), out of 200 SKUs total. "
    "The full reasoning behind every cleaning, modelling, and risk-scoring decision is documented in "
    "the code and in reports/eda_memo.md and reports/executive_readout.pdf.",
    styles["Body"],
))

doc = SimpleDocTemplate(
    str(REPORTS / "project_report.pdf"), pagesize=A4,
    leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
)
doc.build(story)
print("wrote", REPORTS / "project_report.pdf")
