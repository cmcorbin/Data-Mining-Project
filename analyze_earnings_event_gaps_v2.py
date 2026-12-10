
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# File paths and settings
# --------------------------------------------------

DATA_FILE = Path("data/processed/final_earnings_event_dataset.csv")

RESULTS_DIR = Path("data/processed/checkpoint2_results")

EVENT_RESULTS_FILE = (
    RESULTS_DIR / "earnings_event_gap_results_v2.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR / "earnings_event_gap_summary_v2.csv"
)

CATEGORY_FILE = (
    RESULTS_DIR / "earnings_event_gap_categories_v2.csv"
)


# --------------------------------------------------
# Load earnings event dataset
# --------------------------------------------------

print("Loading earnings event dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

df["earnings_date"] = pd.to_datetime(
    df["earnings_date"],
    errors="coerce"
)

df = df.dropna(
    subset=["symbol", "earnings_date"]
).copy()

df = df.sort_values(
    ["symbol", "earnings_date"]
).copy()

print(f"Total earnings events: {len(df):,}")
print(f"Companies represented: {df['symbol'].nunique():,}")


# --------------------------------------------------
# Reconstruct previous earnings events
# --------------------------------------------------

print("\nReconstructing previous earnings events...")

grouped = df.groupby("symbol")

df["previous_earnings_date"] = (
    grouped["earnings_date"].shift(1)
)

df["previous_qtr"] = grouped["qtr"].shift(1)

df["days_since_previous_event"] = (
    df["earnings_date"] - df["previous_earnings_date"]
).dt.days


# --------------------------------------------------
# Identify likely quarterly date gaps
# --------------------------------------------------

print("\nChecking announcement date gaps...")

df["quarterly_date_gap"] = (
    df["days_since_previous_event"].between(60, 120)
)


# --------------------------------------------------
# Parse month/year quarter labels
# --------------------------------------------------

print("\nParsing reporting period labels...")

df["qtr"] = df["qtr"].astype("string").str.strip().str.upper()

df["current_period"] = pd.to_datetime(
    df["qtr"],
    format="%m/%Y",
    errors="coerce"
)

df["previous_period"] = pd.to_datetime(
    df["previous_qtr"],
    format="%m/%Y",
    errors="coerce"
)

# Convert month/year values to monthly periods.

df["current_period_month"] = (
    df["current_period"].dt.to_period("M")
)

df["previous_period_month"] = (
    df["previous_period"].dt.to_period("M")
)

# Calculate difference in reporting-period months.

df["period_month_difference"] = (
    (df["current_period"].dt.year - df["previous_period"].dt.year) * 12
    + df["current_period"].dt.month
    - df["previous_period"].dt.month
)

# A three-month increase indicates consecutive period labels.

df["date_label_consecutive"] = (
    df["period_month_difference"] == 3
)


# --------------------------------------------------
# Check Q1-Q4 labels
# --------------------------------------------------

print("\nChecking quarter-number labels...")

quarter_order = {
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4
}

df["current_qtr_number"] = df["qtr"].map(quarter_order)

df["previous_qtr_number"] = (
    df["previous_qtr"].map(quarter_order)
)

df["quarter_label_consecutive"] = (
    df["current_qtr_number"]
    == (df["previous_qtr_number"] % 4) + 1
)


# --------------------------------------------------
# Combine quarter validation methods
# --------------------------------------------------

print("\nCombining quarter validation methods...")

# Both labels are month/year formatted.

date_label_pair = (
    df["current_period"].notna()
    & df["previous_period"].notna()
)

# Both labels are Q1-Q4 formatted.

quarter_label_pair = (
    df["current_qtr_number"].notna()
    & df["previous_qtr_number"].notna()
)

df["quarter_label_type"] = "Unavailable or incompatible"

df.loc[
    date_label_pair,
    "quarter_label_type"
] = "Month/year"

df.loc[
    quarter_label_pair,
    "quarter_label_type"
] = "Q1-Q4"

# Validate the month/year format.

df["quarter_label_valid"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="boolean"
)

df.loc[
    date_label_pair,
    "quarter_label_valid"
] = df.loc[
    date_label_pair,
    "date_label_consecutive"
].astype(bool)

# Validate the Q1-Q4 format.

df.loc[
    quarter_label_pair,
    "quarter_label_valid"
] = df.loc[
    quarter_label_pair,
    "quarter_label_consecutive"
].astype(bool)


# --------------------------------------------------
# Identify likely consecutive quarterly events
# --------------------------------------------------

print("\nIdentifying likely consecutive quarterly events...")

# Require both a plausible announcement gap and
# a consecutive reporting-period label.

df["likely_consecutive_quarter"] = (
    df["quarterly_date_gap"]
    & df["quarter_label_valid"].fillna(False)
)


# --------------------------------------------------
# Load complete-case sample
# --------------------------------------------------

print("\nPreparing complete-case sample...")

complete_case = df.dropna(
    subset=[
        "eps_beat",
        "previous_quarter_beat",
        "momentum_10_trading_days"
    ]
).copy()

print(f"Complete-case observations: {len(complete_case):,}")


# --------------------------------------------------
# Calculate summary statistics
# --------------------------------------------------

print("\nCalculating summary statistics...")

summary = pd.DataFrame([{
    "complete_case_observations": len(complete_case),

    "events_with_previous_event": (
        complete_case["days_since_previous_event"].notna().sum()
    ),

    "events_with_60_120_day_gap": (
        complete_case["quarterly_date_gap"].sum()
    ),

    "events_with_month_year_labels": (
        complete_case["quarter_label_type"].eq("Month/year").sum()
    ),

    "events_with_q1_q4_labels": (
        complete_case["quarter_label_type"].eq("Q1-Q4").sum()
    ),

    "events_with_valid_consecutive_labels": (
        complete_case["quarter_label_valid"].eq(True).sum()
    ),

    "likely_consecutive_quarter_events": (
        complete_case["likely_consecutive_quarter"].sum()
    ),

    "likely_consecutive_quarter_percentage": (
        complete_case["likely_consecutive_quarter"].mean() * 100
    )
}])

summary.to_csv(SUMMARY_FILE, index=False)


# --------------------------------------------------
# Calculate category distribution
# --------------------------------------------------

print("\nCalculating quarter validation categories...")

categories = (
    complete_case.groupby(
        ["quarter_label_type", "quarter_label_valid"],
        dropna=False
    )
    .size()
    .reset_index(name="event_count")
)

categories["percentage"] = (
    categories["event_count"]
    / len(complete_case)
    * 100
)

categories.to_csv(CATEGORY_FILE, index=False)


# --------------------------------------------------
# Save event-level results
# --------------------------------------------------

complete_case.to_csv(
    EVENT_RESULTS_FILE,
    index=False
)


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== REVISED EARNINGS GAP ANALYSIS ==========")

print(f"Complete-case observations: {len(complete_case):,}")

print(
    "Events with 60-120 day gaps: "
    f"{complete_case['quarterly_date_gap'].sum():,}"
)

print(
    "Month/year labels: "
    f"{complete_case['quarter_label_type'].eq('Month/year').sum():,}"
)

print(
    "Q1-Q4 labels: "
    f"{complete_case['quarter_label_type'].eq('Q1-Q4').sum():,}"
)

print(
    "Valid consecutive quarter labels: "
    f"{complete_case['quarter_label_valid'].eq(True).sum():,}"
)

print(
    "Likely consecutive quarterly events: "
    f"{complete_case['likely_consecutive_quarter'].sum():,}"
)

print(
    "Percentage likely consecutive: "
    f"{complete_case['likely_consecutive_quarter'].mean() * 100:.2f}%"
)

print("\nQuarter validation categories:")

print(categories.to_string(index=False))

print("\nResults saved:")

print(EVENT_RESULTS_FILE.resolve())
print(SUMMARY_FILE.resolve())
print(CATEGORY_FILE.resolve())

print("\nAnalysis complete.")
