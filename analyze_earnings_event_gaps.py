
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# File paths and settings
# --------------------------------------------------

DATA_FILE = Path("data/processed/final_earnings_event_dataset.csv")

RESULTS_DIR = Path("data/processed/checkpoint2_results")

GAP_RESULTS_FILE = RESULTS_DIR / "earnings_event_gap_results.csv"

GAP_SUMMARY_FILE = RESULTS_DIR / "earnings_event_gap_summary.csv"

GAP_DISTRIBUTION_FILE = RESULTS_DIR / "earnings_event_gap_distribution.csv"

QTR_TRANSITION_FILE = RESULTS_DIR / "earnings_quarter_transitions.csv"


# --------------------------------------------------
# Load earnings event dataset
# --------------------------------------------------

print("Loading earnings event dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

df["earnings_date"] = pd.to_datetime(
    df["earnings_date"],
    errors="coerce"
)

df = df.dropna(subset=["symbol", "earnings_date"]).copy()

df = df.sort_values(
    ["symbol", "earnings_date"]
).copy()

print(f"Total earnings events: {len(df):,}")
print(f"Companies represented: {df['symbol'].nunique():,}")


# --------------------------------------------------
# Reconstruct previous earnings announcement dates
# --------------------------------------------------

print("\nReconstructing previous earnings announcement dates...")

df["previous_earnings_date"] = (
    df.groupby("symbol")["earnings_date"].shift(1)
)

df["days_since_previous_event"] = (
    df["earnings_date"] - df["previous_earnings_date"]
).dt.days

# First available event for each company has no predecessor.

df["has_previous_event"] = (
    df["previous_earnings_date"].notna()
).astype(int)


# --------------------------------------------------
# Categorize announcement gaps
# --------------------------------------------------

print("\nCategorizing announcement gaps...")

def categorize_gap(days):

    if pd.isna(days):
        return "No previous event"

    if days < 30:
        return "Less than 30 days"

    elif days < 60:
        return "30-59 days"

    elif days < 90:
        return "60-89 days"

    elif days < 120:
        return "90-119 days"

    elif days < 150:
        return "120-149 days"

    elif days < 180:
        return "150-179 days"

    else:
        return "180 or more days"


df["event_gap_category"] = (
    df["days_since_previous_event"].apply(categorize_gap)
)


# --------------------------------------------------
# Identify likely quarterly gaps
# --------------------------------------------------

print("\nIdentifying likely quarterly reporting intervals...")

# A gap of 60-120 calendar days is used as an initial
# screening range for potentially consecutive quarterly events.
# This is a diagnostic threshold, not proof of fiscal continuity.

df["likely_quarterly_gap"] = (
    df["days_since_previous_event"].between(60, 120)
).astype("Int64")

df.loc[
    df["days_since_previous_event"].isna(),
    "likely_quarterly_gap"
] = pd.NA


# --------------------------------------------------
# Examine quarter transitions
# --------------------------------------------------

print("\nExamining quarter transitions...")

df["qtr"] = df["qtr"].astype("string").str.strip().str.upper()

df["previous_qtr"] = (
    df.groupby("symbol")["qtr"].shift(1)
)

quarter_order = {
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4
}

df["current_qtr_number"] = df["qtr"].map(quarter_order)

df["previous_qtr_number"] = df["previous_qtr"].map(
    quarter_order
)

# Q1 -> Q2 -> Q3 -> Q4 -> Q1 is a consecutive
# quarter-label transition.

df["consecutive_qtr_label"] = (
    df["current_qtr_number"]
    == (df["previous_qtr_number"] % 4) + 1
).astype("Int64")

df.loc[
    df["previous_qtr_number"].isna()
    | df["current_qtr_number"].isna(),
    "consecutive_qtr_label"
] = pd.NA


# --------------------------------------------------
# Identify likely consecutive-quarter observations
# --------------------------------------------------

print("\nCreating consecutive-quarter indicators...")

# This combines the date-gap screen with the quarter-label transition.
# It is still a proxy because Q1-Q4 labels do not identify fiscal years.

df["likely_consecutive_quarter"] = (
    (df["likely_quarterly_gap"] == 1)
    & (df["consecutive_qtr_label"] == 1)
).astype("Int64")

df.loc[
    df["previous_earnings_date"].isna()
    | df["consecutive_qtr_label"].isna(),
    "likely_consecutive_quarter"
] = pd.NA


# --------------------------------------------------
# Save event-level results
# --------------------------------------------------

df.to_csv(GAP_RESULTS_FILE, index=False)


# --------------------------------------------------
# Calculate gap distribution
# --------------------------------------------------

print("\nCalculating gap distribution...")

gap_distribution = (
    df["event_gap_category"]
    .value_counts(dropna=False)
    .rename_axis("gap_category")
    .reset_index(name="event_count")
)

gap_distribution["percentage"] = (
    gap_distribution["event_count"] / len(df) * 100
)

gap_distribution.to_csv(
    GAP_DISTRIBUTION_FILE,
    index=False
)


# --------------------------------------------------
# Calculate overall gap summary
# --------------------------------------------------

print("\nCalculating overall gap summary...")

valid_gaps = df["days_since_previous_event"].dropna()

complete_case = df.dropna(
    subset=[
        "eps_beat",
        "previous_quarter_beat",
        "momentum_10_trading_days"
    ]
).copy()

complete_case_gaps = complete_case[
    "days_since_previous_event"
].dropna()

summary = pd.DataFrame([{
    "total_events": len(df),
    "companies": df["symbol"].nunique(),
    "events_with_previous_event": len(valid_gaps),
    "median_gap_days": valid_gaps.median(),
    "mean_gap_days": valid_gaps.mean(),
    "q1_gap_days": valid_gaps.quantile(0.25),
    "q3_gap_days": valid_gaps.quantile(0.75),
    "complete_case_events": len(complete_case),
    "complete_case_events_with_previous_event": len(complete_case_gaps),
    "complete_case_likely_quarterly_count": (
        complete_case["likely_quarterly_gap"].eq(1).sum()
    ),
    "complete_case_likely_quarterly_percentage": (
        complete_case["likely_quarterly_gap"].eq(1).mean() * 100
    ),
    "complete_case_consecutive_qtr_label_count": (
        complete_case["consecutive_qtr_label"].eq(1).sum()
    ),
    "complete_case_likely_consecutive_quarter_count": (
        complete_case["likely_consecutive_quarter"].eq(1).sum()
    ),
    "complete_case_likely_consecutive_quarter_percentage": (
        complete_case["likely_consecutive_quarter"].eq(1).mean() * 100
    )
}])

summary.to_csv(GAP_SUMMARY_FILE, index=False)


# --------------------------------------------------
# Calculate quarter transition distribution
# --------------------------------------------------

print("\nCalculating quarter transition distribution...")

quarter_transitions = (
    df.groupby(
        ["previous_qtr", "qtr"],
        dropna=False
    )
    .size()
    .reset_index(name="event_count")
    .sort_values("event_count", ascending=False)
)

quarter_transitions.to_csv(
    QTR_TRANSITION_FILE,
    index=False
)


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== EARNINGS EVENT GAP ANALYSIS ==========")

print(f"Total events: {len(df):,}")
print(f"Companies: {df['symbol'].nunique():,}")

print("\nAnnouncement gap statistics:")

print(f"Events with previous event: {len(valid_gaps):,}")
print(f"Mean gap: {valid_gaps.mean():.2f} days")
print(f"Median gap: {valid_gaps.median():.2f} days")
print(f"25th percentile: {valid_gaps.quantile(0.25):.2f} days")
print(f"75th percentile: {valid_gaps.quantile(0.75):.2f} days")

print("\nComplete-case sample:")

print(f"Complete-case events: {len(complete_case):,}")

print(
    "Likely quarterly gaps (60-120 days): "
    f"{complete_case['likely_quarterly_gap'].eq(1).sum():,}"
)

print(
    "Consecutive quarter labels: "
    f"{complete_case['consecutive_qtr_label'].eq(1).sum():,}"
)

print(
    "Likely consecutive quarters (both checks): "
    f"{complete_case['likely_consecutive_quarter'].eq(1).sum():,}"
)

print("\nGap distribution:")

print(gap_distribution.to_string(index=False))

print("\nResults saved:")

print(GAP_RESULTS_FILE.resolve())
print(GAP_SUMMARY_FILE.resolve())
print(GAP_DISTRIBUTION_FILE.resolve())
print(QTR_TRANSITION_FILE.resolve())

print("\nAnalysis complete.")
