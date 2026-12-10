
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# File paths
# --------------------------------------------------

DATA_FILE = Path("data/processed/final_earnings_event_dataset.csv")

GAP_FILE = Path(
    "data/processed/checkpoint2_results/"
    "earnings_event_gap_results_v2.csv"
)

RESULTS_DIR = Path("data/processed/checkpoint2_results")

GROUP_RESULTS_FILE = (
    RESULTS_DIR / "consecutive_quarter_group_comparison.csv"
)

WITHIN_RESULTS_FILE = (
    RESULTS_DIR / "consecutive_quarter_within_company.csv"
)

SUMMARY_FILE = (
    RESULTS_DIR / "consecutive_quarter_sensitivity_summary.csv"
)


# --------------------------------------------------
# Load original complete-case dataset
# --------------------------------------------------

print("Loading original earnings event dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

df["earnings_date"] = pd.to_datetime(
    df["earnings_date"]
)

df = df.dropna(
    subset=[
        "symbol",
        "eps_beat",
        "previous_quarter_beat",
        "momentum_10_trading_days"
    ]
).copy()

df["momentum_positive"] = (
    df["momentum_10_trading_days"] > 0
).astype(int)

df["sample"] = "Original"

print(f"Original complete-case observations: {len(df):,}")


# --------------------------------------------------
# Load consecutive-quarter sample
# --------------------------------------------------

print("\nLoading consecutive-quarter results...")

consecutive = pd.read_csv(
    GAP_FILE,
    low_memory=False
)

consecutive["earnings_date"] = pd.to_datetime(
    consecutive["earnings_date"]
)

# Retain observations that passed both continuity checks.

consecutive = consecutive[
    consecutive["likely_consecutive_quarter"] == True
].copy()

consecutive["momentum_positive"] = (
    consecutive["momentum_10_trading_days"] > 0
).astype(int)

consecutive["sample"] = "Consecutive-quarter"

print(
    "Likely consecutive-quarter observations: "
    f"{len(consecutive):,}"
)


# --------------------------------------------------
# Calculate four-group beat rates
# --------------------------------------------------

print("\nCalculating four-group beat rates...")


def calculate_group_results(data, sample_name):

    results = (
        data.groupby(
            [
                "previous_quarter_beat",
                "momentum_positive"
            ]
        )
        .agg(
            observations=("eps_beat", "size"),
            beats=("eps_beat", "sum"),
            beat_rate=("eps_beat", "mean")
        )
        .reset_index()
    )

    results["sample"] = sample_name

    results["previous_result"] = (
        results["previous_quarter_beat"]
        .map({
            0: "Previous non-beat",
            1: "Previous beat"
        })
    )

    results["momentum_group"] = (
        results["momentum_positive"]
        .map({
            0: "Non-positive momentum",
            1: "Positive momentum"
        })
    )

    results["beat_rate_percentage"] = (
        results["beat_rate"] * 100
    )

    return results


original_groups = calculate_group_results(
    df,
    "Original"
)

consecutive_groups = calculate_group_results(
    consecutive,
    "Consecutive-quarter"
)


# --------------------------------------------------
# Compare original and restricted results
# --------------------------------------------------

print("\nComparing group results...")

comparison = original_groups.merge(
    consecutive_groups,
    on=[
        "previous_quarter_beat",
        "momentum_positive"
    ],
    suffixes=("_original", "_consecutive")
)

comparison["rate_change_percentage_points"] = (
    comparison["beat_rate_percentage_consecutive"]
    - comparison["beat_rate_percentage_original"]
)

group_output_columns = [
    "previous_result_original",
    "momentum_group_original",
    "observations_original",
    "beats_original",
    "beat_rate_percentage_original",
    "observations_consecutive",
    "beats_consecutive",
    "beat_rate_percentage_consecutive",
    "rate_change_percentage_points"
]

comparison = comparison[group_output_columns]

comparison.to_csv(
    GROUP_RESULTS_FILE,
    index=False
)


# --------------------------------------------------
# Calculate within-company comparisons
# --------------------------------------------------

print("\nCalculating within-company comparisons...")


def calculate_within_company(data, sample_name):

    company_results = []

    for symbol, company in data.groupby("symbol"):

        previous_beat = company[
            company["previous_quarter_beat"] == 1
        ]

        previous_nonbeat = company[
            company["previous_quarter_beat"] == 0
        ]

        # Require both previous earnings categories.

        if len(previous_beat) == 0 or len(previous_nonbeat) == 0:
            continue

        beat_rate_after_beat = previous_beat["eps_beat"].mean()

        beat_rate_after_nonbeat = previous_nonbeat["eps_beat"].mean()

        difference = (
            beat_rate_after_beat
            - beat_rate_after_nonbeat
        )

        company_results.append({
            "symbol": symbol,
            "events_after_previous_beat": len(previous_beat),
            "events_after_previous_nonbeat": len(previous_nonbeat),
            "beat_rate_after_previous_beat": beat_rate_after_beat,
            "beat_rate_after_previous_nonbeat": beat_rate_after_nonbeat,
            "within_company_difference": difference,
            "sample": sample_name
        })

    return pd.DataFrame(company_results)


original_within = calculate_within_company(
    df,
    "Original"
)

consecutive_within = calculate_within_company(
    consecutive,
    "Consecutive-quarter"
)


# --------------------------------------------------
# Summarize within-company results
# --------------------------------------------------

def summarize_within_company(data):

    differences = data["within_company_difference"]

    return {
        "companies_analyzed": len(data),
        "mean_difference": differences.mean(),
        "median_difference": differences.median(),
        "positive_difference_count": (differences > 0).sum(),
        "negative_difference_count": (differences < 0).sum(),
        "zero_difference_count": (differences == 0).sum(),
        "percentage_positive": (differences > 0).mean() * 100,
        "average_rate_after_previous_beat": (
            data["beat_rate_after_previous_beat"].mean()
        ),
        "average_rate_after_previous_nonbeat": (
            data["beat_rate_after_previous_nonbeat"].mean()
        )
    }


original_summary = summarize_within_company(
    original_within
)

consecutive_summary = summarize_within_company(
    consecutive_within
)

within_summary = pd.DataFrame([
    {
        "sample": "Original",
        **original_summary
    },
    {
        "sample": "Consecutive-quarter",
        **consecutive_summary
    }
])

within_summary.to_csv(
    WITHIN_RESULTS_FILE,
    index=False
)


# --------------------------------------------------
# Create overall sensitivity summary
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "sample": "Original",
        "observations": len(df),
        "companies": df["symbol"].nunique(),
        "within_company_companies": (
            original_summary["companies_analyzed"]
        ),
        "within_company_mean_difference": (
            original_summary["mean_difference"]
        )
    },
    {
        "sample": "Consecutive-quarter",
        "observations": len(consecutive),
        "companies": consecutive["symbol"].nunique(),
        "within_company_companies": (
            consecutive_summary["companies_analyzed"]
        ),
        "within_company_mean_difference": (
            consecutive_summary["mean_difference"]
        )
    }
])

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== FOUR-GROUP COMPARISON ==========")

print(comparison.to_string(index=False))

print("\n========== WITHIN-COMPANY COMPARISON ==========")

print(within_summary.to_string(index=False))

print("\n========== OVERALL SENSITIVITY SUMMARY ==========")

print(summary.to_string(index=False))

print("\nResults saved:")

print(GROUP_RESULTS_FILE.resolve())
print(WITHIN_RESULTS_FILE.resolve())
print(SUMMARY_FILE.resolve())

print("\nAnalysis complete.")
