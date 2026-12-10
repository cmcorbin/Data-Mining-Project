
"""
CS 5593 Data Mining Group Project

Within-Company Earnings Persistence Analysis

Purpose:
    Determine whether companies have a higher current earnings beat
    rate following their own previous earnings beat compared with
    following their own previous earnings non-beat.

Input:
    data/processed/final_earnings_event_dataset.csv

Outputs:
    data/processed/checkpoint2_results/within_company_results.csv
    data/processed/checkpoint2_results/within_company_summary.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np


# --------------------------------------------------
# File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = PROCESSED_DIR / "checkpoint2_results"

INPUT_FILE = PROCESSED_DIR / "final_earnings_event_dataset.csv"

COMPANY_RESULTS_FILE = RESULTS_DIR / "within_company_results.csv"
SUMMARY_FILE = RESULTS_DIR / "within_company_summary.csv"


# --------------------------------------------------
# Load and prepare data
# --------------------------------------------------

def load_data():

    print("Loading earnings event dataset...")

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    df["earnings_date"] = pd.to_datetime(
        df["earnings_date"],
        errors="coerce"
    )

    df = df.sort_values(
        ["symbol", "earnings_date"]
    ).copy()

    # Reconstruct the previous earnings date.
    df["previous_earnings_date"] = (
        df.groupby("symbol")["earnings_date"].shift(1)
    )

    # Keep observations with all required analysis variables.
    complete = df.dropna(
        subset=[
            "symbol",
            "eps_beat",
            "previous_quarter_beat",
            "momentum_10_trading_days"
        ]
    ).copy()

    print(f"Complete observations: {len(complete):,}")
    print(f"Companies represented: {complete['symbol'].nunique():,}")

    return complete


# --------------------------------------------------
# Calculate within-company beat rates
# --------------------------------------------------

def calculate_company_results(complete):

    print("\nCalculating within-company beat rates...")

    results = []

    for symbol, group in complete.groupby("symbol"):

        # Current outcomes following a previous beat.
        previous_beat = group[
            group["previous_quarter_beat"] == 1
        ]

        # Current outcomes following a previous non-beat.
        previous_nonbeat = group[
            group["previous_quarter_beat"] == 0
        ]

        # Both categories are required for comparison.
        if len(previous_beat) == 0 or len(previous_nonbeat) == 0:
            continue

        beat_rate_after_beat = previous_beat["eps_beat"].mean()

        beat_rate_after_nonbeat = previous_nonbeat["eps_beat"].mean()

        difference = (
            beat_rate_after_beat - beat_rate_after_nonbeat
        )

        results.append({
            "symbol": symbol,

            "events_after_previous_beat": len(previous_beat),
            "beats_after_previous_beat": previous_beat["eps_beat"].sum(),
            "beat_rate_after_previous_beat": beat_rate_after_beat,

            "events_after_previous_nonbeat": len(previous_nonbeat),
            "beats_after_previous_nonbeat": previous_nonbeat["eps_beat"].sum(),
            "beat_rate_after_previous_nonbeat": beat_rate_after_nonbeat,

            "within_company_difference": difference
        })

    company_results = pd.DataFrame(results)

    print(f"Companies included: {len(company_results):,}")

    return company_results


# --------------------------------------------------
# Summarize within-company differences
# --------------------------------------------------

def calculate_summary(company_results):

    print("\nSummarizing within-company differences...")

    differences = company_results["within_company_difference"]

    summary = pd.DataFrame([{
        "companies_analyzed": len(company_results),

        "mean_difference": differences.mean(),

        "median_difference": differences.median(),

        "positive_difference_count": (differences > 0).sum(),

        "negative_difference_count": (differences < 0).sum(),

        "zero_difference_count": (differences == 0).sum(),

        "percentage_positive": (differences > 0).mean() * 100,

        "average_beat_rate_after_previous_beat":
            company_results["beat_rate_after_previous_beat"].mean(),

        "average_beat_rate_after_previous_nonbeat":
            company_results["beat_rate_after_previous_nonbeat"].mean()
    }])

    return summary


# --------------------------------------------------
# Save results
# --------------------------------------------------

def save_results(company_results, summary):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    company_results.to_csv(
        COMPANY_RESULTS_FILE,
        index=False
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nResults saved:")
    print(COMPANY_RESULTS_FILE)
    print(SUMMARY_FILE)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    complete = load_data()

    company_results = calculate_company_results(complete)

    summary = calculate_summary(company_results)

    save_results(company_results, summary)

    print("\n========== WITHIN-COMPANY RESULTS ==========")

    print(summary.to_string(index=False))

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
