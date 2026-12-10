
"""
Analyze within-company and between-company effects using only
likely consecutive quarterly earnings events.

This is a restricted-sample robustness check of
analyze_within_between_model_v2.py.

The model:
1. Separates previous earnings performance into within-company
   and between-company components.
2. Separates momentum into within-company and between-company
   components.
3. Includes all four interaction terms.
4. Uses company-clustered robust standard errors.

Outcome:
    eps_beat = 1 if actual EPS exceeded estimated EPS, otherwise 0.

Input files:
    data/processed/final_earnings_event_dataset.csv
    data/processed/checkpoint2_results/earnings_event_gap_results_v2.csv

Output files:
    data/processed/checkpoint2_results/
        consecutive_quarter_model_results.csv
        consecutive_quarter_model_summary.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------
# File paths and settings
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "final_earnings_event_dataset.csv"
)

GAP_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "checkpoint2_results"
    / "earnings_event_gap_results_v2.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "checkpoint2_results"
)

RESULTS_FILE = OUTPUT_DIR / "consecutive_quarter_model_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "consecutive_quarter_model_summary.csv"


# ---------------------------------------------------------
# Load and prepare data
# ---------------------------------------------------------

print("Loading earnings event dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

print(f"Total earnings events: {len(df):,}")

print("\nLoading consecutive-quarter validation results...")

gap_df = pd.read_csv(GAP_FILE, low_memory=False)

# Convert the consecutive-quarter flag to a consistent
# Boolean representation.
gap_df["likely_consecutive_quarter"] = (
    gap_df["likely_consecutive_quarter"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

# Retain only the event identifiers and validation flag.
gap_df = gap_df[
    ["symbol", "earnings_date", "likely_consecutive_quarter"]
].drop_duplicates(
    subset=["symbol", "earnings_date"]
)

# Match the validation flag to the original event dataset.
df = df.merge(
    gap_df,
    on=["symbol", "earnings_date"],
    how="inner"
)

# Restrict to events classified as likely consecutive quarters.
df = df[df["likely_consecutive_quarter"]].copy()

print(
    "Likely consecutive-quarter events: "
    f"{len(df):,}"
)


# ---------------------------------------------------------
# Create analysis variables
# ---------------------------------------------------------

print("\nPreparing analysis variables...")

df["eps_beat"] = pd.to_numeric(
    df["eps_beat"],
    errors="coerce"
)

df["previous_quarter_beat"] = pd.to_numeric(
    df["previous_quarter_beat"],
    errors="coerce"
)

df["momentum_10_trading_days"] = pd.to_numeric(
    df["momentum_10_trading_days"],
    errors="coerce"
)

# Positive momentum indicator.
df["positive_momentum"] = (
    df["momentum_10_trading_days"] > 0
).astype(float)

# Keep observations with all required variables.
df = df.dropna(
    subset=[
        "symbol",
        "eps_beat",
        "previous_quarter_beat",
        "momentum_10_trading_days"
    ]
).copy()

# Ensure binary variables are numeric.
df["eps_beat"] = df["eps_beat"].astype(float)
df["previous_quarter_beat"] = (
    df["previous_quarter_beat"].astype(float)
)

print(f"Complete-case observations: {len(df):,}")
print(f"Companies represented: {df['symbol'].nunique():,}")


# ---------------------------------------------------------
# Within-company and between-company decomposition
# ---------------------------------------------------------

print("\nCalculating within-company and between-company variables...")

# Calculate each company's average previous earnings result
# and average positive momentum indicator.
company_means = (
    df.groupby("symbol")[
        ["previous_quarter_beat", "positive_momentum"]
    ]
    .mean()
    .rename(
        columns={
            "previous_quarter_beat": "previous_beat_company_mean",
            "positive_momentum": "momentum_company_mean"
        }
    )
)

# Attach company averages to each event.
df = df.join(company_means, on="symbol")

# Within-company components:
# How much an individual event differs from its company's average.
df["previous_beat_within"] = (
    df["previous_quarter_beat"]
    - df["previous_beat_company_mean"]
)

df["momentum_within"] = (
    df["positive_momentum"]
    - df["momentum_company_mean"]
)

# Between-company components:
# How much each company's average differs from the overall
# average of company-level means.
grand_previous_mean = company_means[
    "previous_beat_company_mean"
].mean()

grand_momentum_mean = company_means[
    "momentum_company_mean"
].mean()

df["previous_beat_between"] = (
    df["previous_beat_company_mean"]
    - grand_previous_mean
)

df["momentum_between"] = (
    df["momentum_company_mean"]
    - grand_momentum_mean
)


# ---------------------------------------------------------
# Create interaction terms
# ---------------------------------------------------------

print("Creating interaction terms...")

df["interaction_within_within"] = (
    df["previous_beat_within"]
    * df["momentum_within"]
)

df["interaction_within_between"] = (
    df["previous_beat_within"]
    * df["momentum_between"]
)

df["interaction_between_within"] = (
    df["previous_beat_between"]
    * df["momentum_within"]
)

df["interaction_between_between"] = (
    df["previous_beat_between"]
    * df["momentum_between"]
)


# ---------------------------------------------------------
# Fit logistic regression model
# ---------------------------------------------------------

print("\nFitting logistic regression model...")

predictors = [
    "previous_beat_within",
    "previous_beat_between",
    "momentum_within",
    "momentum_between",
    "interaction_within_within",
    "interaction_within_between",
    "interaction_between_within",
    "interaction_between_between"
]

X = df[predictors]
X = sm.add_constant(X)

y = df["eps_beat"]

model = sm.GLM(
    y,
    X,
    family=sm.families.Binomial()
)

# Cluster-robust standard errors account for repeated
# earnings events from the same company.
results = model.fit(
    cov_type="cluster",
    cov_kwds={"groups": df["symbol"]}
)


# ---------------------------------------------------------
# Calculate odds ratios and confidence intervals
# ---------------------------------------------------------

print("\nCalculating odds ratios and confidence intervals...")

confidence_intervals = results.conf_int()

model_results = pd.DataFrame({
    "variable": results.params.index,
    "coefficient": results.params.values,
    "odds_ratio": np.exp(results.params.values),
    "ci_lower_coefficient": confidence_intervals[0].values,
    "ci_upper_coefficient": confidence_intervals[1].values,
    "p_value": results.pvalues.values
})

model_results["odds_ratio_ci_lower"] = np.exp(
    model_results["ci_lower_coefficient"]
)

model_results["odds_ratio_ci_upper"] = np.exp(
    model_results["ci_upper_coefficient"]
)

# Remove the coefficient-scale confidence interval columns
# from the final presentation.
model_results = model_results.drop(
    columns=[
        "ci_lower_coefficient",
        "ci_upper_coefficient"
    ]
)


# ---------------------------------------------------------
# Save results
# ---------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model_results.to_csv(
    RESULTS_FILE,
    index=False
)

summary_data = pd.DataFrame([{
    "observations": len(df),
    "companies": df["symbol"].nunique(),
    "company_grand_mean_previous_beat": grand_previous_mean,
    "company_grand_mean_positive_momentum": grand_momentum_mean,
    "overall_earnings_beat_rate": df["eps_beat"].mean(),
    "log_likelihood": results.llf,
    "deviance": results.deviance,
    "aic": results.aic
}])

summary_data.to_csv(
    SUMMARY_FILE,
    index=False
)


# ---------------------------------------------------------
# Display results
# ---------------------------------------------------------

print("\n========== CONSECUTIVE-QUARTER MODEL RESULTS ==========")

print(
    model_results.to_string(
        index=False,
        formatters={
            "coefficient": "{:.6f}".format,
            "odds_ratio": "{:.6f}".format,
            "odds_ratio_ci_lower": "{:.6f}".format,
            "odds_ratio_ci_upper": "{:.6f}".format,
            "p_value": "{:.6g}".format
        }
    )
)

print("\n========== MODEL SUMMARY ==========")

print(summary_data.to_string(index=False))

print("\nResults saved:")
print(RESULTS_FILE)
print(SUMMARY_FILE)

print("\nAnalysis complete.")
