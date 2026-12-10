
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


# --------------------------------------------------
# File paths and settings
# --------------------------------------------------

DATA_FILE = Path("data/processed/final_earnings_event_dataset.csv")

RESULTS_DIR = Path("data/processed/checkpoint2_results")

COEFFICIENTS_FILE = RESULTS_DIR / "within_between_model_coefficients.csv"

SUMMARY_FILE = RESULTS_DIR / "within_between_model_summary.txt"


# --------------------------------------------------
# Load earnings event dataset
# --------------------------------------------------

print("Loading earnings event dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

df["earnings_date"] = pd.to_datetime(df["earnings_date"])

df = df.sort_values(["symbol", "earnings_date"]).copy()

print(f"Total observations: {len(df):,}")


# --------------------------------------------------
# Prepare analysis variables
# --------------------------------------------------

print("\nPreparing analysis variables...")

analysis_columns = [
    "symbol",
    "eps_beat",
    "previous_quarter_beat",
    "momentum_10_trading_days"
]

df = df.dropna(subset=analysis_columns).copy()

df["eps_beat"] = pd.to_numeric(df["eps_beat"])

df["previous_quarter_beat"] = pd.to_numeric(
    df["previous_quarter_beat"]
)

df["momentum_10_trading_days"] = pd.to_numeric(
    df["momentum_10_trading_days"]
)

# Positive momentum = 1
# Non-positive momentum = 0

df["momentum_positive"] = (
    df["momentum_10_trading_days"] > 0
).astype(int)

# Verify the analysis variables are binary where expected.

if not df["eps_beat"].isin([0, 1]).all():
    raise ValueError("eps_beat contains values other than 0 and 1.")

if not df["previous_quarter_beat"].isin([0, 1]).all():
    raise ValueError(
        "previous_quarter_beat contains values other than 0 and 1."
    )

print(f"Complete-case observations: {len(df):,}")
print(f"Companies represented: {df['symbol'].nunique():,}")


# --------------------------------------------------
# Calculate company-level averages
# --------------------------------------------------

print("\nCalculating company-level averages...")

company_means = df.groupby("symbol").agg(
    previous_beat_company_mean=(
        "previous_quarter_beat",
        "mean"
    ),
    momentum_company_mean=(
        "momentum_positive",
        "mean"
    )
)

df = df.join(company_means, on="symbol")


# --------------------------------------------------
# Separate within-company and between-company effects
# --------------------------------------------------

print("\nCreating within-company variables...")

# Within-company previous earnings performance:
# Difference between the previous event's result and
# the company's average previous earnings performance.

df["previous_beat_within"] = (
    df["previous_quarter_beat"]
    - df["previous_beat_company_mean"]
)

# Within-company momentum:
# Difference between the current event's momentum category
# and the company's average momentum category.

df["momentum_within"] = (
    df["momentum_positive"]
    - df["momentum_company_mean"]
)

# The interaction tests whether the within-company
# previous earnings relationship changes with momentum.

df["within_interaction"] = (
    df["previous_beat_within"]
    * df["momentum_within"]
)


# --------------------------------------------------
# Fit within-between logistic regression
# --------------------------------------------------

print("\nFitting within-between logistic regression...")

formula = (
    "eps_beat ~ "
    "previous_beat_within + "
    "previous_beat_company_mean + "
    "momentum_within + "
    "momentum_company_mean + "
    "within_interaction"
)

model = smf.glm(
    formula=formula,
    data=df,
    family=sm.families.Binomial()
)

# Cluster standard errors by company because each company
# can contribute multiple earnings observations.

results = model.fit(
    cov_type="cluster",
    cov_kwds={"groups": df["symbol"]}
)


# --------------------------------------------------
# Prepare coefficient results
# --------------------------------------------------

print("\nPreparing model results...")

confidence_intervals = results.conf_int()

coefficients = pd.DataFrame({
    "variable": results.params.index,
    "coefficient": results.params.values,
    "standard_error": results.bse.values,
    "p_value": results.pvalues.values,
    "confidence_interval_lower": confidence_intervals[0].values,
    "confidence_interval_upper": confidence_intervals[1].values
})

# Convert logistic regression coefficients into odds ratios.

coefficients["odds_ratio"] = np.exp(
    coefficients["coefficient"]
)

coefficients["odds_ratio_ci_lower"] = np.exp(
    coefficients["confidence_interval_lower"]
)

coefficients["odds_ratio_ci_upper"] = np.exp(
    coefficients["confidence_interval_upper"]
)

coefficients.to_csv(COEFFICIENTS_FILE, index=False)


# --------------------------------------------------
# Save model summary
# --------------------------------------------------

with open(SUMMARY_FILE, "w") as file:

    file.write("WITHIN-BETWEEN COMPANY LOGISTIC REGRESSION\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Observations: {int(results.nobs):,}\n")
    file.write(f"Companies: {df['symbol'].nunique():,}\n\n")

    file.write("Model formula:\n")
    file.write(formula + "\n\n")

    file.write(
        "Standard errors are clustered by company.\n\n"
    )

    file.write(str(results.summary()))

    file.write("\n\nODDS RATIOS AND 95% CONFIDENCE INTERVALS\n")
    file.write("=" * 55 + "\n\n")

    file.write(
        coefficients[
            [
                "variable",
                "odds_ratio",
                "odds_ratio_ci_lower",
                "odds_ratio_ci_upper",
                "p_value"
            ]
        ].to_string(index=False)
    )


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== WITHIN-BETWEEN MODEL RESULTS ==========")

print(f"Observations: {int(results.nobs):,}")
print(f"Companies: {df['symbol'].nunique():,}")

print("\nRegression coefficients:")

print(
    coefficients[
        [
            "variable",
            "coefficient",
            "odds_ratio",
            "p_value"
        ]
    ].to_string(index=False)
)

print("\n95% Odds Ratio Confidence Intervals:")

print(
    coefficients[
        [
            "variable",
            "odds_ratio_ci_lower",
            "odds_ratio_ci_upper"
        ]
    ].to_string(index=False)
)

print("\nResults saved:")
print(COEFFICIENTS_FILE.resolve())
print(SUMMARY_FILE.resolve())

print("\nAnalysis complete.")
