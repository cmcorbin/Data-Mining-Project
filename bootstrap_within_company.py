
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# File paths and settings
# --------------------------------------------------

RESULTS_DIR = Path("data/processed/checkpoint2_results")

INPUT_FILE = RESULTS_DIR / "within_company_results.csv"

OUTPUT_FILE = RESULTS_DIR / "within_company_bootstrap.csv"

BOOTSTRAP_ITERATIONS = 5000
RANDOM_SEED = 42


# --------------------------------------------------
# Load within-company results
# --------------------------------------------------

print("Loading within-company results...")

df = pd.read_csv(INPUT_FILE)

differences = df["within_company_difference"].dropna().to_numpy()

print(f"Companies available: {len(differences):,}")


# --------------------------------------------------
# Run company-level bootstrap
# --------------------------------------------------

print("\nRunning company-level bootstrap...")

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_means = []

for _ in range(BOOTSTRAP_ITERATIONS):

    sampled_differences = rng.choice(
        differences,
        size=len(differences),
        replace=True
    )

    bootstrap_means.append(sampled_differences.mean())


bootstrap_means = np.array(bootstrap_means)


# --------------------------------------------------
# Calculate confidence interval
# --------------------------------------------------

observed_mean = differences.mean()

lower_bound = np.percentile(bootstrap_means, 2.5)
upper_bound = np.percentile(bootstrap_means, 97.5)

probability_positive = np.mean(bootstrap_means > 0)


# --------------------------------------------------
# Save results
# --------------------------------------------------

summary = pd.DataFrame([{
    "companies_analyzed": len(differences),
    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
    "observed_mean_difference": observed_mean,
    "confidence_interval_lower": lower_bound,
    "confidence_interval_upper": upper_bound,
    "probability_positive": probability_positive
}])

summary.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n========== WITHIN-COMPANY BOOTSTRAP ==========")

print(f"Observed mean difference: {observed_mean:.4f}")
print(
    f"95% Bootstrap CI: "
    f"[{lower_bound:.4f}, {upper_bound:.4f}]"
)
print(f"Proportion of positive bootstrap means: {probability_positive:.4f}")

print(f"\nResults saved to: {OUTPUT_FILE}")

print("\nAnalysis complete.")
