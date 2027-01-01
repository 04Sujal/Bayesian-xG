from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

N_BOOTSTRAPS = 5000
SEED = 42

# --------------------------------------------------
# 1. Load state-space predictions
# --------------------------------------------------

df = pd.read_parquet(
    ROOT / "results" / "pilot_state_space_predictions.parquet"
)

df["month"] = pd.to_datetime(
    df["day"],
    utc=True
).dt.strftime("%Y-%m")

y = df["goal"].to_numpy()

print("\n--- EVALUATION SAMPLE ---")
print("Shots:", len(df))
print("Goals:", y.sum())
print("Matches:", df["game_id"].nunique())
print("Players:", df["shooter_player_id"].nunique())
print("Calendar months:", df["month"].nunique())

print("\nShots per season:")
print(df.groupby("season").size())

# --------------------------------------------------
# 2. Individual shot log losses
# --------------------------------------------------

def individual_log_loss(y, p):

    p = np.clip(p, 1e-8, 1 - 1e-8)

    return -(
        y * np.log(p)
        + (1 - y) * np.log1p(-p)
    )


comparisons = []

for col in df.columns:

    if col.startswith("asa_"):

        comparisons.append(
            (col, "p_calibrated")
        )

    elif col.startswith("own_"):

        comparisons.append(
            (col, "p_own_boosted")
        )

# Additional benchmark comparisons.

comparisons.extend([
    ("p_calibrated", "p_raw"),
    ("asa_mixed_0.10", "asa_static_0.10"),
    ("own_mixed_0.10", "own_static_0.10")
])

differences = pd.DataFrame()

differences["season"] = df["season"].to_numpy()
differences["month"] = df["month"].to_numpy()

differences["player"] = (
    df["shooter_player_id"].to_numpy()
)

differences["n"] = 1

comparison_names = []

for model, baseline in comparisons:

    name = f"{model} vs {baseline}"

    comparison_names.append(name)

    model_loss = individual_log_loss(
        y,
        df[model].to_numpy()
    )

    baseline_loss = individual_log_loss(
        y,
        df[baseline].to_numpy()
    )

    # Positive difference means improvement.

    differences[name] = (
        baseline_loss - model_loss
    )

# --------------------------------------------------
# 3. Cluster bootstrap
# --------------------------------------------------

def cluster_bootstrap(
    cluster_columns,
    stratify_column=None
):

    rng = np.random.default_rng(SEED)

    grouped = differences.groupby(
        cluster_columns,
        sort=False
    )[["n"] + comparison_names].sum()

    grouped = grouped.reset_index()

    if stratify_column is None:

        strata = [grouped]

    else:

        strata = [
            g for _, g in grouped.groupby(
                stratify_column
            )
        ]

    samples = np.empty((
        N_BOOTSTRAPS,
        len(comparison_names)
    ))

    batch_size = 250

    for start in range(
        0,
        N_BOOTSTRAPS,
        batch_size
    ):

        size = min(
            batch_size,
            N_BOOTSTRAPS - start
        )

        total_difference = np.zeros((
            size,
            len(comparison_names)
        ))

        total_shots = np.zeros(size)

        for stratum in strata:

            n_clusters = len(stratum)

            losses = stratum[
                comparison_names
            ].to_numpy()

            counts = stratum["n"].to_numpy()

            # Sample clusters with replacement.

            weights = rng.multinomial(
                n_clusters,
                np.full(
                    n_clusters,
                    1 / n_clusters
                ),
                size=size
            )

            total_difference += weights @ losses

            total_shots += weights @ counts

        samples[start:start + size] = (
            total_difference
            / total_shots[:, None]
        )

    return samples


# --------------------------------------------------
# 4. Run bootstrap experiments
# --------------------------------------------------

print("\nRunning calendar-month bootstrap...")

month_samples = cluster_bootstrap(
    ["season", "month"],
    stratify_column="season"
)

print("\nRunning player-cluster bootstrap...")

player_samples = cluster_bootstrap(
    ["player"]
)

# --------------------------------------------------
# 5. Confidence intervals
# --------------------------------------------------

results = []

for k, name in enumerate(comparison_names):

    point = differences[name].mean()

    month_lower, month_upper = np.quantile(
        month_samples[:, k],
        [0.025, 0.975]
    )

    player_lower, player_upper = np.quantile(
        player_samples[:, k],
        [0.025, 0.975]
    )

    results.append({
        "comparison": name,

        "improvement": point,

        "month_ci_lower": month_lower,
        "month_ci_upper": month_upper,

        "player_ci_lower": player_lower,
        "player_ci_upper": player_upper,

        "positive_both_intervals": (
            month_lower > 0
            and player_lower > 0
        )
    })

results = pd.DataFrame(results)

results = results.sort_values(
    "improvement",
    ascending=False
)

# --------------------------------------------------
# 6. Print results
# --------------------------------------------------

print("\n--- BOOTSTRAP RESULTS ---")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    )
)

print(
    "\nComparisons with both confidence "
    "intervals above zero:"
)

print(
    results.loc[
        results["positive_both_intervals"],
        "comparison"
    ].to_string(index=False)
)

# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

results.to_csv(
    ROOT / "results" / "state_space_uncertainty.csv",
    index=False
)

np.savez_compressed(
    ROOT / "results" / "bootstrap_distributions.npz",
    month_samples=month_samples,
    player_samples=player_samples,
    comparison_names=np.array(comparison_names)
)

print("\nUncertainty analysis complete.")