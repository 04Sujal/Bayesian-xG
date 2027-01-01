from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet"
)

df["season"] = df["season_name"].astype(int)

# Training data only.
df = df[
    df["season"].between(2013, 2020)
    & (df["pattern_of_play"] != "Penalty")
    & (df["own_goal"] == 0)
    & df["period_id"].isin([1, 2])
].copy()

df["expected_variance"] = (
    df["shot_xg"] * (1 - df["shot_xg"])
)

print("\n--- NON-PENALTY TRAINING DATA ---")
print("Shots:", len(df))
print("Goals:", df["goal"].sum())
print("xG:", df["shot_xg"].sum())
print("Players:", df["shooter_player_id"].nunique())

# Player-season aggregates.
panel = (
    df.groupby(["shooter_player_id", "season"])
    .agg(
        player_name=("shooter_player_name", "last"),
        shots=("goal", "size"),
        goals=("goal", "sum"),
        xg=("shot_xg", "sum"),
        expected_variance=("expected_variance", "sum")
    )
    .reset_index()
)

panel["goals_minus_xg"] = panel["goals"] - panel["xg"]

panel["residual_per_shot"] = (
    panel["goals_minus_xg"] / panel["shots"]
)

panel["conversion_rate"] = (
    panel["goals"] / panel["shots"]
)

panel["expected_conversion_rate"] = (
    panel["xg"] / panel["shots"]
)

panel["standardized_residual"] = (
    panel["goals_minus_xg"]
    / np.sqrt(panel["expected_variance"])
)

print("\n--- PLAYER-SEASON PANEL ---")
print("Player-seasons:", len(panel))
print(panel["shots"].describe())

print("\n--- SAMPLE SIZE COVERAGE ---")

for threshold in [10, 20, 30, 50, 100]:
    eligible = panel[panel["shots"] >= threshold]

    print(
        f"At least {threshold} shots: "
        f"{len(eligible)} player-seasons"
    )

# Match each player-season with the following season.
future = panel.copy()
future["season"] -= 1

pairs = panel.merge(
    future,
    on=["shooter_player_id", "season"],
    suffixes=("_t", "_t1"),
    validate="one_to_one"
)

print("\n--- YEAR-TO-YEAR PERSISTENCE ---")

for threshold in [10, 20, 30, 50, 100]:

    sample = pairs[
        (pairs["shots_t"] >= threshold)
        & (pairs["shots_t1"] >= threshold)
    ]

    print(f"\nMinimum shots in both seasons: {threshold}")
    print("Observations:", len(sample))

    for metric in [
        "goals_minus_xg",
        "residual_per_shot",
        "standardized_residual"
    ]:
        pearson = sample[f"{metric}_t"].corr(
            sample[f"{metric}_t1"]
        )

        spearman = sample[f"{metric}_t"].corr(
            sample[f"{metric}_t1"],
            method="spearman"
        )

        print(
            f"{metric}: "
            f"Pearson={pearson:.4f}, "
            f"Spearman={spearman:.4f}"
        )

# Sort players by historical finishing performance.
# Eligibility is based only on season t shot volume.
eligible = pairs[
    pairs["shots_t"] >= 30
].copy()

eligible["finishing_quintile"] = pd.qcut(
    eligible["residual_per_shot_t"],
    q=5,
    labels=[1, 2, 3, 4, 5]
)

quintiles = eligible.groupby(
    "finishing_quintile",
    observed=True
).agg(
    player_seasons=("shooter_player_id", "size"),
    past_shots=("shots_t", "sum"),
    past_goals=("goals_t", "sum"),
    past_xg=("xg_t", "sum"),
    future_shots=("shots_t1", "sum"),
    future_goals=("goals_t1", "sum"),
    future_xg=("xg_t1", "sum")
)

quintiles["past_residual_per_shot"] = (
    (quintiles["past_goals"] - quintiles["past_xg"])
    / quintiles["past_shots"]
)

quintiles["future_residual_per_shot"] = (
    (quintiles["future_goals"] - quintiles["future_xg"])
    / quintiles["future_shots"]
)

print("\n--- FINISHING QUINTILE PERSISTENCE ---")
print(quintiles.to_string())

# Save research outputs.
panel.to_parquet(
    ROOT / "data" / "asa" / "training_player_seasons.parquet",
    index=False
)

pairs.to_parquet(
    ROOT / "data" / "asa" / "training_player_season_pairs.parquet",
    index=False
)

quintiles.to_csv(
    ROOT / "results" / "finishing_quintile_persistence.csv"
)