from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

shots = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet"
)

games = pd.read_parquet(
    ROOT / "data" / "asa_games.parquet"
)

shots["season_name"] = shots["season_name"].astype(int)

# Structural checks across the entire dataset.

print("\n--- STRUCTURAL VALIDATION ---")

print("Total shots:", len(shots))
print("Unique matches:", shots["game_id"].nunique())
print("Unique shooters:", shots["shooter_player_id"].nunique())

print(
    "Missing matches:",
    len(set(games["game_id"]) - set(shots["game_id"]))
)

print(
    "Unexpected matches:",
    len(set(shots["game_id"]) - set(games["game_id"]))
)

print(
    "Duplicate shot keys:",
    shots.duplicated(["game_id", "shot_order"]).sum()
)

print(
    "Invalid shooting teams:",
    (
        (shots["team_id"] != shots["home_team_id"]) &
        (shots["team_id"] != shots["away_team_id"])
    ).sum()
)

print(
    "Invalid xG values:",
    (~shots["shot_xg"].between(0, 1)).sum()
)

print(
    "Invalid PSxG values:",
    (~shots["shot_psxg"].between(0, 1)).sum()
)

print(
    "Invalid goal indicators:",
    (~shots["goal"].isin([0, 1])).sum()
)

print(
    "Invalid own goal indicators:",
    (~shots["own_goal"].isin([0, 1])).sum()
)

print(
    "Blank shooter IDs:",
    shots["shooter_player_id"]
    .astype(str)
    .str.strip()
    .eq("")
    .sum()
)

# Restrict exploratory outcome analysis to training data.

train = shots[shots["season_name"] <= 2020].copy()

print("\n--- TRAINING DATA SUMMARY ---")

print("Shots:", len(train))
print("Goals:", train["goal"].sum())
print("Own goals:", train["own_goal"].sum())
print("Total xG:", train["shot_xg"].sum())
print("Conversion rate:", train["goal"].mean())

print("\nShot patterns:")
print(train["pattern_of_play"].value_counts())

print("\nPeriods:")
print(train["period_id"].value_counts())

print("\nGoal versus own goal:")
print(pd.crosstab(train["goal"], train["own_goal"]))

print("\nxG distribution:")
print(train["shot_xg"].describe())

print("\nPSxG distribution:")
print(train["shot_psxg"].describe())

print("Zero xG shots:", train["shot_xg"].eq(0).sum())
print("Zero PSxG shots:", train["shot_psxg"].eq(0).sum())

# Non-own-goal shot statistics by situation.

ordinary = train[train["own_goal"] == 0]

pattern_summary = ordinary.groupby("pattern_of_play").agg(
    shots=("goal", "size"),
    goals=("goal", "sum"),
    xg=("shot_xg", "sum"),
    psxg=("shot_psxg", "sum")
)

pattern_summary["conversion_rate"] = (
    pattern_summary["goals"] / pattern_summary["shots"]
)

pattern_summary["goals_minus_xg"] = (
    pattern_summary["goals"] - pattern_summary["xg"]
)

print("\n--- SHOT PATTERN AUDIT ---")
print(pattern_summary.to_string())

# Reconcile shot goals with official match scores.
# Initially exclude matches containing own goals.

own_goal_games = train.loc[
    train["own_goal"] == 1, "game_id"
].unique()

reconciliation = train[
    ~train["game_id"].isin(own_goal_games)
].copy()

reconciliation["home_shot_goals"] = np.where(
    reconciliation["team_id"] ==
    reconciliation["home_team_id"],
    reconciliation["goal"],
    0
)

reconciliation["away_shot_goals"] = np.where(
    reconciliation["team_id"] ==
    reconciliation["away_team_id"],
    reconciliation["goal"],
    0
)

match_totals = reconciliation.groupby("game_id").agg(
    home_shot_goals=("home_shot_goals", "sum"),
    away_shot_goals=("away_shot_goals", "sum")
).reset_index()

match_totals = match_totals.merge(
    games[["game_id", "home_score", "away_score"]],
    on="game_id",
    validate="one_to_one"
)

mismatches = match_totals[
    (match_totals["home_shot_goals"] !=
     match_totals["home_score"]) |
    (match_totals["away_shot_goals"] !=
     match_totals["away_score"])
]

print("\n--- SCORE RECONCILIATION ---")

print("Matches tested:", len(match_totals))
print("Score mismatches:", len(mismatches))

print(mismatches.head(10).to_string(index=False))

pattern_summary.to_csv(
    ROOT / "results" / "asa_training_pattern_audit.csv"
)

mismatches.to_csv(
    ROOT / "results" / "asa_score_mismatches.csv",
    index=False
)