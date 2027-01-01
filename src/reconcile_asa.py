from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

shots = pd.read_parquet(ROOT / "data" / "asa" / "shots.parquet")

shots = shots[
    shots["season_name"].astype(int).between(2013, 2020)
].copy()

# Aggregate shot-level outcomes.
shots["home_shot_goals"] = (
    shots["goal"] * (shots["team_id"] == shots["home_team_id"])
)

shots["away_shot_goals"] = (
    shots["goal"] * (shots["team_id"] == shots["away_team_id"])
)

shot_totals = shots.groupby("game_id").agg(
    home_shot_goals=("home_shot_goals", "sum"),
    away_shot_goals=("away_shot_goals", "sum"),
    home_team_id=("home_team_id", "first"),
    away_team_id=("away_team_id", "first")
).reset_index()

# Download independent game-level totals.
url = (
    "https://app.americansocceranalysis.com"
    "/api/v1/mls/games/xgoals"
)

game_ids = shot_totals["game_id"].tolist()
batch_size = 100
batches = []

with requests.Session() as session:
    for start in range(0, len(game_ids), batch_size):
        batch = game_ids[start:start + batch_size]

        response = session.get(
            url,
            params={"game_id": ",".join(batch)},
            timeout=60
        )

        response.raise_for_status()

        batches.append(pd.DataFrame(response.json()))

        print(
            f"Requested {min(start + batch_size, len(game_ids))}"
            f"/{len(game_ids)} matches"
        )

        time.sleep(1)

api = pd.concat(batches, ignore_index=True)

assert api["game_id"].is_unique, "Duplicate API matches"

api.to_parquet(
    ROOT / "data" / "asa" / "training_game_xgoals.parquet",
    index=False
)

# Compare the two ASA endpoints.
merged = shot_totals.merge(
    api[
        [
            "game_id",
            "home_team_id",
            "away_team_id",
            "home_goals",
            "away_goals"
        ]
    ],
    on="game_id",
    how="outer",
    indicator=True,
    suffixes=("_shots", "_api"),
    validate="one_to_one"
)

missing = merged["_merge"] != "both"

team_mismatch = (
    (merged["home_team_id_shots"] != merged["home_team_id_api"])
    | (merged["away_team_id_shots"] != merged["away_team_id_api"])
)

goal_mismatch = (
    (merged["home_shot_goals"] != merged["home_goals"])
    | (merged["away_shot_goals"] != merged["away_goals"])
)

print("\n--- FINAL RECONCILIATION ---")

print("Expected matches:", len(shot_totals))
print("API matches:", len(api))
print("Unmatched records:", missing.sum())
print("Team mismatches:", team_mismatch.sum())
print("Goal mismatches:", goal_mismatch.sum())

errors = merged[missing | team_mismatch | goal_mismatch]

errors.to_csv(
    ROOT / "results" / "asa_reconciliation_errors.csv",
    index=False
)

if errors.empty:
    print("\nPASS: Complete reconciliation.")
else:
    print("\nFAIL: Further investigation required.")
    print(errors.head(10).to_string(index=False))