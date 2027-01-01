from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "results" / "asa_score_mismatches.csv")

df["home_gap"] = df["home_score"] - df["home_shot_goals"]
df["away_gap"] = df["away_score"] - df["away_shot_goals"]
df["total_gap"] = df["home_gap"] + df["away_gap"]

print("\n--- SCORE GAP DISTRIBUTION ---")

print(
    df.groupby(["home_gap", "away_gap"])
    .size()
    .rename("matches")
    .to_string()
)

print("\n--- MISMATCH SUMMARY ---")

print("Mismatched matches:", len(df))

print(
    "Matches with shot goals exceeding official score:",
    ((df["home_gap"] < 0) | (df["away_gap"] < 0)).sum()
)

print("Total unaccounted home goals:", df["home_gap"].sum())
print("Total unaccounted away goals:", df["away_gap"].sum())
print("Total unaccounted goals:", df["total_gap"].sum())

print("\n--- SAMPLE GAME-LEVEL API DATA ---")

game_ids = df["game_id"].head(5).tolist()

response = requests.get(
    "https://app.americansocceranalysis.com/api/v1/mls/games/xgoals",
    params={"game_id": ",".join(game_ids)},
    timeout=60
)

print("HTTP status:", response.status_code)
response.raise_for_status()

game_xg = pd.DataFrame(response.json())

print("\nColumns:")
print(game_xg.columns.tolist())

print("\nSample data:")
print(game_xg.to_string(index=False))