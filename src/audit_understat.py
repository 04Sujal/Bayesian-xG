from pathlib import Path
from importlib.metadata import version

import soccerdata as sd

ROOT = Path(__file__).resolve().parents[1]

print("soccerdata version:", version("soccerdata"))

understat = sd.Understat(
    leagues="ENG-Premier League",
    seasons="2015/2016",
    data_dir=ROOT / "data" / "understat"
)

schedule = understat.read_schedule(
    include_matches_without_data=False
)

print("\n--- SCHEDULE ---")
print(schedule.head())
print("Available matches:", len(schedule))

# Retrieve one match to inspect the shot schema.
match_id = int(schedule["game_id"].iloc[0])

shots = understat.read_shot_events(
    match_id=match_id
).reset_index()

print("\n--- SAMPLE SHOTS ---")
print(shots.to_string(index=False))

print("\n--- COLUMNS ---")
print(shots.columns.tolist())

print("\n--- MISSING VALUES ---")
print(shots.isna().sum())

print("\n--- SHOT OUTCOMES ---")
print(shots["result"].value_counts())