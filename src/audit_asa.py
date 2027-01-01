import pandas as pd
import requests

BASE_URL = "https://app.americansocceranalysis.com/api/v1"

# Retrieve MLS fixtures from 2013.
response = requests.get(
    f"{BASE_URL}/mls/games",
    params={
        "season_name": "2013",
        "status": "FullTime"
    },
    timeout=60
)
response.raise_for_status()

games = pd.DataFrame(response.json())

print("\n--- AVAILABLE MATCHES ---")
print(games.head())
print("Total matches:", len(games))
print("Columns:", games.columns.tolist())

# Retrieve shot events from a single match.
game_id = games["game_id"].iloc[0]

response = requests.get(
    f"{BASE_URL}/mls/games/shots",
    params={"game_id": game_id},
    timeout=60
)
response.raise_for_status()

shots = pd.DataFrame(response.json())

print("\n--- SAMPLE SHOTS ---")
print(shots.head().to_string(index=False))

print("\n--- SHOT SCHEMA ---")
print(shots.columns.tolist())

print("\nTotal shots:", len(shots))