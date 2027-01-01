from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://app.americansocceranalysis.com/api/v1"

session = requests.Session()


def fetch(endpoint, params):
    response = session.get(
        f"{BASE_URL}/{endpoint}",
        params=params,
        timeout=60
    )

    response.raise_for_status()

    time.sleep(0.5)

    return pd.DataFrame(response.json())


coverage = []
all_games = []

for year in range(2013, 2026):

    games = fetch(
        "mls/games",
        {
            "season_name": str(year),
            "status": "FullTime",
            "stage_name": "Regular Season"
        }
    )

    if games.empty:
        print(f"{year}: no matches")
        continue

    games["date_time_utc"] = pd.to_datetime(
        games["date_time_utc"],
        utc=True
    )

    games = games.sort_values("date_time_utc")

    all_games.append(games)

    # Sample the first and last match of each season.
    sample_ids = (
        games.iloc[[0, -1]]["game_id"]
        .astype(str)
        .tolist()
    )

    shots = fetch(
        "mls/games/shots",
        {"game_id": ",".join(sample_ids)}
    )

    coverage.append({
        "season": year,
        "matches": games["game_id"].nunique(),
        "teams": pd.unique(
            games[["home_team_id", "away_team_id"]]
            .to_numpy()
            .ravel()
        ).size,
        "sample_matches_requested": len(sample_ids),
        "sample_matches_returned": shots["game_id"].nunique(),
        "sample_shots": len(shots),
        "missing_xg": shots["shot_xg"].isna().sum(),
        "missing_player_id": (
            shots["shooter_player_id"].isna().sum()
        ),
        "missing_psxg": shots["shot_psxg"].isna().sum(),
        "first_match": games["date_time_utc"].min(),
        "last_match": games["date_time_utc"].max()
    })

    print(
        f"{year}: {len(games)} matches, "
        f"{len(shots)} sample shots"
    )


coverage = pd.DataFrame(coverage)
games = pd.concat(all_games, ignore_index=True)

print("\n--- COVERAGE AUDIT ---")
print(coverage.to_string(index=False))

print("\nTotal unique matches:", games["game_id"].nunique())

coverage.to_csv(
    ROOT / "results" / "asa_coverage.csv",
    index=False
)

games.to_parquet(
    ROOT / "data" / "asa_games.parquet",
    index=False
)