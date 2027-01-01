from pathlib import Path
import hashlib
import json
import time

import pandas as pd
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "asa" / "raw"
RESULTS = ROOT / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://app.americansocceranalysis.com/api/v1"
BATCH_SIZE = 20


games = pd.read_parquet(
    ROOT / "data" / "asa_games.parquet"
)

assert games["game_id"].is_unique

games = games.sort_values(
    ["date_time_utc", "game_id"]
)

session = requests.Session()

retries = Retry(
    total=3,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retries)
)


all_shots = []
manifest = []

for season, season_games in games.groupby("season_name"):

    game_ids = (
        season_games["game_id"]
        .astype(str)
        .tolist()
    )

    season_shots = 0

    for start in range(0, len(game_ids), BATCH_SIZE):

        batch = game_ids[start:start + BATCH_SIZE]
        batch_number = start // BATCH_SIZE

        path = RAW_DIR / (
            f"shots_{season}_{batch_number:03d}.json"
        )

        if path.exists():

            raw_bytes = path.read_bytes()
            payload = json.loads(raw_bytes)

        else:

            response = session.get(
                f"{BASE_URL}/mls/games/shots",
                params={"game_id": ",".join(batch)},
                timeout=120
            )

            response.raise_for_status()

            raw_bytes = response.content
            payload = response.json()

            time.sleep(1)

        shots = pd.DataFrame(payload)

        if shots.empty:
            raise ValueError(f"Empty batch: {path.name}")

        requested = set(batch)
        returned = set(shots["game_id"].astype(str))

        if requested != returned:

            raise ValueError(
                f"Match coverage mismatch: {path.name}\n"
                f"Missing: {requested - returned}\n"
                f"Unexpected: {returned - requested}"
            )

        # Cache only after validation.
        if not path.exists():

            temp_path = path.with_suffix(".tmp")
            temp_path.write_bytes(raw_bytes)
            temp_path.replace(path)

        manifest.append({
            "file": path.name,
            "season": season,
            "matches": len(requested),
            "shots": len(shots),
            "sha256": hashlib.sha256(raw_bytes).hexdigest()
        })

        all_shots.append(shots)
        season_shots += len(shots)

        print(
            f"{season} | "
            f"{start + len(batch)}/{len(game_ids)} matches | "
            f"{season_shots:,} shots"
        )


shots = pd.concat(all_shots, ignore_index=True)

# Attach match-level information.
shots = shots.merge(
    games[
        [
            "game_id",
            "date_time_utc",
            "season_name",
            "home_team_id",
            "away_team_id"
        ]
    ],
    on="game_id",
    how="left",
    validate="many_to_one"
)

shots = shots.sort_values(
    ["date_time_utc", "game_id", "period_id", "shot_order"]
)

shots.to_parquet(
    ROOT / "data" / "asa" / "shots.parquet",
    index=False
)

pd.DataFrame(manifest).to_csv(
    RESULTS / "asa_download_manifest.csv",
    index=False
)


print("\n--- SHOT DATASET SUMMARY ---")

print("Total shots:", len(shots))
print("Unique matches:", shots["game_id"].nunique())
print("Unique players:", shots["shooter_player_id"].nunique())

print("\nMissing values:")
print(shots.isna().sum())

print("\nShots per season:")
print(shots.groupby("season_name").size())

print("\nDuplicate shot keys:")
print(shots.duplicated(["game_id", "shot_order"]).sum())

print("\nDownload complete.")