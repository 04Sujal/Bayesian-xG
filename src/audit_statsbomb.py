from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

REPO = "statsbomb/open-data"

session = requests.Session()

# Identify the exact dataset version for reproducibility.
response = session.get(
    f"https://api.github.com/repos/{REPO}/commits/master",
    timeout=30
)
response.raise_for_status()

commit_sha = response.json()["sha"]

BASE_URL = (
    f"https://raw.githubusercontent.com/"
    f"{REPO}/{commit_sha}/data"
)


def fetch_json(path):
    response = session.get(
        f"{BASE_URL}/{path}",
        timeout=30
    )
    response.raise_for_status()
    return response.json()


# Retrieve available competitions.
competitions = pd.DataFrame(
    fetch_json("competitions.json")
)

coverage = []

for _, row in competitions.iterrows():

    if row["competition_gender"] != "male":
        continue

    competition_id = row["competition_id"]
    season_id = row["season_id"]

    matches = fetch_json(
        f"matches/{competition_id}/{season_id}.json"
    )

    dates = [m["match_date"] for m in matches]

    teams = {
        m[side][f"{side}_id"]
        for m in matches
        for side in ["home_team", "away_team"]
    }

    coverage.append({
        "country": row["country_name"],
        "competition": row["competition_name"],
        "season": row["season_name"],
        "competition_id": competition_id,
        "season_id": season_id,
        "matches": len(matches),
        "teams": len(teams),
        "first_match": min(dates, default=None),
        "last_match": max(dates, default=None),
        "dataset_version": commit_sha
    })

    print(
        f"{row['competition_name']} | "
        f"{row['season_name']} | "
        f"{len(matches)} matches"
    )

coverage = pd.DataFrame(coverage)

coverage = coverage.sort_values(
    ["competition", "season"]
)

RESULTS.mkdir(parents=True, exist_ok=True)

coverage.to_csv(
    RESULTS / "statsbomb_coverage.csv",
    index=False
)

print("\n--- AUDIT SUMMARY ---")

print("Dataset version:", commit_sha)
print("Competition-seasons:", len(coverage))
print("Total matches:", coverage["matches"].sum())

print("\nMatches by competition:")

print(
    coverage.groupby("competition")["matches"]
    .sum()
    .sort_values(ascending=False)
)