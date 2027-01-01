from pathlib import Path

import numpy as np
import pandas as pd

from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------
# 1. Load development and validation data
# --------------------------------------------------

df = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet"
)

df["season"] = df["season_name"].astype(int)

# Final holdout explicitly excluded.

df = df[
    df["season"].between(2013, 2023)
    & (df["pattern_of_play"] != "Penalty")
    & (df["own_goal"] == 0)
    & df["period_id"].isin([1, 2])
].copy()

assert df["season"].max() == 2023

df["day"] = pd.to_datetime(
    df["date_time_utc"],
    utc=True
).dt.normalize()

df["is_home"] = (
    df["team_id"] == df["home_team_id"]
).astype(int)

df["logit_xg"] = logit(
    df["shot_xg"].clip(1e-8, 1 - 1e-8)
)

CONTINUOUS = [
    "distance_from_goal_yds",
    "shot_location_x",
    "shot_location_y"
]

BINARY = [
    "head",
    "assist_through_ball",
    "assist_cross",
    "is_home"
]

CATEGORICAL = ["pattern_of_play"]

FEATURES = (
    CONTINUOUS + BINARY + CATEGORICAL
)

KEYS = ["game_id", "shot_order"]

META = KEYS + [
    "season",
    "day",
    "shooter_player_id",
    "goal"
]

assert not df.duplicated(KEYS).any()

assert not df[
    FEATURES + ["goal", "day", "shot_xg"]
].isna().any().any()

assert df["goal"].isin([0, 1]).all()

assert df["shot_xg"].between(0, 1).all()

print("\n--- VALIDATION SAMPLE ---")

print(
    df[df["season"] >= 2021]
    .groupby("season")
    .agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        players=("shooter_player_id", "nunique")
    )
)

# --------------------------------------------------
# 2. ASA calibration model
# --------------------------------------------------

def fit_calibration(train):

    x = train["logit_xg"].to_numpy()
    y = train["goal"].to_numpy()

    def objective(beta):

        eta = beta[0] + beta[1] * x

        return np.sum(
            np.logaddexp(0, eta) - y * eta
        )

    def gradient(beta):

        residual = expit(
            beta[0] + beta[1] * x
        ) - y

        return np.array([
            residual.sum(),
            np.dot(residual, x)
        ])

    result = minimize(
        objective,
        x0=[0.0, 1.0],
        jac=gradient,
        method="BFGS"
    )

    if not result.success:
        print("Calibration warning:", result.message)

    return result.x


# --------------------------------------------------
# 3. Independent boosted xG model
# --------------------------------------------------

def build_boosted():

    preprocess = ColumnTransformer([
        (
            "numeric",
            "passthrough",
            CONTINUOUS + BINARY
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            CATEGORICAL
        )
    ])

    return Pipeline([
        ("preprocess", preprocess),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=100,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=42
        ))
    ])


# --------------------------------------------------
# 4. Generate validation baseline predictions
# --------------------------------------------------

validation = []

for year in range(2021, 2024):

    train = df[df["season"] < year]

    test = df[df["season"] == year].copy()

    assert train["season"].max() < year

    beta = fit_calibration(train)

    test["p_raw"] = test["shot_xg"]

    test["p_calibrated"] = expit(
        beta[0]
        + beta[1] * test["logit_xg"]
    )

    boosted = build_boosted()

    boosted.fit(
        train[FEATURES],
        train["goal"]
    )

    test["p_own_boosted"] = (
        boosted.predict_proba(
            test[FEATURES]
        )[:, 1]
    )

    validation.append(
        test[META + [
            "p_raw",
            "p_calibrated",
            "p_own_boosted"
        ]]
    )

    print(
        f"Baseline forecasts complete: {year}"
    )

validation = pd.concat(
    validation,
    ignore_index=True
)

# --------------------------------------------------
# 5. Load previous out-of-time predictions
# --------------------------------------------------

history = pd.read_parquet(
    ROOT / "results" / "pilot_own_xg_predictions.parquet"
)

history = history[
    KEYS + [
        "p_raw",
        "p_calibrated",
        "p_own_boosted"
    ]
]

history = history.merge(
    df[META],
    on=KEYS,
    validate="one_to_one"
)

assert len(history) == 45782
assert history["season"].max() == 2020

sample = pd.concat(
    [history, validation],
    ignore_index=True
)

sample = sample.sort_values([
    "shooter_player_id",
    "day"
]).reset_index(drop=True)

assert not sample.isna().any().any()

# --------------------------------------------------
# 6. Lock Bayesian model specifications
# --------------------------------------------------

CONFIGS = []

SIGMA = 0.10
HALF_LIFE = 365.0

for prefix, baseline in [
    ("asa", "p_calibrated"),
    ("own", "p_own_boosted")
]:

    for kind in ["static", "form", "mixed"]:

        if kind == "static":

            skill_sd = SIGMA
            form_sd = 0.0

        elif kind == "form":

            skill_sd = 0.0
            form_sd = SIGMA

        else:

            skill_sd = SIGMA / np.sqrt(2)
            form_sd = SIGMA / np.sqrt(2)

        CONFIGS.append({
            "name": f"{prefix}_{kind}_0.10",
            "baseline": baseline,
            "skill_var": skill_sd ** 2,
            "form_var": form_sd ** 2
        })

MODEL_NAMES = [c["name"] for c in CONFIGS]

K = len(CONFIGS)

skill_var = np.array([
    c["skill_var"] for c in CONFIGS
])

form_var = np.array([
    c["form_var"] for c in CONFIGS
])

NODES, WEIGHTS = hermgauss(31)

NODES *= np.sqrt(2)

LOG_WEIGHTS = np.log(
    WEIGHTS / np.sqrt(np.pi)
)

# --------------------------------------------------
# 7. State-space filtering
# --------------------------------------------------

def initialize():

    mean = np.zeros((K, 2))

    covariance = np.zeros((K, 2, 2))

    covariance[:, 0, 0] = skill_var
    covariance[:, 1, 1] = form_var

    return mean, covariance


def transition(mean, covariance, elapsed):

    rho = np.exp(
        -np.log(2) * elapsed / HALF_LIFE
    )

    mean[:, 1] *= rho

    covariance[:, 0, 1] *= rho
    covariance[:, 1, 0] *= rho

    covariance[:, 1, 1] = (
        rho ** 2 * covariance[:, 1, 1]
        + form_var * (1 - rho ** 2)
    )

    return mean, covariance


def predict_and_update(
    group,
    mean,
    covariance
):

    y = group["goal"].to_numpy()

    eta = np.stack([
        logit(
            group[c["baseline"]]
            .to_numpy()
            .clip(1e-8, 1 - 1e-8)
        )

        for c in CONFIGS
    ])

    z_mean = mean.sum(axis=1)

    z_var = np.maximum(
        covariance.sum(axis=(1, 2)),
        1e-12
    )

    latent_grid = (
        z_mean[:, None]
        + np.sqrt(z_var[:, None]) * NODES
    )

    linear = (
        eta[:, :, None]
        + latent_grid[:, None, :]
    )

    # Predict before observing today's outcomes.

    forecast = np.sum(
        expit(linear)
        * np.exp(LOG_WEIGHTS)[None, None, :],
        axis=2
    )

    # Update posterior after prediction.

    ll = np.sum(
        y[None, :, None] * linear
        - np.logaddexp(0, linear),
        axis=1
    )

    log_posterior = (
        ll + LOG_WEIGHTS[None, :]
    )

    log_posterior -= logsumexp(
        log_posterior,
        axis=1,
        keepdims=True
    )

    posterior = np.exp(log_posterior)

    posterior_mean = np.sum(
        posterior * latent_grid,
        axis=1
    )

    posterior_var = np.sum(
        posterior
        * (
            latent_grid
            - posterior_mean[:, None]
        ) ** 2,
        axis=1
    )

    gain = (
        covariance.sum(axis=2)
        / z_var[:, None]
    )

    mean += (
        gain
        * (posterior_mean - z_mean)[:, None]
    )

    covariance += (
        (posterior_var - z_var)[:, None, None]
        * gain[:, :, None]
        * gain[:, None, :]
    )

    covariance = 0.5 * (
        covariance
        + covariance.transpose(0, 2, 1)
    )

    return forecast.T, mean, covariance


# --------------------------------------------------
# 8. Replay historical observations
# --------------------------------------------------

forecasts = np.empty((len(sample), K))

current_player = None
previous_day = None

groups = sample.groupby(
    ["shooter_player_id", "day"],
    sort=False
)

print("\n--- SEQUENTIAL FILTERING ---")

for counter, ((player, day), group) in enumerate(groups):

    if player != current_player:

        mean, covariance = initialize()

        current_player = player
        previous_day = day

    elapsed = (day - previous_day).days

    assert elapsed >= 0

    mean, covariance = transition(
        mean,
        covariance,
        elapsed
    )

    prediction, mean, covariance = (
        predict_and_update(
            group,
            mean,
            covariance
        )
    )

    forecasts[group.index.to_numpy()] = prediction

    previous_day = day

    if (counter + 1) % 5000 == 0:

        print(
            f"Processed {counter + 1}"
            f"/{groups.ngroups} player-days"
        )

assert np.isfinite(forecasts).all()

assert (
    (forecasts >= 0)
    & (forecasts <= 1)
).all()

for k, name in enumerate(MODEL_NAMES):

    sample[name] = forecasts[:, k]

# --------------------------------------------------
# 9. Evaluate validation period only
# --------------------------------------------------

test = sample[
    sample["season"].between(2021, 2023)
].copy()

ALL_MODELS = [
    "p_raw",
    "p_calibrated",
    "p_own_boosted"
] + MODEL_NAMES


def evaluate(data, model):

    y = data["goal"].to_numpy()

    p = data[model].to_numpy()

    p = np.clip(p, 1e-8, 1 - 1e-8)

    ll = -np.mean(
        y * np.log(p)
        + (1 - y) * np.log1p(-p)
    )

    brier = np.mean((y - p) ** 2)

    aggregated = data.groupby([
        "shooter_player_id",
        "season"
    ])[["goal", model]].sum()

    errors = (
        aggregated["goal"]
        - aggregated[model]
    )

    return {
        "model": model,
        "log_loss": ll,
        "brier_score": brier,
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean())
    }


annual_results = []

for year in range(2021, 2024):

    subset = test[test["season"] == year]

    print(f"\n--- VALIDATION YEAR {year} ---")

    rows = [
        evaluate(subset, model)
        for model in ALL_MODELS
    ]

    annual = pd.DataFrame(rows)

    annual["year"] = year

    annual_results.append(annual)

    print(
        annual.sort_values("log_loss")
        .to_string(index=False)
    )

# Pooled validation results.

results = pd.DataFrame([
    evaluate(test, model)
    for model in ALL_MODELS
])

print("\n--- POOLED VALIDATION RESULTS ---")

print(
    results.sort_values("log_loss")
    .to_string(index=False)
)

# --------------------------------------------------
# 10. Select models using validation results only
# --------------------------------------------------

selected = []

for prefix, baseline in [
    ("asa", "p_calibrated"),
    ("own", "p_own_boosted")
]:

    eligible = results[
        (results["model"] == baseline)
        | results["model"].str.startswith(
            prefix + "_"
        )
    ]

    winner = eligible.sort_values(
        "log_loss"
    ).iloc[0]

    selected.append({
        "baseline_family": prefix,
        "selected_model": winner["model"],
        "validation_log_loss": winner["log_loss"]
    })

selected = pd.DataFrame(selected)

print("\n--- SELECTED FINAL MODELS ---")
print(selected.to_string(index=False))

# --------------------------------------------------
# 11. Save validation outputs
# --------------------------------------------------

results.to_csv(
    ROOT / "results" / "validation_results.csv",
    index=False
)

pd.concat(
    annual_results,
    ignore_index=True
).to_csv(
    ROOT / "results" / "validation_annual_results.csv",
    index=False
)

selected.to_csv(
    ROOT / "results" / "validation_selected_models.csv",
    index=False
)

test.to_parquet(
    ROOT / "results" / "validation_predictions.parquet",
    index=False
)

print("\nValidation complete.")
print("2024-2025 holdout remains untouched.")