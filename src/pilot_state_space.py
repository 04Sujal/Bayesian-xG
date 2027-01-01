from pathlib import Path

import numpy as np
import pandas as pd

from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, logit, logsumexp

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------
# 1. Load previous out-of-time predictions
# --------------------------------------------------

df = pd.read_parquet(
    ROOT / "results" / "pilot_own_xg_predictions.parquet"
)

shots = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet",
    columns=[
        "game_id",
        "shot_order",
        "date_time_utc",
        "shooter_player_name"
    ]
)

df = df.merge(
    shots,
    on=["game_id", "shot_order"],
    how="left",
    validate="one_to_one"
)

df["day"] = pd.to_datetime(
    df["date_time_utc"],
    utc=True
).dt.normalize()

assert not df["day"].isna().any()

df = df.sort_values([
    "shooter_player_id",
    "day"
]).reset_index(drop=True)

# --------------------------------------------------
# 2. Model specifications
# --------------------------------------------------

BASELINES = {
    "asa": "p_calibrated",
    "own": "p_own_boosted"
}

CONFIGS = []

for baseline, column in BASELINES.items():

    for sigma in [0.10, 0.25]:

        for kind in ["static", "form", "mixed"]:

            if kind == "static":
                skill_sd = sigma
                form_sd = 0.0

            elif kind == "form":
                skill_sd = 0.0
                form_sd = sigma

            else:
                skill_sd = sigma / np.sqrt(2)
                form_sd = sigma / np.sqrt(2)

            CONFIGS.append({
                "name": (
                    f"{baseline}_{kind}_{sigma:.2f}"
                ),
                "baseline": column,
                "skill_sd": skill_sd,
                "form_sd": form_sd,
                "half_life": 365.0
            })

MODEL_NAMES = [c["name"] for c in CONFIGS]

K = len(CONFIGS)

skill_var = np.array([
    c["skill_sd"] ** 2 for c in CONFIGS
])

form_var = np.array([
    c["form_sd"] ** 2 for c in CONFIGS
])

half_life = np.array([
    c["half_life"] for c in CONFIGS
])

# --------------------------------------------------
# 3. Gauss-Hermite quadrature
# --------------------------------------------------

NODES, WEIGHTS = hermgauss(31)

NODES = np.sqrt(2) * NODES

LOG_WEIGHTS = np.log(
    WEIGHTS / np.sqrt(np.pi)
)

# --------------------------------------------------
# 4. Initialize latent states
# --------------------------------------------------

def initialize():

    # State vector:
    # [persistent ability, temporary form]

    mean = np.zeros((K, 2))

    covariance = np.zeros((K, 2, 2))

    covariance[:, 0, 0] = skill_var
    covariance[:, 1, 1] = form_var

    return mean, covariance


# --------------------------------------------------
# 5. State transition
# --------------------------------------------------

def transition(mean, covariance, elapsed):

    rho = np.exp(
        -np.log(2) * elapsed / half_life
    )

    # Persistent ability remains constant.
    # Temporary form mean-reverts.

    mean[:, 1] *= rho

    covariance[:, 0, 1] *= rho
    covariance[:, 1, 0] *= rho

    covariance[:, 1, 1] = (
        rho ** 2 * covariance[:, 1, 1]
        + form_var * (1 - rho ** 2)
    )

    return mean, covariance


# --------------------------------------------------
# 6. Prediction and Bayesian updating
# --------------------------------------------------

def predict_and_update(
    group,
    mean,
    covariance
):

    y = group["goal"].to_numpy()

    # Baseline log-odds for each specification.

    eta = np.stack([
        logit(
            group[c["baseline"]]
            .to_numpy()
            .clip(1e-8, 1 - 1e-8)
        )

        for c in CONFIGS
    ])

    # Distribution of total finishing effect:
    # persistent ability + temporary form.

    z_mean = mean.sum(axis=1)

    z_var = covariance.sum(axis=(1, 2))
    z_var = np.maximum(z_var, 1e-12)

    latent_grid = (
        z_mean[:, None]
        + np.sqrt(z_var[:, None]) * NODES
    )

    linear_predictor = (
        eta[:, :, None]
        + latent_grid[:, None, :]
    )

    # Predict BEFORE observing today's outcomes.

    probabilities = expit(linear_predictor)

    forecast = np.sum(
        probabilities
        * np.exp(LOG_WEIGHTS)[None, None, :],
        axis=2
    )

    # Joint likelihood of today's shots.

    log_likelihood = np.sum(
        y[None, :, None] * linear_predictor
        - np.logaddexp(0, linear_predictor),
        axis=1
    )

    log_posterior = (
        log_likelihood + LOG_WEIGHTS[None, :]
    )

    log_posterior -= logsumexp(
        log_posterior,
        axis=1,
        keepdims=True
    )

    posterior = np.exp(log_posterior)

    # Posterior moments of total finishing effect.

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

    # Map the updated moments back into the
    # two-dimensional latent state.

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

    # Maintain numerical symmetry.

    covariance = 0.5 * (
        covariance
        + covariance.transpose(0, 2, 1)
    )

    return forecast.T, mean, covariance


# --------------------------------------------------
# 7. Sequential filtering
# --------------------------------------------------

forecasts = np.empty((len(df), K))

current_player = None
previous_day = None

states = []

groups = df.groupby(
    ["shooter_player_id", "day"],
    sort=False
)

print("\n--- STATE-SPACE MODEL ---")
print("Observations:", len(df))
print("Model specifications:", K)
print("Player-day groups:", groups.ngroups)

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

    prediction, mean, covariance = predict_and_update(
        group,
        mean,
        covariance
    )

    forecasts[group.index.to_numpy()] = prediction

    # Save latent states for future visualizations.

    for k, name in enumerate(MODEL_NAMES):

        states.append({
            "shooter_player_id": player,
            "player_name": group[
                "shooter_player_name"
            ].iloc[-1],
            "day": day,
            "model": name,
            "persistent_ability": mean[k, 0],
            "temporary_form": mean[k, 1],
            "total_effect": mean[k].sum(),
            "posterior_sd": np.sqrt(
                max(covariance[k].sum(), 0)
            )
        })

    previous_day = day

    if (counter + 1) % 5000 == 0:

        print(
            f"Processed {counter + 1}"
            f"/{groups.ngroups} player-days"
        )

for k, name in enumerate(MODEL_NAMES):

    df[name] = forecasts[:, k]

assert np.isfinite(forecasts).all()

assert ((forecasts >= 0) & (forecasts <= 1)).all()

# --------------------------------------------------
# 8. Evaluation
# --------------------------------------------------

def evaluate(y, p):

    p = np.clip(p, 1e-8, 1 - 1e-8)

    logloss = -np.mean(
        y * np.log(p)
        + (1 - y) * np.log1p(-p)
    )

    brier = np.mean((y - p) ** 2)

    return logloss, brier


# Use 2016 as a common initialization period.
# Evaluate 2017-2020 only.

test = df[df["season"].between(2017, 2020)].copy()

ALL_MODELS = [
    "p_raw",
    "p_calibrated",
    "p_own_boosted"
] + MODEL_NAMES

aggregated = test.groupby([
    "shooter_player_id",
    "season"
])[["goal"] + ALL_MODELS].sum()

results = []

for model in ALL_MODELS:

    ll, bs = evaluate(
        test["goal"].to_numpy(),
        test[model].to_numpy()
    )

    errors = (
        aggregated["goal"]
        - aggregated[model]
    )

    results.append({
        "model": model,
        "log_loss": ll,
        "brier_score": bs,
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean())
    })

results = pd.DataFrame(results)

print("\n--- STATE-SPACE RESULTS: 2017-2020 ---")

print(
    results.sort_values("log_loss")
    .to_string(index=False)
)

# --------------------------------------------------
# 9. Incremental improvement by baseline
# --------------------------------------------------

print("\n--- INCREMENTAL LOG LOSS IMPROVEMENT ---")

for baseline, column in BASELINES.items():

    baseline_loss = results.loc[
        results["model"] == column,
        "log_loss"
    ].iloc[0]

    subset = results[
        results["model"].str.startswith(
            baseline + "_"
        )
    ].copy()

    subset["improvement_pct"] = (
        100
        * (baseline_loss - subset["log_loss"])
        / baseline_loss
    )

    print(f"\nBaseline: {baseline}")

    print(
        subset[["model", "improvement_pct"]]
        .sort_values(
            "improvement_pct",
            ascending=False
        )
        .to_string(index=False)
    )

# --------------------------------------------------
# 10. Save outputs
# --------------------------------------------------

results.to_csv(
    ROOT / "results" / "pilot_state_space.csv",
    index=False
)

test.to_parquet(
    ROOT / "results" / "pilot_state_space_predictions.parquet",
    index=False
)

pd.DataFrame(states).to_parquet(
    ROOT / "results" / "pilot_latent_states.parquet",
    index=False
)

print("\nState-space pilot complete.")