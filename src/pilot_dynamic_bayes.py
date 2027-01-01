from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]

GRID = np.linspace(-3, 3, 241)

HALF_LIVES = np.array([
    np.inf, 730, 365, 90
])

MODEL_NAMES = [
    "p_online_static",
    "p_decay_730",
    "p_decay_365",
    "p_decay_90"
]

# --------------------------------------------------
# 1. Load training data
# --------------------------------------------------

df = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet"
)

df["season"] = df["season_name"].astype(int)

df = df[
    df["season"].between(2013, 2020)
    & (df["pattern_of_play"] != "Penalty")
    & (df["own_goal"] == 0)
    & df["period_id"].isin([1, 2])
].copy()

df["day"] = pd.to_datetime(
    df["date_time_utc"],
    utc=True
).dt.normalize()

df["logit_xg"] = logit(
    df["shot_xg"].clip(1e-8, 1 - 1e-8)
)

static_results = pd.read_csv(
    ROOT / "results" / "pilot_static_bayes.csv"
)

static_predictions = pd.read_parquet(
    ROOT / "results" / "pilot_static_predictions.parquet"
)

# --------------------------------------------------
# 2. Calibration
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


def log_prior(sigma):

    if sigma == 0:

        lp = np.full(len(GRID), -np.inf)

        lp[np.argmin(np.abs(GRID))] = 0

        return lp

    lp = -0.5 * (GRID / sigma) ** 2

    return lp - logsumexp(lp)


# --------------------------------------------------
# 3. Sequential forecasting
# --------------------------------------------------

def run_forecast(year, beta, sigma):

    sample = df[df["season"] <= year].copy()

    sample = sample.sort_values([
        "shooter_player_id",
        "day"
    ]).reset_index(drop=True)

    sample["eta"] = (
        beta[0] + beta[1] * sample["logit_xg"]
    )

    lp = log_prior(sigma)

    output = []

    current_player = None
    previous_day = None

    # One historical likelihood accumulator
    # for each half-life.

    evidence = np.zeros(
        (len(HALF_LIVES), len(GRID))
    )

    groups = sample.groupby(
        ["shooter_player_id", "day"],
        sort=False
    )

    for (player, day), group in groups:

        # Start from the population prior for
        # a previously unseen player.

        if player != current_player:

            evidence.fill(0)

            current_player = player

            previous_day = day

        elapsed = (day - previous_day).days

        assert elapsed >= 0

        # Discount accumulated evidence.
        # Infinite half-life means no decay.

        decay = np.exp(
            -np.log(2) * elapsed / HALF_LIVES
        )

        evidence *= decay[:, None]

        eta = group["eta"].to_numpy()
        y = group["goal"].to_numpy()

        # ------------------------------------------
        # Predict before observing today's outcomes.
        # ------------------------------------------

        if group["season"].iloc[0] == year:

            log_posterior = evidence + lp[None, :]

            log_posterior -= logsumexp(
                log_posterior,
                axis=1,
                keepdims=True
            )

            posterior = np.exp(log_posterior)

            probabilities = expit(
                eta[:, None] + GRID[None, :]
            )

            forecast = (
                probabilities @ posterior.T
            )

            result = group[[
                "game_id",
                "shot_order",
                "season",
                "shooter_player_id",
                "goal"
            ]].copy()

            for k, name in enumerate(MODEL_NAMES):

                result[name] = forecast[:, k]

            output.append(result)

        # ------------------------------------------
        # Update only AFTER making predictions.
        # ------------------------------------------

        ll = (
            y[:, None] * GRID[None, :]
            - np.logaddexp(
                0,
                eta[:, None] + GRID[None, :]
            )
            + np.logaddexp(0, eta[:, None])
        )

        evidence += ll.sum(axis=0)[None, :]

        previous_day = day

    return pd.concat(output, ignore_index=True)


# --------------------------------------------------
# 4. Evaluation
# --------------------------------------------------

def evaluate(y, p):

    p = np.clip(p, 1e-8, 1 - 1e-8)

    logloss = -np.mean(
        y * np.log(p)
        + (1 - y) * np.log1p(-p)
    )

    brier = np.mean((y - p) ** 2)

    return logloss, brier


# --------------------------------------------------
# 5. Walk-forward forecasts
# --------------------------------------------------

predictions = []

for year in range(2016, 2021):

    train = df[df["season"] < year]

    beta = fit_calibration(train)

    sigma = float(
        static_results.loc[
            (static_results["year"] == year)
            & (static_results["model"] == "p_bayesian"),
            "sigma"
        ].iloc[0]
    )

    print(f"\n--- FORECAST YEAR {year} ---")
    print("Player sigma:", sigma)

    forecast = run_forecast(
        year,
        beta,
        sigma
    )

    # Merge predictions from the earlier experiment.

    baseline = static_predictions[
        static_predictions["season"] == year
    ][[
        "game_id",
        "shot_order",
        "p_raw",
        "p_calibrated",
        "p_bayesian"
    ]]

    forecast = forecast.merge(
        baseline,
        on=["game_id", "shot_order"],
        how="left",
        validate="one_to_one"
    )

    assert len(forecast) == len(baseline)

    assert not forecast.isna().any().any()

    all_models = [
        "p_raw",
        "p_calibrated",
        "p_bayesian"
    ] + MODEL_NAMES

    for model in all_models:

        ll, bs = evaluate(
            forecast["goal"].to_numpy(),
            forecast[model].to_numpy()
        )

        print(
            f"{model:18s} "
            f"LogLoss={ll:.8f} "
            f"Brier={bs:.8f}"
        )

    predictions.append(forecast)


# --------------------------------------------------
# 6. Pooled results
# --------------------------------------------------

predictions = pd.concat(
    predictions,
    ignore_index=True
)

results = []

aggregated = predictions.groupby([
    "shooter_player_id",
    "season"
])[["goal"] + all_models].sum()

print("\n--- POOLED WALK-FORWARD RESULTS ---")

for model in all_models:

    ll, bs = evaluate(
        predictions["goal"].to_numpy(),
        predictions[model].to_numpy()
    )

    errors = aggregated["goal"] - aggregated[model]

    mae = errors.abs().mean()

    rmse = np.sqrt((errors ** 2).mean())

    results.append({
        "model": model,
        "log_loss": ll,
        "brier_score": bs,
        "mae": mae,
        "rmse": rmse
    })

results = pd.DataFrame(results)

print(
    results.sort_values("log_loss")
    .to_string(index=False)
)

# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------

results.to_csv(
    ROOT / "results" / "pilot_dynamic_bayes.csv",
    index=False
)

predictions.to_parquet(
    ROOT / "results" / "pilot_dynamic_predictions.parquet",
    index=False
)

print("\nDynamic pilot complete.")