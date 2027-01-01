from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, logsumexp
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]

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

df["logit_xg"] = logit(
    df["shot_xg"].clip(1e-8, 1 - 1e-8)
)

# Grid for numerical integration of player effects.
GRID = np.linspace(-3, 3, 241)

SIGMAS = [
    0, 0.025, 0.05, 0.075, 0.10,
    0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0
]

# --------------------------------------------------
# 2. Global xG recalibration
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
        eta = beta[0] + beta[1] * x
        residual = expit(eta) - y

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
# 3. Population prior
# --------------------------------------------------

def log_prior(sigma):

    if sigma == 0:
        lp = np.full(len(GRID), -np.inf)
        lp[np.argmin(np.abs(GRID))] = 0
        return lp

    lp = -0.5 * (GRID / sigma) ** 2

    return lp - logsumexp(lp)


# --------------------------------------------------
# 4. Estimate player finishing effects
# --------------------------------------------------

def fit_player_effects(train, beta):

    train = train.sort_values("shooter_player_id")

    ids = train["shooter_player_id"].to_numpy()
    y = train["goal"].to_numpy()

    eta = (
        beta[0] + beta[1] * train["logit_xg"].to_numpy()
    )

    players, starts = np.unique(
        ids, return_index=True
    )

    likelihood = np.empty(
        (len(players), len(GRID))
    )

    baseline = np.logaddexp(0, eta)

    # Calculate player-level log likelihood
    # for each possible finishing effect.

    for k, alpha in enumerate(GRID):

        ll = (
            y * alpha
            - np.logaddexp(0, eta + alpha)
            + baseline
        )

        likelihood[:, k] = np.add.reduceat(
            ll, starts
        )

    # Estimate population dispersion using
    # marginal maximum likelihood.

    marginal_scores = []

    for sigma in SIGMAS:

        lp = log_prior(sigma)

        marginal_scores.append(
            logsumexp(
                likelihood + lp,
                axis=1
            ).sum()
        )

    sigma = SIGMAS[np.argmax(marginal_scores)]

    lp = log_prior(sigma)

    # Bayesian posterior distributions.

    posterior = likelihood + lp

    posterior -= logsumexp(
        posterior,
        axis=1,
        keepdims=True
    )

    posterior = np.exp(posterior)

    return players, posterior, np.exp(lp), sigma


# --------------------------------------------------
# 5. Posterior predictive probabilities
# --------------------------------------------------

def predict_bayes(test, beta, players, posterior, prior):

    lookup = {
        player: i for i, player in enumerate(players)
    }

    eta = (
        beta[0] + beta[1] * test["logit_xg"].to_numpy()
    )

    weights = np.vstack([
        posterior[lookup[player]]
        if player in lookup else prior

        for player in test["shooter_player_id"]
    ])

    probabilities = expit(
        eta[:, None] + GRID[None, :]
    )

    # Integrate over posterior uncertainty.

    return np.sum(
        probabilities * weights,
        axis=1
    )


# --------------------------------------------------
# 6. Evaluation metrics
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
# 7. Expanding-window walk-forward evaluation
# --------------------------------------------------

results = []
predictions = []

MODELS = [
    "p_raw",
    "p_calibrated",
    "p_bayesian"
]

for year in range(2016, 2021):

    train = df[df["season"] < year]
    test = df[df["season"] == year].copy()

    beta = fit_calibration(train)

    players, posterior, prior, sigma = (
        fit_player_effects(train, beta)
    )

    # M0: Original ASA xG.

    test["p_raw"] = test["shot_xg"]

    # M1: Globally recalibrated xG.

    test["p_calibrated"] = expit(
        beta[0] + beta[1] * test["logit_xg"]
    )

    # M2: Empirical Bayesian player-adjusted xG.

    test["p_bayesian"] = predict_bayes(
        test, beta, players, posterior, prior
    )

    y = test["goal"].to_numpy()

    print(f"\n--- FORECAST YEAR {year} ---")
    print("Training shots:", len(train))
    print("Test shots:", len(test))
    print("Calibration intercept:", round(beta[0], 4))
    print("Calibration slope:", round(beta[1], 4))
    print("Estimated player sigma:", sigma)

    for model in MODELS:

        ll, bs = evaluate(
            y, test[model].to_numpy()
        )

        results.append({
            "year": year,
            "model": model,
            "log_loss": ll,
            "brier_score": bs,
            "sigma": sigma
        })

        print(
            f"{model:15s} "
            f"LogLoss={ll:.6f} "
            f"Brier={bs:.6f}"
        )

    predictions.append(
        test[[
            "game_id",
            "shot_order",
            "season",
            "shooter_player_id",
            "goal",
            "p_raw",
            "p_calibrated",
            "p_bayesian"
        ]]
    )


# --------------------------------------------------
# 8. Pooled results
# --------------------------------------------------

results = pd.DataFrame(results)

predictions = pd.concat(
    predictions,
    ignore_index=True
)

print("\n--- POOLED WALK-FORWARD RESULTS ---")

for model in MODELS:

    ll, bs = evaluate(
        predictions["goal"].to_numpy(),
        predictions[model].to_numpy()
    )

    print(
        f"{model:15s} "
        f"LogLoss={ll:.6f} "
        f"Brier={bs:.6f}"
    )


# --------------------------------------------------
# 9. Player-season goal prediction accuracy
# --------------------------------------------------

print("\n--- PLAYER-SEASON GOAL FORECAST ERRORS ---")

aggregated = predictions.groupby(
    ["shooter_player_id", "season"]
)[[
    "goal",
    "p_raw",
    "p_calibrated",
    "p_bayesian"
]].sum()

for model in MODELS:

    errors = aggregated["goal"] - aggregated[model]

    mae = errors.abs().mean()

    rmse = np.sqrt((errors ** 2).mean())

    print(
        f"{model:15s} "
        f"MAE={mae:.6f} "
        f"RMSE={rmse:.6f}"
    )


# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

(ROOT / "results").mkdir(exist_ok=True)

results.to_csv(
    ROOT / "results" / "pilot_static_bayes.csv",
    index=False
)

predictions.to_parquet(
    ROOT / "results" / "pilot_static_predictions.parquet",
    index=False
)

print("\nPilot model complete.")