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

SIGMA = 0.10
N_BOOTSTRAPS = 5000
SEED = 42

# --------------------------------------------------
# 1. Confirm frozen model selection
# --------------------------------------------------

selected = pd.read_csv(
    ROOT / "results" / "validation_selected_models.csv"
)

assert dict(zip(
    selected["baseline_family"],
    selected["selected_model"]
)) == {
    "asa": "asa_static_0.10",
    "own": "own_static_0.10"
}

print("\n--- FROZEN MODEL SELECTION ---")
print(selected.to_string(index=False))

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

df = pd.read_parquet(
    ROOT / "data" / "asa" / "shots.parquet"
)

df["season"] = df["season_name"].astype(int)

df = df[
    df["season"].between(2013, 2025)
    & (df["pattern_of_play"] != "Penalty")
    & (df["own_goal"] == 0)
    & df["period_id"].isin([1, 2])
].copy()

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
    "day",
    "season",
    "shooter_player_id",
    "shooter_player_name",
    "goal"
]

BASELINES = [
    "p_raw",
    "p_calibrated",
    "p_own_boosted"
]

MODELS = BASELINES + [
    "asa_static_0.10",
    "own_static_0.10"
]

assert not df.duplicated(KEYS).any()

assert not df[
    FEATURES + ["goal", "day", "shot_xg"]
].isna().any().any()

assert df["goal"].isin([0, 1]).all()

assert df["shot_xg"].between(0, 1).all()

print("\n--- HOLDOUT SAMPLE ---")

print(
    df[df["season"] >= 2024]
    .groupby("season")
    .agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        players=("shooter_player_id", "nunique"),
        matches=("game_id", "nunique")
    )
)

# --------------------------------------------------
# 3. ASA global recalibration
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
# 4. Independent boosted xG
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
# 5. Holdout baseline predictions
# --------------------------------------------------

holdout = []

for year in [2024, 2025]:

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

    holdout.append(
        test[META + BASELINES]
    )

    print(
        f"Baseline forecasts complete: {year}"
    )

holdout = pd.concat(
    holdout,
    ignore_index=True
)

# --------------------------------------------------
# 6. Replay historical out-of-time predictions
# --------------------------------------------------

development = pd.read_parquet(
    ROOT / "results" / "pilot_own_xg_predictions.parquet"
)

validation = pd.read_parquet(
    ROOT / "results" / "validation_predictions.parquet"
)

history = pd.concat([
    development[KEYS + BASELINES],
    validation[KEYS + BASELINES]
], ignore_index=True)

history = history.merge(
    df[META],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert not history.isna().any().any()

assert history["season"].max() == 2023

sample = pd.concat(
    [history, holdout],
    ignore_index=True
)

sample = sample.sort_values([
    "shooter_player_id",
    "day"
]).reset_index(drop=True)

assert not sample.duplicated(KEYS).any()

# --------------------------------------------------
# 7. Static Bayesian filtering
# --------------------------------------------------

NODES, WEIGHTS = hermgauss(31)

NODES *= np.sqrt(2)

LOG_WEIGHTS = np.log(
    WEIGHTS / np.sqrt(np.pi)
)

forecast_columns = [
    "asa_static_0.10",
    "own_static_0.10"
]

baseline_columns = [
    "p_calibrated",
    "p_own_boosted"
]

forecasts = np.empty((len(sample), 2))

current_player = None

states = []

groups = sample.groupby(
    ["shooter_player_id", "day"],
    sort=False
)

print("\n--- FROZEN BAYESIAN FILTER ---")

for counter, ((player, day), group) in enumerate(groups):

    if player != current_player:

        mean = np.zeros(2)

        variance = np.full(
            2,
            SIGMA ** 2
        )

        current_player = player

    y = group["goal"].to_numpy()

    eta = np.stack([
        logit(
            group[col]
            .to_numpy()
            .clip(1e-8, 1 - 1e-8)
        )

        for col in baseline_columns
    ])

    # Quadrature over prior finishing effects.

    latent_grid = (
        mean[:, None]
        + np.sqrt(
            np.maximum(variance[:, None], 1e-12)
        ) * NODES
    )

    linear = (
        eta[:, :, None]
        + latent_grid[:, None, :]
    )

    # Predict before observing today's outcomes.

    prediction = np.sum(
        expit(linear)
        * np.exp(LOG_WEIGHTS)[None, None, :],
        axis=2
    )

    forecasts[group.index.to_numpy()] = (
        prediction.T
    )

    # Bayesian update using today's outcomes.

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

    mean = np.sum(
        posterior * latent_grid,
        axis=1
    )

    variance = np.sum(
        posterior
        * (latent_grid - mean[:, None]) ** 2,
        axis=1
    )

    # Save posterior states for the dashboard.

    for k, name in enumerate(forecast_columns):

        states.append({
            "shooter_player_id": player,
            "player_name": group[
                "shooter_player_name"
            ].iloc[-1],
            "day": day,
            "model": name,
            "finishing_effect": mean[k],
            "posterior_sd": np.sqrt(
                max(variance[k], 0)
            ),
            "odds_multiplier": np.exp(mean[k])
        })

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

for k, name in enumerate(forecast_columns):

    sample[name] = forecasts[:, k]

# --------------------------------------------------
# 8. Final holdout evaluation
# --------------------------------------------------

test = sample[
    sample["season"].between(2024, 2025)
].copy()


def individual_loss(y, p):

    p = np.clip(p, 1e-8, 1 - 1e-8)

    return -(
        y * np.log(p)
        + (1 - y) * np.log1p(-p)
    )


def evaluate(data, model):

    y = data["goal"].to_numpy()

    p = data[model].to_numpy()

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
        "log_loss": individual_loss(y, p).mean(),
        "brier_score": np.mean((y - p) ** 2),
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean()),
        "total_predicted_goals": p.sum(),
        "actual_goals": y.sum()
    }


annual_results = []

for year in [2024, 2025]:

    subset = test[test["season"] == year]

    results = pd.DataFrame([
        evaluate(subset, model)
        for model in MODELS
    ])

    results["year"] = year

    annual_results.append(results)

    print(f"\n--- FINAL HOLDOUT: {year} ---")

    print(
        results.sort_values("log_loss")
        .to_string(index=False)
    )

results = pd.DataFrame([
    evaluate(test, model)
    for model in MODELS
])

print("\n--- POOLED FINAL HOLDOUT ---")

print(
    results.sort_values("log_loss")
    .to_string(index=False)
)

# --------------------------------------------------
# 9. Paired bootstrap uncertainty
# --------------------------------------------------

COMPARISONS = [
    ("p_calibrated", "p_raw"),
    ("asa_static_0.10", "p_calibrated"),
    ("own_static_0.10", "p_own_boosted")
]

differences = pd.DataFrame({
    "season": test["season"].to_numpy(),

    "month": pd.to_datetime(
        test["day"],
        utc=True
    ).dt.strftime("%Y-%m").to_numpy(),

    "player": test[
        "shooter_player_id"
    ].to_numpy(),

    "n": 1
})

names = []

y = test["goal"].to_numpy()

for model, baseline in COMPARISONS:

    name = f"{model} vs {baseline}"

    names.append(name)

    differences[name] = (
        individual_loss(
            y,
            test[baseline].to_numpy()
        )
        - individual_loss(
            y,
            test[model].to_numpy()
        )
    )


def bootstrap(cluster_columns, stratify=None):

    rng = np.random.default_rng(SEED)

    grouped = differences.groupby(
        cluster_columns
    )[["n"] + names].sum().reset_index()

    if stratify is None:

        strata = [grouped]

    else:

        strata = [
            g for _, g in grouped.groupby(stratify)
        ]

    output = np.empty((
        N_BOOTSTRAPS,
        len(names)
    ))

    for start in range(0, N_BOOTSTRAPS, 250):

        size = min(
            250,
            N_BOOTSTRAPS - start
        )

        numerator = np.zeros((
            size,
            len(names)
        ))

        denominator = np.zeros(size)

        for g in strata:

            n = len(g)

            weights = rng.multinomial(
                n,
                np.full(n, 1 / n),
                size=size
            )

            numerator += (
                weights @ g[names].to_numpy()
            )

            denominator += (
                weights @ g["n"].to_numpy()
            )

        output[start:start + size] = (
            numerator / denominator[:, None]
        )

    return output


month_boot = bootstrap(
    ["season", "month"],
    stratify="season"
)

player_boot = bootstrap(["player"])

uncertainty = []

for k, name in enumerate(names):

    ml, mu = np.quantile(
        month_boot[:, k],
        [0.025, 0.975]
    )

    pl, pu = np.quantile(
        player_boot[:, k],
        [0.025, 0.975]
    )

    uncertainty.append({
        "comparison": name,
        "improvement": differences[name].mean(),
        "month_ci_lower": ml,
        "month_ci_upper": mu,
        "player_ci_lower": pl,
        "player_ci_upper": pu,
        "positive_both_intervals": (
            ml > 0 and pl > 0
        )
    })

uncertainty = pd.DataFrame(uncertainty)

print("\n--- FINAL HOLDOUT UNCERTAINTY ---")

print(
    uncertainty.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}"
    )
)

# --------------------------------------------------
# 10. Save final results
# --------------------------------------------------

results.to_csv(
    ROOT / "results" / "final_holdout_results.csv",
    index=False
)

pd.concat(
    annual_results,
    ignore_index=True
).to_csv(
    ROOT / "results" / "final_holdout_annual.csv",
    index=False
)

uncertainty.to_csv(
    ROOT / "results" / "final_holdout_uncertainty.csv",
    index=False
)

test.to_parquet(
    ROOT / "results" / "final_holdout_predictions.parquet",
    index=False
)

pd.DataFrame(states).to_parquet(
    ROOT / "results" / "final_player_states.parquet",
    index=False
)

print("\nFINAL HOLDOUT EVALUATION COMPLETE.")