from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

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

df["is_home"] = (
    df["team_id"] == df["home_team_id"]
).astype(int)

# --------------------------------------------------
# 2. Feature selection
# --------------------------------------------------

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

CATEGORICAL = [
    "pattern_of_play"
]

FEATURES = CONTINUOUS + BINARY + CATEGORICAL

print("\n--- FEATURE AUDIT ---")
print(df[CONTINUOUS].describe().to_string())

for col in BINARY + CATEGORICAL:
    print(f"\n{col}:")
    print(df[col].value_counts())

print("\nMissing feature values:")
print(df[FEATURES].isna().sum())

assert not df[FEATURES].isna().any().any()

assert np.isfinite(
    df[CONTINUOUS].to_numpy()
).all()

for col in BINARY:
    assert df[col].isin([0, 1]).all(), col

# --------------------------------------------------
# 3. Logistic regression xG model
# --------------------------------------------------

def build_logistic():

    preprocess = ColumnTransformer([
        (
            "splines",
            SplineTransformer(
                n_knots=6,
                degree=3,
                include_bias=False
            ),
            CONTINUOUS
        ),
        (
            "binary",
            "passthrough",
            BINARY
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
        ("model", LogisticRegression(
            C=1.0,
            max_iter=2000
        ))
    ])

# --------------------------------------------------
# 4. Gradient-boosted xG model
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
# 5. Evaluation metrics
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
# 6. Walk-forward evaluation
# --------------------------------------------------

predictions = []

for year in range(2016, 2021):

    train = df[df["season"] < year]
    test = df[df["season"] == year].copy()

    X_train = train[FEATURES]
    y_train = train["goal"]

    X_test = test[FEATURES]
    y_test = test["goal"]

    assert train["season"].max() < year

    print(f"\n--- FORECAST YEAR {year} ---")
    print("Training shots:", len(train))
    print("Forecast shots:", len(test))

    # Logistic regression

    logistic = build_logistic()
    logistic.fit(X_train, y_train)

    test["p_own_logistic"] = (
        logistic.predict_proba(X_test)[:, 1]
    )

    # Gradient boosting

    boosted = build_boosted()
    boosted.fit(X_train, y_train)

    test["p_own_boosted"] = (
        boosted.predict_proba(X_test)[:, 1]
    )

    # Original ASA xG

    test["p_raw"] = test["shot_xg"]

    for model in [
        "p_raw",
        "p_own_logistic",
        "p_own_boosted"
    ]:

        ll, bs = evaluate(
            y_test.to_numpy(),
            test[model].to_numpy()
        )

        print(
            f"{model:18s} "
            f"LogLoss={ll:.8f} "
            f"Brier={bs:.8f}"
        )

    predictions.append(
        test[[
            "game_id",
            "shot_order",
            "season",
            "shooter_player_id",
            "goal",
            "p_own_logistic",
            "p_own_boosted"
        ]]
    )

# --------------------------------------------------
# 7. Combine with previous Bayesian experiments
# --------------------------------------------------

predictions = pd.concat(
    predictions,
    ignore_index=True
)

previous = pd.read_parquet(
    ROOT / "results" / "pilot_dynamic_predictions.parquet"
)

assert len(predictions) == len(previous)

predictions = previous.merge(
    predictions.drop(
        columns=[
            "season",
            "shooter_player_id",
            "goal"
        ]
    ),
    on=["game_id", "shot_order"],
    how="inner",
    validate="one_to_one"
)

assert len(predictions) == len(previous)
assert not predictions.isna().any().any()

models = [
    col for col in predictions.columns
    if col.startswith("p_")
]

# --------------------------------------------------
# 8. Player-season aggregation
# --------------------------------------------------

aggregated = predictions.groupby([
    "shooter_player_id",
    "season"
])[["goal"] + models].sum()

results = []

for model in models:

    ll, bs = evaluate(
        predictions["goal"].to_numpy(),
        predictions[model].to_numpy()
    )

    errors = (
        aggregated["goal"] - aggregated[model]
    )

    results.append({
        "model": model,
        "log_loss": ll,
        "brier_score": bs,
        "mae": errors.abs().mean(),
        "rmse": np.sqrt((errors ** 2).mean())
    })

results = pd.DataFrame(results)

print("\n--- ALL MODEL COMPARISONS ---")

print(
    results.sort_values("log_loss")
    .to_string(index=False)
)

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

(ROOT / "results").mkdir(exist_ok=True)

results.to_csv(
    ROOT / "results" / "pilot_own_xg.csv",
    index=False
)

predictions.to_parquet(
    ROOT / "results" / "pilot_own_xg_predictions.parquet",
    index=False
)

print("\nIndependent xG pilot complete.")