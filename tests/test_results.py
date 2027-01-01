from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    "p_raw",
    "p_calibrated",
    "asa_static_0.10",
    "p_own_boosted",
    "own_static_0.10"
]

KEYS = ["game_id", "shot_order"]


class TestBayesianXG(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.shots = pd.read_parquet(
            ROOT / "data" / "asa" / "shots.parquet"
        )

        cls.predictions = pd.read_parquet(
            ROOT / "results" / "final_holdout_predictions.parquet"
        )

        cls.results = pd.read_csv(
            ROOT / "results" / "final_holdout_results.csv"
        )

        cls.states = pd.read_parquet(
            ROOT / "results" / "final_player_states.parquet"
        )

        cls.selected = pd.read_csv(
            ROOT / "results" / "validation_selected_models.csv"
        )

    # --------------------------------------------------
    # Dataset integrity
    # --------------------------------------------------

    def test_dataset_size(self):

        self.assertEqual(len(self.shots), 133590)

    def test_match_coverage(self):

        self.assertEqual(
            self.shots["game_id"].nunique(),
            5186
        )

    def test_unique_shot_keys(self):

        self.assertFalse(
            self.shots.duplicated(KEYS).any()
        )

    def test_valid_goal_outcomes(self):

        self.assertTrue(
            self.shots["goal"].isin([0, 1]).all()
        )

    def test_valid_original_xg(self):

        self.assertTrue(
            self.shots["shot_xg"].between(0, 1).all()
        )

    # --------------------------------------------------
    # Holdout integrity
    # --------------------------------------------------

    def test_holdout_seasons(self):

        self.assertEqual(
            set(self.predictions["season"]),
            {2024, 2025}
        )

    def test_holdout_size(self):

        self.assertEqual(
            len(self.predictions),
            25749
        )

    def test_holdout_goals(self):

        self.assertEqual(
            self.predictions["goal"].sum(),
            2745
        )

    def test_unique_holdout_predictions(self):

        self.assertFalse(
            self.predictions.duplicated(KEYS).any()
        )

    def test_holdout_coverage(self):

        shots = self.shots.copy()

        shots["season"] = shots[
            "season_name"
        ].astype(int)

        expected = shots[
            shots["season"].isin([2024, 2025])
            & (shots["pattern_of_play"] != "Penalty")
            & (shots["own_goal"] == 0)
            & shots["period_id"].isin([1, 2])
        ]

        merged = expected[
            KEYS + ["goal", "shot_xg", "season"]
        ].merge(
            self.predictions[
                KEYS + ["goal", "p_raw", "season"]
            ],
            on=KEYS,
            how="outer",
            indicator=True,
            validate="one_to_one",
            suffixes=("_source", "_pred")
        )

        self.assertTrue(
            (merged["_merge"] == "both").all()
        )

        np.testing.assert_array_equal(
            merged["goal_source"],
            merged["goal_pred"]
        )

        np.testing.assert_array_equal(
            merged["season_source"],
            merged["season_pred"]
        )

        np.testing.assert_allclose(
            merged["shot_xg"],
            merged["p_raw"]
        )

    # --------------------------------------------------
    # Model integrity
    # --------------------------------------------------

    def test_valid_prediction_probabilities(self):

        for model in MODELS:

            with self.subTest(model=model):

                p = self.predictions[model].to_numpy()

                self.assertTrue(
                    np.isfinite(p).all()
                )

                self.assertTrue(
                    ((p >= 0) & (p <= 1)).all()
                )

    def test_frozen_model_selection(self):

        selected = dict(zip(
            self.selected["baseline_family"],
            self.selected["selected_model"]
        ))

        self.assertEqual(
            selected,
            {
                "asa": "asa_static_0.10",
                "own": "own_static_0.10"
            }
        )

    def test_saved_model_results(self):

        y = self.predictions["goal"].to_numpy()

        for model in MODELS:

            with self.subTest(model=model):

                p = np.clip(
                    self.predictions[model].to_numpy(),
                    1e-8,
                    1 - 1e-8
                )

                log_loss = -np.mean(
                    y * np.log(p)
                    + (1 - y) * np.log1p(-p)
                )

                brier = np.mean((y - p) ** 2)

                saved = self.results[
                    self.results["model"] == model
                ].iloc[0]

                self.assertAlmostEqual(
                    log_loss,
                    saved["log_loss"],
                    places=10
                )

                self.assertAlmostEqual(
                    brier,
                    saved["brier_score"],
                    places=10
                )

    def test_saved_goal_errors(self):

        aggregated = self.predictions.groupby([
            "shooter_player_id",
            "season"
        ])[["goal"] + MODELS].sum()

        for model in MODELS:

            with self.subTest(model=model):

                errors = (
                    aggregated["goal"]
                    - aggregated[model]
                )

                mae = errors.abs().mean()

                rmse = np.sqrt(
                    (errors ** 2).mean()
                )

                saved = self.results[
                    self.results["model"] == model
                ].iloc[0]

                self.assertAlmostEqual(
                    mae,
                    saved["mae"],
                    places=10
                )

                self.assertAlmostEqual(
                    rmse,
                    saved["rmse"],
                    places=10
                )

    # --------------------------------------------------
    # Bayesian posterior integrity
    # --------------------------------------------------

    def test_posterior_finite(self):

        self.assertTrue(
            np.isfinite(
                self.states["finishing_effect"]
            ).all()
        )

    def test_posterior_uncertainty(self):

        sd = self.states["posterior_sd"]

        self.assertTrue(
            np.isfinite(sd).all()
        )

        self.assertTrue(
            (sd >= 0).all()
        )

    def test_odds_multipliers(self):

        np.testing.assert_allclose(
            self.states["odds_multiplier"],
            np.exp(
                self.states["finishing_effect"]
            )
        )

    def test_unique_posterior_states(self):

        self.assertFalse(
            self.states.duplicated([
                "shooter_player_id",
                "day",
                "model"
            ]).any()
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)