"""Hand-computable fold summaries and leakage checks for the DCM example."""

import argparse
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples import support2_survival_deep_cox_mixtures as example


def record(fold, value, **config):
    """One long-form metric result."""
    return {
        "K": 3,
        "baseline_interpolation": "linear",
        "extra_censoring_pp": 0.0,
        "group": "overall",
        "horizon": 14.0,
        "metric": "ctd",
        "fold": fold,
        "value": value,
        **config,
    }


class TestFoldUncertainty(unittest.TestCase):
    def test_hand_computed_mean_sample_sd_and_se(self):
        summary = example.summarize_folds(
            [record(i, v) for i, v in enumerate([1.0, 2.0, 3.0])], [0, 1, 2]
        )[0]
        self.assertEqual(summary["mean"], 2.0)
        self.assertEqual(summary["std"], 1.0)
        self.assertAlmostEqual(summary["fold_se"], 1 / np.sqrt(3))
        self.assertEqual(summary["n_folds"], 3)

    def test_invalid_missing_and_one_valid_fold(self):
        rows = [record(0, 2.0), record(1, np.nan), record(2, np.inf), record(3, None)]
        summary = example.summarize_folds(rows, [0, 1, 2, 3, 4])[0]
        self.assertEqual(summary["n_folds"], 1)
        self.assertEqual(summary["n_invalid_folds"], 3)
        self.assertEqual(summary["n_missing_folds"], 1)
        self.assertEqual(summary["n_total_folds"], 5)
        self.assertEqual(summary["mean"], 2.0)
        self.assertIsNone(summary["std"])
        self.assertIsNone(summary["fold_se"])
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)
        none_valid = example.summarize_folds([record(0, -np.inf)], [0])[0]
        self.assertIsNone(none_valid["mean"])

    def test_every_grouping_dimension_kept_separate(self):
        variations = [
            {"K": 1},
            {"baseline_interpolation": "pchip"},
            {"extra_censoring_pp": 10.0},
            {"group": "non-White"},
            {"horizon": 252.0},
            {"metric": "brier"},
        ]
        rows = [record(0, 1.0), record(1, 3.0)]
        rows += [record(0, 10.0 + i, **config) for i, config in enumerate(variations)]
        summary = example.summarize_folds(rows, [0, 1])
        self.assertEqual(len(summary), 7)
        self.assertEqual(summary[0]["mean"], 2.0)
        self.assertTrue(all(s["n_folds"] == 1 for s in summary[1:]))

    def test_duplicate_unrequested_and_duplicate_expected_folds_rejected(self):
        for rows, expected in [
            ([record(0, 1.0), record(0, 2.0)], [0]),
            ([record(1, 1.0)], [0]),
            ([], [0, 0]),
            ([], []),
        ]:
            with (
                self.subTest(rows=rows, expected=expected),
                self.assertRaises(ValueError),
            ):
                example.summarize_folds(rows, expected)


class TestFoldEvaluation(unittest.TestCase):
    def test_metric_estimator_and_train_only_censoring(self):
        # Fold 0 tests rows 0:3; row 6 is validation and must not enter IPCW.
        data = {
            "t": np.array([1.0, 3.0, 5.0, 1.0, 4.0, 6.0, 100.0]),
            "e": np.ones(7),
            "folds": np.array([0, 0, 0, 1, 1, 1, 1]),
        }
        training = {0: {"train_mask": np.array([False] * 3 + [True] * 3 + [False])}}
        surv = np.full((7, 1), np.nan)
        surv[:3, 0] = [0.2, 0.6, 0.8]
        with patch.object(example, "HORIZONS", (2.0,)):
            aggregates, rows = example.evaluate(surv, data, np.ones(7, bool), training)
        by_metric = {r["metric"]: r for r in rows}
        # With no censoring, Brier is the mean squared survival residual.
        self.assertAlmostEqual(
            by_metric["brier"]["value"], (0.2**2 + 0.4**2 + 0.2**2) / 3
        )
        self.assertEqual(by_metric["ctd"]["value"], 1.0)
        self.assertEqual(by_metric["auc"]["value"], 1.0)
        self.assertTrue(all(r["n_censoring_train"] == 3 for r in rows))
        self.assertEqual(aggregates["ece@2"], by_metric["ece"]["value"])

    def test_empty_subgroup_is_explicitly_invalid(self):
        data = {"t": np.array([1.0, 2.0]), "e": np.ones(2), "folds": np.array([0, 1])}
        training = {0: {"train_mask": np.array([False, True])}}
        with patch.object(example, "HORIZONS", (1.0,)):
            aggregates, rows = example.evaluate(
                np.ones((2, 1)), data, np.zeros(2, bool), training
            )
        self.assertTrue(all(r["value"] is None and r["invalid_reason"] for r in rows))
        self.assertTrue(all(v is None for v in aggregates.values()))

    def test_metric_support_failure_is_not_zero(self):
        data = {
            "t": np.array([1.0, 2.0, 3.0, 4.0]),
            "e": np.ones(4),
            "folds": np.array([0, 0, 1, 1]),
        }
        training = {0: {"train_mask": data["folds"] == 1}}
        with patch.object(example, "HORIZONS", (100.0,)):
            _, rows = example.evaluate(
                np.full((4, 1), 0.5), data, np.ones(4, bool), training
            )
        brier = next(row for row in rows if row["metric"] == "brier")
        self.assertIsNone(brier["value"])
        self.assertIn("follow-up", brier["invalid_reason"])

    def test_smoke_fold_leaves_other_predictions_missing_and_matches_splits(self):
        # Exercises the native fit path on 10 synthetic patients, no downloads.
        data = {
            "x": np.arange(20).reshape(10, 2).astype(float),
            "t": np.arange(1.0, 11.0),
            "e": np.ones(10),
            "folds": np.arange(10) % 5,
        }
        args = argparse.Namespace(folds=1, seed=0, epochs=1)
        diagnostics = []
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for option in ("linear", "pchip"):
                details = {}
                predictions = example.cross_validate(
                    data, 2, (2,), args, 0.0, option, details
                )
                self.assertTrue(np.isnan(predictions[data["folds"] != 0]).all())
                self.assertTrue(np.isfinite(predictions[data["folds"] == 0]).all())
                diagnostics.append(details[0]["split_sha256"])
        finally:
            torch.set_num_threads(previous_threads)
        self.assertEqual(diagnostics[0], diagnostics[1])
