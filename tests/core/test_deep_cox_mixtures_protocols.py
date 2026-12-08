"""Matching and task-reuse checks for the optional SUPPORT2 protocol study."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from examples import support2_survival_deep_cox_mixtures as example


def arrays(ids, width):
    """Anonymous source IDs with labels and metadata determined by identity."""
    ids = np.asarray(ids, dtype=np.int64)
    return {
        "patient_ids": ids,
        "x": np.repeat(ids[:, None], width, axis=1).astype(float),
        "t": ids.astype(float) + 1,
        "e": (ids % 2).astype(float),
        "race": np.where(ids % 2, "white", "black"),
        "folds": (ids - 1) % 5,
    }


class TestProtocolMatching(unittest.TestCase):
    def test_numeric_id_join_and_full_cohort_remain_separate(self):
        dcm, deep = arrays([30, 2, 10, 40], 44), arrays([10, 30, 2], 27)
        before = copy.deepcopy(dcm)
        experiments = example.prepare_protocol_comparison(dcm, deep, include_full=True)
        self.assertEqual(
            [(p, c) for p, c, _ in experiments],
            [("dcm", "matched"), ("deepsurv", "matched"), ("dcm", "full")],
        )
        for _, _, data in experiments[:2]:
            np.testing.assert_array_equal(data["patient_ids"], [2, 10, 30])
            np.testing.assert_array_equal(data["t"], [3, 11, 31])
            np.testing.assert_array_equal(data["folds"], [1, 4, 4])
            np.testing.assert_array_equal(data["x"][:, 0], [2, 10, 30])
        self.assertEqual(experiments[0][2]["x"].shape, (3, 44))
        self.assertEqual(experiments[1][2]["x"].shape, (3, 27))
        np.testing.assert_array_equal(experiments[2][2]["patient_ids"], [2, 10, 30, 40])
        for key in before:
            np.testing.assert_array_equal(dcm[key], before[key])
        self.assertEqual(len(example.prepare_protocol_comparison(dcm, deep)), 2)

    def test_duplicates_and_empty_intersection_rejected(self):
        for dcm, deep, message in [
            (arrays([1, 1], 44), arrays([1, 2], 27), "duplicate"),
            (arrays([1, 2], 44), arrays([1, 1], 27), "duplicate"),
            (arrays([1, 2], 44), arrays([3, 4], 27), "shared"),
        ]:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                example.prepare_protocol_comparison(dcm, deep)

    def test_mismatched_outcomes_and_demographics_rejected(self):
        for key in ("t", "e", "race", "folds"):
            dcm, deep = arrays([3, 1, 2], 44), arrays([2, 3, 1], 27)
            if key == "race":
                deep[key][0] = "white"
            elif key == "e":
                deep[key][0] = 1 - deep[key][0]
            else:
                deep[key][0] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                example.prepare_protocol_comparison(dcm, deep)

    def test_misaligned_arrays_or_invalid_source_ids_rejected(self):
        for key, value in (
            ("x", np.zeros((1, 44))),
            ("patient_ids", np.array([0, 2])),
            ("patient_ids", np.array([1.5, 2.5])),
        ):
            data = arrays([1, 2], 44)
            data[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                example.prepare_protocol_comparison(data, arrays([1, 2], 27))

    def test_split_fingerprints_identify_patients(self):
        first, second = example.prepare_protocol_comparison(
            arrays(list(range(20, 0, -1)), 44), arrays(list(range(1, 21)), 27)
        )
        splits = example._split_masks(first[2]["folds"], 5)
        for fold, masks in splits.items():
            self.assertTrue(
                np.all(sum(mask.astype(int) for mask in masks.values()) == 1)
            )
            for name, mask in masks.items():
                a = first[2]["patient_ids"][mask]
                b = second[2]["patient_ids"][mask]
                self.assertEqual(example._patient_hash(a), example._patient_hash(b))
                if name == "test":
                    self.assertTrue(np.all((a - 1) % 5 == fold))
        self.assertEqual(
            example._patient_hash(np.array([3, 1, 2])),
            example._patient_hash(np.array([1, 2, 3])),
        )
        self.assertNotEqual(
            example._patient_hash(np.array([1, 2])),
            example._patient_hash(np.array([6, 7])),
        )

    def test_shared_masks_cannot_include_test_patients_in_training(self):
        data = arrays(list(range(1, 11)), 2)
        masks = example._split_masks(data["folds"], 1)
        masks[0]["train"][0] = True
        args = SimpleNamespace(folds=1, seed=0, epochs=1)
        with self.assertRaisesRegex(ValueError, "leakage"):
            example.cross_validate(data, 1, (), args, 0, splits=masks)

    def test_standardization_uses_training_statistics_only(self):
        features = np.array([[0.0, 1.0], [2.0, 3.0], [100.0, np.nan]])
        actual = example.standardize(features, np.array([True, True, False]))
        np.testing.assert_allclose(actual, [[-1.0, -1.0], [1.0, 1.0], [99.0, 0.0]])

    def test_summary_does_not_pool_protocols_cohorts_or_seeds(self):
        records = []
        for protocol, cohort, seed, score in (
            ("dcm", "matched", 0, 1.0),
            ("deepsurv", "matched", 0, 10.0),
            ("dcm", "full", 0, 100.0),
            ("dcm", "matched", 1, 1000.0),
        ):
            for fold in (0, 1):
                records.append(
                    {
                        "K": 3,
                        "baseline_interpolation": "linear",
                        "extra_censoring_pp": 0.0,
                        "group": "overall",
                        "horizon": 252.0,
                        "metric": "brier",
                        "fold": fold,
                        "value": score + 2 * fold,
                        "protocol": protocol,
                        "cohort": cohort,
                        "seed": seed,
                    }
                )
        summary = example.summarize_folds(records, [0, 1])
        self.assertEqual([row["mean"] for row in summary], [2.0, 11.0, 101.0, 1001.0])
        self.assertTrue(all(row["n_folds"] == 2 for row in summary))
        # Earlier aggregate files without protocol/seed fields remain usable.
        legacy = [
            {
                key: value
                for key, value in row.items()
                if key not in ("protocol", "cohort", "seed")
            }
            for row in records[:2]
        ]
        self.assertNotIn("protocol", example.summarize_folds(legacy, [0, 1])[0])


class TestExistingProtocolTasks(unittest.TestCase):
    def test_loader_reuses_tasks_and_preserves_days_ids_and_race(self):
        # The dataset adapter is stubbed; encoding and complete-case filtering
        # run through the real existing tasks, with no new task implementation.
        from pyhealth.tasks.survival_time_to_event_support2_dcm import (
            SUPPORT2_DCM_NUMERIC,
        )

        patients = []
        for source_id, race in ((20, "white"), (2, ""), (10, "other"), (30, "black")):
            row = {name: "1" for name in SUPPORT2_DCM_NUMERIC}
            row.update(
                {
                    "sex": "male",
                    "num.co": "2",
                    "race": race,
                    "diabetes": "0",
                    "dementia": "0",
                    "ca": "no",
                    "income": "under $11k",
                    "dzgroup": "CHF",
                    "dzclass": "COPD/CHF/Cirrhosis",
                    "d.time": "365",
                    "death": "1",
                }
            )
            if source_id == 30:
                row["crea"] = ""  # excluded only by the complete-case task
            patient = SimpleNamespace(patient_id=str(source_id))
            patient.get_events = lambda table, row=row: [SimpleNamespace(attr_dict=row)]
            patients.append(patient)

        class Dataset:
            def set_task(self, task, num_workers):
                return [
                    {
                        **sample,
                        **{
                            key: torch.tensor(sample[key], dtype=torch.float32)
                            for key in ("features", "duration", "event")
                        },
                    }
                    for patient in patients
                    for sample in task(patient)
                ]

        with patch("pyhealth.datasets.Support2Dataset", return_value=Dataset()):
            dcm = example.load_support2("unused", protocol="dcm")
            deep = example.load_support2("unused", protocol="deepsurv")
            with self.assertRaisesRegex(ValueError, "protocol"):
                example.load_support2("unused", protocol="invalid")
        self.assertEqual(dcm["x"].shape, (4, 44))
        self.assertEqual(deep["x"].shape, (3, 27))
        np.testing.assert_array_equal(deep["patient_ids"], [2, 10, 20])
        np.testing.assert_array_equal(deep["race"], ["missing", "other", "white"])
        np.testing.assert_array_equal(deep["t"], [365.0, 365.0, 365.0])
        paired = example.prepare_protocol_comparison(dcm, deep)
        np.testing.assert_array_equal(paired[0][2]["race"], paired[1][2]["race"])
