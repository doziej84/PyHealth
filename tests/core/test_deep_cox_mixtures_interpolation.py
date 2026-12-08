"""Deterministic checks for DCM cumulative baseline interpolation."""

import copy
import io
import unittest

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from pyhealth.models import DeepCoxMixtures


def model_with_knots(interpolation="pchip"):
    """One component with a flat interval and unequal event spacing."""
    model = DeepCoxMixtures(
        None,
        input_dim=1,
        num_components=1,
        hidden_dims=(),
        baseline_interpolation=interpolation,
    )
    with torch.no_grad():
        model.risk.weight.zero_()
    model._set_baselines(
        [
            (
                torch.tensor([1.0, 2.0, 4.0, 5.0], dtype=torch.float64),
                torch.tensor([0.2, 0.2, 0.6, 1.0], dtype=torch.float64),
            )
        ]
    )
    return model


class TestBaselineInterpolation(unittest.TestCase):
    def test_default_equals_explicit_linear(self):
        model = model_with_knots("linear")
        default = DeepCoxMixtures(None, input_dim=1, num_components=1, hidden_dims=())
        default.load_state_dict(model.state_dict())
        self.assertEqual(default.baseline_interpolation, "linear")
        query = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 6.0])
        for actual, expected in zip(
            default._baseline_at(query), model._baseline_at(query)
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        cumulative, rate = default._baseline_at(
            torch.tensor([0.0, 0.5, 1.5, 3.0, 5.0, 6.0])
        )
        torch.testing.assert_close(
            cumulative[:, 0],
            torch.tensor([0.0, 0.1, 0.2, 0.4, 1.0, 1.0], dtype=torch.float64),
        )
        torch.testing.assert_close(
            rate[:, 0],
            torch.tensor([0.2, 0.2, 0.0, 0.2, 0.4, 0.0], dtype=torch.float64),
        )

    def test_pchip_matches_scipy_knots_derivative_and_boundaries(self):
        model = model_with_knots()
        query = torch.linspace(0, 5, 201, dtype=torch.float64)
        reference = PchipInterpolator([0, 1, 2, 4, 5], [0, 0.2, 0.2, 0.6, 1])
        cumulative, rate = model._baseline_at(query)
        np.testing.assert_allclose(cumulative[:, 0], reference(query), atol=1e-14)
        np.testing.assert_allclose(
            rate[:, 0], reference.derivative()(query), atol=1e-14
        )
        at_knots, _ = model._baseline_at(torch.tensor([0.0, 1.0, 2.0, 4.0, 5.0]))
        torch.testing.assert_close(
            at_knots[:, 0], torch.tensor([0.0, 0.2, 0.2, 0.6, 1.0], dtype=torch.float64)
        )
        self.assertTrue(torch.all(cumulative[1:] >= cumulative[:-1]))
        self.assertTrue(torch.all(rate >= 0))
        tail, tail_rate = model._baseline_at(torch.tensor([5.001, 1e10]))
        torch.testing.assert_close(tail, torch.ones_like(tail))
        torch.testing.assert_close(tail_rate, torch.zeros_like(tail_rate))
        survival = model.predict_survival(
            torch.zeros(2, 1), torch.cat((query, torch.tensor([1e10])))
        )
        self.assertTrue(torch.all((survival >= 0) & (survival <= 1)))
        self.assertTrue(torch.all(survival[:, 1:] <= survival[:, :-1]))
        torch.testing.assert_close(survival[:, 0], torch.ones(2))

    def test_flat_one_event_and_empty_components(self):
        model = DeepCoxMixtures(
            None,
            input_dim=1,
            num_components=3,
            hidden_dims=(),
            baseline_interpolation="pchip",
        )
        model._set_baselines(
            [
                (torch.tensor([]), torch.tensor([])),
                (torch.tensor([2.0]), torch.tensor([0.4])),
                (torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.0])),
            ]
        )
        cumulative, rate = model._baseline_at(torch.tensor([0.0, 1.0, 2.0, 3.0]))
        torch.testing.assert_close(
            cumulative[:, [0, 2]], torch.zeros(4, 2, dtype=torch.float64)
        )
        torch.testing.assert_close(
            rate[:, [0, 2]], torch.zeros(4, 2, dtype=torch.float64)
        )
        torch.testing.assert_close(
            cumulative[:, 1],
            torch.tensor([0.0, 0.2, 0.4, 0.4], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-8,
        )
        torch.testing.assert_close(
            rate[:, 1],
            torch.tensor([0.2, 0.2, 0.2, 0.0], dtype=torch.float64),
            rtol=1e-6,
            atol=1e-8,
        )
        empty, empty_rate = model._baseline_at(torch.zeros(0))
        self.assertEqual(empty.shape, (0, 3))
        self.assertEqual(empty_rate.shape, (0, 3))

    def test_invalid_option_and_malformed_pchip_knots(self):
        for value in ("cubic", "PCHIP", None, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DeepCoxMixtures(None, input_dim=1, baseline_interpolation=value)
        model = model_with_knots()
        for times, hazards in [
            ([1.0, 1.0], [0.1, 0.2]),
            ([0.0], [0.1]),
            ([1.0, 2.0], [0.2, 0.1]),
            ([1.0], [-0.1]),
            ([1.0], [float("nan")]),
        ]:
            with (
                self.subTest(times=times, hazards=hazards),
                self.assertRaises(ValueError),
            ):
                model._set_baselines([(torch.tensor(times), torch.tensor(hazards))])

    def test_checkpoint_restores_option_and_rebuilds_coefficients(self):
        for interpolation in ("linear", "pchip"):
            with self.subTest(interpolation=interpolation):
                model = model_with_knots(interpolation)
                stream = io.BytesIO()
                torch.save(model.state_dict(), stream)
                stream.seek(0)
                restored = DeepCoxMixtures(
                    None, input_dim=1, num_components=1, hidden_dims=()
                )
                restored.load_state_dict(torch.load(stream, weights_only=True))
                self.assertEqual(restored.baseline_interpolation, interpolation)
                self.assertEqual(
                    set(model.get_extra_state()),
                    {
                        "knots",
                        "cumulative_hazard",
                        "time_grid",
                        "baseline_interpolation",
                    },
                )
                x, times = torch.ones(2, 1), [0.0, 0.5, 1.5, 3.0, 8.0]
                torch.testing.assert_close(
                    restored.predict_survival(x, times),
                    model.predict_survival(x, times),
                    rtol=0,
                    atol=0,
                )
                restored.float()
                self.assertEqual(restored._knots.dtype, torch.float64)
                if interpolation == "pchip":
                    self.assertEqual(restored._pchip_coefficients.dtype, torch.float64)

    def test_old_checkpoint_uses_linear_even_in_pchip_constructor(self):
        model = model_with_knots("linear")
        state = copy.deepcopy(model.state_dict())
        del state["_extra_state"]["baseline_interpolation"]
        restored = model_with_knots("pchip")
        restored.load_state_dict(state)
        self.assertEqual(restored.baseline_interpolation, "linear")
        torch.testing.assert_close(
            restored.predict_survival([[0.0]], [1.5, 3.0]),
            model.predict_survival([[0.0]], [1.5, 3.0]),
        )
        with self.assertRaises(ValueError):
            restored.set_extra_state(
                {**model.get_extra_state(), "baseline_interpolation": "bad"}
            )

    def test_e_step_uses_cubic_derivative(self):
        model = model_with_knots()
        times = torch.tensor([0.5, 1.5, 3.0, 9.0])
        cumulative, rate = model._baseline_at(times)
        risk = torch.zeros(4, 1)
        actual = model._component_log_likelihood(risk, times, torch.ones(4))
        expected = (rate.log() - cumulative).clamp_min(np.log(1e-10))
        torch.testing.assert_close(actual, expected)
        linear = model_with_knots("linear")
        self.assertFalse(
            torch.allclose(
                actual, linear._component_log_likelihood(risk, times, torch.ones(4))
            )
        )

    def test_zero_endpoint_derivative_uses_existing_likelihood_floor(self):
        model = model_with_knots()
        model._set_baselines([(torch.tensor([1.0, 10.0]), torch.tensor([1.0, 2.0]))])
        cumulative, rate = model._baseline_at(torch.tensor([10.0, 11.0]))
        torch.testing.assert_close(
            cumulative, torch.full((2, 1), 2.0, dtype=torch.float64)
        )
        torch.testing.assert_close(rate, torch.zeros_like(rate))
        likelihood = model._component_log_likelihood(
            torch.zeros(2, 1), torch.tensor([10.0, 11.0]), torch.ones(2)
        )
        torch.testing.assert_close(
            likelihood, torch.full_like(likelihood, np.log(1e-10))
        )
        before = model._pchip_coefficients.clone()
        model.half().float()
        torch.testing.assert_close(model._pchip_coefficients, before, rtol=0, atol=0)

    def test_fit_with_ties_and_all_censored_for_both_options(self):
        for interpolation in ("linear", "pchip"):
            for all_censored in (False, True):
                with self.subTest(interpolation=interpolation, censored=all_censored):
                    torch.manual_seed(0)
                    model = DeepCoxMixtures(
                        None,
                        input_dim=1,
                        num_components=2,
                        hidden_dims=(2,),
                        time_grid=[0.0, 1.0, 4.0],
                        baseline_interpolation=interpolation,
                    )
                    x = torch.tensor([[0.0], [1.0], [-1.0], [0.5], [2.0]])
                    t = torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0])
                    e = (
                        torch.zeros(5)
                        if all_censored
                        else torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0])
                    )
                    history = model.fit(
                        (x, t, e), (x, t, e), epochs=1, batch_size=3, seed=2
                    )
                    self.assertTrue(np.isfinite(history["val_nll"]).all())
                    out = model(features=x, duration=t, event=e)
                    self.assertTrue(torch.isfinite(out["loss"]))
                    self.assertTrue(torch.isfinite(out["posterior"]).all())
                    self.assertEqual(out["y_prob"].shape, (5, 3))
                    if all_censored:
                        torch.testing.assert_close(out["y_prob"], torch.ones(5, 3))
