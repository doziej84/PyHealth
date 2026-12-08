"""SUPPORT2 survival with Deep Cox Mixtures: mixture-size ablation.

Contributor: Xinyi Liu (NetID: liu323)
Paper: Nagpal, Yadlowsky, Rostamzadeh and Heller. Deep Cox Mixtures for
Survival Regression. MLHC 2021. https://proceedings.mlr.press/v149/nagpal21a.html

Pipeline
--------
``Support2Dataset`` -> ``SurvivalTimeToEventSupport2DCM`` (9,105 patients, 44
features) -> mean imputation and standardization fit on training patients ->
``DeepCoxMixtures.fit`` (Monte Carlo EM) -> survival at the paper's horizons
(14, 58 and 252 days: the 25th/50th/75th event-time quantiles) -> the paper's
metrics: KM-adjusted expected calibration error (ECE, 20 equal-frequency bins,
out-of-fold predictions pooled), IPCW Brier score, IPCW time-dependent
concordance (Ctd, truncated at the horizon) and cumulative/dynamic AUC, the
last three averaged over valid folds with censoring weights from fitted
training patients in the same subgroup (validation patients excluded).

Protocol: the paper's 5 outer folds (row order, ``fold = (sno - 1) % 5``); in
each, a random 15% of the training patients is used for early stopping. The
model uses the paper's settings (Adam, learning rate 1e-3, batch size 128, up
to 50 epochs, SELU encoder without bias). Validation and test patients are
never used to fit preprocessing, baselines or weights.

Ablation
--------
The number of latent groups ``K`` is varied with everything else fixed
(encoder ``[100, 100]``, same folds, seed and splits). ``K = 1`` is a neural
Cox model with a Breslow baseline, so the comparison isolates the mixture.
``--train-censoring`` adds the project's extension: extra independent
exponential censoring of the *training* patients only (validation and test
unchanged), with the rate solved so that the training censoring rate rises by
the given number of percentage points.

Usage
-----
The paper's metrics use scikit-survival (``pip install scikit-survival``),
which this example needs in both modes.

Synthetic data (a two-group population with crossing survival curves, so a
mixture should help; under a minute on a CPU)::

    python examples/support2_survival_deep_cox_mixtures.py --synthetic

SUPPORT2 (``root`` holds ``support2.csv`` with an ``sno`` column; the UCI file
https://archive.ics.uci.edu/dataset/880/support2 calls it ``id``)::

    python examples/support2_survival_deep_cox_mixtures.py --root data/support2
    python examples/support2_survival_deep_cox_mixtures.py --root data/support2 \
        --components 1,3 --train-censoring 0,10,20,30

Interpolation ablation and uncertainty
-------------------------------------
Train linear and PCHIP separately with ``--components 3
--baseline-interpolation linear pchip``: their hazard rates affect the E-step
and early stopping. Patient folds, validation splits, seeds and settings match.
Use ``python -m examples.support2_survival_deep_cox_mixtures`` from the intended
checkout to avoid importing another editable installation. Give ``--cache-dir``
and ``--output`` paths in controlled local storage outside Git.

Use ``--folds 1 --epochs 1`` for a smoke test, not research evidence. Unrun
folds remain NaN in memory and are excluded from pooled scoring. The original
aggregate JSON list is retained with an added ``baseline_interpolation`` field
and a White subgroup. Companion ``*_folds.json`` stores individual metrics,
``*_uncertainty.json`` stores mean, sample SD (ddof=1), descriptive SD/sqrt(n)
and valid/invalid/missing fold counts; ``*_run.json`` records configuration,
runtime, split hashes, versions, source hashes and likelihood-floor counts.
Only aggregate outputs are saved; no patient-level predictions or identifiers.
Invalid metrics are JSON null with reasons; SD/SE are null with fewer than two
valid folds. Summaries never pool horizons or subgroups. CV training sets
overlap, so fold SE is not an independent-fold confidence interval or bootstrap.

Pooled ECE is distinct from mean fold ECE. This example retains its original
KM calibration bins (inclusive boundaries, which may overlap at ties), IPCW
Brier, horizon-truncated IPCW concordance using risk ``1-S(h)``, and dynamic
AUC; these do not establish an exact replication of the paper. Empty ECE bins
now contribute zero rather than NaN. IPCW excludes test follow-up beyond the
training subgroup's maximum and reports exclusions. Unlike the earlier
example, censoring estimation excludes validation; original training outcomes
are used to match the unchanged test censoring regime in extra-censoring runs.
Historical result tables were removed because that correction changes scores.

Existing-task protocol comparison
---------------------------------
Add ``--compare-protocols`` to reuse the existing 27-feature
``SurvivalTimeToEventSupport2`` task alongside the 44-feature DCM task. Match
original numeric patient IDs and reuse identical train/validation/test patients
for both tasks and interpolation options. Each task retains its existing
covariates, category encoding and missingness policy. Imputation and scaling
are fit on training patients only. This compares the combined input protocols;
it does not isolate feature count or reproduce the DeepSurv model or paper.
Equal seeds do not imply equal initial weights across different input widths.

Use ``--full-cohort-sensitivity`` to additionally run the 44-feature task on
all its patients, reported as a separate cohort. For example::

    python -m examples.support2_survival_deep_cox_mixtures --root data/support2 \
        --components 3 --baseline-interpolation linear pchip \
        --compare-protocols --full-cohort-sensitivity

All output rows identify protocol, cohort and seed. Summaries keep these
settings and the cohort fingerprint separate; patient identifiers are not saved.
"""

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pyhealth.models import DeepCoxMixtures

HORIZONS = (14.0, 58.0, 252.0)
SUMMARY_KEYS = (
    "K",
    "baseline_interpolation",
    "extra_censoring_pp",
    "group",
    "horizon",
    "metric",
)


def load_support2(
    root: str, cache_dir: str | None = None, protocol: str = "dcm"
) -> dict[str, np.ndarray]:
    """Load SUPPORT2 through its existing dataset and selected survival task.

    Args:
        root: Folder containing ``support2.csv``.
        cache_dir: Controlled local storage for processed task data.
        protocol: ``"dcm"`` for the existing 44-feature task, or ``"deepsurv"``
            for the existing 27-feature complete-case task. Both retain days
            without a time offset and leave preprocessing to each train fold.

    Returns:
        Raw features (NaN where missing), durations, events, race and the
        paper's outer fold and original numeric patient IDs, in ``sno`` order.
        IDs remain in memory. For the 27-feature task, race metadata is decoded
        from its declared one-hot columns solely for subgroup evaluation.
    """
    from pyhealth.datasets import Support2Dataset
    from pyhealth.tasks import (
        SurvivalTimeToEventSupport2,
        SurvivalTimeToEventSupport2DCM,
    )
    from pyhealth.tasks.survival_time_to_event import (
        SUPPORT2_CATEGORIES,
        SUPPORT2_FEATURES,
    )

    tasks = {
        "dcm": SurvivalTimeToEventSupport2DCM,
        "deepsurv": SurvivalTimeToEventSupport2,
    }
    if protocol not in tasks:
        raise ValueError("protocol must be 'dcm' or 'deepsurv'")

    dataset = Support2Dataset(root=root, tables=["support2"], cache_dir=cache_dir)
    samples = dataset.set_task(tasks[protocol](), num_workers=1)
    rows = sorted(
        (samples[i] for i in range(len(samples))), key=lambda s: int(s["patient_id"])
    )
    sno = np.array([int(s["patient_id"]) for s in rows])
    features = torch.stack([s["features"] for s in rows]).double().numpy()
    if protocol == "dcm":
        race = np.array([s["race"] for s in rows])
    else:
        levels = dict(SUPPORT2_CATEGORIES)["race"]
        race = np.full(len(rows), levels[0], dtype="<U16")
        for level in levels[1:]:
            race[features[:, SUPPORT2_FEATURES.index(f"race={level}")] == 1] = level
    return {
        "x": features,
        "t": torch.cat([s["duration"] for s in rows]).double().numpy(),
        "e": torch.cat([s["event"] for s in rows]).double().numpy(),
        "race": race,
        "folds": (sno - 1) % 5,
        "patient_ids": sno,
    }


def prepare_protocol_comparison(
    dcm_data: dict[str, np.ndarray],
    deepsurv_data: dict[str, np.ndarray],
    include_full: bool = False,
) -> list[tuple[str, str, dict[str, np.ndarray]]]:
    """Align existing protocol outputs on identical source patients.

    Args:
        dcm_data: The 44-feature task's arrays, with original patient_ids.
        deepsurv_data: The 27-feature task's arrays, with original patient_ids.
        include_full: Also return the unfiltered DCM cohort as a separately
            labeled sensitivity analysis. Its patients and splits differ.

    Returns:
        ``(protocol, cohort, arrays)`` experiments, with both matched arrays
        sorted by numeric ID. Matching changes cohort membership, not feature
        encoding. Source-ID folds and labels must agree exactly. No patient
        identifiers are written to output artifacts.

    Raises:
        ValueError: For duplicate IDs, empty intersection, inconsistent row
            counts, labels, race or source-ID fold assignments.
    """
    for data in (dcm_data, deepsurv_data):
        ids = np.asarray(data["patient_ids"])
        if ids.ndim != 1 or any(len(value) != len(ids) for value in data.values()):
            raise ValueError("protocol arrays must have aligned patient rows")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate patient IDs in protocol data")
        if not np.issubdtype(ids.dtype, np.integer) or (ids < 1).any():
            raise ValueError("patient IDs must be positive source integers")
        if not np.array_equal(data["folds"], (ids - 1) % 5):
            raise ValueError("folds must retain the source-ID fold assignment")
    shared, dcm_index, deepsurv_index = np.intersect1d(
        dcm_data["patient_ids"], deepsurv_data["patient_ids"], return_indices=True
    )
    if not len(shared):
        raise ValueError("protocols have no shared patients")
    dcm = {key: value[dcm_index] for key, value in dcm_data.items()}
    deepsurv = {key: value[deepsurv_index] for key, value in deepsurv_data.items()}
    for key in ("t", "e", "race", "folds"):
        if not np.array_equal(dcm[key], deepsurv[key]):
            raise ValueError(f"matched protocols disagree on {key}")
    experiments = [("dcm", "matched", dcm), ("deepsurv", "matched", deepsurv)]
    if include_full:
        order = np.argsort(dcm_data["patient_ids"])
        experiments.append(
            ("dcm", "full", {key: value[order] for key, value in dcm_data.items()})
        )
    return experiments


def _patient_hash(patient_ids: np.ndarray) -> str:
    """Fingerprint a patient set without exporting its identifiers."""
    ids = np.sort(np.asarray(patient_ids, dtype=np.int64)).astype("<i8")
    return hashlib.sha256(ids.tobytes()).hexdigest()


def _split_masks(folds: np.ndarray, count: int) -> dict[int, dict[str, np.ndarray]]:
    """Construct fixed outer folds and 15% inner validation masks once."""
    splits = {}
    for f in range(count):
        outer = np.flatnonzero(folds != f)
        rng = np.random.default_rng(10_000 + f)
        val = np.zeros(len(folds), bool)
        val[rng.choice(outer, size=int(0.15 * len(outer)), replace=False)] = True
        splits[f] = {
            "train": (folds != f) & ~val,
            "validation": val,
            "test": folds == f,
        }
    return splits


def synthetic(n: int = 3000, seed: int = 0) -> dict[str, np.ndarray]:
    """Two latent groups with crossing survival curves (non-PH overall).

    Args:
        n: Number of patients.
        seed: Random seed.

    Returns:
        The same fields as :func:`load_support2`, times in arbitrary units.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    early = x[:, 0] > 0
    shape = np.where(early, 0.5, 3.0)
    scale = np.where(early, 60.0, 200.0)
    t_event = scale * (-np.log(rng.uniform(size=n)) / np.exp(0.7 * x[:, 1])) ** (
        1 / shape
    )
    t_cens = rng.exponential(300.0, size=n)
    return {
        "x": x,
        "t": np.minimum(t_event, t_cens) + 1e-3,
        "e": (t_event <= t_cens).astype(float),
        "race": np.where(x[:, 2] > 1, "other", "white"),
        "folds": np.arange(n) % 5,
        "patient_ids": np.arange(1, n + 1),
    }


def standardize(x: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Mean-impute then standardize, with statistics from ``fit`` rows only.

    Args:
        x: Raw features, NaN where missing.
        fit: Boolean mask of the rows used to estimate the statistics.

    Returns:
        Float32 features with no NaN.
    """
    mean = np.nanmean(x[fit], axis=0)
    x = np.where(np.isnan(x), mean, x)
    scale = x[fit].std(axis=0)
    scale[scale == 0] = 1.0
    return ((x - mean) / scale).astype(np.float32)


def extra_censoring(
    t: np.ndarray, e: np.ndarray, points: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Add independent exponential censoring to raise censoring by ``points``.

    The rate solves ``mean(e * exp(-rate * t)) = 1 - (base + points / 100)``.

    Args:
        t: Training durations.
        e: Training event indicators.
        points: Extra censoring in percentage points (0 returns the input).
        rng: Random generator for the censoring times.

    Returns:
        ``(t', e')`` with ``t' = min(t, C)`` and ``e' = e * 1[t <= C]``.

    Raises:
        ValueError: If ``points`` is negative or would censor every event.
    """
    if points == 0:
        return t, e
    if not 0 < points < 100.0 * e.mean():
        raise ValueError(
            f"extra censoring must be in (0, {100 * e.mean():.1f}) points here"
        )
    target = 1.0 - (1.0 - e.mean() + points / 100.0)
    lo, hi = 0.0, 1.0
    while np.mean(e * np.exp(-hi * t)) > target:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(e * np.exp(-mid * t)) > target else (lo, mid)
    c = rng.exponential(1.0 / hi, size=len(t))
    return np.minimum(t, c), e * (t <= c)


def km_survival(t: np.ndarray, e: np.ndarray, horizon: float) -> float:
    """Kaplan-Meier survival probability at ``horizon``."""
    taus, deaths = np.unique(t[(e == 1) & (t <= horizon)], return_counts=True)
    at_risk = len(t) - np.searchsorted(np.sort(t), taus, side="left")
    return float(np.prod(1.0 - deaths / at_risk)) if len(taus) else 1.0


def ece(
    surv: np.ndarray, t: np.ndarray, e: np.ndarray, horizon: float, bins: int = 20
) -> float:
    """The paper's KM-adjusted ECE at one horizon (equal-frequency bins)."""
    edges = np.quantile(surv, np.linspace(0, 1, bins + 1))
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        member = (surv >= lo) & (surv <= hi)
        if not member.any():
            continue  # empty quantile intervals contribute zero, not 0 * NaN
        total += member.mean() * abs(
            surv[member].mean() - km_survival(t[member], e[member], horizon)
        )
    return float(total)


def evaluate(
    surv: np.ndarray,
    data: dict,
    subset: np.ndarray,
    training_folds: dict[int, dict],
) -> tuple[dict, list[dict]]:
    """Paper-protocol metrics for out-of-fold predictions on a subset.

    Args:
        surv: Out-of-fold survival at ``HORIZONS``, shape ``(n, 3)``.
        data: Output of :func:`load_support2`.
        subset: Boolean mask of the patients to score.
        training_folds: Fitted training masks and diagnostics from cross_validate.

    Returns:
        Aggregate metric fields and individual fold metric records. Aggregate
        ECE pools available out-of-fold predictions; other aggregates are
        unweighted valid-fold means. IPCW uses original outcomes of fitted
        training patients in the same demographic subset, excluding validation.
        Original censoring labels match the test regime even when extra
        censoring is added to model fitting. This differs from the earlier
        example, which included validation patients in censoring estimation.
    """
    from sksurv.metrics import (
        brier_score,
        concordance_index_ipcw,
        cumulative_dynamic_auc,
    )
    from sksurv.util import Surv

    t, e, folds = data["t"], data["e"], data["folds"]
    out, records = {}, []
    scored = subset & np.isin(folds, list(training_folds))
    for j, h in enumerate(HORIZONS):
        name = f"@{h:g}"
        pooled = surv[scored, j]
        out["ece" + name] = (
            ece(pooled, t[scored], e[scored], h)
            if len(pooled) and np.isfinite(pooled).all()
            else None
        )
        if out["ece" + name] is not None and not math.isfinite(out["ece" + name]):
            out["ece" + name] = None
        scores = {"brier": [], "ctd": [], "auc": []}
        for f, details in training_folds.items():
            train = details["train_mask"] & subset
            raw_test = (folds == f) & subset
            test = raw_test & (t <= t[train].max()) if train.any() else raw_test & False
            y_tr = (
                Surv.from_arrays(e[train].astype(bool), t[train])
                if train.any()
                else None
            )
            y_te = (
                Surv.from_arrays(e[test].astype(bool), t[test]) if test.any() else None
            )
            s = surv[test, j]
            # ECE uses the entire held-out subgroup; IPCW retains the existing
            # restriction to follow-up supported by the training population.
            for metric in ("ece", "brier", "ctd", "auc"):
                value, reason = None, None
                metric_test = raw_test if metric == "ece" else test
                if not metric_test.any() or (metric != "ece" and not train.any()):
                    reason = "empty test or training subgroup"
                elif not np.isfinite(surv[metric_test, j]).all():
                    reason = "nonfinite survival predictions"
                else:
                    try:
                        if metric == "ece":
                            value = ece(surv[raw_test, j], t[raw_test], e[raw_test], h)
                        elif metric == "brier":
                            value = float(brier_score(y_tr, y_te, s, h)[1][0])
                        elif metric == "ctd":
                            value = float(
                                concordance_index_ipcw(y_tr, y_te, 1 - s, tau=h)[0]
                            )
                        else:
                            value = float(
                                cumulative_dynamic_auc(y_tr, y_te, 1 - s, [h])[0][0]
                            )
                    except ValueError as exc:
                        # scikit-survival raises ValueError for unavailable
                        # censoring support, comparable pairs or cases/controls.
                        reason = str(exc)
                    if value is not None and not math.isfinite(value):
                        value, reason = None, "nonfinite metric"
                records.append(
                    {
                        "fold": int(f),
                        "horizon": h,
                        "metric": metric,
                        "value": value,
                        "invalid_reason": reason,
                        "n_test": int(metric_test.sum()),
                        "n_excluded": int(raw_test.sum() - metric_test.sum()),
                        "n_censoring_train": int(train.sum()),
                    }
                )
                if metric in scores and value is not None:
                    scores[metric].append(value)
        out.update(
            {k + name: float(np.mean(v)) if v else None for k, v in scores.items()}
        )
    return out, records


def summarize_folds(records: list[dict], expected_folds: list[int]) -> list[dict]:
    """Unweighted fold means, sample SD and descriptive SE, grouped separately.

    Args:
        records: Long-form fold metrics with SUMMARY_KEYS, fold and value.
            None, NaN and infinity count as invalid, never as zero.
            Protocol, cohort and seed are also grouping keys when present;
            legacy records without those fields retain their original grouping.
        expected_folds: Requested fold IDs; absent records count as missing.

    Returns:
        One row per configuration, subgroup, horizon and metric. ``n_folds``
        counts finite values. SD/SE are None for n < 2 and mean is None for
        n = 0. ``n_folds + n_invalid_folds + n_missing_folds`` equals the
        requested count. SE = sample SD / sqrt(n) is descriptive: overlapping
        CV training sets preclude an independent-fold confidence interval.

    Raises:
        ValueError: For duplicate or unrequested folds.
    """
    expected = set(expected_folds)
    if not expected or len(expected) != len(expected_folds):
        raise ValueError("expected_folds must be nonempty and unique")
    keys = (
        tuple(
            key
            for key in ("protocol", "cohort", "seed", "cohort_sha256")
            if any(key in record for record in records)
        )
        + SUMMARY_KEYS
    )
    grouped: dict[tuple, dict[int, Any]] = {}
    for record in records:
        key = tuple(record.get(name) for name in keys)
        folds = grouped.setdefault(key, {})
        fold = record["fold"]
        if fold not in expected or fold in folds:
            raise ValueError("duplicate or unrequested fold")
        folds[fold] = record["value"]
    summary = []
    for key, folds in grouped.items():
        values = np.array([v for v in folds.values() if v is not None], dtype=float)
        values = values[np.isfinite(values)]
        n = len(values)
        std = float(values.std(ddof=1)) if n >= 2 else None
        summary.append(
            {
                **dict(zip(keys, key)),
                "n_folds": n,
                "n_total_folds": len(expected),
                "n_invalid_folds": len(folds) - n,
                "n_missing_folds": len(expected - folds.keys()),
                "mean": float(values.mean()) if n else None,
                "std": std,
                "fold_se": std / math.sqrt(n) if n >= 2 else None,
            }
        )
    return summary


def cross_validate(
    data: dict,
    k: int,
    hidden: tuple[int, ...],
    args,
    censoring_points: float,
    baseline_interpolation: str = "linear",
    training_folds: dict[int, dict] | None = None,
    splits: dict[int, dict[str, np.ndarray]] | None = None,
) -> np.ndarray:
    """Out-of-fold survival predictions of one configuration.

    Args:
        data: Output of :func:`load_support2` or :func:`synthetic`.
        k: Number of mixture components.
        hidden: Encoder hidden layer widths.
        args: Parsed command-line arguments.
        censoring_points: Extra training censoring (percentage points).
        baseline_interpolation: Cumulative hazard interpolation to train.
        training_folds: Optional dictionary filled with training masks and
            aggregate diagnostics. Masks stay in memory and are not exported.
        splits: Optional precomputed train/validation/test masks. The matched
            comparison constructs these once and reuses them for both tasks.

    Returns:
        Survival at ``HORIZONS`` for every patient, shape ``(n, 3)``.
    """
    n = len(data["t"])
    surv = np.full((n, len(HORIZONS)), np.nan)
    if splits is None:
        splits = _split_masks(data["folds"], args.folds)
    for f in range(args.folds):
        start = time.perf_counter()
        train, val, test = (splits[f][name] for name in ("train", "validation", "test"))
        if (
            any(mask.shape != (n,) or mask.dtype != bool for mask in (train, val, test))
            or not np.all(train.astype(int) + val + test == 1)
            or not np.array_equal(test, data["folds"] == f)
        ):
            raise ValueError(
                "fold masks must partition the cohort without test leakage"
            )
        x = standardize(data["x"], train)
        t_tr, e_tr = extra_censoring(
            data["t"][train],
            data["e"][train],
            censoring_points,
            np.random.default_rng(1_000 + f),
        )
        torch.manual_seed(args.seed)
        model = DeepCoxMixtures(
            None,
            input_dim=x.shape[1],
            num_components=k,
            hidden_dims=hidden,
            baseline_interpolation=baseline_interpolation,
        )
        history = model.fit(
            (x[train], t_tr, e_tr),
            (x[val], data["t"][val], data["e"][val]),
            epochs=args.epochs,
            batch_size=128,
            learning_rate=1e-3,
            patience=3,
            seed=args.seed,
        )
        surv[test] = model.predict_survival(torch.from_numpy(x[test]), HORIZONS).numpy()
        if training_folds is not None:
            # Likelihood-floor use is relevant when a PCHIP endpoint derivative
            # is zero. Count component-event pairs, not patient-level outputs.
            with torch.no_grad():
                _, risk = model._network(model._features(x[train]))
                cumulative, rate = model._baseline_at(torch.as_tensor(t_tr))
                log_density = (
                    risk.double() + rate.log() - cumulative * risk.double().exp()
                )
                observed = (
                    torch.as_tensor(e_tr).bool().unsqueeze(1).expand_as(log_density)
                )
                floored = observed & (log_density < math.log(1e-10))
            training_folds[f] = {
                "train_mask": train,
                "seconds": time.perf_counter() - start,
                "epochs": len(history["train_loss"]),
                "n_train": int(train.sum()),
                "n_validation": int(val.sum()),
                "n_test": int(test.sum()),
                "split_sha256": {
                    name: hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
                    for name, mask in (
                        ("train", train),
                        ("validation", val),
                        ("test", test),
                    )
                },
                "patient_split_sha256": {
                    name: _patient_hash(data.get("patient_ids", np.arange(n))[mask])
                    for name, mask in (
                        ("train", train),
                        ("validation", val),
                        ("test", test),
                    )
                },
                "event_component_pairs": int(observed.sum()),
                "floored_event_component_pairs": int(floored.sum()),
            }
        print(f"{baseline_interpolation} K={k} fold={f} complete", flush=True)
    return surv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", help="folder with support2.csv")
    parser.add_argument("--cache-dir", help="local storage for processed SUPPORT2 data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--compare-protocols",
        action="store_true",
        help="compare existing 27/44-feature tasks on matched source patients",
    )
    parser.add_argument(
        "--full-cohort-sensitivity",
        action="store_true",
        help="also score the 44-feature full cohort separately (requires --compare-protocols)",
    )
    parser.add_argument("--components", default="1,2,3,6")
    parser.add_argument("--hidden", default="100,100")
    parser.add_argument(
        "--train-censoring",
        default="0",
        help="extra training censoring, percentage points",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="outer folds to run (5 for the full protocol)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--baseline-interpolation",
        nargs="+",
        choices=("linear", "pchip"),
        default=["linear"],
        help="train each option with matched splits and seeds",
    )
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for torch")
    parser.add_argument("--output", default="dcm_support2_results.json")
    args = parser.parse_args()
    if not args.synthetic and not args.root:
        parser.error("pass --root DIR or --synthetic")
    if not 1 <= args.folds <= 5:
        parser.error("--folds must be between 1 and 5")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if len(set(args.baseline_interpolation)) != len(args.baseline_interpolation):
        parser.error("interpolation options must be unique")
    if args.compare_protocols and args.synthetic:
        parser.error("--compare-protocols requires real SUPPORT2 task data")
    if args.full_cohort_sensitivity and not args.compare_protocols:
        parser.error("--full-cohort-sensitivity requires --compare-protocols")
    torch.set_num_threads(args.threads)
    if args.synthetic:
        experiments = [("synthetic", "full", synthetic())]
    else:
        dcm_data = load_support2(args.root, args.cache_dir)
        experiments = [("dcm", "full", dcm_data)]
        if args.compare_protocols:
            deepsurv_data = load_support2(
                args.root, args.cache_dir, protocol="deepsurv"
            )
            experiments = prepare_protocol_comparison(
                dcm_data, deepsurv_data, args.full_cohort_sensitivity
            )
    hidden = tuple(int(h) for h in args.hidden.split(",") if h)
    dataset_metadata = [
        {
            "protocol": protocol,
            "cohort": cohort,
            "cohort_size": len(data["t"]),
            "feature_count": data["x"].shape[1],
            "cohort_sha256": _patient_hash(data["patient_ids"]),
        }
        for protocol, cohort, data in experiments
    ]
    root = Path(__file__).resolve().parents[1]
    import scipy
    import sksurv

    import pyhealth
    import pyhealth.models.deep_cox_mixtures as dcm

    def git(*command: str) -> str:
        return subprocess.check_output(["git", *command], cwd=root, text=True).strip()

    # Snapshot the executed sources before training, rather than at completion.
    provenance = {
        "git_head": git("rev-parse", "HEAD"),
        "git_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(dcm.__file__),
                root / "pyhealth/tasks/survival_time_to_event.py",
                root / "pyhealth/tasks/survival_time_to_event_support2_dcm.py",
            )
        },
    }
    results, fold_records, diagnostics = [], [], []
    split_cache = {}
    for (protocol, cohort, data), metadata in zip(experiments, dataset_metadata):
        groups = {
            "overall": np.ones(len(data["t"]), bool),
            "non-White": data["race"] != "white",
            "White": data["race"] == "white",
        }
        cohort_key = (cohort, metadata["cohort_sha256"])
        if cohort_key not in split_cache:
            split_cache[cohort_key] = _split_masks(data["folds"], args.folds)
        for points in (float(p) for p in args.train_censoring.split(",")):
            for k in (int(c) for c in args.components.split(",")):
                for interpolation in args.baseline_interpolation:
                    start = time.perf_counter()
                    training_folds = {}
                    config = {
                        "protocol": protocol,
                        "cohort": cohort,
                        "seed": args.seed,
                        "cohort_sha256": metadata["cohort_sha256"],
                        "K": k,
                        "extra_censoring_pp": points,
                        "baseline_interpolation": interpolation,
                    }
                    print(
                        f"starting {protocol}/{cohort}: {len(data['t'])} patients, "
                        f"{data['x'].shape[1]} features",
                        flush=True,
                    )
                    surv = cross_validate(
                        data,
                        k,
                        hidden,
                        args,
                        points,
                        interpolation,
                        training_folds,
                        splits=split_cache[cohort_key],
                    )
                    for fold, details in training_folds.items():
                        diagnostics.append(
                            {
                                **config,
                                "fold": fold,
                                **{
                                    key: value
                                    for key, value in details.items()
                                    if key != "train_mask"
                                },
                            }
                        )
                    for name, subset in groups.items():
                        metrics, records = evaluate(surv, data, subset, training_folds)
                        fold_records.extend(
                            {**config, "group": name, **r} for r in records
                        )
                        results.append(
                            {
                                **config,
                                "group": name,
                                **metrics,
                                "seconds": round(time.perf_counter() - start, 1),
                            }
                        )
                        print(
                            f"{protocol}/{cohort} {interpolation} K={k} +{points:g}pp {name:9s} "
                            + "  ".join(
                                f"{m}={metrics[m]}"
                                for m in ("ece@252", "ctd@252", "brier@252", "auc@252")
                            ),
                            flush=True,
                        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {
        output: results,
        output.with_name(output.stem + "_folds.json"): fold_records,
        output.with_name(output.stem + "_uncertainty.json"): summarize_folds(
            fold_records, list(range(args.folds))
        ),
        output.with_name(output.stem + "_run.json"): {
            "config": vars(args),
            "partial_oof": args.folds < 5,
            "cohort_size": dataset_metadata[0]["cohort_size"]
            if len(experiments) == 1
            else None,
            "feature_count": dataset_metadata[0]["feature_count"]
            if len(experiments) == 1
            else None,
            "datasets": dataset_metadata,
            "protocol_comparison": {
                "matched": args.compare_protocols,
                "source_cohort_sizes": (
                    {"dcm": len(dcm_data["t"]), "deepsurv": len(deepsurv_data["t"])}
                    if args.compare_protocols
                    else None
                ),
                "interpretation": "matched results compare entire covariate/preprocessing protocols; full cohort is a separate sensitivity, not a causal feature or missingness effect",
                "initialization": "same seed and hidden widths, but input dimensions and parameter counts differ",
            },
            "horizons": HORIZONS,
            "fold_diagnostics": diagnostics,
            "python": sys.version,
            "executable": sys.executable,
            "pyhealth_file": pyhealth.__file__,
            "dcm_file": dcm.__file__,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_survival": sksurv.__version__,
            **provenance,
            "censoring_reference": "original outcomes of fitted training subgroup; validation excluded",
            "ece_aggregation": "aggregate ECE pools OOF; uncertainty summarizes per-fold ECE",
            "uncertainty": "sample SD (ddof=1) and descriptive SD/sqrt(n); no confidence interval",
        },
    }
    for path, content in artifacts.items():
        path.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
