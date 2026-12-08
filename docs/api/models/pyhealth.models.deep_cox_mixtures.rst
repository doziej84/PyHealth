pyhealth.models.DeepCoxMixtures
===============================

Overview
--------

Deep Cox Mixtures (DCM) for right-censored survival regression, following
`Nagpal et al., MLHC 2021 <https://proceedings.mlr.press/v149/nagpal21a.html>`_.
A patient's survival curve is a mixture of ``K`` Cox models,

.. math::

    S(t \mid x) = \sum_{k=1}^{K} \pi_k(x)\, S_{0k}(t)^{\exp f_k(x)},

where a shared MLP encoder feeds a gating head (latent-group probabilities
:math:`\pi_k`) and a head of per-group log hazard ratios :math:`f_k`, and each
group has its own Breslow baseline survival :math:`S_{0k}`. Proportional
hazards hold within a group but not across the mixture, so the model can
represent patient groups whose survival curves cross. ``num_components=1``
gives a neural Cox model (DeepSurv-style) with a Breslow baseline, and
``hidden_dims=()`` gives the paper's linear "Cox Mixture".

Training
--------

:meth:`~pyhealth.models.DeepCoxMixtures.fit` runs the paper's approximate
Monte Carlo EM. For each mini-batch it computes the posterior group
responsibilities from the observed time and censoring status (E-step), samples
hard assignments from them, takes one Adam step on the gate log-likelihood plus
one Cox partial likelihood per sampled group (Breslow ties, mini-batch risk
sets), and then refits every group's Breslow baseline on the full training set.
With validation data it stops early on the validation negative log-likelihood
and restores the best weights and baselines. The generic
:class:`~pyhealth.trainer.Trainer` is not used because the baselines have to be
refit between gradient steps.

``baseline_interpolation="linear"`` preserves the default piecewise-linear
cumulative baseline hazard. ``baseline_interpolation="pchip"`` uses SciPy's
shape-preserving monotone cubic interpolation through the same Breslow knots.
Both start at cumulative hazard zero at time zero and hold the last cumulative
hazard constant beyond each group's final event; the hazard rate is zero
strictly beyond that event. Empty/all-censored components have zero hazard,
and a single event plus the origin gives a linear PCHIP segment. Survival
stays in [0, 1] and never increases. This is not the paper's spline smoothing.

PCHIP's derivative supplies the hazard in the E-step and validation likelihood,
so it can change responsibilities, training and early stopping. Its derivative
can be zero at flat segments or endpoints; the existing per-component
likelihood floor of 1e-10 still applies. Train each option separately for an
ablation. Checkpoints save the option and baseline tensors, rebuilding derived
cubic coefficients after restore. Loading an older checkpoint without the
option selects linear interpolation even in a model constructed with PCHIP.

Inputs and outputs
------------------

Features must be one dense, finite vector per patient (impute and scale them on
training patients first). Labels are ``duration`` (strictly positive) and
``event`` (1 for an event, 0 for censoring); the keys are configurable with
``feature_key``, ``duration_key`` and ``event_key``. ``forward`` returns
``log_risk`` and ``mixture_weights`` (both ``[batch, K]``), survival at
``time_grid`` as ``survival``/``y_prob`` once baselines are fitted, and, with
labels, the EM ``loss``, the responsibilities ``posterior`` and ``y_true``.
:meth:`~pyhealth.models.DeepCoxMixtures.predict_survival` gives ``[N, T]``
survival at any times, and
:meth:`~pyhealth.models.DeepCoxMixtures.predict_latent` the ``[N, K]`` group
probabilities. Fitted baselines are part of ``state_dict()``. ``mode`` is
``None``; score predictions with censoring-aware survival metrics.

Example and ablation
--------------------

``examples/support2_survival_deep_cox_mixtures.py`` runs SUPPORT2 through
:class:`~pyhealth.datasets.Support2Dataset` and
:class:`~pyhealth.tasks.SurvivalTimeToEventSupport2DCM`, trains DCM with the
paper's settings, compares ``K = 1`` with mixtures of several sizes and
reports calibration and discrimination at the paper's horizons. Use
``--synthetic`` for a quick run without data. Setup, commands and
output schemas are documented in the script. To compare interpolation with
matched splits and seeds on the primary 44-feature task, run
``python -m examples.support2_survival_deep_cox_mixtures --root data/support2
--components 3 --baseline-interpolation linear pchip``. Give ``--cache-dir``
and ``--output`` paths in local storage outside Git.

The aggregate list retains pooled out-of-fold ECE. Companion fold and
uncertainty JSON files report mean fold ECE, IPCW Brier, horizon-truncated IPCW
concordance and dynamic AUC separately for each configuration, horizon and
demographic subgroup. Uncertainty includes the sample SD (ddof=1), descriptive
SD/sqrt(n), and valid/invalid/missing fold counts. Undefined statistics are
null, including SD/SE with fewer than two valid folds. Fold SE is not a patient
bootstrap or an independent-fold confidence interval because training sets
overlap. Censoring weights use fitted training patients in the same subgroup,
excluding validation, which corrects the earlier example's inclusion of
validation patients. The estimators and calibration bin conventions are
documented in the script; results are a partial reproduction of the paper.

Optional existing-task comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Add ``--compare-protocols`` to compare the existing 27-feature
:class:`~pyhealth.tasks.SurvivalTimeToEventSupport2` task against the
44-feature DCM task on their shared patients. Original numeric patient IDs
determine the outer folds; both tasks reuse exactly the same train,
validation and test patients. Durations remain in days. Each task retains
its covariates and fixed categorical encoding, with imputation and scaling
fit on training patients only. This evaluates DCM with both input protocols;
it does not evaluate a DeepSurv model or isolate the effect of feature count.
Equal seeds do not imply identical initial weights across input dimensions.

Add ``--full-cohort-sensitivity`` to also evaluate the 44-feature task on
all its patients. These results remain a separate cohort because both the
training and evaluation populations change. Output rows and fold summaries
include protocol, cohort, seed and a cohort fingerprint. Patient identifiers
are used in memory for matching; only aggregate results and split hashes
are saved. Run from the intended checkout, for example::

    python -m examples.support2_survival_deep_cox_mixtures --root data/support2 \
        --components 3 --baseline-interpolation linear pchip \
        --compare-protocols --full-cohort-sensitivity

Local interpolation ablation (five folds, seed 0)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A run on 9,105 SUPPORT2 patients and 44 features used K=3, hidden widths
(100, 100), batch size 128, Adam at 1e-3, up to 50 epochs and validation-NLL
patience 3. The options were trained separately with matching split hashes.
At 252 days, all five folds were valid for every reported metric:

.. list-table:: Fold mean +/- sample SD (descriptive fold SE)
   :header-rows: 1

   * - Metric
     - Linear
     - PCHIP
   * - IPCW Ctd
     - 0.67254 +/- 0.00734 (0.00328)
     - 0.67176 +/- 0.00990 (0.00443)
   * - IPCW Brier
     - 0.21330 +/- 0.00383 (0.00171)
     - 0.21247 +/- 0.00420 (0.00188)
   * - Fold ECE
     - 0.04375 +/- 0.00976 (0.00437)
     - 0.04567 +/- 0.00705 (0.00315)

Pooled ECE at 252 days was 0.01675 (linear) and 0.01945 (PCHIP). These are
distinct from mean fold ECE. PCHIP had a slightly lower Brier score in this
single seeded comparison, without a consistent improvement in calibration or
concordance. This is descriptive evidence, not a significance claim. Training
and inference across five folds took 36.5 seconds for linear and 43.8 seconds
for PCHIP on the local CPU with one torch thread; dataset loading and metric
evaluation are excluded. Aggregate artifacts also contain the 14/58-day and
White/non-White subgroup results. Raw data, caches and local result files are
not part of the contribution.

Local matched protocol comparison (five folds, seed 0)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both existing tasks were evaluated on the same 8,873 patients using the K=3
training settings above. Linear and PCHIP were fitted separately because
their hazard derivatives affect EM training. At 252 days, higher Ctd and
lower Brier are better:

.. list-table:: Fold mean +/- sample SD (descriptive fold SE)
   :header-rows: 1

   * - Input protocol / interpolation
     - IPCW Ctd
     - IPCW Brier
   * - 27 features / linear
     - 0.59739 +/- 0.01055 (0.00472)
     - 0.23258 +/- 0.00329 (0.00147)
   * - 44 features / linear
     - 0.67258 +/- 0.00844 (0.00377)
     - 0.21339 +/- 0.00459 (0.00205)
   * - 27 features / PCHIP
     - 0.59189 +/- 0.01071 (0.00479)
     - 0.23359 +/- 0.00308 (0.00138)
   * - 44 features / PCHIP
     - 0.66956 +/- 0.00301 (0.00135)
     - 0.21436 +/- 0.00299 (0.00134)

The 44-feature protocol had higher concordance and lower Brier in this fixed
setup; these differences reflect the combined input protocols. This is one
seed without protocol-specific hyperparameter tuning, and the fold SE is
descriptive rather than a calibrated confidence interval. PCHIP did not show
a consistent advantage over linear interpolation.

Across the matched runs and separate 9,105-patient sensitivity, all 1,080
fold metrics were valid, with five folds in each of 216 summaries. The full
44-feature sensitivity reproduced all 72 earlier aggregate metrics exactly.
Local aggregate artifacts include all horizons, subgroups, calibration
metrics, paired 44-minus-27 fold differences and source/split fingerprints.
The full comparison, including data loading and metric evaluation, took
252.2 seconds on the local CPU with one torch thread.

API
---

.. autoclass:: pyhealth.models.DeepCoxMixtures
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.deep_cox_mixtures.cox_partial_log_likelihood

.. autofunction:: pyhealth.models.deep_cox_mixtures.breslow_cumulative_hazard
