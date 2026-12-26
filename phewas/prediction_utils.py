"""Bootstrap paired prediction metrics."""

from __future__ import annotations

from phewas import linear_phewas as base
from phewas.nonlinear_phewas import fit_model
import numpy as np
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
from statsmodels.stats.multitest import multipletests

BASELINE = [*base.NUMERIC_COVARIATES, 'Sex_M']
HORIZON, DAYS_PER_YEAR = 5.0, 365.25
MIN_TRAIN_EVENTS, MIN_CASES, MIN_CONTROLS, MIN_SITES = 50, 20, 20, 2
METRICS = ['TdAUC5yBaseline', 'TdAUC5yBaselinePlusISO', 'DeltaTdAUC5y',
           'UnoC5yBaseline', 'UnoC5yBaselinePlusISO', 'DeltaUnoC5y']
INFERENCE = ['DeltaTdAUC5yBootstrapMedian', 'DeltaTdAUC5yCILower', 'DeltaTdAUC5yCIUpper',
             'DeltaTdAUC5yP', 'BootstrapRequested', 'BootstrapValid']
RESULT_FILES = ['multivariate_summary.csv', 'multivariate_by_site.csv', 'multivariate_model_audit.csv']


def fit_predict(train, test, with_iso):
    # Scale using training data only
    predictors = BASELINE + (base.ISO if with_iso else [])
    mean, sd = train[predictors].mean(), train[predictors].std(ddof=1)
    dropped = [c for c in predictors if not np.isfinite(sd[c]) or sd[c] <= 1e-12
               or train.groupby('SiteID')[c].nunique().max() < 2]
    predictors = [c for c in predictors if c not in dropped]
    audit = {'DroppedConstants': ';'.join(dropped)}
    if not predictors:
        return None, {**audit, 'Status': 'no_estimable_predictors', 'Error': ''}

    # Fit a site-stratified Cox model
    fit = (train[predictors] - mean[predictors]) / sd[predictors]
    fit[['time', 'event', 'SiteID']] = train[['time', 'event', 'SiteID']]
    model, status, error = fit_model(fit, ' + '.join(predictors), True)
    audit.update(Status=status, Error=error)
    if model is None:
        return None, audit
    score = ((test[predictors] - mean[predictors]) / sd[predictors]).to_numpy() @ model.params_.reindex(predictors).to_numpy()
    if not np.isfinite(score).all():
        return None, {**audit, 'Status': 'invalid_prediction', 'Error': 'Nonfinite risk scores'}
    return score, audit


def bootstrap_auc(score, case_weight, control, counts):
    """Calculate IPCW AUC per draw."""
    order = np.argsort(score, kind='mergesort')
    starts = np.r_[0, np.flatnonzero(np.diff(score[order]) > 1e-8) + 1]
    sampled = counts[:, order]
    cases = np.add.reduceat(sampled * case_weight[order], starts, axis=1)
    controls = np.add.reduceat(sampled * control[order], starts, axis=1)
    numerator = np.sum(cases * (np.cumsum(controls, axis=1) - controls / 2), axis=1)
    denominator = cases.sum(axis=1) * controls.sum(axis=1)
    auc = np.full(len(counts), np.nan)
    np.divide(numerator, denominator, out=auc, where=denominator > 0)
    return auc


def paired_bootstrap(folds, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    deltas = []
    for fold in folds:
        s0, s1, weights, control = fold['bootstrap']
        n = len(s0)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=n_bootstrap).astype(np.int32)

        # Pair bootstrap draws across models
        deltas.append(bootstrap_auc(s1, weights, control, counts) - bootstrap_auc(s0, weights, control, counts))

    # Weight sites equally
    deltas = np.vstack(deltas)
    valid = np.isfinite(deltas).all(axis=0)
    delta = deltas[:, valid].mean(axis=0)
    if len(delta) < int(np.ceil(.8 * n_bootstrap)):
        raise ValueError('Fewer than 80% of paired bootstrap resamples are valid')

    # Calculate intervals and two-sided P-values
    lower, upper = np.quantile(delta, [.025, .975])
    p = min(1.0, 2 * min((np.count_nonzero(delta <= 0) + 1) / (len(delta) + 1),
                         (np.count_nonzero(delta >= 0) + 1) / (len(delta) + 1)))
    return dict(zip(INFERENCE, [float(np.median(delta)), float(lower), float(upper),
                                float(p), n_bootstrap, len(delta)]))


def evaluate(group, score0, score1, y_train, censoring):
    raw_time, raw_event = group.time.to_numpy(float), group.event.to_numpy(bool)

    # Require >5 years for controls
    times = np.minimum(raw_time, np.nextafter(HORIZON, np.inf))
    events = raw_event & (raw_time <= HORIZON)
    y_test = Surv.from_arrays(events, times)
    weights = censoring.predict_ipcw(y_test)
    control = (times > HORIZON).astype(float)
    scores = [score0, score1]

    # Estimate tdAUROC and Uno's C
    auc = [float(cumulative_dynamic_auc(y_train, y_test, s, [HORIZON])[0][0]) for s in scores]
    uno = [float(concordance_index_ipcw(y_train, y_test, s, tau=HORIZON)[0]) for s in scores]

    # Cross-check AUROC against scikit-survival
    for s, reference in zip(scores, auc):
        fast = bootstrap_auc(s, weights, control, np.ones((1, len(s))))[0]
        if not np.isclose(fast, reference, atol=1e-10, rtol=1e-10):
            raise ValueError('Bootstrap AUC disagrees with scikit-survival')
    values = [auc[0], auc[1], auc[1] - auc[0], uno[0], uno[1], uno[1] - uno[0]]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite discrimination metric')
    return {**dict(zip(METRICS, values)), 'bootstrap': (score0, score1, weights, control)}


def add_bh(results):
    for col in METRICS + INFERENCE:
        if col not in results:
            results[col] = np.nan
    results['DeltaTdAUC5yBHq'], results['BHFamilyN'] = np.nan, 0

    # Apply BH within each stratum
    for _, idx in results.groupby(['Sex', 'AgeBin']).groups.items():
        valid = results.loc[idx].Status.eq('ok') & results.loc[idx].DeltaTdAUC5yP.notna()
        selected = idx[valid]
        results.loc[idx, 'BHFamilyN'] = len(selected)
        if len(selected):
            results.loc[selected, 'DeltaTdAUC5yBHq'] = multipletests(results.loc[selected, 'DeltaTdAUC5yP'], method='fdr_bh')[1]
    results['BHSignificant'] = results.DeltaTdAUC5yBHq.lt(.05)
    results['ISOImprovesTdAUC'] = results.DeltaTdAUC5y.gt(0)
    return results
