"""Compare linear and spline models."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import multiprocessing as mp
import os
from pathlib import Path
import time
import warnings

# Limit threads before importing NumPy
from phewas import linear_phewas as base
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
from scipy.stats import chi2

from phewas.paths import WORK as ROOT

SPLINE_DF = 4
RESULT_FILES = ['nonlinear_all_results.csv', 'nonlinear_replicated_summary.csv']
FIELDS = ['N', 'Events', 'PrevalentExcluded', 'UnknownDiagnosisTimeExcluded',
          'NonpositiveDeathExcluded', 'NoFollowupExcluded', 'Status', 'LinearStatus',
          'SplineStatus', 'LinearLogLikelihood', 'SplineLogLikelihood', 'LinearAIC',
          'SplineAIC', 'DeltaAIC', 'LR', 'DF', 'P', 'KnotLower', 'KnotInterior',
          'KnotUpper', 'DroppedConstants', 'Error']
STATE = None


def fit_model(data, formula, stratify_site):
    messages = []

    # Retry with smaller steps
    for attempt, step in enumerate([0.95, 0.25, 0.10], 1):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model = CoxPHFitter(penalizer=0.0).fit(
                    data, 'time', 'event', formula=formula,
                    strata='SiteID' if stratify_site else None,
                    fit_options={'max_steps': 1000, 'step_size': step})
            problematic = [w for w in caught if issubclass(
                w.category, (ConvergenceWarning, RuntimeWarning))]
            messages.extend(str(w.message) for w in problematic)
            if problematic:
                continue
            if (not np.isfinite(model.params_).all()
                    or not np.isfinite(model.standard_errors_).all()
                    or not model.standard_errors_.gt(0).all()
                    or not np.isfinite([model.log_likelihood_, model.AIC_partial_]).all()):
                raise ValueError('Nonfinite model fit or invalid standard errors')
            return model, 'ok' if attempt == 1 else 'ok_after_retry', ''
        except Exception as exc:
            messages.append(f'step={step}: {type(exc).__name__}: {exc}')
    return None, 'fit_failed', ' | '.join(dict.fromkeys(messages))


def compare(risk, feature, mean, sd, stratify_site):
    if not np.isfinite(sd) or sd <= 0 or risk[feature].nunique() < 2:
        return {'Status': 'zero_variance'}

    # Match covariates and ISO scaling
    data = risk[['time', 'event', 'SiteID', *base.NUMERIC_COVARIATES]].copy()
    data['Sex_M'] = risk.Sex.eq('M').astype(float)
    data['ISO_per_SD'] = (risk[feature] - mean) / sd
    controls = base.NUMERIC_COVARIATES + ['Sex_M']
    constants = [c for c in controls if (data.groupby('SiteID')[c].nunique().max()
                                         if stratify_site else data[c].nunique()) < 2]
    controls = [c for c in controls if c not in constants]
    data = data.drop(columns=constants + ([] if stratify_site else ['SiteID']))
    if stratify_site and data.groupby('SiteID').ISO_per_SD.nunique().max() < 2:
        return {'Status': 'zero_within_site_variance'}

    # Use the median knot location
    lower, knot, upper = map(float, np.quantile(data.ISO_per_SD, [0, 0.5, 1]))
    details = {'KnotLower': lower, 'KnotInterior': knot, 'KnotUpper': upper,
               'DroppedConstants': ';'.join(constants)}
    if data.ISO_per_SD.nunique() < SPLINE_DF + 1 or not lower < knot < upper:
        return {**details, 'Status': 'insufficient_spline_support'}

    # Fit the linear reference model
    adjustment = (' + ' + ' + '.join(controls)) if controls else ''
    linear, ls, le = fit_model(data, 'ISO_per_SD' + adjustment, stratify_site)
    if linear is None:
        return {**details, 'Status': 'fit_failed', 'LinearStatus': ls,
                'SplineStatus': 'not_tested_linear_failed', 'Error': 'Linear: ' + le}

    # Fit a fixed-knot cubic spline
    formula = (f'bs(ISO_per_SD, degree=3, knots=[{knot!r}], include_intercept=False, '
               f'lower_bound={lower!r}, upper_bound={upper!r})' + adjustment)
    spline, ss, se = fit_model(data, formula, stratify_site)
    details.update(LinearStatus=ls, SplineStatus=ss,
                   LinearLogLikelihood=float(linear.log_likelihood_),
                   LinearAIC=float(linear.AIC_partial_))
    if spline is None:
        return {**details, 'Status': 'fit_failed', 'Error': 'Spline: ' + se}

    # Compute LRT and partial AIC
    ll0, ll1 = float(linear.log_likelihood_), float(spline.log_likelihood_)
    df = len(spline.params_) - len(linear.params_)
    details.update(SplineLogLikelihood=ll1, SplineAIC=float(spline.AIC_partial_))
    if df != SPLINE_DF - 1 or ll1 < ll0 - 1e-7:
        return {**details, 'Status': 'invalid_nested_fit',
                'Error': f'Expected LRT df=3 and spline LL >= linear LL; df={df}, difference={ll1-ll0}'}
    lr = max(0.0, 2 * (ll1 - ll0))
    return {**details, 'Status': 'ok_after_retry' if 'ok_after_retry' in (ls, ss) else 'ok',
            'DeltaAIC': float(linear.AIC_partial_ - spline.AIC_partial_),
            'LR': lr, 'DF': df, 'P': float(chi2.sf(lr, df)), 'Error': ''}


def initialize(patients, groups, scaling):
    global STATE
    STATE = patients, groups, scaling


def fit_task(task):
    fold, code, features, replication = task
    patients, groups, scaling = STATE
    discovery_sites, held_out = base.FOLDS[fold]
    sites = [held_out] if replication else discovery_sites
    risk, counts = base.risk_set(patients.loc[patients.SiteID.isin(sites)], groups[code])
    rows = []
    for feature in features:
        fit = ({'Status': 'insufficient_events'} if counts['Events'] < base.MIN_EVENTS
               else compare(risk, feature, *scaling[(fold, feature)], not replication))
        rows.append({'Fold': fold, 'Phecode': code, 'ISOFeature': feature, **counts, **fit})
    return rows


def execute(tasks, pool, label):
    rows, last_report = [], time.monotonic()
    iterator = map(fit_task, tasks) if pool is None else pool.map(fit_task, tasks, chunksize=1)
    for number, result in enumerate(iterator, 1):
        rows.extend(result)
        if time.monotonic() - last_report >= 15 or number == len(tasks):
            print(f'{label}: {number:,}/{len(tasks):,} fold-outcomes', flush=True)
            last_report = time.monotonic()
    return pd.DataFrame(rows, columns=['Fold', 'Phecode', 'ISOFeature', *FIELDS])


def combine(discovery, replication, metadata, scaling):
    # Match discovery and replication estimates
    keys = ['Fold', 'Phecode', 'ISOFeature']
    d = discovery.rename(columns={c: 'Discovery' + c for c in discovery if c not in keys})
    r = replication.rename(columns={c: 'Replication' + c for c in replication if c not in keys})
    result = d.merge(r, on=keys, how='left', validate='one_to_one')
    result['ReplicationStatus'] = result.ReplicationStatus.fillna('not_tested_discovery_gate')
    result['ReplicationBHSignificant'] = result.ReplicationBHSignificant.eq(True)
    result['ReplicatedNonlinear'] = result.DiscoveryBHSignificant & result.ReplicationBHSignificant
    result['DiscoverySites'] = result.Fold.map(lambda f: '+'.join(base.FOLDS[f][0]))
    result['ReplicationSite'] = result.Fold.map(lambda f: base.FOLDS[f][1])
    result['ISOScaleMean'] = [scaling[(f, x)][0] for f, x in zip(result.Fold, result.ISOFeature)]
    result['ISOScaleSD'] = [scaling[(f, x)][1] for f, x in zip(result.Fold, result.ISOFeature)]
    result = result.merge(metadata, on='Phecode', how='left', validate='many_to_one')
    first = ['Fold', 'DiscoverySites', 'ReplicationSite', 'Phecode', 'Outcome', 'Category', 'ISOFeature']
    result = result[first + [c for c in result if c not in first]].sort_values(keys).reset_index(drop=True)
    summary_columns = ['Phecode', 'Outcome', 'Category', 'ISOFeature', 'ReplicatedFolds', 'ReplicationSites']
    summary = []
    for (code, feature), g in result.loc[result.ReplicatedNonlinear].groupby(['Phecode', 'ISOFeature']):
        summary.append({'Phecode': code, 'Outcome': g.Outcome.iloc[0], 'Category': g.Category.iloc[0],
                        'ISOFeature': feature, 'ReplicatedFolds': len(g),
                        'ReplicationSites': ';'.join(sorted(g.ReplicationSite))})
    return result, pd.DataFrame(summary, columns=summary_columns).sort_values(
        ['ReplicatedFolds', 'ISOFeature', 'Phecode'], ascending=[False, True, True])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--phecode', action='append', help='Test selected phecodes with subset-specific BH correction')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    output = args.output_dir or ROOT / ('Nonlinear_test' if args.phecode else 'Nonlinear')
    if not args.check_only and not args.overwrite and any((output / n).exists() for n in RESULT_FILES):
        parser.error('Results already exist; use a new --output-dir or --overwrite')
    hashes = {n: base.sha256(args.input_dir / n) for n in ['cohort_complete.csv', 'merged_phewas_long.parquet']}
    patients, events, metadata = base.load_data(args.input_dir)
    print(f'Validated {len(patients):,} participants and {events.Phecode.nunique():,} recorded phecodes.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return
    codes = sorted(set(args.phecode) if args.phecode else set(events.Phecode))
    if set(codes) - set(events.Phecode):
        parser.error('Requested phecode not present in the input')
    if args.phecode:
        print('Warning: BH q-values apply only to this subset.', flush=True)
    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(codes)].groupby('Phecode')}

    # Scale before phecode-specific exclusions
    scaling = {}
    for fold, (sites, _) in base.FOLDS.items():
        train = patients.loc[patients.SiteID.isin(sites)]
        for feature in base.ISO:
            scaling[(fold, feature)] = float(train[feature].mean()), float(train[feature].std(ddof=1))
    initialize(patients, groups, scaling)
    context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=initialize, initargs=(patients, groups, scaling))
               if args.n_jobs > 1 else nullcontext(None))
    with context as pool:
        discovery = base.apply_bh(execute([(f, c, base.ISO, False) for f in base.FOLDS for c in codes], pool, 'Discovery'))

        # Replicate nonlinear discovery hits
        selected = discovery.loc[discovery.BHSignificant]
        tasks = [(f, c, g.ISOFeature.tolist(), True) for (f, c), g in selected.groupby(['Fold', 'Phecode'])]
        replication = base.apply_bh(execute(tasks, pool, 'Gated replication'))
    results, summary = combine(discovery, replication, metadata, scaling)
    if any(base.sha256(args.input_dir / n) != h for n, h in hashes.items()):
        raise RuntimeError('Input files changed during the run; no results were saved')
    output.mkdir(parents=True, exist_ok=True)

    for frame, name in [(results, RESULT_FILES[0]), (summary, RESULT_FILES[1])]:
        temporary = output / (name + '.tmp')
        frame.to_csv(temporary, index=False, encoding='utf-8-sig')
        temporary.replace(output / name)
    print(f'Completed: {len(results):,} discovery tests; {len(replication):,} gated replication tests; '
          f'{len(summary):,} replicated pairs. Saved in {output}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
