"""Compare cubic spline specifications."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from phewas import nonlinear_phewas as nonlinear
from phewas import linear_phewas as base
import numpy as np
import pandas as pd
from scipy.stats import chi2

from phewas.paths import WORK as ROOT

KEYS = ['Fold', 'Phecode', 'ISOFeature']
FIRST = ['Fold', 'DiscoverySites', 'ReplicationSite', 'Phecode', 'Outcome', 'Category', 'ISOFeature']
DFS, HORIZON = [3, 4, 5], 5 * 365.25
STATS = ['LinearLogLikelihood', 'SplineLogLikelihood', 'LinearAIC', 'SplineAIC', 'DeltaAIC', 'LR', 'DF', 'P']
FILES = ['spline_comparison.csv', 'spline_summary.csv', 'spline_curves.csv']
STATE = None


def initialize(patients, groups):
    global STATE
    STATE = patients, groups


def design(risk, feature, mean, sd, stratified):
    # Use identical covariates across models
    frame = risk[['time', 'event', 'SiteID', *base.NUMERIC_COVARIATES]].copy()
    frame['Sex_M'] = risk.Sex.eq('M').astype(float)
    frame['ISO_per_SD'] = (risk[feature] - mean) / sd
    controls = base.NUMERIC_COVARIATES + ['Sex_M']
    dropped = [c for c in controls if (frame.groupby('SiteID')[c].nunique().max()
                                       if stratified else frame[c].nunique()) < 2]
    controls = [c for c in controls if c not in dropped]
    frame = frame.drop(columns=dropped + ([] if stratified else ['SiteID']))
    return frame, (' + ' + ' + '.join(controls)) if controls else '', ';'.join(dropped)


def probability_curve(model, data, grid):
    """Average five-year probabilities across participants."""
    if data.time.max() < HORIZON:
        raise ValueError('Insufficient follow-up support for five-year curves')

    # Use median ISO as reference
    reference = data.copy()
    reference['ISO_per_SD'] = float(data.ISO_per_SD.median())
    survival = model.predict_survival_function(reference, times=[HORIZON]).iloc[0].to_numpy(float)
    template = pd.concat([reference.iloc[[0]]] * len(grid), ignore_index=True)
    template['ISO_per_SD'] = grid

    def matrix(frame):
        values = model.regressors.transform_df(frame)
        return (values['beta_'] if isinstance(values.columns, pd.MultiIndex) else values).loc[:, model.params_.index].to_numpy()
    contrast = (matrix(template) - matrix(reference.iloc[[0]])) @ model.params_.to_numpy()
    if not np.isfinite(contrast).all() or np.abs(contrast).max() > 700:
        raise ValueError('Unstable spline contrast')
    curve = 100 * (1 - np.power(survival[:, None], np.exp(contrast)).mean(axis=0))
    if not np.isfinite(curve).all() or np.any((curve < -1e-8) | (curve > 100 + 1e-8)):
        raise ValueError('Invalid predicted probability')
    return curve


def analyze(original):
    patients, groups = STATE
    fold, code, feature = original['Fold'], original['Phecode'], original['ISOFeature']
    mean, sd = original['ISOScaleMean'], original['ISOScaleSD']

    # Rebuild both risk sets
    arms, limits = [], []
    for phase, sites in [('Discovery', base.FOLDS[fold][0]), ('Replication', [base.FOLDS[fold][1]])]:
        risk, counts = base.risk_set(patients.loc[patients.SiteID.isin(sites)], groups[code])
        assert counts['N'] == original[phase + 'N'] and counts['Events'] == original[phase + 'Events']
        assert counts['Events'] >= base.MIN_EVENTS
        for name in ['PrevalentExcluded', 'UnknownDiagnosisTimeExcluded', 'NonpositiveDeathExcluded', 'NoFollowupExcluded']:
            assert counts[name] == original[phase + name]
        frame, adjustment, dropped = design(risk, feature, mean, sd, phase == 'Discovery')
        arms.append((phase, frame, adjustment, dropped, counts))
        limits.append(np.quantile(frame.ISO_per_SD, [.05, .95]))

    # Intersect the central 90% ranges
    lower, upper = max(x[0] for x in limits), min(x[1] for x in limits)
    if not lower < upper:
        raise ValueError('No shared central ISO range for discovery and replication')
    grid = np.linspace(lower, upper, 60)
    rows, curves = [], []

    # Compare against the linear model
    for phase, data, adjustment, dropped, counts in arms:
        stratified = phase == 'Discovery'
        linear, ls, le = nonlinear.fit_model(data, 'ISO_per_SD' + adjustment, stratified)
        if linear is None:
            raise RuntimeError(f'Cannot reproduce primary linear comparator: {fold}, {code}, {feature}, {phase}: {le}')
        np.testing.assert_allclose([linear.log_likelihood_, linear.AIC_partial_],
                                   [original[phase + 'LinearLogLikelihood'], original[phase +'LinearAIC']], rtol=1e-10, atol=1e-7)
        boundaries = np.quantile(data.ISO_per_SD, [0, 1]).astype(float)
        np.testing.assert_allclose(boundaries, [original[phase + 'KnotLower'], original[phase + 'KnotUpper']], rtol=1e-10, atol=1e-12)
        for df in DFS:
            knots = np.quantile(data.ISO_per_SD, np.linspace(0, 1, df - 1)[1:-1]).tolist()
            row = {k: original[k] for k in FIRST}
            row.update(Cohort=phase, SplineDF=df, LRTDF=df - 1, N=counts['N'], Events=counts['Events'],
                       ISOScaleMean=mean, ISOScaleSD=sd, KnotLower=boundaries[0], KnotInterior=json.dumps(knots),
                       KnotUpper=boundaries[1], DroppedConstants=dropped, LinearStatus=ls,
                       LinearLogLikelihood=float(linear.log_likelihood_), LinearAIC=float(linear.AIC_partial_),
                       PrimaryDF4Reproduced=pd.NA, PrimaryBHq=original[phase + 'BHq'] if df == 4 else np.nan,
                       PrimaryBHFamilyN=original[phase + 'BHFamilyN'] if df == 4 else np.nan,
                       CurveStatus='not_available', CurveError='')
            if data.ISO_per_SD.nunique() < df + 1 or not np.all(np.diff([boundaries[0], *knots, boundaries[1]]) > 0):
                if df == 4:
                    raise ValueError('Primary spline support changed')
                rows.append({**row, 'Status': 'insufficient_spline_support', 'Error': ''})
                continue
            formula = (f'bs(ISO_per_SD, degree=3, knots={knots!r}, include_intercept=False, '
                       f'lower_bound={boundaries[0].item()!r}, upper_bound={boundaries[1].item()!r})' + adjustment)
            spline, ss, se = nonlinear.fit_model(data, formula, stratified)
            row['SplineStatus'] = ss
            if spline is None:
                if df == 4:
                    raise RuntimeError('Primary df=4 spline could not be reproduced: ' + se)
                rows.append({**row, 'Status': 'fit_failed', 'Error': se})
                continue
            ll0, ll1 = float(linear.log_likelihood_), float(spline.log_likelihood_)
            test_df = len(spline.params_) - len(linear.params_)
            if test_df != df - 1 or ll1 < ll0 - 1e-7:
                raise ValueError(f'Invalid nested comparison: spline df={df}, LRT df={test_df}, LL difference={ll1-ll0}')
            lr = max(0., 2 * (ll1 - ll0))
            values = dict(LinearLogLikelihood=ll0, SplineLogLikelihood=ll1,
                          LinearAIC=float(linear.AIC_partial_), SplineAIC=float(spline.AIC_partial_),
                          DeltaAIC=float(linear.AIC_partial_ - spline.AIC_partial_), LR=lr, DF=test_df, P=float(chi2.sf(lr, test_df)))
            np.testing.assert_allclose(values['DeltaAIC'], lr - 2 * test_df, rtol=1e-10, atol=1e-7)
            if df == 4:
                np.testing.assert_allclose([values[k] for k in STATS], [original[phase + k] for k in STATS], rtol=1e-7, atol=1e-9)
                np.testing.assert_allclose(knots[0], original[phase + 'KnotInterior'], rtol=1e-10, atol=1e-12)
                values = {k: original[phase + k] for k in STATS}
                row['PrimaryDF4Reproduced'] = True
            row.update({('RawP' if k == 'P' else 'LRTDF' if k == 'DF' else k): v for k, v in values.items()})
            row.update(Status=('ok_after_retry' if 'ok_after_retry' in (ls, ss) else 'ok'), Error='',
                       NominalNonlinearPBelow05=bool(row['RawP'] < .05), SplineAICLowerThanLinear=bool(row['DeltaAIC'] > 0))

            # Predict on a shared grid
            try:
                curve = probability_curve(spline, data, grid)
                identity = {k: row[k] for k in FIRST + ['Cohort', 'SplineDF']}
                curves.extend({**identity, 'ISOZ': float(z), 'ISOValue': float(mean + sd * z),
                               'Adjusted5YearProbabilityPercent': float(y)} for z, y in zip(grid, curve))
                row['CurveStatus'] = 'ok'
            except Exception as exc:
                row.update(CurveStatus='curve_failed', CurveError=f'{type(exc).__name__}: {exc}')
            rows.append(row)
    return rows, curves


def summarize(results):
    rows = []
    for _, group in results.groupby(['Phecode', 'ISOFeature', 'SplineDF'], sort=True):
        valid = group.Status.isin(base.VALID)
        nominal = group.NominalNonlinearPBelow05.fillna(False).astype(bool)
        aic = group.SplineAICLowerThanLinear.fillna(False).astype(bool)
        flags = pd.DataFrame({'Fold': group.Fold, 'Valid': valid, 'Nominal': nominal, 'AIC': aic}).groupby('Fold').all()
        row = {k: group.iloc[0][k] for k in ['Phecode', 'Outcome', 'Category', 'ISOFeature', 'SplineDF']}
        row.update(PrimaryReplicatedFolds=group.Fold.nunique(), TotalCohortModels=len(group),
                   EstimableCohortModels=int(valid.sum()), BothCohortsEstimableFolds=int(flags.Valid.sum()),
                   BothCohortsNominalNonlinearFolds=int(flags.Nominal.sum()),
                   BothCohortsSplineAICLowerFolds=int(flags.AIC.sum()),
                   MinDeltaAIC=group.DeltaAIC.min(), MaxDeltaAIC=group.DeltaAIC.max(), MaxRawP=group.RawP.max())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--primary', type=Path, default=ROOT / 'Nonlinear/nonlinear_all_results.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Sensitivity/Nonlinear')
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    if not args.check_only and not args.overwrite and any((args.output_dir / f).exists() for f in FILES):
        parser.error('Results exist; use another output directory or --overwrite')
    paths = [args.input_dir / 'cohort_complete.csv', args.input_dir / 'merged_phewas_long.parquet',
             args.primary, Path(base.__file__), Path(nonlinear.__file__), Path(__file__)]
    hashes = {str(p): base.sha256(p) for p in paths}
    primary = pd.read_csv(args.primary, dtype={'Phecode': str}, low_memory=False)
    assert not primary.duplicated(KEYS).any()
    for c in ['ReplicatedNonlinear', 'DiscoveryBHSignificant', 'ReplicationBHSignificant']:
        assert primary[c].dtype == bool
    assert primary.ReplicatedNonlinear.eq(primary.DiscoveryBHSignificant & primary.ReplicationBHSignificant).all()

    # Select replicated nonlinear associations
    selected = primary.loc[primary.ReplicatedNonlinear].copy()
    assert len(selected)
    for phase in ['Discovery', 'Replication']:
        assert selected[phase + 'Status'].isin(base.VALID).all() and selected[phase + 'BHq'].lt(.05).all()
        assert selected[phase + 'DF'].eq(3).all(), 'Expected df=4 primary splines'

    # Match folds and scaling
    patients, events, metadata = base.load_data(args.input_dir)
    assert set(primary.Phecode) == set(events.Phecode) and set(primary.ISOFeature) == set(base.ISO)
    assert set(primary.Fold) == set(base.FOLDS)
    assert len(primary) == len(base.FOLDS) * len(base.ISO) * events.Phecode.nunique()
    for row in selected.itertuples():
        sites, held_out = base.FOLDS[row.Fold]
        assert row.DiscoverySites == '+'.join(sites) and row.ReplicationSite == held_out
        train = patients.loc[patients.SiteID.isin(sites), row.ISOFeature]
        np.testing.assert_allclose([row.ISOScaleMean, row.ISOScaleSD], [train.mean(), train.std(ddof=1)], rtol=1e-10, atol=1e-12)
    expected = selected[['Phecode', 'Outcome', 'Category']].drop_duplicates().sort_values('Phecode').reset_index(drop=True)
    actual = metadata.loc[metadata.Phecode.isin(selected.Phecode)].sort_values('Phecode').reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    pairs = len(selected[['Phecode', 'ISOFeature']].drop_duplicates())
    print(f'{len(patients):,} adults, {pairs} pairs, {len(selected)} fold-level replications.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return
    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(selected.Phecode)].groupby('Phecode')}
    initialize(patients, groups)
    context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=initialize, initargs=(patients, groups)) if args.n_jobs > 1 else nullcontext(None))
    results, curves, last = [], [], time.monotonic()
    with context as pool:
        tasks = selected.to_dict('records')
        iterator = map(analyze, tasks) if pool is None else pool.map(analyze, tasks, chunksize=1)
        for i, (stats, points) in enumerate(iterator, 1):
            results.extend(stats)
            curves.extend(points)
            if time.monotonic() - last >= 15 or i == len(tasks):
                print(f'Completed {i}/{len(tasks)} fold-specific associations', flush=True)
                last = time.monotonic()
    results = pd.DataFrame(results).sort_values(KEYS + ['Cohort', 'SplineDF']).reset_index(drop=True)
    assert len(results) == len(selected) * 2 * len(DFS) and not results.duplicated(KEYS+['Cohort', 'SplineDF']).any()
    curves = pd.DataFrame(curves, columns=FIRST + ['Cohort', 'SplineDF', 'ISOZ', 'ISOValue', 'Adjusted5YearProbabilityPercent'])
    curves = curves.sort_values(KEYS + ['Cohort', 'SplineDF', 'ISOZ']).reset_index(drop=True)
    if any(base.sha256(Path(p)) != h for p, h in hashes.items()):
        raise RuntimeError('Input or code changed during the run; no results were saved')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for frame, name in zip([results, summarize(results), curves], FILES):
        temp = args.output_dir / (name + '.tmp')
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        temp.replace(args.output_dir / name)
    qa = args.output_dir / 'QA'
    qa.mkdir(exist_ok=True)
    audit = {'InputSHA256': hashes, 'CohortN': len(patients), 'Covariates': base.COVARIATES,
             'PrimaryPairs': pairs, 'PrimaryReplicatedFoldRows': len(selected), 'SplineDF': DFS,
             'CohortModelsPerDF': len(selected) * 2, 'PrimaryDF4Reproduced': int(results.PrimaryDF4Reproduced.eq(True).sum()),
             'FitStatuses': results.groupby('SplineDF').Status.value_counts().to_dict(),
             'CurveStatuses': results.CurveStatus.value_counts().to_dict(),
             'Multiplicity': 'Raw LRT P for df=3/5; original primary BH q retained only for df=4. No subset BH.',
             'CurveDefinition': 'Point estimates of mean 1-S(5y), not competing-risk cumulative incidence; no bootstrap intervals.',
             'CurveRange': 'Shared discovery/replication 5th-95th percentile intersection per fold/association; 60 points.'}
    audit['FitStatuses'] = {f'df={df};{status}': n for (df, status), n in audit['FitStatuses'].items()}
    (qa / 'run_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'Saved three result tables in {args.output_dir}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
