"""Refit M1 hits with AHI."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from phewas import linear_phewas as base
import numpy as np
import pandas as pd

from phewas.paths import WORK as ROOT

# Include continuous AHI in M2
M2 = [*base.NUMERIC_COVARIATES, 'AHI']
KEYS = ['Fold', 'Phecode', 'ISOFeature']
ESTIMATES = ['LogHR', 'SE', 'HR', 'CILower', 'CIUpper', 'P']
FILES = ['m1_m2_comparison.csv', 'm1_m2_summary.csv', 'm2_results.csv']
STATE = None


def initialize(patients, groups):
    global STATE
    STATE = patients, groups


def analyze(records):
    patients, groups = STATE
    first = records[0]
    fold, code = first['Fold'], first['Phecode']
    discovery_sites, held_out = base.FOLDS[fold]
    results = []

    # Keep the original risk sets
    for phase, sites in [('Discovery', discovery_sites), ('Replication', [held_out])]:
        risk, counts = base.risk_set(patients.loc[patients.SiteID.isin(sites)], groups[code])
        for original in records:
            assert counts['N'] == original[phase + 'N'] and counts['Events'] == original[phase + 'Events']
            assert counts['Events'] >= base.MIN_EVENTS
            feature, mean, sd = original['ISOFeature'], original['ISOScaleMean'], original['ISOScaleSD']

            # Reproduce M1 before adding AHI
            check = base.fit_cox(risk, feature, mean, sd, phase == 'Discovery')
            if check['Status'] not in base.VALID:
                raise ValueError(f'M1 verification failed: {fold}, {code}, {feature}, {phase}: {check}')
            saved = np.array([original[phase + field] for field in ESTIMATES], dtype=float)
            fitted = np.array([check[field] for field in ESTIMATES], dtype=float)
            np.testing.assert_allclose(fitted, saved, rtol=1e-7, atol=1e-10,
                                       err_msg=f'Stale M1 result: {fold}, {code}, {feature}, {phase}')
            fit = base.fit_cox(risk, feature, mean, sd, phase == 'Discovery', numeric_covariates=M2)
            valid = fit['Status'] in base.VALID
            row = {k: original[k] for k in ['Fold', 'DiscoverySites', 'ReplicationSite',
                                            'Phecode', 'Outcome', 'Category', 'ISOFeature']}
            row.update(Cohort=phase, N=counts['N'], Events=counts['Events'],
                       ISOScaleMean=mean, ISOScaleSD=sd, M2Status=fit['Status'],
                       M1Status=original[phase + 'Status'], M1PrimaryBHq=original[phase +'BHq'],
                       M1PrimaryBHFamilyN=original[phase + 'BHFamilyN'],
                       M2DroppedConstants=fit.get('DroppedConstants', ''),
                       M1DroppedConstants=original.get(phase + 'DroppedConstants', ''),
                       M2Error=fit.get('Error', ''), M1Reproduced=True)
            for field in ESTIMATES:
                label = 'RawP' if field == 'P' else field
                row['M2' + label] = fit.get(field, np.nan)
                row['M1' + label] = original[phase + field]
            row['DirectionMatchesM1'] = bool(np.sign(fit['LogHR']) == np.sign(row['M1LogHR'])) if valid else pd.NA
            row['M2NominalPBelow05'] = bool(fit['P'] < .05) if valid else pd.NA
            row['LogHRChange_M2minusM1'] = fit['LogHR'] - row['M1LogHR'] if valid else np.nan
            results.append(row)
    return results


def m2_table(results):
    keys = ['Fold', 'DiscoverySites', 'ReplicationSite', 'Phecode', 'Outcome',
            'Category', 'ISOFeature', 'Cohort', 'N', 'Events']
    fields = ['HR', 'CILower', 'CIUpper', 'RawP', 'LogHR', 'SE', 'Status', 'DroppedConstants', 'Error']
    return results[keys + ['M2' + f for f in fields]+['ISOScaleMean', 'ISOScaleSD']].rename(
        columns={'M2' + f: 'P' if f == 'RawP' else f for f in fields})


# Compare effect sizes and directions
def summarize(results):
    rows = []
    for _, group in results.groupby(['Phecode', 'ISOFeature'], sort=True):
        complete = group.M2Status.isin(base.VALID)
        nominal = group.M2NominalPBelow05.fillna(False).astype(bool)
        stable = group.DirectionMatchesM1.fillna(False).astype(bool)
        fold_flags = pd.DataFrame({'Fold': group.Fold, 'Valid': complete,
                                   'Nominal': nominal, 'Stable': stable}).groupby('Fold').all()
        row = {k: group.iloc[0][k] for k in ['Phecode', 'Outcome', 'Category', 'ISOFeature']}
        row.update(PrimaryReplicatedFolds=group.Fold.nunique(),
                   ReplicationSites=';'.join(sorted(group.ReplicationSite.unique())),
                   M2EstimableCohortModels=int(complete.sum()), TotalCohortModels=len(group),
                   M2BothCohortsEstimableFolds=int(fold_flags.Valid.sum()),
                   BothCohortsDirectionStableFolds=int(fold_flags.Stable.sum()),
                   M2BothCohortsNominalPBelow05Folds=int(fold_flags.Nominal.sum()),
                   MaxAbsoluteLogHRChange=group.LogHRChange_M2minusM1.abs().max())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--primary', type=Path, default=ROOT / 'Linear/linear_all_results.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Sensitivity/M1_M2')
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    if not args.check_only and not args.overwrite and any((args.output_dir / f).exists() for f in FILES):
        parser.error('Results exist; use a new output directory or --overwrite')
    paths = [args.input_dir / 'cohort_complete.csv', args.input_dir / 'merged_phewas_long.parquet',
             args.primary, Path(base.__file__), Path(__file__)]
    hashes = {str(p): base.sha256(p) for p in paths}
    primary = pd.read_csv(args.primary, dtype={'Phecode': str}, low_memory=False)
    assert not primary.duplicated(KEYS).any()
    for col in ['Replicated', 'DiscoveryBHSignificant', 'ReplicationBHSignificant']:
        assert primary[col].dtype == bool
    assert primary.Replicated.eq(primary.DiscoveryBHSignificant & primary.ReplicationBHSignificant).all()

    # Keep only replicated M1 associations
    selected = primary.loc[primary.Replicated].copy()
    assert len(selected), 'No replicated M1 associations'
    assert selected.DiscoveryStatus.isin(base.VALID).all() and selected.ReplicationStatus.isin(base.VALID).all()
    assert selected.DiscoveryBHq.lt(.05).all() and selected.ReplicationBHq.lt(.05).all()

    # Match cohorts, folds and scaling
    patients, events, metadata = base.load_data(args.input_dir)
    assert set(primary.Phecode) == set(events.Phecode)
    assert set(primary.ISOFeature) == set(base.ISO) and set(primary.Fold) == set(base.FOLDS)
    assert len(primary) == len(base.FOLDS) * len(base.ISO) * events.Phecode.nunique()
    for fold, (sites, held_out) in base.FOLDS.items():
        saved = selected.loc[selected.Fold.eq(fold)]
        assert saved.DiscoverySites.eq('+'.join(sites)).all() and saved.ReplicationSite.eq(held_out).all()
        train = patients.loc[patients.SiteID.isin(sites)]
        for row in saved.itertuples():
            np.testing.assert_allclose([row.ISOScaleMean, row.ISOScaleSD],
                                       [train[row.ISOFeature].mean(), train[row.ISOFeature].std(ddof=1)], rtol=1e-10, atol=1e-12)
    expected = selected[['Phecode', 'Outcome', 'Category']].drop_duplicates().sort_values('Phecode').reset_index(drop=True)
    actual = metadata.loc[metadata.Phecode.isin(selected.Phecode)].sort_values('Phecode').reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)
    pairs = len(selected[['Phecode', 'ISOFeature']].drop_duplicates())
    print(f'{len(patients):,} adults, {pairs} pairs, {len(selected)} fold-level replications.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return

    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(selected.Phecode)].groupby('Phecode')}
    tasks = [g.to_dict('records') for _, g in selected.groupby(['Fold', 'Phecode'])]
    initialize(patients, groups)
    context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=initialize, initargs=(patients, groups)) if args.n_jobs > 1 else nullcontext(None))
    results, last = [], time.monotonic()
    with context as pool:
        iterator = map(analyze, tasks) if pool is None else pool.map(analyze, tasks, chunksize=1)
        for i, rows in enumerate(iterator, 1):
            results.extend(rows)
            if time.monotonic() - last >= 15 or i == len(tasks):
                print(f'Completed {i}/{len(tasks)} fold-outcome groups', flush=True)
                last = time.monotonic()
    results = pd.DataFrame(results).sort_values(KEYS + ['Cohort']).reset_index(drop=True)
    assert len(results) == 2 * len(selected) and not results.duplicated(KEYS + ['Cohort']).any()
    summary = summarize(results)
    if any(base.sha256(Path(p)) != h for p, h in hashes.items()):
        raise RuntimeError('Inputs or code changed during the run; no results were saved')

    # Report nominal M2 P-values
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for frame, name in [(results, FILES[0]), (summary, FILES[1]), (m2_table(results), FILES[2])]:
        temp = args.output_dir / (name + '.tmp')
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        temp.replace(args.output_dir / name)
    qa = args.output_dir / 'QA'
    qa.mkdir(exist_ok=True)
    audit = {'InputSHA256': hashes, 'CohortN': len(patients), 'M2Covariates': [*base.COVARIATES, 'AHI'],
             'M1Covariates': base.COVARIATES, 'TargetPairs': pairs, 'PrimaryReplicatedFoldRows': len(selected),
             'PairedCohortModels': len(results), 'M2Status': results.M2Status.value_counts().to_dict(),
             'M1Reproduced': int(results.M1Reproduced.sum()), 'PrimaryValuesReused': True,
             'Multiplicity': 'M2 raw P only; M1 retains original full-family and gated BH q. No subset BH recalculation.',
             'Scope': 'Primary-replicated fold-specific associations only; no new M2 gated replication claim.'}
    (qa / 'run_audit.json').write_text(json.dumps(audit, indent=2))
    print(f'Saved {", ".join(FILES)} in {args.output_dir}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
