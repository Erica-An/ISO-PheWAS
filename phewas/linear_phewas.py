"""Fit Cox models by phecode."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import time
import warnings

# Limit threads per worker
for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(variable, '1')

from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from phewas.paths import WORK as ROOT

# Leave one site out
KEYS = ['SiteID', 'BDSPPatientID', 'SessionID']
SITES = ['S0001', 'I0004', 'I0006']
FOLDS = {1: (['S0001', 'I0006'], 'I0004'),
         2: (['S0001', 'I0004'], 'I0006'),
         3: (['I0004', 'I0006'], 'S0001')}

# Define ISO features and covariates
ISO = [f'ISO_{metric}_{region}' for metric in ['BP', 'PK_FREQ']
       for region in ['C_ALPHA', 'C_FASTSIGMA', 'F_SLOWSIGMA', 'O_FASTSIGMA']]
MEDS = ['benzodiazepines', 'antidepressants', 'sedatives', 'antiepileptics', 'stimulants']
PRIMARY_MODEL = 'M1'
NUMERIC_COVARIATES = ['Age', 'BMI', *MEDS]
COVARIATES = ['Age', 'Sex', 'BMI', *MEDS]

MIN_EVENTS, ALPHA = 30, 0.05
VALID = ['ok', 'ok_after_retry']
RESULT_FILES = ['linear_all_results.csv', 'linear_replicated_summary.csv']
FIT_FIELDS = ['N', 'Events', 'Status', 'DroppedConstants', 'LogHR', 'SE',
              'HR', 'CILower', 'CIUpper', 'P', 'Error']
STATE = None


def load_data(directory):
    columns = KEYS + COVARIATES + ['AHI']+ISO+['TimeToDeath', 'TimeToCensoring']
    patients = pd.read_csv(directory / 'cohort_complete.csv', usecols=columns)
    numeric = NUMERIC_COVARIATES + ['AHI'] + ISO+['TimeToDeath', 'TimeToCensoring']
    patients[numeric] = patients[numeric].apply(pd.to_numeric, errors='raise')
    if patients.empty or patients[KEYS].isna().any().any() or patients.duplicated(KEYS[:2]).any():
        raise ValueError('Expected a nonempty cohort with unique participants and complete IDs')
    if set(patients.SiteID) != set(SITES):
        raise ValueError('Expected exactly S0001, I0004, and I0006')
    if not np.isfinite(patients[NUMERIC_COVARIATES + ['AHI'] + ISO]).all().all():
        raise ValueError('Missing or nonfinite ISO values or required covariates')
    if (not patients.Sex.isin(['F', 'M']).all() or not patients[MEDS].isin([0, 1]).all().all()
            or patients.Age.lt(18).any() or patients.BMI.le(0).any() or patients.AHI.lt(0).any()):
        raise ValueError('Invalid demographic, medication, or AHI values in the supplied cohort')
    if patients.TimeToCensoring.le(0).any():
        raise ValueError('Censoring time must be positive or missing')
    for col in ['TimeToCensoring', 'TimeToDeath']:
        if not np.isfinite(patients[col].dropna()).all():
            raise ValueError(f'Nonfinite {col}')

    # Cross-check both cohort files
    long = pd.read_parquet(directory / 'merged_phewas_long.parquet',
                           columns=columns + ['Phecode', 'PhecodeString', 'PhecodeCategory', 'TimeToEvent'])
    repeated = long[columns].drop_duplicates().sort_values(KEYS).reset_index(drop=True)
    expected = patients[columns].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected.convert_dtypes(), repeated.convert_dtypes(),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)

    # Load first diagnoses by phecode
    events = long.loc[long.Phecode.notna(), KEYS + ['Phecode', 'TimeToEvent', 'PhecodeString', 'PhecodeCategory']].copy()
    if events.empty or not events.Phecode.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Expected nonempty diagnosis records with string phecodes')
    if events.duplicated(KEYS + ['Phecode']).any():
        raise ValueError('Duplicate participant-phecode records')
    events['TimeToEvent'] = pd.to_numeric(events.TimeToEvent, errors='raise')
    if not np.isfinite(events.TimeToEvent.dropna()).all():
        raise ValueError('Nonfinite disease times')
    metadata = events[['Phecode', 'PhecodeString', 'PhecodeCategory']].drop_duplicates()
    if metadata.Phecode.duplicated().any():
        raise ValueError('Conflicting names/categories for the same phecode')
    metadata = metadata.rename(columns={'PhecodeString': 'Outcome', 'PhecodeCategory': 'Category'})
    metadata['Category'] = metadata.Category.fillna('Unassigned')
    return patients.reset_index(drop=True), events[KEYS + ['Phecode', 'TimeToEvent']], metadata


def risk_set(patients, target):
    data = patients.merge(target[KEYS + ['TimeToEvent']], on=KEYS, how='left',
                          validate='one_to_one', indicator='_diagnosis')

    # Apply phecode-specific exclusions
    prevalent = data.TimeToEvent.le(0).fillna(False)
    unknown = data._diagnosis.eq('both') & data.TimeToEvent.isna()
    invalid_death = ~prevalent & ~unknown & data.TimeToDeath.le(0).fillna(False)
    counts = {'PrevalentExcluded': int(prevalent.sum()),
              'UnknownDiagnosisTimeExcluded': int(unknown.sum()),
              'NonpositiveDeathExcluded': int(invalid_death.sum())}
    data = data.loc[~prevalent & ~unknown & ~invalid_death].copy()

    # Select the earliest follow-up endpoint
    disease = data.TimeToEvent.where(data.TimeToEvent.gt(0))
    death = data.TimeToDeath.where(data.TimeToDeath.gt(0))
    censor = data.TimeToCensoring.where(data.TimeToCensoring.gt(0))
    data['time'] = pd.concat([disease, death, censor], axis=1).min(axis=1)

    # Prioritize diagnoses on tied dates
    data['event'] = (disease.notna() & (death.isna() | disease.le(death))
                     & (censor.isna() | disease.le(censor))).astype(int)
    counts['NoFollowupExcluded'] = int((~data.time.gt(0)).sum())
    risk = data.loc[data.time.gt(0)].copy()
    return risk, {**counts, 'N': len(risk), 'Events': int(risk.event.sum())}


def fit_cox(risk, feature, mean, sd, stratify_site, numeric_covariates=None):
    if not np.isfinite(sd) or sd <= 0 or risk[feature].nunique() < 2:
        return {'Status': 'zero_variance'}

    # Use discovery means and SDs
    numeric_covariates = NUMERIC_COVARIATES if numeric_covariates is None else list(numeric_covariates)
    design = risk[['time', 'event', 'SiteID', *numeric_covariates]].copy()
    design['Sex_M'] = risk.Sex.eq('M').astype(float)
    design['ISO_per_SD'] = (risk[feature] - mean) / sd
    controls = numeric_covariates + ['Sex_M']

    # Drop constant covariates
    constants = [c for c in controls if (design.groupby('SiteID')[c].nunique().max()
                                         if stratify_site else design[c].nunique()) < 2]
    design = design.drop(columns=constants + ([] if stratify_site else ['SiteID']))
    if stratify_site and design.groupby('SiteID').ISO_per_SD.nunique().max() < 2:
        return {'Status': 'zero_within_site_variance'}

    # Retry with smaller steps
    messages, errors = [], []
    for attempt, step in enumerate([0.95, 0.25, 0.10], 1):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model = CoxPHFitter(penalizer=0.0).fit(
                    design, 'time', 'event', strata='SiteID' if stratify_site else None,
                    fit_options={'max_steps': 1000, 'step_size': step})
            messages.extend(str(w.message) for w in caught)
            if any(issubclass(w.category, (ConvergenceWarning, RuntimeWarning)) for w in caught):
                continue
            estimate = model.summary.loc['ISO_per_SD']
            beta, se, p = float(estimate['coef']), float(estimate['se(coef)']), float(estimate['p'])
            with np.errstate(over='ignore', under='ignore'):
                hr, lo, hi = np.exp([beta, beta - 1.959963984540054 * se, beta+1.959963984540054*se])
            if not np.isfinite([beta, se, p, hr, lo, hi]).all() or se <= 0 or lo <= 0 or not 0 <= p <= 1:
                raise ValueError('Nonfinite or invalid ISO coefficient/inference')
            return {'Status': 'ok' if attempt == 1 else 'ok_after_retry',
                    'DroppedConstants': ';'.join(constants),
                    'LogHR': beta, 'SE': se, 'HR': hr, 'CILower': lo, 'CIUpper': hi, 'P': p,
                    'Error': ''}
        except Exception as exc:
            errors.append(f'step={step}: {type(exc).__name__}: {exc}')
    return {'Status': 'fit_failed', 'DroppedConstants': ';'.join(constants),
            'Error': ' | '.join(dict.fromkeys(messages + errors))}


def initialize(patients, event_groups, scaling):
    global STATE
    STATE = patients, event_groups, scaling


def fit_task(task):
    fold, code, features, replication = task
    patients, groups, scaling = STATE
    discovery_sites, held_out = FOLDS[fold]
    sites = [held_out] if replication else discovery_sites

    # Reuse risk sets across features
    risk, counts = risk_set(patients.loc[patients.SiteID.isin(sites)], groups[code])
    rows = []
    for feature in features:
        mean, sd = scaling[(fold, feature)]
        fit = ({'Status': 'insufficient_events'} if counts['Events'] < MIN_EVENTS
               else fit_cox(risk, feature, mean, sd, not replication))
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
    return pd.DataFrame(rows, columns=['Fold', 'Phecode', 'ISOFeature', *FIT_FIELDS])


def apply_bh(frame):
    frame = frame.copy()
    frame['BHq'], frame['BHFamilyN'], frame['BHSignificant'] = np.nan, 0, False

    # Apply BH per fold–feature pair
    for _, indices in frame.groupby(['Fold', 'ISOFeature']).groups.items():
        family = frame.loc[indices]
        valid = family.Events.ge(MIN_EVENTS) & family.Status.isin(VALID) & family.P.notna()
        frame.loc[indices, 'BHFamilyN'] = int(valid.sum())
        if valid.any():
            # Include only successful fits
            pvalues = family.loc[valid, 'P'].astype(float)
            qvalues = pd.Series(multipletests(pvalues, method='fdr_bh')[1], index=pvalues.index)
            frame.loc[qvalues.index, 'BHq'] = qvalues
    frame['BHSignificant'] = frame.BHq.lt(ALPHA)
    return frame


def combine(discovery, replication, metadata, scaling):
    keys = ['Fold', 'Phecode', 'ISOFeature']
    d = discovery.rename(columns={c: 'Discovery' + c for c in discovery if c not in keys})
    r = replication.rename(columns={c: 'Replication' + c for c in replication if c not in keys})

    result = d.merge(r, on=keys, how='left', validate='one_to_one')
    result['ReplicationStatus'] = result.ReplicationStatus.fillna('not_tested_discovery_gate')
    result['ReplicationBHSignificant'] = result.ReplicationBHSignificant.eq(True)
    result['Replicated'] = result.DiscoveryBHSignificant & result.ReplicationBHSignificant

    # Track direction concordance separately
    estimable = result.DiscoveryStatus.isin(VALID) & result.ReplicationStatus.isin(VALID)
    result['DirectionConcordant'] = pd.Series(pd.NA, index=result.index, dtype='boolean')
    result.loc[estimable, 'DirectionConcordant'] = (
        np.sign(result.loc[estimable, 'DiscoveryLogHR'].astype(float)) ==
        np.sign(result.loc[estimable, 'ReplicationLogHR'].astype(float)))
    result['DiscoverySites'] = result.Fold.map(lambda f: '+'.join(FOLDS[f][0]))
    result['ReplicationSite'] = result.Fold.map(lambda f: FOLDS[f][1])
    result['ISOScaleMean'] = [scaling[(f, x)][0] for f, x in zip(result.Fold, result.ISOFeature)]
    result['ISOScaleSD'] = [scaling[(f, x)][1] for f, x in zip(result.Fold, result.ISOFeature)]
    result = result.merge(metadata, on='Phecode', how='left', validate='many_to_one')
    first = ['Fold', 'DiscoverySites', 'ReplicationSite', 'Phecode', 'Outcome', 'Category']
    result = result[first + [c for c in result.columns if c not in first]]

    # Count replications across sites
    summary_columns = ['Phecode', 'Outcome', 'Category', 'ISOFeature', 'ReplicatedFolds',
                       'ReplicationSites', 'ConcordantReplicatedFolds']
    rows = []
    for (code, feature), group in result.loc[result.Replicated].groupby(['Phecode', 'ISOFeature']):
        rows.append({'Phecode': code, 'Outcome': group.Outcome.iloc[0], 'Category': group.Category.iloc[0],
                     'ISOFeature': feature, 'ReplicatedFolds': len(group),
                     'ReplicationSites': ';'.join(sorted(group.ReplicationSite)),
                     'ConcordantReplicatedFolds': int(group.DirectionConcordant.fillna(False).sum())})
    return (result.sort_values(keys).reset_index(drop=True),
            pd.DataFrame(rows, columns=summary_columns).sort_values(
                ['ReplicatedFolds', 'ISOFeature', 'Phecode'], ascending=[False, True, True]))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--phecode', action='append', help='Test selected phecodes with subset-specific BH correction')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    output = args.output_dir or ROOT / ('Linear_test' if args.phecode else 'Linear')
    if not args.check_only and not args.overwrite and any((output / n).exists() for n in RESULT_FILES):
        parser.error('Results already exist; use a new --output-dir or --overwrite')
    input_hashes = {n: sha256(args.input_dir / n) for n in ['cohort_complete.csv', 'merged_phewas_long.parquet']}
    patients, events, metadata = load_data(args.input_dir)
    print(f'Validated {len(patients):,} participants and {events.Phecode.nunique():,} recorded phecodes.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return
    codes = sorted(set(args.phecode) if args.phecode else set(events.Phecode))
    if set(codes) - set(events.Phecode):
        parser.error('Requested phecode not present in the input')
    if args.phecode:
        print('Warning: BH q-values apply only to this subset.', flush=True)
    groups = {c: g[KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(codes)].groupby('Phecode')}

    # Scale before phecode-specific exclusions
    scaling = {}
    for fold, (sites, _) in FOLDS.items():
        train = patients.loc[patients.SiteID.isin(sites)]
        for feature in ISO:
            scaling[(fold, feature)] = float(train[feature].mean()), float(train[feature].std(ddof=1))
    initialize(patients, groups, scaling)
    pool_context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                        initializer=initialize, initargs=(patients, groups, scaling))
                    if args.n_jobs > 1 else nullcontext(None))

    # Test all observed phecodes
    with pool_context as pool:
        discovery = apply_bh(execute([(f, c, ISO, False) for f in FOLDS for c in codes], pool, 'Discovery'))
        selected = discovery.loc[discovery.BHSignificant]

        # Replicate discovery hits only
        tasks = [(f, c, g.ISOFeature.tolist(), True) for (f, c), g in selected.groupby(['Fold', 'Phecode'])]
        replication = apply_bh(execute(tasks, pool, 'Gated replication'))
    results, summary = combine(discovery, replication, metadata, scaling)
    if any(sha256(args.input_dir / n) != digest for n, digest in input_hashes.items()):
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
