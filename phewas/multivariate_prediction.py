"""Evaluate five-year predictions by stratum."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from phewas.paths import PREDICTION as ROOT
from phewas.paths import WORK as PROJECT
from phewas import prediction_utils as shared
import numpy as np
import pandas as pd

base = shared.base

AGE_GROUPS = ['18-<50', '50-70', '>70']
STRATA = [(sex, age) for sex in ['F', 'M'] for age in AGE_GROUPS]
STATE = None


def subgroup_mask(data, sex, age_group):
    age = data.Age
    masks = {'18-<50': age.ge(18) & age.lt(50),
             '50-70': age.ge(50) & age.le(70), '>70': age.gt(70)}
    return data.Sex.eq(sex) & masks[age_group]


def cohort_counts(patients):
    masks = [subgroup_mask(patients, sex, age) for sex, age in STRATA]
    if not pd.concat(masks, axis=1).sum(axis=1).eq(1).all():
        raise ValueError('Every adult must belong to exactly one sex-age stratum')
    rows = []
    for (sex, age), mask in zip(STRATA, masks):
        for site in ['All', *base.SITES]:
            selected = mask if site == 'All' else mask & patients.SiteID.eq(site)
            rows.append({'Sex': sex, 'AgeBin': age, 'SiteID': site, 'Participants': int(selected.sum())})
    return pd.DataFrame(rows)


def initialize(patients, groups, n_bootstrap, seed):
    global STATE
    STATE = patients, groups, n_bootstrap, seed


def analyze(code):
    patients, groups, n_bootstrap, seed = STATE

    # Convert follow-up to years
    data, _ = base.risk_set(patients, groups[code])
    data['time'] = data.time / shared.DAYS_PER_YEAR
    data['Sex_M'] = data.Sex.eq('M').astype(float)
    eligible = {stratum: [] for stratum in STRATA}
    site_rows, audits = [], []

    # Leave one site out
    for fold, (training_sites, held_out) in base.FOLDS.items():
        train = data.loc[data.SiteID.isin(training_sites)].reset_index(drop=True)
        test = data.loc[data.SiteID.eq(held_out)].reset_index(drop=True)
        common = {'Fold': fold, 'TrainingSites': '+'.join(training_sites), 'TestSite': held_out,
                  'Phecode': code, 'TrainN': len(train), 'TrainEvents': int(train.event.sum())}
        scores, fit_error = None, ''
        audit = {**common, 'Status': 'insufficient_train_events',
                 'BaselineStatus': 'not_fitted', 'ISOStatus': 'not_fitted'}

        # Pool strata for training
        if train.event.sum() >= shared.MIN_TRAIN_EVENTS:
            s0, fit0 = shared.fit_predict(train, test, False)
            s1, fit1 = (shared.fit_predict(train, test, True) if s0 is not None else
                        (None, {'Status': 'not_tested_baseline_failed', 'Error': '', 'DroppedConstants': ''}))
            audit.update(Status='ok' if s0 is not None and s1 is not None else 'fit_failed',
                         **{'Baseline' + k: v for k, v in fit0.items()},
                         **{'ISO' + k: v for k, v in fit1.items()})

            # Check censoring at five years
            if audit['Status'] == 'ok':
                try:
                    y_train = shared.Surv.from_arrays(train.event.astype(bool), train.time)
                    censoring = shared.CensoringDistributionEstimator().fit(y_train)
                    if train.time.max() <= shared.HORIZON or censoring.predict_proba([shared.HORIZON])[0] <= 0:
                        raise ValueError('Training censoring distribution does not support 5 years')
                    scores = s0, s1
                except Exception as exc:
                    fit_error = f'{type(exc).__name__}: {exc}'
                    audit.update(Status='ipcw_unavailable', Error=fit_error)
        audits.append(audit)

        # Evaluate held-out participants by stratum
        for sex, age in STRATA:
            mask = subgroup_mask(test, sex, age)
            group = test.loc[mask]
            cases = int((group.event.eq(1) & group.time.le(shared.HORIZON)).sum())
            controls = int(group.time.gt(shared.HORIZON).sum())
            row = {**common, 'Sex': sex, 'AgeBin': age, 'TestN': len(group),
                   'TestEvents': int(group.event.sum()), 'Cases5y': cases, 'Controls5y': controls}
            if scores is None:
                site_rows.append({**row, 'Status': audit['Status'], 'Error': fit_error})
                continue
            if cases < shared.MIN_CASES or controls < shared.MIN_CONTROLS:
                site_rows.append({**row, 'Status': 'insufficient_5y_cases_or_controls'})
                continue
            try:
                result = shared.evaluate(group, scores[0][mask.to_numpy()], scores[1][mask.to_numpy()],
                                         y_train, censoring)
                eligible[(sex, age)].append({**result, 'site': held_out, 'n': len(group),
                                             'cases': cases, 'controls': controls})
                site_rows.append({**row, **{k: result[k] for k in shared.METRICS}, 'Status': 'ok'})
            except Exception as exc:
                site_rows.append({**row, 'Status': 'metric_error', 'Error': f'{type(exc).__name__}: {exc}'})

    # Pool sites within strata
    summary = []
    for sex, age in STRATA:
        group = data.loc[subgroup_mask(data, sex, age)]
        folds = eligible[(sex, age)]
        row = {'Phecode': code, 'Sex': sex, 'AgeBin': age, 'NAllSites': len(group),
               'EventsAllSites': int(group.event.sum()),
               'Cases5yAllSites': int((group.event.eq(1) & group.time.le(shared.HORIZON)).sum()),
               'Controls5yAllSites': int(group.time.gt(shared.HORIZON).sum()),
               'ValidSites': ';'.join(sorted(f['site'] for f in folds)), 'NValidSites': len(folds),
               'NValidSitesParticipants': sum(f['n'] for f in folds),
               'Cases5yValidSites': sum(f['cases'] for f in folds),
               'Controls5yValidSites': sum(f['controls'] for f in folds)}
        if len(folds) < shared.MIN_SITES:
            summary.append({**row, 'Status': 'insufficient_valid_sites'})
            continue

        # Weight eligible sites equally
        row.update({k: float(np.mean([f[k] for f in folds])) for k in shared.METRICS})
        try:
            # Seed by phecode and stratum
            key = f'{seed}|{code}|{sex}|{age}'.encode()
            rng_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
            summary.append({**row, **shared.paired_bootstrap(folds, n_bootstrap, rng_seed), 'Status': 'ok'})
        except Exception as exc:
            summary.append({**row, 'Status': 'bootstrap_error', 'Error': f'{type(exc).__name__}: {exc}'})
    return summary, site_rows, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=PROJECT / 'datasets')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--n-bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--phecode', action='append', help='Test selected phecodes with subset-specific BH correction')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if min(args.n_jobs, args.n_bootstrap) < 1:
        parser.error('Jobs and bootstrap count must be positive')
    if base.PRIMARY_MODEL != 'M1' or 'AHI' in shared.BASELINE:
        parser.error('Expected M1 baseline covariates in the shared prediction module')

    # Separate outputs for test subsets
    output = args.output_dir or ROOT / ('QA/TestResults' if args.phecode else 'Results')
    output = output.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        parser.error('Save outputs in a subfolder of this six-stratum analysis folder')
    if args.phecode and output == (ROOT / 'Results').resolve():
        parser.error('Test-subset results cannot be saved in the full Results folder')
    if not args.check_only and not args.overwrite and any((output / n).exists() for n in shared.RESULT_FILES):
        parser.error('Results already exist; choose another subfolder or use --overwrite')
    paths = [args.input_dir / 'cohort_complete.csv', args.input_dir / 'merged_phewas_long.parquet',
             Path(base.__file__), Path(base.__file__).with_name('nonlinear_phewas.py'), Path(shared.__file__), Path(__file__)]
    hashes = {str(p.resolve()): base.sha256(p) for p in paths}
    patients, events, metadata = base.load_data(args.input_dir)
    counts = cohort_counts(patients)
    print(counts.loc[counts.SiteID.eq('All'), ['Sex', 'AgeBin', 'Participants']].to_string(index=False), flush=True)
    print(f'Validated {len(patients):,} adults and {events.Phecode.nunique():,} recorded phecodes.', flush=True)
    if args.check_only:
        print('Inputs and age groups verified. Validation only.')
        return
    codes = sorted(set(args.phecode) if args.phecode else set(events.Phecode))
    if set(codes) - set(events.Phecode):
        parser.error('Requested phecode is absent from the input')
    if args.phecode:
        print('Warning: BH q-values apply only to this subset.', flush=True)

    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(codes)].groupby('Phecode')}
    initialize(patients, groups, args.n_bootstrap, args.seed)
    context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=initialize, initargs=(patients, groups, args.n_bootstrap, args.seed))
               if args.n_jobs > 1 else nullcontext(None))
    summaries, sites, audits, last = [], [], [], time.monotonic()
    with context as pool:
        iterator = map(analyze, codes) if pool is None else pool.map(analyze, codes, chunksize=1)
        for number, (a, b, c) in enumerate(iterator, 1):
            summaries.extend(a)
            sites.extend(b)
            audits.extend(c)
            if time.monotonic() - last >= 15 or number == len(codes):
                print(f'Processed {number:,}/{len(codes):,} outcomes', flush=True)
                last = time.monotonic()

    # Apply BH within each stratum
    frames = [shared.add_bh(pd.DataFrame(summaries)), pd.DataFrame(sites), pd.DataFrame(audits)]
    for field in shared.METRICS:
        if field not in frames[1]:
            frames[1][field] = np.nan
    assert [len(f) for f in frames] == [6 * len(codes), 18 * len(codes), 3*len(codes)]
    if any(base.sha256(Path(p)) != digest for p, digest in hashes.items()):
        raise RuntimeError('Inputs or code changed during the run; no results were saved')

    output.mkdir(parents=True, exist_ok=True)
    for frame, name in zip(frames, shared.RESULT_FILES):
        frame = frame.merge(metadata, on='Phecode', how='left', validate='many_to_one')
        first = (['Fold', 'TrainingSites', 'TestSite'] if 'Fold' in frame else []) + ['Phecode', 'Outcome', 'Category']
        frame = frame[first + [c for c in frame if c not in first]]
        frame = frame.sort_values([c for c in ['Phecode', 'Sex', 'AgeBin', 'Fold'] if c in frame])
        temporary = output / (name + '.tmp')
        frame.to_csv(temporary, index=False, encoding='utf-8-sig')
        temporary.replace(output / name)
    qa = output / 'QA'
    qa.mkdir(exist_ok=True)
    counts.to_csv(qa / 'cohort_strata.csv', index=False)
    summary = frames[0]
    audit = {'CompletedUTC': datetime.now(timezone.utc).isoformat(), 'TestOnly': bool(args.phecode),
             'InputAndCodeSHA256': hashes, 'CohortN': len(patients), 'Phecodes': len(codes),
             'AgeGroups': AGE_GROUPS, 'Training': 'All eligible adults from the two training sites.',
             'BaselineCovariates': base.COVARIATES, 'AddedFeatures': base.ISO,
             'MinimumTrainingEvents': shared.MIN_TRAIN_EVENTS, 'MinimumCases5y': shared.MIN_CASES,
             'MinimumControls5y': shared.MIN_CONTROLS, 'MinimumValidSites': shared.MIN_SITES,
             'BootstrapReplicates': args.n_bootstrap, 'Seed': args.seed, 'Workers': args.n_jobs,
             'Bootstrap': 'Paired held-out participants within site; fitted models and IPCW fixed.',
             'Multiplicity': 'BH across successful outcomes separately in each of six sex-age strata; no association screening.',
             'SummaryRows': len(summary), 'ValidComparisons': int(summary.Status.eq('ok').sum()),
             'SignificantImprovements': int((summary.BHSignificant & summary.ISOImprovesTdAUC).sum()),
             'SummaryStatus': summary.Status.value_counts().to_dict()}
    (qa / 'run_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(f'Completed: {audit["ValidComparisons"]:,} valid comparisons; '
          f'{audit["SignificantImprovements"]} BH-significant improvements. Saved in {output}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
