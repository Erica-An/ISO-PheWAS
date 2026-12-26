"""Run the AHI-adjusted PheWAS."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

from phewas import linear_phewas as base
import pandas as pd

from phewas.paths import WORK as ROOT

# Include continuous AHI in M2
M2 = [*base.NUMERIC_COVARIATES, 'AHI']
STATE = None


def initialize(patients, groups, scaling):
    global STATE
    STATE = patients, groups, scaling


def fit_task(task):
    fold, code, features, replication = task
    patients, groups, scaling = STATE
    discovery_sites, held_out = base.FOLDS[fold]
    sites = [held_out] if replication else discovery_sites

    # Reuse M1 risk sets
    risk, counts = base.risk_set(patients.loc[patients.SiteID.isin(sites)], groups[code])
    rows = []
    for feature in features:
        mean, sd = scaling[(fold, feature)]
        fit = ({'Status': 'insufficient_events'} if counts['Events'] < base.MIN_EVENTS
               else base.fit_cox(risk, feature, mean, sd, not replication, numeric_covariates=M2))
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
    return pd.DataFrame(rows, columns=['Fold', 'Phecode', 'ISOFeature', *base.FIT_FIELDS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Linear_M2')
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    if base.PRIMARY_MODEL != 'M1' or 'AHI' in base.NUMERIC_COVARIATES:
        parser.error('Expected the existing M1 version of linear_phewas.py')

    # Keep Table S5 refits separate
    protected = [ROOT / 'Linear', ROOT / 'Sensitivity/M1_M2']
    if args.output_dir.resolve() in [p.resolve() for p in protected]:
        parser.error('Use a separate output directory for full M2 results')
    if not args.check_only and not args.overwrite and any(
            (args.output_dir / name).exists() for name in base.RESULT_FILES):
        parser.error('Results already exist; use a new --output-dir or --overwrite')
    paths = [args.input_dir / 'cohort_complete.csv', args.input_dir / 'merged_phewas_long.parquet',
             Path(base.__file__), Path(__file__)]
    hashes = {str(p.resolve()): base.sha256(p) for p in paths}
    patients, events, metadata = base.load_data(args.input_dir)
    codes = sorted(events.Phecode.unique())
    print(f'M2: validated {len(patients):,} participants and {len(codes):,} recorded phecodes.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return

    # Calculate discovery means and SDs
    groups = {code: group[base.KEYS + ['TimeToEvent']] for code, group in events.groupby('Phecode')}
    scaling = {}
    for fold, (sites, _) in base.FOLDS.items():
        train = patients.loc[patients.SiteID.isin(sites)]
        for feature in base.ISO:
            scaling[(fold, feature)] = float(train[feature].mean()), float(train[feature].std(ddof=1))
    initialize(patients, groups, scaling)
    context = (ProcessPoolExecutor(max_workers=args.n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=initialize, initargs=(patients, groups, scaling))
               if args.n_jobs > 1 else nullcontext(None))
    print(f'Running full M2 with {args.n_jobs} worker(s).', flush=True)

    # Run the full M2 screen
    with context as pool:
        tasks = [(fold, code, base.ISO, False) for fold in base.FOLDS for code in codes]
        discovery = base.apply_bh(execute(tasks, pool, 'M2 discovery'))

        # Use M2 discovery q-values
        selected = discovery.loc[discovery.BHSignificant]
        tasks = [(fold, code, group.ISOFeature.tolist(), True)
                 for (fold, code), group in selected.groupby(['Fold', 'Phecode'])]
        replication = base.apply_bh(execute(tasks, pool, 'M2 gated replication'))
    results, summary = base.combine(discovery, replication, metadata, scaling)
    if any(base.sha256(Path(path)) != digest for path, digest in hashes.items()):
        raise RuntimeError('Inputs or code changed during the run; no results were saved')

    audit = {
        'Model': 'M2', 'CompletedUTC': datetime.now(timezone.utc).isoformat(),
        'InputAndCodeSHA256': hashes, 'CohortN': len(patients), 'RecordedPhecodes': len(codes),
        'Covariates': [*base.COVARIATES, 'AHI'], 'ISOFeatures': base.ISO,
        'SiteHandling': 'Site-stratified discovery; single-site replication.',
        'MinimumEventsPerCohort': base.MIN_EVENTS, 'Alpha': base.ALPHA,
        'DiscoveryBH': 'All valid M2 outcome tests within each fold and ISO feature.',
        'ReplicationBH': 'Valid M2 replication tests selected by M2 discovery BH q < 0.05, within each fold and ISO feature.',
        'ReplicationRule': 'Both M2 discovery and replication BH q < 0.05; direction concordance reported separately.',
        'Workers': args.n_jobs, 'DiscoveryTests': len(discovery),
        'GatedReplicationTests': len(replication), 'ReplicatedPairs': len(summary),
        'ThreeFoldReplicatedPairs': int(summary.ReplicatedFolds.eq(3).sum()),
        'DiscoveryStatus': discovery.Status.value_counts().to_dict(),
        'ReplicationStatus': replication.Status.value_counts().to_dict(),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Export Table S9 results
    for frame, name in [(results, base.RESULT_FILES[0]), (summary, base.RESULT_FILES[1])]:
        temporary = args.output_dir / (name + '.tmp')
        frame.to_csv(temporary, index=False, encoding='utf-8-sig')
        temporary.replace(args.output_dir / name)
    qa = args.output_dir / 'QA'
    qa.mkdir(exist_ok=True)
    temporary = qa / 'run_audit.json.tmp'
    temporary.write_text(json.dumps(audit, indent=2), encoding='utf-8')
    temporary.replace(qa / 'run_audit.json')
    print(f'Completed M2: {len(results):,} discovery tests; {len(replication):,} gated replication tests; '
          f'{len(summary):,} replicated pairs ({audit["ThreeFoldReplicatedPairs"]} in all three folds). '
          f'Saved in {args.output_dir}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
