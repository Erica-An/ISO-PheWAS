"""Run age- and sex-stratified PheWAS."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path

from phewas import linear_phewas as base
import pandas as pd

from phewas.paths import WORK as ROOT

AGE_GROUPS = ['18-<50', '50-70', '>70']
STRATA = [(sex, age) for sex in ['F', 'M'] for age in AGE_GROUPS]
FILES = ['subset_linear_all_results.csv', 'subset_linear_replicated_summary.csv',
         'subset_cohort_summary.csv']


# Include both endpoints for 50–70
def partition(patients):
    age = patients.Age
    masks = [age.ge(18) & age.lt(50), age.ge(50) & age.le(70), age.gt(70)]
    if not pd.concat(masks, axis=1).sum(axis=1).eq(1).all():
        raise ValueError('Each adult must belong to exactly one age group')
    subsets = {(sex, label): patients.loc[patients.Sex.eq(sex) & mask].copy()
               for sex in ['F', 'M'] for label, mask in zip(AGE_GROUPS, masks)}
    if sum(map(len, subsets.values())) != len(patients):
        raise ValueError('Age-by-sex strata must partition the complete cohort')
    return subsets


def annotate(frame, sex, age):
    frame = frame.copy()
    for position, (name, value) in enumerate([('Stratum', f'{sex}_{age}'),
                                              ('Sex', sex), ('AgeGroup', age)]):
        frame.insert(position, name, value)
    return frame


def run_subset(patients, groups, metadata, codes, n_jobs):
    # Recalculate discovery scaling per stratum
    scaling = {}
    for fold, (sites, _) in base.FOLDS.items():
        discovery = patients.loc[patients.SiteID.isin(sites)]
        for feature in base.ISO:
            scaling[(fold, feature)] = float(discovery[feature].mean()), float(discovery[feature].std(ddof=1))
    base.initialize(patients, groups, scaling)
    context = (ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=base.initialize, initargs=(patients, groups, scaling))
               if n_jobs > 1 else nullcontext(None))

    # Apply BH separately per stratum
    with context as pool:
        tasks = [(fold, code, base.ISO, False) for fold in base.FOLDS for code in codes]
        discovery = base.apply_bh(base.execute(tasks, pool, 'Discovery'))
        selected = discovery.loc[discovery.BHSignificant]
        tasks = [(fold, code, g.ISOFeature.tolist(), True)
                 for (fold, code), g in selected.groupby(['Fold', 'Phecode'])]
        replication = base.apply_bh(base.execute(tasks, pool, 'Gated replication'))
    return base.combine(discovery, replication, metadata, scaling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--phecode', action='append', help='Test selected phecodes with subset-specific BH correction')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')
    output = args.output_dir or ROOT / 'Subsets' / ('Linear_test' if args.phecode else 'Linear')
    if not args.check_only and not args.overwrite and any((output / f).exists() for f in FILES):
        parser.error('Results exist; choose a new --output-dir or use --overwrite')
    if 'AHI' in base.NUMERIC_COVARIATES:
        raise ValueError('The M1 primary model must exclude AHI')
    paths = [args.input_dir / 'cohort_complete.csv', args.input_dir / 'merged_phewas_long.parquet',
             Path(base.__file__), Path(__file__)]
    hashes = {str(p): base.sha256(p) for p in paths}
    patients, events, metadata = base.load_data(args.input_dir)
    subsets = partition(patients)
    codes = sorted(set(args.phecode) if args.phecode else set(events.Phecode))
    if set(codes) - set(events.Phecode):
        parser.error('Requested phecode not present in the input')

    # Count by site (Table S7)
    counts = []
    for sex, age in STRATA:
        frame = subsets[(sex, age)]
        for site in ['All', *base.SITES]:
            counts.append({'Stratum': f'{sex}_{age}', 'Sex': sex, 'AgeGroup': age, 'SiteID': site,
                           'N': len(frame) if site == 'All' else int(frame.SiteID.eq(site).sum())})
    counts = pd.DataFrame(counts)
    print(counts.pivot(index=['Sex', 'AgeGroup'], columns='SiteID', values='N').to_string(), flush=True)
    print(f'Validated {len(patients):,} adults; {len(codes):,} phecodes; {args.n_jobs} workers.', flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return
    if args.phecode:
        print('Warning: BH q-values apply only to this subset.', flush=True)
    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.loc[events.Phecode.isin(codes)].groupby('Phecode')}
    results, summaries, audits = [], [], []

    # Test within-stratum associations (Table S8)
    for i, (sex, age) in enumerate(STRATA, 1):
        print(f'\nStratum {i}/6: {sex}, age {age}', flush=True)
        result, summary = run_subset(subsets[(sex, age)], groups, metadata, codes, args.n_jobs)
        results.append(annotate(result, sex, age))
        summaries.append(annotate(summary, sex, age))
        audits.append({'Stratum': f'{sex}_{age}', 'N': len(subsets[(sex, age)]),
                       'DiscoveryTests': len(result), 'DiscoveryStatus': result.DiscoveryStatus.value_counts().to_dict(),
                       'ReplicationStatus': result.ReplicationStatus.value_counts().to_dict(),
                       'ReplicatedPairs': len(summary), 'ReplicatedFoldRows': int(result.Replicated.sum())})

    results, summaries = pd.concat(results, ignore_index=True), pd.concat(summaries, ignore_index=True)
    assert len(results) == len(STRATA) * len(base.FOLDS) * len(codes)*len(base.ISO)
    assert not results.duplicated(['Stratum', 'Fold', 'Phecode', 'ISOFeature']).any()
    if any(base.sha256(Path(p)) != digest for p, digest in hashes.items()):
        raise RuntimeError('Inputs or code changed during the run; no results were saved')
    output.mkdir(parents=True, exist_ok=True)
    for frame, name in zip([results, summaries, counts], FILES):
        temp = output / (name + '.tmp')
        frame.to_csv(temp, index=False, encoding='utf-8-sig')
        temp.replace(output / name)
    qa = output / 'QA'
    qa.mkdir(exist_ok=True)
    audit = {'InputSHA256': hashes, 'TestOnly': bool(args.phecode), 'Phecodes': len(codes),
             'CohortN': len(patients), 'Covariates': base.COVARIATES, 'MinimumEvents': base.MIN_EVENTS,
             'BHAlpha': base.ALPHA, 'Strata': audits,
             'Multiplicity': 'Independent BH per stratum, fold and ISO; replication tests only discovery BH-selected pairs.',
             'Scaling': 'Mean and sample SD from the two discovery sites within each stratum, before risk-set exclusions.',
             'SexHandling': 'Sex is constant within each stratum and is removed by the primary fitter.',
             'ReplicationRule': 'Both BH gates; direction concordance is reported separately, as in the primary analysis.'}
    (qa / 'run_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'\nSaved {", ".join(FILES)} in {output}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
