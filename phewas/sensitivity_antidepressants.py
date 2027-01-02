"""Repeat M1 in participants without a recorded antidepressant prescription."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(variable, '1')

from phewas import linear_phewas as base
from phewas import nonlinear_phewas as spline
from phewas import stratified_phewas as subsets
from phewas.paths import WORK as ROOT
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

INPUTS = ['cohort_complete.csv', 'merged_phewas_long.parquet']
COVARIATES = [c for c in base.COVARIATES if c != 'antidepressants']
KEYS = ['Fold', 'Phecode', 'ISOFeature']
SOURCES = {'Linear': ('Linear', base.RESULT_FILES),
           'Nonlinear': ('Nonlinear', spline.RESULT_FILES),
           'Subsets': ('Subsets/Linear', subsets.FILES)}
PAIR = ['Phecode', 'ISOFeature']
DEPRESSION = ['296.2', '296.22']


def load_cohort(input_dir):
    patients, events, metadata = base.load_data(input_dir)
    keep = patients.loc[patients.antidepressants.eq(0)].copy()
    if not len(keep) or set(keep.SiteID) != set(base.SITES) or not keep.antidepressants.eq(0).all():
        raise ValueError('Expected all three sites and antidepressants = 0 in the restricted cohort')

    # Retain all phecodes from the original cohort
    events = events.merge(keep[base.KEYS], on=base.KEYS, how='inner', validate='many_to_one')
    codes = sorted(metadata.Phecode)
    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.groupby('Phecode')}
    empty = events[base.KEYS + ['TimeToEvent']].iloc[:0]
    for code in codes:
        groups.setdefault(code, empty)
    print(f'Included {len(keep):,}/{len(patients):,} participants. '
          f'Observed {events.Phecode.nunique():,}/{len(codes):,} phecodes.', flush=True)
    return patients, keep, groups, metadata, codes


def run_nonlinear(patients, groups, metadata, codes, n_jobs):
    scaling = {}
    for fold, (sites, _) in base.FOLDS.items():
        discovery = patients.loc[patients.SiteID.isin(sites)]
        for feature in base.ISO:
            scaling[(fold, feature)] = float(discovery[feature].mean()), float(discovery[feature].std(ddof=1))
    spline.initialize(patients, groups, scaling)
    context = (ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context('spawn'),
                                   initializer=spline.initialize, initargs=(patients, groups, scaling))
               if n_jobs > 1 else nullcontext(None))
    with context as pool:
        tasks = [(fold, code, base.ISO, False) for fold in base.FOLDS for code in codes]
        discovery = base.apply_bh(spline.execute(tasks, pool, 'Discovery'))

        # Select replication tests by the discovery spline q-value
        selected = discovery.loc[discovery.BHSignificant]
        tasks = [(f, c, g.ISOFeature.tolist(), True)
                 for (f, c), g in selected.groupby(['Fold', 'Phecode'])]
        replication = base.apply_bh(spline.execute(tasks, pool, 'Gated replication'))
    return spline.combine(discovery, replication, metadata, scaling)


def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8-sig', mode='x')


def hashes(input_dir):
    paths = [input_dir / name for name in INPUTS]
    paths += [Path(m.__file__) for m in (base, subsets, spline)] + [Path(__file__)]
    return {p.name: base.sha256(p) for p in paths}


def read(path):
    return pd.read_csv(path, dtype={'Phecode': str}, low_memory=False, float_precision='round_trip')


def check_grid(data, codes, nonlinear):
    if len(data) != len(codes) * len(base.ISO) * len(base.FOLDS) or data.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate fold, phecode and ISO combinations')
    if set(data.Phecode) != codes or set(data.ISOFeature) != set(base.ISO):
        raise ValueError('Phecodes or ISO features differ from the original scan')
    passed = data.DiscoveryBHSignificant
    if not passed.eq(data.ReplicationStatus.ne('not_tested_discovery_gate')).all():
        raise ValueError('Invalid replication gate')
    for phase, tested in [('Discovery', data), ('Replication', data.loc[passed])]:
        n, status = tested[phase + 'Events'], tested[phase + 'Status']
        if not n.lt(base.MIN_EVENTS).eq(status.eq('insufficient_events')).all():
            raise ValueError('Event counts and minimum-event flags disagree')
        valid = status.isin(base.VALID)
        if not valid.eq(tested[phase + 'P'].notna()).all() or not valid.eq(tested[phase + 'BHq'].notna()).all():
            raise ValueError('Invalid fit in BH family')
        if not tested.loc[valid, phase + 'DroppedConstants'].astype(str).str.contains('antidepressants').all():
            raise ValueError(f'{phase} model retained the constant antidepressant indicator')
        if nonlinear and not tested.loc[valid, phase + 'DF'].eq(3).all():
            raise ValueError('Expected 3 degrees of freedom for the spline test')
        for _, g in tested.groupby(['Fold', 'ISOFeature']):
            eligible = g.loc[g[phase + 'Status'].isin(base.VALID)]
            if not g[phase + 'BHFamilyN'].eq(len(eligible)).all():
                raise ValueError(f'{phase} BH family size differs from the number of valid tests')
            if len(eligible):
                q = false_discovery_control(eligible[phase + 'P'].to_numpy(), method='bh')
                np.testing.assert_allclose(q, eligible[phase + 'BHq'], rtol=1e-10, atol=1e-12)
        if not tested[phase + 'BHSignificant'].eq(tested[phase + 'BHq'].lt(base.ALPHA)).all():
            raise ValueError('Significance flags disagree with the BH q-values')
    flag = 'ReplicatedNonlinear' if nonlinear else 'Replicated'
    if not data[flag].eq(passed & data.ReplicationBHSignificant).all():
        raise ValueError('Replication flags disagree with the two BH decisions')
    return flag


def fit_site(row, patients, target, nonlinear):
    site, feature = row.ReplicationSite, row.ISOFeature
    risk, counts = base.risk_set(patients.loc[patients.SiteID.eq(site)], target)
    result = {'N': counts['N'], 'Events': counts['Events'], 'Status': 'insufficient_events'}
    if counts['Events'] >= base.MIN_EVENTS:
        fit = spline.compare if nonlinear else base.fit_cox
        result.update(fit(risk, feature, row.ISOScaleMean, row.ISOScaleSD, False))
    if row.ReplicationStatus != 'not_tested_discovery_gate':
        if result['Status'] != row.ReplicationStatus or counts['Events'] != row.ReplicationEvents:
            raise ValueError(f'Replication fit differs from the saved result for {site}, {feature}, {row.Phecode}')
        if result['Status'] in base.VALID:
            for field in (['LR', 'P'] if nonlinear else ['HR', 'SE', 'P']):
                np.testing.assert_allclose(result[field], row['Replication' + field], atol=1e-9, rtol=1e-7)
    return result


def compare(old, new, original, restricted, targets, flag, nonlinear):
    rows, discovery = [], []
    # Report held-out estimates even when discovery did not pass the BH threshold
    for key, ref in old.set_index(KEYS, drop=False).iterrows():
        row = new.loc[key]
        info = {k: ref[k] for k in ['Phecode', 'Outcome', 'ISOFeature', 'Fold', 'ReplicationSite']}
        first = dict(info, DiscoverySites=ref.DiscoverySites, Category=ref.Category)
        for name, sample, result in [('Original', original, ref), ('Restricted', restricted, row)]:
            fields = ['N', 'Events', 'Status', 'P', 'BHq', 'BHFamilyN']
            fields += ['LR', 'DeltaAIC'] if nonlinear else ['HR', 'CILower', 'CIUpper']
            for field in fields:
                first[name + field] = result['Discovery' + field]
            first[name + 'ScaleSD'] = result.ISOScaleSD
            fit = fit_site(result, sample, targets[result.Phecode], nonlinear)
            record = {'DiscoveryQ': result.DiscoveryBHq, 'DiscoveryStatus': result.DiscoveryStatus,
                      'GatePassed': result.DiscoveryBHSignificant, 'Replicated': result[flag],
                      'ReplicationQ': result.ReplicationBHq, 'ReplicationStatus': result.ReplicationStatus,
                      'ScaleSD': result.ISOScaleSD, 'N': fit['N'], 'Events': fit['Events'],
                      'SiteFit': fit['Status'], 'NominalP': fit.get('P', np.nan)}
            for field in (['LR', 'DeltaAIC'] if nonlinear else ['HR', 'CILower', 'CIUpper']):
                record[field] = fit.get(field, np.nan)
            if not nonlinear and name == 'Restricted' and fit['Status'] in base.VALID:
                ratio = ref.ISOScaleSD / row.ISOScaleSD
                for field in ['HR', 'CILower', 'CIUpper']:
                    record[field + 'PerOriginalSD'] = fit[field] ** ratio
            info.update({name + k: v for k, v in record.items()})
        rows.append(info)
        discovery.append(first)
    return pd.DataFrame(rows), pd.DataFrame(discovery)


def compare_scans(input_dir, results_dir):
    patients, events, meta = base.load_data(input_dir)
    groups = {c: g[base.KEYS + ['TimeToEvent']] for c, g in events.groupby('Phecode')}
    frames = {'All': patients, **{f'{s}_{a}': d for (s, a), d in subsets.partition(patients).items()}}
    totals, sites, pairs, counts, discoveries = [], [], [], [], []
    for name, frame in frames.items():
        for site in ['All', *base.SITES]:
            d = frame if site == 'All' else frame.loc[frame.SiteID.eq(site)]
            counts.append({'Stratum': name, 'SiteID': site, 'OriginalN': len(d),
                           'Excluded': int(d.antidepressants.sum()), 'RestrictedN': int(d.antidepressants.eq(0).sum())})
    for mode, (folder, files) in SOURCES.items():
        print(f'Checking {mode} results', flush=True)
        out = results_dir / folder
        audit = json.loads((out / 'QA' / 'run_audit.json').read_text())
        for fname in INPUTS:
            if audit['InputSHA256'][fname] != base.sha256(input_dir / fname):
                raise ValueError(f'{fname} changed since the restricted scan')
        nonlinear = mode == 'Nonlinear'
        data = read(out / files[0])
        summary = read(out / files[1])
        old = read(ROOT / folder / files[0])
        published = read(ROOT / folder / files[1])
        if mode != 'Subsets':
            for f in [data, summary, old, published]:
                f['Stratum'] = 'All'
        expected = set(frames) - {'All'} if mode == 'Subsets' else {'All'}
        if set(data.Stratum) != expected:
            raise ValueError('Strata differ from the original analysis')
        for name, block in data.groupby('Stratum', sort=False):
            flag = check_grid(block, set(meta.Phecode), nonlinear)
            frame = frames[name]
            restricted = frame.loc[frame.antidepressants.eq(0)]
            hits = block.loc[block[flag]]
            frequencies = hits.groupby(PAIR).size()
            actual = summary.loc[summary.Stratum.eq(name)].set_index(PAIR).ReplicatedFolds
            if frequencies.to_dict() != actual.to_dict():
                raise ValueError(f'Replication counts differ from the {mode} summary for {name}')
            totals.append({'Analysis': mode, 'Stratum': name, 'N': len(restricted), 'Cells': len(block),
                'Eligible': int(block.DiscoveryEvents.ge(base.MIN_EVENTS).sum()),
                'Valid': int(block.DiscoveryStatus.isin(base.VALID).sum()),
                'Failed': int(block.DiscoveryStatus.eq('fit_failed').sum()),
                'PassedDiscovery': int(block.DiscoveryBHSignificant.sum()),
                'TestedReplication': int(block.ReplicationStatus.isin(base.VALID).sum()),
                'ReplicatedFoldRows': len(hits), 'PairsOneFold': int(frequencies.eq(1).sum()),
                'PairsTwoFolds': int(frequencies.eq(2).sum()), 'PairsThreeFolds': int(frequencies.eq(3).sum())})

            # Select associations using the original cohort only
            selected = published.loc[published.Stratum.eq(name) & published.ReplicatedFolds.ge(2)]
            if selected.empty:
                continue
            ref = old.loc[old.Stratum.eq(name)].merge(selected[PAIR], on=PAIR, validate='many_to_one')
            comparison, first = compare(ref, block.set_index(KEYS, drop=False), frame, restricted,
                                        groups, flag, nonlinear)
            for table in (comparison, first):
                table.insert(0, 'Analysis', mode)
                table.insert(1, 'Stratum', name)
            discoveries.append(first)
            sites.append(comparison)
            for (code, feature), group in comparison.groupby(PAIR):
                entry = {'Analysis': mode, 'Stratum': name, 'Phecode': code,
                         'Outcome': group.Outcome.iloc[0], 'ISOFeature': feature}
                for label in ['Original', 'Restricted']:
                    replicated = group[label + 'Replicated']
                    entry[label + 'Folds'] = int(replicated.sum())
                    entry[label + 'Sites'] = ';'.join(group.loc[replicated, 'ReplicationSite'])
                    entry[label + 'EventEligibleSites'] = int(group[label + 'Events'].ge(base.MIN_EVENTS).sum())
                    entry[label + 'GatedTests'] = int(group[label + 'ReplicationStatus'].isin(base.VALID).sum())
                pairs.append(entry)
    if len(pairs) != 16:
        raise ValueError(f'Expected 16 associations replicated in at least two original folds, found {len(pairs)}')
    results = pd.DataFrame(pairs)
    per_site = pd.concat(sites, ignore_index=True)
    if len(per_site) != 3 * len(results):
        raise ValueError('Expected three held-out sites per association')
    for f in [per_site, results]:
        f.insert(2, 'DepressionRelated', f.Phecode.isin(DEPRESSION))
        f.sort_values('DepressionRelated', ascending=False, kind='stable', inplace=True)
    out = results_dir / 'Comparison'
    save(pd.concat(discoveries, ignore_index=True), out / 'discovery_by_site.csv')
    for f, name in [(results, 'comparison_summary'), (per_site, 'comparison_by_site'),
                    (pd.DataFrame(totals), 'analysis_summary'), (pd.DataFrame(counts), 'cohort_summary')]:
        save(f, out / (name + '.csv'))
    print(f'Saved comparisons for {len(results)} associations in {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Sensitivity/Antidepressants')
    parser.add_argument('--analysis', choices=['all', 'linear', 'nonlinear', 'subsets', 'compare'], default='all',
                        help='Run a restricted scan, refit held-out estimates (compare), or run all steps')
    parser.add_argument('--n-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--check-only', action='store_true', help='Validate the cohort and stratum counts only')
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error('--n-jobs must be positive')

    jobs = {name.lower(): spec for name, spec in SOURCES.items()}
    compare_sites = args.analysis in ('all', 'compare')
    if not args.check_only:
        if compare_sites:
            for folder, files in SOURCES.values():
                for name in files[:2]:
                    path = ROOT / folder / name
                    if not path.is_file():
                        parser.error(f'Missing original scan result: {path}')
            if any((args.output_dir / 'Comparison').glob('*.csv')):
                parser.error('Comparison files already exist. Choose a new --output-dir.')
        for mode, (folder, files) in jobs.items():
            if args.analysis in (mode, 'all'):
                output = args.output_dir / folder
                if any((output / f).exists() for f in [*files, 'QA/run_audit.json']):
                    parser.error(f'Output exists in {output}. Choose a new --output-dir.')
        if args.analysis == 'compare':
            compare_scans(args.input_dir, args.output_dir)
            return

    before = hashes(args.input_dir)
    original, patients, groups, metadata, codes = load_cohort(args.input_dir)
    strata = subsets.partition(patients)
    sizes = []
    for (sex, age), frame in strata.items():
        for site in ['All', *base.SITES]:
            sizes.append({'Stratum': f'{sex}_{age}', 'Sex': sex, 'AgeGroup': age, 'SiteID': site,
                          'N': len(frame) if site == 'All' else int(frame.SiteID.eq(site).sum())})
    counts = pd.DataFrame(sizes)
    print(counts.pivot(index=['Sex', 'AgeGroup'], columns='SiteID', values='N').to_string(), flush=True)
    if args.check_only:
        print('Inputs verified. Validation only.')
        return

    for mode, (folder, files) in jobs.items():
        if args.analysis not in [mode, 'all']:
            continue
        output = args.output_dir / folder
        start = time.monotonic()
        results, summaries, checks = [], [], []
        frames = strata if mode == 'subsets' else {('All', 'All'): patients}
        run = run_nonlinear if mode == 'nonlinear' else subsets.run_subset
        for (sex, age), frame in frames.items():
            label = f'{sex}, age {age}' if mode == 'subsets' else 'all participants'
            print(f'Running {mode} analysis for {label} (N={len(frame):,})', flush=True)

            # Check that the fitter drops the constant medication indicator
            result, summary = run(frame, groups, metadata, codes, args.n_jobs)
            if len(result) != len(codes) * len(base.ISO) * len(base.FOLDS) or result.duplicated(KEYS).any():
                raise ValueError('Incomplete test grid')
            for phase in ['Discovery', 'Replication']:
                fitted = result[phase + 'Status'].isin(base.VALID)
                dropped = result.loc[fitted, phase + 'DroppedConstants'].astype(str).str.split(';')
                if not all('antidepressants' in cols for cols in dropped):
                    raise ValueError(f'{phase} model retained the constant antidepressant indicator')
            if mode == 'subsets':
                result, summary = [subsets.annotate(x, sex, age) for x in (result, summary)]
            results.append(result)
            summaries.append(summary)
            checks.append({'Sex': sex, 'AgeGroup': age, 'N': len(frame),
                           'Discovery': result.DiscoveryStatus.value_counts().to_dict(),
                           'Replication': result.ReplicationStatus.value_counts().to_dict(),
                           'ReplicatedPairs': len(summary)})
        if hashes(args.input_dir) != before:
            raise RuntimeError('Inputs or code changed during the run')
        save(pd.concat(results, ignore_index=True), output / files[0])
        save(pd.concat(summaries, ignore_index=True), output / files[1])
        if mode == 'subsets':
            save(counts, output / files[2])
        qa = output / 'QA'
        qa.mkdir(exist_ok=True)
        audit = {'InputSHA256': before, 'OriginalN': len(original), 'CohortN': len(patients),
                 'Sites': patients.SiteID.value_counts().to_dict(), 'Phecodes': len(codes),
                 'ObservedPhecodes': sum(not g.empty for g in groups.values()), 'Covariates': COVARIATES,
                 'Restriction': 'antidepressants == 0', 'MinimumEvents': base.MIN_EVENTS,
                 'BHAlpha': base.ALPHA, 'Strata': checks, 'ElapsedSeconds': round(time.monotonic() - start, 1)}
        with (qa / 'run_audit.json').open('x', encoding='utf-8') as handle:
            handle.write(json.dumps(audit, indent=2) + '\n')
        print(f'Saved {mode} in {output}', flush=True)

    if compare_sites:
        compare_scans(args.input_dir, args.output_dir)


if __name__ == '__main__':
    mp.freeze_support()
    main()
