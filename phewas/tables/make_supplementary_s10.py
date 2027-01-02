"""Summarize antidepressant sensitivity results (Table S10)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phewas.paths import WORK as ROOT

KEY = ['Analysis', 'Stratum', 'Phecode', 'ISOFeature', 'Fold']
SITES = ['S0001', 'I0004', 'I0006']
SAMPLES = ['Original', 'Restricted']


def read(path):
    data = pd.read_csv(path, dtype={'Phecode': str}, float_precision='round_trip')
    return data.set_index(KEY, verify_integrity=True).sort_index()


def estimates(d, r, prefix, phase, nonlinear):
    first = phase == 'Discovery'
    row = d if first else r
    result = {k: int(row[prefix + k]) for k in ['N', 'Events']}
    status = row[prefix + ('Status' if first else 'SiteFit')]
    result['FitStatus'] = status
    result['TestStatus'] = status if first else r[prefix + 'ReplicationStatus']
    result['RawP'] = row[prefix + ('P' if first else 'NominalP')]
    result['BHq'] = row[prefix + ('BHq' if first else 'ReplicationQ')]
    if nonlinear:
        result.update({k: row[prefix + k] for k in ['LR', 'DeltaAIC']})
    else:
        # Report hazard ratios per SD in the original discovery sample
        ratio = row.OriginalScaleSD / row[prefix + 'ScaleSD']
        for field in ['HR', 'CILower', 'CIUpper']:
            value = row[prefix + field] ** ratio
            result[field + 'PerOriginalSD'] = value
            if not first and prefix == 'Restricted':
                np.testing.assert_allclose(value, r[prefix + field + 'PerOriginalSD'], equal_nan=True)
    valid = status in ('ok', 'ok_after_retry')
    gated = result['TestStatus'] == 'not_tested_discovery_gate'
    if pd.notna(result['RawP']) != valid or pd.notna(result['BHq']) != (valid and not gated):
        raise ValueError('Missing P or q values do not match the test status')
    if not first and bool(d[prefix + 'BHq'] < .05 and result['BHq'] < .05) != r[prefix + 'Replicated']:
        raise ValueError('Replication status differs from the two BH decisions')
    return {prefix + k: v for k, v in result.items()}


def build(folder):
    first = read(folder / 'discovery_by_site.csv')
    sites = read(folder / 'comparison_by_site.csv')
    if len(sites) != 48 or not first.index.equals(sites.index):
        raise ValueError('Expected 48 matched discovery and replication records')
    rows = []
    for key, r in sites.iterrows():
        d = first.loc[key]
        if r.ReplicationSite != d.ReplicationSite or r.Outcome != d.Outcome:
            raise ValueError('Discovery and replication records disagree on the outcome or held-out site')
        analysis, stratum, code, feature, fold = key
        for phase in ['Discovery', 'Replication']:
            row = dict(Analysis=analysis, Stratum=stratum, Phecode=code, Outcome=r.Outcome, Category=d.Category,
                       ISOFeature=feature, Fold=fold, DiscoverySites=d.DiscoverySites,
                       ReplicationSite=d.ReplicationSite,
                       Cohort=phase, OriginalScaleSD=d.OriginalScaleSD, RestrictedScaleSD=d.RestrictedScaleSD)
            for prefix in SAMPLES:
                np.testing.assert_allclose(d[prefix + 'BHq'], r[prefix + 'DiscoveryQ'])
                np.testing.assert_allclose(d[prefix + 'ScaleSD'], r[prefix + 'ScaleSD'])
                row.update(estimates(d, r, prefix, phase, analysis == 'Nonlinear'))
                row[prefix + 'FoldReplicated'] = r[prefix + 'Replicated']
            rows.append(row)
    data = pd.DataFrame(rows)
    pairs = data.loc[data.Cohort.eq('Replication')].groupby(KEY[:-1])
    if len(pairs) != 16 or not pairs.size().eq(3).all() or pairs.OriginalFoldReplicated.sum().min() < 2:
        raise ValueError('Expected 16 associations with three folds each and at least two original replications')

    # Follow the order of the manuscript table
    data['section'] = np.select([data.Analysis.eq('Subsets'), data.Analysis.eq('Nonlinear'),
                                data.Phecode.isin(['296.2', '296.22'])], [1, 2, 0], default=3)
    data['site'] = data.ReplicationSite.map(SITES.index)
    data['code'] = data.Phecode.astype(float)
    data = data.sort_values(['section', 'code', 'ISOFeature', 'site', 'Cohort'])
    metrics = ['N', 'Events', 'FitStatus', 'TestStatus', 'HRPerOriginalSD', 'CILowerPerOriginalSD',
               'CIUpperPerOriginalSD', 'LR', 'DeltaAIC', 'RawP', 'BHq', 'FoldReplicated']
    return data[list(data.columns[:12]) + [s + k for s in SAMPLES for k in metrics]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'Sensitivity/Antidepressants')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Supplementary Materials')
    args = parser.parse_args()
    path = args.output_dir / 'Supplementary_Table_S10.csv'
    if path.exists():
        parser.error(f'{path} already exists. Choose a new --output-dir.')
    table = build(args.input_dir / 'Comparison')
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding='utf-8-sig', mode='x')
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
