"""Plot stratified PheWAS (Figure S4)."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from phewas.figures import figure2_linear_manhattan as primary
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

from phewas.paths import WORK as ROOT

STRATA = {
    'F_18-<50': ('Female, 18–<50 years', 'Female_18_lt50'),
    'F_50-70': ('Female, 50–70 years', 'Female_50_70'),
    'F_>70': ('Female, >70 years', 'Female_gt70'),
    'M_18-<50': ('Male, 18–<50 years', 'Male_18_lt50'),
    'M_50-70': ('Male, 50–70 years', 'Male_50_70'),
    'M_>70': ('Male, >70 years', 'Male_gt70'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'Subsets/Linear')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures/Subset_Single_ISO')
    args = parser.parse_args()

    result_path = args.input_dir / 'subset_linear_all_results.csv'
    cohort_path = args.input_dir / 'subset_cohort_summary.csv'
    run = json.loads((args.input_dir / 'QA/run_audit.json').read_text())
    if run['TestOnly']:
        raise ValueError('A complete analysis run is required')
    data = pd.read_csv(result_path, dtype={'Phecode': str}, low_memory=False)
    cohort = pd.read_csv(cohort_path).query('SiteID == "All"').set_index('Stratum')
    if set(data.Stratum) != set(STRATA) or set(cohort.index) != set(STRATA):
        raise ValueError('Expected six sex and age strata')

    summaries, code_tables, audits, exclusions = {}, [], {}, []
    for key in STRATA:
        rows = data.loc[data.Stratum.eq(key)]
        summary, codes, audit, excluded = primary.summarize(rows)
        for col in ['Sex', 'AgeGroup']:
            if set(rows[col]) != {cohort.loc[key, col]}:
                raise ValueError(f'Inconsistent {col} for {key}')

        # Check coverage of replicated pairs
        replicated = rows.loc[rows.Replicated, ['Phecode', 'ISOFeature']].drop_duplicates()
        assert len(replicated) == audit['ReplicatedPairs']
        summary.insert(0, 'Stratum', key)
        summaries[key] = summary
        code_tables.append(codes.drop(columns='X'))
        audits[key] = dict(CohortN=int(cohort.loc[key, 'N']), **audit)
        exclusions.append(excluded.assign(Stratum=key)[['Stratum', 'Phecode', 'ISOFeature']])

    # Align phecodes across strata
    codes = pd.concat(code_tables).drop_duplicates().sort_values(['Rank', 'NumericCode', 'Phecode'])
    if codes.Phecode.duplicated().any():
        raise ValueError('Conflicting phecode metadata between strata')

    blocks = codes.CategoryKey.ne(codes.CategoryKey.shift()).cumsum() - 1
    codes['X'] = np.arange(len(codes)) + 4 * blocks.to_numpy()
    for summary in summaries.values():
        summary['X'] = summary.Phecode.map(codes.set_index('Phecode').X)

    # Share y-axis limits across strata
    points = pd.concat(summaries.values(), ignore_index=True)
    boundary = points.ObservedBHBoundaryP.dropna().clip(lower=np.finfo(float).tiny)
    ymax = float(np.ceil(max(4, points.Y.max() * 1.10,
                             -np.log10(boundary.min()) * 1.04 if len(boundary) else 0)))
    source = args.output_dir / 'source_data'
    source.mkdir(parents=True, exist_ok=True)
    points.to_csv(source / 'subset_manhattan_data.csv', index=False)
    codes.to_csv(source / 'phecode_positions.csv', index=False)
    pd.concat(exclusions).to_csv(source / 'not_displayed_incomplete_folds.csv', index=False)
    audit = dict(Strata=audits, SharedPhecodes=len(codes), SharedCategories=codes.CategoryKey.nunique(),
                 SharedYLimits=[0, ymax], CategoryGapUnits=4, TotalDisplayedPairs=len(points),
                 InputSHA256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [result_path, cohort_path]})
    (source / 'selection_audit.json').write_text(json.dumps(audit, indent=2))

    # Save individual and combined plots
    with PdfPages(args.output_dir / 'Subset_Single_ISO_All.pdf') as book:
        for key, (label, name) in STRATA.items():
            primary.draw(summaries[key], codes, args.output_dir,
                         title=f'{label} (n = {int(cohort.loc[key, "N"]):,})',
                         stem=f'{name}_Single_ISO_Manhattan', y_max=ymax, pdf_book=book)
            print(f'Saved {label}: {len(summaries[key]):,} points', flush=True)
    (args.output_dir / 'figure_legends.txt').write_text(
        'Age-by-sex stratified single-ISO associations adjusted for age, BMI and five medication classes. '
        'Each figure contains eight ISO features, with the same feature order and encodings as the primary analysis. '
        'Sex is constant within each stratum. Discovery models use two sites with site-stratified baseline hazards; '
        'the remaining site is used for gated replication, repeated across three folds. '
        'Each point represents a phecode-ISO pair with valid discovery fits in all three folds. '
        'The y value is -log10 of the maximum raw discovery P, not a combined P or a BH q value. '
        'Triangle orientation represents the sign of the mean discovery log(HR), not necessarily unanimous fold directions. '
        'Marker fill and outline use the saved discovery and gated-replication BH decisions, computed separately '
        'within each stratum, fold and ISO feature. Yellow squares indicate replication in all three folds. '
        'The dashed line marks maximum discovery raw P = 0.05. The dotted line is the strictest observed '
        'discovery BH cutoff among folds with discoveries; it is descriptive and is not a common significance threshold. '
        'No new statistical tests or multiplicity corrections are performed for these plots. '
        'The shared x axis uses the union of eligible phecodes; categories absent in an individual stratum remain blank. '
        'Missing points indicate incomplete discovery fits, not absence of association. '
        'Heading n is the complete-case stratum size; individual outcome risk sets are smaller. '
        'Age boundaries are 18 <= age < 50, 50 <= age <= 70, and age > 70. '
        'These descriptive subgroup results do not establish an age-by-sex interaction. '
        'Exact plotted values and excluded pairs are provided in source_data.\n')
    print(f'Saved all six figures in {args.output_dir}')


if __name__ == '__main__':
    main()
