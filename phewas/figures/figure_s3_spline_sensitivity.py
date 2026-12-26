"""Plot spline sensitivity (Figure S3)."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phewas.figures.style import PLOT_FONT
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

from phewas.paths import WORK as ROOT

KEYS = ['Fold', 'Phecode', 'ISOFeature', 'Cohort', 'SplineDF']
COHORTS = ['Discovery', 'Replication']
SITES = ['S0001', 'I0004', 'I0006']
SPECS = {3: ('#B35A7A', (0, (6, 3)), 1.45),
         4: ('#304F76', '-', 1.9), 5: ('#258F83', (0, (2.5, 2.5)), 1.45)}
FEATURES = {
    'ISO_PK_FREQ_O_FASTSIGMA': 'Fast-sigma ISO peak frequency — occipital region (Hz)',
    'ISO_PK_FREQ_C_FASTSIGMA': 'Fast-sigma ISO peak frequency — central region (Hz)',
    'ISO_PK_FREQ_F_SLOWSIGMA': 'Slow-sigma ISO peak frequency — frontal region (Hz)',
    'ISO_BP_F_SLOWSIGMA': 'Slow-sigma ISO power — frontal region',
}
CAPTION = (
    'Sensitivity of nonlinear associations to spline degrees of freedom. '
    'Cubic B-spline models with df = 3, 4 (primary), and 5 are compared in the '
    'folds selected by the original df = 4 gated discovery-replication analysis. '
    'Curves show adjusted 5-year net probabilities, calculated as the cohort mean '
    'of 1-S(5 years), retaining individual covariates and site. Models include age, '
    'sex, BMI and five medication indicators, with site-stratified baseline '
    'hazards, following the primary analysis. The plotted ISO range is the '
    'intersection of the discovery and replication 5th–95th percentile ranges '
    'within each fold. All three specifications use the same 60-point grid. '
    'Y-axis limits are shared across panels within each figure. Curves are point '
    'estimates without confidence intervals, not competing-risk cumulative '
    'incidence. n denotes participants in the outcome-specific risk set; events '
    'are incident outcome events. No new BH correction or replication claim is '
    'made for df = 3 or 5.'
)


def load_data(source):
    curves = pd.read_csv(source / 'spline_curves.csv', dtype={'Phecode': str})
    stats = pd.read_csv(source / 'spline_comparison.csv', dtype={'Phecode': str})
    assert not stats.duplicated(KEYS).any()
    assert not curves.duplicated(KEYS + ['ISOValue']).any()
    assert set(curves.ISOFeature) <= set(FEATURES)
    assert stats.Status.isin(['ok', 'ok_after_retry']).all()
    assert stats.CurveStatus.eq('ok').all()
    assert np.isfinite(curves[['ISOValue', 'ISOZ', 'Adjusted5YearProbabilityPercent']]).all().all()
    assert curves.Adjusted5YearProbabilityPercent.between(0, 100).all()
    merged = curves.merge(stats, on=KEYS, validate='many_to_one', suffixes=('', '_stats'))
    assert len(merged) == len(curves) and len(stats) * 60 == len(curves)
    for field in ['Outcome', 'DiscoverySites', 'ReplicationSite', 'Category']:
        assert merged[field].eq(merged[field + '_stats']).all()
    np.testing.assert_allclose(merged.ISOValue, merged.ISOZ * merged.ISOScaleSD + merged.ISOScaleMean)

    # Verify matching within-fold ISO grids
    for _, frame in curves.groupby(['Fold', 'Phecode', 'ISOFeature']):
        assert set(frame.Cohort) == set(COHORTS)
        reference = None
        for cohort in COHORTS:
            arm = frame.loc[frame.Cohort.eq(cohort)]
            assert set(arm.SplineDF) == set(SPECS)
            for _, model in arm.groupby('SplineDF'):
                x = model.sort_values('ISOValue').ISOValue.to_numpy()
                assert len(x) == 60 and (np.diff(x) > 0).all()
                if reference is None:
                    reference = x
                np.testing.assert_array_equal(x, reference)
    return curves, stats


def draw(curves, stats, output, stem, pdf_book):
    sites = [site for site in SITES if site in set(curves.ReplicationSite)]
    multiple = len(sites) > 1
    rows, cols = (2, len(sites)) if multiple else (1, 2)
    fig, axes = plt.subplots(rows, cols, figsize=(7.2047244, (152 if multiple else 107) / 25.4), squeeze=False)
    width, height = fig.get_size_inches() * 72
    left, right, bottom, top = 49, 12, 69, height - (87 if multiple else 74)
    gutter, row_gap = 28, 45
    panel_width = (width - left - right-gutter*(cols-1))/cols
    panel_height = (top - bottom - row_gap*(rows-1))/rows
    fig.subplots_adjust(left=left / width, right=1 - right/width, bottom=bottom/height,
                        top=top / height, wspace=gutter / panel_width, hspace=row_gap/panel_height)

    y = curves.Adjusted5YearProbabilityPercent
    span = max(float(y.max() - y.min()), 1)
    limits = (max(0, float(y.min()) - .08 * span), min(100, float(y.max())+.25*span))
    first = curves.iloc[0]
    fig.text(.5, 1 - 11 / height, f'{first.Outcome} · Phecode {first.Phecode}',
             ha='center', va='top', fontsize=12, fontweight='bold')
    records = []
    for col, site in enumerate(sites):
        selected = curves.loc[curves.ReplicationSite.eq(site)]
        center = (axes[0, col].get_position().x0 + axes[0, col].get_position().x1) / 2 if multiple else .5
        title = f'Hold out {site}\nfor replication' if multiple else f'Hold out {site} for replication'
        fig.text(center, 1 - 34 / height, title, ha='center', va='top', fontsize=10,
                 fontweight='bold', linespacing=1.15)
        for row, cohort in enumerate(COHORTS):
            ax = axes[row, col] if multiple else axes[0, row]
            arm = selected.loc[selected.Cohort.eq(cohort)]
            s = stats.loc[stats.ReplicationSite.eq(site) & stats.Cohort.eq(cohort)]
            assert s.N.nunique() == s.Events.nunique() == 1

            # Compare three spline specifications
            for df in [4, 3, 5]:
                model = arm.loc[arm.SplineDF.eq(df)].sort_values('ISOValue')
                color, style, line_width = SPECS[df]
                ax.plot(model.ISOValue, model.Adjusted5YearProbabilityPercent,
                        color=color, ls=style, lw=line_width, clip_on=True)
            ax.set(xlim=(arm.ISOValue.min(), arm.ISOValue.max()), ylim=limits)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3 if multiple else 4, min_n_ticks=3))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f' if 'FREQ' in first.ISOFeature else '%.2f'))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(length=3, width=.7, pad=3)
            cohort_sites = s.DiscoverySites.iloc[0].replace('+', ' + ') if cohort == 'Discovery' else site
            ax.set_title(f'{cohort}: {cohort_sites}', fontsize=9, pad=8, fontweight='bold')
            label = chr(97 + row * cols+col) if multiple else chr(97+row)
            ax.annotate(label, xy=(0, 1), xycoords='axes fraction', xytext=(-19, 8),
                        textcoords='offset points', fontsize=12, fontweight='bold', va='bottom')
            ax.text(.97, .96, f'n = {int(s.N.iloc[0]):,}; events = {int(s.Events.iloc[0]):,}',
                    transform=ax.transAxes, ha='right', va='top', fontsize=8)
            records.append(dict(Figure=stem, Panel=label, Fold=int(s.Fold.iloc[0]),
                                Phecode=first.Phecode, ISOFeature=first.ISOFeature, Cohort=cohort,
                                ReplicationSite=site, N=int(s.N.iloc[0]), Events=int(s.Events.iloc[0]),
                                CurvePoints=len(arm), YMin=limits[0], YMax=limits[1]))
    fig.text(12 / width, (bottom + top)/2/height, 'Adjusted 5-year probability (%)',
             rotation=90, rotation_mode='anchor', ha='center', va='center', fontsize=11.5)
    fig.text(.53, 39 / height, FEATURES[first.ISOFeature], ha='center', va='center', fontsize=11.5)
    handles = [Line2D([], [], color=color, ls=style, lw=lw,
                      label=f'df = {df}' + (' (primary)' if df == 4 else ''))
               for df, (color, style, lw) in SPECS.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, 5 / height),
               ncol=3, fontsize=9, frameon=False, handlelength=3, columnspacing=1.6)
    fig.canvas.draw()
    for extension in ['pdf', 'svg', 'png']:
        fig.savefig(output / f'{stem}.{extension}', dpi=600)
    pdf_book.savefig(fig)
    fig.savefig(output / 'QA' / f'{stem}.preview.png', dpi=300)
    plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    source = args.project_dir / 'Sensitivity/Nonlinear'
    output = args.output_dir or args.project_dir / 'Figures/Nonlinear_Sensitivity'
    for folder in [output, output / 'QA', output / 'source_data']:
        folder.mkdir(parents=True, exist_ok=True)
    curves, stats = load_data(source)
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 9, 'axes.labelsize': 11.5,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9, 'axes.linewidth': .7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                         'svg.fonttype': 'none', 'legend.frameon': False, 'figure.facecolor': 'white',
                         'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                         'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'round'})

    # Use one page per association
    groups = list(curves.groupby(['Phecode', 'ISOFeature'], sort=True))
    groups.sort(key=lambda item: (-item[1].Fold.nunique(), float(item[0][0]), item[0][1]))
    panels, captions = [], [CAPTION]
    with PdfPages(output / 'Nonlinear_Sensitivity_All.pdf') as pdf_book:
        for number, ((phecode, feature), frame) in enumerate(groups, 1):
            selected = stats.loc[stats.Phecode.eq(phecode) & stats.ISOFeature.eq(feature)]
            stem = f'{number:02d}_{frame.Outcome.iloc[0].replace(" ", "_")}__{feature}'
            panels.extend(draw(frame, selected, output, stem, pdf_book))
            captions.append(f'{number}. {frame.Outcome.iloc[0]} (phecode {phecode}): '
                            f'{FEATURES[feature]}. Held-out site(s): ' +
                            ', '.join(site for site in SITES if site in set(frame.ReplicationSite)) + '.')
    assert sum(p['CurvePoints'] for p in panels) == len(curves)

    curves.to_csv(output / 'source_data/spline_curves.csv', index=False)
    stats.to_csv(output / 'source_data/spline_comparison.csv', index=False)
    pd.DataFrame(panels).to_csv(output / 'source_data/panel_index.csv', index=False)
    (output / 'figure_legends.txt').write_text('\n\n'.join(captions) + '\n')
    audit = {'Figures': len(groups), 'Panels': len(panels), 'Models': len(stats),
             'InputCurvePoints': len(curves), 'PlottedCurvePoints': sum(p['CurvePoints'] for p in panels),
             'ExcludedCurvePoints': 0, 'ConfidenceIntervals': 'Not available; point estimates only',
             'SourceSHA256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                              for name in ['spline_curves.csv', 'spline_comparison.csv']}}
    (output / 'QA/data_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(f'Saved {len(groups)} figures ({len(panels)} panels) to {output}')


if __name__ == '__main__':
    main()
