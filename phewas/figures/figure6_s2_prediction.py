"""Plot AUROCs (Figures 6, S2)."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

from phewas.paths import PREDICTION as ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phewas.figures.style import PLOT_FONT
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from phewas.figures.figure2_linear_manhattan import CATEGORIES

AGES = ['18-<50', '50-70', '>70']
AGE_LABELS = {'18-<50': '<50', '50-70': '50–70', '>70': '>70'}
SEXES = [('F', 'Female'), ('M', 'Male')]
KEYS = ['Phecode', 'Sex', 'AgeBin']
INK, NEUTRAL = '#1B1F22', '#626A70'


def load_data(path):
    data = pd.read_csv(path, dtype={'Phecode': str}, low_memory=False)
    assert not data.duplicated(KEYS).any(), 'Duplicate outcome-stratum rows'
    assert set(data.Sex) == {'F', 'M'} and set(data.AgeBin) == set(AGES)

    rows = data.loc[data.Status.eq('ok')].copy()
    numeric = ['TdAUC5yBaseline', 'TdAUC5yBaselinePlusISO', 'DeltaTdAUC5y',
               'DeltaTdAUC5yP', 'DeltaTdAUC5yBHq', 'DeltaTdAUC5yCILower', 'DeltaTdAUC5yCIUpper']
    assert len(rows) and np.isfinite(rows[numeric]).all().all()
    assert rows[['TdAUC5yBaseline', 'TdAUC5yBaselinePlusISO',
                 'DeltaTdAUC5yP', 'DeltaTdAUC5yBHq']].apply(lambda x: x.between(0, 1).all()).all()
    np.testing.assert_allclose(rows.DeltaTdAUC5y,
                               rows.TdAUC5yBaselinePlusISO - rows.TdAUC5yBaseline, atol=1e-12)
    assert rows.NValidSites.between(2, 3).all()
    assert rows.BHSignificant.dtype == bool
    assert rows.BHSignificant.eq(rows.DeltaTdAUC5yBHq.lt(.05)).all()

    # Compare nominal and BH-adjusted significance
    rows['RawSignificant'] = rows.DeltaTdAUC5yP.lt(.05)
    assert (~rows.BHSignificant | rows.RawSignificant).all()
    rows['CategoryKey'] = rows.Category.str.strip().str.lower().fillna('unassigned')
    assert rows.CategoryKey.isin(CATEGORIES).all(), 'Unknown category'
    audit = {'InputFile': str(path), 'InputSHA256': hashlib.sha256(path.read_bytes()).hexdigest(),
             'InputRows': len(data), 'PlottedRows': len(rows), 'UniquePhecodes': rows.Phecode.nunique(),
             'Categories': rows.CategoryKey.nunique(), 'ExcludedStatuses': data.loc[~data.Status.eq('ok'), 'Status'].value_counts().to_dict(),
             'RawSignificant': int(rows.RawSignificant.sum()), 'BHSignificant': int(rows.BHSignificant.sum()),
             'ValidSiteCounts': rows.NValidSites.value_counts().sort_index().to_dict()}
    return rows, audit


def style():
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 8.5, 'axes.titlesize': 10,
                         'axes.titleweight': 'bold', 'axes.linewidth': .65, 'xtick.labelsize': 8.5,
                         'ytick.labelsize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'legend.frameon': False})


def canvas(footer_pt, xlabel, ylabel):
    columns = len(AGES)
    width = 183 / 25.4 * 72
    side = (width - 65 - 10 - (columns - 1)*18)/columns
    height = 42 + 2 * side + 32 + footer_pt
    fig, axes = plt.subplots(2, columns, figsize=(width / 72, height / 72), dpi=600,
                             sharex=True, sharey=True)
    top, bottom = height - 42, footer_pt
    fig.subplots_adjust(left=65 / width, right=1 - 10 / width, top=top / height,
                        bottom=bottom / height, wspace=18 / side, hspace=32 / side)
    for r, (_, sex) in enumerate(SEXES):
        for c, age in enumerate(AGES):
            ax = axes[r, c]
            ax.set_box_aspect(1)
            ax.set_title(AGE_LABELS[age], pad=6)
            ax.tick_params(length=3, width=.65, pad=3)
            ax.annotate(chr(97 + r * columns + c), xy=(0, 1), xycoords='axes fraction', xytext=(-9, 6),
                        textcoords='offset points', ha='left', va='bottom', fontsize=11, fontweight='bold')
        row_center = (top - side / 2 - r * (side+32))/height
        fig.text(32 / width, row_center, sex, rotation=90, rotation_mode='anchor',
                 ha='center', va='center', fontsize=10, fontweight='bold')
    fig.text(.55, (height - 12) / height, 'Age (years)', ha='center', va='center', fontsize=11)
    fig.text(.55, (bottom - 29) / height, xlabel, ha='center', va='center', fontsize=11.5)
    fig.text(9 / width, (top + bottom) / 2 / height, ylabel, rotation=90, rotation_mode='anchor',
             ha='center', va='center', fontsize=11.5)
    return fig, axes


def export(fig, output, stem):
    qa = output / 'QA'
    fig.canvas.draw()
    fig.savefig(output / f'{stem}.pdf', dpi=600)
    fig.savefig(output / f'{stem}.svg', dpi=600)
    fig.savefig(output / f'{stem}.png', dpi=600)
    plt.close(fig)


# Plot paired AUROCs (Figure 6)
def scatter_plot(data, output):
    fig, axes = canvas(144, 'AUROC at 5 years using demographics',
                       'AUROC at 5 years using demographics + ISO')
    values = data[['TdAUC5yBaseline', 'TdAUC5yBaselinePlusISO']].to_numpy()
    lower, upper = max(0, np.floor((values.min() - .02) * 20) / 20), min(1, np.ceil((values.max() + .02)*20)/20)
    ticks = np.arange(np.ceil(lower * 5), np.floor(upper * 5) + 1) / 5
    for r, (sex, _) in enumerate(SEXES):
        for c, age in enumerate(AGES):
            ax = axes[r, c]
            rows = data.loc[data.Sex.eq(sex) & data.AgeBin.eq(age)]
            ax.plot([lower, upper], [lower, upper], ls=(0, (4, 3)), lw=.9, color=NEUTRAL, zorder=0)
            for category, group in rows.groupby('CategoryKey'):
                color = CATEGORIES[category][1]
                states = [(~group.RawSignificant, 'white', color, 12, .75, .6),
                          (group.RawSignificant & ~group.BHSignificant, color, color, 18, 1, .5),
                          (group.BHSignificant, color, INK, 30, 1, 1)]
                for z, (mask, face, edge, size, alpha, lw) in enumerate(states):
                    part = group.loc[mask]
                    ax.scatter(part.TdAUC5yBaseline, part.TdAUC5yBaselinePlusISO,
                               s=size, facecolors=face, edgecolors=edge, alpha=alpha, lw=lw, zorder=z + 2)
            ax.set(xlim=(lower, upper), ylim=(lower, upper), xticks=ticks, yticks=ticks)
            ax.text(.04, .95, f'# Phecodes = {len(rows)}', transform=ax.transAxes, ha='left', va='top', fontsize=8.5)
            if rows.empty:
                ax.text(.5, .5, 'No eligible outcomes', transform=ax.transAxes,
                        ha='center', va='center', fontsize=8.5)
    height = fig.get_figheight() * 72
    categories = [k for k in CATEGORIES if k in set(data.CategoryKey)]
    handles = [Line2D([], [], marker='o', ls='none', markersize=5.2,
                      markerfacecolor=CATEGORIES[k][1], markeredgecolor='none', label=CATEGORIES[k][0]) for k in categories]
    fig.legend(handles=handles, ncol=4, loc='upper center', bbox_to_anchor=(.52, 108 / height),
               fontsize=9, columnspacing=.7, handletextpad=.4, labelspacing=.35)
    evidence = [Line2D([], [], marker='o', ls='none', markersize=5.2, markerfacecolor='white',
                       markeredgecolor='#527899', label='Raw P ≥ 0.05'),
                Line2D([], [], marker='o', ls='none', markersize=5.2, markerfacecolor='#527899',
                       markeredgecolor='#527899', label='Raw P < 0.05; BH q ≥ 0.05'),
                Line2D([], [], marker='o', ls='none', markersize=6, markerfacecolor='#527899',
                       markeredgecolor=INK, label='BH q < 0.05')]
    fig.legend(handles=evidence, ncol=3, loc='upper center', bbox_to_anchor=(.52, 37 / height),
               fontsize=9, columnspacing=1, handletextpad=.5)
    export(fig, output, 'Multivariate_AUROC_by_age_sex')


# Plot AUROC changes (Figure S2)
def delta_plot(data, output):
    fig, axes = canvas(78, 'Change in AUROC at 5 years', 'Density')
    bound = max(.05, np.ceil(data.DeltaTdAUC5y.abs().max() / .05) * .05)
    bins = np.linspace(-bound, bound, 27)
    panels, maximum = {}, 0.
    hist_rows = []
    for sex, _ in SEXES:
        for age in AGES:
            values = data.loc[data.Sex.eq(sex) & data.AgeBin.eq(age), 'DeltaTdAUC5y'].to_numpy()
            counts, _ = np.histogram(values, bins=bins)
            assert counts.sum() == len(values)
            density = counts / (len(values) * np.diff(bins)) if len(values) else np.full(len(counts), np.nan)
            if len(values):
                np.testing.assert_allclose(np.sum(density * np.diff(bins)), 1)
                maximum = max(maximum, density.max())
            panels[sex, age] = values
            hist_rows.extend({'Sex': sex, 'AgeBin': age, 'BinLower': lo, 'BinUpper': hi,
                              'Count': int(n), 'Density': float(d)} for lo, hi, n, d in zip(bins[:-1], bins[1:], counts, density))
    for r, (sex, _) in enumerate(SEXES):
        for c, age in enumerate(AGES):
            ax = axes[r, c]
            values = panels[sex, age]
            if len(values):
                ax.hist(values, bins=bins, density=True, color='#88CCEE', edgecolor='white', lw=.35)
                ax.axvline(np.median(values), color='#E69F00', lw=1.5)
            else:
                ax.text(.5, .5, 'No eligible outcomes', transform=ax.transAxes,
                        ha='center', va='center', fontsize=8.5)
            ax.axvline(0, color=NEUTRAL, ls=(0, (4, 3)), lw=.9)
            ax.set(xlim=(-bound, bound), ylim=(0, maximum * 1.35))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], prune='both'))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.text(.98, .95, f'Phecodes = {len(values)}', transform=ax.transAxes, ha='right', va='top', fontsize=8.5)
    height = fig.get_figheight() * 72
    fig.legend(handles=[Patch(facecolor='#88CCEE', label='Outcomes'),
                        Line2D([], [], color='#E69F00', lw=1.5, label='Median'),
                        Line2D([], [], color=NEUTRAL, ls=(0, (4, 3)), lw=.9, label='No change')],
               ncol=3, loc='upper center', bbox_to_anchor=(.52, 27 / height), fontsize=9,
               columnspacing=1.2, handletextpad=.5)
    export(fig, output, 'Multivariate_Delta_AUROC_by_age_sex')
    return pd.DataFrame(hist_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'Results/multivariate_summary.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures')
    parser.add_argument('--allow-test-data', action='store_true', help='Save test figures under QA')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT) or output == ROOT:
        parser.error('Save figures in a subfolder of this six-stratum analysis folder')
    run = json.loads((args.input.parent / 'QA/run_audit.json').read_text())
    if run['TestOnly'] and (not args.allow_test_data or not output.is_relative_to(ROOT / 'QA')):
        parser.error('Test-subset figures require --allow-test-data and an output folder under QA')
    data, audit = load_data(args.input)
    audit['TestOnly'] = run['TestOnly']
    audit['PanelCountDefinition'] = 'Eligible phecodes, not participants.'
    source = args.output_dir / 'source_data'
    source.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'QA').mkdir(exist_ok=True)
    style()
    scatter_plot(data, args.output_dir)
    histogram = delta_plot(data, args.output_dir)

    data.to_csv(source / 'multivariate_plot_data.csv', index=False)
    histogram.to_csv(source / 'histogram_bins.csv', index=False)
    panels = data.groupby(['Sex', 'AgeBin']).agg(Phecodes=('Phecode', 'size'),
                                                 MedianDelta=('DeltaTdAUC5y', 'median'), RawSignificant=('RawSignificant', 'sum'),
                                                 BHSignificant=('BHSignificant', 'sum'), PositiveDelta=('ISOImprovesTdAUC', 'sum'))
    panels = panels.reindex(pd.MultiIndex.from_product([['F', 'M'], AGES], names=['Sex', 'AgeBin']))
    count_columns = ['Phecodes', 'RawSignificant', 'BHSignificant', 'PositiveDelta']
    panels[count_columns] = panels[count_columns].fillna(0).astype(int)
    panels = panels.reset_index()
    panels.to_csv(source / 'panel_summary.csv', index=False)
    (source / 'selection_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))
    print(f'Saved both figures in {args.output_dir}')


if __name__ == '__main__':
    main()
