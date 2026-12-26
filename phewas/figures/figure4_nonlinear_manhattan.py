"""Plot nonlinear PheWAS (Figure 4)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phewas.figures.style import PLOT_FONT
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from phewas.figures.figure2_linear_manhattan import label_three_fold_hits

from phewas.paths import WORK as ROOT

FEATURES = {
    'ISO_BP_C_ALPHA': 'Alpha-band ISO power - central region',
    'ISO_BP_C_FASTSIGMA': 'Fast-sigma ISO power - central region',
    'ISO_BP_O_FASTSIGMA': 'Fast-sigma ISO power - occipital region',
    'ISO_BP_F_SLOWSIGMA': 'Slow-sigma ISO power - frontal region',
    'ISO_PK_FREQ_C_ALPHA': 'Alpha-band ISO peak frequency - central region',
    'ISO_PK_FREQ_C_FASTSIGMA': 'Fast-sigma ISO peak frequency - central region',
    'ISO_PK_FREQ_O_FASTSIGMA': 'Fast-sigma ISO peak frequency - occipital region',
    'ISO_PK_FREQ_F_SLOWSIGMA': 'Slow-sigma ISO peak frequency - frontal region',
}

# Match Figure 2 colors
CATEGORIES = {
    'infectious diseases': ('Infectious diseases', '#332288'),
    'neoplasms': ('Neoplasms', '#88CCEE'),
    'endocrine/metabolic': ('Endocrine / metabolic', '#E69F00'),
    'hematopoietic': ('Hematopoietic', '#DDCC77'),
    'mental disorders': ('Mental disorders', '#882255'),
    'neurological': ('Neurological', '#44AA99'),
    'sense organs': ('Sense organs', '#0072B2'),
    'circulatory system': ('Circulatory', '#CC6677'),
    'respiratory': ('Respiratory', '#56B4E9'),
    'digestive': ('Digestive', '#B8860B'),
    'genitourinary': ('Genitourinary', '#117733'),
    'pregnancy complications': ('Pregnancy complications', '#D55E00'),
    'dermatologic': ('Dermatologic', '#999933'),
    'musculoskeletal': ('Musculoskeletal', '#EE6677'),
    'congenital anomalies': ('Congenital anomalies', '#4477AA'),
    'symptoms': ('Symptoms', '#AA4499'),
    'injuries & poisonings': ('Injuries / poisonings', '#661100'),
    'unassigned': ('Unassigned', '#666666'),
}
STEM = 'Nonlinear_ISO_Manhattan'


def summarize(path):
    data = pd.read_csv(path, dtype={'Phecode': str}, low_memory=False)
    keys = ['Phecode', 'ISOFeature']
    if data.duplicated(keys + ['Fold']).any() or set(data.Fold) != {1, 2, 3}:
        raise ValueError('Expected unique three-fold results')
    if set(data.ISOFeature) != set(FEATURES):
        raise ValueError('Expected the eight predefined ISO features')
    for col in ['DiscoveryBHSignificant', 'ReplicationBHSignificant', 'ReplicatedNonlinear']:
        if data[col].dtype != bool:
            raise ValueError(f'Expected boolean {col}')
    assert data.ReplicatedNonlinear.eq(data.DiscoveryBHSignificant & data.ReplicationBHSignificant).all()
    data['CategoryKey'] = data.Category.str.strip().str.lower().fillna('unassigned')
    if not data.CategoryKey.isin(CATEGORIES).all():
        raise ValueError('Unknown category: add an explicit color/label mapping')

    # Require three valid likelihood-ratio tests
    valid = data.DiscoveryStatus.isin(['ok', 'ok_after_retry']) & data.DiscoveryP.notna()
    assert data.loc[valid, 'DiscoveryP'].gt(0).all() and data.loc[valid, 'DiscoveryP'].le(1).all()
    assert data.loc[valid, 'DiscoveryDF'].eq(3).all()
    valid_counts = data.loc[valid].groupby(keys).size()
    complete = valid_counts[valid_counts.eq(3)].reset_index()[keys]
    kept = data.merge(complete, on=keys, how='inner', validate='many_to_one')

    # Use the largest discovery P-value
    summary = kept.groupby(keys, as_index=False).agg(
        Outcome=('Outcome', 'first'), Category=('Category', 'first'), CategoryKey=('CategoryKey', 'first'),
        MaximumDiscoveryP=('DiscoveryP', 'max'),
        DiscoverySignificantFolds=('DiscoveryBHSignificant', 'sum'), ReplicatedFolds=('ReplicatedNonlinear', 'sum'))

    # Select the strictest BH cutoff
    cutoffs = data.loc[data.DiscoveryBHSignificant].groupby(['ISOFeature', 'Fold']).DiscoveryP.max()
    boundaries = cutoffs.groupby('ISOFeature').min()
    summary['ObservedBHBoundaryP'] = summary.ISOFeature.map(boundaries)
    summary['Y'] = -np.log10(summary.MaximumDiscoveryP.clip(lower=np.finfo(float).tiny))

    codes = summary[['Phecode', 'Outcome', 'CategoryKey']].drop_duplicates()
    if codes.Phecode.duplicated().any():
        raise ValueError('Conflicting metadata for a phecode')
    codes['Rank'] = codes.CategoryKey.map({k: i for i, k in enumerate(CATEGORIES)})
    codes['NumericCode'] = pd.to_numeric(codes.Phecode, errors='raise')
    codes = codes.sort_values(['Rank', 'NumericCode', 'Phecode']).reset_index(drop=True)
    codes['X'] = np.arange(len(codes))
    summary['X'] = summary.Phecode.map(codes.set_index('Phecode').X)
    audit = dict(InputRows=len(data), InputPairs=len(data.groupby(keys)), DisplayedPairs=len(summary),
                 DisplayedPhecodes=len(codes), ExcludedPairs=len(data.groupby(keys)) - len(summary),
                 ReplicatedPairs=int(summary.ReplicatedFolds.gt(0).sum()),
                 ThreeFoldReplicatedPairs=int(summary.ReplicatedFolds.eq(3).sum()))
    excluded = data[keys].drop_duplicates().merge(complete.assign(Complete=True), on=keys, how='left')
    excluded = excluded.loc[excluded.Complete.isna(), keys]
    return summary, codes, audit, excluded


def evidence_legend(fig):
    def point(face, edge, alpha, linewidth=.7):
        return Line2D([], [], marker='o', linestyle='none', markerfacecolor=face,
                      markeredgecolor=edge, markeredgewidth=linewidth, alpha=alpha, markersize=5.2)
    handles = [point('none', '#527899', .42), point('#527899', '#527899',.62),
               point('#527899', '#111111', .96, .8),
               Line2D([], [], marker='s', linestyle='none', markerfacecolor='#F0E442',markeredgecolor='#111111',markersize=4.5),
               Line2D([], [], color='#6B7377', ls='--', lw=.8),
               Line2D([], [], color='#111111', ls=(0, (2,1.6)),lw=.85),
               Line2D([], [], linestyle='none'), Line2D([], [],linestyle='none')]
    labels = ['Discovery q >= 0.05 in all folds', 'Discovery q < 0.05 in >=1 fold',
              'Gated replication q < 0.05 in >=1 fold', 'Gated replication q < 0.05 in all 3 folds',
              'Maximum discovery raw P = 0.05', 'Strictest observed discovery BH cutoff',
              '', '']  # Pad the four-row legend
    return fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.54, .08),ncol=2,
        fontsize=8, frameon=False, labelspacing=.45, columnspacing=1.4, handletextpad=.55)


def draw(summary, codes, output):
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 8, 'axes.titlesize':9.5,
        'axes.titleweight': 'bold', 'axes.linewidth': .65, 'xtick.labelsize':8,'ytick.labelsize':8,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(8, 1, figsize=(183/25.4, 240/25.4), sharex=True,sharey=True)
    fig.subplots_adjust(left=.10, right=.985, top=.975, bottom=.23, hspace=.72)
    centers = codes.groupby('CategoryKey', sort=False).X.mean()
    edges = codes.groupby('CategoryKey', sort=False).X.max().iloc[:-1] + .5

    # Share y-axis limits across features
    y_max = max(5, float(summary.Y.max()) * 1.10)
    off_scale = {}
    for i, (feature, label) in enumerate(FEATURES.items()):
        ax = axes[i]
        rows = summary.loc[summary.ISOFeature.eq(feature)]
        for edge in edges:
            ax.axvline(edge, color='#E1E6E9', lw=.5, zorder=0)
        for category, g in rows.groupby('CategoryKey'):
            color = CATEGORIES[category][1]
            marker = 'o'
            for mask, face, edge, alpha, size,width,z in [
                (g.DiscoverySignificantFolds.eq(0), 'none', color, .42, 18,.7,2),
                (g.DiscoverySignificantFolds.gt(0)&g.ReplicatedFolds.eq(0), color, color, .62, 18,.7,3),
                (g.ReplicatedFolds.gt(0), color, '#111111', .96, 26,.8,4)]:
                pts = g.loc[mask]
                ax.scatter(pts.X, pts.Y, marker=marker, s=size, facecolors=face,edgecolors=edge,
                           alpha=alpha, linewidths=width, rasterized=True, clip_on=True, zorder=z)
            pts = g.loc[g.ReplicatedFolds.eq(3)]
            if len(pts):
                ax.scatter(pts.X, pts.Y, marker='s', s=62, facecolors='#F0E442',edgecolors='#111111',lw=.8,zorder=5)
                ax.scatter(pts.X, pts.Y, marker=marker, s=26, facecolors=color,edgecolors='#111111',lw=1.25,zorder=6)
        ax.axhline(-np.log10(.05), color='#6B7377', ls='--', lw=.8, zorder=1)
        cutoff = rows.ObservedBHBoundaryP.dropna()
        if len(cutoff):
            value = float(cutoff.iloc[0])
            if -np.log10(value) <= y_max:
                ax.axhline(-np.log10(value), color='#111111', ls=(0, (2, 1.6)),lw=.85,zorder=1)
            else:
                off_scale[feature] = value
                ax.text(.99, 1.04, f'BH cutoff: P = {value:.1e} (off scale)', transform=ax.transAxes,
                        ha='right', va='bottom', fontsize=8, color='#444444')
        ax.set_ylim(0, y_max)
        ax.set_xlim(-8, len(codes) + 8)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        ax.tick_params(axis='y', length=2.5, width=.6, pad=2)
        ax.set_title(label, loc='left', pad=4)
        ax.annotate(chr(97+i), xy=(0, 1), xycoords='axes fraction', xytext=(-24,3),
                    textcoords='offset points', ha='left', va='bottom', fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', bottom=False, labelbottom=i == 7,length=0,pad=3)
        label_three_fold_hits(ax, rows)
    axes[-1].set_xticks(centers.to_numpy())
    axes[-1].set_xticklabels([CATEGORIES[k][0] for k in centers.index], rotation=55,
                            ha='right', va='top', rotation_mode='anchor', fontsize=8, fontweight='bold')
    for tick, key in zip(axes[-1].get_xticklabels(), centers.index):
        tick.set_color(CATEGORIES[key][1])
    ycenter = (axes[0].get_position().y1 + axes[-1].get_position().y0)/2
    fig.text(.023, ycenter, '-log10(maximum discovery raw P)', rotation=90, rotation_mode='anchor',
             ha='center', va='center', fontsize=10.5)
    legend = evidence_legend(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bottom = min(t.get_window_extent(renderer).y0 for t in axes[-1].get_xticklabels())

    legend.set_bbox_to_anchor((.54, (bottom - 4*fig.dpi/72)/fig.bbox.height), transform=fig.transFigure)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if legend.get_window_extent(renderer).y0 < 4 * fig.dpi / 72:
        raise ValueError('Insufficient bottom margin for the evidence legend')
    qa = output /'QA'
    qa.mkdir(parents=True, exist_ok=True)
    geometry = {'CategoryLabelRotationDegrees': 55, 'YMaximum':y_max,'OffScaleBHReferenceP':off_scale,
              'CategoryLabelColors': {k: t.get_color() for k, t in zip(centers.index, axes[-1].get_xticklabels())},
                'LegendGapPt': (bottom -legend.get_window_extent(renderer).y1)*72/fig.dpi,
                'LegendBottomMarginPt': legend.get_window_extent(renderer).y0 *72/fig.dpi,
                'CategoryLegendCount': 0}
    (qa / 'layout_checks.json').write_text(json.dumps(geometry, indent=2))
    fig.savefig(output / f'{STEM}.pdf', dpi=600)
    fig.savefig(output / f'{STEM}.svg', dpi=600)
    fig.savefig(output / f'{STEM}.png', dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'Nonlinear/nonlinear_all_results.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures/Nonlinear_Figure')
    args = parser.parse_args()
    summary, codes, audit,excluded = summarize(args.input)

    source = args.output_dir /'source_data'
    source.mkdir(parents=True, exist_ok=True)
    summary.to_csv(source / 'nonlinear_manhattan_data.csv', index=False)
    excluded.to_csv(source / 'not_displayed_incomplete_folds.csv', index=False)
    (source / 'selection_audit.json').write_text(json.dumps(audit, indent=2))
    draw(summary, codes, args.output_dir)
    print(json.dumps(audit))
    print(f'Saved figure in {args.output_dir}')


if __name__ == '__main__':
    main()
