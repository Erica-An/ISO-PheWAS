"""Compare paired log-HRs (Figure 3)."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phewas.figures.style import PLOT_FONT
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import statsmodels.api as sm
from phewas.figures.figure2_linear_manhattan import CATEGORIES, FEATURES

from phewas.paths import WORK as ROOT

SITES = ['S0001', 'I0004', 'I0006']
VALID = ['ok', 'ok_after_retry']
STEM = 'Discovery_Replication_HR_Comparison'


def load_points(path):
    data = pd.read_csv(path, dtype={'Phecode': str}, low_memory=False)
    keys = ['Fold', 'Phecode', 'ISOFeature']
    if data.duplicated(keys).any() or set(data.ISOFeature) != set(FEATURES):
        raise ValueError('Expected unique results for the eight ISO features')
    for col in ['DiscoveryBHSignificant', 'ReplicationBHSignificant', 'Replicated']:
        if data[col].dtype != bool:
            raise ValueError(f'Expected boolean {col}')
    assert data.Replicated.eq(data.DiscoveryBHSignificant & data.ReplicationBHSignificant).all()

    # Keep hits with paired estimates
    selected = data.loc[data.DiscoveryBHSignificant].copy()
    valid_fit = selected.DiscoveryStatus.isin(VALID) & selected.ReplicationStatus.isin(VALID)
    valid_hr = np.isfinite(selected[['DiscoveryHR', 'ReplicationHR']]).all(axis=1)
    valid_hr &= selected[['DiscoveryHR', 'ReplicationHR']].gt(0).all(axis=1)
    points = selected.loc[valid_fit & valid_hr].copy()
    if set(points.ReplicationSite) != set(SITES):
        raise ValueError('Expected estimable paired results for all three replication sites')
    points['CategoryKey'] = points.Category.str.strip().str.lower().fillna('unassigned')
    if not points.CategoryKey.isin(CATEGORIES).all():
        raise ValueError('Unknown category without a defined palette color')
    for phase in ['Discovery', 'Replication']:
        log_hr = np.log(points[f'{phase}HR'])
        np.testing.assert_allclose(log_hr, points[f'{phase}LogHR'], rtol=1e-10, atol=1e-12)

    # Compare effect directions
    points['DirectionConcordant'] = np.sign(points.DiscoveryLogHR).eq(np.sign(points.ReplicationLogHR))
    excluded = selected.loc[~(valid_fit & valid_hr), keys + ['Outcome', 'Category', 'DiscoverySites',
                                                             'ReplicationSite', 'DiscoveryStatus', 'ReplicationStatus']].copy()
    audit = {'InputRows': len(data), 'DiscoveryBHSelected': len(selected), 'DisplayedPairs': len(points),
             'ExcludedSelectedPairs': len(excluded), 'ReplicatedFoldPairs': int(points.Replicated.sum()),
             'UniquePhecodeISOPairs': len(points[['Phecode', 'ISOFeature']].drop_duplicates()),
             'UniquePhecodes': points.Phecode.nunique(),
             'ExcludedReplicationStatuses': excluded.ReplicationStatus.value_counts().to_dict()}
    return points.sort_values(keys), excluded, audit


def regress(frame):
    x, y = frame[['DiscoveryLogHR', 'ReplicationLogHR']].to_numpy(float).T
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError('At least three paired estimates with varying discovery log(HR) are required')

    # Fit OLS to paired log-HRs
    model = sm.OLS(y, sm.add_constant(x)).fit()
    grid = np.linspace(x.min(), x.max(), 200)
    fitted = model.get_prediction(sm.add_constant(grid)).summary_frame(alpha=.05)
    ci = model.conf_int(alpha=.05)

    stats = dict(N=len(frame), ReplicatedN=int(frame.Replicated.sum()),
                 DirectionConcordantN=int(frame.DirectionConcordant.sum()),
                 DirectionConcordancePercent=100 * float(frame.DirectionConcordant.mean()),
                 PearsonR=float(np.corrcoef(x, y)[0, 1]), Intercept=float(model.params[0]),
                 InterceptCILower=float(ci[0, 0]), InterceptCIUpper=float(ci[0, 1]),
                 Slope=float(model.params[1]), SlopeCILower=float(ci[1, 0]), SlopeCIUpper=float(ci[1, 1]),
                 SlopeP=float(model.pvalues[1]))
    return grid, fitted, stats


def draw(points, output):
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 9, 'axes.titlesize':10,
        'axes.titleweight': 'bold', 'axes.linewidth': .65, 'xtick.labelsize':9,'ytick.labelsize':9,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 100/25.4), dpi=600,sharex=True,sharey=True)
    width, height = fig.get_size_inches() * 72
    panel_width = (width - 48 - 10-2*18)/3
    top, bottom = height - 26, height - 26-panel_width
    fig.subplots_adjust(left=48 / width, right=1-10/width, top=top/height,
                        bottom=bottom / height, wspace=18 /panel_width)

    # Share axis limits across sites
    bound = max(.1, float(np.abs(points[['DiscoveryLogHR', 'ReplicationLogHR']]).to_numpy().max()) * 1.10)
    ticks = [-.8, 0, .8] if .8 <= bound < 1.5 else np.linspace(-bound, bound, 3)
    all_stats, curves, annotations = [], [], []
    for i, (ax, site) in enumerate(zip(axes, SITES)):
        frame = points.loc[points.ReplicationSite.eq(site)]
        assert frame.Fold.nunique() == frame.DiscoverySites.nunique() == 1
        grid, fitted, stats = regress(frame)
        all_stats.append(dict(Fold=int(frame.Fold.iloc[0]), DiscoverySites=frame.DiscoverySites.iloc[0],
                              ReplicationSite=site, **stats))
        curves.append(pd.DataFrame({'ReplicationSite': site, 'DiscoveryLogHR': grid,
                                    'FittedReplicationLogHR': fitted['mean'], 'MeanCILower': fitted.mean_ci_lower,
                                    'MeanCIUpper': fitted.mean_ci_upper}))
        ax.fill_between(grid, fitted.mean_ci_lower, fitted.mean_ci_upper,
                        color='#AAB4BA', alpha=.30, lw=0, zorder=1)
        ends = np.array([-bound, bound])
        ax.plot(ends, stats['Intercept']+stats['Slope']*ends, color='#1B1F22', lw=1.65, zorder=3)
        ax.plot(ends, ends, color='#626A70', lw=1, ls=(0,(4,3)),zorder=2)
        ax.axhline(0, color='#D9DEE1', lw=.55, zorder=0)
        for category, rows in frame.groupby('CategoryKey'):
            color = CATEGORIES[category][1]
            for flag, face, edge, size, alpha,line in [(False,'white',color,18,.70,.7),
                                                 (True, color, '#1B1F22', 26, 1,.75)]:
                part = rows.loc[rows.Replicated.eq(flag)]
                ax.scatter(part.DiscoveryLogHR, part.ReplicationLogHR, s=size,
                           facecolors=face, edgecolors=edge, lw=line, alpha=alpha, zorder=4+flag)
        ax.set(xlim=(-bound, bound), ylim=(-bound, bound), xticks=ticks,yticks=ticks)
        ax.set_aspect('equal', adjustable='box')
        ax.tick_params(length=3, width=.65, pad=3)
        ax.set_title(f'Hold out {site} for replication', pad=9)
        ax.annotate(chr(97+i), xy=(0, 1), xycoords='axes fraction', xytext=(-14,8),
                    textcoords='offset points', ha='left', va='bottom', fontsize=12, fontweight='bold')
        sign = '+' if stats['Intercept'] >= 0 else '-'
        detail = [f"n={stats['N']}; replicated={stats['ReplicatedN']}",
                  f"Concordance: {stats['DirectionConcordancePercent']:.1f}%",
                  f"y = {stats['Slope']:.2f}x {sign} {abs(stats['Intercept']):.2f}",
                  f"95% CI: slope [{stats['SlopeCILower']:.2f},{stats['SlopeCIUpper']:.2f}]",
                  f"intercept [{stats['InterceptCILower']:.2f},{stats['InterceptCIUpper']:.2f}]",
                  f"Pearson r = {stats['PearsonR']:.2f}"]
        annotations.append([ax.text(.985, .015 + (5-j)*9.4/panel_width, line,
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8, zorder=8)
                            for j, line in enumerate(detail)])
    fig.text(.54, (bottom-24)/height, 'Discovery log(HR)', ha='center', va='center',fontsize=11.5)
    fig.text(10 /width, (top+bottom)/2/height, 'Replication log(HR)', rotation=90,
             rotation_mode='anchor', ha='center', va='center', fontsize=11.5)

    # Label categories and replication status
    categories = [k for k in CATEGORIES if k in set(points.CategoryKey)]
    category_handles = [Line2D([], [], marker='o', linestyle='none', markersize=5.2,
                               markerfacecolor=CATEGORIES[k][1], markeredgecolor='#1B1F22', label=CATEGORIES[k][0]) for k in categories]
    fig.legend(handles=category_handles, ncol=5, loc='upper center', bbox_to_anchor=(.52, 82/height),
               fontsize=9, frameon=False, columnspacing=.65, handletextpad=.4, labelspacing=.35)
    evidence = [Line2D([], [], marker='o', linestyle='none', markersize=5.2,markerfacecolor='white',
                       markeredgecolor='#527899', label='Not replicated'),
        Line2D([], [], marker='o', linestyle='none', markersize=5.2,markerfacecolor='#527899',
               markeredgecolor='#1B1F22', label='Gated replicated'),
        Line2D([], [], color='#626A70', lw=1, ls=(0,(4,3)),label='Equality line'),
        Line2D([], [], color='#1B1F22', lw=1.65, label='OLS regression'),
        Patch(facecolor='#AAB4BA', edgecolor='none', alpha=.30, label='95% mean CI')]
    fig.legend(handles=evidence, ncol=5, loc='upper center', bbox_to_anchor=(.52, 35/height),
               fontsize=9, frameon=False, columnspacing=.8, handletextpad=.4)
    fig.canvas.draw()
    qa = output /'QA'
    qa.mkdir(parents=True, exist_ok=True)
    renderer = fig.canvas.get_renderer()
    annotation_geometry = []
    for ax, notes, site in zip(axes, annotations, SITES):
        plot = ax.get_window_extent(renderer)
        centers = ax.transData.transform(points.loc[points.ReplicationSite.eq(site),
                                                    ['DiscoveryLogHR', 'ReplicationLogHR']].to_numpy())
        padding = 3 * fig.dpi/72
        for note in notes:
            box = note.get_window_extent(renderer)
            assert box.x0 > plot.x0 and box.y0 > plot.y0 and box.x1<plot.x1 and box.y1<plot.y1, (site,box.bounds,plot.bounds)
            data_box = ax.transData.inverted().transform([[box.x0, box.y0], [box.x1,box.y1]])
            near = (centers[:,0] >= box.x0-padding)&(centers[:,0]<=box.x1+padding)
            near &= (centers[:,1] >= box.y0-padding)&(centers[:,1]<=box.y1+padding)
            assert not near.any(), f'Statistical text is too close to a point in {site}: {note.get_text()}'
            annotation_geometry.append({'ReplicationSite': site, 'Text': note.get_text(),
                'DataBounds': data_box.tolist(), 'FontSizePt': note.get_fontsize(), 'WithinPanel':True})
    (qa / 'annotation_layout.json').write_text(json.dumps(annotation_geometry, indent=2))
    fig.savefig(output / f'{STEM}.pdf', dpi=600)
    fig.savefig(output / f'{STEM}.svg', dpi=600)
    fig.savefig(output / f'{STEM}.png', dpi=600)
    plt.close(fig)
    return pd.DataFrame(all_stats), pd.concat(curves, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'Linear/linear_all_results.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures/HR_Comparison')
    args = parser.parse_args()
    points, excluded, audit = load_points(args.input)

    source = args.output_dir /'source_data'
    source.mkdir(parents=True, exist_ok=True)
    stats, curves = draw(points, args.output_dir)
    points.to_csv(source / 'hr_comparison_points.csv', index=False)
    stats.to_csv(source / 'hr_comparison_statistics.csv', index=False)
    curves.to_csv(source / 'regression_curves.csv', index=False)
    excluded.to_csv(source / 'not_displayed_discovery_selected.csv', index=False)
    (source / 'selection_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit))
    print(f'Saved figure in {args.output_dir}')


if __name__ == '__main__':
    main()
