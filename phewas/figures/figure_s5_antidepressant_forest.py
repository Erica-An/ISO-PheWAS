"""Plot depression hazard ratios by cohort and site (Figure S5)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from phewas.figures.style import PLOT_FONT
from phewas.paths import WORK as ROOT

SITES = ['S0001', 'I0004', 'I0006']
BANDS = {'ISO_BP_F_SLOWSIGMA': 'Frontal slow sigma', 'ISO_BP_C_FASTSIGMA': 'Central fast sigma',
         'ISO_BP_O_FASTSIGMA': 'Occipital fast sigma'}
COLORS = ['#33383C', '#046B7D']
WIDTH, HEIGHT = 183 / 25.4 * 72, 166 / 25.4 * 72


def load(path):
    data = pd.read_csv(path, dtype={'Phecode': str})
    data = data.loc[data.DepressionRelated & data.Analysis.ne('Nonlinear')].copy()
    keys = ['Analysis', 'Phecode', 'ISOFeature', 'ReplicationSite']
    if len(data) != 24 or data.duplicated(keys).any() or set(data.ISOFeature) != set(BANDS):
        raise ValueError('Expected eight depression-related associations across three sites')

    # Express both estimates per SD in the original discovery sample
    for field in ['HR', 'CILower', 'CIUpper']:
        converted = data['Restricted' + field] ** (data.OriginalScaleSD / data.RestrictedScaleSD)
        np.testing.assert_allclose(converted, data['Restricted' + field + 'PerOriginalSD'])
    return data


def write(fig, x, y, label, size=7, weight='normal', color='#191D21', ha='left'):
    fig.text(x / WIDTH, 1 - y / HEIGHT, label, fontsize=size, weight=weight, color=color, ha=ha, va='center')


def rule(fig, left, right, y, lw=.45):
    fig.add_artist(Line2D([left / WIDTH, right / WIDTH], [1 - y / HEIGHT] * 2, color='#404549', lw=lw))


def estimate(ax, row, sample, y, col):
    status = row[sample + 'SiteFit']
    if status == 'insufficient_events':
        return f"{int(row[sample + 'Events'])} events"
    if status == 'fit_failed':
        return 'Not estimable'
    suffix = 'PerOriginalSD' if sample == 'Restricted' else ''
    hr, lo, hi = [row[sample + k + suffix] for k in ('HR', 'CILower', 'CIUpper')]
    if not .77 < lo <= hr <= hi < 2.54:
        raise ValueError('Hazard ratio or confidence limits outside the plotting range')
    ax.hlines(y, lo, hi, color=col, lw=.75)
    # Use open squares for descriptive estimates
    face = col if row[sample + 'GatePassed'] else 'white'
    ax.plot(hr, y, marker='s', color=col, mfc=face, ms=3.1, mew=.65)
    return f'{hr:.2f} ({lo:.2f}–{hi:.2f})'


def panel(fig, data, group, title, letter, top):
    part = data.loc[data.Analysis.eq(group)]
    row_height, gap = 12.2, 6
    groups = list(part.groupby(['Phecode', 'ISOFeature'], sort=False))
    bottom = top + len(groups) * (3 * row_height + gap) - gap + 1
    write(fig, 5, top - 14, letter, 9, 'bold')
    write(fig, 19, top - 14, title, 7.7, 'bold')
    axes = []
    for start in [163, 342]:
        ax = fig.add_axes([start / WIDTH, 1 - bottom / HEIGHT, 100 / WIDTH, (bottom - top) / HEIGHT])
        ax.set_xscale('log')
        ax.set_xlim(.77, 2.54)
        ax.set_ylim(bottom, top)
        ax.set_xticks([.8, 1, 1.5, 2, 2.5], ['0.8', '1', '1.5', '2', '2.5'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([])
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.axvline(1, color='#777C80', lw=.6, ls=(0, (2.5, 2.5)), zorder=0)
        ax.tick_params(length=2.5, width=.55, pad=2, labelsize=6.5)
        axes.append(ax)
    last = None
    for j, ((code, feature), rows) in enumerate(groups):
        y = top + row_height / 2 + j * (3 * row_height + gap)
        if code != last:
            write(fig, 19, y, 'Depression' if code == '296.2' else 'MDD')
            last = code
        write(fig, 66, y, BANDS[feature])
        for i, site in enumerate(SITES):
            row = rows.loc[rows.ReplicationSite.eq(site)].iloc[0]
            pos = y + i * row_height
            write(fig, 134, pos, site, 6.7)
            for k, sample in enumerate(['Original', 'Restricted']):
                value = estimate(axes[k], row, sample, pos, COLORS[k])
                write(fig, [331, 510][k], pos, value, 6.9, ha='right')
    return bottom


def draw(data, folder):
    paths = [folder / f'Figure_S5.{ext}' for ext in ('pdf', 'svg', 'png')]
    if any(p.exists() for p in paths):
        print(f'Figure S5 output already exists in {folder}. Choose a new --output-dir.')
        return
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 7, 'axes.linewidth': .55,
                         'axes.edgecolor': '#43474A', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    for x, title in [(247, 'Original cohort'), (426, 'No recorded antidepressant prescription')]:
        write(fig, x, 9, title, 7.5, 'bold', ha='center')
        rule(fig, x - 84, x + 84, 17)
    for x, label in [(19, 'Outcome'), (66, 'ISO band power'), (134, 'Site')]:
        write(fig, x, 27, label, 7, 'bold')
    for x in (247, 426):
        write(fig, x, 27, 'Hazard ratio (95% CI)', 7, 'bold', ha='center')
    rule(fig, 5, 510, 36, .65)
    bottom = panel(fig, data, 'Linear', 'All participants', 'a', 62)
    panel(fig, data, 'Subsets', 'Women aged 50–70 years', 'b', bottom + 46)
    folder.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with path.open('xb') as handle:
            fig.savefig(handle, format=path.suffix[1:], dpi=400, facecolor='white')
    plt.close(fig)
    print(f'Saved Figure S5 in {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'Sensitivity/Antidepressants')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures/Antidepressants')
    args = parser.parse_args()
    draw(load(args.input_dir / 'Comparison/comparison_by_site.csv'), args.output_dir)


if __name__ == '__main__':
    main()
