"""Plot five-year MDD probabilities by cohort (Figure S6)."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from phewas import linear_phewas as base
from phewas import sensitivity_antidepressants as sensitivity
from phewas.figures import figure5_partial_dependence as pdp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from phewas.figures.style import PLOT_FONT
from phewas.paths import WORK as ROOT

SAMPLES = [('Original', 'Original cohort', '#33383C', (0, (4, 2.2))),
           ('Restricted', 'No recorded antidepressant prescription', '#046B7D', '-')]
FOLDS = [3, 1, 2]
PHASES = ['Discovery', 'Replication']


def prepare_restricted(path):
    _, patients, groups, _, _ = sensitivity.load_cohort(ROOT / 'datasets')
    results = pd.read_csv(path, dtype={'Phecode': str}, low_memory=False)
    rows = results.loc[results.Phecode.eq(pdp.PHECODE) & results.ISOFeature.eq(pdp.FEATURE)].sort_values('Fold')
    if rows.Fold.tolist() != sorted(base.FOLDS):
        raise ValueError('Expected one MDD estimate per fold')
    arms = []
    for row in rows.itertuples():
        mean, sd = row.ISOScaleMean, row.ISOScaleSD
        discovery, held_out = base.FOLDS[row.Fold]
        frames, counts = [], []
        for phase, sites in zip(PHASES, [discovery, [held_out]]):
            risk, audit = base.risk_set(patients.loc[patients.SiteID.isin(sites)], groups[pdp.PHECODE])
            if any(audit[k] != getattr(row, phase + k) for k in ['N', 'Events']):
                raise ValueError('Risk set differs from the nonlinear scan')
            frame = risk[['time', 'event', 'SiteID', *base.NUMERIC_COVARIATES]].copy()
            frame['Sex_M'] = risk.Sex.eq('M').astype(float)
            frame['ISO_per_SD'] = (risk[pdp.FEATURE] - mean) / sd
            frames.append(frame.reset_index(drop=True))
            counts.append(audit)

        # Intersect the central 90% ranges as in Figure 5
        limits = [np.quantile(d.ISO_per_SD, [.05, .95]) for d in frames]
        lo, hi = max(v[0] for v in limits), min(v[1] for v in limits)
        if lo >= hi:
            raise ValueError('No common central frequency range')
        grid = np.linspace(lo, hi, 60)
        raw = mean + sd * grid
        for i, (phase, data) in enumerate(zip(PHASES, frames)):
            x = mean + sd * data.ISO_per_SD.to_numpy()
            hist, bins = np.histogram(x, bins=18, range=(raw[0], raw[-1]))
            arms.append(dict(fold=int(row.Fold), phase=phase, data=data, grid=grid, raw_grid=raw,
                mean=mean, sd=sd, hist_counts=hist, hist_bins=bins, n=len(data),
                sites=row.DiscoverySites if i == 0 else held_out, events=int(data.event.sum()),
                excluded=counts[i], n_below=int((x < raw[0]).sum()), n_above=int((x > raw[-1]).sum()),
                q=float(getattr(row, phase + 'BHq')), delta_aic=float(getattr(row, phase + 'DeltaAIC')),
                expected_ll=float(getattr(row, phase + 'SplineLogLikelihood')),
                at_risk_5y=int(data.time.ge(pdp.HORIZON).sum())))
    return arms


def check_curves(arms, folder, n_bootstrap):
    curves = pd.read_csv(folder / 'pdp_curves.csv')
    audit = json.loads((folder / 'bootstrap_audit.json').read_text())
    if len(curves) != 360 or len(audit) != 6:
        raise ValueError('Expected six curves with 60 grid points each')
    for a, record in zip(arms, audit):
        sub = curves.loc[curves.Fold.eq(a['fold']) & curves.Cohort.eq(a['phase'])].sort_values('ISOHz')
        if (record['Fold'], record['Cohort'], record['N'], record['Events'], record['Successful']) != (
                a['fold'], a['phase'], a['n'], a['events'], n_bootstrap):
            raise ValueError('Bootstrap counts or fold labels differ from the saved audit')
        np.testing.assert_allclose(sub.ISOHz, a['raw_grid'], rtol=1e-10, atol=1e-12)
        curve, ll, _ = pdp.spline_curve(a['data'], a['grid'], a['phase'] == 'Discovery')
        np.testing.assert_allclose(ll, a['expected_ll'], rtol=1e-10, atol=1e-7)
        np.testing.assert_allclose(sub.PDP, curve, rtol=1e-7, atol=1e-7)
        if not (sub.CILower.ge(0) & sub.CILower.le(sub.CIUpper) & sub.CIUpper.le(100)).all():
            raise ValueError('Invalid percentile interval')
        curves.loc[sub.index, 'Sites'] = a['sites']
        curves.loc[sub.index, 'N'] = a['n']
        curves.loc[sub.index, 'Events'] = a['events']
        curves.loc[sub.index, 'q'] = a['q']
    return curves


def bootstrap_curves(results_dir, n_jobs, n_bootstrap):
    output = results_dir / 'bootstrap'
    folder = output / 'restricted'
    stamp = folder / 'provenance.json'
    if folder.exists() and any(folder.iterdir()) and not stamp.is_file():
        raise ValueError(f'Incomplete bootstrap outputs in {folder}. Choose a new directory.')

    # Match the Figure 5 inputs and bootstrap settings
    source = ROOT / 'Figures/PDP/source_data'
    original, hashes = pdp.prepare(ROOT)
    expected = {'inputs': hashes, 'bootstrap': n_bootstrap, 'seed': pdp.SEED}
    if json.loads((source / 'provenance.json').read_text()) != expected:
        raise ValueError('Original Figure 5 inputs or settings changed')
    full = check_curves(original, source, n_bootstrap)
    path = results_dir / 'Nonlinear/nonlinear_all_results.csv'
    inputs = {name: ROOT / name for name in hashes}
    inputs['restricted/nonlinear_all_results.csv'] = path
    for module in (pdp, base, pdp.nonlinear, sensitivity):
        inputs[module.__name__] = Path(module.__file__)
    inputs['figure_s6'] = Path(__file__)
    signature = {'bootstrap': n_bootstrap, 'seed': pdp.SEED, 'restriction': 'antidepressants == 0',
                 'hashes': {key: base.sha256(p) for key, p in inputs.items()}}
    arms = prepare_restricted(path)
    if stamp.exists():
        if json.loads(stamp.read_text()) != signature:
            raise ValueError('Bootstrap inputs changed. Choose a new results directory.')
    else:
        pdp.compute(arms, n_bootstrap, n_jobs, folder)
        if any(base.sha256(p) != signature['hashes'][k] for k, p in inputs.items()):
            raise RuntimeError('Inputs changed during bootstrap')
        with stamp.open('x', encoding='utf-8') as handle:
            json.dump(signature, handle, indent=2)
    restricted = check_curves(arms, folder, n_bootstrap)
    both = pd.concat([full.assign(Sample='Original'), restricted.assign(Sample='Restricted')], ignore_index=True)
    both[['N', 'Events']] = both[['N', 'Events']].astype(int)
    both.to_csv(output / 'mdd_curves.csv', index=False, mode='x')
    print(f'Verified 12 curves with {n_bootstrap:,} successful fits each.', flush=True)


def panel(ax, block):
    if len(block) != 120 or block.Sites.nunique() != 1:
        raise ValueError('Expected one site combination and 120 points per panel')
    for sample, _, color, style in SAMPLES:
        d = block.loc[block.Sample.eq(sample)].sort_values('ISOHz')
        values = d[['ISOHz', 'PDP', 'CILower', 'CIUpper']].to_numpy()
        if d.ISOHz.nunique() != 60 or not np.isfinite(values).all() or (d.CILower > d.CIUpper).any():
            raise ValueError('Expected 60 distinct frequencies with finite estimates and ordered confidence limits')
        ax.fill_between(d.ISOHz, d.CILower, d.CIUpper, lw=0, color=color, alpha=.14)
        ax.plot(d.ISOHz, d.PDP, color=color, ls=style, lw=1.25, zorder=3)
    ax.set_title(block.Sites.iloc[0].replace('+', ' + '), pad=5, fontsize=7.5)
    ax.set_xticks([.012, .016, .020, .024, .028])
    ax.set_xlim(.011, .030)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    lo = max(0, 5 * np.floor((block.CILower.min() - .75) / 5))
    hi = 5 * np.ceil((block.CIUpper.max() + .75) / 5)
    ax.set_yticks(np.arange(lo, hi + 1, 5))
    ax.set_ylim(lo, hi)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(width=.55, length=2.6, pad=2, labelsize=6.7)


def draw(data, folder):
    paths = [folder / f'Figure_S6.{ext}' for ext in ('pdf', 'svg', 'png')]
    if any(p.exists() for p in paths):
        print(f'Figure S6 output already exists in {folder}. Choose a new --output-dir.')
        return
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 7, 'axes.linewidth': .55,
                         'axes.edgecolor': '#43474A', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 123 / 25.4))
    fig.subplots_adjust(left=.085, bottom=.112, top=.841, right=.982, wspace=.25, hspace=.55)
    for r, phase in enumerate(['Discovery', 'Replication']):
        top = axes[r, 0].get_position().y1
        fig.text(.043, top + .056, 'ab'[r], fontsize=9, weight='bold')
        fig.text(.070, top + .056, phase, fontsize=8, weight='bold')
        for ax, fold in zip(axes[r], FOLDS):
            panel(ax, data.loc[data.Fold.eq(fold) & data.Cohort.eq(phase)])
    handles = [Line2D([], [], lw=1.3, ls=style, color=c, label=name) for _, name, c, style in SAMPLES]
    fig.legend(handles=handles, ncol=2, loc='upper center', bbox_to_anchor=(.52, .998),
               frameon=False, handlelength=2.8, fontsize=7.5)
    fig.text(.019, .48, 'Adjusted 5-year probability of MDD (%)', rotation=90, ha='center', va='center', fontsize=8)
    fig.text(.53, .025, 'Occipital fast-sigma ISO peak frequency (Hz)', ha='center', fontsize=8)
    folder.mkdir(parents=True, exist_ok=True)
    for path in paths:
        with path.open('xb') as handle:
            fig.savefig(handle, format=path.suffix[1:], dpi=400, facecolor='white')
    plt.close(fig)
    print(f'Saved Figure S6 in {folder}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'Sensitivity/Antidepressants')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'Figures/Antidepressants')
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--n-bootstrap', type=int, default=1000, help='Use the same bootstrap count as Figure 5')
    parser.add_argument('--plot-only', action='store_true', help='Plot saved curves without refitting models')
    args = parser.parse_args()
    if args.n_jobs < 1 or args.n_bootstrap < 1:
        parser.error('Jobs and bootstrap count must be positive')
    path = args.input_dir / 'bootstrap/mdd_curves.csv'

    # Reuse saved intervals when available
    if not path.is_file():
        if args.plot_only:
            parser.error(f'Missing saved curves: {path}')
        if any((args.output_dir / f'Figure_S6.{ext}').exists() for ext in ('pdf', 'svg', 'png')):
            parser.error('Figure S6 already exists. Choose a new --output-dir.')
        bootstrap_curves(args.input_dir, args.n_jobs, args.n_bootstrap)
    else:
        print(f'Using saved curves from {path}', flush=True)
    data = pd.read_csv(path)
    if len(data) != 720 or data.duplicated(['Sample', 'Fold', 'Cohort', 'ISOHz']).any():
        raise ValueError('Expected 12 distinct curves with 60 points each')
    draw(data, args.output_dir)


if __name__ == '__main__':
    mp.freeze_support()
    main()
