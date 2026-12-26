"""Plot five-year probabilities (Figure 5)."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

from phewas import nonlinear_phewas as nonlinear
from phewas import linear_phewas as base
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phewas.figures.style import PLOT_FONT
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

from phewas.paths import WORK as ROOT

# Select occipital fast-sigma peak frequency
FEATURE = 'ISO_PK_FREQ_O_FASTSIGMA'
PHECODE = '296.22'
HORIZON = 5 * 365.25
SEED = 20261106
STEM = 'Major_depressive_disorder__ISO_PK_FREQ_O_FASTSIGMA'
ARMS = None


def spline_curve(data, grid, stratified):
    # Refit the primary spline
    controls = base.NUMERIC_COVARIATES + ['Sex_M']
    constants = [c for c in controls if (data.groupby('SiteID')[c].nunique().max()
                                         if stratified else data[c].nunique()) < 2]
    controls = [c for c in controls if c not in constants]
    formula = 'bs(ISO_per_SD, df=4, degree=3) + ' + ' + '.join(controls)
    fit = data.drop(columns=constants + ([] if stratified else ['SiteID']))
    model, status, error = nonlinear.fit_model(fit, formula, stratified)
    if model is None:
        raise RuntimeError(error)
    if max(data.time) < HORIZON:
        raise ValueError('No follow-up support for the 5-year horizon')

    # Estimate survival at discovery mean
    ref = fit.copy()
    ref['ISO_per_SD'] = 0.0
    survival = model.predict_survival_function(ref, times=[HORIZON]).iloc[0].to_numpy(float)
    template = pd.concat([fit.iloc[[0]]] * len(grid), ignore_index=True)
    template['ISO_per_SD'] = grid
    zero = template.iloc[[0]].copy()
    zero['ISO_per_SD'] = 0.0

    def matrix(frame):
        m = model.regressors.transform_df(frame)
        return (m['beta_'] if isinstance(m.columns, pd.MultiIndex) else m).loc[:, model.params_.index]

    # Average probabilities across participants
    log_ratio = (matrix(template).to_numpy() - matrix(zero).to_numpy()) @ model.params_.to_numpy()
    if not np.isfinite(log_ratio).all() or np.max(np.abs(log_ratio)) > 700:
        raise ValueError('Unstable spline contrast')
    curve = 100 * (1 - np.power(survival[:, None], np.exp(log_ratio)).mean(axis=0))
    if not np.isfinite(curve).all() or np.any((curve < -1e-8) | (curve > 100 + 1e-8)):
        raise ValueError('Invalid predicted probability')
    return curve, float(model.log_likelihood_), status


def prepare(project):
    paths = [project / 'datasets/cohort_complete.csv', project / 'datasets/merged_phewas_long.parquet',
             project / 'Nonlinear/nonlinear_all_results.csv']
    hashes = {str(p.relative_to(project)): base.sha256(p) for p in paths}
    results = pd.read_csv(paths[2], dtype={'Phecode': str}, low_memory=False)

    # Require exactly one three-fold hit
    selected = results.loc[results.ReplicatedNonlinear].groupby(['Phecode', 'ISOFeature']).Fold.nunique()
    assert selected.loc[selected.eq(3)].index.tolist() == [(PHECODE, FEATURE)], 'Three-fold selection changed'
    rows = results.loc[results.Phecode.eq(PHECODE) & results.ISOFeature.eq(FEATURE)].sort_values('Fold')
    patients, events, _ = base.load_data(project / 'datasets')
    target = events.loc[events.Phecode.eq(PHECODE)]
    arms = []

    # Reconstruct both risk sets
    for row in rows.itertuples():
        mean, sd = row.ISOScaleMean, row.ISOScaleSD
        risks, frames = [], []
        for phase, sites in [('Discovery', base.FOLDS[row.Fold][0]),
                             ('Replication', [base.FOLDS[row.Fold][1]])]:
            risk, counts = base.risk_set(patients.loc[patients.SiteID.isin(sites)], target)
            assert counts['N'] == getattr(row, phase + 'N')
            assert counts['Events'] == getattr(row, phase + 'Events')
            data = risk[['time', 'event', 'SiteID', *base.NUMERIC_COVARIATES]].copy()
            data['Sex_M'] = risk.Sex.eq('M').astype(float)
            data['ISO_per_SD'] = (risk[FEATURE] - mean) / sd
            frames.append(data.reset_index(drop=True))
            risks.append(counts)
        limits = [np.quantile(d.ISO_per_SD, [.05, .95]) for d in frames]

        # Intersect the central 90% ranges
        lo, hi = max(v[0] for v in limits), min(v[1] for v in limits)
        if not lo < hi:
            raise ValueError('No common central ISO range')
        grid = np.linspace(lo, hi, 60)
        for i, phase in enumerate(['Discovery', 'Replication']):
            data = frames[i]
            x = mean + sd * data.ISO_per_SD.to_numpy()
            raw_grid = mean + sd * grid
            counts, bins = np.histogram(x, bins=18, range=(raw_grid[0], raw_grid[-1]))
            arms.append(dict(fold=int(row.Fold), phase=phase, data=data, grid=grid,
                             raw_grid=raw_grid, mean=mean, sd=sd, hist_counts=counts, hist_bins=bins,
                             sites=getattr(row, phase +'Sites' if phase == 'Discovery' else 'ReplicationSite'),
                             n=len(data), events=int(data.event.sum()), excluded=risks[i],
                n_below=int((x < raw_grid[0]).sum()), n_above=int((x > raw_grid[-1]).sum()),
                q=float(getattr(row, phase + 'BHq')), delta_aic=float(getattr(row, phase + 'DeltaAIC')),
                expected_ll=float(getattr(row, phase + 'SplineLogLikelihood')),
                at_risk_5y=int(data.time.ge(HORIZON).sum())))
    return arms, hashes


def initialize(arms):
    global ARMS
    ARMS = arms


def bootstrap_batch(task):
    arm_id, start, count = task
    arm = ARMS[arm_id]

    # Resample participants within sites
    groups = [g for _, g in arm['data'].groupby('SiteID', sort=True)]
    curves, errors, retries = [], {}, 0
    for attempt in range(start, start + count):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, arm_id, attempt]))
        sample = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups], ignore_index=True)
        try:
            if sample.event.sum() < base.MIN_EVENTS:
                raise ValueError('Fewer than 30 bootstrap events')
            curve, _, status = spline_curve(sample, arm['grid'], arm['phase'] == 'Discovery')
            curves.append(curve)
            retries += int(status == 'ok_after_retry')
        except Exception as exc:
            message = str(exc)
            errors[message] = errors.get(message, 0) + 1
    return arm_id, count, curves, errors, retries


def compute(arms, n_bootstrap, n_jobs, destination):
    # Cross-check nonlinear log likelihoods
    for arm in arms:
        curve, ll, status = spline_curve(arm['data'], arm['grid'], arm['phase'] == 'Discovery')
        np.testing.assert_allclose(ll, arm['expected_ll'], rtol=1e-10, atol=1e-7)
        arm.update(curve=curve, status=status, attempts=0, retries=0, errors={}, samples=[])
    print('Six spline fits verified. Starting bootstrap.', flush=True)

    # Count successful bootstrap refits
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context('spawn'),
                             initializer=initialize, initargs=(arms,)) as pool:
        last_report = time.monotonic()
        while True:
            tasks = []
            for i, a in enumerate(arms):
                needed = n_bootstrap - len(a['samples'])
                count = min(max(0, needed), 3 * n_bootstrap - a['attempts'])
                for offset in range(0, count, 20):
                    tasks.append((i, a['attempts'] + offset, min(20, count - offset)))
            if not tasks:
                break
            for arm_id, count, curves, errors, retries in pool.map(bootstrap_batch, tasks, chunksize=1):
                a = arms[arm_id]
                a['attempts'] += count
                a['retries'] += retries
                a['samples'].extend(curves)
                for message, number in errors.items():
                    a['errors'][message] = a['errors'].get(message, 0) + number
                if time.monotonic() - last_report > 20:
                    print('Bootstrap successes: ' + ', '.join(str(len(a['samples'])) for a in arms), flush=True)
                    last_report = time.monotonic()
    for a in arms:
        if len(a['samples']) < n_bootstrap:
            raise RuntimeError(f"Insufficient successful bootstrap fits: {a['fold']} {a['phase']} {len(a['samples'])}")
        a['lower'], a['upper'] = np.quantile(a['samples'], [.025, .975], axis=0)
    save_data(arms, destination)


def save_data(arms, destination):
    destination.mkdir(parents=True, exist_ok=True)
    curves, histograms, audits = [], [], []
    for a in arms:
        for j, x in enumerate(a['raw_grid']):
            curves.append(dict(Fold=a['fold'], Cohort=a['phase'], ISOHz=x, ISOZ=a['grid'][j],
                               PDP=a['curve'][j], CILower=a['lower'][j], CIUpper=a['upper'][j]))
        for j, count in enumerate(a['hist_counts']):
            histograms.append(dict(Fold=a['fold'], Cohort=a['phase'], BinLeft=a['hist_bins'][j],
                                   BinRight=a['hist_bins'][j + 1], Count=int(count)))
        audits.append(dict(Fold=a['fold'], Cohort=a['phase'], N=a['n'], Events=a['events'],
                           AtRisk5Years=a['at_risk_5y'], Requested=len(a['samples']), Successful=len(a['samples']),
                           Attempts=a['attempts'], Retried=a['retries'], BelowDisplay=a['n_below'],
                           AboveDisplay=a['n_above'], Errors=a['errors'], Exclusions=a['excluded']))
    pd.DataFrame(curves).to_csv(destination / 'pdp_curves.csv', index=False)
    pd.DataFrame(histograms).to_csv(destination / 'histogram_counts.csv', index=False)
    (destination / 'bootstrap_audit.json').write_text(json.dumps(audits, indent=2))


def draw(arms, output):
    plt.rcParams.update({'font.family': PLOT_FONT, 'font.size': 7.5, 'axes.titlesize': 7.5,
                         'axes.labelsize': 9, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                         'axes.linewidth': .7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'})

    fig, axes = plt.subplots(2, 3, figsize=(7.2047244, 5.4724409))  # Set size to 183×139 mm
    fig.subplots_adjust(left=.105, right=.975, bottom=.17, top=.845, wspace=.30, hspace=.70)
    palette = {'Discovery': ('#0072B2', '#88CCEE'), 'Replication': ('#E69F00', '#F3C969')}
    order = [3, 1, 2]
    bar_artists = []
    for col, fold in enumerate(order):
        for row, phase in enumerate(['Discovery', 'Replication']):
            a = next(a for a in arms if a['fold'] == fold and a['phase'] == phase)
            ax = axes[row, col]
            color, fill = palette[phase]
            x, y, lower, upper = a['raw_grid'], a['curve'], a['lower'], a['upper']

            # Plot the observed ISO distribution
            heights = .28 * a['hist_counts'] / max(1, a['hist_counts'].max())
            bars = ax.bar(a['hist_bins'][:-1], heights, width=np.diff(a['hist_bins']), align='edge',
                          bottom=0, transform=ax.get_xaxis_transform(), color='#B8C0C5', alpha=.30,
                          edgecolor='white', linewidth=.25, clip_on=True, zorder=0)
            for bar in bars:
                bar.set_clip_path(ax.patch)
                bar_artists.append((ax, bar))
            ax.fill_between(x, lower, upper, color=fill, alpha=.35, linewidth=0, clip_on=True, zorder=1)
            ax.plot(x, y, color=color, lw=1.65, clip_on=True, zorder=3)
            ax.axvline(a['mean'], color='#626A70', ls=(0, (4, 3)), lw=.8, clip_on=True, zorder=2)
            pad = max(.35, .08 * (float(upper.max()) - float(lower.min())))
            ax.set_ylim(max(0, float(lower.min()) - pad), min(100, float(upper.max())+pad))
            ax.set_xlim(float(x[0]), float(x[-1]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.tick_params(length=3, width=.7)
            q = f"{a['q']:.2e}" if a['q'] < .001 else f"{a['q']:.4f}"
            title = f"{phase}: {a['sites']}\nN = {a['n']:,}, events = {a['events']:,}\nq = {q}, ΔAIC = {a['delta_aic']:.2f}"
            ax.set_title(title, fontsize=7.5, linespacing=1.3, pad=8, fontweight='bold')
            ax.annotate(chr(97 + row *3+col), xy=(0, 1), xycoords='axes fraction',
                        xytext=(-16, 25), textcoords='offset points', fontsize=9,
                        fontweight='bold', ha='left', va='bottom')
    fig.text(.5, .968, 'Major depressive disorder', ha='center', va='top',fontsize=11,fontweight='bold')
    fig.text(.026, .51, 'Adjusted 5-year probability (%)', rotation=90, rotation_mode='anchor',ha='center',va='center',fontsize=9)
    fig.text(.54, .092, 'Fast-sigma ISO peak frequency — occipital region (Hz)', ha='center', fontsize=9,fontweight='bold')
    fig.legend(handles=[Line2D([], [], color=palette['Discovery'][0], lw=1.65, label='Discovery'),
        Line2D([], [], color=palette['Replication'][0], lw=1.65, label='Replication'),
        Patch(facecolor=palette['Discovery'][1], alpha=.35, label='95% bootstrap CI'),
        Patch(facecolor='#B8C0C5', alpha=.30, label='ISO distribution')], loc='lower center',
        bbox_to_anchor=(.54, .018), ncol=4, fontsize=7.5, columnspacing=1,handlelength=1.7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, bar in bar_artists:
        box, bounds = bar.get_window_extent(renderer), ax.get_window_extent(renderer)
        assert box.x0 >= bounds.x0 - 1e-6 and box.x1 <= bounds.x1 + 1e-6
        assert box.y0 >= bounds.y0 - 1e-6 and box.y1 <= bounds.y1 + 1e-6
    qa = output / 'QA'
    qa.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f'{STEM}.pdf')
    fig.savefig(output / f'{STEM}.svg')
    fig.savefig(output / f'{STEM}.png', dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--n-jobs', type=int, default=4)
    parser.add_argument('--n-bootstrap', type=int, default=1000)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.n_jobs < 1 or args.n_bootstrap < 1:
        parser.error('Jobs and bootstrap count must be positive')
    output = args.output_dir or args.project_dir / 'Figures/PDP'
    source = output / 'source_data'
    arms, hashes = prepare(args.project_dir)

    # Validate cached curves before reuse
    signature = {'inputs': hashes, 'bootstrap': args.n_bootstrap, 'seed':SEED}
    if args.plot_only:
        assert json.loads((source / 'provenance.json').read_text()) == signature, 'Cached data do not match current inputs/settings'
        curves = pd.read_csv(source / 'pdp_curves.csv')
        for a in arms:
            c = curves.loc[curves.Fold.eq(a['fold']) & curves.Cohort.eq(a['phase'])].sort_values('ISOZ')
            np.testing.assert_allclose(c.ISOZ, a['grid'])
            a.update(curve=c.PDP.to_numpy(), lower=c.CILower.to_numpy(), upper=c.CIUpper.to_numpy())
    else:
        compute(arms, args.n_bootstrap, args.n_jobs, source)
        if any(base.sha256(args.project_dir /p) != h for p, h in hashes.items()):
            raise RuntimeError('Source files changed during fitting')
        (source / 'provenance.json').write_text(json.dumps(signature, indent=2))
    draw(arms, output)
    print(f'Saved PDP figure in {output}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
