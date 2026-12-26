"""Summarize participant characteristics (Table 1)."""

from pathlib import Path
import argparse
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from phewas.paths import WORK as ROOT

SITES = ['S0001', 'I0004', 'I0006']
MEDS = {'Benzodiazepines': 'benzodiazepines', 'Antidepressants': 'antidepressants',
        'Sedatives / hypnotics': 'sedatives', 'Antiepileptics': 'antiepileptics',
        'Stimulants': 'stimulants'}
SLEEP = {'Total sleep time, hours': 'TST_h', 'Wake after sleep onset, minutes': 'WASO_min',
         'N1, %': 'N1%', 'N2, %': 'N2%', 'N3, %': 'N3%', 'REM, %': 'REM%',
         'Apnea–hypopnea index, events/hour': 'AHI',
         'Arousal index, events/hour': 'ArI',
         'Periodic limb movement index, events/hour': 'PLMI'}


def summarize(data):
    # Require one record per participant
    required = ['Age', 'Sex', 'BMI', 'Race', *MEDS.values(), *SLEEP.values()]
    keys = ['SiteID', 'BDSPPatientID', 'SessionID']
    if data.empty or data.duplicated(keys[:2]).any():
        raise ValueError('Input must be a nonempty patient table with one row per participant')
    if set(data.SiteID) != set(SITES):
        raise ValueError('Expected sites: S0001, I0004, I0006')
    for col in ['Age', 'BMI', *MEDS.values(), *SLEEP.values()]:
        data[col] = pd.to_numeric(data[col], errors='raise')
        if (~np.isfinite(data[col].dropna())).any():
            raise ValueError(f'{col} contains infinite values')
    if not data.Sex.dropna().isin(['F', 'M']).all():
        raise ValueError('Sex contains undefined codes')
    for col in MEDS.values():
        if not data[col].dropna().isin([0, 1]).all():
            raise ValueError(f'{col} must contain 0, 1, or missing values')

    # Summarize overall and by site
    groups = {'Overall': data, **{s: data.loc[data.SiteID.eq(s)] for s in SITES}}
    rows, sections = [], set()

    def add(label, values=None):
        if values is None:
            sections.add(label)
        rows.append([label, *(values if values is not None else [''] * 4)])

    def missing(col):
        if data[col].isna().any():
            add('    Missing: ' + col + ', n', [str(g[col].isna().sum()) for g in groups.values()])

    # Exclude missing values per measure
    def continuous(label, col, median=False):
        cells = []
        for g in groups.values():
            v = g[col].dropna()
            if v.empty:
                cells.append('NA')
            elif median:
                q1, q2, q3 = v.quantile([.25, .5, .75], interpolation='linear')
                cells.append(f'{q2:.1f} ({q1:.1f}–{q3:.1f})')
            else:
                sd = f'{v.std(ddof=1):.1f}' if len(v) > 1 else 'NA'
                cells.append(f'{v.mean():.1f} ({sd})')
        add(label, cells)
        missing(col)

    # Exclude missing values from denominators
    def categorical(label, col, value):
        cells = []
        for g in groups.values():
            v = g[col].dropna()
            cells.append(f'{v.eq(value).sum():,} ({100*v.eq(value).mean():.1f}%)' if len(v) else 'NA')
        add('    ' + label, cells)

    add('Sample size, n', [f'{len(g):,}' for g in groups.values()])
    continuous('Age, mean (SD), years', 'Age')
    add('Sex, n (%)')
    for label, value in [('Female', 'F'), ('Male', 'M')]:
        categorical(label, 'Sex', value)
    missing('Sex')
    continuous('BMI, mean (SD), kg/m²', 'BMI')
    add('Race, n (%)')
    races = ['Asian', 'Black', 'White'] + sorted(set(data.Race.dropna()) - {'Asian', 'Black', 'White'})
    for value in races:
        categorical(value, 'Race', value)
    missing('Race')
    add('Medication use, n (%)')
    for label, col in MEDS.items():
        categorical(label, col, 1)
        missing(col)
    add('Sleep metrics, median (IQR)†')
    for label, col in SLEEP.items():
        continuous('    ' + label, col, median=True)
    table = pd.DataFrame(rows, columns=['Characteristic', *groups])
    availability = ('No missing values for the characteristics shown.' if not data[required].isna().any().any()
                    else 'Statistics use available observations for each variable; missing counts are shown separately.')
    notes = ['Values are mean (sample SD), n (%), or median (25th–75th percentile). ' + availability,
             '† Sleep metrics are reported as supplied. TST and sleep-stage percentage definitions require source verification.',
             'Source: cohort_complete.csv; one record per participant. BMI, body mass index; IQR, interquartile range.']
    return table, sections, notes


def render(table, sections, notes, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(12.4, 11.2 + max(0, len(table) - 26) * .30), facecolor='white')
    fig.subplots_adjust(left=.035, right=.965, top=.91, bottom=.16)
    ax.axis('off')
    fig.text(.035, .965, 'Table 1. Participant characteristics', fontsize=17, weight='bold', va='top')
    headers = ['Characteristic', 'Overall', *[f'Site {s}' for s in SITES]]
    artist = ax.table(cellText=table.values.tolist(), colLabels=headers, cellLoc='center',
                      colWidths=[.43, .1425, .1425, .1425, .1425], bbox=[0, 0, 1, 1])
    artist.auto_set_font_size(False)
    artist.set_fontsize(10)
    for (row, col), cell in artist.get_celld().items():
        cell.set_edgecolor('#d6dce1')
        cell.set_linewidth(.45)
        cell.PAD = .025
        if col == 0:
            cell.set_text_props(ha='left')
        if row == 0:
            cell.set_facecolor('#263b4b')
            cell.set_text_props(color='white', weight='bold')
        elif table.iloc[row - 1, 0] in sections:
            cell.set_facecolor('#e9eef2')
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('white')
    fig.text(.035, .125, '\n'.join(textwrap.fill(n, width=145) for n in notes),
             fontsize=8.6, va='top', linespacing=1.6, color='#333333')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for cell in artist.get_celld().values():
        if cell.get_text().get_window_extent(renderer).width > cell.get_window_extent(renderer).width - 3:
            raise ValueError('Table text exceeds the cell width; increase the table width')
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'datasets/cohort_complete.csv')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'Table1')
    args = p.parse_args()
    data = pd.read_csv(args.input)
    table, sections, notes = summarize(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render(table, sections, notes, args.output_dir / 'Table1.png')

    export = pd.concat([table, pd.DataFrame([[n, '', '', '', ''] for n in notes], columns=table.columns)], ignore_index=True)
    csv = args.output_dir / 'Table1.csv'
    export.to_csv(csv, index=False, encoding='utf-8-sig')
    pd.testing.assert_frame_equal(export, pd.read_csv(csv, keep_default_na=False))
    print(f'Table 1 created: {len(data):,} participants; {len(table)} rows.')
    print(f'Output: {args.output_dir}')
    print('Saved Table1.csv and Table1.png.')


if __name__ == '__main__':
    main()
