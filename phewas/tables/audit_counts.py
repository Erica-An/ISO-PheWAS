"""Count cohort exclusions (Figure S1)."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from phewas import build_cohort as base
from phewas.paths import CLINICAL, WORK


def main():
    output = WORK / "Flow"
    output.mkdir(parents=True, exist_ok=True)

    # Match records by PSG session
    source = base.INPUT_DIR
    channels = [c for pair in base.ISO_PAIRS.values() for c in pair]
    raw = base.read_table(source / 'dataset_ISO_luna_cross_sectional.csv', base.KEYS + channels)
    assert not raw.duplicated(base.KEYS[:2]).any()
    patients = raw.loc[raw.SiteID.isin(base.SITES)].copy()
    clinical = base.read_table(CLINICAL,
                               base.KEYS + ['AgeAtVisit', 'sex', 'bmi'] +base.MEDS+base.DATES)
    clinical = clinical.rename(columns={'AgeAtVisit': 'Age', 'sex': 'Sex', 'bmi': 'BMI'})
    sleep = base.read_table(base.SLEEP_FILE, base.KEYS + base.SLEEP)
    patients = patients.merge(clinical, on=base.KEYS, how='left',
                              validate='one_to_one', indicator='ClinicalMatch')
    patients = patients.merge(sleep, on=base.KEYS, how='left', validate='one_to_one')
    for name, pair in base.ISO_PAIRS.items():
        patients[name] = patients[pair].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan).mean(axis=1)
    numeric = ['Age', 'BMI', 'AHI', *base.MEDS]
    patients[numeric] = patients[numeric].apply(pd.to_numeric, errors='raise')
    patients['Sex'] = patients.Sex.astype('string').str.strip().str.upper()
    for name in base.DATES:
        patients[name] = pd.to_datetime(patients[name], format='mixed', errors='raise')
    censor = (patients.last_note_date.dt.normalize() - patients.StartDateTime.dt.normalize()).dt.days

    # Apply exclusions in flowchart order
    conditions = [
        ('Exact clinical session match', patients.ClinicalMatch.eq('both')),
        ('Age >=18', patients.Age.ge(18)),
        ('Complete ISO', patients[list(base.ISO_PAIRS)].notna().all(axis=1) & np.isfinite(patients[list(base.ISO_PAIRS)]).all(axis=1)),
        ('Complete required covariates', patients[base.COVARIATES].notna().all(axis=1) & np.isfinite(patients[numeric]).all(axis=1)),
        ('Valid covariates', patients.Sex.isin(['F', 'M']) & patients.BMI.gt(0)&patients.AHI.ge(0)&patients[base.MEDS].isin([0, 1]).all(axis=1)),
        ('Censoring missing or >0', censor.isna() | censor.gt(0)),
    ]
    mask = pd.Series(True, index=patients.index)
    stages = []
    for name, condition in conditions:
        before = int(mask.sum())
        mask &= condition.fillna(False)
        stages.append({'stage': name, 'before': before, 'excluded': before-int(mask.sum()), 'retained': int(mask.sum())})

    # Cross-check retained session IDs
    saved = pd.read_csv(WORK / 'datasets/cohort_complete.csv')
    expected = saved[base.KEYS].sort_values(base.KEYS).reset_index(drop=True)
    actual = patients.loc[mask, base.KEYS].sort_values(base.KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False)

    report = {'source_n': len(raw), 'selected_sites_n': len(patients),
              'source_site_counts': raw.groupby('SiteID').size().to_dict(),
              'stages': stages, 'final_n': int(mask.sum()),
              'final_site_counts': patients.loc[mask].groupby('SiteID').size().to_dict(),
              'missing_censoring_retained': int(censor.loc[mask].isna().sum()),
              'saved_cohort_identical_keys': True}
    files = [source / 'dataset_ISO_luna_cross_sectional.csv', CLINICAL,
             base.SLEEP_FILE, WORK / 'datasets/cohort_complete.csv', Path(base.__file__)]
    report['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (output / 'counts.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame(stages).to_csv(output / 'flow_counts.csv', index=False)
    print(f"Cohort counts verified ({len(actual):,} participants).")


if __name__ == "__main__":
    main()
