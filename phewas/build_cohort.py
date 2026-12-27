"""Build the ISO study cohort."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from phewas.paths import CLINICAL, INPUT, ISO_FILE, WORK

# Define input and output paths
INPUT_DIR = INPUT
SLEEP_FILE = INPUT_DIR / 'sleep_parameters_v2.csv'
OUTPUT_DIR = WORK / 'datasets'

KEYS = ['SiteID', 'BDSPPatientID', 'SessionID']
SITES = ['S0001', 'I0004', 'I0006']  # Exclude I0002 for missing BMI
MEDS = ['benzodiazepines', 'antidepressants', 'sedatives',
        'antiepileptics', 'stimulants']

# ISO features, already averaged across left and right channels
ISO = [f'ISO_{metric}_{region}' for metric in ['BP', 'PK_FREQ']
       for region in ['C_ALPHA', 'C_FASTSIGMA', 'F_SLOWSIGMA', 'O_FASTSIGMA']]

SLEEP = ['TST_h', 'WASO_min', 'N1%', 'N2%', 'N3%', 'REM%', 'AHI', 'ArI', 'PLMI']
DATES = ['StartDateTime', 'last_note_date', 'date_of_death']
COVARIATES = ['Age', 'Sex', 'BMI', 'AHI', *MEDS]
PATIENT_COLUMNS = [*KEYS, *ISO, *COVARIATES, 'Race',
                   *[c for c in SLEEP if c != 'AHI'], *DATES,
                   'TimeToCensoring', 'TimeToDeath']
DIAGNOSIS_COLUMNS = ['Phecode', 'PhecodeString', 'PhecodeCategory',
                     'PhecodeCategoryGroupNum', 'first_phecode_time', 'TimeToEvent']


def normalize_keys(frame, source, unique=True):
    """Validate PSG session identifiers."""
    frame = frame.rename(columns={'sessionID': 'SessionID'}).copy()
    frame['SiteID'] = frame['SiteID'].astype('string').str.strip()
    if (frame.SiteID.isna() | frame.SiteID.eq('')).any():
        raise ValueError(f'{source}: missing SiteID')
    for key in KEYS[1:]:
        values = pd.to_numeric(frame[key], errors='raise')
        if (values.isna() | ~np.isfinite(values) | values.mod(1).ne(0)).any():
            raise ValueError(f'{source}: {key} is missing or not an integer')
        frame[key] = values.astype('int64')
    if unique and frame.duplicated(KEYS).any():
        raise ValueError(f'{source}: duplicate PSG records; review the source before joining')
    return frame


def read_table(path, columns):
    frame = (pd.read_parquet(path, columns=columns) if path.suffix == '.parquet'
             else pd.read_csv(path, usecols=columns))
    return normalize_keys(frame, path.name)


def build_cohort(input_dir, sleep_file=SLEEP_FILE, clinical_file=CLINICAL, iso_file=ISO_FILE):
    # The ISO file defines the final cohort
    patients = read_table(iso_file, KEYS + ISO)

    # Require one PSG per participant
    if patients.duplicated(KEYS[:2]).any():
        raise ValueError('ISO contains multiple PSGs per patient')
    patients[ISO] = patients[ISO].apply(pd.to_numeric, errors='raise')

    # Match records by PSG session
    sleep = read_table(sleep_file, KEYS + SLEEP)
    race = read_table(input_dir / 'race.csv', KEYS + ['Race'])
    clinical = read_table(clinical_file,
                          KEYS + ['AgeAtVisit', 'sex', 'bmi'] +MEDS+DATES)
    clinical = clinical.rename(columns={'AgeAtVisit': 'Age', 'sex': 'Sex', 'bmi': 'BMI'})
    for table in [sleep, race, clinical]:
        patients = patients.merge(table, on=KEYS, how='left', validate='one_to_one')
    numeric = ['Age', 'BMI', 'AHI', *MEDS]
    patients[numeric] = patients[numeric].apply(pd.to_numeric, errors='raise')
    patients['Sex'] = patients.Sex.astype('string').str.strip().str.upper()
    for col in DATES:
        patients[col] = pd.to_datetime(patients[col], format='mixed', errors='raise')

    # Calculate days since PSG
    baseline = patients.StartDateTime.dt.normalize()
    for target, date in [('TimeToCensoring', 'last_note_date'),
                         ('TimeToDeath', 'date_of_death')]:
        patients[target] = (patients[date].dt.normalize() - baseline).dt.days.astype('Int64')

    # Check the cohort without filtering it
    checks = {
        'study site': patients.SiteID.isin(SITES),
        'complete ISO features': np.isfinite(patients[ISO]).all(axis=1),
        'complete covariates': (patients[COVARIATES].notna().all(axis=1)
                                & np.isfinite(patients[numeric]).all(axis=1)),
        'age >= 18': patients.Age.ge(18),
        'valid covariates': (patients.Sex.isin(['F', 'M']) & patients.BMI.gt(0)
                             & patients.AHI.ge(0) & patients[MEDS].isin([0, 1]).all(axis=1)),
        'censoring time missing or > 0': patients.TimeToCensoring.isna() | patients.TimeToCensoring.gt(0),
    }
    failed = {name: int((~ok.fillna(False).astype(bool)).sum()) for name, ok in checks.items()}
    failed = {name: n for name, n in failed.items() if n}
    if failed or patients.empty:
        raise ValueError(f'Input tables do not match the final cohort (n={len(patients):,}); '
                         f'participants failing each check: {failed}')
    cohort = patients[PATIENT_COLUMNS].sort_values(KEYS)
    print(f'Participants: {len(cohort):,}')
    print('By site: ' + '; '.join(f'{s}={int(cohort.SiteID.eq(s).sum()):,}' for s in SITES))
    print(f'Retained with missing censoring time: {cohort.TimeToCensoring.isna().sum():,}')
    return cohort.reset_index(drop=True)


def load_diagnoses(input_dir, cohort):
    """Keep baseline and earlier diagnoses."""
    pieces = []
    source_columns = ['SiteID', 'BDSPPatientID', 'sessionID', *DIAGNOSIS_COLUMNS]

    # Load first diagnoses by site
    for site in SITES:
        path = input_dir / 'HSP_phecode_v2' / site/'phecode_long.csv'
        people = cohort.loc[cohort.SiteID.eq(site), KEYS]
        for chunk in pd.read_csv(path, usecols=source_columns, dtype='string', chunksize=100_000):
            chunk = normalize_keys(chunk, str(path), unique=False)
            if not chunk.SiteID.eq(site).all():
                raise ValueError(f'{path}: SiteID differs from the containing site directory')
            linked = chunk.merge(people, on=KEYS, how='inner', validate='many_to_one')
            if not linked.empty:
                pieces.append(linked)
    if not pieces:
        return pd.DataFrame(columns=KEYS + DIAGNOSIS_COLUMNS)

    # Check for conflicting diagnoses
    diagnoses = pd.concat(pieces, ignore_index=True).drop_duplicates()
    if (diagnoses.Phecode.isna() | diagnoses.Phecode.str.strip().eq('')).any():
        raise ValueError('Missing Phecode in a diagnosis record')
    if diagnoses.duplicated(KEYS + ['Phecode']).any():
        raise ValueError('Conflicting patient/PSG/Phecode records; review the source')
    for col in ['TimeToEvent', 'PhecodeCategoryGroupNum']:
        diagnoses[col] = pd.to_numeric(diagnoses[col], errors='raise')
        if (~np.isfinite(diagnoses[col].dropna())).any():
            raise ValueError(f'HSP: {col} contains infinite values')
    diagnoses['first_phecode_time'] = pd.to_datetime(
        diagnoses.first_phecode_time, format='mixed', errors='raise')
    return diagnoses[KEYS + DIAGNOSIS_COLUMNS].sort_values(KEYS + ['Phecode']).reset_index(drop=True)


def save_datasets(cohort, diagnoses, output_dir):
    # Keep participants without diagnoses
    merged = cohort.merge(diagnoses, on=KEYS, how='left', validate='one_to_many')
    if len(merged[KEYS].drop_duplicates()) != len(cohort):
        raise ValueError('The diagnosis merge changed the participant count')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Verify files before replacement
    csv_path = output_dir / 'cohort_complete.csv'
    parquet_path = output_dir / 'merged_phewas_long.parquet'
    temp_csv, temp_parquet = csv_path.with_suffix('.tmp'), parquet_path.with_suffix('.tmp')
    try:
        cohort.to_csv(temp_csv, index=False, encoding='utf-8-sig')
        merged.to_parquet(temp_parquet, index=False)
        csv_check = pd.read_csv(temp_csv, parse_dates=DATES, date_format='mixed')
        csv_check = csv_check.astype({c: cohort[c].dtype for c in DATES})
        pd.testing.assert_frame_equal(cohort.convert_dtypes(), csv_check.convert_dtypes(),
                                      check_dtype=False, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(merged.convert_dtypes(),
                                      pd.read_parquet(temp_parquet).convert_dtypes(), check_dtype=False)
        temp_csv.replace(csv_path)
        temp_parquet.replace(parquet_path)
    finally:
        temp_csv.unlink(missing_ok=True)
        temp_parquet.unlink(missing_ok=True)
    print(f'Diagnosis records: {len(diagnoses):,}; retained without diagnoses: {merged.Phecode.isna().sum():,}')
    print(f'Saved and verified: {output_dir}\n  {csv_path.name}\n  {parquet_path.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT_DIR)
    parser.add_argument('--sleep-file', type=Path)
    parser.add_argument('--clinical-file', type=Path)
    parser.add_argument('--iso-file', type=Path, default=ISO_FILE)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    input_dir, output_dir = args.input_dir.resolve(), args.output_dir.resolve()
    if output_dir == input_dir or output_dir in input_dir.parents:
        raise ValueError('Output must not be the source data directory or its ancestor')
    sleep_file = args.sleep_file or input_dir / 'sleep_parameters_v2.csv'
    clinical = args.clinical_file or (CLINICAL if input_dir == INPUT else input_dir / 'clinical.parquet')
    cohort = build_cohort(input_dir, sleep_file, clinical, args.iso_file)
    diagnoses = load_diagnoses(input_dir, cohort)
    save_datasets(cohort, diagnoses, output_dir)
    print('M1 and M2 share the same cohort.')


if __name__ == '__main__':
    main()
