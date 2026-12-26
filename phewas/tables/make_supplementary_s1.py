"""Summarize risk sets (Table S1)."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from phewas.paths import INPUT
from phewas import linear_phewas as base

import numpy as np
import pandas as pd

from phewas.paths import WORK as ROOT

EXCLUSIONS = ['PrevalentExcluded', 'UnknownDiagnosisTimeExcluded',
              'NonpositiveDeathExcluded', 'NoFollowupExcluded']
STEM = 'Supplementary_Table_S1'
CATALOG_DIR = INPUT / 'HSP_phecode_v2'


def read_catalog(directory, sites):
    columns = ['Phecode', 'PhecodeString', 'PhecodeCategory']

    # Compare phecode catalogs across sites
    frames = [pd.read_csv(directory / site / 'phecode_category.csv', dtype=str,
                          usecols=columns)[columns].sort_values('Phecode').reset_index(drop=True)
              for site in sites]
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], frame)
    catalog = frames[0].rename(columns={'PhecodeString': 'Outcome', 'PhecodeCategory': 'Category'})
    catalog['Category'] = catalog.Category.fillna('Unassigned')
    if catalog.Phecode.isna().any() or catalog.Phecode.duplicated().any() or catalog.Outcome.isna().any():
        raise ValueError('The supplied phecode catalog has missing or duplicated identifiers')
    return catalog.assign(Order=pd.to_numeric(catalog.Phecode, errors='raise')).sort_values(
        ['Order', 'Phecode']).drop(columns='Order').reset_index(drop=True)


def build_tables(base, patients, events, catalog):
    people = {site: patients.loc[patients.SiteID.eq(site), base.KEYS + ['TimeToDeath', 'TimeToCensoring']]
              for site in base.SITES}
    groups = dict(tuple(events.groupby('Phecode', sort=False)))
    empty = events.iloc[:0]
    overview, details, folds = [], [], []

    # Count eligible participants and cases
    for number, meta in enumerate(catalog.to_dict('records'), 1):
        target = groups.get(meta['Phecode'], empty)
        by_site = {}
        for site, cohort in people.items():
            _, counts = base.risk_set(cohort, target)

            # Count participants without follow-up
            counts['NoFollowupExcluded'] = len(cohort) - counts['N'] - sum(counts[c] for c in EXCLUSIONS[:-1])
            assert counts['NoFollowupExcluded'] >= 0
            assert len(cohort) == counts['N'] + sum(counts[c] for c in EXCLUSIONS)
            assert 0 <= counts['Events'] <= counts['N']
            counts.update(ParentCohortN=len(cohort), RecordedDiagnosisN=int(target.SiteID.eq(site).sum()))
            by_site[site] = counts
            details.append({**meta, 'Population': site, **counts})
        total = {key: sum(row[key] for row in by_site.values()) for key in next(iter(by_site.values()))}
        details.append({**meta, 'Population': 'Overall', **total})
        row = {**meta, 'ObservedInCohort': 'Yes' if len(target) else 'No',
               'OverallRiskSetN': total['N'], 'OverallIncidentEvents': total['Events']}
        for site in base.SITES:
            row.update({f'{site}RiskSetN': by_site[site]['N'], f'{site}IncidentEvents': by_site[site]['Events']})
        eligible_discovery = 0
        for fold, (discovery, replication) in base.FOLDS.items():
            dn = sum(by_site[s]['N'] for s in discovery)
            de = sum(by_site[s]['Events'] for s in discovery)
            re = by_site[replication]['Events']
            eligible_discovery += de >= base.MIN_EVENTS
            folds.append({**meta, 'Fold': fold, 'DiscoverySites': '+'.join(discovery),
                          'ReplicationSite': replication, 'DiscoveryN': dn, 'DiscoveryEvents': de,
                          'ReplicationN': by_site[replication]['N'], 'ReplicationEvents': re,
                          'DiscoveryEventEligible': 'Yes' if de >= base.MIN_EVENTS else 'No',
                          'ReplicationEventEligible': 'Yes' if re >= base.MIN_EVENTS else 'No'})
        row['DiscoveryFoldsWith30Events'] = int(eligible_discovery)
        row['ReplicationSitesWith30Events'] = sum(c['Events'] >= base.MIN_EVENTS for c in by_site.values())
        overview.append(row)
        if number % 300 == 0 or number == len(catalog):
            print(f'Summarized {number:,}/{len(catalog):,} phecodes', flush=True)
    detail = pd.DataFrame(details).rename(columns={'N': 'RiskSetN', 'Events': 'IncidentEvents'})
    first = ['Phecode', 'Outcome', 'Category', 'Population', 'ParentCohortN', 'RecordedDiagnosisN']
    detail = detail[first + EXCLUSIONS + ['RiskSetN', 'IncidentEvents']]
    return pd.DataFrame(overview), detail, pd.DataFrame(folds)


# Cross-check both PheWAS screens
def validate_results(project, folds, detail, observed_codes):
    reports = {}
    for folder, filename in [('Linear', 'linear_all_results.csv'), ('Nonlinear', 'nonlinear_all_results.csv')]:
        path = project / folder / filename
        saved = pd.read_csv(path, dtype={'Phecode': str}, low_memory=False)
        if set(saved.Phecode) != set(observed_codes):
            raise ValueError(f'{filename}: phecode coverage differs from the current cohort')
        keys = ['Phecode', 'Fold']
        expected = folds.set_index(keys)
        checks = {}
        for label in ['Discovery', 'Replication']:
            columns = [f'{label}N', f'{label}Events']
            available = saved.loc[saved[columns[0]].notna(), keys + columns].drop_duplicates()
            if available.duplicated(keys).any():
                raise ValueError(f'{filename}: inconsistent {label} counts across ISO features')
            aligned = expected.loc[pd.MultiIndex.from_frame(available[keys]), columns]
            np.testing.assert_array_equal(available[columns].to_numpy(), aligned.to_numpy())
            checks[label + 'RiskSetsMatched'] = len(available)
        if folder == 'Nonlinear':
            d = detail.loc[detail.Population.ne('Overall')].set_index(['Phecode', 'Population'])
            corrected = 0
            for label in ['Discovery', 'Replication']:
                cols = [label + c for c in EXCLUSIONS]
                rows = saved.loc[saved[label + 'N'].notna(), keys + cols].drop_duplicates()
                for record in rows.to_dict('records'):
                    sites = expected.loc[(record['Phecode'], record['Fold']),
                                         'DiscoverySites' if label == 'Discovery' else 'ReplicationSite'].split('+')
                    actual = d.loc[[(record['Phecode'], s) for s in sites], EXCLUSIONS].sum().to_numpy()
                    np.testing.assert_array_equal([record[c] for c in cols[:-1]], actual[:-1])
                    if record[cols[-1]] != actual[-1]:
                        if record[cols[-1]] > actual[-1]:
                            raise ValueError('Nonlinear exclusions exceed the count without follow-up')
                        corrected += 1
            checks['LegacyNoFollowupCountersCorrected'] = corrected
        reports[folder] = checks
    return reports


# Prepare headers, definitions and sources
def workbook_payload(overview, details, folds, minimum_events):
    labels = {
        'ObservedInCohort': 'Diagnosis recorded', 'Population': 'Population',
        'ParentCohortN': 'Cohort N', 'RecordedDiagnosisN': 'Diagnosis records',
        'PrevalentExcluded': 'Prevalent disease',
        'UnknownDiagnosisTimeExcluded': 'Missing diagnosis time',
        'NonpositiveDeathExcluded': 'Death at/before baseline',
        'NoFollowupExcluded': 'No valid follow-up', 'RiskSetN': 'Risk set N',
        'IncidentEvents': 'Incident events', 'DiscoverySites': 'Discovery sites',
        'ReplicationSite': 'Replication site', 'DiscoveryN': 'Discovery N',
        'DiscoveryEvents': 'Discovery events', 'ReplicationN': 'Replication N',
        'ReplicationEvents': 'Replication events',
        'DiscoveryEventEligible': 'Discovery event eligible',
        'ReplicationEventEligible': 'Replication event eligible',
        'DiscoveryFoldsWith30Events': 'Eligible discovery folds',
        'ReplicationSitesWith30Events': 'Eligible replication sites'}
    for population in ['Overall', 'S0001', 'I0004', 'I0006']:
        labels[population + 'RiskSetN'] = population + ' N'
        labels[population + 'IncidentEvents'] = population + ' events'
    notes = [
        ('Coverage', f'{len(overview):,} catalog phecodes, including {overview.ObservedInCohort.eq("Yes").sum():,} with diagnosis records in the primary cohort.'),
        ('RiskSetN', 'Participants eligible for the target disease analysis after the exclusions listed below.'),
        ('IncidentEvents', 'New diagnoses during follow-up, on or before death or censoring. Disease events take priority on tied dates.'),
        ('ObservedInCohort', 'At least one diagnosis record, including diagnoses before baseline.'),
        ('PrevalentExcluded', 'Target diagnosis on or before the sleep study.'),
        ('UnknownDiagnosisTimeExcluded', 'Target diagnosis recorded with missing diagnosis time.'),
        ('NonpositiveDeathExcluded', 'Death on or before the sleep study, after earlier exclusions.'),
        ('NoFollowupExcluded', 'No positive disease, death or censoring endpoint after earlier exclusions.'),
        ('Exclusion counts', 'Mutually exclusive. Cohort N equals risk set N plus all four exclusion counts.'),
        ('Event eligibility', f'At least {minimum_events} incident events in the relevant discovery pool or replication site. Replication also requires discovery BH selection.'),
        ('Eligible folds/sites', 'Counts range from 0 to 3 and refer to the event-count requirement.'),
        ('Scope', 'Primary linear and nonlinear risk sets. Prediction and age-sex subsets are reported separately.')]
    tables = []
    for name, title, frame in [('S1', 'Outcome-specific risk sets and event-count eligibility', overview),
                               ('Risk set detail', 'Outcome-specific exclusions by site and overall', details),
                               ('LOSO eligibility', 'Event-count eligibility in each discovery and replication fold', folds)]:
        headers = [labels.get(c, c) for c in frame]
        tables.append(dict(name=name, title=title, headers=headers,
                           rows=frame.to_numpy().tolist(), freezeColumns=3))
    notes = [(labels.get(term, term), definition) for term, definition in notes]
    return dict(title='Supplementary Table S1', subtitle='Primary cohort risk sets and incident events', tables=tables,
                notes=[dict(term=k, definition=v) for k, v in notes],
                sources=[dict(name='Cohort and diagnoses', detail='cohort_complete.csv and merged_phewas_long.parquet'),
                         dict(name='Catalog', detail='HSP_phecode_v2/<site>/phecode_category.csv; identical in the three included sites'),
                         dict(name='Risk-set rules', detail='linear_phewas.py: load_data and risk_set; shared by nonlinear_phewas.py'),
                         dict(name='Count validation', detail='linear_all_results.csv and nonlinear_all_results.csv')])


def save_workbook(payload, path):
    """Write phecodes as text."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    extra = [
        {"name": title, "headers": headers, "rows": [list(row.values()) for row in payload[key]],
         "freezeColumns": 1}
        for title, headers, key in [("Notes", ["Term", "Definition"], "notes"),
                                    ("Sources", ["Input", "Description"], "sources")]
    ]
    for item in payload["tables"] + extra:
        sheet = book.create_sheet(item["name"])
        sheet.append(item["headers"])
        for row in item["rows"]:
            sheet.append(row)
        sheet.freeze_panes = sheet.cell(2, item["freezeColumns"] + 1)
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="173552")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            i = cell.column
            width = (32 if i == 1 else 105) if item in extra else {1: 14, 2: 62, 3: 29}.get(i, 19)
            sheet.column_dimensions[get_column_letter(i)].width = width
        sheet.row_dimensions[1].height = 34
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
            if item in extra:
                sheet.row_dimensions[row[0].row].height = 46
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir', type=Path, default=ROOT)
    parser.add_argument('--catalog-dir', type=Path, default=CATALOG_DIR)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--csv-only', action='store_true', help='Skip the Excel workbook')
    parser.add_argument('--payload-json', type=Path, help='Save workbook data as JSON')
    args = parser.parse_args()
    project = args.project_dir.resolve()

    output = args.output_dir or project / 'Supplementary Materials'
    patients, events, metadata = base.load_data(project / 'datasets')
    catalog = read_catalog(args.catalog_dir, base.SITES)
    if not set(metadata.Phecode) <= set(catalog.Phecode):
        raise ValueError('The catalog does not cover all observed phecodes')
    pd.testing.assert_frame_equal(metadata.sort_values('Phecode').reset_index(drop=True),
                                  catalog.loc[catalog.Phecode.isin(metadata.Phecode)].sort_values(
                                      'Phecode').reset_index(drop=True), check_dtype=False)

    overview, detail, folds = build_tables(base, patients, events, catalog)
    validation = validate_results(project, folds, detail, metadata.Phecode)
    output.mkdir(parents=True, exist_ok=True)
    payload = workbook_payload(overview, detail, folds, base.MIN_EVENTS)
    if args.payload_json:
        args.payload_json.parent.mkdir(parents=True, exist_ok=True)
        args.payload_json.write_text(json.dumps(payload))
    if not args.csv_only:
        save_workbook(payload, output / "S1. Phecode catalogue.xlsx")
    overview.to_csv(output / f'{STEM}.csv', index=False, encoding='utf-8-sig')

    sources = [project / 'datasets/cohort_complete.csv', project / 'datasets/merged_phewas_long.parquet',
               Path(base.__file__), project / 'Linear/linear_all_results.csv',
               project / 'Nonlinear/nonlinear_all_results.csv', *[args.catalog_dir / s/'phecode_category.csv' for s in base.SITES]]
    audit = dict(PrimaryModel=base.PRIMARY_MODEL, CatalogPhecodes=len(catalog), ObservedPhecodes=len(metadata), ParentCohortN=len(patients),
                 UnobservedPhecodes=overview.loc[overview.ObservedInCohort.eq('No'), 'Phecode'].tolist(),
                 Validation=validation, InputSHA256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    qa = output / 'QA'
    qa.mkdir(exist_ok=True)
    (qa / 'table_s1_validation.json').write_text(json.dumps(audit, indent=2))
    print(f'Completed S1: {len(catalog):,} catalog phecodes; {len(metadata):,} observed; {len(patients):,} participants.')
    print(f'Saved in {output}')


if __name__ == '__main__':
    main()
