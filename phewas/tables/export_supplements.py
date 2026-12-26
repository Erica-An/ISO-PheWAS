"""Export supplementary tables S2–S9."""

from functools import lru_cache
import csv
import hashlib
import json
import re

from phewas.paths import WORK as PROJECT

OUTPUT = PROJECT / "Supplementary Materials"
HERE = OUTPUT / "QA"
SUPPORT = 'Supporting results'

# Map inputs to Tables S2–S8
FILES = [
    ('Linear/linear_all_results.csv', 'S2. Complete linear single-ISO association results.csv'),
    ('Nonlinear/nonlinear_all_results.csv', 'S3. Complete nonlinear association results.csv'),
    ('Multivariate_Six_Strata/Results/multivariate_summary.csv', 'S4. Complete multivariate prediction results.csv'),
    ('Sensitivity/M1_M2/m1_m2_comparison.csv', 'S5. Sensitivity to additional adjustment for AHI.csv'),
    ('Sensitivity/Nonlinear/spline_comparison.csv', 'S6. Sensitivity to spline specification.csv'),
    ('Subsets/Linear/subset_cohort_summary.csv', 'S7. Sex-age stratum sample sizes.csv'),
    ('Subsets/Linear/subset_linear_all_results.csv', 'S8. Complete sex-age-stratified linear association results.csv'),
    ('Linear/linear_replicated_summary.csv', f'{SUPPORT}/S2. Replicated linear associations.csv'),
    ('Nonlinear/nonlinear_replicated_summary.csv', f'{SUPPORT}/S3. Replicated nonlinear associations.csv'),
    ('Multivariate_Six_Strata/Results/multivariate_by_site.csv', f'{SUPPORT}/S4. Site-specific prediction results.csv'),
    ('Multivariate_Six_Strata/Results/multivariate_model_audit.csv', f'{SUPPORT}/S4. Model fitting status.csv'),
    ('Sensitivity/M1_M2/m1_m2_summary.csv', f'{SUPPORT}/S5. AHI adjustment summary.csv'),
    ('Sensitivity/M1_M2/m2_results.csv', f'{SUPPORT}/S5. M2 association estimates.csv'),
    ('Sensitivity/Nonlinear/spline_summary.csv', f'{SUPPORT}/S6. Spline sensitivity summary.csv'),
    ('Sensitivity/Nonlinear/spline_curves.csv', f'{SUPPORT}/S6. Spline sensitivity curves.csv'),
    ('Subsets/Linear/subset_linear_replicated_summary.csv', f'{SUPPORT}/S8. Replicated sex-age-stratified associations.csv'),
]

STATUS = {
    'ok': 'OK',
    'ok_after_retry': 'OK after retry',
    'fit_failed': 'Fit failed',
    'insufficient_events': 'Fewer than 30 events',
    'insufficient_train_events': 'Fewer than 50 training events',
    'insufficient_5y_cases_or_controls': 'Too few 5-year cases or controls',
    'insufficient_valid_sites': 'Fewer than 2 valid sites',
    'not_fitted': 'Not fitted',
    'not_tested_discovery_gate': 'Not selected in discovery',
    'not_tested_baseline_failed': 'Not fitted: baseline failed',
    'not_tested_linear_failed': 'Not fitted: linear model failed',
}
assert len(set(STATUS.values())) == len(STATUS)
LABEL = {'ISO_per_SD': 'ISO', 'Sex_M': 'sex'}


@lru_cache(None)
def short_error(value):
    if not value:
        return value
    lower = value.lower()
    notes = []
    variables = re.findall(r'Column\s+(.+?)\s+have very low variance', value)
    variables = list(dict.fromkeys('ISO spline terms' if v.startswith('bs(')
                                   else LABEL.get(v.strip('\'\"'), v.strip('\'\"'))
                                   for v in variables))
    if 'low variance' in lower:
        if not variables:
            return value
        notes.append('Low variation in ' + ', '.join(variables))
    if 'complete separation' in lower:
        notes.append('possible separation')
    if 'singular' in lower:
        notes.append('singular matrix')
    elif 'matrix inversion' in lower:
        notes.append('matrix inversion failed')
    if 'norm(delta)' in lower:
        notes.append('unstable convergence')
    if 'failed to converge sufficiently' in lower:
        notes.append('did not converge')
    if not notes:
        return value
    phase = 'Linear: ' if value.startswith('Linear: ') else 'Spline: ' if value.startswith('Spline: ') else ''
    result = phase + '; '.join(notes) + '.'
    assert not any(token in result for token in ['http', '\n', '>>>'])
    return result[0].upper() + result[1:]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(column, value):
    if column.endswith('Error'):
        return short_error(value)
    if column.endswith('Status') and value:
        return STATUS.get(value, value)
    return value


def export(source, target):
    source_hash = sha(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    changed = {}
    with source.open(encoding='utf-8-sig', newline='') as src, target.open('w', encoding='utf-8-sig', newline='') as dst:
        reader = csv.reader(src)
        header = next(reader)
        writer = csv.writer(dst, lineterminator='\n')
        writer.writerow(header)
        count = 0
        for row in reader:
            assert len(row) == len(header)
            cleaned = []
            for column, value in zip(header, row):
                replacement = transform(column, value)
                cleaned.append(replacement)
                if replacement != value:
                    changed[column] = changed.get(column, 0) + 1
            writer.writerow(cleaned)
            count += 1

    # Verify unchanged numeric fields
    with source.open(encoding='utf-8-sig', newline='') as src, target.open(encoding='utf-8-sig', newline='') as dst:
        a, b = csv.reader(src), csv.reader(dst)
        assert next(a) == next(b) == header
        checked = 0
        for old, new in zip(a, b, strict=True):
            assert len(old) == len(new)
            for column, before, after in zip(header, old, new):
                assert after == transform(column, before), (source.name, checked, column)
                if not column.endswith(('Error', 'Status')):
                    assert before == after
            checked += 1
        assert checked == count
    assert sha(source) == source_hash
    return {'source': str(source), 'output': str(target.relative_to(OUTPUT)),
            'rows': count, 'columns': len(header), 'changed_text_cells': changed,
            'source_sha256': source_hash, 'output_sha256': sha(target),
            'all_other_fields_identical': True}


# Define Table S9 column labels
SOURCE = PROJECT / 'Linear_M2'
FEATURES = {
    'ISO_BP_C_ALPHA': 'Central alpha power',
    'ISO_BP_C_FASTSIGMA': 'Central fast-sigma power',
    'ISO_BP_F_SLOWSIGMA': 'Frontal slow-sigma power',
    'ISO_BP_O_FASTSIGMA': 'Occipital fast-sigma power',
    'ISO_PK_FREQ_C_ALPHA': 'Central alpha peak frequency',
    'ISO_PK_FREQ_C_FASTSIGMA': 'Central fast-sigma peak frequency',
    'ISO_PK_FREQ_F_SLOWSIGMA': 'Frontal slow-sigma peak frequency',
    'ISO_PK_FREQ_O_FASTSIGMA': 'Occipital fast-sigma peak frequency',
}
FULL_NAME = 'S9. Complete M2 linear single-ISO association results.csv'
SUMMARY_NAME = 'Supporting results/S9. Replicated M2 linear associations.csv'


def column_mapping(summary=False):
    labels = {'Phecode': 'Phecode', 'Outcome': 'Outcome', 'Category': 'Category', 'ISOFeature': 'ISO feature'}
    if summary:
        return {**labels, 'ReplicatedFolds': 'Replicated folds', 'ReplicationSites': 'Replication sites',
                'ConcordantReplicatedFolds': 'Concordant replicated folds'}
    labels = {'Fold': 'Fold', 'DiscoverySites': 'Discovery sites', 'ReplicationSite': 'Replication site', **labels}
    fields = {'N': 'participants', 'Events': 'events', 'HR': 'HR (per SD)',
              'CILower': '95% CI lower', 'CIUpper': '95% CI upper', 'P': 'P value',
              'BHq': 'BH-adjusted P value', 'BHSignificant': 'BH significant', 'BHFamilyN': 'BH tests',
              'Status': 'fit status', 'LogHR': 'log HR', 'SE': 'SE (log HR)',
              'DroppedConstants': 'constant covariates omitted', 'Error': 'fit notes'}
    for phase in ['Discovery', 'Replication']:
        labels.update({phase + key: phase + ' '+value for key, value in fields.items()})
    return {**labels, 'Replicated': 'Replicated', 'DirectionConcordant': 'Concordant direction',
            'ISOScaleMean': 'Discovery ISO mean', 'ISOScaleSD': 'Discovery ISO SD'}


def transform_m2(column, value):
    if column == 'ISOFeature':
        return FEATURES[value]
    return transform(column, value)


def export_m2(filename, target_name, summary=False):
    source, target = SOURCE / filename, OUTPUT / target_name
    mapping = column_mapping(summary)
    digest = sha(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    changes, count = {}, 0
    with source.open(encoding='utf-8-sig', newline='') as src, target.open('w', encoding='utf-8-sig', newline='') as dst:
        reader = csv.DictReader(src)
        assert set(reader.fieldnames) == set(mapping)
        writer = csv.DictWriter(dst, fieldnames=list(mapping.values()), lineterminator='\n')
        writer.writeheader()
        for row in reader:
            cleaned = {}
            for field, label in mapping.items():
                cleaned[label] = transform_m2(field, row[field])
                if cleaned[label] != row[field]:
                    changes[field] = changes.get(field, 0) + 1
            writer.writerow(cleaned)
            count += 1

    # Verify exported M2 values
    with source.open(encoding='utf-8-sig', newline='') as src, target.open(encoding='utf-8-sig', newline='') as dst:
        original, exported = csv.DictReader(src), csv.DictReader(dst)
        assert exported.fieldnames == list(mapping.values())
        for before, after in zip(original, exported, strict=True):
            for field, label in mapping.items():
                assert after[label] == transform_m2(field, before[field])
                if field != 'ISOFeature' and not field.endswith(('Status', 'Error')):
                    assert after[label] == before[field], (field, before[field], after[label])
    assert sha(source) == digest
    return {'Source': str(source), 'Output': target_name, 'Rows': count, 'Columns': len(mapping),
            'SourceSHA256': digest, 'OutputSHA256': sha(target), 'ChangedTextCells': changes,
            'AllNumericStringsIdentifiersFlagsAndBlanksUnchanged': True, 'ColumnMapping': mapping}


def main():
    """Preserve numeric strings and blanks."""
    HERE.mkdir(parents=True, exist_ok=True)
    records = []
    for relative, name in FILES:
        record = export(PROJECT / relative, OUTPUT / name)
        records.append(record)
        print(f"Verified {record['rows']:,} rows in {name}", flush=True)
    m2 = [export_m2("linear_all_results.csv", FULL_NAME),
          export_m2("linear_replicated_summary.csv", SUMMARY_NAME, summary=True)]
    (HERE / "exports.json").write_text(json.dumps({"tables": records, "M2": m2}, indent=2))
    print(f"Verified {len(records) + len(m2)} CSV tables including supporting results.")


if __name__ == "__main__":
    main()
