# Input files

The input directory (`--input-dir`) contains ten files. Four describe the sleep studies. Each of the three sites provides a phecode catalog and a list of first diagnoses. The example in `README.md` generates all ten files with simulated data.

## Sleep study files

Each row represents one sleep study. The four tables use the same three identifiers, `SiteID`, `BDSPPatientID` and `SessionID`. Together they identify a unique row in each table. The patient and session IDs are integers.

| File | Columns in addition to the three IDs |
| --- | --- |
| `dataset_ISO_luna_cross_sectional.csv` | The 16 ISO measurements listed below |
| `clinical.parquet` | `AgeAtVisit`, `sex`, `bmi`, `StartDateTime`, `last_note_date`, `date_of_death`, `benzodiazepines`, `antidepressants`, `sedatives`, `antiepileptics`, `stimulants` |
| `sleep_parameters_v2.csv` | `TST_h`, `WASO_min`, `N1%`, `N2%`, `N3%`, `REM%`, `AHI`, `ArI`, `PLMI` |
| `race.csv` | `Race` |

`AgeAtVisit` is in years. The clinical table uses `F` and `M` for sex and `0` and `1` for each medication indicator. The cohort analysis uses the corrected apnea–hypopnea index (`AHI`) from `sleep_parameters_v2.csv`. Race and the other sleep measures can be missing.

## ISO measurements

The ISO file contains one selected recording per participant at each site. Each channel has two precomputed values, ISO band power (0.005–0.05 Hz) and peak frequency (Hz).

| Region and band | Band power | Peak frequency |
| --- | --- | --- |
| Central alpha | `ISO_BP_C3M2_ALPHA` | `ISO_PK_FREQ_C3M2_ALPHA` |
| Central alpha | `ISO_BP_C4M1_ALPHA` | `ISO_PK_FREQ_C4M1_ALPHA` |
| Central fast sigma | `ISO_BP_C3M2_FASTSIGMA` | `ISO_PK_FREQ_C3M2_FASTSIGMA` |
| Central fast sigma | `ISO_BP_C4M1_FASTSIGMA` | `ISO_PK_FREQ_C4M1_FASTSIGMA` |
| Frontal slow sigma | `ISO_BP_F3M2_SLOWSIGMA` | `ISO_PK_FREQ_F3M2_SLOWSIGMA` |
| Frontal slow sigma | `ISO_BP_F4M1_SLOWSIGMA` | `ISO_PK_FREQ_F4M1_SLOWSIGMA` |
| Occipital fast sigma | `ISO_BP_O1M2_FASTSIGMA` | `ISO_PK_FREQ_O1M2_FASTSIGMA` |
| Occipital fast sigma | `ISO_BP_O2M1_FASTSIGMA` | `ISO_PK_FREQ_O2M1_FASTSIGMA` |

`build_cohort.py` averages the left and right channels for each measure, yielding eight features per participant. If only one channel has a finite value, the script uses that value. All eight features must have at least one valid channel.

## Phecode files

Each site has a folder under `HSP_phecode_v2/` named `S0001`, `I0004` or `I0006`. Each folder contains the following two files.

| File | Required columns |
| --- | --- |
| `phecode_category.csv` | `Phecode`, `PhecodeString`, `PhecodeCategory` |
| `phecode_long.csv` | `SiteID`, `BDSPPatientID`, `sessionID`, `Phecode`, `PhecodeString`, `PhecodeCategory`, `PhecodeCategoryGroupNum`, `first_phecode_time`, `TimeToEvent` |

All three sites use the same catalog, including phecodes with no recorded diagnoses at a given site. Phecodes are strings. The diagnosis file contains one row per sleep study and recorded phecode, with the date of the first diagnosis.

**Column names are case-sensitive.** The diagnosis file uses `sessionID` with a lowercase `s`. The four sleep study files use `SessionID`.

## Diagnosis timing

`TimeToEvent` is the number of days from the sleep study to the first diagnosis. The analysis reads this value directly from `phecode_long.csv`. The examples below apply to a single phecode.

| Record | How the analysis treats it |
| --- | --- |
| `TimeToEvent = -1` or `0` | The diagnosis preceded the sleep study or occurred on the same day. The participant is excluded for this phecode. |
| `TimeToEvent = 90` | The diagnosis counts as an event if follow-up extends through day 90. |
| Diagnosis recorded, timing unknown | The participant is excluded for this phecode because the order of events is unknown. |
| No row for this phecode | The participant contributes follow-up until death or last contact, whichever comes first. |
