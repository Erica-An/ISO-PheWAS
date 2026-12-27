# Input files

The analysis uses ten files. The ISO file, `data/dataset_ISO_luna_cross_sectional_for_github.csv`, is included in this repository. Use `--iso-file` to read a different one. The other nine belong in the input directory (`--input-dir`). Four of the ten files describe the sleep studies. Each of the three sites provides a phecode catalog and a list of first diagnoses. The example in `README.md` generates all ten files with simulated data.

## Sleep study files

Each row represents one sleep study. The four tables use the same three identifiers, `SiteID`, `BDSPPatientID` and `SessionID`. Together they identify a unique row in each table. The patient and session IDs are integers.

| File | Columns in addition to the three IDs |
| --- | --- |
| `dataset_ISO_luna_cross_sectional_for_github.csv` | The eight ISO features listed below |
| `clinical.parquet` | `AgeAtVisit`, `sex`, `bmi`, `StartDateTime`, `last_note_date`, `date_of_death`, `benzodiazepines`, `antidepressants`, `sedatives`, `antiepileptics`, `stimulants` |
| `sleep_parameters_v2.csv` | `TST_h`, `WASO_min`, `N1%`, `N2%`, `N3%`, `REM%`, `AHI`, `ArI`, `PLMI` |
| `race.csv` | `Race` |

`AgeAtVisit` is in years. The clinical table uses `F` and `M` for sex and `0` and `1` for each medication indicator. The cohort analysis uses the corrected apnea–hypopnea index (`AHI`) from `sleep_parameters_v2.csv`. Race and the other sleep measures can be missing.

## ISO measurements

The ISO file defines the final cohort of 9,301 participants, with one sleep study each. `BP` columns are ISO band power, the relative spectral power summed over 0.005–0.05 Hz. `PK_FREQ` columns are the peak frequency in Hz. Each value is the average of the left and right channels.

| Region and band | Channels averaged | Band power | Peak frequency |
| --- | --- | --- | --- |
| Central alpha | C3-M2, C4-M1 | `ISO_BP_C_ALPHA` | `ISO_PK_FREQ_C_ALPHA` |
| Central fast sigma | C3-M2, C4-M1 | `ISO_BP_C_FASTSIGMA` | `ISO_PK_FREQ_C_FASTSIGMA` |
| Frontal slow sigma | F3-M2, F4-M1 | `ISO_BP_F_SLOWSIGMA` | `ISO_PK_FREQ_F_SLOWSIGMA` |
| Occipital fast sigma | O1-M2, O2-M1 | `ISO_BP_O_FASTSIGMA` | `ISO_PK_FREQ_O_FASTSIGMA` |

`build_cohort.py` joins the other tables to this file and excludes no one. It stops with an error if any participant has a missing or invalid required value, is under 18, or has a censoring time of zero or less. Missing censoring times are allowed.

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
