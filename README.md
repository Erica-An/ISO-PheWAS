# ISO-PheWAS

We studied whether eight features of infraslow oscillations (ISOs) in sleep EEG were associated with subsequent diagnoses across three sites. This repository contains the code for the phenome-wide association study (PheWAS) and the models we used to predict five-year risk.

## Run an example

You can generate a sample dataset and reproduce the format of Table 1 without access to participant data. From the repository root, set up a Python environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\Activate.ps1` in PowerShell to activate the environment.

Choose a new directory for the example inputs. The first command creates `example-inputs/` and writes ten simulated files. The second builds the cohort and summarizes its characteristics.

```bash
python -c "from pathlib import Path; from tests.synthetic import generate; generate(Path('example-inputs'))"
python run.py --input-dir example-inputs --iso-file example-inputs/dataset_ISO_luna_cross_sectional_for_github.csv --work-dir example-results --steps cohort table1
```

Open `example-results/Table1/Table1.csv` for the participant characteristics. The values come from simulated data.

## Study data

The study used [Human Sleep Project v3.0](https://bdsp.io/content/hsp/3.0/). Access is restricted.

`data/dataset_ISO_luna_cross_sectional_for_github.csv` contains the final cohort of 9,301 participants, with their Human Sleep Project identifiers and the eight ISO features. The features are already averaged across left and right channels. The cohort is final, so the code checks it but excludes no one. The clinical, sleep, race and diagnosis tables are not included.

We selected sleep studies, extracted EEG measures with Luna and mapped ICD codes to phecodes before running this code. We also applied the study exclusions beforehand. The scripts start from the resulting tables. See `docs/inputs.md` for file names, columns and units.

## Run the full analysis

The ISO file is read from `data/` by default. With the other nine study files in `inputs/`, run the following command from the repository root. Keep the input and output directories in a secure location because some outputs contain participant-level records.

```bash
python run.py --input-dir inputs --work-dir work
```

To see the steps in order without running them, use `python run.py --dry-run`.

## Tests

```bash
python -m unittest discover -v
python -m tests.smoke
```

The first command runs the unit tests. The second runs all 19 steps on simulated data with six bootstrap replicates. The full analysis uses 1,000 replicates by default.
