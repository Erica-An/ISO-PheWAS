"""Simulate three-site PheWAS data."""

from pathlib import Path
import numpy as np
import pandas as pd

from phewas import build_cohort as schema


def generate(directory: Path):
    directory.mkdir(parents=True, exist_ok=False)

    # Simulate sessions within each stratum
    rng = np.random.default_rng(18374)
    size = 110
    n = 3 * 6 * size
    keys = pd.DataFrame({
        "SiteID": np.repeat(schema.SITES, 6 * size),
        "BDSPPatientID": np.arange(1, n + 1),
        "SessionID": np.arange(1, n + 1),
    })

    # Simulate covariates, follow-up and deaths
    baseline = pd.Timestamp("2001-01-01 21:00:00")
    clinical = keys.copy()
    clinical["sex"] = np.tile(np.repeat(["F", "M"], 3 * size), 3)
    clinical["AgeAtVisit"] = np.concatenate([rng.integers(a, b, size)
                                             for _ in range(6) for a, b in [(18, 50), (50, 71), (71, 95)]])
    clinical["bmi"] = rng.uniform(19, 36, n)
    clinical["StartDateTime"] = baseline
    clinical["last_note_date"] = baseline + pd.to_timedelta(rng.integers(2100, 3900, n), unit="D")
    clinical["date_of_death"] = pd.NaT
    clinical.loc[::41, "date_of_death"] = baseline + pd.Timedelta(days=1095)
    for name in schema.MEDS:
        clinical[name] = rng.integers(0, 2, n)
    clinical.to_parquet(directory / "clinical.parquet", index=False)
    keys.assign(Race="Synthetic").to_csv(directory / "race.csv", index=False)
    sleep = keys.copy()
    for name in schema.SLEEP:
        sleep[name] = rng.uniform(3, 12, n)
    sleep.to_csv(directory / "sleep_parameters_v2.csv", index=False)

    # Simulate a missing channel value
    iso = keys.copy()
    z = rng.normal(size=(8, n))
    for i, pair in enumerate(schema.ISO_PAIRS.values()):
        for channel in pair:
            iso[channel] = (3 + z[i] * 0.4 + rng.normal(0, 0.02, n)) * (0.008 if i >= 4 else 1)
    iso.loc[0, schema.ISO_PAIRS["ISO_BP_C_ALPHA"][0]] = np.nan
    iso.to_csv(directory / "dataset_ISO_luna_cross_sectional.csv", index=False)

    # Simulate a nonlinear association
    outcomes = [("296.22", "Artificial outcome", "mental disorders"),
                ("999.8", "Artificial control", "unassigned")]
    log_rate = 0.26 * z[0] - 0.30 * z[1] + 0.22 * z[2] + 0.42 * (np.clip(z[7], -3, 3)**2-1)
    days = np.ceil(rng.exponential(2600 * np.exp(-log_rate))).astype(int)
    days[::73] = -1

    # Write site-specific phecode files
    for site in schema.SITES:
        folder = directory / "HSP_phecode_v2" / site
        folder.mkdir(parents=True)
        columns = ["Phecode", "PhecodeString", "PhecodeCategory"]
        pd.DataFrame(outcomes, columns=columns).to_csv(folder / "phecode_category.csv", index=False)
        events = keys.loc[keys.SiteID.eq(site) & (days < 4000)].copy()
        events = events.rename(columns={"SessionID": "sessionID"})
        for name, value in zip(columns, outcomes[0]):
            events[name] = value
        events["TimeToEvent"] = days[events.index]
        events["first_phecode_time"] = baseline + pd.to_timedelta(events.TimeToEvent, unit="D")
        events["PhecodeCategoryGroupNum"] = 5
        events.to_csv(folder / "phecode_long.csv", index=False)
