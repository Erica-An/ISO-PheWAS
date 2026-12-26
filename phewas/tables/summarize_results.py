"""Generate Table 2 and summaries."""

import json

import numpy as np
import pandas as pd

from phewas.paths import PREDICTION, WORK

PAIR = ["Phecode", "ISOFeature"]
FOLD = PAIR + ["Fold"]
REGIONS = {"C_ALPHA": "central alpha", "C_FASTSIGMA": "central fast-sigma",
           "F_SLOWSIGMA": "frontal slow-sigma", "O_FASTSIGMA": "occipital fast-sigma"}
FEATURES = {f"ISO_{kind}_{code}": f"{area} ISO {measure}"
            for code, area in REGIONS.items()
            for kind, measure in [("BP", "band power"), ("PK_FREQ", "peak frequency")]}


def read(path):
    return pd.read_csv(path, dtype={"Phecode": str}, low_memory=False, float_precision="round_trip")


def table_two(linear, summary):
    """Summarize HRs across replicating sites."""
    if linear.duplicated(FOLD).any() or summary.duplicated(PAIR).any():
        raise ValueError("Non-unique association keys")

    selected = linear.loc[linear.Replicated]
    counts = selected.groupby(PAIR).size()
    pd.testing.assert_series_equal(
        counts.sort_index(), summary.set_index(PAIR).ReplicatedFolds.sort_index(), check_names=False
    )

    # Require two or more replications
    rows = []
    for s in summary.loc[summary.ReplicatedFolds.ge(2)].itertuples():
        mask = selected.Phecode.eq(s.Phecode) & selected.ISOFeature.eq(s.ISOFeature)
        hr = selected.loc[mask, "ReplicationHR"]
        rows.append([f"{len(hr)}/3", FEATURES[s.ISOFeature], f"{s.Outcome} ({s.Phecode})",
                     f"{hr.mean():.2f} [{hr.min():.2f}–{hr.max():.2f}]"])
    return pd.DataFrame(rows, columns=["Replicated folds", "ISO feature", "Outcome (phecode)",
                                       "Replication HR, mean [range]"])


def compare_m2(linear, m2):
    """Leave untested M2 q-values missing."""
    fields = ["ReplicationSite", "DiscoveryBHq", "ReplicationBHq", "ReplicationHR",
              "ReplicationStatus", "Replicated", "DirectionConcordant"]

    # Match M1 hits by fold
    aligned = linear.loc[linear.Replicated, FOLD + fields].merge(
        m2[FOLD + fields], on=FOLD, how="left", validate="one_to_one",
        suffixes=("_M1", "_M2"), indicator=True
    )
    if not aligned._merge.eq("both").all() or not aligned.ReplicationSite_M1.eq(aligned.ReplicationSite_M2).all():
        raise ValueError("Full M2 results do not match M1 associations and site assignments")

    # Check same-direction replication under M2
    aligned["M1ReplicatedFolds"] = aligned.groupby(PAIR).Fold.transform("size")
    same_sign = np.sign(np.log(aligned.ReplicationHR_M1)).eq(np.sign(np.log(aligned.ReplicationHR_M2)))
    aligned["M2ReplicatedSameDirection"] = (
        aligned.Replicated_M2 & aligned.DirectionConcordant_M2.eq(True) & same_sign
    )
    return aligned.drop(columns="_merge")


def prediction_summary(data):
    """Summarize valid five-year AUROC comparisons."""
    valid = data.loc[data.Status.eq("ok")].copy()
    if valid.empty:
        return {"NComparisons": 0}

    delta = valid.DeltaTdAUC5y
    raw = valid.DeltaTdAUC5yP.lt(.05)
    bh = valid.DeltaTdAUC5yBHq.lt(.05)
    return {
        "NComparisons": len(valid), "Outcomes": int(valid.Phecode.nunique()),
        "Categories": int(valid.Category.nunique()),
        "SiteCounts": {str(k): int(v) for k, v in valid.NValidSites.value_counts().items()},
        "DeltaQuantiles": {str(k): float(v) for k, v in delta.quantile([.25, .5, .75]).items()},
        "DeltaRange": [float(delta.min()), float(delta.max())],
        "PositiveDelta": int(delta.gt(0).sum()), "RawSignificant": int(raw.sum()),
        "RawImprovement": int((raw & delta.gt(0)).sum()), "BHSignificant": int(bh.sum()),
        "BHImprovement": int((bh & delta.gt(0)).sum()),
        "MinimumQ": float(valid.DeltaTdAUC5yBHq.min()), "MinimumP": float(valid.DeltaTdAUC5yP.min())
    }


def main():
    output = WORK / "Summary"
    output.mkdir(parents=True, exist_ok=True)
    linear = read(WORK / "Linear/linear_all_results.csv")
    summary = read(WORK / "Linear/linear_replicated_summary.csv")
    m2 = read(WORK / "Linear_M2/linear_all_results.csv")
    prediction = read(PREDICTION / "Results/multivariate_summary.csv")
    table_two(linear, summary).to_csv(output / "Table2.csv", index=False)
    compare_m2(linear, m2).to_csv(output / "M1_vs_full_M2.csv", index=False)
    facts = prediction_summary(prediction)
    (output / "prediction.json").write_text(json.dumps(facts, indent=2, allow_nan=False))
    print(f"Saved Table 2, the full M2 comparison and prediction statistics in {output}")


if __name__ == "__main__":
    main()
