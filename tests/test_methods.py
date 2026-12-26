"""Test PheWAS methods."""

import unittest

import numpy as np
import pandas as pd

from phewas.linear_phewas import apply_bh, risk_set
from phewas.stratified_phewas import partition
from phewas.prediction_utils import add_bh, bootstrap_auc, paired_bootstrap
from phewas.multivariate_prediction import subgroup_mask


class Methods(unittest.TestCase):
    def test_risk_set(self):
        # Test exclusions and tied dates
        nan = np.nan
        patients = pd.DataFrame({
            "SiteID": "S0001", "BDSPPatientID": range(8), "SessionID": 1,
            "TimeToDeath": [nan, nan, 0, nan, 10, 8, nan, nan],
            "TimeToCensoring": [10, 10, 10, nan, 10, 12, 15, nan]
        })
        target = patients.loc[[0, 1, 2, 4, 5, 7], ["SiteID", "BDSPPatientID", "SessionID"]].copy()
        target["TimeToEvent"] = [0, nan, 5, 10, 9, 7]
        rows, counts = risk_set(patients, target)
        self.assertEqual(rows.BDSPPatientID.tolist(), [4, 5, 6, 7])
        self.assertEqual(rows.time.tolist(), [10, 8, 15, 7])
        self.assertEqual(rows.event.tolist(), [1, 0, 0, 1])
        self.assertEqual(counts, {"N": 4, "Events": 2, "NonpositiveDeathExcluded": 1,
                                  "PrevalentExcluded": 1, "UnknownDiagnosisTimeExcluded": 1,
                                  "NoFollowupExcluded": 1})

    def test_age_boundaries_match_across_analyses(self):
        data = pd.DataFrame({"Age": [18, 49, 50, 70, 71, 95] * 2, "Sex": ["F"] * 6 + ["M"] * 6})
        for (sex, age), rows in partition(data).items():
            self.assertEqual(rows.Age.tolist(), {"18-<50": [18, 49], "50-70": [50, 70], ">70": [71, 95]}[age])
            self.assertEqual(rows.index.tolist(), data.index[subgroup_mask(data, sex, age)].tolist())

    def test_bh_eligibility(self):
        data = pd.DataFrame({"Fold": [1, 1, 1, 1, 1, 2], "ISOFeature": list("AAAABA"),
                             "Status": ["ok", "ok_after_retry", "ok", "fit_failed", "ok", "ok"],
                             "Events": [30, 40, 29, 50, 50, 51], "P": [.02, .3, .001, .01, .02, .03]})
        result = apply_bh(data)
        self.assertEqual(result.BHFamilyN.tolist(), [2, 2, 2, 2, 1, 1])
        np.testing.assert_allclose(result.BHq, [.04, .3, np.nan, np.nan, .02, .03], equal_nan=True)

    def test_prediction_bh_is_within_strata(self):
        df = pd.DataFrame({"Sex": list("FFFM"), "AgeBin": ["50-70", "50-70", ">70", "50-70"],
                           "Status": "ok", "DeltaTdAUC5yP": [.04, .5, .04, .03]})
        np.testing.assert_allclose(add_bh(df).DeltaTdAUC5yBHq, [.08, .5, .04, .03])

    def test_ties_and_paired_draws(self):
        scores = np.ones(80)
        cases = np.repeat([1., 0.], 40)
        control = 1 - cases
        self.assertEqual(bootstrap_auc(scores, cases, control, np.ones((1, 80)))[0], .5)
        scores = np.arange(80, dtype=float)
        fold = {"bootstrap": (scores, scores, cases, control)}
        result = paired_bootstrap([fold, fold], 100, 42)
        self.assertEqual(result["DeltaTdAUC5yP"], 1.)
        self.assertEqual(result["DeltaTdAUC5yCILower"], 0.)
        self.assertEqual(result["DeltaTdAUC5yCIUpper"], 0.)


if __name__ == "__main__":
    unittest.main()
