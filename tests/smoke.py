"""Test with simulated data."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from openpyxl import load_workbook
import pandas as pd

from tests.synthetic import generate


def verify(work):
    # Verify cohort and model counts
    assert len(pd.read_csv(work / "datasets/cohort_complete.csv")) == 1980
    assert json.loads((work / "Flow/counts.json").read_text())["saved_cohort_identical_keys"]
    for name in ["Linear", "Linear_M2", "Nonlinear"]:
        kind = "nonlinear" if name == "Nonlinear" else "linear"
        result = pd.read_csv(work / name / f"{kind}_all_results.csv")
        assert len(result) == 24
        assert set(result.Fold) == {1, 2, 3}
        assert result.ISOFeature.nunique() == 8
    assert len(pd.read_csv(work / "Subsets/Linear/subset_linear_all_results.csv")) == 144
    assert len(pd.read_csv(work / "Summary/Table2.csv")) >= 1
    assert json.loads((work / "Summary/prediction.json").read_text())["NComparisons"] == 6

    # Check supplementary workbook and CSVs
    supplements = work / "Supplementary Materials"
    assert (supplements / "Supplementary_Table_S1.csv").is_file()
    assert len(list(supplements.glob("S[2-9]. *.csv"))) == 8
    assert len(list((supplements / "Supporting results").glob("*.csv"))) == 10
    book = load_workbook(supplements / "S1. Phecode catalogue.xlsx", read_only=True)
    try:
        assert set(book.sheetnames) == {"S1", "Risk set detail", "LOSO eligibility", "Notes", "Sources"}
        assert book["S1"]["A2"].value == "296.22"
        assert book["S1"].max_row == 3
    finally:
        book.close()

    # Verify curves and bootstrap refits
    source = work / "Figures/PDP/source_data"
    assert len(pd.read_csv(source / "pdp_curves.csv")) == 6 * 60
    arms = json.loads((source / "bootstrap_audit.json").read_text())
    assert len(arms) == 6 and all(a["Successful"] == 6 for a in arms)
    for folder in ["Single_ISO", "HR_Comparison", "Nonlinear_Figure", "PDP",
                   "Nonlinear_Sensitivity", "Subset_Single_ISO"]:
        assert any((work / "Figures" / folder).glob("*.pdf")), folder
    assert len(list((work / "Multivariate_Six_Strata/Figures").glob("*.pdf"))) == 2


def main():
    with TemporaryDirectory(prefix="synthetic-phewas-") as tmp:
        root = Path(tmp)
        source, work = root / "input", root / "work"
        generate(source)
        cmd = [sys.executable, "run.py", "--input-dir", str(source), "--work-dir", str(work),
               "--bootstrap", "6", "--jobs", "2"]
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)
        verify(work)
    print("Synthetic tests passed.")


if __name__ == "__main__":
    main()
