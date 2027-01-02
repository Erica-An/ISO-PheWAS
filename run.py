"""Run the ISO PheWAS."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from phewas.paths import INPUT, ISO_FILE, REPOSITORY, WORK

# Order analysis steps by dependency
STEPS = {
    "cohort": "build_cohort",
    "table1": "tables.make_table1",
    "linear": "linear_phewas",
    "nonlinear": "nonlinear_phewas",
    "s1": "tables.make_supplementary_s1",
    "prediction": "multivariate_prediction",
    "ahi": "sensitivity_ahi",
    "splines": "sensitivity_spline",
    "strata": "stratified_phewas",
    "m2": "linear_phewas_ahi_adjusted",
    "summary": "tables.summarize_results",
    "supplements": "tables.export_supplements",
    "fig2": "figures.figure2_linear_manhattan",
    "fig3": "figures.figure3_hr_comparison",
    "fig4": "figures.figure4_nonlinear_manhattan",
    "fig5": "figures.figure5_partial_dependence",
    "fig6": "figures.figure6_s2_prediction",
    "figS3": "figures.figure_s3_spline_sensitivity",
    "figS4": "figures.figure_s4_stratified_phewas",
}
# The manuscript comparisons require the original study results
STUDY_STEPS = {
    "antidepressants": "sensitivity_antidepressants",
    "s10": "tables.make_supplementary_s10",
    "figS5": "figures.figure_s5_antidepressant_forest",
    "figS6": "figures.figure_s6_antidepressant_partial_dependence",
}
MODELS = {"linear", "nonlinear", "prediction", "ahi", "splines", "strata", "m2"}


def main():
    steps = {**STEPS, **STUDY_STEPS}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT, help="Prepared input tables")
    parser.add_argument("--clinical-file", type=Path, help="Alternative to INPUT_DIR/clinical.parquet")
    parser.add_argument("--iso-file", type=Path, default=ISO_FILE,
                        help="Final cohort with ISO features (default: the file in data/)")
    parser.add_argument("--work-dir", type=Path, default=WORK, help="Analysis output directory")
    parser.add_argument("--jobs", type=int, default=4, help="Maximum workers per analysis (default 4)")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap replicates (study default: 1000)")
    parser.add_argument("--steps", nargs="+", choices=steps,
                        help="Run selected steps in order. Antidepressant analyses require explicit selection.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip figures and figure-specific fits")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting results for the default steps")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without running them")
    args = parser.parse_args()

    # Define input and output paths
    source = args.input_dir.expanduser().resolve()
    work = args.work_dir.expanduser().resolve()
    clinical = (args.clinical_file or source / "clinical.parquet").expanduser().resolve()
    iso = args.iso_file.expanduser().resolve()
    if args.jobs < 1 or args.bootstrap < 1:
        parser.error("Jobs and bootstrap counts must be positive")
    if work.is_relative_to(source) or source.is_relative_to(work) or clinical.is_relative_to(work) or iso.is_relative_to(work):
        parser.error("Choose separate, non-nested input and work directories")
    if REPOSITORY.is_relative_to(work) or work.is_relative_to(REPOSITORY / "phewas"):
        parser.error("Use a dedicated work directory separate from the code")

    # Preserve order for selected steps
    requested = args.steps or STEPS
    selected = [s for s in steps if s in requested and not (args.skip_figures and s.startswith("fig"))]
    if not selected:
        parser.error("No steps selected")
    if (not args.dry_run and "cohort" in selected and work.exists() and
            any(work.iterdir()) and not args.overwrite):
        parser.error("Choose an empty work directory or use --overwrite")

    env = dict(os.environ, ISO_PHEWAS_INPUT=str(source), ISO_PHEWAS_WORK=str(work),
               ISO_PHEWAS_CLINICAL=str(clinical),
               ISO_PHEWAS_ISO=str(iso), PYTHONDONTWRITEBYTECODE="1")
    if args.bootstrap != 1000:
        print("Test run. The study used 1,000 bootstrap replicates.", flush=True)

    for step in selected:
        cmd = [sys.executable, "-m", "phewas." + steps[step]]
        if step in MODELS or step in {"antidepressants", "fig5", "figS6"}:
            cmd += ["--n-jobs", str(args.jobs)]
        if step in {"prediction", "fig5", "figS6"}:
            cmd += ["--n-bootstrap", str(args.bootstrap)]
        if step in MODELS and args.overwrite:
            cmd.append("--overwrite")
        print(f"\n[{step}] python {' '.join(cmd[1:])}", flush=True)
        if not args.dry_run:
            result = subprocess.run(cmd, cwd=REPOSITORY, env=env)
            if result.returncode:
                sys.exit(f"Step {step} failed (exit {result.returncode}).")


if __name__ == "__main__":
    main()
