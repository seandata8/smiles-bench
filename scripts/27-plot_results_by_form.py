#### Preamble ####
# Purpose: For the website's Results by SMILES Form: % correct on each of the three SMILES forms, as a horizontal bar
#          chart with one bar for Groups 1 to 3 and one for Groups 4 to 6 (Group 7 is left out)
# Author: Sean Murphy
# Date: 1 December 2026
# Pre-requisites: scripts/07-plot_results.py has saved the groups (data/02-analysis_data/groups.csv)
#
# Drawn as scripts/25-plot_results_by_molecule.py draws its charts, from the same answers: the final molecules, the
# models in the groups, each with every trial it finished, up to TRIALS. A bar is the % of the answers on one SMILES
# form that are right, pooled over the models in its groups and over every molecule, question and trial; no intervals.
# The third form depends on the test, so the forms are in two blocks (FORMS): the mass, rings, atoms and bonds tests
# (the third form is Kekulé), then the chirality test (the third form has no stereo marks; calixapinene's keeps some).
# Saves other/figures/form_results.png, and the numbers as data/02-analysis_data/form_results.csv.
#
#   uv run scripts/27-plot_results_by_form.py

import polars as pl

from smiles_bench import paths
from smiles_bench.analysis import finished_results
from smiles_bench.figures import group_bands, plot_band_bars

PATH = paths.ROOT / "other" / "figures" / "form_results.png"
TRIALS = 3  # the trials planned for each model
BANDS = {"Groups 1 to 3": [1, 2, 3], "Groups 4 to 6": [4, 5, 6]}  # each bar's groups, top bar first
OTHER, CHIRALITY = "other", "chirality"  # the two blocks of tests
# Each row, top to bottom: (block, SMILES form): its name on the chart and, in grey under it, its block's tests
FORMS = {
    (OTHER, 1): ("1. Canonical", "mass, rings, atoms and bonds"),
    (OTHER, 2): ("2. Different start atom", "mass, rings, atoms and bonds"),
    (OTHER, 3): ("3. Kekulé", "mass, rings, atoms and bonds"),
    (CHIRALITY, 1): ("1. Canonical", "chirality"),
    (CHIRALITY, 2): ("2. Different start atom", "chirality"),
    (CHIRALITY, 3): ("3. No stereo marks", "chirality"),
}
GAP = 0.5  # the space between the two blocks, in rows

band_of, colors = group_bands(BANDS)
table = (
    finished_results(band_of, TRIALS)
    .with_columns(
        band=pl.col("model").replace_strict(band_of),
        block=pl.when(pl.col("test") == CHIRALITY).then(pl.lit(CHIRALITY)).otherwise(pl.lit(OTHER)),
    )
    .group_by("block", "smiles_form", "band")
    .agg(correct=100 * pl.col("correct").cast(pl.Float64).mean(), answers=pl.len())
    .sort("block", "smiles_form", "band", descending=[True, False, False])
)
with pl.Config(tbl_rows=-1, float_precision=1):
    print(table)
table.write_csv(paths.ANALYSIS_DATA / "form_results.csv")

values = {((block, form), band): correct for block, form, band, correct, _ in table.rows()}
positions = [row + (GAP if block == CHIRALITY else 0) for row, (block, _) in enumerate(FORMS)]
figure = plot_band_bars(FORMS, values, colors, legend={band: band for band in BANDS}, positions=positions)
figure.savefig(PATH, dpi=150, transparent=True)
print(f"Saved {PATH.relative_to(paths.ROOT)}")
