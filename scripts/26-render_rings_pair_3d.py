#### Preamble ####
# Purpose: Rotating 3D models of two of the rings test's own molecules, side by side, for the website's Molecules
#          section (Molecules for Rings): calixasugar-ring and dodecahedrane-pyr-exp
# Author: Sean Murphy
# Date: 1 December 2026
# Pre-requisites: the calix[4]arene from PDB 6SUY (chain A, residue LVT 202) as
#                 data/01-raw_data/structures/website/6SUY-LVT-A.pdb; an internet connection to view the page (it
#                 loads 3Dmol.js from a CDN)
# - calixasugar-ring is built as calixapinene is (src/smiley_bench/calixarene3d.py): the calix[4]arene core keeps the
#   crystal structure's positions, the two bottom carbons and then the four sugar arms are added and minimised, and
#   the stereocentres are checked against the SMILES. Turned like a bowl (the acetals at the bottom), as calixapinene
#   is in scripts/17-render_calixapinene_3d.py, but with no mirror plane drawn.
# - dodecahedrane-pyr-exp is built from the benchmark's first SMILES form by model_3d() (force-field minimised; it is
#   written without stereo marks, so either enantiomer may come out).
# Drawn as in scripts/18-render_chirality_pair_3d.py: sticks, the page's background, slow spin; hydrogens left out.
# Each is fitted to its box, then zoomed (MOLECULES).
# Saves website/molecules/_rings-pair-3d.qmd.
#
#   uv run scripts/26-render_rings_pair_3d.py

import json

import polars as pl
from rdkit import Chem

from smiley_bench import paths
from smiley_bench.calixarene3d import calixarene_model, stand_as_bowl
from smiley_bench.stereo3d import model_3d
from smiley_bench.tables import read_with_canary

# Each molecule (left, right): the name under its model, and its zoom after fitting it to its box (the dodecahedrane
# derivative is zoomed out a little: it spins about the middle of its atoms, in the cage, so its pyridine swings wide)
MOLECULES = {
    "calixasugar-ring": ("Calixarene-like macrocycle", 1.0),
    "dodecahedrane-pyr-exp": ("Dodecahedrane derivative", 0.8),
}
PAGE = "#fbf6e6"  # the page's background (website/styles.css)
SPIN_SPEED = 0.3  # 3Dmol's units; slow, as in scripts/14-render_3d.py
JS = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js"

tests = read_with_canary(paths.RAW_DATA / "molecule_tests.csv").filter(pl.col("test") == "rings")
smiles = {name: tests.filter(pl.col("name") == name)["smiles_1"][0] for name in MOLECULES}

calixarene, _, bottom, _ = calixarene_model(Chem.MolFromSmiles(smiles["calixasugar-ring"]))
stand_as_bowl(calixarene, bottom)
models = {"calixasugar-ring": calixarene, "dodecahedrane-pyr-exp": model_3d(smiles["dodecahedrane-pyr-exp"])}
blocks = {name: Chem.MolToMolBlock(Chem.RemoveHs(model)) for name, model in models.items()}

figures = "\n".join(f'<figure><div id="{name}-3d" class="viewer-3d"></div><figcaption>{label}</figcaption></figure>'
                    for name, (label, _) in MOLECULES.items())
viewers = "\n".join(f"  show(\"{name}-3d\", {json.dumps(blocks[name])}, {zoom});"
                    for name, (_, zoom) in MOLECULES.items())
page = paths.ROOT / "website" / "molecules" / "_rings-pair-3d.qmd"
page.parent.mkdir(exist_ok=True)
page.write_text(f"""```{{=html}}
<div class="molecule-pair">
{figures}
</div>
<script src="{JS}"></script>
<script>
(function () {{
  function show(id, block, zoom) {{
    const viewer = $3Dmol.createViewer(document.getElementById(id), {{backgroundColor: "{PAGE}", nomouse: true}});
    viewer.addModel(block, "sdf");
    viewer.setStyle({{}}, {{stick: {{radius: 0.18}}}});
    viewer.zoomTo(); viewer.zoom(zoom); viewer.render(); viewer.spin("y", {SPIN_SPEED});
  }}
{viewers}
}})();
</script>
```
""")
print(f"Saved {page.relative_to(paths.ROOT)}")
