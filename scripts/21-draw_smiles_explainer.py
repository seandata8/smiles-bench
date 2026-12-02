#### Preamble ####
# Purpose: A step-by-step explainer for the website of how a SMILES string encodes a structure, using penicillin G (the example at
#          the top of the page): each character in the SMILES is highlighted together with the atoms or bonds it stands
#          for in the 2D drawing, one rule at a time (atoms, branches, ring closures, double bonds, stereocentres,
#          aromatic atoms)
# Author: Sean Murphy
# Date: 30 November 2026
# Pre-requisites: none
# The SMILES is read character by character (tokens) and every atom token is given RDKit's atom number, which follows
# the order the atoms are written in. Each step of the animation (a "frame") lists the characters and the atoms and
# bonds to highlight; the page's script only shows the frame the reader steps to (Prev/Next or the arrow keys). The
# aromatic SMILES (lowercase c) and the Kekulé one (C and =) are shown side by side, each under its own drawing (the
# aromatic ring with a circle, the Kekulé ring with alternating double bonds). The drawings are RDKit's, as in
# scripts/draw_molecule.py, with a hidden highlight behind each atom and bond.
# Saves website/_smiles-explainer.qmd, included in website/index.qmd.
#
#   uv run scripts/21-draw_smiles_explainer.py

import html
import json
import re

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from smiles_bench import paths

AROMATIC = "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O"
KEKULE = "CC1(C)S[C@@H]2[C@H](NC(=O)CC3=CC=CC=C3)C(=O)N2[C@H]1C(=O)O"  # RDKit's Kekulé SMILES, same atom order
OUTPUT = paths.ROOT / "website" / "_smiles-explainer.qmd"
TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOPSFI]|[bcnops]|\d|[()=#/\\-]")
WIDTH, HEIGHT = 400, 300


def read_tokens(smiles, mol):
    """The SMILES split into tokens, each with the atom it writes (or None) and the bond a ring digit or = closes."""
    tokens, atom, previous, branch_from, ring_open, pending_bond = [], 0, None, [], {}, None
    for text in TOKEN.findall(smiles):
        token = {"text": text, "atom": None, "bond": None}
        if text[0] == "[" or text[0].isalpha():
            token["atom"] = atom
            if pending_bond is not None:  # a "=" written just before this atom
                tokens[pending_bond]["bond"] = mol.GetBondBetweenAtoms(previous, atom).GetIdx()
                pending_bond = None
            previous, atom = atom, atom + 1
        elif text.isdigit():
            if text in ring_open:  # the closing digit: both digits get the bond they make
                opener = ring_open.pop(text)
                token["bond"] = mol.GetBondBetweenAtoms(tokens[opener]["atom_before"], previous).GetIdx()
                tokens[opener]["bond"] = token["bond"]
            else:
                ring_open[text] = len(tokens)
                token["atom_before"] = previous
        elif text == "(":
            branch_from.append(previous)
        elif text == ")":
            previous = branch_from.pop()
        elif text == "=":
            pending_bond = len(tokens)
        tokens.append(token)
    assert "".join(t["text"] for t in tokens) == smiles
    return tokens


def branches(tokens, mol):
    """Each outermost (...) group: its tokens, its atoms and its bonds (including the one joining it to the chain)."""
    groups, depth, start = [], 0, None
    for i, token in enumerate(tokens):
        if token["text"] == "(":
            depth += 1
            if depth == 1:
                start = i
        elif token["text"] == ")":
            depth -= 1
            if depth == 0:
                inside = range(start, i + 1)
                atoms = [tokens[j]["atom"] for j in inside if tokens[j]["atom"] is not None]
                before = [t["atom"] for t in tokens[:start] if t["atom"] is not None][-1]
                groups.append((list(inside), [before, *atoms], bonds_among(mol, [before, *atoms])))
    return groups


def ring_tokens(tokens, atoms, bonds):
    """The tokens that write a ring: its atoms, its ring-closure digits and any = inside it."""
    return [i for i, t in enumerate(tokens) if t["atom"] in atoms or t["bond"] in bonds]


def bonds_among(mol, atoms):
    return [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]


def pale(color, strength=0.2, background="#fffdf6"):
    """A solid colour that looks like the given one, see-through at this strength, over the explainer's background
    (solid, so that boxes around neighbouring characters can overlap without darkening)."""
    mix = [
        round(strength * int(color[i : i + 2], 16) + (1 - strength) * int(background[i : i + 2], 16)) for i in (1, 3, 5)
    ]
    return "#" + "".join(f"{c:02x}" for c in mix)


def frame(
    caption,
    tokens=(),
    atoms=(),
    bonds=(),
    kekule_tokens=None,
    kekule_bonds=(),
    colors=None,
    bond_colors=None,
    wide=False,
):
    """One step: the caption, the characters to highlight in the aromatic SMILES (and their matches in the Kekulé one,
    unless given), the atoms and bonds to highlight in both drawings, any bonds in the Kekulé drawing only, and a colour
    for an atom or a bond (and its characters) that should not take the usual highlight colour; wide makes the bond
    highlights wider and lighter."""
    if kekule_tokens is None:
        kekule_tokens = [KEKULE_OF[i] for i in tokens]
    return {
        "caption": caption,
        "tokens": list(tokens),
        "ktokens": list(kekule_tokens),
        "atoms": list(atoms),
        "bonds": list(bonds),
        "kbonds": list(kekule_bonds),
        "colors": {atom: [color, pale(color)] for atom, color in (colors or {}).items()},
        "bondColors": {bond: [color, pale(color, 0.3)] for bond, color in (bond_colors or {}).items()},
        "wide": wide,
    }


def draw(mol, coords_from, aromatic):
    """An SVG drawing of the molecule (as in scripts/draw_molecule.py), on the same 2D coordinates as coords_from,
    with a hidden highlight behind each atom and bond for the animation to show."""
    mol = Chem.Mol(mol)
    mol.RemoveAllConformers()
    mol.AddConformer(Chem.Conformer(coords_from.GetConformer()), assignId=True)
    drawer = rdMolDraw2D.MolDraw2DSVG(WIDTH, HEIGHT)
    options = drawer.drawOptions()
    options.clearBackground = False
    options.bondLineWidth = 2
    if aromatic:  # the ring's bonds drawn as plain lines, with the circle added below
        mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=False)
        for bond in mol.GetBonds():
            if bond.GetIsAromatic():
                bond.SetBondType(Chem.BondType.SINGLE)
        options.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    xy = [drawer.GetDrawCoords(i) for i in range(mol.GetNumAtoms())]
    marks = [
        f'<line class="hl b{b.GetIdx()}" x1="{xy[b.GetBeginAtomIdx()].x:.1f}" y1="{xy[b.GetBeginAtomIdx()].y:.1f}" '
        f'x2="{xy[b.GetEndAtomIdx()].x:.1f}" y2="{xy[b.GetEndAtomIdx()].y:.1f}"/>'
        for b in mol.GetBonds()
    ]
    marks += [f'<circle class="hl a{i}" cx="{p.x:.1f}" cy="{p.y:.1f}" r="16"/>' for i, p in enumerate(xy)]
    svg = drawer.GetDrawingText()
    svg = svg[svg.index("<svg") :]  # without the XML declaration
    svg = re.sub(r"width='\d+px' height='\d+px'", "", svg, count=1)
    opening = svg.index(">") + 1
    svg = svg[:opening] + '<g class="highlights">' + "".join(marks) + "</g>" + svg[opening:]
    if aromatic:  # the aromatic ring drawn with a circle inside, as chemists draw it
        ring = next(r for r in mol.GetRingInfo().AtomRings() if mol.GetAtomWithIdx(r[0]).GetIsAromatic())
        cx, cy = sum(xy[i].x for i in ring) / 6, sum(xy[i].y for i in ring) / 6
        radius = 0.6 * sum(((xy[i].x - cx) ** 2 + (xy[i].y - cy) ** 2) ** 0.5 for i in ring) / 6
        svg = svg.replace(
            "</svg>",
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="none" stroke="#000" stroke-width="2"/></svg>',
        )
    return svg


def smiles_html(tokens, prefix):
    return "".join(
        f'<span id="{prefix}{i}"'
        + ("" if t["atom"] is None else f' data-atom="{t["atom"]}"')
        + (f' data-bond="{t["bond"]}"' if t["text"] == "=" else "")
        + f">{html.escape(t['text'])}</span>"
        for i, t in enumerate(tokens)
    )


mol = Chem.MolFromSmiles(AROMATIC)
rdDepictor.SetPreferCoordGen(True)
rdDepictor.Compute2DCoords(mol)
kekule_mol = Chem.MolFromSmiles(KEKULE)
tokens = read_tokens(AROMATIC, mol)
kekule_tokens = read_tokens(KEKULE, kekule_mol)
assert [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()] == [
    (b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in kekule_mol.GetBonds()
]  # so a bond number means the same bond
ring_atoms = next(list(r) for r in mol.GetRingInfo().AtomRings() if mol.GetAtomWithIdx(r[0]).GetIsAromatic())
ring_bonds = bonds_among(mol, ring_atoms)
# The two SMILES differ only in the ring's alternating "=", so without those their characters match one to one
kekule_matches = [i for i, t in enumerate(kekule_tokens) if not (t["text"] == "=" and t["bond"] in ring_bonds)]
assert len(kekule_matches) == len(tokens)
KEKULE_OF = dict(enumerate(kekule_matches))

# The frames, one rule at a time
frames = []
# The first carbon (a methyl) in the usual yellow highlight, and the ring N and the beta-lactam's O in their colours
# in RDKit's drawing (blue, red)
examples = {0: None, 18: "#0000ff", 17: "#ff0000"}
assert [mol.GetAtomWithIdx(a).GetSymbol() for a in examples] == ["C", "N", "O"]
frames.append(
    frame(
        "<b>Atoms are written as their element symbols</b>: C is carbon (each corner or end of a line in "
        "the drawing), N is nitrogen and O is oxygen",
        [i for i, t in enumerate(tokens) if t["atom"] in examples],
        examples,
        colors={atom: color for atom, color in examples.items() if color},
    )
)
# One carbonyl (the amide's C=O, in red, as in both SMILES) and, in the Kekulé SMILES only, one of the ring's =
carbonyl = next(i for i, t in enumerate(tokens) if t["text"] == "=")
ring_double = next(i for i, t in enumerate(kekule_tokens) if t["text"] == "=" and t["bond"] in ring_bonds)
frames.append(
    frame(
        "<b>An equals sign (=) is a double bond</b> (a single bond is not written)",
        [carbonyl],
        (),
        [tokens[carbonyl]["bond"]],
        [KEKULE_OF[carbonyl], ring_double],
        [kekule_tokens[ring_double]["bond"]],
        bond_colors={tokens[carbonyl]["bond"]: "#ff0000"},
        wide=True,
    )
)  # the ring's = in the usual yellow
frames += [
    frame(
        "<b>Branches go in parentheses</b>: a side chain, written before the main chain carries on",
        inside,
        atoms,
        bonds,
    )
    for inside, atoms, bonds in branches(tokens, mol)[:1]
]  # one example is enough: the first, (C)
frames.append(
    frame(
        "<b>Lowercase element symbols are aromatic atoms</b>: the same benzene ring written with c (left) or with "
        "C and alternating = (right)",
        ring_tokens(tokens, ring_atoms, ring_bonds),
        ring_atoms,
        ring_bonds,
        ring_tokens(kekule_tokens, ring_atoms, ring_bonds),
    )
)
# Last, one example of a ring closure: the benzene ring's two 3s
pair = [i for i, t in enumerate(tokens) if t["text"] == "3"]
bond = mol.GetBondWithIdx(tokens[pair[1]]["bond"])
frames.append(
    frame(
        "<b>Matching digits close a ring</b>: the atoms written just before the two 3s are bonded",
        [j for i in pair for j in (i - 1, i)],  # each 3 and the atom before it
        [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()],
        [bond.GetIdx()],
    )
)
# Last, one example of a stereocentre: the first [C@@H]
for i in [next(i for i, t in enumerate(tokens) if "@@" in t["text"])]:  # one example: the first [C@@H]
    frames.append(
        frame("<b>@ and @@ mark the two mirror-image arrangements at a stereocentre</b>", [i], [tokens[i]["atom"]])
    )

page = f"""```{{=html}}
<div class="smiles-explainer" id="smiles-explainer">
  <div class="explainer-caption"></div>
  <div class="explainer-drawings">
    <figure class="explainer-aromatic">{draw(mol, mol, aromatic=True)}</figure>
    <figure class="explainer-kekule">{draw(kekule_mol, mol, aromatic=False)}</figure>
  </div>
  <div class="explainer-smiles">
    <code>{smiles_html(tokens, "sa")}</code>
    <code>{smiles_html(kekule_tokens, "sk")}</code>
  </div>
  <div class="explainer-labels"><span>aromatic SMILES</span><span>Kekulé SMILES</span></div>
  <div class="explainer-nav">
    <button type="button" class="prev">&#8592; Prev</button>
    <span class="count"></span>
    <button type="button" class="next">Next &#8594;</button>
  </div>
</div>
<script>
(function () {{
  const frames = {json.dumps(frames)};
  const box = document.getElementById("smiles-explainer");
  let step = 0;
  function show() {{
    const f = frames[step];
    box.querySelector(".explainer-caption").innerHTML = f.caption;
    box.classList.toggle("wide", f.wide);
    box.querySelector(".count").textContent = (step + 1) + " / " + frames.length;
    box.querySelectorAll(".on").forEach(el => {{ el.classList.remove("on"); el.style.fill = el.style.fillOpacity = el.style.stroke = el.style.strokeOpacity = ""; el.style.removeProperty("--box"); }});
    f.tokens.forEach(i => box.querySelector("#sa" + i).classList.add("on"));
    f.ktokens.forEach(i => box.querySelector("#sk" + i).classList.add("on"));
    f.atoms.forEach(i => box.querySelectorAll(".hl.a" + i).forEach(el => el.classList.add("on")));
    f.bonds.forEach(i => box.querySelectorAll(".hl.b" + i).forEach(el => el.classList.add("on")));
    Object.entries(f.colors).forEach(([atom, [color, paleColor]]) => {{
      box.querySelectorAll(".hl.a" + atom).forEach(el => {{ el.style.fill = color; el.style.fillOpacity = 0.35; }});
      box.querySelectorAll('span[data-atom="' + atom + '"]').forEach(el => el.style.setProperty("--box", paleColor));
    }});
    f.kbonds.forEach(i => box.querySelector(".explainer-kekule .hl.b" + i).classList.add("on"));
    Object.entries(f.bondColors).forEach(([bond, [color, paleColor]]) => {{
      box.querySelectorAll(".hl.on.b" + bond).forEach(el => {{ el.style.stroke = color; el.style.strokeOpacity = 0.63; }});
      box.querySelectorAll('span.on[data-bond="' + bond + '"]').forEach(el => el.style.setProperty("--box", paleColor));
    }});
  }}
  function move(by) {{
    step = (step + by + frames.length) % frames.length;
    show();
  }}
  box.querySelector(".prev").addEventListener("click", () => move(-1));
  box.querySelector(".next").addEventListener("click", () => move(1));
  document.addEventListener("keydown", event => {{  // the arrow keys, while the explainer is on screen
    const r = box.getBoundingClientRect();
    if (r.bottom < 0 || r.top > window.innerHeight || /INPUT|TEXTAREA/.test(event.target.tagName)) return;
    if (event.key === "ArrowLeft") {{ move(-1); event.preventDefault(); }}
    if (event.key === "ArrowRight") {{ move(1); event.preventDefault(); }}
  }});
  show();
}})();
</script>
```
"""
OUTPUT.write_text(page)
print(f"{len(frames)} frames; saved {OUTPUT.relative_to(paths.ROOT)}")
