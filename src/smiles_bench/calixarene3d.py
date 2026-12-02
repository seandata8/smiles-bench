#### Preamble ####
# Purpose: A 3D model of a benchmark molecule built on a calix[4]arene (calixapinene, calixasugar-ring): the cone from
#          a crystal structure, a two-carbon bridge across the bottom and four arms on the rim
# Author: Sean Murphy
# Date: 1 December 2026
# Pre-requisites: the calix[4]arene from PDB 6SUY (chain A, residue LVT 202) as
#                 data/01-raw_data/structures/website/6SUY-LVT-A.pdb
# Used by scripts/17-render_calixapinene_3d.py and scripts/26-render_rings_pair_3d.py (moved here from the first).
#
# The core (four aryl rings, four CH2 bridges, four phenolic O's) keeps the crystal structure's positions, so it is
# a real cone. It is matched to the molecule by its elements and bonds (the PDB has no bond orders). The molecule's
# upper-rim arms are cut off (each ring keeps an H there); the two bottom carbons, which join the four O's in pairs,
# start just below their O's, and only they, the O's and their hydrogens are minimised (MMFF). Then each arm is built
# on its own, put where its rim carbon's H is, turned about the new bond to keep clear of the rest, and only the arms
# minimised. The stereocentres are checked against the SMILES after each step.

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from smiles_bench.benchmark import STRUCTURES

LONGEST_BOND = 1.8  # Å: any bond longer than this after minimising means the model went wrong
BOTTOM_START = 1.0  # Å below the middle of its two O's, where each bottom carbon starts
TURNS = 24  # angles tried when turning each arm about its new bond, to keep it clear of the rest
# The calix[4]arene core's atoms in the PDB: four aryl rings, four CH2 bridges, four phenolic O's
CORE = [
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "C15",
    "C25",
    "C26",
    "C27",
    "C28",
    "C29",
    "C30",
    "C43",
    "C44",
    "C45",
    "C46",
    "C47",
    "C48",
    "C16",
    "C17",
    "C42",
    "C1",
    "O5",
    "O17",
    "O1",
    "O21",
]


def rotation(axis, angle):
    """The matrix that turns points `angle` radians about the unit vector `axis` (Rodrigues)."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def turn_onto(u, v):
    """The rotation matrix that turns unit vector u onto unit vector v."""
    axis = np.cross(u, v)
    angle = np.arccos(np.clip(np.dot(u, v), -1, 1))
    return rotation(axis / np.linalg.norm(axis), angle) if np.linalg.norm(axis) > 1e-8 else np.eye(3)


class WrongStereo(ValueError):
    """A 3D model whose stereocentres are not those written in the SMILES."""


def calixarene_model(mol):
    """The 3D model (explicit hydrogens; its heavy atoms in the molecule's order) of `mol`, a molecule built on a
    calix[4]arene with a two-carbon bridge across the bottom and arms on the rim. Also: the molecule's atom for each
    core atom (match), its two bottom carbons, and its arms (a set of atoms each). An error if the core is not found,
    a bond comes out too long or no way of laying the molecule on the core gives the stereocentres in the SMILES."""
    # The core from the crystal structure
    pdb = Chem.MolFromPDBFile(str(STRUCTURES / "website" / "6SUY-LVT-A.pdb"), removeHs=False, sanitize=False)
    core = Chem.RWMol(pdb)
    for atom in sorted(
        (a.GetIdx() for a in pdb.GetAtoms() if a.GetPDBResidueInfo().GetName().strip() not in CORE), reverse=True
    ):
        core.RemoveAtom(atom)
    core = core.GetMol()
    core_xyz = core.GetConformer().GetPositions()

    # The molecule, matched to the core by elements and bonds alone
    skeleton = Chem.RWMol(mol)
    for bond in skeleton.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    for atom in skeleton.GetAtoms():
        atom.SetIsAromatic(False)
    generic = Chem.AdjustQueryParameters.NoAdjustments()
    generic.makeBondsGeneric = True
    # The molecule can be laid on the core several ways (round the cone either way, starting at any ring). The bottom
    # carbons' configurations depend on which way round, since each sees its two rings' arms swap sides, so each way
    # is tried until the model's stereocentres are those in the SMILES.
    matches = skeleton.GetSubstructMatches(Chem.AdjustQueryProperties(core, generic), uniquify=False)
    if not matches:
        raise ValueError("the calix[4]arene core was not found in the molecule")
    for match in matches:  # match[i]: the molecule's atom for the core's atom i
        try:
            return built_on_core(mol, core_xyz, match)
        except WrongStereo:
            print("Stereocentres not as in the SMILES: laying the molecule on the core another way")
    raise ValueError("no way of laying the molecule on the core gives the stereocentres in the SMILES")


def built_on_core(mol, core_xyz, match):
    """calixarene_model() for one way of laying the molecule on the core (match[i]: the molecule's atom for the core's
    atom i). WrongStereo if the model's stereocentres are not those in the SMILES."""
    centre = core_xyz.mean(axis=0)
    to_core = {atom: i for i, atom in enumerate(match)}
    oxygens = [atom for atom in match if mol.GetAtomWithIdx(atom).GetSymbol() == "O"]
    bottom = sorted(
        {n.GetIdx() for o in oxygens for n in mol.GetAtomWithIdx(o).GetNeighbors() if n.GetIdx() not in to_core}
    )
    print(f"Core of {len(match)} atoms; bottom carbons {bottom}")

    # The core and the bottom bridge only: the upper-rim arms cut off, each ring keeping an H there
    part = Chem.RWMol(mol)
    for atom in part.GetAtoms():
        atom.SetIntProp("original", atom.GetIdx())
    for atom in sorted(set(range(mol.GetNumAtoms())) - set(match) - set(bottom), reverse=True):
        for neighbour in part.GetAtomWithIdx(atom).GetNeighbors():
            neighbour.SetNoImplicit(False)
        part.RemoveAtom(atom)
    part = part.GetMol()
    Chem.SanitizeMol(part)
    layout = Chem.Conformer(part.GetNumAtoms())
    for atom in part.GetAtoms():
        original = atom.GetIntProp("original")
        if original in to_core:
            layout.SetAtomPosition(atom.GetIdx(), Point3D(*core_xyz[to_core[original]]))
        else:  # a bottom carbon: just below the middle of its two O's
            middle = np.mean(
                [
                    core_xyz[to_core[n.GetIntProp("original")]]
                    for n in atom.GetNeighbors()
                    if n.GetIntProp("original") in to_core
                ],
                axis=0,
            )
            downward = (middle - centre) / np.linalg.norm(middle - centre)
            layout.SetAtomPosition(atom.GetIdx(), Point3D(*(middle + BOTTOM_START * downward)))
    part.AddConformer(layout, assignId=True)

    model = Chem.AddHs(part, addCoords=True)
    free = {
        a.GetIdx()
        for a in model.GetAtoms()
        if a.HasProp("original") and (a.GetIntProp("original") in bottom or a.GetIntProp("original") in oxygens)
    }
    free |= {a.GetIdx() for a in model.GetAtoms() if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetIdx() in free}
    field = AllChem.MMFFGetMoleculeForceField(model, AllChem.MMFFGetMoleculeProperties(model))
    for atom in range(model.GetNumAtoms()):
        if atom not in free:
            field.AddFixedPoint(atom)
    print(f"Minimised {len(free)} atoms (0 = converged): {field.Minimize(maxIts=20000)}")
    check_model(model, part)

    # The four upper-rim arms: each built on its own (on a methyl standing for its rim carbon), put where the rim
    # carbon's H is, turned about the new bond to keep clear of the rest, then only the arms minimised, the core and
    # bridge fixed
    part_xyz = model.GetConformer().GetPositions()
    placed = {a.GetIntProp("original"): part_xyz[a.GetIdx()] for a in model.GetAtoms() if a.HasProp("original")}
    arms = []
    for atom in model.GetAtoms():
        if not atom.HasProp("original") or atom.GetIntProp("original") not in to_core:
            continue
        rim = atom.GetIntProp("original")
        first = [n.GetIdx() for n in mol.GetAtomWithIdx(rim).GetNeighbors() if n.GetIdx() not in to_core]
        if not first or rim in oxygens:
            continue
        hydrogen = next(n.GetIdx() for n in atom.GetNeighbors() if n.GetSymbol() == "H")
        group, frontier = {first[0]}, [first[0]]  # the arm: everything reached from its first atom, away from the rim
        while frontier:
            for n in mol.GetAtomWithIdx(frontier.pop()).GetNeighbors():
                if n.GetIdx() not in group and n.GetIdx() != rim:
                    group.add(n.GetIdx())
                    frontier.append(n.GetIdx())
        piece = Chem.RWMol(mol)
        for a in piece.GetAtoms():
            a.SetIntProp("original", a.GetIdx())
        for a in sorted(set(range(mol.GetNumAtoms())) - group - {rim}, reverse=True):
            piece.RemoveAtom(a)
        for a in piece.GetAtoms():
            if a.GetIntProp("original") == rim:  # the methyl standing for the rim carbon
                a.SetIsAromatic(False)
                a.SetNoImplicit(False)
                for bond in a.GetBonds():
                    bond.SetIsAromatic(False)
                    bond.SetBondType(Chem.BondType.SINGLE)
        piece = piece.GetMol()
        Chem.SanitizeMol(piece)
        piece = Chem.AddHs(piece)
        if AllChem.EmbedMolecule(piece, randomSeed=853) != 0:
            raise ValueError(f"the arm on atom {rim} could not be built")
        AllChem.MMFFOptimizeMolecule(piece)
        index = {a.GetIntProp("original"): a.GetIdx() for a in piece.GetAtoms() if a.HasProp("original")}
        points = piece.GetConformer().GetPositions()
        points = points - points[index[rim]]
        along = part_xyz[hydrogen] - part_xyz[atom.GetIdx()]
        along /= np.linalg.norm(along)
        points = points @ turn_onto(points[index[first[0]]] / np.linalg.norm(points[index[first[0]]]), along).T
        others = np.array(list(placed.values()))
        best, clearance = None, -1
        for step in range(TURNS):
            turned = points @ rotation(along, 2 * np.pi * step / TURNS).T + placed[rim]
            gap = min(np.linalg.norm(others - turned[index[a]], axis=1).min() for a in group if a != first[0])
            if gap > clearance:
                best, clearance = turned, gap
        for a in group:
            placed[a] = best[index[a]]
        arms.append(group)
        print(f"Arm on atom {rim}: {len(group)} atoms, clearance {clearance:.1f} Å")

    full = Chem.Mol(mol)
    for a in full.GetAtoms():
        a.SetIntProp("original", a.GetIdx())
    layout = Chem.Conformer(mol.GetNumAtoms())
    for a, position in placed.items():
        layout.SetAtomPosition(a, Point3D(*position))
    full.AddConformer(layout, assignId=True)
    model = Chem.AddHs(full, addCoords=True)
    arm_atoms = set().union(*arms)
    free = arm_atoms | {
        a.GetIdx() for a in model.GetAtoms() if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetIdx() in arm_atoms
    }
    field = AllChem.MMFFGetMoleculeForceField(model, AllChem.MMFFGetMoleculeProperties(model))
    for atom in range(model.GetNumAtoms()):
        if atom not in free:
            field.AddFixedPoint(atom)
    print(f"With the arms: minimised {len(free)} atoms (0 = converged): {field.Minimize(maxIts=20000)}")
    check_model(model, mol)
    return model, match, bottom, arms


def check_model(model, mol, what="the model"):
    """An error if the 3D model has a bond longer than LONGEST_BOND, and WrongStereo if it is not `mol`, stereocentres
    included."""
    xyz = model.GetConformer().GetPositions()
    longest = max(np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]) for b in model.GetBonds())
    check = Chem.Mol(model)
    Chem.AssignStereochemistryFrom3D(check)
    print(f"{what[0].upper() + what[1:]}: longest bond {longest:.2f} Å")
    if longest > LONGEST_BOND:
        raise ValueError(f"a bond of {longest:.2f} Å: {what} went wrong")
    if Chem.MolToSmiles(Chem.RemoveHs(check)) != Chem.MolToSmiles(mol):
        raise WrongStereo(f"{what}'s stereocentres don't match the SMILES")


def stand_as_bowl(model, bottom):
    """Turn the model like a bowl, in place: its middle at the origin, the bottom carbons down and the rim up (3Dmol's
    y-axis is up, and it spins about it)."""
    xyz = model.GetConformer().GetPositions()
    bottom_atoms = [
        a.GetIdx() for a in model.GetAtoms() if a.HasProp("original") and a.GetIntProp("original") in bottom
    ]
    heavy = [a.GetIdx() for a in model.GetAtoms() if a.GetSymbol() != "H"]
    up = xyz[heavy].mean(axis=0) - xyz[bottom_atoms].mean(axis=0)
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0, 1, 0])  # turn `up` onto the y-axis about this axis (Rodrigues)
    sin, cos = np.linalg.norm(axis), np.dot(up, [0, 1, 0])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]) / sin
    turn = np.eye(3) + sin * k + (1 - cos) * k @ k
    for i, point in enumerate((xyz - xyz.mean(axis=0)) @ turn.T):
        model.GetConformer().SetAtomPosition(i, Point3D(*point))
