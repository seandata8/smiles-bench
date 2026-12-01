#### Preamble ####
# Purpose: The largest ring of a molecule by existing tools, one tool and one SMILES per run, so that
#          scripts/19-test_python_tools.py can stop a run that takes too long (a cycle search inside Python or Java
#          cannot be interrupted from the same process)
# Author: Sean Murphy
# Date: 27 November 2026
# Pre-requisites: uv add networkx igraph epam.indigo jpype1; Java installed (for the CDK)
# Each tool lists every ring (simple cycle) and the largest is kept, except RDKit, which has no such function: its
# ring functions cover only the smallest set of smallest rings (GetSSSR), so the largest of those is what it gives (a
# chemist's first try, e.g. 6 for naphthalene, whose largest ring is 10).
#
#   uv run python -m smiles_bench.largest_ring_tools TOOL SMILES      (prints the size of the largest ring)

import sys

import igraph
import networkx as nx
from indigo import Indigo
from rdkit import Chem

from smiles_bench import cdk


def bonds(smiles):
    """The molecule's bonds as pairs of atom numbers, as RDKit reads the SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumAtoms(), [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]


def by_networkx(smiles):
    _, edges = bonds(smiles)
    return max((len(cycle) for cycle in nx.simple_cycles(nx.Graph(edges))), default=0)


def by_igraph(smiles):
    atoms, edges = bonds(smiles)
    return max((len(cycle) for cycle in igraph.Graph(n=atoms, edges=edges).simple_cycles(output="vpath")), default=0)


def by_indigo(smiles):
    mol = Indigo().loadMolecule(smiles)
    return max((ring.countAtoms() for ring in mol.iterateRings(3, mol.countAtoms())), default=0)


def by_cdk(smiles):
    import jpype  # started by cdk.smiles_parser()

    mol = cdk.smiles_parser().parseSmiles(smiles)
    cycles = jpype.JClass("org.openscience.cdk.graph.Cycles").all(mol)
    return max((len(path) - 1 for path in cycles.paths()), default=0)  # a path ends where it starts


def by_rdkit_sssr(smiles):
    return max((len(ring) for ring in Chem.GetSSSR(Chem.MolFromSmiles(smiles))), default=0)


TOOLS = {"networkx": by_networkx, "igraph": by_igraph, "Indigo": by_indigo, "CDK": by_cdk, "RDKit": by_rdkit_sssr}

if __name__ == "__main__":
    tool, smiles = sys.argv[1], sys.argv[2]
    print(TOOLS[tool](smiles))
