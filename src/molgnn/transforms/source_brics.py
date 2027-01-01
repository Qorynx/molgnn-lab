"""Order-dependent BRICS union used by HiMol and HimNet author loaders."""

from rdkit import Chem
from rdkit.Chem import BRICS


def source_brics_cliques(
    mol: Chem.Mol,
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    num_atoms = mol.GetNumAtoms()
    cuts = [tuple(pair) for pair, _ in BRICS.FindBRICSBonds(mol)]
    cliques = [
        [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in mol.GetBonds()
    ]
    for first, second in cuts:
        pair = [first, second]
        cliques.remove(pair if pair in cliques else pair[::-1])
        cliques.extend(([first], [second]))
    for index in range(len(cliques) - 1):
        if index >= len(cliques):
            break
        for other in range(index + 1, len(cliques)):
            if set(cliques[index]).intersection(cliques[other]):
                cliques[index] = list(set(cliques[index]) | set(cliques[other]))
                cliques[other] = []
        cliques = [group for group in cliques if group]
    cliques = [group for group in cliques if len(group) < num_atoms]
    return cliques, cuts
