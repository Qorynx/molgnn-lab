"""HiGNN pharmacophore and Murcko atom tags on the intact molecule."""

import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from ...data import MolecularData
from ...transforms.attentive_fields import atom_fields, cip_flags, ordered_features
from ...transforms.brics import add_brics_fragments
from ...transforms.native_features import source_molecule

# Ordered SMARTS from hignn-main/source/dataset.py, fun_smarts.
_SMARTS = (
    # Hbond_donor
    ("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]"),
    # Hbond_acceptor
    (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=["
        "O,N,P,S])]),n&X2&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]"
    ),
    # Basic
    (
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O"
        "))])[$([C,a]);!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$"
        "(C(=O))]),$([n;X2;+0;-0])]"
    ),
    # Acid
    ("[C,S](=[O,S,P])-[O;H1,-1]"),
    # Halogen
    ("[F,Cl,Br,I]"),
)
_QUERIES = tuple(Chem.MolFromSmarts(smarts) for smarts in _SMARTS)


def _atom_features(atom: Chem.Atom) -> list[float]:
    degree = min(atom.GetDegree(), 6)
    flags = [float(degree == value) for value in range(7)]
    return [
        *atom_fields(atom, flags),
        *cip_flags(atom),
        float(atom.HasProp("_ChiralityPossible")),
    ]


def _tags(molecule: Chem.Mol) -> list[list[float]]:
    memberships = [
        {index for match in molecule.GetSubstructMatches(query) for index in match}
        for query in _QUERIES
    ]
    core = MurckoScaffold.GetScaffoldForMol(molecule)
    memberships.append(set(molecule.GetSubstructMatch(core)))
    return [
        [float(index in group) for group in memberships]
        for index in range(molecule.GetNumAtoms())
    ]


def add_hignn_features(data: MolecularData) -> MolecularData:
    atoms, index, bonds = ordered_features(data, _atom_features)
    tags = _tags(source_molecule(data, data.smiles))
    native = data.clone()
    native.x = torch.cat((atoms, atoms.new_tensor(tags)), dim=1)
    native.edge_index = index
    native.edge_attr = bonds
    result = add_brics_fragments(native)
    result.hignn_x = native.x
    result.hignn_edge_index = index
    result.hignn_edge_attr = bonds
    result.x = data.x
    result.edge_index = data.edge_index
    result.edge_attr = data.edge_attr
    return result
