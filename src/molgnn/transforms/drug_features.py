"""Atom descriptors shared by DeepChem Weave and the drug-discovery message passing models."""

from rdkit import Chem

DRUG_BOND_TYPES = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)
_SYMBOLS = [
    "C",
    "N",
    "O",
    "S",
    "F",
    "Si",
    "P",
    "Cl",
    "Br",
    "Mg",
    "Na",
    "Ca",
    "Fe",
    "As",
    "Al",
    "I",
    "B",
    "V",
    "K",
    "Tl",
    "Yb",
    "Sb",
    "Sn",
    "Ag",
    "Pd",
    "Co",
    "Se",
    "Ti",
    "Zn",
    "H",
    "Li",
    "Ge",
    "Cu",
    "Au",
    "Ni",
    "Cd",
    "In",
    "Mn",
    "Zr",
    "Cr",
    "Pt",
    "Hg",
    "Pb",
    "Unknown",
]
_HYBRID = tuple(
    getattr(Chem.HybridizationType, name)
    for name in ("SP", "SP2", "SP3", "SP3D", "SP3D2")
)


def _encode(value: object, choices) -> list[bool]:
    typed = value if value in choices else choices[-1]
    return [typed == choice for choice in choices]


def drug_atom_features(atom: Chem.Atom) -> list[float]:
    if atom.GetDegree() > 10:
        raise ValueError("Drug-discovery features support atom degrees 0 through 10")
    return [
        *_encode(atom.GetSymbol(), _SYMBOLS),
        *_encode(atom.GetDegree(), range(11)),
        *_encode(atom.GetValence(Chem.ValenceType.IMPLICIT), range(7)),
        atom.GetFormalCharge(),
        atom.GetNumRadicalElectrons(),
        *_encode(atom.GetHybridization(), _HYBRID),
        atom.GetIsAromatic(),
        *_encode(atom.GetTotalNumHs(), range(5)),
    ]
