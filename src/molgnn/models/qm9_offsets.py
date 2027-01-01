"""QM9 U0 reference energy in eV and extensive per-atom training statistics."""

from collections.abc import Iterable

import torch
from torch import Tensor
from torch_geometric.data import Data

# Figshare 3195395, column U(0 K). SchNet scripts/load_qm9.py converts via ASE Hartree/eV.
QM9_ATOMREF_SHA256 = "af739d4a0fbe894a56f346ad6045ee1b74c58f8a8c9ef3fbfed920c9ad8b00f9"
_HARTREE_EV = 27.211386024367243


# PyG QM9 and Equiformer datasets/pyg/qm9.py, in H/C/N/O/F order and eV.
PYG_ATOMREF = {
    "u0": (
        -13.61312172,
        -1029.86312267,
        -1485.30251237,
        -2042.61123593,
        -2713.48485589,
    ),
    "u": (-13.5745904, -1029.82456413, -1485.26398105, -2042.5727046, -2713.44632457),
    "h": (-13.54887564, -1029.79887659, -1485.2382935, -2042.54701705, -2713.42063702),
    "g": (-13.90303183, -1030.25891228, -1485.71166277, -2043.01812778, -2713.88796536),
}


def qm9_masses(dtype: torch.dtype = torch.float32) -> Tensor:
    masses = torch.zeros(100, dtype=dtype)
    masses[[1, 6, 7, 8, 9]] = masses.new_tensor(
        [1.008, 12.011, 14.007, 15.999, 18.998403163]
    )
    return masses


def u0_reference() -> Tensor:
    values = torch.zeros(100, 1, dtype=torch.float64)
    hartree = torch.tensor(
        [-0.500273, -37.846772, -54.583861, -75.064579, -99.718730], dtype=torch.float64
    )
    values[[1, 6, 7, 8, 9], 0] = hartree * _HARTREE_EV
    return values


def per_atom_statistics(
    training: Iterable[tuple[Data, Tensor]], reference: Tensor
) -> tuple[Tensor, Tensor]:
    residuals = []
    for sample, labels in training:
        if sample.y_mask.any():
            numbers = sample.atomic_number
            total = reference[numbers].double().sum()
            residuals.append((labels[sample.y_mask].double() - total) / numbers.numel())
    if not residuals:
        raise ValueError("Per-atom calibration needs observed training targets")
    std, mean = torch.std_mean(torch.cat(residuals), correction=0)
    return mean, std
