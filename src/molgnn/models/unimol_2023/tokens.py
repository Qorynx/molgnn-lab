"""Uni-Mol v0.1 molecular dictionary and conformer-aware molecular inputs."""

from dataclasses import dataclass

import numpy as np
import torch
from rdkit import Chem
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from ...data import MolecularData
from ...geometry import explicit_hydrogen_geometry
from ...transforms.base import TransformError, with_shared_geometry
from ...transforms.native_features import native_graph

SYMBOLS = (
    "[PAD]",
    "[CLS]",
    "[SEP]",
    "[UNK]",
    "C",
    "N",
    "O",
    "S",
    "H",
    "Cl",
    "F",
    "Br",
    "I",
    "Si",
    "P",
    "B",
    "Na",
    "K",
    "Al",
    "Ca",
    "Sn",
    "As",
    "Hg",
    "Fe",
    "Zn",
    "Cr",
    "Se",
    "Gd",
    "Au",
    "Li",
    "[MASK]",
)
TOKEN = {name: index for index, name in enumerate(SYMBOLS)}
FIELDS = (
    "unimol_tokens",
    "unimol_xyz",
    "unimol_lengths",
    "unimol_counts",
    "sample_id",
    "batch",
)
PAD, CLS, SEP, UNKNOWN = range(4)


def molecule_tokens(
    data: MolecularData, *, all_h: bool, conformers: Tensor | None = None
) -> MolecularData:
    """Optional extra views are supplied as a complete [C, N, 3] atom-aligned ensemble."""
    if getattr(data, "pos", None) is None:
        data = with_shared_geometry(data)
    molecule, _ = native_graph(data)
    positions = data.pos
    if all_h:
        molecule, positions = explicit_hydrogen_geometry(data, molecule)
        if Chem.AddHs(molecule).GetNumAtoms() != molecule.GetNumAtoms():
            raise TransformError(
                "Uni-Mol all-H requires native hydrogen coordinates or the full shared ETKDG view"
            )
    coords = positions.unsqueeze(0) if conformers is None else conformers.to(positions)
    if (
        coords.ndim != 3
        or coords.shape[1:] != (molecule.GetNumAtoms(), 3)
        or coords.size(0) < 1
    ):
        raise TransformError(
            "Expected Uni-Mol conformers [views, atoms, 3] in input atom order"
        )
    if not torch.isfinite(coords).all():
        raise TransformError("Uni-Mol coordinates must be finite")
    indices = [
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if all_h or atom.GetAtomicNum() != 1
    ]
    if not indices:
        raise TransformError("The selected Uni-Mol hydrogen policy removed every atom")
    ids = [TOKEN.get(molecule.GetAtomWithIdx(i).GetSymbol(), UNKNOWN) for i in indices]
    result = data.clone()
    result.unimol_tokens = data.edge_index.new_tensor(ids).repeat(len(coords))
    result.unimol_xyz = coords[:, indices].reshape(-1, 3)
    result.unimol_lengths = data.edge_index.new_full((len(coords),), len(ids))
    result.unimol_counts = data.edge_index.new_tensor([len(coords)])
    return result


def add_all_h(data: MolecularData) -> MolecularData:
    return molecule_tokens(data, all_h=True)


def add_no_h(data: MolecularData) -> MolecularData:
    return molecule_tokens(data, all_h=False)


@dataclass(frozen=True)
class TokenBatch:
    tokens: Tensor
    positions: Tensor
    owners: Tensor

    @property
    def valid(self) -> Tensor:
        return self.tokens.ne(PAD)

    def pair_features(self) -> tuple[Tensor, Tensor]:
        valid = self.valid
        invalid = ~(valid[:, :, None] & valid[:, None, :])
        pair = self.tokens[:, :, None] * len(SYMBOLS) + self.tokens[:, None, :]
        # The source uses scipy.spatial.distance_matrix in float64 and stores float32.
        xyz = self.positions.double()
        distance = torch.cdist(
            xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist"
        ).float()
        return pair.masked_fill(invalid, 0), distance.masked_fill(invalid, 0.0)


def _views(batch: Batch, sample: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    counts = batch.unimol_counts
    lengths = batch.unimol_lengths
    graphs = torch.arange(len(counts), device=counts.device)
    rows = torch.arange(len(lengths), device=counts.device)
    views = rows.repeat_interleave(lengths)
    tokens, xyz = batch.unimol_tokens, batch.unimol_xyz
    if sample and (counts > 1).any():
        selected = (
            counts.cumsum(0)
            - counts
            + (torch.rand(len(counts), device=counts.device) * counts).long()
        )
        chosen = torch.zeros_like(rows, dtype=torch.bool)
        chosen[selected] = True
        keep = chosen[views]
        return tokens[keep], xyz[keep], lengths[selected], graphs
    return tokens, xyz, lengths, graphs.repeat_interleave(counts)


def _sample_rng(seed: int, epoch: int, index: int) -> np.random.RandomState:
    # Uni-Mol data_utils uses floating-point modulo, which rounds large tuple hashes.
    return np.random.RandomState(int(hash((seed, epoch, index)) % 1e6))


def _crop(lengths: Tensor, record_ids: Tensor, *, seed: int, epoch: int) -> Tensor:
    pieces = []
    offset = 0
    for size, index in zip(lengths.tolist(), record_ids.tolist(), strict=True):
        local = np.arange(size)
        if size > 256:
            rng = _sample_rng(seed, epoch, index)
            local = rng.choice(size, 256, replace=False)
        pieces.append(local + offset)
        offset += size
    return lengths.new_tensor(np.concatenate(pieces))


def padded_tokens(
    batch: Batch, *, sample: bool = False, seed: int = 0, epoch: int = 0
) -> TokenBatch:
    tokens, positions, lengths, owners = _views(batch, sample)
    rows = torch.arange(len(lengths), device=tokens.device)
    if lengths.max() > 256:
        chosen = _crop(
            lengths, batch.sample_id.reshape(-1)[owners], seed=seed, epoch=epoch
        )
        positions, tokens, lengths = (
            positions[chosen],
            tokens[chosen],
            lengths.clamp_max(256),
        )
    views = rows.repeat_interleave(lengths)
    width = ((int(lengths.max()) + 2 + 7) // 8) * 8
    dense, active = to_dense_batch(tokens, views, max_num_nodes=width - 2)
    coords, _ = to_dense_batch(positions, views, max_num_nodes=width - 2)
    centered = coords - coords.sum(dim=1, keepdim=True) / lengths[:, None, None]
    coords = torch.nn.functional.pad(centered * active.unsqueeze(-1), (0, 0, 1, 1))
    dense = torch.nn.functional.pad(dense, (1, 1))
    dense[:, 0] = CLS
    dense[rows, lengths + 1] = SEP
    return TokenBatch(dense, coords, owners)


def corrupt_tokens(
    clean: TokenBatch,
    *,
    seed: int,
    epoch: int,
    indices: list[int],
) -> tuple[TokenBatch, Tensor]:
    """Match MaskPointsDataset with task defaults for leave-unmasked and random-token probabilities."""
    if len(indices) != len(clean.tokens):
        raise ValueError(
            "Uni-Mol pretraining requires one dataset index per sampled view"
        )
    tokens, coords = clean.tokens.clone(), clean.positions.clone()
    selected = torch.zeros_like(clean.tokens, dtype=torch.bool)
    weights = np.ones(len(SYMBOLS))
    weights[[PAD, CLS, SEP, UNKNOWN, TOKEN["[MASK]"]]] = 0
    weights /= weights.sum()
    for row, index in enumerate(indices):
        rng = _sample_rng(seed, epoch, index)
        size = int(clean.valid[row].sum()) - 2
        count = int(0.15 * size + rng.rand())
        mask = np.zeros(size, dtype=bool)
        mask[rng.choice(size, count, replace=False)] = True
        selected[row, 1 : size + 1] = torch.as_tensor(mask, device=tokens.device)
        exceptional = mask & (rng.rand(size) < 0.1)
        unchanged = exceptional & (rng.rand(size) < 0.5)
        random = exceptional & ~unchanged
        changed = np.flatnonzero(mask & ~unchanged) + 1
        tokens[row, changed] = TOKEN["[MASK]"]
        noise = torch.as_tensor(
            rng.uniform(-1.0, 1.0, size=(len(changed), 3)), device=coords.device
        )
        coords[row, changed] = (coords[row, changed] + noise).to(coords)
        if random.any():
            replacements = rng.choice(len(SYMBOLS), random.sum(), p=weights)
            tokens[row, np.flatnonzero(random) + 1] = tokens.new_tensor(replacements)
    return TokenBatch(tokens, coords, clean.owners), selected
