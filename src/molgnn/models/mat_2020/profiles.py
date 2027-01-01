"""Molecule Attention Transformer as instantiated in gmum/MAT EXAMPLE.ipynb."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj, to_dense_batch

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...transforms.native_features import native_graph
from ..base import BaseMolecularModel
from ..contracts import validate_batched_molecular_graph
from .layers import EncoderLayer, MoleculeMultiHeadAttention, PositionwiseFeedForward
from .model import Embeddings, Generator, _MoleculeTransformerEncoder

_FILES = {
    "src/transformer.py": "865a2c3766f20b10714553a348e86c3bd135496518ffdde280a66e5c5dea0920",
    "src/utils.py": "04d2033f9fa5c0795c12f2b93b9d0ddea573bea5676a01927734802344b3c426",
    "src/featurization/data_utils.py": "e5cd1f25ed38277c723a3efdec0863dc0e07a9663d39faebce5deb1cb128b797",
    "EXAMPLE.ipynb": "b461ab342dc92b7e98c0a3cb2d2a1de37c16b683096f43888cc474dde896fb1a",
    "README.md": "4696dcd1f3268b56337735b05864be492eddec979c4abc73406a5325d4262c00",
}
MAT_RELEASE = "29a66847e989eda62bb37c470396c70f545b83945033d78a1eda8188ee38e317"


def _hot(value: int, vocabulary: Sequence[int]) -> list[bool]:
    selected = value if value in vocabulary else vocabulary[-1]
    return [selected == entry for entry in vocabulary]


def add_mat_native(data: MolecularData) -> MolecularData:
    molecule, _ = native_graph(data)
    rows = [
        [
            *_hot(atom.GetAtomicNum(), (5, 6, 7, 8, 9, 15, 16, 17, 35, 53, 999)),
            *_hot(atom.GetDegree(), range(6)),
            *_hot(atom.GetTotalNumHs(), range(5)),
            *_hot(atom.GetFormalCharge(), (-1, 0, 1)),
            atom.IsInRing(),
            atom.GetIsAromatic(),
        ]
        for atom in molecule.GetAtoms()
    ]
    result = data.clone()
    result.mat_attributes = data.x.new_tensor(rows)
    return result


def mat_matrices(batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    attributes = batch.mat_attributes
    if attributes.shape != (batch.num_nodes, 27) or batch.pos.shape != (
        batch.num_nodes,
        3,
    ):
        raise ValueError("MAT requires 27 features and one position per real atom")
    if not (torch.isfinite(attributes).all() and torch.isfinite(batch.pos).all()):
        raise ValueError("MAT needs finite features and coordinates")
    validate_batched_molecular_graph(
        batch.edge_index,
        batch.batch,
        num_nodes=batch.num_nodes,
        device=attributes.device,
        edge_field="edge_index",
        forbid_self_loops=True,
    )
    real, valid = to_dense_batch(attributes, batch.batch)
    coordinates, _ = to_dense_batch(batch.pos, batch.batch)
    features = F.pad(real, (1, 0, 1, 0))
    features[:, 0, 0] = 1
    mask = F.pad(valid, (1, 0), value=True)
    adjacency = to_dense_adj(batch.edge_index, batch.batch, max_num_nodes=real.size(1))
    adjacency = F.pad(adjacency + torch.diag_embed(valid.float()), (1, 0, 1, 0))
    distance = torch.cdist(
        coordinates, coordinates, compute_mode="donot_use_mm_for_euclid_dist"
    )
    distance = F.pad(distance, (1, 0, 1, 0), value=1e6)
    # Source collation pads with zeros before masking keys, including rows of padded queries.
    distance = distance.masked_fill(~mask[:, :, None], 0.0)
    distance = distance.masked_fill(~mask[:, None, :], torch.inf)
    return features, mask, adjacency, distance


def load_mat_encoder(model: nn.Module, state: Mapping[str, Tensor]) -> int:
    local = model.state_dict()
    transfer = {
        key: value for key, value in state.items() if not key.startswith("generator.")
    }
    expected = {key for key in local if not key.startswith("generator.")}
    if transfer.keys() != expected:
        raise ValueError("Incorrect MAT encoder keys")
    for key, value in transfer.items():
        if (
            not isinstance(value, Tensor)
            or value.shape != local[key].shape
            or value.dtype != local[key].dtype
        ):
            raise ValueError(f"Invalid MAT encoder tensor {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite MAT encoder tensor {key}")
    model.load_state_dict({**local, **transfer}, strict=True)
    return len(transfer)


class SourceMAT(BaseMolecularModel):
    required_batch_fields = ("mat_attributes", "edge_index", "pos", "batch")

    def __init__(
        self,
        num_targets: int,
        *,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 8,
        dropout: float = 0.0,
        lambda_attention: float = 0.33,
        lambda_distance: float = 0.33,
        distance_matrix_kernel: str = "exp",
        aggregation_type: str = "mean",
        leaky_relu_slope: float = 0.1,
        initialization: str = "scratch",
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        if d_model < 2 or num_heads < 1 or num_targets < 1:
            raise ValueError(
                "MAT needs positive head and output counts and d_model >= 2"
            )
        if initialization not in {"scratch", "pretrained"} or (
            initialization == "pretrained"
        ) != (pretrained_checkpoint is not None):
            raise ValueError(
                "MAT transfer requires pretrained_checkpoint and initialization=pretrained"
            )
        attention = MoleculeMultiHeadAttention(
            num_heads,
            d_model,
            dropout,
            lambda_attention,
            lambda_distance,
            distance_matrix_kernel=distance_matrix_kernel,
            clone_projections=True,
        )
        feedforward = PositionwiseFeedForward(d_model, 1, dropout, leaky_relu_slope)
        self.encoder = _MoleculeTransformerEncoder(
            EncoderLayer(d_model, attention, feedforward, dropout), num_layers
        )
        self.src_embed = Embeddings(d_model, 28, dropout)
        self.generator = Generator(d_model, aggregation_type, num_targets)
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        self.initialization = initialization
        if pretrained_checkpoint is not None:
            state = torch.load(
                pretrained_checkpoint, map_location="cpu", weights_only=True
            )
            count = load_mat_encoder(self, state)
            self.checkpoint_info = {"tensor_count": count, "variant": "gmum_mat"}

    def encode(
        self, features: Tensor, mask: Tensor, adjacency: Tensor, distances: Tensor
    ) -> Tensor:
        embedded = self.src_embed.dropout(self.src_embed.lut(features))
        return self.encoder(embedded, adjacency, distances, mask)

    def forward(self, batch: Batch) -> Tensor:
        features, mask, adjacency, distances = mat_matrices(batch)
        encoded = self.encode(features, mask, adjacency, distances)
        return self.generator(encoded, mask, mask.size(0))


def _profile(pretrained: bool) -> MethodProfile:
    mode = "pretrained" if pretrained else "scratch"
    return MethodProfile(
        name=f"mat_example_{mode}_v1",
        parameters={
            "d_model": 1024,
            "num_heads": 16,
            "num_layers": 8,
            "dropout": 0.0,
            "lambda_attention": 0.33,
            "lambda_distance": 0.33,
            "distance_matrix_kernel": "exp",
            "aggregation_type": "mean",
            "leaky_relu_slope": 0.1,
            "initialization": mode,
        },
        fixed_parameters=("initialization", "d_model", "num_heads", "num_layers")
        if pretrained
        else ("initialization",),
        training={
            "optimizer": "adam",
            "learning_rate": 1e-4,
            "batch_size": 32,
            "epochs": 100,
            "patience": None,
            "weight_decay": 0.0,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        tasks={
            "regression": {"loss": "mse", "target_scaling": False},
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            },
        },
        factory=SourceMAT,
        graph_transform="mat_native",
        required_fields=SourceMAT.required_batch_fields,
        representation="mat_formal_charge_one_hot_27_plus_dummy",
        checkpoint_hashes={"gmum_zinc": MAT_RELEASE} if pretrained else {},
        source="gmum/MAT EXAMPLE.ipynb + paper Appendix D Table 14",
        source_files=_FILES,
        evidence="PINNED_COMPONENTS",
        protocol_adaptations=(
            "shared_geometry",
            "dataset_width_masked_labels",
            "fixed_adam_1e-4_from_finetuning_grid_exact_schedule_UNKNOWN",
            "encoder_only_transfer"
            if pretrained
            else "scratch_using_pretrained_architecture",
        ),
    )


MAT_PROFILES = (_profile(True), _profile(False))
