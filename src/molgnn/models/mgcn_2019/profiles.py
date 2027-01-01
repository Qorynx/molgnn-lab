"""DGL-LifeSci MGCN predictor used by the Alchemy example."""

from torch import Tensor, nn
from torch_geometric.utils import scatter

from ...method_profiles import MethodProfile
from .layers import PairEmbedding
from .model import MGCN

_FILES = {
    "python/dgllife/model/gnn/mgcn.py": "e4f3a020a5ab8caad9e97589dc89fd449b64f716cb1ec40b2c19679da9812e85",
    "python/dgllife/model/gnn/schnet.py": "4a0942727d302f027fa3bdcf3c1aac5870d2f7bd72c80a4eee56bb84d9accdf9",
    "python/dgllife/model/readout/mlp_readout.py": "07c8897bc8dd2b25dabf63d2e463fafb683a0df127916e96194d54235fac8ff3",
    "python/dgllife/model/model_zoo/mgcn_predictor.py": "8fe425cc01b39a49f68b48ac9232b06802fca5a9af123744bd15a0b3a8511355",
    "python/dgllife/data/alchemy.py": "f9c2c066b0c77be5abfa17b27e74e414488cfd21200a9f449ffae74a511f5864",
    "python/dgllife/utils/mol_to_graph.py": "3e8906ed443116de0cdd8d4c54c80ddd61f7e928e8d0cf8706fb746979222da4",
    "examples/property_prediction/alchemy/configure.py": "d6d8cd74db774cf57f3031817bc7c3a93a1cd3c574cd63e7d1dcb61a4ef0cbe4",
    "examples/property_prediction/alchemy/utils.py": "92ff4c4d01dca7e9df91595ef51d1d86d49894d0443c65bee5e28a1680fd7194",
    "examples/property_prediction/alchemy/main.py": "b785f4a3da7801ac4c1b33d00bd6de1c18cd5893fda356b8561b18803d1a0d74",
}


class AlchemyPairs(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(3000, hidden_dim)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        types = PairEmbedding.pair_id(source, target)
        if types.numel() and types.max() >= self.embedding.num_embeddings:
            raise ValueError("Element pair outside the 3000-entry DGL MGCN vocabulary")
        return self.embedding(types)


def _project(input_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Softplus(beta=0.5, threshold=14),
        nn.Linear(hidden_dim, hidden_dim),
    )


class ResidualInteraction(nn.Module):
    def __init__(self, hidden_dim: int, rbf_dim: int) -> None:
        super().__init__()
        self.node_in = nn.Linear(hidden_dim, hidden_dim)
        self.filter = _project(rbf_dim, hidden_dim)
        self.edge_in = nn.Linear(hidden_dim, hidden_dim)
        self.node_out = _project(hidden_dim, hidden_dim)
        self.edge_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.Softplus(beta=0.5, threshold=14)
        )

    def forward(
        self, atom: Tensor, edge: Tensor, rbf: Tensor, edge_index: Tensor
    ) -> tuple[Tensor, Tensor]:
        source, target = edge_index
        message = self.node_in(atom)[source] * self.filter(rbf)
        projected = self.edge_in(edge)
        aggregate = scatter(message, target, dim=0, dim_size=atom.size(0), reduce="sum")
        aggregate = aggregate + scatter(
            projected, target, dim=0, dim_size=atom.size(0), reduce="sum"
        )
        return atom + self.node_out(aggregate), self.edge_out(projected)


class AlchemyMGCN(MGCN):
    def __init__(
        self,
        num_targets: int,
        *,
        hidden_dim: int = 128,
        num_layers: int = 3,
        readout_hidden_dim: int = 64,
    ) -> None:
        super().__init__(
            num_targets=num_targets,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_rbf=5,
            rbf_low=0.0,
            rbf_high=5.0,
            rbf_beta=1.0,
            max_atomic_number=99,
            readout_hidden_dim=readout_hidden_dim,
        )

    def _build_pairs(self) -> nn.Module:
        return AlchemyPairs(self.hidden_dim)

    def _build_interaction(self) -> nn.Module:
        return ResidualInteraction(self.hidden_dim, self.num_rbf)


MGCN_ALCHEMY = MethodProfile(
    name="mgcn_dgl_alchemy_v1",
    parameters={"hidden_dim": 128, "num_layers": 3, "readout_hidden_dim": 64},
    training={
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "epochs": 250,
        "batch_size": 16,
        "patience": 50,
        "scheduler": "none",
        "scheduler_parameters": {},
    },
    tasks={"regression": {"loss": "mse", "target_scaling": False}},
    representation="atomic_number_100_pair_3000_complete_graph_dgl_rbf5",
    graph_transform="mgcn_inputs",
    required_fields=MGCN.required_batch_fields,
    factory=AlchemyMGCN,
    source_files=_FILES,
    source="DGL-LifeSci MGCNPredictor + property_prediction/alchemy MGCN_Alchemy; exact author release UNKNOWN",
    evidence="PINNED_COMPONENTS",
    protocol_adaptations=(
        "shared_geometry_and_validation_monitor",
        "observed_target_mask_and_dataset_width_in_place_of_fixed_twelve_targets",
    ),
)
