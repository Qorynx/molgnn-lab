from pathlib import Path

from torch import Tensor, nn
from torch_geometric.data import Batch

from ...method_profiles import MethodProfile
from ..base import BaseMolecularModel
from .source_data import SOURCE_FIELDS, token_batch
from .source_layers import (
    EncoderSettings,
    PredictionHead,
    TokenBias,
    TokenFeatures,
    graphormer_init,
    token_layers,
)
from .source_weights import load_fairseq_graph

_FILES = {
    "graphormer/modules/graphormer_graph_encoder.py": "29f9f33bd87a037514f417b174a7a6596764a4443a70b57ac82178807a71e520",
    "graphormer/modules/graphormer_graph_encoder_layer.py": "5eac6eb09f2fba7ea8008306f560476cd05beeab85c9a1940874bd3d307afa2e",
    "graphormer/modules/graphormer_layers.py": "a15f06dcb2733a60c48a84103dcf54347cd307d906917d2d24ed75ff6d538fd5",
    "graphormer/modules/multihead_attention.py": "4a41a1826dd7605713e80db1840411e34b0010573d46c97a85ce90cc9f6c56ff",
    "graphormer/models/graphormer.py": "abe767fcc1a42c5da5d7f214d8447438ca67fecef4a4ded6ad4dec62b0cca6c3",
    "graphormer/data/wrapper.py": "6a054ecdd8e4e498ef1800d2eda95795985fe689b5cf0bbaa470e0539562eead",
    "graphormer/data/algos.pyx": "2f70d1b9eebde541ec0cb7244fffdcb467373ba15e60a9c7aa4e63dfb6735825",
    "graphormer/data/collator.py": "987e481d034ea815ed33abee15a14f7d8e881e1cd2fbc82256fab2625f2a6100",
    "graphormer/tasks/graph_prediction.py": "6371e93457bd98b69f8fc71b6f8ffa459b42739d6392a9d3b096594e40599584",
    "examples/property_prediction/pcqv1.sh": "1b9647bc230abb420401f209494d211fd0a69813aceb7fcde653eb15b381a0e7",
}


class PCQEncoder(nn.Module):
    def __init__(self, settings: EncoderSettings) -> None:
        super().__init__()
        self.graph_node_feature = TokenFeatures(settings.width)
        self.graph_attn_bias = TokenBias(settings.heads)
        self.emb_layer_norm = nn.LayerNorm(settings.width)
        self.dropout = nn.Dropout(settings.dropout)
        self.layers = token_layers(settings)
        self.apply(graphormer_init)

    def forward(self, data: dict[str, Tensor]) -> Tensor:
        features = self.graph_node_feature(data)
        bias = self.graph_attn_bias(data)
        tokens = self.dropout(self.emb_layer_norm(features)).transpose(0, 1)
        for layer in self.layers:
            tokens = layer(tokens, bias)
        return tokens.transpose(0, 1)


class PCQGraphormer(BaseMolecularModel):
    required_batch_fields = SOURCE_FIELDS

    def __init__(
        self,
        num_targets: int,
        *,
        width: int = 768,
        ffn_dim: int = 768,
        heads: int = 32,
        layers: int = 12,
        dropout: float = 0.0,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        if num_targets != 1:
            raise ValueError("PCQM4M training requires one target per run")
        settings = EncoderSettings(
            width,
            ffn_dim,
            heads,
            layers,
            dropout,
            attention_dropout,
            activation_dropout,
        )
        self.graph_encoder = PCQEncoder(settings)
        self.head = PredictionHead(width, num_targets)
        self.apply(graphormer_init)
        if pretrained_checkpoint is not None:
            self.checkpoint_info = load_fairseq_graph(self, pretrained_checkpoint)

    def forward(self, batch: Batch) -> Tensor:
        tokens = self.graph_encoder(token_batch(batch))
        return self.head(tokens)[:, 0, :]


GRAPHORMER_PROFILE = MethodProfile(
    name="graphormer_base_pcqm4mv1_v1",
    parameters={
        "width": 768,
        "ffn_dim": 768,
        "heads": 32,
        "layers": 12,
        "dropout": 0.0,
        "attention_dropout": 0.1,
        "activation_dropout": 0.1,
    },
    training={
        "optimizer": "adam",
        "learning_rate": 2e-4,
        "weight_decay": 0.0,
        "batch_size": 64,
        "epochs": 300,
        "patience": None,
        "max_grad_norm": 5.0,
        "scheduler": "polynomial",
        "scheduler_parameters": {
            "steps": 1000000,
            "warmup_steps": 60000,
            "power": 1.0,
            "end_lr": 1e-9,
        },
    },
    tasks={"regression": {"loss": "mae", "target_scaling": False}},
    target_execution="independent",
    observed_training_only=True,
    factory=PCQGraphormer,
    graph_transform="graphormer_pcq",
    required_fields=SOURCE_FIELDS,
    representation="ogb_9_3_token_floyd_warshall_5",
    source="microsoft/Graphormer@170be784f2df10cccfbdee6e2d4273be5b684ae2 pcqv1.sh",
    source_files=_FILES,
    protocol_adaptations=(
        "one_empty_hop_for_all_singleton_batches",
        "reject_graphs_over_128_instead_of_skipping",
        "single_process_batch",
        "optional_external_weights_unverified",
        "omit_unused_masked_lm_pooler",
    ),
)
