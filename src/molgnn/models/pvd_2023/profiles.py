"""TorchMD-ET QM9 finetuning with the source denoising auxiliary objective."""

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import TaskAdapter
from ..base import ModelTrainingOutput
from .checkpoint import OFFICIAL_LEGACY_SHA256, load_finetuning_state
from .denoising import PositionNormalizer, corrupt_pvd_batch
from .model import PVDTorchMDET

_FILES = {
    "torchmdnet/models/torchmd_et.py": "5aba31086aba75f9c07fe9c2ea7580cdf1b78e6352f02da8f50cdb6cd804801a",
    "torchmdnet/models/model.py": "dba922317f5e227d6cfbd62f9e846b05ed3bfe88155ce6cf7903fd63a4cfb308",
    "torchmdnet/models/output_modules.py": "07809be2abaa0a32b3700a96f4b1cf635b09c5d574af779b2b81a16679954928",
    "torchmdnet/models/utils.py": "97b0575cdc757cb0d7df121d977d1242d1ce5610300ae27afb5c12e47b534479",
    "torchmdnet/module.py": "365ba8071892ff8c7c60c5b8d128f418607b0bf68482ec09f806f447af92a599",
    "examples/ET-QM9-FT.yaml": "b2ac35ec3813d193d727e57800f36db5ab6c10e6f88f93c74d38fd974a841685",
    "examples/ET-PCQM4MV2.yaml": "a9a2412f957789ff3ddea6371d6b983c8b81baba70b80b976b4b5a7fee15ba0b",
    "torchmdnet/data.py": "55301c2c2b93e5bd7dc377edef66383c03aab69f9cf58a0213d9d1b55aba9907",
    "README.md": "b332f6099a785453d4c07b59f348c430bb1fd08659fb462db1b14dcabd845141",
}

_NOISE_SCALE = 0.005
_DENOISING_WEIGHT = 0.1


class DenoisingFinetune(PVDTorchMDET):
    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        *,
        initialization: str = "scratch",
        pretrained_checkpoint: str | Path | None = None,
        **encoder_settings: object,
    ) -> None:
        if num_targets != 1:
            raise ValueError(
                "The source TorchMD-ET readout predicts one target per run"
            )
        if initialization not in {"pretrained", "scratch"} or (
            initialization == "pretrained"
        ) != (pretrained_checkpoint is not None):
            raise ValueError(
                "TorchMD-ET pretrained finetuning requires the original Lightning pretrained_checkpoint"
            )
        if encoder_settings.get("pretrained_variant", "none") != "none":
            raise ValueError(
                "Encoder-only weights lack the scalar head for QM9 finetuning"
            )
        super().__init__(atom_dim, bond_dim, num_targets, **encoder_settings)
        self.position_normalizer = PositionNormalizer()
        self.register_buffer("output_mean", torch.zeros(1))
        self.register_buffer("output_std", torch.ones(1))
        if pretrained_checkpoint is not None:
            count = load_finetuning_state(self, pretrained_checkpoint)
            self.checkpoint_info = {"tensor_count": count, "variant": "pcqm4mv2_full"}
            self.initialization = "pretrained"

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        values = [target[sample.y_mask] for sample, target in training]
        if not values or sum(value.numel() for value in values) < 2:
            raise ValueError(
                "TorchMD-ET sample standard deviation requires two observed training labels"
            )
        std, mean = torch.std_mean(torch.cat(values))
        if not torch.isfinite(std) or not torch.isfinite(mean):
            raise ValueError("Nonfinite TorchMD-ET training statistics")
        self.output_mean.copy_(mean)
        # load_model() retains the pretrained unit scale if the training std is zero.
        self.output_std.copy_(std if std > 0 else 1.0)

    def _predict(
        self, scalar: Tensor, vector: Tensor, index: Tensor, count: int
    ) -> Tensor:
        atomwise = self.property_head(scalar, vector) * self.output_std
        return (
            scatter(atomwise, index, dim=0, dim_size=count, reduce="sum")
            + self.output_mean
        )

    def forward(self, batch: Batch) -> Tensor:
        return self._predict(*self.encode_batch(batch))

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        corrupted, noise = corrupt_pvd_batch(batch, self, sigma=_NOISE_SCALE)
        scalar, vector, index, count = self.encode_batch(corrupted)
        return ModelTrainingOutput(
            self._predict(scalar, vector, index, count),
            components={
                "noise_prediction": self.noise_head(scalar, vector),
                "noise_target": self.position_normalizer(noise),
            },
        )


class DenoisingObjective:
    name = "pvd_property_and_noise_mse_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "training",
            "noise_scale": _NOISE_SCALE,
            "denoising_weight": _DENOISING_WEIGHT,
            "centering": "source_raw",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        loss = adapter.loss(output.prediction, targets, mask)
        if loss is None:
            return None
        errors = (
            output.components["noise_prediction"] - output.components["noise_target"]
        )
        count = int(mask.sum())
        return ObjectiveResult(
            {
                "property": LossTerm(loss * count, count),
                "denoising": LossTerm(
                    errors.square().sum(), errors.numel(), _DENOISING_WEIGHT
                ),
            }
        )


def _profile(pretrained: bool) -> MethodProfile:
    return MethodProfile(
        name="pvd_qm9_finetune_v1" if pretrained else "pvd_qm9_scratch_v1",
        parameters={
            "hidden_channels": 256,
            "num_layers": 8,
            "num_rbf": 64,
            "num_heads": 8,
            "cutoff_lower": 0.0,
            "cutoff_upper": 5.0,
            "max_atomic_number": 99,
            "max_num_neighbors": 32,
            "trainable_rbf": False,
            "neighbor_embedding": True,
            "distance_influence": "both",
            "vector_layer_norm": "whitened_source",
            "readout": "sum",
            "initialization": "pretrained" if pretrained else "scratch",
        },
        fixed_parameters=("vector_layer_norm", "readout", "initialization"),
        training={
            "optimizer": "adamw",
            "learning_rate": 4e-4,
            "weight_decay": 0.0,
            "batch_size": 128,
            "epochs": 3000,
            "max_steps": 300000,
            "patience": 1500,
            "scheduler": "cosine",
            "scheduler_parameters": {"steps": 300000, "warmup_steps": 10000},
        },
        factory=DenoisingFinetune,
        objective=ObjectiveDefinition(
            DenoisingObjective.name, lambda support: DenoisingObjective()
        ),
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        representation="torchmd_et_atomic_number_radius_32",
        graph_transform="pvd_inputs",
        required_fields=PVDTorchMDET.required_batch_fields,
        source="pre-training-via-denoising @2d81667c4daf519a1bfd33f1e1257eefa527db61 README + ET-QM9-FT.yaml",
        source_files=_FILES,
        checkpoint_hashes={"denoised-pcqm4mv2.ckpt": OFFICIAL_LEGACY_SHA256.lower()}
        if pretrained
        else {},
        target_execution="independent",
        observed_training_only=True,
        protocol_adaptations=(
            "deterministic_nearest_neighbors_above_32_including_loops",
            "shared_geometry_and_supplied_target_units",
            *(("scratch_instead_of_pretraining",) if not pretrained else ()),
        ),
    )


PVD_PROFILES = (_profile(True), _profile(False))
