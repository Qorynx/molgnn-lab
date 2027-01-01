"""QMugs encoder transfer with source group order and the downstream OGB view."""

from collections.abc import Iterable

import torch
from torch import Tensor
from torch_geometric.data import Batch, Data

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...objectives import (
    LEGACY_OBJECTIVE,
    LossTerm,
    ObjectiveDefinition,
    ObjectiveResult,
)
from ...tasks import TaskAdapter
from ...transforms.source_categories import ogb_131_categories
from ..base import ModelTrainingOutput
from .checkpoint import load_pretrained_encoder
from .model import ThreeDInfomax

_FILES = {
    "configs_clean/tune_freesolv.yml": "e85ec16f67915550919b5503ccd697da0fd31c41decf9a80b375add596355fd9",
    "configs_clean/tune_QM9_homo.yml": "88624b99db2fd48054951d9c120df7cd29253cb16e02396b3ca5be587b50f5f2",
    "configs_clean/pre-train_QMugs.yml": "6096364474cb9f98aaddf0b1c1285303320746cd9c7f0ab492fc4af464f82ba0",
    "train.py": "d0a3fe6846c3df4a058ad81f9ff95504d90f9c26d594d00f1d491d6bb1536cd6",
    "trainer/trainer.py": "503a256a38dda5d437a890b723f5eac2a75d16b1f3dc2a86bc83c14c95047daf",
    "trainer/lr_schedulers.py": "98b8be069a23f337a880f2cc3eb3e938b92a3a9633b35e156df5987ca19eead1",
    "datasets/qmugs_dataset.py": "6a253c77312214dedb7cf43f98311dd963a52986e83534412eaed954dc426a0b",
    "datasets/qm9_dataset.py": "9b5b97c5c585dce5262b501759864d9e2d9aefff18e723e97d811d8237fb1170",
    "datasets/custom_collate.py": "f59ba4a38e35197f23bf9fc6d27843cada7ecd55ea944c6c99146c32bd1dc2c6",
    "commons/losses.py": "7e601fe682201fb7a38a90834002ff8a4b341546dab9136cd376061497d54e83",
    "commons/utils.py": "b2d1fd11119ef066ff0834d851a2734bb54bf84d0c9adb8e4a0bf22d527b6b48",
    "commons/mol_encoder.py": "2c6c3a6678e80874b8444f0f942e58f3ae1004e255a54ee837dbd0191f89a8c1",
    "models/pna.py": "96708bfbe8b6dbc5b46b7723a2fdb03bf1b63af06cfbb8fab50ee1200f12333c",
    "models/base_layers.py": "880e9822313150b5e06158716e7d0a9f2ebce2cefd8f642f035d0d5a182ebda9",
    "models/net3d.py": "99056666835d393a0e08f6835f20d5dd0d0744105b9e34b3224cd43cb785ff61",
    "runs/PNA_qmugs_NTXentMultiplePositives_620000_123_25-08_09-19-52/best_checkpoint_35epochs.pt": "109587ca4c794f7e4cd2d8eb0e577c81bd794b531332970c6074ecf3b185baab",
    "runs/PNA_qmugs_NTXentMultiplePositives_620000_123_25-08_09-19-52/train_arguments.yaml": "63e59b576cd04ac354a73f060731a57c065624fa9b0895767b9c38e11c3237a7",
    "datasets/ogbg_dataset_extension.py": "ea607ba5a7fb428845d152ebaa2b32f9b105c197ca9c8f06b2bb8091060cda11",
    "environment.yml": "625c29b09f090265d80db4cb314463f128216918d5c8373f2c6df473231eee98",
}

_ENCODER = "108cee74b073f82c3f773f865e166597ab4013196f702d9d8480decf28571617"


def add_infomax_ogb(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.three_d_infomax_atom_attr, result.three_d_infomax_bond_attr = (
        ogb_131_categories(data)
    )
    return result


class QMugsTransfer(ThreeDInfomax):
    def __init__(
        self,
        num_targets: int,
        *,
        transfer_batch_norm: bool,
        initialization: str = "scratch",
        pretrained_checkpoint: str | None = None,
        **parameters,
    ):
        if num_targets != 1:
            raise ValueError("The released PNA transfer readout is scalar")
        super().__init__(num_targets=num_targets, **parameters)
        self.transfer_batch_norm = transfer_batch_norm
        self.register_buffer("label_mean", torch.zeros(1))
        self.register_buffer("label_std", torch.ones(1))
        if initialization == "pretrained":
            if not pretrained_checkpoint:
                raise ValueError("Supply the converted QMugs PNA encoder")
            reset = {
                key: tensor.clone()
                for key, tensor in self.node_gnn.state_dict().items()
                if "batch_norm" in key
            }
            load_pretrained_encoder(self, pretrained_checkpoint)
            if not transfer_batch_norm:
                self.node_gnn.load_state_dict({**self.node_gnn.state_dict(), **reset})

    def warmup_phase(self, name: str) -> int:
        if name.startswith("node_gnn.") and (
            self.transfer_batch_norm or "batch_norm" not in name
        ):
            return 2
        return 0 if "batch_norm" in name else 1

    def no_weight_decay(self) -> set[str]:
        return {
            key for key, _ in self.named_parameters() if self.warmup_phase(key) == 0
        }

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        if self.transfer_batch_norm:
            return
        observed = torch.cat([labels[data.y_mask] for data, labels in training])
        if observed.numel() < 2:
            raise ValueError("HOMO scaling requires at least two training labels")
        std, mean = torch.std_mean(observed)
        if not torch.isfinite(std) or std <= 0:
            raise ValueError(
                "HOMO requires a finite and positive training standard deviation"
            )
        self.label_mean.copy_(mean)
        self.label_std.copy_(std)

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        value = super().forward(batch)
        return ModelTrainingOutput(
            value * self.label_std + self.label_mean,
            components={
                "normalized": value,
                "mean": self.label_mean,
                "std": self.label_std,
            },
        )

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction


class _HomoLoss:
    name = "infomax_train_normalized_mae_v1"

    def metadata(self) -> dict[str, object]:
        return {"id": self.name, "fit_scope": "training_sample_std"}

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        values = output.components
        labels = (targets - values["mean"]) / values["std"]
        loss = adapter.loss(values["normalized"], labels, mask)
        if loss is None:
            return None
        count = int(mask.sum())
        return ObjectiveResult({"mae": LossTerm(loss * count, count)})


def _profile(homo: bool) -> MethodProfile:
    target = "qm9_homo" if homo else "freesolv"
    config = "QM9_homo" if homo else "freesolv"
    params = {
        "initialization": "pretrained",
        "transfer_batch_norm": not homo,
        "hidden_dim": 200,
        "propagation_depth": 7,
        "aggregators": ("mean", "max", "min", "std"),
        "scalers": ("identity", "amplification", "attenuation"),
        "readout_aggregators": ("min", "max", "mean", "sum"),
        "mid_batch_norm": True,
        "last_batch_norm": True,
        "readout_batchnorm": True,
        "batch_norm_momentum": 0.1,
        "readout_hidden_dim": 200,
        "readout_layers": 2,
        "dropout": 0.0,
        "residual": True,
        "pretrans_layers": 2,
        "posttrans_layers": 1,
        "activation": "relu",
        "last_activation": "none",
    }
    adaptations = [
        "shared_validation_loss_and_selection",
        "ogb_1.3.1_compatible_with_released_vocabulary",
    ]
    if homo:
        adaptations.append("training_only_sample_statistics_instead_of_all_qm9")
    return MethodProfile(
        name=f"infomax_qmugs_{target}_v1",
        factory=QMugsTransfer,
        parameters=params,
        fixed_parameters=tuple(params),
        graph_transform="infomax_ogb_131",
        required_fields=ThreeDInfomax.required_batch_fields,
        representation="pna_ogb_131_2d",
        source=f"HannesStark/3DInfomax configs_clean/tune_{config}.yml",
        source_files=_FILES,
        checkpoint_hashes={"qmugs_35_pna_encoder": _ENCODER},
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        training={
            "batch_size": 128 if homo else 30,
            "epochs": 1000,
            "patience": 30 if homo else 40,
            "minimum_epochs": 0 if homo else 120,
            "optimizer": "adam",
            "learning_rate": 7e-5 if homo else 0.001,
            "weight_decay": 1e-11 if homo else 0.0,
            "scheduler": "staged_plateau",
            "scheduler_parameters": {
                "phases": (700, 700, 390 if homo else 350),
                "factor": 0.5,
                "patience": 25,
                "min_lr": 1e-6,
            },
        },
        physical_target="homo" if homo else None,
        target_width=1 if homo else None,
        target_execution="independent",
        observed_training_only=True,
        protocol_adaptations=tuple(adaptations),
        objective=ObjectiveDefinition(_HomoLoss.name, lambda _: _HomoLoss())
        if homo
        else LEGACY_OBJECTIVE,
    )


INFOMAX_PROFILES = (_profile(False), _profile(True))
