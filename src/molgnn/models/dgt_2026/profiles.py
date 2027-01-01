"""Dataset-specific DGT settings from the executable GraphGym configurations."""

from functools import partial

import torch
from torch import Tensor
from torch.nn import functional as F

from ...method_profiles import MethodProfile
from ...objectives import (
    LEGACY_OBJECTIVE,
    LossTerm,
    ObjectiveDefinition,
    ObjectiveResult,
)
from ...tasks import TaskAdapter
from ..base import ModelTrainingOutput
from .native import ConfiguredDGT, add_dgt_native

_FILES = {
    "graphgps/network/dgt_model.py": "37f6d3ef2fab443f01c18cd7e8a822541de8cec51a925260acfcfdb00936afbb",
    "graphgps/layer/dgt_layer.py": "b597fde51d486fc752dfae4ad8c5c733dfc768be8385931942284f7eb0e220ad",
    "graphgps/head/san_graph.py": "0c773212be9665642f34c0e5fc5200c9e9761e24859ac02205584f985956b6aa",
    "graphgps/encoder/linear_node_encoder.py": "76e46033e7b2ed0584c6c0476d2d853075e911364ef2a0fb1cd35551ab540864",
    "graphgps/encoder/linear_edge_encoder.py": "73d82eda63c35180248459054520b45b9956f2b36e00d718baaf2d36aab91ef4",
    "graphgps/encoder/composed_edge_encoders.py": "9ac0eef56b952725de14b114ad0a52dfe7c77d1c418762173015ae3e2f8f6552",
    "graphgps/encoder/dense_edge_encoder.py": "653b57da4bb5885b82254d180d11347de6e5e20896cf688507a3d88efa3bc2a3",
    "graphgps/encoder/relative_pe_encoder.py": "1c7a43b3720e3529f2a9cb9092adc4cde9ab4e2deaa2135736b767a17dc71dd3",
    "graphgps/encoder/topology_edge_encoder.py": "105265b064e6145fb2b7cf7fb3de17ce3f845207fe54a3797e0d0d1d2ad35efa",
    "graphgps/transform/posenc_stats.py": "5713be5e170aea99a66b9c7b3e6f1862284cf1c71f6074d2574ce6692cf6708d",
    "graphgps/transform/transforms.py": "6fff6674833226eac957de0636a57e36e63159cc6393d8096e136a58257ad888",
    "graphgps/loader/master_loader.py": "c15b3ab43f90956010f115ef22bad401ff3838dd8f6a0ea93968d6c5115f5af4",
    "graphgps/optimizer/extra_optimizers.py": "198001b1c91e9fa92c1fe97b7b889d2a8357922e65dd8d6d0b903b8beb1a35c8",
    "graphgps/train/custom_train.py": "4a16f310fac2eb8665b469822273908f54a18bece4a46cd54526dce6e412da4c",
    "graphgps/loss/multilabel_classification_loss.py": "6d84603fece892b10e20e990398ebe8722adf819615aa5a08dd0131e372b573f",
    "graphgps/loss/l1.py": "68296e40edfc64d2dafa5e8c2992fb798f72057f3c37c2e2565c44edfe0c3807",
    "graphgps/loss/mse.py": "06284f8fa00ee5f849f95877dab350e15d1ab1e623f9ba8df6ed7435c7097557",
    "graphgps/loss/weighted_multilabel_focal_loss.py": "80c07158210aaff9a908f9fc9adb31583c0897623195da540268d72a6f9faf0e",
    "README.md": "429860ccf9ac2304ce669faee98900fdda498896e7e14632110f36da49e5f4de",
    "graphgps/loss/focal_loss.py": "9f5934c7b17b5d4920d05f876504c37b051d76e041aa5b59c77c9465e4c0090e",
}
_CONFIGS = {
    "configs/physiology/BBBP-RWSE-SPDE-Rings.yaml": "6ebc84193d925b684d3ad5bb60bf4d3daeea49adbe58100ca7f68a3ad6dbea93",
    "configs/physical_chemistry/ESOL-RWSE-SPDE-Rings.yaml": "ee820af766ccabb628d8713c9de2fe7d765d6cc8f8b77428013def3635a8a190",
    "configs/physical_chemistry/Lipo-RWSE-SPDE-Rings.yaml": "2412a8b8d4a840f02dbefa6ce63c77c14e526cf752901f52b8a36f4011e841b0",
    "configs/physiology/ClinTox-RWSE-SPDE-Rings.yaml": "7c665f7cb2955c7fce272db9decc5663e8fb49c925f5cdc5e009d95d422cb49f",
    "configs/physiology/SIDER-RWSE-SPDE-Rings.yaml": "f4b43e9b1d6cb1593e14b5f6cddbb12145714e35986f88568966d5f7caf83326",
    "configs/physiology/Tox21-RWSE-SPDE-Rings.yaml": "dd5f75220c303bf38b013d1c914cfa0a741852068b81d00e8e9ccd8cfa6f451b",
    "configs/physical_chemistry/FreeSolv-RWSE-Rings.yaml": "b410211c1ddd8ec501d316bc4fa1e2488115e6d740fab2bb2646ac43c2478d22",
    "configs/biophysics/BACE-SPDE-Rings.yaml": "0ac7ed8ce928714fe8ffed72abb43b41c584fd52ae418ef999ae35bd7e542b9d",
    "configs/biophysics/HIV-SPDE-Rings.yaml": "20df7687e8d805e39f9424762391861337dbd72055a348a6d0c016fd4f10f8ef",
}


class FocalObjective:
    name = "dgt_libauc_110_binary_focal_v1"

    def metadata(self) -> dict[str, object]:
        return {"id": self.name, "alpha": 0.25, "gamma": 2.0, "fit_scope": "none"}

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not mask.any():
            return None
        labels = targets[mask]
        bce = F.binary_cross_entropy_with_logits(
            output.prediction[mask], labels, reduction="none"
        )
        weight = bce.new_tensor([0.25, 0.75]).gather(0, labels.long())
        terms = weight * (1 - torch.exp(-bce)).square() * bce
        return ObjectiveResult({"focal": LossTerm(terms.sum(), terms.numel())})


DGT_TRANSFORMS = {}


def _preset(
    dataset: str,
    dim: int,
    layers: int,
    heads: int,
    attn_dropout: float,
    act: str,
    batch: int,
    rate: float,
    epochs: int,
    *,
    encoding: str = "rw",
    distance: int = 8,
    steps: int = 16,
    ring_limit: int = 18,
    loss: str = "bce_with_logits",
    decay: float = 1e-5,
    warmup: int = 10,
) -> MethodProfile:
    config = next(
        name for name in _CONFIGS if name.split("/")[-1].startswith(dataset + "-")
    )
    regression = loss in {"mse", "smooth_l1"}
    task = "regression" if regression else "binary_classification"
    transform = f"dgt_pyg_{distance}_{steps}_{ring_limit}"
    DGT_TRANSFORMS[transform] = partial(
        add_dgt_native, distance=distance, steps=steps, ring_limit=ring_limit
    )
    objective = LEGACY_OBJECTIVE
    if dataset == "HIV":
        objective = ObjectiveDefinition(FocalObjective.name, lambda _: FocalObjective())
    notes = [
        "networkx_induced_cycles",
        "singleton_running_bn",
        "explicit_empty_bond_stream",
        "source_self_loops_stop_at_last_connected_index",
    ]
    if "RWSE-SPDE" in config and encoding == "rw":
        notes.append("source_discards_spde_output_omit_inactive_weights")
    ambiguous = dataset in {"ClinTox", "SIDER", "Tox21"}
    if ambiguous:
        notes.append("masked_bce_first_multilabel_handler_registration_order_UNKNOWN")
    if dataset == "Tox21":
        notes.append(
            "masked_bce_instead_of_ambiguous_weighted_focal_whole_matrix_indexing"
        )
    variant = "rings" if ring_limit else "spd"
    return MethodProfile(
        name=f"dgt_{dataset.lower()}_{variant}_v1",
        parameters={
            "dim_h": dim,
            "num_layers": layers,
            "num_heads": heads,
            "dropout": 0.0,
            "attn_dropout": attn_dropout,
            "act": act,
            "encoding": encoding,
            "distance": distance,
            "steps": steps,
            "rings": bool(ring_limit),
        },
        fixed_parameters=("encoding", "distance", "steps", "rings"),
        training={
            "batch_size": batch,
            "learning_rate": rate,
            "epochs": epochs,
            "patience": None,
            "optimizer": "adamw",
            "weight_decay": decay,
            "max_grad_norm": 1.0,
            "scheduler": "epoch_cosine",
            "scheduler_parameters": {"period": epochs, "warmup_epochs": warmup},
        },
        tasks={task: {"loss": loss, "target_scaling": False}},
        factory=ConfiguredDGT,
        graph_transform=transform,
        required_fields=ConfiguredDGT.required_batch_fields,
        representation=f"pyg204_dual_{encoding}_rings_{ring_limit}",
        source=f"DGT {config} + torch-geometric 2.0.4",
        source_files={**_FILES, config: _CONFIGS[config]},
        evidence="PINNED_COMPONENTS" if ambiguous else "PINNED_SOURCE_PRESET",
        objective=objective,
        batch_dependent=True,
        protocol_adaptations=tuple(notes),
    )


DGT_PROFILES = (
    _preset("BBBP", 128, 4, 16, 0.3, "gelu", 32, 4e-4, 100, decay=0.01),
    _preset("ESOL", 128, 6, 32, 0.5, "relu", 128, 5e-5, 300, loss="smooth_l1"),
    _preset(
        "Lipo",
        384,
        5,
        48,
        0.5,
        "gelu",
        24,
        5e-5,
        500,
        encoding="spd",
        distance=6,
        ring_limit=6,
        loss="mse",
    ),
    _preset(
        "ClinTox",
        128,
        3,
        32,
        0.2,
        "relu",
        16,
        0.0001,
        100,
        distance=6,
        steps=6,
        ring_limit=6,
    ),
    _preset(
        "SIDER",
        64,
        5,
        16,
        0.2,
        "relu",
        8,
        0.0001,
        100,
        encoding="spd",
        distance=12,
        ring_limit=0,
    ),
    _preset(
        "Tox21",
        128,
        5,
        16,
        0.5,
        "relu",
        32,
        0.0001,
        100,
        distance=6,
        steps=8,
        ring_limit=8,
    ),
    _preset(
        "FreeSolv",
        128,
        4,
        16,
        0.7,
        "gelu",
        65,
        5e-5,
        2000,
        distance=6,
        steps=6,
        ring_limit=6,
        loss="mse",
    ),
    _preset(
        "BACE",
        64,
        6,
        8,
        0.3,
        "relu",
        128,
        2e-5,
        100,
        encoding="spd",
        distance=6,
        steps=6,
        ring_limit=6,
    ),
    _preset("HIV", 128, 5, 16, 0.3, "relu", 16, 1e-5, 30, encoding="spd", warmup=5),
)
