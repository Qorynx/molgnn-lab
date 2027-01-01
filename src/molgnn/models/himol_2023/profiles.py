"""HiMol finetuning. Use the released hierarchy and ELU between GIN layers."""

from collections.abc import Mapping

from torch import Tensor
from torch.nn import functional as F
from torch_geometric.data import Batch

from ...method_profiles import MethodProfile
from ...objectives import ObjectiveDefinition
from ..gin_finetuning import BINARY_TASK, OBSERVED_BCE, adam_finetuning
from ..task_reductions import SumPerMolecule
from .layers import HiMolEncoder
from .model import HiMol

_FILES = {
    "finetune/model.py": "047a65864bbf59cd8a58d300394d5fe2e2855aca2634d5eab36ae742ae31c13a",
    "finetune/chemutils.py": "8bc2180e66026070e8f906a9aff5210cd0a6d2581b628698251f6445499b8c60",
    "finetune/loader.py": "00fc780e2dc35e10b773db05a7c54451182f0ad2354805ef7ec2093a28a8f452",
    "finetune/finetune.py": "912f5f9bee8e71b48abc6f3ba3f16e58889942d06e2e198399f2b807c951e5dd",
    "finetune/optimization.py": "4b549addaeef8494845b465eb8638b5a011ab713b6c632d8892f9286fb6429d4",
    "gnn_model.py": "a96df6a456ccfa55aa14bc8f8f251a1f40f1337c86b995832a00b19e3effaa33",
    "data_utils.py": "401513951eb71b37d2612f53368cea990d27af3d482a4a99fb5f8ba2d3bb2f6b",
    "pretrain.py": "0845f20b3c5e4869a0d166323d529c5558fb7de9ecd01694ff6a23cf11acbaca",
    "decoder.py": "ad225297782dfcb22ccc501539e6621ca9950cb7b97c40e42b85c6a25806189d",
    "chemutils.py": "8bc2180e66026070e8f906a9aff5210cd0a6d2581b628698251f6445499b8c60",
}


class FinetuneEncoder(HiMolEncoder):
    activation = staticmethod(F.elu)


class DirectedHiMol(HiMol):
    encoder_class = FinetuneEncoder
    hierarchy_profile = "source_directed"
    required_batch_fields = (*HiMol.required_batch_fields, "himol_pretraining")

    def encode_nodes(self, batch: Batch) -> Tensor:
        stage = getattr(batch, "himol_pretraining", None)
        if stage is None or stage.shape != (batch.num_graphs,) or stage.any():
            raise ValueError(
                "HiMol finetuning requires its directed finetune hierarchy"
            )
        return super().encode_nodes(batch)


def _regression(_support: Mapping[str, object]) -> SumPerMolecule:
    return SumPerMolecule()


def _profile(name: str, loss: str | None = None) -> MethodProfile:
    regression = ObjectiveDefinition(SumPerMolecule.name, _regression)
    return MethodProfile(
        name=f"himol_{name}_v1",
        factory=DirectedHiMol,
        parameters={
            "num_layer": 5,
            "emb_dim": 512,
            "JK": "last",
            "drop_ratio": 0.5,
            "pretrained_variant": "none",
        },
        fixed_parameters=("JK",),
        training=adam_finetuning(32),
        graph_transform="himol_directed",
        required_fields=DirectedHiMol.required_batch_fields,
        representation="himol_directed_finetune",
        source="HiMol/finetune/finetune.py GIN with trainable encoder and graph-token readout",
        source_files=_FILES,
        tasks=BINARY_TASK
        if loss is None
        else {"regression": {"loss": loss, "target_scaling": False}},
        objective=OBSERVED_BCE if loss is None else regression,
        protocol_adaptations=(
            "scratch_unless_encoder_provided",
            "shared_final_batch_including_freesolv",
            "masked_missing_targets",
        ),
    )


HIMOL_PROFILES = (
    _profile("classification"),
    _profile("esol", "mse"),
    _profile("qm", "mae"),
)
