"""Finetune the source three-tag GIN, with explicit checkpoint provenance."""

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...transforms.source_categories import simple_gin_categories
from ..gin_finetuning import BINARY_TASK, OBSERVED_BCE, adam_finetuning
from .model import MoleBERT, SourceMoleBERTEncoder

_FILES = {
    "vqvae.py": "2d8c21eb4ed38766c942c243e02f6386ca99b1df8bc1b29dc1acc39c22ab0637",
    "pretrain.py": "fb297895973c4153c885bbf1174035da6319fe09de5f287219af7a266b4266e6",
    "model.py": "d8150f751532dcb4e6bd25cc5571f23d0eb16141016ce49629c2c5036a22f140",
    "loader.py": "e3bfb72d61ed47793ec741323c7d1677876d7f1ebf99fff29b04c6e834e8a394",
    "dataloader.py": "493797f99c8ae36b7e4a458e19ea4ec98d29859fa7f72653862d4976b700949b",
    "batch.py": "df61fe9019cac3d388dc155b5144960359e8ba5344ee8d8a6841cacab923397d",
    "util.py": "c7f2a99910dd6cc74040e3a14b1a7d8d9bbcbf0650b3f794cc725d812047189a",
    "finetune.py": "fb273975cef5511ea67c6aff6c96c2c2a38f64a3fc039487177950b353bca947",
}
DISTRIBUTED_ENCODER = "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1"


def add_molebert_native(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.molebert_atom_attr, result.molebert_bond_attr = simple_gin_categories(data)
    return result


class SourceMoleBERT(MoleBERT):
    encoder_class = SourceMoleBERTEncoder


MOLEBERT_PROFILE = MethodProfile(
    name="molebert_gin_finetune_v1",
    factory=SourceMoleBERT,
    parameters={
        "hidden_dim": 300,
        "num_layers": 5,
        "jk": "last",
        "dropout": 0.5,
        "pooling": "mean",
    },
    fixed_parameters=("jk", "pooling"),
    training=adam_finetuning(32),
    graph_transform="molebert_native",
    representation="simple_gin_3_tag",
    required_fields=MoleBERT.required_batch_fields,
    source="Mole-BERT/finetune.py and model.py, default input_model_file=None",
    source_files=_FILES,
    checkpoint_hashes={
        "molebert_distributed_encoder": DISTRIBUTED_ENCODER,
        "pretrain_gnns_supervised_masking": DISTRIBUTED_ENCODER,
    },
    tasks=BINARY_TASK,
    objective=OBSERVED_BCE,
    protocol_adaptations=(
        "distributed_encoder_identical_to_pretrain_gnns_supervised_masking_lineage_UNKNOWN",
    ),
)
