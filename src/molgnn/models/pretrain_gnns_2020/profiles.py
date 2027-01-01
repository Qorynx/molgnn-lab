"""Hu et al. classification recipe with the released three-tag GIN schema."""

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...transforms.source_categories import simple_gin_categories
from ..gin_finetuning import BINARY_TASK, OBSERVED_BCE, adam_finetuning
from .layers import OFFICIAL_CHIRALITY_TAG
from .model import PretrainGNNs

_FILES = {
    "chem/finetune.py": "c7ffa89c2882b91dcf2f9e1112bcf521baeed239aee72a91de6554d4c525850e",
    "chem/model.py": "b7bb6f0caef37f5cd5e2dfb4bee18763195bf71aca30ddab754165de4cb225ee",
    "chem/loader.py": "874191cef695c61f9d009573bf2c0245218c2a08b46d29c06f511db3f334de58",
    "chem/pretrain_contextpred.py": "6a8016c94ea299c9b754fc31fb0e0042463ad1f819eaf6c894a617bbdf298551",
    "chem/pretrain_masking.py": "344619dedf73714a351e5e9cf177a1898cb83b9512cd63ddbacb23310493a5ab",
    "chem/pretrain_supervised.py": "59873724c0264c309fe016b7068d6e59becda013429c0fbd63c6d778cd3dd2a6",
    "chem/util.py": "0019cc1ed6de91afaf3f55239568b8cd457f4e276ac2d1a9ca064205ea0abc1e",
}


def add_pretrain_gnns_native(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.pretrain_gnns_atom_attr, result.pretrain_gnns_bond_attr = (
        simple_gin_categories(data)
    )
    return result


class SourcePretrainGNNs(PretrainGNNs):
    chirality_vocab = OFFICIAL_CHIRALITY_TAG


PRETRAIN_GNNS_PROFILE = MethodProfile(
    name="pretrain_gnns_chem_gin_v1",
    factory=SourcePretrainGNNs,
    parameters={
        "num_layer": 5,
        "emb_dim": 300,
        "JK": "last",
        "drop_ratio": 0.5,
        "graph_pooling": "mean",
        "pretrained_variant": "none",
    },
    fixed_parameters=("JK", "graph_pooling"),
    training=adam_finetuning(32),
    graph_transform="pretrain_gnns_native",
    representation="simple_gin_3_tag",
    required_fields=PretrainGNNs.required_batch_fields,
    source="pretrain-gnns/chem/finetune.py, model.py and released model_gin encoders",
    source_files=_FILES,
    checkpoint_hashes={
        "contextpred": "9538cef4c19ea734be8490a8eda8e17f9cb5df76a77ef069c6a8d5f5b8195564",
        "masking": "77dd7f4eeeb16200be1d001411972d0edb04bd406023ca8ab4eaa18f772aa9e4",
        "supervised": "e4ebd9fecfab674966d7c67125b028c55a4e423fba3db4e6ecb18e027f17b080",
        "supervised_masking": "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1",
        "molebert_distributed_encoder": "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1",
        "supervised_contextpred": "107197f159e9a26ed9a026b655560ac341d2d7ddec4a8d2540e83c9f87e256ac",
    },
    tasks=BINARY_TASK,
    objective=OBSERVED_BCE,
    protocol_adaptations=(
        "singleton_node_batchnorm_uses_running_statistics",
        "supervised_masking_identical_to_molebert_distribution_lineage_UNKNOWN",
    ),
)
