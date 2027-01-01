"""Graph-level EQGAT as constructed inside the actual LBA run loop."""

from ...method_profiles import MethodProfile
from .model import EQGAT


class LBAEQGAT(EQGAT):
    atom3d = True


EQGAT_PROFILE = MethodProfile(
    name="eqgat_lba_v1",
    source="Bayer-Group/eqgat experiments/lba/train.py base_eqgat (use_norm=False)",
    source_files={
        "eqgat/convs/eqgat.py": "e96f2f310a74e2b4c04cde54facdbf52041b3a3e3fcccd0ca4a473bd37d16b0d",
        "eqgat/models/eqgat.py": "ef4feb15f723656bfdc64e6cc457d7b8414cc380bc8b2d31ff1e4f2df85d7a6c",
        "eqgat/modules.py": "1755adade13bb82e4a45fd245e1152c63c6c97681ee12afeb6ce1c42658dbaa9",
        "experiments/lba/data.py": "d642f1eaed143d8e6ec863062570e1e9ce7463e9b4ae1096aab9cd1c62a845a5",
        "experiments/lba/train.py": "b4643976c96537d0ddd7d20119a4619cbbce4aeeae3e4dc0cdc3ed858fee231e",
        "experiments/lba/README.md": "bd323863e743402226a8c9a7b2b0f0766081a5d2566cc0596a18fc1eb7521f66",
        "experiments/model.py": "ed7b6c9a3a75f4353061387e14f9e87c5ec69904e8707635b85ba94270621c1e",
        "experiments/utils.py": "1ba6d1fb5e081d0aa499cbfbf67f129a8811835bb6e7f51cbe8ca04ebcc76c3b",
    },
    factory=LBAEQGAT,
    dataset_sources=("csv_smiles", "qm9", "pdbbind_complex"),
    required_fields=LBAEQGAT.required_batch_fields,
    graph_transform="eqgat_atom3d",
    representation="atom3d_elements9_bessel32_cross_feature_attention_no_norm",
    parameters={
        "scalar_dim": 100,
        "vector_dim": 16,
        "depth": 3,
        "num_radial": 32,
        "vector_aggr": "mean",
        "graph_pooling": "mean",
        "dropout": 0.0,
        "max_atomic_number": 118,
    },
    fixed_parameters=("max_atomic_number",),
    target_execution="independent",
    observed_training_only=True,
    training={
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "epochs": 20,
        "batch_size": 16,
        "max_grad_norm": 10.0,
        "patience": None,
        "scheduler": "plateau",
        "scheduler_parameters": {"factor": 0.75, "patience": 10, "min_lr": 1e-7},
    },
    tasks={"regression": {"loss": "mse", "target_scaling": False}},
    protocol_adaptations=(
        "shared_coordinates_instead_of_lba_pocket_plus_ligand",
        "reject_over_32_neighbors",
        "same_initialization_distributions_different_reset_order",
    ),
)
