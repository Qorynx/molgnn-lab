"""MXMNet molecular-property branch from the released main.py."""

from ...method_profiles import MethodProfile
from .model import MXMNet2020

_FILES = {
    "main.py": "2918d17392b2edab3a5856b025aaa9ff250366843676a5e6692d74de56c1b411",
    "model.py": "360c9efab14f5a31d21812154070021aa878a928b8d1655f1fdd4bcf03fd8f4c",
    "layers.py": "75ab7ad3521842c08bccca85618fbe14cc816f9dee0f7b591d388e975e59121e",
    "qm9_dataset.py": "cc10569d68963bf57f7115a8879c4972bd2b91941dc3ffc9e89efc1bf690d4f9",
    "utils.py": "cdcbe6d2a3c0e3faed245144e1b135b8c8e005918d976a88e0b0535dfc668904",
    "README.md": "28218cfa91628f2cca7edfcd944bc4a7789648bc71bebb67e9017194d72118f0",
}


class ReleasedMXMNet(MXMNet2020):
    release_graph = True
    elements = (1, 6, 7, 8, 9)


class ExtendedMXMNet(MXMNet2020):
    release_graph = True


def _profile(native: bool) -> MethodProfile:
    return MethodProfile(
        name="mxmnet_qm9_v1" if native else "mxmnet_extended_v1",
        parameters={
            "hidden_dim": 128,
            "num_layers": 6,
            "num_radial": 16,
            "num_spherical": 7,
            "spherical_num_radial": 6,
            "envelope_exponent": 5,
            "max_atomic_number": 9 if native else 118,
        },
        factory=ReleasedMXMNet if native else ExtendedMXMNet,
        fixed_parameters=("max_atomic_number",),
        graph_transform="mxmnet_release_inputs",
        required_fields=MXMNet2020.required_batch_fields,
        representation="mxmnet_qm9_five_elements"
        if native
        else "mxmnet_atomic_number_118",
        training={
            "optimizer": "adam",
            "learning_rate": 0.0001,
            "weight_decay": 0.0,
            "max_grad_norm": 1000.0,
            "scheduler": "fractional_exponential",
            "scheduler_parameters": {"gamma": 0.9961697},
            "epochs": 900,
            "batch_size": 128,
            "ema_decay": 0.999,
            "patience": None,
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        target_execution="independent" if native else "joint",
        observed_training_only=native,
        source="MXMNet/main.py default QM9 BS=128, global radius 5, utils.py and qm9_dataset.py",
        source_files=_FILES,
        evidence="PINNED_SOURCE_PRESET" if native else "PINNED_COMPONENTS",
        protocol_adaptations=(
            "stable_spherical_bessel_and_explicit_xyz_axis",
            "shared_geometries_and_supplied_targets",
            "nearest_neighbors_when_more_than_500_including_self",
            "warmup_dependency_commit_unknown",
            *(("expanded_element_table_and_joint_output",) if not native else ()),
        ),
    )


MXMNET_PROFILES = (_profile(True), _profile(False))
