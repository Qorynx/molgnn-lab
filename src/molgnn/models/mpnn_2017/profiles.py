"""Tied matrix messages, bias-free GRU and the released gated graph output."""

import math

from torch import nn

from ...method_profiles import MethodProfile
from .model import MPNN, MPNNDistanceBins3D

_FILES = {
    "mpnn.py": "7777833495369bbefd60f07088dad47046ec3065f676382b334959cd958e6a71",
    "README": "ec186f8bafc83b71bf5a864409f1491a8ccb3d8dd5c6af685f43f6751d79a852",
    "graph_util.py": "495580fcdf096c927d5db36a2121b3811824684e99579ac1f29e1b84176007c8",
    "set2vec.py": "6f3e0603c532cf9e373137f97f9e574038c4909632d3976fecaa388073cb985d",
}


def _tf_glorot(model: MPNN) -> None:
    # TensorFlow get_variable interprets [relations, H, H] as a receptive field
    # of size relations. torch.nn.init.xavier_uniform_ assumes [out, in, ...].
    for parameter in model.parameters():
        if parameter.ndim == 2:
            nn.init.xavier_uniform_(parameter)
        else:
            fan = (
                parameter.size(0)
                if parameter.ndim == 1
                else parameter.size(0) * parameter.size(1)
            )
            bound = math.sqrt(3 / fan)
            nn.init.uniform_(parameter, -bound, bound)


class TypedGGNN(MPNN):
    required_batch_fields = ("mpnn_qm9_x", *MPNN.required_batch_fields[1:])

    def __init__(self, num_targets: int, **parameters: object) -> None:
        super().__init__(atom_dim=13, num_targets=num_targets, **parameters)
        _tf_glorot(self)


class DistanceBinGGNN(MPNNDistanceBins3D):
    required_batch_fields = (
        "mpnn_qm9_x",
        *MPNNDistanceBins3D.required_batch_fields[1:],
    )

    def __init__(self, num_targets: int, **parameters: object) -> None:
        super().__init__(atom_dim=13, num_targets=num_targets, **parameters)
        _tf_glorot(self)


def _profile(distance: bool) -> MethodProfile:
    model = DistanceBinGGNN if distance else TypedGGNN
    return MethodProfile(
        name="typed_ggnn_distance_bins_gated_v1" if distance else "typed_ggnn_gated_v1",
        factory=model,
        parameters={
            "hidden_dim": 50,
            "num_message_passing_steps": 6,
            "readout_hidden_dim": 200,
            "readout_num_hidden_layers": 1,
            "dropout": 0.0,
            **({} if distance else {"num_edge_types": 4}),
        },
        fixed_parameters=() if distance else ("num_edge_types",),
        training={
            "batch_size": 20,
            "optimizer": "adam",
            "learning_rate": 0.00013,
            "weight_decay": 0.0,
            "scheduler": "step",
            "scheduler_parameters": {"step_size": 500000, "gamma": 0.5},
            "max_grad_norm": 4.0,
            "epochs": 540,
            "max_steps": 3000000,
            "patience": None,
        },
        tasks={"regression": {"loss": "mse", "target_scaling": True}},
        representation="gilmer_13_distance_bins" if distance else "gilmer_13_bonds",
        graph_transform="mpnn_qm9_distance_bins" if distance else "mpnn_qm9_bonds",
        required_fields=model.required_batch_fields,
        source="brain-research/mpnn default_hparams + Neural Message Passing for Quantum Chemistry Table 10.1",
        source_files=_FILES,
        target_execution="independent",
        observed_training_only=True,
        evidence="PINNED_COMPONENTS",
        protocol_adaptations=(
            "paper_atom_table_rdkit_basefeatures_donor_acceptor_and_hydrogen_count",
            "reader_and_trainer_unreleased_decay_every_as_staircase_zero_weight_decay",
            *(
                ("paper_bins_right_closed_ties_and_shared_geometry",)
                if distance
                else ()
            ),
        ),
    )


MPNN_BOND_PROFILE = _profile(False)
MPNN_DISTANCE_PROFILE = _profile(True)
