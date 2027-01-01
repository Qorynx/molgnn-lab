"""Published release configuration shared by the two TensorFlow DimeNet variants."""

from ...method_profiles import MethodProfile
from ..base import BaseMolecularModel
from .release import ReleaseDimeNet

_FILES = {
    "config.yaml": "0f6fd9af2cbbf316be693ca66d6663c6946d2dab62e10d66a8fc42ab05553910",
    "config_pp.yaml": "d4d631ac1093de793f3ffaabb516149e3a59f00412c8c2e0b7d205b76f6f562f",
    "dimenet/model/dimenet.py": "f1b927135862591fe98ad8384d5cc7cb608135ee17323d7cb2cf0240517f3d9f",
    "dimenet/model/dimenet_pp.py": "85493625256ae02e8e449f6904ef91c5e7644f2b1f4cf75b23b4b3433bc3607e",
    "dimenet/training/trainer.py": "2a68ad618f914f26e3d7f20d40ebd587a9d98dff9ed86757f96e4b5fef41d64b",
    "dimenet/training/schedules.py": "49e6963f8d1c7c89cbcaf7f8667b0db9e2dcff97b2b6e791574f6141c1c66bdf",
    "dimenet/training/data_container.py": "9870f089bbe3558b3899a1f7d715c4e8057da29583ef8dcda778409f57c893aa",
    "dimenet/model/initializers.py": "41573d0c18d7563a61c447b4e1cbc5d24f248d83086c6bc3ff2154476dae763b",
    "dimenet/model/activations.py": "a65faf3e846a701d69c28e9f4a313f900930e72aff388342398bf26deed8a28b",
    "dimenet/model/layers/interaction_block.py": "44c5c7e5754740e6b03368ca154cd148a1333d6d871e3d8163ff3cec4d176604",
    "dimenet/model/layers/interaction_pp_block.py": "41a8b8033d46385c00fbb8f08503ac5ce062457ecd897a0b33c139ebddfc8477",
    "dimenet/model/layers/spherical_basis_layer.py": "b36519e936a528e9a87d0aa25430e387438d7952dedfa3e7e1c70c64d3bdfce9",
    "dimenet/model/layers/embedding_block.py": "7b5f690b7faf54e6ea42d2333431c0a5cb7058bf7abcca846a6b5b9ea704cb8c",
    "dimenet/model/layers/bessel_basis_layer.py": "fbedb867ecb4622ade4f41333671eb57226ee4c84fa34e890e5a9314db17da32",
    "dimenet/model/layers/envelope.py": "415e784a8eeee85f3cf541ec90385af060d3c18089de6563bf59e848f1db5598",
    "dimenet/model/layers/basis_utils.py": "59d6db6e38f166d374deee4f94a2a3e4e795b71732b77766db55adb8effb3da7",
    "dimenet/model/layers/output_block.py": "fa8f8f092dcf9dcf959d35dd8b34e9bf41634aa7b5fd57ddf39408e9dd4b5bec",
    "dimenet/model/layers/output_pp_block.py": "67b2afbd5264d4fa4cac582f941b20654e689973a38570d256ed1d47e659ea76",
    "dimenet/model/layers/residual_layer.py": "ba45e76cd977d103aa025bb1b93e28a80c74a2e61774e32eb2939f765e123741",
}


def release_profile(model: type[BaseMolecularModel], *, plus: bool) -> MethodProfile:
    model_id = "dimenet_pp" if plus else "dimenet"
    config = "config_pp.yaml" if plus else "config.yaml"
    variant = (
        {
            "basis_dim": 8,
            "output_dim": 256,
            "interaction_dim": 64,
            "readout": "sum",
            "cutoff": 5.0,
        }
        if plus
        else {"num_bilinear": 8}
    )
    return MethodProfile(
        name=f"{model_id}_tf2_qm9_v1",
        factory=model,
        parameters={
            "max_atomic_number": 94,
            "num_blocks": 4 if plus else 6,
            "hidden_dim": 128,
            "num_radial": 6,
            "num_spherical": 7,
            "num_before_skip": 1,
            "num_after_skip": 2,
            "num_dense_output": 3,
            "output_initializer": "glorot_orthogonal",
            **variant,
        },
        fixed_parameters=("max_atomic_number", "cutoff", "readout")
        if plus
        else ("max_atomic_number",),
        training={
            "optimizer": "adam",
            "optimizer_eps": 1e-7,
            "amsgrad": True,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "epochs": 3_000_000,
            "max_steps": 3_000_000,
            "patience": None,
            "batch_size": 32,
            "max_grad_norm": 10.0,
            "ema_decay": 0.999,
            "scheduler": "exponential",
            "scheduler_parameters": {
                "warmup_steps": 3000,
                "decay_rate": 0.01,
                "decay_steps": 4000000,
            },
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        graph_transform="dimenet_tf_inputs",
        representation=f"{model_id}_tf2_z95_radius5",
        required_fields=model.required_batch_fields,
        source=f"gasteigerjo/dimenet {config}, TensorFlow release with README known issues",
        source_files=_FILES,
        target_execution="independent",
        observed_training_only=True,
        protocol_adaptations=(
            "epoch_validation_with_release_update_cap",
            "pytorch_adam_bias_correction_epsilon_placement",
            "stable_spherical_bessel_evaluation",
            "supplied_targets_and_shared_geometry",
        ),
    )


DIMENET_PROFILE = release_profile(ReleaseDimeNet, plus=False)
