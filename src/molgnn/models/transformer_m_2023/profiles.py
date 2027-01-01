from ...method_profiles import MethodProfile
from ...objectives import LEGACY_OBJECTIVE, ObjectiveDefinition
from .source_model import JointPCQObjective, ReleasedTransformerM

_FILES = {
    "Transformer-M/modules/transformer_m_encoder.py": "06ad3fa747c80a2593165bbb7503527154b02e9b0fe052c62f5710e40d2a9dd3",
    "Transformer-M/modules/transformer_m_encoder_layer.py": "8d94b45a8fefcc38a0c7a0424a4ad23ae91ddf97d4f95c22d021ee4030616c44",
    "Transformer-M/modules/transformer_m_layers.py": "828d084e9f7c5063f339044e6ee398d92695bb13fcb44b47dbde2a078bbb2156",
    "Transformer-M/modules/multihead_attention.py": "9166c8685c2c1a1a1ab364b30cb892124b066bfc3d4b3a788c2ea79ecea0465f",
    "Transformer-M/modules/droppath.py": "1987e71aaf083288ea3b34af5fd2fb0739dc821b0f36a46667fc29ccc4b10d85",
    "Transformer-M/models/transformer_m.py": "758aae3717a6a8d9e4be4cb17befb032ab33ed8f7f834edef48626bbbaeb918f",
    "Transformer-M/data/wrapper.py": "d5477bff863023b7cd488ef5eb2e1a4835fccd9a52cad535cb5182d988b70b6a",
    "Transformer-M/data/collator.py": "8066429aed19e4ac115bd981b99ba6aa4e9dcc0f40769076c64d8ffd5125aa68",
    "Transformer-M/data/algos.pyx": "5d75b29af4c79c661b90fe2042734f52bd181141211d5c7fdf71c7dff74ac0d5",
    "Transformer-M/criterions/graph_prediction.py": "f08e4aa4c9fc2cbacd0f351b647c75284e2bf57de355e8160150c6e93213f4dc",
    "Transformer-M/data/pyg_datasets/qm9.py": "5dfbe30e6ff813e38093524f826cf6470c220f283f9d315d4ad68739d0eb557e",
    "Transformer-M/tasks/graph_prediction.py": "f57a00af71e6f8d176478e69ec67b9878c18e3fdf5c9c54e7eb66bcac3d6f10e",
    "fairseq/optim/lr_scheduler/polynomial_decay_schedule.py": "c43c563b3a0b902623abf35e0be84ff7ef29119c4be9bdaa7e43d883b2764506",
    "fairseq/trainer.py": "5fd0d38acbb43538431e80af54de089e149f84b8ffcfbd84016272eb89d108f1",
    "train.sh": "4000d76c879fd1883971f9304d356c77ef99cc4a7abbcc8933286bbbee43a560",
    "finetune_qm9.sh": "8ff3a871e9a34c617a4f32179abad4322e0f224216f46df4c80f9b4d01859c76",
    "Transformer-M/data/dataset.py": "c90eb49b0ab23e0e3daf57f6232e1ac2b8198dac5c490c42d017bc33dfca09b0",
    "Transformer-M/data/pyg_datasets/pyg_dataset.py": "a8790a6fcd7d61815c04bcd4a12489481c4d31f4e230341205574e9953f926a0",
}


def _profile(*, qm9: bool, pretrained: bool = False) -> MethodProfile:
    initialization = "pretrained" if pretrained else "scratch"
    name = f"qm9h_{initialization}_repair" if qm9 else "pcqm4mv2_joint"
    updates = 600000 if qm9 else 1500000
    parameters = {
        "width": 768,
        "ffn_dim": 768,
        "heads": 32,
        "layers": 12,
        "dropout": 0.0,
        "attention_dropout": 0.1,
        "activation_dropout": 0.1,
        "kernels": 128,
        "qm9": qm9,
        "initialization": initialization,
        "drop_path": 0.0 if qm9 else 0.1,
        "noise_scale": 0.0 if qm9 else 0.2,
        "mode_prob": [0.0, 0.0, 1.0] if qm9 else [0.2, 0.2, 0.6],
    }
    fixed = ["initialization", "qm9"]
    if qm9:
        fixed.extend(("noise_scale", "mode_prob"))
    if pretrained:
        fixed.extend(("width", "heads", "layers", "ffn_dim", "kernels"))
    return MethodProfile(
        name=f"transformer_m_{name}_v1",
        parameters=parameters,
        fixed_parameters=tuple(fixed),
        training={
            "optimizer": "adam",
            "learning_rate": 7e-5 if qm9 else 2e-4,
            "weight_decay": 0.0,
            "batch_size": 128 if qm9 else 256,
            "epochs": updates,
            "max_steps": updates,
            "patience": None,
            "max_grad_norm": 5.0,
            "scheduler": "polynomial",
            "scheduler_parameters": {
                "steps": updates,
                "warmup_steps": updates // 10,
                "power": 1.0,
                "end_lr": 1e-9,
            },
        },
        tasks={
            "regression": {"loss": "mse" if qm9 else "mae", "target_scaling": False}
        },
        target_execution="independent",
        observed_training_only=True,
        batch_dependent=True,
        factory=ReleasedTransformerM,
        required_fields=ReleasedTransformerM.required_batch_fields,
        graph_transform="transformer_m_qm9h" if qm9 else "transformer_m_pcq",
        representation="ogb_9_3_gaussian_3d"
        if qm9
        else "ogb_9_3_joint_floyd_zero_gaussian_3d",
        objective=LEGACY_OBJECTIVE
        if qm9
        else ObjectiveDefinition(JointPCQObjective.name, lambda _: JointPCQObjective()),
        source="lsj2408/Transformer-M " + ("finetune_qm9.sh" if qm9 else "train.sh"),
        source_files=_FILES,
        evidence="PINNED_COMPONENTS" if qm9 else "PINNED_SOURCE_PRESET",
        protocol_adaptations=(
            "shared_geometry",
            "single_process_batch",
            "reject_oversize_graphs",
            "all_zero_positions_skip_3d_per_batch",
            "qm9_undefined_atom_output_returned_as_none"
            if qm9
            else "clean_validation_without_denoising",
            "unverified_external_backbone_only" if pretrained else "scratch",
        ),
    )


TRANSFORMER_M_PROFILES = (
    _profile(qm9=False),
    _profile(qm9=True),
    _profile(qm9=True, pretrained=True),
)
