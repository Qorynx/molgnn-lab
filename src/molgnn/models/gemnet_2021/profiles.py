"""GemNet scalar energy adaptation of the joint COLL training recipe."""

from ...method_profiles import MethodProfile
from .source_model import SourceGemNetQ, SourceGemNetT

_FILES = {
    "config.yaml": "ed679c32b27387dbaade259fd0cdb2b4f78a95d115570dee451f70becb417e0e",
    "train_seml.py": "71db734844a7c43fd4973a9031e426c1f0f9c962a0e94fdfa1643790c1c98fbd",
    "fit_scaling.py": "01e9b964341f228fb3bd5c4442a53f3c082b86d09b37f3042a7c5981e42efac2",
    "scaling_factors.json": "fd33ba4ccd8d8ccbb77f18058e1bb9bb366790bc2e48c97d8b38d4090dfcc737",
    "gemnet/training/data_container.py": "b0955235b45df6c0346c0ade19d97489ce54bdac34ad74a09bd37698bb62071f",
    "gemnet/training/trainer.py": "6ee5abfd66c813dfaa2a8b649235936989559abaa608381078239973921203e1",
    "gemnet/training/ema_decay.py": "a34ad1b1077feb06f6c27f7d024f5b409eef601b40567c7aafeece95f2fcb2e5",
    "gemnet/training/schedules.py": "8b15b57c5545d29f26a74c4bd7db92d48f5c086a8577c54a7dda1d2c920c6642",
    "gemnet/model/gemnet.py": "3b0a155e0669bcc2b21738f660c577ee01c249b400e0e6e610961ef080a7ea35",
    "gemnet/model/initializers.py": "223d1263f95233a0c102c928e8c918e5a5dba4b23e104f7360a8703c498667bd",
    "gemnet/model/layers/atom_update_block.py": "bb09ec431b4dd6578980a326c1ddc1cc79af2d3131950a5a137e8926083c9b89",
    "gemnet/model/layers/base_layers.py": "1e7d3a42d170792f4f1d4758c2e389c4355284a57a8d68e8f6e963963c534a07",
    "gemnet/model/layers/basis_layers.py": "392f5757917113565f75421672c2af3e8f2b7b78071f01d8434423395e36a681",
    "gemnet/model/layers/basis_utils.py": "68813b36b2a9e4a0678375441ad95446ec77726d40f75d9d3bcf184cf1dfa2de",
    "gemnet/model/layers/efficient.py": "9d975e70364734b2d544f73ac42a6684766509b80d8e9dafaaf9a09dc830427f",
    "gemnet/model/layers/embedding_block.py": "47b55835c1763e8b8bddda853a285835dad2109e13e5b098cbe65abd744ac8bc",
    "gemnet/model/layers/envelope.py": "aaeede1175b1e1ef39cf4c80ed65ca12c8a44176e88fb2c58878d191de7d11be",
    "gemnet/model/layers/interaction_block.py": "0a3a21ad4fa0a99ee2d278a8266a7078328824b9ebb2ff2207b905620660bd66",
    "gemnet/model/layers/scaling.py": "3f6f2c073794a844713761b69963afca0d09ca1ef85d56d02bb3d388dd42ab36",
    "pretrained/GemNet-Q/model.pth": "d51e00af18cf9dd0097f0bc251386fdd539cfe82fdeb2790d0a0f9a241f169cd",
    "pretrained/GemNet-T/model.pth": "5611f97323161bb0bee9f2994e28e869c9890895f9fb5a0810c5f24339346a1d",
    "pretrained/GemNet-T/model_kwargs.json": "7487c6f7614e8d3be72ec8f634c6da74e89534eede9465e94cf736d2b28e00eb",
    "pretrained/GemNet-Q/model_kwargs.json": "b368288ef8b062dfd1dbd51f8fbfc94d5e0bb225165595642cf6fbdf53906381",
    "pretrained/scaling_factors.json": "d8ab9312b95e8edfe1db7ef1807e55d05fb4d543c9f7fa1ae156c941941a8795",
}


def _profile(variant: str) -> MethodProfile:
    factory = SourceGemNetT if variant == "t" else SourceGemNetQ
    return MethodProfile(
        name=f"gemnet_{variant}_pytorch_energy_v1",
        source=f"gemnet_pytorch/config.yaml, pretrained/GemNet-{variant.upper()}/model_kwargs.json",
        source_files=_FILES,
        factory=factory,
        graph_transform=f"gemnet_{variant}_inputs",
        required_fields=factory.required_batch_fields,
        representation=f"gemnet_{variant}_pytorch_extensive_analytic_force",
        parameters={
            "num_spherical": 7,
            "num_radial": 6,
            "num_blocks": 4,
            "emb_size_atom": 128,
            "emb_size_edge": 128,
            "emb_size_trip": 64,
            "emb_size_quad": 32,
            "emb_size_rbf": 16,
            "emb_size_cbf": 16,
            "emb_size_sbf": 32,
            "emb_size_bil_trip": 64,
            "emb_size_bil_quad": 32,
            "num_before_skip": 1,
            "num_after_skip": 1,
            "num_concat": 1,
            "num_atom": 2,
            "cutoff": 5.0,
            "int_cutoff": 10.0,
            "envelope_exponent": 5,
        },
        fixed_parameters=("cutoff", "int_cutoff", "envelope_exponent"),
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        training={
            "optimizer": "adamw",
            "amsgrad": True,
            "learning_rate": 0.001,
            "optimizer_eps": 1e-7,
            "weight_decay": 0.000002,
            "scheduler": "exponential_plateau",
            "scheduler_parameters": {
                "decay_steps": 4500000,
                "decay_rate": 0.01,
                "warmup_steps": 3750,
                "factor": 0.5,
                "patience": 5,
                "cooldown": 5,
                "min_lr": 0.0,
            },
            "ema_decay": 0.999,
            "max_grad_norm": 10.0,
            "batch_size": 32,
            "max_steps": 1500000,
            "epochs": 1500000,
            "patience": 5,
        },
        target_execution="independent",
        observed_training_only=True,
        evidence="PINNED_COMPONENTS",
        protocol_adaptations=(
            "shared_geometry",
            "scalar_energy_mae_without_coll_force_labels",
            "train_first_25_batches_instead_of_validation_scaling",
            "epoch_validation_instead_of_every_7500_steps",
            "shared_validation_loss_for_scheduler",
            "stable_spherical_bessel_recurrence",
            "source_supervised_weights_for_parity_only",
        ),
    )


GEMNET_T_PROFILE = _profile("t")
GEMNET_Q_PROFILE = _profile("q")
