"""Fine-tuning examples from the KPGT base release."""

from ...method_profiles import MethodProfile
from ...objectives import masked_batch_mean
from .model import KPGT

_FILES = {
    "README.md": "1785b735c7f08f07777ce1264ab469845ffa530d3040b26cf1c173085aeb0c62",
    "environment.yml": "dbe61e9f5a68175b5c02676d31757a5364dc7a711d0b31e8dad8e769e4e5de8e",
    "scripts/finetune.py": "c4596fb8f2f625cbe9fc2e90ca1b599ac437c31bf24ae49c2dab5e0c000aa548",
    "scripts/train_kpgt.py": "6d24eac76be1d9f87d07bd878066c4553eb88d96cee51fcb03bbf47d99e9f966",
    "scripts/preprocess_downstream_dataset.py": "1ece395dda54ad467dde6dc471bc2634a16bb2bdd91973185a6789627b4b0aee",
    "src/model_config.py": "89bb0aa017ef70e2db1ff01e95ac7599c12b6f2e94a464bde8fe47aec51a90ea",
    "src/model/light.py": "19f22b392c5005679f55b1bd4f3ba659bd4b6cb1d94cfa79fddfcec887459f46",
    "src/data/featurizer.py": "ff3e5e8cfc27624052a236d0f63a2e46be2eadf7fa9f08a787d8a79bce10ba8a",
    "src/data/collator.py": "562da9ad565031b2e5d74712dae03bfc56831c65691886fce6b2ad928dc1b6a4",
    "src/data/finetune_dataset.py": "954c9440d86c962320fbe006fc4c5986b3affffb9ae670dbd71d8c6fa8c7a931",
    "src/data/descriptors/rdNormalizedDescriptors.py": "7a2a79c46f7d8a86a041d8e97850addd6c8e88f15465202b84c837e58fd88fe0",
    "src/data/descriptors/dists.py": "bb407ab334f510df0579305e28ac0553c057292c8653febc012bec050dc5382c",
    "src/data/descriptors/rdDescriptors.py": "b09d2c4da537ddb50d0083c5076e079230bed9e2d9c738fa1aa52da1c566b89e",
    "src/data/descriptors/DescriptorGenerator.py": "c05c3199b7c44d44f66a5ce04238419d647690852191dc249adaee59362b4355",
    "src/trainer/finetune_trainer.py": "221a6c56ae972d7f1f74709fb7d7f78c85ba4bb99fe287daa796a632e7c45824",
    "src/trainer/pretrain_trainer.py": "a3a59afab312f3afa1ac5cb0965a10219ce0df8eaf34c1848d27be0115e9906b",
}

_BASE_SHA256 = "8811c117cfedddff5ef2a512290d1a7a73d3d9560773860bc3b06942c597d15d"


def _base_model(
    num_targets: int,
    *,
    initialization: str = "scratch",
    pretrained_checkpoint: str | None = None,
    **parameters,
) -> KPGT:
    if (initialization == "pretrained") != (pretrained_checkpoint is not None):
        raise ValueError("Supply a KPGT base checkpoint for transfer")
    return KPGT(
        num_targets=num_targets,
        pretrained_checkpoint=pretrained_checkpoint,
        **parameters,
    )


def _profile(classification: bool) -> MethodProfile:
    example = "bace" if classification else "freesolv"
    kind = "binary_classification" if classification else "regression"
    params = {
        "initialization": "pretrained",
        "d_node_feats": 137,
        "d_edge_feats": 14,
        "d_fp_feats": 512,
        "d_md_feats": 200,
        "d_g_feats": 768,
        "d_hpath_ratio": 12,
        "path_length": 5,
        "n_mol_layers": 12,
        "n_heads": 12,
        "n_ffn_dense_layers": 2,
        "input_drop": 0.0,
        "attn_drop": 0.0,
        "feat_drop": 0.0,
        "predictor_hidden_dim": 256,
        "predictor_num_layers": 2,
        "predictor_dropout": 0.0,
    }
    return MethodProfile(
        name=f"kpgt_base_{example}_v1",
        source="lihan97/KPGT 47dc1646c70b2138a157de481d24a1ac35d174cd README + scripts/finetune.py",
        source_files=_FILES,
        factory=_base_model,
        parameters=params,
        fixed_parameters=tuple(
            key
            for key in params
            if not key.startswith("predictor_") and not key.endswith("_drop")
        ),
        required_fields=KPGT.required_batch_fields,
        representation="kpgt_137_14_rdk512_normalized200",
        graph_transform="kpgt_light",
        checkpoint_hashes={"kpgt_base": _BASE_SHA256},
        tasks={
            kind: {
                "loss": "bce_with_logits" if classification else "mse",
                "target_scaling": not classification,
            }
        },
        objective=masked_batch_mean("kpgt_masked_batch_mean_v1"),
        training={
            "optimizer": "adamw_raw_eps",
            "optimizer_eps": 1e-6,
            "learning_rate": 3e-5,
            "weight_decay": 0.0,
            "batch_size": 32,
            "drop_last": True,
            "epochs": 50,
            "patience": 20,
            "max_grad_norm": 5.0,
            "scheduler": "polynomial",
            "scheduler_parameters": {
                "warmup_ratio": 0.1,
                "initial_step": 1,
                "end_lr": 1e-9,
            },
        },
        protocol_adaptations=(
            "call_forward_tune_without_unsupported_perturb_argument",
            "shared_validation_and_test_after_selection",
            "rdkit_2021_09_2_fragment_rules_and_scipy_1_7_3_ncf_truncation",
            "transformers_version_UNKNOWN",
        ),
    )


KPGT_PROFILES = (_profile(True), _profile(False))
