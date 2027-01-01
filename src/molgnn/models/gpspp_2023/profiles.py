from ...method_profiles import MethodProfile
from ...objectives import ObjectiveDefinition
from .model import GPSPlusPlus
from .pcq_model import PCQGPS, NoisyFeatureObjective

_FILES = {
    "configs/GPS_PCQ_16gps_44M.yaml": "07deaf21002a7f7ba05098da09cf04cf336ab92b6cb310874e628b13625584a9",
    "model/gnn/layers.py": "be370a8ef56898a8a0d792d6b6a662da1348c295c1d6b172645e25eee361b6db",
    "model/gnn/embedding_layers.py": "5a6bdf3dd1597901e19eeb1d70e57a4e0ca94fc21e4d7a50028462d26b6ad6af",
    "model/gnn/aggregators.py": "9a74c4b15e928c1e707fa408b974bf03aee9c28be8663889547d00175f9b026a",
    "model/gnn/loss.py": "9531f32313b405bfa12458da9cd881d790329793da45417018f4e30c9e5218ec",
    "model/gnn/losses_and_metrics.py": "8049ab4d01f1790b1dfaf7cfde1cfbe398286be1a66c8169414fd9dda41f5f5f",
    "model/encoders/base_encoder.py": "b7c054d45dfa17f0854ae215ca49d638e5b26b83f8b28caa9b72065ef339bd87",
    "model/hybrid/layers.py": "a28fc58882a05818fb4c7bb09a833af20019dd73eb8de85f36e8c4da0be32835",
    "model/hybrid/model.py": "7f192c9ce3ca1859a39a131bc89c8c2f0846347751f2189241fd91d2abe723d2",
    "model/hybrid/utils.py": "4e3ce7a210cd8273d012fed51b9e68305cd02fbdf11235ea3f33550bb77ef476",
    "model/utils.py": "544a156de58b0505335226d85aa26ca49b811f02ca102ec25b5970e6dd65c78d",
    "data_utils/feature_generation/laplacian_features.py": "c90a99f6778af51635799e783e6c9218da7d8d87ddb0f2bfc9d92ec555e8e63b",
    "data_utils/feature_generation/random_walk_features.py": "13bf2fdbe6b3f46cc217465b8ac2b8b30b7d336ac01b5c3b28206535f624beb7",
    "data_utils/feature_generation/utils.py": "d13eb85a6f7136637a97513cfb4da5c62a556e738becd261954417f893d3b392",
    "data_utils/feature_generation/generic_features.py": "3f7417d90d935e73a01775473483db98ff408166fc7f8c830379ea3c57b6fe56",
    "data_utils/packed_batch_generator.py": "9951c54a8cb1378a1d83e64b9a4b3b2f9d65e6306bce327b59ea1e7db8b51913",
    "data_utils/pcq_dataset_28features.py": "1104867d3c5b8db5995dcafd787e32fe159664e73e563e08d3d4a21bb1bf2b9d",
    "data_utils/load_dataset.py": "3d22ad3d25333dbf54986953ed6b26927897854440d20cc62ec498f3dcd3d8eb",
    "data_utils/packing.py": "c4b20f193938886aa9860a5009ba3716834f2e2e274f6c2d089378709e1baa0b",
    "data_utils/utils.py": "772749208494321b9a61e3d0d268ba4cc0540c0a7ea6735ed600ed717a43f34a",
    "argparser.py": "fbfce16efeb7ca70180c3a65029f638038a5823bd2b8c8ff0d5ddd4b63e32685",
    "run_training.py": "7efb87f35f01b1ad7fb8186d5629507072860d1d00f3ea18228159d666785f79",
    "utils.py": "b95f9136e40ddac893089c5bb5093de392571a73e5c6b3f4671d53f9ea8bfee7",
    "xpu.py": "7f9bf486949b269b513449156d0426662a354475959f13a2da7cb35527e89f5e",
}

_TRAINING = {
    "epochs": 450,
    "batch_size": 900,
    "learning_rate": 0.0004,
    "weight_decay": 0.0,
    "patience": None,
    "optimizer": "adam",
    "max_grad_norm": 5.0,
    "grad_norm_scope": "parameter",
    "scheduler": "epoch_linear",
    "scheduler_parameters": {"warmup_epochs": 10, "period": 450},
}
_CORE = {
    "node_dim": 256,
    "edge_dim": 128,
    "global_dim": 64,
    "depth": 16,
    "num_heads": 32,
    "expansion": 4,
    "encoder_dropout": 0.18,
    "node_dropout": 0.3,
    "edge_dropout": 0.0035,
    "global_dropout": 0.35,
    "attention_dropout": 0.3,
    "max_stochastic_depth": 0.3,
}
_SOURCE = "ogb-lsc-pcqm4mv2/configs/GPS_PCQ_16gps_44M.yaml"
_REGRESSION = {"loss": "mae", "target_scaling": True}
_COMMON = (
    "torch_fp32_adam_instead_of_ipu_mixed_precision",
    "target_batch_900_unpacked",
    "train_only_property_scaling",
)

GPSPP_PROFILES = (
    MethodProfile(
        name="gpspp_2d_core",
        factory=GPSPlusPlus,
        source=_SOURCE,
        source_files=_FILES,
        representation="canonical_2d_spd_per_layer",
        graph_transform="gpspp_inputs",
        parameters={
            **_CORE,
            "decoder_hidden_dim": 256,
            "max_spd": 100,
            "ffn_dropout": 0.0,
        },
        training=_TRAINING,
        required_fields=GPSPlusPlus.required_batch_fields,
        tasks={
            "regression": _REGRESSION,
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            },
        },
        evidence="PINNED_COMPONENTS",
        protocol_adaptations=(
            *_COMMON,
            "canonical_multitask_core_without_augmented_features_or_auxiliary_losses",
        ),
    ),
    MethodProfile(
        name="gpspp_pcq_44m_isolated_v1",
        factory=PCQGPS,
        source=_SOURCE,
        source_files=_FILES,
        representation="pcq_11_3_lap7_walk16_geometry_train_only",
        graph_transform="gpspp_pcq",
        parameters={
            **_CORE,
            "encoder_dim": 32,
            "embedding_dim": 64,
            "kernels": 128,
            "gaussian_scale": 0.1,
            "gaussian_eps": 0.01,
            "noise_prob": 0.01,
        },
        training=_TRAINING,
        required_fields=PCQGPS.required_batch_fields,
        tasks={"regression": _REGRESSION},
        evidence="PINNED_COMPONENTS",
        target_execution="independent",
        observed_training_only=True,
        objective=ObjectiveDefinition(
            NoisyFeatureObjective.name, lambda _: NoisyFeatureObjective()
        ),
        protocol_adaptations=(
            *_COMMON,
            "shared_coordinates_only_in_training",
            "keep_graph_boundaries_when_spd_is_masked",
            "zero_missing_laplacian_frequencies",
            "keras_cpu_layer_norm_eps_1e-3",
            "resample_sign_and_graph_dropout_each_step",
            "skip_empty_bond_loss",
        ),
    ),
)
