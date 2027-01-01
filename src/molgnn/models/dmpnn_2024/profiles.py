"""Executable CLI presets from the supplied Chemprop 2.2.3 snapshot."""

from ...method_profiles import MethodProfile

_SOURCE_FILES = {
    "chemprop/nn/metrics.py": "a0e90a624223cf5dfde1f09588c5a7ea560a2cec6a106948c8253ebded924d3a",
    "chemprop/nn/predictors.py": "a558e67a7eaa2a9701ffa4506efe0447cf28089f8c3add15827a8446c597d938",
    "chemprop/data/datasets.py": "fbe42d5ccdd8c813cdc2528885e01e86d1986d10c857c388f28f758fa74ad6b7",
    "chemprop/nn/agg.py": "ca9025b3a1292790a170d4c1bd889d78a9b51a50df6a4f7d693b660a11a66edd",
    "chemprop/nn/message_passing/proto.py": "52db1d61478fbfcebeb51a57b5897b979218519e0703790cf05f0168dacf0952",
    "chemprop/featurizers/base.py": "cb3558c62fc3636038eba9082d26ae616c23305a4f30caceb362c0b84955b580",
    "chemprop/cli/train.py": "86edfce645fd664544b333032ffcac19dcacb9f63f989a76aa9a8689f2c68ed5",
    "chemprop/cli/common.py": "c86163569bc79539a814baf2b8f5a0d50f742cdb12ad058f3744458b9d87c807",
    "chemprop/featurizers/atom.py": "1e75b5006b19882592bbb2070119421500098f8b6cd833c13596b36b32b14610",
    "chemprop/featurizers/bond.py": "8befd5ea46123b077ead6b4dcacfe36a934b6b68169b37ecd7fd4dd87581fb66",
    "chemprop/nn/message_passing/base.py": "57b911ae87af933d51d1dd22bb3a52ecc40e68e13bc59c30ccbcd7db3d4bce1c",
    "chemprop/nn/message_passing/mixins.py": "3e287bbea70db2c872e0fd0f416e86243ee28c954358df60c253f5735aa5fb9b",
    "chemprop/nn/ffn.py": "fcc9f4a992b7ea7066cfdf0514a336aa6dcf5135de702a01880f64b051b3643e",
    "chemprop/models/model.py": "15b526c28806f67b29152c02f34f2bc4a261890e815c55540005608ffa3b0fc7",
    "chemprop/schedulers.py": "dd14f2941b7c567866e62a98d11be7986078710a9c9fc153ed88e0c496f0db17",
}

DMPNN_PROFILES = tuple(
    MethodProfile(
        name=f"chemprop_2_2_3_{version}",
        fixed_parameters=("feature_profile",),
        parameters={
            "feature_profile": version,
            "hidden_dim": 300,
            "depth": 3,
            "dropout": 0.0,
            "bias": False,
            "aggregation": "norm",
            "aggregation_norm": 100.0,
            "ffn_hidden_dim": 300,
            "ffn_num_hidden_layers": 1,
            "batch_norm": False,
        },
        training={
            "optimizer": "adam",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "batch_size": 64,
            "epochs": 50,
            "patience": None,
            "scheduler": "noam",
            "scheduler_parameters": {
                "warmup_epochs": 2,
                "max_lr": 1e-3,
                "final_lr": 1e-4,
            },
        },
        representation=f"chemprop_2_2_3_{version}",
        graph_transform=f"chemprop_{version}_inputs",
        required_fields=(
            "dmpnn_x",
            "dmpnn_edge_attr",
            "edge_index",
            "reverse_edge_index",
            "batch",
        ),
        source="chemprop-main 2.2.3; chemprop train CLI; file-hash pinned local snapshot",
        source_files=_SOURCE_FILES,
        tasks={
            "regression": {"loss": "mse", "target_scaling": True},
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            },
        },
    )
    for version in ("v2", "v1")
)
