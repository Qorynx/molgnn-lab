"""Published OE62 factors and training-only calibration have distinct run identities."""

from ...method_profiles import MethodProfile
from .ocp import OCPPaiNNEwald, ReleasedOCPPaiNNEwald

_FILES = {
    "configs_oe62/painn_oe62_ewald.yml": "c87946524c2766a5703c19cfb032158ff41d43e1b2112b2d5c4ff908bf1cd8ed",
    "scaling_factors_oe62/painn_ewald.pt": "a11dfab9272e5df05c07a2d94ddc42146c6c338f736d191d7e9f6bd3a6eef56b",
    "ocpmodels/models/painn/painn.py": "a5ffe6b2cd3405664497eb01d217cee4ea4085cc11ecaa30e09e0f3f64e9a6d8",
    "ocpmodels/models/painn/utils.py": "704423b33506114a67bbfdeb8bf539190888eb58dee106d383cb74ac14e19a3b",
    "ocpmodels/common/utils.py": "4102ad9a0630e605a1b71d020f6bd672fb18336777d7045ceb8200b64a6d0acf",
    "ocpmodels/models/base.py": "9ea6cd31a3d47b0a0b8b70c1fd2950495c3f3dcf630fb2144450c22dfbdcd07d",
    "ocpmodels/models/ewald_block.py": "938e3dc13c83d4b58e13919df5f6a0f2465377a99f6ab44cf4e0d8d4ce3e3f4c",
    "ocpmodels/models/gemnet/layers/radial_basis.py": "3739d605c9d35afff8afa4b8199617c7fdcb8d49097e4d3a2761898809cbf2e5",
    "ocpmodels/models/gemnet/layers/base_layers.py": "f008b3a0143c16d1bd97236706809e733ad1adec12d6ca73b8eef445d705ec91",
    "ocpmodels/models/gemnet/layers/embedding_block.py": "395c9f11d0ffba8203377bedf91dcc3e82ac5a7a74ce6e444f1dd19dd6c0fb4c",
    "ocpmodels/models/gemnet/initializers.py": "69299a931d25b299eea19096a97e277e36e18fd27321d084ec2f91748c31e18f",
    "ocpmodels/modules/scaling/scale_factor.py": "180105d942266729177f49520e80c00a2fa2c902b9e017def49ae22ef4bf8d5b",
    "ocpmodels/modules/scaling/compat.py": "82747b7dead33ccbdf1110c50c4e1d9bd9aa83513d0a9b6361f9687508775a04",
    "ocpmodels/modules/scaling/fit.py": "af28f5949f53f1537d7f260fb0bfb3a0dc44af24445e2010d2e7908327dbe970",
    "ocpmodels/trainers/energy_trainer.py": "42530bb963a61aace0719c99da32e5e850ff35dfffaba772f482a8a50ca30545",
    "ocpmodels/trainers/base_trainer.py": "c2fb6eba94410facc72128c74564f9805d2466af58af23d732f1b0cc7dd2520d",
}

_PARAMETERS = {
    "hidden_channels": 512,
    "num_layers": 4,
    "num_rbf": 128,
    "cutoff": 6.0,
    "max_neighbors": 50,
    "k_cutoff": 0.6,
    "delta_k": 0.2,
    "num_k_rbf": 128,
    "downprojection_size": 8,
    "num_hidden": 0,
}


def _profile(released: bool) -> MethodProfile:
    return MethodProfile(
        name="ewaldmp_ocp_oe62_v1" if released else "ewaldmp_ocp_train_v1",
        factory=ReleasedOCPPaiNNEwald if released else OCPPaiNNEwald,
        source="EwaldMP OCP configs_oe62/painn_oe62_ewald.yml",
        source_files=_FILES,
        parameters=_PARAMETERS,
        fixed_parameters=tuple(_PARAMETERS)
        if released
        else ("cutoff", "max_neighbors", "k_cutoff", "delta_k"),
        graph_transform="ewald_ocp_inputs",
        required_fields=OCPPaiNNEwald.required_batch_fields,
        representation="ocp_painn_aperiodic_ewald_svd",
        tasks={"regression": {"loss": "mae", "target_scaling": True}},
        target_execution="independent",
        observed_training_only=True,
        training={
            "optimizer": "adamw",
            "amsgrad": True,
            "learning_rate": 0.0001,
            "weight_decay": 0.0,
            "batch_size": 8,
            "epochs": 200,
            "patience": None,
            "ema_decay": 0.999,
            "max_grad_norm": 10.0,
            "scheduler": "plateau",
            "scheduler_parameters": {"factor": 0.5, "patience": 10, "min_lr": 0.0},
        },
        protocol_adaptations=(
            "shared_geometry_and_evaluation_batching",
            "reject_more_than_50_neighbors",
            "fit_label_scaler_on_training_instead_of_oe62_linref_pbe0_constants",
            "detach_ambiguous_svd_frame_only_at_singular_ties",
            "fixed_oe62_release_factors"
            if released
            else "training_subset_instead_of_source_validation_calibration",
        ),
        evidence="PINNED_SOURCE_PRESET" if released else "PINNED_COMPONENTS",
        comparison_exclusions=("external_oe62_calibration",) if released else (),
    )


EWALD_PROFILES = (_profile(True), _profile(False))
