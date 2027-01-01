"""QM9 settings released in DIG_storage/3dgraph/qm9 (02307740)."""

from collections.abc import Mapping

from torch import Tensor

from ...method_profiles import MethodProfile
from .model import SphereNet2022


class DIGSphereNet(SphereNet2022):
    dig_layout = True

    def load_dig_state(self, state: Mapping[str, Tensor]) -> None:
        """Strictly import an author's model_state_dict for equivalence checks."""
        converted = {}
        for key, tensor in state.items():
            prefix, _, suffix = key.partition(".")
            renamed = {
                "update_vs": "output_blocks",
                "update_es": "blocks",
                "emb": "psi_dist",
            }.get(prefix, prefix)
            name = f"{renamed}.{suffix.removeprefix('dist_emb.')}"
            if name in converted or prefix not in {
                "init_e",
                "init_v",
                "update_es",
                "update_vs",
                "emb",
            }:
                raise ValueError(f"Unexpected DIG weight {key}")
            converted[name] = tensor
        expected = dict(self.named_parameters())
        if converted.keys() != expected.keys() or any(
            converted[k].shape != t.shape for k, t in expected.items()
        ):
            raise ValueError("Missing or incompatible DIG parameters")
        self.load_state_dict({**dict(self.named_buffers()), **converted}, strict=True)


def _profile(preset: str, spherical: int, step_size: int) -> MethodProfile:
    return MethodProfile(
        name=f"spherenet_dig_{preset}_v1",
        source="DIG SphereNet + DIG_storage@02307740 3dgraph/qm9/README.md",
        source_files={
            "dig/threedgraph/method/spherenet/spherenet.py": "a082c0153b12cb979710d390eee1125af934460b777cc49e5bfb13838b5c3c68",
            "dig/threedgraph/method/spherenet/features.py": "dc389a1381145a4ce1699cf218d4d5deba271ff52ab21b502b99901b4c07efa1",
            "dig/threedgraph/method/run.py": "ef223277cfd2046f0b0e987f080131b393bba14af29ec9f0c917247f75b72244",
            "dig/threedgraph/dataset/PygQM93D.py": "df3c112d6aed6347d63595396bde6d003628f695c36959b8fc221206ea1753d1",
            "dig/threedgraph/utils/geometric_computing.py": "2e05fa477851a221419eb54df9fddc8d8609c8541e0edb84df5d6cc641ca7ea7",
            "examples/threedgraph/threedgraph.ipynb": "ab9be77141d779b78661e7ce43d81cafad60ca7c2f4cd5221797f03dc878e9e3",
            "DIG_storage/3dgraph/qm9/README.md": "0dd20322defac0b0989b6f8f73febcde01ec6050b74fa6a907078e66d61624e9",
        },
        parameters={
            "hidden_dim": 128,
            "interaction_dim": 64,
            "output_dim": 256,
            "basis_dim_distance": 8,
            "basis_dim_angle": 8,
            "basis_dim_torsion": 8,
            "num_blocks": 4,
            "num_spherical": spherical,
            "num_radial": 6,
            "cutoff": 5.0,
            "envelope_exponent": 5,
            "num_before_skip": 1,
            "num_after_skip": 2,
            "num_output_layers": 3,
            "activation": "silu",
            "output_initializer": "glorot_orthogonal",
            "readout": "sum",
            "max_atomic_number": 94,
        },
        factory=DIGSphereNet,
        required_fields=DIGSphereNet.required_batch_fields,
        graph_transform="spherenet_dig",
        representation="dig_signed_m_flatten_radial_broadcast",
        fixed_parameters=("readout", "cutoff", "max_atomic_number"),
        target_execution="independent",
        observed_training_only=True,
        training={
            "optimizer": "adam",
            "learning_rate": 0.0005,
            "weight_decay": 0.0,
            "epochs": 1000,
            "batch_size": 32,
            "patience": None,
            "scheduler": "epoch_step",
            "scheduler_parameters": {"step_size": step_size, "gamma": 0.5},
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        protocol_adaptations=(
            "shared_geometry_and_atom_order",
            "reject_over_32_neighbors",
            "isolated_atom_safe_scatter",
            "stable_bessel_recurrence",
            "zero_plane_gradient_guard",
            "direct_targets_only",
        ),
    )


SPHERENET_PROFILES = (
    _profile("qm9", 3, 100),
    _profile("slow", 3, 150),
    _profile("r2", 2, 100),
)
