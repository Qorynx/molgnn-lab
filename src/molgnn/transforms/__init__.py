"""Small explicit registry for model-selected graph transforms."""

from __future__ import annotations

from .ampnn import add_ampnn_edge_types
from .base import GraphTransform, TransformError
from .brics import add_brics_fragments
from .chemrl_gem import add_chemrl_gem_inputs
from .coley_2017 import add_coley_2017_features
from .dgt import add_dgt_inputs
from .dimenet import add_dimenet_inputs
from .directed_edges import add_reverse_edge_index
from .egnn import add_egnn_inputs, add_egnn_qm9_inputs
from .eqgat import add_eqgat_inputs
from .equiformer import add_equiformer_inputs
from .fragnet import add_fragnet_inputs
from .gemnet import add_gemnet_q_inputs, add_gemnet_t_inputs
from .gpspp import add_gpspp_inputs
from .graphmvp import add_graphmvp_inputs
from .graphormer import add_graphormer_inputs
from .grover import add_grover_inputs
from .himnet import add_himnet_inputs
from .himol import HiMolData, add_himol_inputs
from .hmgnn import add_hmgnn_inputs
from .kpgt import add_kpgt_inputs
from .mat import add_mat_inputs
from .mgcn import add_mgcn_inputs
from .molebert import add_molebert_inputs
from .mpnn import add_mpnn_3d_distance_bins_inputs, add_mpnn_edge_types
from .mpnn_qm9 import add_mpnn_qm9
from .mxmnet import MXMNetData, add_mxmnet_inputs
from .neural_fingerprint import add_neural_fingerprint_inputs
from .painn import add_painn_inputs
from .potentialnet import add_potentialnet_inputs
from .pretrain_gnns import add_pretrain_gnns_inputs
from .pvd import add_pvd_inputs
from .schnet import add_schnet_inputs
from .spherenet import add_spherenet_inputs
from .three_d_infomax import add_three_d_infomax_inputs
from .transformer_m import add_transformer_m_inputs
from .unimol import add_unimol_inputs
from .visnet import add_visnet_inputs
from .weave import add_weave_inputs

_TRANSFORMS: dict[str, GraphTransform] = {}


def register_graph_transform(name: str, transform: GraphTransform) -> None:
    """Register one named graph transform."""

    clean_name = _name(name)
    if clean_name in _TRANSFORMS:
        raise TransformError(f"graph transform '{clean_name}' is already registered")
    if not callable(transform):
        raise TransformError("graph transform must be callable")
    _TRANSFORMS[clean_name] = transform


def register_builtin_transforms() -> None:
    """Register built-in transforms exactly once."""

    from functools import partial

    from ..models.ampnn_emnn_2020.features import add_drug_discovery_inputs
    from ..models.attentivefp_features import add_attentivefp_features
    from ..models.dgt_2026.profiles import DGT_TRANSFORMS
    from ..models.dmpnn_2024.features import add_chemprop_features
    from ..models.ewaldmp_2023.ocp import add_ewald_ocp_inputs
    from ..models.fragnet_2026.exp1s import add_exp1s
    from ..models.gpspp_2023.pcq_features import add_pcq_features
    from ..models.graphmvp_2022.profiles import add_graphmvp_ogb, add_graphmvp_simple
    from ..models.graphormer_2021.source_data import add_token_paths
    from ..models.grover_2021.features import add_grover_features
    from ..models.hignn_2023.features import add_hignn_features
    from ..models.himnet_2026.features import add_himnet_source
    from ..models.mat_2020.profiles import add_mat_native
    from ..models.molclr_2022.features import add_molclr_features
    from ..models.molebert_2023.profiles import add_molebert_native
    from ..models.mvgnn_2020.features import add_mvgnn_features
    from ..models.pretrain_gnns_2020.profiles import add_pretrain_gnns_native
    from ..models.resgat_2024.profiles import add_resgat_features
    from ..models.schnet_2017.profiles import add_schnet_tf
    from ..models.three_d_infomax_2022.profiles import add_infomax_ogb
    from ..models.transformer_m_2023.source_model import add_pcq_tokens, add_qm9_tokens
    from ..models.trimnet_2020.features import add_trimnet_drug, add_trimnet_quantum
    from ..models.unimol_2023.tokens import add_all_h, add_no_h
    from ..models.weave_2016.features import add_deepchem_weave
    from .himol import add_himol_directed

    builtins: dict[str, GraphTransform] = {
        "graphmvp_simple": add_graphmvp_simple,
        "graphmvp_ogb": add_graphmvp_ogb,
        "molebert_native": add_molebert_native,
        "pretrain_gnns_native": add_pretrain_gnns_native,
        "himol_directed": add_himol_directed,
        "himnet_native": add_himnet_source,
        "fragnet_exp1s": add_exp1s,
        "mat_native": add_mat_native,
        "graphormer_pcq": add_token_paths,
        "transformer_m_pcq": add_pcq_tokens,
        "transformer_m_qm9h": add_qm9_tokens,
        "gpspp_pcq": add_pcq_features,
        "unimol_all_h": add_all_h,
        "unimol_no_h": add_no_h,
        "trimnet_drug": add_trimnet_drug,
        "trimnet_quantum": add_trimnet_quantum,
        "weave_deepchem": add_deepchem_weave,
        "schnet_tf": add_schnet_tf,
        "ewald_ocp_inputs": add_ewald_ocp_inputs,
        "infomax_ogb_131": add_infomax_ogb,
        "hignn_46_10": add_hignn_features,
        "resgat_41_10": add_resgat_features,
        "drug_discovery_inputs": add_drug_discovery_inputs,
        "grover_descriptor_inputs": partial(add_grover_features, descriptors=True),
        "molclr_source_inputs": add_molclr_features,
        "cd_mvgnn_inputs": partial(add_mvgnn_features, descriptors=False),
        "cd_mvgnn_descriptor_inputs": partial(add_mvgnn_features, descriptors=True),
        "chemprop_v1_inputs": partial(add_chemprop_features, version="v1"),
        "chemprop_v2_inputs": partial(add_chemprop_features, version="v2"),
        "attentivefp_native_inputs": add_attentivefp_features,
        "directed_edges": add_reverse_edge_index,
        "ampnn_edge_types": add_ampnn_edge_types,
        "coley_2017_features": add_coley_2017_features,
        "mpnn_qm9_bonds": partial(add_mpnn_qm9, distance=False),
        "mpnn_qm9_distance_bins": partial(add_mpnn_qm9, distance=True),
        "mpnn_edge_types": add_mpnn_edge_types,
        "mpnn_3d_distance_bins": add_mpnn_3d_distance_bins_inputs,
        "dimenet_tf_inputs": partial(add_dimenet_inputs, source_order=True),
        "dimenet_inputs": add_dimenet_inputs,
        **DGT_TRANSFORMS,
        "dgt_inputs": add_dgt_inputs,
        "gemnet_t_inputs": add_gemnet_t_inputs,
        "gemnet_q_inputs": add_gemnet_q_inputs,
        "schnet_inputs": add_schnet_inputs,
        "painn_inputs": add_painn_inputs,
        "visnet_qm9": partial(add_visnet_inputs, qm9=True),
        "visnet_inputs": add_visnet_inputs,
        "eqgat_atom3d": partial(add_eqgat_inputs, atom3d=True),
        "eqgat_inputs": add_eqgat_inputs,
        "equiformer_qm9": partial(add_equiformer_inputs, qm9=True),
        "equiformer_inputs": add_equiformer_inputs,
        "hmgnn_inputs": add_hmgnn_inputs,
        "gpspp_inputs": add_gpspp_inputs,
        "graphormer_inputs": add_graphormer_inputs,
        "grover_inputs": add_grover_inputs,
        "brics_fragments": add_brics_fragments,
        "himnet_inputs": add_himnet_inputs,
        "himol_inputs": add_himol_inputs,
        "fragnet_inputs": add_fragnet_inputs,
        "potentialnet_inputs": add_potentialnet_inputs,
        "potentialnet_dgl_complex": partial(
            add_potentialnet_inputs, dgl_reference=True
        ),
        "transformer_m_inputs": add_transformer_m_inputs,
        "unimol_inputs": add_unimol_inputs,
        "weave_inputs": add_weave_inputs,
        "egnn_qm9_inputs": add_egnn_qm9_inputs,
        "egnn_inputs": add_egnn_inputs,
        "mat_inputs": add_mat_inputs,
        "mgcn_inputs": add_mgcn_inputs,
        "mxmnet_release_inputs": partial(add_mxmnet_inputs, release=True),
        "mxmnet_inputs": add_mxmnet_inputs,
        "molebert_inputs": add_molebert_inputs,
        "graphmvp_inputs": add_graphmvp_inputs,
        "chemrl_gem_inputs": add_chemrl_gem_inputs,
        "gem_compoundkit": partial(add_chemrl_gem_inputs, source_layout=True),
        "neural_fingerprint_inputs": add_neural_fingerprint_inputs,
        "kpgt_inputs": add_kpgt_inputs,
        "kpgt_light": partial(add_kpgt_inputs, source_layout=True),
        "three_d_infomax_inputs": add_three_d_infomax_inputs,
        "spherenet_dig": partial(add_spherenet_inputs, dig=True),
        "spherenet_inputs": add_spherenet_inputs,
        "pretrain_gnns_inputs": add_pretrain_gnns_inputs,
        "pvd_inputs": add_pvd_inputs,
    }
    for name, transform in builtins.items():
        if name not in _TRANSFORMS:
            register_graph_transform(name, transform)


def get_graph_transform(name: str | None) -> GraphTransform | None:
    """Resolve a transform name; ``None`` means the canonical graph unchanged."""

    if name is None:
        return None
    clean_name = _name(name)
    try:
        return _TRANSFORMS[clean_name]
    except KeyError as exc:
        available = ", ".join(sorted(_TRANSFORMS)) or "<none>"
        raise TransformError(
            f"unknown graph transform '{clean_name}'. Available transforms: {available}"
        ) from exc


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TransformError("graph transform name must be a non-empty string")
    return value.strip()


__all__ = [
    "GraphTransform",
    "HiMolData",
    "MXMNetData",
    "TransformError",
    "add_ampnn_edge_types",
    "add_brics_fragments",
    "add_chemrl_gem_inputs",
    "add_coley_2017_features",
    "add_dgt_inputs",
    "add_dimenet_inputs",
    "add_egnn_inputs",
    "add_eqgat_inputs",
    "add_equiformer_inputs",
    "add_fragnet_inputs",
    "add_gemnet_q_inputs",
    "add_gemnet_t_inputs",
    "add_gpspp_inputs",
    "add_graphmvp_inputs",
    "add_graphormer_inputs",
    "add_grover_inputs",
    "add_himnet_inputs",
    "add_himol_inputs",
    "add_hmgnn_inputs",
    "add_kpgt_inputs",
    "add_mat_inputs",
    "add_mgcn_inputs",
    "add_molebert_inputs",
    "add_mpnn_3d_distance_bins_inputs",
    "add_mpnn_edge_types",
    "add_mxmnet_inputs",
    "add_neural_fingerprint_inputs",
    "add_painn_inputs",
    "add_potentialnet_inputs",
    "add_pretrain_gnns_inputs",
    "add_pvd_inputs",
    "add_reverse_edge_index",
    "add_schnet_inputs",
    "add_spherenet_inputs",
    "add_three_d_infomax_inputs",
    "add_transformer_m_inputs",
    "add_unimol_inputs",
    "add_visnet_inputs",
    "add_weave_inputs",
    "get_graph_transform",
    "register_builtin_transforms",
    "register_graph_transform",
]
