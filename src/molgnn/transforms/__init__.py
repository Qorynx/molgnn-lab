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

    if "graphmvp_simple" not in _TRANSFORMS:
        register_graph_transform("graphmvp_simple", add_graphmvp_simple)

    if "graphmvp_ogb" not in _TRANSFORMS:
        register_graph_transform("graphmvp_ogb", add_graphmvp_ogb)

    if "molebert_native" not in _TRANSFORMS:
        register_graph_transform("molebert_native", add_molebert_native)

    if "pretrain_gnns_native" not in _TRANSFORMS:
        register_graph_transform("pretrain_gnns_native", add_pretrain_gnns_native)

    if "himol_directed" not in _TRANSFORMS:
        register_graph_transform("himol_directed", add_himol_directed)

    if "himnet_native" not in _TRANSFORMS:
        register_graph_transform("himnet_native", add_himnet_source)

    if "fragnet_exp1s" not in _TRANSFORMS:
        register_graph_transform("fragnet_exp1s", add_exp1s)

    if "mat_native" not in _TRANSFORMS:
        register_graph_transform("mat_native", add_mat_native)

    if "graphormer_pcq" not in _TRANSFORMS:
        register_graph_transform("graphormer_pcq", add_token_paths)

    if "transformer_m_pcq" not in _TRANSFORMS:
        register_graph_transform("transformer_m_pcq", add_pcq_tokens)

    if "transformer_m_qm9h" not in _TRANSFORMS:
        register_graph_transform("transformer_m_qm9h", add_qm9_tokens)

    if "gpspp_pcq" not in _TRANSFORMS:
        register_graph_transform("gpspp_pcq", add_pcq_features)

    if "unimol_all_h" not in _TRANSFORMS:
        register_graph_transform("unimol_all_h", add_all_h)

    if "unimol_no_h" not in _TRANSFORMS:
        register_graph_transform("unimol_no_h", add_no_h)

    if "trimnet_drug" not in _TRANSFORMS:
        register_graph_transform("trimnet_drug", add_trimnet_drug)

    if "trimnet_quantum" not in _TRANSFORMS:
        register_graph_transform("trimnet_quantum", add_trimnet_quantum)

    if "weave_deepchem" not in _TRANSFORMS:
        register_graph_transform("weave_deepchem", add_deepchem_weave)

    if "schnet_tf" not in _TRANSFORMS:
        register_graph_transform("schnet_tf", add_schnet_tf)

    if "ewald_ocp_inputs" not in _TRANSFORMS:
        register_graph_transform("ewald_ocp_inputs", add_ewald_ocp_inputs)

    if "infomax_ogb_131" not in _TRANSFORMS:
        register_graph_transform("infomax_ogb_131", add_infomax_ogb)

    if "hignn_46_10" not in _TRANSFORMS:
        register_graph_transform("hignn_46_10", add_hignn_features)

    if "resgat_41_10" not in _TRANSFORMS:
        register_graph_transform("resgat_41_10", add_resgat_features)

    if "drug_discovery_inputs" not in _TRANSFORMS:
        register_graph_transform("drug_discovery_inputs", add_drug_discovery_inputs)

    if "grover_descriptor_inputs" not in _TRANSFORMS:
        register_graph_transform(
            "grover_descriptor_inputs", partial(add_grover_features, descriptors=True)
        )

    if "molclr_source_inputs" not in _TRANSFORMS:
        register_graph_transform("molclr_source_inputs", add_molclr_features)

    for name, descriptors in (
        ("cd_mvgnn_inputs", False),
        ("cd_mvgnn_descriptor_inputs", True),
    ):
        if name not in _TRANSFORMS:
            register_graph_transform(
                name, partial(add_mvgnn_features, descriptors=descriptors)
            )

    for version in ("v1", "v2"):
        name = f"chemprop_{version}_inputs"
        if name not in _TRANSFORMS:
            register_graph_transform(
                name, partial(add_chemprop_features, version=version)
            )
    if "attentivefp_native_inputs" not in _TRANSFORMS:
        register_graph_transform("attentivefp_native_inputs", add_attentivefp_features)

    if "directed_edges" not in _TRANSFORMS:
        register_graph_transform("directed_edges", add_reverse_edge_index)
    if "ampnn_edge_types" not in _TRANSFORMS:
        register_graph_transform("ampnn_edge_types", add_ampnn_edge_types)
    if "coley_2017_features" not in _TRANSFORMS:
        register_graph_transform("coley_2017_features", add_coley_2017_features)
    if "mpnn_qm9_bonds" not in _TRANSFORMS:
        register_graph_transform(
            "mpnn_qm9_bonds", partial(add_mpnn_qm9, distance=False)
        )
    if "mpnn_qm9_distance_bins" not in _TRANSFORMS:
        register_graph_transform(
            "mpnn_qm9_distance_bins", partial(add_mpnn_qm9, distance=True)
        )
    if "mpnn_edge_types" not in _TRANSFORMS:
        register_graph_transform("mpnn_edge_types", add_mpnn_edge_types)
    if "mpnn_3d_distance_bins" not in _TRANSFORMS:
        register_graph_transform(
            "mpnn_3d_distance_bins", add_mpnn_3d_distance_bins_inputs
        )
    if "dimenet_tf_inputs" not in _TRANSFORMS:
        register_graph_transform(
            "dimenet_tf_inputs", partial(add_dimenet_inputs, source_order=True)
        )
    if "dimenet_inputs" not in _TRANSFORMS:
        register_graph_transform("dimenet_inputs", add_dimenet_inputs)
    for name, transform in DGT_TRANSFORMS.items():
        if name not in _TRANSFORMS:
            register_graph_transform(name, transform)
    if "dgt_inputs" not in _TRANSFORMS:
        register_graph_transform("dgt_inputs", add_dgt_inputs)
    if "gemnet_t_inputs" not in _TRANSFORMS:
        register_graph_transform("gemnet_t_inputs", add_gemnet_t_inputs)
    if "gemnet_q_inputs" not in _TRANSFORMS:
        register_graph_transform("gemnet_q_inputs", add_gemnet_q_inputs)
    if "schnet_inputs" not in _TRANSFORMS:
        register_graph_transform("schnet_inputs", add_schnet_inputs)
    if "painn_inputs" not in _TRANSFORMS:
        register_graph_transform("painn_inputs", add_painn_inputs)
    if "visnet_qm9" not in _TRANSFORMS:
        register_graph_transform("visnet_qm9", partial(add_visnet_inputs, qm9=True))

    if "visnet_inputs" not in _TRANSFORMS:
        register_graph_transform("visnet_inputs", add_visnet_inputs)
    if "eqgat_atom3d" not in _TRANSFORMS:
        register_graph_transform("eqgat_atom3d", partial(add_eqgat_inputs, atom3d=True))

    if "eqgat_inputs" not in _TRANSFORMS:
        register_graph_transform("eqgat_inputs", add_eqgat_inputs)
    if "equiformer_qm9" not in _TRANSFORMS:
        register_graph_transform(
            "equiformer_qm9", partial(add_equiformer_inputs, qm9=True)
        )

    if "equiformer_inputs" not in _TRANSFORMS:
        register_graph_transform("equiformer_inputs", add_equiformer_inputs)
    if "hmgnn_inputs" not in _TRANSFORMS:
        register_graph_transform("hmgnn_inputs", add_hmgnn_inputs)
    if "gpspp_inputs" not in _TRANSFORMS:
        register_graph_transform("gpspp_inputs", add_gpspp_inputs)
    if "graphormer_inputs" not in _TRANSFORMS:
        register_graph_transform("graphormer_inputs", add_graphormer_inputs)
    if "grover_inputs" not in _TRANSFORMS:
        register_graph_transform("grover_inputs", add_grover_inputs)
    if "brics_fragments" not in _TRANSFORMS:
        register_graph_transform("brics_fragments", add_brics_fragments)
    if "himnet_inputs" not in _TRANSFORMS:
        register_graph_transform("himnet_inputs", add_himnet_inputs)
    if "himol_inputs" not in _TRANSFORMS:
        register_graph_transform("himol_inputs", add_himol_inputs)
    if "fragnet_inputs" not in _TRANSFORMS:
        register_graph_transform("fragnet_inputs", add_fragnet_inputs)
    if "potentialnet_inputs" not in _TRANSFORMS:
        register_graph_transform("potentialnet_inputs", add_potentialnet_inputs)
    if "potentialnet_dgl_complex" not in _TRANSFORMS:
        register_graph_transform(
            "potentialnet_dgl_complex",
            partial(add_potentialnet_inputs, dgl_reference=True),
        )
    if "transformer_m_inputs" not in _TRANSFORMS:
        register_graph_transform("transformer_m_inputs", add_transformer_m_inputs)
    if "unimol_inputs" not in _TRANSFORMS:
        register_graph_transform("unimol_inputs", add_unimol_inputs)
    if "weave_inputs" not in _TRANSFORMS:
        register_graph_transform("weave_inputs", add_weave_inputs)
    if "egnn_qm9_inputs" not in _TRANSFORMS:
        register_graph_transform("egnn_qm9_inputs", add_egnn_qm9_inputs)
    if "egnn_inputs" not in _TRANSFORMS:
        register_graph_transform("egnn_inputs", add_egnn_inputs)
    if "mat_inputs" not in _TRANSFORMS:
        register_graph_transform("mat_inputs", add_mat_inputs)
    if "mgcn_inputs" not in _TRANSFORMS:
        register_graph_transform("mgcn_inputs", add_mgcn_inputs)
    if "mxmnet_release_inputs" not in _TRANSFORMS:
        register_graph_transform(
            "mxmnet_release_inputs", partial(add_mxmnet_inputs, release=True)
        )
    if "mxmnet_inputs" not in _TRANSFORMS:
        register_graph_transform("mxmnet_inputs", add_mxmnet_inputs)
    if "molebert_inputs" not in _TRANSFORMS:
        register_graph_transform("molebert_inputs", add_molebert_inputs)
    if "graphmvp_inputs" not in _TRANSFORMS:
        register_graph_transform("graphmvp_inputs", add_graphmvp_inputs)
    if "chemrl_gem_inputs" not in _TRANSFORMS:
        register_graph_transform("chemrl_gem_inputs", add_chemrl_gem_inputs)
    if "gem_compoundkit" not in _TRANSFORMS:
        register_graph_transform(
            "gem_compoundkit", partial(add_chemrl_gem_inputs, source_layout=True)
        )
    if "neural_fingerprint_inputs" not in _TRANSFORMS:
        register_graph_transform(
            "neural_fingerprint_inputs", add_neural_fingerprint_inputs
        )
    if "kpgt_inputs" not in _TRANSFORMS:
        register_graph_transform("kpgt_inputs", add_kpgt_inputs)
    if "kpgt_light" not in _TRANSFORMS:
        register_graph_transform(
            "kpgt_light", partial(add_kpgt_inputs, source_layout=True)
        )
    if "three_d_infomax_inputs" not in _TRANSFORMS:
        register_graph_transform("three_d_infomax_inputs", add_three_d_infomax_inputs)
    if "spherenet_dig" not in _TRANSFORMS:
        register_graph_transform(
            "spherenet_dig", partial(add_spherenet_inputs, dig=True)
        )

    if "spherenet_inputs" not in _TRANSFORMS:
        register_graph_transform("spherenet_inputs", add_spherenet_inputs)
    if "pretrain_gnns_inputs" not in _TRANSFORMS:
        register_graph_transform("pretrain_gnns_inputs", add_pretrain_gnns_inputs)
    if "pvd_inputs" not in _TRANSFORMS:
        register_graph_transform("pvd_inputs", add_pvd_inputs)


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
