"""Built-in runtime registration, separate from architecture imports."""

from __future__ import annotations

from ..registry import available_models, register_model
from .ampnn_emnn_2020.ampnn import AMPNN
from .ampnn_emnn_2020.emnn import EMNN
from .ampnn_emnn_2020.profiles import AMPNN_PROFILE, EMNN_PROFILE
from .attentivefp_2020 import AttentiveFP
from .attentivefp_profiles import ATTENTIVEFP_PROFILES
from .chemrl_gem_2022 import ChemRLGEM
from .chemrl_gem_2022.profiles import GEM_PROFILES
from .dgt_2026 import DGT2026
from .dgt_2026.profiles import DGT_PROFILES
from .dimenet_2020 import DimeNet2020
from .dimenet_2020.profiles import DIMENET_PROFILE
from .dimenet_pp_2020 import DimeNetPlusPlus2020
from .dimenet_pp_2020.profiles import DIMENET_PP_PROFILE
from .dmpnn_2024 import DMPNN
from .dmpnn_2024.profiles import DMPNN_PROFILES
from .egnn_2021 import EGNN
from .egnn_2021.profiles import EGNN_PROFILES
from .eqgat_2022 import EQGAT
from .eqgat_2022.profiles import EQGAT_PROFILE
from .equiformer_2023 import Equiformer
from .equiformer_2023.profiles import EQUIFORMER_PROFILES
from .ewaldmp_2023 import EwaldMP
from .ewaldmp_2023.profiles import EWALD_PROFILES
from .fragnet_2026 import FragNet
from .fragnet_2026.profiles import FRAGNET_PROFILES
from .gcn_baseline import GCNBaseline
from .gemnet_2021 import GemNetQ, GemNetT
from .gemnet_2021.profiles import GEMNET_Q_PROFILE, GEMNET_T_PROFILE
from .gpspp_2023 import GPSPlusPlus
from .gpspp_2023.profiles import GPSPP_PROFILES
from .graphmvp_2022 import GraphMVP
from .graphmvp_2022.profiles import GRAPHMVP_PROFILES
from .graphormer_2021 import Graphormer
from .graphormer_2021.profiles import GRAPHORMER_PROFILE
from .grover_2021 import GROVER
from .grover_2021.profiles import grover_profiles
from .hignn_2023 import HiGNN
from .hignn_2023.profiles import HIGNN_PROFILES
from .himnet_2026 import HimNet
from .himnet_2026.profiles import HIMNET_PROFILES
from .himol_2023 import HiMol
from .himol_2023.profiles import HIMOL_PROFILES
from .hmgnn_2020 import HMGNN
from .hmgnn_2020.profiles import HMGNN_PROFILES
from .kpgt_2022 import KPGT
from .kpgt_2022.profiles import KPGT_PROFILES
from .mat_2020 import MAT
from .mat_2020.profiles import MAT_PROFILES
from .mgcn_2019 import MGCN
from .mgcn_2019.profiles import MGCN_ALCHEMY
from .molclr_2022.model import MolCLRGCN, MolCLRGIN
from .molclr_2022.profiles import molclr_profiles
from .molebert_2023 import MoleBERT
from .molebert_2023.profiles import MOLEBERT_PROFILE
from .molecular_graph_embedding_2017 import MolecularGraphEmbedding
from .molecular_graph_embedding_2017.profiles import MGE_PROFILES
from .mpnn_2017 import MPNN, MPNNDistanceBins3D
from .mpnn_2017.profiles import MPNN_BOND_PROFILE, MPNN_DISTANCE_PROFILE
from .mvgnn_2020 import MVGNNcross
from .mvgnn_2020.profiles import MVGNN_PROFILES
from .mxmnet_2020 import MXMNet2020
from .mxmnet_2020.profiles import MXMNET_PROFILES
from .neural_fingerprint_2015 import NeuralFingerprint
from .neural_fingerprint_2015.profiles import NEURAL_FP_PROFILE
from .painn_2021 import PaiNN
from .painn_2021.profiles import PAINN_PROFILES
from .potentialnet_2018 import PotentialNet
from .potentialnet_2018.profiles import POTENTIALNET_DGL
from .pretrain_gnns_2020 import PretrainGNNs
from .pretrain_gnns_2020.profiles import PRETRAIN_GNNS_PROFILE
from .pvd_2023 import PVDTorchMDET
from .pvd_2023.profiles import PVD_PROFILES
from .resgat_2024 import ResGAT
from .resgat_2024.profiles import RESGAT_PROFILE
from .schnet_2017 import SchNet
from .schnet_2017.profiles import SCHNET_PROFILES
from .spherenet_2022 import SphereNet2022
from .spherenet_2022.profiles import SPHERENET_PROFILES
from .taxonomy import BUILTIN_TAXONOMY
from .three_d_infomax_2022 import ThreeDInfomax
from .three_d_infomax_2022.profiles import INFOMAX_PROFILES
from .transformer_m_2023 import TransformerM
from .transformer_m_2023.profiles import TRANSFORMER_M_PROFILES
from .trimnet_2020 import TrimNet2020
from .trimnet_2020.profiles import TRIMNET_PROFILES
from .unimol_2023 import UniMol
from .unimol_2023.profiles import UNIMOL_PROFILES
from .visnet_2023 import ViSNet
from .visnet_2023.profiles import VISNET_PROFILES
from .weave_2016 import Weave
from .weave_2016.profiles import WEAVE_PROFILES


def register_builtin_models() -> None:
    registered = set(available_models())
    if registered.issuperset(BUILTIN_TAXONOMY):
        return

    def add(name: str, model, **options) -> None:
        if name not in registered:
            register_model(
                name,
                taxonomy=BUILTIN_TAXONOMY[name],
                required_batch_fields=model.required_batch_fields,
                **options,
            )(model)

    add("gcn_baseline", GCNBaseline, benchmark_enabled=False, benchmark_order=10)
    add(
        "neural_fingerprint",
        NeuralFingerprint,
        profiles=(NEURAL_FP_PROFILE,),
        batch_dependent=True,
        graph_transform_name="neural_fingerprint_inputs",
        transform_output_fields=("neural_fp_x", "neural_fp_edge_attr"),
        benchmark_order=15,
    )
    add("attentivefp", AttentiveFP, profiles=ATTENTIVEFP_PROFILES, benchmark_order=20)
    add(
        "ampnn",
        AMPNN,
        profiles=(AMPNN_PROFILE,),
        graph_transform_name="ampnn_edge_types",
        transform_output_fields=("ampnn_edge_type",),
        benchmark_order=25,
    )
    add(
        "dmpnn",
        DMPNN,
        profiles=DMPNN_PROFILES,
        graph_transform_name="directed_edges",
        benchmark_order=30,
    )
    add(
        "dimenet",
        DimeNet2020,
        profiles=(DIMENET_PROFILE,),
        graph_transform_name="dimenet_inputs",
        transform_output_fields=(
            "dimenet_edge_index",
            "dimenet_triplet_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=32,
    )
    add(
        "dgt",
        DGT2026,
        profiles=DGT_PROFILES,
        graph_transform_name="dgt_inputs",
        transform_output_fields=(
            "dgt_e2e_edge_index",
            "dgt_e2e_node_index",
            "dgt_e_batch",
            "dgt_spd_index",
            "dgt_spd_lengths",
            "dgt_e2e_spd_index",
            "dgt_e2e_spd_lengths",
            "dgt_rwse",
            "dgt_e2e_rwse",
        ),
        benchmark_order=43,
    )
    add(
        "dimenet_pp",
        DimeNetPlusPlus2020,
        profiles=(DIMENET_PP_PROFILE,),
        graph_transform_name="dimenet_inputs",
        transform_output_fields=(
            "dimenet_edge_index",
            "dimenet_triplet_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=42,
    )
    add(
        "gemnet_t",
        GemNetT,
        profiles=(GEMNET_T_PROFILE,),
        graph_transform_name="gemnet_t_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "gemnet_edge_index",
            "gemnet_reverse_edge_index",
            "gemnet_triplet_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=40,
    )
    add(
        "gemnet_q",
        GemNetQ,
        profiles=(GEMNET_Q_PROFILE,),
        graph_transform_name="gemnet_q_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "gemnet_edge_index",
            "gemnet_reverse_edge_index",
            "gemnet_triplet_edge_index",
            "gemnet_interaction_edge_index",
            "gemnet_quadruplet_edge_index",
            "gemnet_quadruplet_interaction_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=41,
    )
    add(
        "schnet",
        SchNet,
        profiles=SCHNET_PROFILES,
        graph_transform_name="schnet_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "schnet_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=33,
    )
    add(
        "eqgat",
        EQGAT,
        profiles=(EQGAT_PROFILE,),
        graph_transform_name="eqgat_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "eqgat_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=34,
    )
    add(
        "hmgnn",
        HMGNN,
        profiles=HMGNN_PROFILES,
        graph_transform_name="hmgnn_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "hmgnn_atom_edge_index",
            "hmgnn_body_atom_index",
            "hmgnn_body_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=35,
    )
    add(
        "equiformer",
        Equiformer,
        profiles=EQUIFORMER_PROFILES,
        graph_transform_name="equiformer_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "equiformer_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=36,
    )
    add(
        "painn",
        PaiNN,
        profiles=PAINN_PROFILES,
        graph_transform_name="painn_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "painn_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=37,
    )
    add(
        "pvd_torchmd_et",
        PVDTorchMDET,
        profiles=PVD_PROFILES,
        default_parameters={
            "hidden_channels": 256,
            "num_layers": 8,
            "num_rbf": 64,
            "num_heads": 8,
            "cutoff_lower": 0.0,
            "cutoff_upper": 5.0,
            "max_atomic_number": 99,
            "max_num_neighbors": 32,
            "trainable_rbf": False,
            "neighbor_embedding": True,
            "distance_influence": "both",
            "vector_layer_norm": "whitened",
            "readout": "sum",
            "pretrained_variant": "none",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="pvd_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "pvd_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=39,
    )
    add(
        "mgcn",
        MGCN,
        profiles=(MGCN_ALCHEMY,),
        graph_transform_name="mgcn_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "mgcn_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=44,
    )
    add(
        "mxmnet",
        MXMNet2020,
        profiles=MXMNET_PROFILES,
        default_parameters={
            "hidden_dim": 128,
            "num_layers": 6,
            "num_radial": 16,
            "num_spherical": 7,
            "spherical_num_radial": 6,
            "envelope_exponent": 5,
            "max_atomic_number": 118,
        },
        graph_transform_name="mxmnet_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "mxmnet_local_edge_index",
            "mxmnet_global_edge_index",
            "mxmnet_two_hop_edge_index",
            "mxmnet_one_hop_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=43,
    )
    add(
        "visnet",
        ViSNet,
        profiles=VISNET_PROFILES,
        graph_transform_name="visnet_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "visnet_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=38,
    )
    add(
        "ewaldmp",
        EwaldMP,
        profiles=EWALD_PROFILES,
        graph_transform_name="painn_inputs",
        transform_output_fields=(
            "atomic_number",
            "pos",
            "painn_edge_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=39,
    )
    add(
        "emnn",
        EMNN,
        profiles=(EMNN_PROFILE,),
        graph_transform_name="directed_edges",
        benchmark_order=35,
    )
    add(
        "molecular_graph_embedding",
        MolecularGraphEmbedding,
        profiles=MGE_PROFILES,
        graph_transform_name="coley_2017_features",
        benchmark_order=50,
    )
    add(
        "hignn",
        HiGNN,
        profiles=HIGNN_PROFILES,
        graph_transform_name="brics_fragments",
        benchmark_order=40,
    )
    add(
        "mpnn",
        MPNN,
        profiles=(MPNN_BOND_PROFILE,),
        graph_transform_name="mpnn_edge_types",
        benchmark_order=45,
    )
    add(
        "mpnn_3d_distance_bins",
        MPNNDistanceBins3D,
        profiles=(MPNN_DISTANCE_PROFILE,),
        graph_transform_name="mpnn_3d_distance_bins",
        transform_output_fields=(
            "mpnn_3d_edge_index",
            "mpnn_3d_edge_type",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=46,
    )
    add("trimnet_2020", TrimNet2020, profiles=TRIMNET_PROFILES, benchmark_order=60)
    add(
        "weave",
        Weave,
        profiles=WEAVE_PROFILES,
        graph_transform_name="weave_inputs",
        transform_output_fields=("weave_pair_index", "weave_pair_attr"),
        benchmark_order=65,
    )
    add(
        "gpspp",
        GPSPlusPlus,
        profiles=GPSPP_PROFILES,
        graph_transform_name="gpspp_inputs",
        transform_output_fields=("gpspp_pair_index", "gpspp_spd"),
        benchmark_order=67,
    )
    add(
        "transformer_m",
        TransformerM,
        profiles=TRANSFORMER_M_PROFILES,
        default_parameters={"channel_policy": "2d"},
        optional_batch_fields=("pos",),
        geometry_requirement="optional",
        geometry_role="hybrid",
        graph_transform_name="transformer_m_inputs",
        transform_output_fields=(
            "transformer_m_x",
            "transformer_m_in_degree",
            "transformer_m_out_degree",
            "transformer_m_pair_index",
            "transformer_m_spatial_pos",
            "transformer_m_path_index",
            "transformer_m_path_step",
            "transformer_m_path_type",
        ),
        benchmark_order=68,
    )
    add(
        "graphormer",
        Graphormer,
        profiles=(GRAPHORMER_PROFILE,),
        graph_transform_name="graphormer_inputs",
        transform_output_fields=(
            "graphormer_x",
            "graphormer_in_degree",
            "graphormer_out_degree",
            "graphormer_pair_index",
            "graphormer_spatial_pos",
            "graphormer_path_index",
            "graphormer_path_step",
            "graphormer_path_edge_type",
        ),
        benchmark_order=69,
    )
    add(
        "grover",
        GROVER,
        profiles=grover_profiles(),
        graph_transform_name="grover_inputs",
        transform_output_fields=(
            "grover_f_atoms",
            "grover_f_bonds",
            "grover_reverse_bond",
        ),
        benchmark_order=69,
    )
    add(
        "himnet",
        HimNet,
        profiles=HIMNET_PROFILES,
        graph_transform_name="himnet_inputs",
        benchmark_order=70,
    )
    add(
        "fragnet",
        FragNet,
        profiles=FRAGNET_PROFILES,
        graph_transform_name="fragnet_inputs",
        transform_output_fields=(
            "frag_index",
            "x_frags",
            "atom_to_fragment",
            "frag_batch",
            "edge_index_bonds_graph",
            "edge_attr_bonds",
            "frag_connection_features",
            "edge_index_fbonds",
            "edge_attr_fbonds",
        ),
        geometry_requirement="required",
        geometry_role="hybrid",
        benchmark_order=80,
    )
    add(
        "potentialnet",
        PotentialNet,
        profiles=(POTENTIALNET_DGL,),
        optional_batch_fields=(
            "potentialnet_stage2_edge_index",
            "potentialnet_stage2_edge_type",
            "potentialnet_use_spatial",
        ),
        graph_transform_name="potentialnet_inputs",
        transform_output_fields=(
            "ligand_mask",
            "potentialnet_bond_edge_index",
            "potentialnet_bond_edge_type",
            "potentialnet_stage2_edge_index",
            "potentialnet_stage2_edge_type",
            "potentialnet_use_spatial",
        ),
        geometry_requirement="optional",
        geometry_role="hybrid",
        benchmark_order=80,
    )
    add("resgat", ResGAT, profiles=(RESGAT_PROFILE,), benchmark_order=75)
    add("mvgnn_cross", MVGNNcross, profiles=MVGNN_PROFILES, benchmark_order=76)
    add(
        "mat",
        MAT,
        profiles=MAT_PROFILES,
        graph_transform_name="mat_inputs",
        geometry_requirement="required",
        geometry_role="hybrid",
        benchmark_order=78,
    )
    add(
        "egnn",
        EGNN,
        profiles=EGNN_PROFILES,
        graph_transform_name="egnn_inputs",
        transform_output_fields=("pos",),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=77,
    )
    add(
        "spherenet",
        SphereNet2022,
        profiles=SPHERENET_PROFILES,
        graph_transform_name="spherenet_inputs",
        transform_output_fields=(
            "spherenet_edge_index",
            "spherenet_triplet_edge_index",
            "spherenet_torsion_pair_index",
        ),
        geometry_requirement="required",
        geometry_role="pure_3d",
        benchmark_order=90,
    )
    add(
        "molclr_gin",
        MolCLRGIN,
        profiles=molclr_profiles("gin"),
        default_parameters={
            "emb_dim": 300,
            "feat_dim": 256,
            "num_layer": 5,
            "drop_ratio": 0.0,
            "pool": "mean",
        },
        graph_transform_name=None,
        benchmark_order=79,
    )
    add(
        "molclr_gcn",
        MolCLRGCN,
        profiles=molclr_profiles("gcn"),
        default_parameters={
            "emb_dim": 300,
            "feat_dim": 256,
            "num_layer": 5,
            "drop_ratio": 0.0,
            "pool": "mean",
        },
        graph_transform_name=None,
        benchmark_order=81,
    )
    add(
        "unimol",
        UniMol,
        profiles=UNIMOL_PROFILES,
        geometry_requirement="required",
        geometry_role="pure_3d",
        default_parameters={
            "embed_dim": 64,
            "ffn_embed_dim": 128,
            "num_layers": 2,
            "num_heads": 2,
            "num_gaussian_kernels": 8,
            "dropout": 0.1,
            "attention_dropout": 0.1,
            "activation_dropout": 0.0,
            "pooler_dropout": 0.0,
            "max_seq_len": 512,
        },
        graph_transform_name="unimol_inputs",
        transform_output_fields=("pos",),
        benchmark_order=82,
    )
    add(
        "molebert",
        MoleBERT,
        profiles=(MOLEBERT_PROFILE,),
        default_parameters={
            "hidden_dim": 300,
            "num_layers": 5,
            "jk": "last",
            "dropout": 0.0,
            "pooling": "mean",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="molebert_inputs",
        transform_output_fields=("molebert_atom_attr", "molebert_bond_attr"),
        benchmark_order=83,
    )
    add(
        "graphmvp",
        GraphMVP,
        profiles=GRAPHMVP_PROFILES,
        default_parameters={
            "feature_profile": "simple",
            "hidden_dim": 300,
            "num_layers": 5,
            "jk": "last",
            "dropout": 0.0,
            "pooling": "mean",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="graphmvp_inputs",
        transform_output_fields=(
            "graphmvp_simple_atom_attr",
            "graphmvp_simple_bond_attr",
            "graphmvp_ogb_atom_attr",
            "graphmvp_ogb_bond_attr",
        ),
        benchmark_order=85,
    )
    add(
        "chemrl_gem",
        ChemRLGEM,
        profiles=GEM_PROFILES,
        default_parameters={
            "hidden_dim": 32,
            "num_layers": 8,
            "dropout": 0.5,
            "pooling": "mean",
            "head_layers": 2,
            "head_hidden_dim": 128,
            "head_dropout": 0.2,
            "pretrained_variant": "none",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="chemrl_gem_inputs",
        transform_output_fields=(
            "chemrl_gem_atom_attr",
            "chemrl_gem_edge_index",
            "chemrl_gem_bond_attr",
            "chemrl_gem_bond_length",
            "chemrl_gem_angle_edge_index",
            "chemrl_gem_bond_angle",
        ),
        geometry_requirement="required",
        geometry_role="hybrid",
        benchmark_order=86,
    )
    add(
        "kpgt",
        KPGT,
        profiles=KPGT_PROFILES,
        default_parameters={
            "d_g_feats": 768,
            "n_mol_layers": 12,
            "path_length": 5,
            "n_heads": 12,
            "d_hpath_ratio": 12,
            "n_ffn_dense_layers": 2,
            "input_drop": 0.0,
            "attn_drop": 0.1,
            "feat_drop": 0.1,
            "predictor_hidden_dim": 256,
            "predictor_num_layers": 2,
            "predictor_dropout": 0.0,
            "pretrained_checkpoint": None,
        },
        graph_transform_name="kpgt_inputs",
        transform_output_fields=(
            "kpgt_begin_end",
            "kpgt_bond_attr",
            "kpgt_node_indicator",
            "kpgt_triplet_label",
            "kpgt_attention_edge_index",
            "kpgt_path_index",
            "kpgt_virtual_path",
            "kpgt_self_loop",
            "kpgt_fingerprint",
            "kpgt_descriptor",
            "kpgt_token_count",
        ),
        benchmark_order=87,
    )
    add(
        "3d_infomax",
        ThreeDInfomax,
        profiles=INFOMAX_PROFILES,
        default_parameters={
            "hidden_dim": 70,
            "propagation_depth": 4,
            "aggregators": ("mean", "max", "min", "std"),
            "scalers": ("identity", "amplification", "attenuation"),
            "readout_aggregators": ("min", "max", "mean"),
            "residual": True,
            "mid_batch_norm": True,
            "last_batch_norm": True,
            "batch_norm_momentum": 0.1,
            "dropout": 0.0,
            "posttrans_layers": 1,
            "pretrans_layers": 1,
            "readout_batchnorm": True,
            "readout_hidden_dim": None,
            "readout_layers": 2,
            "pretrained_checkpoint": None,
        },
        graph_transform_name="three_d_infomax_inputs",
        transform_output_fields=(
            "three_d_infomax_atom_attr",
            "three_d_infomax_bond_attr",
        ),
        geometry_role="topology_2d",
        benchmark_order=88,
    )
    add(
        "pretrain_gnns",
        PretrainGNNs,
        profiles=(PRETRAIN_GNNS_PROFILE,),
        default_parameters={
            "num_layer": 5,
            "emb_dim": 300,
            "JK": "last",
            "drop_ratio": 0.0,
            "graph_pooling": "mean",
            "pretrained_variant": "none",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="pretrain_gnns_inputs",
        transform_output_fields=(
            "pretrain_gnns_atom_attr",
            "pretrain_gnns_bond_attr",
        ),
        benchmark_order=89,
    )
    add(
        "himol",
        HiMol,
        profiles=HIMOL_PROFILES,
        default_parameters={
            "num_layer": 5,
            "emb_dim": 512,
            "JK": "last",
            "drop_ratio": 0.5,
            "pretrained_variant": "none",
            "pretrained_checkpoint": None,
        },
        graph_transform_name="himol_inputs",
        transform_output_fields=HiMol.required_batch_fields,
        geometry_role="topology_2d",
        benchmark_order=91,
    )


__all__ = ["register_builtin_models"]
