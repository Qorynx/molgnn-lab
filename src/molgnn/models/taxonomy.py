"""Built-in labels adapted from tong-hop-ca-ba-taxonomy.pdf, pp. 1-2.

The four axes describe architectural lineage, not checkpoint state or a
configuration-dependent runtime contract. Families are overlapping shortcuts.
Local scope/geometry adaptations are recorded in notes, never hidden by tags.
"""

from types import MappingProxyType

from ..taxonomy import ModelTaxonomy


def _labels(
    families: str,
    propagation: str,
    structure: str,
    representation: str,
    scope: str,
    notes: str = "",
) -> ModelTaxonomy:
    return ModelTaxonomy(
        *(
            tuple(value.split())
            for value in (families, propagation, structure, representation, scope)
        ),
        notes=notes,
    )


BUILTIN_TAXONOMY = MappingProxyType(
    {
        "gcn_baseline": _labels(
            "convolution mpnn", "graph_convolution", "2d", "atom", "local"
        ),
        "neural_fingerprint": _labels(
            "convolution mpnn", "neighborhood_convolution", "2d", "atom", "local"
        ),
        "molecular_graph_embedding": _labels(
            "convolution mpnn", "graph_convolution", "2d", "atom", "local"
        ),
        "mpnn": _labels("mpnn", "message_passing", "2d bond", "atom edge", "local"),
        "mpnn_3d_distance_bins": _labels(
            "mpnn geometric",
            "message_passing",
            "2d 3d_distance",
            "atom edge",
            "local",
            "Explicit distance-bin variant, distinct from mpnn.",
        ),
        "potentialnet": _labels(
            "mpnn geometric",
            "staged_message_passing",
            "covalent noncovalent",
            "atom",
            "local multi_stage",
            "Spatial stage depends on configuration; geometry is optional.",
        ),
        "dmpnn": _labels(
            "mpnn", "directed_message_passing", "2d bond", "directed_bond", "local"
        ),
        "ampnn": _labels(
            "mpnn attention",
            "attention_message_passing",
            "2d bond",
            "atom edge",
            "local",
        ),
        "emnn": _labels(
            "mpnn", "edge_message_passing", "2d bond", "directed_bond", "local"
        ),
        "attentivefp": _labels(
            "mpnn attention",
            "attention_message_passing",
            "2d bond",
            "atom",
            "local graph_readout",
        ),
        "resgat": _labels(
            "mpnn attention",
            "attention_message_passing",
            "2d",
            "atom",
            "local multi_hop",
        ),
        "hignn": _labels(
            "mpnn hierarchical attention",
            "hierarchical_message_passing",
            "2d fragment",
            "atom fragment",
            "hierarchical",
        ),
        "hmgnn": _labels(
            "mpnn attention",
            "heterogeneous_message_passing",
            "multi_relational",
            "heterogeneous_node heterogeneous_edge",
            "local",
            "Attention is order/view fusion, not transformer self-attention.",
        ),
        "mvgnn_cross": _labels(
            "mpnn multiview",
            "cross_view_message_passing",
            "2d",
            "atom bond",
            "local cross_view",
        ),
        "trimnet_2020": _labels(
            "mpnn attention",
            "triplet_message_passing",
            "2d triplet",
            "higher_order",
            "local",
            "Triplet attention is not a requirement for 3D coordinates.",
        ),
        "weave": _labels(
            "mpnn",
            "atom_pair_message_passing",
            "2d pair",
            "atom pair",
            "local",
            "Atom-pair updates; not a transformer.",
        ),
        "schnet": _labels(
            "mpnn convolution geometric",
            "geometric_message_passing",
            "3d_distance",
            "atom",
            "local",
        ),
        "mgcn": _labels(
            "mpnn convolution geometric",
            "geometric_convolution",
            "3d_distance",
            "multilevel_atom",
            "local",
        ),
        "dimenet": _labels(
            "mpnn geometric",
            "directional_message_passing",
            "3d_distance angle",
            "triplet",
            "local",
        ),
        "dimenet_pp": _labels(
            "mpnn geometric",
            "directional_message_passing",
            "3d_distance angle",
            "triplet",
            "local",
        ),
        "spherenet": _labels(
            "mpnn geometric",
            "spherical_message_passing",
            "3d_distance angle torsion",
            "higher_order",
            "local",
        ),
        "mxmnet": _labels(
            "mpnn geometric multiview",
            "multiplex_message_passing",
            "2d 3d_distance angle",
            "multi_graph",
            "local global",
        ),
        "painn": _labels(
            "mpnn geometric equivariant",
            "equivariant_message_passing",
            "3d",
            "scalar vector",
            "local",
        ),
        "egnn": _labels(
            "mpnn geometric equivariant",
            "equivariant_message_passing",
            "3d_coordinates",
            "atom coordinate",
            "local",
        ),
        "gemnet_t": _labels(
            "mpnn geometric",
            "directional_message_passing",
            "3d_distance angle",
            "edge triplet",
            "local",
        ),
        "gemnet_q": _labels(
            "mpnn geometric",
            "directional_message_passing",
            "3d_distance angle torsion",
            "edge triplet quadruplet",
            "local",
        ),
        "eqgat": _labels(
            "mpnn attention geometric equivariant",
            "equivariant_attention_message_passing",
            "3d",
            "scalar vector",
            "local",
        ),
        "equiformer": _labels(
            "mpnn transformer attention geometric equivariant",
            "equivariant_transformer",
            "3d",
            "equivariant_atom",
            "geometric",
            "Local runtime uses radius-graph attention, not dense all-atom attention.",
        ),
        "visnet": _labels(
            "mpnn attention geometric equivariant",
            "vector_scalar_message_passing",
            "3d",
            "scalar vector",
            "local",
        ),
        "ewaldmp": _labels(
            "mpnn geometric",
            "long_range_message_passing",
            "3d long_range_physics",
            "atom",
            "local long_range",
        ),
        "mat": _labels(
            "transformer attention geometric",
            "transformer",
            "2d distance",
            "atom",
            "global",
            "Distance-aware attention; the current registry requires geometry (required/hybrid).",
        ),
        "graphormer": _labels(
            "transformer attention",
            "transformer",
            "2d structural_encoding",
            "atom",
            "global",
        ),
        "transformer_m": _labels(
            "transformer attention geometric multiview pretrained",
            "transformer",
            "2d 3d",
            "atom",
            "global cross_view",
            "Local default channel_policy=2d; hybrid must be explicit. Pretraining lineage does not imply loaded weights.",
        ),
        "gpspp": _labels(
            "mpnn transformer attention",
            "message_passing transformer",
            "2d structural_encoding",
            "atom edge",
            "local global",
        ),
        "dgt": _labels(
            "transformer attention multiview",
            "dual_graph_transformer",
            "2d atom_bond_graph",
            "atom bond",
            "global dual_view",
            "Local transform uses topology-derived geometry proxies, not conformer coordinates.",
        ),
        "pretrain_gnns": _labels(
            "mpnn pretrained", "gnn_backbone", "2d", "atom graph", "local graph_readout"
        ),
        "grover": _labels(
            "mpnn transformer attention pretrained multiview",
            "message_passing transformer",
            "2d bond",
            "atom bond",
            "local global",
        ),
        "molclr_gin": _labels("mpnn pretrained", "gin", "2d", "atom graph", "local"),
        "molclr_gcn": _labels(
            "mpnn convolution pretrained",
            "graph_convolution",
            "2d",
            "atom graph",
            "local",
        ),
        "graphmvp": _labels(
            "mpnn pretrained multiview geometric",
            "multi_view_gnn",
            "2d 3d",
            "multi_view",
            "cross_view",
            "Registry downstream predictor uses 2D topology; 3D is a pretraining view.",
        ),
        "kpgt": _labels(
            "transformer attention pretrained",
            "graph_transformer",
            "2d chemical_knowledge",
            "bond_node graph",
            "global",
        ),
        "chemrl_gem": _labels(
            "mpnn pretrained geometric",
            "geometry_enhanced_message_passing",
            "atom bond angle",
            "higher_order",
            "local",
        ),
        "3d_infomax": _labels(
            "mpnn pretrained multiview geometric",
            "cross_view_gnn",
            "2d 3d",
            "multi_view",
            "cross_view",
            "Registry downstream encoder uses 2D topology; 3D is a pretraining view.",
        ),
        "molebert": _labels(
            "mpnn pretrained",
            "tokenized_gnn",
            "2d",
            "atom token graph",
            "local graph_readout",
        ),
        "pvd_torchmd_et": _labels(
            "mpnn transformer attention geometric equivariant pretrained",
            "equivariant_attention_message_passing",
            "3d_conformation",
            "scalar vector",
            "local",
            "Corrected whitening is default; whitened_source retains legacy limitations.",
        ),
        "unimol": _labels(
            "transformer attention geometric pretrained",
            "3d_transformer",
            "3d_geometry",
            "atom pair",
            "global",
        ),
        "himol": _labels(
            "mpnn hierarchical pretrained",
            "hierarchical_message_passing",
            "2d motif",
            "atom motif molecule",
            "hierarchical",
        ),
        "himnet": _labels(
            "mpnn hierarchical",
            "hierarchical_interaction_message_passing",
            "2d fragment",
            "atom fragment molecule",
            "hierarchical",
        ),
        "fragnet": _labels(
            "mpnn attention hierarchical",
            "hierarchical_message_passing",
            "2d fragment",
            "atom bond fragment",
            "hierarchical",
        ),
    }
)
