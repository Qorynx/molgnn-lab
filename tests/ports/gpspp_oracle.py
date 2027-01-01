"""Run the author's TensorFlow modules on CPU, one equal-size molecule per pack."""

import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
import yaml
from scipy.sparse.csgraph import shortest_path

_MOLECULES = ("C[C@H](F)c1ccccc1", "N/C=C/c1ccccc1", "CC(=O)c1ccccc1")


class CPUNorm(tf.keras.layers.LayerNormalization):
    def call(self, inputs, training=None):
        return super().call(inputs)


def _compatibility(root):
    sys.path.insert(0, str(root))
    sys.modules["tensorflow.python"].ipu = SimpleNamespace(
        nn_ops=SimpleNamespace(gelu=tf.nn.gelu)
    )
    sys.modules["xpu"] = SimpleNamespace(
        Dropout=tf.keras.layers.Dropout,
        LayerNormalization=CPUNorm,
        gelu=tf.nn.gelu,
        call_outlined_function=lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )
    sys.modules["ogb.lsc"] = SimpleNamespace(PCQM4Mv2Dataset=object)
    sys.modules["ogb.utils.url"] = SimpleNamespace(download_url=None)
    sys.modules["pandas"] = SimpleNamespace()

    def floyd(adjacency):
        distances = shortest_path(adjacency, directed=False, unweighted=True)
        return np.where(np.isfinite(distances), distances, 510).astype(np.int64), None

    sys.modules["data_utils.feature_generation.path_algorithms"] = SimpleNamespace(
        floyd_warshall=floyd
    )


def _features(smiles, config, pos):
    from data_utils.feature_generation import generic_features as source
    from data_utils.feature_generation.laplacian_features import get_laplacian_features
    from data_utils.feature_generation.random_walk_features import (
        get_random_walk_landing_probs,
    )
    from data_utils.pcq_dataset_28features import smiles2graph_large
    from data_utils.utils import normalize_atom_distances

    graph = smiles2graph_large(smiles)
    graph["node_feat"], graph["edge_feat"] = source.trim_chemical_features(
        graph, config
    )
    features = config["features"]
    bonds, src, dst = source.get_send_rcv_from_dataset(
        graph, features["senders_receivers"]
    )
    values, vectors = get_laplacian_features(graph, **features["laplacian_eig"])
    walks = get_random_walk_landing_probs(
        graph["edge_index"], graph["num_nodes"], **features["random_walk"]
    )
    distances, _ = source._preprocess_item_atom_distances(pos)
    return {
        "node_feat": graph["node_feat"],
        "edge_feat": bonds,
        "senders": src,
        "receivers": dst,
        "lap_eig_vals": values,
        "lap_eig_vecs": vectors,
        "random_walk_landing_probs": walks,
        "shortest_path_distances": source.get_shortest_path_distances_from_dataset(
            graph, {"max_shortest_path_distance": 100}
        )[0],
        "centrality_encoding": source.get_centrality_encoding_from_dataset(graph, {})[
            0
        ],
        "atom_distances": normalize_atom_distances(distances, "mean_only"),
        "ogb_bond_lengths": source.calculate_bond_lengths(pos, src, dst),
        "node_graph_idx": np.zeros(len(values), np.int32),
        "edge_graph_idx": np.zeros(len(bonds), np.int32),
    }


def _inputs(config, work):
    coordinates = np.random.default_rng(230).normal(size=(3, 9, 3)).astype(np.float32)
    records = [
        _features(smiles, config, pos)
        for smiles, pos in zip(_MOLECULES, coordinates, strict=True)
    ]
    data = {name: np.stack([item[name] for item in records]) for name in records[0]}
    np.savez(work / "graphs.npz", **data, positions=coordinates, smiles=_MOLECULES)
    for index, group in enumerate(config["input_masking_groups"]):
        for feature in (
            "shortest_path_distances",
            "ogb_bond_lengths",
            "atom_distances",
        ):
            if feature not in group:
                data[feature][index] = -128
    return {
        name: tf.constant(
            values, dtype=tf.float32 if values.dtype.kind == "f" else tf.int32
        )
        for name, values in data.items()
    }


def _layers(inputs, cfg):
    from model.encoders.base_encoder import BaseEncoder, ConcatFeatures
    from model.gnn.layers import DecoderLayer, Dense
    from model.hybrid.layers import GPSLayer, build_gnn_mlps

    node, edge, glob, encoder, decoder = build_gnn_mlps(
        activation_function=cfg["layer"]["activation_function"],
        expand_first_hidden=True,
        mlp_norm=cfg["layer"]["mlp_norm"],
        node_latent=16,
        node_exp_ratio=4,
        node_mlp_layers=2,
        node_prenorm=False,
        edge_latent=8,
        edge_exp_ratio=4,
        edge_mlp_layers=2,
        edge_prenorm=False,
        global_latent=4,
        global_exp_ratio=4,
        global_mlp_layers=2,
        global_prenorm=False,
        encoder_latent=4,
        encoder_exp_ratio=2,
        encoder_mlp_layers=2,
        encoder_prenorm=True,
        encoder_act_fn="relu",
        decoder_mlp_layers=2,
        decoder_hidden=16,
        decoder_prenorm=False,
        weight_dtype="float32",
    )
    node_sizes = [119, 9, 18, 10, 12, 12, 10, 6, 2, 2, 3]
    edge_sizes = [5, 6, 2]
    embedder = BaseEncoder(
        inputs,
        partial(node, False, "atoms"),
        partial(edge, False, "bonds"),
        partial(encoder, False, "extra"),
        use_globals=True,
        use_edges=True,
        n_embedding_channels=8,
        n_attn_heads=4,
        global_latent=4,
        encoder_latent=4,
        micro_batch_size=3,
        n_nodes_per_pack=61,
        n_edges_per_pack=18,
        n_graphs_per_pack=1,
        node_feature_dims=node_sizes,
        edge_feature_dims=edge_sizes,
        max_shortest_path_distance=100,
        num_gaussian_kernels=12,
        gaussian_kernel_init=(0.0, 1.5),
        gaussian_kernel_scale=0.1,
        gaussian_kernel_epsilon=0.01,
        use_distance_sum_feature=True,
        masked_features=cfg["dataset"]["input_masking_groups"][-1],
    )
    combine = ConcatFeatures(
        node_latent=16,
        edge_latent=8,
        use_edges=True,
        concat_mode="concat_all",
        input_names=embedder(inputs, training=False).keys(),
    )
    blocks = [
        GPSLayer(
            partial(node, False, "node"),
            partial(edge, False, "edge"),
            partial(glob, False, "global"),
            micro_batch_size=3,
            nodes_per_pack=9,
            edges_per_pack=18,
            graphs_per_pack=1,
            node_latent=16,
            ffn_dim=64,
            n_attn_heads=4,
            attention_dropout_rate=0.0,
            ffn_dropout_rate=0.0,
            gnn_output_dropout_rate=0.0,
            mhsa_output_dropout_rate=0.0,
            ffn_output_dropout_rate=0.0,
            gnn_node_dropout=0.0,
            gnn_edge_dropout=0.0,
            gnn_global_dropout=0.0,
            gnn_edge_dropout_loc=cfg["model"]["edge_dropout_loc"],
            use_edges=True,
            use_globals=True,
            gather_from="both",
            scatter_to="both",
            aggregators=["sum"],
            concat_globals_to=["nodes", "edges"],
            direct_neighbour_aggregation=True,
            node_combine_method="concat",
            rn_multiplier="none",
            gather_scatter="debug",
            layer_spec={"MPNN", "MHSA", "FFN"},
            skip_global_out=last,
            graph_dropout_rate=0.0,
            override_graph_dropout_rate=SimpleNamespace(MPNN=0.0, MHSA=None, FFN=None),
            layer_depth_frac=float(last),
            hybrid_mpnn_extra_node_residual=False,
        )
        for last in (False, True)
    ]
    output = DecoderLayer(
        decoder_mode="node",
        n_graphs_per_pack=1,
        gather_scatter="debug",
        decoder_model_fn=decoder,
        noisy_node_model=Dense,
        use_edges=True,
        use_globals=True,
        noisy_nodes=True,
        noisy_edges=True,
        node_feature_sum=sum(node_sizes),
        edge_feature_sum=sum(edge_sizes),
    )
    return embedder, combine, blocks, output, node_sizes, edge_sizes


def _mapping(encoder, concat, blocks, output):
    parameters = {}

    def pair(name, layer):
        parameters[name + ".weight"], parameters[name + ".bias"] = (
            layer.trainable_weights
        )

    def mlp(name, layer):
        pair(name + ".linear1", layer.Dense_layers[0])
        pair(name + ".hidden_norm", layer.Norm_layers[0])
        pair(name + ".linear2", layer.Dense_layers[1])

    for domain, tables, layer in (
        ("atoms", encoder.atom_encoder, encoder.node_model),
        ("bonds", encoder.bond_encoder, encoder.edge_model),
    ):
        for idx, table in enumerate(tables.embeddings):
            parameters[f"encoder.{domain}.tables.{idx}.weight"] = table.embeddings
        mlp(f"encoder.{domain}.project", layer)
    for name, layer in (
        ("eigenvalues", encoder.lap_eig_val_encodings),
        ("eigenvectors", encoder.lap_eig_vec_encodings),
        ("walks", encoder.random_walk_encodings),
        ("bond_lengths", encoder.ogb_bond_lengths_encodings),
    ):
        for index, item in enumerate(
            (
                layer.prenorm_layer,
                layer.Dense_layers[0],
                layer.Norm_layers[0],
                None,
                layer.Dense_layers[1],
            )
        ):
            if item is not None:
                pair(f"encoder.{name}.{index}", item)
    for name, rbf in (
        ("dist_rbf", encoder.atom_distances_encoder),
        ("bond_rbf", encoder.ogb_bond_lengths_encoder),
    ):
        parameters["encoder." + name + ".means"] = rbf.gaussian_mean
        parameters["encoder." + name + ".widths"] = rbf.gaussian_std
    parameters["encoder.centrality.weight"] = encoder.centrality_encoder.embeddings
    parameters["encoder.spd.weight"] = (
        encoder.shortest_path_distances_encoder.embedding.embeddings
    )
    parameters["encoder.globals.weight"] = encoder.global_latent.embeddings
    parameters["encoder.distance_sum.weight"] = encoder.atom_distances_sum_mlp.W
    pair("encoder.dist_mlp.0", encoder.atom_distances_gaussian_mlp.Dense_layers[0])
    pair("encoder.dist_mlp.2", encoder.atom_distances_gaussian_mlp.Dense_layers[1])
    pair("encoder.nodes", concat.node_mlp)
    pair("encoder.edges", concat.edge_mlp)
    for index, layer in enumerate(blocks):
        prefix = f"blocks.{index}."
        local = layer.gnn_module
        mlp(prefix + "local_mpnn.node_model", local.node_model)
        mlp(prefix + "local_mpnn.edge_model", local.edge_model)
        if not local.skip_global_out:
            mlp(prefix + "local_mpnn.global_model", local.global_model_fn)
        attention = layer.transformer_module
        for channel, projection in (
            ("query", attention.q),
            ("key", attention.k),
            ("value", attention.v),
            ("output", attention.projection),
        ):
            pair(prefix + "attention." + channel + "_projection", projection)
        pair(prefix + "feed_forward.linear1", layer.FFN.dense1)
        pair(prefix + "feed_forward.linear2", layer.FFN.dense2)
        pair(prefix + "attention_norm", layer.transformer_norm)
        pair(prefix + "local_norm", layer.gnn_norm)
        pair(prefix + "ffn_norm", layer.ffn_norm)
    mlp("decoder", output.decoder_model)
    pair("node_aux", output.node_aux_layer)
    pair("edge_aux", output.edge_aux_layer)
    return parameters


def _run(root, work):
    _compatibility(root)
    from model.gnn.losses_and_metrics import LossNoisyNodes, MaskedMeanAbsoluteError

    tf.keras.utils.set_random_seed(23)
    cfg = yaml.safe_load((root / "configs/GPS_PCQ_16gps_44M.yaml").read_text())
    inputs = _inputs(cfg["dataset"], work)
    encoder, concat, blocks, decoder, node_sizes, edge_sizes = _layers(inputs, cfg)
    data = {}
    with tf.GradientTape() as tape:
        state = concat(encoder(inputs, training=False))
        data["bias"] = tf.transpose(state[7], (0, 2, 3, 1))
        for index, layer in enumerate([None, *blocks]):
            if layer is not None:
                state = layer(state, training=False)
            data[f"nodes{index}"] = state[0]
            data[f"edges{index}"] = state[1]
            data[f"global{index}"] = state[4]
        main, nodes, edges = decoder(state)
        target = tf.reshape(tf.constant([1.0, -2.0, 0.5]), (3, 1, 1))
        primary = MaskedMeanAbsoluteError(target, main)
        node_loss = LossNoisyNodes(
            inputs["node_feat"], nodes, method="split_softmax", vocab_size=node_sizes
        )
        edge_loss = LossNoisyNodes(
            inputs["edge_feat"], edges, method="split_softmax", vocab_size=edge_sizes
        )
        loss = primary + 1.2 * node_loss + 1.2 * edge_loss
    data.update(
        prediction=main, node_logits=nodes, edge_logits=edges, loss=loss, target=target
    )
    parameters = _mapping(encoder, concat, blocks, decoder)
    assert len(parameters) == sum(
        len(layer.trainable_variables) for layer in (encoder, concat, *blocks, decoder)
    )
    gradients = tape.gradient(loss, list(parameters.values()))
    for (name, var), grad in zip(parameters.items(), gradients, strict=True):
        array = var.numpy()
        gradient = tf.convert_to_tensor(grad).numpy()
        transpose = array.ndim == 2 and "embeddings" not in var.name
        data["param_" + name] = array.T if transpose else array
        data["grad_" + name] = gradient.T if transpose else gradient
    np.savez(work / "oracle.npz", **data)


if __name__ == "__main__":
    _run(Path(sys.argv[1]), Path(sys.argv[2]))
