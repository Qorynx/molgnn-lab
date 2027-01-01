"""Execute SchNet 0.1.1 with TensorFlow's v1 API and the reference ASE neighborhood code."""

import os
import sys
from pathlib import Path

import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
sys.modules["tensorflow"] = tf
root = Path(sys.argv[1])
work = Path(sys.argv[2])
sys.path[:0] = [str(root / "src"), os.environ["MOLGNN_ASE"]]

from ase import Atoms
from schnet.atoms import collect_neighbors, stats_per_atom
from schnet.forces import calculate_errors
from schnet.models import SchNet


def _parameters(model):
    yield model.atom_embedding.embeddings.W
    for block in model.interaction_blocks:
        yield block.cfconv.in2fac.W
        for dense in (
            block.filternet.dense1,
            block.filternet.dense2,
            block.cfconv.fac2out,
            block.dense,
        ):
            yield dense.W
            yield dense.b
    for dense in (model.dense1, model.dense2):
        yield dense.W
        yield dense.b
    yield model.e0.embeddings.W


def _compare(data, with_ref):
    tf.reset_default_graph()
    positions = data["positions"]
    numbers = data["numbers"]
    labels = data["labels"]
    split = data["split"]
    reference = data["ref"] if with_ref else None
    mean, std = stats_per_atom(
        labels.astype(float), np.split(numbers, [split[0]]), False, reference
    )
    model = SchNet(3, 24, 16, 20.0, mean, std, atomref=reference, return_features=True)
    mappings = []
    for rows in np.split(np.arange(len(numbers)), split):
        graph = Atoms(numbers=numbers[rows], positions=positions[rows])
        _, dest, src, _, _, _, _ = collect_neighbors(graph, 20.0)
        mappings.append(np.stack([rows[src], rows[dest]], axis=0))
    edges = np.concatenate(mappings, axis=1).astype(np.int32)
    src, dest = edges
    xyz = tf.constant(positions)
    graph_id = tf.constant(data["batch"].astype(np.int32))
    site = tf.range(edges.shape[1])
    offsets = tf.zeros((edges.shape[1], 3))
    args = (
        numbers.astype(np.int32),
        xyz,
        offsets,
        dest,
        src,
        src,
        graph_id,
        dest,
        site,
        1.0,
    )
    prediction, atoms, final, interactions = model(
        *(tf.convert_to_tensor(arg) for arg in args)
    )
    rbf = model.rbf(model.dist(xyz, offsets, dest, src))
    params = list(_parameters(model))
    assert len(params) == len(tf.trainable_variables())
    loss, _ = calculate_errors(
        prediction, None, {"U": labels}, "U", "none", 1.0, True, False
    )
    gradients = tf.gradients(loss, [xyz, *params])
    tensors = {
        "output": prediction,
        "atoms": atoms,
        "states": final,
        "radial": rbf,
        "loss": loss,
        "mean": model.mean_per_atom,
        "std": model.std_per_atom,
        "delta": tf.stack(interactions),
        **{f"g{i}": tf.convert_to_tensor(grad) for i, grad in enumerate(gradients)},
    }
    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        session.run([param.assign(data[f"w{i}"]) for i, param in enumerate(params)])
        np.savez(work / f"tf-{with_ref}.npz", edges=edges, **session.run(tensors))


for use_ref in (False, True):
    with np.load(work / f"inputs-{use_ref}.npz") as inputs:
        _compare(inputs, use_ref)
