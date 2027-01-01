"""Small independent TF1 graph under compat.v1, for the released GGNN backend."""

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow.compat.v1 as tf


def _evaluate(root, output, relations):
    tf.reset_default_graph()
    tf.set_random_seed(812)
    sys.path.insert(0, str(root))
    import mpnn

    model = mpnn.MPNN(mpnn.MPNN.default_hparams(), 13, 1, relations)
    rng = np.random.default_rng(121)
    atoms = rng.normal(size=(2, 3, 13)).astype(np.float32)
    atoms[1, 2, :] = 0
    adjacency = np.array(
        [[[0, 1, 0], [0, 0, 3], [relations, 0, 0]], [[0, 2, 0], [1, 0, 0], [0, 0, 0]]],
        dtype=np.int32,
    )
    if relations > 4:
        adjacency[0, 0, 2] = 6
        adjacency[0, 1, 0] = 7
        adjacency[0, 2, 1] = 10
    mask = np.array([[True, True, True], [True, True, False]])
    inputs = tf.constant(atoms)
    prediction = model.fprop(
        inputs, tf.constant(adjacency), tf.zeros(adjacency.shape), tf.constant(mask)
    )
    all_values = {
        variable.name.split(":")[0]: variable for variable in tf.trainable_variables()
    }
    all_values["prediction"] = prediction
    all_values["gradient"] = tf.gradients(tf.reduce_sum(prediction), inputs)[0]
    with tf.Session() as session:
        session.run(tf.global_variables_initializer())
        values = session.run(all_values)
    np.savez(
        output / f"mpnn_{relations}.npz",
        mask=mask,
        adjacency=adjacency,
        atoms=atoms,
        **values,
    )


if __name__ == "__main__":
    builtins.xrange = range
    tf.disable_v2_behavior()
    # The release only uses HParams as a field container in this branch.
    tf.contrib = SimpleNamespace(training=SimpleNamespace(HParams=SimpleNamespace))
    sys.modules["tensorflow"] = tf
    for relation_count in [4, 14]:
        _evaluate(Path(sys.argv[1]), Path(sys.argv[2]), relation_count)
