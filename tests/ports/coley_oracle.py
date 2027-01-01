"""Run the author's unpadded dense graph builder via Keras 2.15 on CPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

layers = tf.keras.layers


def _merge(values, *, mode, output_shape=None, name=None):
    if mode == "sum":
        return layers.Add()(values)
    return layers.Lambda(mode, output_shape=output_shape)(values)


def _builder(root, projections):
    def dense(*args, **kwargs):
        layer = layers.Dense(*args, **kwargs)
        projections.append(layer)
        return layer

    def inputs(*, shape, name):
        tensor = layers.Input(shape=shape)
        tensor._keras_shape = tuple(tensor.shape)
        return tensor

    keras = tf.keras
    backend = SimpleNamespace(
        sum=tf.reduce_sum,
        batch_dot=keras.backend.batch_dot,
        switch=tf.where,
        square=tf.square,
        is_nan=tf.math.is_nan,
        logical_not=tf.logical_not,
    )
    namespace = {
        "K": backend,
        "Input": inputs,
        "TimeDistributed": lambda layer, name: layers.TimeDistributed(layer),
        "merge": _merge,
        "Dense": dense,
        "Activation": lambda activation, name: layers.Activation(activation),
        "Lambda": lambda fn, output_shape, name: layers.Lambda(
            fn, output_shape=output_shape
        ),
        "Dropout": layers.Dropout,
        "sizeAttributeVectors": lambda molecular_attributes: (32, 8),
        "Model": lambda input, output: keras.Model(input, output[0]),
        "Adam": keras.optimizers.legacy.Adam,
        "Adadelta": keras.optimizers.legacy.Adadelta,
    }
    path = root / "main/core.py"
    code = path.read_text(encoding="utf-8")
    selected = code[code.index("def mse_no_NaN") : code.index("def save_model")]
    selected = selected.replace(
        "print(all_mat_features[d]._keras_shape)", "print(all_mat_features[d].shape)"
    )
    exec(compile(selected, str(path), "exec"), namespace)
    return namespace["build_model"]


def _run(root, work, classification):
    projections = []
    builder = _builder(root, projections)
    settings = {
        "depth": 5,
        "embedding_size": 512,
        "molecular_attributes": True,
        "hidden": 50,
        "dr1": 0.5,
        "dr2": 0.5,
    }
    if classification:
        settings.update(
            hidden=1200,
            hidden2=600,
            output_activation="sigmoid",
            output_size=12,
            optimizer="adadelta",
            loss="custom",
            dr1=0.0,
            dr2=0.0,
        )
    model = builder(**settings)
    tensors = [
        variable for layer in projections for variable in layer.trainable_variables
    ]
    assert len(tensors) == len(model.trainable_variables)
    tag = "cls" if classification else "reg"
    with np.load(work / f"{tag}_inputs.npz") as data:
        for index, variable in enumerate(tensors):
            variable.assign(data[f"w{index}"])
        with tf.GradientTape() as tape:
            results = []
            for row in range(len(data["targets"])):
                inputs = [data[f"{key}{row}"][None] for key in ("x", "adj", "bonds")]
                results.append(model(inputs, training=False))
            prediction = tf.concat(results, 0)
            targets = tf.constant(data["targets"])
            if classification:
                loss = tf.reduce_mean(model.loss(targets, prediction))
            else:
                loss = tf.reduce_mean(tf.square(prediction - targets))
        gradients = tape.gradient(loss, tensors)
    result = {f"g{i}": grad.numpy() for i, grad in enumerate(gradients)}
    np.savez(
        work / f"{tag}_expected.npz",
        prediction=prediction.numpy(),
        loss=loss.numpy(),
        **result,
    )


if __name__ == "__main__":
    for binary in (False, True):
        _run(Path(sys.argv[1]), Path(sys.argv[2]), binary)
