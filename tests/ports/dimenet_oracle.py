"""Run with TensorFlow 2.15 and NumPy 1.23 in an isolated process."""

import inspect
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml


def _inputs(work):
    from dimenet.training.data_container import DataContainer

    path = work / "graphs.npz"
    np.savez(
        path,
        id=np.array([0, 1]),
        N=np.array([4, 3], dtype=np.int32),
        Z=np.array([1, 6, 7, 8, 6, 8, 9], dtype=np.int32),
        R=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.2, 0.4, 0.1],
                [0.2, 1.5, -0.5],
                [5.0, 0.0, 0.0],
                [-0.5, 0.1, 0.3],
                [1.3, 0.7, 0.4],
                [0.0, 1.3, 1.5],
            ],
            dtype=np.float32,
        ),
        U0=np.array([-1.5, 2.2], dtype=np.float32),
    )
    data = DataContainer(path, 5.0, ["U0"])[[0, 1]]
    return {
        key: tf.constant(value)
        for key, value in data.items()
        if key not in ("targets", "id", "N")
    }


def _run(root, work, variant, inputs):
    from dimenet.model.dimenet import DimeNet
    from dimenet.model.dimenet_pp import DimeNetPP

    plus = variant == "dimenet_pp"
    model_type = DimeNetPP if plus else DimeNet
    config = yaml.safe_load(
        (root / ("config_pp.yaml" if plus else "config.yaml")).read_text(
            encoding="utf8"
        )
    )
    options = inspect.signature(model_type).parameters
    model = model_type(
        num_targets=1, **{key: value for key, value in config.items() if key in options}
    )
    model(inputs)
    checkpoint = str(root / "pretrained" / variant / "U0" / "ckpt")
    model.load_weights(checkpoint).assert_existing_objects_matched()
    arrays = {key: value.numpy() for key, value in inputs.items()}
    arrays.update(
        {
            key.removesuffix("/.ATTRIBUTES/VARIABLE_VALUE"): tf.train.load_variable(
                checkpoint, key
            )
            for key, _ in tf.train.list_variables(checkpoint)
            if key.endswith("/.ATTRIBUTES/VARIABLE_VALUE")
        }
    )
    with tf.GradientTape() as tape:
        tape.watch(inputs["R"])
        prediction = model(inputs)
        total = tf.reduce_sum(prediction)
    grads = tape.gradient(
        total, [inputs["R"], model.rbf_layer.frequencies, model.emb_block.embeddings]
    )
    arrays["prediction"] = prediction.numpy()
    for name, grad in zip(
        ("coordinates", "frequencies", "embeddings"), grads, strict=True
    ):
        arrays[f"gradient_{name}"] = tf.convert_to_tensor(grad).numpy()

    dest, src = inputs["idnb_i"], inputs["idnb_j"]
    incoming, outgoing = inputs["id_expand_kj"], inputs["id_reduce_ji"]
    distances = model.calculate_interatomic_distances(inputs["R"], dest, src)
    angles = model.calculate_neighbor_angles(
        inputs["R"], inputs["id3dnb_i"], inputs["id3dnb_j"], inputs["id3dnb_k"]
    )
    rbf = model.rbf_layer(distances)
    sbf = model.sbf_layer([distances, angles, incoming])
    messages = model.emb_block([inputs["Z"], rbf, dest, src])
    arrays.update(
        rbf=rbf.numpy(),
        sbf=sbf.numpy(),
        angles=angles.numpy(),
        embedding=messages.numpy(),
    )
    for index, interaction in enumerate(model.int_blocks):
        messages = interaction([messages, rbf, sbf, incoming, outgoing])
        arrays[f"messages_{index}"] = messages.numpy()
    print(variant, len(arrays), prediction.numpy())
    np.savez(work / f"{variant}.npz", **arrays)


def main(root, work):
    sys.path.insert(0, str(root))
    inputs = _inputs(work)
    for variant in ("dimenet", "dimenet_pp"):
        _run(root, work, variant, inputs)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
