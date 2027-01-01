"""Execute the author's classification loop against the sparse port."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from source_oracles import (
    assert_source_hashes,
    attentivefp_namespace,
    attentivefp_notebook_train,
    attentivefp_padded_inputs,
    attentivefp_parameter_mapping,
    legacy_root,
)
from torch import nn
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.models.attentivefp_2020 import AttentiveFP
from molgnn.models.attentivefp_features import add_attentivefp_features
from molgnn.models.attentivefp_objective import AttentiveFPClassificationObjective
from molgnn.models.attentivefp_profiles import ATTENTIVEFP_CLASSIFICATION_PROFILES
from molgnn.tasks import BinaryClassificationTaskAdapter


@pytest.fixture(scope="module")
def source():
    root = legacy_root() / "AttentiveFP-master"
    for profile in ATTENTIVEFP_CLASSIFICATION_PROFILES:
        assert_source_hashes(root, profile)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield root, attentivefp_namespace(root)
    torch.set_num_threads(threads)


def _classification_graphs():
    labels = [[0, 1, -1], [1, -1, -1], [0, 0, -1], [0, -1, -1]]
    return [
        add_attentivefp_features(
            featurize_smiles(
                smiles,
                targets=target,
                target_mask=[value != -1 for value in target],
                sample_id=index,
            )
        )
        for index, (smiles, target) in enumerate(
            zip(("CCO", "CCN", "CC", "[He]"), labels, strict=True)
        )
    ]


@pytest.mark.parametrize(
    "profile", ATTENTIVEFP_CLASSIFICATION_PROFILES, ids=lambda profile: profile.name
)
def test_classification_matches_notebook_backward_and_adam(source, profile):
    root, namespace = source
    torch.manual_seed(12)
    graphs = _classification_graphs()
    batch = Batch.from_data_list(graphs)
    # Dense padding and sparse edges consume dropout RNG differently. Disable
    # dropout for this mapped-weight oracle; lifecycle tests use source dropout.
    parameters = {**profile.parameters, "dropout": 0.0}
    local = AttentiveFP(153, 14, num_targets=3, **parameters)
    reference = namespace["Fingerprint"](
        parameters["num_atom_layers"],
        parameters["num_molecule_layers"],
        39,
        10,
        parameters["hidden_dim"],
        6,
        0.0,
    )
    mapping = attentivefp_parameter_mapping(local)
    reference.load_state_dict(
        {mapping[name]: value for name, value in local.state_dict().items()}
    )
    objective = AttentiveFPClassificationObjective(
        ("a", "b", "c"), ((7, 3), (2, 8), (4, 4))
    )
    output = local.forward_training(batch)
    _, expected = reference(*attentivefp_padded_inputs(graphs))
    paired = expected.reshape(-1, 3, 2)
    torch.testing.assert_close(
        output.components["class_logits"], paired, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(output.prediction.sigmoid(), paired.softmax(-1)[..., 1])
    result = objective(output, batch.y, batch.y_mask, BinaryClassificationTaskAdapter())
    assert result is not None and set(result.terms) == {"a", "b"}
    local_optimizer = torch.optim.Adam(
        local.parameters(),
        lr=profile.training["learning_rate"],
        weight_decay=profile.training["weight_decay"],
    )
    reference_optimizer = torch.optim.Adam(
        reference.parameters(),
        lr=profile.training["learning_rate"],
        weight_decay=profile.training["weight_decay"],
    )
    result.loss.backward()
    local_optimizer.step()
    by_smiles = {graph.smiles: graph for graph in graphs}

    def get_inputs(smiles, _features):
        return (*attentivefp_padded_inputs([by_smiles[value] for value in smiles]), {})

    notebook = next(path for path in profile.source_files if path.endswith(".ipynb"))
    train = attentivefp_notebook_train(
        root / notebook,
        {
            "torch": torch,
            "np": np,
            "epoch": 0,
            "batch_size": 4,
            "tasks": objective.target_names,
            "per_task_output_units_num": 2,
            "feature_dicts": {},
            "get_smiles_array": get_inputs,
        },
    )
    frame = pd.DataFrame(batch.y.numpy(), columns=objective.target_names)
    frame = frame.mask(~batch.y_mask.numpy(), -1)
    frame["cano_smiles"] = [graph.smiles for graph in graphs]
    frame["smiles"] = frame["cano_smiles"]
    criteria = [nn.CrossEntropyLoss(weight) for weight in objective.weights]
    train(reference, frame, reference_optimizer, criteria)
    expected_parameters = dict(reference.named_parameters())
    for name, parameter in local.named_parameters():
        counterpart = expected_parameters[mapping[name]]
        torch.testing.assert_close(
            parameter.grad, counterpart.grad, rtol=3e-4, atol=2e-6
        )
        # Float32 reductions can differ below 1e-9. Adam amplifies that near
        # cancellation with coupled weight decay; bound the resulting update.
        torch.testing.assert_close(parameter, counterpart, rtol=2e-4, atol=1e-5)
