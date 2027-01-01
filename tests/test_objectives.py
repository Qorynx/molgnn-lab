"""Reduction and missing-label regressions for method-owned objectives."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from molgnn.models.attentivefp_objective import AttentiveFPClassificationObjective
from molgnn.models.base import ModelTrainingOutput
from molgnn.objectives import ObjectiveAccumulator, ObjectiveError
from molgnn.tasks import BinaryClassificationTaskAdapter, TaskError


def _output(logits):
    return ModelTrainingOutput(
        logits[..., 1] - logits[..., 0], components={"class_logits": logits}
    )


def test_weighted_ce_uses_class_weight_denominators_and_sums_tasks():
    objective = AttentiveFPClassificationObjective(("a", "b"), ((6, 2), (1, 4)))
    logits = torch.tensor(
        [[[1.0, -1.0], [0.0, 2.0]], [[0.3, 0.9], [3.0, -1.0]]], requires_grad=True
    )
    targets = torch.tensor([[0.0, 1.0], [1.0, -1.0]])
    mask = targets != -1
    result = objective(
        _output(logits), targets, mask, BinaryClassificationTaskAdapter()
    )
    assert result is not None
    expected = F.cross_entropy(
        logits[:, 0], targets[:, 0].long(), weight=objective.weights[0]
    )
    expected += F.cross_entropy(
        logits[:1, 1], targets[:1, 1].long(), weight=objective.weights[1]
    )
    torch.testing.assert_close(result.loss, expected)
    assert result.terms["a"].denominator == pytest.approx(4 / 3 + 4)
    assert result.terms["b"].denominator == 1.25
    result.loss.backward()
    assert torch.count_nonzero(logits.grad[1, 1]) == 0
    assert torch.isfinite(logits.grad).all()
    assert (
        objective(
            _output(logits),
            targets,
            torch.zeros_like(mask),
            BinaryClassificationTaskAdapter(),
        )
        is None
    )


def test_epoch_reporting_aggregates_each_task_by_its_own_denominator():
    objective = AttentiveFPClassificationObjective(("a", "b"), ((6, 2), (1, 4)))
    logits = torch.tensor([[[1.0, -1.0], [0.0, 2.0]], [[0.3, 0.9], [3.0, -1.0]]])
    targets = torch.tensor([[0.0, 1.0], [1.0, -1.0]])
    accumulator = ObjectiveAccumulator()
    for index in range(2):
        labels = targets[index : index + 1]
        result = objective(
            _output(logits[index : index + 1]),
            labels,
            labels != -1,
            BinaryClassificationTaskAdapter(),
        )
        assert result is not None
        accumulator.add(result)
    whole = objective(
        _output(logits), targets, targets != -1, BinaryClassificationTaskAdapter()
    )
    assert whole is not None
    assert accumulator.loss == pytest.approx(float(whole.loss))
    assert accumulator.totals["a"]["denominator"] == pytest.approx(16 / 3)
    assert accumulator.totals["b"]["denominator"] == 1.25


def test_source_class_weights_reject_unsupported_targets_and_invalid_labels():
    with pytest.raises(ObjectiveError, match="both classes"):
        AttentiveFPClassificationObjective(("a",), ((0, 3),))
    objective = AttentiveFPClassificationObjective(("a",), ((1, 3),))
    logits = torch.zeros(1, 1, 2)
    with pytest.raises(TaskError, match="0/1"):
        objective(
            _output(logits),
            torch.tensor([[2.0]]),
            torch.ones(1, 1, dtype=torch.bool),
            BinaryClassificationTaskAdapter(),
        )
    with pytest.raises(ObjectiveError, match="paired class logits"):
        objective(
            ModelTrainingOutput(torch.zeros(1, 1)),
            torch.zeros(1, 1),
            torch.ones(1, 1, dtype=torch.bool),
            BinaryClassificationTaskAdapter(),
        )
