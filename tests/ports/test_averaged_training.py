"""Moving averages must govern selection, while optimizer state belongs to the online weights."""

import pytest
import torch

from molgnn.checkpointing import restore_model, save_checkpoint_atomic
from molgnn.dataset import CsvMoleculeDataset, build_dataloaders
from molgnn.recipes import exponential_updates
from molgnn.splits import SplitIndices
from molgnn.tasks import RegressionTaskAdapter
from molgnn.trainer import TrainerError, fit


class ScalarPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, batch):
        return self.value.expand_as(batch.y)


def test_moving_average_and_step_limit_across_skipped_labels(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("smiles,y\nC,1\nCC,\nCO,1\nCCC,1\nCCl,2\n", encoding="utf8")
    data = CsvMoleculeDataset(path, target_columns=["y"])
    split = SplitIndices(train=(0, 1, 2), validation=(3,), test=(4,))
    loaders = build_dataloaders(data, split, batch_size=1, seed=42)
    model = ScalarPredictor()
    optim = torch.optim.SGD(model.parameters(), lr=0.25)
    result = fit(
        model,
        loaders,
        optim,
        RegressionTaskAdapter(),
        epochs=6,
        patience=None,
        max_steps=3,
        ema_decay=0.5,
        device="cpu",
    )
    assert len(result.history) == 2
    assert result.history[0].skipped_empty_target_batches == 1
    assert [epoch.metrics["train_optimizer_steps"] for epoch in result.history] == [
        2,
        1,
    ]
    # Online after three updates: .5, .75, .875. Averaged: .25, .5, .6875.
    assert result.best_value == pytest.approx((1 - 0.6875) ** 2)
    assert result.best_online_state_dict["value"].item() == pytest.approx(0.875)
    assert result.last_averaged_state_dict["value"].item() == pytest.approx(0.6875)
    path = save_checkpoint_atomic(
        tmp_path / "best.ckpt",
        epoch=result.best_epoch,
        monitor_name="val_loss",
        monitor_value=result.best_value,
        model_state_dict=result.best_state_dict,
        online_state_dict=result.best_online_state_dict,
        optimizer_state_dict=result.best_optimizer_state_dict,
        resolved_config={},
        feature_schema_version="fixture",
    )
    restore_model(model, path)
    assert model.value.item() == pytest.approx(0.6875)
    restore_model(model, path, optimizer=optim)
    assert model.value.item() == pytest.approx(0.875)


def test_dropped_observed_label_cannot_select_an_untrained_model(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("smiles,y\nC,\nCC,\nCO,1\nCCC,1\nCCl,2\n", encoding="utf8")
    data = CsvMoleculeDataset(path, target_columns=["y"])
    split = SplitIndices(train=(0, 1, 2), validation=(3,), test=(4,))
    loaders = build_dataloaders(
        data, split, batch_size=2, seed=42, shuffle=False, drop_last=True
    )
    model = ScalarPredictor()
    with pytest.raises(TrainerError, match="No optimizer updates"):
        fit(
            model,
            loaders,
            torch.optim.SGD(model.parameters(), lr=0.25),
            RegressionTaskAdapter(),
            epochs=1,
            patience=None,
            device="cpu",
        )


def test_dimenet_schedule_multiplies_the_ramp_and_decay():
    model = ScalarPredictor()
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = exponential_updates(
        optim, decay_steps=8, decay_rate=0.01, warmup_steps=4
    )
    for step in range(10):
        ramp = min(1.0, 0.25 + 0.75 * step / 4)
        assert optim.param_groups[0]["lr"] == pytest.approx(
            1e-3 * ramp * 0.01 ** (step / 8)
        )
        optim.step()
        scheduler.step()
