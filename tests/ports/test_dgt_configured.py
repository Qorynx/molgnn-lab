import pytest
import torch
from dgt_oracle import bind_source, copy_parameters, dataset_samples, original_graph
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.models.dgt_2026.profiles import DGT_PROFILES, DGT_TRANSFORMS
from molgnn.recipes import build_scheduler
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter


def _sample(smiles, index):
    return featurize_smiles(
        smiles, targets=[float(index % 2)], target_mask=[True], sample_id=index
    )


def _graph_checks(source, local):
    torch.testing.assert_close(source.x, local.dgt_atoms)
    torch.testing.assert_close(source.edge_attr, local.dgt_bonds)
    torch.testing.assert_close(source.edge_index, local.edge_index)
    for name in (
        "e2e_edge_index",
        "e2e_node_index",
        "e_batch",
        "spd_index",
        "spd_lengths",
        "e2e_spd_index",
        "e2e_spd_lengths",
    ):
        torch.testing.assert_close(
            getattr(source, name), getattr(local, "dgt_" + name), msg=name
        )
    if not local.dgt_ring_index.numel():
        assert not local.dgt_e2e_ring_index.numel()
        return
    for name in ("ring_index", "e2e_ring_index"):
        expected = sorted(map(tuple, getattr(source, name).t().tolist()))
        assert expected == sorted(
            map(tuple, getattr(local, "dgt_" + name).t().tolist())
        )
    torch.testing.assert_close(source.edge_RWSE.float(), local.dgt_rwse)
    torch.testing.assert_close(source.e2e_edge_RWSE.float(), local.dgt_e2e_rwse)


@pytest.mark.parametrize("profile", DGT_PROFILES, ids=lambda profile: profile.name)
def test_dgt_configured_source(
    profile, monkeypatch, source_module, legacy_source, tmp_path
):
    torch.manual_seed(328)
    root = legacy_source("DGT", profile)
    dataset = profile.name.split("_")[1]
    targets = {"sider": 27, "clintox": 2, "tox21": 12}.get(dataset, 1)
    cfg, original, optim, stats, transforms, compute_loss = bind_source(
        monkeypatch, source_module, root, profile, tmp_path, targets
    )
    smiles = ["C1=CON=C1", "F[C@H](Br)I", "O", "F/C=C/F", "c1ccc2ccccc2c1", "CC"]
    source = Batch.from_data_list(
        [
            original_graph(item, cfg, stats, transforms)
            for item in dataset_samples(source_module, tmp_path, smiles)
        ]
    )
    transform = DGT_TRANSFORMS[profile.graph_transform]
    local = Batch.from_data_list(
        [transform(_sample(item, idx)) for idx, item in enumerate(smiles)]
    )
    _graph_checks(source, local)
    if targets > 1:
        columns = torch.arange(targets)[None, :]
        local.y = (local.y + columns) % 2
        local.y_mask = (torch.arange(len(smiles))[:, None] + columns) % 3 != 0
        source.y = local.y.masked_fill(~local.y_mask, torch.nan)
    model = profile.factory(num_targets=targets, **profile.parameters)
    pairs = copy_parameters(original, model, profile.parameters["encoding"])
    expected = original.encoder(source.clone())
    actual = model.encode(local)
    for name in (
        "x",
        "e",
        "edge_attention",
        "edge_values",
        "e2e_edge_attention",
        "e2e_edge_values",
    ):
        torch.testing.assert_close(
            getattr(actual, name), getattr(expected, name), msg=name
        )

    torch.manual_seed(26)
    reference, target = original(source.clone())
    torch.manual_seed(26)
    output = model.forward_training(local)
    torch.testing.assert_close(output.prediction, reference)
    loss, _ = compute_loss(reference, target)
    if "regression" in profile.tasks:
        adapter = RegressionTaskAdapter(loss_name=profile.tasks["regression"]["loss"])
    else:
        adapter = BinaryClassificationTaskAdapter()
    actual_loss = profile.objective.fit({})(output, local.y, local.y_mask, adapter).loss
    torch.testing.assert_close(actual_loss, loss)
    actual_loss.backward()
    loss.backward()
    for original_parameter, local_parameter in pairs:
        torch.testing.assert_close(
            original_parameter.grad, local_parameter.grad, atol=2e-5, rtol=2e-4
        )
    for key, parameter in original.named_parameters():
        if "spde_encoder" in key:
            assert parameter.grad is None

    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **profile.training,
    )
    native = optim.adamW_optimizer(
        original.parameters(), cfg.optim.base_lr, float(cfg.optim.weight_decay)
    )
    schedule = optim.cosine_with_warmup_scheduler(
        native, cfg.optim.num_warmup_epochs, cfg.optim.max_epoch
    )
    port = torch.optim.AdamW(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    local_schedule = build_scheduler(port, training, 3)
    assert cfg.train.batch_size == training.batch_size
    for optimizer in (native, port):
        torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]["params"], training.max_grad_norm
        )
        optimizer.step()
    for original_parameter, local_parameter in pairs:
        torch.testing.assert_close(original_parameter, local_parameter)
    for _ in range(training.epochs):
        assert native.param_groups[0]["lr"] == pytest.approx(port.param_groups[0]["lr"])
        schedule.step()
        local_schedule.step()


def test_only_singletons_and_affine_bn():
    profile = DGT_PROFILES[0]
    model = profile.factory(num_targets=1, **profile.parameters)
    transform = DGT_TRANSFORMS[profile.graph_transform]
    batch = Batch.from_data_list([transform(_sample("O", 0))])
    norm = model.layers[0].norm1_n
    torch.nn.init.constant_(norm.bias, 0.25)
    torch.nn.init.constant_(norm.weight, 0.75)
    result = model(batch)
    assert result.isfinite().all()
    result.sum().backward()
    assert norm.weight.grad is not None and norm.bias.grad is not None


@pytest.mark.parametrize(
    "profile", [DGT_PROFILES[0], DGT_PROFILES[2]], ids=lambda item: item.name
)
def test_last_isolated_bond_missing_source_loop_depends_on_companion(profile):
    torch.manual_seed(246)
    model = profile.factory(num_targets=1, **profile.parameters).eval()
    transform = DGT_TRANSFORMS[profile.graph_transform]
    single = transform(_sample("CC", 0))
    connected = transform(_sample("CCO", 1))
    first = Batch.from_data_list([single, connected])
    last = Batch.from_data_list([connected, single])
    assert profile.batch_dependent
    with torch.no_grad():
        before = model.encode(first).e2e_edge_values[0, 0, 0]
        after = model.encode(last).e2e_edge_values[1, 0, 0]
        assert not torch.allclose(before, after)
        assert not torch.allclose(model(first)[0], model(last)[1])
        torch.testing.assert_close(model(first)[1], model(last)[0])
