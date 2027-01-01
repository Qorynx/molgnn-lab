"""Denoising transfer, source whitening, joint objective and optimizer-step parity."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from molgnn.methods import select_method_profile
from molgnn.models.pvd_2023 import PVDPretrainer, PVDTorchMDET
from molgnn.models.pvd_2023.checkpoint import (
    DEFAULT_CHECKPOINT,
    PVDCheckpointError,
    _safe_load_legacy,
    load_pvd_pretrainer,
)
from molgnn.models.pvd_2023.geometry import build_pvd_radius_graph
from molgnn.models.pvd_2023.profiles import PVD_PROFILES, DenoisingObjective
from molgnn.models.registration import register_builtin_models
from molgnn.recipes import cosine_updates
from molgnn.registry import BuildContext, build_model, get_model_spec
from molgnn.tasks import RegressionTaskAdapter


def _radius_graph(pos, r, batch, loop, max_num_neighbors):
    assert loop and pos.shape[0] < max_num_neighbors
    pairs = (torch.cdist(pos, pos) < r) & (batch[:, None] == batch[None, :])
    return pairs.nonzero().T.flip(0).contiguous()


def _reference(root, source_module, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch_cluster", SimpleNamespace(radius_graph=_radius_graph)
    )
    monkeypatch.setitem(sys.modules, "torch_scatter", SimpleNamespace(scatter=scatter))
    monkeypatch.setitem(sys.modules, "ase", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "pytorch_lightning.utilities", SimpleNamespace(rank_zero_warn=None)
    )
    monkeypatch.setitem(
        sys.modules, "torchmdnet.models.wrappers", SimpleNamespace(AtomFilter=None)
    )
    monkeypatch.setitem(sys.modules, "torchmdnet", SimpleNamespace(priors=None))
    source_module(root / "utils.py", "torchmdnet.models.utils")
    heads = source_module(
        root / "output_modules.py", "torchmdnet.models.output_modules"
    )
    monkeypatch.setitem(
        sys.modules, "torchmdnet.models", SimpleNamespace(output_modules=heads)
    )
    encoder = source_module(
        root / "torchmd_et.py", "torchmdnet.models.torchmd_et"
    ).TorchMD_ET(
        hidden_channels=256,
        num_layers=8,
        num_rbf=64,
        trainable_rbf=False,
        layernorm_on_vec="whitened",
    )
    network = source_module(root / "model.py", "torchmdnet.models.model").TorchMD_Net
    return network(
        encoder,
        heads.EquivariantScalar(256),
        output_model_noise=heads.EquivariantVectorOutput(256),
        position_noise_scale=0.005,
    )


def _batch():
    samples = []
    for numbers, positions, y in (
        ([6, 1, 7, 8], [[0, 0, 0], [1, 0, 0], [0.5, -1.3, -0.2], [5.0, 0, 0]], -2.0),
        ([7, 9, 1], [[0.4, 0, 0], [0, 0, 1], [0, 1, 0]], 2.0),
    ):
        pos = torch.tensor(positions, dtype=torch.float)
        samples.append(
            Data(
                atomic_number=torch.tensor(numbers),
                num_nodes=len(numbers),
                pos=pos,
                pvd_edge_index=build_pvd_radius_graph(pos),
                y=torch.tensor([[y]]),
                y_mask=torch.tensor([[True]]),
            )
        )
    return Batch.from_data_list(samples)


def test_official_transfer_and_noisy_training_step(
    source_module, legacy_source, monkeypatch
):
    root = legacy_source("pre-training-via-denoising", PVD_PROFILES[0])
    reference = _reference(root / "torchmdnet" / "models", source_module, monkeypatch)
    path = root / "checkpoints" / "denoised-pcqm4mv2.ckpt"
    payload = _safe_load_legacy(path)
    reference.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in payload["state_dict"].items()
        }
    )
    del payload
    register_builtin_models()
    spec = select_method_profile(get_model_spec("pvd_torchmd_et"), PVD_PROFILES[0].name)
    context = BuildContext(153, 14, 1)
    model = build_model(spec, {"pretrained_checkpoint": str(path)}, context)
    assert model.checkpoint_info["tensor_count"] == 159
    batch = _batch()
    model.fit_training_statistics((sample, sample.y) for sample in batch.to_data_list())
    reference.mean.copy_(batch.y.mean())
    reference.std.copy_(batch.y.std())
    reference.eval()
    model.eval()
    with torch.no_grad():
        encoding = reference.representation_model(
            batch.atomic_number, batch.pos, batch.batch
        )
        actual = model.encode_batch(batch)
        for expected, value in zip(encoding[:2], actual[:2], strict=True):
            torch.testing.assert_close(value, expected)
        expected, _, _ = reference(batch.atomic_number, batch.pos, batch.batch)
        torch.testing.assert_close(model(batch), expected)
    reference.train()
    model.train()
    torch.manual_seed(400)
    noise = torch.randn_like(batch.pos) * 0.005
    pred, noise_pred, _ = reference(batch.atomic_number, batch.pos + noise, batch.batch)
    target = reference.pos_normalizer(noise)
    expected_loss = (pred - batch.y).square().mean() + 0.1 * (
        noise_pred - target
    ).square().mean()
    torch.manual_seed(400)
    output = model.forward_training(batch)
    torch.testing.assert_close(output.prediction, pred)
    torch.testing.assert_close(output.components["noise_target"], target)
    torch.testing.assert_close(output.components["noise_prediction"], noise_pred)
    result = DenoisingObjective()(
        output, batch.y, batch.y_mask, RegressionTaskAdapter()
    )
    torch.testing.assert_close(result.loss, expected_loss)
    result.loss.backward()
    expected_loss.backward()
    for local, source in (
        (model.encoder, reference.representation_model),
        (model.property_head, reference.output_model),
        (model.noise_head, reference.output_model_noise),
    ):
        expected_parameters = dict(source.named_parameters())
        for name, parameter in local.named_parameters():
            torch.testing.assert_close(
                parameter.grad, expected_parameters[name].grad, atol=1e-5, rtol=1e-4
            )


def test_pvd_semantic_rejections_are_atomic(monkeypatch):
    model = PVDTorchMDET(1, 1, 1, vector_layer_norm="whitened_source")
    pretrainer = PVDPretrainer(model)
    initial = model.encoder.embedding.weight.detach().clone()
    for module, name, value, reason in (
        (model.encoder, "num_heads", 4, "num_heads"),
        (model.encoder, "vector_layer_norm", "whitened", "layernorm_on_vec"),
        (pretrainer, "sigma", 0.07, "sigma"),
        (pretrainer.position_normalizer, "acc_count", torch.ones(2), "shape mismatch"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            with pytest.raises(PVDCheckpointError, match=reason):
                load_pvd_pretrainer(pretrainer, DEFAULT_CHECKPOINT)
        assert torch.equal(initial, model.encoder.embedding.weight)


@pytest.mark.parametrize("warmup", [0, 1, 4])
def test_step_cosine_with_lightning_warmup(warmup):
    source = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))], lr=0.0004)
    local = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))], lr=0.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(source, 10)
    adapter = cosine_updates(local, 10, warmup)
    for step in range(11):
        if step < warmup:
            source.param_groups[0]["lr"] = 0.0004 * (step + 1) / warmup
        assert local.param_groups[0]["lr"] == pytest.approx(
            source.param_groups[0]["lr"], abs=1e-12
        )
        source.step()
        scheduler.step()
        local.step()
        adapter.step()
