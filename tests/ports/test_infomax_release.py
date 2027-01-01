"""Real QMugs weights against the authors' DGL degree buckets and paired Net3D."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from release_components import definitions
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.models.three_d_infomax_2022.checkpoint import _allowlisted_load
from molgnn.models.three_d_infomax_2022.objectives import (
    NTXentMultiplePositives,
    multi_positive_infomax_loss,
)
from molgnn.models.three_d_infomax_2022.pretraining import (
    ThreeDInfomaxPretrainer,
    build_paired_conformer_batch,
)
from molgnn.models.three_d_infomax_2022.profiles import (
    INFOMAX_PROFILES,
    add_infomax_ogb,
)
from molgnn.recipes import build_optimizer, build_scheduler

_ENCODER = (
    Path(__file__).resolve().parents[2]
    / "pretrained/three_d_infomax_2022/pna_encoder_qmugs.pt"
)
_RELEASE = "runs/PNA_qmugs_NTXentMultiplePositives_620000_123_25-08_09-19-52/best_checkpoint_35epochs.pt"


def _samples():
    return [
        add_infomax_ogb(
            featurize_smiles(
                smiles, targets=[float(index)], target_mask=[True], sample_id=index
            )
        )
        for index, smiles in enumerate(("CC(O)N", "COC=O", "N#CC", "C1CC1"))
    ]


@pytest.fixture
def author(legacy_source, ogb_131, source_module, monkeypatch, dgl_reference):
    root = legacy_source("3DInfomax", INFOMAX_PROFILES[0])
    source_module(root / "commons/mol_encoder.py", "commons.mol_encoder")
    source_module(root / "models/base_layers.py", "models.base_layers")
    fourier = definitions(root / "commons/utils.py", "fourier_encode_dist", torch=torch)
    monkeypatch.setitem(sys.modules, "commons.utils", fourier)
    pna = source_module(root / "models/pna.py", "source_pna").PNA
    net = source_module(root / "models/net3d.py", "source_net").Net3D
    loss = source_module(
        root / "commons/losses.py", "source_loss"
    ).NTXentMultiplePositives
    wrapper = source_module(
        root / "trainer/lr_schedulers.py", "source_warmup"
    ).WarmUpWrapper

    def config(name):
        return yaml.safe_load(
            (root / "configs_clean" / (name + ".yml")).read_text(encoding="utf8")
        )

    return SimpleNamespace(
        pna=pna,
        net=net,
        loss=loss,
        state=_allowlisted_load(root / _RELEASE),
        config=config,
        dgl=dgl_reference,
        wrapper=wrapper,
    )


def _graph(dgl, batch):
    graph = dgl.graph(tuple(batch.edge_index), num_nodes=batch.num_nodes)
    graph.set_batch_num_nodes(batch.ptr.diff())
    graph.ndata["feat"] = batch.three_d_infomax_atom_attr
    graph.edata["feat"] = batch.three_d_infomax_bond_attr
    return graph


def test_qmugs_both_views_and_contrastive_gradient(author):
    assert author.state["epoch"] == 35
    source = author.config("pre-train_QMugs")
    reference = author.pna(**source["model_parameters"]).eval()
    reference.load_state_dict(author.state["model_state_dict"])
    spatial = author.net(None, None, **source["model3d_parameters"]).eval()
    spatial.load_state_dict(author.state["model3d_state_dict"])
    pretrainer = ThreeDInfomaxPretrainer().eval()
    pretrainer.pna.load_state_dict(reference.state_dict())
    pretrainer.net3d.load_state_dict(spatial.state_dict())
    examples = _samples()
    torch.manual_seed(101)
    coordinates = [torch.randn(2, len(graph.x), 3) for graph in examples]
    original = coordinates[0].clone()
    paired = build_paired_conformer_batch(
        examples, coordinates, num_conformers=3, legacy_repeat_noise=True
    )
    torch.testing.assert_close(coordinates[0], original)
    assert paired.conformer_owner.tolist() == [
        index for index in range(4) for _ in range(3)
    ]
    assert not torch.equal(paired.positions[8:12], original[0])
    src, dst = paired.complete_edge_index
    ownership = paired.conformer_node_batch
    assert torch.equal(ownership[src], ownership[dst]) and not (src == dst).any()
    assert len(src) == sum(3 * len(graph.x) * (len(graph.x) - 1) for graph in examples)
    graph = author.dgl.graph((src, dst), num_nodes=len(paired.positions))
    graph.set_batch_num_nodes(torch.bincount(ownership))
    graph.edata["d"] = (paired.positions[src] - paired.positions[dst]).norm(
        dim=1, keepdim=True
    )
    expected2 = reference(_graph(author.dgl, paired.batch_2d))
    expected3 = spatial(graph)
    expected_loss = author.loss(tau=0.1)(expected2, expected3)
    loss, actual2, actual3 = pretrainer(paired)
    torch.testing.assert_close(actual2, expected2, atol=1e-4, rtol=5e-5)
    torch.testing.assert_close(actual3, expected3, atol=1e-4, rtol=5e-5)
    torch.testing.assert_close(loss, expected_loss, atol=3e-5, rtol=5e-5)
    expected_loss.backward()
    loss.backward()
    for left, right in ((pretrainer.pna, reference), (pretrainer.net3d, spatial)):
        for key, value in left.named_parameters():
            expected = dict(right.named_parameters())[key]
            torch.testing.assert_close(
                value.grad,
                expected.grad,
                rtol=3e-3,
                atol=3e-4,
                msg=lambda message, key=key: key + message,
            )


@pytest.mark.parametrize("homo", [False, True])
def test_qmugs_transfer_and_phased_schedule(author, homo):
    if not _ENCODER.is_file():
        pytest.skip("Supply the repository's converted QMugs encoder")
    config = author.config("tune_QM9_homo" if homo else "tune_freesolv")
    profile = INFOMAX_PROFILES[int(homo)]
    torch.manual_seed(2)
    reference = author.pna(**config["model_parameters"]).eval()
    state = reference.state_dict()
    for key, tensor in author.state["model_state_dict"].items():
        if "gnn" in key and not (homo and "batch_norm" in key):
            state[key] = tensor
    reference.load_state_dict(state)
    torch.manual_seed(2)
    model = profile.factory(
        1, **profile.parameters, pretrained_checkpoint=str(_ENCODER)
    ).eval()
    for key, tensor in model.state_dict().items():
        if not key.startswith("label_"):
            torch.testing.assert_close(
                tensor, state[key.removeprefix("readout.")], rtol=0, atol=0
            )
    isolated = add_infomax_ogb(
        featurize_smiles("[Na+]", targets=[1.0], target_mask=[True], sample_id=7)
    )
    batch = Batch.from_data_list([*_samples(), isolated])
    expected = reference(_graph(author.dgl, batch))
    actual = model(batch)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    options = TrainingConfig(
        **profile.training,
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
    )
    optimizer = build_optimizer(model, options)
    assert [group["warmup_phase"] for group in optimizer.param_groups] == [0, 1, 2]
    for group in optimizer.param_groups:
        assert group["weight_decay"] == (
            0 if group["warmup_phase"] == 0 else options.weight_decay
        )
    scheduler = build_scheduler(optimizer, options, steps_per_epoch=32)
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(3)]
    baseline = torch.optim.Adam(
        [{"params": [param]} for param in params], lr=options.learning_rate
    )
    config["lr_scheduler_params"].pop("verbose")
    wrapper = author.wrapper(baseline, **config["lr_scheduler_params"])
    for step in range(1900):
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [group["lr"] for group in baseline.param_groups], rel=1e-12, abs=1e-14
        )
        if step % 32 == 31 or step >= 1790:
            scheduler.step(1.0)
            wrapper.step(1.0)
        else:
            scheduler.after_update()
            if wrapper._step < wrapper.total_warmup_steps:
                wrapper.step()


def test_conformer_denominator_and_incomplete_owners():
    torch.manual_seed(35)
    topology = torch.randn(4, 9, dtype=torch.double)
    spatial = torch.randn(12, 9, dtype=torch.double)
    owners = torch.arange(4).repeat_interleave(3)
    expected = NTXentMultiplePositives(0.1)(topology, spatial)
    perm = torch.randperm(12)
    actual = multi_positive_infomax_loss(topology, spatial[perm], owners[perm])
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="each molecule"):
        multi_positive_infomax_loss(topology, spatial[3:], owners[3:])
    with pytest.raises(ValueError, match="shape"):
        build_paired_conformer_batch(
            _samples(), [torch.empty(0, 4, 3)] * 4, num_conformers=3
        )
