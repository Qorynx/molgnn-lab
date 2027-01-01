"""KPGT source layout, base transfer and trainer semantics."""

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from release_components import definitions
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.base import ModelTrainingOutput
from molgnn.models.kpgt_2022.checkpoint import load_pretrained_backbone
from molgnn.models.kpgt_2022.descriptors import (
    RDKIT_2D_DESCRIPTOR_NAMES,
    compute_rdkit2d_normalized,
)
from molgnn.models.kpgt_2022.model import KPGT
from molgnn.models.kpgt_2022.pretraining import (
    KPGTPretrainer,
    compute_pretraining_losses,
    save_pretraining_checkpoint,
    train_pretraining_epoch,
)
from molgnn.models.kpgt_2022.profiles import KPGT_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.registry import BuildContext, RegistryError, build_model, get_model_spec
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter
from molgnn.transforms import get_graph_transform, register_builtin_transforms

_SMILES = (
    "CCO",
    "[Na+].[Cl-]",
    "C[C@H](N)C(=O)O",
    "c1ccc2ccccc2c1",
    "CC.CCl",
    "F/C=C/F",
    "CCCCCCC",
)
_DIMENSIONS = {
    "d_node_feats": 137,
    "d_edge_feats": 14,
    "d_g_feats": 32,
    "n_heads": 4,
    "d_hpath_ratio": 4,
    "n_mol_layers": 2,
    "attn_drop": 0.0,
    "feat_drop": 0.0,
}
_BASE = Path("pretrained/kpgt_2022/base.pth")


def _spec(index=0):
    register_builtin_models()
    register_builtin_transforms()
    return select_method_profile(get_model_spec("kpgt"), KPGT_PROFILES[index].name)


def _samples(smiles=_SMILES):
    transform = get_graph_transform(_spec().graph_transform_name)
    return [
        transform(
            featurize_smiles(value, targets=[0.0], target_mask=[True], sample_id=index)
        )
        for index, value in enumerate(smiles)
    ]


def _recipe(index):
    return TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **KPGT_PROFILES[index].training,
    )


def test_singleton_pretraining_and_downstream_transfer(tmp_path):
    model = KPGTPretrainer(**_DIMENSIONS)
    assert model.n_node_types == 25856
    batch = Batch.from_data_list(_samples(["C"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
    losses = train_pretraining_epoch(model, [batch], optimizer)
    assert losses["sl_loss"] == 0
    assert all(map(math.isfinite, losses.values()))
    checkpoint = save_pretraining_checkpoint(
        tmp_path / "pretrain.pt", model, optimizer=optimizer
    )
    downstream = KPGT(num_targets=3, **_DIMENSIONS)
    info = load_pretrained_backbone(downstream, checkpoint)
    assert info["loaded_tensors"] == len(downstream.state_dict()) - len(
        downstream.predictor.state_dict()
    )
    for name, value in model.backbone.state_dict().items():
        if not name.startswith("predictor."):
            assert torch.equal(downstream.state_dict()[name], value)
    assert downstream(batch).shape == (1, 3)


def test_historical_environment(legacy_source, tmp_path):
    root = os.environ.get("MOLGNN_KPGT_ORACLE")
    if not root:
        pytest.skip(
            "Set MOLGNN_KPGT_ORACLE to the isolated Python 3.7 and DGL 0.7.2 directory"
        )
    python = Path(root).resolve() / "kpgt_py37" / "python.exe"
    if not python.is_file():
        pytest.skip("Supply the KPGT Python 3.7 environment")
    source = legacy_source("KPGT", KPGT_PROFILES[0])
    smiles = (
        *_SMILES,
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=C1NC(=O)C(=O)N1",
        "O=C([O-])c1ccccc1.[Na+]",
        "CS(N)(=O)=O",
    )
    if _BASE.is_file():
        with _BASE.open("rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == KPGT_PROFILES[0].checkpoint_hashes["kpgt_base"]
            )
        params = torch.load(_BASE, weights_only=True, map_location="cpu")
        np.savez(
            tmp_path / "weights.npz",
            **{k.removeprefix("module."): v.numpy() for k, v in params.items()},
        )
        del params
    script = Path(__file__).with_name("kpgt_historical.py")
    subprocess.run([python, script, source, tmp_path, *smiles], check=True, timeout=300)
    samples = _samples(smiles)
    with np.load(tmp_path / "graphs.npz", allow_pickle=False) as snapshot:
        for key in snapshot.files:
            if key == "features":
                continue
            index, name = key.split("_", 1)
            actual = getattr(samples[int(index)], "kpgt_" + name).numpy()
            if name == "descriptor":
                np.testing.assert_allclose(actual, snapshot[key], rtol=0.0, atol=1.0e-8)
            else:
                np.testing.assert_array_equal(actual, snapshot[key])
        if _BASE.is_file():
            model = build_model(
                _spec(), {"pretrained_checkpoint": str(_BASE)}, BuildContext(153, 14, 2)
            ).eval()
            model.predictor = nn.Identity()
            with torch.no_grad():
                features = model(Batch.from_data_list(samples))
            torch.testing.assert_close(
                features, torch.from_numpy(snapshot["features"]), rtol=2e-4, atol=5.0e-5
            )


def test_knowledge_nodes_and_unknown_categories():
    sample, salt = _samples(_SMILES[:2])
    assert sample.kpgt_attention_edge_index.shape == (2, 14)
    assert salt.kpgt_attention_edge_index.shape == (2, 12)
    for graph in (sample, salt):
        src, dst = graph.kpgt_attention_edge_index
        assert not ((src >= 2) & (dst >= 2) & (src != dst)).any()
        assert graph.kpgt_virtual_path.sum() == 8
    assert salt.kpgt_begin_end[0, 0, 125] == 1
    with pytest.raises(RegistryError, match="requires pretrained_checkpoint"):
        build_model(_spec(), {}, BuildContext(153, 14, 1))
    with pytest.raises(RegistryError, match="requires n_heads"):
        build_model(_spec(), {"n_heads": 4}, BuildContext(153, 14, 1))


@pytest.mark.parametrize("index", [0, 1])
def test_recipe_and_masked_denominator(index):
    profile = KPGT_PROFILES[index]
    training = _recipe(index)
    assert training.batch_size == 32 and training.drop_last and training.epochs == 50
    assert (
        training.patience == 20
        and training.max_grad_norm == 5.0
        and training.learning_rate == 3e-5
    )
    assert profile.tasks["regression" if index else "binary_classification"][
        "target_scaling"
    ] == bool(index)
    model = nn.Linear(2, 1)
    optimizer = build_optimizer(model, training)
    schedule = build_scheduler(optimizer, training, 2, num_training_samples=67)
    total = 50 * 67 // 32
    warmup = total // 10
    for step in range(1, total + 3):
        lr = (
            3e-5 * step / warmup
            if step <= warmup
            else 1e-9 + (3e-5 - 1e-9) * max(0, total - step) / (total - warmup)
        )
        assert optimizer.param_groups[0]["lr"] == pytest.approx(lr, abs=1e-14)
        optimizer.step()
        schedule.step()
    pred = torch.tensor([[0.25, -0.6], [0.3, 0.4]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mask = torch.tensor([[True, False], [True, True]])
    adapter = RegressionTaskAdapter() if index else BinaryClassificationTaskAdapter()
    loss_fn = F.mse_loss if index else F.binary_cross_entropy_with_logits
    objective = profile.objective.fit({})
    result = objective(ModelTrainingOutput(pred), targets, mask, adapter)
    reference = (loss_fn(pred, targets, reduction="none") * mask).mean()
    torch.testing.assert_close(result.loss, reference)
    result.loss.backward()
    assert pred.grad[0, 1] == 0
    assert (
        objective(ModelTrainingOutput(pred), targets, ~torch.ones_like(mask), adapter)
        is None
    )


@pytest.fixture
def release(legacy_source, dgl_reference, monkeypatch):
    location = os.environ.get("MOLGNN_KPGT_ORACLE")
    if not location:
        pytest.skip(
            "Set MOLGNN_KPGT_ORACLE to the isolated dgllife and kpgt_deps directory"
        )
    from scipy import stats

    if not hasattr(stats, "gilbrat"):
        monkeypatch.setattr(stats, "gilbrat", stats.gibrat, raising=False)
    root = Path(location).resolve()
    monkeypatch.syspath_prepend(str(root / "dgllife"))
    monkeypatch.syspath_prepend(str(root / "kpgt_deps"))
    source = legacy_source("KPGT", KPGT_PROFILES[0])
    for key in list(sys.modules):
        if key in ("src", "dgllife") or key.startswith(("src.", "dgllife.")):
            monkeypatch.delitem(sys.modules, key)
    from src.data import collator, featurizer
    from src.data.descriptors.rdNormalizedDescriptors import RDKit2DNormalized
    from src.model.light import LiGhTPredictor
    from src.trainer.finetune_trainer import Trainer

    descriptor = RDKit2DNormalized()
    assert tuple(name for name, _ in descriptor.columns) == tuple(
        RDKIT_2D_DESCRIPTOR_NAMES
    )
    predictor = definitions(
        source / "scripts/finetune.py", "get_predictor init_params", nn=nn, torch=torch
    )
    yield SimpleNamespace(
        features=featurizer,
        vocab=featurizer.Vocab(101, 5),
        descriptor=descriptor,
        trainer=Trainer,
        collator=collator,
        model=LiGhTPredictor,
        predictor=predictor.get_predictor,
        deps=root / "kpgt_deps",
    )
    for key in list(sys.modules):
        if key in ("src", "dgllife") or key.startswith(("src.", "dgllife.")):
            sys.modules.pop(key)


def _compare_graph(sample, graph):
    for key, target in (
        ("begin_end", "begin_end"),
        ("edge", "bond_attr"),
        ("vavn", "node_indicator"),
    ):
        assert torch.equal(graph.ndata[key], getattr(sample, "kpgt_" + target))
    assert torch.equal(torch.stack(graph.edges()), sample.kpgt_attention_edge_index)
    assert torch.equal(graph.edata["vp"], sample.kpgt_virtual_path)
    assert torch.equal(graph.edata["sl"], sample.kpgt_self_loop)
    assert torch.equal(graph.edata["path"], sample.kpgt_path_index)


def _source_batch(release, smiles=_SMILES):
    samples = _samples(smiles)
    rows = []
    for smi, sample in zip(smiles, samples):
        graph = release.features.smiles_to_graph_tune(smi, n_virtual_nodes=2)
        _compare_graph(sample, graph)
        labeled = release.features.smiles_to_graph(
            smi, release.vocab, n_virtual_nodes=2
        )
        _compare_graph(sample, labeled)
        assert torch.equal(sample.kpgt_triplet_label, labeled.ndata["label"])
        bits = Chem.RDKFingerprint(
            Chem.MolFromSmiles(smi), minPath=1, maxPath=7, fpSize=512
        )
        fp = torch.tensor(list(bits), dtype=torch.float32)
        md = torch.tensor(
            np.nan_to_num(release.descriptor.process(smi)[1:]), dtype=torch.float32
        )
        assert torch.equal(sample.kpgt_fingerprint[0], fp)
        installed = compute_rdkit2d_normalized(Chem.MolFromSmiles(smi))
        torch.testing.assert_close(
            torch.tensor(installed, dtype=md.dtype), md, rtol=0, atol=1.0e-7
        )
        rows.append((smi, graph, fp, sample.kpgt_descriptor[0], torch.zeros(1)))
    raw = release.collator.Collator_tune()(rows)
    batch = Batch.from_data_list(samples)
    _compare_graph(batch, raw[1])
    return batch, raw


def test_dgllife_paths_descriptor_and_forward_signature(release):
    batch, raw = _source_batch(release)
    model = release.model(**_DIMENSIONS)
    trainer = release.trainer(None, None, None, None, None, None, None, "cpu")
    with pytest.raises(TypeError, match="forward_tune"):
        trainer._forward_epoch(model, raw)
    assert batch.kpgt_token_count.sum() == (batch.kpgt_node_indicator <= 0).sum()


def _attach_head(release, model, targets=2):
    model.predictor = release.predictor(
        d_input_feats=model.d_g_feats * 3,
        n_tasks=targets,
        n_layers=2,
        predictor_drop=0.0,
        device="cpu",
        d_hidden_feats=256,
    )
    del model.node_predictor, model.fp_predictor, model.md_predictor


def _observations(model):
    states = []
    for layer in (
        model.triplet_emb,
        model.model.dist_attn_layer,
        model.model.path_attn_layer,
        *model.model.mol_T_layers,
    ):
        layer.register_forward_hook(
            lambda module, args, value: states.append(value.detach().clone())
        )
    return states


def _compare_tune(local, source, batch, raw):
    expected, actual = _observations(source), _observations(local)
    prediction = source.forward_tune(*raw[1:4])
    current = local(batch)
    assert len(actual) == len(expected) == 3 + len(local.model.mol_T_layers)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=5e-5)
    torch.testing.assert_close(current, prediction, rtol=2e-4, atol=5e-5)
    return current, prediction


def test_released_backbone(release):
    if not _BASE.is_file():
        pytest.skip("Supply the released KPGT base.pth")
    batch, raw = _source_batch(release)
    model = build_model(
        _spec(), {"pretrained_checkpoint": str(_BASE)}, BuildContext(153, 14, 2)
    ).eval()
    source = release.model(
        d_node_feats=137,
        d_edge_feats=14,
        d_g_feats=768,
        n_heads=12,
        n_mol_layers=12,
        d_hpath_ratio=12,
        n_node_types=release.vocab.vocab_size,
    ).eval()
    params = torch.load(_BASE, weights_only=True, map_location="cpu")
    source.load_state_dict(
        {key.removeprefix("module."): val for key, val in params.items()}
    )
    assert len(params) == 207
    del params
    _attach_head(release, source)
    model.predictor.load_state_dict(source.predictor.state_dict())
    assert len(source.state_dict()) == len(model.state_dict()) == 199
    with torch.no_grad():
        _compare_tune(model, source, batch, raw)


def _compare_gradients(model, source):
    parameters = dict(model.named_parameters())
    for key, parameter in source.named_parameters():
        if key.startswith(("node_predictor.", "fp_predictor.", "md_predictor.")):
            counterpart = parameters[key]
        else:
            counterpart = parameters.get("backbone." + key, parameters.get(key))
        assert counterpart is not None, key
        assert (parameter.grad is None) == (counterpart.grad is None), key
        if parameter.grad is not None:
            torch.testing.assert_close(
                counterpart.grad, parameter.grad, rtol=8e-4, atol=3e-6, msg=key
            )


@pytest.mark.parametrize("index", [0, 1])
def test_native_update_and_transformers_step(release, index):
    torch.manual_seed(37)
    batch, raw = _source_batch(release)
    source = release.model(**_DIMENSIONS)
    _attach_head(release, source)
    model = KPGT(num_targets=2, **_DIMENSIONS)
    model.load_state_dict(source.state_dict())
    current, prediction = _compare_tune(model, source, batch, raw)
    file = release.deps / "optimization.py"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "bdf5a11afd6c70b78ab836bfc1ace5bb50969c4d28b723d71a7346a4828d5d45"
    )
    hf = definitions(
        file,
        "AdamW get_polynomial_decay_schedule_with_warmup",
        torch=torch,
        Optimizer=torch.optim.Optimizer,
        math=math,
        LambdaLR=torch.optim.lr_scheduler.LambdaLR,
        require_version=lambda _: None,
    )
    ref_optimizer = hf.AdamW(source.parameters(), lr=3e-5, no_deprecation_warning=True)
    steps = 50 * 67 // 32
    ref_schedule = hf.get_polynomial_decay_schedule_with_warmup(
        ref_optimizer, steps // 10, steps, 1e-9
    )
    training = _recipe(index)
    optimizer = build_optimizer(model, training)
    schedule = build_scheduler(optimizer, training, 2, num_training_samples=67)
    targets = torch.randint(0, 2, prediction.shape).float()
    mask = torch.rand_like(targets) > 0.35
    terms = F.mse_loss if index else F.binary_cross_entropy_with_logits
    adapter = RegressionTaskAdapter() if index else BinaryClassificationTaskAdapter()
    objective = KPGT_PROFILES[index].objective.fit({})
    result = objective(ModelTrainingOutput(current), targets, mask, adapter)
    loss = (terms(prediction, targets, reduction="none") * mask).mean()
    loss.backward()
    result.loss.backward()
    torch.testing.assert_close(result.loss, loss)
    _compare_gradients(model, source)
    for network in (model, source):
        nn.utils.clip_grad_norm_(network.parameters(), 5.0)
    ref_schedule.step()
    assert ref_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    ref_optimizer.step()
    optimizer.step()
    for key, value in source.state_dict().items():
        torch.testing.assert_close(
            model.state_dict()[key], value, rtol=1e-5, atol=1e-7, msg=key
        )
    for _ in range(steps + 2):
        ref_schedule.step()
        schedule.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            ref_optimizer.param_groups[0]["lr"], abs=1e-14
        )


def test_masked_triplets_and_disturbed_knowledge(release):
    torch.manual_seed(18)
    samples = _samples()
    raw_rows = [
        (smi, item.kpgt_fingerprint[0], item.kpgt_descriptor[0])
        for smi, item in zip(_SMILES, samples)
    ]
    pack = release.collator.Collator_pretrain(
        release.vocab, 5, 2, candi_rate=0.5, fp_disturb_rate=0.5, md_disturb_rate=0.5
    )
    state = np.random.get_state()
    try:
        np.random.seed(37)
        _, graph, fp, md, labels, noisy_fp, noisy_md = pack(raw_rows)
    finally:
        np.random.set_state(state)
    batch = Batch.from_data_list(samples)
    model = KPGTPretrainer(**_DIMENSIONS)
    source = release.model(n_node_types=release.vocab.vocab_size, **_DIMENSIONS)
    unmatched = model.load_state_dict(
        {
            (
                key
                if key.startswith(("node_predictor.", "fp_predictor.", "md_predictor."))
                else "backbone." + key
            ): value
            for key, value in source.state_dict().items()
        },
        strict=False,
    )
    assert not unmatched.unexpected_keys
    assert set(unmatched.missing_keys) == {
        "backbone.predictor." + key for key in model.backbone.predictor.state_dict()
    }
    fields = model.backbone.validated_fields(batch)
    fields.update(
        kpgt_begin_end=graph.ndata["begin_end"],
        kpgt_bond_attr=graph.ndata["edge"],
        kpgt_node_indicator=graph.ndata["vavn"],
    )
    mask = graph.ndata["mask"]
    assert torch.equal(labels, batch.kpgt_triplet_label[mask >= 1])
    assert (fp != noisy_fp).sum() == fp.numel() // 2
    assert (md != noisy_md).sum() == md.numel() // 2
    actual = model(fields, noisy_fp, noisy_md, mask)
    expected = source(graph, noisy_fp, noisy_md)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)
    weight = torch.linspace(0.1, 1.0, 512)
    losses = compute_pretraining_losses(*actual, labels, fp, md, fp_pos_weight=weight)
    original = (
        F.cross_entropy(expected[0], labels)
        + F.binary_cross_entropy_with_logits(expected[1], fp, weight=weight)
        + F.mse_loss(expected[2], md)
    ) / 3
    torch.testing.assert_close(original, losses["loss"])
    original.backward()
    losses["loss"].backward()
    _compare_gradients(model, source)
