from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from unimol_oracle import assets, inputs, oracle, original

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.registration import register_builtin_models
from molgnn.models.unimol_2023.native import (
    MolecularProperty,
    load_molecular_state,
    release_name,
)
from molgnn.models.unimol_2023.pretraining import MolecularPretraining
from molgnn.models.unimol_2023.profiles import UNIMOL_PROFILES, MolecularObjective
from molgnn.models.unimol_2023.tokens import (
    SYMBOLS,
    TOKEN,
    TokenBatch,
    add_all_h,
    add_no_h,
    corrupt_tokens,
    molecule_tokens,
    padded_tokens,
)
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.registry import (
    BuildContext,
    RegistryError,
    build_model,
    get_model_spec,
    resolve_initialization,
)
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter

SHAPE = {"embed_dim": 16, "ffn_embed_dim": 32, "num_heads": 4, "num_layers": 2}


@pytest.fixture
def reference(monkeypatch, source_module):
    return oracle(monkeypatch, source_module)


def _sample(smiles, index=1):
    return featurize_smiles(smiles, targets=[0.0], target_mask=[True], sample_id=index)


def _batch(transform=add_no_h):
    return Batch.from_data_list(
        [transform(_sample("CCO")), transform(_sample("CCOCOCF", 2))]
    )


def _profile(dataset, hydrogens="all_h"):
    return next(
        p for p in UNIMOL_PROFILES if p.name == f"unimol_{dataset}_{hydrogens}_v1"
    )


def _small(profile):
    kwargs = {**profile.parameters, **SHAPE, "initialization": "scratch"}
    return MolecularProperty(kwargs["target_width"], **kwargs)


def test_hydrogen_and_padding_contract():
    hydrogens = padded_tokens(_batch(add_all_h))
    batch = padded_tokens(_batch())
    assert hydrogens.tokens[0].eq(TOKEN["H"]).sum() == 6
    assert batch.tokens.shape == (2, 16)
    assert batch.tokens[0, :6].tolist() == [1, 4, 4, 6, 2, 0]
    torch.testing.assert_close(batch.positions.sum(1), torch.zeros(2, 3))
    pairs, distances = batch.pair_features()
    assert pairs[0, 1, 3] == 4 * 31 + 6
    assert pairs[0, 3, 1] == 6 * 31 + 4
    assert not pairs[0, :, 5:].any() and not distances[0, 5:, :].any()
    assert distances[0, 0, 1] > 0 and distances[0, 0, 4] == 0


def test_probabilities_and_regression_tta():
    first = add_no_h(_sample("COF"))
    views = torch.stack([first.pos, 4 * first.pos, 0.1 * first.pos])
    ensemble = molecule_tokens(first, all_h=False, conformers=views)
    other = add_no_h(_sample("CC", 2))
    grouped = Batch.from_data_list([ensemble, other])
    separate = Batch.from_data_list(
        [molecule_tokens(first, all_h=False, conformers=xyz[None]) for xyz in views]
    )
    assert padded_tokens(grouped, sample=True).owners.tolist() == [0, 1]
    for task in ("esol", "bbbp", "tox21"):
        model = _small(_profile(task, "no_h")).eval()
        actual, expected = model(grouped)[0], model(separate)
        if task != "esol":
            actual, expected = actual.sigmoid(), expected.sigmoid()
        torch.testing.assert_close(actual, expected.mean(0))


def test_crop_depends_on_record_instead_of_batch_position():
    large = add_no_h(_sample("CC", 13))
    large.unimol_tokens = torch.arange(300) % 20 + 4
    large.unimol_lengths = torch.tensor([300])
    large.unimol_xyz = torch.randn(300, 3)
    single = padded_tokens(Batch.from_data_list([large]))
    paired = padded_tokens(Batch.from_data_list([add_no_h(_sample("CC")), large]))
    assert single.valid.sum() == 258
    torch.testing.assert_close(single.positions[0], paired.positions[1])


def test_seeded_corruption_matches_source(reference):
    assert tuple(reference.dictionary.symbols) == SYMBOLS
    tokens = torch.tensor([[1] + list(range(4, 30)) * 6 + [2]])
    coords = torch.randn(*tokens.shape, 3)
    clean = TokenBatch(tokens, coords, torch.tensor([0]))
    source = reference.masks(
        [tokens[0, 1:-1].numpy()],
        [coords[0, 1:-1].numpy()],
        reference.dictionary,
        0,
        30,
        "uniform",
        seed=13,
        leave_unmasked_prob=0.05,
        random_token_prob=0.05,
    )
    for epoch in range(12):
        source.epoch = epoch
        expected = source[0]
        corrupted, selected = corrupt_tokens(clean, seed=13, epoch=epoch, indices=[0])
        torch.testing.assert_close(corrupted.tokens[0, 1:-1], expected["atoms"])
        torch.testing.assert_close(
            corrupted.positions[0, 1:-1], expected["coordinates"], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(selected[0, 1:-1], expected["targets"].ne(0))


def test_pretraining_gradients_and_unpadded_repair(reference):
    torch.manual_seed(411)
    source = original(reference)
    local = MolecularPretraining(**SHAPE)
    load_molecular_state(local, source.state_dict(), encoder_only=False)
    clean = padded_tokens(_batch(add_all_h))
    masked, selected = corrupt_tokens(clean, seed=1, epoch=7, indices=[0, 1])
    task = SimpleNamespace(dictionary=reference.dictionary, args=source.args, seed=1)
    sample = {
        "net_input": inputs(masked),
        "target": {
            "tokens_target": clean.tokens * selected,
            "coord_target": clean.positions,
            "distance_target": clean.pair_features()[1],
        },
    }
    torch.manual_seed(14)
    expected = source(**inputs(masked), encoder_masked_tokens=selected)
    torch.manual_seed(14)
    actual = local(masked, selected)
    for result, target in zip(vars(actual).values(), expected, strict=True):
        torch.testing.assert_close(result, target)
    torch.manual_seed(14)
    loss, _, _ = reference.loss(task)(source, sample)
    actual_loss = actual.loss(clean, selected)
    torch.testing.assert_close(actual_loss, loss)
    loss.backward()
    actual_loss.backward()
    parameters = dict(source.named_parameters())
    for key, value in local.named_parameters():
        torch.testing.assert_close(
            value.grad, parameters[release_name(key)].grad, rtol=2e-4, atol=2e-5
        )
    full = padded_tokens(Batch.from_data_list([add_no_h(_sample("CCCCCC"))]))
    chosen = full.tokens.eq(4)
    with pytest.raises(AttributeError, match="float"):
        source(**inputs(full), encoder_masked_tokens=chosen)
    assert local(full, chosen).loss(full, chosen).isfinite()
    empty = torch.zeros_like(chosen)
    assert local(full, empty).loss(full, empty) is None


@pytest.mark.parametrize("dataset", ["bbbp", "clintox", "esol", "qm8"])
def test_finetune_loss_and_head(reference, dataset):
    torch.manual_seed(44)
    source = original(reference, pretrain=False).eval()
    model = _small(_profile(dataset)).eval()
    load_molecular_state(model.backbone, source.state_dict(), encoder_only=True)
    width = model.pooler[-1].out_features
    source.register_classification_head("property", num_classes=width)
    head = source.classification_heads["property"]
    model.pooler[1].load_state_dict(head.dense.state_dict())
    model.pooler[-1].load_state_dict(head.out_proj.state_dict())
    batch = _batch(add_all_h)
    logits = source(
        **inputs(padded_tokens(batch)), classification_head_name="property"
    )[0]
    output = model.forward_training(batch)
    torch.testing.assert_close(output.components["raw_logits"], logits)
    targets = torch.randint(2, output.prediction.shape).float()
    valid = torch.ones_like(targets, dtype=torch.bool)
    sample = {"target": {"finetune_target": targets}}
    task = SimpleNamespace(args=SimpleNamespace(num_classes=width), mean=None, std=None)
    adapter = BinaryClassificationTaskAdapter()
    if dataset == "bbbp":
        sample["target"]["finetune_target"] = targets.long()
        loss = reference.cls.FinetuneCrossEntropyLoss(task).compute_loss(
            None, logits, sample
        )
    elif dataset == "clintox":
        valid[0, 1] = False
        loss = reference.cls.MultiTaskBCELoss(task).compute_loss(
            None, logits, sample, is_valid=valid
        )
    else:
        adapter = RegressionTaskAdapter(
            loss_name="smooth_l1" if dataset == "qm8" else "mse"
        )
        criterion = (
            reference.reg.FinetuneSmoothMAELoss
            if dataset == "qm8"
            else reference.reg.FinetuneMSELoss
        )
        loss = criterion(task).compute_loss(None, logits, sample)
    actual = MolecularObjective()(output, targets, valid, adapter).loss
    torch.testing.assert_close(actual, loss / 2)
    actual.backward()
    loss.div(2).backward()
    torch.testing.assert_close(
        model.backbone.embed_tokens.weight.grad, source.embed_tokens.weight.grad
    )


def test_optimizer_and_relative_lr(reference):
    params = _profile("bbbp").training
    recipe = TrainingConfig(
        **params, monitor="roc_auc", monitor_mode="max", device="cpu", num_workers=0
    )
    local = torch.nn.Linear(2, 2, bias=False)
    other = torch.nn.Parameter(local.weight.detach().clone())
    optimizer = build_optimizer(local, recipe)
    source = reference.optimizer([other], lr=4e-4, betas=(0.9, 0.99), eps=1e-6)
    for scale in (1e-7, 1e-5, 1.0):
        local.weight.grad = other.grad = torch.randn_like(other) * scale
        optimizer.step()
        source.step()
        torch.testing.assert_close(local.weight, other, atol=1e-7, rtol=1e-6)
    schedule = build_scheduler(optimizer, recipe, 13, num_training_samples=1639)
    steps = (int(np.ceil(1639 / 32)) + 1) // 4 * 40
    warmup = int(0.06 * steps)
    for index in range(steps + 2):
        multiplier = min(index / warmup, max(0.0, (steps - index) / (steps - warmup)))
        assert optimizer.param_groups[0]["lr"] == pytest.approx(multiplier * 4e-4)
        optimizer.step()
        schedule.step()


@pytest.mark.parametrize("variant", ["all_h", "no_h"])
def test_official_checkpoint(reference, variant):
    register_builtin_models()
    profile = _profile("esol", variant)
    spec = select_method_profile(get_model_spec("unimol"), profile.name)
    checkpoint = assets() / "Uni-Mol" / f"mol_pre_{variant}_220816.pt"
    other = "all_h" if variant == "no_h" else "no_h"
    bad = checkpoint.with_name(f"mol_pre_{other}_220816.pt")
    with pytest.raises(RegistryError, match="requires pretrained_checkpoint"):
        resolve_initialization(spec, profile.parameters)
    with pytest.raises(RegistryError, match="differs"):
        resolve_initialization(spec, {"pretrained_checkpoint": str(bad)})
    model = build_model(
        spec, {"pretrained_checkpoint": str(checkpoint)}, BuildContext(153, 14, 1)
    ).eval()
    assert model.checkpoint_info["tensor_count"] == 193
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    source = original(reference, width=512, heads=64, ffn=2048, depth=15).eval()
    source.load_state_dict(state)
    source.args.mode = "infer"
    batch = padded_tokens(_batch(add_all_h if variant == "all_h" else add_no_h))
    with torch.no_grad():
        expected, pairs = source(**inputs(batch), features_only=True)
        result = model.backbone(batch)
    torch.testing.assert_close(result.nodes, expected, rtol=1e-4, atol=4e-5)
    torch.testing.assert_close(result.pairs, pairs, rtol=1e-4, atol=4e-5)
    del model, source
    pretraining = MolecularPretraining()
    assert load_molecular_state(pretraining, state, encoder_only=False) == 211
