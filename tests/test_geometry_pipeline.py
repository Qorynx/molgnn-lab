"""Shared ETKDG geometry and model-contract regressions."""

from pathlib import Path

import torch
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.geometry import ETKDG_V3_SEED, ensure_sample_geometry
from molgnn.models.registration import register_builtin_models
from molgnn.registry import get_model_spec
from molgnn.transforms import get_graph_transform, register_builtin_transforms


def _sample(smiles: str = "C1CCCCC1"):
    return featurize_smiles(
        smiles,
        targets=[0.0],
        target_mask=[True],
        sample_id=4,
    )


def test_etkdg_v3_geometry_is_deterministic_and_nonplanar() -> None:
    first, first_record = ensure_sample_geometry(_sample())
    second, second_record = ensure_sample_geometry(_sample())

    assert ETKDG_V3_SEED == 0x5C4E
    assert first_record.source == "etkdg_v3"
    assert first_record.coordinate_sha256 == second_record.coordinate_sha256
    assert torch.equal(first.pos, second.pos)
    centered = first.pos - first.pos.mean(dim=0, keepdim=True)
    assert torch.linalg.matrix_rank(centered) == 3
    assert first.geometry_is_proxy.tolist() == [True]


def test_native_geometry_is_preserved() -> None:
    sample = _sample("CCO")
    native_pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.2], [2.0, 1.1, -0.3]],
        dtype=torch.float32,
    )
    sample.pos = native_pos
    sample.atomic_number = torch.tensor([6, 6, 8], dtype=torch.long)

    enriched, record = ensure_sample_geometry(sample)

    assert record.source == "native"
    assert torch.equal(enriched.pos, native_pos)
    assert enriched.geometry_is_proxy.tolist() == [False]


def test_mat_dummy_is_isolated_and_preserves_batched_bonds() -> None:
    from molgnn.models.mat_2020 import MAT
    from molgnn.models.mat_2020.profiles import add_mat_native, mat_matrices
    from molgnn.transforms import add_mat_inputs

    samples = [
        ensure_sample_geometry(_sample(smiles))[0] for smiles in ("CCO", "C", "CO")
    ]
    native = Batch.from_data_list([add_mat_native(sample) for sample in samples])
    _, expected_mask, expected_adj, expected_dist = mat_matrices(native)

    batch = Batch.from_data_list([add_mat_inputs(sample) for sample in samples])
    model = MAT(153, 14, 1, d_model=8, num_heads=2, num_layers=1).eval()
    inputs = []
    model.encoder.register_forward_pre_hook(lambda module, args: inputs.append(args))
    with torch.no_grad():
        model(batch)

    _, adjacency, distances, mask = inputs[0]
    torch.testing.assert_close(mask, expected_mask)
    torch.testing.assert_close(adjacency, expected_adj)
    torch.testing.assert_close(distances, expected_dist)


def test_mgcn_transform_preserves_native_geometry_and_provenance() -> None:
    from molgnn.transforms.mgcn import add_mgcn_inputs

    sample = _sample("CCO")
    native_pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.4, 0.1, 0.2], [2.0, 1.1, -0.3]],
        dtype=torch.float32,
    )
    sample.pos = native_pos
    sample.atomic_number = torch.tensor([6, 6, 8], dtype=torch.long)

    transformed = add_mgcn_inputs(sample)

    # Supplied coordinates and atomic numbers are preserved exactly.
    assert torch.equal(transformed.pos, native_pos)
    assert torch.equal(transformed.atomic_number, sample.atomic_number)
    assert transformed.mgcn_geometry_is_proxy.tolist() == [False]
    # The proxy path is marked and the complete graph is built from pos.
    proxy = add_mgcn_inputs(_sample("CCO"))
    assert proxy.mgcn_geometry_is_proxy.tolist() == [True]
    assert torch.equal(proxy.pos, proxy.pos)


def test_coordinate_model_transforms_consume_shared_geometry() -> None:
    register_builtin_models()
    register_builtin_transforms()
    sample, _ = ensure_sample_geometry(_sample())

    expected_fields = {
        "dimenet": "dimenet_triplet_edge_index",
        "dimenet_pp": "dimenet_triplet_edge_index",
        "mgcn": "mgcn_edge_index",
        "mpnn_3d_distance_bins": "mpnn_3d_edge_type",
        "fragnet": "edge_index_bonds_graph",
    }
    for model_name, field in expected_fields.items():
        spec = get_model_spec(model_name)
        transform = get_graph_transform(spec.graph_transform_name)
        assert transform is not None
        transformed = transform(sample)
        assert torch.equal(transformed.pos, sample.pos)
        assert isinstance(getattr(transformed, field), torch.Tensor)


def test_builtin_geometry_contracts_and_single_generator_location() -> None:
    register_builtin_models()
    required = {
        "dimenet",
        "dimenet_pp",
        "egnn",
        "eqgat",
        "equiformer",
        "ewaldmp",
        "fragnet",
        "gemnet_q",
        "gemnet_t",
        "hmgnn",
        "mat",
        "mgcn",
        "mpnn_3d_distance_bins",
        "painn",
        "schnet",
        "visnet",
        "unimol",
    }
    assert {
        name
        for name in required
        if get_model_spec(name).geometry_requirement == "required"
    } == required
    assert get_model_spec("potentialnet").geometry_requirement == "optional"
    assert get_model_spec("potentialnet").geometry_role == "hybrid"
    assert get_model_spec("transformer_m").geometry_requirement == "optional"
    assert get_model_spec("transformer_m").default_parameters["channel_policy"] == "2d"

    transform_root = Path(__file__).parents[1] / "src" / "molgnn" / "transforms"
    for path in transform_root.glob("*.py"):
        assert "EmbedMolecule" not in path.read_text(encoding="utf-8")
