"""Public CLI checks for runtime model-contract inspection."""

import json

from molgnn.cli import main
from molgnn.registry import available_models, clear_registry


def test_list_families_and_taxonomy_json(capsys) -> None:
    assert main(["list-families"]) == 0
    assert "transformer" in capsys.readouterr().out.splitlines()
    assert main(["list-models", "--families", "hierarchical", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {s["name"] for s in payload} == {"hignn", "himnet", "himol", "fragnet"}
    assert all("hierarchical" in s["taxonomy"]["families"] for s in payload)


def test_benchmark_family_dry_run_does_not_train(tmp_path, capsys, monkeypatch) -> None:
    import pytest

    path = tmp_path / "legacy.yaml"
    path.write_text("model: {name: gcn_baseline}\n", encoding="utf-8")
    monkeypatch.setattr(
        "molgnn.runner.run_benchmark", lambda *a: pytest.fail("dry run trained")
    )
    assert (
        main(
            [
                "benchmark",
                "--config",
                str(path),
                "--families",
                "hierarchical",
                "--dry-run",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["families"] == ["hierarchical"]
    assert payload["models"] == ["hignn", "himnet", "fragnet", "himol"]


def test_benchmark_routes_family_config_and_prunes_only_cli_inactive_overrides(
    tmp_path, capsys, monkeypatch
) -> None:
    from molgnn.runner import BenchmarkResult

    path = tmp_path / "legacy.yaml"
    path.write_text(
        "model: {name: gcn_baseline, parameters: {hidden_dim: 8}}\n", encoding="utf-8"
    )
    captured = []

    def fake_run(config):
        captured.append(config)
        return BenchmarkResult(completed=(), failed=())

    monkeypatch.setattr("molgnn.runner.run_benchmark", fake_run)
    assert main(["benchmark", "--config", str(path), "--families", "transformer"]) == 0
    assert captured[0].models is None
    assert captured[0].model_families == ("transformer",)
    assert not captured[0].model_overrides
    capsys.readouterr()


def test_invalid_family_cli_reports_error(capsys, tmp_path) -> None:
    assert main(["list-models", "--families", "typo"]) == 2
    assert "unknown model family" in capsys.readouterr().err
    path = tmp_path / "config.yaml"
    path.write_text("{}", encoding="utf-8")
    assert (
        main(["benchmark", "--config", str(path), "--families", "typo", "--dry-run"])
        == 2
    )
    assert "unknown model family" in capsys.readouterr().err


def test_smoke_family_selector_routes_only_selected_models(
    tmp_path, capsys, monkeypatch
) -> None:
    from types import SimpleNamespace

    captured = []

    def fake_smoke(*args, **kwargs):
        captured.append(kwargs["model_names"])
        return SimpleNamespace(
            passed=48, failed=0, report_path=tmp_path, summary_path=tmp_path
        )

    monkeypatch.setattr("molgnn.moleculenet_smoke.run_moleculenet_smoke", fake_smoke)
    assert main(["moleculenet-smoke", "--families", "hierarchical"]) == 0
    assert captured == [["hignn", "himnet", "fragnet", "himol"]]
    capsys.readouterr()


def test_describe_model_text_lazily_registers_builtins(capsys) -> None:
    clear_registry()

    exit_code = main(["describe-model", "--model", "hignn"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "Model: hignn" in captured.out
    assert "Required batch fields: x, edge_index, edge_attr" in captured.out
    assert "Graph transform: brics_fragments" in captured.out
    assert "Prediction reducer: identity" in captured.out
    assert "Benchmark enabled: true" in captured.out
    assert "Benchmark order: 40" in captured.out
    assert "architecture card" not in captured.out.lower()
    assert "paper" not in captured.out.lower()
    assert "source" not in captured.out.lower()
    assert "hignn" in available_models()


def test_describe_model_json_exposes_only_the_runtime_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "dmpnn", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "dmpnn"
    assert payload["required_batch_fields"] == [
        "x",
        "edge_index",
        "edge_attr",
        "reverse_edge_index",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "directed_edges"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["geometry_requirement"] == "none"
    assert payload["geometry_role"] == "none"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 30
    assert set(payload) == {
        "name",
        "required_batch_fields",
        "optional_batch_fields",
        "graph_transform_name",
        "prediction_reducer_name",
        "geometry_requirement",
        "geometry_role",
        "benchmark_enabled",
        "benchmark_order",
        "taxonomy",
        "method",
    }


def test_describe_model_reports_ampnn_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "ampnn", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "ampnn"
    assert payload["required_batch_fields"] == [
        "x",
        "edge_index",
        "ampnn_edge_type",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "ampnn_edge_types"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 25


def test_describe_model_reports_emnn_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "emnn", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "emnn"
    assert payload["required_batch_fields"] == [
        "x",
        "edge_index",
        "edge_attr",
        "reverse_edge_index",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "directed_edges"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 35


def test_describe_model_reports_dimenet_coordinate_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "dimenet", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "dimenet"
    assert payload["required_batch_fields"] == [
        "atomic_number",
        "pos",
        "dimenet_edge_index",
        "dimenet_triplet_edge_index",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "dimenet_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["geometry_requirement"] == "required"
    assert payload["geometry_role"] == "pure_3d"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 32


def test_describe_model_reports_dimenet_pp_coordinate_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "dimenet_pp", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "dimenet_pp"
    assert payload["required_batch_fields"] == [
        "atomic_number",
        "pos",
        "dimenet_edge_index",
        "dimenet_triplet_edge_index",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "dimenet_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["geometry_requirement"] == "required"
    assert payload["geometry_role"] == "pure_3d"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 42


def test_describe_model_reports_gpspp_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "gpspp", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "gpspp"
    assert payload["required_batch_fields"] == [
        "x",
        "edge_index",
        "edge_attr",
        "gpspp_pair_index",
        "gpspp_spd",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "gpspp_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 67


def test_describe_model_reports_himnet_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "himnet", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "himnet"
    assert payload["required_batch_fields"] == [
        "himnet_x",
        "himnet_edge_index",
        "himnet_edge_attr",
        "himnet_reverse_edge_index",
        "himnet_node_batch",
        "himnet_node_type",
        "himnet_fp",
    ]
    assert payload["graph_transform_name"] == "himnet_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_order"] == 70


def test_describe_model_reports_mpnn_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "mpnn", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "mpnn"
    assert payload["required_batch_fields"] == [
        "x",
        "edge_index",
        "mpnn_edge_type",
        "batch",
    ]
    assert payload["graph_transform_name"] == "mpnn_edge_types"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_order"] == 45


def test_describe_model_reports_mpnn_3d_distance_bin_contract(capsys) -> None:
    exit_code = main(
        ["describe-model", "--model", "mpnn_3d_distance_bins", "--format", "json"]
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "mpnn_3d_distance_bins"
    assert payload["required_batch_fields"] == [
        "x",
        "mpnn_3d_edge_index",
        "mpnn_3d_edge_type",
        "batch",
    ]
    assert payload["graph_transform_name"] == "mpnn_3d_distance_bins"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 46


def test_describe_model_reports_weave_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "weave", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "weave"
    assert payload["required_batch_fields"] == [
        "x",
        "weave_pair_index",
        "weave_pair_attr",
        "batch",
    ]
    assert payload["optional_batch_fields"] == []
    assert payload["graph_transform_name"] == "weave_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 65


def test_describe_model_reports_potentialnet_contract(capsys) -> None:
    exit_code = main(["describe-model", "--model", "potentialnet", "--format", "json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert exit_code == 0
    assert captured.err == ""
    assert payload["name"] == "potentialnet"
    assert payload["required_batch_fields"] == [
        "x",
        "potentialnet_bond_edge_index",
        "potentialnet_bond_edge_type",
        "ligand_mask",
        "batch",
    ]
    assert payload["optional_batch_fields"] == [
        "potentialnet_stage2_edge_index",
        "potentialnet_stage2_edge_type",
        "potentialnet_use_spatial",
    ]
    assert payload["graph_transform_name"] == "potentialnet_inputs"
    assert payload["prediction_reducer_name"] == "identity"
    assert payload["benchmark_enabled"] is True
    assert payload["benchmark_order"] == 80


def test_describe_model_reports_unknown_names_without_a_traceback(capsys) -> None:
    exit_code = main(["describe-model", "--model", "missing_model"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "Model description error: unknown model 'missing_model'" in captured.err
    assert "Available models:" in captured.err
    assert "Traceback" not in captured.err
