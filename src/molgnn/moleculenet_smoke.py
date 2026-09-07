"""Sequential tiny-data training matrix for the PyG MoleculeNet collection.

The fixtures preserve each dataset's task type and target width while keeping
only nine deterministic molecules. Coordinate-backed architectures use the
same shared deterministic ETKDGv3 geometry pipeline as production runs.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, cast

import torch

from .config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    ModelOverrideConfig,
    ResolvedConfig,
    TaskConfig,
    TrainingConfig,
)
from .data import MolecularData
from .featurizer import featurize_smiles
from .models.registration import register_builtin_models
from .registry import available_models, get_model_spec
from .runner import run_benchmark


class MoleculeNetSmokeError(RuntimeError):
    """Raised when the smoke matrix cannot be planned or persisted."""


@dataclass(frozen=True)
class MoleculeNetDatasetSpec:
    """Task metadata retained by one tiny MoleculeNet fixture."""

    name: str
    display_name: str
    task_type: Literal["regression", "binary_classification"]
    num_targets: int

    @property
    def target_columns(self) -> tuple[str, ...]:
        return tuple(f"target_{index:03d}" for index in range(self.num_targets))


@dataclass(frozen=True)
class MoleculeNetSmokeEntry:
    """Outcome for one dataset/model training pair."""

    dataset_name: str
    model_name: str
    status: Literal["passed", "failed"]
    stage: str
    error_type: str
    error_message: str
    run_dir: str


@dataclass(frozen=True)
class MoleculeNetSmokeResult:
    """Complete smoke-matrix result and its durable report path."""

    entries: tuple[MoleculeNetSmokeEntry, ...]
    report_path: Path
    summary_path: Path

    @property
    def passed(self) -> int:
        return sum(entry.status == "passed" for entry in self.entries)

    @property
    def failed(self) -> int:
        return sum(entry.status == "failed" for entry in self.entries)


MOLECULENET_DATASETS: tuple[MoleculeNetDatasetSpec, ...] = (
    MoleculeNetDatasetSpec("esol", "ESOL", "regression", 1),
    MoleculeNetDatasetSpec("freesolv", "FreeSolv", "regression", 1),
    MoleculeNetDatasetSpec("lipo", "Lipophilicity", "regression", 1),
    MoleculeNetDatasetSpec("pcba", "PCBA", "binary_classification", 128),
    MoleculeNetDatasetSpec("muv", "MUV", "binary_classification", 17),
    MoleculeNetDatasetSpec("hiv", "HIV", "binary_classification", 1),
    MoleculeNetDatasetSpec("bace", "BACE", "binary_classification", 1),
    MoleculeNetDatasetSpec("bbbp", "BBBP", "binary_classification", 1),
    MoleculeNetDatasetSpec("tox21", "Tox21", "binary_classification", 12),
    MoleculeNetDatasetSpec("toxcast", "ToxCast", "binary_classification", 617),
    MoleculeNetDatasetSpec("sider", "SIDER", "binary_classification", 27),
    MoleculeNetDatasetSpec("clintox", "ClinTox", "binary_classification", 2),
)

_SMILES: tuple[str, ...] = (
    "CC",
    "CO",
    "CCC",
    "CCO",
    "CCN",
    "C=O",
    "c1ccccc1",
    "CC(=O)O",
    "C1CCCCC1",
)
_SPLITS: tuple[str, ...] = (
    "train",
    "train",
    "train",
    "train",
    "train",
    "validation",
    "validation",
    "test",
    "test",
)


# Small, architecture-valid dimensions keep the full compatibility matrix practical.
# Every built-in model must have an explicit profile so newly registered models
# cannot silently enter the smoke matrix with an expensive paper-sized default.
SMOKE_MODEL_PARAMETERS: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {
        "3d_infomax": {
            "hidden_dim": 16,
            "propagation_depth": 2,
            "dropout": 0.0,
            "readout_hidden_dim": 8,
            "readout_layers": 2,
            "mid_batch_norm": False,
            "last_batch_norm": False,
            "readout_batchnorm": False,
        },
        "ampnn": {
            "message_dim": 8,
            "num_message_passing_steps": 1,
            "message_hidden_dims": (8,),
            "attention_hidden_dims": (8,),
            "gather_dim": 8,
            "gather_gate_hidden_dims": (8,),
            "gather_value_hidden_dims": (8,),
            "predictor_hidden_dims": (8,),
        },
        "attentivefp": {
            "hidden_dim": 8,
            "num_atom_layers": 1,
            "num_molecule_layers": 1,
            "dropout": 0.0,
        },
        "dimenet": {
            "hidden_dim": 8,
            "num_blocks": 1,
            "num_bilinear": 2,
            "num_spherical": 2,
            "num_radial": 2,
            "num_before_skip": 1,
            "num_after_skip": 1,
            "num_dense_output": 1,
        },
        "dimenet_pp": {
            "hidden_dim": 8,
            "interaction_dim": 4,
            "basis_dim": 2,
            "output_dim": 8,
            "num_blocks": 1,
            "num_spherical": 2,
            "num_radial": 2,
            "num_before_skip": 1,
            "num_after_skip": 1,
            "num_dense_output": 1,
        },
        "dgt": {
            "dim_h": 16,
            "num_heads": 4,
            "num_layers": 2,
            "dropout": 0.0,
            "attn_dropout": 0.0,
            "batch_norm": True,
            "act": "gelu",
            "graph_pooling": "add",
            "head_layers": 1,
            "spd_max_length": 4,
            "rwse_steps": 4,
        },
        "dmpnn": {
            "hidden_dim": 8,
            "depth": 2,
            "ffn_hidden_dim": 8,
            "dropout": 0.0,
        },
        "egnn": {"hidden_dim": 8, "n_layers": 1, "dropout": 0.0},
        "emnn": {
            "edge_hidden_dim": 8,
            "num_message_passing_steps": 1,
            "edge_embedding_hidden_dims": (8,),
            "message_hidden_dims": (8,),
            "attention_hidden_dims": (8,),
            "gather_dim": 8,
            "gather_gate_hidden_dims": (8,),
            "gather_value_hidden_dims": (8,),
            "predictor_hidden_dims": (8,),
        },
        "eqgat": {
            "scalar_dim": 8,
            "vector_dim": 4,
            "depth": 2,
            "num_radial": 6,
        },
        "spherenet": {
            "hidden_dim": 8,
            "interaction_dim": 4,
            "output_dim": 8,
            "basis_dim_distance": 2,
            "basis_dim_angle": 2,
            "basis_dim_torsion": 2,
            "num_blocks": 1,
            "num_spherical": 2,
            "num_radial": 2,
            "num_before_skip": 1,
            "num_after_skip": 1,
            "num_output_layers": 1,
        },
        "equiformer": {
            "scalar_channels": 4,
            "vector_channels": 2,
            "tensor_channels": 1,
            "num_layers": 2,
            "num_radial": 4,
            "radial_hidden_dim": 4,
            "head_scalar_channels": 2,
            "head_vector_channels": 1,
            "head_tensor_channels": 1,
            "num_heads": 1,
            "ffn_multiplier": 2,
            "feature_scalar_channels": 4,
            "attention_dropout": 0.0,
        },
        "ewaldmp": {
            "hidden_dim": 8,
            "num_interactions": 2,
            "num_rbf": 6,
            "num_k_rbf": 8,
            "downprojection_size": 4,
        },
        "fragnet": {
            "emb_dim": 8,
            "num_layers": 1,
            "num_heads": 2,
            "drop_ratio": 0.0,
            "head_hidden_dims": (8,),
        },
        "gcn_baseline": {"hidden_dim": 8, "num_layers": 1},
        "unimol": {
            "embed_dim": 16,
            "ffn_embed_dim": 32,
            "num_layers": 1,
            "num_heads": 2,
            "num_gaussian_kernels": 8,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
            "pooler_dropout": 0.0,
            "max_seq_len": 64,
        },
        "gemnet_q": {
            "num_spherical": 2,
            "num_radial": 2,
            "num_blocks": 1,
            "atom_embedding_dim": 8,
            "edge_dim": 8,
            "triplet_dim": 4,
            "quadruplet_dim": 4,
            "rbf_dim": 4,
            "cbf_dim": 4,
            "sbf_dim": 4,
            "bilinear_triplet_dim": 4,
            "bilinear_quadruplet_dim": 4,
            "num_atom": 1,
        },
        "gemnet_t": {
            "num_spherical": 2,
            "num_radial": 2,
            "num_blocks": 1,
            "atom_embedding_dim": 8,
            "edge_dim": 8,
            "triplet_dim": 4,
            "quadruplet_dim": 4,
            "rbf_dim": 4,
            "cbf_dim": 4,
            "sbf_dim": 4,
            "bilinear_triplet_dim": 4,
            "bilinear_quadruplet_dim": 4,
            "num_atom": 1,
        },
        "gpspp": {
            "node_dim": 8,
            "edge_dim": 4,
            "global_dim": 4,
            "depth": 2,
            "num_heads": 2,
            "expansion": 2,
            "max_spd": 8,
            "encoder_dropout": 0.0,
            "node_dropout": 0.0,
            "edge_dropout": 0.0,
            "global_dropout": 0.0,
            "attention_dropout": 0.0,
            "ffn_dropout": 0.0,
            "max_stochastic_depth": 0.0,
            "decoder_hidden_dim": 8,
        },
        "graphormer": {
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 16,
            "dropout": 0.0,
            "max_path_length": 8,
            "spatial_pos_max": 16,
        },
        "grover": {
            "hidden_dim": 8,
            "num_mt_blocks": 1,
            "num_heads": 2,
            "attention_hidden_dim": 4,
            "depth": 2,
            "ffn_num_layers": 2,
            "dropout": 0.0,
            "dynamic_depth": "none",
        },
        "hignn": {
            "hidden_dim": 8,
            "num_layers": 1,
            "num_slices": 2,
            "dropout": 0.0,
            "feature_reduction": 2,
        },
        "himnet": {
            "hidden_dim": 8,
            "depth": 1,
            "dropout": 0.0,
            "interaction_heads": 2,
            "fusion_heads": 2,
        },
        "himol": {
            "num_layer": 2,
            "emb_dim": 8,
            "JK": "last",
            "drop_ratio": 0.0,
            "pretrained_variant": "none",
        },
        "hmgnn": {
            "hidden_dim": 12,
            "num_interactions": 2,
            "num_residual": 1,
            "num_radial": 8,
            "num_angular": 7,
        },
        "mat": {
            "d_model": 16,
            "num_layers": 1,
            "num_heads": 4,
            "dim_feedforward": 16,
            "dropout": 0.0,
        },
        "mgcn": {
            "hidden_dim": 8,
            "num_layers": 1,
            "num_rbf": 5,
            "readout_hidden_dim": 8,
        },
        "mxmnet": {
            "hidden_dim": 8,
            "num_layers": 1,
            "num_radial": 4,
            "num_spherical": 2,
            "spherical_num_radial": 2,
        },
        "molclr_gcn": {
            "emb_dim": 8,
            "feat_dim": 8,
            "num_layer": 2,
            "drop_ratio": 0.0,
        },
        "molclr_gin": {
            "emb_dim": 8,
            "feat_dim": 8,
            "num_layer": 2,
            "drop_ratio": 0.0,
        },
        "molebert": {
            "hidden_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "pretrain_gnns": {
            "num_layer": 2,
            "emb_dim": 8,
            "JK": "last",
            "drop_ratio": 0.0,
            "graph_pooling": "mean",
            "pretrained_variant": "none",
        },
        "graphmvp": {
            "hidden_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
        },
        "chemrl_gem": {
            "hidden_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
            "head_layers": 2,
            "head_hidden_dim": 8,
            "head_dropout": 0.0,
        },
        "kpgt": {
            "d_g_feats": 16,
            "n_mol_layers": 1,
            "n_heads": 4,
            "d_hpath_ratio": 4,
            "path_length": 5,
            "n_ffn_dense_layers": 2,
            "input_drop": 0.0,
            "attn_drop": 0.0,
            "feat_drop": 0.0,
            "predictor_hidden_dim": 8,
            "predictor_num_layers": 2,
            "predictor_dropout": 0.0,
        },
        "molecular_graph_embedding": {
            "depth": 1,
            "message_dim": 8,
            "fingerprint_dim": 16,
            "predictor_hidden_dim": 8,
            "dropout": 0.0,
        },
        "mpnn": {
            "hidden_dim": 160,
            "num_message_passing_steps": 1,
            "readout_hidden_dim": 8,
            "readout_num_hidden_layers": 1,
        },
        "mpnn_3d_distance_bins": {
            "hidden_dim": 160,
            "num_message_passing_steps": 1,
            "readout_hidden_dim": 8,
            "readout_num_hidden_layers": 1,
        },
        "mvgnn_cross": {
            "hidden_dim": 8,
            "depth": 1,
            "attn_hidden": 8,
            "attn_heads": 1,
        },
        "neural_fingerprint": {
            "depth": 1,
            "hidden_dim": 8,
            "fingerprint_dim": 16,
            "predictor_hidden_dim": 8,
            "normalization": "none",
        },
        "painn": {"hidden_dim": 8, "num_interactions": 2, "num_rbf": 6},
        "pvd_torchmd_et": {
            "hidden_channels": 8,
            "num_layers": 2,
            "num_rbf": 6,
            "num_heads": 2,
            "vector_layer_norm": "whitened",
        },
        "potentialnet": {
            "bond_hidden_dim": 160,
            "spatial_hidden_dim": 160,
            "gather_dim": 160,
            "num_bond_steps": 1,
            "num_spatial_steps": 1,
            "readout_hidden_dims": (8,),
        },
        "resgat": {
            "hidden_dim": 8,
            "num_blocks": (1,),
            "embed_sizes": (8,),
        },
        "schnet": {
            "hidden_dim": 8,
            "num_interactions": 2,
            "num_filters": 7,
        },
        "transformer_m": {
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "ffn_dim": 32,
            "dropout": 0.0,
            "max_spatial_pos": 16,
            "max_path_length": 8,
            "num_gaussians": 8,
        },
        "trimnet_2020": {
            "hidden_dim": 8,
            "depth": 1,
            "heads": 2,
            "num_timesteps": 1,
            "dropout": 0.0,
        },
        "visnet": {
            "hidden_dim": 8,
            "num_layers": 2,
            "num_heads": 2,
            "num_rbf": 6,
            "lmax": 1,
        },
        "weave": {
            "hidden_dim": 8,
            "num_weave_modules": 1,
            "graph_feature_dim": 8,
            "predictor_hidden_dims": (8,),
            "dropout": 0.0,
            "batch_norm": False,
        },
    }
)


def featurize_moleculenet_smoke(
    smiles: str,
    *,
    targets: Sequence[float] | torch.Tensor,
    target_mask: Sequence[bool] | torch.Tensor,
    sample_id: int,
) -> MolecularData:
    """Build canonical features; the runner supplies shared 3-D geometry."""

    return featurize_smiles(
        smiles,
        targets=targets,
        target_mask=target_mask,
        sample_id=sample_id,
    )


def ordered_smoke_models() -> tuple[str, ...]:
    """Return every built-in model in stable benchmark order, enabled or not."""

    register_builtin_models()
    # The registry is extensible and tests or downstream packages may register
    # additional models in the same process. Keep this built-in acceptance gate
    # isolated from those entries.
    names = tuple(
        name
        for name in available_models()
        if get_model_spec(name).factory.__module__.startswith("molgnn.models.")
    )
    missing_profiles = sorted(set(names) - set(SMOKE_MODEL_PARAMETERS))
    stale_profiles = sorted(set(SMOKE_MODEL_PARAMETERS) - set(names))
    if missing_profiles or stale_profiles:
        details = []
        if missing_profiles:
            details.append(f"missing profiles: {', '.join(missing_profiles)}")
        if stale_profiles:
            details.append(f"unknown profiles: {', '.join(stale_profiles)}")
        raise MoleculeNetSmokeError(
            "invalid smoke model profiles; " + "; ".join(details)
        )
    return tuple(
        sorted(
            names,
            key=lambda name: (get_model_spec(name).benchmark_order, name),
        )
    )


def write_moleculenet_fixture(spec: MoleculeNetDatasetSpec, path: Path) -> Path:
    """Write one nine-row CSV with the dataset's real target width."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("smiles", *spec.target_columns, "split")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for sample_index, (smiles, split) in enumerate(
            zip(_SMILES, _SPLITS, strict=True)
        ):
            row: dict[str, object] = {"smiles": smiles, "split": split}
            for target_index, target_name in enumerate(spec.target_columns):
                if spec.task_type == "regression":
                    value: object = round((sample_index + 1) * 0.25, 4)
                else:
                    value = (sample_index + target_index) % 2
                    if (
                        spec.num_targets > 1
                        and sample_index == 1
                        and target_index % 10 == 0
                    ):
                        value = ""
                row[target_name] = value
            writer.writerow(row)
    return path


def build_smoke_config(
    spec: MoleculeNetDatasetSpec,
    *,
    fixture_path: Path,
    output_dir: Path,
    model_names: Sequence[str],
    epochs: int,
    device: Literal["cpu", "cuda", "auto"],
    seed: int,
) -> ResolvedConfig:
    """Build one dataset-outer, model-inner benchmark configuration."""

    if epochs not in {1, 2}:
        raise MoleculeNetSmokeError("smoke epochs must be 1 or 2")
    if not model_names:
        raise MoleculeNetSmokeError("smoke model selection must not be empty")
    task = TaskConfig(
        type=spec.task_type,
        loss="mse" if spec.task_type == "regression" else "bce_with_logits",
        metrics=("rmse",) if spec.task_type == "regression" else ("accuracy",),
        target_scaling=spec.task_type == "regression",
    )
    training = TrainingConfig(
        epochs=epochs,
        batch_size=5,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        patience=epochs,
        monitor="val_loss",
        monitor_mode="min",
        device=device,
        num_workers=0,
    )
    overrides = MappingProxyType(
        {
            name: ModelOverrideConfig(
                parameters=MappingProxyType(dict(SMOKE_MODEL_PARAMETERS[name])),
                training=MappingProxyType({}),
            )
            for name in model_names
        }
    )
    first_model = model_names[0]
    return ResolvedConfig(
        experiment=ExperimentConfig(
            name=spec.name,
            seed=seed,
            seeds=(seed,),
            output_dir=output_dir,
        ),
        data=DataConfig(
            path=fixture_path,
            source="csv_smiles",
            smiles_column="smiles",
            target_columns=spec.target_columns,
            id_column=None,
            split="predefined",
            split_seed_mode="first_experiment_seed",
            split_ratios=(0.8, 0.1, 0.1),
            split_column="split",
            invalid_smiles="error",
        ),
        model=ModelConfig(
            name=first_model,
            parameters=overrides[first_model].parameters,
        ),
        training=training,
        task=task,
        models=tuple(model_names),
        model_overrides=overrides,
    )


def run_moleculenet_smoke(
    output_dir: str | Path,
    *,
    epochs: int = 1,
    device: str = "cpu",
    seed: int = 17,
    dataset_names: Sequence[str] | None = None,
    model_names: Sequence[str] | None = None,
) -> MoleculeNetSmokeResult:
    """Run datasets sequentially and models sequentially inside each dataset."""

    if device not in {"cpu", "cuda", "auto"}:
        raise MoleculeNetSmokeError("smoke device must be cpu, cuda, or auto")
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    datasets = _resolve_datasets(dataset_names)
    all_models = ordered_smoke_models()
    models = _resolve_models(model_names, all_models)
    entries: list[MoleculeNetSmokeEntry] = []
    report_path = root / "moleculenet_smoke_matrix.csv"
    summary_path = root / "moleculenet_smoke_summary.json"

    for spec in datasets:
        fixture_path = write_moleculenet_fixture(
            spec, root / "fixtures" / f"{spec.name}_smoke.csv"
        )
        config = build_smoke_config(
            spec,
            fixture_path=fixture_path,
            output_dir=root,
            model_names=models,
            epochs=epochs,
            device=cast(Literal["cpu", "cuda", "auto"], device),
            seed=seed,
        )
        try:
            benchmark = run_benchmark(config)
        except Exception as exc:  # noqa: BLE001 - isolate one dataset and continue
            entries.extend(
                MoleculeNetSmokeEntry(
                    dataset_name=spec.name,
                    model_name=model_name,
                    status="failed",
                    stage="dataset",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    run_dir="",
                )
                for model_name in models
            )
        else:
            completed = {path.parent.name: str(path) for path in benchmark.completed}
            failures = {failure.model_name: failure for failure in benchmark.failed}
            for model_name in models:
                failure = failures.get(model_name)
                if failure is None and model_name in completed:
                    entries.append(
                        MoleculeNetSmokeEntry(
                            dataset_name=spec.name,
                            model_name=model_name,
                            status="passed",
                            stage="completed",
                            error_type="",
                            error_message="",
                            run_dir=completed[model_name],
                        )
                    )
                else:
                    entries.append(
                        MoleculeNetSmokeEntry(
                            dataset_name=spec.name,
                            model_name=model_name,
                            status="failed",
                            stage="unknown" if failure is None else failure.stage,
                            error_type=(
                                "MissingResult"
                                if failure is None
                                else failure.error_type
                            ),
                            error_message=(
                                "benchmark returned neither completion nor failure"
                                if failure is None
                                else failure.error_message
                            ),
                            run_dir="",
                        )
                    )
        _write_reports(
            entries,
            report_path=report_path,
            summary_path=summary_path,
            epochs=epochs,
            seed=seed,
        )

    return MoleculeNetSmokeResult(tuple(entries), report_path, summary_path)


def _resolve_datasets(
    names: Sequence[str] | None,
) -> tuple[MoleculeNetDatasetSpec, ...]:
    by_name = {spec.name: spec for spec in MOLECULENET_DATASETS}
    by_name["lipophilicity"] = by_name["lipo"]
    if names is None:
        return MOLECULENET_DATASETS
    resolved = []
    seen: set[str] = set()
    for raw_name in names:
        name = raw_name.strip().lower()
        try:
            spec = by_name[name]
        except KeyError as exc:
            available = ", ".join(item.name for item in MOLECULENET_DATASETS)
            raise MoleculeNetSmokeError(
                f"unknown MoleculeNet dataset {raw_name!r}; choose from: {available}"
            ) from exc
        if spec.name in seen:
            raise MoleculeNetSmokeError(f"duplicate MoleculeNet dataset {raw_name!r}")
        seen.add(spec.name)
        resolved.append(spec)
    if not resolved:
        raise MoleculeNetSmokeError("smoke dataset selection must not be empty")
    return tuple(resolved)


def _resolve_models(
    names: Sequence[str] | None, all_models: tuple[str, ...]
) -> tuple[str, ...]:
    if names is None:
        return all_models
    selected = tuple(name.strip() for name in names)
    if not selected or any(not name for name in selected):
        raise MoleculeNetSmokeError("smoke model selection must not be empty")
    if len(set(selected)) != len(selected):
        raise MoleculeNetSmokeError("smoke model selection contains duplicates")
    unknown = sorted(set(selected) - set(all_models))
    if unknown:
        raise MoleculeNetSmokeError(f"unknown smoke model(s): {', '.join(unknown)}")
    return selected


def _write_reports(
    entries: Sequence[MoleculeNetSmokeEntry],
    *,
    report_path: Path,
    summary_path: Path,
    epochs: int,
    seed: int,
) -> None:
    fieldnames = tuple(MoleculeNetSmokeEntry.__dataclass_fields__)
    with report_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(entry) for entry in entries)
    payload = {
        "format_version": 1,
        "epochs": epochs,
        "seed": seed,
        "passed": sum(entry.status == "passed" for entry in entries),
        "failed": sum(entry.status == "failed" for entry in entries),
        "entries": [asdict(entry) for entry in entries],
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


__all__ = [
    "MOLECULENET_DATASETS",
    "SMOKE_MODEL_PARAMETERS",
    "MoleculeNetDatasetSpec",
    "MoleculeNetSmokeEntry",
    "MoleculeNetSmokeError",
    "MoleculeNetSmokeResult",
    "build_smoke_config",
    "featurize_moleculenet_smoke",
    "ordered_smoke_models",
    "run_moleculenet_smoke",
    "write_moleculenet_fixture",
]
