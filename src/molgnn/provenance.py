"""Content identities used by run manifests and selection locks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


class ProvenanceError(ValueError):
    """A persisted experiment no longer matches its recorded inputs."""


def content_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hardware_identity(device: str) -> dict[str, object]:
    import torch

    use_cuda = device != "cpu" and torch.cuda.is_available()
    return {
        "device": "cuda" if use_cuda else "cpu",
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name() if use_cuda else None,
        "cuda": torch.version.cuda if use_cuda else None,
    }


def runtime_identity() -> dict[str, object]:
    root = Path(__file__).parent
    sources = {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(root.rglob("*.py"))
    }
    packages = {}
    for name in (
        "torch",
        "torch-geometric",
        "filelock",
        "numpy",
        "rdkit",
        "scikit-learn",
        "pyyaml",
        "astartes",
        "scipy",
        "e3nn",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    return {
        "source_sha256": content_hash(sources),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def read_json_object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProvenanceError(f"Expected a JSON object: {path}")
    return value


def write_json_once(path: Path, value: Mapping[str, object]) -> Path:
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except FileExistsError as exc:
        raise ProvenanceError(
            f"Artifact already exists; refusing to overwrite: {path}"
        ) from exc
    return path
