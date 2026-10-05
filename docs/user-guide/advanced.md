# Advanced use

[Docs index](../README.md) · [Previous: Troubleshooting](troubleshooting.md)

This page is optional. Use the CLI examples in the main README first.

## Run from Python

The Python API uses the same config loader and runner as the CLI:

```python
from pathlib import Path

from molgnn.config import load_config
from molgnn.runner import run_experiments, run_benchmark

# One model. This writes run files, just like the train command.
config = load_config(Path("configs/demo.yaml"))
completed = run_experiments(config)

# Several models. This writes benchmark results.
comparison = load_config(Path("configs/compare.yaml"))
result = run_benchmark(comparison)
print(result.completed)
print(result.failed)
```

The files must exist and the dataset paths must be valid. These calls train
models; they are not read-only checks.

To inspect a model without training:

```python
from molgnn.models.registration import register_builtin_models
from molgnn.registry import get_model_spec, resolve_benchmark_models

register_builtin_models()
spec = get_model_spec("dmpnn")
print(spec.required_batch_fields)
print(spec.taxonomy.as_dict())
selected = resolve_benchmark_models(None, families=("hierarchical",))
print([item.name for item in selected])
```

`build_model` and `BuildContext` can build a model directly. They do not load
data, create missing fields, or prepare coordinates. You must do those steps
before calling the model yourself.

## Custom hooks

The `train` command accepts two optional hooks:

```bash
molgnn train --config configs/demo.yaml --featurizer my_hooks.py:make_sample
molgnn train --config configs/demo.yaml --training-strategy my_hooks.py:fit_model
```

These commands only work after you create the hook file. The name after `:`
must refer to a callable at the top level of the file or module.

The featurizer must return data that meets the project's sample rules, including
targets, label masks, features, and sample information. The training hook must
accept the runner's arguments and return a `StrategyResult`; returning a loss
number alone is not enough.

Check the exact signatures in `dataset.py`, `trainer.py`, and `runner.py`
before writing a hook. QM9 and protein-ligand data reject the SMILES-only
featurizer hook. The benchmark CLI currently does not expose these hook flags;
the Python benchmark API accepts a featurizer argument.

Importing a Python hook runs code. Use only trusted files and modules.

## Add a model

Keep model-specific work out of the shared trainer and data loader:

1. Read the paper and official code. Check inputs, graph setup, layers, and
   how graph features are combined before the prediction head.
2. Add model code under `src/molgnn/models/`.
3. Add its data preparation helper/transform and list any extra required fields.
4. Register it in `src/molgnn/models/registration.py`.
5. Add its family and four-axis labels in `src/molgnn/models/taxonomy.py`.
6. Test edge direction, batch index offsets, output shape, loss, backward, and
   one optimizer step. Include single-atom and disconnected examples when useful.
7. Add small settings to `SMOKE_MODEL_PARAMETERS` in `moleculenet_smoke.py`.
8. Run `molgnn moleculenet-smoke --models <name> --epochs 1 --device cpu`.
   All 12 task layouts must pass before accepting the model.

Smoke tests do not replace checks that the model follows the paper. Record
unknown points rather than guessing missing model parts. Local audit notes
belong under `docs/development/architecture-audit/`, separate from user guides.

## Folder roles

| Folder/file | What belongs there |
| --- | --- |
| `src/molgnn/models/` | Model code |
| `src/molgnn/transforms/` | Model-specific graph preparation |
| `src/molgnn/runner.py` | Shared run steps |
| `configs/` | Experiment YAML files |
| `docs/user-guide/` | Public English usage guides |
| `docs/development/` | Local design and audit notes |
| `data/`, `datasets/` | Local data |
| `runs/` | Run outputs and checkpoints |

The repository ignores local data, runs, and development material. Only the
named public guides are allowed under the docs rules in `.gitignore`.
Do not force-add private notes or datasets to publish a documentation change.
