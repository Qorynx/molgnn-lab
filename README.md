# molgnn-lab

Train and compare graph models for molecular data.

You provide a dataset and a YAML config file. The project prepares the data,
trains the selected models, saves checkpoints, and reports test results.
There are 49 built-in models. You can choose a model by name or choose a group,
such as `transformer`, `mpnn`, or `hierarchical`.

All 48 default benchmark models expose named [method profiles](docs/user-guide/configuration.md#source-presets).
Choose a profile to use its input representation, network and training recipe.
Omitting the profile selects the compatibility implementation `legacy_canonical_v1`.
The lab's GCN baseline has only this compatibility profile.

For a comparison with validation-only model selection, start with the
[ESOL example](configs/esol_source_profiles.yaml). Set the path to a CSV with
`smiles` and `measured` columns. Inspect each effective recipe before training.

```bash
molgnn tune --config configs/esol_source_profiles.yaml --dry-run
molgnn tune --config configs/esol_source_profiles.yaml
molgnn lock-selection --run-root runs/esol_source_profiles
molgnn evaluate-locked --selection runs/esol_source_profiles/selection.lock.json
```

The [results guide](docs/user-guide/results.md#development-and-locked-evaluation)
explains how to resume an interrupted campaign and interpret paired comparisons.

## Contents

- [Install the project](#1-install-the-project)
- [Prepare your data](#2-prepare-your-data)
- [Train your first model](#3-train-your-first-model)
- [Run several models](#4-run-several-models)
- [Choose a model family](#5-choose-a-model-family)
- [Check before a long run](#6-check-before-a-long-run)
- [Read the results](#7-read-the-results)
- [Important limits](#8-important-limits)
- [More help](#9-more-help)

## 1. Install the project

Use **Python 3.11** on Windows or Linux. A GPU is optional.
Open a terminal in the project folder.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

If the project already has a working `.venv`, use it instead of creating another one.

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The `-e` option makes the installed package use your source folder.
This is useful when the source code changes. You can also use
`python -m pip install -r requirements.txt`, but that installs a normal copy.
You may need to install it again after changing the source.

### Check the installation

```bash
python --version
molgnn --version
molgnn --help
python -c "import molgnn; print(molgnn.__file__)"
```

The last command shows which copy of the project Python is using.

Some models need extra packages. If you plan to use the full model collection:

```bash
python -m pip install -e ".[dimenet,gemnet,spherenet,mxmnet,equiformer]"
```

These extras provide SciPy and e3nn for the models that need them.
You can list models without these extras, but running a model that needs them
will require the extra package. For setup problems, see
[troubleshooting](docs/user-guide/troubleshooting.md).

## 2. Prepare your data

Create a `data/` folder. Save the following example as `data/demo.csv`:

```csv
smiles,target,split
CC,0.25,train
CCC,0.40,train
CCO,0.65,train
CCN,0.72,train
CC(=O)O,0.90,train
c1ccccc1,1.20,validation
CCCO,0.82,validation
CCCN,0.86,test
c1ccncc1,1.30,test
```

These are made-up values for learning how to run the project.
They are not a real benchmark dataset.

Each row has a molecule written as SMILES, a value to predict, and a split label.
The splits are:

- `train`: used to learn model weights.
- `validation`: used to choose the best training checkpoint.
- `test`: used to measure the final result.

For real data, use enough samples in all three splits.
The project does not download a real MoleculeNet dataset for this CSV workflow.

For missing labels, leave the cell empty. Do not replace a missing label with
`0`, because the project treats `0` as a real label.
For classification, observed labels must be `0` or `1`.

See [data preparation](docs/user-guide/data.md) for multiple targets,
classification, QM9, and protein-ligand data.

## 3. Train your first model

Save this complete config as `configs/demo.yaml`:

```yaml
experiment:
  name: demo_dmpnn_v1
  seeds: [17]
  output_dir: ../runs

data:
  source: csv_smiles
  path: ../data/demo.csv
  smiles_column: smiles
  target_columns: [target]
  split: predefined
  split_column: split
  invalid_smiles: error

model:
  name: dmpnn
  parameters:
    hidden_dim: 32
    depth: 3
    dropout: 0.0

training:
  epochs: 2
  batch_size: 5
  learning_rate: 0.001
  patience: 2
  monitor: val_loss
  monitor_mode: min
  device: cpu
  num_workers: 0

task:
  type: regression
  loss: mse
  metrics: [rmse, mae]
  target_scaling: true
```

Run these commands from the project folder:

```bash
molgnn validate-config --config configs/demo.yaml
molgnn train --config configs/demo.yaml
```

The config runs a small D-MPNN for two epochs on CPU.
Results go to `runs/demo_dmpnn_v1/seed_017/`.
This is a quick example, not the settings used in the original paper.

Paths such as `../data/demo.csv` are relative to the **config folder**.
In this example, the YAML is in `configs/`, so `../data/` points to
the project's `data/` folder.

To use several seeds, change `seeds: [17]` to `seeds: [17, 42, 123]`.
Use a new `experiment.name` when you want to keep results from an earlier run.

**Warning:** running the same experiment and seed again can replace its saved
files. It does not automatically continue from the old checkpoint.

See [config files](docs/user-guide/configuration.md) for all main settings.

## 4. Run several models

Use `benchmark`, not `train`, when you want to run more than one model.

Copy `configs/demo.yaml` to `configs/compare.yaml`. Give it a new experiment
name, such as `demo_compare_v1`. Remove the whole `model:` section and add:

```yaml
models: [dmpnn, attentivefp]

model_overrides:
  dmpnn:
    parameters:
      hidden_dim: 32
      depth: 3
      dropout: 0.0
  attentivefp:
    parameters:
      hidden_dim: 32
      num_atom_layers: 2
      num_molecule_layers: 2
    training:
      learning_rate: 0.0005
```

Keep the data, training, and task sections from the first config.
This block alone is not a complete config.

First check the selected models, then run them:

```bash
molgnn benchmark --config configs/compare.yaml --dry-run
molgnn benchmark --config configs/compare.yaml
```

Models run one at a time. Each model runs once per seed.
Two models with three seeds produce six runs.

You can set model-specific sizes and training settings under
`model_overrides`. Parameter names differ between models.
Do not copy every model's parameters from D-MPNN.

If a benchmark config has no `model`, `models`, or `model_families` selection,
it runs all 48 benchmark-enabled models. This can take a long time.
The reference `gcn_baseline` is left out of that default list, but you can
include it by naming it in `models`.

## 5. Choose a model family

A family is a group of models that share a method.
A model can belong to more than one group.

```bash
molgnn list-families
molgnn list-models --families transformer
molgnn describe-model --model graphormer --format json
```

| Family | Simple meaning |
| --- | --- |
| `mpnn` | Models that pass information between graph parts |
| `transformer` | Models that use Transformer layers |
| `attention` | Models that use attention, including some non-Transformers |
| `pretrained` | Models from methods that use pretraining |
| `geometric` | Models with distance or shape information, sometimes only during pretraining |
| `equivariant` | Models designed to keep vector changes consistent with rotations |
| `hierarchical` | Models that use several levels, such as atoms and fragments |
| `multiview` | Models that combine more than one view of a molecule |
| `convolution` | Models that use graph convolution |

### Choose a family in YAML

For a small Transformer comparison, copy the first config to
`configs/transformers.yaml`, change the experiment name, remove `model:`,
and add:

```yaml
model_families: [transformer]
models: [graphormer, gpspp]

model_overrides:
  graphormer:
    parameters:
      hidden_dim: 32
      num_heads: 4
      num_layers: 1
      ffn_dim: 64
  gpspp:
    parameters:
      node_dim: 32
      edge_dim: 16
      global_dim: 16
      depth: 1
      num_heads: 4
```

This runs only the named models that also match the selected family.

```bash
molgnn benchmark --config configs/transformers.yaml --dry-run
molgnn benchmark --config configs/transformers.yaml
```

### Choose a family on the command line

```bash
molgnn benchmark --config configs/compare.yaml --families transformer --dry-run
```

**Important:** `--families` replaces the model selection in the YAML.
The command above selects the whole Transformer family, not just the two models
in `compare.yaml`. Only matching model overrides are kept. Other selected models
use their defaults, which may be large.

Keep `--dry-run` until you have checked the list and model sizes.
To limit the list, use `models` and `model_families` together in YAML.

Choosing several families includes models from **either** group, without running
the same model twice. A wrong family name or an empty match is an error.

The `pretrained` label **does not load pretrained weights**.
The `geometric` label **does not mean every selected model uses 3D coordinates
during prediction**. Read the [model guide](docs/user-guide/models.md) before
using these groups.

## 6. Check before a long run

These checks do different jobs:

| Check | What it checks |
| --- | --- |
| `validate-config` | YAML structure and allowed config values |
| `benchmark --dry-run` | Selected methods, effective recipes and source deviations |
| `tune --dry-run` | The same preview plus checks on split, monitor and runtime policy |
| `moleculenet-smoke` | Small training/evaluation runs on 12 task layouts |
| Short run on your data | Whether your real data and settings work |

```bash
molgnn moleculenet-smoke --models dmpnn --epochs 1 --device cpu
molgnn moleculenet-smoke --families hierarchical --epochs 1 --device cpu
```

Smoke tests use tiny generated datasets and smaller models.
They test regression, classification, missing labels, and many output targets.
They do not train on the full real MoleculeNet datasets and do not reproduce
paper scores. Choose either `--models` or `--families`, not both.

For source-code tests:

```bash
python -m pip install pytest
python -m pytest tests/test_registry.py tests/test_describe_model_cli.py -q
python -m pytest -q
```

Some full tests also need the optional model packages.
Start with a smoke test and a short run before a large benchmark.

## 7. Read the results

A single-model run uses:

```text
runs/demo_dmpnn_v1/
  experiment_config.yaml
  summary.csv
  aggregate_metrics.json
  seed_017/
    config.yaml
    status.json
    run_results.json
    best.ckpt
    last.ckpt
    test_history.csv
    test_predictions.csv
```

A benchmark adds a model folder before the seed folder, for example
`runs/demo_compare_v1/dmpnn/seed_017/`. It also writes one
`aggregate_metrics.json` at the benchmark root.

Start with these files:

- `status.json`: whether the run completed or failed.
- `run_results.json`: dataset split and results for each epoch.
- `best.ckpt`: the checkpoint chosen using validation results.
- `test_predictions.csv`: predictions for the test samples.
- `aggregate_metrics.json`: test results across seeds and any failed runs.

The average uses final test results from the best checkpoint of each seed,
not results from every epoch. With one seed, `std` is `null` because there
are not enough runs to calculate it.

A `partial` benchmark result means some requested runs did not finish.
Do not treat it as a complete comparison.
See [results and checkpoints](docs/user-guide/results.md) for more detail.

## 8. Important limits

- `train` is for one model. Use `benchmark` for several models or families.
- `tune --resume` and `evaluate-locked --resume` continue interrupted campaigns at model/seed boundaries.
- A valid config or a successful dry-run does not prove the dataset can be loaded.
- A family selector does not make large default models smaller.
- Generated 3D coordinates are not always the same coordinates used in a paper.
- Only load checkpoints and Python hooks from sources you trust.
- Keep data, checkpoints, and run outputs outside the source folder.
- Back up results or change the experiment name before rerunning an experiment.

## 9. More help

Use the [documentation index](docs/README.md) to find a specific task:

| Guide | What you will learn |
| --- | --- |
| [Data](docs/user-guide/data.md) | CSV columns, missing labels, task types, and other data sources |
| [Configuration](docs/user-guide/configuration.md) | Settings, splits, seeds, and config inheritance |
| [Models](docs/user-guide/models.md) | Family selection, required inputs, and 2D/3D behavior |
| [Results](docs/user-guide/results.md) | Output files, checkpoints, and safe reruns |
| [Troubleshooting](docs/user-guide/troubleshooting.md) | Common errors and what to check first |
| [Advanced use](docs/user-guide/advanced.md) | Python API, custom hooks, and adding a model |

Public user guides are under `docs/user-guide/`.
Local development notes under `docs/development/` are kept separate and are
not part of the published user documentation.
