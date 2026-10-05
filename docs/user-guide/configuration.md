# Config files

[Docs index](../README.md) · [Previous: Data](data.md) · [Next: Models](models.md)

A YAML config tells the project what data to load, which model to use, and
how to train it. Start with the complete example in the
[project README](../../README.md).

## Main settings

| Setting | What it does |
| --- | --- |
| `experiment.name` | Names the result folder; use a new name to keep old results |
| `experiment.seeds` | Runs each seed in the list; this takes priority over `seed` |
| `experiment.output_dir` | Sets the root folder for results |
| `data.path` | Points to a CSV, a structure manifest, or a QM9 root folder |
| `data.target_columns` | Lists the values to predict, in output order |
| `data.id_column` | Optional sample ID column for tracking rows |
| `data.split` | Chooses `random`, `scaffold`, or `predefined` |
| `data.invalid_smiles` | Stops on bad rows with `error`, or removes them with `skip` |
| `model.name` | Selects one model for `train` |
| `model.parameters` | Sets that model's layer sizes and other model options |
| `models` | Lists models for `benchmark` |
| `model_families` | Chooses model groups for `benchmark` |
| `model_overrides` | Changes settings for individual benchmark models |
| `training.epochs` | Maximum number of training passes through the data |
| `training.batch_size` | Number of samples in each batch |
| `training.learning_rate` | Step size used to update model weights |
| `training.weight_decay` | Weight penalty used by the default optimizer |
| `training.patience` | How long to wait without improvement before stopping |
| `training.monitor` | Value used to choose the best checkpoint |
| `training.monitor_mode` | `min` for smaller-is-better, `max` for larger-is-better |
| `training.device` | `cpu`, `cuda`, or `auto` |
| `training.num_workers` | DataLoader workers; start with `0` on Windows |
| `task.target_scaling` | Scales regression labels using only training labels |

The project gets input sizes and output target count from the data. Do not
override `atom_dim`, `bond_dim`, `num_targets`, or `feature_schema_version`
in model parameters.

Parameter names differ between models. Read the model constructor and
`src/molgnn/models/registration.py` if you need the full parameter list.
`describe-model` shows input rules and labels, not every constructor option.

## Paths

File paths in YAML are relative to the config's folder, not the terminal's
current folder. A config at `configs/demo.yaml` can use:

```yaml
data:
  path: ../data/demo.csv
experiment:
  output_dir: ../runs
```

Absolute paths also work. On Windows, forward slashes in YAML paths can avoid
backslash escaping problems.

## Split choices

- `random`: creates a random split using `split_ratios` and a split seed.
- `scaffold`: tries to keep molecules with the same scaffold in the same group.
  A scaffold is the main ring/linker structure. Exact split sizes can differ
  from the requested ratios because groups must stay together.
- `predefined`: uses labels in the column named by `split_column`.

For predefined splits, use `train`, `validation`, and `test` labels. `val` and
`valid` are also accepted for validation. All three groups must have samples.

## Seeds

```yaml
experiment:
  seeds: [17, 42, 123]
data:
  split_seed_mode: first_experiment_seed
```

With `first_experiment_seed`, every training seed uses the split made from the
first seed in the list. Training randomness changes, but the split stays fixed.
Changing the first seed can change the split.

With `per_experiment_seed`, each run seed gets a different random/scaffold
split. Result differences can then come from both training and split changes.
Predefined membership comes from the file rather than a random seed.

For a fair comparison, keep the split, target columns, features, and coordinate
source the same across models. Do not choose settings based on test scores.

## Choose the best checkpoint

For loss, RMSE, or MAE, use `min`. For ROC-AUC, PRC-AUC, accuracy, or R2,
use `max`. If the monitor is a metric, include it in `task.metrics`.

```yaml
training:
  monitor: val_rmse
  monitor_mode: min
task:
  type: regression
  loss: mse
  metrics: [rmse, mae]
  target_scaling: true
```

Validation chooses the checkpoint; test results are reported after that choice.
Scaling is fitted on observed training labels only. Final regression predictions
and metrics are converted back to the original target scale.

## Reuse a config with extends

Save this as `configs/demo_longer.yaml`, next to `demo.yaml`:

```yaml
extends: demo.yaml
experiment:
  name: demo_dmpnn_v2
  seeds: [17, 42, 123]
training:
  epochs: 20
```

Only one level of `extends` is supported. The base file cannot extend another
file. Paths are resolved from the final config folder, so check inherited
relative paths if the base and child files are in different folders.

Sections are merged; new model selections replace inherited selections.
To combine a named list and a family filter, include both in the child config.
Do not combine the single-model `model` section with `models` or
`model_families` in the same config.

## What validation does not check

`validate-config` checks config structure and values. It does not prove that
data files exist, checkpoints are compatible, all model parameters are valid,
or the GPU has enough memory. Check the selected models with `--dry-run`, then
run a smoke test and a short experiment.
