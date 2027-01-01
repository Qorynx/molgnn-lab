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
| `model.profile` | Selects an explicit source preset or `legacy_canonical_v1` |
| `models` | Lists models for `benchmark` |
| `model_families` | Chooses model groups for `benchmark` |
| `model_overrides` | Changes settings for individual benchmark models |
| `training.epochs` | Maximum number of training passes through the data |
| `training.batch_size` | Number of samples in each batch |
| `training.learning_rate` | Step size used to update model weights |
| `training.learning_rate_overrides` | Optional map of parameter-name prefixes to absolute learning rates, e.g. `pred_head.: 0.0005`; unmatched or overlapping prefixes fail |
| `training.weight_decay` | Weight penalty used by the default optimizer |
| `training.patience` | How long to wait without improvement before stopping |
| `training.monitor` | Value used to choose the best checkpoint |
| `training.monitor_mode` | `min` for smaller-is-better, `max` for larger-is-better |
| `training.device` | `cpu`, `cuda`, or `auto` |
| `training.num_workers` | DataLoader workers; start with `0` on Windows |
| `training.optimizer` | Profile choice of `adam`, `adamw`, `adamw_raw_eps` or `adadelta` |
| `training.scheduler` | Profile schedule with parameters in `training.scheduler_parameters` |
| `training.max_steps` | Limit on optimizer updates, in addition to the epoch limit |
| `training.ema_decay` | Optional exponential moving average for evaluation |
| `training.max_grad_norm` | Gradient clipping limit with `grad_norm_scope` set to `global` or `parameter` |
| `task.target_scaling` | Evaluation scale policy and, if explicit, an override of the profile's training scale |

The project gets input sizes and output target count from the data. Do not
override `atom_dim`, `bond_dim`, `num_targets`, or `feature_schema_version`
in model parameters.

Parameter names differ between models. Read the model constructor and
`src/molgnn/models/registration.py` if you need the full parameter list.
`describe-model` shows input rules and labels, not every constructor option.

## Source presets

The registry offers 158 named presets across 48 benchmark models. Use the
`method.available_profiles` list to choose a source entrypoint or a documented
adaptation. Omitting `profile` selects `legacy_canonical_v1`. Run these commands
to inspect the supported tasks, geometry, target width, fixed parameters and
checkpoint requirements.

```bash
molgnn describe-model --model attentivefp --format json
molgnn describe-model --model dimenet_pp --profile dimenet_pp_tf2_qm9_v1 --format json
molgnn tune --config configs/esol_source_profiles.yaml --dry-run
```

For `train`, set `model.profile`. For `benchmark` or `tune`, use one profile
per model under `model_overrides`. The [complete ESOL config](../../configs/esol_source_profiles.yaml)
sets the dataset, seeds, split, evaluation task and monitor in one place.

```yaml
models: [dmpnn, attentivefp]
model_overrides:
  dmpnn:
    profile: chemprop_2_2_3_v2
  attentivefp:
    profile: attentivefp_legacy_esol
training:
  device: cpu
```

| Model | Preset | Native input and recipe |
| --- | --- | --- |
| D-MPNN | `chemprop_2_2_3_v2` | Chemprop 2.2.3 CLI, 72/14 features, norm/100, Adam, Noam schedule |
| D-MPNN | `chemprop_2_2_3_v1` | The same CLI with its V1 feature option, 133/14; not a claim to reproduce Chemprop 1 |
| AttentiveFP | `attentivefp_legacy_esol`, `attentivefp_legacy_freesolv` | Matching regression notebook, 39/10 features, 2 readout steps, Adam |
| AttentiveFP | `attentivefp_legacy_lipo` | Lipophilicity regression notebook, 39/10 features, 4 readout steps, Adam |
| MV-GNNcross | `cd_mvgnn_b48f4cd_<dataset>` | CD-MVGNN scripts for `bace`, `bbbp`, `clintox`, `esol`, `freesolv`, `lipo`, `qm7`, `qm8`, `sider`, `tox21`, `toxcast`; native 151/165 graph inputs, 200 normalized descriptors, source task-specific widths/readout/dropout and Adam/Noam recipe |
| MV-GNNcross | `cd_mvgnn_b48f4cd_cli_regression`, `cd_mvgnn_b48f4cd_cli_binary_classification` | Explicit CLI defaults without extra descriptors; no dataset-specific recipe claim |
| MolCLR GIN/GCN | `molclr_3d3bc19_gin_ce`, `_gin_mse`, `_gin_mae`; corresponding `_gcn_` names | Single target per model; categorical graph with explicit H; official 5-layer, 300/512, dropout 0.3 preset; source Softplus head and separate encoder/head Adam rates |
| AttentiveFP | `attentivefp_legacy_bace`, `_bbbp`, `_hiv`, `_muv`, `_clintox`, `_sider`, `_tox21`, `_toxcast` | Use the full `attentivefp_legacy_` prefix; matching classification notebook, native 39/10 inputs, two logits per target, dataset-specific dimensions/dropout/Adam recipe |

### Which settings win

Settings apply in this order, from lowest to highest priority.

1. Framework defaults.
2. Selected method's architecture, input, objective and training preset.
3. Explicit shared `training` values, including those inherited via `extends`.
4. The selected model's `parameters` and `training` overrides.

Use a short shared section for a native comparison. A base YAML containing a
learning rate, batch size or epoch count overrides those values in every preset.
Changing the scheduler discards the previous scheduler's arguments. Partial
arguments for the same scheduler merge with its preset. An explicit
`learning_rate_overrides` mapping replaces the entire parameter-group mapping.

`tune` requires a common validation monitor and direction, device and worker
count. The task, label units, split membership, training seeds and metric
definitions are shared. An explicit `task.target_scaling` also applies to
optimization. Omit it to use each preset's training scale. The training loss
comes from the profile and `task.loss` controls the shared evaluation loss.
Check `optimization_task`, `evaluation_task` and `source_deviations` in the
dry run before starting. Fixed profile parameters reject incompatible overrides.

Locked tuning checks the selection rule before reading the data. Use `min`
for `val_loss`, MAE and RMSE, and `max` for R² and classification metrics.
Bare metric names such as `rmse` resolve to validation metrics. The bare
`loss` key records training optimization loss. Use `val_loss` to select on
the shared evaluation loss.

The first limit reached ends fitting. A step-based preset can have a large
epoch ceiling. For example, DimeNet, DimeNet++ and HMGNN use 3,000,000 updates.
The ESOL AttentiveFP profile preserves the notebook's 800-epoch cap and uses
the shared validation monitor and patience in place of its dual stop rule.
A small `max_steps` is convenient for an engineering check. Record the override
when interpreting the run.

### Objective and checkpoint details

MolCLR source presets require `model.parameters.pretrained_checkpoint` pointing
to the pinned official variant checkpoint. The loader verifies its SHA256,
encoder keys and tensor shapes. Explicit `initialization: scratch` without a
checkpoint is supported and recorded as a deviation. Multitarget configs are
executed as one independent model, optimizer and selected checkpoint per target,
as in the author code. Every target uses the shared partition and training seed.
Only observed training rows enter that target's optimizer/BatchNorm; their indices
are recorded without changing dataset membership or validation/test rows.
The `mae` preset uses the source QM8 loss; it does not claim the broken QM7/QM9
normalization branch or QM9 unit conversion. Shared dataset units are retained.
Set `learning_rate_overrides: {}` to apply the base learning rate to every group.

Dataset membership, partitions, seeds, metrics and validation checkpoint
selection remain benchmark policies. Source notebooks' test access or
dataset filtering are not imported. AttentiveFP's source regression loss uses
unscaled targets; a shared `task.target_scaling: true` is recorded as a change.
Classification presets optimize the source sum of per-task weighted
cross-entropies. Each task's denominator is the sum of observed class weights.
Class weights are fitted only on train; the notebooks use the full filtered
dataset before splitting. This adaptation and the fitted counts/weights are
recorded in `method.objective` and the checkpoint's `training_objective`.
The shared evaluator receives the difference between the two class logits;
its sigmoid equals the source positive-class softmax probability. Evaluation
and checkpoint selection still use the shared metrics and masked BCE declared
by `task`, independently of the training objective. Epoch `objective_terms`
record each numerator, denominator and coefficient in `run_results.json`.

Regression presets reject classification and classification presets reject
regression. No PCBA source preset is declared: testing the Tox21 preset on
the PCBA target width is a compatibility transfer, not a PCBA source recipe.
External training-strategy hooks currently cannot replace a method-owned
objective; use the built-in training engine for these classification presets.

Chemprop's schedule requires `scheduler_parameters` with `warmup_epochs`,
`max_lr`, and `final_lr`; warmup must be shorter than training. One-epoch checks
must explicitly shorten warmup or disable the schedule. `patience: null`
disables early stopping while still choosing the best validation checkpoint.

MV-GNNcross source profiles supervise both heads and apply the source masked
disagreement penalty (0.1). Classification evaluation averages the two
probabilities. Its Noam recipe uses `steps_per_epoch: floor` and
`initial_step: 1`, matching the pinned source scheduler. The training split
must contain at least one full batch; smaller fixtures require an explicit
batch-size override. For one-epoch checks, also override `warmup_epochs: 0`.
The pinned scripts use 100 epochs; the two CLI-default profiles use 30.
HIV, MUV and PCBA have no per-dataset script in this source snapshot.

GROVER uses the base checkpoint and two prediction heads. Padded atom/bond
indices can change a prediction when the maximum degree in its batch changes.
The comparison report records such methods under coverage and excludes them
from paired differences. CD-MVGNN shows this effect when encoder bias is
enabled. Its published presets use `bias: false`.

Profiles such as `schnet_tf_qm9_u0_v1` require an exact physical target name
and unscaled physical labels. Others fix the target count or require a
specific data source. The DGL-LifeSci PotentialNet profile requires
`pdbbind_complex`. A compatible target width alone establishes only that the
task fits the output contract. See the [results guide](results.md#method-evidence)
for how source evidence and overrides are reported.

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

Keep data membership, target columns, splits, evaluation and coordinate policy
fixed within the comparison. Source presets retain their native feature schemas;
forcing identical feature dimensions would change those methods. Do not choose
settings based on test scores.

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

## Independent split seeds

For `tune` with a generated split, add an explicit independent split seed:

```yaml
data:
  split: random
  split_seed: 33
```

Do not combine `split_seed` with `predefined` or `per_experiment_seed` mode.
Legacy configs without this field retain their exploratory splitting behavior.
For classification, `average_precision` is the explicit name of the metric
historically exposed as `prc_auc`; both names currently compute the same AP.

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
