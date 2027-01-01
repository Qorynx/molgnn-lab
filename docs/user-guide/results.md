# Results and checkpoints

[Docs index](../README.md) · [Previous: Models](models.md) · [Next: Troubleshooting](troubleshooting.md)

## Output folders

For `train`, seeds are directly below the experiment folder. For `benchmark`,
each model gets a folder below the experiment, followed by its seed folders:

```text
runs/demo_compare_v1/
  aggregate_metrics.json
  dmpnn/
    experiment_config.yaml
    seed_017/
      config.yaml
      status.json
      run_results.json
      best.ckpt
      last.ckpt
      test_history.csv
      test_predictions.csv
```

## What to read first

| File | Use it to check... |
| --- | --- |
| `status.json` | Whether a run is pending, running, completed, or failed |
| `config.yaml` | The actual settings and data details saved for that run |
| `run_results.json` | Split records and loss/metric history for each epoch |
| `best.ckpt` | Weights chosen by the validation monitor |
| `last.ckpt` | Weights at the last training epoch, not always the best |
| `test_history.csv` | Saved test evaluation records |
| `test_predictions.csv` | Predictions for test samples |
| `summary.csv` | A summary of seed runs from the single-model `train` command |
| `aggregate_metrics.json` | Seed summaries, failures and preprocessing costs. See `protocol.evaluated_split` |
| `training_resources.json` | Parameter counts, optimizer steps, calibration, fit and validation time, device and peak CUDA allocation |
| `run_manifest.json` | Effective method, recipe, objective, partition, training seed and runtime identity |
| `evaluation/evaluation.json` | Locked results, per-target support, exclusions and paired differences |

The current format keeps split and epoch history in `run_results.json`.
Do not expect the older separate `split.csv`, `loss_history.csv`, and
`metrics_history.csv` files.

## Best checkpoint and final scores

The validation monitor selects the first strictly improving checkpoint.
Exploratory `train` and `benchmark` evaluate it on test after training.
Each `validation_result.json` in a tuning run stores the selected checkpoint's
validation sample count, monitor, loss and macro and per-target metrics.
The aggregate uses finite observations for each metric. Check its `count`
and `values_by_run` when a target lacks labels or a class. Final predictions
and metrics for a locked campaign live in `evaluation/`.

In `training_resources.json`, `optimizer_steps` counts updates through the
end of fitting. `selected_optimizer_step` counts updates through the selected
epoch. Both exclude skipped batches with no observed labels. For independent
targets, read the resource file in each child directory.

Seed summaries use one selected result per completed seed. The sample standard
deviation uses `ddof=1` and is `null` for one observation.

The benchmark-root aggregate includes every selected model. `partial` means
some requested runs failed or did not finish. Read the failures and completed
seed counts before using the average in a results table.

## Safe reruns

Choose a fresh experiment name for a new run or a changed recipe. A second
creation of an existing run directory fails. To continue after an interruption,
use the same original config or selection lock.

```bash
molgnn tune --config configs/esol_source_profiles.yaml --resume
molgnn evaluate-locked --selection runs/esol_source_profiles/selection.lock.json --resume
```

Use the command matching the interrupted stage. `tune --resume` verifies the
frozen plan, input files, environment and completed artifacts. It restarts an
interrupted model/seed from its original seed in a fresh attempt directory.
The original files and elapsed costs remain available. See `attempts/NNNN/`,
the receipts and `aggregate_metrics.json`. A hard process stop can leave the last
attempt's duration unknown. An interruption before a plan is saved requires a
fresh name.

`evaluate-locked --resume` checks the lock and prediction hashes, reuses
completed results and evaluates only pending entries. Each successful row
specifies its `output_directory` relative to `evaluation/`. Failures remain in
the denominator. Both commands refuse to resume finalized campaigns.

## Development and locked evaluation

```bash
molgnn tune --config configs/esol_source_profiles.yaml --dry-run
molgnn tune --config configs/esol_source_profiles.yaml
molgnn lock-selection --run-root runs/esol_source_profiles
molgnn evaluate-locked --selection runs/esol_source_profiles/selection.lock.json
```

1. **Plan.** Select built-in `csv_smiles`, `qm9` or `pdbbind_complex` data.
   Set `data.split_seed` independently of training seeds or provide predefined
   membership. Use the built-in featurizer. `--dry-run` previews recipes,
   restrictions and checkpoint identities. The actual run loads and validates
   the dataset and performs a preflight on training samples.
2. **Tune.** Each method gets one configuration per seed. `benchmark_plan.json`
   records the release, ordered partitions, input and geometry identities,
   recipes, hardware, training seeds and selection rule. Fitting receives
   training and validation loaders. Source parsing and shared geometry cover
   the release. Per-model training views contain train and validation only.
   Scalers, class weights and fitted calibration use training samples.
3. **Lock.** Every planned method and seed must have completed. The lock
   verifies artifact hashes, source checkpoint fingerprints, selection settings
   and run membership. Each seed directory must be free of test histories
   and predictions. Incomplete or failed entries prevent locking the cohort.
   Evaluation and evaluation resume check the saved hardware identity,
   including the selected device, CPU model and count, PyTorch thread count
   and, when used, GPU model and CUDA version. Use the same software environment
   and source files as the tuning run.
4. **Evaluate.** The evaluator checks the saved partition and order against
   the current dataset, restores the selected weights and scaler, and prepares
   test inputs. It reuses a prepared representation across seeds with identical
   test membership. Each planned run appears in `evaluation/evaluation.json`.

The release records excluded rows, duplicate entity IDs and a label-mask
digest. The identity policy canonicalizes isomeric SMILES after removing atom
maps. For PDBBind it checks ligand plus pocket content and the complex ID.
Cross-partition overlap blocks tuning. Repeated records within a partition
are retained. Each target's `conflicting_train_entities` counts entities with
different observed training values. Every target needs a training observation,
and classification needs both classes.

Profiles with independent targets store `target_runs.json`. The bundle binds
ordered targets to child runs under `targets/target_NNNN/seed_NNN/`. All
children must finish before locking. Evaluation joins predictions by sample
and target order. Read `checkpoint_epochs` for the per-target selection.

### Comparing methods

Start with `comparisons.coverage`. It lists training and inference inputs,
initialization, completed seeds, pretraining overlap status and exclusions.
Generated coordinates, supplied coordinates and protein–ligand inputs define
different groups. The GPS++ PCQ profile consumes spatial data during training
and uses connectivity at inference. Comparisons distinguish scratch runs,
pinned checkpoint runs and runs initialized from other checkpoints. An
`UNKNOWN` overlap status leaves pretraining contamination unresolved.

Pairs require complete matching seed sets, input/resource groups, partitions
and label support. Methods with batch-dependent predictions or explicit
profile exclusions retain individual results. Each paired difference is
`first - second` in metric units. Check `per_target` before `macro`.
Repeated seeds are averaged within each partition before computing statistics
across partitions. A single partition has no between-partition standard
deviation. Undefined metrics have no paired observation for that seed.

Prediction CSVs contain `sample_id`, `smiles`, `target`, `prediction`, `mask`
and `score_type`. Multitask JSON arrays follow `target_order`. Sample IDs are
source-row IDs scoped to the dataset release. `average_precision` computes AP.
The historical name `prc_auc` is an alias for the same metric.

### Method evidence

- `PINNED_SOURCE_PRESET` identifies a preset traced to a source snapshot.
- `PINNED_COMPONENTS` identifies a method assembled from verified components
  with a documented adaptation or incomplete evidence for the full recipe.
- `UNKNOWN_LEGACY` identifies the compatibility path.

Read `method.source_files`, `protocol_adaptations`, `source_deviations`
and `initialization` in the run manifest. `hyperparameters_verified` requires
the first evidence level and matching preset values. `pretrained_weights_verified`
requires a matching pinned checkpoint hash. `source_certified` stays false.
The compatibility matrix measures execution on small task schemas. Published
scores require the corresponding data, splits, inputs, weights and protocol.

## Failed runs and exit codes

A benchmark can record a failed model/run and continue with other models.
Shared data-loading or selection errors can stop the whole benchmark earlier.
Check the failure stage in `preflight`, `geometry`, `prepare` or `run`.

- Exit code `0`: the command completed without a reported failure.
- Exit code `1`: benchmark/smoke run failures, or an unexpected command error.
- Exit code `2`: a handled config, selection, data, or runtime error.

Exit code zero says the software ran; it does not mean a model reached paper
scores or that your comparison protocol is correct.

## Loading checkpoints

`--resume` restarts an interrupted campaign at a model and seed boundary.
To reuse a checkpoint for prediction in Python, restore the matching model
settings, features, transforms, target order and target scaling.

Only load files from sources you trust. The framework checkpoint loader uses
`torch.load(..., weights_only=False)`, which can execute code during loading.
