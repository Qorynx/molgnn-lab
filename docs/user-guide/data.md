# Prepare data

[Docs index](../README.md) · [Next: Configuration](configuration.md)

## CSV files

The easiest input is a CSV with one molecule per row. Each row needs a SMILES
string and one or more target values. A target is the value you want to predict.

```csv
smiles,solubility,split
CCO,0.65,train
CCN,0.72,validation
CCC,0.40,test
```

This small block only shows the file format. Use the larger demo in the
[project README](../../README.md) for a first run. Use a real dataset for a
meaningful model comparison.

Match the column names in your YAML:

```yaml
data:
  source: csv_smiles
  path: ../data/molecules.csv
  smiles_column: smiles
  target_columns: [solubility]
  split: predefined
  split_column: split
  invalid_smiles: error
```

This is the data section only. Keep the experiment, model, training, and task
sections from your full config.

### Missing values

Leave missing target cells empty. The project marks those cells as missing and
does not include them in the loss. Do not fill them with zero. Zero is a real
observed value.

Use finite numbers for observed regression targets. Do not put text such as
`unknown`, unit names, or infinity in a target cell.

`invalid_smiles: error` stops on a bad SMILES string. `skip` removes bad rows.
If you use `skip`, check how many rows were removed and whether all splits
still have enough samples.

### More than one target

Add one column for each target and keep their order in `target_columns`:

```csv
smiles,active,toxic,split
CCO,1,0,train
CCN,0,,train
c1ccccc1,1,1,validation
CCCO,0,0,test
```

In this example, the toxic label for CCN is missing. The empty cell is not a
negative label. There are two output targets, in the order `active`, `toxic`.

## Regression and classification

Regression predicts a number. Supported losses are `mse` and `mae`.
Supported metrics are `rmse`, `mae`, and `r2`.

```yaml
task:
  type: regression
  loss: mse
  metrics: [rmse, mae]
  target_scaling: true
```

Classification predicts a yes/no label. Observed labels must be `0` or `1`.
The project does not treat `-1` as a missing label. Convert it to an empty
cell if that is how your source dataset marks missing labels.

```yaml
task:
  type: binary_classification
  loss: bce_with_logits
  metrics: [roc_auc, prc_auc, accuracy]
  target_scaling: false
```

`balanced_accuracy` is also supported. This task type also supports several
binary target columns; it is not a general multiclass task.

When switching to classification, change the CSV path and `target_columns`
too. Use `monitor: val_loss` with `monitor_mode: min` for a simple first check.
To select by `val_roc_auc`, include `roc_auc` in the metrics and use `max`.
ROC-AUC needs both classes in the evaluated target. Very small splits can make
it undefined.

## Other data sources

### QM9

```yaml
data:
  source: qm9
  path: ../data/qm9
  target_columns: [mu, alpha]
  split: random
  split_seed: 17
  split_ratios: [0.8, 0.1, 0.1]
```

Use a PyG QM9 folder with its raw SDF. The adapter validates atom order,
hydrogens and coordinates against the source record. Native transforms use
the SDF molecule for atom-aligned features. PyG may download and process QM9
when files are missing. Allow for download time, storage and preprocessing.

This source only supports regression. It does not supply predefined split
labels. Check target names and units in `src/molgnn/datasets/qm9.py` before
comparing results with another source.

### Protein-ligand data

```yaml
data:
  source: pdbbind_complex
  path: ../data/complex_manifest.csv
  id_column: complex_id
  target_columns: [paffinity]
  ligand_path_column: ligand_file
  protein_path_column: protein_file
  split: predefined
  split_column: split
  strip_hydrogens: true
```

The manifest is a CSV that points to local ligand and protein files. Relative
structure paths are based on the manifest folder. The files must already
exist; this source does not download PDBBind for you.

Use PotentialNet's `reference_dgl_pdbbind_core_pocket_v1` profile for the
DGL-LifeSci representation or EQGAT's `eqgat_lba_v1` for its complex graph.
Set `id_column` to the column containing complex identifiers. The release
identity records the ligand, pocket fingerprint and complex identifier.
Use a predefined split with disjoint complex identities for locked evaluation.

QM9 and protein-ligand sources do not accept the SMILES-only featurizer hook.

## Data checklist

- Column names match the config.
- Target values use consistent units.
- Missing labels are empty, not replaced with zero.
- Train, validation, and test splits are all non-empty.
- Duplicate molecules and related structures do not create unwanted overlap.
- You know whether coordinates are from the dataset or generated from SMILES.
- The dataset is large enough for the metrics you want to report.
