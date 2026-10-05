# Troubleshooting

[Docs index](../README.md) · [Previous: Results](results.md) · [Next: Advanced use](advanced.md)

First decide whether the problem is in the environment, data, or model code.
Do not change a model layer to work around a missing package or a wrong file path.

## Common problems

| Problem | What to check or try |
| --- | --- |
| `molgnn` is not found | Activate `.venv`, or use `python -m molgnn` |
| A new command is missing | Print `molgnn.__file__`; reinstall or use an editable install |
| Missing SciPy/e3nn | Install the optional model packages shown in the README |
| Config contains an unknown key | Check spelling and YAML indentation; remove options from other tools |
| CSV file not found | Resolve the path from the YAML folder, not the terminal folder |
| Missing CSV column | Match `smiles_column`, `target_columns`, and split/ID columns |
| Unknown family or no matching models | Use `list-families` and `benchmark --dry-run` |
| An override is not selected | Remove it or include its model in the YAML selection |
| Missing `pos`, fragment, or edge fields | Check `describe-model`; use the runner and registered transforms |
| CUDA is unavailable | Check your PyTorch build and driver; test on CPU first |
| GPU is out of memory | Reduce batch size or model size; check whether the defaults are large |
| Classification labels are rejected | Use 0/1 for observed labels and blank cells for missing labels |
| Monitor has no finite value | Check missing labels, validation classes, and NaNs; try `val_loss` for a small check |
| Test score differs from the paper | Compare split, features, geometry, weights, units, and training settings |

## Windows without activation

If PowerShell blocks the activation script, call the virtualenv Python directly:

```powershell
.venv\Scripts\python.exe -m molgnn --help
.venv\Scripts\python.exe -m molgnn list-models
.venv\Scripts\python.exe -m molgnn train --config configs/demo.yaml
```

Use `python -m molgnn`, not `python -m molgnn.cli`. The package's
`__main__.py` calls the CLI; the `cli.py` module does not call it by itself.

For DataLoader problems, start with `num_workers: 0`.

## Test temporary-folder errors

If pytest cannot write to its default temporary folder, choose a new scratch
folder inside the project:

```bash
python -m pytest tests/test_registry.py -q --basetemp=tmp/pytest-check-01
```

Do not point `--basetemp` at a folder with data you want to keep. Pytest manages
and may clear that scratch folder.

## Smoke test limits

Use either `--models` or `--families`. Smoke epochs must be 1 or 2.
The CLI does not offer a dataset filter for smoke tests. It uses all 12 small
MoleculeNet task layouts. These are generated fixtures, not full datasets.

The output defaults to `runs/moleculenet_smoke`. To keep an earlier smoke run,
use a different `--output-dir`.

## What to include in a bug report

- The exact command and full error message.
- The saved config and selected model names.
- Model name, seed, and failure stage from status or aggregate files.
- Python, PyTorch, PyG, and RDKit versions.
- Whether you used CPU or CUDA and where Python imported the project from.
- A small data example that shows the issue, without private data.

Do not share passwords, access tokens, private datasets, or untrusted checkpoint
files. Keep any existing results before rerunning to investigate a problem.
