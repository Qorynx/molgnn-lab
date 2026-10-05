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
| `summary.csv` | A summary of the model's seed runs |
| `aggregate_metrics.json` | Final test scores across seeds and any failures |

The current format keeps split and epoch history in `run_results.json`.
Do not expect the older separate `split.csv`, `loss_history.csv`, and
`metrics_history.csv` files.

## Best checkpoint and final scores

The validation monitor selects the best checkpoint. The runner evaluates that
checkpoint on test data. A smaller validation loss or RMSE is better; a larger
ROC-AUC or accuracy is better. Check `monitor_mode` when changing the monitor.

Results across seeds are averaged using each seed's final test score. They are
not averaged over every epoch. The standard deviation uses `ddof=1`, meaning
the sample standard deviation. With one completed run it is `null`, not zero.

The benchmark-root aggregate includes every selected model. `partial` means
some requested runs failed or did not finish. Read the failures and completed
seed counts before using the average in a results table.

## Safe reruns

**Rerunning the same experiment/model/seed can replace its files, including
checkpoints.** The runner initializes the run folder again. It does not
automatically resume or create a new run ID.

To keep old results:

1. Use a new name such as `demo_compare_v2`, or a different output folder.
2. Keep the old config with the old results.
3. If necessary, back up the run before restarting it.

Do not delete datasets or checkpoints as a routine cleanup step.

## Failed runs and exit codes

A benchmark can record a failed model/run and continue with other models.
Shared data-loading or selection errors can stop the whole benchmark earlier.
Check the failure stage: `preflight`, `prepare`, or `run`.

- Exit code `0`: the command completed without a reported failure.
- Exit code `1`: benchmark/smoke run failures, or an unexpected command error.
- Exit code `2`: a handled config, selection, data, or runtime error.

Exit code zero says the software ran; it does not mean a model reached paper
scores or that your comparison protocol is correct.

## Loading checkpoints

There is no shared `resume` or `predict` CLI command. Python helpers exist, but
you still need matching model settings, features, transforms, target order,
and target scaling. A successful weight load alone does not cover those steps.

Only load files from sources you trust. The framework checkpoint loader uses
`torch.load(..., weights_only=False)`, which can execute code during loading.
