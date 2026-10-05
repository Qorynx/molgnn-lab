# User documentation

Start with the [project README](../README.md) to install the project and run
your first model. The guides below explain each step in more detail.

## Find a task

| I want to... | Read this guide |
| --- | --- |
| Prepare a CSV or use several target columns | [Data](user-guide/data.md) |
| Set training options, splits, or seeds | [Configuration](user-guide/configuration.md) |
| Choose a family or use a model with 3D inputs | [Models](user-guide/models.md) |
| Understand results or keep old runs safe | [Results](user-guide/results.md) |
| Fix an installation or training error | [Troubleshooting](user-guide/troubleshooting.md) |
| Use Python, write a hook, or add a model | [Advanced use](user-guide/advanced.md) |

## Suggested reading order

1. Follow the working example in the project README.
2. Read Data and Configuration before replacing the demo with real data.
3. Read Models before choosing a large family or a 3D model.
4. Read Results before comparing scores or rerunning an experiment.
5. Use Troubleshooting when something fails. Advanced use is optional.

## How these docs are organized

```text
README.md                    # First run and main commands
docs/
  README.md                  # This index
  user-guide/
    data.md
    configuration.md
    models.md
    results.md
    troubleshooting.md
    advanced.md
```

Local development notes may exist under `docs/development/`. They are not
published with these user guides. Data and run files also stay out of the docs.

Commands assume your terminal is in the project folder. Example YAML files
are saved under `configs/`, so paths such as `../data/demo.csv` are relative
to that folder. Code blocks marked as changes to a section are not complete
config files.
