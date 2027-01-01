# Choose models

[Docs index](../README.md) · [Previous: Configuration](configuration.md) · [Next: Results](results.md)

## Find model names and input rules

```bash
molgnn list-models
molgnn list-families
molgnn list-models --families transformer --format json
molgnn describe-model --model dimenet --format json
molgnn describe-model --model dimenet --profile dimenet_tf2_qm9_v1 --format json
```

Use the exact model name in YAML. The registry currently contains 49 built-in
models. The default benchmark leaves out `gcn_baseline`, so it selects 48.
An explicit `models: [gcn_baseline]` can still run the baseline.

Read `method.available_profiles` in the JSON output. Select an explicit
profile for the intended dataset or task and inspect its `preset`, required
fields, input geometry, target execution and source evidence. Compare the
result with `tune --dry-run` after applying your YAML overrides.
See [source presets](configuration.md#source-presets).

The four model label fields describe how a model works:

- `propagation`: how information moves through the model.
- `structure`: what graph or shape information the method uses.
- `representation`: which parts it stores features for, such as atoms or bonds.
- `scope`: whether updates are local, across the graph, or across several views.

These labels describe the method. They do not change the data pipeline or load
weights. Read `taxonomy.notes` for differences in the local implementation.

## How family selection works

| Selection | Result |
| --- | --- |
| `models: [dmpnn, attentivefp]` | Only the named models, in that order |
| `model_families: [transformer]` | Benchmark-enabled models in that family |
| `model_families: [transformer, hierarchical]` | Models in either family, without duplicates |
| `models` and `model_families` together | Named models that also match at least one family |
| CLI `--families transformer` | Replaces the config's selection with the family |

There is no current CLI option meaning “only models in every selected family.”
Several families mean either group, not all groups at once.

Unknown names, duplicate selections, and an empty match are errors. The project
does not silently switch to all models. YAML overrides for unselected models
are errors. A CLI family override keeps only matching per-model overrides.

Always preview a family benchmark:

```bash
molgnn benchmark --config configs/compare.yaml --families transformer --dry-run
```

Family selection does not reduce model sizes. Some defaults are large, including
pretraining model sizes. Set small model-specific overrides for quick tests.

## 2D and 3D inputs

2D inputs describe which atoms are connected. 3D inputs also describe where
the atoms are in space. Graph distance is not the same as physical distance.

Check these fields in `describe-model`:

| Field | Meaning |
| --- | --- |
| `required_batch_fields` | Tensors that must be present |
| `optional_batch_fields` | Tensors the model may use |
| `graph_transform_name` | Model-specific data preparation step |
| `geometry_requirement` | `none`, `optional`, or `required` coordinates |
| `geometry_role` | Whether the entry uses 3D, mixed inputs, or only 2D topology |

The runner prepares required graph fields through the model's registered
transform. Examples include reverse bond edges, fragment maps, or angle
triplets. Do not manually give the same spatial graph to every 3D model.

When selected models need coordinates, the shared pipeline keeps valid dataset
coordinates or generates repeatable ETKDGv3 coordinates from SMILES. It records
how coordinates were obtained. Generated coordinates may differ from those
used in the paper, so they are not proof of a matching paper experiment.

### Important model-specific points

- GraphMVP and 3D Infomax use a 3D view during pretraining, but their registered
  downstream prediction models use 2D topology.
- Transformer-M defaults to `channel_policy: 2d`. Coordinates appearing in a
  batch do not automatically turn on its 3D path.
- To use Transformer-M with both paths, set `channel_policy: hybrid`; valid
  coordinates are then required. The registry may prepare geometry even for
  the default 2D mode, but that does not mean the model uses the 3D path.
- Uni-Mol requires 3D geometry. MAT currently has `required/hybrid` geometry
  in the registry; PotentialNet has `optional/hybrid` geometry.
- A model's `equivariant` label describes its design. It does not prove every
  input, checkpoint, and optional mode passes every rotation test.

## Pretrained models and weights

The `pretrained` family means that the original method uses pretraining.
It does not mean pretrained weights are loaded in your run.

Checkpoint options are model-specific. Check the constructor, checkpoint loader,
and registration before setting them. A matching model name is not enough:
feature layout, layer sizes, atom order, and checkpoint format must match too.

Older run behavior can differ:

- PVD defaults to corrected `vector_layer_norm: whitened`. Use
  `whitened_source` only when you need the old source behavior; it retains the
  old rotation limitations.
- Transformer-M's hybrid path must now be selected explicitly.
- Uni-Mol's padding and pair updates were fixed. Old local weights with the
  same tensor shapes can produce different predictions after that fix.

There is no shared `pretrain` CLI command. Some models have separate Python
pretraining helpers. The main train/benchmark commands fit the task in your YAML.
