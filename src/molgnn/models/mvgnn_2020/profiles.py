"""Pinned task scripts and explicitly named CLI defaults, without HPO claims."""

from dataclasses import dataclass

from ...method_profiles import MethodProfile
from .native import SourceMVGNNcross
from .objective import CROSS_VIEW_OBJECTIVE
from .source import SOURCE_FILES


@dataclass(frozen=True)
class _Recipe:
    dataset: str
    hidden: int
    depth: int
    ffn_layers: int
    ffn_hidden: int
    dropout: float
    weight_decay: float
    init_lr: float
    final_lr: float
    attach: bool = True


_SCRIPTS = (
    _Recipe("bace", 500, 4, 3, 200, 0.2, 1e-10, 1.5e-4, 0.5e-4),
    _Recipe("bbbp", 400, 4, 4, 200, 0.0, 1e-7, 1.5e-4, 1.5e-4),
    _Recipe("clintox", 500, 5, 1, 200, 0.0, 1e-10, 0.5e-4, 0.5e-4, False),
    _Recipe("esol", 500, 4, 2, 200, 0.1, 1e-10, 1e-4, 1.5e-4, False),
    _Recipe("freesolv", 400, 5, 4, 400, 0.1, 1e-8, 1.5e-4, 1e-4),
    _Recipe("lipo", 300, 3, 2, 100, 0.0, 1e-7, 1e-4, 1.5e-4, False),
    _Recipe("qm7", 200, 5, 4, 300, 0.1, 1e-6, 1e-4, 1e-4),
    _Recipe("qm8", 500, 5, 3, 300, 0.1, 1e-6, 1.5e-4, 1.5e-4, False),
    _Recipe("sider", 500, 3, 4, 200, 0.0, 1e-6, 1e-4, 1e-4, False),
    _Recipe("tox21", 500, 2, 4, 300, 0.1, 1e-6, 0.5e-4, 1e-4),
    _Recipe("toxcast", 300, 3, 4, 400, 0.1, 1e-7, 1e-4, 1e-4),
)


def _profile(
    recipe: _Recipe, *, classification: bool, cli: bool = False
) -> MethodProfile:
    attention = recipe.dataset == "bace"
    descriptors = not cli
    task = "binary_classification" if classification else "regression"
    suffix = f"cli_{task}" if cli else recipe.dataset
    origin = (
        "dglt/parsing.py CLI defaults with model_type=dualmpnnplus"
        if cli
        else f"scripts/{recipe.dataset}.sh"
    )
    files = {
        path: digest
        for path, digest in SOURCE_FILES.items()
        if not path.startswith("scripts/")
    }
    if not cli:
        files[origin] = SOURCE_FILES[origin]
    return MethodProfile(
        name=f"cd_mvgnn_b48f4cd_{suffix}",
        factory=SourceMVGNNcross,
        fixed_parameters=("classification", "descriptor_dim"),
        parameters={
            "hidden_dim": recipe.hidden,
            "depth": recipe.depth,
            "dropout": recipe.dropout,
            "bias": False,
            "attach_features": recipe.attach,
            "self_attention": attention,
            "attn_hidden": 128 if attention else 4,
            "attn_out": 16 if attention else 128,
            "ffn_hidden_dim": recipe.ffn_hidden,
            "ffn_num_layers": recipe.ffn_layers,
            "descriptor_dim": 200 if descriptors else 0,
            "classification": classification,
        },
        training={
            "optimizer": "adam",
            "learning_rate": recipe.init_lr,
            "weight_decay": recipe.weight_decay,
            "batch_size": 32,
            "epochs": 30 if cli else 100,
            "patience": None,
            "scheduler": "noam",
            "scheduler_parameters": {
                "warmup_epochs": 2,
                "max_lr": 1e-3,
                "final_lr": recipe.final_lr,
                "steps_per_epoch": "floor",
                "initial_step": 1,
            },
        },
        representation="cd_mvgnn_151_165_rdkit200"
        if descriptors
        else "cd_mvgnn_151_165",
        graph_transform="cd_mvgnn_descriptor_inputs"
        if descriptors
        else "cd_mvgnn_inputs",
        required_fields=(
            *SourceMVGNNcross.required_batch_fields,
            *(("mvgnn_descriptors",) if descriptors else ()),
        ),
        source=f"CD-MVGNN b48f4cd14befed298980a83edb417ab6809f0af6; {origin}",
        source_files=files,
        tasks={
            task: {
                "loss": "bce_with_logits" if classification else "mse",
                "target_scaling": not classification,
            }
        },
        objective=CROSS_VIEW_OBJECTIVE,
    )


MVGNN_PROFILES = (
    *(
        _profile(
            recipe,
            classification=recipe.dataset
            not in {"esol", "freesolv", "lipo", "qm7", "qm8"},
        )
        for recipe in _SCRIPTS
    ),
    *(
        _profile(
            _Recipe("cli", 200, 3, 2, 200, 0.0, 0.0, 1e-4, 1e-4),
            classification=classification,
            cli=True,
        )
        for classification in (False, True)
    ),
)
