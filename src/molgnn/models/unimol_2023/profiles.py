"""Uni-Mol molecular property prediction, Table from the upstream molecular README."""

from typing import NamedTuple

from torch import Tensor

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import TaskAdapter
from ..base import ModelTrainingOutput
from .native import MolecularProperty

_FILES = {
    "unimol/unimol/models/unimol.py": "4f0b2444a9ce899455bba3add3b07773cbb8533f0fd5dd478bbce797d8fac62f",
    "unimol/unimol/models/transformer_encoder_with_pair.py": "780d736055811a68431d84f0c2ddfaf9424381d3c15d95b416e491ec94c6ca3e",
    "unimol/unimol/tasks/unimol.py": "2acb50f99c23e8b0b98035517504e64ac636423c6c8bda90b1c42cb08387bf10",
    "unimol/unimol/tasks/unimol_finetune.py": "27871831ba68feaabc21f37c69adf74e689c95e04b42f56307111c92da4ecffe",
    "unimol/unimol/data/distance_dataset.py": "f48494e4b921e7995f03194444794c19dcfa7085d49374627d7e9cae8d71ab29",
    "unimol/unimol/data/tta_dataset.py": "6ff60fd07a89473773cae7dab3f941acf787920e6f6cfa14845c4e38d2d6df9c",
    "unimol/unimol/data/cropping_dataset.py": "fcb6246b340ef027343c9b23dcad10318451959ad990b642fe63c34055f50fb2",
    "unimol/unimol/data/remove_hydrogen_dataset.py": "440b963e4900fe9ec9f8ae133c92bc41b29ed23d47e3b30daf5d1a868484ae8d",
    "unimol/unimol/data/atom_type_dataset.py": "97da8f9f1215ba495fb27a8c20b8d5dc4fa315bb84d03eec6f331994b482e7be",
    "unimol/unimol/data/mask_points_dataset.py": "8c2b1bf511ab6f0442d1d3965b55e043066de00ce02aaa85750576b8b6df0c21",
    "unimol/unimol/data/data_utils.py": "57d1cee74aa7234111d5c35d63f1edd1c92d3b2623a6073ea54244f8b40149b2",
    "unimol/unimol/data/normalize_dataset.py": "ae80614faf2476a966bfa233d1e45318f4fae8d5036e492d8264cb8493551fce",
    "unimol/unimol/data/conformer_sample_dataset.py": "14fffed6dfd1b2994d3fe5f2980f7e256914a0d78ea0410c7e3acc8931352f6a",
    "unimol/unimol/data/add_2d_conformer_dataset.py": "4e777a9c9cca54a4edcb7aff7da09574ebd006b2f0bf3c15e8a8a3ae08ed857e",
    "unimol/unimol/losses/unimol.py": "d392db5757938f53c435d4103e499533ccd9b2603101be9c5bba40b84ceeddb5",
    "unimol/unimol/losses/cross_entropy.py": "1e85cbbb3091f9ec40cd5d6de6368e23fd13cc3855d419d8ab18cc8e96e59664",
    "unimol/unimol/losses/reg_loss.py": "d06bc866e525daa1c13a7ce599ddc68cc2030dcd2466dc964622c586c1e88955",
    "unimol/README.md": "760193764b2f3add8eb45fbea22793766ab3c2ca684c34fe3233c6554eeef55e",
    "unimol/example_data/molecule/dict.txt": "94135cb9a9198f988de684cb61e2c372882a3bd59b8320effbae704c38057127",
    "unimol/requirements.txt": "7536a3b5a8fe67f623d2b1482912ada580b354bc39e9643e57d3d9c72be6703f",
    "Uni-Core/unicore/modules/transformer_encoder_layer.py": "d052d7f87f8615ac7a92f24e6ced6b6a44b500a03bd6d2b3b8be7845575ce93f",
    "Uni-Core/unicore/modules/transformer_encoder.py": "170f0eb066927e1bfd772634743b934a753efeca11e4b174ec22905fa9b81e69",
    "Uni-Core/unicore/modules/softmax_dropout.py": "9c133f7554ae63a624284093d6379214d3a3c368f0166599649c2e3b40a34dcb",
    "Uni-Core/unicore/modules/multihead_attention.py": "6db4573e32dc3e6febda78d3c37ed576d409b15ddc4163104ca91d6e125c87e8",
    "Uni-Core/unicore/modules/layer_norm.py": "49f02e63a8b2a32c77aa1c867b226701f8f21fc69c8ac8313ae0437d9d526462",
    "Uni-Core/unicore/optim/adam.py": "2e9b9c5ab9b398115c6face75f89a8e90582f42884163bce05e1318a11f4a70d",
    "Uni-Core/unicore/optim/lr_scheduler/polynomial_decay_schedule.py": "2ac2f909a7846578ab856816b98d989afdf465499c6e433dcb95c33b9ca73e9c",
    "Uni-Core/unicore/data/dictionary.py": "3c27d24d618473cd4dafa70703941419ef1ee2155ad819bc2c8e83e942003223",
    "Uni-Core/unicore/data/pad_dataset.py": "3d7a0de982c33d1e3b14e01c90a477695a4d53619f517b855262386cc139ae3b",
    "Uni-Core/unicore/data/data_utils.py": "086944a0821972e376fb95d9ff15de9e914f8a154910dc075ea8a961622565de",
    "Uni-Core/unicore/trainer.py": "54fadf4ccc3e9199e8cdb368c1e68aff63dacd6c1d9ca94ac07d541e36305349",
    "Uni-Core/unicore_cli/train.py": "33c07276cba48a452359c4d80e977f669b7afd0d663d9fc5f41feb4b29f65280",
}

_CHECKPOINTS = {
    "all_h": "7f5f14bb28bf479a0b8f38ebab4bb9d7ae867383f14c4d694d056500fa3446a7",
    "no_h": "da27196af09a8c6d089e10b7764b6a716bcc33da227fc118f5b45b0e484585e9",
}


class _Task(NamedTuple):
    dataset: str
    head: str
    width: int
    rate: float
    batch: int
    epochs: int
    dropout: float
    warmup: float


_TASKS = (
    _Task("bbbp", "two_class", 1, 4e-4, 128, 40, 0.0, 0.06),
    _Task("bace", "two_class", 1, 1e-4, 64, 60, 0.1, 0.06),
    _Task("clintox", "multilabel", 2, 5e-5, 256, 100, 0.5, 0.1),
    _Task("tox21", "multilabel", 12, 1e-4, 128, 80, 0.1, 0.06),
    _Task("toxcast", "multilabel", 617, 1e-4, 64, 80, 0.1, 0.06),
    _Task("sider", "multilabel", 27, 5e-4, 32, 80, 0.0, 0.1),
    _Task("hiv", "two_class", 1, 5e-5, 256, 5, 0.2, 0.1),
    _Task("pcba", "multilabel", 128, 1e-4, 128, 20, 0.1, 0.06),
    _Task("muv", "multilabel", 17, 2e-5, 128, 40, 0.0, 0.0),
    _Task("esol", "regression", 1, 5e-4, 256, 100, 0.2, 0.06),
    _Task("freesolv", "regression", 1, 8e-5, 64, 60, 0.2, 0.1),
    _Task("lipo", "regression", 1, 1e-4, 32, 80, 0.1, 0.06),
    _Task("qm7", "regression", 1, 3e-4, 32, 100, 0.0, 0.06),
    _Task("qm8", "regression", 12, 1e-4, 32, 40, 0.0, 0.06),
    _Task("qm9", "regression", 3, 1e-4, 128, 40, 0.0, 0.06),
)


class MolecularObjective:
    name = "unimol_sum_per_molecule_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "reduction": "sum_observed_divide_by_molecules",
            "fit_scope": "none",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        loss = adapter.loss(output.prediction, targets, mask)
        if loss is None:
            return None
        return ObjectiveResult(
            {"property": LossTerm(loss * int(mask.sum()), len(targets))}
        )


def _profile(task: _Task, variant: str) -> MethodProfile:
    regression = task.head == "regression"
    loss = "smooth_l1" if task.dataset.startswith("qm") else "mse"
    kind = "regression" if regression else "binary_classification"
    micro = 128 if task.dataset in {"qm9", "muv", "pcba", "hiv"} else 32
    schedule = {"warmup_ratio": task.warmup, "micro_batch_size": micro}
    if not task.warmup:
        schedule = {"steps": 1_000_000, "warmup_steps": 0, "end_lr": 0.0}
    changes = [
        "shared_or_supplied_geometry_single_view_unless_ensemble_supplied",
        "crop_by_stable_record_id",
        "global_batch_without_ddp_fp16",
        "unicore_v0.0.2_original_stable_revision_UNKNOWN",
    ]
    if regression:
        changes.append("fit_scaling_on_train_only")
    if variant == "no_h":
        changes.append("all_h_hyperparameters_applied_to_no_h")
    if task.dataset == "hiv":
        changes.append("hiv_listed_under_both_losses_use_two_class_ce")
    return MethodProfile(
        name=f"unimol_{task.dataset}_{variant}_v1",
        parameters={
            "head": task.head,
            "target_width": task.width,
            "pooler_dropout": task.dropout,
            "initialization": "pretrained",
            "embed_dim": 512,
            "ffn_embed_dim": 2048,
            "num_layers": 15,
            "num_heads": 64,
            "dropout": 0.1,
            "emb_dropout": 0.1,
            "attention_dropout": 0.1,
            "activation_dropout": 0.0,
        },
        fixed_parameters=("head", "target_width"),
        target_width=task.width,
        training={
            "optimizer": "adamw_raw_eps",
            "optimizer_betas": (0.9, 0.99),
            "optimizer_eps": 1e-6,
            "learning_rate": task.rate,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "batch_size": task.batch,
            "epochs": task.epochs,
            "patience": 20,
            "scheduler": "polynomial",
            "scheduler_parameters": schedule,
        },
        tasks={
            kind: {
                "loss": loss if regression else "bce_with_logits",
                "target_scaling": regression,
            }
        },
        source="dptech-corp/Uni-Mol 90f52c4 unimol/README.md, molecular pretraining v0.1 and Uni-Core 76adde0",
        source_files=_FILES,
        checkpoint_hashes={f"mol_pre_{variant}_220816.pt": _CHECKPOINTS[variant]},
        factory=MolecularProperty,
        required_fields=MolecularProperty.required_batch_fields,
        representation=f"unimol_dictionary31_{variant}",
        graph_transform=f"unimol_{variant}",
        objective=ObjectiveDefinition(
            MolecularObjective.name, lambda _: MolecularObjective()
        ),
        evidence="PINNED_SOURCE_PRESET"
        if variant == "all_h" and task.dataset != "hiv"
        else "PINNED_COMPONENTS",
        protocol_adaptations=tuple(changes),
    )


UNIMOL_PROFILES = tuple(
    _profile(task, variant) for variant in _CHECKPOINTS for task in _TASKS
)
