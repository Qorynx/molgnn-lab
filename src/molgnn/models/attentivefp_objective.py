"""AttentiveFP notebook loss with class weights fitted on training labels only."""

from ..objectives import ObjectiveDefinition
from .weighted_task_ce import WeightedTaskCrossEntropy


class AttentiveFPClassificationObjective(WeightedTaskCrossEntropy):
    objective_id = "attentivefp_weighted_task_ce_train_v1"


ATTENTIVEFP_CLASSIFICATION_OBJECTIVE = ObjectiveDefinition(
    AttentiveFPClassificationObjective.objective_id,
    AttentiveFPClassificationObjective.fit,
)
