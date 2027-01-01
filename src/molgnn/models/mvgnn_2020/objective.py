"""CD-MVGNN's source dual-head loss and disagreement coefficient."""

from collections.abc import Mapping

from ...objectives import ObjectiveDefinition
from ..two_view import TwoViewObjective


class CrossViewObjective(TwoViewObjective):
    def __init__(self):
        super().__init__("cd_mvgnn_two_heads_disagreement_v1")


def _fit(_support: Mapping[str, object]) -> CrossViewObjective:
    return CrossViewObjective()


CROSS_VIEW_OBJECTIVE = ObjectiveDefinition("cd_mvgnn_two_heads_disagreement_v1", _fit)
