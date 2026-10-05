"""Descriptive, multi-label architecture taxonomy (not training configuration)."""

from dataclasses import dataclass

MODEL_FAMILIES = (
    "mpnn",
    "transformer",
    "attention",
    "pretrained",
    "geometric",
    "equivariant",
    "hierarchical",
    "multiview",
    "convolution",
)


@dataclass(frozen=True)
class ModelTaxonomy:
    """Paper-level labels; runtime geometry remains the registry's contract.

    ``pretrained`` means a pretraining-method lineage, never that weights have
    been loaded. Multiple labels may overlap; unknown dimensions use UNKNOWN.
    """

    families: tuple[str, ...]
    propagation: tuple[str, ...]
    structure: tuple[str, ...]
    representation: tuple[str, ...]
    scope: tuple[str, ...]
    notes: str = ""

    def __post_init__(self) -> None:
        for axis in ("families", "propagation", "structure", "representation", "scope"):
            labels = getattr(self, axis)
            if (
                not isinstance(labels, tuple)
                or not labels
                or any(
                    not isinstance(label, str)
                    or not label.strip()
                    or label != label.strip()
                    for label in labels
                )
            ):
                raise ValueError(f"taxonomy {axis} must be a non-empty tuple of labels")
            if len(labels) != len(set(labels)):
                raise ValueError(f"taxonomy {axis} must not contain duplicates")
        if set(self.families) - set(MODEL_FAMILIES):
            raise ValueError("unknown taxonomy family")
        if not isinstance(self.notes, str):
            raise TypeError("taxonomy notes must be a string")

    def as_dict(self) -> dict[str, object]:
        return {
            axis: list(getattr(self, axis))
            for axis in (
                "families",
                "propagation",
                "structure",
                "representation",
                "scope",
            )
        } | {"notes": self.notes}
