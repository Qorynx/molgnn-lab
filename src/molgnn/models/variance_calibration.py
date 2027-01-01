"""Sequential variance matching for models with explicit, named scaling sites."""

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data

from ..provenance import content_hash
from .base import BaseMolecularModel


class _Moments:
    def __init__(self) -> None:
        self.input_variance = 0.0
        self.output_variance = 0.0

    def observe(self, output: Tensor, reference: Tensor | None) -> None:
        # Both releases weight the two sample variances by the *output* row count.
        count = output.shape[0]
        if count < 2 or (reference is not None and reference.shape[0] < 2):
            return
        self.output_variance += count * output.var(dim=0).mean().item()
        self.input_variance += (
            count if reference is None else count * reference.var(dim=0).mean().item()
        )

    def factor(self, name: str) -> float:
        if not all(
            math.isfinite(value) and value > 0
            for value in (self.input_variance, self.output_variance)
        ):
            raise ValueError(
                f"{name} needs nonzero finite sample variances in the training batches"
            )
        return math.sqrt(self.input_variance / self.output_variance)


class VarianceScale(nn.Module):
    """The observer is active at just one site per pass over the calibration subset."""

    def __init__(self, name: str, fixed_value: float | None = None) -> None:
        super().__init__()
        self.name = name
        self.fixed_value = fixed_value
        self.observer: _Moments | None = None
        self.register_buffer(
            "value", torch.tensor(0.0 if fixed_value is None else fixed_value)
        )

    def forward(self, output: Tensor, reference: Tensor | None = None) -> Tensor:
        if self.observer is not None:
            self.observer.observe(output, reference)
        return output * self.value


class CalibratedModel(BaseMolecularModel):
    """Subclasses register scaling sites in the order used by their source fit loop."""

    calibration_batches: int
    calibration_policy: str

    def __init__(self) -> None:
        super().__init__()
        self._calibration_ready = self.calibration_batches == 0
        self.register_load_state_dict_post_hook(self._after_load)

    def _scales(self) -> dict[str, VarianceScale]:
        return {
            f"{key}.value": module
            for key, module in self.named_modules()
            if isinstance(module, VarianceScale)
        }

    def _after_load(self, module: nn.Module, incompatible_keys: object) -> None:
        self._calibration_ready = False
        self._factor_values(self.state_dict())
        self._calibration_ready = True

    def require_calibration(self) -> None:
        if not self._calibration_ready:
            raise ValueError(
                "Fit scaling factors on the training split or load a calibrated checkpoint first"
            )

    def forward_preflight(self, batch: Batch) -> Tensor:
        """Check shapes on a single batch before the training subset is available."""
        if self._calibration_ready:
            return self(batch)
        temporary = {
            key: torch.ones_like(scale.value) for key, scale in self._scales().items()
        }
        try:
            self._calibration_ready = True
            return torch.func.functional_call(self, temporary, (batch,))
        finally:
            self._calibration_ready = False

    def _factor_values(self, state: Mapping[str, Tensor]) -> dict[str, float]:
        result = {}
        for key, scale in self._scales().items():
            value = state.get(key)
            if (
                not isinstance(value, Tensor)
                or value.ndim != 0
                or not torch.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"Missing or invalid scale {scale.name}")
            if scale.fixed_value is not None and float(value) != scale.fixed_value:
                raise ValueError(
                    f"Checkpoint disagrees with release scale {scale.name}"
                )
            if scale.name in result:
                raise ValueError(f"Duplicate scale name {scale.name}")
            result[scale.name] = float(value)
        if not result:
            raise ValueError("The calibration contract requires at least one scale")
        return result

    def calibration_record(
        self, state: Mapping[str, Tensor], config: Mapping[str, object]
    ) -> dict[str, object]:
        record = {
            "policy": self.calibration_policy,
            "factors": self._factor_values(state),
        }
        if self.calibration_batches:
            indices = config.get("training_indices")
            batch_size = config["training"]["batch_size"]
            if not indices:
                raise ValueError("Calibration requires a nonempty training partition")
            used = indices[: self.calibration_batches * batch_size]
            record["sample_count"] = len(used)
            record["training_indices_sha256"] = content_hash(used)
            record["batch_size"] = batch_size
        return {**record, "sha256": content_hash(record)}

    @torch.no_grad()
    def calibrate(self, training: Sequence[Data], batch_size: int) -> None:
        if not self.calibration_batches:
            return
        count = min(self.calibration_batches * batch_size, len(training))
        if count < 1:
            raise ValueError("Empty calibration split")
        batches = [
            Batch.from_data_list(
                [
                    training[index]
                    for index in range(start, min(start + batch_size, count))
                ]
            )
            for start in range(0, count, batch_size)
        ]
        device = next(self.parameters()).device
        scales = self._scales()
        previous = {key: scale.value.clone() for key, scale in scales.items()}
        ready, mode = self._calibration_ready, self.training
        try:
            self.eval()
            for scale in scales.values():
                scale.value.fill_(1.0)
            self._calibration_ready = True
            for scale in scales.values():
                scale.observer = _Moments()
                for batch in batches:
                    self(batch.clone().to(device))
                scale.value.fill_(scale.observer.factor(scale.name))
                scale.observer = None
            self._factor_values(self.state_dict())
        except Exception:
            for key, scale in scales.items():
                scale.value.copy_(previous[key])
                scale.observer = None
            self._calibration_ready = ready
            raise
        finally:
            self.train(mode)
