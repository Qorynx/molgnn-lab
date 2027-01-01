"""MXMNet-local radial and spherical basis functions.

The author code uses DimeNet's inverse-distance polynomial envelope, but its
normalization and call sites differ from this project's DimeNet profile.  The
construction is therefore kept local while the forward path remains pure
PyTorch and differentiable with respect to coordinates.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..contracts import positive_float, positive_int
from ..spherical_basis import spherical_bessel, spherical_bessel_roots, zonal_harmonic


class MXMNetEnvelope(nn.Module):
    """Inverse-distance polynomial cutoff used by the official MXMNet code."""

    def __init__(self, exponent: int) -> None:
        super().__init__()
        positive_int(exponent, "exponent")
        self.exponent = exponent
        self.a = -(exponent + 1) * (exponent + 2) / 2
        self.b = exponent * (exponent + 2)
        self.c = -exponent * (exponent + 1) / 2

    def forward(self, scaled_distances: Tensor) -> Tensor:
        _validate_positive_distances(scaled_distances, "scaled_distances")
        p = self.exponent
        x_p = scaled_distances.pow(p)
        x_p1 = x_p * scaled_distances
        values = (
            scaled_distances.reciprocal()
            + self.a * x_p
            + self.b * x_p1
            + self.c * x_p1 * scaled_distances
        )
        return torch.where(scaled_distances < 1, values, torch.zeros_like(values))


class MXMNetRadialBasis(nn.Module):
    """Trainable sine basis multiplied by MXMNet's cutoff envelope."""

    def __init__(self, num_radial: int, cutoff: float, exponent: int) -> None:
        super().__init__()
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        self.envelope = MXMNetEnvelope(exponent)
        self.frequencies = nn.Parameter(torch.empty(num_radial))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.frequencies.copy_(
                torch.arange(
                    1,
                    self.num_radial + 1,
                    dtype=self.frequencies.dtype,
                    device=self.frequencies.device,
                )
                * math.pi
            )

    def forward(self, distances: Tensor) -> Tensor:
        _validate_positive_distances(distances, "distances")
        scaled = distances / self.cutoff
        frequencies = self.frequencies.to(dtype=distances.dtype)
        return self.envelope(scaled).unsqueeze(-1) * torch.sin(
            scaled.unsqueeze(-1) * frequencies
        )


class MXMNetSphericalBasis(nn.Module):
    """Normalized spherical-Bessel/real-harmonic basis from the source."""

    def __init__(
        self,
        num_spherical: int,
        num_radial: int,
        cutoff: float,
        exponent: int,
    ) -> None:
        super().__init__()
        positive_int(num_spherical, "num_spherical")
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        self.envelope = MXMNetEnvelope(exponent)
        roots, normalizers = spherical_bessel_roots(num_spherical, num_radial)
        self.register_buffer("roots", roots.clone())
        self.register_buffer("normalizers", normalizers.clone())

    @property
    def output_dim(self) -> int:
        return self.num_spherical * self.num_radial

    def forward_from_cosine(self, distances: Tensor, cosines: Tensor) -> Tensor:
        _validate_positive_distances(distances, "distances")
        if (
            not isinstance(cosines, Tensor)
            or cosines.shape != distances.shape
            or not torch.is_floating_point(cosines)
        ):
            raise ValueError("cosines must be a floating tensor matching distances")
        if cosines.device != distances.device or not bool(
            torch.isfinite(cosines).all()
        ):
            raise ValueError("cosines must be finite and share the distance device")

        scaled = distances / self.cutoff
        envelope = self.envelope(scaled).unsqueeze(-1)
        blocks: list[Tensor] = []
        for order in range(self.num_spherical):
            roots = self.roots[order].to(dtype=distances.dtype)
            radial = spherical_bessel(
                order, scaled.unsqueeze(-1) * roots, promote_half=False
            )
            normalizer = self.normalizers[order].to(dtype=distances.dtype)
            angular = zonal_harmonic(order, cosines).unsqueeze(-1)
            blocks.append(envelope * normalizer * radial * angular)
        return torch.cat(blocks, dim=-1)


def _validate_positive_distances(values: Tensor, name: str) -> None:
    if (
        not isinstance(values, Tensor)
        or values.ndim != 1
        or not torch.is_floating_point(values)
    ):
        raise ValueError(f"{name} must have shape [Q] and be floating")
    if not bool(torch.isfinite(values).all()) or bool((values <= 0).any()):
        raise ValueError(f"{name} must contain only finite positive values")


__all__ = ["MXMNetEnvelope", "MXMNetRadialBasis", "MXMNetSphericalBasis"]
