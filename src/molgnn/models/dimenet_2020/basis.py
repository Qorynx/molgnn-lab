"""DimeNet Fourier–Bessel bases with differentiable small-distance expansions."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..contracts import positive_float, positive_int
from ..spherical_basis import spherical_bessel as _spherical_bessel
from ..spherical_basis import spherical_bessel_roots, zonal_harmonic
from .constants import DIMENET_CUTOFF, DIMENET_ENVELOPE_P

_SMALL_DISTANCE = 1e-4


class CutoffEnvelope(nn.Module):
    """The polynomial cutoff ``u(r / c)`` from DimeNet Equation (8).

    This is deliberately only the polynomial envelope.  In particular, it
    does not carry a hidden inverse-distance factor: Equation (7) already
    contains the radial ``1 / r`` term, whereas the spherical basis does not.
    """

    def __init__(self, envelope_p: int = DIMENET_ENVELOPE_P) -> None:
        super().__init__()
        positive_int(envelope_p, "envelope_p")
        self.envelope_p = envelope_p
        self._coefficient_p = (envelope_p + 1) * (envelope_p + 2) / 2
        self._coefficient_p1 = envelope_p * (envelope_p + 2)
        self._coefficient_p2 = envelope_p * (envelope_p + 1) / 2

    def forward(self, scaled_distances: Tensor) -> Tensor:
        """Return the smooth compact-support multiplier for ``r / c``."""

        if not isinstance(scaled_distances, Tensor) or not torch.is_floating_point(
            scaled_distances
        ):
            raise ValueError("scaled_distances must be a floating tensor")
        if not torch.isfinite(scaled_distances).all():
            raise ValueError("scaled_distances must contain only finite values")

        distance = scaled_distances
        polynomial = (
            1
            - self._coefficient_p * distance.pow(self.envelope_p)
            + self._coefficient_p1 * distance.pow(self.envelope_p + 1)
            - self._coefficient_p2 * distance.pow(self.envelope_p + 2)
        )
        return torch.where(distance < 1, polynomial, torch.zeros_like(polynomial))


class RadialBesselBasis(nn.Module):
    """DimeNet's enveloped radial Fourier--Bessel basis (Equation (7))."""

    def __init__(
        self,
        num_radial: int,
        *,
        cutoff: float = DIMENET_CUTOFF,
        envelope_p: int = DIMENET_ENVELOPE_P,
    ) -> None:
        super().__init__()
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        self.envelope = CutoffEnvelope(envelope_p)
        self.frequencies = nn.Parameter(torch.empty(num_radial))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the fine-tunable frequencies to the ``n*pi`` roots."""

        with torch.no_grad():
            self.frequencies.copy_(
                torch.arange(
                    1,
                    self.num_radial + 1,
                    device=self.frequencies.device,
                    dtype=self.frequencies.dtype,
                )
                * math.pi
            )

    def forward(self, distances: Tensor) -> Tensor:
        """Expand ``[E]`` distances to a ``[E, num_radial]`` basis tensor."""

        _validate_distances(distances, "distances")
        scaled = distances / self.cutoff
        frequencies = self.frequencies.to(dtype=distances.dtype)
        arguments = scaled.unsqueeze(-1) * frequencies
        small = distances.abs() < _SMALL_DISTANCE
        safe_distances = torch.where(small, torch.ones_like(distances), distances)
        regular = torch.sin(arguments) / safe_distances.unsqueeze(-1)

        # sin(k r / c) / r has a finite analytic limit at r = 0.  Retaining
        # the low-order series keeps the basis finite and differentiable for
        # direct callers even though valid radius edges never have zero length.
        limit = (frequencies / self.cutoff) * (
            1 - arguments.square() / 6 + arguments.pow(4) / 120
        )
        radial = torch.where(small.unsqueeze(-1), limit, regular)
        return math.sqrt(2 / self.cutoff) * self.envelope(scaled).unsqueeze(-1) * radial


class SphericalBesselBasis(nn.Module):
    """The joint spherical Fourier--Bessel basis from DimeNet Equation (6)."""

    def __init__(
        self,
        num_spherical: int,
        num_radial: int,
        *,
        cutoff: float = DIMENET_CUTOFF,
        envelope_p: int = DIMENET_ENVELOPE_P,
    ) -> None:
        super().__init__()
        positive_int(num_spherical, "num_spherical")
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        self.envelope = CutoffEnvelope(envelope_p)

        roots, normalizers = spherical_bessel_roots(
            num_spherical, num_radial, self.cutoff
        )
        self.register_buffer("roots", roots.clone())
        self.register_buffer("normalizers", normalizers.clone())

    @property
    def output_dim(self) -> int:
        """Return the flattened ``l``-by-``n`` basis width."""

        return self.num_spherical * self.num_radial

    def forward(self, distances: Tensor, angles: Tensor) -> Tensor:
        """Return ``[Q, num_spherical * num_radial]`` joint features.

        ``distances`` must already correspond to incoming ``k -> j`` edges and
        ``angles`` to the matching ``k -> j -> i`` triplets.  Keeping that
        indexing outside the basis module makes the two DimeNet distance
        branches explicit in the model's interaction call.
        """

        _validate_distances(distances, "distances")
        if (
            not isinstance(angles, Tensor)
            or angles.ndim != 1
            or not torch.is_floating_point(angles)
        ):
            raise ValueError("angles must have shape [Q] and be a floating tensor")
        if angles.shape != distances.shape:
            raise ValueError("distances and angles must have the same shape")
        if angles.device != distances.device:
            raise ValueError("distances and angles must share a device")
        if not torch.isfinite(angles).all():
            raise ValueError("angles must contain only finite values")

        return self.forward_from_cosine(distances, torch.cos(angles))

    def forward_from_cosine(self, distances: Tensor, cosines: Tensor) -> Tensor:
        """Evaluate the same ``m=0`` basis directly from ``cos(angle)``.

        Real spherical harmonics with ``m=0`` are Legendre polynomials of the
        angle cosine.  This form is exactly equivalent to :meth:`forward` for
        valid angles, while avoiding an unnecessary inverse-angle operation in
        coordinate-gradient paths, including legal collinear triplets.
        """

        _validate_distances(distances, "distances")
        if (
            not isinstance(cosines, Tensor)
            or cosines.ndim != 1
            or not torch.is_floating_point(cosines)
        ):
            raise ValueError("cosines must have shape [Q] and be a floating tensor")
        if cosines.shape != distances.shape:
            raise ValueError("distances and cosines must have the same shape")
        if cosines.device != distances.device:
            raise ValueError("distances and cosines must share a device")
        if not torch.isfinite(cosines).all():
            raise ValueError("cosines must contain only finite values")

        scaled = distances / self.cutoff
        envelope = self.envelope(scaled).unsqueeze(-1)
        blocks: list[Tensor] = []
        for order in range(self.num_spherical):
            roots = self.roots[order].to(dtype=distances.dtype)
            arguments = scaled.unsqueeze(-1) * roots
            radial = _spherical_bessel(order, arguments)
            normalizer = self.normalizers[order].to(dtype=distances.dtype)
            angular = zonal_harmonic(order, cosines).unsqueeze(-1)
            blocks.append(envelope * normalizer * radial * angular)
        return torch.cat(blocks, dim=-1)


def _validate_distances(distances: Tensor, name: str) -> None:
    if (
        not isinstance(distances, Tensor)
        or distances.ndim != 1
        or not torch.is_floating_point(distances)
    ):
        raise ValueError(f"{name} must have shape [Q] and be a floating tensor")
    if not torch.isfinite(distances).all():
        raise ValueError(f"{name} must contain only finite values")
    if distances.numel() and torch.any(distances < 0):
        raise ValueError(f"{name} must be non-negative")


__all__ = ["CutoffEnvelope", "RadialBesselBasis", "SphericalBesselBasis"]
