"""SphereNet radial, circular and spherical bases with stable derivatives near zero."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..contracts import positive_float, positive_int
from ..spherical_basis import spherical_bessel, spherical_bessel_roots


class Envelope(nn.Module):
    """DIG-style smooth polynomial cutoff ``u(x)`` with the ``1/x`` factor."""

    def __init__(self, exponent: int) -> None:
        super().__init__()
        if isinstance(exponent, bool) or not isinstance(exponent, int) or exponent < 1:
            raise ValueError("envelope exponent must be a positive integer")
        self.p = exponent + 1
        self.a = -(self.p + 1) * (self.p + 2) / 2
        self.b = self.p * (self.p + 2)
        self.c = -self.p * (self.p + 1) / 2

    def forward(self, scaled: Tensor) -> Tensor:
        """Return ``1/x + a*x^(p-1) + b*x^p + c*x^(p+1)`` for ``x`` in (0, 1]."""

        x_pow_p0 = scaled.pow(self.p - 1)
        x_pow_p1 = x_pow_p0 * scaled
        x_pow_p2 = x_pow_p1 * scaled
        return 1.0 / scaled + self.a * x_pow_p0 + self.b * x_pow_p1 + self.c * x_pow_p2


class RadialBasis(nn.Module):
    """``Psi(d)``: trainable sine expansion with the polynomial cutoff."""

    def __init__(
        self,
        num_radial: int,
        *,
        cutoff: float,
        envelope_exponent: int = 5,
    ) -> None:
        super().__init__()
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        self.envelope = Envelope(envelope_exponent)
        self.freq = nn.Parameter(torch.empty(num_radial))
        self.reset_parameters()

    @property
    def output_dim(self) -> int:
        return self.num_radial

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.freq.copy_(
                torch.arange(1, self.num_radial + 1, dtype=self.freq.dtype) * math.pi
            )

    def forward(self, distances: Tensor) -> Tensor:
        """Expand ``[Q]`` distances to ``[Q, N]``."""

        _validate_vector(distances, "distances")
        scaled = distances.unsqueeze(-1) / self.cutoff
        frequency = self.freq.to(dtype=distances.dtype)
        return self.envelope(scaled) * torch.sin(frequency * scaled)


class CircularBasis(nn.Module):
    """``Psi(d, theta)``: Bessel ``j_l`` times the real harmonic ``Y_l0``."""

    def __init__(
        self,
        num_spherical: int,
        num_radial: int,
        *,
        cutoff: float,
    ) -> None:
        super().__init__()
        positive_int(num_spherical, "num_spherical")
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        roots, normalizers = spherical_bessel_roots(num_spherical, num_radial)
        self.register_buffer("roots", roots.clone())
        self.register_buffer("normalizers", normalizers.clone())
        self._normalizers = _harmonic_normalizers(num_spherical)

    @property
    def output_dim(self) -> int:
        return self.num_spherical * self.num_radial

    def forward(self, distances: Tensor, cos_theta: Tensor) -> Tensor:
        """Return ``[Q, L*N]`` with columns ordered ``(l, n)`` l-major."""

        _validate_vector(distances, "distances")
        _validate_vector(cos_theta, "cos_theta")
        if cos_theta.shape != distances.shape:
            raise ValueError("distances and cos_theta must share the [Q] shape")
        if cos_theta.device != distances.device:
            raise ValueError("distances and cos_theta must share a device")
        scaled = distances.unsqueeze(-1) / self.cutoff
        legendre = _associated_legendre_table(cos_theta, self.num_spherical - 1)
        blocks: list[Tensor] = []
        for order in range(self.num_spherical):
            args = scaled * self.roots[order]
            radial = self.normalizers[order] * spherical_bessel(order, args)
            angular = self._normalizers[(order, 0)] * legendre[order][0]
            blocks.append(radial * angular.unsqueeze(-1))
        return torch.cat(blocks, dim=-1)


class TorsionBasis(nn.Module):
    """``Psi(d, theta, phi)``: every real harmonic paired with same-degree Bessel.

    Column order is paper ``(l, m, n)``: for ``l = 0..L-1``, ``m = -l..+l``,
    ``n = 0..N-1``. The DIG checkpoint layout is selected by supplying ``dig_angle``.
    """

    def __init__(
        self,
        num_spherical: int,
        num_radial: int,
        *,
        cutoff: float,
    ) -> None:
        super().__init__()
        positive_int(num_spherical, "num_spherical")
        positive_int(num_radial, "num_radial")
        positive_float(cutoff, "cutoff")
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.cutoff = float(cutoff)
        roots, normalizers = spherical_bessel_roots(num_spherical, num_radial)
        self.register_buffer("roots", roots.clone())
        self.register_buffer("normalizers", normalizers.clone())
        self._normalizers = _harmonic_normalizers(num_spherical)

    @property
    def output_dim(self) -> int:
        return self.num_spherical * self.num_spherical * self.num_radial

    def forward(
        self,
        distances: Tensor,
        cos_theta: Tensor,
        phi: Tensor,
        *,
        dig_angle: Tensor | None = None,
    ) -> Tensor:
        """Return ``[Q, L^2*N]`` with columns ordered ``(l, m, n)``."""

        _validate_vector(distances, "distances")
        _validate_vector(cos_theta, "cos_theta")
        _validate_vector(phi, "phi")
        if not (cos_theta.shape == phi.shape == distances.shape):
            raise ValueError("distances, cos_theta and phi must share the [Q] shape")
        if not (phi.device == distances.device == cos_theta.device):
            raise ValueError("distances, cos_theta and phi must share a device")
        scaled = distances.unsqueeze(-1) / self.cutoff
        sine = None if dig_angle is None else dig_angle.sin()
        legendre = _associated_legendre_table(cos_theta, self.num_spherical - 1, sine)
        radial = [
            self.normalizers[order]
            * spherical_bessel(order, scaled * self.roots[order])
            for order in range(self.num_spherical)
        ]
        blocks: list[Tensor] = []
        for order in range(self.num_spherical):
            indices = range(-order, order + 1)
            if dig_angle is not None:
                # DIG indexes a Python list by signed m, then reshapes it into an L x L grid.
                indices = (*range(order + 1), *range(-order, 0))
            for m in indices:
                angular = _harmonic_value(order, m, legendre, phi, self._normalizers)
                degree = (
                    order if dig_angle is None else len(blocks) % self.num_spherical
                )
                blocks.append(radial[degree] * angular.unsqueeze(-1))
        return torch.cat(blocks, dim=-1)


def _harmonic_value(
    order: int,
    m: int,
    legendre_table: list[list[Tensor]],
    phi: Tensor,
    normalizers: dict[tuple[int, int], float],
) -> Tensor:
    absolute = abs(m)
    angular = normalizers[(order, m)] * legendre_table[order][absolute]
    if m == 0:
        return angular
    if m > 0:
        return angular * torch.cos(absolute * phi)
    return angular * torch.sin(absolute * phi)


def _harmonic_normalizers(
    num_spherical: int,
) -> dict[tuple[int, int], float]:
    normalizers: dict[tuple[int, int], float] = {}
    for order in range(num_spherical):
        for m in range(-order, order + 1):
            absolute = abs(m)
            factor = (
                (2 * order + 1)
                * math.factorial(order - absolute)
                / (4 * math.pi * math.factorial(order + absolute))
            )
            base = math.sqrt(factor)
            normalizers[(order, m)] = base * math.sqrt(2.0) if m != 0 else base
    return normalizers


def _associated_legendre_table(
    cos_theta: Tensor, max_degree: int, sin_theta: Tensor | None = None
) -> list[list[Tensor]]:
    """Legendre/associated-Legendre values ``P_l^m(cos_theta)`` with phase.

    Returns ``table[l][m]`` for ``0 <= m <= l <= max_degree`` including the
    Condon-Shortley factor ``(-1)^m``.
    """

    if sin_theta is None:
        sin_theta = torch.sqrt(torch.clamp(1 - cos_theta.square(), min=0.0))
    table: list[list[Tensor]] = [[None] * (l + 1) for l in range(max_degree + 1)]
    table[0][0] = torch.ones_like(cos_theta)
    for m in range(1, max_degree + 1):
        table[m][m] = -(2 * m - 1) * sin_theta * table[m - 1][m - 1]
    for m in range(max_degree):
        if m + 1 <= max_degree:
            table[m + 1][m] = (2 * m + 1) * cos_theta * table[m][m]
    for m in range(max_degree + 1):
        for l in range(m + 2, max_degree + 1):
            table[l][m] = (
                (2 * l - 1) * cos_theta * table[l - 1][m]
                - (l + m - 1) * table[l - 2][m]
            ) / (l - m)
    return table


def _validate_vector(values: Tensor, name: str) -> None:
    if (
        not isinstance(values, Tensor)
        or values.ndim != 1
        or not torch.is_floating_point(values)
    ):
        raise ValueError(f"{name} must have shape [Q] and be a floating tensor")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")


__all__ = [
    "CircularBasis",
    "Envelope",
    "RadialBasis",
    "TorsionBasis",
]
