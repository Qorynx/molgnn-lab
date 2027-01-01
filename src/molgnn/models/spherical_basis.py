"""Spherical Bessel functions and zonal harmonics for molecular message passing."""

import math
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=16)
def spherical_bessel_roots(
    num_spherical: int, num_radial: int, cutoff: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Cache roots and normalizers. Clone both tensors before registering buffers."""
    try:
        import numpy as np
        from scipy.optimize import brentq
        from scipy.special import spherical_jn
    except ImportError as exc:
        raise RuntimeError(
            "Constructing a spherical Bessel basis requires SciPy"
        ) from exc

    roots = np.empty((num_spherical, num_radial), dtype=np.float64)
    normalizers = np.empty_like(roots)
    roots[0] = np.arange(1, num_radial + 1, dtype=np.float64) * math.pi

    for order in range(num_spherical):
        if order:
            # Start past the asymptotic last root and expand if a sign change is missed.
            upper = (num_radial + order / 2 + 2) * math.pi
            found = []
            while len(found) < num_radial:
                grid = np.linspace(1e-7, upper, max(1024, math.ceil(upper * 64)))
                values = spherical_jn(order, grid)
                changes = np.flatnonzero(values[:-1] * values[1:] < 0)
                found = []
                for index in changes:
                    root = brentq(
                        lambda x, degree=order: spherical_jn(degree, x),
                        grid[index],
                        grid[index + 1],
                    )
                    if not found or abs(root - found[-1]) > 1e-8:
                        found.append(root)
                    if len(found) == num_radial:
                        break
                upper *= 2
            roots[order] = found

        next_order = spherical_jn(order + 1, roots[order])
        normalizers[order] = np.sqrt(2.0 / (cutoff**3 * np.square(next_order)))

    return torch.from_numpy(roots.astype(np.float32)), torch.from_numpy(
        normalizers.astype(np.float32)
    )


def spherical_bessel(
    order: int, values: Tensor, *, promote_half: bool = True
) -> Tensor:
    """Evaluate j_l using a series near zero and Miller's downward recurrence elsewhere."""
    if not values.numel():
        return values

    small = values.abs() < 0.5
    denominator = math.prod(range(2 * order + 1, 0, -2))
    term = values.pow(order) / float(denominator)
    series = term
    squared = values.square()
    for index in range(1, 12):
        term = term * (-squared / (2 * index * (2 * order + 2 * index + 1)))
        series = series + term

    promote = values.dtype == torch.float32 or (
        promote_half and values.dtype == torch.float16
    )
    arguments = values.double() if promote else values
    safe = torch.where(small, torch.ones_like(arguments), arguments)
    max_argument = int(torch.ceil(safe.detach().abs().max()).item())
    start_order = max(order, max_argument) + 32
    following = torch.zeros_like(safe)
    current = torch.ones_like(safe)
    for degree in range(start_order, 0, -1):
        previous = (2 * degree + 1) * current / safe - following
        if degree - 1 == order:
            selected = previous
        following, current = current, previous

    regular = selected * (torch.sin(safe) / safe) / current
    return torch.where(small, series, regular.to(values.dtype))


def zonal_harmonic(order: int, cosine: Tensor) -> Tensor:
    """Evaluate the real ``Y_l^0`` spherical harmonic using Legendre recursion."""

    if order == 0:
        legendre = torch.ones_like(cosine)
    elif order == 1:
        legendre = cosine
    else:
        previous = torch.ones_like(cosine)
        current = cosine
        for degree in range(2, order + 1):
            following = (
                (2 * degree - 1) * cosine * current - (degree - 1) * previous
            ) / degree
            previous, current = current, following
        legendre = current
    return math.sqrt((2 * order + 1) / (4 * math.pi)) * legendre
