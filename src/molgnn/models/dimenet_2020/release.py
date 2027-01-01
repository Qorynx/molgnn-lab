"""TensorFlow release variants of the DimeNet radial, angular and message blocks."""

import torch
from torch import Tensor

from .basis import RadialBesselBasis, SphericalBesselBasis
from .layers import EmbeddingBlock, InteractionBlock
from .model import DimeNet2020


def _inverse_envelope(scaled: Tensor, exponent: int) -> Tensor:
    if (scaled <= 0).any():
        raise ValueError("The source DimeNet envelope requires distinct positions")
    first = -(exponent + 1) * (exponent + 2) / 2
    middle = exponent * (exponent + 2)
    last = -exponent * (exponent + 1) / 2
    values = (
        scaled.reciprocal()
        + first * scaled.pow(exponent - 1)
        + middle * scaled.pow(exponent)
        + last * scaled.pow(exponent + 1)
    )
    return torch.where(scaled < 1, values, 0.0)


class ReleaseRadialBasis(RadialBesselBasis):
    def forward(self, distances: Tensor) -> Tensor:
        scaled = distances * (1.0 / self.cutoff)
        envelope = _inverse_envelope(scaled, self.envelope.envelope_p)
        return envelope[:, None] * torch.sin(self.frequencies * scaled[:, None])


class ReleaseSphericalBasis(SphericalBesselBasis):
    def forward_from_cosine(self, distances: Tensor, cosines: Tensor) -> Tensor:
        if (distances <= 0).any():
            raise ValueError("The source DimeNet SBF requires distinct positions")
        # The checkpoint uses a unit-domain Bessel normalization and divides the envelope by r/c.
        basis = super().forward_from_cosine(distances, cosines)
        return basis * (self.cutoff**1.5 / (distances / self.cutoff))[:, None]


class ReleaseEmbedding(EmbeddingBlock):
    radial_bias = True

    def forward(
        self, atomic_number: Tensor, rbf: Tensor, source: Tensor, target: Tensor
    ) -> Tensor:
        embeddings = self.atom_embedding(atomic_number)
        radial = self.activation(self.radial_projection(rbf))
        values = torch.cat((embeddings[target], embeddings[source], radial), dim=-1)
        return self.activation(self.message_projection(values))


class ReleaseInteraction(InteractionBlock):
    def _filtered_messages(
        self, messages: Tensor, rbf: Tensor, idx_kj: Tensor, idx_ji: Tensor
    ) -> Tensor:
        return (messages * self.radial_projection(rbf))[idx_kj]


class ReleaseDimeNet(DimeNet2020):
    radial_type = ReleaseRadialBasis
    spherical_type = ReleaseSphericalBasis
    embedding_type = ReleaseEmbedding
    interaction_type = ReleaseInteraction

    @staticmethod
    def _triplet_angle_cosines(
        pos: Tensor,
        edge_index: Tensor,
        edge_distances: Tensor,
        idx_kj: Tensor,
        idx_ji: Tensor,
    ) -> Tensor:
        source, target = edge_index
        origin = pos[target[idx_ji]]
        # The original implementation centers BOTH vectors at i.
        first = pos[source[idx_ji]] - origin
        second = pos[source[idx_kj]] - origin
        return torch.cos(
            torch.atan2(
                torch.linalg.cross(first, second).norm(dim=-1),
                (first * second).sum(dim=-1),
            )
        )
