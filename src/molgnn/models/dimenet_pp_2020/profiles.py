"""TensorFlow DimeNet++ U0 configuration."""

from torch import Tensor

from ..dimenet_2020.profiles import release_profile
from ..dimenet_2020.release import (
    ReleaseEmbedding,
    ReleaseRadialBasis,
    ReleaseSphericalBasis,
)
from .layers import InteractionPPBlock
from .model import DimeNetPlusPlus2020


class ReleasePPInteraction(InteractionPPBlock):
    def _project_triplets(
        self, messages: Tensor, radial: Tensor, idx_kj: Tensor, idx_ji: Tensor
    ) -> Tensor:
        return self.activation(self.down_projection(messages * radial))[idx_kj]


class ReleaseDimeNetPP(DimeNetPlusPlus2020):
    radial_type = ReleaseRadialBasis
    spherical_type = ReleaseSphericalBasis
    embedding_type = ReleaseEmbedding
    interaction_type = ReleasePPInteraction


DIMENET_PP_PROFILE = release_profile(ReleaseDimeNetPP, plus=True)
