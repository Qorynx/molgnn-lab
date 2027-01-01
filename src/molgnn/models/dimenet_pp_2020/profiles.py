"""TensorFlow DimeNet++ U0 configuration."""

from ..dimenet_2020.profiles import release_profile
from .release import ReleaseDimeNetPP

DIMENET_PP_PROFILE = release_profile(ReleaseDimeNetPP, plus=True)
