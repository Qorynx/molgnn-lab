"""HiGNN 2023 architecture package."""

from .data import HiGNNData
from .model import FeatureAttention, HiGNN, NTNConv

__all__ = ["FeatureAttention", "HiGNN", "HiGNNData", "NTNConv"]
