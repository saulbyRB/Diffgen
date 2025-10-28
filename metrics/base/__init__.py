# diffgen/metrics/base/__init__.py
from .BaseMetric import BaseMetric
from .ImagePathDataset import ImagePathDataset

"""
https://arxiv.org/pdf/1705.07057
"""

__all__ = [
    "BaseMetric",
    "ImagePathDataset",
]