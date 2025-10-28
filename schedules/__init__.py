# diffgen/schedules/__init__.py
from .linear import LinearSchedule
from .cosine import CosineSchedule
from .sigmoid import SigmoidSchedule

""" 
https://arxiv.org/pdf/2404.14507
"""

__all__ = ['LinearSchedule', 'CosineSchedule', 'SigmoidSchedule']