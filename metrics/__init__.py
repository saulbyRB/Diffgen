# diffgen/metrics/__init__.py

"""
See https://arxiv.org/abs/1706.08500 for more details on the metrics.

All code adapted and simplified from Simplified from
https://github.com/mseitzer/pytorch-fid/blob/master/src/pytorch_fid/fid_score.py
"""

from .bpd import BPD
from .fid import FID
from .inception_score import IS

__all__ = ['BPD', 'FID', 'IS']