# diffgen/diffusion/__init__.py

"""
See the appendix B of the paper:

"Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, Ben Poole
Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021"

for a detailed explanation of the SDEs.

The paper is available at: https://arxiv.org/pdf/2011.13456
"""

from .gaussian.vp import VP
from .gaussian.sub_vp import SubVP
from .gaussian.ve import VE

__all__ = [
    "VP",
    "SubVP",
    "VE",
]