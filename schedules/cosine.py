# diffgen/schedules/cosine.py

import torch
from numpy import pi

from .base.BaseSchedule import BaseSchedule

class CosineSchedule(BaseSchedule):
    """
    Cosine noise schedule for diffusion models.

    This schedule uses a cosine-based decay for the noise level, defined via the
    cumulative alpha bar (ᾱ_t). It provides a smoother, non-linear transition
    in noise levels compared to a linear schedule.

    References:
    ----------
        Nichol, A. Q., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models.
        https://arxiv.org/pdf/2102.09672.pdf
        
        https://openreview.net/forum?id=-NEXDKk8gZ
    """

    def __init__(self, timesteps: int = 1000, s: float = 0.008):
        """
        Initialize the cosine noise schedule.

        Args:
            timesteps (int): Total number of diffusion timesteps T.
            s (float): Small value to prevent singularities.
        """
        self.s = s
        
        super().__init__(timesteps)

    def _initialize(self):
        """
        Initialize the cosine beta, alpha, and baralpha schedules.
        """
        steps = self.timesteps + 1
        linspace_timesteps = torch.linspace(0, self.timesteps, steps, dtype=torch.float32) / self.timesteps
        alphas_cumprod = torch.cos((linspace_timesteps + self.s) / (1 + self.s) * pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.betas = torch.clamp(betas, min=0, max=0.999)
        self.alphas = 1 - self.betas
        self.baralphas = torch.cumprod(self.alphas, dim=0)

    def get_config(self):
        """
        Get the configuration of the cosine schedule as a dictionary.

        Returns:
            dict: A dictionary containing the configuration of the schedule.
        """
        return {
            'schedule_type': 'cosine',
            'timesteps': self.timesteps,
            's': self.s
        }    
