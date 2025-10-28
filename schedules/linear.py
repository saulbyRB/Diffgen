# diffgen/schedules/linear.py

from .base.BaseSchedule import BaseSchedule

"""
Linear noise schedule for diffusion models.

Reference:
----------
    Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models.
    https://arxiv.org/pdf/2006.11239.pdf
"""

import torch

class LinearSchedule(BaseSchedule):
    """
    Linear noise schedule for diffusion models.

    This class implements a linear noise schedule where the noise level β_t
    increases linearly from a starting value (β_start) to an ending value (β_end)
    across T timesteps.

    Mathematically:
    --------------
        β_t = β_start + (t / (T - 1)) * (β_end - β_start)

    Attributes:
    -----------
        beta_start (float): Initial noise value β_start.
        beta_end (float): Final noise value β_end.
        timesteps (int): Total number of discrete timesteps T.
    """

    def __init__(self, beta_start: float = 0.0001, beta_end: float = 0.02, timesteps: int = 1000):
        """
        Initialize the linear noise scheduler.

        Args:
            beta_start (float): Starting noise level (β_start).
            beta_end (float): Ending noise level (β_end).
            timesteps (int): Total number of timesteps T.
        """
        self.beta_start = beta_start
        self.beta_end = beta_end
        
        # Call the parent class constructor
        super().__init__(timesteps)
    
    def _initialize(self):
        """
        Initialize the linear beta, alpha, and baralpha schedules.
        """
        # Compute the beta schedule
        self.betas = torch.linspace(self.beta_start, self.beta_end, self.timesteps)
        self.alphas = 1 - self.betas
        self.baralphas = torch.cumprod(self.alphas, dim=0)  # Cumulative product
    
    def get_config(self):
        """
        Get the configuration of the linear schedule.

        Returns:
            dict: Configuration dictionary containing beta_start, beta_end, and timesteps.
        """
        return {
            'schedule_type': 'linear',
            'beta_start': self.beta_start,
            'beta_end': self.beta_end,
            'timesteps': self.timesteps
        }