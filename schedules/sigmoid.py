# diffgen/schedules/sigmoid.py

# diffgen/schedules/sigmoid.py

import torch
from .base.BaseSchedule import BaseSchedule

class SigmoidSchedule(BaseSchedule):
    """
    Sigmoid noise schedule for diffusion models.

    Implements the schedule based on a scaled and shifted sigmoid curve over
    timesteps, following the approach shown in Figure 8 of
    https://arxiv.org/abs/2212.11972.

    Suitable for high-resolution images, especially >64x64.
    """

    def __init__(self, timesteps: int = 1000, start: float = -3.0, end: float = 3.0, tau: float = 1.0):
        """
        Initialize the sigmoid noise schedule.

        Args:
            timesteps (int): Total number of diffusion timesteps.
            start (float): Start of sigmoid range.
            end (float): End of sigmoid range.
            tau (float): Controls the slope of the sigmoid (steepness).
        """
        self.start = start
        self.end = end
        self.tau = tau
        super().__init__(timesteps)

    def _initialize(self) -> torch.Tensor:
        """
        Compute the sigmoid-based beta schedule.
        """
        steps = self.timesteps + 1
        t = torch.linspace(0, self.timesteps, steps, dtype=torch.float32) / self.timesteps

        v_start = torch.tensor(self.start / self.tau).sigmoid()
        v_end = torch.tensor(self.end / self.tau).sigmoid()

        alphas_cumprod = (-((t * (self.end - self.start) + self.start) / self.tau).sigmoid() + v_end) / (v_end - v_start)
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, min=0.0, max=0.999)

        self.baralphas = alphas_cumprod[1:]
        self.betas = betas
        self.alphas = 1 - betas

    def get_config(self) -> dict:
        """
        Get the configuration of the sigmoid schedule.

        Returns:
            dict: Dictionary with schedule configuration.
        """
        return {
            'schedule_type': 'sigmoid',
            'timesteps': self.timesteps,
            'start': self.start,
            'end': self.end,
            'tau': self.tau
        }
