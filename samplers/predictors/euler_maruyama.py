# diffgen/samplers/predictors/EulerMaruyama.py

import torch
from torch import Tensor
from ..base.BasePredictor import BasePredictor

class EulerMaruyama(BasePredictor):
    def __init__(self, diffusion_model, score_model, probability_flow=False):
        super().__init__(diffusion_model, score_model, probability_flow)

    def update_fn(self, x, t, t_next, y=None):
        """
        Update step using Euler-Maruyama for arbitrary diffusion models.
        Args:
            x: Current sample
            t: Current timestep (scalar or tensor of shape (B,))
            t_next: Next timestep (scalar or tensor of shape (B,))
            y: Optional label tensor
        Returns:
            x_next, x_mean
        """
        dt = t_next - t  # dt can be non-uniform

        z = torch.randn_like(x)

        drift = self._drift_fn(x,t,y) * dt.view(-1, 1, 1, 1)
        diffusion = self._diffusion_fn(t).view(-1, 1, 1, 1)

        x_mean = x + drift
        x = x_mean + diffusion * torch.sqrt(torch.abs(dt)).view(-1, 1, 1, 1) * z

        return x, x_mean
    
"""def sample(self, x_init: Tensor, y: Tensor = None, return_trajectory: bool = True,
               t_start=0, t_end=1e-3, n_steps=1000) -> Tensor:

        Sample trajectory using the Euler-Maruyama predictor.

        Args:
            x_init: Initial tensor (B, C, H, W)
            y: Optional conditioning labels.
            return_trajectory: Whether to return full trajectory (True) or only final sample (False).
            t_start: Start time for sampling.
            t_end: End time for sampling.
            n_steps: Number of steps to discretize the time interval.
        
        Returns:
            Tensor: (B, C, H, W) if return_trajectory=False, otherwise (B, C, H, W, n_steps+1)

        device = x_init.device
        B = x_init.shape[0]

        times = torch.linspace(t_start, t_end, n_steps + 1, device=device)
        
        # Initialize storage if needed
        if return_trajectory:
            x_traj = torch.empty(*x_init.shape, n_steps + 1, device=device)
            x_traj[..., 0] = x_init
        else:
            x_cur = x_init

        # Sampling loop
        for i in range(n_steps):
            t = torch.ones(B, device=device) * times[i]
            t_next = torch.ones(B, device=device) * times[i + 1]

            if return_trajectory:
                x_cur = x_traj[..., i]

            x_next, _ = self.update_fn(x_cur, t, t_next, y)

            if return_trajectory:
                x_traj[..., i + 1] = x_next
            else:
                x_cur = x_next

        return x_traj if return_trajectory else x_cur
"""