# diffgen/samplers/correctors/annealed_langevin.py

import torch
from ..base.BaseCorrector import BaseCorrector

class ALangevin(BaseCorrector):
    """
    Annealed Langevin dynamics corrector for score-based generative models.

    This variant of Langevin correction adapts the step size dynamically based on
    the current noise level (sigma) of the diffusion process, allowing more aggressive
    steps when the data is noisier and finer adjustments as noise decreases.

    Args:
        diffusion_model (DiffusionProcess): The diffusion process providing noise levels at time `t`.
        score_model (callable): A model that estimates the score (gradient of log-probability).
        snr (float, optional): Signal-to-noise ratio used to compute the step size. Defaults to 0.16.
    """
    def __init__(self, diffusion_model, score_model, snr: float = 0.16):
        super().__init__(diffusion_model, score_model, snr)

    def update_fn(self, x, t, y=None):
        """
        Applies a single annealed Langevin correction step to the sample `x`.

        Args:
            x (Tensor): Current sample tensor of shape (B, C, H, W).
            t (Tensor or float): Current time step in the reverse diffusion process.
            y (optional): Optional conditional input such as labels.

        Returns:
            Tuple[Tensor, Tensor]:
                - x: Updated sample after applying the correction.
                - x_mean: Denoised sample before adding noise.
        """
        # Store original x to return as x_mean
        x_mean = x.clone()
        
        # Get score estimate
        score = self.score_model(x, t, y)
        
        # Generate random noise
        noise = torch.randn_like(x)
        
        # Compute the noise level (sigma_t) at time t
        sigma = self.diffusion_model.marginal_prob_std(t)  # shape: [batch_size]
        sigma = sigma.view(-1, 1, 1, 1)  # reshape for broadcasting
        
        # Scale the step size by the square of sigma for annealed dynamics
        # This ensures larger steps at higher noise levels and smaller steps at lower noise levels
        step_size = (self.snr * sigma) ** 2 * 2
        
        # Update x with the score gradient
        x = x + step_size * score
        
        # Add noise scaled according to step size (Langevin dynamics)
        x = x + torch.sqrt(2 * step_size) * noise
        
        return x, x_mean
