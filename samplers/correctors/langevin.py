# diffgen/samplers/correctors/langevin.py

import torch
from ..base.BaseCorrector import BaseCorrector

class Langevin(BaseCorrector):
    """
    Langevin dynamics corrector for score-based generative models.

    This corrector uses fixed-step Langevin dynamics to refine noisy samples
    by taking steps along the score function (gradient of the log probability)
    and injecting noise to encourage exploration.

    Args:
        diffusion_model (DiffusionProcess): The diffusion process defining the forward and reverse SDE.
        score_model (callable): A model that estimates the score (gradient of log-probability).
        snr (float, optional): Signal-to-noise ratio used to determine step size. Defaults to 0.16.
    """
    def __init__(self, diffusion_model, score_model, snr: float = 0.16):
        super().__init__(diffusion_model, score_model, snr)

    def update_fn(self, x, t, y=None):
        """
        Applies a single Langevin correction step to the current sample `x`.

        Args:
            x (Tensor): Current sample tensor of shape (B, C, H, W).
            t (Tensor or float): Current time step in the reverse diffusion process.
            y (optional): Optional conditional input such as labels.

        Returns:
            Tuple[Tensor, Tensor]:
                - x: Updated sample after applying the Langevin step.
                - x_mean: Denoised sample before adding noise (useful for analysis).
        """
        # Store original x to return as x_mean
        x_mean = x.clone()
        
        # Get score estimate
        score = self.score_model(x, t, y)
        
        # Generate random noise for Langevin dynamics
        noise = torch.randn_like(x)
        
        # Calculate gradient and noise norms per sample correctly
        batch_size = score.shape[0]
        score_flat = score.reshape(batch_size, -1)
        noise_flat = noise.reshape(batch_size, -1)
        
        grad_norm = torch.norm(score_flat, dim=1)
        noise_norm = torch.norm(noise_flat, dim=1)
        
        # Reshape norms for broadcasting
        grad_norm = grad_norm.view(batch_size, 1, 1, 1)
        noise_norm = noise_norm.view(batch_size, 1, 1, 1)
        
        # Prevent division by zero or very small values
        eps = 1e-8
        grad_norm = torch.maximum(grad_norm, torch.ones_like(grad_norm) * eps)
        
        # Calculate optimal step size based on SNR
        step_size = (self.snr * noise_norm / grad_norm) ** 2 * 2
        
        # Update x with the score gradient
        x = x + step_size * score
        
        # Add noise scaled according to step size (Langevin dynamics)
        x = x + torch.sqrt(2 * step_size) * noise
        
        return x, x_mean
