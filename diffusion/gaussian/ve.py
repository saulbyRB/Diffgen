# diffgen/diffusion/ve.py

import torch
from typing import Callable
from numpy import pi

from ..base import GaussianDiffusion

class VE(GaussianDiffusion):
    """
    Implements the Variance Exploding (VE) SDE with Brownian motion:
        dx = σ^t * dw
    where σ(t) increases over time, causing the variance to explode.
    """

    def __init__(self, sigma: float = 25.0, device: str = 'cuda'):
        """
        Initialize the VE diffusion process.

        Args:
            sigma (float): noise scale.
            device (str): Device for computation (e.g. 'cuda' or 'cpu').
        """
        self.sigma = sigma
        self.device = device

        super().__init__(
            drift_coefficient=self.drift_coeff, # Drift is zero for VE
            diffusion_coefficient=self.diffusion_coeff,
            backward_drift=self.backward_drift,
            backward_diffusion=self.diffusion_coeff # Same as forward
        )

    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute the time-dependent noise scale σ(t) for the Variance Exploding (VE) SDE.

        This uses the analytical form:
            σ(t) = sqrt((σ_ratio^(2t) - 1) / (2 * log(σ_ratio)))

        where:
            - σ_ratio = σ_max / σ_min
            - t is a normalized time in [0, 1]
            - σ_min and σ_max define the bounds of the noise scale
            - log(σ_ratio) ensures proper scaling over time

        Args:
            t (torch.Tensor): A tensor of shape (B,) or scalar in [0, 1] representing time steps.

        Returns:
            torch.Tensor: The standard deviation σ(t) at time t, used in diffusion and marginal distributions.
        """
        log_sigma = torch.log(torch.tensor(self.sigma, device=t.device))  # log(σ)
        return torch.sqrt((self.sigma ** (2 * t) - 1.0) / (2.0 * log_sigma))

    def mu_t(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Mean function μ(t) = x₀ for VE SDE.

        Args:
            x_0 (Tensor): Clean input.
            t (Tensor): Time steps.

        Returns:
            Tensor: μ(t) values (same as x₀).
        """
        return x_0
    
    def drift_coeff(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Returns VE drift is coefficient (0)
        
        Args:
            x_t (Tensor): Noisy sample at time t (B, C, H, W)
            t (Tensor): Time tensor (B,) in [0, 1]
        
        Returns:
            Tensor: Drift coefficient at t, shape (B,) or scalar.
        """
        return 0.0

    def diffusion_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """
        Returns VE diffusion coefficient (σ^t).

        Args:
            t (Tensor): Time steps, shape (B,) or scalar tensor.

        Returns:
            Tensor: Diffusion coefficient at t, shape (B,) or scalar.
        """
        return self.sigma ** t  # σ^t

    def backward_drift(self, x_t: torch.Tensor, t: torch.Tensor,
                score_model: Callable, y: torch.Tensor = None) -> torch.Tensor:
        """
        Compute the reverse-time drift term for the VE SDE:
            driftᵇ(x_t, t) = -diffusion(t)^2 * score_model(x_t, t)

        Args:
            x_t (Tensor): Noisy sample at time t (B, C, H, W)
            t (Tensor): Time tensor (B,) in [0, 1]
            y (Tensor, optional): The label tensor for conditioning.

        Returns:
            Tensor: Reverse drift at x_t and time t
        """
        # Estimate the score from the score model, conditionally or unconditionally
        score = score_model(x_t, t, y)

        # Compute diffusion coefficient (returns (B,) or scalar)
        diffusion = self.diffusion_coeff(t).view(-1, 1, 1, 1)

        # Return drift: diffusion² * score
        return -diffusion ** 2 * score

    def marginal_prob_std(self, t: torch.Tensor) -> torch.Tensor:
        """
        Computes the standard deviation of the marginal distribution q(x_t | x_0) for VE.
        """
        return self.sigma_t(t)
    
    def prior_logp(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability under the VE prior:
            p(z) = N(0, σ^2 I)
        So:
            log p(z) = -0.5 * (||z||^2 / σ^2 + d * log(2πσ^2))

        Args:
            z (Tensor): Latent tensor (B, C, H, W)

        Returns:
            Tensor: Log probability for each sample (B,)
        """
        d = torch.tensor(z[0].numel(), device=z.device, dtype=z.dtype)  # C * H * W

        norm_term = torch.sum(z ** 2, dim=(1, 2, 3)) / (self.sigma ** 2)
        log_det = d * torch.log(torch.tensor(2 * pi * self.sigma ** 2, device=z.device, dtype=z.dtype))

        return -0.5 * (norm_term + log_det)


    def get_config(self) -> dict:
        """
        Returns the configuration of the VE diffusion process.

        Returns:
            dict: Configuration dictionary with VE initialization parameters.
        """
        return {
            "sigma": self.sigma,
        }
