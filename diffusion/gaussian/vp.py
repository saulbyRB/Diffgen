# diffgen/diffusion/vp.py

from typing import Callable
import torch

from ..base import GaussianDiffusion
from ...schedules import CosineSchedule


class VP(GaussianDiffusion):
    """
    Implements the Variance Preserving (VP) SDE for the Ornstein-Uhlenbeck process:
        dx = -0.5 * beta(t) * x * dt + sqrt(beta(t)) * dw
        
    Supports different beta schedules for controlling the noise progression.
    """

    def __init__(self, schedule=None, device: str = 'cuda'):
        """
        Initialize the VP diffusion process.
        
        Args:
            schedule: `Schedule` object for beta progression (if None, uses default cosine)
            device (str): Device for computation (e.g. 'cuda' or 'cpu').
        """
        self.device = device
        self.schedule = schedule or CosineSchedule()
        
        # Precompute and store discrete timestep values for efficiency
        self.betas = self.schedule.get_betas().to(device)
        self.alphas = self.schedule.get_alphas().to(device)
        self.baralphas = self.schedule.get_baralphas().to(device)
        
        # For convenience in later calculations, precompute:
        self.sqrt_betas = torch.sqrt(self.betas)
        self.sqrt_baralphas = torch.sqrt(self.baralphas)
        self.sqrt_one_minus_baralphas = torch.sqrt(1 - self.baralphas)

        super().__init__(
            drift_coefficient=self.drift_coeff,
            diffusion_coefficient=self.diffusion_coeff,
            backward_drift=self.backward_drift,
            backward_diffusion=self.diffusion_coeff # Same as forward
        )

    def beta_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Beta schedule value at time t (continuous time).
        
        Args:
            t (Tensor): Time values in [0, 1].

        Returns:
            Tensor: beta(t)
        """
        # Convert continuous t to indices in the discrete schedule
        t_idx = (t * (self.schedule.timesteps - 1)).long()
        
        # For batch inputs, handle each t separately
        if t.dim() > 0:
            return self.betas[t_idx]
        else:
            return self.betas[t_idx.item()]

    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        σ(t) = sqrt(1 - ᾱ(t))
        
        Args:
            t (Tensor): Time values in [0, 1].

        Returns:
            Tensor: Standard deviation at time t
        """
        t_idx = (t * (self.schedule.timesteps - 1)).long()
        
        if t.dim() > 0:
            return self.sqrt_one_minus_baralphas[t_idx]
        else:
            return self.sqrt_one_minus_baralphas[t_idx.item()]

    def mu_t(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        μ(t) = sqrt(ᾱ(t)) * x₀
        
        Args:
            x_0 (Tensor): Original data.
            t (Tensor): Time values in [0, 1].

        Returns:
            Tensor: Mean of x(t)
        """
        t_idx = (t * (self.schedule.timesteps - 1)).long()
        
        if t.dim() > 0:
            sqrt_baralphas = self.sqrt_baralphas[t_idx].view(-1, 1, 1, 1)
        else:
            sqrt_baralphas = self.sqrt_baralphas[t_idx.item()].view(1, 1, 1, 1)
            
        return sqrt_baralphas * x_0

    def drift_coeff(self, x_t: torch.Tensor, t: float) -> torch.Tensor:
        """
        Drift function: -0.5 * beta(t) * x
        
        Args:
            x_t (Tensor): Current sample.
            t (float): Time step.

        Returns:
            Tensor: Drift value
        """
        beta = self.beta_t(t.clone().detach())
        beta = beta.view(-1, 1, 1, 1).expand_as(x_t)
        return -0.5 * beta * x_t

    def diffusion_coeff(self, t: float) -> torch.Tensor:
        """
        Diffusion coefficient: sqrt(beta(t))
        
        Args:
            t (float): Time step.

        Returns:
            Tensor: Diffusion coefficient
        """
        t_tensor = t.clone().detach()
        t_idx = (t_tensor * (self.schedule.timesteps - 1)).long()
        return self.sqrt_betas[t_idx]
    
    def marginal_prob_std(self, t: torch.Tensor) -> torch.Tensor:
        """
        Computes the standard deviation of the marginal distribution q(x_t | x_0) for VP.
        
        Args:
            t (Tensor): Time values in [0, 1].

        Returns:
            Tensor: Standard deviation of the marginal at time t.
        """
        return self.sigma_t(t)

    def backward_drift(self, x_t: torch.Tensor, t: torch.Tensor,
                score_model: Callable, y: torch.Tensor = None) -> torch.Tensor:
        """
        Compute the reverse-time drift term for the VP SDE:
            drift(x_t, t) = -(0.5 * beta_t * x_t + beta_t * score_model(x_t, t))
        
        Args:
            x_t (Tensor): Noisy sample at time t (B, C, H, W)
            t (Tensor): Time tensor (B,) in [0, 1]
            score_model (Callable): Model to estimate score function
            y (Tensor, optional): Label tensor for conditioning.

        Returns:
            Tensor: Reverse drift at x_t and time t
        """
        # Get score estimate from model
        score = score_model(x_t, t, y)
        
        # Get beta values for all timesteps in batch
        t_idx = (t * (self.schedule.timesteps - 1)).long()
        beta_batch = self.betas[t_idx].view(-1, 1, 1, 1).expand_as(x_t)
        
        # Compute backward drift
        return -(0.5 * beta_batch * x_t + beta_batch * score)
    
    def prior_logp(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute VP log probability under the standard Gaussian prior:
            log p(z) = -0.5 * (||z||^2 + d * log(2π))
        
        Args:
            z (Tensor): Batch of latent variables (B, C, H, W)

        Returns:
            Tensor: Log probabilities (B,)
        """
        B = z.shape[0]
        d = torch.tensor(z[0].numel(), device=z.device, dtype=z.dtype)  # C * H * W
        log_norm_constant = -0.5 * d * torch.log(torch.tensor(2 * torch.pi, device=z.device, dtype=z.dtype))
        logp = log_norm_constant - 0.5 * torch.sum(z ** 2, dim=(1, 2, 3))
        return logp


    def get_config(self) -> dict:
        """
        Returns the configuration of the VP diffusion process.
        
        Returns:
            dict: Configuration dictionary.
        """
        return {
            'schedule': self.schedule.get_config(),
        }