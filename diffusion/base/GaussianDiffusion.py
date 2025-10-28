# diffgen/diffusion/base/GaussianDiffusion.py

from .DiffusionProcess import DiffusionProcess
from abc import abstractmethod
from typing import Callable, Optional
import torch


class GaussianDiffusion(DiffusionProcess):
    """
    Abstract class for Gaussian diffusion processes where p(x_t | x_0) ~ N(μ(t), σ²(t)I).
    Requires implementing mu_t and sigma_t.
    """

    def __init__(
        self,
        drift_coefficient: Callable[[torch.Tensor, float], float] = lambda x_t, t: 0.0,
        diffusion_coefficient: Callable[[float], float] = lambda t: 1.0,
        backward_drift: Callable[[torch.Tensor, float], float] = lambda x_t, t: 0.0,
        backward_diffusion: Callable[[float], float] = lambda t: 1.0,
    ):
        super().__init__(drift_coefficient, diffusion_coefficient, backward_drift, backward_diffusion)

    @abstractmethod
    def mu_t(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute mean of p(x_t | x_0).
        """
        pass

    @abstractmethod
    def sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute std deviation of p(x_t | x_0).
        """
        pass

    def loss_function(
        self,
        score_model: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
        x_0: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        eps: float = 1.0e-5,
    ) -> torch.Tensor:
        """
        The loss function for training a (possibly conditional) score-based generative model 
        with gaussian diffusion.

        Args:
            score_model:  A PyTorch model instance that represents a
                        time-dependent score-based model.
            x_0: A mini-batch of training data.    
            y: (Optional) The corresponding labels for x_0.
            eps: A tolerance value for numerical stability.
        """
        
        # Determine device and batch size.
        device = x_0.device
        batch_size = x_0.shape[0]
        
        # Sample random times for each instance in the batch. t ~ U(eps, 1)
        t = torch.rand(batch_size, device=device) * (1.0 - eps) + eps
        
        # Compute the mean and standard deviation at the sampled times.
        mean = self.mu_t(x_0, t)
        sigma = self.sigma_t(t)[:, None, None, None]
        
        # Sample noise to x_0 to generate the noised data.
        z = torch.randn_like(x_0, device=device)  # z_n ~ N(0, I)
        x_t = mean + sigma * z  # x_n(t) = mu(t) + sigma(t) * z_n
        
        # Obtain the score from the score model.
        score = score_model(x_t, t, y)
        
        # Compute loss using the weighted squared error
        loss = torch.mean(torch.sum((score * sigma + z) ** 2, dim=(1, 2, 3)))
        
        return loss

