# diffgen/diffusion/DiffusionProcess.py

from abc import ABC, abstractmethod
from typing import Callable, Optional
import torch


class DiffusionProcess(ABC):
    """
    Abstract base class defining the interface for a diffusion process.

    Attributes:
        drift_coefficient (Callable): Function defining the drift term as a function of (x_t, t).
        diffusion_coefficient (Callable): Function defining the diffusion coefficient as a function of t.
        backward_drift (Callable): Function defining the backward drift term as a function of (x_t, t).
        backward_diffusion (Callable): Function defining the backward diffusion coefficient as a function of t.
    """

    def __init__(
        self,
        drift_coefficient: Callable[[torch.Tensor, float], float] = lambda x_t, t: 0.0,
        diffusion_coefficient: Callable[[float], float] = lambda t: 1.0,
        backward_drift: Callable[[torch.Tensor, float], float] = lambda x_t, t: 0.0,
        backward_diffusion: Callable[[float], float] = lambda t: 1.0,
    ):
        """
        Initializes the diffusion process with customizable drift and diffusion functions.

        Args:
            drift_coefficient: Function with the form f(x_t, t) and returns the drift value.
            diffusion_coefficient: Function with the form g(t) and returns the diffusion coefficient.
        """
        self.drift_coefficient = drift_coefficient
        self.diffusion_coefficient = diffusion_coefficient
        self.backward_drift = backward_drift
        self.backward_diffusion = backward_diffusion

    @abstractmethod
    def loss_function(
        self,
        score_model: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],  
        x_0: torch.Tensor, 
        y: Optional[torch.Tensor] = None,
        eps: float = 1.0e-5,
    ) -> torch.Tensor:
        """
        The loss function for training a possibly conditional score-based generative model.

        Args:
            score_model:  A PyTorch model instance that represents a
                            time-dependent score-based model.
            x_0: A mini-batch of training data.    
            y: The corresponding labels for x_0.
            eps: A tolerance value for numerical stability.
        """
        pass

