# diffgen/samplers/base/BaseCorrector.py

from abc import ABC, abstractmethod
from ...diffusion.base import DiffusionProcess

class BaseCorrector(ABC):
    """
    Abstract base class for all corrector implementations in diffusion models.

    Correctors refine samples during the reverse diffusion process by applying
    noise-aware update steps that help align samples with the true data distribution.

    Args:
        diffusion_model (DiffusionProcess): The diffusion process object that defines
            the forward and reverse dynamics of the generative process.
        score_model (callable): A neural network or function that estimates the
            score (gradient of log probability) of the data at a given time step.
        snr (float, optional): Signal-to-noise ratio used to balance gradient and
            noise during Langevin or other stochastic updates. Defaults to 0.16.
    """
    def __init__(
        self,
        diffusion_model: DiffusionProcess,
        score_model,
        snr:float = 0.16
        ):
        
        self.diffusion_model = diffusion_model
        self.score_model = score_model
        self.snr = snr

    @abstractmethod
    def update_fn(self, x, t, y=None):
        """
        Performs a correction step on the sample `x` at time `t`.

        Args:
            x (Tensor): Current noisy sample, typically of shape (B, C, H, W).
            t (Tensor or float): Current time step in the reverse diffusion process.
            y (optional): Optional conditioning information such as class labels.

        Returns:
            Tuple[Tensor, Tensor]:
                - x_next: The updated sample after applying the correction.
                - x_mean: The denoised estimate of the sample (mean before noise).
        """
        pass
