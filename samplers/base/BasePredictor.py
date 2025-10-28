# diffgen/samplers/base/BasePredictor.py

from abc import ABC, abstractmethod
import torch

class BasePredictor(ABC):
    
    def __init__(self, diffusion_model, score_model, probability_flow=False):
        self.diffusion_model = diffusion_model
        self.score_model = score_model
        self.probability_flow = probability_flow
        
        # Define drift/diffusion
        if self.probability_flow:
            self._drift_fn = lambda x, t, y: (
                self.diffusion_model.drift_coeff(x, t) -
                0.5 * (self.diffusion_model.diffusion_coeff(t) ** 2).view(-1, 1, 1, 1)
                * self.score_model(x, t, y)
            )
            self._diffusion_fn = lambda t: torch.zeros_like(t)
        else:
            self._drift_fn = lambda x, t, y: self.diffusion_model.backward_drift(x, t, self.score_model, y)
            self._diffusion_fn = lambda t: self.diffusion_model.diffusion_coeff(t)


    @abstractmethod
    def update_fn(self, x, t, y=None):
        """
        Args:
            x: Current sample (B, C, H, W)
            t: Current time (B,)
            y: Optional label
        Returns:
            x_next: Next sample
            x_mean: Denoised sample without noise
        """
        pass
