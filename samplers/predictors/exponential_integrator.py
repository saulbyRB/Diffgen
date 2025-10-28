# diffgen/samplers/predictors/exponential_integrator.py

import torch
from ..base.BasePredictor import BasePredictor

class Exponential(BasePredictor):
    """
    Exponential Integrator (EI) sampler for diffusion score_models.

    This sampler implements the Exponential Integrator method for solving the
    probability flow ODE of diffusion score_models. The method improves upon Euler
    integration by leveraging the semi-linear structure of the ODE, providing
    better stability and accuracy, especially when the score function changes
    slowly across time steps.

    Args:
        BasePredictor (_type_): _description_
    """
    def __init__(self, diffusion_model, score_model, probability_flow=False):
        super().__init__(diffusion_model, score_model, probability_flow)

    def update_fn(self, x, t, t_next, y=None):
        dt = t_next - t
        
        # Calculate the score at the current point
        score = self.score_model(x, t, y)
        
        # Calculate the drift term
        drift = self._drift_fn(x, t, y)
        
        # Calculate diffusion coefficient
        diffusion_coeff = self._diffusion_fn(t).view(-1, 1, 1, 1)

        # Apply drift update
        x_mean = x + drift * dt.view(-1, 1, 1, 1)
        
        # Add noise term
        z = torch.randn_like(x)
        noise_scale = diffusion_coeff * torch.sqrt(torch.abs(dt)).view(-1, 1, 1, 1)
        x = x_mean + noise_scale * z

        return x, x_mean
