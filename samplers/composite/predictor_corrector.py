
# diffgen/samplers/composite/predictor_corrector.py
from typing import Optional
import torch
from torch import manual_seed
from ..base import BasePredictor, BaseCorrector

class PredictorCorrector:
    def __init__(
        self,
        predictor: BasePredictor,
        corrector: BaseCorrector = None,
        device: str = "cuda",
        seed: Optional[int] = None,
        ):
        self.predictor = predictor
        self.corrector = corrector
        self.device = device
        if seed is not None:
            manual_seed(seed)

    def sample(
        self,
        x_init: torch.Tensor,
        y: torch.Tensor = None,
        n_steps: int = 1000,
        t_start: float = 1.0,
        t_end: float = 1e-3,
        return_trajectory: bool = True):
        
        device = x_init.device
        B = x_init.shape[0]

        times = torch.linspace(t_start, t_end, n_steps + 1, device=device)
        
        if return_trajectory:
            # Inicializar trayectorias solo si se van a retornar
            trajectories = torch.empty(*x_init.shape, n_steps + 1, device=device)
            trajectories[..., 0] = x_init
        else:
            trajectories = None
        
        # Determinar qué método usar según exista o no un corrector
        if self.corrector is not None:
            result = self._sample_with_corrector(trajectories, x_init, times, B, y, n_steps, return_trajectory)
        else:
            result = self._sample_without_corrector(trajectories, x_init, times, B, y, n_steps, return_trajectory)
        
        return result
    
    def sample_with_mask(
        self,
        x_init: torch.Tensor,
        mask: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        n_steps: int = 1000,
        t_start: float = 1.0,
        t_end: float = 1e-3,
        return_trajectory: bool = True
    ):
        device = x_init.device
        B = x_init.shape[0]

        times = torch.linspace(t_start, t_end, n_steps + 1, device=device)

        if return_trajectory:
            # Inicializar trayectorias solo si se van a retornar
            trajectories = torch.empty(*x_init.shape, n_steps + 1, device=device)
            trajectories[..., 0] = x_init
        else:
            trajectories = None

        if self.corrector is not None:
            result = self._sample_with_corrector_mask(trajectories, x_init, times, B, y, mask, n_steps, return_trajectory)
        else:
            result = self._sample_without_corrector_mask(trajectories, x_init, times, B, y, mask, n_steps, return_trajectory)

        return result
    
    def _sample_with_corrector(self, trajectories, x_init, times, B, y, n_steps, return_trajectory):
        x = x_init.clone()  # Clonar para evitar modificar el original
        
        for i in range(n_steps):
            t = torch.ones(B, device=x_init.device) * times[i]
            t_next = torch.ones(B, device=x_init.device) * times[i + 1]

            # Paso predictor
            with torch.no_grad():  # Evitar almacenar grafos de computación
                x, _ = self.predictor.update_fn(x, t, t_next, y)

            # Paso corrector
            with torch.no_grad():
                x, _ = self.corrector.update_fn(x, t_next, y)

            # Guardar solo si se va a retornar la trayectoria
            if return_trajectory:
                trajectories[..., i + 1] = x
                
        if return_trajectory:
            return trajectories
        else:
            return x
    
    def _sample_without_corrector(self, trajectories, x_init, times, B, y, n_steps, return_trajectory):
        x = x_init.clone()  # Clonar para evitar modificar el original
        
        for i in range(n_steps):
            t = torch.ones(B, device=x_init.device) * times[i]
            t_next = torch.ones(B, device=x_init.device) * times[i + 1]

            # Solo paso predictor
            with torch.no_grad():  # Evitar almacenar grafos de computación
                x, _ = self.predictor.update_fn(x, t, t_next, y)

            # Guardar solo si se va a retornar la trayectoria
            if return_trajectory:
                trajectories[..., i + 1] = x
                
        if return_trajectory:
            return trajectories
        else:
            return x
    
    def _sample_with_corrector_mask(self, trajectories, x_init, times, B, y, mask, n_steps, return_trajectory):
        x = x_init.clone()  # Clonar para evitar modificar el original
        
        for i in range(n_steps):
            t = torch.ones(B, device=x_init.device) * times[i]
            t_next = torch.ones(B, device=x_init.device) * times[i + 1]

            # Predictor step con torch.no_grad()
            with torch.no_grad():
                x, _ = self.predictor.update_fn(x, t, t_next, y)

            # Corrector step con torch.no_grad()
            with torch.no_grad():
                x, _ = self.corrector.update_fn(x, t_next, y)

            # Aquí forzamos que los píxeles observados se mantengan fijos
            x = x * (1 - mask) + x_init * mask

            # Guardar solo si se va a retornar la trayectoria
            if return_trajectory:
                trajectories[..., i + 1] = x
                
        if return_trajectory:
            return trajectories
        else:
            return x
    
    def _sample_without_corrector_mask(self, trajectories, x_init, times, B, y, mask, n_steps, return_trajectory):
        x = x_init.clone()  # Clonar para evitar modificar el original
        
        for i in range(n_steps):
            t = torch.ones(B, device=x_init.device) * times[i]
            t_next = torch.ones(B, device=x_init.device) * times[i + 1]

            # Predictor step con torch.no_grad()
            with torch.no_grad():
                x, _ = self.predictor.update_fn(x, t, t_next, y)

            # Aquí forzamos que los píxeles observados se mantengan fijos
            x = x * (1 - mask) + x_init * mask

            # Guardar solo si se va a retornar la trayectoria
            if return_trajectory:
                trajectories[..., i + 1] = x
                
        if return_trajectory:
            return trajectories
        else:
            return x