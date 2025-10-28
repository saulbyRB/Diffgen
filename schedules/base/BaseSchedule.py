# diffgen/schedules/base/BaseSchedule.py

from abc import ABC, abstractmethod
import torch

class BaseSchedule(ABC):
    """
    Abstract base class for noise schedules in diffusion models.

    This class defines the interface for different noise schedules used in diffusion models.
    It provides methods to compute the cumulative product of alphas (ᾱ_t), the noise level (β_t),
    and the signal proportion (α_t).

    Attributes:
    -----------
        timesteps (int): Total number of discrete timesteps T.
        betas (torch.Tensor): Noise level schedule (β_t).
        alphas (torch.Tensor): Signal proportion schedule (α_t = 1 - β_t).
        baralphas (torch.Tensor): Cumulative product of alphas (ᾱ_t).
    """

    def __init__(self, timesteps: int = 1000):
        """
        Initialize the base schedule.

        Args:
            timesteps (int): Total number of diffusion timesteps T.
        """
        self.timesteps = timesteps
        
        # Placeholder for beta schedule
        self.betas = None
        self.alphas = None 
        self.baralphas = None
        
        # Initialize the schedule parameters
        self._initialize()
    
    @abstractmethod
    def _initialize(self):
        """
        Abstract method to initialize betas, alphas, and baralphas.

        Every subclass MUST implement this to correctly define the noise schedule.
        """
        pass

    @abstractmethod
    def get_config(self) -> dict:
        """
        Get the configuration of the schedule as a dictionary.
        
        Returns:
            dict: A dictionary containing the configuration of the schedule.
        """
        pass

    def get_baralphas(self) -> torch.Tensor:
        """
        Get the cumulative product of alphas (ᾱ_t).
        
        Returns:
            torch.Tensor: A tensor containing the cumulative product of alphas
                          for all timesteps (ᾱ_t).
        """
        return self.baralphas

    def get_betas(self) -> torch.Tensor:
        """
        Get the noise level schedule (β_t).
        
        Returns:
            torch.Tensor: A tensor containing the noise level β_t for all timesteps.
        """
        return self.betas

    def get_alphas(self) -> torch.Tensor:
        """
        Get the signal proportion schedule (α_t).
        
        Returns:
            torch.Tensor: A tensor containing the signal proportion α_t = 1 - β_t
                          for all timesteps.
        """
        return self.alphas