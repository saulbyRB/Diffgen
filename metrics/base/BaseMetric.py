# diffgen/metrics/base/BaseMetric.py

from abc import ABC, abstractmethod
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMAGE_EXTENSIONS = {"bmp", "jpg", "jpeg", "pgm", "png", "ppm", "tif", "tiff", "webp"}

class BaseMetric(ABC):
    """
    Abstract base class for all image quality metrics.
    
    Provides common functionality for metrics that can operate on:
    - Tensors of images directly
    - Paths to saved images
    - Directories containing images
    """
    
    def __init__(self, device=None, batch_size=32):
        """
        Initialize the base metric.
        
        Args:
            device (str, optional): Device to use. Defaults to CUDA if available, else CPU.
            batch_size (int, optional): Batch size for data loading. Defaults to 32.
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
    
    def _get_image_paths(self, image_dir):
        """
        Get all image paths from directory.
        
        Args:
            image_dir (str | Path): Directory containing images
            
        Returns:
            List[Path]: List of image paths
        """
        path = Path(image_dir)
        return sorted([
            file for ext in IMAGE_EXTENSIONS 
            for file in path.glob(f"*.{ext}")
        ])
    
    def _validate_input(self, image_paths=None, image_dir=None):
        """
        Validate that either image_paths or image_dir is provided.
        
        Args:
            image_paths (List[str | Path], optional): List of image paths
            image_dir (str | Path, optional): Directory containing images
            
        Returns:
            List[Path]: List of validated image paths
        """
        if image_paths is None and image_dir is None:
            raise ValueError("Either image_paths or image_dir must be provided")
        
        if image_paths is not None:
            return [Path(p) for p in image_paths]
        else:
            paths = self._get_image_paths(image_dir)
            if len(paths) == 0:
                raise ValueError(f"No images found in directory: {image_dir}")
            return paths
    
    @abstractmethod
    def calculate(self, **kwargs):
        """
        Calculate metric on provided inputs.
        
        All subclasses must implement this method to work with file paths.
        
        Returns:
            dict: Dictionary with metric results
        """
        raise NotImplementedError("Subclasses must implement this method")
    
    @abstractmethod
    def calculate_from_tensors(self, **kwargs):
        """
        Calculate metric directly from tensor inputs.
        
        All subclasses must implement this method to work with tensors.
        
        Returns:
            dict: Dictionary with metric results
        """
        raise NotImplementedError("Subclasses must implement this method")