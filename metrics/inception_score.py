# diffgen/metrics/inception_score.py

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights
from tqdm import tqdm

from .base.BaseMetric import BaseMetric
from .base.ImagePathDataset import ImagePathDataset


class IS(BaseMetric):
    """
    Calculate Inception Score for measuring the quality and diversity of generated images.
    
    The Inception Score measures both:
    1. Image quality - through the confidence of predictions
    2. Diversity - through the variety of predicted classes
    
    Higher IS scores indicate better quality and more diverse images.
    
    Usage Example:
    --------------
        >>> from diffgen.metrics import IS
        
        >>> # Using image paths
        >>> is_metric = IS(batch_size=32, splits=10)
        >>> is_result = is_metric.calculate(image_dir="path/to/generated")
        >>> print(f"Inception Score: {is_result['mean']} ± {is_result['std']}")
        
        >>> # Using image tensors directly
        >>> is_metric = IS(batch_size=32, splits=10)
        >>> is_result = is_metric.calculate_from_tensors(generated_images)
        >>> print(f"Inception Score: {is_result['mean']} ± {is_result['std']}")
    """

    def __init__(self, batch_size=32, splits=10, device=None):
        """
        Initialize the Inception Score metric.
        
        Args:
            batch_size (int, optional): Batch size for processing. Defaults to 32.
            splits (int, optional): Number of splits for calculating mean and std. Defaults to 10.
            device (str, optional): Device to use. Defaults to CUDA if available, else CPU.
        """
        super().__init__(device, batch_size)
        self.splits = splits
        self.inception = self._load_inception_v3()
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3)
        ])

    def _load_inception_v3(self):
        """Load pretrained Inception v3 model."""
        weights = Inception_V3_Weights.IMAGENET1K_V1
        inception = models.inception_v3(weights=weights, transform_input=False)
        inception.eval()
        return inception.to(self.device)

    def _preprocess_tensor(self, images):
        """Preprocess image tensors for the inception model."""
        images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)  # Convert grayscale to RGB
        
        # Normalize to [-1, 1] if not already
        if images.min() >= 0 and images.max() <= 1:
            images = images * 2 - 1
            
        return images

    def _get_predictions_from_loader(self, dataloader):
        """Get softmax predictions from a dataloader of images."""
        preds = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Calculating Inception predictions"):
                batch = batch.to(self.device)
                pred = self.inception(batch)
                pred = F.softmax(pred, dim=1)
                preds.append(pred.cpu().numpy())
        return np.concatenate(preds, axis=0)

    def _get_predictions_from_tensor(self, images):
        """Get softmax predictions from an image tensor."""
        images = self._preprocess_tensor(images)
        dataloader = DataLoader(images, batch_size=self.batch_size)
        return self._get_predictions_from_loader(dataloader)

    def _get_predictions_from_paths(self, image_paths):
        """Get softmax predictions from image paths."""
        dataset = ImagePathDataset(image_paths, transform=self.transform)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        return self._get_predictions_from_loader(dataloader)

    def _compute_is_from_preds(self, preds):
        """Compute Inception Score from softmax predictions."""
        n = len(preds)
        splits = min(self.splits, n)  # Ensure we don't have more splits than images
        split_preds = np.array_split(preds, splits)

        scores = []
        for part in split_preds:
            if part.size == 0:
                continue  # Avoid empty divisions
            kl = part * (np.log(part) - np.log(np.mean(part, axis=0, keepdims=True)))
            kl = np.mean(np.sum(kl, axis=1))
            scores.append(np.exp(kl))

        return {
            "metric": "inception_score",
            "mean": float(np.mean(scores)) if scores else float('nan'),
            "std": float(np.std(scores)) if scores else float('nan'),
            "n_images": n,
            "splits": splits
        }

    def calculate_from_tensors(self, images):
        """
        Calculate Inception Score directly from an image tensor.
        
        Args:
            images (torch.Tensor): Image tensor of shape (N, C, H, W)
        
        Returns:
            dict: Dictionary with mean and standard deviation of the Inception Score
        """
        preds = self._get_predictions_from_tensor(images)
        return self._compute_is_from_preds(preds)

    def calculate(self, image_paths=None, image_dir=None):
        """
        Calculate Inception Score from image paths.
        
        Args:
            image_paths (List[str | Path], optional): Paths to images
            image_dir (str | Path, optional): Directory containing images
            
        Returns:
            dict: Dictionary with mean and standard deviation of the Inception Score
        """
        image_paths = self._validate_input(image_paths, image_dir)
        preds = self._get_predictions_from_paths(image_paths)
        return self._compute_is_from_preds(preds)