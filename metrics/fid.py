# diffgen/metrics/fid.py

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import Inception_V3_Weights
import torchvision.transforms as T
from scipy import linalg
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from .base.BaseMetric import BaseMetric
from .base.ImagePathDataset import ImagePathDataset

class FID(BaseMetric):
    """
    Calculate Fréchet Inception Distance (FID) between two sets of images.
    
    The FID metric measures the similarity between two datasets of images by comparing
    their activation distributions in a pre-trained Inception v3 model.
    Lower FID scores indicate more similar distributions (better quality).
    
    Usage Example:
    --------------
        >>> from diffgen.metrics import FID
        
        >>> # Using image paths
        >>> fid_metric = FID(batch_size=32)
        >>> fid_result = fid_metric.calculate(real_dir="path/to/real", gen_dir="path/to/generated")
        >>> print(f"FID score: {fid_result['score']}")
        
        >>> # Using image tensors directly
        >>> fid_metric = FID(batch_size=32)
        >>> fid_result = fid_metric.calculate_from_tensors(real_images, generated_images)
        >>> print(f"FID score: {fid_result['score']}")
    """

    def __init__(self, batch_size=32, device=None):
        """
        Initialize the FID metric.
        
        Args:
            batch_size (int, optional): Batch size for processing. Defaults to 32.
            device (str, optional): Device to use. Defaults to CUDA if available, else CPU.
        """
        super().__init__(device, batch_size)
        self.inception = self._load_inception_v3()
        self.transform = T.Compose([
            T.Resize((299, 299)),
            T.ToTensor(),
            T.Normalize([0.5]*3, [0.5]*3)
        ])

    def _load_inception_v3(self):
        """Load pretrained InceptionV3 model for feature extraction."""
        weights = Inception_V3_Weights.IMAGENET1K_V1
        inception = models.inception_v3(weights=weights, transform_input=False)
        inception.fc = nn.Identity()  # Use the features before the final classification layer
        inception.eval()
        return inception.to(self.device)

    def _extract_features_from_loader(self, dataloader):
        """Extract features from a dataloader of images."""
        features = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting features"):
                batch = batch.to(self.device)
                preds = self.inception(batch)
                features.append(preds.cpu().numpy())
                
        return np.concatenate(features, axis=0)

    def _calculate_activations(self, image_paths):
        """Extract activations for all images from paths."""
        dataset = ImagePathDataset(image_paths, transform=self.transform)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        return self._extract_features_from_loader(dataloader)

    def _extract_features_from_tensor(self, images):
        """Extract features from a tensor of images."""
        # Preprocess images to match inception expectations
        images = self._preprocess_tensor(images)
        dataloader = DataLoader(images, batch_size=self.batch_size)
        return self._extract_features_from_loader(dataloader)
        
    def _preprocess_tensor(self, images):
        """Preprocess image tensors for the inception model."""
        images = nn.functional.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)  # Convert grayscale to RGB
        
        # Normalize to [-1, 1] if not already
        if images.min() >= 0 and images.max() <= 1:
            images = images * 2 - 1
            
        return images

    def _calculate_statistics(self, activations):
        """Calculate mean and covariance statistics of activations."""
        mu = np.mean(activations, axis=0)
        sigma = np.cov(activations, rowvar=False)
        return mu, sigma
    
    def _calculate_fid(self, mu1, sigma1, mu2, sigma2):
        """Calculate FID score from statistics."""
        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        # d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2))
        fid_score = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
        return float(fid_score)

    def calculate_from_tensors(self, real_images, gen_images):
        """
        Calculate FID directly from image tensors.
        
        Args:
            real_images (torch.Tensor): Real images tensor of shape (N, C, H, W)
            gen_images (torch.Tensor): Generated images tensor of shape (N, C, H, W)
        
        Returns:
            dict: Dictionary with the FID score and related information
        """
        real_acts = self._extract_features_from_tensor(real_images)
        gen_acts = self._extract_features_from_tensor(gen_images)

        mu1, sigma1 = self._calculate_statistics(real_acts)
        mu2, sigma2 = self._calculate_statistics(gen_acts)

        fid_score = self._calculate_fid(mu1, sigma1, mu2, sigma2)

        return {
            "metric": "frechet_inception_distance",
            "score": fid_score,
            "n_real": len(real_images),
            "n_gen": len(gen_images)
        }

    def calculate(self, real_paths=None, gen_paths=None, real_dir=None, gen_dir=None):
        """
        Compute the FID score between real and generated images from file paths.
        
        Args:
            real_paths (List[str | Path], optional): Paths to real/reference images
            gen_paths (List[str | Path], optional): Paths to generated images
            real_dir (str | Path, optional): Directory containing real images
            gen_dir (str | Path, optional): Directory containing generated images
            
        Returns:
            dict: Dictionary with FID score and related information
        """
        if (real_paths is None and real_dir is None) or (gen_paths is None and gen_dir is None):
            raise ValueError("Either (real_paths and gen_paths) or (real_dir and gen_dir) must be provided")
        
        real_paths = self._validate_input(real_paths, real_dir)
        gen_paths = self._validate_input(gen_paths, gen_dir)
        
        real_acts = self._calculate_activations(real_paths)
        gen_acts = self._calculate_activations(gen_paths)

        mu1, sigma1 = self._calculate_statistics(real_acts)
        mu2, sigma2 = self._calculate_statistics(gen_acts)

        fid_score = self._calculate_fid(mu1, sigma1, mu2, sigma2)
        
        return {
            "metric": "frechet_inception_distance",
            "score": fid_score,
            "n_real": len(real_paths),
            "n_gen": len(gen_paths)
        }