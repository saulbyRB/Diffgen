# diffgen/metrics/bpd.py

import torch
import numpy as np
from .base.BaseMetric import BaseMetric
from .base.ImagePathDataset import ImagePathDataset
from torch.utils.data import DataLoader

class BPD(BaseMetric):
    """
    Compute Bits Per Dimension (BPD) using the diffusion model's prior log-likelihood.

    BPD is a normalized measure of log-likelihood that allows comparing generative
    models across different dimensionalities. Lower BPD indicates better model quality.

    Usage Example:
    -------------
        >>> from diffgen.metrics import BPD
        
        >>> # Using image tensors directly
        >>> bpd_metric = BPD(diffusion_process=my_diffusion_model)
        >>> result = bpd_metric.calculate_from_tensors(image_tensors)
        >>> print(f"Mean BPD: {result['mean']}")
        
        >>> # Using image paths
        >>> bpd_metric = BPD(diffusion_process=my_diffusion_model)
        >>> result = bpd_metric.calculate(image_dir="path/to/images")
        >>> print(f"Mean BPD: {result['mean']}")
    """

    def __init__(self, diffusion_process=None, device=None, batch_size=32):
        """
        Initialize the BPD metric.

        Args:
            diffusion_process: Diffusion model to use for computations.
                              Can also be provided later when calling the metric.
            device (str, optional): Device to use. Defaults to CUDA if available, else CPU.
            batch_size (int, optional): Batch size for processing. Defaults to 32.
        """
        super().__init__(device, batch_size)
        self.diffusion_process = diffusion_process
        self.transform = None  # Will be set based on the diffusion model requirements

    def _get_diffusion_model(self, diffusion_process=None):
        """Get the diffusion model to use."""
        model_to_use = diffusion_process if diffusion_process is not None else self.diffusion_process
        
        if model_to_use is None:
            raise ValueError("No diffusion model provided for BPD calculation.")
            
        return model_to_use

    def _compute_bpd(self, samples, diffusion_process):
        """
        Compute bits per dimension using the diffusion model's prior log-likelihood.

        Args:
            samples (Tensor): Image or latent tensors (B, C, H, W)
            diffusion_process: A diffusion model with a `.prior_logp(z)` method.

        Returns:
            Tensor: Bits per dimension for each sample (B,)
        """
        with torch.no_grad():
            logp = diffusion_process.prior_logp(samples)  # shape (B,)
            D = np.prod(samples.shape[1:])  # total dimensions per sample
            bpd = -logp / (np.log(2) * D)
            return bpd

    def calculate_from_tensors(self, samples, diffusion_process=None):
        """
        Calculate BPD directly from image tensors.
        
        Args:
            samples (torch.Tensor): Image tensors of shape (N, C, H, W)
            diffusion_process (optional): Diffusion model to use.
                                       If None, uses the one from initialization.
        
        Returns:
            dict: Dictionary with BPD results including per-sample BPDs and mean
        """
        model = self._get_diffusion_model(diffusion_process)
        samples = samples.to(self.device)
        
        bpd_values = self._compute_bpd(samples, model)
        mean_bpd = bpd_values.mean().item()
        
        return {
            "metric": "bits_per_dimension",
            "values": bpd_values.cpu().numpy().tolist(),
            "mean": mean_bpd,
            "std": bpd_values.std().item(),
            "min": bpd_values.min().item(),
            "max": bpd_values.max().item(),
            "n_samples": len(samples)
        }

    def calculate(self, image_paths=None, image_dir=None, diffusion_process=None):
        """
        Calculate BPD from image paths.
        
        Args:
            image_paths (List[str | Path], optional): Paths to images
            image_dir (str | Path, optional): Directory containing images
            diffusion_process (optional): Diffusion model to use.
                                       If None, uses the one from initialization.
            
        Returns:
            dict: Dictionary with BPD results
        """
        model = self._get_diffusion_model(diffusion_process)
        image_paths = self._validate_input(image_paths, image_dir)
        
        # If transform is not set, use a default based on the model requirements
        if self.transform is None:
            self.transform = model.get_transform() if hasattr(model, 'get_transform') else None
            
        # Load and process images
        dataset = ImagePathDataset(image_paths, transform=self.transform)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        all_bpds = []
        
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                batch_bpds = self._compute_bpd(batch, model)
                all_bpds.append(batch_bpds.cpu())
        
        all_bpds = torch.cat(all_bpds)
        mean_bpd = all_bpds.mean().item()
        
        return {
            "metric": "bits_per_dimension",
            "values": all_bpds.numpy().tolist(),
            "mean": mean_bpd,
            "std": all_bpds.std().item(),
            "min": all_bpds.min().item(),
            "max": all_bpds.max().item(),
            "n_samples": len(all_bpds)
        }