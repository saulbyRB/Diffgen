# diffgen/utils/train_utils.py

import os
import json
from datetime import datetime
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Optimizer, Adam
from typing import Optional, Type, Tuple, Union, Literal

from diffgen.diffusion.base import DiffusionProcess
from diffgen.score_models import DDPM, EMA

def apply_forward_diffusion(images, sigma_t_func, mu_t_func, times):
    noisy_images = []
    for t in times:
        t_val = t.clone().detach().to(device=images.device)
        mu_t = mu_t_func(images, t_val)
        sigma_t = sigma_t_func(t_val)
        noise = torch.randn_like(images) * sigma_t
        x_t = mu_t + noise
        noisy_images.append(x_t.unsqueeze(-1))  # Add time dim
    return torch.cat(noisy_images, dim=-1)  # Shape: [B, C, H, W, T]

def save_checkpoint(model, optimizer, epoch, loss, ema=None, checkpoint_path=""):
    # Si la ruta del checkpoint está vacía, usa un nombre por defecto
    if checkpoint_path == "":
        checkpoint_path = "checkpoints/model_checkpoint.pth"
    
    # Asegurarse de que la carpeta de checkpoints exista
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    # Guardar el estado del modelo, optimizador y otros detalles
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    if ema is not None:
        checkpoint['ema_state_dict'] = ema.state_dict()
    
    # Guardar el checkpoint
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at epoch {epoch} to {checkpoint_path}\n")


def load_model_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: Union[str, torch.device] = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    optimizer: Optional[Optimizer] = None,
    ema: Optional[EMA] = None,
) -> Tuple[nn.Module, Optional[Optimizer], Optional[EMA]]:
    """
    Loads a checkpoint into the model and optionally into the optimizer and EMA.

    Args:
        model (nn.Module): Model to load the checkpoint into.
        checkpoint_path (str): Path to the .pth checkpoint file.
        device (str or torch.device): Device on which to load the model ('cpu' or 'cuda').
        optimizer (Optional[Optimizer]): Optimizer to load state into (optional).
        ema (Optional[EMA]): EMA object to load state into (optional).

    Returns:
        Tuple[nn.Module, Optional[Optimizer], Optional[EMA]]: The loaded model, and optionally the optimizer and EMA.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model loaded from {checkpoint_path}")

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Optimizer state loaded.")

    if ema is not None and "ema_state_dict" in checkpoint:
        ema.load_state_dict(checkpoint["ema_state_dict"])
        print("EMA state loaded.")

    return model, optimizer, ema, checkpoint.get('epoch'), checkpoint.get('loss')

def extract_dataset_config(dataset):
    sample = dataset[0][0]  # img, label
    image_shape = sample.shape  # (C, H, W)
    return {
        "name": dataset.__class__.__name__,
        "size": len(dataset),
        "images_shape": image_shape,
        "num_classes": len(dataset.classes) if hasattr(dataset, 'classes') else None,
        "num_samples": len(dataset),
        "transform": str(dataset.transform) if hasattr(dataset, 'transform') else None
    }

def build_score_model(
    diffusion_model, 
    device: str ='cuda', 
    image_mode: Literal['color', 'grayscale'] = 'color',
    use_data_parallel: bool = True, 
    **unet_kwargs
):
    """
    Builds and returns a UNet-based score model.

    Args:
        diffusion_model: A diffusion model that provides marginal_prob_std.
        device (str): Device to use ('cpu' or 'cuda').
        image_mode (str): 'color' (3 channels) or 'grayscale' (1 channel).
        use_data_parallel (bool): Whether to wrap the model with torch.nn.DataParallel.
        **unet_kwargs: Additional keyword arguments passed to the UNet constructor.

    Returns:
        torch.nn.Module: The model ready for training.
    """

    if image_mode.lower() == 'color':
        in_channels = out_channels = 3
    elif image_mode.lower() == 'grayscale':
        in_channels = out_channels = 1
    else:
        raise ValueError(f"Unrecognized image_mode '{image_mode}'. Use 'color' or 'grayscale'.")

    model = DDPM(
        marginal_prob_std=diffusion_model.marginal_prob_std,
        in_channels=in_channels,
        out_channels=out_channels,
        **unet_kwargs
    )

    if use_data_parallel:
        model = torch.nn.DataParallel(model)

    model = model.to(device)
    
    name = (model.module.__class__.__name__ 
            if isinstance(model, torch.nn.DataParallel) 
            else model.__class__.__name__)

    print(f"{name} model ({image_mode}) built on {device} {'(DataParallel)' if use_data_parallel else ''}.")

    return model

def run_sampling(
        sampler,
        y,
        image_shape,
        t_start=0.0,
        t_end=1.0,
        n_steps=500,
        return_trajectory: bool = True
    ):
    """
    Runs the sampling process using a pre-initialized sampler.

    Args:
        sampler: An already created sampler (e.g., EulerMaruyama).
        y (torch.Tensor): Labels corresponding to the images.
        image_shape: Shape of the image as torch.Size or tuple (C, H, W).
        t_start, t_end, n_steps: Parameters for the sampling process.

    Returns:
        torch.Tensor: Generated images (on CPU).
    """
    # Asegurar que image_shape sea una tupla
    if isinstance(image_shape, torch.Size):
        image_shape = tuple(image_shape)
    elif not isinstance(image_shape, tuple):
        raise TypeError(f"image_shape debe ser torch.Size o tuple, no {type(image_shape)}")

    batch_size = y.shape[0]

    # Genera ruido puro
    x_init = torch.randn((batch_size, *image_shape), device=y.device)

    sampler.predictor.score_model.eval()

    with torch.no_grad():
        generated_samples = sampler.sample(
            x_init=x_init,
            y=y,
            t_start=t_start,
            t_end=t_end,
            n_steps=n_steps,
            return_trajectory=return_trajectory
        )

    generated_samples = generated_samples.cpu()
    print(f"Generated samples shape: {generated_samples.shape}")
    return generated_samples

def basic_train(
    full_dataset: Dataset,
    score_model: nn.Module,
    diffusion_process: DiffusionProcess,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    n_epochs: int = 2,
    optimizer_cls: Type[Optimizer] = Adam,
    ema: Optional[EMA] = None,
    device: Union[str, torch.device] = torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    n_threads: int = torch.get_num_threads(),
    checkpoint_path: str = './',
) -> None:
    """
    Trains a score-based model using a diffusion model's loss function.

    Args:
        full_dataset (Dataset): The dataset used for training.
        score_model (nn.Module): The neural network to be trained.
        diffusion_process: The diffusion model that provides the loss function.
        batch_size (int): Number of samples per batch.
        learning_rate (float): Learning rate for the optimizer.
        n_epochs (int): Number of epochs to train.
        optimizer_cls (Type[Optimizer]): Optimizer class (default: Adam).
        ema (Optional[EMA]): Exponential Moving Average tracker. If None, it will be initialized.
        device (torch.device): Device to train on (CPU or GPU).
        n_threads (int): Number of threads for the DataLoader.
        checkpoint_path (str): Directory where model checkpoints will be saved.
    """
    data_loader = DataLoader(
        full_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=n_threads,
    )

    # Initialize optimizer
    optimizer = optimizer_cls(score_model.parameters(), lr=learning_rate)

    # Initialize EMA if not provided
    if ema is None:
        ema = EMA(score_model.parameters())
    
    # === Build config dictionary ===
    config = {
        "dataset": extract_dataset_config(full_dataset),
        "diffusion": {
            "type": diffusion_process.__class__.__name__,
            "params": diffusion_process.get_config()
        },
        "model": {
            "type": (score_model.module.__class__.__name__ 
            if isinstance(score_model, torch.nn.DataParallel) 
            else score_model.__class__.__name__),
            
            "params": (score_model.module.get_config() 
           if isinstance(score_model, torch.nn.DataParallel) 
           else score_model.get_config())

        },
        "train": {
            "lr": learning_rate,
            "batch_size": batch_size,
            "optimizer": optimizer_cls.__name__,
            "n_threads": n_threads,
            "epochs": n_epochs,
            "use_ema": ema is not None,
            "ema_decay": getattr(ema, "decay", None) if ema else None
        },
        "meta": {
            "device": str(device),
            "created": datetime.now().isoformat()
        }
    }

    # Save config to configs folder
    os.makedirs("../configs", exist_ok=True)
    
    # Detect schedule name if present
    schedule_name = ""
    if hasattr(diffusion_process, "schedule"):
        schedule_obj = getattr(diffusion_process, "schedule")
        schedule_name = schedule_obj.__class__.__name__

    # Build filename
    diff_type = config["diffusion"]["type"]
    model_type = config["model"]["type"]
    dataset_name = config["dataset"]["name"]

    # If schedule name exists, append it to filename
    if schedule_name:
        filename = f"{dataset_name}_{model_type}_{diff_type}_{schedule_name}.json"
    else:
        filename = f"{dataset_name}_{model_type}_{diff_type}.json"

    filepath = os.path.join("../configs", filename)
    
    # Save
    with open(filepath, "w") as f:
        json.dump(config, f, indent=4)

    # == Train ==
    score_model.to(device)
    best_loss = float('inf')

    for epoch in range(1, n_epochs + 1):
        score_model.train()
        avg_loss = 0.0
        num_items = 0

        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            loss = diffusion_process.loss_function(score_model, x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update(score_model.parameters())

            avg_loss += loss.item() * x.shape[0]
            num_items += x.shape[0]

        epoch_loss = avg_loss / num_items
        print(f"Epoch {epoch}/{n_epochs} - Average Loss: {epoch_loss:.5f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_checkpoint(score_model, optimizer, epoch, epoch_loss, checkpoint_path=checkpoint_path)