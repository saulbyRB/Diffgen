# diffgen/utils/visualization.py
"""
Based on alberto.suarez@uam.es original implementation
"""
from numpy.typing import ArrayLike

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

from matplotlib.colors import Colormap

import torch
from  torchvision.utils import make_grid

def plot_image_grid( 
    images: torch.Tensor, 
    figsize: tuple,
    n_rows: int,
    n_cols: int,
    labels: torch.Tensor = None,
    labels_dict: dict = None,
    cmap: Colormap = "gray",
    axis_on_off: str = "on",  
):
    """
    Plot a grid of images without extra padding between them.
    
    Args:
        images (torch.Tensor): Batch of images to display.
        figsize (tuple): Size of the plot.
        n_rows (int): Number of rows in the grid.
        n_cols (int): Number of columns in the grid.
        labels (torch.Tensor, optional): Labels of the images to display. Defaults to None.
        labels_dict (dict, optional): Dictionary to map the labels to the names. Defaults to None
        normalize (bool, optional): Whether to normalize the images. Defaults to False.
        cmap (str, optional): Colormap for grayscale images. Defaults to "gray".
        axis_on_off (str, optional): Whether to show axes. Defaults to "on".
        
    Returns:
        fig, ax: Matplotlib figure and axis.
    """
    images = (images - images.min()) / (images.max() - images.min())

    # Convert to (batch, height, width, channels)
    images = images.permute(0, 2, 3, 1).detach().cpu().numpy()

    # Assume all images are the same size
    size = images.shape[1]
    channels = images.shape[3]

    # Reshape into grid
    grid = images.reshape(n_rows, n_cols, size, size, channels)
    grid = grid.transpose(0, 2, 1, 3, 4)
    grid = grid.reshape(n_rows * size, n_cols * size, channels)

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(grid if channels == 3 else grid[..., 0], cmap=None if channels == 3 else cmap, aspect='equal')
    ax.axis(axis_on_off)
    ax.set_xticks([])
    ax.set_yticks([])

    # Add labels below images (if labels are provided)
    if labels is not None and labels_dict is not None:
        for i in range(n_rows):
            for j in range(n_cols):
                idx = i * n_cols + j
                if idx < len(labels):
                    label = labels[idx].item()
                    ax.text(
                        j * size + size // 2,  # X position (in the grid)
                        (i + 1) * size + 2,  # Y position (place just below the image with a little padding)
                        labels_dict[label],  # Class label
                        color='black',  # Set text color to black
                        fontsize=12,
                        ha='center',
                        va='top'  # Align text to the top of the label's position
                    )

    return fig, ax

def plot_image_evolution(
    images: torch.Tensor,
    n_images: int,
    n_intermediate_steps: ArrayLike,
    width: int = 6,
    cmap: Colormap = "gray",
    top_space: float = 0.92
):
    n_steps = len(n_intermediate_steps)
    
    aspect_ratio = n_steps / n_images
    height = width / aspect_ratio
    figsize = (width, height)

    fig, axs = plt.subplots(
        n_images,
        n_steps,
        figsize=figsize,
        squeeze=False,
        gridspec_kw={'wspace': 0.01, 'hspace': 0.05}
    )

    for i in range(n_images):
        for j, step in enumerate(n_intermediate_steps):
            ax = axs[i, j]
            img = images[i, :, :, :, step]
            
            if img.shape[0] == 3:
                arr = img.permute(1,2,0).cpu().numpy()
            else:
                arr = img[0].cpu().numpy()
            mn, mx = arr.min(), arr.max()
            norm = (arr - mn) / (mx - mn) if mx > mn else arr
            
            ax.imshow(norm, cmap=cmap, aspect='auto')
            ax.axis('on')
            ax.set_xticks([])
            ax.set_yticks([])

    fig.subplots_adjust(left=0, right=1, top=top_space, bottom=0)
    return fig, axs
    
def animation_images(
        images_t, 
        interval,
        figsize,
    ): 
    _, _, n_frames = np.shape(images_t)

    # Create a figure and axes.  
    fig, ax = plt.subplots(figsize=figsize)
    img_display = ax.imshow(images_t[:, :, 0], cmap="gray")

    def update(t):
        """Update function for the animation."""
        img_display.set_array(images_t[:, :, t])
        return [img_display]

    return ( 
        fig, 
        ax, 
        animation.FuncAnimation(
            fig, 
            update, 
            frames=n_frames, 
            interval=interval, 
            blit=False)
    )