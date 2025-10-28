# diffgen/score_models/common_layers.py
"""
Define a set of common layers used by all kind of DDPMs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional

class TimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding layer that converts scalar timesteps to vector embeddings.
    
    Args:
        dim: Dimension of the output embedding
        max_period: Maximum period for the sinusoidal functions
    """
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal (Fourier) timestep embeddings.
        
        Args:
            t: 1-D Tensor of timesteps [B]
            
        Returns:
            embedding: Timestep embeddings [B, dim]
        """
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) *
            torch.log(torch.tensor(self.max_period)) / half
        )
        
        # Convert t to floating point and make it broadcastable
        t = t.float()[:, None]
        
        # Create sinusoidal embeddings (sin/cos pair for each frequency)
        args = t * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        # Add extra feature if dimension is odd
        if self.dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
        return embedding


class ResnetBlock(nn.Module):
    """
    Residual block with time conditioning.
    
    Args:
        in_ch: Number of input channels
        out_ch: Number of output channels
        temb_dim: Dimension of time embedding (None for no time conditioning)
        dropout: Dropout rate
        groups: Number of groups for GroupNorm
        activation: Activation function (default: SiLU)
        kernel_size: Kernel size for convolutions
        use_scale_shift_norm: Use scale and shift conditioning from time embedding
    """
    def __init__(
        self, 
        in_ch: int, 
        out_ch: int, 
        temb_dim: Optional[int] = None,
        dropout: float = 0.0,
        groups: int = 8,
        activation: nn.Module = nn.SiLU(),
        kernel_size: int = 3,
        use_scale_shift_norm: bool = False
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.use_scale_shift_norm = use_scale_shift_norm
        
        # First normalization and convolution
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.activation = activation
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size//2)
        
        # Timestep embedding projection
        if temb_dim is not None:
            if use_scale_shift_norm:
                self.temb_proj = nn.Linear(temb_dim, out_ch * 2)
            else:
                self.temb_proj = nn.Linear(temb_dim, out_ch)
        else:
            self.temb_proj = None
        
        # Second normalization and convolution
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size, padding=kernel_size//2)
        
        # Initialize to zeros so residual is identity at start
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        
        # Skip connection
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x
        
        h = self.norm1(h)
        h = self.activation(h)
        h = self.conv1(h)
        
        # Add timestep embedding if provided
        if self.temb_proj is not None and temb is not None:
            temb_projected = self.temb_proj(self.activation(temb))
            
            if self.use_scale_shift_norm:
                scale, shift = torch.chunk(temb_projected, 2, dim=1)
                h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
                h = self.activation(h)
            else:
                h = h + temb_projected[:, :, None, None]
                h = self.norm2(h)
                h = self.activation(h)
        else:
            h = self.norm2(h)
            h = self.activation(h)
        
        h = self.dropout(h)
        h = self.conv2(h)
        
        return self.shortcut(x) + h


class AttnBlock(nn.Module):
    """
    Self-attention block for spatial data.
    
    Args:
        channels: Number of input and output channels
        groups: Number of groups for GroupNorm
        num_heads: Number of attention heads
        head_dim: Dimension per attention head (if None, computed from channels/num_heads)
    """
    def __init__(
        self, 
        channels: int, 
        groups: int = 8, 
        num_heads: int = 1,
        head_dim: Optional[int] = None
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(groups, channels)
        
        # Default head dimension if not specified
        if head_dim is None:
            head_dim = channels // num_heads
            
        inner_dim = head_dim * num_heads
        
        self.q = nn.Conv2d(channels, inner_dim, kernel_size=1)
        self.k = nn.Conv2d(channels, inner_dim, kernel_size=1)
        self.v = nn.Conv2d(channels, inner_dim, kernel_size=1)
        
        self.proj_out = nn.Conv2d(inner_dim, channels, kernel_size=1)
        # Zero initialize
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        
        #  Vaswani et al. (2017) style attention
        # Split heads and reshape
        q = q.reshape(B, self.num_heads, -1, H*W).permute(0, 1, 3, 2)  # B, heads, HW, C/heads
        k = k.reshape(B, self.num_heads, -1, H*W)  # B, heads, C/heads, HW
        v = v.reshape(B, self.num_heads, -1, H*W).permute(0, 1, 3, 2)  # B, heads, HW, C/heads
        
        # Attention with scaled dot product
        scale = 1.0 / np.sqrt(q.shape[-1])
        w = torch.matmul(q, k) * scale  # B, heads, HW, HW
        w = F.softmax(w, dim=-1)
        
        # Apply attention
        h = torch.matmul(w, v)  # B, heads, HW, C/heads
        h = h.permute(0, 1, 3, 2).reshape(B, -1, H, W)  # B, C, H, W
        
        # Output projection
        h = self.proj_out(h)
        
        return x + h


class Downsample(nn.Module):
    """
    Downsampling module.
    
    Args:
        channels: Number of channels
        with_conv: If True, uses convolution for downsampling, otherwise uses average pooling
        kernel_size: Kernel size for convolutional downsampling
        padding: Padding for convolutional downsampling
    """
    def __init__(
        self, 
        channels: int, 
        with_conv: bool = True,
        kernel_size: int = 3,
        padding: int = 1
    ):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=2, padding=padding)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            return self.conv(x)
        else:
            return F.avg_pool2d(x, kernel_size=2, stride=2)


class Upsample(nn.Module):
    """
    Upsampling module.
    
    Args:
        channels: Number of channels
        with_conv: If True, applies convolution after upsampling
        scale_factor: Scale factor for upsampling
        mode: Interpolation mode
        kernel_size: Kernel size for convolution
        padding: Padding for convolution
    """
    def __init__(
        self, 
        channels: int, 
        with_conv: bool = True,
        scale_factor: int = 2,
        mode: str = 'nearest',
        kernel_size: int = 3,
        padding: int = 1
    ):
        super().__init__()
        self.with_conv = with_conv
        self.scale_factor = scale_factor
        self.mode = mode
        
        if with_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=padding)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
        if self.with_conv:
            return self.conv(x)
        return x