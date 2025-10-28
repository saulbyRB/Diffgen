# diffgen/score_models/ddpm.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union, Callable

from .common_layers import TimeEmbedding, ResnetBlock, AttnBlock, Downsample, Upsample

"""
Denoising Diffusion Probabilistic Model (DDPM) architecture.

This implementation is inspired by:
https://github.com/hojonathanho/diffusion/blob/master/diffusion_tf/models/unet.py

See the original paper:
https://arxiv.org/abs/2006.11239
"""

class DDPMBlock(nn.Module):
    """
    A block in DDPM that contains multiple residual blocks and optional attention.
    
    Args:
        channels_in: Input channels
        channels_out: Output channels
        temb_dim: Time embedding dimension
        num_blocks: Number of residual blocks
        use_attn: Whether to include attention
        attn_heads: Number of attention heads
        dropout: Dropout rate
        groups: Number of groups for GroupNorm
        activation: Activation function
    """
    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        temb_dim: Optional[int] = None,
        num_blocks: int = 1,
        use_attn: bool = False,
        attn_heads: int = 1,
        dropout: float = 0.0,
        groups: int = 8,
        activation: nn.Module = nn.SiLU(),
        use_scale_shift_norm: bool = False
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        
        # First block may have different input/output channels
        self.blocks.append(ResnetBlock(
            channels_in, channels_out, 
            temb_dim=temb_dim, 
            dropout=dropout, 
            groups=groups,
            activation=activation,
            use_scale_shift_norm=use_scale_shift_norm
        ))
        
        # Additional blocks maintain the same channel dimensions
        for _ in range(num_blocks - 1):
            self.blocks.append(ResnetBlock(
                channels_out, channels_out, 
                temb_dim=temb_dim, 
                dropout=dropout, 
                groups=groups,
                activation=activation,
                use_scale_shift_norm=use_scale_shift_norm
            ))
            
        # Attention block if required
        if use_attn:
            self.attn = AttnBlock(channels_out, groups=groups, num_heads=attn_heads)
        else:
            self.attn = None
        
    def forward(self, x: torch.Tensor, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Process through residual blocks
        for block in self.blocks:
            x = block(x, temb)
            
        # Apply attention if present
        if self.attn is not None:
            x = self.attn(x)
            
        return x


class DDPM(nn.Module):
    """
    Enhanced U-Net architecture for score-based generative modeling.

    Features:
    - Flexible configuration for number of channels, blocks, and attention
    - Support for time-step conditioning and optional class-conditioning
    - Multi-resolution structure with skip connections
    
    Args:
        marginal_prob_std: A function that returns the std of perturbation kernel at given time t
        in_channels: Number of input channels
        out_channels: Number of output channels
        base_channels: Base channel count for the first level
        channel_mults: Channel multiplier for each resolution level
        num_res_blocks: Number of ResNet blocks per resolution level
        attention_levels: Levels (0-indexed) at which to apply self-attention
        attention_heads: Number of attention heads
        dropout: Dropout rate
        resamp_with_conv: If True, uses convolution during up/downsampling
        num_classes: Number of classes for class conditioning (0 = no class conditioning)
        activation: Activation function to use
        groups: Number of groups for GroupNorm
        use_scale_shift_norm: Whether to use scale and shift conditioning in ResNet blocks
        init_scale: Scale factor for weight initialization
        interpolation_mode: Mode for upsampling interpolation
    """
    def __init__(
        self,
        marginal_prob_std: Callable,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Tuple[int, ...] = (1, 2, 2, 2),
        num_res_blocks: Union[int, List[int]] = 2,
        attention_levels: Tuple[int, ...] = (1, 2),
        attention_heads: int = 4,
        dropout: float = 0.0,
        resamp_with_conv: bool = True,
        num_classes: int = 0,
        activation: nn.Module = nn.SiLU(),
        groups: int = 8,
        use_scale_shift_norm: bool = False,
        init_scale: float = 0.0,
        interpolation_mode: str = 'nearest'
    ):
        super().__init__()
        self.marginal_prob_std = marginal_prob_std
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.num_res_blocks = num_res_blocks
        self.attention_levels = attention_levels
        self.attention_heads = attention_heads
        self.dropout = dropout
        self.resamp_with_conv = resamp_with_conv
        self.num_classes = num_classes
        self.activation = activation
        self.groups = groups
        self.use_scale_shift_norm = use_scale_shift_norm
        self.init_scale = init_scale
        self.interpolation_mode = interpolation_mode

        # Process num_res_blocks to support different blocks per level
        if isinstance(self.num_res_blocks, int):
            self.num_res_blocks = [self.num_res_blocks] * len(self.channel_mults)
        assert len(self.num_res_blocks) == len(self.channel_mults), \
            "Length of num_res_blocks must match length of channel_mults"

        # Time embedding
        self.temb_dim = base_channels * 4
        self.time_embed = nn.Sequential(
            TimeEmbedding(base_channels),
            nn.Linear(base_channels, self.temb_dim),
            activation,
            nn.Linear(self.temb_dim, self.temb_dim)
        )
        
        # Label embedding for class conditioning
        if num_classes > 0:
            self.label_embed = nn.Embedding(num_classes, self.temb_dim)
        else:
            self.label_embed = None
        
        # Initial convolution
        self.conv_in = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        
        # Downsampling path
        self.down_path = nn.ModuleList()
        input_ch = base_channels
        ch_levels = [base_channels * mult for mult in channel_mults]
        
        # Build downsampling path with blocks and downsamples
        for i_level, (ch, num_blocks) in enumerate(zip(ch_levels, self.num_res_blocks)):
            # DDPM block for this level
            use_attn = i_level in attention_levels
            self.down_path.append(
                DDPMBlock(
                    input_ch, ch,
                    temb_dim=self.temb_dim,
                    num_blocks=num_blocks,
                    use_attn=use_attn,
                    attn_heads=attention_heads,
                    dropout=dropout,
                    groups=groups,
                    activation=activation,
                    use_scale_shift_norm=use_scale_shift_norm
                )
            )
            
            input_ch = ch
            
            # Add downsampling except for the last level
            if i_level < len(channel_mults) - 1:
                self.down_path.append(
                    Downsample(ch, with_conv=resamp_with_conv)
                )
        
        # Middle block
        self.middle_block = DDPMBlock(
            ch_levels[-1], ch_levels[-1],
            temb_dim=self.temb_dim,
            num_blocks=2,  # Middle typically has 2 residual blocks
            use_attn=True,
            attn_heads=attention_heads,
            dropout=dropout,
            groups=groups,
            activation=activation,
            use_scale_shift_norm=use_scale_shift_norm
        )
        
        # Upsampling path
        self.up_path = nn.ModuleList()
        
        # Build upsampling path - we reverse the channel multipliers
        for i_level in reversed(range(len(channel_mults))):
            ch = ch_levels[i_level]
            use_attn = i_level in attention_levels
            
            # First block combines features from down_path
            input_ch_with_skip = (ch_levels[i_level + 1] if i_level < len(channel_mults) - 1 else ch) + ch
            
            # DDPM block after skip connection
            self.up_path.append(
                DDPMBlock(
                    input_ch_with_skip, ch,
                    temb_dim=self.temb_dim,
                    num_blocks=self.num_res_blocks[i_level] + 1,  # +1 for the skip connection block
                    use_attn=use_attn,
                    attn_heads=attention_heads,
                    dropout=dropout,
                    groups=groups,
                    activation=activation,
                    use_scale_shift_norm=use_scale_shift_norm
                )
            )
            
            # Add upsampling except for the first level
            if i_level > 0:
                self.up_path.append(
                    Upsample(
                        ch, 
                        with_conv=resamp_with_conv,
                        mode=interpolation_mode
                    )
                )
        
        # Output layers
        self.norm_out = nn.GroupNorm(groups, ch_levels[0])
        self.conv_out = nn.Conv2d(ch_levels[0], out_channels, kernel_size=3, padding=1)
        
        # Zero out the last layer weights and biases
        if self.init_scale == 0:
            nn.init.zeros_(self.conv_out.weight)
            nn.init.zeros_(self.conv_out.bias)
        else:
            nn.init.constant_(self.conv_out.weight, self.init_scale)
            nn.init.constant_(self.conv_out.bias, 0.0)
    
    def forward(
        self, 
        x: torch.Tensor, 
        t: torch.Tensor, 
        y: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with temporal embedding and class conditioning.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            t: Time-step tensor of shape [B]
            y: Optional class labels tensor of shape [B]

        Returns:
            Output tensor after denoising
        """
        # Get time embeddings
        temb = self.time_embed(t)
        
        # Add class conditioning if enabled
        if self.label_embed is not None and y is not None:
            temb = temb + self.label_embed(y)

        # Initial convolution
        h = self.conv_in(x)
        
        # Store features for skip connections
        skip_connections = []
        
        # Downsampling path
        for i, module in enumerate(self.down_path):
            if isinstance(module, DDPMBlock):
                h = module(h, temb)
                skip_connections.append(h)
            else:  # Downsample
                h = module(h)
        
        # Middle block
        h = self.middle_block(h, temb)
        
        # Upsampling path with skip connections
        for i, module in enumerate(self.up_path):
            if isinstance(module, DDPMBlock):
                # Get skip connection and concatenate
                skip = skip_connections.pop()
                
                # Ensure dimensions match for concatenation
                if h.shape[2:] != skip.shape[2:]:
                    h = F.interpolate(h, size=skip.shape[2:], mode=self.interpolation_mode)
                
                # Concatenate along channel dimension
                h = torch.cat([h, skip], dim=1)
                
                # Process through DDPM block
                h = module(h, temb)
            else:  # Upsample
                h = module(h)
        
        # Output projection
        h = self.norm_out(h)
        h = self.activation(h)
        h = self.conv_out(h)
        
        # Scale by marginal probability standard deviation
        h = h / self.marginal_prob_std(t)[:, None, None, None]
        
        return h

    def get_config(self):
        """
        Returns the configuration of the model as a dictionary.
        """
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "base_channels": self.base_channels,
            "channel_mults": self.channel_mults,
            "num_res_blocks": self.num_res_blocks,
            "attention_levels": self.attention_levels,
            "attention_heads": self.attention_heads,
            "dropout": self.dropout,
            "resamp_with_conv": self.resamp_with_conv,
            "num_classes": self.num_classes,
            "activation": self.activation.__class__.__name__,
            "groups": self.groups,
            "use_scale_shift_norm": self.use_scale_shift_norm,
            "init_scale": self.init_scale,
            "interpolation_mode": self.interpolation_mode
        }

    def compute_elbo(self, x):
        # Aproximación de la ELBO como en el paper DDPM
        loss = 0
        for t in range(self.num_timesteps):
            noise = torch.randn_like(x)
            x_t = self.q_sample(x, t, noise)
            pred = self(x_t, t)
            loss += ((pred - noise)**2).mean(dim=(1, 2, 3))
        return loss  # Esto es una cota de -log p(x)

    def log_prob(self, x):
        return -self.compute_elbo(x)