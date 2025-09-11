############
# AUTHOR: An Jiaoyang (Modified for PyTorch)
# DATE: 2018-10-11
############
"""Deformable Convolutional Layer - PyTorch Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DeformableConv2d(nn.Module):
    """PyTorch implementation of Deformable Convolution 2D
    
    Equivalent to the TensorFlow version with proper 2D support
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding='same',
                 dilation=1,
                 num_deformable_group=None,
                 bias=True,
                 **kwargs):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (filters)
            kernel_size: Kernel size (int or tuple)
            stride: Stride (int or tuple)
            padding: Padding mode ('same' or 'valid')
            dilation: Dilation rate (int or tuple)
            num_deformable_group: Number of deformable groups
            bias: Whether to use bias
        """
        super(DeformableConv2d, self).__init__()
        
        # Ensure kernel_size, stride, dilation are tuples
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
            
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_bias = bias
        
        if num_deformable_group is None:
            num_deformable_group = out_channels
        if out_channels % num_deformable_group != 0:
            raise ValueError('"out_channels" mod "num_deformable_group" must be zero')
        self.num_deformable_group = num_deformable_group
        
        # Create offset convolution layer
        offset_channels = kernel_size[0] * kernel_size[1] * num_deformable_group * 2  # 2 for x,y
        self.offset_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=offset_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,  # We'll handle padding manually
            dilation=dilation,
            bias=True
        )
        
        # Initialize offset layer with zeros (like TensorFlow version)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        
        # Main convolution weights for depthwise convolution
        self.weight = nn.Parameter(torch.randn(out_channels * in_channels, 1, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Initialize weights
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch, channels, height, width]
        Returns:
            Output tensor of shape [batch, out_channels, out_height, out_width]
        """
        # Add padding if needed
        x_padded = self._pad_input(x)
        
        # Get offset - shape [batch, offset_channels, out_h, out_w]
        offset = self.offset_conv(x_padded)
        
        batch_size, _, in_h, in_w = x_padded.shape
        _, _, out_h, out_w = offset.shape
        filter_h, filter_w = self.kernel_size
        
        # Reshape offset to [batch, out_h, out_w, filter_h * filter_w * num_groups, 2]
        offset = offset.permute(0, 2, 3, 1)  # [batch, out_h, out_w, offset_channels]
        offset = offset.view(batch_size, out_h, out_w, -1, 2)
        
        # Split into y and x offsets
        y_offset = offset[..., 0]  # [batch, out_h, out_w, filter_h * filter_w * num_groups]
        x_offset = offset[..., 1]
        
        # Get base grid coordinates
        y_base, x_base = self._get_conv_indices(x_padded.shape[2:], out_h, out_w)
        y_base = y_base.to(x.device).float()
        x_base = x_base.to(x.device).float()
        
        # Expand for batch and groups
        y_base = y_base.unsqueeze(0).unsqueeze(-1)  # [1, out_h, out_w, filter_h * filter_w, 1]
        x_base = x_base.unsqueeze(0).unsqueeze(-1)
        
        # Tile for batch size and deformable groups
        y_base = y_base.expand(batch_size, -1, -1, -1, self.num_deformable_group)
        x_base = x_base.expand(batch_size, -1, -1, -1, self.num_deformable_group)
        
        # Reshape to match offset shape
        y_base = y_base.reshape(batch_size, out_h, out_w, -1)
        x_base = x_base.reshape(batch_size, out_h, out_w, -1)
        
        # Add offsets to base coordinates
        y_coords = y_base + y_offset
        x_coords = x_base + x_offset
        
        # Clip coordinates to valid range
        y_coords = torch.clamp(y_coords, 0, in_h - 1)
        x_coords = torch.clamp(x_coords, 0, in_w - 1)
        
        # Bilinear interpolation
        y0 = torch.floor(y_coords).long()
        x0 = torch.floor(x_coords).long()
        y1 = torch.clamp(y0 + 1, 0, in_h - 1)
        x1 = torch.clamp(x0 + 1, 0, in_w - 1)
        
        # Get pixel values at four corners
        x_padded_flat = x_padded.permute(0, 2, 3, 1)  # [batch, h, w, channels]
        p00 = self._get_pixel_values(x_padded_flat, y0, x0)
        p01 = self._get_pixel_values(x_padded_flat, y0, x1)
        p10 = self._get_pixel_values(x_padded_flat, y1, x0)
        p11 = self._get_pixel_values(x_padded_flat, y1, x1)
        
        # Compute interpolation weights
        y0_f = y0.float()
        x0_f = x0.float()
        y1_f = y1.float()
        x1_f = x1.float()
        
        w00 = (y1_f - y_coords) * (x1_f - x_coords)
        w01 = (y1_f - y_coords) * (x_coords - x0_f)
        w10 = (y_coords - y0_f) * (x1_f - x_coords)
        w11 = (y_coords - y0_f) * (x_coords - x0_f)
        
        # Expand weights for channels
        w00 = w00.unsqueeze(-1)
        w01 = w01.unsqueeze(-1)
        w10 = w10.unsqueeze(-1)
        w11 = w11.unsqueeze(-1)
        
        # Bilinear interpolation
        interpolated = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11
        
        # Reshape for depthwise convolution
        # interpolated: [batch, out_h, out_w, filter_h * filter_w * num_groups, in_channels]
        interpolated = interpolated.view(batch_size, out_h, out_w, filter_h, filter_w, self.num_deformable_group, self.in_channels)
        interpolated = interpolated.permute(0, 1, 3, 2, 4, 5, 6)  # [batch, out_h, filter_h, out_w, filter_w, num_groups, in_channels]
        interpolated = interpolated.reshape(batch_size, out_h * filter_h, out_w * filter_w, self.num_deformable_group, self.in_channels)
        
        # Copy channels to same group
        feat_in_group = self.out_channels // self.num_deformable_group
        interpolated = interpolated.repeat(1, 1, 1, 1, feat_in_group)
        interpolated = interpolated.view(batch_size, out_h * filter_h, out_w * filter_w, -1)
        
        # Convert to NCHW format for depthwise conv
        interpolated = interpolated.permute(0, 3, 1, 2)  # [batch, channels, height, width]
        
        # Apply depthwise convolution
        output = F.conv2d(
            interpolated,
            self.weight,
            bias=None,
            stride=(filter_h, filter_w),
            padding=0,
            groups=self.out_channels * self.in_channels
        )
        
        # Reshape and sum over input channels
        output = output.view(batch_size, self.out_channels, self.in_channels, out_h, out_w)
        output = output.sum(dim=2)  # Sum over input channels
        
        # Add bias if used
        if self.use_bias:
            output = output + self.bias.view(1, -1, 1, 1)
            
        return output

    def _pad_input(self, x):
        """Add padding to input if needed"""
        if self.padding == 'same':
            batch, channels, in_h, in_w = x.shape
            
            # Calculate required padding
            pad_h = max(0, (in_h - 1) * self.stride[0] + 
                       (self.kernel_size[0] - 1) * self.dilation[0] + 1 - in_h)
            pad_w = max(0, (in_w - 1) * self.stride[1] + 
                       (self.kernel_size[1] - 1) * self.dilation[1] + 1 - in_w)
            
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            
            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, [pad_left, pad_right, pad_top, pad_bottom])
                
        return x

    def _get_conv_indices(self, input_size, out_h, out_w):
        """Get the base coordinates for convolution"""
        in_h, in_w = input_size
        filter_h, filter_w = self.kernel_size
        
        # Create coordinate grids
        y_coords = []
        x_coords = []
        
        for i in range(out_h):
            for j in range(out_w):
                start_y = i * self.stride[0]
                start_x = j * self.stride[1]
                
                for fi in range(filter_h):
                    for fj in range(filter_w):
                        y = start_y + fi * self.dilation[0]
                        x = start_x + fj * self.dilation[1]
                        y_coords.append(y)
                        x_coords.append(x)
        
        y_coords = torch.tensor(y_coords).view(out_h, out_w, filter_h * filter_w)
        x_coords = torch.tensor(x_coords).view(out_h, out_w, filter_h * filter_w)
        
        return y_coords, x_coords

    def _get_pixel_values(self, inputs, y_coords, x_coords):
        """Extract pixel values using bilinear sampling"""
        batch_size = inputs.shape[0]
        height = inputs.shape[1]
        width = inputs.shape[2]
        channels = inputs.shape[3]
        
        # Create batch indices
        batch_idx = torch.arange(batch_size, device=inputs.device)
        batch_idx = batch_idx.view(batch_size, 1, 1, 1)
        batch_idx = batch_idx.expand_as(y_coords)
        
        # Flatten indices for gathering
        batch_flat = batch_idx.flatten()
        y_flat = y_coords.flatten()
        x_flat = x_coords.flatten()
        
        # Use advanced indexing to gather pixel values
        pixel_values = inputs[batch_flat, y_flat, x_flat]
        
        # Reshape back to original dimensions
        return pixel_values.view(*y_coords.shape, channels)


# Test the implementation
if __name__ == '__main__':
    # Test with 2D input
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create layer and input
    layer = DeformableConv2d(
        in_channels=3, 
        out_channels=32, 
        kernel_size=3, 
        stride=1,
        padding='same',
        num_deformable_group=8
    ).to(device)
    
    # Test input: batch_size=2, channels=3, height=16, width=16
    inputs = torch.randn(2, 3, 16, 16).to(device)
    
    print(f"Input shape: {inputs.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = layer(inputs)
        print(f"Output shape: {output.shape}")
        
    print("Test completed successfully!")