############
# LSTM-based Deformable Convolution Implementation
############
"""Deformable Convolutional Layer with LSTM-based Offset Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LSTMDeformableConv2d(nn.Module):
    """Deformable Convolution with LSTM-based offset prediction
    
    The LSTM processes spatial sequences to predict more context-aware offsets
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
                 lstm_hidden_size=64,
                 lstm_num_layers=1,
                 lstm_bidirectional=True,
                 offset_mode='spatial_scan',  # 'spatial_scan', 'channel_scan', 'hybrid'
                 **kwargs):
        """
        Args:
            lstm_hidden_size: Hidden size of LSTM
            lstm_num_layers: Number of LSTM layers
            lstm_bidirectional: Whether to use bidirectional LSTM
            offset_mode: How to scan the feature map for LSTM
                - 'spatial_scan': Scan spatially (row-wise or column-wise)
                - 'channel_scan': Scan across channels
                - 'hybrid': Use both spatial and channel information
        """
        super(LSTMDeformableConv2d, self).__init__()
        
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
        self.offset_mode = offset_mode
        
        if num_deformable_group is None:
            num_deformable_group = out_channels
        if out_channels % num_deformable_group != 0:
            raise ValueError('"out_channels" mod "num_deformable_group" must be zero')
        self.num_deformable_group = num_deformable_group
        
        # Calculate required offset channels
        self.offset_channels = kernel_size[0] * kernel_size[1] * num_deformable_group * 2
        
        # LSTM configuration
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_num_layers = lstm_num_layers
        self.lstm_bidirectional = lstm_bidirectional
        lstm_output_size = lstm_hidden_size * (2 if lstm_bidirectional else 1)
        
        # Build LSTM-based offset predictor based on mode
        if offset_mode == 'spatial_scan':
            self._build_spatial_lstm()
        elif offset_mode == 'channel_scan':
            self._build_channel_lstm()
        elif offset_mode == 'hybrid':
            self._build_hybrid_lstm()
        else:
            raise ValueError(f"Unknown offset_mode: {offset_mode}")
        
        # Main convolution weights for depthwise convolution
        self.weight = nn.Parameter(torch.randn(out_channels * in_channels, 1, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Initialize weights
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        
    def _build_spatial_lstm(self):
        """Build LSTM that scans spatially across the feature map"""
        # Input projection: project input channels to LSTM input size
        self.input_proj = nn.Linear(self.in_channels, self.lstm_hidden_size)
        
        # Row-wise LSTM (processes each row)
        self.row_lstm = nn.LSTM(
            input_size=self.lstm_hidden_size,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
            bidirectional=self.lstm_bidirectional,
            batch_first=True
        )
        
        # Column-wise LSTM (processes each column)
        self.col_lstm = nn.LSTM(
            input_size=self.lstm_hidden_size * (2 if self.lstm_bidirectional else 1),
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
            bidirectional=self.lstm_bidirectional,
            batch_first=True
        )
        
        # Final projection to offset channels
        final_lstm_size = self.lstm_hidden_size * (2 if self.lstm_bidirectional else 1)
        self.offset_proj = nn.Linear(final_lstm_size, self.offset_channels)
        
    def _build_channel_lstm(self):
        """Build LSTM that processes channel information"""
        # LSTM processes across channels for each spatial location
        self.channel_lstm = nn.LSTM(
            input_size=self.in_channels,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
            bidirectional=self.lstm_bidirectional,
            batch_first=True
        )
        
        # Spatial convolution to combine spatial context
        lstm_output_size = self.lstm_hidden_size * (2 if self.lstm_bidirectional else 1)
        self.spatial_conv = nn.Conv2d(lstm_output_size, self.offset_channels, 
                                    kernel_size=3, padding=1)
        
    def _build_hybrid_lstm(self):
        """Build hybrid LSTM using both spatial and channel information"""
        # Channel processing LSTM
        self.channel_lstm = nn.LSTM(
            input_size=self.in_channels,
            hidden_size=self.lstm_hidden_size // 2,
            num_layers=self.lstm_num_layers,
            bidirectional=self.lstm_bidirectional,
            batch_first=True
        )
        
        # Spatial processing components
        channel_lstm_size = (self.lstm_hidden_size // 2) * (2 if self.lstm_bidirectional else 1)
        self.spatial_proj = nn.Linear(channel_lstm_size, self.lstm_hidden_size // 2)
        
        self.spatial_lstm = nn.LSTM(
            input_size=self.lstm_hidden_size // 2,
            hidden_size=self.lstm_hidden_size // 2,
            num_layers=self.lstm_num_layers,
            bidirectional=self.lstm_bidirectional,
            batch_first=True
        )
        
        # Combine and project to offsets
        final_size = (self.lstm_hidden_size // 2) * (2 if self.lstm_bidirectional else 1)
        self.offset_proj = nn.Linear(final_size * 2, self.offset_channels)  # *2 for channel + spatial

    def _predict_offsets_spatial(self, x):
        """Predict offsets using spatial scanning LSTM"""
        batch_size, channels, height, width = x.shape
        
        # Project input channels
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, channels)  # [B*H*W, C]
        x_proj = self.input_proj(x_flat)  # [B*H*W, hidden_size]
        x_proj = x_proj.view(batch_size, height, width, -1)
        
        # Process each row with LSTM
        row_outputs = []
        for h in range(height):
            row_data = x_proj[:, h, :, :]  # [B, W, hidden_size]
            row_out, _ = self.row_lstm(row_data)  # [B, W, lstm_output_size]
            row_outputs.append(row_out)
        
        # Stack row outputs: [B, H, W, lstm_output_size]
        row_features = torch.stack(row_outputs, dim=1)
        
        # Process each column with LSTM
        col_outputs = []
        for w in range(width):
            col_data = row_features[:, :, w, :]  # [B, H, lstm_output_size]
            col_out, _ = self.col_lstm(col_data)  # [B, H, lstm_output_size]
            col_outputs.append(col_out)
        
        # Stack column outputs: [B, H, W, lstm_output_size]
        spatial_features = torch.stack(col_outputs, dim=2)
        
        # Project to offsets
        offsets = self.offset_proj(spatial_features)  # [B, H, W, offset_channels]
        return offsets.permute(0, 3, 1, 2)  # [B, offset_channels, H, W]
    
    def _predict_offsets_channel(self, x):
        """Predict offsets using channel scanning LSTM"""
        batch_size, channels, height, width = x.shape
        
        # Reshape for channel-wise processing: [B*H*W, C]
        x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, 1, channels)
        
        # Process channels with LSTM
        lstm_out, _ = self.channel_lstm(x_reshaped)  # [B*H*W, 1, lstm_output_size]
        lstm_out = lstm_out.squeeze(1)  # [B*H*W, lstm_output_size]
        
        # Reshape back to spatial dimensions
        lstm_features = lstm_out.view(batch_size, height, width, -1)
        lstm_features = lstm_features.permute(0, 3, 1, 2)  # [B, lstm_output_size, H, W]
        
        # Apply spatial convolution for final offsets
        offsets = self.spatial_conv(lstm_features)  # [B, offset_channels, H, W]
        return offsets
    
    def _predict_offsets_hybrid(self, x):
        """Predict offsets using hybrid approach"""
        batch_size, channels, height, width = x.shape
        
        # Channel processing
        x_reshaped = x.permute(0, 2, 3, 1).reshape(-1, 1, channels)
        channel_lstm_out, _ = self.channel_lstm(x_reshaped)
        channel_features = channel_lstm_out.squeeze(1)  # [B*H*W, channel_lstm_size]
        
        # Spatial processing
        spatial_input = self.spatial_proj(channel_features) # [B*H*W, spatial_hidden_size]
        spatial_input = spatial_input.view(batch_size * height, width, -1)
        spatial_lstm_out, _ = self.spatial_lstm(spatial_input)  # [B*H, W, spatial_lstm_size]
        spatial_features = spatial_lstm_out.reshape(batch_size, height, width, -1)
        
        # Reshape channel features for concatenation
        channel_features = channel_features.view(batch_size, height, width, -1)
        
        # Combine channel and spatial features
        combined_features = torch.cat([channel_features, spatial_features], dim=-1)
        
        # Project to offsets
        offsets = self.offset_proj(combined_features)  # [B, H, W, offset_channels]
        return offsets.permute(0, 3, 1, 2)  # [B, offset_channels, H, W]

    def forward(self, x):
        """Forward pass with LSTM-based offset prediction"""
        # Add padding if needed
        x_padded = self._pad_input(x)
        
        # Predict offsets using LSTM
        if self.offset_mode == 'spatial_scan':
            offset = self._predict_offsets_spatial(x_padded)
        elif self.offset_mode == 'channel_scan':
            offset = self._predict_offsets_channel(x_padded)
        elif self.offset_mode == 'hybrid':
            offset = self._predict_offsets_hybrid(x_padded)
        
        # Apply stride to get correct output size
        if self.stride != (1, 1):
            offset = F.avg_pool2d(offset, kernel_size=self.stride, stride=self.stride)
        
        batch_size, _, in_h, in_w = x_padded.shape
        _, _, out_h, out_w = offset.shape
        filter_h, filter_w = self.kernel_size
        
        # Rest of the deformable convolution logic (same as before)
        # Reshape offset to [batch, out_h, out_w, filter_h * filter_w * num_groups, 2]
        offset = offset.permute(0, 2, 3, 1)
        offset = offset.view(batch_size, out_h, out_w, -1, 2)
        
        # Split into y and x offsets
        y_offset = offset[..., 0]
        x_offset = offset[..., 1]
        
        # Get base grid coordinates
        y_base, x_base = self._get_conv_indices(x_padded.shape[2:], out_h, out_w)
        y_base = y_base.to(x.device).float()
        x_base = x_base.to(x.device).float()
        
        # Expand for batch and groups
        y_base = y_base.unsqueeze(0).unsqueeze(-1)
        x_base = x_base.unsqueeze(0).unsqueeze(-1)
        
        y_base = y_base.expand(batch_size, -1, -1, -1, self.num_deformable_group)
        x_base = x_base.expand(batch_size, -1, -1, -1, self.num_deformable_group)
        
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
        x_padded_flat = x_padded.permute(0, 2, 3, 1)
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
        interpolated = interpolated.view(batch_size, out_h, out_w, filter_h, filter_w, self.num_deformable_group, self.in_channels)
        interpolated = interpolated.permute(0, 1, 3, 2, 4, 5, 6)
        interpolated = interpolated.reshape(batch_size, out_h * filter_h, out_w * filter_w, self.num_deformable_group, self.in_channels)
        
        # Copy channels to same group
        feat_in_group = self.out_channels // self.num_deformable_group
        interpolated = interpolated.repeat(1, 1, 1, 1, feat_in_group)
        interpolated = interpolated.view(batch_size, out_h * filter_h, out_w * filter_w, -1)
        
        # Convert to NCHW format for depthwise conv
        interpolated = interpolated.permute(0, 3, 1, 2)
        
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
        output = output.sum(dim=2)
        
        # Add bias if used
        if self.use_bias:
            output = output + self.bias.view(1, -1, 1, 1)
            
        return output

    # Include all the helper methods from the previous implementation
    def _pad_input(self, x):
        """Add padding to input if needed"""
        if self.padding == 'same':
            batch, channels, in_h, in_w = x.shape
            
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
        
        batch_idx = torch.arange(batch_size, device=inputs.device)
        batch_idx = batch_idx.view(batch_size, 1, 1, 1)
        batch_idx = batch_idx.expand_as(y_coords)
        
        batch_flat = batch_idx.flatten()
        y_flat = y_coords.flatten()
        x_flat = x_coords.flatten()
        
        pixel_values = inputs[batch_flat, y_flat, x_flat]
        
        return pixel_values.view(*y_coords.shape, channels)


# Test the LSTM-based implementation
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different modes
    modes = ['spatial_scan', 'channel_scan', 'hybrid']
    
    for mode in modes:
        print(f"\n=== Testing {mode} mode ===")
        
        # Create layer
        layer = LSTMDeformableConv2d(
            in_channels=3, 
            out_channels=16, 
            kernel_size=3, 
            stride=1,
            padding='same',
            num_deformable_group=4,
            lstm_hidden_size=32,
            lstm_num_layers=1,
            lstm_bidirectional=True,
            offset_mode=mode
        ).to(device)
        
        # Test input
        inputs = torch.randn(2, 3, 8, 8).to(device)
        
        print(f"Input shape: {inputs.shape}")
        
        # Forward pass
        with torch.no_grad():
            output = layer(inputs)
            print(f"Output shape: {output.shape}")
            
        # Count parameters
        total_params = sum(p.numel() for p in layer.parameters())
        lstm_params = sum(p.numel() for name, p in layer.named_parameters() if 'lstm' in name)
        print(f"Total parameters: {total_params:,}")
        print(f"LSTM parameters: {lstm_params:,} ({lstm_params/total_params*100:.1f}%)")
        
        print("✓ Test passed!")
    
    print("\n=== All tests completed successfully! ===")