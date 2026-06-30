import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import init_weights


class DownConvBlock3D(nn.Module):
    """Three 3D convolutions with ReLU and optional average pooling."""

    def __init__(self, input_dim, output_dim, padding, pool=True):
        super(DownConvBlock3D, self).__init__()
        layers = []
        if pool:
            layers.append(nn.AvgPool3d(kernel_size=2, stride=2, padding=0, ceil_mode=True))

        layers.append(nn.Conv3d(input_dim, output_dim, kernel_size=3, stride=1, padding=int(padding)))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv3d(output_dim, output_dim, kernel_size=3, stride=1, padding=int(padding)))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv3d(output_dim, output_dim, kernel_size=3, stride=1, padding=int(padding)))
        layers.append(nn.ReLU(inplace=True))

        self.layers = nn.Sequential(*layers)
        self.layers.apply(init_weights)

    def forward(self, x):
        return self.layers(x)


class UpConvBlock3D(nn.Module):
    """Upsample and fuse skip features, then apply a 3D conv block."""

    def __init__(self, input_dim, output_dim, padding, bilinear=True):
        super(UpConvBlock3D, self).__init__()
        self.bilinear = bilinear

        if not self.bilinear:
            self.upconv_layer = nn.ConvTranspose3d(input_dim, output_dim, kernel_size=2, stride=2)
            self.upconv_layer.apply(init_weights)

        self.conv_block = DownConvBlock3D(input_dim, output_dim, padding=padding, pool=False)

    def forward(self, x, bridge):
        if self.bilinear:
            up = F.interpolate(x, mode="trilinear", scale_factor=2, align_corners=True)
        else:
            up = self.upconv_layer(x)

        # Crop to smallest common shape if pooling/ceil_mode created one-voxel mismatches.
        d = min(up.shape[2], bridge.shape[2])
        h = min(up.shape[3], bridge.shape[3])
        w = min(up.shape[4], bridge.shape[4])
        up = up[:, :, :d, :h, :w]
        bridge = bridge[:, :, :d, :h, :w]

        out = torch.cat([up, bridge], dim=1)
        return self.conv_block(out)
