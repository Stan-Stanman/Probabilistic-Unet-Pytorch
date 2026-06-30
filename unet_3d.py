import torch.nn as nn

from unet_blocks_3d import DownConvBlock3D, UpConvBlock3D


class Unet3D(nn.Module):
    """3D U-Net backbone used by the probabilistic AMCA3D model."""

    def __init__(self, input_channels, num_filters, apply_last_layer=False, padding=True):
        super(Unet3D, self).__init__()
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.apply_last_layer = apply_last_layer

        self.contracting_path = nn.ModuleList()
        for i in range(len(self.num_filters)):
            in_ch = self.input_channels if i == 0 else out_ch
            out_ch = self.num_filters[i]
            pool = i != 0
            self.contracting_path.append(DownConvBlock3D(in_ch, out_ch, padding=padding, pool=pool))

        self.upsampling_path = nn.ModuleList()
        n = len(self.num_filters) - 2
        for i in range(n, -1, -1):
            in_ch = out_ch + self.num_filters[i]
            out_ch = self.num_filters[i]
            self.upsampling_path.append(UpConvBlock3D(in_ch, out_ch, padding=padding, bilinear=True))

        if self.apply_last_layer:
            self.last_layer = nn.Conv3d(out_ch, 1, kernel_size=1)

    def forward(self, x):
        blocks = []
        for i, down in enumerate(self.contracting_path):
            x = down(x)
            if i != len(self.contracting_path) - 1:
                blocks.append(x)

        for i, up in enumerate(self.upsampling_path):
            x = up(x, blocks[-i - 1])

        if self.apply_last_layer:
            x = self.last_layer(x)
        return x
