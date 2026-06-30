import torch
import torch.nn as nn
from torch.distributions import Independent, Normal, kl

from unet_blocks_3d import DownConvBlock3D
from unet_3d import Unet3D
from utils import init_weights, init_weights_orthogonal_normal


class Encoder3D(nn.Module):
    """3D encoder used by prior and posterior latent heads."""

    def __init__(self, input_channels, num_filters, no_convs_per_block, padding=True, posterior=False):
        super(Encoder3D, self).__init__()
        self.input_channels = input_channels + (1 if posterior else 0)
        self.num_filters = num_filters

        layers = []
        for i in range(len(self.num_filters)):
            in_ch = self.input_channels if i == 0 else out_ch
            out_ch = self.num_filters[i]
            if i != 0:
                layers.append(nn.AvgPool3d(kernel_size=2, stride=2, padding=0, ceil_mode=True))
            layers.append(nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=int(padding)))
            layers.append(nn.ReLU(inplace=True))
            for _ in range(no_convs_per_block - 1):
                layers.append(nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=int(padding)))
                layers.append(nn.ReLU(inplace=True))

        self.layers = nn.Sequential(*layers)
        self.layers.apply(init_weights)

    def forward(self, x):
        return self.layers(x)


class AxisAlignedConvGaussian3D(nn.Module):
    """3D Gaussian latent head with diagonal covariance."""

    def __init__(self, input_channels, num_filters, no_convs_per_block, latent_dim, posterior=False):
        super(AxisAlignedConvGaussian3D, self).__init__()
        self.latent_dim = latent_dim
        self.posterior = posterior
        self.encoder = Encoder3D(
            input_channels=input_channels,
            num_filters=num_filters,
            no_convs_per_block=no_convs_per_block,
            padding=True,
            posterior=posterior,
        )
        self.conv_layer = nn.Conv3d(num_filters[-1], 2 * latent_dim, kernel_size=1, stride=1)
        nn.init.kaiming_normal_(self.conv_layer.weight, mode="fan_in", nonlinearity="relu")
        nn.init.normal_(self.conv_layer.bias)

    def forward(self, x, segm=None):
        if segm is not None:
            x = torch.cat((x, segm), dim=1)

        encoding = self.encoder(x)
        # Global average pooling in 3D to keep one latent vector per sample.
        encoding = torch.mean(encoding, dim=2, keepdim=True)
        encoding = torch.mean(encoding, dim=3, keepdim=True)
        encoding = torch.mean(encoding, dim=4, keepdim=True)

        mu_log_sigma = self.conv_layer(encoding).squeeze(4).squeeze(3).squeeze(2)
        mu = mu_log_sigma[:, : self.latent_dim]
        log_sigma = mu_log_sigma[:, self.latent_dim :]

        return Independent(Normal(loc=mu, scale=torch.exp(log_sigma)), 1)


class Fcomb3D(nn.Module):
    """Combines 3D U-Net features and latent sample with 1x1x1 convolutions."""

    def __init__(self, num_filters, latent_dim, no_convs_fcomb=4):
        super(Fcomb3D, self).__init__()
        self.num_filters = num_filters
        self.latent_dim = latent_dim

        layers = [
            nn.Conv3d(self.num_filters[0] + self.latent_dim, self.num_filters[0], kernel_size=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(no_convs_fcomb - 2):
            layers.append(nn.Conv3d(self.num_filters[0], self.num_filters[0], kernel_size=1))
            layers.append(nn.ReLU(inplace=True))
        self.layers = nn.Sequential(*layers)

        self.occupancy_head = nn.Conv3d(self.num_filters[0], 1, kernel_size=1)
        self.boundary_head = nn.Conv3d(self.num_filters[0], 1, kernel_size=1)
        self.quat_head = nn.Conv3d(self.num_filters[0], 4, kernel_size=1)

        self.layers.apply(init_weights_orthogonal_normal)
        self.occupancy_head.apply(init_weights_orthogonal_normal)
        self.boundary_head.apply(init_weights_orthogonal_normal)
        self.quat_head.apply(init_weights_orthogonal_normal)

    def forward(self, feature_map, z):
        z = z[:, :, None, None, None]
        z = z.expand(-1, -1, feature_map.shape[2], feature_map.shape[3], feature_map.shape[4])
        fused = torch.cat((feature_map, z), dim=1)
        fused = self.layers(fused)
        return {
            "occupancy_logits": self.occupancy_head(fused),
            "boundary_logits": self.boundary_head(fused),
            "quat_raw": self.quat_head(fused),
        }


class ProbabilisticUnet3DStrategyA(nn.Module):
    """Probabilistic 3D U-Net for Strategy A (occupancy, boundary, quaternion)."""

    def __init__(self, input_channels, num_filters, latent_dim=6, no_convs_fcomb=4, beta=10.0):
        super(ProbabilisticUnet3DStrategyA, self).__init__()
        self.input_channels = input_channels
        self.num_filters = num_filters
        self.latent_dim = latent_dim
        self.no_convs_per_block = 3
        self.beta = beta

        self.unet = Unet3D(input_channels=input_channels, num_filters=num_filters, apply_last_layer=False, padding=True)
        self.prior = AxisAlignedConvGaussian3D(
            input_channels=input_channels,
            num_filters=num_filters,
            no_convs_per_block=self.no_convs_per_block,
            latent_dim=latent_dim,
            posterior=False,
        )
        self.posterior = AxisAlignedConvGaussian3D(
            input_channels=input_channels,
            num_filters=num_filters,
            no_convs_per_block=self.no_convs_per_block,
            latent_dim=latent_dim,
            posterior=True,
        )
        self.fcomb = Fcomb3D(num_filters=num_filters, latent_dim=latent_dim, no_convs_fcomb=no_convs_fcomb)

        self.unet_features = None
        self.prior_latent_space = None
        self.posterior_latent_space = None

    def forward(self, x, segm=None, training=True):
        if training:
            if segm is None:
                raise ValueError("segm must be provided when training=True")
            self.posterior_latent_space = self.posterior(x, segm=segm)
        self.prior_latent_space = self.prior(x)
        self.unet_features = self.unet(x)

    def reconstruct(self, z):
        return self.fcomb(self.unet_features, z)

    def sample_from_prior(self):
        z = self.prior_latent_space.rsample()
        return self.reconstruct(z)

    def sample_from_posterior(self):
        z = self.posterior_latent_space.rsample()
        return self.reconstruct(z)

    def kl_divergence(self):
        return kl.kl_divergence(self.posterior_latent_space, self.prior_latent_space)
