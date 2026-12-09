import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        self.blocks = nn.ModuleList()
        channels = 1
        self.leaky_relu = nn.LeakyReLU(0.1)
        for i in range(1, 5):
            out_channels = 2 ** (5 + i)
            self.blocks.append(
                weight_norm(
                    nn.Conv2d(
                        channels, out_channels, (5, 1), stride=(3, 1), padding=(2, 0)
                    )
                )
            )
            channels = out_channels
        self.conv1 = weight_norm(nn.Conv2d(channels, 1024, (5, 1), padding=(2, 0)))
        self.conv2 = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))
        self.flatten = nn.Flatten()

    def forward(self, x):
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - T % self.period), mode="reflect")
        x = x.reshape(B, C, -1, self.period)

        feature_maps = []
        for block in self.blocks:
            x = self.leaky_relu(block(x))
            feature_maps.append(x)
        x = self.leaky_relu(self.conv1(x))
        feature_maps.append(x)
        x = self.conv2(x)
        feature_maps.append(x)
        return self.flatten(x), feature_maps


class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()

        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(period) for period in periods]
        )

    def forward(self, x):
        scores = []
        feature_maps = []

        for discriminator in self.discriminators:
            score, feature_map = discriminator(x)
            scores.append(score)
            feature_maps.append(feature_map)

        return scores, feature_maps
