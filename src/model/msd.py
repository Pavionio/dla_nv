import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class ScaleDiscriminator(nn.Module):
    def __init__(
        self,
        channels=(1, 16, 64, 256, 1024, 1024, 1024, 1024),
        kernel_sizes=(15, 41, 41, 41, 41, 41, 5),
        strides=(1, 2, 2, 4, 4, 1, 1),
        groups=(1, 4, 16, 64, 256, 256, 1),
        norm="weight",
    ):
        super().__init__()
        norm = weight_norm if norm == "weight" else spectral_norm
        self.blocks = nn.ModuleList()
        for i in range(len(kernel_sizes)):
            self.blocks.append(
                norm(
                    nn.Conv1d(
                        in_channels=channels[i],
                        out_channels=channels[i + 1],
                        kernel_size=kernel_sizes[i],
                        stride=strides[i],
                        groups=groups[i],
                        padding=(kernel_sizes[i] - 1) // 2,
                    )
                )
            )
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.conv = norm(nn.Conv1d(channels[-1], 1, kernel_size=3, padding=1))
        self.flatten = nn.Flatten()

    def forward(self, x):
        feature_maps = []
        for block in self.blocks:
            x = self.leaky_relu(block(x))
            feature_maps.append(x)
        x = self.conv(x)
        feature_maps.append(x)
        return self.flatten(x), feature_maps


class MSD(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                ScaleDiscriminator(norm="spectral"),
                ScaleDiscriminator(norm="weight"),
                ScaleDiscriminator(norm="weight"),
            ]
        )

        self.pool = nn.AvgPool1d(4, 2, 1)

    def forward(self, x):
        scores = []
        feature_maps = []

        for i, discriminator in enumerate(self.discriminators):
            if i > 0:
                x = self.pool(x)
            score, feature_map = discriminator(x)
            scores.append(score)
            feature_maps.append(feature_map)

        return scores, feature_maps

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
