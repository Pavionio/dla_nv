import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations):
        super().__init__()
        self.blocks = nn.ModuleList()

        for group in dilations:
            block = []
            for dilation in group:
                padding = (kernel_size - 1) * dilation // 2
                block.append(nn.LeakyReLU(0.1))
                block.append(
                    weight_norm(
                        nn.Conv1d(
                            channels,
                            channels,
                            kernel_size,
                            padding=padding,
                            dilation=dilation,
                        )
                    )
                )
            self.blocks.append(nn.Sequential(*block))

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


class MRF(nn.Module):
    def __init__(self, channels, kernel_sizes, dilations):
        super().__init__()
        self.blocks = nn.ModuleList()

        for i in range(len(kernel_sizes)):
            self.blocks.append(ResBlock(channels, kernel_sizes[i], dilations[i]))

    def forward(self, x):
        return sum(block(x) for block in self.blocks)


class Generator(nn.Module):
    def __init__(
        self,
        n_mels=80,
        channels=128,
        upsample_kernel_sizes=(16, 16, 4, 4),
        mrf_kernel_sizes=(3, 7, 11),
        mrf_dilations=(
            ((1, 1), (3, 1), (5, 1)),
            ((1, 1), (3, 1), (5, 1)),
            ((1, 1), (3, 1), (5, 1)),
        ),
    ):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_mels, channels, 7, dilation=1, padding=3))
        self.leaky_relu = nn.LeakyReLU(0.1)

        self.upsample_blocks = nn.ModuleList()
        self.mrf_blocks = nn.ModuleList()

        for kernel_size in upsample_kernel_sizes:
            self.upsample_blocks.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels,
                        channels // 2,
                        kernel_size,
                        kernel_size // 2,
                        (kernel_size - kernel_size // 2) // 2,
                    )
                )
            )
            self.mrf_blocks.append(MRF(channels // 2, mrf_kernel_sizes, mrf_dilations))
            channels //= 2

        self.conv2 = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.conv1(x)

        for upsample, mrf in zip(self.upsample_blocks, self.mrf_blocks):
            x = self.leaky_relu(x)
            x = mrf(upsample(x))

        x = self.leaky_relu(x)
        return self.tanh(self.conv2(x))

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
