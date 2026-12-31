from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import weight_norm


def _leaky(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.leaky_relu(x, negative_slope=0.1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...] = (1, 3)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(weight_norm(nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=dilation,
                padding=(kernel_size * dilation - dilation) // 2,
            )))
            self.convs2.append(weight_norm(nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=1,
                padding=(kernel_size - 1) // 2,
            )))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv1, conv2 in zip(self.convs1, self.convs2):
            residual = conv1(_leaky(x))
            residual = conv2(_leaky(residual))
            x = x + residual
        return x


class VocoderGenerator(nn.Module):
    """Small HiFi-GAN-style waveform generator trained from random weights."""

    def __init__(
        self,
        n_mels: int = 80,
        initial_channels: int = 128,
        upsample_rates: tuple[int, ...] = (8, 8, 4),
        resblock_kernels: tuple[int, ...] = (3, 5, 7),
    ):
        super().__init__()
        if len(upsample_rates) != len(resblock_kernels):
            raise ValueError("upsample_rates et resblock_kernels doivent avoir la même longueur")
        self.n_mels = n_mels
        self.upsample_rates = upsample_rates
        self.conv_pre = weight_norm(nn.Conv1d(n_mels, initial_channels, 7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = initial_channels
        for rate, kernel_size in zip(upsample_rates, resblock_kernels):
            next_channels = max(channels // 2, 16)
            self.ups.append(weight_norm(nn.ConvTranspose1d(
                channels,
                next_channels,
                kernel_size=rate * 2,
                stride=rate,
                padding=rate // 2,
            )))
            self.resblocks.append(ResidualBlock(next_channels, kernel_size))
            channels = next_channels
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # Input: [batch, mel bands, frames]. Output: [batch, 1, frames * 256].
        x = self.conv_pre(log_mel)
        for up, residual in zip(self.ups, self.resblocks):
            x = residual(up(_leaky(x)))
        return torch.tanh(self.conv_post(_leaky(x)))


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 256, 512)
        self.convs = nn.ModuleList()
        for index in range(len(channels) - 1):
            self.convs.append(weight_norm(nn.Conv2d(
                channels[index],
                channels[index + 1],
                kernel_size=(5, 1),
                stride=(3, 1) if index < 3 else (1, 1),
                padding=(2, 0),
            )))
        self.post = weight_norm(nn.Conv2d(channels[-1], 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Input audio: [batch, samples]. Pad to a multiple of period, then fold.
        remainder = audio.size(-1) % self.period
        if remainder:
            audio = torch.nn.functional.pad(audio, (0, self.period - remainder), mode="reflect")
        x = audio.unsqueeze(1).view(audio.size(0), 1, -1, self.period)
        features = []
        for conv in self.convs:
            x = _leaky(conv(x))
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class ScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (1, 32, 128, 256, 512)
        self.convs = nn.ModuleList()
        for index in range(len(channels) - 1):
            self.convs.append(weight_norm(nn.Conv1d(
                channels[index],
                channels[index + 1],
                kernel_size=15 if index == 0 else 41,
                stride=1 if index == 0 else 4,
                padding=(15 if index == 0 else 41) // 2,
                groups=1 if index == 0 else min(channels[index], channels[index + 1]) // 32,
            )))
        self.post = weight_norm(nn.Conv1d(channels[-1], 1, kernel_size=3, padding=1))

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = audio.unsqueeze(1)
        features = []
        for conv in self.convs:
            x = _leaky(conv(x))
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class MultiDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.periods = nn.ModuleList(PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11))
        self.scales = nn.ModuleList(ScaleDiscriminator() for _ in range(3))
        self.pools = nn.ModuleList(
            nn.AvgPool1d(kernel_size=4, stride=2, padding=1) for _ in range(2)
        )

    def forward(self, audio: torch.Tensor) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
        outputs = [disc(audio) for disc in self.periods]
        scaled = audio.unsqueeze(1)
        for index, disc in enumerate(self.scales):
            outputs.append(disc(scaled.squeeze(1)))
            if index < len(self.pools):
                scaled = self.pools[index](scaled)
        return outputs
