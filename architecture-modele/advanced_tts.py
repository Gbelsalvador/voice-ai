"""Vocoder and hybrid TTS building blocks implemented with native PyTorch.

These compact research implementations are deliberately configurable. HiFiGAN
components follow the generator/residual-block and multi-period/multi-scale
discriminator design. VITSCore exposes the main latent-variable components;
it is an educational VITS-inspired model, not a reproduction of the full paper.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock1(nn.Module):
    """HiFi-GAN residual block with paired dilated and regular convolutions."""
    def __init__(self, channels: int, kernel_size: int = 3, dilations: Sequence[int] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for dilation in dilations:
            self.convs1.append(nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size,
                dilation=dilation, padding=(kernel_size * dilation - dilation) // 2)))
            self.convs2.append(nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size,
                padding=(kernel_size - 1) // 2)))

    def forward(self, x):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            y = conv2(F.leaky_relu(conv1(F.leaky_relu(x, 0.1)), 0.1))
            x = x + y
        return x


class HiFiGANGenerator(nn.Module):
    """Mel-to-waveform generator. Input/output shapes: [B, M, frames] -> [B, 1, samples]."""
    def __init__(self, n_mels: int = 80, initial_channels: int = 512,
                 upsample_rates: Sequence[int] = (8, 8, 2, 2),
                 upsample_kernel_sizes: Sequence[int] = (16, 16, 4, 4),
                 resblock_kernel_sizes: Sequence[int] = (3, 7, 11),
                 resblock_dilations: Sequence[Sequence[int]] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        if len(upsample_rates) != len(upsample_kernel_sizes):
            raise ValueError("upsample_rates et upsample_kernel_sizes doivent avoir la même longueur")
        if len(resblock_kernel_sizes) != len(resblock_dilations):
            raise ValueError("Chaque noyau résiduel doit avoir ses dilatations")
        self.pre = nn.utils.weight_norm(nn.Conv1d(n_mels, initial_channels, 7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = initial_channels
        for rate, kernel in zip(upsample_rates, upsample_kernel_sizes):
            next_channels = channels // 2
            self.ups.append(nn.utils.weight_norm(nn.ConvTranspose1d(channels, next_channels, kernel,
                stride=rate, padding=(kernel - rate) // 2)))
            for res_kernel, dilations in zip(resblock_kernel_sizes, resblock_dilations):
                self.resblocks.append(ResBlock1(next_channels, res_kernel, dilations))
            channels = next_channels
        self.num_resblocks = len(resblock_kernel_sizes)
        self.post = nn.utils.weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):
        x = self.pre(mel)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            branch = [self.resblocks[i * self.num_resblocks + j](x) for j in range(self.num_resblocks)]
            x = torch.stack(branch, dim=0).mean(0)
        return torch.tanh(self.post(F.leaky_relu(x, 0.1)))

    def remove_weight_norm(self):
        """Remove weight normalization before export/inference."""
        for module in self.modules():
            try:
                nn.utils.remove_weight_norm(module)
            except ValueError:
                pass


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, channels: Sequence[int] = (32, 128, 512, 1024)):
        super().__init__()
        self.period = period
        layers = []
        incoming = 1
        for outgoing in channels:
            layers.append(nn.utils.weight_norm(nn.Conv2d(incoming, outgoing, (5, 1), (3, 1), padding=(2, 0))))
            incoming = outgoing
        self.layers = nn.ModuleList(layers)
        self.post = nn.utils.weight_norm(nn.Conv2d(incoming, 1, (3, 1), padding=(1, 0)))

    def forward(self, waveform):
        x = waveform
        if x.size(-1) % self.period:
            pad = self.period - x.size(-1) % self.period
            x = F.pad(x, (0, pad), mode="reflect" if x.size(-1) > pad else "replicate")
        x = x.view(x.size(0), 1, -1, self.period)
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class MultiPeriodDiscriminator(nn.Module):
    """HiFi-GAN MPD using the standard five speech periods."""
    def __init__(self, periods: Sequence[int] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, waveform):
        return [disc(waveform) for disc in self.discriminators]


class ScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        specs = [(1, 128, 15, 1, 7), (128, 128, 41, 2, 20),
                 (128, 256, 41, 2, 20), (256, 512, 41, 4, 20),
                 (512, 1024, 41, 4, 20), (1024, 1024, 41, 1, 20),
                 (1024, 1024, 5, 1, 2)]
        self.layers = nn.ModuleList([nn.utils.spectral_norm(nn.Conv1d(a, b, k, s, padding=p)) for a, b, k, s, p in specs[:-1]])
        a, b, k, s, p = specs[-1]
        self.post = nn.utils.weight_norm(nn.Conv1d(a, b, k, s, padding=p))

    def forward(self, waveform):
        x, features = waveform, []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.post(x)
        features.append(x)
        return x.flatten(1), features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([ScaleDiscriminator() for _ in range(3)])
        self.pools = nn.ModuleList([nn.Identity(), nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)])

    def forward(self, waveform):
        results = []
        x = waveform
        for i, disc in enumerate(self.discriminators):
            if i:
                x = self.pools[i](x)
            results.append(disc(x))
        return results


def discriminator_hinge_loss(real_outputs, fake_outputs):
    """Hinge discriminator loss for outputs from MPD/MSD."""
    return sum((F.relu(1 - real).mean() + F.relu(1 + fake).mean()) for (real, _), (fake, _) in zip(real_outputs, fake_outputs))


def generator_hinge_loss(fake_outputs):
    return sum(-fake.mean() for fake, _ in fake_outputs)


def feature_matching_loss(real_outputs, fake_outputs):
    terms = [torch.mean(torch.abs(r.detach() - f)) for (_, r_feats), (_, f_feats) in zip(real_outputs, fake_outputs)
             for r, f in zip(r_feats, f_feats)]
    return torch.stack(terms).mean() if terms else torch.tensor(0.0)


class FastSpeech2HiFiGAN(nn.Module):
    """Hybrid text-to-waveform composition: FastSpeech2 acoustic model + HiFi-GAN.

    ``acoustic_model`` is an instance of ``FastSpeech2`` from ``tts.py``. Its
    mel convention (linear/log, normalization and hop length) must match the
    vocoder's training data exactly.
    """
    def __init__(self, acoustic_model: nn.Module, vocoder: HiFiGANGenerator):
        super().__init__()
        self.acoustic_model = acoustic_model
        self.vocoder = vocoder

    def forward(self, tokens, token_lengths, durations=None, pitch=None, energy=None, max_len=None):
        mel, log_duration, pitch_pred, energy_pred, mel_lengths = self.acoustic_model(
            tokens, token_lengths, durations, pitch, energy, max_len)
        waveform = self.vocoder(mel.transpose(1, 2))
        return waveform, mel, log_duration, pitch_pred, energy_pred, mel_lengths


class ConvStack(nn.Module):
    def __init__(self, channels: int, layers: int = 6, kernel: int = 5):
        super().__init__()
        self.layers = nn.ModuleList([nn.Sequential(nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
                                                  nn.LeakyReLU(0.1), nn.Dropout(0.1)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(layers)])

    def forward(self, x):
        for layer, norm in zip(self.layers, self.norms):
            y = layer(x.transpose(1, 2)).transpose(1, 2)
            x = norm(x + y)
        return x


class AffineCoupling(nn.Module):
    """Channel-split affine coupling flow with a bounded log scale."""
    def __init__(self, channels: int, hidden: int):
        super().__init__()
        if channels < 2: raise ValueError("channels doit être >= 2")
        self.left = channels // 2
        self.right = channels - self.left
        self.net = nn.Sequential(nn.Conv1d(self.left, hidden, 5, padding=2), nn.LeakyReLU(0.1),
                                 nn.Conv1d(hidden, hidden, 5, padding=2), nn.LeakyReLU(0.1),
                                 nn.Conv1d(hidden, self.right * 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, reverse: bool = False):
        a, b = z[:, :self.left], z[:, self.left:]
        mean, log_scale = self.net(a).chunk(2, dim=1)
        log_scale = 2.0 * torch.tanh(log_scale / 2.0)
        if reverse:
            b = (b - mean) * torch.exp(-log_scale)
            logdet = -log_scale.sum((1, 2))
        else:
            b = mean + b * torch.exp(log_scale)
            logdet = log_scale.sum((1, 2))
        return torch.cat([a, b], 1), logdet


class VITSCore(nn.Module):
    """Compact VITS-inspired latent TTS core for aligned text/mel/waveform.

    Training requires frame-level text durations (from a forced aligner or a
    monotonic alignment search implementation). The forward pass returns all
    components needed to construct KL, duration and waveform adversarial losses.
    """
    def __init__(self, vocab_size: int, n_mels: int = 80, hidden: int = 192,
                 latent_channels: int = 128, sample_rate: int = 22050,
                 upsample_rates: Sequence[int] = (8, 8, 2, 2)):
        super().__init__()
        self.n_mels, self.latent_channels, self.sample_rate = n_mels, latent_channels, sample_rate
        self.text_embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.text_encoder = ConvStack(hidden)
        self.prior_stats = nn.Conv1d(hidden, latent_channels * 2, 1)
        self.duration_predictor = nn.Sequential(nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
                                                nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.Conv1d(hidden, 1, 1))
        self.posterior_pre = nn.Conv1d(n_mels, hidden, 1)
        self.posterior_encoder = ConvStack(hidden)
        self.posterior_stats = nn.Conv1d(hidden, latent_channels * 2, 1)
        self.flows = nn.ModuleList([AffineCoupling(latent_channels, hidden) for _ in range(4)])
        # ConvTranspose stack whose total upsample product maps mel frames to waveform samples.
        self.wave_pre = nn.Conv1d(latent_channels, hidden, 7, padding=3)
        self.ups = nn.ModuleList()
        self.wave_blocks = nn.ModuleList()
        channels = hidden
        for rate in upsample_rates:
            next_channels = max(32, channels // 2)
            self.ups.append(nn.ConvTranspose1d(channels, next_channels, rate * 2, stride=rate, padding=rate // 2))
            self.wave_blocks.append(nn.Sequential(nn.LeakyReLU(0.1), nn.Conv1d(next_channels, next_channels, 7, padding=3),
                                                  nn.LeakyReLU(0.1), nn.Conv1d(next_channels, next_channels, 7, padding=3)))
            channels = next_channels
        self.wave_post = nn.Sequential(nn.LeakyReLU(0.1), nn.Conv1d(channels, 1, 7, padding=3), nn.Tanh())

    def decode(self, z):
        x = self.wave_pre(z)
        for up, block in zip(self.ups, self.wave_blocks):
            x = up(F.leaky_relu(x, 0.1))
            x = x + block(x)
        return self.wave_post(x)

    def forward(self, tokens, token_lengths, mel_targets, mel_lengths, durations, waveform_targets=None):
        text = self.text_encoder(self.text_embedding(tokens)).transpose(1, 2)
        prior_mean, prior_log_scale = self.prior_stats(text).chunk(2, 1)
        log_duration_pred = self.duration_predictor(text).squeeze(1)

        posterior = self.posterior_encoder(self.posterior_pre(mel_targets.transpose(1, 2)).transpose(1, 2)).transpose(1, 2)
        post_mean, post_log_scale = self.posterior_stats(posterior).chunk(2, 1)
        z = post_mean + torch.randn_like(post_mean) * torch.exp(post_log_scale)
        logdet = z.new_zeros(z.size(0))
        for flow in self.flows:
            z, delta = flow(z)
            logdet = logdet + delta

        # Expand token prior statistics to acoustic frames using supplied durations.
        # Build a per-example alignment tensor; durations must sum to each mel length.
        prior_means, prior_logs, alignments = [], [], []
        for b in range(tokens.size(0)):
            mapping = torch.repeat_interleave(torch.arange(tokens.size(1), device=tokens.device), durations[b].long())
            mapping = mapping[:int(mel_lengths[b])]
            if mapping.numel() != int(mel_lengths[b]):
                raise ValueError("La somme des durées doit correspondre à mel_lengths pour chaque exemple")
            prior_means.append(prior_mean[b, :, mapping])
            prior_logs.append(prior_log_scale[b, :, mapping])
            align = mel_targets.new_zeros(tokens.size(1), mel_targets.size(1))
            align[mapping, torch.arange(mapping.numel(), device=tokens.device)] = 1
            alignments.append(align)
        pm = torch.stack([F.pad(v, (0, mel_targets.size(1) - v.size(-1))) for v in prior_means])
        pl = torch.stack([F.pad(v, (0, mel_targets.size(1) - v.size(-1))) for v in prior_logs])
        alignment = torch.stack(alignments)
        waveform = self.decode(z)
        return {"waveform": waveform, "z": z, "posterior_mean": post_mean,
                "posterior_log_scale": post_log_scale, "prior_mean": pm,
                "prior_log_scale": pl, "logdet": logdet,
                "log_duration_pred": log_duration_pred, "durations": durations,
                "alignment": alignment, "waveform_targets": waveform_targets}

    @torch.no_grad()
    def infer(self, tokens, token_lengths, duration_scale: float = 1.0, noise_scale: float = 0.667,
              max_frames: int = 2000):
        self.eval()
        text = self.text_encoder(self.text_embedding(tokens)).transpose(1, 2)
        prior_mean, prior_log_scale = self.prior_stats(text).chunk(2, 1)
        log_duration = self.duration_predictor(text).squeeze(1)
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < token_lengths[:, None]
        durations = (torch.exp(log_duration) * duration_scale).round().long().clamp(min=1) * mask
        totals = durations.sum(1).clamp(max=max_frames)
        z_batch = prior_mean.new_zeros(tokens.size(0), self.latent_channels, int(totals.max()))
        for b in range(tokens.size(0)):
            mapping = torch.repeat_interleave(torch.arange(tokens.size(1), device=tokens.device), durations[b])[:int(totals[b])]
            z_batch[b, :, :mapping.numel()] = prior_mean[b, :, mapping] + torch.randn_like(prior_mean[b, :, mapping]) * torch.exp(prior_log_scale[b, :, mapping]) * noise_scale
        for flow in reversed(self.flows):
            z_batch, _ = flow(z_batch, reverse=True)
        return self.decode(z_batch), durations
