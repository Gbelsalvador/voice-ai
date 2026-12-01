"""From-scratch STT model families. Inputs are log-mels shaped [B, T, n_mels]."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _conv_out(lengths: torch.Tensor, kernel: int, stride: int, padding: int) -> torch.Tensor:
    return torch.div(lengths + 2 * padding - kernel, stride, rounding_mode="floor") + 1


class DeepSpeech2(nn.Module):
    """DeepSpeech2-style CNN + bidirectional recurrent encoder + CTC logits."""

    def __init__(self, vocab_size: int, n_mels: int = 80, hidden: int = 256, rnn_layers: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 11, stride=(2, 2), padding=5), nn.BatchNorm2d(32), nn.Hardtanh(0, 20),
            nn.Conv2d(32, 32, 11, stride=(1, 2), padding=5), nn.BatchNorm2d(32), nn.Hardtanh(0, 20),
        )
        # Frequency follows the same two convolutions; time is downsampled only once.
        freq = (n_mels + 3) // 4
        self.proj = nn.Linear(32 * freq, hidden)
        self.rnn = nn.GRU(hidden, hidden, num_layers=rnn_layers, batch_first=True,
                          bidirectional=True, dropout=0.2 if rnn_layers > 1 else 0.0)
        self.classifier = nn.Linear(hidden * 2, vocab_size)

    def output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return _conv_out(_conv_out(lengths, 11, 2, 5), 11, 1, 5).clamp(min=1)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None):
        x = self.conv(features.unsqueeze(1))
        b, c, t, f = x.shape
        x = torch.relu(self.proj(x.permute(0, 2, 1, 3).contiguous().view(b, t, c * f)))
        out_lengths = self.output_lengths(lengths) if lengths is not None else None
        if out_lengths is None:
            x, _ = self.rnn(x)
        else:
            packed = pack_padded_sequence(x, out_lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed, _ = self.rnn(packed)
            x, _ = pad_packed_sequence(packed, batch_first=True, total_length=t)
        return self.classifier(x), out_lengths


class Wav2Letter(nn.Module):
    """Wav2Letter-style temporal convolutional acoustic model with CTC head."""

    def __init__(self, vocab_size: int, n_mels: int = 80, channels: int = 256, layers: int = 10):
        super().__init__()
        blocks = [nn.Conv1d(n_mels, channels, kernel_size=13, padding=6), nn.BatchNorm1d(channels), nn.ReLU()]
        for _ in range(max(0, layers - 2)):
            blocks += [nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.BatchNorm1d(channels), nn.ReLU()]
        blocks += [nn.Conv1d(channels, vocab_size, kernel_size=1)]
        self.net = nn.Sequential(*blocks)

    def forward(self, features: torch.Tensor, lengths: Optional[torch.Tensor] = None):
        return self.net(features.transpose(1, 2)).transpose(1, 2), lengths


class ConvSubsampling(nn.Module):
    """Two stride-2 2-D convolutions used by the Conformer encoder."""
    def __init__(self, n_mels: int, dim: int):
        super().__init__()
        f1, f2 = (n_mels + 1) // 2, (n_mels + 3) // 4
        self.net = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(32, 32, 3, 2, 1), nn.GELU())
        self.proj = nn.Linear(32 * f2, dim)

    def forward(self, x):
        x = self.net(x.unsqueeze(1))
        b, c, t, f = x.shape
        return self.proj(x.permute(0, 2, 1, 3).contiguous().view(b, t, c * f))


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block with relative-position-free self attention."""
    def __init__(self, dim: int, heads: int, ff_mult: int = 4, conv_kernel: int = 31, dropout: float = 0.1):
        super().__init__()
        self.ff1 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * ff_mult), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout))
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.conv_norm = nn.LayerNorm(dim)
        self.point_in = nn.Conv1d(dim, dim * 2, 1)
        self.depthwise = nn.Conv1d(dim, dim, conv_kernel, padding=conv_kernel // 2, groups=dim)
        self.batch_norm = nn.BatchNorm1d(dim)
        self.point_out = nn.Conv1d(dim, dim, 1)
        self.ff2 = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * ff_mult), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout))
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x, padding_mask=None):
        x = x + 0.5 * self.ff1(x)
        q = self.attn_norm(x)
        a, _ = self.attn(q, q, q, key_padding_mask=padding_mask, need_weights=False)
        x = x + a
        z = self.point_in(self.conv_norm(x).transpose(1, 2))
        a, b = z.chunk(2, dim=1)
        z = a * torch.sigmoid(b)
        z = self.depthwise(z)
        z = self.batch_norm(z)
        z = torch.nn.functional.silu(z)
        x = x + self.point_out(z).transpose(1, 2)
        return self.final_norm(x + 0.5 * self.ff2(x))


class ConformerCTC(nn.Module):
    """Conformer encoder with CTC projection; no external pretrained weights."""
    def __init__(self, vocab_size: int, n_mels: int = 80, dim: int = 256, heads: int = 4, layers: int = 8, dropout: float = 0.1):
        super().__init__()
        if dim % heads:
            raise ValueError("dim doit être divisible par heads")
        self.subsampling = ConvSubsampling(n_mels, dim)
        self.blocks = nn.ModuleList([ConformerBlock(dim, heads, dropout=dropout) for _ in range(layers)])
        self.classifier = nn.Linear(dim, vocab_size)

    def output_lengths(self, lengths):
        return _conv_out(_conv_out(lengths, 3, 2, 1), 3, 2, 1).clamp(min=1)

    def forward(self, features, lengths: Optional[torch.Tensor] = None):
        x = self.subsampling(features)
        out_lengths = self.output_lengths(lengths) if lengths is not None else None
        mask = None
        if out_lengths is not None:
            positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            mask = positions >= out_lengths.to(x.device).unsqueeze(1)
        for block in self.blocks:
            x = block(x, mask)
        return self.classifier(x), out_lengths
