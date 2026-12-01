"""From-scratch text-to-mel model families. Text IDs are [B, L], Mel is [B, T, M]."""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class AdditiveAttention(nn.Module):
    def __init__(self, memory_dim: int, query_dim: int, attention_dim: int):
        super().__init__()
        self.memory = nn.Linear(memory_dim, attention_dim, bias=False)
        self.query = nn.Linear(query_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, memory, query, lengths):
        scores = self.score(torch.tanh(self.memory(memory) + self.query(query).unsqueeze(1))).squeeze(-1)
        mask = torch.arange(memory.size(1), device=memory.device)[None, :] >= lengths[:, None]
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = scores.softmax(-1)
        return torch.bmm(weights.unsqueeze(1), memory).squeeze(1), weights


class Tacotron2(nn.Module):
    """Tacotron2-style character encoder, location-sensitive-free attention decoder.

    ``forward(tokens, token_lengths, mel_targets)`` returns mel predictions,
    stop logits and attention alignments. This compact variant predicts one
    frame per step and is intended for experiments rather than production.
    """
    def __init__(self, vocab_size: int, n_mels: int = 80, embedding_dim: int = 256, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_mels = n_mels
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden, batch_first=True, bidirectional=True)
        enc_dim = hidden * 2
        self.init_state = nn.Linear(enc_dim, hidden)
        self.prenet = nn.Sequential(nn.Linear(n_mels, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention = AdditiveAttention(enc_dim, hidden, hidden)
        self.decoder = nn.GRUCell(hidden + enc_dim, hidden)
        self.mel = nn.Linear(hidden + enc_dim, n_mels)
        self.stop = nn.Linear(hidden + enc_dim, 1)

    def encode(self, tokens, lengths):
        x = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=tokens.size(1))
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]
        pooled = (encoded * mask.unsqueeze(-1)).sum(1) / lengths.clamp(min=1).unsqueeze(-1)
        return encoded, torch.tanh(self.init_state(pooled))

    def decode_step(self, previous, memory, lengths, state):
        context, weights = self.attention(memory, state, lengths)
        state = self.decoder(torch.cat([self.prenet(previous), context], -1), state)
        joined = torch.cat([state, context], -1)
        return self.mel(joined), self.stop(joined).squeeze(-1), state, weights

    def forward(self, tokens, token_lengths, mel_targets):
        memory, state = self.encode(tokens, token_lengths)
        previous = mel_targets.new_zeros(mel_targets.size(0), self.n_mels)
        mels, stops, alignments = [], [], []
        for t in range(mel_targets.size(1)):
            mel, stop, state, weights = self.decode_step(previous, memory, token_lengths, state)
            mels.append(mel); stops.append(stop); alignments.append(weights)
            previous = mel_targets[:, t]  # teacher forcing
        return torch.stack(mels, 1), torch.stack(stops, 1), torch.stack(alignments, 1)

    @torch.no_grad()
    def generate(self, tokens, token_lengths, max_steps: int = 1000, stop_threshold: float = 0.5, min_steps: int = 20):
        self.eval()
        memory, state = self.encode(tokens, token_lengths)
        previous = memory.new_zeros(tokens.size(0), self.n_mels)
        mels, alignments = [], []
        for step in range(max_steps):
            mel, stop, state, weights = self.decode_step(previous, memory, token_lengths, state)
            mels.append(mel); alignments.append(weights); previous = mel
            if step + 1 >= min_steps and bool((stop.sigmoid() >= stop_threshold).all()):
                break
        return torch.stack(mels, 1), torch.stack(alignments, 1)


class ConvFeedForward(nn.Module):
    def __init__(self, dim: int, kernel: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(dim, dim, kernel, padding=kernel // 2), nn.ReLU(), nn.Dropout(dropout), nn.Conv1d(dim, dim, kernel, padding=kernel // 2), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.net(x.transpose(1, 2)).transpose(1, 2))


class VariancePredictor(nn.Module):
    """Predicts log-duration or a scalar pitch/energy value per input token."""
    def __init__(self, dim: int, channels: int, kernel: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(dim, channels, kernel, padding=kernel // 2), nn.ReLU(), nn.LayerNorm(channels), nn.Dropout(dropout), nn.Conv1d(channels, channels, kernel, padding=kernel // 2), nn.ReLU(), nn.LayerNorm(channels), nn.Dropout(dropout), nn.Conv1d(channels, 1, 1))

    def forward(self, x):
        # LayerNorm operates on channels-last; keep the convolutional stack explicit.
        z = x.transpose(1, 2)
        for layer in self.net:
            if isinstance(layer, nn.LayerNorm): z = layer(z.transpose(1, 2)).transpose(1, 2)
            else: z = layer(z)
        return z.squeeze(1)


def length_regulate(x, durations, max_len: Optional[int] = None):
    """Repeat token states by integer durations and pad into a batch tensor."""
    durations = durations.long().clamp(min=0)
    totals = durations.sum(1)
    width = int(totals.max().item()) if max_len is None else min(max_len, int(totals.max().item()))
    expanded = x.new_zeros(x.size(0), width, x.size(-1))
    for i in range(x.size(0)):
        seq = torch.repeat_interleave(x[i], durations[i], dim=0)[:width]
        expanded[i, :seq.size(0)] = seq
    return expanded, totals.clamp(max=width)


class FastSpeech2(nn.Module):
    """FastSpeech2-style non-autoregressive text-to-mel Transformer.

    Pass ground-truth durations for teacher forcing; omit them for duration-
    predictor inference. Pitch and energy are modeled with scalar token controls.
    """
    def __init__(self, vocab_size: int, n_mels: int = 80, dim: int = 256, heads: int = 4, layers: int = 4, dropout: float = 0.1, variance_channels: int = 256):
        super().__init__()
        if dim % heads: raise ValueError("dim doit être divisible par heads")
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True) for _ in range(layers)])
        self.duration = VariancePredictor(dim, variance_channels, 3, dropout)
        self.pitch = VariancePredictor(dim, variance_channels, 3, dropout)
        self.energy = VariancePredictor(dim, variance_channels, 3, dropout)
        self.pitch_embed = nn.Linear(1, dim)
        self.energy_embed = nn.Linear(1, dim)
        self.decoder = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True) for _ in range(layers)])
        self.mel = nn.Linear(dim, n_mels)

    def forward(self, tokens, token_lengths, durations: Optional[torch.Tensor] = None, pitch: Optional[torch.Tensor] = None, energy: Optional[torch.Tensor] = None, max_len: Optional[int] = None):
        x = self.embedding(tokens)
        padding = torch.arange(tokens.size(1), device=tokens.device)[None, :] >= token_lengths[:, None]
        for layer in self.encoder: x = layer(x, src_key_padding_mask=padding)
        log_duration = self.duration(x).masked_fill(padding, 0)
        pitch_pred, energy_pred = self.pitch(x), self.energy(x)
        p = pitch_pred if pitch is None else pitch.unsqueeze(-1)
        e = energy_pred if energy is None else energy.unsqueeze(-1)
        x = x + self.pitch_embed(p) + self.energy_embed(e)
        used_durations = (torch.clamp(torch.round(torch.expm1(log_duration)), min=0).long() if durations is None else durations.long())
        used_durations = used_durations.masked_fill(padding, 0)
        x, mel_lengths = length_regulate(x, used_durations, max_len=max_len)
        dec_padding = torch.arange(x.size(1), device=x.device)[None, :] >= mel_lengths[:, None]
        for layer in self.decoder: x = layer(x, src_key_padding_mask=dec_padding)
        return self.mel(x), log_duration, pitch_pred, energy_pred, mel_lengths


class TransformerTTS(nn.Module):
    """Autoregressive Transformer TTS with causal mel decoder and stop head."""
    def __init__(self, vocab_size: int, n_mels: int = 80, dim: int = 256, heads: int = 4, layers: int = 4, dropout: float = 0.1, max_positions: int = 4096):
        super().__init__()
        if dim % heads: raise ValueError("dim doit être divisible par heads")
        self.n_mels, self.dim = n_mels, dim
        self.token_embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.text_position = nn.Embedding(max_positions, dim)
        self.mel_input = nn.Linear(n_mels, dim)
        self.mel_position = nn.Embedding(max_positions, dim)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True), layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True), layers)
        self.mel = nn.Linear(dim, n_mels)
        self.stop = nn.Linear(dim, 1)

    def forward(self, tokens, token_lengths, mel_targets):
        b, text_t = tokens.shape
        text_pos = torch.arange(text_t, device=tokens.device).clamp_max(self.text_position.num_embeddings - 1)
        text_pad = torch.arange(text_t, device=tokens.device)[None, :] >= token_lengths[:, None]
        memory = self.encoder(self.token_embedding(tokens) + self.text_position(text_pos), src_key_padding_mask=text_pad)
        # Shift right: position zero receives a zero frame, preventing target leakage.
        shifted = torch.cat([mel_targets.new_zeros(b, 1, self.n_mels), mel_targets[:, :-1]], 1)
        t = shifted.size(1)
        pos = torch.arange(t, device=tokens.device).clamp_max(self.mel_position.num_embeddings - 1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
        decoded = self.decoder(self.mel_input(shifted) + self.mel_position(pos), memory, tgt_mask=causal, memory_key_padding_mask=text_pad)
        return self.mel(decoded), self.stop(decoded).squeeze(-1), None

    @torch.no_grad()
    def generate(self, tokens, token_lengths, max_steps: int = 1000, stop_threshold: float = 0.5, min_steps: int = 20):
        self.eval()
        b, text_t = tokens.shape
        pos = torch.arange(text_t, device=tokens.device).clamp_max(self.text_position.num_embeddings - 1)
        text_pad = torch.arange(text_t, device=tokens.device)[None, :] >= token_lengths[:, None]
        memory = self.encoder(self.token_embedding(tokens) + self.text_position(pos), src_key_padding_mask=text_pad)
        generated = memory.new_zeros(b, 1, self.n_mels)
        for step in range(max_steps):
            t = generated.size(1)
            mpos = torch.arange(t, device=tokens.device).clamp_max(self.mel_position.num_embeddings - 1)
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tokens.device), diagonal=1)
            decoded = self.decoder(self.mel_input(generated) + self.mel_position(mpos), memory, tgt_mask=causal, memory_key_padding_mask=text_pad)
            next_mel = self.mel(decoded[:, -1:])
            generated = torch.cat([generated, next_mel], 1)
            stop = self.stop(decoded[:, -1]).squeeze(-1)
            if step + 1 >= min_steps and bool((stop.sigmoid() >= stop_threshold).all()): break
        return generated[:, 1:], None
