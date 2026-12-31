from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .vocoder_model import MultiDiscriminator, VocoderGenerator
except ImportError:  # Direct execution: python src/train_vocoder.py
    from vocoder_model import MultiDiscriminator, VocoderGenerator


SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
FMIN = 40


def read_manifest(path: Path) -> list[dict[str, str]]:
    import csv

    if not path.is_file():
        raise FileNotFoundError(f"Manifest introuvable : {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = [row for row in rows if row.get("audio") and row.get("text")]
    if not rows:
        raise ValueError(f"Manifest vide : {path}")
    return rows


def make_log_mel(waveform: np.ndarray) -> np.ndarray:
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=SAMPLE_RATE / 2,
        power=2.0,
    )
    return np.log(np.maximum(mel_power, 1e-5)).astype(np.float32)


class MelSegmentDataset(Dataset):
    """Preloads single-speaker WAVs and returns aligned fixed-length Mel/audio crops."""

    def __init__(self, manifest: Path, segment_frames: int, training: bool):
        self.segment_frames = segment_frames
        self.training = training
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        segment_samples = segment_frames * HOP_LENGTH
        for row in read_manifest(manifest):
            audio_path = Path(row["audio"])
            if not audio_path.is_absolute():
                audio_path = (manifest.parent / audio_path).resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio absent : {audio_path}")
            waveform, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
            if len(waveform) < segment_samples:
                continue
            log_mel = make_log_mel(waveform)
            self.samples.append((waveform.astype(np.float32), log_mel))
        if not self.samples:
            raise ValueError(f"Aucun clip assez long dans {manifest}")
        print(f"Chargé {len(self.samples)} clips depuis {manifest}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        waveform, log_mel = self.samples[index]
        segment_samples = self.segment_frames * HOP_LENGTH
        max_start_by_audio = max(0, (len(waveform) - segment_samples) // HOP_LENGTH)
        max_start_by_mel = max(0, log_mel.shape[1] - self.segment_frames)
        max_start = min(max_start_by_audio, max_start_by_mel)
        start = random.randint(0, max_start) if self.training else max_start // 2
        mel_segment = log_mel[:, start:start + self.segment_frames]
        sample_start = start * HOP_LENGTH
        audio_segment = waveform[sample_start:sample_start + segment_samples]
        return torch.from_numpy(mel_segment.copy()), torch.from_numpy(audio_segment.copy())


def multi_resolution_spectral_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    losses = []
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft, device=predicted.device, dtype=predicted.dtype)
        pred_spec = torch.stft(
            predicted, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=window, center=True, return_complex=True,
        ).abs()
        target_spec = torch.stft(
            target, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            window=window, center=True, return_complex=True,
        ).abs()
        convergence = torch.linalg.vector_norm(pred_spec - target_spec) / (
            torch.linalg.vector_norm(target_spec) + 1e-7
        )
        log_magnitude = F.l1_loss(torch.log(pred_spec + 1e-5), torch.log(target_spec + 1e-5))
        losses.append(convergence + log_magnitude)
    return torch.stack(losses).mean()


def discriminator_loss(real_outputs, fake_outputs) -> torch.Tensor:
    losses = []
    for (real_logits, _), (fake_logits, _) in zip(real_outputs, fake_outputs):
        losses.append(F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())
    return torch.stack(losses).mean()


def generator_losses(real_outputs, fake_outputs) -> tuple[torch.Tensor, torch.Tensor]:
    adversarial = []
    feature_matching = []
    for (_, real_features), (fake_logits, fake_features) in zip(real_outputs, fake_outputs):
        adversarial.append(-fake_logits.mean())
        for real_feature, fake_feature in zip(real_features, fake_features):
            feature_matching.append(F.l1_loss(fake_feature, real_feature.detach()))
    return torch.stack(adversarial).mean(), torch.stack(feature_matching).mean()


@torch.no_grad()
def validate(generator: VocoderGenerator, loader: DataLoader, device: torch.device) -> float:
    generator.eval()
    scores = []
    for mel, target in loader:
        mel = mel.to(device)
        target = target.to(device)
        predicted = generator(mel)
        scores.append(float(multi_resolution_spectral_loss(predicted.squeeze(1), target).cpu()))
    return float(np.mean(scores))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entraîne depuis zéro un vocodeur HiFi-GAN léger sur le corpus TTS mono-locuteur."
    )
    parser.add_argument("--manifest", type=Path, default=Path("manifests/tts_luba/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("manifests/tts_luba/val.csv"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/vocoder_luba"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--segment-frames", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.segment_frames < 8:
        parser.error("epochs/batch-size doivent être positifs et segment-frames au moins 8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = MelSegmentDataset(args.manifest, args.segment_frames, training=True)
    val_dataset = MelSegmentDataset(args.val_manifest, args.segment_frames, training=False)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, drop_last=False,
    )

    generator = VocoderGenerator(n_mels=N_MELS).to(device)
    discriminator = MultiDiscriminator().to(device)
    optimizer_g = torch.optim.AdamW(generator.parameters(), lr=args.lr, betas=(0.8, 0.99))
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=args.lr, betas=(0.8, 0.99))
    args.out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []

    print(f"Device={device} | train={len(train_dataset)} | val={len(val_dataset)}")
    print("Vocodeur initialisé aléatoirement; aucun poids pré-entraîné n'est chargé.")
    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        d_total = 0.0
        g_total = 0.0
        spec_total = 0.0

        for mel, target in train_loader:
            mel = mel.to(device)
            target = target.to(device)
            predicted = generator(mel).squeeze(1)

            optimizer_d.zero_grad(set_to_none=True)
            real_outputs = discriminator(target)
            fake_outputs = discriminator(predicted.detach())
            d_loss = discriminator_loss(real_outputs, fake_outputs)
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            with torch.no_grad():
                real_features = discriminator(target)
            fake_features = discriminator(predicted)
            adv_loss, fm_loss = generator_losses(real_features, fake_features)
            spec_loss = multi_resolution_spectral_loss(predicted, target)
            g_loss = adv_loss + 2.0 * fm_loss + 10.0 * spec_loss
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=10.0)
            optimizer_g.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            d_total += float(d_loss.detach().cpu())
            g_total += float(g_loss.detach().cpu())
            spec_total += float(spec_loss.detach().cpu())

        val_spec = validate(generator, val_loader, device)
        batches = max(1, len(train_loader))
        train_d = d_total / batches
        train_g = g_total / batches
        train_spec = spec_total / batches
        history.append({
            "epoch": epoch,
            "train_discriminator": train_d,
            "train_generator": train_g,
            "train_spectral": train_spec,
            "validation_spectral": val_spec,
        })
        print(
            f"Epoch {epoch:03d}/{args.epochs} | D={train_d:.4f} | "
            f"G={train_g:.4f} | spectral={train_spec:.4f} | val_spectral={val_spec:.4f}"
        )

        if val_spec < best_val:
            best_val = val_spec
            torch.save({
                "model": generator.state_dict(),
                "n_mels": N_MELS,
                "sample_rate": SAMPLE_RATE,
                "hop_length": HOP_LENGTH,
                "initial_channels": 128,
                "upsample_rates": (8, 8, 4),
                "resblock_kernels": (3, 5, 7),
                "validation_spectral": best_val,
            }, args.out / "best.pt")
        with (args.out / "history.json").open("w", encoding="utf-8") as handle:
            json.dump({"history": history, "best_validation_spectral": best_val}, handle, indent=2)

    print(f"Meilleur vocodeur : {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
