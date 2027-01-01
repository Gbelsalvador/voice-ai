from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import encode_text
from src.tts_model import TTSModel
from src.vocoder_model import VocoderGenerator


def save_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    audio = np.nan_to_num(audio.astype(np.float32))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak:
        audio = 0.95 * audio / peak
    sf.write(path, audio, sample_rate, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("manifests/tts_luba/val.csv"))
    parser.add_argument("--tts-checkpoint", type=Path, default=Path("checkpoints/tts_luba/best.pt"))
    parser.add_argument("--vocoder-checkpoint", type=Path, default=Path("checkpoints/vocoder_luba/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vocoder_diagnostic"))
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = rows[args.index]
    reference_path = Path(row["audio"])
    if not reference_path.is_absolute():
        reference_path = (args.manifest.parent / reference_path).resolve()
    text = row["text"].strip()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tts_ckpt = torch.load(args.tts_checkpoint, map_location=device, weights_only=False)
    voc_ckpt = torch.load(args.vocoder_checkpoint, map_location=device, weights_only=False)
    tts = TTSModel(len(tts_ckpt["vocab"]), n_mels=tts_ckpt.get("n_mels", 80)).to(device)
    tts.load_state_dict(tts_ckpt["model"])
    tts.eval()
    vocoder = VocoderGenerator(
        n_mels=voc_ckpt.get("n_mels", tts_ckpt.get("n_mels", 80)),
        initial_channels=voc_ckpt.get("initial_channels", 128),
        upsample_rates=tuple(voc_ckpt.get("upsample_rates", (8, 8, 4))),
        resblock_kernels=tuple(voc_ckpt.get("resblock_kernels", (3, 5, 7))),
    ).to(device)
    vocoder.load_state_dict(voc_ckpt["model"])
    vocoder.eval()

    sample_rate = int(voc_ckpt.get("sample_rate", 22050))
    waveform, _ = librosa.load(reference_path, sr=sample_rate, mono=True)
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=sample_rate, n_fft=1024, hop_length=256, win_length=1024,
        n_mels=80, fmin=40, fmax=sample_rate / 2, power=2.0,
    )
    real_log_mel = np.log(np.maximum(mel, 1e-5)).astype(np.float32)
    ids = encode_text(text, tts_ckpt["vocab"], "tts")
    tokens = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)

    with torch.inference_mode():
        real_mel_audio = vocoder(torch.from_numpy(real_log_mel).unsqueeze(0).to(device)).squeeze().cpu().numpy()
        predicted_mel, _ = tts.generate(tokens, lengths, max_steps=min(1200, max(160, len(ids) * 18)))
        tts_audio = vocoder(predicted_mel.transpose(1, 2)).squeeze().cpu().numpy()

    pred = predicted_mel.squeeze(0).cpu().numpy()
    print(
        "Mel réel: "
        f"min={real_log_mel.min():.3f}, max={real_log_mel.max():.3f}, "
        f"mean={real_log_mel.mean():.3f}, std={real_log_mel.std():.3f}"
    )
    print(
        "Mel TTS:  "
        f"min={pred.min():.3f}, max={pred.max():.3f}, "
        f"mean={pred.mean():.3f}, std={pred.std():.3f}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_audio(args.output_dir / "01_reference.wav", waveform, sample_rate)
    save_audio(args.output_dir / "02_vocoder_real_mel.wav", real_mel_audio[:len(waveform)], sample_rate)
    save_audio(args.output_dir / "03_tts_plus_vocoder.wav", tts_audio, sample_rate)
    print(f"Texte: {text}")
    print(f"Référence: {reference_path}")
    print(f"Vocoder mel réel: {real_log_mel.shape[1]} frames -> {args.output_dir / '02_vocoder_real_mel.wav'}")
    print(f"TTS mel prédit: {predicted_mel.shape[1]} frames -> {args.output_dir / '03_tts_plus_vocoder.wav'}")
    print(f"Checkpoints: {args.tts_checkpoint} | {args.vocoder_checkpoint}")
    print(f"Échantillonnage: {sample_rate} Hz | device: {device}")


if __name__ == "__main__":
    main()
