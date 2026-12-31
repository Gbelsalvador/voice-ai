from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
FMIN = 40


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Teste l'inversion Mel -> audio de Griffin-Lim avec la configuration "
            "utilisée par le TTS du projet."
        )
    )
    parser.add_argument("audio", type=Path, help="WAV réel du corpus TTS à reconstruire")
    parser.add_argument(
        "--output",
        type=Path,
        help="WAV reconstruit (défaut : <audio>_griffin_lim.wav)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=32,
        help="Nombre d'itérations Griffin-Lim (défaut : 32, comme l'API)",
    )
    args = parser.parse_args()

    source = args.audio.resolve()
    if not source.is_file():
        parser.error(f"Fichier audio introuvable : {source}")
    if args.iterations < 1:
        parser.error("--iterations doit être supérieur à zéro")

    output = args.output.resolve() if args.output else source.with_name(f"{source.stem}_griffin_lim.wav")

    # Reproduit le prétraitement TTS de src/common.py.
    waveform, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
    if waveform.size == 0:
        raise SystemExit(f"Audio vide : {source}")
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

    # Le modèle TTS s'entraîne sur log(max(Mel, 1e-5)); on applique ici
    # l'inverse exact pour vérifier uniquement le chemin Mel -> audio.
    log_mel = np.log(np.maximum(mel_power, 1e-5))
    mel_power_for_inverse = np.exp(log_mel)

    np.random.seed(42)
    reconstructed = librosa.feature.inverse.mel_to_audio(
        mel_power_for_inverse,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        fmin=FMIN,
        fmax=SAMPLE_RATE / 2,
        power=2.0,
        n_iter=args.iterations,
    )
    reconstructed = np.nan_to_num(reconstructed)
    peak = float(np.max(np.abs(reconstructed))) if reconstructed.size else 0.0
    if peak:
        reconstructed = 0.95 * reconstructed / peak

    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, reconstructed, SAMPLE_RATE, subtype="PCM_16")
    print(f"Source : {source}")
    print(f"Sortie : {output}")
    print(f"Durée source : {len(waveform) / SAMPLE_RATE:.2f} s")
    print(f"Durée reconstruite : {len(reconstructed) / SAMPLE_RATE:.2f} s")
    print(f"Itérations Griffin-Lim : {args.iterations}")


if __name__ == "__main__":
    main()
