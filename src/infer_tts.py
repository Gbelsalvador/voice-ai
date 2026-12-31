from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch

from common import encode_text
from tts_model import TTSModel
from vocoder_model import VocoderGenerator


def main():
    parser = argparse.ArgumentParser(description="SynthÃ¨se TTS avec le vocodeur neuronal entraÃ®nÃ© localement.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint du modÃ¨le acoustique TTS")
    parser.add_argument("--vocoder-checkpoint", default="checkpoints/vocoder_luba/best.pt")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", default="generated.wav")
    parser.add_argument("--max-frames", type=int, default=1200)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    vocoder_checkpoint = torch.load(args.vocoder_checkpoint, map_location=device, weights_only=False)
    vocab = checkpoint["vocab"]
    ids = encode_text(args.text, vocab, "tts")
    text = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    text_len = torch.tensor([len(ids)], dtype=torch.long, device=device)

    model = TTSModel(len(vocab), n_mels=checkpoint.get("n_mels", 80)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    vocoder = VocoderGenerator(
        n_mels=vocoder_checkpoint.get("n_mels", checkpoint.get("n_mels", 80)),
        initial_channels=vocoder_checkpoint.get("initial_channels", 128),
        upsample_rates=tuple(vocoder_checkpoint.get("upsample_rates", (8, 8, 4))),
        resblock_kernels=tuple(vocoder_checkpoint.get("resblock_kernels", (3, 5, 7))),
    ).to(device)
    vocoder.load_state_dict(vocoder_checkpoint["model"])
    vocoder.eval()

    with torch.inference_mode():
        mel_log, _ = model.generate(text, text_len, max_steps=args.max_frames)
        # TTS returns [batch, frames, mel bands], while the vocoder takes [batch, mel bands, frames].
        waveform = vocoder(mel_log.transpose(1, 2)).squeeze(0).squeeze(0).cpu().numpy()
    peak = float(abs(waveform).max()) if waveform.size else 0.0
    if peak > 0:
        waveform = 0.95 * waveform / peak
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = vocoder_checkpoint.get("sample_rate", checkpoint.get("sample_rate", 22050))
    sf.write(output, waveform, sample_rate)
    print(f"Audio gÃ©nÃ©rÃ© : {output.resolve()}")


if __name__ == "__main__":
    main()
