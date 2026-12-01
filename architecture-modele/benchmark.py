"""Small reproducible inference benchmark for the architecture-modele models.

Examples (run from the repository root):
  python architecture-modele/benchmark.py --task stt --models baseline_ctc deepspeech2 conformer_ctc wav2letter
  python architecture-modele/benchmark.py --task tts --models baseline_tts tacotron2 fastspeech2 transformer_tts hifigan

This measures computational cost and tensor throughput, not speech quality.
Checkpoints are optional; without them the benchmark profiles random weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stt import ConformerCTC, DeepSpeech2, Wav2Letter
from tts import FastSpeech2, Tacotron2, TransformerTTS
from advanced_tts import FastSpeech2HiFiGAN, HiFiGANGenerator, VITSCore
from src.common import audio_to_features, normalize_text, read_manifest
from src.stt_model import STTModel
from src.tts_model import TTSModel


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_weights(model: nn.Module, checkpoint: str | None, device: torch.device):
    if not checkpoint:
        return None
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint absent : {path}")
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before weights_only
        payload = torch.load(path, map_location=device)
    if isinstance(payload, dict) and "model" in payload:
        weights = payload["model"]
    else:
        weights = payload
    model.load_state_dict(weights)
    return payload


def edit_distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def evaluate_stt(model, vocab, rows, device, cache_dir: str, n_mels: int) -> dict:
    if not isinstance(vocab, dict) or "<blank>" not in vocab:
        raise ValueError("Le checkpoint STT doit contenir un vocabulaire CTC avec la clé <blank>")
    inverse = {index: token for token, index in vocab.items()}
    word_errors = words = char_errors = chars = 0
    with torch.inference_mode():
        for row in rows:
            feat = audio_to_features(row["audio"], "stt", cache_dir, sample_rate=16000,
                                     n_fft=400, hop_length=160, win_length=400, n_mels=n_mels)
            x = torch.from_numpy(feat).unsqueeze(0).to(device)
            lengths = torch.tensor([x.size(1)], device=device)
            logits, _ = model(x, lengths)
            ids = logits.argmax(-1)[0].tolist()
            previous, decoded = None, []
            for idx in ids:
                token = inverse.get(idx, "")
                if idx != previous and idx != vocab["<blank>"] and token not in ("<unk>", "<blank>"):
                    decoded.append(token)
                previous = idx
            hyp, ref = normalize_text("".join(decoded)), normalize_text(row["text"])
            hyp_words, ref_words = hyp.split(), ref.split()
            hyp_chars, ref_chars = list(hyp.replace(" ", "")), list(ref.replace(" ", ""))
            word_errors += edit_distance(ref_words, hyp_words)
            words += max(len(ref_words), 1)
            char_errors += edit_distance(ref_chars, hyp_chars)
            chars += max(len(ref_chars), 1)
    return {"eval_samples": len(rows), "wer_percent": round(100 * word_errors / words, 3),
            "cer_percent": round(100 * char_errors / chars, 3)}


def build_model(task: str, name: str, vocab_size: int, n_mels: int, dim: int, layers: int) -> nn.Module:
    if task == "stt":
        constructors = {
            "baseline_ctc": lambda: STTModel(vocab_size, n_mels=n_mels, hidden=dim),
            "deepspeech2": lambda: DeepSpeech2(vocab_size, n_mels=n_mels, hidden=dim, rnn_layers=layers),
            "wav2letter": lambda: Wav2Letter(vocab_size, n_mels=n_mels, channels=dim, layers=layers),
            "conformer_ctc": lambda: ConformerCTC(vocab_size, n_mels=n_mels, dim=dim, heads=4, layers=layers),
        }
    else:
        constructors = {
            "baseline_tts": lambda: TTSModel(vocab_size, n_mels=n_mels, embedding_dim=dim, hidden=dim),
            "tacotron2": lambda: Tacotron2(vocab_size, n_mels=n_mels, embedding_dim=dim, hidden=dim),
            "fastspeech2": lambda: FastSpeech2(vocab_size, n_mels=n_mels, dim=dim, heads=4, layers=layers),
            "transformer_tts": lambda: TransformerTTS(vocab_size, n_mels=n_mels, dim=dim, heads=4, layers=layers),
            "hifigan": lambda: HiFiGANGenerator(n_mels=n_mels),
            "fastspeech2_hifigan": lambda: FastSpeech2HiFiGAN(
                FastSpeech2(vocab_size, n_mels=n_mels, dim=dim, heads=4, layers=layers),
                HiFiGANGenerator(n_mels=n_mels)),
            "vits_core": lambda: VITSCore(vocab_size, n_mels=n_mels, hidden=dim),
        }
    if name not in constructors:
        raise ValueError(f"Modèle '{name}' inconnu pour la tâche {task}")
    return constructors[name]()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_runner(task: str, name: str, model: nn.Module, args, device: torch.device) -> tuple[Callable, int, str]:
    b, t, l = args.batch_size, args.input_frames, args.text_tokens
    if task == "stt":
        x = torch.randn(b, t, args.n_mels, device=device)
        lengths = torch.full((b,), t, dtype=torch.long, device=device)
        return lambda: model(x, lengths), t, "input_frames_per_second"

    if name == "hifigan":
        x = torch.randn(b, args.n_mels, t, device=device)
        sample_count = t * args.hop_length
        return lambda: model(x), sample_count, "output_samples_per_second"

    tokens = torch.randint(1, args.vocab_size, (b, l), device=device)
    lengths = torch.full((b,), l, dtype=torch.long, device=device)
    if name in ("tacotron2", "baseline_tts"):
        return lambda: model.generate(tokens, lengths, max_steps=args.output_frames,
                                      min_steps=args.output_frames + 1), args.output_frames, "mel_frames_per_second"
    if name == "transformer_tts":
        # Fixed-length autoregressive generation avoids checkpoint-dependent stopping.
        return lambda: model.generate(tokens, lengths, max_steps=args.output_frames,
                                      min_steps=args.output_frames + 1), args.output_frames, "mel_frames_per_second"
    if name in ("fastspeech2", "fastspeech2_hifigan"):
        base, remainder = divmod(args.output_frames, l)
        durations = torch.full((b, l), base, dtype=torch.long, device=device)
        if remainder:
            durations[:, :remainder] += 1
        if name == "fastspeech2_hifigan":
            return lambda: model(tokens, lengths, durations=durations, max_len=args.output_frames), args.output_frames * args.hop_length, "output_samples_per_second"
        return lambda: model(tokens, lengths, durations=durations, max_len=args.output_frames), args.output_frames, "mel_frames_per_second"
    if name == "vits_core":
        return lambda: model.infer(tokens, lengths, max_frames=args.output_frames), args.output_frames * args.hop_length, "output_samples_per_second"
    raise ValueError(name)


def benchmark_one(task: str, name: str, args, device: torch.device) -> dict:
    model = build_model(task, name, args.vocab_size, args.n_mels, args.dim, args.layers).to(device).eval()
    checkpoint = args.checkpoint_map.get(name)
    payload = load_weights(model, checkpoint, device)
    params = parameter_count(model)
    runner, amount, throughput_name = make_runner(task, name, model, args, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(args.warmup):
            runner()
        sync(device)
        timings = []
        for _ in range(args.iterations):
            sync(device)
            start = time.perf_counter()
            runner()
            sync(device)
            timings.append((time.perf_counter() - start) * 1000.0)
    mean_ms = sum(timings) / len(timings)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
    result = {
        "task": task,
        "model": name,
        "checkpoint": checkpoint or "random_init",
        "device": str(device),
        "parameters": params,
        "mean_latency_ms": round(mean_ms, 3),
        "median_latency_ms": round(sorted(timings)[len(timings) // 2], 3),
        throughput_name: round(amount * args.batch_size / (mean_ms / 1000.0), 2),
        "peak_cuda_memory_mb": round(peak_mb, 2) if peak_mb is not None else None,
        "batch_size": args.batch_size,
        "input_frames": args.input_frames,
        "text_tokens": args.text_tokens if task == "tts" else None,
        "output_frames": args.output_frames if task == "tts" else None,
    }
    if task == "stt" and args.manifest:
        if payload is None or not isinstance(payload, dict) or "vocab" not in payload:
            raise ValueError(f"--manifest requiert un checkpoint avec vocab pour {name}")
        result.update(evaluate_stt(model, payload["vocab"], args.eval_rows, device, args.cache_dir, args.n_mels))
    else:
        result.update({"eval_samples": None, "wer_percent": None, "cer_percent": None})
    return result


def parse_checkpoint_map(values: list[str]) -> dict[str, str]:
    mapping = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Checkpoint attendu sous la forme modele=chemin : {value}")
        name, path = value.split("=", 1)
        if not name or not path:
            raise ValueError(f"Checkpoint attendu sous la forme modele=chemin : {value}")
        mapping[name] = path
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("stt", "tts"), required=True)
    parser.add_argument("--models", nargs="+", required=True, help="Noms des modèles à comparer")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="MODELE=FICHIER", help="Checkpoint optionnel; répétable")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-frames", type=int, default=500, help="Trames Mel pour STT ou entrée vocoder")
    parser.add_argument("--text-tokens", type=int, default=40)
    parser.add_argument("--output-frames", type=int, default=200)
    parser.add_argument("--vocab-size", type=int, default=40)
    parser.add_argument("--n-mels", type=int, default=80)
    parser.add_argument("--dim", type=int, default=128, help="Taille des couches; doit être divisible par 4 pour Transformer/Conformer")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hop-length", type=int, default=256)
    parser.add_argument("--manifest", help="Manifest de test STT (nécessite des checkpoints contenant vocab)")
    parser.add_argument("--cache-dir", default="data/cache/benchmark")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--out", default="architecture-modele/benchmark_results.json")
    args = parser.parse_args()
    if min(args.batch_size, args.input_frames, args.text_tokens, args.output_frames, args.iterations) <= 0 or args.warmup < 0:
        parser.error("Les tailles et --iterations doivent être positives; --warmup doit être positif ou nul")
    try:
        args.checkpoint_map = parse_checkpoint_map(args.checkpoint)
        args.eval_rows = read_manifest(args.manifest) if args.manifest else []
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA demandé, mais indisponible")
        results = [benchmark_one(args.task, name, args, device) for name in args.models]
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.error(str(exc))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Résultats écrits dans : {out} et {csv_path}")


if __name__ == "__main__":
    main()
