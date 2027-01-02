from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import SpeechDataset, build_vocab, read_manifest, save_vocab, set_seed, split_rows, write_json
from tts_model import TTSModel


def collate(batch):
    mels, texts, _ = zip(*batch)
    mel_lengths = torch.tensor([len(x) for x in mels], dtype=torch.long)
    text_lengths = torch.tensor([len(x) for x in texts], dtype=torch.long)
    max_mel = int(mel_lengths.max())
    max_text = int(text_lengths.max())
    mel_batch = torch.zeros(len(mels), max_mel, mels[0].shape[1], dtype=torch.float32)
    text_batch = torch.zeros(len(texts), max_text, dtype=torch.long)
    for i, (mel, text) in enumerate(zip(mels, texts)):
        mel_batch[i, :len(mel)] = mel
        text_batch[i, :len(text)] = text
    return text_batch, text_lengths, mel_batch, mel_lengths


def run_epoch(model, loader, optimizer, device, train: bool, teacher_forcing_probability: float = 1.0,
              guided_attention_weight: float = 0.1, guided_attention_sigma: float = 0.2):
    model.train(train)
    total_loss = 0.0
    batches = 0
    for text, text_len, target, mel_len in loader:
        text = text.to(device)
        target = target.to(device)
        text_len = text_len.to(device)
        mel_len = mel_len.to(device)
        with torch.set_grad_enabled(train):
            pred_mel, pred_stop, attention = model(
                text, text_len, target,
                teacher_forcing_probability=teacher_forcing_probability if train else 1.0,
            )
            steps = target.size(1)
            mask = torch.arange(steps, device=device).unsqueeze(0) < mel_len.unsqueeze(1)
            mel_error = torch.abs(pred_mel - target) * mask.unsqueeze(-1)
            mel_loss = mel_error.sum() / (mask.sum().clamp(min=1) * target.size(-1))
            stop_target = torch.zeros_like(pred_stop)
            stop_target[torch.arange(len(mel_len), device=device), mel_len - 1] = 1.0
            stop_error = F.binary_cross_entropy_with_logits(pred_stop, stop_target, reduction="none")
            stop_loss = (stop_error * mask).sum() / mask.sum().clamp(min=1)
            frame_pos = torch.arange(steps, device=device, dtype=torch.float32)[None, :, None]
            frame_pos = frame_pos / mel_len.clamp(min=1).to(torch.float32)[:, None, None]
            text_pos = torch.arange(text.size(1), device=device, dtype=torch.float32)[None, None, :]
            text_pos = text_pos / text_len.clamp(min=1).to(torch.float32)[:, None, None]
            distance = frame_pos - text_pos
            guided_mask = 1.0 - torch.exp(-(distance ** 2) / (2.0 * guided_attention_sigma ** 2))
            valid_text = torch.arange(text.size(1), device=device)[None, :] < text_len[:, None]
            guided_valid = mask.unsqueeze(-1) & valid_text[:, None, :]
            guided_attention_loss = (attention * guided_mask * guided_valid).sum() / guided_valid.sum().clamp(min=1)
            loss = mel_loss + 0.2 * stop_loss + guided_attention_weight * guided_attention_loss
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += float(loss.detach().cpu())
        batches += 1
    return total_loss / max(batches, 1)


@torch.inference_mode()
def free_run_validation(model, dataset, indices, device, max_frames: int) -> tuple[float, list[dict]]:
    """Measure full-utterance mel prediction while the decoder feeds back its own outputs."""
    model.eval()
    errors = []
    details = []
    for index in indices:
        target, text, _ = dataset[index]
        frames = min(len(target), max_frames) if max_frames > 0 else len(target)
        tokens = text.unsqueeze(0).to(device)
        text_lengths = torch.tensor([len(text)], dtype=torch.long, device=device)
        predicted, _ = model.generate(
            tokens, text_lengths, max_steps=frames,
            stop_threshold=1.1, min_steps=frames + 1,
        )
        errors.append(F.l1_loss(predicted[0, :frames], target[:frames].to(device)).item())
        details.append({"index": int(index), "frames": int(frames), "mel_l1": errors[-1]})
    return sum(errors) / max(len(errors), 1), details


def duration_stratified_indices(dataset, count: int) -> list[int]:
    """Pick validation utterances spread across the full duration range."""
    ordered = sorted(range(len(dataset)), key=lambda i: len(dataset[i][0]))
    count = max(1, min(count, len(ordered)))
    if count == 1:
        return [ordered[len(ordered) // 2]]
    positions = [round(i * (len(ordered) - 1) / (count - 1)) for i in range(count)]
    return [ordered[position] for position in positions]


def main():
    p = argparse.ArgumentParser(description="Entraîner un TTS texte-mel depuis une initialisation aléatoire.")
    p.add_argument("--manifest", required=True, help="CSV avec colonnes audio,text")
    p.add_argument("--out", default="checkpoints/tts_luba_scheduled")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--val-manifest", help="Manifest de validation séparé")
    p.add_argument("--cache-dir", default="data/cache/tts")
    p.add_argument("--patience", type=int, default=10, help="Nombre de contrôles libres sans progrès; 0 désactive")
    p.add_argument("--free-run-every", type=int, default=5)
    p.add_argument("--free-run-samples", type=int, default=10)
    p.add_argument("--free-run-max-frames", type=int, default=0,
                   help="0 évalue la phrase entière; sinon limite le nombre de frames")
    p.add_argument("--teacher-forcing-end", type=float, default=0.65)
    p.add_argument("--teacher-forcing-hold", type=float, default=0.2,
                   help="Part des epochs conservée à teacher forcing=1 avant la décroissance")
    p.add_argument("--guided-attention-weight", type=float, default=0.1)
    p.add_argument("--guided-attention-sigma", type=float, default=0.2)
    args = p.parse_args()
    if not 0.0 <= args.teacher_forcing_end <= 1.0:
        p.error("teacher-forcing-end doit être compris entre 0 et 1")
    if not 0.0 <= args.teacher_forcing_hold < 1.0:
        p.error("teacher-forcing-hold doit être compris entre 0 inclus et 1 exclu")
    if args.free_run_max_frames < 0 or args.free_run_every < 1 or args.free_run_samples < 1:
        p.error("free-run-max-frames doit être >= 0; free-run-every et free-run-samples doivent être >= 1")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_manifest(args.manifest)
    if args.val_manifest:
        train_rows, val_rows = rows, read_manifest(args.val_manifest)
    else:
        train_rows, val_rows = split_rows(rows, val_fraction=0.1, seed=args.seed)
    vocab = build_vocab((r["text"] for r in train_rows), "tts")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_vocab(vocab, out / "vocab.json")
    train_ds = SpeechDataset(train_rows, vocab, "tts", cache_dir=args.cache_dir)
    val_ds = SpeechDataset(val_rows, vocab, "tts", cache_dir=args.cache_dir)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, collate_fn=collate)

    model = TTSModel(len(vocab), n_mels=80).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    # Fixed validation utterances spread across short, medium, and long durations.
    indices = duration_stratified_indices(val_ds, args.free_run_samples)
    best_free_run = float("inf")
    history = []
    stale_checks = 0
    checks = 0
    print(f"Device={device} | train={len(train_ds)} | val={len(val_ds)} | vocab={len(vocab)}")
    print(f"Initialisation aléatoire; scheduled sampling activé; exemples libres={len(indices)}")

    for epoch in range(1, args.epochs + 1):
        decay_progress = max(0.0, (epoch - 1 - args.teacher_forcing_hold * args.epochs)
                             / max((1.0 - args.teacher_forcing_hold) * args.epochs - 1, 1))
        teacher_forcing = 1.0 - decay_progress * (1.0 - args.teacher_forcing_end)
        train_loss = run_epoch(
            model, train_dl, optimizer, device, True, teacher_forcing,
            args.guided_attention_weight, args.guided_attention_sigma,
        )
        val_loss = run_epoch(model, val_dl, optimizer, device, False)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "teacher_forced_val_loss": val_loss,
            "teacher_forcing_probability": teacher_forcing,
        }
        line = (f"Epoch {epoch:03d}/{args.epochs} | train={train_loss:.4f} "
                f"| val_teacher={val_loss:.4f} | teacher_forcing={teacher_forcing:.3f}")

        should_check = epoch == 1 or epoch % args.free_run_every == 0 or epoch == args.epochs
        if should_check:
            free_run_loss, free_run_details = free_run_validation(
                model, val_ds, indices, device, args.free_run_max_frames,
            )
            record["free_run_val_loss"] = free_run_loss
            checks += 1
            line += f" | val_free={free_run_loss:.4f}"
            if free_run_loss < best_free_run:
                best_free_run = free_run_loss
                stale_checks = 0
                torch.save({
                    "model": model.state_dict(),
                    "vocab": vocab,
                    "n_mels": 80,
                    "sample_rate": 22050,
                    "n_fft": 1024,
                    "hop_length": 256,
                    "win_length": 1024,
                    "validation_free_run_loss": best_free_run,
                    "validation_free_run_details": free_run_details,
                    "epoch": epoch,
                }, out / "best.pt")
            else:
                stale_checks += 1
        history.append(record)
        print(line)
        write_json({
            "history": history,
            "best_free_run_val_loss": best_free_run,
            "free_run_validation_indices": indices,
            "free_run_max_frames": args.free_run_max_frames,
            "free_run_validation_details": free_run_details if should_check else None,
            "teacher_forcing_end": args.teacher_forcing_end,
            "teacher_forcing_hold": args.teacher_forcing_hold,
            "guided_attention_weight": args.guided_attention_weight,
            "guided_attention_sigma": args.guided_attention_sigma,
        }, out / "history.json")
        if args.patience and should_check and checks > 1 and stale_checks >= args.patience:
            print(f"Arrêt anticipé après {args.patience} contrôles libres sans progrès.")
            break
    print(f"Meilleur checkpoint génération libre : {out / 'best.pt'}")


if __name__ == "__main__":
    main()
