from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Crée des manifestes TTS depuis les CSV du petit corpus tts/.")
    parser.add_argument("--root", default="tts", help="Racine contenant le dossier du locuteur")
    parser.add_argument("--speaker", default="", help="Identifiant du locuteur (détecté automatiquement si omis)")
    parser.add_argument("--output-dir", default="manifests/tts_luba")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    speakers = [root / args.speaker] if args.speaker else [p for p in root.iterdir() if p.is_dir()]
    speakers = [p for p in speakers if (p / "train.csv").is_file() and (p / "val.csv").is_file()]
    if len(speakers) != 1:
        raise ValueError(f"Un seul dossier locuteur avec train.csv et val.csv est attendu; trouvé: {len(speakers)}")
    speaker = speakers[0]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for split in ("train", "val"):
        count = 0
        with (speaker / f"{split}.csv").open("r", encoding="utf-8-sig", newline="") as source, \
             (output_dir / f"{split}.csv").open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=["audio", "text"])
            writer.writeheader()
            for row in csv.reader(source, delimiter="|"):
                if len(row) < 2:
                    continue
                audio_id = row[0].strip()
                text = (row[2] if len(row) > 2 and row[2].strip() else row[1]).strip()
                # The corpus keeps recordings under wavs/, while accepting a
                # flat layout too makes the manifest builder reusable.
                flat_audio = speaker / f"{audio_id}.wav"
                nested_audio = speaker / "wavs" / f"{audio_id}.wav"
                audio = nested_audio if nested_audio.is_file() else flat_audio
                if text and audio.is_file():
                    writer.writerow({"audio": str(audio), "text": text})
                    count += 1
        if count == 0:
            raise ValueError(f"Aucun exemple audio/texte valide dans {split}.csv")
        total += count
        print(f"{split}: {count} exemples -> {(output_dir / f'{split}.csv').resolve()}")
    print(f"Corpus prêt: {total} clips, locuteur {speaker.name}")


if __name__ == "__main__":
    main()
