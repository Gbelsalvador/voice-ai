# Architectures de référence STT / TTS

Ce dossier fournit des modèles PyTorch indépendants, construits à partir de couches natives et initialisés aléatoirement. Aucun poids pré-entraîné n'est chargé. Ils sont destinés à des expériences et à des comparaisons avec `src/stt_model.py` et `src/tts_model.py`.

## Modèles

| Tâche | Classe | Architecture | Sortie |
|---|---|---|---|
| STT | `DeepSpeech2` | CNN, BiGRU, projection CTC | logits `[B,T',V]`, longueurs `[B]` |
| STT | `Wav2Letter` | réseau convolutionnel temporel, CTC | logits `[B,T,V]`, longueurs d'entrée |
| STT | `ConformerCTC` | sous-échantillonnage CNN, blocs Conformer, CTC | logits `[B,T',V]`, longueurs `[B]` |
| TTS | `Tacotron2` | encodeur BiLSTM, attention additive, décodeur autorégressif | mel, stop logits, alignements |
| TTS | `FastSpeech2` | encodeur/décodeur Transformer, prédicteurs durée/hauteur/énergie | mel, prédictions variance, longueurs mel |
| TTS | `TransformerTTS` | encodeur Transformer, décodeur causal autorégressif | mel, stop logits, `None` |

## Utilisation

Depuis la racine du dépôt, ajoute le dossier au chemin Python (son nom contient un tiret, donc importe ses modules par leur nom de fichier) :

```python
import sys
sys.path.insert(0, "architecture-modele")

import torch
from stt import ConformerCTC
from tts import FastSpeech2

# STT : log-mels normalisés [batch, temps, bandes]
stt = ConformerCTC(vocab_size=35, n_mels=80, dim=128, heads=4, layers=2)
features = torch.randn(2, 400, 80)
feature_lengths = torch.tensor([400, 320])
logits, output_lengths = stt(features, feature_lengths)
# Pour l'entraînement, convertir logits en log-probabilités et utiliser
# torch.nn.CTCLoss(blank=indice_blank) avec output_lengths.

# TTS : IDs texte avec padding 0, longueurs réelles, durées de trame facultatives
tts = FastSpeech2(vocab_size=35, n_mels=80, dim=128, heads=4, layers=2)
tokens = torch.tensor([[3, 4, 5, 0], [6, 7, 8, 9]])
token_lengths = torch.tensor([3, 4])
mel, log_duration, pitch, energy, mel_lengths = tts(tokens, token_lengths)
```

Pour entraîner `FastSpeech2` de manière supervisée, fournis `durations`, et éventuellement `pitch` et `energy`, calculés depuis les audios. La durée cible est le nombre de trames acoustiques alignées sur chaque token. Sans durées cibles, le modèle utilise ses durées prédites, ce qui convient à l'inférence mais ne fournit pas à lui seul un alignement stable au début de l'entraînement.

`Tacotron2` attend les mels cibles en argument :

```python
mel_pred, stop_logits, alignments = tacotron(tokens, token_lengths, mel_targets)
```

`TransformerTTS` utilise également le teacher forcing sur les mels :

```python
mel_pred, stop_logits, _ = transformer_tts(tokens, token_lengths, mel_targets)
```

Les deux modèles autorégressifs offrent une méthode `generate(tokens, token_lengths, ...)` pour produire des mels sans cibles. Un vocoder reste nécessaire pour convertir ces mels en audio. `Wav2Letter` conserve la résolution temporelle d'entrée; les deux autres encodeurs STT réduisent les trames, et renvoient les longueurs réduites pour CTC.

## Limites et comparaisons

Ce sont des implémentations de référence compactes inspirées des familles publiées, pas des reproductions bit-à-bit de chaque article. En particulier, `Tacotron2` n'a pas de convolution d'attention de localisation et prédit une trame par étape; `ConformerCTC` n'ajoute pas d'encodage positionnel relatif; `FastSpeech2` suppose un alignement/durations disponibles pour un apprentissage supervisé utile. Toutes ces décisions sont exposées pour faciliter les modifications et ablations.

Conserve les mêmes manifestes, découpages, caractéristiques audio, vocabulaires et graines lorsque tu compares les modèles. Pour CTC, les indices de vocabulaire doivent réserver l'indice blank. Pour TTS, l'indice 0 est utilisé comme padding. Le présent dossier n'est pas connecté aux scripts d'entraînement existants afin de garder les expériences actuelles intactes.
