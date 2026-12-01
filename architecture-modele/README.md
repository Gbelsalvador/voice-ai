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
| TTS / vocoder | `HiFiGANGenerator` | upsampling transposé + blocs résiduels | waveform `[B,1,N]` |
| TTS / vocoder | `MultiPeriodDiscriminator` | discriminateurs périodiques (MPD) | scores et cartes de caractéristiques |
| TTS / vocoder | `MultiScaleDiscriminator` | discriminateurs multi-échelle (MSD) | scores et cartes de caractéristiques |
| TTS hybride | `FastSpeech2HiFiGAN` | FastSpeech2 + générateur HiFi-GAN | waveform et sorties acoustiques |
| TTS end-to-end | `VITSCore` | prior texte, posterior audio, flux affine, prédicteur durée et générateur | waveform et tenseurs de pertes |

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

## HiFi-GAN et architecture hybride

Le vocoder reçoit des mels en `[B, n_mels, frames]` et produit `[B, 1, samples]`. Avec les paramètres par défaut, le facteur d'upsampling est 256 : il faut donc utiliser une représentation Mel avec `hop_length=256`, la même normalisation et les mêmes filtres Mel pendant le prétraitement et la génération.

```python
from advanced_tts import HiFiGANGenerator, MultiPeriodDiscriminator, MultiScaleDiscriminator
from advanced_tts import FastSpeech2HiFiGAN

vocoder = HiFiGANGenerator(n_mels=80)
mpd, msd = MultiPeriodDiscriminator(), MultiScaleDiscriminator()
# L'audio réel et généré doivent être alignés et de longueur compatible.
fake_wave = vocoder(mel_batch.transpose(1, 2))
real_scores = mpd(real_wave)  # répéter aussi avec msd(real_wave)
fake_scores = mpd(fake_wave)
```

`discriminator_hinge_loss`, `generator_hinge_loss` et `feature_matching_loss` dans `advanced_tts.py` fournissent les pertes adversariales et de matching de caractéristiques. Il faut entraîner le discriminateur et le générateur avec des étapes d'optimisation distinctes. Le wrapper `FastSpeech2HiFiGAN` assemble les modules, mais ne définit pas à lui seul la stratégie d'entraînement des deux réseaux.

## VITS

`VITSCore` regroupe les composants d'un modèle latent texte-vers-waveform : encodeur de texte, distribution prior conditionnelle, encodeur posterior sur les mels, flux affine, prédicteur de durée et décodeur waveform. L'entraînement attend des durées/alignment par token dont la somme égale `mel_lengths` pour chaque exemple :

```python
from advanced_tts import VITSCore

model = VITSCore(vocab_size=35, n_mels=80)
result = model(tokens, token_lengths, mel_targets, mel_lengths, durations)
fake_wave = result["waveform"]
# Ajouter les objectifs KL, durée, adversariaux waveform, feature matching et
# reconstruction spectrale adaptés au protocole choisi.
audio, predicted_durations = model.infer(tokens, token_lengths)
```

Cette classe est une base VITS inspirée, pas une reproduction complète de VITS : elle ne calcule pas la recherche d'alignement monotone (MAS), ne contient pas le prédicteur de durée stochastique du papier et n'inclut pas le discriminateur multi-période/échelle dans son `forward`. Les durées fournies servent d'alignement supervisé pour garder la recherche modifiable. Le vocoder compact intégré doit lui aussi être entraîné adversarialement sur les formes d'onde. Le modèle original combine un CVAE, un prior conditionnel, des flows, un alignement monotone et l'apprentissage adversarial de waveform [papier VITS](https://proceedings.mlr.press/v139/kim21f.html). Les architectures du générateur et des discriminateurs HiFi-GAN sont inspirées de [HiFi-GAN](https://arxiv.org/abs/2010.05646). La composition FastSpeech2 + HiFi-GAN est une architecture à deux étapes : FastSpeech2 prédit le Mel et HiFi-GAN le waveform, comme les systèmes TTS acoustique-plus-vocoder décrits dans le [papier FastSpeech 2](https://arxiv.org/abs/2006.04558).

## Comparer les coûts d'inférence

Le script `benchmark.py` profile paramètres, latence moyenne/médiane, débit de tenseurs et mémoire CUDA maximale. Il exécute des formes d'entrée synthétiques pour ces mesures de vitesse. Pour le STT, tu peux aussi donner un manifest de test et des checkpoints contenant leur vocabulaire : le script calcule alors WER et CER sur les mêmes exemples. Sans checkpoint, les poids sont aléatoires et seules les mesures de coût de calcul ont un sens. Le TTS rapporte ici le coût d'inférence, pas une métrique de qualité vocale.

```powershell
# STT
python architecture-modele/benchmark.py --task stt --models baseline_ctc deepspeech2 conformer_ctc wav2letter `
  --input-frames 500 --batch-size 1 --iterations 20 --out architecture-modele/results/stt.json

# STT : ajoute WER/CER calculés sur un jeu de test indépendant
python architecture-modele/benchmark.py --task stt --models baseline_ctc `
  --checkpoint baseline_ctc=checkpoints/stt_fr/best.pt --manifest manifests/stt_test.csv `
  --dim 256 --iterations 20 --out architecture-modele/results/stt_quality.json

# TTS (les modèles autorégressifs sont bornés à 200 trames de sortie)
python architecture-modele/benchmark.py --task tts --models baseline_tts tacotron2 fastspeech2 transformer_tts fastspeech2_hifigan hifigan vits_core `
  --text-tokens 40 --output-frames 200 --iterations 10 --out architecture-modele/results/tts.json

# Un checkpoint par modèle, format brut state_dict ou dictionnaire contenant la clé "model"
python architecture-modele/benchmark.py --task stt --models conformer_ctc deepspeech2 `
  --checkpoint conformer_ctc=checkpoints/conformer/best.pt `
  --checkpoint deepspeech2=checkpoints/deepspeech2/best.pt
```

Chaque lancement écrit un JSON et un CSV. Pour un benchmark équitable, garde le même appareil, batch size, nombre d'itérations, taille d'entrée et paramètres de modèle; lance plusieurs fois et rapporte la médiane. Les checkpoints doivent correspondre à l'architecture, au vocabulaire, aux dimensions (`--dim`, `--layers`, `--n-mels`) et aux conventions acoustiques utilisées. Pour le STT, passe un checkpoint et un manifest tenu à part pour obtenir WER/CER; ne réutilise pas les données d'entraînement comme jeu de test.

## Limites et comparaisons

Ce sont des implémentations de référence compactes inspirées des familles publiées, pas des reproductions bit-à-bit de chaque article. En particulier, `Tacotron2` n'a pas de convolution d'attention de localisation et prédit une trame par étape; `ConformerCTC` n'ajoute pas d'encodage positionnel relatif; `FastSpeech2` suppose un alignement/durations disponibles pour un apprentissage supervisé utile. Toutes ces décisions sont exposées pour faciliter les modifications et ablations.

Conserve les mêmes manifestes, découpages, caractéristiques audio, vocabulaires et graines lorsque tu compares les modèles. Pour CTC, les indices de vocabulaire doivent réserver l'indice blank. Pour TTS, l'indice 0 est utilisé comme padding. Le présent dossier n'est pas connecté aux scripts d'entraînement existants afin de garder les expériences actuelles intactes.
