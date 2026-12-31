# EntraÃ®nement et synthÃ¨se TTS

Le dossier `tts/` contient 499 clips validÃ©s d'une seule locutrice Common Voice (449 pour train, 50 pour validation), convertis en WAV mono Ã  22,05 kHz. Le modÃ¨le acoustique TTS et le vocodeur neuronal de type HiFi-GAN sont entraÃ®nÃ©s depuis une initialisation alÃ©atoire, sans poids prÃ©-entraÃ®nÃ©s.

Depuis la racine du projet, avec l'environnement virtuel activÃ© :

```powershell
python scripts/make_tts_manifest.py --root tts --output-dir manifests/tts_luba
python src/train_tts.py --manifest manifests/tts_luba/train.csv --val-manifest manifests/tts_luba/val.csv --out checkpoints/tts_luba --epochs 100 --batch-size 2 --lr 0.0002 --patience 20
python src/train_vocoder.py --manifest manifests/tts_luba/train.csv --val-manifest manifests/tts_luba/val.csv --out checkpoints/vocoder_luba --epochs 200 --batch-size 8
```

Les meilleurs checkpoints sont `checkpoints/tts_luba/best.pt` et `checkpoints/vocoder_luba/best.pt`. L'entraÃ®nement du vocodeur est un GAN et bÃ©nÃ©ficie fortement d'un GPU. Il calcule ses Mels depuis les WAV du manifeste et n'utilise aucun modÃ¨le prÃ©-entraÃ®nÃ©.

Pour tester une phrase directement :

```powershell
python src/infer_tts.py --checkpoint checkpoints/tts_luba/best.pt --vocoder-checkpoint checkpoints/vocoder_luba/best.pt --text "Ta phrase ici" --output generated.wav
```

Puis dÃ©marre l'interface :

```powershell
uvicorn src.api:app --reload
```

Ouvre `http://127.0.0.1:8000`, ou utilise `POST /tts/synthesize` et `GET /health/tts`. L'API demande les deux checkpoints; dÃ©finis `TTS_CHECKPOINT` et `TTS_VOCODER_CHECKPOINT` pour en choisir d'autres.

Le modÃ¨le ne peut prononcer correctement que les caractÃ¨res prÃ©sents dans son vocabulaire d'entraÃ®nement. Avec 449 clips d'entraÃ®nement, une synthÃ¨se mÃ©diocre ou instable reste possible : le vocodeur apprend sur un petit corpus et part de zÃ©ro. Le TTS doit aussi produire des Mels proches de ceux du corpus pour que le vocodeur les convertisse proprement.
