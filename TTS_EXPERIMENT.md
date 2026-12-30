# Expérience TTS sur le petit corpus fourni

Le dossier `tts/` contient 28 clips d'un seul locuteur, séparés en 25 exemples d'entraînement et 3 de validation. C'est assez pour vérifier le pipeline et observer un surapprentissage, mais pas pour produire une voix robuste. Le modèle part d'une initialisation aléatoire et reconstruit l'audio avec Griffin-Lim.

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
python scripts/make_tts_manifest.py --root tts --output-dir manifests/tts_luba
python src/train_tts.py --manifest manifests/tts_luba/train.csv --val-manifest manifests/tts_luba/val.csv --out checkpoints/tts_luba --epochs 100 --batch-size 2 --lr 0.0002 --patience 20
```

Le meilleur checkpoint est écrit dans `checkpoints/tts_luba/best.pt`. Les spectrogrammes pré-calculés sont mis en cache sous `data/cache/tts/`. La validation reste séparée du train.

Démarre ensuite l'interface :

```powershell
uvicorn src.api:app --reload
```

Ouvre `http://127.0.0.1:8000` et utilise le panneau TTS pour saisir une phrase puis écouter le WAV retourné. L'API expose aussi `POST /tts/synthesize` et `GET /health/tts`. Pour sélectionner un autre checkpoint avant le démarrage, définis `TTS_CHECKPOINT`.

Le modèle ne peut prononcer correctement que les caractères présents dans son vocabulaire d'entraînement. Avec seulement 25 clips, une synthèse médiocre ou instable est attendue; l'expérience sert à observer le processus, pas à évaluer une qualité de production.
