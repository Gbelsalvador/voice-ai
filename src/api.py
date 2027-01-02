from __future__ import annotations

import io
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

try:  # Supporte `uvicorn src.api:app` et `python src/api.py`.
    from .stt_model import STTModel
    from .tts_model import TTSModel
    from .vocoder_model import VocoderGenerator
    from .common import encode_text
except ImportError:  # pragma: no cover - chemin d'exécution directe
    from stt_model import STTModel
    from tts_model import TTSModel
    from vocoder_model import VocoderGenerator
    from common import encode_text


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "stt_tshiluba" / "best.pt"
CHECKPOINT_PATH = Path(os.getenv("STT_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
if not CHECKPOINT_PATH.is_absolute():
    CHECKPOINT_PATH = ROOT / CHECKPOINT_PATH
DEFAULT_TTS_CHECKPOINT = ROOT / "checkpoints" / "tts_luba_scheduled" / "best.pt"
TTS_CHECKPOINT_PATH = Path(os.getenv("TTS_CHECKPOINT", str(DEFAULT_TTS_CHECKPOINT)))
if not TTS_CHECKPOINT_PATH.is_absolute():
    TTS_CHECKPOINT_PATH = ROOT / TTS_CHECKPOINT_PATH
DEFAULT_VOCODER_CHECKPOINT = ROOT / "checkpoints" / "vocoder_luba" / "best.pt"
TTS_VOCODER_CHECKPOINT_PATH = Path(os.getenv("TTS_VOCODER_CHECKPOINT", str(DEFAULT_VOCODER_CHECKPOINT)))
if not TTS_VOCODER_CHECKPOINT_PATH.is_absolute():
    TTS_VOCODER_CHECKPOINT_PATH = ROOT / TTS_VOCODER_CHECKPOINT_PATH

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app = FastAPI(title="Voice AI API", version="1.0.0")
WEB_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str


class TranscriptionResponse(BaseModel):
    text: str


class TTSHealthResponse(BaseModel):
    status: str
    model: str
    device: str


@app.get("/", include_in_schema=False)
def web_interface():
    return FileResponse(WEB_PAGE)


def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise RuntimeError(f"Checkpoint introuvable : {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    vocab = checkpoint["vocab"]
    model = STTModel(len(vocab), n_mels=checkpoint.get("n_mels", 80)).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, vocab


def load_tts_model():
    if not TTS_CHECKPOINT_PATH.is_file():
        raise RuntimeError(f"Checkpoint TTS introuvable : {TTS_CHECKPOINT_PATH}")
    checkpoint = torch.load(TTS_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    vocab = checkpoint["vocab"]
    model = TTSModel(len(vocab), n_mels=checkpoint.get("n_mels", 80)).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if not TTS_VOCODER_CHECKPOINT_PATH.is_file():
        raise RuntimeError(
            f"Checkpoint du vocodeur introuvable : {TTS_VOCODER_CHECKPOINT_PATH}. "
            "EntraÃ®ne-le avec `python src/train_vocoder.py` avant de lancer l'API."
        )
    vocoder_checkpoint = torch.load(TTS_VOCODER_CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    vocoder = VocoderGenerator(
        n_mels=vocoder_checkpoint.get("n_mels", checkpoint.get("n_mels", 80)),
        initial_channels=vocoder_checkpoint.get("initial_channels", 128),
        upsample_rates=tuple(vocoder_checkpoint.get("upsample_rates", (8, 8, 4))),
        resblock_kernels=tuple(vocoder_checkpoint.get("resblock_kernels", (3, 5, 7))),
    ).to(DEVICE)
    vocoder.load_state_dict(vocoder_checkpoint["model"])
    vocoder.eval()
    return model, vocab, checkpoint, vocoder


try:
    model, vocab = load_model()
    load_error = None
except Exception as exc:
    model, vocab = None, None
    load_error = str(exc)

try:
    tts_model, tts_vocab, tts_checkpoint, tts_vocoder = load_tts_model()
    tts_load_error = None
except Exception as exc:
    tts_model, tts_vocab, tts_checkpoint, tts_vocoder = None, None, None, None
    tts_load_error = str(exc)


def decode(logits: torch.Tensor, token_vocab: dict[str, int]) -> str:
    id_to_token = {value: key for key, value in token_vocab.items()}
    blank = token_vocab["<blank>"]
    previous = None
    chars = []
    for idx in logits.argmax(-1)[0].tolist():
        if idx != previous and idx != blank and id_to_token.get(idx) not in ("<unk>", "<blank>"):
            chars.append(id_to_token[idx])
        previous = idx
    return "".join(chars).strip()


@app.get("/health", response_model=HealthResponse)
def health():
    if model is None:
        raise HTTPException(status_code=503, detail=load_error)
    return HealthResponse(status="ok", model=str(CHECKPOINT_PATH), device=str(DEVICE))


@app.get("/health/tts", response_model=TTSHealthResponse)
def tts_health():
    if tts_model is None:
        raise HTTPException(status_code=503, detail=tts_load_error)
    return TTSHealthResponse(
        status="ok", model=f"{TTS_CHECKPOINT_PATH} + {TTS_VOCODER_CHECKPOINT_PATH}", device=str(DEVICE)
    )


@app.post("/tts/synthesize")
def synthesize(text: str = Form(...)):
    if tts_model is None:
        raise HTTPException(status_code=503, detail=tts_load_error)
    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Saisis un texte à prononcer.")
    if len(text) > 500:
        raise HTTPException(status_code=400, detail="Le texte est limité à 500 caractères.")
    try:
        ids = encode_text(text, tts_vocab, "tts")
        tokens = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=DEVICE)
        with torch.inference_mode():
            mel_log, _ = tts_model.generate(tokens, lengths, max_steps=min(1200, max(160, len(ids) * 18)))
            # TTSModel returns [batch, frames, mel bands]; vocoder takes [batch, mel bands, frames].
            waveform = tts_vocoder(mel_log.transpose(1, 2)).squeeze(0).squeeze(0).cpu().numpy()
        sample_rate = tts_checkpoint.get("sample_rate", 22050)
        waveform = np.nan_to_num(waveform)
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak:
            waveform = 0.95 * waveform / peak
        audio_buffer = io.BytesIO()
        sf.write(audio_buffer, waveform, sample_rate, format="WAV", subtype="PCM_16")
        return Response(audio_buffer.getvalue(), media_type="audio/wav", headers={"Content-Disposition": 'inline; filename="synthese.wav"'})
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=f"Synthèse impossible : {exc}") from exc


@app.post("/stt/transcribe", response_model=TranscriptionResponse)
async def transcribe(audio: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail=load_error)
    try:
        content = await audio.read()
        if not content:
            raise ValueError("Le fichier audio est vide.")
        waveform, sample_rate = sf.read(io.BytesIO(content), dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1)
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000)
        mel = librosa.feature.melspectrogram(
            y=waveform, sr=16000, n_fft=400, hop_length=160, win_length=400,
            n_mels=80, fmin=40, fmax=8000, power=2.0,
        )
        features = np.log(np.maximum(mel, 1e-5)).T.astype(np.float32)
        features = (features - features.mean()) / (features.std() + 1e-5)
        x = torch.from_numpy(features).unsqueeze(0).to(DEVICE)
        lengths = torch.tensor([x.shape[1]], device=DEVICE)
        with torch.inference_mode():
            logits, _ = model(x, lengths)
        return TranscriptionResponse(text=decode(logits, vocab))
    except (ValueError, RuntimeError, sf.SoundFileError) as exc:
        raise HTTPException(status_code=400, detail=f"Audio invalide ou non pris en charge : {exc}") from exc
