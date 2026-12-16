"""Speech-to-text sidecar for the post-survey voice answers.

The tour app (app.py) saves each recorded answer as a WAV file under data/survey_audio/ and asks
this server for the transcript. It runs in its own Python environment because the model needs
PyTorch, which the app itself does not use.

    C:\\Users\\jinsw\\stt_env\\Scripts\\python.exe stt_server.py

Model: IBM Granite Speech 5.0 2B (Apache 2.0), set by STT_MODEL. Listens on 127.0.0.1:5006 only.
If this server is not running, the app keeps the recordings as "pending" and transcribes them
the next time it can reach it; the audio files are always kept.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from flask import Flask, request
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_NAME = os.environ.get("STT_MODEL", "ibm-granite/granite-speech-5.0-2b")
PORT = int(os.environ.get("STT_PORT", "5006"))
# only files under this folder are read
AUDIO_ROOT = Path(os.environ.get("STT_ROOT", Path(__file__).resolve().parent / "data" / "survey_audio")).resolve()
SR = 16000
CHUNK_S = int(os.environ.get("STT_CHUNK_S", "30"))   # tested: 60 s pieces dropped sentences, 30 s pieces did not
# English only: without the language in the prompt the model (multilingual) answered a short clip in Japanese.
PROMPT = os.environ.get("STT_PROMPT", "<|audio|>transcribe the English speech into English text with proper punctuation and capitalization.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[stt] loading {MODEL_NAME} on {device} ...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_NAME)
tokenizer = processor.tokenizer
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_NAME, device_map=device, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    use_kernels=False)   # the optional Hub kernels need triton, which has no Windows build
model.eval()
print("[stt] ready", flush=True)
_GPU = threading.Lock()   # one transcription at a time


def _load(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(wav.mean(axis=1))
    if sr != SR:
        mono = torchaudio.functional.resample(mono, sr, SR)
    return mono.numpy()


def _split(x: np.ndarray) -> list[np.ndarray]:
    """Pieces of at most CHUNK_S seconds, cut at the quietest 0.2 s in the last 10 s of each piece."""
    out, n, win = [], CHUNK_S * SR, int(0.2 * SR)
    while len(x) > n:
        tail = x[n - 10 * SR:n]
        k = len(tail) // win
        energy = (tail[:k * win].reshape(k, win) ** 2).mean(axis=1)
        cut = n - 10 * SR + int(energy.argmin()) * win + win // 2
        out.append(x[:cut])
        x = x[cut:]
    out.append(x)
    return out


def _transcribe_piece(x: np.ndarray, prompt_text: str = PROMPT) -> str:
    if len(x) < SR // 4 or float(np.abs(x).max()) < 0.003:   # silence: nothing to transcribe
        return ""
    chat = [{"role": "user", "content": prompt_text}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    inputs = processor(prompt, torch.from_numpy(x).unsqueeze(0), device=device, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False, num_beams=1)
    new = out[0, inputs["input_ids"].shape[-1]:].unsqueeze(0)
    return tokenizer.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0].strip()


def transcribe_file(path, prompt_text: str = PROMPT) -> dict:
    """Transcript of one audio file: {"text", "model", "seconds"}. Also used by stt_batch.py."""
    x = _load(Path(path))
    with _GPU:
        text = " ".join(t for t in (_transcribe_piece(p, prompt_text) for p in _split(x)) if t)
    return {"text": text, "model": MODEL_NAME, "seconds": round(len(x) / SR, 2)}


app = Flask(__name__)


@app.route("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "device": device}


@app.route("/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json(silent=True) or {}
    try:
        path = Path(str(data.get("path", ""))).resolve()
        if AUDIO_ROOT not in path.parents or not path.is_file():
            return {"ok": False, "error": "file not found under the survey audio folder"}, 400
        return {"ok": True, **transcribe_file(path, str(data.get("prompt") or PROMPT))}   # "prompt" is for testing other wordings
    except Exception as e:   # reported to the app, which stores it as the STT error
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}, 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
