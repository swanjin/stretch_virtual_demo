# -*- coding: utf-8 -*-
"""
Deploy-mode predictor "ours+" (see ml/train_ours.py).

Input: WALKING TALK ONLY - what the visitor said before the tour and on the way, up to the reply that precedes the persona choice; never the Q&A at a stop.
  past     lines on the earlier walks        current  lines on the walk to the stop being predicted
  x = unit((1 - alpha) * embed(past) + alpha * embed(current))     alpha is stored with the model
  -> saved StandardScaler + logistic regression -> P(B).  One embedding API call per prediction.
A model file trained before this change ("ours_v2cum", one embedding of every visitor line) is still read
when the new file is missing.
UI labels: A = Factual-Functional, B = Anecdotal-Social.
"""
from __future__ import annotations
import os
from pathlib import Path
import joblib
import numpy as np

# The trained model is NOT in git (derived from participant data): copy it from the lab's private storage
# to ml/models/ours_walk.joblib, point OURS_MODEL_PATH at it, or run ml/train_ours.py where data/ exists.
_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = Path(os.environ.get("OURS_MODEL_PATH") or _DIR / "ours_walk.joblib")
LEGACY_PATH = _DIR / "ours_v2cum.joblib"


def _join(texts):
    return " ".join(t.strip() for t in (texts or []) if t and t.strip())


class EmbedPredictor:
    def __init__(self, client, model_path: Path = MODEL_PATH):
        self.client = client
        self.model_path = Path(model_path)
        self.load()

    def load(self):
        self._model, self.meta = None, {}
        path = self.model_path if self.model_path.exists() else LEGACY_PATH
        if path.exists():
            blob = joblib.load(path)
            self._model, self.meta = blob["model"], blob.get("meta", {})

    def _embed(self, texts):
        r = self.client.embeddings.create(model=self.meta.get("embed_model", "text-embedding-3-small"),
                                          input=texts, dimensions=int(self.meta.get("embed_dim", 64)))
        X = np.array([e.embedding for e in r.data])
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def predict(self, user_texts: list[str] | None = None, past: list[str] | None = None, current: list[str] | None = None) -> dict:
        walk = self.meta.get("input") == "walk"
        base = {"model": self.meta.get("name", "ours"), "n_train": self.meta.get("n_train", 0)}
        if past is None and current is None:          # caller sent one list: treat it as the latest talk
            past, current = [], user_texts or []
        p, c = _join(past), _join(current)
        if self._model is None or not (p or c):
            return {**base, "label": "B", "confidence": 0.5, "prob_A": 0.5, "prob_B": 0.5, "cold_start": True,
                    "reason": "no trained model" if self._model is None else "no walking talk yet"}
        if not walk:                                   # model trained on one embedding of all the text
            x = self._embed([(p + " " + c).strip()])[0]
        else:
            E = self._embed([t for t in (p, c) if t])
            if p and c:
                a = float(self.meta.get("alpha", 0.5))
                x = (1 - a) * E[0] + a * E[1]
            else:
                x = E[0]
            x = x / (np.linalg.norm(x) + 1e-12)
        p_b = float(self._model.predict_proba(x.reshape(1, -1))[0][1])
        label = "B" if p_b >= 0.5 else "A"
        return {**base, "label": label, "confidence": round(max(p_b, 1 - p_b), 4),
                "prob_A": round(1 - p_b, 4), "prob_B": round(p_b, 4), "cold_start": False}

    def retrain(self) -> dict:
        from train_ours import train
        meta = train(verbose=False)
        self.load()
        return meta
