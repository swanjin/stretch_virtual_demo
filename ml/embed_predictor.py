# -*- coding: utf-8 -*-
"""
Deploy-mode predictor "ours" (see ml/train_ours.py): visitor turns so far -> text-embedding-3-small (64-d)
-> saved StandardScaler + logistic regression -> P(B). One embedding API call per prediction.
UI labels: A = Factual-Functional, B = Anecdotal-Social.
"""
from __future__ import annotations
import os
from pathlib import Path
import joblib
import numpy as np

# The trained model is NOT in git (derived from participant data): copy it from the lab's private storage
# to ml/models/ours_v2cum.joblib, point OURS_MODEL_PATH at it, or run ml/train_ours.py where data/ exists.
MODEL_PATH = Path(os.environ.get("OURS_MODEL_PATH") or Path(__file__).resolve().parent / "models" / "ours_v2cum.joblib")


class EmbedPredictor:
    def __init__(self, client, model_path: Path = MODEL_PATH):
        self.client = client
        self.model_path = Path(model_path)
        self.load()

    def load(self):
        self._model, self.meta = None, {}
        if self.model_path.exists():
            blob = joblib.load(self.model_path)
            self._model, self.meta = blob["model"], blob.get("meta", {})

    def predict(self, user_texts: list[str]) -> dict:
        text = " ".join(t.strip() for t in user_texts if t and t.strip())
        base = {"model": "ours", "n_train": self.meta.get("n_train", 0)}
        if self._model is None or not text:
            return {**base, "label": "B", "confidence": 0.5, "prob_A": 0.5, "prob_B": 0.5, "cold_start": True,
                    "reason": "no trained model" if self._model is None else "no visitor turns yet"}
        r = self.client.embeddings.create(model=self.meta.get("embed_model", "text-embedding-3-small"),
                                          input=[text], dimensions=int(self.meta.get("embed_dim", 64)))
        x = np.array(r.data[0].embedding)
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
