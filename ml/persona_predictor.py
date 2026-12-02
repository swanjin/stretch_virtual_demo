"""
Live persona predictor for the web app.

Predicts FF/AS preference (UI labels: A = Factual-Functional, B = Anecdotal-Social)
from the 3 behavioral features, using EITHER:
  - a Bayesian-logistic Thompson-sampling bandit  (default), or
  - a small neural net (MLP).

Trains ONLY on real human data collected through the UI (data/web_episodes.json).
Pure-human cold start: until ≥2 examples covering both classes exist, predict()
returns a neutral default and flags cold_start=True.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = ["sentiment_valence", "engagement", "social_orientation"]
A_FF, B_AS = "A", "B"   # UI labels  ↔  research labels FF / AS


def _label_to_research(ui_label: str) -> str:
    return "FF" if ui_label == A_FF else "AS"


class PersonaPredictor:
    def __init__(self, episodes_path, model: str = "bandit", lam: float = 1.0, seed: int = 42):
        self.episodes_path = Path(episodes_path)
        self.model_name = model
        self.lam = lam
        self.seed = seed
        self._session: list[tuple[dict, str]] = []  # within-session (features, ui_label)
        self.fit()

    # ---- training data (real human, collected) ----
    def _load_rows(self):
        rows = []
        if self.episodes_path.exists():
            try:
                eps = json.loads(self.episodes_path.read_text(encoding="utf-8"))
            except Exception:
                eps = []
            for ep in eps if isinstance(eps, list) else []:
                for s in ep.get("stops", []):
                    f, lab = s.get("features") or {}, s.get("label")
                    if lab in (A_FF, B_AS) and all(k in f for k in FEATURES):
                        rows.append((f, _label_to_research(lab)))
        return rows

    def fit(self):
        rows = self._load_rows()
        self.n_train = len(rows)
        self.classes = sorted({lab for _, lab in rows})
        self._bandit = self._nn = self._scaler = None
        if self.n_train < 2 or len(self.classes) < 2:
            return  # cold start

        X = np.array([[float(f[k]) for k in FEATURES] for f, _ in rows])
        y = np.array([1 if lab == "AS" else 0 for _, lab in rows])

        from bandit_trainer import BayesianLogisticBandit, FEATURE_KEYS
        self._bandit = BayesianLogisticBandit(FEATURE_KEYS, lam=self.lam, seed=self.seed)
        self._bandit.fit([dict(zip(FEATURES, row)) for row in X],
                         ["AS" if v else "FF" for v in y])
        try:
            from sklearn.preprocessing import StandardScaler
            from sklearn.neural_network import MLPClassifier
            self._scaler = StandardScaler().fit(X)
            self._nn = MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0,
                                     max_iter=2000, random_state=self.seed).fit(
                                         self._scaler.transform(X), y)
        except Exception:
            self._nn = None

    # ---- prediction ----
    def _proba_as(self, features: dict, model: str) -> tuple[float, str]:
        ctx = {k: float(features.get(k, 0.5)) for k in FEATURES}
        if model == "nn" and self._nn is not None:
            x = self._scaler.transform([[ctx[k] for k in FEATURES]])
            return float(self._nn.predict_proba(x)[0][1]), "nn"
        return self._bandit.proba_as(ctx), "bandit"

    def predict(self, features: dict, model: str | None = None) -> dict:
        model = model or self.model_name
        if self._bandit is None:
            return {"label": B_AS, "confidence": 0.5, "prob_A": 0.5, "prob_B": 0.5,
                    "model": model, "n_train": self.n_train, "cold_start": True}
        p_as, used = self._proba_as(features, model)
        label = B_AS if p_as >= 0.5 else A_FF
        conf = p_as if label == B_AS else 1.0 - p_as
        return {"label": label, "confidence": round(conf, 4),
                "prob_A": round(1.0 - p_as, 4), "prob_B": round(p_as, 4),
                "model": used, "n_train": self.n_train, "cold_start": False}

    def extract_and_predict(self, transcript, model: str | None = None) -> dict:
        from feature_extractor_agent import extract_features
        user_turns = [t for t in transcript if t.get("role") == "user"]
        feats = extract_features(user_turns)
        out = self.predict(feats, model=model)
        out["features"] = feats
        return out

    # ---- within-session live state ----
    def update_history(self, features: dict, ui_label: str):
        self._session.append((features, ui_label))

    def reset_session(self):
        self._session = []

    def session_preference_summary(self) -> dict:
        labels = [lab for _, lab in self._session]
        a, b = labels.count(A_FF), labels.count(B_AS)
        return {"n": len(labels), "A": a, "B": b,
                "dominant": A_FF if a > b else (B_AS if b > a else "tie")}

    def retrain(self) -> dict:
        self.fit()
        return {"n_train": self.n_train, "classes": self.classes,
                "nn_ready": self._nn is not None, "bandit_ready": self._bandit is not None}
