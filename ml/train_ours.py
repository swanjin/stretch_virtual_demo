# -*- coding: utf-8 -*-
"""
Train "ours" for Deploy mode and save it to ml/models/ours_v2cum.joblib.

ours (= eval_unified.py "ours | v2-cum"):
  input   all VISITOR turns before stop t's choice, in time order: W_1, Q_1, ..., Q_{t-1}, W_t
          (W = walking turns toward a stop, stop 1 includes the opening reply; Q = at-location turns after a
          stop's choice). Robot turns are never used.
  embed   text-embedding-3-small, 64 dims, unit norm
  model   StandardScaler -> LogisticRegression(class_weight="balanced")
  output  P(B = social); label B if >= 0.5
Training data: D77 = persona-sim 42 + modality-pilot VOICE p1-p5 35 = 77 labels (all simulated visitors;
the same 77 rows as eval_unified.py). Pilot p6-p9 are NOT used.
Also prints persona-grouped LOOCV accuracy as a reference (sim and pilot share personas -> grouped by persona).

Data (data/) and the trained model are kept OUT of git (participant data). Run on a machine that has data/:
  python ml/train_ours.py          -> writes ml/models/ours_v2cum.joblib (or $OURS_MODEL_PATH)
"""
from __future__ import annotations
import hashlib, json, os, re, sys, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
ML = Path(__file__).resolve().parent; ROOT = ML.parent; PD = ROOT / "data" / "modality_pilot"
# Trained model is NOT in git (derived from participant data). Default: ml/models/; override with OURS_MODEL_PATH.
MODEL_PATH = Path(os.environ.get("OURS_MODEL_PATH") or ML / "models" / "ours_v2cum.joblib")
EMBED_MODEL, EMBED_DIM = "text-embedding-3-small", 64
STOPS = ["chill", "staircase", "neha", "sehoon", "mocap", "jennifer", "midtown"]
# Pilot sessions are found by file pattern (p1..p5 = D77) so no participant names live in this code.
PILOT_RE = re.compile(r"^p[1-5]_[^_]+_voice\.json$")   # session files only (not *_post_voice.json surveys)


def _load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if (ROOT / ".env").exists() else []:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1); os.environ[k.strip()] = v.strip().strip('"').strip("'")   # .env wins over a stale system key


def build_rows():
    """[(group, text, y)] with text = joined visitor turns W_1, Q_1, ..., Q_{t-1}, W_t."""
    seqs = []
    for ep in json.loads((ROOT / "data" / "persona_sim_episodes.json").read_text(encoding="utf-8")):
        st = []
        for s in ep["stops"]:
            intro = s["options"][s["label"]]; w, a, seen = [], [], False
            for m in s["transcript"]:
                if m["role"] == "robot" and m["text"] == intro: seen = True; continue
                if m["role"] == "user": (a if seen else w).append(m["text"])
            st.append((w, a, int(s["label"] == "B")))
        seqs.append((ep["user_name"], st))
    ut = lambda t: t.get("stt_text") or t["text"]
    for f in sorted(f for f in PD.iterdir() if PILOT_RE.match(f.name)):
        k = f.name.split("_")[0]   # p1..p5 (ID only)
        d = json.loads(f.read_text(encoding="utf-8")); st = []
        for pos, s in enumerate(STOPS):
            w = [ut(t) for t in d["turns"] if t["role"] == "user" and
                 (t["stop"] == s and t["phase"] == "walk" or (pos == 0 and t["phase"] == "opening"))]
            a = [ut(t) for t in d["turns"] if t["role"] == "user" and t["stop"] == s and t["phase"] == "qa"]
            st.append((w, a, int(d["labels"][s] == "B")))
        seqs.append((d.get("persona") or k, st))
    rows = []
    for g, st in seqs:
        turns = []
        for t, (w, q, yy) in enumerate(st):
            turns += w
            rows.append((g, " ".join(turns).strip() or "(nothing yet)", yy))
            turns += q
    return rows


def embed_texts(client, texts):
    uniq = sorted(set(texts)); key = hashlib.md5(("||".join(uniq) + EMBED_MODEL + str(EMBED_DIM)).encode("utf-8")).hexdigest()[:10]
    cache = ML / f"emb_ours_small_{EMBED_DIM}_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); E = dict(zip(z["texts"], z["X"]))
    else:
        E = {}
        for b in range(0, len(uniq), 128):
            r = client.embeddings.create(model=EMBED_MODEL, input=uniq[b:b + 128], dimensions=EMBED_DIM)
            for t, e in zip(uniq[b:b + 128], r.data): E[t] = np.array(e.embedding)
        np.savez(cache, texts=np.array(uniq, dtype=object), X=np.array([E[t] for t in uniq]))
    X = np.array([E[t] for t in texts])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))


def train(verbose=True):
    _load_env()
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    rows = build_rows()
    grp = np.array([g for g, _, _ in rows]); y = np.array([v for _, _, v in rows])
    X = embed_texts(client, [t for _, t, _ in rows])
    pred = np.zeros(len(y), int)
    for g in dict.fromkeys(grp):   # persona-grouped LOOCV, for reference only
        te = grp == g
        pred[te] = new_model().fit(X[~te], y[~te]).predict(X[te])
    loocv = float((pred == y).mean())
    model = new_model().fit(X, y)
    meta = {"name": "ours_v2cum", "embed_model": EMBED_MODEL, "embed_dim": EMBED_DIM,
            "n_train": int(len(y)), "n_B": int(y.sum()), "n_personas": int(len(set(grp))),
            "data": "D77: persona-sim 42 + modality-pilot voice p1-p5 35 (simulated visitors)",
            "persona_loocv_acc": round(loocv, 4), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, MODEL_PATH)
    if verbose:
        print(json.dumps(meta, indent=1, ensure_ascii=False)); print("saved ->", MODEL_PATH)
    return meta


if __name__ == "__main__":
    train()
