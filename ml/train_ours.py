# -*- coding: utf-8 -*-
"""
Train "ours+" for Deploy mode and save it to ml/models/ours_walk.joblib (or $OURS_MODEL_PATH).

ours+:
  input   WALKING TALK ONLY: what the visitor said before the tour and while walking (robot turns never used;
          what the visitor said at a stop - the Q&A after the persona line - is never used)
            past     lines on the earlier walks        current  lines on the walk to this stop
  embed   text-embedding-3-small, 64 dims, unit norm, one vector for past and one for current
  mix     x = unit((1 - alpha) * past + alpha * current); a side with no text gets weight 0;
          alpha in 0, 0.1, .., 1 is chosen by leave-one-person-out on the training data and saved with the model
  model   StandardScaler -> LogisticRegression(class_weight="balanced")
  output  P(B = social); label B if >= 0.5

Training data is DISCOVERED automatically — nothing to edit when new data arrives:
  1. base      D77 = persona-sim 42 + modality-pilot voice sessions p1-p5 35
                    (data/persona_sim_episodes.json, data/modality_pilot/p[1-5]_<id>_voice.json)
  2. sessions  research-mode sessions saved by the app: data/sessions/web_episodes_*.json
               (one file per visitor; each stop has its label and "walk_turns" = the walking talk before the choice;
               a stop saved before walk_turns existed is skipped)
     INCLUDE rule: only sessions whose rater name (user_name) is a participant ID "P" + 3 digits
               (P001, P002, ...) are used. Anything else — test runs, demos — is ignored automatically.
     EXCLUDE list: participant sessions to leave out anyway (withdrawn consent, broken sessions) go in
               data/sessions_exclude.txt, one ID / episode_id / shell pattern per line (# = comment).
  Use --no-base to train on collected sessions only.

Embeddings are cached per text in ml/emb_ours_cache.npz, so a retrain only embeds new text.
Also reports leave-one-person-out accuracy (sim and pilot share personas -> they are grouped together).
Data, cache and model stay OUT of git (participant data).

Run:  python ml/train_ours.py [--no-base] [--dry-run]      (or POST /retrain on the running app)
"""
from __future__ import annotations
import argparse, fnmatch, json, os, re, sys, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
ML = Path(__file__).resolve().parent; ROOT = ML.parent; DATA = ROOT / "data"; PD = DATA / "modality_pilot"
SESS_DIR = DATA / "sessions"; EXCLUDE_FILE = DATA / "sessions_exclude.txt"
MODEL_PATH = Path(os.environ.get("OURS_MODEL_PATH") or ML / "models" / "ours_walk.joblib")
ALPHAS = [round(i / 10, 1) for i in range(11)]
EMPTY = "(nothing yet)"
CACHE_PATH = ML / "emb_ours_cache.npz"
EMBED_MODEL, EMBED_DIM = "text-embedding-3-small", 64
STOPS = ["chill", "staircase", "neha", "sehoon", "mocap", "jennifer", "midtown"]
PARTICIPANT_RE = re.compile(r"^P\d{3}$")   # participant IDs: P001, P002, ...
PILOT_RE = re.compile(r"^p[1-5]_[^_]+_voice\.json$")   # base pilot sessions only (not *_post_voice.json surveys)


def _load_env():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines() if (ROOT / ".env").exists() else []:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1); os.environ[k.strip()] = v.strip().strip('"').strip("'")   # .env wins over a stale system key


# ------------------------------------------------------------------ data sources -> rows (source, group, past, current, y)
def base_rows():
    rows = []
    for ep in json.loads((DATA / "persona_sim_episodes.json").read_text(encoding="utf-8")):
        turns = []
        for s in ep["stops"]:
            intro = s["options"][s["label"]]; w, a, seen = [], [], False
            for m in s["transcript"]:
                if m["role"] == "robot" and m["text"] == intro: seen = True; continue
                if m["role"] == "user": (a if seen else w).append(m["text"])
            rows.append(("base-sim", ep["user_name"], " ".join(turns), " ".join(w), int(s["label"] == "B")))
            turns += w                                   # a = said at the stop after the persona line: not used
    ut = lambda t: t.get("stt_text") or t["text"]
    for f in sorted(f for f in PD.iterdir() if PILOT_RE.match(f.name)):
        d = json.loads(f.read_text(encoding="utf-8")); turns = []
        for pos, s in enumerate(STOPS):
            w = [ut(t) for t in d["turns"] if t["role"] == "user" and
                 (t["stop"] == s and t["phase"] == "walk" or (pos == 0 and t["phase"] == "opening"))]
            rows.append(("base-pilot", d.get("persona") or f.name.split("_")[0], " ".join(turns), " ".join(w), int(d["labels"][s] == "B")))
            turns += w
    return rows


def exclude_patterns():
    if not EXCLUDE_FILE.exists(): return []
    return [l.strip() for l in EXCLUDE_FILE.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]


def session_rows():
    """Research-mode sessions saved by the app (data/sessions/web_episodes_*.json)."""
    pats = exclude_patterns(); rows, used, skipped = [], [], []
    for f in sorted(SESS_DIR.glob("web_episodes_*.json")) if SESS_DIR.exists() else []:
        try: ep = json.loads(f.read_text(encoding="utf-8"))
        except Exception: skipped.append((f.name, "unreadable")); continue
        # the participant ID is stamped by the server ("participant_id"); older files carried it as the rater name
        who, eid = str(ep.get("participant_id") or ep.get("user_name") or "").strip(), str(ep.get("episode_id") or f.stem)
        if not PARTICIPANT_RE.match(who):
            skipped.append((f.name, f"not a participant ID ({who})")); continue
        if any(fnmatch.fnmatch(who, p) or fnmatch.fnmatch(eid, p) for p in pats):
            skipped.append((f.name, f"in sessions_exclude.txt ({who})")); continue
        n = 0
        for s in ep.get("stops", []):
            if s.get("label") not in ("A", "B"): continue
            wt = s.get("walk_turns")      # saved by the app at the moment of the choice: {"past": [...], "current": [...]}
            if not isinstance(wt, dict): continue
            j = lambda xs: " ".join(t.strip() for t in (xs or []) if t and t.strip())
            past, cur = j(wt.get("past")), j(wt.get("current"))
            if not (past or cur): continue
            rows.append(("sessions", f"session:{who}", past, cur, int(s["label"] == "B"))); n += 1
        (used if n else skipped).append((f.name, f"{who}: {n} stops") if n else (f.name, "no labeled stops"))
    return rows, used, skipped


# ------------------------------------------------------------------ embeddings (incremental per-text cache)
def embed_texts(client, texts):
    E = {}
    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH, allow_pickle=True); E = dict(zip(z["texts"], z["X"]))
    new = sorted(set(texts) - set(E))
    for b in range(0, len(new), 128):
        r = client.embeddings.create(model=EMBED_MODEL, input=new[b:b + 128], dimensions=EMBED_DIM)
        for t, e in zip(new[b:b + 128], r.data): E[t] = np.array(e.embedding)
    if new:
        keys = sorted(E); np.savez(CACHE_PATH, texts=np.array(keys, dtype=object), X=np.array([E[k] for k in keys]))
    X = np.array([E[t] for t in texts])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12), len(new)


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))


def train(use_base=True, dry_run=False, verbose=True):
    rows = base_rows() if use_base else []
    srows, used, skipped = session_rows(); rows += srows
    rows = [(src, g, p.strip() or EMPTY, c.strip() or EMPTY, y) for src, g, p, c, y in rows]
    counts = {s: sum(1 for r in rows if r[0] == s) for s in ("base-sim", "base-pilot", "sessions")}
    summary = {"rows": len(rows), "by_source": counts, "sessions_used": used, "sessions_skipped": skipped}
    if dry_run or len({r[4] for r in rows}) < 2:
        if verbose: print(json.dumps(summary, indent=1, ensure_ascii=False))
        if not dry_run: print("not enough data (need both A and B labels) - model not written")
        return summary
    _load_env()
    from openai import OpenAI
    Xall, n_new = embed_texts(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")), [r[2] for r in rows] + [r[3] for r in rows])
    n = len(rows); XP, XC = Xall[:n], Xall[n:]
    hp = np.array([r[2] != EMPTY for r in rows]); hc = np.array([r[3] != EMPTY for r in rows])
    grp = np.array([r[1] for r in rows]); y = np.array([r[4] for r in rows])

    def mix(a):
        w = np.where(hp & hc, a, np.where(hc, 1.0, 0.0))[:, None]
        X = (1 - w) * XP + w * XC
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def loo(X):                    # leave-one-person-out predictions
        pred = np.zeros(len(y), int)
        for g in dict.fromkeys(grp):
            te = grp == g
            if len(set(y[~te])) < 2: pred[te] = y[~te][0]; continue
            pred[te] = new_model().fit(X[~te], y[~te]).predict(X[te])
        return pred
    grid = {a: loo(mix(a)) for a in ALPHAS}
    score = {a: float(balanced_accuracy_score(y, p)) for a, p in grid.items()}
    alpha = max(ALPHAS, key=lambda a: (round(score[a], 6), -a))   # ties -> the smaller alpha
    pred = grid[alpha]
    model = new_model().fit(mix(alpha), y)
    meta = {"name": "ours_walk", "input": "walk", "alpha": alpha,
            "alpha_grid_balanced_acc": {str(a): round(score[a], 4) for a in ALPHAS},
            "embed_model": EMBED_MODEL, "embed_dim": EMBED_DIM,
            "n_train": int(len(y)), "n_B": int(y.sum()), "n_people": int(len(set(grp))),
            "by_source": counts, "n_sessions_used": len(used), "newly_embedded_texts": n_new,
            "loo_person_acc": round(float((pred == y).mean()), 4),   # alpha was chosen on these same folds: optimistic
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta, "sessions_used": used}, MODEL_PATH)
    if verbose:
        print(json.dumps({**meta, "sessions_used": used, "sessions_skipped": skipped}, indent=1, ensure_ascii=False))
        print("saved ->", MODEL_PATH)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-base", action="store_true", help="train on collected sessions only (no sim/pilot D77)")
    ap.add_argument("--dry-run", action="store_true", help="list the data that would be used; no embedding, no model")
    a = ap.parse_args()
    train(use_base=not a.no_base, dry_run=a.dry_run)
