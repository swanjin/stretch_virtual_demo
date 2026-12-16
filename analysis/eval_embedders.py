# -*- coding: utf-8 -*-
"""
One-off comparison: does a free local embedding model do as well as text-embedding-3-small for ours / ours+?

Same pipeline as eval_models.py (walking talk only, StandardScaler + LogisticRegression(balanced),
leave-one-person-out, alpha for ours+ chosen inside each training fold). Only the embedding changes.

OpenAI vectors are read from the existing caches only - this script never calls the OpenAI API.
Local models run through sentence-transformers (needs torch); vectors are cached in ml/emb_local_<model>.npz.

Run (an environment with torch):
  python analysis/eval_embedders.py
Writes analysis/embedders.json
"""
from __future__ import annotations
import csv, glob, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "ml"))
ALPHAS = [round(i / 10, 1) for i in range(11)]
WALK_PHASES = ("pretour", "walking", "arrival")
EMPTY = "(nothing yet)"
LOCAL = [  # (key, hub id, encode kwargs, dims to test; None = full size)
    ("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", {}, [64, 128, None]),
    ("embeddinggemma-300m", "google/embeddinggemma-300m", {"prompt_name": "Classification"}, [128, None]),
    ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", {}, [None]),
]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))


def lopo(X, y, grp):
    p = np.zeros(len(y))
    for g in dict.fromkeys(grp):
        te = grp == g
        if len(set(y[~te])) < 2:
            p[te] = float(y[~te].mean()); continue
        p[te] = new_model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return p


# ---------------------------------------------------------------- data sets -> rows {grp, prev, recent, cum, y}
def table_rows(data, keep_names=None):
    tab = data / "tables"
    name = {}
    for f in glob.glob(str(data / "sessions" / "web_episodes_*.json")):
        d = json.load(open(f, encoding="utf-8")); name[d.get("episode_id")] = d.get("user_name")
    sess = {s["episode_id"]: s for s in read(tab / "sessions.csv")
            if s["use"] == "1" and s["excluded"] != "1" and s["complete"] == "1"
            and (keep_names is None or name.get(s["episode_id"]) in keep_names)}
    stops = [s for s in read(tab / "stops.csv") if s["episode_id"] in sess]
    turns = {}
    for t in read(tab / "turns.csv"):
        if t["episode_id"] in sess: turns.setdefault(t["episode_id"], []).append(t)
    j = lambda xs: " ".join(x.strip() for x in xs if x.strip()) or EMPTY
    rows = []
    for s in sorted(stops, key=lambda s: (s["participant_id"], int(s["stop_no"]))):
        ts = turns.get(s["episode_id"], [])
        cut = next((i for i, t in enumerate(ts) if t["stop_key"] == s["stop_key"] and t["segment"] in ("script", "qa")), len(ts))
        before = [t for t in ts[:cut] if t["role"] == "user" and t["phase"] in WALK_PHASES]
        rows.append({"grp": s["participant_id"], "y": int(s["label"] == "B"),
                     "prev": j([t["text"] for t in before if t["stop_key"] != s["stop_key"]]),
                     "recent": j([t["text"] for t in before if t["stop_key"] == s["stop_key"]]),
                     "cum": j([t["text"] for t in before])})
    return rows


def d77_rows():
    import train_ours
    rows = []
    for src, g, past, cur, y in train_ours.base_rows():
        past, cur = past.strip() or EMPTY, cur.strip() or EMPTY
        cum = " ".join(x for x in (past, cur) if x != EMPTY) or EMPTY
        rows.append({"grp": str(g), "y": int(y), "prev": past, "recent": cur, "cum": cum})
    return rows


# ---------------------------------------------------------------- embedders
def openai_cached(paths):
    E = {}
    for p in paths:
        if Path(p).exists():
            z = np.load(p, allow_pickle=True); E.update(dict(zip(z["texts"], z["X"])))
    return E


_st = {}
def local_embed(key, hub, kw, texts):
    cache = HERE / "ml" / f"emb_local_{key}.npz"
    E = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True); E = dict(zip(z["texts"], z["X"]))
    new = sorted(set(texts) - set(E))
    if new:
        if key not in _st:
            from sentence_transformers import SentenceTransformer
            _st[key] = SentenceTransformer(hub)
        t0 = time.time()
        X = _st[key].encode(new, batch_size=16, normalize_embeddings=True, show_progress_bar=False, **kw)
        print(f"   {key}: embedded {len(new)} texts in {time.time() - t0:.1f}s on {_st[key].device}", flush=True)
        for t, e in zip(new, X): E[t] = np.asarray(e, dtype=np.float32)
        keys = sorted(E); np.savez(cache, texts=np.array(keys, dtype=object), X=np.array([E[k] for k in keys]))
    return E


# ---------------------------------------------------------------- evaluation
def evaluate(rows, E, dim):
    y = np.array([r["y"] for r in rows]); grp = np.array([r["grp"] for r in rows])
    vec = lambda k: unit(np.array([np.asarray(E[r[k]], dtype=float)[:dim] if dim else np.asarray(E[r[k]], dtype=float) for r in rows]))
    out = {}
    if all(r["cum"] in E for r in rows):
        out["ours"] = (lopo(vec("cum"), y, grp) >= 0.5).astype(int)
    Xp, Xr = vec("prev"), vec("recent")
    hp = np.array([r["prev"] != EMPTY for r in rows]); hr = np.array([r["recent"] != EMPTY for r in rows])
    mixes = {}
    for al in ALPHAS:
        w = np.where(hp & hr, al, np.where(hr, 1.0, 0.0))[:, None]
        mixes[al] = unit((1 - w) * Xp + w * Xr)
    pred = np.zeros(len(y), int)
    for g in dict.fromkeys(grp):
        te = grp == g; tr = np.where(~te)[0]
        best, best_acc = ALPHAS[0], -1
        for al in ALPHAS:
            acc = ((lopo(mixes[al][tr], y[tr], grp[tr]) >= 0.5).astype(int) == y[tr]).mean()
            if acc > best_acc + 1e-9: best, best_acc = al, acc
        pred[te] = new_model().fit(mixes[best][~te], y[~te]).predict(mixes[best][te])
    out["ours+"] = pred
    res = {}
    rng = np.random.default_rng(0); people = list(dict.fromkeys(grp))
    for k, p in out.items():
        ok = (p == y)
        bs = []
        for _ in range(2000):
            pick = rng.choice(len(people), len(people))
            bs.append(np.concatenate([ok[grp == people[i]] for i in pick]).mean())
        res[k] = {"acc": round(float(ok.mean()), 4), "n_correct": int(ok.sum()), "n": int(len(y)),
                  "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    return res


def main():
    step7 = HERE / "data" / "remote_step7_test_20261209"
    sets = {   # only the five agents that played their personality with no extra instruction
        "Test run, agents 01-05": (table_rows(step7, {f"zz_agent{i:02d}" for i in range(1, 6)}), [step7 / "labels" / "emb_walk_cache.npz"]),
        "D77": (d77_rows(), [HERE / "ml" / "emb_ours_cache.npz"]),
    }
    if len(sys.argv) > 1: sets = {k: v for k, v in sets.items() if k == sys.argv[1]}
    for k, (rows, _) in sets.items(): print(k, "groups:", sorted({r["grp"] for r in rows}), flush=True)
    texts = sorted({r[k] for rows, _ in sets.values() for r in rows for k in ("prev", "recent", "cum")})
    print(f"{len(texts)} unique texts", flush=True)
    local = {}
    for key, hub, kw, dims in LOCAL:
        try:
            local[key] = (local_embed(key, hub, kw, texts), dims)
        except Exception as e:
            print(f"   {key}: NOT RUN - {type(e).__name__}: {str(e)[:300]}", flush=True)
    res = {}
    for name, (rows, caches) in sets.items():
        y = np.array([r["y"] for r in rows]); grp = np.array([r["grp"] for r in rows])
        maj = np.zeros(len(y), int)
        for g in dict.fromkeys(grp): maj[grp == g] = int(y[grp != g].mean() >= 0.5)
        res[name] = {"n": len(rows), "people": len(set(grp)), "n_B": int(y.sum()),
                     "majority": round(float((maj == y).mean()), 4), "embedders": {}}
        Eo = openai_cached(caches)
        miss = [k for k in ("prev", "recent") if any(r[k] not in Eo for r in rows)]
        if not miss:
            res[name]["embedders"]["openai-3-small @64"] = evaluate(rows, Eo, None)
        else:
            res[name]["embedders"]["openai-3-small @64"] = {"skipped": f"not in cache: {miss}"}
        for key, (E, dims) in local.items():
            for d in dims:
                full = len(next(iter(E.values())))
                res[name]["embedders"][f"{key} @{d or full}"] = evaluate(rows, E, d)
        print("\n" + name, f"n={len(rows)} people={len(set(grp))} majority={res[name]['majority']:.3f}")
        for k, v in res[name]["embedders"].items():
            print(f"   {k:32}", "  ".join(f"{m} {x['acc']:.3f} [{x['ci'][0]:.2f}-{x['ci'][1]:.2f}]" for m, x in v.items() if isinstance(x, dict)) or v)
    (HERE / "analysis" / "embedders.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
