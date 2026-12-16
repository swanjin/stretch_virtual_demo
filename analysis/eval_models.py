"""RQ2: can the choice at a stop be predicted from the small talk on the way to it?

    python analysis/eval_models.py                      (reads <data>/tables, default data/remote)
    python analysis/eval_models.py --data data/sim
    python analysis/eval_models.py --no-llm             (skip the GPT zero-shot baseline)

Every model predicts the label (A = Functional, B = Social) of one stop from what was known BEFORE the
choice at that stop. The text input is WALKING TALK ONLY: what the visitor said before the tour started and
on the way (phase "pretour", "walking" or "arrival"), up to the choice at this stop. "arrival" is the visitor's
reply to the robot's last line after the walk video ended; the choice box only opens after that reply, so it is
part of the small talk before the choice. The Q&A after the persona line is not an input: the Q&A follows
the persona the visitor chose there, and it is used as an OUTCOME instead (see "engagement" below). Trained models are tested leave-one-participant-out: the tested person's stops are
never in the training data. Only COMPLETE sessions with use = 1 and excluded = 0 are used.

  majority     the label chosen most often in the training data
  previous     the label the same person chose at the stop before (stop 1: training majority)
  prior        logistic regression on the pre-survey only (guide_preference and the five TIPI scores)
  zero-shot    gpt-4o-mini reads the same walking talk and answers A or B, no training
  zero-shot-claude   answers of a Claude model for the same text, when <data>/labels/claude_zeroshot.csv exists
               (columns episode_id, stop_no, pred, model). This script does not call Claude: the file is made
               outside it (so far by an agent in a Claude session, all items in one shuffled file, one run).
  ours         embedding of all walking talk so far -> logistic regression
  ours+        (1 - a) * embedding(walking talk before this walk) + a * embedding(talk on this walk) -> logistic
               regression; a in 0, 0.1, .., 1 is chosen inside each training fold (never on the tested person)

Engagement (does the walking talk carry a sign of interest in the stop ahead?): the outcome is how much the
visitor took part in the Q&A at that stop - the number of content questions (needs turn_labels.csv) and the
number of Q&A turns. A ridge regression on the walking-talk embedding predicts it, leave-one-participant-out.
Reported: Spearman rho of predicted vs observed over all stops (permutation p), and the within-person
correlation (both centred on the person's own mean), which removes "some people always ask more".

Embedding: text-embedding-3-small, 64 dimensions, unit length; StandardScaler + LogisticRegression(balanced).
Written: <data>/tables/predictions.csv (one row per stop) and <data>/analysis/models.json (key "engagement").
Embeddings and zero-shot answers are cached in <data>/labels/, so a rerun only pays for new text.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent.parent
EMBED_MODEL, EMBED_DIM = "text-embedding-3-small", 64
LLM = "gpt-4o-mini"
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
WALK_PHASES = ("pretour", "walking", "arrival")                      # visitor lines before the choice; "arrival" = reply to the robot's last walking line
RIDGE = np.logspace(0, 4, 9)
EMPTY = "(nothing yet)"
PRIOR_COLS = ["guide_preference", "extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness"]
ZS_PROMPT = """A tour-guide robot can present each stop in one of two styles:
A (Functional): short, efficient, facts only.
B (Social): longer, warm, with stories and conversation.
Below is what one visitor has said to the robot so far while walking between stops, in order. Predict which style
this visitor will choose for the stop they have just reached. Answer with exactly one letter: A or B."""


def load_env():
    f = HERE / ".env"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


_client = None


def client():
    global _client
    if _client is None:
        load_env()
        from openai import OpenAI
        _client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return _client


def embed(texts, cache_path):
    E = {}
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        E = dict(zip(z["texts"], z["X"]))
    new = sorted(set(texts) - set(E))
    for b in range(0, len(new), 128):
        r = client().embeddings.create(model=EMBED_MODEL, input=new[b:b + 128], dimensions=EMBED_DIM)
        for t, e in zip(new[b:b + 128], r.data):
            E[t] = np.array(e.embedding)
    if new:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(E)
        np.savez(cache_path, texts=np.array(keys, dtype=object), X=np.array([E[k] for k in keys]))
    X = np.array([E[t] for t in texts])
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12), len(new)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))


def lopo(X, y, grp, fit_predict=None):
    """Leave-one-participant-out. Returns predicted P(B) per row."""
    p = np.zeros(len(y))
    for g in dict.fromkeys(grp):
        te = grp == g
        if len(set(y[~te])) < 2:
            p[te] = float(y[~te].mean()) if (~te).any() else 0.5
            continue
        p[te] = new_model().fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return p


def zero_shot(texts, cache_path):
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    key = lambda t: hashlib.sha1((LLM + ZS_PROMPT + t).encode("utf-8")).hexdigest()

    def ask(t):
        for attempt in range(3):
            try:
                r = client().chat.completions.create(model=LLM, temperature=0, max_tokens=2, messages=[
                    {"role": "system", "content": ZS_PROMPT}, {"role": "user", "content": t if t != EMPTY else "(the visitor has said nothing yet)"}])
                a = (r.choices[0].message.content or "").strip().upper()[:1]
                return a if a in ("A", "B") else None
            except Exception:
                time.sleep(2 * (attempt + 1))
        return None
    todo = sorted({t for t in texts if key(t) not in cache})
    if todo:
        with ThreadPoolExecutor(8) as ex:
            for t, a in zip(todo, ex.map(ask, todo)):
                if a:
                    cache[key(t)] = a
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return [cache.get(key(t)) for t in texts], len(todo)


def scores(y, pred, mask=None):
    if mask is not None:
        y, pred = y[mask], pred[mask]
    ok = pred >= 0
    y, pred = y[ok], pred[ok]
    if not len(y):
        return {"n": 0}
    acc = float((y == pred).mean())
    rec = [float((pred[y == c] == c).mean()) for c in (0, 1) if (y == c).any()]
    f1 = []
    for c in (0, 1):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        if (y == c).any() or (pred == c).any():
            f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return {"n": int(len(y)), "accuracy": round(acc, 4), "balanced_accuracy": round(float(np.mean(rec)), 4),
            "macro_f1": round(float(np.mean(f1)), 4)}


def boot_ci(y, pred, grp, mask=None, n=2000, seed=0):
    """95% interval of the accuracy, resampling participants."""
    rng = np.random.default_rng(seed)
    people = list(dict.fromkeys(grp))
    idx = {g: np.where((grp == g) & (mask if mask is not None else True) & (pred >= 0))[0] for g in people}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(people, len(people))]) if people else np.array([], int)
        if len(pick):
            vals.append((y[pick] == pred[pick]).mean())
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else None


def within_r(x, y, grp):
    """Correlation after centring both on each person's own mean (repeated-measures correlation)."""
    xs, ys, k = [], [], 0
    for g in dict.fromkeys(grp):
        m = grp == g
        if m.sum() >= 2:
            xs += list(x[m] - x[m].mean()); ys += list(y[m] - y[m].mean()); k += 1
    df = len(xs) - k - 1
    if df < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return {"within_r": None, "within_p": None, "within_df": int(df)}
    r = float(np.corrcoef(xs, ys)[0, 1]); t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    return {"within_r": round(r, 3), "within_p": round(float(2 * stats.t.sf(abs(t), df)), 4), "within_df": int(df)}


def split_by_own_mean(x, y, grp, n_perm=5000, seed=0):
    """Stops after a walk with more words than the person's own mean vs the other stops: share with y > 0.
    p: y shuffled over the stops inside each person. Interval: people resampled."""
    people = list(dict.fromkeys(grp))
    hi = np.zeros(len(x), bool)
    for g in people:
        m = grp == g
        hi[m] = x[m] > x[m].mean()
    yes = y > 0
    cell = lambda m: {"k": int(yes[m].sum()), "n": int(m.sum()), "p": round(float(yes[m].mean()), 4) if m.any() else None}
    out = {"above": cell(hi), "at_or_below": cell(~hi),
           "people_whose_outcome_varies": int(sum(len(set(yes[grp == g])) > 1 for g in people)), "n_people": len(people)}
    if not hi.any() or hi.all() or len(set(yes)) < 2:
        return {**out, "diff": None, "ci95": None, "p_perm": None, "within_r_p_perm": None}
    stat = lambda v: float(v[hi].mean() - v[~hi].mean())
    obs = stat(yes)
    rng = np.random.default_rng(seed)
    idx = {g: np.where(grp == g)[0] for g in people}
    xc, yc = x.astype(float).copy(), y.astype(float).copy()
    for g in people:
        xc[idx[g]] -= xc[idx[g]].mean(); yc[idx[g]] -= yc[idx[g]].mean()
    r_obs = float(np.corrcoef(xc, yc)[0, 1]) if np.std(xc) > 0 and np.std(yc) > 0 else None
    n_diff = n_r = 0
    for _ in range(n_perm):
        order = np.arange(len(y))
        for g in people:
            order[idx[g]] = rng.permutation(idx[g])
        n_diff += abs(stat(yes[order])) >= abs(obs) - 1e-12
        if r_obs is not None:
            n_r += abs(float(np.corrcoef(xc, yc[order])[0, 1])) >= abs(r_obs) - 1e-12
    boots, b_hi, b_lo = [], [], []
    for _ in range(2000):
        pick = np.concatenate([idx[g] for g in rng.choice(people, len(people))])
        h, v = hi[pick], yes[pick]
        if h.any() and not h.all():
            boots.append(float(v[h].mean() - v[~h].mean())); b_hi.append(float(v[h].mean())); b_lo.append(float(v[~h].mean()))
    ci = lambda b: [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)] if b else None
    out["above"]["ci95"], out["at_or_below"]["ci95"] = ci(b_hi), ci(b_lo)
    return {**out, "diff": round(obs, 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)] if boots else None,
            "p_perm": round(float((1 + n_diff) / (1 + n_perm)), 4),
            "within_r_p_perm": None if r_obs is None else round(float((1 + n_r) / (1 + n_perm)), 4), "n_perm": n_perm}


def ridge_lopo(X, y, grp, lams=None):
    """Out-of-fold predictions of y; the ridge strength is chosen inside each training fold."""
    pred, used = np.zeros(len(y)), []
    for i, g in enumerate(dict.fromkeys(grp)):
        te = grp == g
        mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
        A, B = (X[~te] - mu) / sd, (X[te] - mu) / sd
        lam = lams[i] if lams is not None else float(RidgeCV(alphas=RIDGE).fit(A, y[~te]).alpha_)
        ym = y[~te].mean()
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y[~te] - ym))
        pred[te] = B @ w + ym; used.append(lam)
    return pred, used


def rho_of(a, b):
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(stats.spearmanr(a, b).statistic)


def engagement(rows, tab, eps, Xrec, Xcum, grp, n_perm=500, seed=0):
    """Does the walking talk predict how much the visitor takes part in the Q&A at the stop ahead?"""
    n = len(rows)
    out = {"ready": False, "n_stops": n, "n_participants": int(len(set(grp)))}
    lab_path = tab / "turn_labels.csv"
    labels = [l for l in read(lab_path) if l["episode_id"] in eps] if lab_path.exists() else []
    qn = {}
    for l in labels:
        if l["role"] == "user" and l["segment"] == "qa":
            k = (l["episode_id"], l["stop_key"])
            qn[k] = qn.get(k, 0) + int(l["is_question"] == "1" and l["q_type"] == "content")
    Y = {"qa_user_turns": np.array([float(r["s"].get("qa_user_turns") or 0) for r in rows])}
    if labels:
        Y = {"qa_content_questions": np.array([float(qn.get((r["s"]["episode_id"], r["s"]["stop_key"]), 0)) for r in rows]), **Y}
        out["label_model"] = sorted({l.get("model", "") for l in labels})
    else:
        out["why_no_questions"] = "turn_labels.csv is empty: run analysis/label_turns.py"
    if len(set(grp)) < 5:
        out["why"] = "needs at least 5 participants"
        return out
    words = np.array([float(r["recent_words"]) for r in rows])
    people = list(dict.fromkeys(grp))
    idx = {g: np.where(grp == g)[0] for g in people}
    rng = np.random.default_rng(seed)
    out["outcomes"] = {}
    for name, y in Y.items():
        o = {"M": round(float(y.mean()), 3), "SD": round(float(y.std(ddof=1)), 3), "max": float(y.max()),
             "stops_with_none": int((y == 0).sum()), "predictors": {}}
        if np.std(y) == 0:
            o["why"] = "the outcome does not vary"; out["outcomes"][name] = o; continue
        ly = np.log1p(y)
        for fname, X in (("latest_walk", Xrec), ("walk_so_far", Xcum)):
            pred, lams = ridge_lopo(X, ly, grp)
            rho = rho_of(pred, y)
            boots = []
            for _ in range(1000):
                pick = np.concatenate([idx[g] for g in rng.choice(people, len(people))])
                b = rho_of(pred[pick], y[pick])
                if b is not None: boots.append(b)
            null = []
            for _ in range(n_perm):                                   # outcome shuffled over all stops, model refitted
                yp = rng.permutation(ly)
                b = rho_of(ridge_lopo(X, yp, grp, lams)[0], yp)
                null.append(-1.0 if b is None else b)
            base = np.zeros(n)
            for g in people: base[grp == g] = ly[grp != g].mean()
            o["predictors"][fname] = {
                "rho": None if rho is None else round(rho, 3),
                "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)] if boots else None,
                "p_perm": None if rho is None else round(float((1 + sum(b >= rho for b in null)) / (1 + n_perm)), 4),
                "mae_log": round(float(np.abs(pred - ly).mean()), 3), "mae_log_mean_only": round(float(np.abs(base - ly).mean()), 3),
                **within_r(pred, y, grp)}
            if fname == "latest_walk":
                o["points"] = [[round(float(np.expm1(a)), 3), float(b), str(g)] for a, b, g in zip(pred, y, grp)]
        sp = stats.spearmanr(words, y) if np.std(words) > 0 else None
        o["points_words"] = [[float(a), float(b), str(g)] for a, b, g in zip(words, y, grp)]
        o["by_own_mean"] = split_by_own_mean(words, y, grp)
        o["predictors"]["walk_words"] = {"rho": None if sp is None else round(float(sp.statistic), 3),
                                         "p": None if sp is None else round(float(sp.pvalue), 4), **within_r(words, y, grp)}
        out["outcomes"][name] = o
    out["ready"] = True
    out["n_perm"] = n_perm
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "remote"))
    ap.add_argument("--no-llm", action="store_true", help="skip the zero-shot baseline")
    a = ap.parse_args()
    data = Path(a.data)
    tab = data / "tables"
    sess = {s["episode_id"]: s for s in read(tab / "sessions.csv") if s["use"] == "1" and s["excluded"] != "1" and s["complete"] == "1"}
    stops = [s for s in read(tab / "stops.csv") if s["episode_id"] in sess]
    turns = {}
    for t in read(tab / "turns.csv"):
        if t["episode_id"] in sess:
            turns.setdefault(t["episode_id"], []).append(t)
    out_dir = data / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    people = sorted({s["participant_id"] for s in stops})
    if len(people) < 3 or len({s["label"] for s in stops}) < 2:
        (out_dir / "models.json").write_text(json.dumps({"ready": False, "n_participants": len(people), "n_stops": len(stops),
                                                         "why": "need at least 3 participants and both labels"}, indent=1), encoding="utf-8")
        print(f"Not enough data for model evaluation yet ({len(people)} participant(s), {len(stops)} stop(s)).")
        return 0

    # ---- inputs: what the visitor said while walking, before each choice
    rows = []
    for s in sorted(stops, key=lambda s: (s["participant_id"], int(s["stop_no"]))):
        ts = turns.get(s["episode_id"], [])
        cut = next((i for i, t in enumerate(ts) if t["stop_key"] == s["stop_key"] and t["segment"] in ("script", "qa")), len(ts))
        before = [t for t in ts[:cut] if t["role"] == "user" and t["phase"] in WALK_PHASES]
        recent = [t["text"] for t in before if t["stop_key"] == s["stop_key"]]
        prev = [t["text"] for t in before if t["stop_key"] != s["stop_key"]]
        j = lambda xs: " ".join(x.strip() for x in xs if x.strip()) or EMPTY
        rows.append({"s": s, "cum": j([t["text"] for t in before]), "prev": j(prev), "recent": j(recent),
                     "recent_words": sum(len(x.split()) for x in recent)})
    y = np.array([int(r["s"]["label"] == "B") for r in rows])
    grp = np.array([r["s"]["participant_id"] for r in rows])
    stop_no = np.array([int(r["s"]["stop_no"]) for r in rows])
    changed = np.array([r["s"]["switched"] == "1" for r in rows])

    P = {}                                                           # model -> P(B) per row (or labels)
    # majority, previous
    maj = np.zeros(len(y))
    for g in people:
        te = grp == g
        maj[te] = float(y[~te].mean() >= 0.5)
    P["majority"] = maj
    prev_lab = np.array([{"A": 0.0, "B": 1.0}.get(r["s"]["prev_label"], np.nan) for r in rows])
    P["previous"] = np.where(np.isnan(prev_lab), maj, prev_lab)
    # prior (pre-survey only)
    Xp = np.array([[float(sess[r["s"]["episode_id"]][c]) if sess[r["s"]["episode_id"]][c] not in ("", None) else np.nan
                    for c in PRIOR_COLS] for r in rows])
    if np.isfinite(Xp).any():
        pp = np.zeros(len(y))
        for g in people:
            te = grp == g
            mu = np.nanmean(Xp[~te], axis=0); mu = np.where(np.isfinite(mu), mu, 0.0)
            Xtr, Xte = np.where(np.isfinite(Xp[~te]), Xp[~te], mu), np.where(np.isfinite(Xp[te]), Xp[te], mu)
            pp[te] = new_model().fit(Xtr, y[~te]).predict_proba(Xte)[:, 1] if len(set(y[~te])) == 2 else y[~te].mean()
        P["prior"] = pp
    # embeddings
    cache = data / "labels" / "emb_walk_cache.npz"
    Xall, n_new = embed([r["cum"] for r in rows] + [r["prev"] for r in rows] + [r["recent"] for r in rows], cache)
    n = len(rows)
    Xc, Xprev, Xrec = Xall[:n], Xall[n:2 * n], Xall[2 * n:]
    has_prev = np.array([r["prev"] != EMPTY for r in rows]); has_rec = np.array([r["recent"] != EMPTY for r in rows])

    def mix(alpha):
        w = np.where(has_prev & has_rec, alpha, np.where(has_rec, 1.0, 0.0))[:, None]
        return unit((1 - w) * Xprev + w * Xrec)
    P["ours"] = lopo(Xc, y, grp)
    n_words = lambda t: 0 if t == EMPTY else len(t.split())
    Xw = np.log1p(np.array([[n_words(r["cum"]), r["recent_words"]] for r in rows], float))
    P["words-only"] = lopo(Xw, y, grp)                                # amount of talk only (so far, this walk)
    # ours+: alpha chosen inside each training fold
    pplus, chosen = np.zeros(len(y)), {}
    mixes = {al: mix(al) for al in ALPHAS}
    for g in people:
        te = grp == g
        tr_idx = np.where(~te)[0]
        best, best_acc = ALPHAS[0], -1
        for al in ALPHAS:
            inner = lopo(mixes[al][tr_idx], y[tr_idx], grp[tr_idx])
            acc = ((inner >= 0.5).astype(int) == y[tr_idx]).mean()
            if acc > best_acc + 1e-9:
                best, best_acc = al, acc
        chosen[g] = best
        pplus[te] = new_model().fit(mixes[best][~te], y[~te]).predict_proba(mixes[best][te])[:, 1] if len(set(y[~te])) == 2 else y[~te].mean()
    P["ours+"] = pplus
    alpha_grid = {str(al): round(float(((lopo(mixes[al], y, grp) >= 0.5).astype(int) == y).mean()), 4) for al in ALPHAS}
    # zero-shot
    n_llm = 0
    if not a.no_llm:
        zs, n_llm = zero_shot([r["cum"] for r in rows], data / "labels" / "zeroshot_cache.json")
        P["zero-shot"] = np.array([{"A": 0.0, "B": 1.0}.get(z, -1.0) for z in zs])

    llm_used = LLM
    gz = data / "labels" / "gpt_zeroshot.csv"                         # made by analysis/zero_shot_gpt.py (another OpenAI model)
    if "zero-shot" not in P and gz.exists():
        got = {(r["episode_id"], str(r["stop_no"])): r for r in read(gz)}
        zg = np.array([{"A": 0.0, "B": 1.0}.get((got.get((r["s"]["episode_id"], str(r["s"]["stop_no"]))) or {}).get("pred"), -1.0) for r in rows])
        if (zg >= 0).any():
            P["zero-shot"] = zg
            llm_used = sorted({r.get("model", "") for r in got.values()})[0]
    ext = data / "labels" / "claude_zeroshot.csv"
    claude_model = None
    if ext.exists():
        got = {(r["episode_id"], str(r["stop_no"])): r for r in read(ext)}
        zc = np.array([{"A": 0.0, "B": 1.0}.get((got.get((r["s"]["episode_id"], str(r["s"]["stop_no"]))) or {}).get("pred"), -1.0) for r in rows])
        if (zc >= 0).any():
            P["zero-shot-claude"] = zc
            claude_model = sorted({r.get("model", "") for r in got.values()})

    order = [m for m in ("majority", "previous", "prior", "words-only", "zero-shot", "zero-shot-claude", "ours", "ours+") if m in P]
    res = {"ready": True, "input": "what the visitor said before each choice (phases pretour + walking + arrival); the Q&A is not used", "n_stops_without_walking_talk": int((~has_rec).sum()), "n_participants": len(people), "n_stops": int(n), "n_B": int(y.sum()),
           "n_changed_stops": int(changed.sum()), "embed_model": EMBED_MODEL, "embed_dim": EMBED_DIM, "llm": llm_used,
           "alpha_grid_accuracy": alpha_grid, "alpha_chosen_per_fold": {str(k): int(list(chosen.values()).count(k)) for k in ALPHAS},
           "claude_zero_shot": {"model": claude_model, "answered": int((P["zero-shot-claude"] >= 0).sum())} if claude_model else None,
           "models": {}, "order": order, "computed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    preds = {}
    for m in order:
        pred = np.where(P[m] < 0, -1, (P[m] >= 0.5).astype(int))
        preds[m] = pred
        res["models"][m] = {"all": {**scores(y, pred), "ci95": boot_ci(y, pred, grp)},
                            "changed": {**scores(y, pred, changed), "ci95": boot_ci(y, pred, grp, changed) if changed.any() else None},
                            "by_stop": {str(k): scores(y, pred, stop_no == k).get("accuracy") for k in sorted(set(stop_no))},
                            "by_participant": {g: scores(y, pred, grp == g).get("accuracy") for g in people}}
    # accuracy by how much the person talked on the walks (people split at the median of their total words)
    tot = {g: float(sum(r["recent_words"] for r, gg in zip(rows, grp) if gg == g)) for g in people}
    med = float(np.median(list(tot.values())))
    more = np.array([tot[g] > med for g in grp])
    res["by_talk_amount"] = {"median_total_words": med, "words_per_person": tot,
                             "more": {"n_people": int(sum(v > med for v in tot.values())), "n_stops": int(more.sum()),
                                      "accuracy": {m: scores(y, preds[m], more).get("accuracy") for m in order}},
                             "less": {"n_people": int(sum(v <= med for v in tot.values())), "n_stops": int((~more).sum()),
                                      "accuracy": {m: scores(y, preds[m], ~more).get("accuracy") for m in order}}}
    res["engagement"] = engagement(rows, tab, set(sess), Xrec, Xc, grp)
    (out_dir / "models.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cols = ["participant_id", "episode_id", "stop_no", "stop_key", "label", "switched"] + [f"pred_{m}" for m in order] + \
           [f"pB_{m}" for m in ("prior", "ours", "ours+") if m in P]
    with open(tab / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, r in enumerate(rows):
            s = r["s"]
            row = {c: s[c] for c in cols[:6]}
            row.update({f"pred_{m}": {1: "B", 0: "A"}.get(int(preds[m][i]), "") for m in order})
            row.update({f"pB_{m}": round(float(P[m][i]), 4) for m in ("prior", "ours", "ours+") if m in P})
            w.writerow(row)
    print(f"{len(people)} participants, {n} stops ({int(changed.sum())} changed); {n_new} text(s) embedded, {n_llm} zero-shot request(s)")
    for m in order:
        r = res["models"][m]
        print(f"  {m:10} all {r['all'].get('accuracy')}  changed {r['changed'].get('accuracy')}  bal.acc {r['all'].get('balanced_accuracy')}")
    for k, o in res["engagement"].get("outcomes", {}).items():
        for f, v in o.get("predictors", {}).items():
            print(f"  engagement {k:22} ~ {f:14} rho {v.get('rho')} p {v.get('p_perm', v.get('p'))}  within r {v.get('within_r')} p {v.get('within_p')}")
    print(f"written: {out_dir / 'models.json'}, {tab / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
