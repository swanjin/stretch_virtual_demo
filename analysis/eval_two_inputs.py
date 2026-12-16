# -*- coding: utf-8 -*-
"""
Two input versions, four models, on one data folder (tables/ made by the analysis pipeline).

Input for the choice at main stop t (visitor turns only). W_k = said while walking to stop k, Q_k = said at stop k
after the A/B description. The pre-tour reply and the practice stop count as stop 0. The single message that opens
the rating box on arrival (phase "arrival", mostly "ok" / "here") is left out of both versions.
  1) walk only            past = pretour, W_0 .. W_{t-1}                  current = W_t
  2) walk + earlier Q&A   past = pretour, W_0, Q_0, .., W_{t-1}, Q_{t-1}  current = W_t    (Q_t follows the choice: never used)

Models
  Claude zero-shot   a fresh agent that has not seen the labels reads the same text (one shuffled file per version)
  ours+              unit((1 - alpha) * embed(past) + alpha * embed(current)) -> StandardScaler -> balanced logistic
                     regression; alpha in {0, .1, .., 1} chosen inside each training fold, separately per version
  majority           most frequent label among the other participants            (same for both versions)
  pre-survey only    guide_preference + five TIPI scores -> same classifier      (same for both versions)
Folds: leave-one-participant-out.  The only OpenAI use is the embedding of new text (cached in <data>/labels/).

  python analysis/eval_two_inputs.py --data DIR --make-items OUT     write the blind item files for the Claude agents
  python analysis/eval_two_inputs.py --data DIR --answers OUT        score (reads OUT/answers_walk.json, answers_qa.json)
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_models import EMPTY, PRIOR_COLS, embed, new_model, read, unit, lopo  # noqa: E402

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--make-items"); ap.add_argument("--answers")
a = ap.parse_args(); DATA = Path(a.data)
ALPHAS = [round(x / 10, 1) for x in range(11)]
HEADER = """TASK
You are assisting a robot tour guide in a university building. At each stop, the robot can present the place in one of two persona styles:

A = Functional: focuses on facts and directions about the place. Concise, objective, efficient.
B = Social: tells stories and behind-the-scenes details about the place and makes conversation with the visitor. Warm, personal, more talkative.

You will see what the visitor has said so far on the tour (visitor turns only), up to the moment the robot arrives at the next stop. Predict which persona style THIS visitor would prefer for the upcoming stop, based only on how the visitor has talked and behaved so far.

There is no right style in general; visitors differ. Answer with exactly one letter: A or B.

Each item below is a separate case. Judge each one on its own.


"""

# ------------------------------------------------------------------ rows
sess = {s["episode_id"]: s for s in read(DATA / "tables" / "sessions.csv") if s["complete"] == "1" and s["excluded"] != "1"}
turns = {}
for t in read(DATA / "tables" / "turns.csv"):
    if t["episode_id"] in sess and t["role"] == "user" and t["text"].strip():
        turns.setdefault(t["episode_id"], []).append(t)
rows = []
for s in read(DATA / "tables" / "stops.csv"):
    if s["episode_id"] not in sess or s["label"] not in ("A", "B"): continue
    k = int(s["stop_no"]); past_w, past_q, cur = [], [], []
    for t in sorted(turns.get(s["episode_id"], []), key=lambda t: int(t["turn"])):
        no = 0 if t["stop_no"] in ("", "0") else int(t["stop_no"]); ph = t["phase"]
        if ph == "arrival" or no > k or (no == k and ph != "walking"): continue
        if no == k: cur.append((int(t["turn"]), t["text"].strip()))
        elif ph == "qa": past_q.append((int(t["turn"]), t["text"].strip()))
        else: past_w.append((int(t["turn"]), t["text"].strip()))                       # pretour, walking
    rows.append(dict(s=s, past_walk=[x for _, x in past_w], past_all=[x for _, x in sorted(past_w + past_q)], cur=[x for _, x in cur]))
N = len(rows); y = np.array([int(r["s"]["label"] == "B") for r in rows]); grp = np.array([r["s"]["participant_id"] for r in rows])
stop_no = np.array([int(r["s"]["stop_no"]) for r in rows]); chg = np.array([r["s"]["switched"] == "1" for r in rows])
people = list(dict.fromkeys(grp))
VERS = {"walk": "past_walk", "qa": "past_all"}
print(f"{DATA.name}: {len(people)} participants, {N} labels, B share {y.mean():.2f}, changed stops {int(chg.sum())}, "
      f"stops with no walking turn {sum(not r['cur'] for r in rows)}")

if a.make_items:
    out = Path(a.make_items); out.mkdir(parents=True, exist_ok=True)
    for v, pk in VERS.items():
        order = list(range(N)); random.Random(f"{DATA.name}-{v}").shuffle(order); txt = HEADER; key = {}
        for n, i in enumerate(order, 1):
            key[f"item_{n:02d}"] = i; lines = rows[i][pk] + rows[i]["cur"]
            txt += f"=== item_{n:02d} ===\nWhat the visitor has said so far:\n" + ("\n".join(f"Visitor: {x}" for x in lines) or EMPTY) + "\n\n"
        (out / f"items_{v}.txt").write_text(txt, encoding="utf-8"); (out / f"key_{v}.json").write_text(json.dumps(key), encoding="utf-8")
        print(f"written: {out / f'items_{v}.txt'} ({len(txt)} chars)")
    sys.exit(0)

# ------------------------------------------------------------------ models
J = lambda xs: " ".join(xs) if xs else EMPTY
cache = DATA / "labels" / "emb_two_inputs.npz"
texts = [J(r[k]) for k in ("past_walk", "past_all", "cur") for r in rows]
X, n_new = embed(texts, cache); PW, PA, CUR = X[:N], X[N:2 * N], X[2 * N:]
has_cur = np.array([bool(r["cur"]) for r in rows])


def mixer(P, has_past):
    def f(al):
        w = np.where(has_past & has_cur, al, np.where(has_cur, 1.0, 0.0))[:, None]
        return unit((1 - w) * P + w * CUR)
    return f


def nested(mixf):
    pred = np.zeros(N, int); chosen = []; M = {al: mixf(al) for al in ALPHAS}
    for g in people:
        te = grp == g; tr = np.where(~te)[0]; best, best_s = ALPHAS[0], -1
        for al in ALPHAS:
            s = balanced_accuracy_score(y[tr], (lopo(M[al][tr], y[tr], grp[tr]) >= .5).astype(int))
            if s > best_s + 1e-9: best, best_s = al, s
        pred[te] = new_model().fit(M[best][tr], y[tr]).predict(M[best][te]); chosen.append(best)
    curve = {str(al): int((((lopo(M[al], y, grp) >= .5).astype(int)) == y).sum()) for al in ALPHAS}
    return pred, chosen, curve


def boot(pred, n=4000, seed=0):
    rng = np.random.default_rng(seed); idx = {g: np.where((grp == g) & (pred >= 0))[0] for g in people}
    v = [(pred[p] == y[p]).mean() for p in (np.concatenate([idx[g] for g in rng.choice(people, len(people))]) for _ in range(n)) if len(p)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def summ(pred, **extra):
    ok = pred == y; same = (stop_no > 1) & ~chg
    return dict(correct=int(ok.sum()), n=N, unanswered=int((pred < 0).sum()), acc=float(ok.mean()), ci95=boot(pred),
                changed=int(ok[chg].sum()), n_changed=int(chg.sum()), same=int(ok[same].sum()), n_same=int(same.sum()),
                stop1=int(ok[stop_no == 1].sum()), n_stop1=int((stop_no == 1).sum()), **extra)


maj = np.zeros(N, int)
for g in people: maj[grp == g] = int(y[grp != g].mean() >= .5)
Xp = np.array([[float(sess[r["s"]["episode_id"]][c] or "nan") for c in PRIOR_COLS] for r in rows]); assert np.isfinite(Xp).all()
pre = (lopo(Xp, y, grp) >= .5).astype(int)
shared = {"majority": summ(maj), "pre-survey only": summ(pre)}
res = {"data": DATA.name, "n_participants": len(people), "n_labels": N, "new_embeddings": n_new}
for v, pk in VERS.items():
    d = {}
    f = Path(a.answers or ".") / f"answers_{v}.json"
    if a.answers and f.exists():
        ans = json.loads(f.read_text(encoding="utf-8")); key = json.loads((Path(a.answers) / f"key_{v}.json").read_text(encoding="utf-8"))
        cp = np.full(N, -1)
        for k, i in key.items(): cp[i] = {"A": 0, "B": 1}.get(str(ans.get(k, "")).strip().upper()[:1], -1)
        d["Claude zero-shot"] = summ(cp, preds=cp.tolist())
    P = PW if v == "walk" else PA
    pred, chosen, curve = nested(mixer(P, np.array([bool(r[pk]) for r in rows])))
    d["ours+"] = summ(pred, alpha_per_fold=chosen, fixed_alpha_correct=curve, preds=pred.tolist())
    d.update(shared); res[v] = d
    print(f"\n[{v}]")
    for m, s in d.items():
        print(f"  {m:18}{s['correct']:>3}/{N}  acc {s['acc']:.3f}  CI [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]  changed {s['changed']}/{s['n_changed']}"
              f"  same {s['same']}/{s['n_same']}  stop1 {s['stop1']}/{s['n_stop1']}  {s.get('alpha_per_fold', '')}")
    print("  ours+ fixed alpha (not tuned; shape only):", curve)
print(f"\nnew embeddings: {n_new}")
(DATA / "analysis" / "two_inputs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

# ------------------------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ORDER = ["Claude zero-shot", "ours+", "majority", "pre-survey only"]
TICK = ["Claude Fable\nzero-shot", "ours+", "majority", "pre-survey\nonly"]
COL = {"Claude zero-shot": "#8C8C8C", "ours+": "#2B6CB0", "majority": "#C9C9C9", "pre-survey only": "#C9C9C9"}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, (v, title) in zip(axes, {"walk": "1) Walking talk only", "qa": "2) Walking talk + Q&A at earlier stops"}.items()):
    for i, m in enumerate(ORDER):
        if m not in res[v]: continue
        s = res[v][m]; acc = s["acc"]
        ax.bar(i, acc, width=.6, color=COL[m], zorder=2)
        ax.errorbar(i, acc, yerr=[[max(acc - s["ci95"][0], 0)], [max(s["ci95"][1] - acc, 0)]], color="#333333", lw=1, capsize=3, zorder=3)
        ax.text(i, max(s["ci95"][1], acc) + .02, f"{acc:.2f}\n{s['correct']}/{N}", ha="center", va="bottom", fontsize=9, color="#222222")
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(TICK, fontsize=9); ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_title(title, fontsize=11, loc="left"); ax.grid(axis="y", color="#E6E6E6", lw=.8, zorder=0)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel(f"Accuracy ({N} stops)")
fig.suptitle(f"Test sessions with simulated participants (n = {len(people)}), leave-one-participant-out; bars: 95% interval over participants",
             fontsize=10, x=.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, .95)); out = DATA / "analysis" / "fig_two_inputs.png"; fig.savefig(out, dpi=200); plt.close(fig)
print("figure:", out)
