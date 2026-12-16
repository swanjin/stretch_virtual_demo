# -*- coding: utf-8 -*-
"""
D77 (persona sim 42 + modality pilot 35 stops, 6 personas): accuracy of every model, on all stops and on
the stops where the choice differs from the previous stop of the same session ("changed stops").

  majority      the more frequent choice of the other people
  words-only    log1p(words said so far, words said on this walk), as in eval_models.py
  words-only+   one number: (1 - a) x log1p(words before this walk) + a x log1p(words on this walk); a chosen inside
                each training fold, the same rule as ours+ (a = 1 when there is no earlier talk, 0 when none on this walk)
  zero-shot     OpenAI chat model, answers in analysis/d77_zeroshot_<model>.json (analysis/d77_zero_shot.py)
  zero-shot-claude   Claude, answers in analysis/d77_zeroshot_claude.json (same prompt, same text)
  ours, ours+   text-embedding-3-small 64-d, same pipeline as eval_embedders.py (cached vectors, no API call)
  ours+words    the ours+ vector with the two words-only numbers appended (66 columns), one logistic regression;
                the ours+ weight is chosen inside each training fold with those columns present
  ours+words+   the ours+ vector with the one words-only+ number appended (65 columns); both parts use the same
                weight a (earlier talk vs this walk), chosen inside each training fold

Leave one person out; 95% interval by resampling people. This script makes no API call.

Run:  python analysis/eval_d77_words.py
Writes analysis/d77_words.json and analysis/fig_d77_accuracy.png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_embedders as E   # d77_rows, lopo, new_model, unit, openai_cached, ALPHAS, EMPTY

GPT = "gpt-6-sol"
PLOT = ["majority", "words-only+", "zero-shot", "ours", "ours+", "ours+words+"]   # bars in the figure; d77_words.json keeps every model
PER_SESSION = 7            # D77 sessions have 7 stops each, rows are in session order
NAMES = {"majority": "Majority", "words-only": "Words only", "words-only+": "Words only+", "zero-shot": f"GPT zero-shot\n({GPT})",
         "zero-shot-claude": "Claude\nzero-shot", "ours": "Ours", "ours+": "Ours+", "ours+words": "Ours+\n& words", "ours+words+": "Ours+\n& words+"}


def embed_preds(rows, y, grp, extra, wmix, dim=64):
    Em = E.openai_cached([HERE.parent / "ml" / "emb_ours_cache.npz"])
    vec = lambda k: E.unit(np.array([np.asarray(Em[r[k]], dtype=float)[:dim] for r in rows]))
    ours = (E.lopo(vec("cum"), y, grp) >= 0.5).astype(int)
    Xp, Xr = vec("prev"), vec("recent")
    hp = np.array([r["prev"] != E.EMPTY for r in rows]); hr = np.array([r["recent"] != E.EMPTY for r in rows])
    mixes = {}
    for al in E.ALPHAS:
        w = np.where(hp & hr, al, np.where(hr, 1.0, 0.0))[:, None]
        mixes[al] = E.unit((1 - w) * Xp + w * Xr)
    plus = np.zeros(len(y), int)
    for g in dict.fromkeys(grp):
        te = grp == g; tr = np.where(~te)[0]
        best, best_acc = E.ALPHAS[0], -1
        for al in E.ALPHAS:
            acc = ((E.lopo(mixes[al][tr], y[tr], grp[tr]) >= 0.5).astype(int) == y[tr]).mean()
            if acc > best_acc + 1e-9: best, best_acc = al, acc
        plus[te] = E.new_model().fit(mixes[best][~te], y[~te]).predict(mixes[best][te])
    out = []
    for cat in ({al: np.hstack([mixes[al], extra]) for al in E.ALPHAS},        # + the two word counts as they are
                {al: np.hstack([mixes[al], wmix[al]]) for al in E.ALPHAS}):    # + the word counts mixed with the same weight
        both = np.zeros(len(y), int)
        for g in dict.fromkeys(grp):
            te = grp == g; tr = np.where(~te)[0]
            best, best_acc = E.ALPHAS[0], -1
            for al in E.ALPHAS:
                acc = ((E.lopo(cat[al][tr], y[tr], grp[tr]) >= 0.5).astype(int) == y[tr]).mean()
                if acc > best_acc + 1e-9: best, best_acc = al, acc
            both[te] = E.new_model().fit(cat[best][~te], y[~te]).predict(cat[best][te])
        out.append(both)
    return ours, plus, out[0], out[1]


def main():
    rows = E.d77_rows()
    y = np.array([r["y"] for r in rows]); grp = np.array([r["grp"] for r in rows]); n = len(y)
    assert n % PER_SESSION == 0
    changed = np.array([i % PER_SESSION != 0 and y[i] != y[i - 1] for i in range(n)])
    people = list(dict.fromkeys(grp))
    P = {}
    P["majority"] = np.array([int(y[grp != g].mean() >= 0.5) for g in grp])
    nw = lambda t: 0 if t == E.EMPTY else len(t.split())
    W = np.log1p(np.array([[nw(r["cum"]), nw(r["recent"])] for r in rows], float))
    P["words-only"] = (E.lopo(W, y, grp) >= 0.5).astype(int)
    lp, lr = np.log1p([nw(r["prev"]) for r in rows]), np.log1p([nw(r["recent"]) for r in rows])
    hp = np.array([r["prev"] != E.EMPTY for r in rows]); hr = np.array([r["recent"] != E.EMPTY for r in rows])
    wmix = {}
    for al in E.ALPHAS:
        w = np.where(hp & hr, al, np.where(hr, 1.0, 0.0))
        wmix[al] = ((1 - w) * lp + w * lr)[:, None]
    wplus, chosen = np.zeros(n, int), {}
    for g in dict.fromkeys(grp):
        te = grp == g; tr = np.where(~te)[0]
        best, best_acc = E.ALPHAS[0], -1
        for al in E.ALPHAS:
            acc = ((E.lopo(wmix[al][tr], y[tr], grp[tr]) >= 0.5).astype(int) == y[tr]).mean()
            if acc > best_acc + 1e-9: best, best_acc = al, acc
        chosen[str(g)] = best
        wplus[te] = E.new_model().fit(wmix[best][~te], y[~te]).predict(wmix[best][te])
    P["words-only+"] = wplus
    for key, f in (("zero-shot", HERE / f"d77_zeroshot_{GPT}.json"), ("zero-shot-claude", HERE / "d77_zeroshot_claude.json")):
        if f.exists():
            got = json.loads(f.read_text(encoding="utf-8"))
            assert all(got.get(str(i)) in ("A", "B") for i in range(n)), f"{f.name}: answers missing"
            P[key] = np.array([int(got[str(i)] == "B") for i in range(n)])
    P["ours"], P["ours+"], P["ours+words"], P["ours+words+"] = embed_preds(rows, y, grp, W, wmix)

    rng = np.random.default_rng(0)

    def score(pred, mask):
        ok = (pred == y)
        if not mask.any(): return None
        bs = []
        for _ in range(2000):
            sel = np.concatenate([np.where((grp == people[i]) & mask)[0] for i in rng.choice(len(people), len(people))])
            if len(sel): bs.append(ok[sel].mean())
        return {"acc": round(float(ok[mask].mean()), 4), "n_correct": int(ok[mask].sum()), "n": int(mask.sum()),
                "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    order = [k for k in NAMES if k in P]
    out = {"n": n, "people": len(people), "n_B": int(y.sum()), "n_changed": int(changed.sum()), "gpt_model": GPT, "order": order, "words_plus_alpha_per_fold": chosen,
           "words_plus_alpha_grid": {str(al): round(float(((E.lopo(wmix[al], y, grp) >= 0.5).astype(int) == y).mean()), 4) for al in E.ALPHAS},
           "models": {k: {"all": score(P[k], np.ones(n, bool)), "changed": score(P[k], changed), "predicted_B": int(P[k].sum())} for k in order}}
    (HERE / "d77_words.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in order:
        m = out["models"][k]
        print(f"{k:17} all {m['all']['acc']:.3f} ({m['all']['n_correct']}/{n}) {m['all']['ci']}   changed {m['changed']['acc']:.3f} ({m['changed']['n_correct']}/{m['changed']['n']}) {m['changed']['ci']}   predicted B {m['predicted_B']}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, C_ALL, C_CHG = "#1f2933", "#52606d", "#e4e7eb", "#2f6fb0", "#e08a3c"
    shown = [k for k in PLOT if k in order]
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=200)
    w = 0.36
    for i, k in enumerate(shown):
        for j, (part, col) in enumerate((("all", C_ALL), ("changed", C_CHG))):
            m = out["models"][k][part]; x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, m["acc"], width=w, color=col, zorder=2, label=None)
            ax.plot([x, x], m["ci"], color=INK, lw=1.1, zorder=3)
            ax.text(x, max(m["ci"][1], m["acc"]) + 0.02, f"{m['acc'] * 100:.0f}%", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(shown))); ax.set_xticklabels([NAMES[k] for k in shown], fontsize=8.5, color=INK)
    ax.set_ylim(0, 1.13); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=MUTED)
    ax.set_ylabel("Accuracy (leave one person out)", fontsize=9, color=MUTED)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_ALL, label=f"All stops (n = {n})"), Patch(color=C_CHG, label=f"Changed stops (n = {out['n_changed']})")],
              loc="upper left", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0, 1.0))
    ax.set_title(f"D77: predicting the choice ({n} stops, {len(people)} personas)", fontsize=10.5, color=INK, loc="left", pad=14)
    fig.text(0.01, 0.01, "Changed stop: the choice differs from the previous stop of the same session. Words only+: words said before this walk and on this walk "
             "(log), mixed with a weight chosen in training. Ours, Ours+: text-embedding-3-small, 64-d; Ours+ mixes earlier talk and this walk with that weight. "
             "Ours+ & words+: the Ours+ vector with the Words only+ number appended, same weight. Line: 95% interval (personas resampled).", fontsize=6.5, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(HERE / "fig_d77_accuracy.png"); print("written:", HERE / "fig_d77_accuracy.png")


if __name__ == "__main__":
    main()
