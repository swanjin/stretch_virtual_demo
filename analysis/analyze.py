"""Compute the metrics of docs/METRICS.md from the tables and draw the figures.

    python analysis/analyze.py                  (reads <data>/tables, default data/remote)
    python analysis/analyze.py --data data/sim

Reads   <data>/tables/{sessions,stops,turns,latency}.csv, and if present turn_labels.csv (label_turns.py)
        and <data>/analysis/models.json (eval_models.py)
Writes  <data>/analysis/results.json     every number, with n
        <data>/analysis/summary.md       the numbers as text
        <data>/analysis/fig_*.png        figures (200 dpi)

Only COMPLETE sessions with use = 1 and excluded = 0 are analysed. With few participants a statistic that cannot
be computed is written as null with the reason; nothing is filled in.

Statistics
  description        n, M, SD, Mdn, min, max
  between people     ICC(1) of the choice (one-way random effects on the 0/1 choice; 95% interval by
                     resampling participants); Spearman correlation at the person level;
                     Mann-Whitney U for two groups of people
  within a person    paired comparison per person (Wilcoxon signed-rank on each person's two B rates);
                     repeated-measures correlation (Bakdash & Marusich 2017): correlation of the values
                     after subtracting each person's mean, df = rows - people - 1;
                     logistic regression of the choice on person-centred interest, person-centred
                     tiredness and stop number, standard errors clustered by participant
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
# colours: the dataviz default palette (categorical slots in fixed order), text and grid inks
C_A, C_B = "#257de0", "#f47230"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODEL_NAMES = {"majority": "Majority", "previous": "Previous choice", "prior": "Pre-survey only",
               "words-only": "Words only", "zero-shot": "GPT-4o-mini zero-shot", "zero-shot-claude": "Claude zero-shot",
               "ours": "Ours", "ours+": "Ours+"}


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def desc(xs, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    a = np.array(xs, float)
    return {"n": int(len(a)), "M": round(float(a.mean()), nd), "SD": round(float(a.std(ddof=1)), nd) if len(a) > 1 else None,
            "Mdn": round(float(np.median(a)), nd), "min": round(float(a.min()), nd), "max": round(float(a.max()), nd)}


def prop(k, n):
    return {"k": int(k), "n": int(n), "p": round(k / n, 4) if n else None}


def safe(fn, why="not enough data"):
    try:
        return fn()
    except Exception as e:
        return {"value": None, "why": f"{why} ({type(e).__name__}: {e})"[:200]}


def spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 4 or len({a for a, _ in pairs}) < 2 or len({b for _, b in pairs}) < 2:
        return {"n": len(pairs), "rho": None, "p": None, "why": "fewer than 4 pairs or no variation"}
    r = stats.spearmanr([a for a, _ in pairs], [b for _, b in pairs])
    return {"n": len(pairs), "rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 4)}


def rmcorr(pid, x, y):
    """Repeated-measures correlation: within-person association, people as their own control."""
    rows = [(p, a, b) for p, a, b in zip(pid, x, y) if a is not None and b is not None]
    by = {}
    for p, a, b in rows:
        by.setdefault(p, []).append((a, b))
    by = {p: v for p, v in by.items() if len(v) >= 2}
    xs, ys = [], []
    for v in by.values():
        ma, mb = np.mean([a for a, _ in v]), np.mean([b for _, b in v])
        xs += [a - ma for a, _ in v]; ys += [b - mb for _, b in v]
    n, k = len(xs), len(by)
    df = n - k - 1
    if df < 2 or np.std(xs) == 0 or np.std(ys) == 0:
        return {"n_rows": n, "n_people": k, "r": None, "p": None, "why": "not enough rows or no variation within people"}
    r = float(np.corrcoef(xs, ys)[0, 1])
    t = r * math.sqrt(df / max(1e-12, 1 - r * r))
    return {"n_rows": n, "n_people": k, "df": df, "r": round(r, 3), "p": round(float(2 * stats.t.sf(abs(t), df)), 4)}


def rmcorr_stop(pid, stop, x, y):
    """Within-person association with the stop means removed as well (the stop and its place in the tour held fixed)."""
    rows = [(p, k, a, b) for p, k, a, b in zip(pid, stop, x, y) if a is not None and b is not None]
    if len(rows) < 6:
        return {"n_rows": len(rows), "r": None, "p": None, "why": "not enough rows"}
    ps, ks = sorted({r[0] for r in rows}), sorted({r[1] for r in rows})
    Z = np.zeros((len(rows), len(ps) + len(ks) - 1))
    for i, (p, k, _, _) in enumerate(rows):
        Z[i, ps.index(p)] = 1
        if ks.index(k) > 0: Z[i, len(ps) + ks.index(k) - 1] = 1
    a, b = np.array([r[2] for r in rows], float), np.array([r[3] for r in rows], float)
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    ra, rb = res(a), res(b)
    df = len(rows) - int(np.linalg.matrix_rank(Z)) - 1
    if df < 2 or np.std(ra) < 1e-9 or np.std(rb) < 1e-9:
        return {"n_rows": len(rows), "r": None, "p": None, "why": "not enough rows or no variation left"}
    r = float(np.corrcoef(ra, rb)[0, 1])
    t = r * math.sqrt(df / max(1e-12, 1 - r * r))
    return {"n_rows": len(rows), "n_people": len(ps), "df": df, "r": round(r, 3), "p": round(float(2 * stats.t.sf(abs(t), df)), 4)}


def icc1(groups):
    """ICC(1) from a one-way ANOVA; groups = list of lists (one per person)."""
    groups = [g for g in groups if len(g) >= 2]
    k = len(groups)
    if k < 3:
        return None
    n_i = np.array([len(g) for g in groups]); N = n_i.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else None


def icc_boot(groups, n=2000, seed=0):
    v = icc1(groups)
    if v is None:
        return {"icc": None, "why": "fewer than 3 people with 2+ stops"}
    rng = np.random.default_rng(seed)
    vals = [icc1([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]
    vals = [x for x in vals if x is not None]
    return {"icc": round(v, 3), "ci95": [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)],
            "n_people": len(groups)}


def logit_cluster(X, y, grp, names):
    """Logistic regression by Newton steps; standard errors clustered by grp (sandwich)."""
    X = np.column_stack([np.ones(len(y)), X]); b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    if np.abs(b).max() > 15:
        raise ValueError("the model did not settle (separation)")
    p = 1 / (1 + np.exp(-X @ b))
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    meat = np.zeros_like(Hi)
    G = list(dict.fromkeys(grp))
    for g in G:
        s = (X[grp == g] * (y[grp == g] - p[grp == g])[:, None]).sum(0)
        meat += np.outer(s, s)
    V = Hi @ meat @ Hi * (len(G) / (len(G) - 1))
    se = np.sqrt(np.diag(V))
    out = {}
    for i, nm in enumerate(["intercept"] + names):
        z = b[i] / se[i]
        out[nm] = {"b": round(float(b[i]), 3), "se": round(float(se[i]), 3), "odds_ratio": round(float(np.exp(b[i])), 3),
                   "z": round(float(z), 2), "p": round(float(2 * stats.norm.sf(abs(z))), 4)}
    return {"n_rows": int(len(y)), "n_people": len(G), "coef": out}


def paired_rates(stops, col):
    """Per person: B rate at stops above vs below their own mean of `col`. Wilcoxon signed-rank on the pairs."""
    hi_all, lo_all, pairs = [0, 0], [0, 0], []
    by = {}
    for s in stops:
        by.setdefault(s["participant_id"], []).append(s)
    for rows in by.values():
        hi = [r["label_B"] for r in rows if r[col + "_c"] is not None and r[col + "_c"] > 0]
        lo = [r["label_B"] for r in rows if r[col + "_c"] is not None and r[col + "_c"] < 0]
        hi_all[0] += sum(hi); hi_all[1] += len(hi); lo_all[0] += sum(lo); lo_all[1] += len(lo)
        if hi and lo:
            pairs.append((np.mean(hi), np.mean(lo)))
    res = {"above_own_mean": prop(*hi_all), "below_own_mean": prop(*lo_all), "n_people_with_both": len(pairs)}
    d = [a - b for a, b in pairs]
    if len(pairs) >= 6 and any(abs(x) > 1e-12 for x in d):
        w = stats.wilcoxon([a for a, _ in pairs], [b for _, b in pairs])
        res.update({"mean_rate_above": round(float(np.mean([a for a, _ in pairs])), 4),
                    "mean_rate_below": round(float(np.mean([b for _, b in pairs])), 4),
                    "wilcoxon_W": round(float(w.statistic), 2), "p": round(float(w.pvalue), 4)})
    else:
        res.update({"p": None, "why": "fewer than 6 people with stops on both sides"})
    return res


# ---------------------------------------------------------------- compute
def compute(data):
    tab = data / "tables"
    S_all = read(tab / "sessions.csv")
    S_use = [s for s in S_all if s["use"] == "1" and s["excluded"] != "1"]     # one session per person
    S = [s for s in S_use if s["complete"] == "1"]                                # only finished sessions are analysed
    eps = {s["episode_id"] for s in S}
    stops = [s for s in read(tab / "stops.csv") if s["episode_id"] in eps]
    for s in stops:
        for c in ("stop_no", "label_B", "interest", "fatigue", "interest_c", "fatigue_c", "walk_s", "qa_s", "rating_s", "choice_s",
                  "st_user_turns", "st_user_words", "st_words_per_turn", "qa_user_turns", "qa_user_words", "st_latency_median_s",
                  "st_latency_n", "st_interruptions", "pred_correct", "script_words", "st_robot_turns"):
            s[c] = num(s.get(c))
        s["stop_no"] = int(s["stop_no"]); s["label_B"] = int(s["label_B"])
    turns = [t for t in read(tab / "turns.csv") if t["episode_id"] in eps]
    labels = [l for l in read(tab / "turn_labels.csv") if l["episode_id"] in eps]
    lat = [l for l in read(tab / "latency.csv") if l["episode_id"] in eps and l.get("censored") != "1"]   # censored = no reply: not a latency
    by_p = {}
    for s in stops:
        by_p.setdefault(s["participant_id"], []).append(s)
    for v in by_p.values():
        v.sort(key=lambda s: s["stop_no"])
    P = sorted(by_p)
    sess = {s["participant_id"]: s for s in S}
    n_stops_max = max([s["stop_no"] for s in stops], default=0)
    R = {"computed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "data": str(data)}

    # ---- D: sample and sessions
    complete = S
    reasons = {}
    for s in S_use:
        if s["complete"] != "1":
            for m in s["missing"].split("; "):
                key = m.split(" ")[0] if m.startswith("choices") else m
                reasons[key] = reasons.get(key, 0) + 1
    R["sample"] = {"sessions_in_tables": len(S_all), "participants": len({s["participant_id"] for s in S_all}),
                   "analysed_sessions": len(S), "complete": len(complete), "incomplete": len(S_use) - len(complete),
                   "incomplete_reasons": reasons, "excluded_by_list": sum(s["excluded"] == "1" for s in S_all),
                   "extra_sessions_same_person": sum(s["use"] != "1" and s["excluded"] != "1" for s in S_all),
                   "input": {k: sum(s["input"] == k for s in S) for k in sorted({s["input"] for s in S})},
                   "device": {k: sum(s["device"] == k for s in S) for k in sorted({s["device"] for s in S})},
                   "age": desc([num(s["age"]) for s in S]),
                   "gender": {k: sum(s["gender"] == k for s in S) for k in sorted({s["gender"] for s in S}) if k},
                   "robot_experience": {k: sum(s["robot_experience"] == k for s in S) for k in sorted({s["robot_experience"] for s in S}) if k},
                   "coda_familiarity": desc([num(s["coda_familiarity"]) for s in S]),
                   "guide_preference": desc([num(s["guide_preference"]) for s in S]),
                   **{t: desc([num(s[t]) for s in S]) for t in ("extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness")}}
    mins = lambda col: desc([num(s[col]) / 60 if num(s[col]) is not None else None for s in S])
    R["time_minutes"] = {"total": mins("total_s"), "before_tour": mins("pre_s"), "tour": mins("tour_s"), "post_survey": mins("post_s"),
                         "page_in_background": mins("hidden_s")}
    R["time_per_stop_seconds"] = {k: desc([s[k] for s in stops], 1) for k in ("walk_s", "rating_s", "choice_s", "qa_s")}
    R["talk"] = {"user_turns_per_session": desc([num(s["n_user_turns"]) for s in S], 1),
                 "robot_turns_per_session": desc([num(s["n_robot_turns"]) for s in S], 1),
                 "user_words_per_session": desc([num(s["user_words"]) for s in S], 1),
                 "robot_words_per_session": desc([num(s["robot_words"]) for s in S], 1),
                 "user_speech_minutes_est": desc([num(s["user_words"]) / 150 if num(s["user_words"]) is not None else None for s in S])}
    R["quality"] = {"page_errors_total": int(sum(num(s["n_errors"]) or 0 for s in S)),
                    "sessions_with_page_errors": sum((num(s["n_errors"]) or 0) > 0 for s in S),
                    "times_in_background": desc([num(s["n_hidden"]) for s in S], 1)}
    # manipulation check
    R["manipulation_check"] = {"script_words_A": desc([s["script_words"] for s in stops if s["label"] == "A"], 1),
                               "script_words_B": desc([s["script_words"] for s in stops if s["label"] == "B"], 1)}

    # ---- RQ1
    nB = sum(s["label_B"] for s in stops)
    propB = [np.mean([s["label_B"] for s in by_p[p]]) for p in P]
    pattern = {k: sum(sess[p]["pattern"] == k for p in P) for k in ("all_A", "mixed", "all_B")}
    minority = [min(sum(s["label_B"] for s in by_p[p]), len(by_p[p]) - sum(s["label_B"] for s in by_p[p])) for p in P]
    by_stop = []
    for k in range(1, n_stops_max + 1):
        rows = [s for s in stops if s["stop_no"] == k]
        by_stop.append({"stop_no": k, "stop_key": rows[0]["stop_key"] if rows else "", **prop(sum(r["label_B"] for r in rows), len(rows)),
                        "interest_M": desc([r["interest"] for r in rows]).get("M"), "fatigue_M": desc([r["fatigue"] for r in rows]).get("M")})
    ext = [num(sess[p]["extraversion"]) for p in P]
    r1 = {"n_people": len(P), "n_stops": len(stops), "B_overall": prop(nB, len(stops)),
          "prop_B_per_person": desc(propB, 3), "pattern": {**pattern, "n": len(P)},
          "minority_choice_count": {str(k): minority.count(k) for k in range(0, max(minority, default=0) + 1)},
          "switches_per_person": desc([num(sess[p]["n_switches"]) for p in P]),
          "first_switch_stop": desc([num(sess[p]["first_switch_stop"]) for p in P]),
          "by_stop": by_stop,
          "icc_choice": icc_boot([[s["label_B"] for s in by_p[p]] for p in P]),
          "fixed_policy_mismatch": {k: desc([num(sess[p][k]) for p in P], 3) for k in ("mismatch_always_A", "mismatch_always_B", "mismatch_modal")},
          "people_modal_policy_wrong_at_least_once": prop(sum((num(sess[p]["mismatch_modal"]) or 0) > 0 for p in P), len(P))}
    # between people
    r1["between"] = {t: spearman(propB, [num(sess[p][t]) for p in P]) for t in
                     ("guide_preference", "extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness")}
    have = [(e, b) for e, b in zip(ext, propB) if e is not None]
    if len(have) >= 6:
        med = float(np.median([e for e, _ in have]))
        hi, lo = [b for e, b in have if e > med], [b for e, b in have if e <= med]
        hi_s = [s for p, e in zip(P, ext) if e is not None and e > med for s in by_p[p]]
        lo_s = [s for p, e in zip(P, ext) if e is not None and e <= med for s in by_p[p]]
        sp = {"median": med, "high": {"n_people": len(hi), **prop(sum(s["label_B"] for s in hi_s), len(hi_s))},
              "low": {"n_people": len(lo), **prop(sum(s["label_B"] for s in lo_s), len(lo_s))}}
        if hi and lo:
            u = stats.mannwhitneyu(hi, lo, alternative="two-sided")
            sp.update({"mann_whitney_U": round(float(u.statistic), 1), "p": round(float(u.pvalue), 4)})
        r1["extraversion_median_split"] = sp
    else:
        r1["extraversion_median_split"] = {"p": None, "why": "fewer than 6 people with a TIPI score"}
    # within a person
    r1["within"] = {"interest": paired_rates(stops, "interest"), "fatigue": paired_rates(stops, "fatigue"),
                    "fatigue_by_stop_rmcorr": rmcorr([s["participant_id"] for s in stops], [float(s["stop_no"]) for s in stops], [s["fatigue"] for s in stops])}
    ok = [s for s in stops if s["interest_c"] is not None and s["fatigue_c"] is not None]

    def fit():
        X = np.array([[s["interest_c"], s["fatigue_c"], s["stop_no"] - (n_stops_max + 1) / 2] for s in ok])
        if len({s["participant_id"] for s in ok}) < 8:
            raise ValueError("fewer than 8 people")
        return logit_cluster(X, np.array([s["label_B"] for s in ok], float), np.array([s["participant_id"] for s in ok]),
                             ["interest_c", "fatigue_c", "stop_no_c"])
    r1["within"]["logistic"] = safe(fit)
    R["rq1"] = r1

    # ---- RQ3
    pid_s = [s["participant_id"] for s in stops]
    wpt_person = []
    for p in P:
        w, n = sum(s["st_user_words"] or 0 for s in by_p[p]), sum(s["st_user_turns"] or 0 for s in by_p[p])
        wpt_person.append(w / n if n else None)
    r3 = {"words_per_turn": {"per_person": desc(wpt_person), "vs_extraversion": spearman(wpt_person, ext),
                             "per_stop_vs_choice": rmcorr(pid_s, [s["st_words_per_turn"] for s in stops], [float(s["label_B"]) for s in stops])},
          "talk_volume": {"st_user_words_vs_fatigue": rmcorr(pid_s, [s["st_user_words"] for s in stops], [s["fatigue"] for s in stops]),
                          "st_user_words_vs_stop_no": rmcorr(pid_s, [s["st_user_words"] for s in stops], [float(s["stop_no"]) for s in stops])},
          "qa": {"qa_seconds": desc([s["qa_s"] for s in stops], 1),
                 "qa_user_turns_vs_interest": rmcorr(pid_s, [s["qa_user_turns"] for s in stops], [s["interest"] for s in stops]),
                 "qa_seconds_vs_interest": rmcorr(pid_s, [s["qa_s"] for s in stops], [s["interest"] for s in stops]),
                 "qa_seconds_A": desc([s["qa_s"] for s in stops if s["label"] == "A"], 1),
                 "qa_seconds_B": desc([s["qa_s"] for s in stops if s["label"] == "B"], 1)}}
    voice = [l for l in lat if l["input"] == "voice" and l["segment"] in ("smalltalk", "qa") and l["latency_s"] != ""]
    vstops = [s for s in stops if s["st_latency_median_s"] is not None]   # voice and text (text: reading time taken out, latency_adj_s); used within person only
    r3["latency"] = {"voice_turns_measured": len(voice), "seconds": desc([float(l["latency_s"]) for l in voice]),
                     "interrupted_turns": sum(l["interrupted"] == "1" for l in lat if l["input"] == "voice"),
                     "stop_median_vs_fatigue": rmcorr([s["participant_id"] for s in vstops], [s["st_latency_median_s"] for s in vstops], [s["fatigue"] for s in vstops]),
                     "stop_median_vs_choice": rmcorr([s["participant_id"] for s in vstops], [s["st_latency_median_s"] for s in vstops], [float(s["label_B"]) for s in vstops])}
    if labels:
        key = lambda l: (l["episode_id"], l["stop_key"])
        q = {}
        for l in labels:
            if l["role"] == "user" and l["segment"] in ("smalltalk", "qa"):
                d = q.setdefault(key(l), {"st_n": 0, "st_q": 0, "st_clar": 0, "qa_content": 0, "all_n": 0, "all_q": 0})
                isq = l["is_question"] == "1" and l["q_type"] in ("content", "clarification")
                d["all_n"] += 1; d["all_q"] += int(isq and l["q_type"] == "content")
                if l["segment"] == "smalltalk":
                    d["st_n"] += 1; d["st_q"] += int(isq and l["q_type"] == "content"); d["st_clar"] += int(l["q_type"] == "clarification")
                elif l["q_type"] == "content" and l["is_question"] == "1":
                    d["qa_content"] += 1
        for s in stops:
            d = q.get((s["episode_id"], s["stop_key"]), {})
            s["q_rate"] = d["all_q"] / d["all_n"] if d.get("all_n") else None
            s["st_q_rate"] = d["st_q"] / d["st_n"] if d.get("st_n") else None
            s["qa_content_q"] = float(d.get("qa_content", 0)) if d else None
            s["st_q_n"] = float(d.get("st_q", 0)) if d else None
        uq = [l for l in labels if l["role"] == "user" and l["segment"] in ("smalltalk", "qa")]
        r3["questions"] = {"user_lines": len(uq),
                           "content_questions": sum(l["is_question"] == "1" and l["q_type"] == "content" for l in uq),
                           "clarification_questions": sum(l["q_type"] == "clarification" for l in uq),
                           "proceed_questions": sum(l["q_type"] == "proceed" for l in uq),
                           "people_who_asked_a_content_question": prop(len({l["participant_id"] for l in uq if l["is_question"] == "1" and l["q_type"] == "content"}), len(P)),
                           "question_rate_per_stop": desc([s["q_rate"] for s in stops], 3),
                           "question_rate_vs_interest": rmcorr(pid_s, [s["q_rate"] for s in stops], [s["interest"] for s in stops]),
                           "smalltalk_question_rate_vs_interest": rmcorr(pid_s, [s["st_q_rate"] for s in stops], [s["interest"] for s in stops]),
                           "qa_content_questions_vs_interest": rmcorr(pid_s, [s["qa_content_q"] for s in stops], [s["interest"] for s in stops]),
                           "question_rate_vs_choice": rmcorr(pid_s, [s["q_rate"] for s in stops], [float(s["label_B"]) for s in stops])}
        rq = [l for l in labels if l["role"] == "robot" and l["asks_question"] == "1" and l["segment"] == "smalltalk"]
        ans = lambda l: l["response"] == "answered"
        per = {}
        for l in rq:
            per.setdefault(l["participant_id"], []).append(ans(l))
        r3["response_to_robot_questions"] = {
            "robot_questions": len(rq), "answered": prop(sum(ans(l) for l in rq), len(rq)),
            "minimal": prop(sum(l["response"] == "minimal" for l in rq), len(rq)),
            "ignored_or_no_reply": prop(sum(l["response"] in ("ignored", "no_reply") for l in rq), len(rq)),
            "people_who_answered_at_least_one": prop(sum(any(v) for v in per.values()), len(P)),
            "answer_rate_per_person": desc([float(np.mean(v)) for v in per.values()], 3),
            "first_robot_question_answered": prop(sum(v[0] for v in per.values()), len(per))}
        agree = data / "labels" / "agreement.json"
        r3["label_check"] = json.loads(agree.read_text(encoding="utf-8")) if agree.exists() else {"done": False, "why": "human check not done yet (label_turns.py --sample, then --agreement)"}
    else:
        r3["questions"] = {"value": None, "why": "turn_labels.csv not found: run analysis/label_turns.py"}
    # signal x factor: what each walking-talk signal goes with (between people: extraversion; within a person: interest, tiredness)
    stop_s = [s["stop_key"] for s in stops]
    per_person = lambda col: [float(np.mean(v)) if (v := [s[col] for s in by_p[p] if s.get(col) is not None]) else None for p in P]
    sig = {"words_per_turn": ("st_words_per_turn", wpt_person), "walk_words": ("st_user_words", per_person("st_user_words"))}
    if labels:
        sig["walk_questions"] = ("st_q_n", per_person("st_q_n"))
    r3["signal_by_factor"] = {
        k: {"extraversion": spearman(pp, ext),
            **{f: {"within": rmcorr(pid_s, [s.get(col) for s in stops], [s[f] for s in stops]),
                   "stop_removed": rmcorr_stop(pid_s, stop_s, [s.get(col) for s in stops], [s[f] for s in stops])} for f in ("interest", "fatigue")}}
        for k, (col, pp) in sig.items()}
    r3["walk_words_by_stop"] = [{"stop_no": k, "stop_key": next((s["stop_key"] for s in stops if s["stop_no"] == k), ""),
                                 **desc([s["st_user_words"] for s in stops if s["stop_no"] == k], 1)} for k in range(1, n_stops_max + 1)]
    if labels:
        r3["walk_words_to_qa_question"] = {
            "within": rmcorr(pid_s, [s["st_user_words"] for s in stops], [s.get("qa_content_q") for s in stops]),
            "stop_removed": rmcorr_stop(pid_s, stop_s, [s["st_user_words"] for s in stops], [s.get("qa_content_q") for s in stops])}
    R["rq3"] = r3

    # ---- RQ2 (from eval_models.py) and the live prediction log
    mj = data / "analysis" / "models.json"
    R["rq2"] = json.loads(mj.read_text(encoding="utf-8")) if mj.exists() else {"ready": False, "why": "run analysis/eval_models.py"}
    live = [s for s in stops if s["pred_correct"] is not None]
    R["live_prediction"] = {"stops_with_prediction": len(live), "accuracy": prop(sum(s["pred_correct"] for s in live), len(live)),
                            "note": "prediction made during the session by the model on the server (trained before this data)"}
    return R, {"S": S, "stops": stops, "by_p": by_p, "P": P, "sess": sess}


# ---------------------------------------------------------------- points for the dashboard's charts
def plot_data(D):
    P, by_p, sess = D["P"], D["by_p"], D["sess"]

    def centred(xcol, ycol):
        pts = []
        for p in P:
            rows = [(s[xcol], s.get(ycol)) for s in by_p[p] if s[xcol] is not None and s.get(ycol) is not None]
            if len(rows) >= 2:
                mx, my = np.mean([a for a, _ in rows]), np.mean([b for _, b in rows])
                pts += [[round(float(a - mx), 3), round(float(b - my), 3)] for a, b in rows]
        return pts
    wpt = []
    for p in P:
        w, n = sum(s["st_user_words"] or 0 for s in by_p[p]), sum(s["st_user_turns"] or 0 for s in by_p[p])
        e = num(sess[p]["extraversion"])
        if n and e is not None:
            wpt.append([e, round(w / n, 2), p])
    return {"choice_map": [{"participant_id": p, "prop_B": round(float(np.mean([s["label_B"] for s in by_p[p]])), 3),
                            "labels": {str(s["stop_no"]): s["label"] for s in by_p[p]},
                            "interest": {str(s["stop_no"]): s["interest"] for s in by_p[p]},
                            "fatigue": {str(s["stop_no"]): s["fatigue"] for s in by_p[p]}} for p in P],
            "words_vs_extraversion": wpt,
            "question_rate_vs_interest": centred("interest", "q_rate"),
            "latency_vs_fatigue": centred("fatigue", "st_latency_median_s")}


# ---------------------------------------------------------------- figures
def figures(R, D, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "legend.frameon": False})
    made = []
    pv = lambda p: "p = n/a" if p is None else "p < .001" if p < 0.001 else f"p = {p:.3f}"
    P, by_p, stops, sess = D["P"], D["by_p"], D["stops"], D["sess"]
    r1 = R["rq1"]
    K = len(r1["by_stop"])
    if not P or not K:
        return made

    def save(fig, name):
        fig.savefig(out / name); plt.close(fig); made.append(name)

    def pct_axis(ax, lab="Stops where B (Social) was chosen"):
        ax.set_ylim(0, 1); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"]); ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)

    # 1 choice map
    order = sorted(P, key=lambda p: (np.mean([s["label_B"] for s in by_p[p]]), p))
    fig, ax = plt.subplots(figsize=(1.2 + 0.42 * K, 0.9 + 0.2 * len(P)))
    for i, p in enumerate(order):
        for s in by_p[p]:
            ax.add_patch(plt.Rectangle((s["stop_no"] - 0.46, i - 0.42), 0.92, 0.84, color=C_B if s["label_B"] else C_A, lw=0))
    ax.set_xlim(0.5, K + 0.5); ax.set_ylim(-0.6, len(P) - 0.4)
    ax.set_xticks(range(1, K + 1)); ax.set_yticks(range(len(P))); ax.set_yticklabels(order, fontsize=7)
    ax.set_xlabel("Stop"); ax.grid(False); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(f"Choice at every stop, one row per participant (n = {len(P)})")
    ax.legend(handles=[Patch(color=C_A, label="A  Functional"), Patch(color=C_B, label="B  Social")], loc="upper left",
              bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig_rq1_choice_map.png")

    # 2 by stop: B share, interest, tiredness (three panels, one x axis)
    xs = [b["stop_no"] for b in r1["by_stop"]]
    fig, axs = plt.subplots(3, 1, figsize=(5.2, 5.6), sharex=True)
    axs[0].bar(xs, [b["p"] or 0 for b in r1["by_stop"]], width=0.62, color=C_B)
    pct_axis(axs[0], "Chose B (Social)"); axs[0].axhline(0.5, color=AXIS, lw=0.8)
    for b in r1["by_stop"]:
        if b["p"] is not None: axs[0].text(b["stop_no"], b["p"] + 0.03, f"{b['p'] * 100:.0f}%", ha="center", fontsize=7.5, color=INK)
    axs[0].set_title("By stop: share choosing B, interest and tiredness")
    for ax, key, lab in ((axs[1], "interest_M", "Interest (1-7)"), (axs[2], "fatigue_M", "Tiredness (1-7)")):
        ys = [b[key] for b in r1["by_stop"]]
        ax.plot(xs, ys, color=INK2, lw=2, marker="o", ms=5, mfc="white", mew=1.6)
        ax.set_ylim(1, 7); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
        for x, yv in zip(xs, ys):
            if yv is not None: ax.text(x, yv + 0.35, f"{yv:.1f}", ha="center", fontsize=7.5, color=INK)
    axs[2].set_xticks(xs); axs[2].set_xlabel("Stop")
    save(fig, "fig_rq1_by_stop.png")

    # 3 minority-choice count
    mc = r1["minority_choice_count"]
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ks = [int(k) for k in mc]; vals = [mc[str(k)] / len(P) for k in ks]
    ax.bar(ks, vals, width=0.62, color=SERIES[0])
    for k, v in zip(ks, vals): ax.text(k, v + 0.015, f"{v * 100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(ks); ax.set_xlabel("Stops where the person chose their less frequent persona\n(0 = one persona at every stop)")
    ax.set_ylim(0, max(vals + [0.1]) * 1.2); ax.set_yticks([]); ax.set_ylabel("Participants"); ax.grid(False)
    ax.set_title(f"How often people left their usual persona (n = {len(P)})")
    save(fig, "fig_rq1_minority.png")

    # 4 three comparisons
    comps = []
    sp = r1.get("extraversion_median_split", {})
    if sp.get("high"): comps.append(("Extraversion", "above\nmedian", "at or below\nmedian", sp["high"]["p"], sp["low"]["p"], sp.get("p"), "between people"))
    for nm, lab in (("interest", "Interest"), ("fatigue", "Tiredness")):
        w = r1["within"][nm]
        if w["above_own_mean"]["n"] and w["below_own_mean"]["n"]:
            comps.append((lab, "above\nown mean", "below\nown mean", w["above_own_mean"]["p"], w["below_own_mean"]["p"], w.get("p"), "within a person"))
    if comps:
        fig, axs = plt.subplots(1, len(comps), figsize=(2.3 * len(comps) + 0.6, 3.2), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, (lab, l1, l2, a, b, p, kind) in zip(axs, comps):
            ax.bar([0, 1], [a, b], width=0.55, color=C_B)
            for x, v in ((0, a), (1, b)): ax.text(x, v + 0.03, f"{v * 100:.0f}%", ha="center", fontsize=8.5)
            ax.set_xticks([0, 1]); ax.set_xticklabels([l1, l2], fontsize=8); ax.set_xlim(-0.6, 1.6)
            ax.set_title(lab); ax.grid(axis="x", visible=False)
            ax.text(0.5, -0.3, f"{kind}\n" + ("p = n/a" if p is None else ("p < .001" if p < 0.001 else f"p = {p:.3f}")),
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
        pct_axis(axs[0], "Stops where B (Social) was chosen")
        for ax in axs[1:]: ax.set_ylabel("")
        save(fig, "fig_rq1_why.png")

    # 5 fixed policies
    fp = r1["fixed_policy_mismatch"]
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    names = [("mismatch_always_A", "Always A"), ("mismatch_always_B", "Always B"), ("mismatch_modal", "Each person's\nmost frequent persona")]
    vals = [1 - (fp[k].get("M") or 0) for k, _ in names]             # accuracy = 1 - share of stops where the fixed persona differs
    ax.barh(range(3), vals, height=0.55, color=SERIES[0])
    for i, v in enumerate(vals): ax.text(v + 0.012, i, f"{v * 100:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in names]); ax.invert_yaxis()
    ax.set_xlim(0, max(vals + [0.1]) * 1.25); ax.set_xticks([]); ax.grid(False)
    ax.set_title("Accuracy of a fixed persona (stops where it matches the choice)")
    save(fig, "fig_rq1_fixed_policy.png")

    # 6, 7 models
    m = R.get("rq2", {})
    if m.get("ready"):
        order = m["order"]
        fig, ax = plt.subplots(figsize=(1.0 + 1.05 * len(order), 3.4))
        w = 0.36
        for j, (key, lab, col) in enumerate((("all", f"All stops (n = {m['n_stops']})", SERIES[0]),
                                             ("changed", f"Changed stops (n = {m['n_changed_stops']})", SERIES[1]))):
            vals = [m["models"][k][key].get("accuracy") or 0 for k in order]
            xs2 = np.arange(len(order)) + (j - 0.5) * (w + 0.03)
            ax.bar(xs2, vals, width=w, color=col, label=lab)
            for k, x, v in zip(order, xs2, vals):
                ci = m["models"][k][key].get("ci95")
                if ci: ax.plot([x, x], ci, color=INK, lw=0.9)
                ax.text(x, (ci[1] if ci else v) + 0.02, f"{v * 100:.0f}", ha="center", fontsize=7.5)
        ax.axhline(0.5, color=AXIS, lw=0.8)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([MODEL_NAMES.get(k, k).replace(" ", "\n", 1) for k in order], fontsize=8)
        pct_axis(ax, "Accuracy (leave one participant out)"); ax.legend(loc="upper left", fontsize=8, ncol=2, bbox_to_anchor=(0, 1.0))
        ax.set_ylim(0, 1.12); ax.set_title("Predicting the choice before it is made")
        save(fig, "fig_rq2_accuracy.png")

        show = [k for k in order if k in ("majority", "zero-shot", "zero-shot-claude", "ours", "ours+")]
        fig, ax = plt.subplots(figsize=(5.4, 3.2))
        for j, k in enumerate(show):
            ys = [m["models"][k]["by_stop"].get(str(x)) for x in range(1, K + 1)]
            ax.plot(range(1, K + 1), ys, color=SERIES[j], lw=2, marker="o", ms=4.5, label=MODEL_NAMES.get(k, k))
        ax.set_xticks(range(1, K + 1)); ax.set_xlabel("Stop"); pct_axis(ax, "Accuracy"); ax.axhline(0.5, color=AXIS, lw=0.8)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(show), fontsize=8)
        ax.set_title("Accuracy by stop")
        save(fig, "fig_rq2_by_stop.png")

    # 8 signals: three scatter panels
    panels = []
    wpt = [(num(sess[p]["extraversion"]), (sum(s["st_user_words"] or 0 for s in by_p[p]) / max(1, sum(s["st_user_turns"] or 0 for s in by_p[p])))) for p in P]
    r = R["rq3"]["words_per_turn"]["vs_extraversion"]
    panels.append(("Words per turn and extraversion", "Extraversion (TIPI, 1-7)", "Words per visitor turn", [w for w in wpt if w[0] is not None],
                   "one point per person\n" + (f"Spearman rho = {r['rho']}, {pv(r['p'])}" if r.get("rho") is not None else "rho = n/a")))

    def centred(xcol, ycol):
        pts = []
        for p in P:
            rows = [(s[xcol], s.get(ycol)) for s in by_p[p] if s[xcol] is not None and s.get(ycol) is not None]
            if len(rows) >= 2:
                mx, my = np.mean([a for a, _ in rows]), np.mean([b for _, b in rows])
                pts += [(a - mx, b - my) for a, b in rows]
        return pts
    q = R["rq3"].get("questions", {}).get("question_rate_vs_interest")
    if q:
        panels.append(("Questions and interest", "Interest, relative to own mean", "Question rate, relative to own mean", centred("interest", "q_rate"),
                       "one point per stop\n" + (f"within-person r = {q['r']}, {pv(q['p'])}" if q.get("r") is not None else "r = n/a")))
    l = R["rq3"]["latency"]["stop_median_vs_fatigue"]
    if l.get("n_rows"):
        panels.append(("Response latency and tiredness", "Tiredness, relative to own mean", "Median latency (s), relative to own mean",
                       centred("fatigue", "st_latency_median_s"),
                       "one point per stop, voice only\n" + (f"within-person r = {l['r']}, {pv(l['p'])}" if l.get("r") is not None else "r = n/a")))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.4))
    rng = np.random.default_rng(0)
    for ax, (title, xl, yl, pts, note) in zip(np.atleast_1d(axs), panels):
        if pts:
            x = np.array([a for a, _ in pts], float); yv = np.array([b for _, b in pts], float)
            ax.scatter(x + rng.uniform(-0.08, 0.08, len(x)), yv, s=16, color=SERIES[0], alpha=0.55, lw=0)
            if len(x) > 2 and np.std(x) > 0:
                b1, b0 = np.polyfit(x, yv, 1); xx = np.array([x.min(), x.max()]); ax.plot(xx, b0 + b1 * xx, color=INK, lw=1.2)
        ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.text(0.5, -0.27, note, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_rq3_signals.png")

    # 8b walking talk -> Q&A engagement at the stop ahead
    eng = R["rq2"].get("engagement") or {}
    if eng.get("ready"):
        key = "qa_content_questions" if "qa_content_questions" in eng["outcomes"] else "qa_user_turns"
        o = eng["outcomes"][key]; ylab = "Content questions in the Q&A" if key == "qa_content_questions" else "Visitor turns in the Q&A"
        sp = o.get("by_own_mean") or {}
        if key == "qa_content_questions" and sp.get("diff") is not None:
            fig, ax = plt.subplots(figsize=(3.8, 3.5))
            cells = [sp["above"], sp["at_or_below"]]
            ax.bar([0, 1], [c["p"] for c in cells], width=0.5, color=[SERIES[0], AXIS])
            for i, c in enumerate(cells):
                if c.get("ci95"): ax.plot([i, i], c["ci95"], color=INK, lw=1.2)
                ax.text(i, (c["ci95"][1] if c.get("ci95") else c["p"]) + 0.02, f"{c['p'] * 100:.0f}%\n({c['k']}/{c['n']})", ha="center", va="bottom", fontsize=8)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["More words than\nown mean", "Own mean\nor fewer"])
            ax.set_ylim(0, max(0.6, max((c.get("ci95") or [0, c["p"]])[1] for c in cells) + 0.15))
            ax.set_ylabel("Stops with a content question in the Q&A"); ax.set_title("Walking talk and questions at the stop")
            ax.text(0.5, -0.24, f"difference {sp['diff'] * 100:.0f} points, {pv(sp['p_perm'])} (stops shuffled inside each person)",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
            fig.tight_layout()
            save(fig, "fig_rq3_engagement.png")
        elif o.get("predictors"):
            fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5))
            rng = np.random.default_rng(0)
            for ax, pk, pts, xl, title in ((axs[0], "walk_words", o.get("points_words"), "Words said on the walk to the stop", "Amount of walking talk"),
                                           (axs[1], "latest_walk", o.get("points"), "Predicted from the walking-talk embedding", "Content of walking talk")):
                v = o["predictors"].get(pk) or {}
                if pts:
                    x = np.array([a[0] for a in pts], float); yv = np.array([a[1] for a in pts], float)
                    ax.scatter(x, yv + rng.uniform(-0.12, 0.12, len(x)), s=16, color=SERIES[0], alpha=0.55, lw=0)
                    if np.std(x) > 0:
                        b1, b0 = np.polyfit(x, yv, 1); xx = np.array([x.min(), x.max()]); ax.plot(xx, b0 + b1 * xx, color=INK, lw=1.2)
                ax.set_title(title); ax.set_xlabel(xl); ax.set_ylabel(ylab)
                note = (f"rho = {v.get('rho')}, {pv(v.get('p_perm', v.get('p')))}" + (" (permutation)" if "p_perm" in v else "") +
                        f"\nwithin person r = {v.get('within_r')}, {pv(v.get('within_p'))}")
                ax.text(0.5, -0.27, "one point per stop\n" + note, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
            fig.tight_layout()
            save(fig, "fig_rq3_engagement.png")

    # 9 time
    t = R["time_minutes"]
    parts = [("before_tour", "Before the tour"), ("tour", "Tour"), ("post_survey", "Post-survey")]
    vals = [t[k].get("M") or 0 for k, _ in parts]
    fig, ax = plt.subplots(figsize=(5.4, 1.7))
    left = 0
    for j, ((k, lab), v) in enumerate(zip(parts, vals)):
        ax.barh([0], [v], left=left, height=0.5, color=SERIES[j], edgecolor="white", linewidth=2, label=f"{lab}  {v:.1f} min")
        left += v
    ax.set_yticks([]); ax.set_xlabel("Minutes (mean per session)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=3, fontsize=8)
    ax.set_title(f"Where the session time goes (total M = {t['total'].get('M')} min)")
    save(fig, "fig_time.png")
    return made


# ---------------------------------------------------------------- summary text
def summary(R, figs):
    f = lambda d, unit="": "n/a" if not d or d.get("n", 0) == 0 else f"M = {d['M']}{unit}, SD = {d['SD']}, Mdn = {d['Mdn']}, range {d['min']}-{d['max']} (n = {d['n']})"
    pr = lambda d: "n/a" if not d or not d.get("n") else f"{d['k']}/{d['n']} ({d['p'] * 100:.0f}%)"
    pv = lambda p: "p = n/a" if p is None else "p < .001" if p < 0.001 else f"p = {p:.3f}"
    rc = lambda d: f"r = {d['r']}, {pv(d['p'])} (df = {d['df']})" if d and d.get("r") is not None else "n/a (" + str((d or {}).get("why", "")) + ")"
    sr = lambda d: f"rho = {d['rho']}, {pv(d['p'])} (n = {d['n']})" if d and d.get("rho") is not None else "n/a"
    s, r1, r3, m = R["sample"], R["rq1"], R["rq3"], R["rq2"]
    L = [f"# Results summary", "", f"Computed {R['computed_at']} from `{R['data']}`.", "",
         "## Sample", "",
         f"- Sessions analysed: {s['analysed_sessions']} complete session(s), one per participant; not analysed because incomplete: {s['incomplete']} {s['incomplete_reasons'] or ''}",
         f"- Left out: {s['excluded_by_list']} by the exclusion list, {s['extra_sessions_same_person']} extra session(s) of a person already counted",
         f"- Input: {s['input']}; device: {s['device']}", f"- Age: {f(s['age'])}; gender: {s['gender']}",
         f"- Session length (min): {f(R['time_minutes']['total'])}; tour only: {f(R['time_minutes']['tour'])}",
         f"- Visitor turns per session: {f(R['talk']['user_turns_per_session'])}; words: {f(R['talk']['user_words_per_session'])}", "",
         "## RQ1. Does the preference differ between people and within a person?", "",
         f"- B (Social) chosen at {pr(r1['B_overall'])} of stops; per person: {f(r1['prop_B_per_person'])}",
         f"- Pattern: all A {r1['pattern']['all_A']}, mixed {r1['pattern']['mixed']}, all B {r1['pattern']['all_B']} of {r1['pattern']['n']}",
         f"- Switches per person: {f(r1['switches_per_person'])}",
         f"- By stop, share choosing B: " + ", ".join(f"{b['stop_no']}: {b['p'] * 100:.0f}%" for b in r1["by_stop"] if b["p"] is not None),
         f"- Between-person share of the variance in the choice, ICC(1) = {r1['icc_choice'].get('icc')}, 95% interval {r1['icc_choice'].get('ci95')}",
         f"- B rate and extraversion: {sr(r1['between']['extraversion'])}; and stated guide preference: {sr(r1['between']['guide_preference'])}",
         f"- Interest above vs below own mean: {pr(r1['within']['interest']['above_own_mean'])} vs {pr(r1['within']['interest']['below_own_mean'])}, {pv(r1['within']['interest'].get('p'))}",
         f"- Tiredness above vs below own mean: {pr(r1['within']['fatigue']['above_own_mean'])} vs {pr(r1['within']['fatigue']['below_own_mean'])}, {pv(r1['within']['fatigue'].get('p'))}",
         f"- Tiredness along the tour: {rc(r1['within']['fatigue_by_stop_rmcorr'])}"]
    lg = r1["within"]["logistic"]
    if lg.get("coef"):
        L.append("- Logistic regression (clustered SE): " + "; ".join(f"{k}: OR = {v['odds_ratio']}, {pv(v['p'])}" for k, v in lg["coef"].items() if k != "intercept"))
    fp = r1["fixed_policy_mismatch"]
    acc = lambda k: None if fp[k].get("M") is None else round(1 - fp[k]["M"], 3)
    L += [f"- Accuracy of a fixed persona (share of stops where it matches the choice, mean over people): always A {acc('mismatch_always_A')}, always B {acc('mismatch_always_B')}, "
          f"each person's most frequent persona {acc('mismatch_modal')}; "
          f"the per-person fixed persona is wrong at least once for {pr(r1['people_modal_policy_wrong_at_least_once'])} of participants", "",
          "## RQ2. Can the choice be predicted from the small talk?", "",
          "Text input of every model: walking talk only (what the visitor said before the tour and while walking). "
          "This includes the reply to the robot's last line once the walk video has ended (the choice opens only after it). The Q&A at the stop is not an input.", ""]
    if m.get("ready"):
        L += ["| model | all stops | 95% interval | changed stops | balanced acc. | macro F1 |", "|---|---|---|---|---|---|"]
        L += [f"| {MODEL_NAMES.get(k, k)} | {v['all'].get('accuracy')} | {v['all'].get('ci95')} | {v['changed'].get('accuracy')} | {v['all'].get('balanced_accuracy')} | {v['all'].get('macro_f1')} |"
              for k, v in ((k, m["models"][k]) for k in m["order"])]
        L += ["", f"{m['n_participants']} participants, {m['n_stops']} stops, {m['n_changed_stops']} changed. Ours+ weight chosen per fold: {m['alpha_chosen_per_fold']}."]
        if m.get("claude_zero_shot"):
            L.append(f"Claude zero-shot: {m['claude_zero_shot']['model']}, {m['claude_zero_shot']['answered']} stop(s) answered; made outside the pipeline "
                     "(all items in one shuffled file, one run), so not the same condition as a per-item API call.")
    else:
        L.append(f"Not computed: {m.get('why')}")
    lp = R["live_prediction"]
    L += [f"- Prediction logged during the sessions: {pr(lp['accuracy'])} correct, {lp['stops_with_prediction']} stop(s) with a prediction ({lp['note']})", "",
          "## RQ3. What in the small talk carries the signal?", "",
          f"- Words per visitor turn: {f(r3['words_per_turn']['per_person'])}; with extraversion: {sr(r3['words_per_turn']['vs_extraversion'])}"]
    q = r3.get("questions", {})
    if q.get("user_lines"):
        L += [f"- Visitor lines {q['user_lines']}: content questions {q['content_questions']}, clarification {q['clarification_questions']}; "
              f"people who asked at least one content question {pr(q['people_who_asked_a_content_question'])}",
              f"- Question rate and interest (within person): {rc(q['question_rate_vs_interest'])}"]
        a = r3["response_to_robot_questions"]
        L += [f"- Robot small-talk questions {a['robot_questions']}: answered {pr(a['answered'])}, minimal {pr(a['minimal'])}, ignored or no reply {pr(a['ignored_or_no_reply'])}; "
              f"people who answered at least one {pr(a['people_who_answered_at_least_one'])}; first question answered {pr(a['first_robot_question_answered'])}",
              f"- Label check against a human coder: {r3['label_check']}"]
    else:
        L.append(f"- Questions: {q.get('why')}")
    eng = m.get("engagement") or {}
    L += ["", "### Does the walking talk predict taking part in the Q&A at the stop ahead?", ""]
    if eng.get("ready"):
        names = {"qa_content_questions": "content questions in the Q&A", "qa_user_turns": "visitor turns in the Q&A"}
        pred = {"walk_words": "words said on the walk", "latest_walk": "embedding of the talk on this walk (ridge, leave one participant out)",
                "walk_so_far": "embedding of all walking talk so far (ridge, leave one participant out)"}
        for k, o in eng["outcomes"].items():
            L.append(f"- Outcome: {names.get(k, k)} per stop, M = {o['M']}, SD = {o['SD']}, max = {o['max']:.0f}; none at {o['stops_with_none']} of {eng['n_stops']} stops")
            for f_, v in (o.get("predictors") or {}).items():
                p = v.get("p_perm", v.get("p"))
                L.append(f"  - {pred.get(f_, f_)}: rho = {v.get('rho')}" + (f", 95% interval {v['ci95']}" if v.get("ci95") else "") +
                         f", {pv(p)}" + (" (permutation)" if "p_perm" in v else "") +
                         f"; within person r = {v.get('within_r')}, {pv(v.get('within_p'))} (df = {v.get('within_df')})")
        if eng.get("label_model"):
            L.append(f"- Questions were coded by: {', '.join(eng['label_model'])}")
        if eng.get("why_no_questions"):
            L.append(f"- Content questions not available: {eng['why_no_questions']}")
        if q.get("qa_content_questions_vs_interest"):
            L.append(f"- Content questions in the Q&A and the interest rating (within person): {rc(q['qa_content_questions_vs_interest'])}")
        sp = ((eng["outcomes"].get("qa_content_questions") or {}).get("by_own_mean")) or {}
        if sp.get("diff") is not None:
            L.append(f"- Stops with a content question: {pr(sp['above'])} after a walk with more words than the person's own mean, "
                     f"{pr(sp['at_or_below'])} otherwise; difference {sp['diff']}, 95% interval {sp['ci95']}, {pv(sp['p_perm'])} "
                     f"(stops shuffled inside each person); the count differs across stops for {sp['people_whose_outcome_varies']} of {sp['n_people']} people")
        wq = r3.get("walk_words_to_qa_question")
        if wq:
            L.append(f"- Words on the walk and content questions at the stop: within person {rc(wq['within'])}; with the stop means removed {rc(wq['stop_removed'])}")
    else:
        L.append(f"- Not computed: {eng.get('why', 'run analysis/eval_models.py')}")
    sf = r3.get("signal_by_factor") or {}
    if sf:
        L += ["", "### What each walking-talk signal goes with", "",
              "Between people: Spearman rho. Within a person: r with the person's mean removed; second value with the stop means removed as well.", ""]
        for k, v in sf.items():
            e = v["extraversion"]
            L.append(f"- {k}: extraversion rho = {e.get('rho')}, {pv(e.get('p'))} (n = {e.get('n')}); "
                     f"interest {rc(v['interest']['within'])} / {rc(v['interest']['stop_removed'])}; "
                     f"tiredness {rc(v['fatigue']['within'])} / {rc(v['fatigue']['stop_removed'])}")
        L.append("- Mean words on the walk by stop: " + ", ".join(f"{w['stop_no']} {w.get('M')}" for w in r3.get("walk_words_by_stop") or []))
    ta = m.get("by_talk_amount")
    if ta:
        L += ["", "### Accuracy by how much the person talked", "",
              f"People split at the median of their total walking words ({ta['median_total_words']:.0f}).", ""]
        for g, nm in (("more", "talked more"), ("less", "talked less")):
            L.append(f"- {nm} ({ta[g]['n_people']} people, {ta[g]['n_stops']} stops): " +
                     ", ".join(f"{MODEL_NAMES.get(k, k)} {a}" for k, a in ta[g]["accuracy"].items()))
    L.append("")
    la = r3["latency"]
    L += [f"- Response latency (voice, s): {f(la['seconds'])}; with tiredness (within person): {rc(la['stop_median_vs_fatigue'])}",
          f"- Q&A after the choice (s): {f(r3['qa']['qa_seconds'], '')}; Q&A turns and interest: {rc(r3['qa']['qa_user_turns_vs_interest'])}", "",
          "## Figures", ""] + [f"- {x}" for x in figs]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "remote"))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    if not (data / "tables" / "sessions.csv").exists():
        print(f"No tables in {data / 'tables'}: run build_tables.py first.")
        return 1
    out = data / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    R, D = compute(data)
    figs = [] if a.no_figures else figures(R, D, out)
    R["figures"] = figs
    R["plot"] = plot_data(D)
    tmp = out / "results.json.part"
    tmp.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out / "results.json")
    (out / "summary.md").write_text(summary(R, figs), encoding="utf-8")
    print(f"{R['sample']['analysed_sessions']} session(s) analysed; {len(figs)} figure(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
