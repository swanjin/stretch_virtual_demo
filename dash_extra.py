"""Numbers for three dashboard tabs, read straight from the session files (no pipeline step):

  time       where each session's minutes went (stages), and the seconds of every step at every stop
  usage      tokens and cost per session: voice replies (event log), transcription (talk time), and the
             server's own OpenAI calls (raw log, route "usage")
  presurvey  who the participants are (age, gender, robot experience, two 1-7 items, Big Five)

Participant IDs only, never names. A session counts when it has a participant ID; in a set made only of
test sessions (all_as_people) every session counts and gets a T-xxxxxx ID.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

# USD per 1M tokens (OpenAI pricing page, read 2026-12-11). Realtime: separate audio and text rates.
PRICE_DATE = "2026-12-11"
REALTIME = {
    "gpt-realtime-2.1-mini": {"in_audio": 10.0, "cached_audio": 0.30, "out_audio": 20.0, "in_text": 0.60, "cached_text": 0.06, "out_text": 2.40},
    "gpt-realtime-2.1": {"in_audio": 32.0, "cached_audio": 0.40, "out_audio": 64.0, "in_text": 4.0, "cached_text": 0.40, "out_text": 24.0},
    "gpt-realtime-2": {"in_audio": 32.0, "cached_audio": 0.40, "out_audio": 64.0, "in_text": 4.0, "cached_text": 0.40, "out_text": 24.0},
}
CHAT = {   # input, cached input, output
    "gpt-4o-mini": (0.15, 0.075, 0.60), "gpt-5.1": (1.25, 0.125, 10.0), "gpt-5.5": (5.0, 0.50, 30.0),
    "gpt-5.4": (2.5, 0.25, 15.0), "gpt-5.4-mini": (0.75, 0.075, 4.5), "gpt-5.4-nano": (0.20, 0.02, 1.25),
}
TRANSCRIBE_PER_MIN = {"gpt-realtime-whisper": 0.017, "gpt-transcribe": 0.0045, "gpt-4o-mini-transcribe": 0.003}
SEARCH_CALL = 0.01            # web search tool, per call
DEFAULT_VOICE = "gpt-realtime-2.1-mini"   # sessions logged before the model name was recorded (builds v70-v92)
OUT_AUDIO_SHARE = 0.85        # share of a voice reply's output tokens billed as audio, when the log has no split
PLANNED_MIN = {"pre_survey": 3, "consent": 4, "practice": 3, "main": 20, "post_survey": 15}   # shown on the first screen
STAGES = [("pre_survey", "Pre-survey"), ("consent", "Consent form"), ("practice", "Practice session"),
          ("main", "Main tour"), ("post_survey", "Post-survey")]
STEPS = [("walk", "Walk"), ("wait", "After arrival"), ("rate", "Ratings"), ("choose", "Persona choice"),
         ("listen", "Description"), ("qa", "Q&A")]


def _desc(xs, d=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "M": round(statistics.fmean(xs), d), "SD": round(statistics.stdev(xs), d) if len(xs) > 1 else None,
            "min": round(min(xs), d), "max": round(max(xs), d)}


def _tour():
    t = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    practice = set(t.get("practice") or [])
    return t["sequence"], practice, {k: v.get("name", k) for k, v in t["stops"].items()}


def _episodes(data: Path, all_as_people: bool):
    out = []
    for f in sorted((data / "sessions").glob("web_episodes_*.json")) if (data / "sessions").exists() else []:
        try:
            ep = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        pid = ep.get("participant_id")
        if not pid:
            if not all_as_people:
                continue
            pid = "T-" + "".join(c for c in str(ep.get("episode_id", "")) if c.isalnum())[:6]
        ep["_pid"] = pid
        ep["_ep"] = str(ep.get("episode_id", ""))
        out.append(ep)
    out.sort(key=lambda e: ((e.get("log") or {}).get("started_at") or "", e["_ep"]))
    return out


def _client(ep):
    return (ep.get("log") or {}).get("client") or {}


def _base(ep):
    c = _client(ep)
    return {"participant_id": ep["_pid"], "episode": ep["_ep"][:8], "started_at": (ep.get("log") or {}).get("started_at") or "",
            "input": c.get("input") or "", "build": c.get("build") or "", "ab_order": ep.get("ab_order") or c.get("ab_order") or "standard",
            "complete": bool((ep.get("post_survey") or {}).get("completed"))}


# --------------------------------------------------------------------------- time
def _session_time(ep, seq, practice):
    ev = ep.get("events") or []
    scr = sorted([(e.get("t") or 0, str(e.get("screen") or "")) for e in ev if e.get("type") == "screen" and e.get("t")])
    if not scr:
        return None
    last = max([e.get("t") or 0 for e in ev] + [0])
    first = lambda pred: next((t for t, k in scr if pred(k)), None)
    main_stops = [s for s in seq if s not in practice]
    t_intro = first(lambda k: k.startswith("introGate"))
    t_consent = first(lambda k: k.startswith("consentGate"))
    t_setup = first(lambda k: k.startswith("startGate"))
    t_main = first(lambda k: k.startswith("tour:walking:") and k.split(":")[2] in main_stops) or first(lambda k: k == "startGate:gateStage2")
    t_post = first(lambda k: k.startswith("surveyGate"))
    t_end = first(lambda k: k.startswith("thanksGate"))
    t0 = t_intro or t_consent or t_setup or scr[0][0]
    mins = lambda a, b: round((b - a) / 60000, 2) if a and b and b >= a else None
    stages = {"pre_survey": mins(t_intro, t_consent or t_setup), "consent": mins(t_consent, t_setup),
              "practice": mins(t_setup, t_main), "main": mins(t_main, t_post), "post_survey": mins(t_post, t_end),
              "total": mins(t0, t_end or last)}

    # seconds of every step at every stop: each screen lasts until the next one
    label = {s.get("stop_name"): s.get("label") for s in ep.get("stops") or []}
    stops, boxed = {}, set()
    end_tour = t_post or last
    for i, (t, k) in enumerate(scr):
        if not k.startswith("tour:") or t >= end_tour:
            continue
        nxt = min(scr[i + 1][0] if i + 1 < len(scr) else end_tour, end_tour)
        p = k.split(":")
        if len(p) < 3:
            continue
        kind, stop = p[1], p[2]
        if stop not in seq:
            continue
        if kind == "walking":
            step = "walk"
        elif kind == "qa":
            step = "qa"
        elif kind == "arrival" and len(p) > 3 and p[3] == "ratings":
            step = "rate"
        elif kind == "arrival" and len(p) > 3 and p[3] == "persona-box":
            step = "choose"; boxed.add(stop)
        elif kind == "arrival":
            step = "listen" if stop in boxed else "wait"
        else:
            continue
        d = stops.setdefault(stop, {"stop": stop, "practice": stop in practice, "label": label.get(stop)})
        d[step] = round(d.get(step, 0) + (nxt - t) / 1000, 1)
    rows = [stops[s] for s in seq if s in stops]
    for r in rows:
        r["at_stop"] = round(sum(r.get(k, 0) for k in ("wait", "rate", "choose", "listen", "qa")), 1)
    return {**_base(ep), "stages": stages, "stops": rows}


def time_part(eps, seq, practice, names):
    sess = [s for s in (_session_time(e, seq, practice) for e in eps) if s]
    done = [s for s in sess if s["complete"]]
    stage = {k: _desc([s["stages"].get(k) for s in done]) for k, _ in STAGES}
    stage["total"] = _desc([s["stages"].get("total") for s in done])
    by_stop = []
    for stop in [s for s in seq if s not in practice]:
        rows = [r for s in done for r in s["stops"] if r["stop"] == stop]
        by_stop.append({"stop": stop, "name": names.get(stop, stop), "n": len(rows),
                        **{k: _desc([r.get(k) for r in rows]) for k, _ in STEPS}, "at_stop": _desc([r.get("at_stop") for r in rows])})
    by_label = {}
    for lab in ("A", "B"):
        rows = [r for s in done for r in s["stops"] if not r["practice"] and r.get("label") == lab]
        by_label[lab] = {"n": len(rows), "listen": _desc([r.get("listen") for r in rows]), "qa": _desc([r.get("qa") for r in rows])}
    return {"sessions": sess, "n_complete": len(done), "stages": stage, "planned": PLANNED_MIN, "by_stop": by_stop, "by_label": by_label,
            "stage_names": STAGES, "step_names": STEPS, "names": names}


# --------------------------------------------------------------------------- usage
def _raw_usage(data: Path, ep_id: str):
    f = data / "raw" / f"{ep_id}.jsonl"
    rows = []
    if f.exists():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"usage"' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("route") == "usage" and isinstance(r.get("body"), dict):
                rows.append(r["body"])
    return rows


def _split_usage(e, voice):
    """One reply's token counts with the output split (audio / text) and the cached split filled in.

    Builds v70-v93 logged only totals for these (out_tok, in_cached): the API's reply did not carry the fields the
    page read. Then the split is taken from the kept usage object (usage_raw, from v94) when it has one, and
    otherwise estimated: OUT_AUDIO_SHARE of the output is audio, and cached input is text first. The share comes
    from the one session whose cost was checked against the OpenAI usage page (2026-12-15, $0.21)."""
    e = dict(e)
    raw = e.get("usage_raw") if isinstance(e.get("usage_raw"), dict) else {}
    od = raw.get("output_token_details") or {}
    cd = (raw.get("input_token_details") or {}).get("cached_tokens_details") or {}
    out = int(e.get("out_tok") or 0)
    if e.get("out_audio") is None and e.get("out_text") is None:
        if od.get("audio_tokens") is not None or od.get("text_tokens") is not None:
            e["out_audio"], e["out_text"] = int(od.get("audio_tokens") or 0), int(od.get("text_tokens") or 0)
        elif out:
            e["out_audio"] = round(out * OUT_AUDIO_SHARE)
            e["out_text"] = out - e["out_audio"]
            voice["estimated"] = True
    cached = int(e.get("in_cached") or 0)
    if cached and e.get("cached_text") is None and e.get("cached_audio") is None:
        if cd.get("text_tokens") is not None or cd.get("audio_tokens") is not None:
            e["cached_text"], e["cached_audio"] = int(cd.get("text_tokens") or 0), int(cd.get("audio_tokens") or 0)
        else:
            e["cached_text"] = min(cached, int(e.get("in_text") or 0))
            e["cached_audio"] = min(cached - e["cached_text"], int(e.get("in_audio") or 0))
            voice["estimated"] = True
    return e


def _session_usage(ep, data: Path):
    ev = ep.get("events") or []
    sp = [e for e in ev if e.get("type") == "speech"]
    vs = next((e for e in sp if e.get("k") == "voice_session"), None)
    model = (vs or {}).get("model") or DEFAULT_VOICE
    transcribe = (vs or {}).get("transcribe") or "gpt-realtime-whisper"
    pr = REALTIME.get(model) or REALTIME[DEFAULT_VOICE]

    done = [e for e in sp if e.get("k") == "robot_response_done" and "in_tok" in e]
    voice = {"model": model, "model_recorded": bool(vs), "recorded": bool(done), "responses": len(done),
             "in_audio": 0, "in_text": 0, "cached_audio": 0, "cached_text": 0, "out_audio": 0, "out_text": 0, "cost": 0.0, "by_phase": {},
             "estimated": False}
    for e in done:
        e = _split_usage(e, voice)
        g = lambda k: int(e.get(k) or 0)
        cost = ((g("in_audio") - g("cached_audio")) * pr["in_audio"] + g("cached_audio") * pr["cached_audio"]
                + (g("in_text") - g("cached_text")) * pr["in_text"] + g("cached_text") * pr["cached_text"]
                + g("out_audio") * pr["out_audio"] + g("out_text") * pr["out_text"]) / 1e6
        for k in ("in_audio", "in_text", "cached_audio", "cached_text", "out_audio", "out_text"):
            voice[k] += g(k)
        voice["cost"] += cost
        ph = voice["by_phase"].setdefault(str(e.get("phase") or "?"), {"responses": 0, "in": 0, "out": 0, "cost": 0.0})
        ph["responses"] += 1; ph["in"] += g("in_tok"); ph["out"] += g("out_tok"); ph["cost"] += cost
    voice["cost"] = round(voice["cost"], 4)
    for ph in voice["by_phase"].values():
        ph["cost"] = round(ph["cost"], 4)

    talk_ms = sum(int(e.get("held") or 0) for e in sp if e.get("k") == "user_talk_end" and e.get("sent"))
    if not talk_ms:   # open microphone (no talk button): speech start/stop positions in the audio
        starts = [e.get("audio_ms") for e in sp if e.get("k") == "user_speech_start"]
        ends = [e.get("audio_ms") for e in sp if e.get("k") == "user_speech_end"]
        talk_ms = sum(max(0, (b or 0) - (a or 0)) for a, b in zip(starts, ends))
    minutes = talk_ms / 60000
    stt = {"model": transcribe, "minutes": round(minutes, 2), "cost": round(minutes * TRANSCRIBE_PER_MIN.get(transcribe, 0.017), 4),
           "turns": sum(1 for e in sp if e.get("k") in ("user_talk_end", "user_speech_end"))}

    server = {"recorded": False, "calls": 0, "input": 0, "cached": 0, "output": 0, "searches": 0, "cost": 0.0, "by": {}}
    for u in _raw_usage(data, ep["_ep"]):
        m = str(u.get("model") or "?")
        pi, pc, po = CHAT.get(m, (0.0, 0.0, 0.0))
        i, c, o, s = int(u.get("input") or 0), int(u.get("cached") or 0), int(u.get("output") or 0), int(u.get("searches") or 0)
        cost = ((i - c) * pi + c * pc + o * po) / 1e6 + s * SEARCH_CALL
        server["recorded"] = True
        for k, v in (("calls", 1), ("input", i), ("cached", c), ("output", o), ("searches", s)):
            server[k] += v
        server["cost"] += cost
        b = server["by"].setdefault(f"{u.get('path') or '?'} · {m}", {"calls": 0, "input": 0, "output": 0, "searches": 0, "cost": 0.0, "priced": m in CHAT})
        b["calls"] += 1; b["input"] += i; b["output"] += o; b["searches"] += s; b["cost"] += cost
    server["cost"] = round(server["cost"], 4)
    for b in server["by"].values():
        b["cost"] = round(b["cost"], 4)

    is_voice = (_client(ep).get("input") or "") != "text"
    total = (voice["cost"] if voice["recorded"] else 0) + (stt["cost"] if is_voice else 0) + server["cost"]
    full = (voice["recorded"] or not is_voice) and server["recorded"]
    return {**_base(ep), "voice": voice, "stt": stt, "server": server, "total": round(total, 4), "all_recorded": full, "is_voice": is_voice}


def usage_part(eps, data: Path):
    sess = [_session_usage(e, data) for e in eps]
    full = [s for s in sess if s["all_recorded"] and s["complete"]]
    return {"sessions": sess, "n_full": len(full), "cost_full": _desc([s["total"] for s in full], 3),
            "sum_recorded": round(sum(s["total"] for s in sess), 2),
            "prices": {"date": PRICE_DATE, "realtime": REALTIME, "chat": {k: {"input": v[0], "cached": v[1], "output": v[2]} for k, v in CHAT.items()},
                       "transcribe_per_min": TRANSCRIBE_PER_MIN, "search_call": SEARCH_CALL, "default_voice": DEFAULT_VOICE}}


# --------------------------------------------------------------------------- pre-survey
def presurvey_part(eps):
    latest = {}
    for e in eps:   # one per participant: the latest session with a finished pre-survey
        ps = e.get("pre_survey") or {}
        if ps.get("completed") or ps.get("age") is not None:
            latest[e["_pid"]] = e
    people = []
    for pid, e in sorted(latest.items()):
        ps = e.get("pre_survey") or {}
        b = ps.get("big5") or {}
        people.append({"participant_id": pid, "age": ps.get("age"), "gender": ps.get("gender") or "", "robot_experience": ps.get("robot_experience") or "",
                       "coda_familiarity": ps.get("coda_familiarity"), "guide_preference": ps.get("guide_preference"),
                       "big5": {k: b.get(k) for k in ("extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness")},
                       "ab_order": e.get("ab_order") or _client(e).get("ab_order") or "standard", "input": _client(e).get("input") or "",
                       "complete": bool((e.get("post_survey") or {}).get("completed"))})
    count = lambda key: {v: sum(1 for p in people if p[key] == v) for v in sorted({p[key] for p in people if p[key] not in ("", None)}, key=str)}
    scale = lambda key: [sum(1 for p in people if p[key] == v) for v in range(1, 8)]
    num = lambda xs: [x for x in xs if isinstance(x, (int, float))]
    return {"n": len(people), "people": people, "age": _desc(num([p["age"] for p in people])), "gender": count("gender"),
            "robot_experience": count("robot_experience"), "ab_order": count("ab_order"), "input": count("input"),
            "coda_familiarity": {"dist": scale("coda_familiarity"), **_desc(num([p["coda_familiarity"] for p in people]), 2),
                                 "ends": ["Never been there", "Know it very well"]},
            "guide_preference": {"dist": scale("guide_preference"), **_desc(num([p["guide_preference"] for p in people]), 2),
                                 "ends": ["Just the key facts", "Stories and conversation"]},
            "big5": {k: _desc(num([p["big5"].get(k) for p in people]), 2)
                     for k in ("extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness")}}


_CACHE = {}


def build(data: Path, all_as_people: bool = False):
    """Recomputed only when a session file or a raw log of this data set changed."""
    sig = tuple(sorted((p.name, p.stat().st_mtime_ns) for d in ("sessions", "raw") if (data / d).exists() for p in (data / d).iterdir()))
    key = (str(data), all_as_people)
    if _CACHE.get(key, (None,))[0] == sig:
        return _CACHE[key][1]
    seq, practice, names = _tour()
    eps = _episodes(data, all_as_people)
    out = {"time": time_part(eps, seq, practice, names), "usage": usage_part(eps, data), "presurvey": presurvey_part(eps)}
    _CACHE[key] = (sig, out)
    return out
