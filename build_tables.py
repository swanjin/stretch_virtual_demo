"""Turn the downloaded session files into analysis tables (CSV) and a codebook.

    python build_tables.py                    (reads data/remote, writes data/remote/tables)
    python build_tables.py --data data        (the local data folder)
    python build_tables.py --all              (also test sessions: names starting with zz, no ID; they get T-xxxxxx)

Tables (one CSV each, UTF-8 with BOM so Excel opens them):
    sessions.csv   one row per session       who, when, device, completeness, survey answers that are numbers
    stops.csv      one row per session x main-tour stop   choice, ratings, prediction, times, talk measures
    turns.csv      one row per chat line     who said what, when, at which stop and in which segment
    latency.csv    one row per visitor turn  time from the end of the robot's turn to the start of the visitor's
    events.csv     one row per logged event  screens, clicks, speech timing, walk, errors
    survey.csv     one row per session x post-survey question   typed answer, transcript of the spoken answer
    codebook.csv / CODEBOOK.md   every column of every table

No table holds a name or an e-mail address. People are identified by participant_id only; the
name <-> ID table stays in <data>/participants/registry.json. Free text (turns.text, survey answers)
is what the participant said or typed and can itself contain personal details.
The practice stop is left out of stops.csv; its chat lines are in turns.csv with segment "practice".
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- codebook (single source for the columns)
C = {
 "sessions": [
  ("participant_id", "text", "P001, P002, ... (T-xxxxxx = test session, only with --all)"),
  ("episode_id", "text", "ID of the browser session; the session file is sessions/web_episodes_<episode_id>.json"),
  ("use", "0/1", "1 = the session of this participant to analyse (complete first, then most stops, then latest); 0 = another session of the same person"),
  ("excluded", "0/1", "1 = listed in data/sessions_exclude.txt (by participant ID, episode ID or pattern)"),
  ("complete", "0/1", "1 = consent, pre-survey with 10 TIPI items, 8 choices with both ratings, finished post-survey, logs present"),
  ("missing", "text", "what is missing when complete = 0"),
  ("input", "text", "voice or text"),
  ("build", "text", "version of the page (app.js BUILD)"),
  ("device", "text", "phone / tablet / desktop, from the browser's user agent and screen width"),
  ("started_at", "UTC time", "first log entry of the session"),
  ("ended_at", "UTC time", "last log entry of the session"),
  ("total_s", "seconds", "ended_at - started_at"),
  ("pre_s", "seconds", "time on the screens before the tour (study overview, pre-survey, consent, instructions)"),
  ("tour_s", "seconds", "time on the tour screens, practice stop included"),
  ("post_s", "seconds", "time on the post-survey screens"),
  ("hidden_s", "seconds", "time the page was in the background (tab or app switched)"),
  ("n_hidden", "count", "times the page went to the background"),
  ("n_errors", "count", "JavaScript errors logged on the page"),
  ("consent", "0/1", "a signed consent PDF exists for this session"),
  ("age", "number", "pre-survey"), ("gender", "text", "pre-survey"),
  ("robot_experience", "text", "pre-survey: talked with a physical robot in person (Yes/No)"),
  ("coda_familiarity", "1-7", "pre-survey: familiarity with the floor (1 never been there, 7 know it very well)"),
  ("guide_preference", "1-7", "pre-survey: preferred guide style (1 just the key facts, 7 stories and conversation)"),
  *[(f"tipi{i}", "1-7", f"TIPI item {i} as answered (not reversed)") for i in range(1, 11)],
  ("extraversion", "1-7", "TIPI: (item1 + reversed item6) / 2"),
  ("agreeableness", "1-7", "TIPI: (reversed item2 + item7) / 2"),
  ("conscientiousness", "1-7", "TIPI: (item3 + reversed item8) / 2"),
  ("emotional_stability", "1-7", "TIPI: (reversed item4 + item9) / 2"),
  ("openness", "1-7", "TIPI: (item5 + reversed item10) / 2"),
  ("n_stops", "count", "main-tour stops with a choice"),
  ("n_A", "count", "stops where A (Functional) was chosen"),
  ("n_B", "count", "stops where B (Social) was chosen"),
  ("prop_B", "0-1", "n_B / n_stops"),
  ("pattern", "text", "all_A, all_B or mixed"),
  ("n_switches", "count", "stops whose choice differs from the stop before"),
  ("first_switch_stop", "1-8", "number of the first stop whose choice differs from the stop before"),
  ("modal_label", "A/B", "the label chosen most often (tie: B)"),
  ("mismatch_always_A", "0-1", "share of stops where a fixed A policy differs from the choice"),
  ("mismatch_always_B", "0-1", "share of stops where a fixed B policy differs from the choice"),
  ("mismatch_modal", "0-1", "share of stops where the person's own most frequent label differs from the choice"),
  ("ended_early", "0/1", "a time or token limit stopped the tour before the last stop"),
  ("n_user_turns", "count", "chat lines of the visitor in the whole session"),
  ("n_robot_turns", "count", "chat lines of the robot in the whole session"),
  ("user_words", "count", "words in the visitor's lines"),
  ("robot_words", "count", "words in the robot's lines"),
 ],
 "stops": [
  ("participant_id", "text", ""), ("episode_id", "text", ""),
  ("stop_no", "1-8", "position of the stop in the main tour"),
  ("stop_key", "text", "key of the stop in tour_content.json"),
  ("label", "A/B", "the persona the participant chose: A = Functional, B = Social"),
  ("label_B", "0/1", "1 when label = B"),
  ("prev_label", "A/B", "label at the stop before (empty at stop 1)"),
  ("switched", "0/1", "label differs from prev_label (empty at stop 1)"),
  ("interest", "1-7", "'How interested are you in this spot?' asked on arrival, before the choice"),
  ("fatigue", "1-7", "'How tired are you right now?' asked on arrival, before the choice"),
  ("interest_c", "number", "interest minus this session's mean interest"),
  ("fatigue_c", "number", "fatigue minus this session's mean fatigue"),
  ("predicted_label", "A/B", "what the predictor on the server said at this stop (logged only, not shown)"),
  ("pred_prob_B", "0-1", "predicted probability of B"),
  ("pred_cold_start", "0/1", "1 = no usable input or no trained model, the prediction is the default"),
  ("pred_n_train", "count", "size of the training set of the predictor that made the prediction"),
  ("pred_correct", "0/1", "predicted_label = label (empty when cold start)"),
  ("walk_start_at", "UTC time", "the walk to this stop started"),
  ("walk_s", "seconds", "walk start to arrival (video end or Skip)"),
  ("walk_paused_s", "seconds", "time the walk video was paused during the walk"),
  ("arrival_wait_s", "seconds", "arrival to the ratings screen (the visitor's reaction to the arrival)"),
  ("rating_s", "seconds", "ratings screen to the persona box"),
  ("choice_s", "seconds", "persona box shown to the choice"),
  ("choice_at", "UTC time", "moment of the choice"),
  ("qa_s", "seconds", "choice to the start of the next walk (last stop: to End Tour)"),
  ("st_user_turns", "count", "visitor lines in the small talk before the choice at this stop (walk + arrival)"),
  ("st_user_words", "count", "words in those lines"),
  ("st_words_per_turn", "number", "st_user_words / st_user_turns"),
  ("st_robot_turns", "count", "robot lines in the same small talk"),
  ("st_robot_words", "count", "words in those lines"),
  ("st_speech_est_s", "seconds", "st_user_words / 150 words per minute"),
  ("qa_user_turns", "count", "visitor lines after the choice at this stop"),
  ("qa_user_words", "count", "words in those lines"),
  ("qa_robot_turns", "count", "robot lines after the chosen line"),
  ("script_words", "count", "words of the chosen persona line the robot said"),
  ("st_latency_n", "count", "visitor turns in the small talk with a measured response latency"),
  ("st_latency_median_s", "seconds", "median response latency in the small talk, from latency_adj_s (text sessions: reading time taken out; see latency.csv)"),
  ("st_latency_mean_s", "seconds", "mean response latency in the small talk"),
  ("st_interruptions", "count", "visitor turns in the small talk that started while the robot was still speaking"),
  ("arrival_timeout", "0/1", "1 = the visitor did not answer the robot's last walking line and the tour went on by itself after the wait (app v57 and later; always 0 before)"),
  ("st_no_reply_s", "seconds", "only when arrival_timeout = 1: end of the robot's last turn to the moment the tour went on (the rest of the walk video + the wait)"),
 ],
 "turns": [
  ("participant_id", "text", ""), ("episode_id", "text", ""),
  ("turn", "count", "position of the line in the session, from 1"),
  ("role", "text", "user = visitor, robot = Mimi"),
  ("at", "UTC time", "when the line was complete (voice: transcript finished; text: sent / shown)"),
  ("t_s", "seconds", "seconds since the first log entry of the session"),
  ("stop_key", "text", "stop the tour was heading to or standing at"),
  ("stop_no", "0-8", "0 = practice stop, empty = before the tour"),
  ("phase", "text", "state of the page when the line was added: pretour, walking, arrival, qa, ended"),
  ("segment", "text", "pretour / practice / smalltalk (before the choice at this stop) / script (the chosen persona line) / qa (after it) / ended"),
  ("n_words", "count", "words in the line"),
  ("text", "text", "the line"),
 ],
 "latency": [
  ("participant_id", "text", ""), ("episode_id", "text", ""),
  ("input", "text", "voice or text"),
  ("stop_key", "text", ""), ("stop_no", "0-8", ""), ("phase", "text", ""),
  ("segment", "text", "smalltalk / qa / practice / pretour, by the same rule as turns.csv"),
  ("start_at", "UTC time", "the visitor started the turn"),
  ("start_kind", "text", "user_talk_start (talk button), user_speech_start (open mic), user_typing_start (text)"),
  ("robot_end_kind", "text", "robot_audio_end (voice) or robot message shown (text)"),
  ("latency_s", "seconds", "visitor start minus the end of the robot's last turn; empty when interrupted or no robot turn before. censored = 1: the visitor never started, and this is how long the robot's turn stayed unanswered"),
  ("censored", "0/1", "1 = no reply (start_kind arrival_timeout): the real latency is longer than latency_s. These rows are left out of every latency statistic"),
  ("interrupted", "0/1", "the visitor started while the robot was still speaking"),
  ("turn_s", "seconds", "length of the visitor's turn: button held / speech / typing time"),
  ("robot_words", "count", "text only: words in the robot line(s) the visitor had to read before this turn (the line the clock starts from, plus robot lines shown up to 3 s before it since the visitor's previous line)"),
  ("read_s_per_word", "seconds", "text only: reading time per word used for this session. read_fit = own: slope of latency_s on robot_words within this session (least squares); default: 0.25 s (240 words a minute)"),
  ("read_fit", "text", "text only: own (10 or more measured turns and a slope above 0) or default"),
  ("latency_adj_s", "seconds", "latency with the reading time taken out. Text: latency_s - read_s_per_word x robot_words (can be below 0). Voice: same as latency_s (the clock starts when the robot's voice ends). Compare across input modes only after centring within the person"),
 ],
 "events": [
  ("participant_id", "text", ""), ("episode_id", "text", ""),
  ("n", "count", "position of the event in the session, from 1"),
  ("at", "UTC time", ""), ("t_s", "seconds", "seconds since the first log entry"),
  ("type", "text", "screen, click, choice, speech, walk, predict, page, error, app"),
  ("k", "text", "kind within speech / walk events"),
  ("stop", "text", "stop key, where the event has one"),
  ("detail", "text", "the remaining fields of the event as JSON"),
 ],
 "survey": [
  ("participant_id", "text", ""), ("episode_id", "text", ""),
  ("key", "text", "question key"), ("question", "text", "wording shown"),
  ("shown", "0/1", "0 = the question was not shown to this participant (e.g. the switch question when they never switched)"),
  ("answer", "text", "typed answer"),
  ("has_audio", "0/1", "a spoken answer was recorded"),
  ("audio_seconds", "seconds", "length of the recording"),
  ("transcript", "text", "transcript of the recording (stt_batch.py); empty until transcribed"),
  ("stt_status", "text", "done / pending / error"),
 ],
}
WPM = 150



def input_override(ep_id: str, recorded: str) -> str:
    """Input mode to show for a session: data/input_overrides.json (researcher decisions) wins over the
    recorded mode. The session files themselves are never changed."""
    try:
        o = json.loads((HERE / "data" / "input_overrides.json").read_text(encoding="utf-8")).get(ep_id) or {}
    except (OSError, ValueError):
        o = {}
    return o.get("input") or recorded

def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if ms else ""



def words(s):
    return len(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", s or ""))


def sec(a, b):
    return round((b - a) / 1000, 2) if a and b and b >= a else ""


def r3(x):
    return round(x, 3) if isinstance(x, (int, float)) else ""


def b01(x):
    return "" if x is None else int(bool(x))


def device(client):
    ua, w = str(client.get("ua", "")), client.get("width") or 0
    if re.search(r"iPad|Tablet", ua) or ("Android" in ua and "Mobile" not in ua):
        return "tablet"
    if re.search(r"iPhone|Android.*Mobile|Mobile", ua):
        return "phone"
    return "desktop" if ua else ""


def build(ep, data, order, practice, excl, n_stops, pid):
    ep_id = str(ep.get("episode_id", ""))
    base = {"participant_id": pid, "episode_id": ep_id}
    conv = [m for m in ep.get("conversation") or [] if isinstance(m.get("t"), (int, float))]
    ev = [e for e in ep.get("events") or [] if isinstance(e.get("t"), (int, float))]
    log = ep.get("log") or {}
    client = log.get("client") or {}
    ts = [x["t"] for x in conv + ev]
    t0, t1 = (min(ts), max(ts)) if ts else (None, None)
    main = [k for k in order if k not in practice]
    no = {k: i + 1 for i, k in enumerate(main)}
    no.update({k: 0 for k in practice})

    stops = sorted([s for s in ep.get("stops") or [] if s.get("label") in ("A", "B") and str(s.get("stop_id", "")).isdigit()],
                   key=lambda s: int(s["stop_id"]))
    choice_t = {}
    for e in ev:
        if e.get("type") == "choice" and e.get("stop"):
            choice_t[e["stop"]] = e["t"]            # the last one counts (a stop revisited with Back)

    # ---- turns
    turns, script_seen = [], set()
    for i, m in enumerate(conv):
        k, ph = m.get("stop"), m.get("phase") or ""
        ct = choice_t.get(k)
        if ph == "ended":
            seg = "ended"
        elif not k or ph == "pretour":
            seg = "pretour"
        elif k in practice:
            seg = "practice"
        elif ct is None or m["t"] < ct:
            seg = "smalltalk"
        elif m.get("role") == "robot" and k not in script_seen:
            seg = "script"; script_seen.add(k)
        else:
            seg = "qa"
        turns.append({**base, "turn": i + 1, "role": m.get("role"), "at": iso(m["t"]), "t_s": sec(t0, m["t"]),
                      "stop_key": k or "", "stop_no": no.get(k, "") if k else "", "phase": ph, "segment": seg,
                      "n_words": words(m.get("text")), "text": m.get("text") or "", "_t": m["t"]})

    def seg_at(k, t):
        if not k:
            return "pretour"
        if k in practice:
            return "practice"
        ct = choice_t.get(k)
        return "smalltalk" if ct is None or t < ct else "qa"

    # ---- latency
    lat = []
    voice_starts = ("user_talk_start", "user_speech_start")
    last_robot_end, robot_speaking, open_turn = None, False, None
    robot_msgs = sorted(m["t"] for m in conv if m.get("role") == "robot")
    for e in ev:
        if e.get("type") != "speech":
            continue
        k = e.get("k")
        if k == "robot_audio_start":
            robot_speaking = True
        elif k == "robot_audio_end":
            robot_speaking = False; last_robot_end = e["t"]
        elif k in voice_starts or k == "user_typing_start":
            text_mode = k == "user_typing_start"
            if text_mode:
                prev = [t for t in robot_msgs if t <= e["t"]]
                ref, inter = (prev[-1] if prev else None), False
            else:
                inter = bool(e.get("cut_robot")) or robot_speaking
                ref = None if inter else last_robot_end
            open_turn = {**base, "input": "text" if text_mode else "voice", "stop_key": e.get("stop") or "",
                         "stop_no": no.get(e.get("stop"), "") if e.get("stop") else "", "phase": e.get("phase") or "",
                         "segment": seg_at(e.get("stop"), e["t"]), "start_at": iso(e["t"]), "start_kind": k,
                         "robot_end_kind": "robot message shown" if text_mode else "robot_audio_end",
                         "latency_s": sec(ref, e["t"]) if ref else "", "censored": 0, "interrupted": int(inter), "turn_s": "", "_t": e["t"], "_ref": ref}
            lat.append(open_turn)
            if not text_mode:
                last_robot_end = None                # one latency per robot turn
        elif k in ("user_talk_end", "user_speech_end", "user_send") and open_turn is not None:
            open_turn["turn_s"] = sec(open_turn["_t"], e["t"])
            if k == "user_talk_end" and e.get("sent") is False:
                lat.remove(open_turn)                # a tap too short to hold speech: not a turn
                last_robot_end = last_robot_end or open_turn["_ref"]   # the robot's turn is still unanswered
            open_turn = None

    # ---- no reply at arrival (app v57 and later): the visitor did not answer the robot's last walking line and the
    # tour went on by itself after the wait. That robot turn has no latency, so it is kept as a censored row
    # ("no reply for at least latency_s") and stays out of the latency statistics.
    robot_ends = sorted(e["t"] for e in ev if e.get("type") == "speech" and e.get("k") == "robot_audio_end")
    starts = sorted(x["_t"] for x in lat)
    text_in = (client.get("input") or "") == "text" or not robot_ends
    no_reply = {}
    for e in ev:
        if e.get("type") == "arrival" and e.get("k") == "timeout" and e.get("stop"):
            ref = max((t for t in (robot_msgs if text_in else robot_ends) if t <= e["t"]), default=None)
            if ref is not None and any(ref < t <= e["t"] for t in starts):
                ref = None                           # the visitor did start a turn after that robot turn
            no_reply[e["stop"]] = sec(ref, e["t"]) if ref else ""      # the last one counts (a stop revisited with Back)
            lat.append({**base, "input": "text" if text_in else "voice", "stop_key": e["stop"], "stop_no": no.get(e["stop"], ""),
                        "phase": "arrival", "segment": seg_at(e["stop"], e["t"]), "start_at": iso(e["t"]),
                        "start_kind": "arrival_timeout", "robot_end_kind": "robot message shown" if text_in else "robot_audio_end",
                        "latency_s": no_reply[e["stop"]], "censored": 1, "interrupted": 0, "turn_s": "", "_t": e["t"], "_ref": ref})
    lat.sort(key=lambda x: x["_t"])

    # ---- reading time (text): the text clock starts when the robot line appears, so it holds the time to read it
    robot_lines = sorted((m["t"], words(m.get("text"))) for m in conv if m.get("role") == "robot")
    user_ts = sorted(m["t"] for m in conv if m.get("role") != "robot")
    for x in lat:
        x.update(robot_words="", read_s_per_word="", read_fit="", latency_adj_s=x["latency_s"] if x["input"] == "voice" else "")
        if x["input"] == "text" and x["_ref"]:
            prev_user = max((t for t in user_ts if t < x["_ref"]), default=0)
            x["robot_words"] = sum(n for t, n in robot_lines if prev_user < t <= x["_ref"] and x["_ref"] - t <= 3000)
    fit = [(x["robot_words"], float(x["latency_s"])) for x in lat
           if x["input"] == "text" and not x["censored"] and x["latency_s"] != "" and x["robot_words"] != ""]
    if fit:
        mx, my = statistics.mean(a for a, _ in fit), statistics.mean(b for _, b in fit)
        sxx = sum((a - mx) ** 2 for a, _ in fit)
        slope = sum((a - mx) * (b - my) for a, b in fit) / sxx if sxx else 0
        own = len(fit) >= 10 and slope > 0
        per_word = slope if own else 0.25
        for x in lat:
            if x["input"] == "text" and x["robot_words"] != "":
                x["read_s_per_word"], x["read_fit"] = round(per_word, 3), "own" if own else "default"
                if x["latency_s"] != "":
                    x["latency_adj_s"] = round(float(x["latency_s"]) - per_word * x["robot_words"], 2)

    # ---- walk / screen times per stop
    walk = {}
    for e in ev:
        if e.get("type") == "walk" and e.get("stop"):
            w = walk.setdefault(e["stop"], {"start": None, "end": None, "paused": 0, "p": None})
            if e.get("k") == "start" and w["start"] is None: w["start"] = e["t"]
            elif e.get("k") == "end": w["end"] = e["t"]
            elif e.get("k") == "video_pause" and w["end"] is None: w["p"] = e["t"]
            elif e.get("k") == "video_play" and w["p"]: w["paused"] += e["t"] - w["p"]; w["p"] = None
    scr = [(e["t"], str(e.get("screen") or "")) for e in ev if e.get("type") == "screen"]

    def first_screen(k, part, after=0):
        return next((t for t, s in scr if t >= after and s.startswith("tour:") and f":{k}" in s and part in s), None)
    end_tour = next((t for t, s in scr if s.startswith("surveyGate") or s == "tour:ended"), None)

    # ---- stops
    rat = {r.get("stop_name"): r for r in ep.get("ratings") or []}
    rows, prev = [], None
    for s in stops:
        k = s.get("stop_name")
        r = rat.get(k) or {}
        interest, fatigue = s.get("interest") or r.get("interest"), s.get("fatigue") or r.get("fatigue")
        w = walk.get(k) or {}
        ct = choice_t.get(k)
        t_rate = first_screen(k, ":ratings", w.get("end") or 0)
        t_box = first_screen(k, ":persona-box", t_rate or w.get("end") or 0)
        nxt = main[main.index(k) + 1] if k in main and main.index(k) + 1 < len(main) else None
        qa_end = (walk.get(nxt) or {}).get("start") if nxt else end_tour
        mine = [t for t in turns if t["stop_key"] == k]
        st_u = [t for t in mine if t["segment"] == "smalltalk" and t["role"] == "user"]
        st_r = [t for t in mine if t["segment"] == "smalltalk" and t["role"] == "robot"]
        qa_u = [t for t in mine if t["segment"] == "qa" and t["role"] == "user"]
        qa_r = [t for t in mine if t["segment"] == "qa" and t["role"] == "robot"]
        sc = [t for t in mine if t["segment"] == "script"]
        L = [x for x in lat if x["stop_key"] == k and x["segment"] == "smalltalk" and not x["censored"]]
        Lv = [x["latency_adj_s"] for x in L if x["latency_adj_s"] != ""]   # text: reading time taken out; voice: same as latency_s
        p = s.get("predicted") or {}
        cold = p.get("cold_start")
        pl = s.get("predicted_label") if s.get("predicted_label") in ("A", "B") else ""
        uw = sum(t["n_words"] for t in st_u)
        rows.append({**base, "stop_no": int(s["stop_id"]), "stop_key": k, "label": s["label"], "label_B": int(s["label"] == "B"),
                     "prev_label": prev or "", "switched": "" if prev is None else int(prev != s["label"]),
                     "interest": interest or "", "fatigue": fatigue or "", "interest_c": "", "fatigue_c": "",
                     "predicted_label": pl, "pred_prob_B": p.get("prob_B", ""), "pred_cold_start": b01(cold) if pl else "",
                     "pred_n_train": p.get("n_train", ""),
                     "pred_correct": int(pl == s["label"]) if pl and not cold else "",
                     "walk_start_at": iso(w.get("start")), "walk_s": sec(w.get("start"), w.get("end")),
                     "walk_paused_s": round(w.get("paused", 0) / 1000, 2) if w else "",
                     "arrival_wait_s": sec(w.get("end"), t_rate), "rating_s": sec(t_rate, t_box), "choice_s": sec(t_box, ct),
                     "choice_at": iso(ct) if ct else s.get("created_at", ""), "qa_s": sec(ct, qa_end),
                     "st_user_turns": len(st_u), "st_user_words": uw,
                     "st_words_per_turn": r3(uw / len(st_u)) if st_u else "",
                     "st_robot_turns": len(st_r), "st_robot_words": sum(t["n_words"] for t in st_r),
                     "st_speech_est_s": round(uw / WPM * 60, 1),
                     "qa_user_turns": len(qa_u), "qa_user_words": sum(t["n_words"] for t in qa_u), "qa_robot_turns": len(qa_r),
                     "script_words": sum(t["n_words"] for t in sc) if sc else "",
                     "st_latency_n": len(Lv), "st_latency_median_s": r3(statistics.median(Lv)) if Lv else "",
                     "st_latency_mean_s": r3(statistics.mean(Lv)) if Lv else "",
                     "st_interruptions": sum(x["interrupted"] for x in L),
                     "arrival_timeout": int(k in no_reply), "st_no_reply_s": no_reply.get(k, "")})
        prev = s["label"]
    for col in ("interest", "fatigue"):
        vals = [x[col] for x in rows if x[col] != ""]
        if vals:
            m = statistics.mean(vals)
            for x in rows:
                if x[col] != "":
                    x[col + "_c"] = r3(x[col] - m)

    # ---- session
    pre, post = ep.get("pre_survey") or {}, ep.get("post_survey") or {}
    tipi = (pre.get("tipi") or []) + [None] * 10
    big5 = pre.get("big5") or {}
    labels = [x["label"] for x in rows]
    nA, nB = labels.count("A"), labels.count("B")
    modal = "" if not labels else ("B" if nB >= nA else "A")
    sw = [x["stop_no"] for x in rows if x["switched"] == 1]
    dur = {"pre": 0, "tour": 0, "post": 0}
    for (ta, sa), (tb, _) in zip(scr, scr[1:] + [(t1, "")]):
        g = "post" if sa.startswith("surveyGate") else "tour" if sa.startswith("tour:") and sa != "tour:ended" else \
            "pre" if sa and not sa.startswith("tour:") else None
        if g and tb and tb >= ta:
            dur[g] += tb - ta
    hidden, n_hidden, h = 0, 0, None
    for e in ev:
        if e.get("type") == "page":
            if e.get("state") == "hidden" and h is None: h = e["t"]; n_hidden += 1
            elif e.get("state") == "visible" and h is not None: hidden += e["t"] - h; h = None
    consent = bool(ep_id and list((data / "consents").glob(f"consent_*_{ep_id}.pdf")))
    tipi_ok = all(v for v in tipi[:10])
    miss = []
    if not consent: miss.append("consent")
    if not pre.get("completed"): miss.append("pre-survey")
    elif not tipi_ok: miss.append("TIPI items")
    if len(rows) < n_stops: miss.append(f"choices {len(rows)}/{n_stops}")
    if any(x["interest"] == "" or x["fatigue"] == "" for x in rows): miss.append("ratings")
    if not post.get("completed"): miss.append("post-survey")
    if not conv: miss.append("conversation log")
    if not ev: miss.append("event log")
    is_ex = any(fnmatch.fnmatchcase(pid, p) or fnmatch.fnmatchcase(ep_id, p) for p in excl)
    sess = {**base, "use": 0, "excluded": int(is_ex), "complete": int(not miss), "missing": "; ".join(miss),
            "input": input_override(ep_id, client.get("input") or next((s.get("modality") for s in stops if s.get("modality")), "")),
            "build": client.get("build", ""), "device": device(client),
            "started_at": iso(t0), "ended_at": iso(t1), "total_s": sec(t0, t1),
            "pre_s": round(dur["pre"] / 1000, 1), "tour_s": round(dur["tour"] / 1000, 1), "post_s": round(dur["post"] / 1000, 1),
            "hidden_s": round(hidden / 1000, 1), "n_hidden": n_hidden,
            "n_errors": sum(1 for e in ev if e.get("type") == "error"), "consent": int(consent),
            "age": pre.get("age") or "", "gender": pre.get("gender") or "", "robot_experience": pre.get("robot_experience") or "",
            "coda_familiarity": pre.get("coda_familiarity") or "", "guide_preference": pre.get("guide_preference") or "",
            **{f"tipi{i + 1}": tipi[i] or "" for i in range(10)},
            **{k: big5.get(k, "") for k in ("extraversion", "agreeableness", "conscientiousness", "emotional_stability", "openness")},
            "n_stops": len(rows), "n_A": nA, "n_B": nB, "prop_B": r3(nB / len(rows)) if rows else "",
            "pattern": "" if not rows else "all_A" if nB == 0 else "all_B" if nA == 0 else "mixed",
            "n_switches": len(sw) if rows else "", "first_switch_stop": sw[0] if sw else "", "modal_label": modal,
            "mismatch_always_A": r3(nB / len(rows)) if rows else "", "mismatch_always_B": r3(nA / len(rows)) if rows else "",
            "mismatch_modal": r3(min(nA, nB) / len(rows)) if rows else "",
            "ended_early": b01(post.get("ended_early")) if post else "",
            "n_user_turns": sum(1 for t in turns if t["role"] == "user"), "n_robot_turns": sum(1 for t in turns if t["role"] == "robot"),
            "user_words": sum(t["n_words"] for t in turns if t["role"] == "user"),
            "robot_words": sum(t["n_words"] for t in turns if t["role"] == "robot")}

    # ---- events, survey
    known = {"t", "at", "type", "k", "stop"}
    evs = [{**base, "n": i + 1, "at": iso(e["t"]), "t_s": sec(t0, e["t"]), "type": e.get("type", ""), "k": e.get("k", ""),
            "stop": e.get("stop") or "", "detail": json.dumps({k: v for k, v in e.items() if k not in known}, ensure_ascii=False)}
           for i, e in enumerate(ev)]
    audio = ep.get("post_survey_audio") or {}
    sv = []
    for a in post.get("answers") or []:
        rec = audio.get(a.get("key")) or {}
        sv.append({**base, "key": a.get("key", ""), "question": a.get("question", ""), "shown": b01(a.get("shown", True)),
                   "answer": a.get("answer", ""), "has_audio": int(bool(rec) or bool(a.get("has_audio"))),
                   "audio_seconds": rec.get("seconds", ""), "transcript": rec.get("transcript", ""), "stt_status": rec.get("stt_status", "")})
    return sess, rows, turns, lat, evs, sv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "remote"))
    ap.add_argument("--out", default="", help="folder for the tables (default: <data>/tables)")
    ap.add_argument("--stops", type=int, default=0, help="main-tour stops per session (default: from tour_content.json)")
    ap.add_argument("--all", action="store_true", help="include test sessions")
    a = ap.parse_args()
    data = Path(a.data)
    out = Path(a.out) if a.out else data / "tables"
    tour = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    order, practice = tour["sequence"], set(tour.get("practice") or [])
    n_stops = a.stops or len([k for k in order if k not in practice])
    excl = []
    ex_file = HERE / "data" / "sessions_exclude.txt"
    if ex_file.exists():
        excl = [l.strip() for l in ex_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]

    T = {k: [] for k in ("sessions", "stops", "turns", "latency", "events", "survey")}
    skipped, bad = 0, 0
    for f in sorted((data / "sessions").glob("web_episodes_*.json")):
        try:
            ep = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            print(f"PROBLEM: {f.name} cannot be read; left out", file=sys.stderr)
            bad += 1
            continue
        pid = ep.get("participant_id")
        if not pid:
            if not a.all:
                skipped += 1
                continue
            pid = "T-" + re.sub(r"[^A-Za-z0-9]", "", str(ep.get("episode_id", "")))[:6]
        for name, part in zip(T, build(ep, data, order, practice, excl, n_stops, pid)):
            T[name].extend(part if isinstance(part, list) else [part])

    # which session of each participant to analyse
    by = {}
    for s in T["sessions"]:
        by.setdefault(s["participant_id"], []).append(s)
    for ss in by.values():
        ok = [s for s in ss if not s["excluded"]]
        if ok:
            max(ok, key=lambda s: (s["complete"], s["n_stops"], s["started_at"]))["use"] = 1
    for name in T:
        if name != "sessions":
            T[name].sort(key=lambda r: (r["participant_id"], r["episode_id"]))   # stable: keeps the order within a session
    T["sessions"].sort(key=lambda r: (r["participant_id"], r["started_at"]))

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in T.items():
        cols = [c[0] for c in C[name]]
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    with open(out / "codebook.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["table", "column", "values", "description"])
        for name, cols in C.items():
            w.writerows([name, *c] for c in cols)
    md = ["# Codebook", "", f"Written by build_tables.py. Speech time is estimated at {WPM} words per minute.",
          "Labels: A = Functional, B = Social. Times are UTC. Empty cell = not available.", ""]
    for name, cols in C.items():
        md += [f"## {name}.csv", "", "| column | values | description |", "|---|---|---|"]
        md += [f"| `{c}` | {v} | {d or 'see sessions.csv'} |" for c, v, d in cols] + [""]
    (out / "CODEBOOK.md").write_text("\n".join(md), encoding="utf-8")

    use = [s for s in T["sessions"] if s["use"]]
    print(f"{len(T['sessions'])} session(s) from {len(by)} participant(s); to analyse: {len(use)} "
          f"({sum(s['complete'] for s in use)} complete)" + (f"; {skipped} without participant ID left out (--all)" if skipped else "")
          + (f"; {bad} unreadable" if bad else ""))
    print("rows: " + ", ".join(f"{k} {len(v)}" for k, v in T.items()))
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
