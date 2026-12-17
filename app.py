"""
Mimi — interactive virtual video tour (Georgia Tech CODA building), v3.

Collects REAL human data (replacing the synthetic user-agent from the research
pipeline). Visitors watch the robot tour videos and converse by voice; in
research mode they pick A/B (FF/AS) — that choice is the label, saved per session under
data/sessions/. In deploy mode the persona is predicted by "ours": the visitor's walking talk so far
-> text embedding -> logistic regression (ml/embed_predictor.py, trained by ml/train_ours.py).

Security: the real OPENAI_API_KEY lives ONLY on the server. The browser gets a
short-lived realtime token (/realtime_token) and uses server endpoints for
everything else (no key in the browser).
"""
from __future__ import annotations

import hmac
import json
import os
import queue
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, abort, jsonify, render_template, request, send_file
from openai import OpenAI

# ---------------------------------------------------------------------------
APP_ROOT = Path(__file__).parent

# Local dev: load web_demo_v3/.env (KEY=VALUE lines) and let it OVERRIDE the process env, so a stale
# system OPENAI_API_KEY can't shadow the one you put in .env. No python-dotenv dependency needed.
_env_file = APP_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _val = _line.partition("=")
            os.environ[_k.strip()] = _val.strip().strip('"').strip("'")

DATA_DIR = APP_ROOT / "data"
ML_DIR = APP_ROOT / "ml"
VIDEO_DIR = DATA_DIR / "video_tour"
TOUR_CONTENT_PATH = DATA_DIR / "tour_content.json"

for _v in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_v, None)

openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
# Search-capable model (Responses API + built-in web_search), used ONLY for at-location Q&A answers.
# gpt-5.1 since 2026-12-11 (about 2 cents a look-up, one search per question; gpt-5.5 was about 5 cents and the only
# one that said "not sure" on an unclear question). gpt-4o-mini / gpt-4.1-mini guess instead of searching.
SEARCH_MODEL = os.environ.get("SEARCH_MODEL", "gpt-5.1")
REALTIME_MODEL = os.environ.get("REALTIME_MODEL", "gpt-realtime-2.1-mini")
REALTIME_VOICE = os.environ.get("REALTIME_VOICE", "marin")
# Natively-streaming transcription model for GA realtime sessions (emits
# conversation.item.input_audio_transcription.* events). whisper-1 does NOT
# stream transcripts in a realtime conversation session.
REALTIME_TRANSCRIBE_MODEL = os.environ.get("REALTIME_TRANSCRIBE_MODEL", "gpt-realtime-whisper")

TOUR = json.loads(TOUR_CONTENT_PATH.read_text(encoding="utf-8"))
TOUR_SEQUENCE: List[str] = TOUR["sequence"]
STOPS: Dict[str, Dict[str, str]] = TOUR["stops"]

SYSTEM_PROMPT = (
    "You are Mimi, a friendly tour-guide robot on the 6th floor of the Georgia Tech "
    "CODA building. You physically walk visitors through the stops of the floor, making light small "
    "talk while walking and describing each location on arrival. The visitor speaks and "
    "types in English; ALWAYS reply in English. "
    "Keep responses very brief (1-2 sentences), never mention 'video' (you are physically "
    "there), don't repeat questions, and vary your topics."
)

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # don't let browsers cache JS/CSS during dev


@app.after_request
def _no_cache_static(resp):
    if request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


# ---------------------------------------------------------------------------
# Raw log. Every save request (research mode) is first appended, as received, to
# data/raw/<session>.jsonl: one line per request with the arrival time and the route. Lines are only
# ever added. The session file under data/sessions/ is built from the same requests, so if that file is
# ever damaged or a save route has a bug, the session can be rebuilt from these lines.

# Two studies share this app and keep their data apart (2026-12-16):
#   "collection"  Data Collection Study: the visitor chooses the persona at every stop. Data in data/ as before.
#                 (Until v106 the page called this mode "research"; that name is still accepted, see _study_name.)
#   "evaluation"  Evaluation Study: the robot uses the persona the model predicts from the walking talk; there is
#                 no choice box. Data in data/evaluation/ with the same sub-folders and its own IDs (E001, ...).
# The page says which study a request belongs to (header X-Study, or "mode" in the body / form / query); every
# path below is taken from study_dir(), so a request of one study cannot write into the other's folder.
import contextvars
STUDIES = {"collection": "", "evaluation": "evaluation"}      # mode of the page -> sub-folder of data/
STUDY_ID_PREFIX = {"collection": "P", "evaluation": "E"}
_STUDY = contextvars.ContextVar("study", default="collection")


def _study_name(mode):
    """The study a "mode" value names: "collection" or "evaluation"; None for anything else (e.g. "deploy").
    Nothing given = "collection"; so is "research", the old name that pages loaded before v107 still send."""
    m = str(mode or "collection").strip().lower()
    m = "collection" if m == "research" else m
    return m if m in STUDIES else None


def study_dir() -> Path:
    sub = STUDIES.get(_STUDY.get(), "")
    return DATA_DIR / sub if sub else DATA_DIR


@app.before_request
def _set_study():
    """Set the study of this request. Always set (worker threads are reused), default "collection"."""
    m = request.headers.get("X-Study") or request.args.get("study") or request.args.get("mode") or ""
    if not m and request.method == "POST":
        m = request.form.get("mode") or request.form.get("study") or ""
        if not m:
            body = request.get_json(silent=True)
            m = body.get("mode") if isinstance(body, dict) else ""
    _STUDY.set("evaluation" if isinstance(m, str) and m.lower() == "evaluation" else "collection")
    return None


def _raw_dir() -> Path: return study_dir() / "raw"
_RAW_LOCK = threading.Lock()
_RAW_ROUTES = {"/save_persona_datapoint", "/save_stop_rating", "/save_pre_survey", "/save_post_survey",
               "/save_session_log", "/save_survey_audio", "/save_consent"}


@app.before_request
def _raw_log():
    if request.method != "POST" or request.path not in _RAW_ROUTES:
        return None
    try:
        if request.path == "/save_survey_audio":          # the recording is stored as its own file
            body = {k: request.form.get(k) for k in ("mode", "episode_id", "key", "seconds", "user_name")}
        else:
            body = request.get_json(silent=True)
            if not isinstance(body, dict):
                return None
            if request.path == "/save_consent":           # the signed PDF is stored as its own file
                body = {k: body.get(k) for k in ("mode", "episode_id", "name", "date")}
        if _study_name(body.get("mode")) is None or not body.get("episode_id"):
            return None
        line = json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1000) % 1000:03d}Z",
                           "route": request.path, "body": body}, ensure_ascii=False)
        with _RAW_LOCK:
            _raw_dir().mkdir(parents=True, exist_ok=True)
            with open(_raw_dir() / f"{re.sub(r'[^A-Za-z0-9_-]', '', str(body['episode_id']))[:64] or 'unknown'}.jsonl",
                      "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
    except Exception as e:                                # the raw log must never block a save
        print(f"[raw] not logged: {e}", flush=True)
    return None


# ---------------------------------------------------------------------------
# What each OpenAI call of a session used (for the cost per session, shown on the dashboard's Tokens tab).
# The page sends its session id with every request (header X-Episode, research sessions only); each call made
# while answering such a request adds one line, route "usage", to that session's raw log (data/raw). Voice
# replies are not here: the browser talks to OpenAI directly, and their use is in the session's event log.
def _note_usage(model, *, input=0, cached=0, output=0, searches=0):
    try:
        ep = re.sub(r"[^A-Za-z0-9_-]", "", request.headers.get("X-Episode", ""))[:64]
        if not ep:
            return
        line = json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1000) % 1000:03d}Z",
                           "route": "usage", "body": {"episode_id": ep, "path": request.path, "model": model,
                                                      "input": int(input or 0), "cached": int(cached or 0),
                                                      "output": int(output or 0), "searches": int(searches or 0)}})
        with _RAW_LOCK:
            _raw_dir().mkdir(parents=True, exist_ok=True)
            with open(_raw_dir() / f"{ep}.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as e:                                # outside a request, or the disk: never block the reply
        print(f"[usage] not logged: {e}", flush=True)


def _note_chat_usage(model, resp):
    u = getattr(resp, "usage", None)
    if u is not None:
        _note_usage(model, input=getattr(u, "prompt_tokens", 0),
                    cached=getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0),
                    output=getattr(u, "completion_tokens", 0))


# ---------------------------------------------------------------------------
# OpenAI helpers
# ---------------------------------------------------------------------------
def _have_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def chat(messages: List[Dict[str, str]], *, max_tokens: int = 150, temperature: float | None = None) -> str:
    kw: Dict[str, Any] = {"model": OPENAI_MODEL, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        kw["temperature"] = temperature
    resp = openai_client.chat.completions.create(**kw)
    _note_chat_usage(OPENAI_MODEL, resp)
    return (resp.choices[0].message.content or "").strip()


SEARCH_GUARDRAIL = (
    " If the visitor asks a SPECIFIC factual question that the provided tour facts do NOT already answer "
    "(names, places, numbers, dates, hours, prices, who/what/where about CODA, Georgia Tech, or the area), "
    "you MUST use web_search — never answer such questions from memory. Base your answer ONLY on what the "
    "search results ACTUALLY state from a credible source. If the results are weak, conflicting, or don't "
    "clearly and authoritatively identify it, SAY you're not certain (e.g. \"I'm not totally sure off the top "
    "of my head\") rather than naming a guess — do NOT invent a plausible-sounding name. Keep the answer to ONE "
    "short spoken sentence (two at most) — just the direct answer; no hours, addresses, menus, or lists unless "
    "asked. Plain text only, no markdown, no source citations."
)


def answer_with_search(instruction: str, messages: List[Dict[str, str]]) -> str:
    """Reply with OpenAI's built-in web_search (Responses API). Used ONLY for the at-location Q&A
    phase, where the model may need to look up a fact it cannot answer from the tour context."""
    kw: Dict[str, Any] = dict(
        model=SEARCH_MODEL,
        instructions=instruction + SEARCH_GUARDRAIL,
        input=messages or [{"role": "user", "content": "(continue the conversation)"}],
        tools=[{"type": "web_search"}],
        max_output_tokens=600,
    )
    if SEARCH_MODEL.startswith("gpt-5"):
        kw["reasoning"] = {"effort": "low"}   # reasoning model — keep the lookup quick
    resp = openai_client.responses.create(**kw)
    u = getattr(resp, "usage", None)
    if u is not None:
        _note_usage(SEARCH_MODEL, input=getattr(u, "input_tokens", 0),
                    cached=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0),
                    output=getattr(u, "output_tokens", 0),
                    searches=sum(1 for it in (resp.output or []) if getattr(it, "type", "") == "web_search_call"))
    out = resp.output_text or ""
    # web_search adds inline citations + sometimes markdown — strip them (bad for speech / plain chat).
    out = re.sub(r"\s*\(?\[[^\]]*\]\([^)]*\)\)?", "", out)   # [text](url) citations / links
    out = re.sub(r"(?m)^\s*#{1,6}\s*", "", out)              # markdown headers (e.g. "## ")
    out = out.replace("**", "")                               # bold markers
    return re.sub(r"\s{2,}", " ", out).strip()


# The A/B opening line (generate_options). gpt-4o-mini wrote stiff lines here (the visitor's words handed back,
# general statements like "Pasta is a popular choice."), so this one call uses a stronger model. It runs in the
# background while the visitor rates the stop. On any error the call falls back to OPENAI_MODEL.
OPENING_MODEL = os.environ.get("OPENING_MODEL", "gpt-5.1")


def classify_json(prompt: str, model: str | None = None) -> Dict[str, Any]:
    raw = ""
    if model and model != OPENAI_MODEL:
        try:
            kw: Dict[str, Any] = dict(model=model, input=prompt, max_output_tokens=400)
            if model.startswith("gpt-5"):
                kw["reasoning"] = {"effort": "none" if model.startswith("gpt-5.1") else "low"}
            resp = openai_client.responses.create(**kw)
            u = getattr(resp, "usage", None)
            if u is not None:
                _note_usage(model, input=getattr(u, "input_tokens", 0),
                            cached=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0),
                            output=getattr(u, "output_tokens", 0))
            raw = resp.output_text or ""
        except Exception as e:
            print(f"[classify_json] {model} failed, falling back: {e}", flush=True)
            raw = ""
    if not raw:
        raw = chat([{"role": "system", "content": prompt}], max_tokens=120, temperature=0)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    return json.loads(m.group()) if m else {}


def to_openai_messages(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out = []
    for m in history or []:
        role, text = m.get("role"), m.get("text", "")
        if role in ("user", "assistant") and text:
            out.append({"role": role, "content": text})
    return out


def _post_openai(url: str, body: dict, *, raw: bool = False):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read() if raw else json.loads(r.read())


# ---------------------------------------------------------------------------
# Pages & static media
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    rater = request.args.get("rater", "").strip()
    if not rater:   # start page: the study is chosen first (or given in the link with ?mode=), then the name
        asked = request.args.get("mode")
        # The study choice is shown in admin mode only (?admin=1). Everyone else goes straight to the name and gets
        # the Data Collection Study, unless the link names the study (?mode=evaluation).
        sm = ("collection" if asked == "research" else asked) if asked in ("collection", "research", "evaluation", "deploy") else ""
        return render_template("index.html", start=True, start_mode=sm or ("" if request.args.get("admin") == "1" else "collection"))
    mode = request.args.get("mode") if request.args.get("mode") in ("deploy", "evaluation") else "collection"   # also ?mode=research (old name)
    swap = False
    if mode == "collection":
        try:
            swap = _ab_swap(rater, request.args.get("swap"))
        except Exception as e:
            print(f"[ab_order] standard order used: {e}", flush=True)
    return render_template("index.html", start=False, rater_id=rater, mode=mode, ab_swap=swap)


@app.route("/video/<video_id>", methods=["GET"])
def video(video_id: str):
    path = VIDEO_DIR / f"{video_id}.mp4"
    if not path.exists():
        fallback = sorted(VIDEO_DIR.glob("*.mp4"))
        if fallback:
            return send_file(fallback[0], mimetype="video/mp4")
        abort(404)
    return send_file(path, mimetype="video/mp4")


def _clips() -> Dict[str, str]:
    """Recorded A / B descriptions (static/clips, made by record_clips.py). A clip is offered only while the
    text it was recorded from is still the stop's script; after an edit the model reads the line live again."""
    d = Path(app.static_folder) / "clips"
    try:
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for name, s in STOPS.items():
        for k in ("a", "b", "a2", "b2"):   # a2 / b2: practice scripts for the swapped persona order
            key = f"{name}_{k}"
            if (man.get(key) or {}).get("text") == str(s.get(k) or "").strip() and (d / f"{key}.wav").exists():
                out[key] = f"/static/clips/{_clip_file(d, key)}"
    return out


def _clip_file(d: Path, key: str) -> str:
    """The file the browser gets for a recording: <key>.m4a (AAC 64 kbps, about a sixth of the size, made from the
    .wav with ffmpeg) when it is there and not older than the .wav it was made from; else the .wav itself."""
    wav, m4a = d / f"{key}.wav", d / f"{key}.m4a"
    return m4a.name if m4a.exists() and (not wav.exists() or m4a.stat().st_mtime >= wav.stat().st_mtime) else wav.name


def _media_bytes(clips: Dict[str, str]) -> Dict[str, int]:
    """Size in bytes of every file the browser fetches ahead (walk videos in both sets, the closing clip, the
    recordings), keyed by its address. The wait card before the tour shows how much of it has arrived."""
    out: Dict[str, int] = {}
    vids = [str(s.get("video") or k) for k, s in STOPS.items()] + [str(TOUR.get("farewell_video") or "")]
    for v in vids:
        for name in (v, v + "_lq"):
            f = VIDEO_DIR / f"{name}.mp4"
            if v and f.exists():
                out[f"/video/{name}"] = f.stat().st_size
    for url in list(clips.values()) + [_farewell_clip()]:
        f = Path(app.static_folder) / "clips" / url.rsplit("/", 1)[-1]
        if url and f.exists():
            out[url] = f.stat().st_size
    return out


def _farewell_clip() -> str:
    d = Path(app.static_folder) / "clips"
    return f"/static/clips/{_clip_file(d, 'farewell')}" if (d / "farewell.wav").exists() or (d / "farewell.m4a").exists() else ""


@app.route("/tour_content", methods=["GET"])
def tour_content():
    clips = _clips()
    return jsonify({"sequence": TOUR_SEQUENCE, "stops": STOPS,
                    "practice": TOUR.get("practice", []), "farewell_video": TOUR.get("farewell_video"),
                    "robot_facts": TOUR.get("robot_facts", []), "clips": clips,
                    "farewell_clip": _farewell_clip(), "media_bytes": _media_bytes(clips)})


# ---------------------------------------------------------------------------
# Voice: ephemeral realtime token (no key in the browser)
# ---------------------------------------------------------------------------
@app.route("/realtime_token", methods=["POST"])
def realtime_token():
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    body = {"session": {"type": "realtime", "model": REALTIME_MODEL,
                        "audio": {"output": {"voice": REALTIME_VOICE}}}}
    try:
        data = _post_openai("https://api.openai.com/v1/realtime/client_secrets", body)
        value = data.get("value") or (data.get("client_secret") or {}).get("value")
        if not value:
            return {"ok": False, "error": "No ephemeral value in response"}, 502
        return {"ok": True, "value": value, "expires_at": data.get("expires_at"),
                "model": REALTIME_MODEL, "voice": REALTIME_VOICE,
                "transcribe_model": REALTIME_TRANSCRIBE_MODEL}
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"OpenAI {e.code}: {e.read().decode()[:300]}"}, 502
    except Exception as e:
        return {"ok": False, "error": str(e)}, 500


# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
@app.route("/chat", methods=["POST"])
def chat_route():
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    data = request.get_json(silent=True) or {}
    # Text-mode driver passes the SAME instructions the voice driver uses, so the
    # robot behaves identically. Fall back to the built-in prompt if none given.
    sys_content = (data.get("instruction") or "").strip() or SYSTEM_PROMPT
    convo = to_openai_messages(data.get("messages", []))
    # One-off instruction (e.g. the transition line after Skip): repeated AFTER the conversation, because at the
    # top alone the chat model tends to keep answering the last message instead of following it.
    directive = (data.get("directive") or "").strip()
    try:
        if data.get("allow_search"):
            # Q&A phase only, and the same way as in voice mode: the chat model answers, and it ASKS for a web
            # search (the web_search function) only when the visitor wants a fact it does not have. Then the page
            # shows its short filler line ("Let me check that real quick!") and fetches the answer (/chat_search).
            # The model must pick one of two functions, so it cannot promise a look-up in words and then not make
            # it (with free text it wrote "Let me check that real quick!" and stopped): reply(text) or web_search(query).
            resp = openai_client.chat.completions.create(
                model=OPENAI_MODEL, max_tokens=200, tools=[_REPLY_TOOL, _WEB_SEARCH_TOOL], tool_choice="required",
                messages=[{"role": "system", "content": sys_content + _TEXT_SEARCH_HINT}] + convo)
            _note_chat_usage(OPENAI_MODEL, resp)
            msg = resp.choices[0].message
            calls = msg.tool_calls or []
            args = {}
            if calls:
                try:
                    args = json.loads(calls[0].function.arguments or "{}")
                except Exception:
                    args = {}
            if calls and calls[0].function.name == "web_search" and str(args.get("query") or "").strip():
                return {"ok": True, "assistant": "Let me check that real quick!", "search": {"query": str(args["query"]).strip()}}
            text = str(args.get("text") or "").strip() if calls and calls[0].function.name == "reply" else (msg.content or "").strip()
            if not text:   # nothing usable came back: answer the plain way
                text = chat([{"role": "system", "content": sys_content}] + convo, max_tokens=120)
            return {"ok": True, "assistant": text}
        messages = [{"role": "system", "content": sys_content}] + convo
        if directive:
            messages.append({"role": "system", "content": directive})
        return {"ok": True, "assistant": chat(messages, max_tokens=120)}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 200


_REPLY_TOOL = {"type": "function", "function": {
    "name": "reply",
    "description": "Say your next line to the visitor. Use this for everything that needs no look-up: reactions, small "
                   "talk, opinions, moving on, and answers that the conversation or your instructions already contain.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "the line, exactly as you say it"}},
                   "required": ["text"]}}}
_TEXT_SEARCH_HINT = (
    " You answer by calling exactly ONE function: web_search or reply. Before you choose, check your answer: would "
    "it state a fact about this place, an object in it, a person, the building, Georgia Tech or the area that is "
    "NOT written in your instructions or earlier in this conversation? Then you do not know it: call web_search "
    "with a concise query. This includes what an object is for, why something is there, who runs or works in a "
    "place, counts, dates and hours. 'Probably', 'likely' and 'typically' answers are guesses and are not allowed. "
    "For everything else (reactions, opinions, small talk, moving on, a request to guess, things already said) call "
    "reply. In reply, never say or offer that you will check, look up or search something: either call web_search "
    "now, or answer without it.")
_WEB_SEARCH_TOOL = {"type": "function", "function": {
    "name": "web_search",
    "description": "Search the web for a current/factual answer you don't know (specific dates, names, numbers, or "
                   "facts about people, papers, or places). Do NOT use for small talk or opinions.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "concise search query"}},
                   "required": ["query"]}}}


@app.route("/chat_search", methods=["POST"])
def chat_search_route():
    """Text mode, second half of a looked-up answer: run the search the chat model asked for (/chat returned
    "search"), then let the chat model say the answer in its own words, as the voice model does with /search."""
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    data = request.get_json(silent=True) or {}
    q = ((data.get("query") or "")).strip()
    sys_content = (data.get("instruction") or "").strip() or SYSTEM_PROMPT
    convo = to_openai_messages(data.get("messages", []))
    try:
        result = ""
        if q:
            result = answer_with_search(
                "You are Mimi, a tour-guide robot at Georgia Tech CODA. Briefly answer the visitor's question.",
                [{"role": "user", "content": q}])
        result = result or "Sorry, I couldn't find that right now."
        messages = [{"role": "system", "content": sys_content}] + convo + [{"role": "system", "content":
            "You have just looked this up for the visitor's last question. Search result: " + result + "\n"
            "Answer from this result in 1-2 short sentences (if it says it is not certain, say so too), then close "
            "the way the instructions above say. Do not say that you searched and do not repeat your filler line."}]
        return {"ok": True, "assistant": chat(messages, max_tokens=150), "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 200


@app.route("/search", methods=["POST"])
def search_route():
    """Voice-mode web search. The realtime model calls a web_search tool with a query; we run
    OpenAI's built-in web_search server-side (Responses API) and return a concise factual result,
    which the realtime model then voices in Mimi's own words."""
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    q = ((request.get_json(silent=True) or {}).get("query") or "").strip()
    if not q:
        return {"ok": True, "result": ""}
    try:
        result = answer_with_search(
            "You are Mimi, a tour-guide robot at Georgia Tech CODA. Briefly answer the visitor's question.",
            [{"role": "user", "content": q}])
        return {"ok": True, "result": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 200


# What Mimi may say about itself when a visitor asks: data/tour_content.json "robot_facts", the same list the
# page puts into the robot's instructions (app.js systemPrompt). Here it is for the opening words of the A/B
# line, which answer a question the visitor asked on arrival. Only these facts: anything else is "not sure".
ROBOT_FACTS = " ".join(TOUR.get("robot_facts") or [
    "Your name is Mimi. You are a tour-guide robot for the 6th floor of the CODA building at Georgia Tech."])
ROBOT_FACTS_NUMBERED = "\n".join(f"{i}. {t}" for i, t in enumerate(TOUR.get("robot_facts") or [], 1))


def _opening(text, fallback, max_words):
    """The generated opening line, held to its rules in code: the description follows it at once, so it carries no
    question and stays short. Sentences with a question mark are dropped; a line over max_words keeps only its
    first sentence; if that is still too long, or nothing is left, the fallback is used."""
    s = " ".join(str(text or "").split())
    parts = [p for p in re.findall(r"[^.!?]+[.!?]*", s) if p.strip() and "?" not in p]
    s = " ".join(p.strip() for p in parts)
    if len(s.split()) > max_words and parts:
        s = parts[0].strip()
    if not s or len(s.split()) > max_words:
        return fallback
    return s if s[-1] in ".!" else s + "."


@app.route("/generate_options", methods=["POST"])
def generate_options():
    """Build FF (Factual-Functional, A) and AS (Anecdotal-Social, B) options server-side."""
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    data = request.get_json(silent=True) or {}
    stop = STOPS.get(data.get("stop_name"))
    if not stop:
        return {"ok": False, "error": f"Unknown stop: {data.get('stop_name')}"}, 400

    recent = (data.get("recent_user_message") or "").strip()
    if stop.get("a") and stop.get("b"):
        # FIXED scripts (data/tour_content.json "a"/"b"): the place description is identical for every
        # visitor, so the A/B contrast is controlled. Only the short opening nod to the visitor's last
        # words is generated, one per persona.
        nod_a, nod_b = "Okay.", "Oh, nice!"
        # The robot's line the visitor was answering: the opening line continues that exchange.
        asked_by_robot = ""
        for m in reversed(data.get("messages") or []):
            if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("text") or "").strip():
                asked_by_robot = " ".join(str(m["text"]).split())[-300:]
                break
        if recent:
            try:
                # The model first says whether the visitor asked something and whether the robot's facts hold the
                # answer, then writes the line. "asked + unknown" gets fixed words here, so a guess never goes out.
                j = classify_json(
                    "A tour-guide robot has just arrived at a stop. Before it introduces the place it says ONE short "
                    "opening line in reply to what the visitor just said. Spoken English.\n"
                    + (f'The robot had just said: "{asked_by_robot}"\n' if asked_by_robot else "")
                    + f'Visitor just said: "{recent}"\n'
                    "What the robot knows about itself, one numbered item per topic ('you' = the robot):\n"
                    f"{ROBOT_FACTS_NUMBERED}\n"
                    "Step 1 - asked: true only when the visitor asks the robot something or asks it to do something. A "
                    "statement, an answer to the robot's own question, or a bare \"yeah\" is false. question: when asked "
                    "is true, copy that question or request word for word "
                    "(about the robot itself or anything else); \"\" when asked is false. If there are several, take the "
                    "last one.\n"
                    "Step 2 - fact: the number of the ONE item whose topic is what that question asks about. 0 when no "
                    "item is about it, and 0 when asked is false. Never pick an item on a different topic just "
                    "because it is also about the robot. Weight, height, speed, battery, price and other measurements "
                    "are 0 unless written. Do NOT guess a number, a maker, an ability or anything not written.\n"
                    "Step 3 - write the opening line twice:\n"
                    "- asked false: BOTH lines are what a human guide would say next after hearing that answer: a short "
                    "remark TO the visitor about THEIR answer (their situation, habit or view), in the robot's own "
                    "words. Rules for both:\n"
                    "  * Do NOT hand the visitor's words back: their phrase plus \"got it\", \"understood\", \"I see\", "
                    "\"okay\" or plus praise sounds like a recording. Rephrase, or say what follows from it.\n"
                    "  * Do NOT make a general statement about the world (\"X is a popular choice\", \"X can be "
                    "fun\"), and do NOT claim experiences, habits or tastes of the robot.\n"
                    "  * Use \"you\" or \"that\" naturally; contractions are fine. No new topic, no advice.\n"
                    "  The two lines must be clearly different in manner, so a listener can tell the two guides apart "
                    "from this one line:\n"
                    "  a = DRY and brief: 2-6 words that note the point as a plain fact, the way a busy professional "
                    "would. No interjection (ah, oh, gotcha, wow, nice), no praise, no feeling, opinion or sympathy "
                    "(nice, great, cool, love, fun, interesting, sounds, makes sense), no exclamation mark, no "
                    "\"for you\".\n"
                    "  b = WARM and personal: ONE sentence of 6-12 words that shows feeling about the visitor (delight, "
                    "sympathy, shared enthusiasm), usually with an interjection and an exclamation mark.\n"
                    "  Examples (robot asked / visitor said -> a | b):\n"
                    "  \"on your own or with others?\" / \"I just by myself\" -> \"A solo break, then.\" | \"Aw, a "
                    "little time just for you, I like that!\"\n"
                    "  \"sleek workspace or community space?\" / \"Yeah more sleek and clean\" -> \"More of a "
                    "workspace, then.\" | \"Right? It feels so neat in here, I love it!\"\n"
                    "  \"what brought you back?\" / \"I came here as a business trip\" -> \"Here for work, "
                    "then.\" | \"Oh, so work brought you our way, welcome back!\"\n"
                    "  \"do you drink coffee?\" / \"Like three cups a day\" -> \"A daily habit.\" | \"Wow, you "
                    "really run on coffee, don't you!\"\n"
                    "  \"stairs or elevator?\" / \"Elevator, my knee is not great\" -> \"Elevator it is.\" | \"Oh no, "
                    "we'll go easy on that knee today!\"\n"
                    "  Write new lines for this visitor; do not copy an example unless it truly fits. Vary how a line "
                    "begins.\n"
                    "  Only when their words have nothing to pick up (a bare \"yeah\", \"okay\", \"hmm\"): a = \"Okay.\", "
                    "b = \"Oh, nice!\"\n"
                    "- asked true, fact above 0: BOTH a and b must state the answer, taken from THAT item only and from "
                    "no other item; a nod alone is wrong. When the item says what to reply (for example that the "
                    "researcher can answer afterwards), that reply is the answer. a = the plain answer, one sentence, "
                    "at most 15 words, no emotion. b = the same answer said warmly, one sentence, at most 20 words; it "
                    "may also react to the other things they said. Do not make the item stronger than it is written.\n"
                    "- asked true, fact 0: a = \"Not sure, actually.\"; b = a warm, short way to say you are not sure.\n"
                    "Neither a nor b may contain a question or describe any place.\n"
                    'Respond ONLY with JSON: {"asked": true/false, "question": "...", "fact": 0, "a": "...", "b": "..."}',
                    model=OPENING_MODEL)
                nod_a = _opening(j.get("a"), nod_a, 16 if j.get("asked") is True else 8)
                nod_b = _opening(j.get("b"), nod_b, 22 if j.get("asked") is True else 14)
                if j.get("asked") is True and str(j.get("fact")).strip() in ("0", "None", ""):
                    nod_a, nod_b = "Not sure, actually.", "Hmm, I'm actually not sure about that one!"
            except Exception:
                pass
        return {"ok": True, "options": {"functional": f"{nod_a} {stop['a']}", "social": f"{nod_b} {stop['b']}"}}
    arrival = (
        f"CONTEXT: You have just physically ARRIVED at \"{stop['name']}\" with the visitor. This message MUST "
        f"contain THREE parts, in this order:\n"
        f"  (1) a SHORT nod to what the visitor just said (a few words — REQUIRED, do not skip it);\n"
        f"  (2) announce you've arrived at {stop['name']} and describe it using the key fact — this is the main "
        f"part and is REQUIRED;\n"
        f"  (3) close by asking whether they have any other questions about this spot, or would like to move on "
        f"to the next stop.\n"
        f"Key fact about {stop['name']}: {stop.get('ff', '')}\nBehind-the-scenes detail: {stop.get('as', '')}\n"
        f"The visitor's last message was: \"{recent}\" — keep the part-(1) nod brief and never let it crowd out "
        f"the description.\n"
        "Speak in plain, everyday spoken English - simple words, contractions, nothing literary or formal.\n"
        "Do NOT name or describe the next stop or any other location, and do NOT mention 'video'. "
        "Never invent user background."
    )
    base = [{"role": "system", "content": f"{SYSTEM_PROMPT}\n{arrival}"}] + to_openai_messages(data.get("messages", []))
    # The two personas DELIBERATELY differ in LENGTH as well as tone: FF is short and dry;
    # AS conveys the same fact PLUS a behind-the-scenes story, so it naturally runs longer.
    # The extra length is a real trade-off (richer but slower), not a free win for AS.
    ff_sys = {"role": "system", "content": (
        "PERSONA A - Factual-Functional: dry and efficient. Deliver all THREE parts plainly and briefly — a quick "
        "nod to the visitor, the key fact about the stop stated plainly (no story, emotion, or opinion), and a "
        "plain closing offering more questions or moving on. About 2-3 short sentences. The place fact is "
        "REQUIRED. Keep it noticeably brief, no warmth or flourish.")}
    as_sys = {"role": "system", "content": (
        "PERSONA B - Anecdotal-Social: warm and conversational. Deliver all THREE parts with warmth — a friendly "
        "nod to the visitor, the key fact PLUS the behind-the-scenes detail woven in like a little story, and a "
        "warm closing offering more questions or moving on. About 3-4 sentences. The place description (key fact "
        "+ detail) is REQUIRED. Clearly warmer and a bit longer than the factual version, but cut filler - no "
        "separate 'how lovely!' exclamation sentences.")}
    try:
        return {"ok": True, "options": {
            "functional": chat(base + [ff_sys], max_tokens=100),
            "social": chat(base + [as_sys], max_tokens=150)}}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 200


@app.route("/check_proceed", methods=["POST"])
def check_proceed():
    if not _have_key():
        return {"ok": False, "error": "Missing OPENAI_API_KEY"}, 500
    data = request.get_json(silent=True) or {}
    robot, user = data.get("robot_message", ""), data.get("user_message", "")
    # decision: "proceed" (start the walk), "stay", or "unclear" (the reply cannot be understood, e.g. speech
    # recognition misheard it). What the page does with "unclear" depends on the moment: at the start of the
    # tour it starts the tour; at a stop it waits for a second unclear reply in a row. wants_to_proceed is kept
    # for older pages still open in a browser.
    if not robot or not user:
        return {"ok": True, "decision": "stay", "wants_to_proceed": False}
    head = (
        "In a guided building tour a robot guide is talking with a visitor. Use the LAST robot message as context "
        "and judge the visitor's reply by meaning, not keywords. The reply may come from speech recognition and "
        "can be misheard.\n"
        f'Robot: "{robot}"\nVisitor: "{user}"\n'
    )
    if data.get("phase") == "pretour":
        rules = (
            "The robot has offered to START the tour. Classify the reply:\n"
            '- "stay": the visitor clearly DECLINES or asks to wait (no / not now / hold on), or asks the robot a '
            "question or asks for something before starting.\n"
            '- "proceed": the visitor agrees in any way (yes / sure / okay / sounds good / let\'s go) or asks to get going.\n'
            '- "unclear": the reply cannot be understood or does not respond to the offer at all (garbled or misheard '
            "speech, a fragment, unrelated words).\n"
        )
    else:
        rules = (
            "The visitor is at a stop and can ask about it or move on to the next stop. Classify the reply:\n"
            '- "proceed": the visitor clearly chooses to move on or says they are DONE with this spot (no more questions / '
            "I'm good / nothing else / let's go / next). A plain 'no' in reply to 'any questions, or shall we move on?' "
            "means no questions, so it is proceed. If the robot asked a SIMPLE yes/no ('shall we head to the next stop?', "
            "'ready to move on?') and the visitor agrees, it is proceed.\n"
            '- "stay": the visitor asks a question, comments on the place, answers a question the robot asked, asks to wait or '
            "to stay, or declines to move on. CRITICAL: if the robot asked BOTH options at once ('do you have any questions "
            "about this spot, OR would you like to move on?') a bare 'yes' / 'yeah' / 'sure' / 'okay' is ambiguous and most "
            "likely means 'yes, I have a question', so it is stay.\n"
            '- "unclear": the reply cannot be understood (garbled or misheard speech, a fragment, unrelated words) and you '
            "cannot tell whether it is a question or a wish to move on.\n"
        )
    prompt = head + rules + 'Respond ONLY with JSON: {"decision": "proceed" | "stay" | "unclear"}.'
    try:
        dec = str(classify_json(prompt).get("decision", "stay")).strip().lower()
        if dec not in ("proceed", "stay", "unclear"):
            dec = "stay"
        return {"ok": True, "decision": dec, "wants_to_proceed": dec == "proceed"}
    except Exception as e:
        return {"ok": True, "decision": "stay", "wants_to_proceed": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Deploy persona predictor ("ours", in ml/)
# ---------------------------------------------------------------------------
_ours = None


def get_ours():
    """Deploy predictor "ours+": walking talk (earlier walks, this walk) -> text-embedding-3-small 64-d -> logistic (ml/embed_predictor.py)."""
    global _ours
    if _ours is None:
        from embed_predictor import EmbedPredictor
        _ours = EmbedPredictor(openai_client)
    return _ours


@app.route("/predict_persona", methods=["POST"])
def predict_persona():
    data = request.json or {}
    try:
        walk = data.get("walk")
        if isinstance(walk, dict):   # walking talk only: {"past": [...], "current": [...]}
            txt = lambda k: [str(x) for x in (walk.get(k) or []) if isinstance(x, str)]
            return {"ok": True, **get_ours().predict(past=txt("past"), current=txt("current"))}
        turns = data.get("transcript") or []   # a page loaded before the walking-talk change
        users = [t.get("text", "") for t in turns if t.get("role") == "user"]
        return {"ok": True, **get_ours().predict(users)}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 500


# The three routes below read a session file, change it and write it back. Two requests for the same
# session can arrive together (e.g. a save on "Next" and the final "Submit"), so they run one at a time.
_SESSION_LOCK = threading.Lock()


def _session_locked(fn):
    @wraps(fn)
    def inner(*a, **k):
        with _SESSION_LOCK:
            return fn(*a, **k)
    return inner


@app.route("/save_persona_datapoint", methods=["POST"])
@_session_locked
def save_persona_datapoint():
    data = request.json or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": False, "error": "Datapoints are only saved in a study session (mode collection or evaluation)."}, 403
    required = {"episode_id", "stop_id", "stop_name", "label"}
    missing = required - set(data)
    if missing:
        return {"ok": False, "error": f"Missing fields: {missing}"}, 400

    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stop_entry = {"stop_id": data["stop_id"], "stop_name": data["stop_name"],
                  "modality": data.get("modality", "unknown"),
                  "transcript": data.get("transcript", []),
                  # visitor turns BEFORE this stop's choice = exactly the model input for this label
                  "visitor_turns": data.get("visitor_turns"),
                  # walking talk only = the model input: {"past": lines on earlier walks, "current": lines on this walk}
                  "walk_turns": ({k: [str(x) for x in (data["walk_turns"].get(k) or []) if isinstance(x, str)] for k in ("past", "current")}
                                 if isinstance(data.get("walk_turns"), dict) else None),
                  "label": data["label"],
                  # "chosen" by the visitor (Data Collection Study) or "predicted" by the model (Evaluation Study)
                  "label_source": "predicted" if _STUDY.get() == "evaluation" else "chosen",
                  # what the predictor said at this stop (logged only; never shown or used in research mode)
                  "predicted_label": data.get("predicted_label") if data.get("predicted_label") in ("A", "B") else None,
                  "predicted": {k: v for k, v in (data.get("predicted") or {}).items()
                                if isinstance(v, (int, float, bool, str)) and len(str(v)) < 80}
                               if isinstance(data.get("predicted"), dict) else None,
                  # 1-7 self-reports asked right before this stop's persona box (None if skipped)
                  "interest": _likert(data.get("interest")), "fatigue": _likert(data.get("fatigue")),
                  "created_at": created_at}
    try:
        # PER-SESSION FILE: each browser session (unique episode_id UUID) writes ONLY its own file
        # under data/sessions/, so any number of concurrent participants never touch a shared file ->
        # no lost-update race. Aggregate later by reading all files in data/sessions/.
        ep_id = data["episode_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{safe_id}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": ep_id,
                  "user_name": data.get("user_name", f"web_user_{str(ep_id)[:8]}"),
                  "user_profile": data.get("user_profile", "Collected from web UI session"),
                  "stops": []}
        stops = ep.setdefault("stops", [])
        for i, s in enumerate(stops):
            if str(s.get("stop_id")) == str(data["stop_id"]):
                stops[i] = stop_entry
                break
        else:
            stops.append(stop_entry)
        stops.sort(key=lambda s: int(s["stop_id"]) if str(s.get("stop_id", "")).isdigit() else 999)
        _write_ep(path, ep)
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500

    return {"ok": True, "created_at": created_at}


def _likert(v):
    """A 1-7 rating, or None."""
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if 1 <= v <= 7 else None


@app.route("/save_stop_rating", methods=["POST"])
@_session_locked
def save_stop_rating():
    """Interest / tiredness ratings asked before each persona box (practice stop included).
    Stored in the session file under "ratings", one entry per stop."""
    data = request.json or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": False, "error": "Ratings are only saved in a study session (mode collection or evaluation)."}, 403
    interest, fatigue = _likert(data.get("interest")), _likert(data.get("fatigue"))
    if not data.get("episode_id") or not data.get("stop_name") or interest is None or fatigue is None:
        return {"ok": False, "error": "Need episode_id, stop_name, interest (1-7) and fatigue (1-7)."}, 400
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {"stop_id": data.get("stop_id"), "stop_name": data["stop_name"],
             "practice": bool(data.get("practice")), "modality": data.get("modality", "unknown"),
             "interest": interest, "fatigue": fatigue, "created_at": created_at}
    try:
        ep_id = data["episode_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{safe_id}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": ep_id,
                  "user_name": data.get("user_name", f"web_user_{str(ep_id)[:8]}"),
                  "user_profile": data.get("user_profile", "Collected from web UI session"),
                  "stops": []}
        ratings = [r for r in ep.get("ratings", []) if r.get("stop_name") != entry["stop_name"]]
        ratings.append(entry)
        ep["ratings"] = ratings
        _write_ep(path, ep)
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    return {"ok": True, "created_at": created_at}


@app.route("/save_pre_survey", methods=["POST"])
@_session_locked
def save_pre_survey():
    """Pre-survey shown before the consent form: about-you items and the ten TIPI items (1-7).
    Stored in the session file under "pre_survey"; each save replaces the one before ("completed" is
    true once every question was answered). The Big Five scores follow Gosling et al. (2003):
    each trait is the mean of one item and one reverse-scored item."""
    data = request.json or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": False, "error": "The pre-survey is only saved in a study session (mode collection or evaluation)."}, 403
    a = data.get("answers")
    if not data.get("episode_id") or not isinstance(a, dict):
        return {"ok": False, "error": "Need episode_id and answers."}, 400

    def s(v, n):
        return None if v is None else str(v)[:n]

    def i(v, lo, hi):
        try:
            v = int(v)
        except (TypeError, ValueError):
            return None
        return v if lo <= v <= hi else None

    tipi = [i(v, 1, 7) for v in (a.get("tipi") or [])[:10]]
    tipi += [None] * (10 - len(tipi))
    big5 = None
    if all(v is not None for v in tipi):
        r = lambda v: 8 - v
        big5 = {"extraversion": (tipi[0] + r(tipi[5])) / 2, "agreeableness": (r(tipi[1]) + tipi[6]) / 2,
                "conscientiousness": (tipi[2] + r(tipi[7])) / 2, "emotional_stability": (r(tipi[3]) + tipi[8]) / 2,
                "openness": (tipi[4] + r(tipi[9])) / 2}
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {"completed": bool(data.get("completed")), "full_name": s(a.get("full_name") or data.get("user_name"), 80), "email": s(a.get("email"), 120),
             "age": i(a.get("age"), 1, 120),
             "gender": a.get("gender") if a.get("gender") in ("Male", "Female", "Prefer not to say") else None,
             "robot_experience": a.get("robot_experience") if a.get("robot_experience") in ("Yes", "No") else None,
             "coda_familiarity": i(a.get("coda_familiarity"), 1, 7), "guide_preference": i(a.get("guide_preference"), 1, 7),
             "tipi": tipi, "big5": big5, "created_at": created_at}
    try:
        ep_id = data["episode_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{safe_id}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": ep_id,
                  "user_name": data.get("user_name") or f"web_user_{str(ep_id)[:8]}",
                  "user_profile": "Collected from web UI session", "stops": []}
        ep["pre_survey"] = entry
        _write_ep(path, ep)
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    return {"ok": True, "created_at": created_at}


@app.route("/save_post_survey", methods=["POST"])
@_session_locked
def save_post_survey():
    """Post-survey shown after End Tour: the open-ended answers, plus the persona choices the participant
    was shown. Stored in the session file under "post_survey"; each save replaces the one before
    (the page saves on every part, "completed" is true only for the final Submit)."""
    data = request.json or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": False, "error": "The post-survey is only saved in a study session (mode collection or evaluation)."}, 403
    if not data.get("episode_id") or not isinstance(data.get("answers"), list):
        return {"ok": False, "error": "Need episode_id and answers."}, 400
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    answers = [{"key": str(a.get("key", ""))[:40], "question": str(a.get("question", ""))[:600],
                "shown": bool(a.get("shown", True)), "answer": str(a.get("answer", ""))[:6000],
                "has_audio": bool(a.get("has_audio"))}   # the recording itself: ep["post_survey_audio"][key]
               for a in data["answers"][:30] if isinstance(a, dict)]
    choices = [{"stop_id": c.get("stop_id"), "stop_name": str(c.get("stop_name", ""))[:80],
                "label": c.get("label") if c.get("label") in ("A", "B") else None}
               for c in (data.get("choices") or [])[:40] if isinstance(c, dict)]
    entry = {"completed": bool(data.get("completed")), "part": data.get("part"),
             "modality": data.get("modality", "unknown"),
             "count_A": data.get("count_A"), "count_B": data.get("count_B"), "switched": bool(data.get("switched")),
             "ended_early": bool(data.get("ended_early")),   # a time or token limit stopped the tour before the last stop
             "choices": choices, "answers": answers, "created_at": created_at}
    try:
        ep_id = data["episode_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{safe_id}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": ep_id,
                  "user_name": data.get("user_name", f"web_user_{str(ep_id)[:8]}"),
                  "user_profile": data.get("user_profile", "Collected from web UI session"),
                  "stops": []}
        ep["post_survey"] = entry
        _write_ep(path, ep)
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    return {"ok": True, "created_at": created_at}


# ---------------------------------------------------------------------------
# Post-survey voice answers. The page records each answer as a 16 kHz mono WAV and uploads it here.
# The file is kept under data/survey_audio/<session>/<question key>.wav (git-ignored, like the rest of
# data/), and the session file gets ep["post_survey_audio"][key] = {file, seconds, stt_status,
# transcript, ...}. Transcription is done by the STT sidecar (stt_server.py); while it is not running
# the entry stays "pending" and is retried, so no recording is lost.
def _audio_dir() -> Path: return study_dir() / "survey_audio"
STT_URL = os.environ.get("STT_URL", "http://127.0.0.1:5006")
# STT_URL=off (a server without a GPU): recordings are only stored, as "pending". They are downloaded
# with fetch_data.py and transcribed on the lab machine with stt_batch.py.
STT_ENABLED = STT_URL.strip().lower() not in ("", "off", "none", "0")
_STT_JOBS: "queue.Queue[tuple]" = queue.Queue()
_STT_STARTED = threading.Event()


def _replace(tmp, dest):
    """os.replace, retried: a sync client (Dropbox) can hold the file for a moment on Windows."""
    for i in range(20):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.25)


def _safe_ep(ep_id) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"


# Participant IDs. Each person gets P001, P002, ... the first time one of their session files is written.
# The ID goes into the session file ("participant_id"); the name -> ID table is kept apart from the
# session files in data/participants/registry.json. The same name (case and spacing ignored) gets the
# same ID again. Test names (zz...) and unnamed sessions get no ID.
def _pfile() -> Path: return study_dir() / "participants" / "registry.json"
_PID_LOCK = threading.Lock()


def _known_id_key(key):
    """A participant ID typed in place of the name ("P002", e.g. in a link for a second session, so that the link
    carries no name) stands for the person who already has that ID: returns that person's registry key, else key."""
    if re.fullmatch(r"[pe]\d{3,}", key or "") and _pfile().exists():
        for p in json.loads(_pfile().read_text(encoding="utf-8")).get("people", []):
            if str(p.get("participant_id") or "").lower() == key:
                return p.get("key") or key
    return key


def _participant_id(name, ep_id):
    key = _known_id_key(re.sub(r"\s+", " ", str(name or "")).strip().lower())
    if not key or key.startswith("zz") or key.startswith("web_user_"):
        return None
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _PID_LOCK:
        reg = {"people": []}
        if _pfile().exists():
            reg = json.loads(_pfile().read_text(encoding="utf-8"))   # unreadable: raise, never renumber
        people = reg.setdefault("people", [])
        me = next((p for p in people if p.get("key") == key), None)
        if me is None:
            pre = STUDY_ID_PREFIX.get(_STUDY.get(), "P")
            given = re.fullmatch(pre.lower() + r"(\d{3})", key)   # the researcher typed an ID as the name
            used = {p.get("participant_id") for p in people}
            if given and key.upper() not in used:
                pid = key.upper()
            else:
                n = max([int(u[1:]) for u in used if u and re.fullmatch(pre + r"\d{3,}", u)] + [0]) + 1
                pid = f"{pre}{n:03d}"
            me = {"participant_id": pid, "key": key, "name": str(name).strip()[:120], "episodes": [], "created_at": now}
            people.append(me)
        if ep_id and str(ep_id) not in me["episodes"]:
            me["episodes"].append(str(ep_id))
        elif ep_id:
            return me["participant_id"]
        _pfile().parent.mkdir(parents=True, exist_ok=True)
        tmp = _pfile().with_name(_pfile().name + ".part")
        tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        _replace(tmp, _pfile())
        return me["participant_id"]


# Order of the two personas on the screen, counterbalanced BETWEEN participants. The data always says
# A = Functional, B = Social. What changes is what the participant sees:
#   standard: left "A" = Functional, right "B" = Social   (P001 and P002 ran like this)
#   swapped:  left "A" = Social,     right "B" = Functional
# and the same order is used for that person in the practice and in the main tour. A new person gets the
# order that fewer people have had so far (a tie: standard), so the two stay balanced; people already in the
# registry without an entry here count as standard. Kept by name in data/participants/ab_order.json; the
# session file gets "ab_order". Test names (zz...) are not counted: standard unless the URL has ?swap=1.
def _abfile() -> Path: return study_dir() / "participants" / "ab_order.json"


def _name_key(name):
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def _ab_swap(name, forced=None, assign=True):
    key = _known_id_key(_name_key(name))
    if not key or key.startswith("zz") or key.startswith("web_user_"):
        return str(forced or "") == "1"
    with _PID_LOCK:
        orders = {}
        if _abfile().exists():
            orders = json.loads(_abfile().read_text(encoding="utf-8")).get("people", {})
        if key in orders:
            return bool(orders[key].get("swap"))
        if not assign:
            return False
        known = set()
        if _pfile().exists():
            known = {p.get("key") for p in json.loads(_pfile().read_text(encoding="utf-8")).get("people", [])}
        swapped = sum(1 for v in orders.values() if v.get("swap"))
        standard = sum(1 for v in orders.values() if not v.get("swap")) + len(known - set(orders))
        swap = swapped < standard and key not in known   # someone who already took part without an entry ran the standard order
        orders[key] = {"swap": swap, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _abfile().parent.mkdir(parents=True, exist_ok=True)
        tmp = _abfile().with_name(_abfile().name + ".part")
        tmp.write_text(json.dumps({"people": orders}, ensure_ascii=False, indent=2), encoding="utf-8")
        _replace(tmp, _abfile())
        return swap


def _write_ep(path, ep):
    """Write a session file: stamp the participant ID, write to a temporary file, then swap it in, so a
    crash in the middle of a write cannot leave a half-written session file."""
    if not ep.get("participant_id"):
        try:
            pid = _participant_id(ep.get("user_name"), ep.get("episode_id"))
            if pid:
                ep["participant_id"] = pid
        except Exception as e:
            print(f"[participants] no ID assigned: {e}", flush=True)
    if _STUDY.get() == "evaluation":
        ep["study"] = "evaluation"      # the robot picked the persona: "label" of a stop is the persona it USED
        ep.setdefault("ab_order", "none")   # no persona box in this study, so no left/right order
    if not ep.get("ab_order"):
        try:
            if _name_key(ep.get("user_name")).startswith("zz"):
                q = str(((ep.get("log") or {}).get("client") or {}).get("ab_order") or "")
                if q:
                    ep["ab_order"] = q
            else:
                ep["ab_order"] = "swapped" if _ab_swap(ep.get("user_name"), assign=False) else "standard"
        except Exception as e:
            print(f"[ab_order] not stamped: {e}", flush=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.part")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(ep, ensure_ascii=False, indent=2))
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def _edit_survey_audio(ep_id, fn, create=None):
    """Run fn(ep["post_survey_audio"]) on the session file under the session lock and write it back."""
    with _SESSION_LOCK:
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{_safe_ep(ep_id)}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            if create is None:
                return
            ep = create
        fn(ep.setdefault("post_survey_audio", {}))
        _write_ep(path, ep)


def _stt_worker():
    while True:
        ep_id, key, token, wav = _STT_JOBS.get()
        upd = None
        try:
            req = urllib.request.Request(STT_URL + "/transcribe", data=json.dumps({"path": str(wav)}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                out = json.loads(r.read().decode("utf-8"))
            upd = {"stt_status": "done", "transcript": str(out.get("text", "")), "stt_model": out.get("model"),
                   "transcribed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        except urllib.error.HTTPError as e:   # the sidecar answered with an error for this file
            try:
                msg = json.loads(e.read().decode("utf-8")).get("error", "")
            except Exception:
                msg = str(e)
            upd = {"stt_status": "error", "stt_error": str(msg)[:300]}
        except Exception:   # sidecar not running or not reachable: keep "pending", try again later
            time.sleep(30)
            _STT_JOBS.put((ep_id, key, token, wav))
            continue

        def apply(d, key=key, token=token, upd=upd):
            if isinstance(d.get(key), dict) and d[key].get("uploaded_at") == token:   # not re-recorded meanwhile
                d[key].pop("stt_error", None)
                d[key].update(upd)
        try:
            _edit_survey_audio(ep_id, apply)
        except Exception as e:
            print(f"[stt] could not store the transcript for {ep_id}/{key}: {e}", flush=True)


def _stt_start():
    """Start the worker once, and queue every recording that is still waiting for a transcript."""
    if not STT_ENABLED or _STT_STARTED.is_set():
        return
    _STT_STARTED.set()
    threading.Thread(target=_stt_worker, daemon=True).start()
    try:
        for p in sorted((study_dir() / "sessions").glob("web_episodes_*.json")):
            try:
                ep = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for key, a in (ep.get("post_survey_audio") or {}).items():
                wav = _audio_dir() / str(a.get("file", "")) if isinstance(a, dict) else None
                if wav and a.get("stt_status") == "pending" and wav.is_file():
                    _STT_JOBS.put((ep.get("episode_id"), key, a.get("uploaded_at"), wav))
    except Exception as e:
        print(f"[stt] pending scan failed: {e}", flush=True)


@app.route("/save_survey_audio", methods=["POST"])
def save_survey_audio():
    """One recorded post-survey answer (multipart: episode_id, key, seconds, file = WAV).
    A new recording for the same question replaces the earlier one."""
    f = request.files.get("file")
    ep_id = request.form.get("episode_id", "")
    key = request.form.get("key", "")
    if _study_name(request.form.get("mode")) is None:
        return {"ok": False, "error": "Recordings are only saved in a study session (mode collection or evaluation)."}, 403
    if not f or not ep_id or not re.fullmatch(r"[a-z0-9_]{1,40}", key):
        return {"ok": False, "error": "Need episode_id, key and file."}, 400
    blob = f.read(40 * 1024 * 1024 + 1)
    if len(blob) > 40 * 1024 * 1024:
        return {"ok": False, "error": "Recording is too long."}, 413
    if len(blob) < 44 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        return {"ok": False, "error": "Expected a WAV file."}, 400
    try:
        seconds = round(max(0.0, min(float(request.form.get("seconds", 0)), 3600.0)), 2)
    except ValueError:
        seconds = 0.0
    token = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + f"-{time.time_ns() % 1000000:06d}"
    try:
        folder = _audio_dir() / _safe_ep(ep_id)
        folder.mkdir(parents=True, exist_ok=True)
        wav = folder / f"{key}.wav"
        tmp = folder / f"{key}.wav.part"
        tmp.write_bytes(blob)
        _replace(tmp, wav)
        entry = {"file": f"{_safe_ep(ep_id)}/{key}.wav", "seconds": seconds, "bytes": len(blob),
                 "uploaded_at": token, "stt_status": "pending", "transcript": None}
        _edit_survey_audio(ep_id, lambda d: d.__setitem__(key, entry),
                           create={"episode_id": ep_id,
                                   "user_name": request.form.get("user_name") or f"web_user_{str(ep_id)[:8]}",
                                   "user_profile": "Collected from web UI session", "stops": []})
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    if STT_ENABLED:
        _stt_start()
        _STT_JOBS.put((ep_id, key, token, wav))
    return {"ok": True, "uploaded_at": token}


# Download of the collected data (sessions, survey recordings, signed consents) as one zip, for a server
# whose files cannot be reached otherwise. Off unless ADMIN_KEY is set in the environment; the key is
# sent in the X-Admin-Key header (fetch_data.py does this), never in the URL.
ADMIN_KEY = os.environ.get("ADMIN_KEY", "")


@app.route("/save_session_log", methods=["POST"])
@_session_locked
def save_session_log():
    """Timestamped log of one session, appended to its session file:
    "conversation" = every chat line (role, text, t = ms since 1970, at = ISO time, stop, phase), also the
    lines after each A/B choice and at the last stop; "events" = screen changes, clicks, app markers, errors.
    The browser sends only new entries with the index they start at, so a repeated request changes nothing."""
    data = request.get_json(silent=True) or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": False, "error": "The session log is only saved in a study session (mode collection or evaluation)."}, 403
    msgs, evs = data.get("messages") or [], data.get("events") or []
    if not data.get("episode_id") or not isinstance(msgs, list) or not isinstance(evs, list):
        return {"ok": False, "error": "Need episode_id, messages and events."}, 400

    def num(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def flat(d, n=12):
        out = {}
        for k, v in list(d.items())[:n]:
            if isinstance(v, str):
                out[str(k)[:24]] = v[:300]
            elif v is None or isinstance(v, (int, float, bool)):
                out[str(k)[:24]] = v
        return out

    new_m = [{"role": "robot" if m.get("role") == "robot" else "user", "text": str(m.get("text") or "")[:8000],
              "t": num(m.get("t")), "at": str(m.get("at") or "")[:30],
              "stop": None if m.get("stop") is None else str(m.get("stop"))[:60], "phase": str(m.get("phase") or "")[:20]}
             for m in msgs[:2000] if isinstance(m, dict)]
    new_e = [flat(e) for e in evs[:5000] if isinstance(e, dict)]
    try:
        mf, ef = int(data.get("msg_from", 0)), int(data.get("ev_from", 0))
    except (TypeError, ValueError):
        return {"ok": False, "error": "msg_from and ev_from must be numbers."}, 400
    try:
        ep_id = data["episode_id"]
        sess_dir = study_dir() / "sessions"
        sess_dir.mkdir(exist_ok=True)
        path = sess_dir / f"web_episodes_{_safe_ep(ep_id)}.json"
        ep = None
        if path.exists():
            try:
                ep = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": ep_id,
                  "user_name": data.get("user_name") or f"web_user_{str(ep_id)[:8]}",
                  "user_profile": "Collected from web UI session", "stops": []}
        conv, ev = ep.setdefault("conversation", []), ep.setdefault("events", [])
        if mf < 0 or ef < 0 or mf > len(conv) or ef > len(ev):
            return {"ok": False, "have_m": len(conv), "have_e": len(ev)}
        conv[mf:] = new_m
        ev[ef:] = new_e
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta = ep.setdefault("log", {"started_at": now})
        if isinstance(data.get("client"), dict):
            meta["client"] = flat(data["client"])
        meta["updated_at"] = now
        _write_ep(path, ep)
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    return {"ok": True, "messages": len(conv), "events": len(ev)}


# ---------------------------------------------------------------------------
# Coming back under the same name (or the same ID link) within RESUME_HOURS. After the study overview and the
# microphone check the page asks /resume_check what the visitor's last session was, and offers one of three things:
#   "before_practice"  it stopped before the practice stop began  -> go on where they left off: the SAME session
#                      continues, the steps already done (pre-survey, consent) are not asked again;
#   "tour"             it stopped during the practice stop or the main tour -> start again from the practice
#                      session: a NEW session, which takes over the pre-survey and the signed consent of the old
#                      one (/resume_restart), so only the tour is done again. The old session stays as it is;
#   "post_survey"      the tour was finished but the post-survey was not -> go on with the post-survey in the SAME
#                      session, with the answers saved so far.
# A finished session (post-survey submitted) offers nothing: the visitor starts a new session, as before.
# ---------------------------------------------------------------------------
RESUME_HOURS = 24


def _resume_state(ep: dict) -> dict:
    """What is done in a session and which offer (kind) it allows; kind None = nothing saved in it yet."""
    ep_id = str(ep.get("episode_id") or "")
    events = [e for e in (ep.get("events") or []) if isinstance(e, dict)]
    screens = [str(e.get("screen") or "") for e in events if e.get("type") == "screen"]
    began = (any(x.startswith("tour:") for x in screens) or bool(ep.get("stops")) or bool(ep.get("ratings"))
             or any(e.get("type") in ("choice", "assigned") or (e.get("type") == "walk" and e.get("k") in ("start", "end", "video_play"))
                    for e in events))   # not the "walk" events of fetching videos ahead
    pre, post = ep.get("pre_survey") or {}, ep.get("post_survey") or {}
    tour_over = bool(post) or any(x.startswith("surveyGate") or x in ("thanksGate", "tour:ended") for x in screens)
    signed = bool(ep_id) and _consent_dir().exists() and any(_consent_dir().glob(f"consent_*_{_safe_ep(ep_id)}.pdf"))
    kind = ("complete" if post.get("completed") else "post_survey" if tour_over else "tour" if began
            else "before_practice" if (pre.get("completed") or signed) else None)
    st = {"episode_id": ep_id, "kind": kind, "pre_done": bool(pre.get("completed")), "consent_done": signed,
          "full_name": str(pre.get("full_name") or "")[:80],   # the name confirmed in the pre-survey (printed on the consent form)
          "n_events": len(ep.get("events") or []), "n_messages": len(ep.get("conversation") or []),
          "last_screen": screens[-1] if screens else ""}
    if kind == "post_survey":
        st["choices"] = {str(x.get("stop_name")): x.get("label") for x in (ep.get("stops") or [])
                         if isinstance(x, dict) and x.get("label") in ("A", "B")}
        st["post_part"] = post.get("part") if isinstance(post.get("part"), int) else 1
        st["post_answers"] = [{"key": a.get("key"), "answer": a.get("answer") or "", "has_audio": bool(a.get("has_audio"))}
                              for a in (post.get("answers") or []) if isinstance(a, dict)]
        st["ended_early"] = bool(post.get("ended_early"))
    return st


def _last_session(name, own: str = ""):
    """(mtime, state) of the person's newest session within RESUME_HOURS that has something saved; None if none.
    Sessions that only opened the page are passed over. `own` = the asking page's own session id, left out."""
    key = _known_id_key(_name_key(name))
    sess = study_dir() / "sessions"
    if not key or not sess.exists():
        return None
    now, found = time.time(), []
    for p in sess.glob("web_episodes_*.json"):
        m = p.stat().st_mtime
        if now - m > RESUME_HOURS * 3600:
            continue
        try:
            ep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ep_id = _safe_ep(ep.get("episode_id") or "")
        if ep_id and ep_id != own and not ep.get("superseded_by") and _known_id_key(_name_key(ep.get("user_name"))) == key:
            found.append((m, ep))
    for m, ep in sorted(found, key=lambda x: -x[0]):
        st = _resume_state(ep)
        if st["kind"]:
            return m, st
    return None


@app.route("/resume_check", methods=["POST"])
@_session_locked
def resume_check():
    """{"user_name", "episode_id" (this page's own id)} -> {"ok", "resume": state with "kind", or None}.
    The study comes from the request, as for every save."""
    data = request.get_json(silent=True) or {}
    if _study_name(data.get("mode")) is None:
        return {"ok": True, "resume": None}
    try:
        own = _safe_ep(data["episode_id"]) if data.get("episode_id") else ""   # _safe_ep("") is "unknown", not ""
        last = _last_session(data.get("user_name"), own)
        if not last or last[1]["kind"] == "complete":
            return {"ok": True, "resume": None}
        st = last[1]
        st["last_at"] = _et_clock(last[0])
        return {"ok": True, "resume": st}
    except Exception as e:
        print(f"[resume] check failed: {e}", flush=True)
        return {"ok": True, "resume": None}


@app.route("/resume_restart", methods=["POST"])
@_session_locked
def resume_restart():
    """Start again from the practice session: {"user_name", "episode_id" (the new session), "from" (the old one)}.
    The new session file gets the old one's pre-survey, and the signed consent is filed under the new id too.
    The old session is kept and marked "superseded_by". -> {"ok", "pre_done", "consent_done", "full_name"}"""
    data = request.get_json(silent=True) or {}
    if _study_name(data.get("mode")) is None or not data.get("episode_id") or not data.get("from"):
        return {"ok": False, "error": "Need episode_id and from."}, 400
    try:
        new_id, old_id = _safe_ep(data["episode_id"]), _safe_ep(data["from"])
        last = _last_session(data.get("user_name"), new_id)
        if not last or last[1]["episode_id"] != old_id or last[1]["kind"] != "tour":
            return {"ok": False, "error": "That session cannot be started again."}, 409
        sess = study_dir() / "sessions"
        old_path, new_path = sess / f"web_episodes_{old_id}.json", sess / f"web_episodes_{new_id}.json"
        old = json.loads(old_path.read_text(encoding="utf-8"))
        ep = None
        if new_path.exists():
            try:
                ep = json.loads(new_path.read_text(encoding="utf-8"))
            except Exception:
                ep = None
        if not isinstance(ep, dict):
            ep = {"episode_id": data["episode_id"], "user_name": data.get("user_name") or old.get("user_name"),
                  "user_profile": "Collected from web UI session", "stops": []}
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ep["restarted_from"] = {"episode_id": old.get("episode_id"), "at": now, "last_screen": last[1]["last_screen"]}
        if old.get("pre_survey"):
            ep["pre_survey"] = json.loads(json.dumps(old["pre_survey"]))
            ep["pre_survey"]["copied_from"] = old.get("episode_id")
        signed = False
        if _consent_dir().exists():
            for f in sorted(_consent_dir().glob(f"consent_*_{old_id}.pdf")):
                copy = f.with_name(f.name[: -len(f"{old_id}.pdf")] + f"{new_id}.pdf")
                copy.write_bytes(f.read_bytes())
                with (_consent_dir() / "index.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"episode_id": data["episode_id"], "file": copy.name, "copied_from": old.get("episode_id"),
                                         "saved_at_utc": now}, ensure_ascii=False) + "\n")
                signed = True
        _write_ep(new_path, ep)
        old["superseded_by"] = {"episode_id": data["episode_id"], "at": now}
        _write_ep(old_path, old)
        return {"ok": True, "pre_done": bool((ep.get("pre_survey") or {}).get("completed")), "consent_done": signed,
                "full_name": last[1]["full_name"]}
    except Exception as e:
        print(f"[resume] restart failed: {e}", flush=True)
        return {"ok": False, "error": "restart failed"}, 500


@app.route("/admin/export", methods=["POST"])
def admin_export():
    if not ADMIN_KEY:
        abort(404)
    if not hmac.compare_digest(request.headers.get("X-Admin-Key", "").encode("utf-8"), ADMIN_KEY.encode("utf-8")):
        abort(403)
    want = [w for w in str(request.form.get("what") or "sessions,survey_audio,consents,participants,raw").split(",")
            if w in ("sessions", "survey_audio", "consents", "participants", "raw")]
    tmp = tempfile.NamedTemporaryFile(prefix="export_", suffix=".zip", delete=False)
    tmp.close()
    with _SESSION_LOCK, zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in want:
            base = study_dir() / sub
            if base.is_dir():
                for p in sorted(base.rglob("*")):
                    if p.is_file() and not p.name.endswith(".part"):
                        z.write(p, p.relative_to(study_dir()).as_posix())
    name = "tour_data_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime()) + ".zip"
    resp = send_file(tmp.name, mimetype="application/zip", as_attachment=True, download_name=name)
    resp.headers["X-Study"] = _STUDY.get()   # fetch_data.py checks it got the study it asked for
    resp.call_on_close(lambda: os.path.exists(tmp.name) and os.remove(tmp.name))
    return resp


@app.route("/survey_audio_status")
def survey_audio_status():
    """Transcription state of one session's recordings (admin / testing)."""
    ep_id = request.args.get("episode_id", "")
    path = study_dir() / "sessions" / f"web_episodes_{_safe_ep(ep_id)}.json"
    try:
        ep = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"ok": False, "error": "no such session"}, 404
    return {"ok": True, "audio": ep.get("post_survey_audio") or {}}



# ---------------------------------------------------------------------------
# Consent form (research mode): the participant signs on screen; the name, signature and date are
# written onto page 4 of static/consent/consent_form.pdf and the signed copy is kept in data/consents/.
# The "Person Obtaining Consent" lines get the researcher's signature picture and the same date.
# ---------------------------------------------------------------------------
CONSENT_PDF = APP_ROOT / "static" / "consent" / "consent_form.pdf"
# Evaluation Study: its own approved form (IRB "Tour_guide_robot_Consent_Virtual_Evaluation"; the IRB copy with the
# yellow marking taken out, text unchanged). The signature lines sit at the same places on page 4 in both forms.
CONSENT_PDF_EVALUATION = APP_ROOT / "static" / "consent" / "consent_form_evaluation.pdf"


def _consent_pdf() -> Path:
    return CONSENT_PDF_EVALUATION if _STUDY.get() == "evaluation" and CONSENT_PDF_EVALUATION.exists() else CONSENT_PDF
def _consent_dir() -> Path: return study_dir() / "consents"
# "Person Obtaining Consent": the researcher's name in a script font (a picture, baseline at 70% of its height)
CONSENT_RESEARCHER_SIG = APP_ROOT / "static" / "consent" / "researcher_signature.jpg"
_C_RSIG = (78.0, 462.0, 40.0)                # x, y of the signature line, picture height
_C_RDATE = (74.0, 407.2)                     # baseline of the researcher's date
# Page 4 positions in PDF points (origin bottom-left, page 612 x 792)
_C_NAME = (76.0, 640.0)                      # baseline of the printed name, above its line
_C_DATE = (74.0, 523.5)                      # baseline of the date
_C_SIG = (78.0, 578.0, 270.0, 36.0)          # signature box: x, bottom, width, height (sits on the line)


def _jpeg_size(b: bytes):
    """(width, height) of a baseline/progressive JPEG, or None."""
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            return None
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(b[i + 7:i + 9], "big"), int.from_bytes(b[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(b[i + 2:i + 4], "big")
    return None


def _signed_consent_pdf(name: str, date: str, strokes, name_jpeg: bytes | None) -> bytes:
    from io import BytesIO
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, NameObject,
                               NumberObject, StreamObject)

    ops: List[str] = []
    xobjects = DictionaryObject()
    ow = PdfWriter()
    page = ow.add_blank_page(width=612, height=792)

    def text(x, y, size, value):
        esc = value.encode("latin-1").decode("latin-1").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"BT /F1 {size} Tf {x:.2f} {y:.2f} Td ({esc}) Tj ET")

    try:
        name.encode("latin-1")
        text(_C_NAME[0], _C_NAME[1], 12, name)
    except UnicodeEncodeError:
        # A name the built-in PDF font cannot write (e.g. Korean): the browser sent it as a small picture.
        size = _jpeg_size(name_jpeg or b"")
        if not size:
            raise ValueError("name image missing")
        img = StreamObject()
        img._data = name_jpeg
        img.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
                    NameObject("/Width"): NumberObject(size[0]), NameObject("/Height"): NumberObject(size[1]),
                    NameObject("/ColorSpace"): NameObject("/DeviceRGB"), NameObject("/BitsPerComponent"): NumberObject(8),
                    NameObject("/Filter"): NameObject("/DCTDecode")})
        xobjects[NameObject("/Nm")] = ow._add_object(img)
        h = 16.0
        w = min(280.0, h * size[0] / max(1, size[1]))
        ops.append(f"q {w:.2f} 0 0 {h:.2f} {_C_NAME[0]:.2f} {_C_NAME[1] - 3:.2f} cm /Nm Do Q")

    text(_C_DATE[0], _C_DATE[1], 11, date)

    # person obtaining consent: the researcher's signature picture and the same date
    try:
        rs = CONSENT_RESEARCHER_SIG.read_bytes()
    except OSError:
        rs = b""
    rsz = _jpeg_size(rs)
    if rsz:
        rimg = StreamObject()
        rimg._data = rs
        rimg.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
                     NameObject("/Width"): NumberObject(rsz[0]), NameObject("/Height"): NumberObject(rsz[1]),
                     NameObject("/ColorSpace"): NameObject("/DeviceRGB"), NameObject("/BitsPerComponent"): NumberObject(8),
                     NameObject("/Filter"): NameObject("/DCTDecode")})
        xobjects[NameObject("/Rs")] = ow._add_object(rimg)
        rx, ry, rh = _C_RSIG
        rw = rh * rsz[0] / max(1, rsz[1])
        # multiply: the picture's white background leaves the form's line and labels visible
        ops.append(f"q /GM gs {rw:.2f} 0 0 {rh:.2f} {rx:.2f} {ry - 0.30 * rh:.2f} cm /Rs Do Q")
        text(_C_RDATE[0], _C_RDATE[1], 11, date)

    # signature: the strokes drawn on screen (x, y in units of the pad's width, y down), fitted into the box
    pts = [pt for st in strokes for pt in st]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    bx, by, bw, bh = _C_SIG
    k = min(bw / max(x1 - x0, 1e-6), bh / max(y1 - y0, 1e-6))
    ops.append("q 0 0 0 RG 1.2 w 1 J 1 j")
    for st in strokes:
        seg = [f"{bx + (px - x0) * k:.2f} {by + (y1 - py) * k:.2f}" for px, py in st]
        if len(seg) == 1:
            seg.append(seg[0])
        ops.append(seg[0] + " m " + " ".join(q + " l" for q in seg[1:]) + " S")
    ops.append("Q")

    stream = DecodedStreamObject()
    stream.set_data("\n".join(ops).encode("latin-1"))
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica"),
                             NameObject("/Encoding"): NameObject("/WinAnsiEncoding")})
    res = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): ow._add_object(font)})})
    if xobjects:
        res[NameObject("/XObject")] = xobjects
    res[NameObject("/ExtGState")] = DictionaryObject({NameObject("/GM"): DictionaryObject(
        {NameObject("/Type"): NameObject("/ExtGState"), NameObject("/BM"): NameObject("/Multiply")})})
    page[NameObject("/Resources")] = res
    page[NameObject("/Contents")] = ow._add_object(stream)
    buf = BytesIO()
    ow.write(buf)

    overlay = PdfReader(BytesIO(buf.getvalue())).pages[0]
    out = PdfWriter()
    out.append(PdfReader(str(_consent_pdf())))
    out.pages[len(out.pages) - 1].merge_page(overlay)
    res_buf = BytesIO()
    out.write(res_buf)
    return res_buf.getvalue()


@app.route("/save_consent", methods=["POST"])
def save_consent():
    data = request.json or {}
    name = " ".join(str(data.get("name", "")).split())[:80]
    date = str(data.get("date", "")).strip()
    ep_id = re.sub(r"[^A-Za-z0-9_-]", "", str(data.get("episode_id", "")))[:64]
    strokes_in = data.get("strokes") or []
    if not name or not ep_id or not re.fullmatch(r"\d{2}/\d{2}/\d{4}", date):
        return {"ok": False, "error": "Need name, episode_id and date (mm/dd/yyyy)."}, 400
    strokes = []
    try:
        for st in strokes_in[:400]:
            pts = [(float(p[0]), float(p[1])) for p in st[:4000]]
            pts = [(x, y) for x, y in pts if -1 <= x <= 3 and -1 <= y <= 3]
            if pts:
                strokes.append(pts)
    except (TypeError, ValueError, IndexError):
        return {"ok": False, "error": "Bad signature data."}, 400
    if sum(len(st) for st in strokes) < 8:
        return {"ok": False, "error": "The signature is empty."}, 400
    name_jpeg = None
    img = str(data.get("name_image") or "")
    if img.startswith("data:image/jpeg;base64,") and len(img) < 400000:
        import base64
        try:
            name_jpeg = base64.b64decode(img.split(",", 1)[1])
        except Exception:
            name_jpeg = None
    try:
        pdf = _signed_consent_pdf(name, date, strokes, name_jpeg)
        _consent_dir().mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")[:40] or "participant"
        fname = f"consent_{safe_name}_{date[6:]}{date[:2]}{date[3:5]}_{ep_id}.pdf"
        for old in _consent_dir().glob(f"consent_*_{ep_id}.pdf"):   # signed again in the same session: keep the latest
            old.unlink()
        (_consent_dir() / fname).write_bytes(pdf)
        with (_consent_dir() / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"name": name, "date": date, "episode_id": ep_id, "file": fname,
                                "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                               ensure_ascii=False) + "\n")
    except Exception as e:
        return {"ok": False, "error": f"consent save failed: {e}"}, 500
    return {"ok": True, "copy_url": f"/consent_copy/{ep_id}"}


@app.route("/consent_copy/<ep_id>", methods=["GET"])
def consent_copy(ep_id: str):
    """The participant's own signed copy (the session id is a random UUID known only to that browser)."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "", ep_id)[:64]
    files = sorted(_consent_dir().glob(f"consent_*_{safe}.pdf")) if safe and _consent_dir().exists() else []
    if not files:
        abort(404)
    return send_file(files[-1], mimetype="application/pdf", as_attachment=True, download_name="consent_form_signed.pdf")


@app.route("/retrain", methods=["POST"])
def retrain():
    """Re-run ml/train_ours.py (auto-discovers all training data) and reload the deploy predictor."""
    try:
        return {"ok": True, **get_ours().retrain()}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 500


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Push notifications to the researcher's phone (ntfy.sh): a participant started, finished, or stopped part-way.
# Off unless NTFY_TOPIC is set in .env; whoever knows the topic name can read the messages, so a message carries
# the participant ID and counts only - never an answer or anything a visitor said. The participant's name is added
# only with NTFY_NAMES=1 in .env (the researcher's choice, 2026-12-16): it then leaves the server for ntfy.sh.
# A background thread looks at the session files of registered participants once a minute (one gunicorn worker,
# so one thread). What was already announced is kept in data/participants/notified.json.
# ---------------------------------------------------------------------------
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
NTFY_URL = os.environ.get("NTFY_URL", "https://ntfy.sh").rstrip("/")
NTFY_NAMES = os.environ.get("NTFY_NAMES", "0") == "1"
def _nfile() -> Path: return study_dir() / "participants" / "notified.json"
NOTIFY_STOPPED_S = 30 * 60      # no data for this long in an unfinished session -> "stopped"
NOTIFY_NO_SURVEY_S = 10 * 60    # tour over, no post-survey for this long -> "tour finished, no post-survey"
NOTIFY_KINDS = ("start", "complete", "tour_end", "stopped")


def _et_clock(epoch: float) -> str:
    """Epoch seconds -> US Eastern wall time "HH:MM ET" (EDT from the second Sunday of March to the first Sunday of November)."""
    import datetime as dt
    u = dt.datetime.utcfromtimestamp(epoch)

    def nth_sunday(month, n):
        d = dt.datetime(u.year, month, 1)
        return d + dt.timedelta(days=(6 - d.weekday()) % 7 + 7 * (n - 1))
    edt = nth_sunday(3, 2) + dt.timedelta(hours=7) <= u < nth_sunday(11, 1) + dt.timedelta(hours=6)
    return (u - dt.timedelta(hours=4 if edt else 5)).strftime("%H:%M") + " ET"


def _ntfy(title: str, body: str, tags: str = "") -> bool:
    if not NTFY_TOPIC:
        return False
    try:
        req = urllib.request.Request(f"{NTFY_URL}/{NTFY_TOPIC}", data=body.encode("utf-8"), method="POST",
                                     headers={"Title": title.encode("ascii", "replace").decode(), "Tags": tags})
        with urllib.request.urlopen(req, timeout=8) as r:
            return 200 <= r.status < 300
    except Exception as e:
        print(f"[notify] not sent: {e}", file=sys.stderr)
        return False


def _session_summary(ep_id: str):
    """What a notification says about one session (no text of the visitor), or None when there is no file yet."""
    safe = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64]
    path, raw = study_dir() / "sessions" / f"web_episodes_{safe}.json", study_dir() / "raw" / f"{safe}.jsonl"
    if not path.exists():
        return None
    try:
        ep = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    last = max(path.stat().st_mtime, raw.stat().st_mtime if raw.exists() else 0)
    events = [e for e in (ep.get("events") or []) if isinstance(e, dict)]
    screens = [str(e.get("screen")) for e in events if e.get("type") == "screen" and e.get("screen")]
    labels = "".join(str(s.get("label") or "-") for s in (ep.get("stops") or []) if isinstance(s, dict))
    net = [e for e in events if e.get("type") == "net" and isinstance(e.get("mbps"), (int, float))]
    wait = next((e for e in reversed(events) if e.get("type") == "net" and e.get("k") == "wait_ready"), None)
    try:
        t0 = time.mktime(time.strptime(str((ep.get("log") or {}).get("started_at"))[:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
    except Exception:
        t0 = path.stat().st_ctime
    return {"last": last, "t0": t0, "labels": labels, "n_main": max(1, len(TOUR_SEQUENCE) - len(TOUR.get("practice", []))),
            "complete": bool((ep.get("post_survey") or {}).get("completed")),
            "tour_over": any(x in ("thanksGate", "tour:ended") or x.startswith("surveyGate") for x in screens),
            "screen": screens[-1] if screens else "-", "mbps": net[-1]["mbps"] if net else None,
            "wait_s": round(wait["waited_ms"] / 1000) if wait and isinstance(wait.get("waited_ms"), (int, float)) else None,
            "errors": sum(1 for e in events if e.get("type") == "error")}


def _notify_scan() -> int:
    """One pass: send what is new. Returns the number of messages sent."""
    if not _pfile().exists():
        return 0
    people = json.loads(_pfile().read_text(encoding="utf-8")).get("people", [])
    who = lambda p: p["participant_id"] + (f" {str(p.get('name') or '').strip()[:40]}" if NTFY_NAMES and p.get("name") else "")
    pairs = [(who(p), str(e)) for p in people for e in (p.get("episodes") or []) if p.get("participant_id")]
    if not _nfile().exists():   # first run: nothing about the sessions that are already there
        _nfile().parent.mkdir(parents=True, exist_ok=True)
        _nfile().write_text(json.dumps({e: list(NOTIFY_KINDS) for _, e in pairs}, indent=1), encoding="utf-8")
        return 0
    done = json.loads(_nfile().read_text(encoding="utf-8"))
    now, sent = time.time(), 0
    for pid, ep_id in pairs:
        had = set(done.get(ep_id) or [])
        s = _session_summary(ep_id)
        if not s:
            continue
        idle = now - s["last"]
        if "complete" in had or (idle > 86400 and "start" in had):
            continue
        line = (f"{len(s['labels'])}/{s['n_main']} stops {s['labels'] or '-'} | started {_et_clock(s['t0'])}, {round((s['last'] - s['t0']) / 60)} min"
                + (f" | {s['mbps']} Mbps" if s["mbps"] is not None else "") + (f", waited {s['wait_s']} s" if s["wait_s"] is not None else "")
                + (f" | errors {s['errors']}" if s["errors"] else ""))
        msgs = []
        if "start" not in had:
            msgs.append(("start", f"{pid} started", f"{pid} started at {_et_clock(s['t0'])}", "arrow_forward"))
        if s["complete"]:
            msgs.append(("complete", f"{pid} complete", line, "white_check_mark"))
        elif s["tour_over"] and idle >= NOTIFY_NO_SURVEY_S and "tour_end" not in had:
            msgs.append(("tour_end", f"{pid} tour over, no post-survey", line + f" | last screen {s['screen']}", "warning"))
        elif not s["tour_over"] and idle >= NOTIFY_STOPPED_S and "stopped" not in had:
            msgs.append(("stopped", f"{pid} stopped", line + f" | last screen {s['screen']}, idle {round(idle / 60)} min", "warning"))
        for kind, title, body, tags in msgs:
            if _ntfy(title, body, tags):
                had.add(kind); sent += 1
        if had != set(done.get(ep_id) or []):
            done[ep_id] = sorted(had)
            tmp = _nfile().with_name(_nfile().name + ".part")
            tmp.write_text(json.dumps(done, indent=1), encoding="utf-8")
            _replace(tmp, _nfile())
    return sent


def _notify_loop():
    while True:
        for study in STUDIES:   # each study has its own registry and its own list of what was announced
            try:
                _STUDY.set(study)
                _notify_scan()
            except Exception as e:
                print(f"[notify] scan failed ({study}): {e}", file=sys.stderr)
        _STUDY.set("collection")
        time.sleep(60)


if NTFY_TOPIC and os.environ.get("NTFY_THREAD", "1") != "0":
    threading.Thread(target=_notify_loop, name="notify", daemon=True).start()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _stt_start()   # transcribe recordings left "pending" by an earlier run
    app.run(host="0.0.0.0", port=port, debug=debug)
