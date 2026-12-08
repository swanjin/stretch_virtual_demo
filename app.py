"""
Mimi — interactive virtual video tour (Georgia Tech CODA building), v3.

Collects REAL human data (replacing the synthetic user-agent from the research
pipeline). Visitors watch the robot tour videos and converse by voice; in
research mode they pick A/B (FF/AS) — that choice is the label, saved per session under
data/sessions/. In deploy mode the persona is predicted by "ours": the visitor's turns so far
-> text embedding -> logistic regression (ml/embed_predictor.py, trained by ml/train_ours.py).

Security: the real OPENAI_API_KEY lives ONLY on the server. The browser gets a
short-lived realtime token (/realtime_token) and uses server endpoints for
everything else (no key in the browser).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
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
# gpt-5.5 grounds far more reliably than gpt-4.1-mini (which fabricates plausible names for obscure facts).
SEARCH_MODEL = os.environ.get("SEARCH_MODEL", "gpt-5.5")
REALTIME_MODEL = os.environ.get("REALTIME_MODEL", "gpt-realtime-2")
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
# OpenAI helpers
# ---------------------------------------------------------------------------
def _have_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def chat(messages: List[Dict[str, str]], *, max_tokens: int = 150, temperature: float | None = None) -> str:
    kw: Dict[str, Any] = {"model": OPENAI_MODEL, "messages": messages, "max_tokens": max_tokens}
    if temperature is not None:
        kw["temperature"] = temperature
    return (openai_client.chat.completions.create(**kw).choices[0].message.content or "").strip()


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
    out = resp.output_text or ""
    # web_search adds inline citations + sometimes markdown — strip them (bad for speech / plain chat).
    out = re.sub(r"\s*\(?\[[^\]]*\]\([^)]*\)\)?", "", out)   # [text](url) citations / links
    out = re.sub(r"(?m)^\s*#{1,6}\s*", "", out)              # markdown headers (e.g. "## ")
    out = out.replace("**", "")                               # bold markers
    return re.sub(r"\s{2,}", " ", out).strip()


def classify_json(prompt: str) -> Dict[str, Any]:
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
    if not rater:
        return render_template("index.html", start=True)
    mode = "deploy" if request.args.get("mode") == "deploy" else "research"
    return render_template("index.html", start=False, rater_id=rater, mode=mode)


@app.route("/video/<video_id>", methods=["GET"])
def video(video_id: str):
    path = VIDEO_DIR / f"{video_id}.mp4"
    if not path.exists():
        fallback = sorted(VIDEO_DIR.glob("*.mp4"))
        if fallback:
            return send_file(fallback[0], mimetype="video/mp4")
        abort(404)
    return send_file(path, mimetype="video/mp4")


@app.route("/tour_content", methods=["GET"])
def tour_content():
    return jsonify({"sequence": TOUR_SEQUENCE, "stops": STOPS,
                    "practice": TOUR.get("practice", []), "farewell_video": TOUR.get("farewell_video")})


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
            # Q&A phase only: the model auto web-searches for facts it can't answer from context.
            return {"ok": True, "assistant": answer_with_search(sys_content, convo)}
        messages = [{"role": "system", "content": sys_content}] + convo
        if directive:
            messages.append({"role": "system", "content": directive})
        return {"ok": True, "assistant": chat(messages, max_tokens=120)}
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
        if recent:
            try:
                j = classify_json(
                    "A tour-guide robot has just arrived at a stop. Before it introduces the place, it gives a "
                    "short nod to what the visitor just said. Write that nod twice, in spoken English.\n"
                    f'Visitor just said: "{recent}"\n'
                    "a: neutral and matter-of-fact, 1-4 words, no emotion (e.g. \"Okay.\", \"Got it.\", \"I see.\").\n"
                    "b: warm and personal, at most 10 words, reacting to the content of what they said.\n"
                    "Neither may contain a question, a place name, or a description of any place.\n"
                    'Respond ONLY with JSON: {"a": "...", "b": "..."}')
                nod_a = (str(j.get("a") or "").strip() or nod_a)[:60]
                nod_b = (str(j.get("b") or "").strip() or nod_b)[:120]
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
    if not robot or not user:
        return {"ok": True, "wants_to_proceed": False}
    prompt = (
        "In a guided building tour, decide whether the visitor wants to ADVANCE the tour right now — "
        "i.e. START the tour, or MOVE ON to the next stop. Use the LAST robot message as context and "
        "judge the visitor's reply by meaning, not keywords.\n"
        f'Robot: "{robot}"\nUser: "{user}"\n'
        "Decide with these rules (in order):\n"
        "1) CRITICAL — ambiguous 'yes' to a DOUBLE question: if the robot asked BOTH options at once — e.g. "
        "'do you have any questions about this spot, OR would you like to move on?' — then a bare affirmative "
        "('yes', 'yeah', 'sure', 'okay') is AMBIGUOUS and most likely means 'yes, I have a "
        "question', so set wants_to_proceed = FALSE. Set true ONLY if the visitor clearly chooses moving on or "
        "says they're done (see rule 3).\n"
        "2) If the robot offered a SIMPLE yes/no to start or continue (e.g. 'would you like a tour?', 'shall we "
        "head to the next stop?', 'ready to move on?') and the visitor AGREES (yes / sure / sounds good), "
        "set wants_to_proceed = true.\n"
        "3) If the visitor THEMSELVES asks to get going / skip ahead (e.g. 'let's go', 'next', 'show me the next "
        "one') OR clearly says they're DONE with this spot ('no more questions', \"I'm good\", 'nothing else'), "
        "set wants_to_proceed = true.\n"
        "4) Otherwise FALSE — especially when the visitor is simply ANSWERING the robot's small-talk or a topical "
        "question, even enthusiastically (robot: 'what do you do to relax?' -> 'I love working out!' is NOT "
        "moving on), or is asking about the current stop, declining, or stalling.\n"
        'Respond ONLY with JSON: {"wants_to_proceed": true/false}.'
    )
    try:
        return {"ok": True, "wants_to_proceed": bool(classify_json(prompt).get("wants_to_proceed", False))}
    except Exception as e:
        return {"ok": True, "wants_to_proceed": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Deploy persona predictor ("ours", in ml/)
# ---------------------------------------------------------------------------
_ours = None


def get_ours():
    """Deploy predictor "ours": joined visitor turns -> text-embedding-3-small 64-d -> logistic (ml/embed_predictor.py)."""
    global _ours
    if _ours is None:
        from embed_predictor import EmbedPredictor
        _ours = EmbedPredictor(openai_client)
    return _ours


@app.route("/predict_persona", methods=["POST"])
def predict_persona():
    data = request.json or {}
    try:
        turns = data.get("transcript") or []
        users = [t.get("text", "") for t in turns if t.get("role") == "user"]  # visitor turns only
        return {"ok": True, **get_ours().predict(users)}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 500


@app.route("/save_persona_datapoint", methods=["POST"])
def save_persona_datapoint():
    data = request.json or {}
    if str(data.get("mode", "research")).lower() != "research":
        return {"ok": False, "error": "Datapoints are only saved in research mode."}, 403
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
                  "label": data["label"], "predicted_label": data.get("predicted_label"),
                  # 1-7 self-reports asked right before this stop's persona box (None if skipped)
                  "interest": _likert(data.get("interest")), "fatigue": _likert(data.get("fatigue")),
                  "created_at": created_at}
    try:
        # PER-SESSION FILE: each browser session (unique episode_id UUID) writes ONLY its own file
        # under data/sessions/, so any number of concurrent participants never touch a shared file ->
        # no lost-update race. Aggregate later by reading all files in data/sessions/.
        ep_id = data["episode_id"]
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(ep_id))[:64] or "unknown"
        sess_dir = DATA_DIR / "sessions"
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
        path.write_text(json.dumps(ep, ensure_ascii=False, indent=2), encoding="utf-8")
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
def save_stop_rating():
    """Interest / tiredness ratings asked before each persona box (practice stop included).
    Stored in the session file under "ratings", one entry per stop."""
    data = request.json or {}
    if str(data.get("mode", "research")).lower() != "research":
        return {"ok": False, "error": "Ratings are only saved in research mode."}, 403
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
        sess_dir = DATA_DIR / "sessions"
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
        path.write_text(json.dumps(ep, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        return {"ok": False, "error": f"persist failed: {e}"}, 500
    return {"ok": True, "created_at": created_at}


@app.route("/retrain", methods=["POST"])
def retrain():
    """Re-run ml/train_ours.py (auto-discovers all training data) and reload the deploy predictor."""
    try:
        return {"ok": True, **get_ours().retrain()}
    except Exception as e:
        return {"ok": False, "error": str(e)}, 500


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
