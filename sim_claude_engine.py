"""Turn-taking engine for a simulated session played by two separate agents: one is the robot (Mimi),
one is the visitor. No OpenAI call is made anywhere. The engine holds the tour flow of the web page
(pre-survey, greeting, practice stop, 8 stops: walk -> ratings -> A/B choice -> persona line -> Q&A,
post-survey), hands each agent its next request, and writes the session file in the page's own format.

  python sim_claude_engine.py init --out data/claude_sim_YYYYMMDD     write the 10 session configs
  python sim_claude_engine.py wait <SID> <robot|visitor>              print this role's next request (blocks)
  python sim_claude_engine.py say  <SID> <robot|visitor>  < answer    submit the answer, then wait as above
  python sim_claude_engine.py status

Robot prompts are the page's own (static/app.js: systemPrompt, preTourCtx, walkingCtx, arrivalHoldCtx,
qaCtx, personaStyle, the transition instruction; app.py: the nod before the persona line). The two places
where the page asks GPT for a decision (has the visitor agreed to start / to move on) are decided by the
robot agent with a marker at the start of its line. The page's web search is not available: the robot
answers from what it reliably knows and says so when it does not know a fact.

Timing is simulated (speech rates below); the walk to each stop lasts as long as its video did in the
test of 2026-12-09. A visitor line that ends after the walk is over has phase "arrival", as on the page.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DEFAULT = HERE / "data" / "claude_sim_20261209"
WALK_S = {"chill": 35, "shuffleboard": 34, "staircase": 47, "kitchen": 49, "bo": 55, "sehoon": 59, "mocap": 86, "gtri": 98, "midtown": 89}
ROBOT_GEN_S, ROBOT_WPS, USER_LAT_S, USER_WPS = 1.2, 2.8, 1.5, 2.5
MAX_QA, MAX_PRE = 6, 4

# (gender, O, C, E, A, emotional stability); 1 = high. 5 women, 5 men; every trait 5 high / 5 low; pairwise r within +-0.2
DESIGN = [("Female", 1, 1, 1, 0, 1), ("Female", 0, 1, 0, 0, 1), ("Female", 1, 1, 1, 1, 0), ("Female", 0, 0, 0, 1, 0), ("Female", 0, 0, 1, 1, 0),
          ("Male", 1, 0, 1, 0, 0), ("Male", 0, 0, 1, 0, 1), ("Male", 1, 0, 0, 1, 1), ("Male", 1, 1, 0, 0, 0), ("Male", 0, 1, 0, 1, 1)]
TIPI = ["Extraverted, enthusiastic", "Critical, quarrelsome", "Dependable, self-disciplined", "Anxious, easily upset",
        "Open to new experiences, complex", "Reserved, quiet", "Sympathetic, warm", "Disorganized, careless",
        "Calm, emotionally stable", "Conventional, uncreative"]
POST = [("tour_like", "What did you like about the tour with the robot, and why?"),
        ("tour_dislike", "What didn't you like about the tour with the robot, and how would you change it?"),
        ("smalltalk_like_dislike", "About the small talk while walking: what did you like or dislike about it? Why?"),
        ("smalltalk_when", "When do you think small talk with a tour-guide robot would be welcome, and when would it not be?"),
        ("smalltalk_better", "How can we make the small talk better?"),
        ("persona_prefer", "What made you prefer the persona you chose most often?"),
        ("persona_switch", "You switched personas during the tour. What made you switch?"),
        ("persona_when", "During a tour, when do you think each persona would be a good fit?"),
        ("improve", "Is there anything you would like to add or change to make the tour-guide robot better? "
                    "For example, \"I wish the robot would do X or Y.\" Why do you want that?")]


class Bad(Exception):
    pass


def iso(ms, frac=True):
    d = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if frac else d.strftime("%Y-%m-%dT%H:%M:%SZ")


def words(s):
    return len(s.split())


def as_json(txt, what):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        raise Bad(f"Answer with one JSON object ({what}).")
    try:
        return json.loads(m.group(0))
    except ValueError as e:
        raise Bad(f"That is not valid JSON ({e}). Answer with one JSON object ({what}).")


def scale(v, what, lo=1, hi=7):
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise Bad(f"{what} must be a whole number from {lo} to {hi}.")
    return v


def line_of(txt, who):
    s = " ".join(txt.strip().split())
    if not s:
        raise Bad("The answer is empty.")
    if len(s) > 1500:
        raise Bad("That is far too long for one spoken turn.")
    if who == "robot" and re.match(r"^(mimi|robot)\s*:", s, re.I):
        s = s.split(":", 1)[1].strip()
    return s.strip('"') if s.startswith('"') and s.endswith('"') and s.count('"') == 2 else s


def marker(txt, tag):
    s = txt.strip()
    if s.upper().startswith(f"[{tag}]"):
        return True, s[len(tag) + 2:].strip()
    return False, s


# ------------------------------------------------------------------ prompts (robot: the page's own)
def system_prompt(visited):
    return "\n".join([
        "You are Mimi, a warm, upbeat tour-guide robot on the 6th floor of the Georgia Tech CODA building.",
        "You physically walk visitors through the floor one stop at a time. The visitor speaks and types in English; ALWAYS reply in English, in a casual spoken style.",
        "CRITICAL: Reply with EXACTLY ONE short message per turn — a single, flowing utterance of 1-2 sentences. NEVER split your reply into multiple messages or parts, and NEVER restart mid-reply with a second opener or reaction (do not say things like 'Oh nice ... Oh nice ...' or repeat 'as we walk'). Do NOT narrate the tour or your own behavior (no 'I'll keep us moving', 'let's chat as we walk', 'so it feels natural') — go straight to a brief, natural reply (a short reaction, plus at most one question only if it fits).",
        "Do NOT use a preamble: never say a line about what you are about to do, think about, or look up before your reply (no 'let me think', 'let me put on my tour guide voice', 'I'm thinking about what you might want to notice'). Your reply IS the answer, from its first word.",
        "You guide the conversation. Ask at most ONE question per turn. NEVER re-ask or rephrase something the visitor already told you, and avoid repetitive question shapes (don't keep asking 'do you have a favorite ___?' / 'do you enjoy ___?'). Begin with at most ONE brief reaction (e.g. 'Oh nice') — never two reaction openers in one turn.",
        "WHILE WALKING between stops (this can last SEVERAL turns): you say the NAME of where you're heading ONCE, at the start of the walk, then make light small talk ABOUT THE VISITOR without naming it again. You have NOT arrived and do NOT know what the stop is like — a separate guide introduces each place only AFTER you get there. So no matter how many turns the walk takes, or how much the chat is about that stop's topic, while walking you NEVER describe or characterize a stop (no facilities, facts, history, anecdotes, or phrases like 'a hub for research'), NEVER say or imply you've arrived/reached anywhere ('we've arrived', 'we're here', 'we're now at', 'welcome to', 'this is <place>'), and NEVER ask 'any questions about this spot' or offer to move on. Do NOT let the chat 'wrap up' by arriving — just keep chatting about the visitor until the guide announces the place. If the visitor asks what the stop is or what's inside, DEFLECT briefly ('You'll see in a moment when we get there!') — never describe it or claim you've arrived.",
        "NEVER describe a stop or say you've arrived on your own initiative — each place's introduction is delivered separately when you actually reach it. NEVER mention 'video' or screens; you are physically present.",
        f"Places already visited: {', '.join(visited) if visited else 'none yet'}. Don't repeat questions you've already asked; vary your topics.",
    ])


GREETING = ("Greet the visitor warmly: introduce yourself as Mimi, the tour-guide robot on the 6th floor of "
            "the Georgia Tech CODA building, then ask if they'd like you to show them around. "
            "Keep it to 1-2 short sentences, English only.")


def persona_style(label):
    if label is None:
        return "Conversational style: keep it light, friendly, and brief — an easygoing, natural tone."
    if label == "A":
        return ("Conversational style — FACTUAL-FUNCTIONAL (the persona chosen at this stop): concise and "
                "efficient, neutral and matter-of-fact. Prefer short, closed/practical questions. No storytelling or "
                "anecdotes, minimal emotion or evaluative words, few adjectives. Acknowledge briefly and keep moving.")
    return ("Conversational style — ANECDOTAL-SOCIAL (the persona chosen at this stop): warm and personable. "
            "Use open-ended, personal or reflective questions, include an emotional or evaluative phrase when natural "
            "(e.g. 'oh that's wonderful', 'sounds like a blast'), and you may add a brief relatable aside. Show real interest.")


def walking_ctx(first, label):
    cont = ("You're strolling and chatting with the visitor between stops. Keep the conversation NATURAL and flowing: "
            "really react to what they JUST said and go a little deeper on THAT specific thing — and never repeat a comment or question you've already made. End EVERY turn "
            "with ONE short question that keeps the visitor talking. You haven't reached the next stop yet; each place is "
            "introduced only once you actually get there, so for now do NOT describe any place and do NOT say you've arrived. "
            "The destination has ALREADY been announced: do NOT say its name again, and do NOT mention walking, heading "
            "there, or being on the way ('heading to', 'cruising toward', 'getting there', 'almost there') unless the "
            "visitor asks where you are going — just chat with the visitor. "
            "If the visitor asks you to repeat or says they did not catch you, ask your LAST QUESTION again in shorter, "
            "simpler words — the question only, nothing about the destination. ")
    if first:
        cont += ("This is the start of the tour: get to know them — are they a Georgia Tech student or do they work somewhere, "
                 "what do they study or do, and is this their first time in the CODA building? ")
    return cont + persona_style(label)


def pretour_ctx(name):
    return ("You just greeted the visitor and offered a tour. If they AGREE to start (e.g. 'yes', 'sure', "
            "\"let's go\"), warmly set off toward the first stop and SAY ITS NAME — \"" + name + "\" "
            "(e.g. \"Awesome, let's head over to the " + name + "!\") — the name ONLY, do NOT describe it or claim "
            "you've arrived. Then START light intro small talk ABOUT THE VISITOR: ask just ONE short question such as "
            "whether they're a Georgia Tech student or working somewhere, what they study or do, or whether this is their "
            "first time in the CODA building. If instead they ask you something, answer it briefly. English only, 1-2 short sentences.")


def qa_ctx(stop, desc, label, kind, nxt):
    stay = (f"You've ARRIVED at {stop['name']}, and you just introduced it: \"{desc}\". "
            "WHILE the visitor still has things to ask about this spot: on EVERY turn, (1) briefly react — and if they asked "
            "a question about THIS place, give a real, helpful 1-2 sentence guide answer; then (2) end by asking whether they "
            "have any other questions about this spot" + ("." if kind == "last" else ", or would like to move on.") + " While they stay, "
            "do NOT start new small-talk topics, do NOT ask personal follow-up questions, and do NOT re-describe the place. "
            + persona_style(label) + "\n")
    if kind == "last":
        return stay + ("This is the FINAL stop of the whole tour — there is NO next stop, so NEVER offer to move on or head anywhere "
                       "else. When the visitor has no more questions, warmly thank them for joining the tour and wrap it up.")
    if kind == "practice":
        return stay + ("AS SOON AS they signal they're done here — e.g. 'no more questions', 'I'm good', 'nothing else', 'let's go', "
                       "'nope' — do NOT ask again whether to move on. Reply with ONE short line saying that this was the end of the "
                       "practice and the main tour comes next (e.g. \"Great, that wraps up the practice. The main tour is next!\"). "
                       "Do NOT name or describe the next place, do NOT say you are heading anywhere, and do NOT ask a question.")
    head = (f"give a brief upbeat transition that NAMES where you're headed, \"{nxt['name']}\" (e.g. \"Great, let's head over to "
            f"the {nxt['name']}!\") — the name ONLY, never described — AND ")
    probe = ("immediately keep chatting with ONE light, friendly question about THEM as you set off walking "
             "(e.g. \"So, how are you liking CODA so far?\")")
    if nxt.get("probe"):
        probe = ("immediately keep chatting as you set off walking, leading with ONE short question on this theme — " + nxt["probe"] +
                 " — PERSONALIZED to what they've already told you (tie it to their major, job, or interests rather than asking it "
                 "generically). If they have told you nothing about themselves yet, ask it plainly — NEVER invent facts about them")
    return stay + ("AS SOON AS they signal they're done here — e.g. 'no more questions', 'I'm good', 'nothing else', 'let's go', "
                   "'nope' — treat it as MOVING ON: do NOT ask again whether to move on. Instead " + head + probe +
                   ". You MAY say the destination's name, but NEVER describe it (no facts/history/anecdotes) and NEVER claim you've arrived.")


def trans_instr(nxt, label):
    nm = nxt["name"]
    small = ("then PIVOT the small talk to this stop's theme — " + nxt["probe"] +
             " — but PERSONALIZE it to what the visitor has already told you so far (their major, work, interests, hobbies, or "
             "anything they mentioned): tie this theme to their own background rather than asking it generically, and ask just ONE "
             "short question. If they have told you nothing about themselves yet, ask it plainly — NEVER invent facts about them"
             ) if nxt.get("probe") else "then add ONE short, friendly small-talk line that builds on what they've shared"
    return ("You are setting off walking toward " + nm + ". Reply with EXACTLY one short, natural line that FIRST announces you're "
            "heading to \"" + nm + "\" by name (e.g. \"Alright, let's head over to the " + nm + "!\"), " + small +
            ". Say the NAME only — do NOT describe the place or say you've arrived. The topic shifts to this new theme (that's fine), "
            "but draw on what they've already shared to make it personal. " + persona_style(label) + " English, 1-2 short sentences.")


NOD = ("You have just arrived at a stop. Before the place is introduced, you give a short nod to what the visitor just said. "
       "Write that nod twice, in spoken English.\nVisitor just said: \"{u}\"\n"
       "a: neutral and matter-of-fact, 1-4 words, no emotion (e.g. \"Okay.\", \"Got it.\", \"I see.\").\n"
       "b: warm and personal, at most 10 words, reacting to the content of what they said.\n"
       "Neither may contain a question, a place name, or a description of any place.\n"
       "Answer ONLY with JSON: {{\"a\": \"...\", \"b\": \"...\"}}")
R_FORMAT = "Answer with Mimi's spoken words only: no quotation marks, no stage directions, no notes."
R_NOFACTS = (" On the page the robot can look facts up on the web; here you cannot. If the visitor asks for a fact that is not in the "
             "introduction above, answer from what you reliably know about the place or the topic, as a guide who had looked it up would; "
             "if you are not sure, say briefly that you do not know rather than making something up.")

BRIEF = """You are taking part in a research study at Georgia Tech as a visitor. This is what a participant is told:

- You take a tour of the 6th floor of the CODA building with a tour-guide robot called Mimi. You see the walk between the
  stops and you talk with the robot in English.
- Stage 1, practice (one stop, the Chill Space): the robot walks with you and makes small talk; when you arrive you rate
  your interest in the spot and how tired you are; the robot then describes the spot twice, as persona A and as persona B;
  then you may ask anything about the spot, or move on.
- Stage 2, main tour (8 stops). Every stop goes in this order: Walk (the robot walks with you and makes small talk) ->
  Rate (interest in the spot, how tired you are) -> Choose which robot persona you want as your guide for this stop, A or B ->
  Listen (the robot describes the spot as that persona) -> Q&A (ask anything about the spot, then move on).
- The two personas:   A Functional: short, key facts only, plain and direct, no humor.
                      B Social: longer, facts plus a story, warm and chatty, a light joke.
- Before the tour there is a short survey about you, and after it a few open questions.

WHO YOU ARE
{persona}
Decide for yourself who this person is (age, what they do, why they are here today, how they talk). Then be that person from
the first answer to the last: every survey answer, everything you say to the robot, every rating and every choice is what
this person would really say or do at that moment. Nothing else about your behaviour is prescribed.

Each request below tells you what is in front of you and what kind of answer is expected."""


# ------------------------------------------------------------------ the session, as a generator of requests
def flow(cfg, tour, out):
    rng = random.Random(cfg["seed"])
    seq, practice = tour["sequence"], set(tour.get("practice") or [])
    ST = tour["stops"]
    main = [k for k in seq if k not in practice]
    t = cfg["t0"]
    ev, conv, stops, ratings = [], [], [], []
    visited, label = [], None
    walk_end = {}

    def E(type, **k): ev.append({"t": int(t), "at": iso(int(t)), "type": type, **k})
    def M(role, text, stop, phase): conv.append({"role": role, "text": text, "t": int(t), "at": iso(int(t)), "stop": stop, "phase": phase})

    def robot_says(text, stop, phase):
        nonlocal t
        E("speech", k="robot_reply_request", stop=stop, phase=phase)
        t += (ROBOT_GEN_S + rng.uniform(-0.3, 0.5)) * 1000
        E("speech", k="robot_reply_received", stop=stop, phase=phase, ok=True)
        M("robot", text, stop, phase)
        t += words(text) / ROBOT_WPS * 1000

    def user_says(text, stop, phase_fn):
        """phase_fn(time the line was sent) -> phase"""
        nonlocal t
        t += (USER_LAT_S + rng.uniform(-0.4, 1.2)) * 1000
        E("speech", k="user_typing_start", stop=stop, phase=phase_fn(t))
        typed = words(text) / USER_WPS * 1000
        t += typed
        ph = phase_fn(t)
        E("speech", k="user_send", stop=stop, phase=ph, chars=len(text), typed_ms=int(typed))
        M("user", text, stop, ph)
        return ph

    def R(now, said=None, fmt=R_FORMAT, first=False):
        head = (system_prompt(visited) + "\n\n") if first else f"(Places already visited: {', '.join(visited) if visited else 'none yet'}.)\n\n"
        return ("robot", head + "RIGHT NOW: " + now + (f"\n\nThe visitor just said: \"{said}\"" if said else "") + "\n\n" + fmt)

    def V(what, shown=None, fmt="Answer with what you say, in your own words: spoken words only, no quotation marks, no stage directions."):
        return ("visitor", (f"{shown}\n\n" if shown else "") + what + "\n\n" + fmt)

    # ---- pre-survey
    E("screen", screen="introGate:inOverview"); t += rng.randint(40, 90) * 1000
    E("screen", screen="introGate:inPre1")
    persona = (f"Gender: {cfg['gender'].lower()}.\nPersonality (Big Five): " +
               ", ".join(f"{n} {'high' if v else 'low'}" for n, v in zip(("openness", "conscientiousness", "extraversion", "agreeableness", "emotional stability"), cfg["ocean"])) + ".")
    a = yield ("visitor", BRIEF.format(persona=persona) + "\n\n--- PRE-SURVEY ---\nAbout you:\n- age (18 or older)\n- gender: Male / Female / Prefer not to say\n"
               "- robot_experience: Have you ever talked with a physical robot in person (for example, a guide robot or a reception robot)? Yes / No\n"
               "- coda_familiarity: How familiar are you with the 6th floor of the CODA building at Georgia Tech? 1 (never been there) to 7 (know it very well)\n"
               "- guide_preference: When a robot guide shows me a new place, I would prefer... 1 (just the key facts) to 7 (stories and conversation)\n"
               "I see myself as... (each 1 = disagree strongly, 2 = disagree moderately, 3 = disagree a little, 4 = neither, 5 = agree a little, 6 = agree moderately, 7 = agree strongly):\n" +
               "\n".join(f"  {i}. {x}" for i, x in enumerate(TIPI, 1)) +
               "\n\nAnswer ONLY with JSON: {\"age\": 0, \"gender\": \"...\", \"robot_experience\": \"Yes|No\", \"coda_familiarity\": 0, \"guide_preference\": 0, \"tipi\": [ten numbers, items 1-10 in order]}")
    p = as_json(a, "the pre-survey")
    if not isinstance(p.get("age"), int) or not 18 <= p["age"] <= 100: raise Bad("age must be a whole number, 18 or older.")
    if p.get("gender") not in ("Male", "Female", "Prefer not to say"): raise Bad("gender must be Male, Female or Prefer not to say.")
    if p.get("robot_experience") not in ("Yes", "No"): raise Bad("robot_experience must be Yes or No.")
    scale(p.get("coda_familiarity"), "coda_familiarity"); scale(p.get("guide_preference"), "guide_preference")
    tp = p.get("tipi")
    if not isinstance(tp, list) or len(tp) != 10: raise Bad("tipi must be a list of ten numbers.")
    for v in tp: scale(v, "each TIPI answer")
    rv = lambda v: 8 - v
    big5 = {"extraversion": (tp[0] + rv(tp[5])) / 2, "agreeableness": (rv(tp[1]) + tp[6]) / 2, "conscientiousness": (tp[2] + rv(tp[7])) / 2,
            "emotional_stability": (rv(tp[3]) + tp[8]) / 2, "openness": (tp[4] + rv(tp[9])) / 2}
    t += rng.randint(70, 130) * 1000
    pre = {"completed": True, "full_name": f"Claude Visitor {cfg['n']:02d}", "email": None, "age": p["age"], "gender": p["gender"],
           "robot_experience": p["robot_experience"], "coda_familiarity": p["coda_familiarity"], "guide_preference": p["guide_preference"],
           "tipi": tp, "big5": big5, "created_at": iso(int(t), False)}
    E("screen", screen="consentGate:cnSign"); t += rng.randint(40, 80) * 1000
    E("screen", screen="startGate:gateOverview"); t += rng.randint(15, 30) * 1000
    E("screen", screen="startGate:gateChill"); t += rng.randint(10, 20) * 1000
    E("screen", screen="tour:pretour")

    # ---- greeting and the visitor's go-ahead
    first = ST[seq[0]]
    r = line_of((yield R(GREETING, first=True)), "robot")
    robot_says(r, None, "pretour")
    for i in range(MAX_PRE):
        said = 'Mimi says to you:' + chr(10) + '"' + r + '"'
        u = line_of((yield V(said, "The tour page has opened." if i == 0 else None)), "visitor")
        user_says(u, None, lambda _: "pretour")
        force = i == MAX_PRE - 1
        a = yield R(pretour_ctx(first["name"]), u, R_FORMAT + (" The visitor is ready: set off now and start your line with [START]." if force else
                    " If the visitor has agreed to start and you are setting off, put [START] at the very beginning of your line; otherwise no marker."))
        go, r = marker(a, "START"); r = line_of(r, "robot")
        if go or force: break
        robot_says(r, None, "pretour")

    def start_walk(k):
        E("walk", k="start", stop=k, practice=k in practice); E("screen", screen=f"tour:walking:{k}:video"); E("walk", k="video_play", stop=k, pos=0)
        walk_end[k] = t + WALK_S.get(k, 60) * 1000

    start_walk(seq[0])
    robot_says(r, seq[0], "walking")

    for idx, k in enumerate(seq):
        is_p, last = k in practice, idx == len(seq) - 1
        nxt = None if last else ST[seq[idx + 1]]
        end = walk_end[k]
        # ---- walk: small talk until the walk is over; the visitor line that ends after that closes it
        while True:
            arrived = t + USER_LAT_S * 1000 >= end
            u = line_of((yield V(f"Mimi says:\n\"{r}\"", ("You are walking with Mimi." if not arrived else
                                 "The walk is over: you have arrived at the next spot and stopped. Mimi's last words were still:"))), "visitor")
            ph = user_says(u, k, lambda sent: "arrival" if sent >= end else "walking")
            if ph == "arrival": break
            a = yield R(walking_ctx(idx == 0, label), u)
            r = line_of(a, "robot")
            robot_says(r, k, "walking")
        t = max(t, end)
        E("walk", k="end", stop=k, practice=is_p); E("screen", screen=f"tour:arrival:{k}")
        visited.append(ST[k]["name"])
        # ---- ratings
        t += 1500; E("screen", screen=f"tour:arrival:{k}:ratings")
        a = yield ("visitor", f"You have arrived at: {ST[k]['name']}. The screen asks two questions.\n"
                   "- interest: How interested are you in this spot? 1 (not at all) to 7 (very interested)\n"
                   "- tiredness: How tired are you right now? 1 (not at all) to 7 (very tired)\n\n"
                   "Answer ONLY with JSON: {\"interest\": 0, \"tiredness\": 0}")
        j = as_json(a, "the two ratings")
        interest, fatigue = scale(j.get("interest"), "interest"), scale(j.get("tiredness"), "tiredness")
        t += rng.randint(5000, 11000)
        ratings.append({"stop_id": 0 if is_p else main.index(k) + 1, "stop_name": k, "practice": is_p, "modality": "text",
                        "interest": interest, "fatigue": fatigue, "created_at": iso(int(t), False)})
        E("screen", screen=f"tour:arrival:{k}:persona-box")
        # ---- persona
        if not is_p:
            a = yield ("visitor", "The screen now shows: Choose the robot's persona for this stop.\n"
                       "            A Functional        B Social\n  Length    Short               Longer\n  Content   Key facts only      Facts plus a story\n"
                       "  Tone      Plain and direct    Warm and chatty\n  Humor     None                A light joke\n\n"
                       "Answer ONLY with JSON: {\"choice\": \"A\"} or {\"choice\": \"B\"}")
            label_k = as_json(a, "the choice").get("choice")
            if label_k not in ("A", "B"): raise Bad("choice must be A or B.")
            t += rng.randint(3000, 9000)
        a = yield ("robot", NOD.format(u=u))
        j = as_json(a, "the two nods")
        nod = {x: " ".join(str(j.get(x) or "").split())[:80] or d for x, d in (("a", "Okay."), ("b", "Oh, nice!"))}
        line = {"A": nod["a"] + " " + ST[k]["a"], "B": nod["b"] + " " + ST[k]["b"]}
        if is_p:
            for x in ("A", "B"):
                t += 300; M("robot", line[x], k, "arrival"); t += words(line[x]) / ROBOT_WPS * 1000 + 1500
            desc, shown = ST[k]["b"], f"Mimi describes the spot as persona A:\n\"{line['A']}\"\n\nThen as persona B:\n\"{line['B']}\""
        else:
            label = label_k
            E("click", el="", text="Social" if label == "B" else "Functional", screen=f"tour:arrival:{k}:persona-box", choice=label)
            E("choice", stop=k, label=label)
            wt = lambda same: [m["text"] for m in conv if m["role"] == "user" and m["phase"] in ("pretour", "walking", "arrival") and ((m["stop"] == k) == same)]
            stops.append({"stop_id": main.index(k) + 1, "stop_name": k, "modality": "text",
                          "transcript": [{"role": m["role"], "text": m["text"]} for m in conv],
                          "visitor_turns": [m["text"] for m in conv if m["role"] == "user"],
                          "walk_turns": {"past": wt(False), "current": wt(True)},
                          "label": label, "predicted_label": None, "predicted": None, "interest": interest, "fatigue": fatigue,
                          "created_at": iso(int(t), False)})
            t += 300; M("robot", line[label], k, "arrival"); t += words(line[label]) / ROBOT_WPS * 1000
            desc, shown = ST[k]["a" if label == "A" else "b"], f"You chose {label}. Mimi says:\n\"{line[label]}\""
        E("screen", screen=f"tour:qa:{k}")
        # ---- Q&A, until the visitor is done
        kind = "practice" if is_p else ("last" if last else "main")
        tag = "[DONE]" if kind != "main" else "[MOVE]"
        for i in range(MAX_QA):
            u = line_of((yield V("", shown)), "visitor")
            user_says(u, k, lambda _: "qa")
            force = i == MAX_QA - 1
            rule = (f" The visitor has spent long enough here: close this stop now and start your line with {tag}." if force else
                    f" If the visitor has signalled they are done here and this line is your closing/transition line, put {tag} at the very beginning of it; otherwise no marker.")
            a = yield R(qa_ctx(ST[k], desc, label, kind, nxt) + R_NOFACTS, u, R_FORMAT + rule)
            done, r = marker(a, tag[1:-1]); r = line_of(r, "robot")
            if done or force: break
            robot_says(r, k, "qa")
            shown = f"Mimi says:\n\"{r}\""
        if kind == "main":
            start_walk(seq[idx + 1]); robot_says(r, seq[idx + 1], "walking")
        else:
            robot_says(r, k, "qa")
            if kind == "practice":
                t += 2000; E("screen", screen="startGate:gateStage2"); t += rng.randint(8, 16) * 1000
                a = yield R(trans_instr(nxt, label), None)
                r = line_of(a, "robot")
                start_walk(seq[idx + 1]); robot_says(r, seq[idx + 1], "walking")

    # ---- end and post-survey
    t += 3000; E("click", el="endTour", text="End Tour", screen=f"tour:qa:{main[-1]}:end-button")
    E("screen", screen="surveyGate:Part 1 of 4")
    nB = sum(s["label"] == "B" for s in stops); switched = 0 < nB < len(stops)
    qs = [(key, q) for key, q in POST if key != "persona_switch" or switched]
    a = yield ("visitor", f"Mimi says:\n\"{r}\"\n\nThe tour is over. Your choices were: " + ", ".join(f"{ST[s['stop_name']]['name']} {s['label']}" for s in stops) +
               f" (A {len(stops) - nB} times, B {nB} times).\n\n--- POST-SURVEY (open questions; answer each in your own words, as you would say it) ---\n" +
               "\n".join(f"- {key}: {q}" for key, q in qs) + "\n\nAnswer ONLY with JSON: {" + ", ".join(f"\"{key}\": \"...\"" for key, _ in qs) + "}")
    j = as_json(a, "the post-survey")
    for key, _ in qs:
        if not isinstance(j.get(key), str) or not j[key].strip(): raise Bad(f"The answer to {key} is missing.")
    t += rng.randint(180, 400) * 1000
    E("screen", screen="surveyGate:thanks")
    ep_id, pid = cfg["episode_id"], cfg["participant_id"]
    ep = {"episode_id": ep_id, "user_name": pre["full_name"], "participant_id": pid,
          "user_profile": "SIMULATED by two Claude agents (robot, visitor) - not a participant", "stops": stops, "ratings": ratings, "pre_survey": pre,
          "post_survey": {"completed": True, "part": 4, "modality": "text", "count_A": len(stops) - nB, "count_B": nB, "switched": switched, "ended_early": False,
                          "choices": [{"stop_id": s["stop_id"], "stop_name": s["stop_name"], "label": s["label"]} for s in stops],
                          "answers": [{"key": key, "question": q, "shown": key != "persona_switch" or switched,
                                       "answer": (j.get(key) or "").strip() if (key != "persona_switch" or switched) else "", "has_audio": False} for key, q in POST],
                          "created_at": iso(int(t), False)},
          "conversation": conv, "events": ev,
          "log": {"started_at": iso(cfg["t0"], False), "updated_at": iso(int(t), False),
                  "client": {"build": "claude-agents-sim", "input": "text", "ua": "Simulated (two Claude agents)", "width": 1366, "height": 800,
                             "tz": "America/New_York", "query": "input=text"}}}
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    (out / "sessions" / f"web_episodes_{ep_id}.json").write_text(json.dumps(ep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "raw").mkdir(exist_ok=True)
    (out / "raw" / f"{ep_id}.jsonl").write_text("".join(json.dumps({"at": x["created_at"], "route": "/save_persona_datapoint",
        "body": {"mode": "research", "episode_id": ep_id, "stop_id": x["stop_id"], "stop_name": x["stop_name"], "label": x["label"]}}) + "\n"
        for x in stops), encoding="utf-8")
    (out / "consents").mkdir(exist_ok=True)
    (out / "consents" / f"consent_Sim_{ep_id}.pdf").write_bytes(b"simulated placeholder, not a consent form")


# ------------------------------------------------------------------ state: the list of answers so far, replayed every time
def replay(cfg, tour, out, answers):
    """-> (pending request or None when finished). Raises Bad when the last answer is not acceptable."""
    g = flow(cfg, tour, out)
    try:
        req = next(g)
        for a in answers:
            if a["role"] != req[0]:
                raise RuntimeError("answer log out of step")
            req = g.send(a["text"])
        return req
    except StopIteration:
        return None


class Lock:
    def __init__(self, p): self.p = p
    def __enter__(self):
        for _ in range(600):
            try:
                os.mkdir(self.p); return self
            except (FileExistsError, PermissionError):
                try:
                    if time.time() - os.path.getmtime(self.p) > 20: os.rmdir(self.p)      # left behind by a killed process
                except OSError:
                    pass
                time.sleep(0.05)
        raise SystemExit("could not get the lock")
    def __exit__(self, *a):
        try: os.rmdir(self.p)
        except OSError: pass


def main():
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["init", "wait", "say", "status"])
    ap.add_argument("sid", nargs="?"); ap.add_argument("role", nargs="?", choices=["robot", "visitor"])
    ap.add_argument("--out", default=str(OUT_DEFAULT)); ap.add_argument("--timeout", type=float, default=95)
    a = ap.parse_args()
    out = Path(a.out)
    # working state (answer logs, locks) is kept outside the synced project folder: a sync client can hold the lock folder
    eng = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "mimi_claude_sim" / out.name
    tour = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    if a.cmd == "init":
        if out.resolve() in ((HERE / "data").resolve(), (HERE / "data" / "remote").resolve(), (HERE / "data" / "sessions").resolve()):
            raise SystemExit("Refusing to write simulated sessions into a folder that holds real data.")
        eng.mkdir(parents=True, exist_ok=True)
        t0 = int(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
        for n, (g, *ocean) in enumerate(DESIGN, 1):
            f = eng / f"C{n:02d}.json"
            if not f.exists():
                f.write_text(json.dumps({"n": n, "sid": f"C{n:02d}", "participant_id": f"C{n:02d}", "episode_id": f"claude-{n:02d}", "gender": g,
                                         "ocean": ocean, "seed": 1000 + n, "t0": t0 + n * 3_600_000, "answers": []}, indent=1), encoding="utf-8")
        (out / "DESIGN.json").write_text(json.dumps({
            "note": "SIMULATED sessions. Robot and visitor are two separate Claude agents; no OpenAI call. The visitor agent is given "
                    "gender and the five trait levels below (1 = high) and nothing else about how to behave; it answers the pre-survey "
                    "itself and makes every rating and choice itself.",
            "traits": ["openness", "conscientiousness", "extraversion", "agreeableness", "emotional_stability"],
            "people": [{"participant_id": f"C{n:02d}", "gender": g, "levels": o} for n, (g, *o) in enumerate(DESIGN, 1)],
            "timing": {"walk_seconds": WALK_S, "robot_words_per_s": ROBOT_WPS, "visitor_words_per_s": USER_WPS}}, indent=1), encoding="utf-8")
        print(f"{len(DESIGN)} session configs in {eng}")
        return 0
    if a.cmd == "status":
        for f in sorted(eng.glob("C*.json")):
            c = json.loads(f.read_text(encoding="utf-8")); req = replay(c, tour, out, c["answers"])
            print(c["sid"], len(c["answers"]), "answers;", "FINISHED" if req is None else f"waiting for {req[0]}")
        return 0
    f = eng / f"{a.sid}.json"
    if not f.exists():
        raise SystemExit(f"unknown session {a.sid}")
    lock = Lock(str(eng / f"{a.sid}.lock"))
    if a.cmd == "say":
        text = sys.stdin.buffer.read().decode("utf-8", "replace").strip()
        with lock:
            c = json.loads(f.read_text(encoding="utf-8"))
            req = replay(c, tour, out, c["answers"])
            if req is None:
                print("=== FINISHED === The session is over. Stop here."); return 0
            if req[0] != a.role:
                print("=== NOT ACCEPTED === It is not your turn; your text was NOT recorded. Run the wait command."); return 0
            try:
                replay(c, tour, out, c["answers"] + [{"role": a.role, "text": text}])
            except Bad as e:
                print(f"=== NOT ACCEPTED === {e} Submit again with the say command.\n\nThe request was:\n{req[1]}"); return 0
            c["answers"].append({"role": a.role, "text": text})
            f.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    end = time.time() + a.timeout
    while True:
        with lock:
            c = json.loads(f.read_text(encoding="utf-8"))
        req = replay(c, tour, out, c["answers"])
        if req is None:
            print("=== FINISHED === The session is over. Stop here."); return 0
        if req[0] == a.role:
            print(f"=== REQUEST {len(c['answers']) + 1} ===\n{req[1]}"); return 0
        if time.time() > end:
            print("=== NOT YET === The other side has not answered yet. Run the wait command again (do not use say)."); return 0
        time.sleep(0.7)


if __name__ == "__main__":
    sys.exit(main())
