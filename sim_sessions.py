"""Write SIMULATED session files in the app's format, to test the analysis pipeline before real data.

    python sim_sessions.py                    (16 people -> data/sim/)
    python sim_sessions.py --n 30 --seed 3 --out data/sim

These are NOT participants. The files go to their own folder (default data/sim), never to data/sessions
or data/remote. IDs are S001, S002, ... and names are "Sim Person 01", ... The numbers follow known
rules, written to <out>/TRUTH.json, so the analysis can be checked against them:

  - choice: P(B) rises with the person's extraversion and with interest at the stop, and falls with
    tiredness; tiredness rises along the tour
  - words per visitor turn rise with extraversion
  - the visitor asks more questions at stops they are interested in
  - response latency (voice) rises with tiredness

No language model is used: the visitor lines are built from fixed sentence parts.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORT = ["Okay.", "Sure.", "Yeah.", "Not really.", "I guess so.", "Fine.", "Mostly classes.", "Just looking around.",
         "It is fine.", "No, first time.", "Pretty busy.", "Nothing special."]
LONG_A = ["Honestly I have been wanting to see this floor for a while", "My friends keep telling me about this building",
          "I really enjoy places where people work on things together", "That reminds me of the lab I visited last summer",
          "I love hearing the stories behind spaces like this", "I spend most of my weekends exploring the campus",
          "It is so nice to walk around instead of sitting at my desk", "I have always been curious about how robots get around"]
LONG_B = ["and I think it says a lot about the people who work here", "which is exactly the kind of thing I like to hear about",
          "so I am glad I signed up for this tour today", "and it makes me want to come back with my friends",
          "because I usually only see the first floor", "and I could talk about that all day to be honest"]
QUEST = ["What is this area used for?", "Who works around here?", "How long have you been giving tours?",
         "Is this place open to students?", "What do people usually do here?", "Do many visitors come by?",
         "What is your favorite spot on this floor?", "How did this space get its name?"]
ROBOT_Q = ["What brings you to the building today?", "What do you usually do on weekends?", "Have you been up here before?",
           "How is your day going so far?", "What are you studying these days?", "Do you like walking tours?"]
ROBOT_R = ["That makes sense.", "Nice, thanks for sharing.", "Good to know.", "I see."]
POST_KEYS = ["tour_like", "tour_dislike", "smalltalk_like_dislike", "smalltalk_when", "smalltalk_better",
             "persona_prefer", "persona_switch", "persona_when", "improve"]


def iso(ms, frac=True):
    d = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if frac else d.strftime("%Y-%m-%dT%H:%M:%SZ")


def sig(x):
    return 1 / (1 + math.exp(-x))


def person(i, rng, tour, out, t_start):
    order, practice = tour["sequence"], set(tour.get("practice") or [])
    main = [k for k in order if k not in practice]
    extr = rng.choice([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5])
    tipi = [rng.randint(1, 7) for _ in range(10)]
    # extraversion = (item1 + reversed item6) / 2 -> pick the two items to give `extr`
    a = min(7, max(1, round(extr + rng.choice([-0.5, 0, 0.5]))))
    b6 = 8 - min(7, max(1, round(2 * extr - a)))
    tipi[0], tipi[5] = a, b6
    r = lambda v: 8 - v
    big5 = {"extraversion": (tipi[0] + r(tipi[5])) / 2, "agreeableness": (r(tipi[1]) + tipi[6]) / 2,
            "conscientiousness": (tipi[2] + r(tipi[7])) / 2, "emotional_stability": (r(tipi[3]) + tipi[8]) / 2,
            "openness": (tipi[4] + r(tipi[9])) / 2}
    extr = big5["extraversion"]
    pid, ep_id = f"S{i:03d}", f"sim-{i:03d}"
    t = t_start
    ev, conv, stops, ratings = [], [], [], []

    def E(type, **k): ev.append({"t": t, "at": iso(t), "type": type, **k})
    def M(role, text, stop, phase): conv.append({"role": role, "text": text, "t": t, "at": iso(t), "stop": stop, "phase": phase})

    def visitor_line(interest):
        nonlocal_q = rng.random() < 0.10 + 0.09 * (interest - 1)          # questions follow interest
        if nonlocal_q:
            return rng.choice(QUEST), True
        if rng.random() < sig(0.9 * (extr - 4)):                          # long lines follow extraversion
            s = rng.choice(LONG_A) + " " + rng.choice(LONG_B) + "."
            if rng.random() < 0.4:
                s += " " + rng.choice(LONG_A) + "."
            return s, False
        return rng.choice(SHORT), False

    def exchange(stop, phase, interest, fatigue):
        nonlocal t
        t += rng.randint(1500, 3000)
        E("speech", k="robot_response_start", stop=stop, phase=phase)
        t += 400; E("speech", k="robot_audio_start", stop=stop, phase=phase)
        t += rng.randint(2500, 5000)
        M("robot", rng.choice(ROBOT_Q) if rng.random() < 0.7 else rng.choice(ROBOT_R), stop, phase)
        t += 300; E("speech", k="robot_audio_end", stop=stop, phase=phase, cut=False)
        lat = max(250, rng.gauss(900 + 260 * (fatigue - 1), 250))        # latency follows tiredness
        t += int(lat)
        E("speech", k="user_talk_start", stop=stop, phase=phase, cut_robot=False)
        line, _ = visitor_line(interest)
        held = 600 + 330 * len(line.split())
        t += held; E("speech", k="user_talk_end", stop=stop, phase=phase, held=held, sent=True)
        t += 700; E("speech", k="user_transcribed", stop=stop, phase=phase, chars=len(line))
        M("user", line, stop, phase)

    E("screen", screen="introGate:inStudy"); t += rng.randint(60, 120) * 1000
    E("screen", screen="introGate:inPre1"); t += rng.randint(60, 150) * 1000
    E("screen", screen="consentGate:cnSign"); t += rng.randint(60, 120) * 1000
    E("screen", screen="startGate:gateOverview"); t += rng.randint(30, 60) * 1000
    # practice stop
    p = order[0] if order[0] in practice else None
    if p:
        E("screen", screen=f"tour:walking:{p}:video"); E("walk", k="start", stop=p, practice=True)
        for _ in range(2): exchange(p, "walking", 4, 1)
        t += 20000; E("walk", k="end", stop=p, practice=True)
        ratings.append({"stop_id": 0, "stop_name": p, "practice": True, "modality": "voice", "interest": 4, "fatigue": 1, "created_at": iso(t, False)})
        t += 30000
    truth_rows = []
    for n, k in enumerate(main, 1):
        interest = min(7, max(1, round(rng.gauss(4.2, 1.5))))
        fatigue = min(7, max(1, round(rng.gauss(1.6 + 0.5 * n, 0.9))))
        E("walk", k="start", stop=k, practice=False); E("screen", screen=f"tour:walking:{k}:video")
        E("walk", k="video_play", stop=k, pos=0)
        for _ in range(rng.randint(3, 5)): exchange(k, "walking", interest, fatigue)
        t += rng.randint(4000, 12000)
        E("walk", k="end", stop=k, practice=False); E("screen", screen=f"tour:arrival:{k}")
        exchange(k, "arrival", interest, fatigue)
        t += 1500; E("screen", screen=f"tour:arrival:{k}:ratings")
        t += rng.randint(5000, 11000); E("screen", screen=f"tour:arrival:{k}:persona-box")
        pB = sig(0.95 * (extr - 4) + 0.55 * (interest - 4.2) - 0.45 * (fatigue - 3.8))
        label = "B" if rng.random() < pB else "A"
        truth_rows.append({"stop_no": n, "p_B": round(pB, 3), "label": label})
        t += rng.randint(3000, 9000)
        E("predict", stop=k, label="B", prob_B=0.5, cold_start=True, turns=0)
        E("click", el="", text="Social" if label == "B" else "Functional", screen=f"tour:arrival:{k}:persona-box", choice=label)
        E("choice", stop=k, label=label)
        snap = [{"role": m["role"], "text": m["text"]} for m in conv]
        stops.append({"stop_id": n, "stop_name": k, "modality": "voice", "transcript": snap,
                      "visitor_turns": [m["text"] for m in conv if m["role"] == "user"],
                      "walk_turns": {"past": [m["text"] for m in conv if m["role"] == "user" and m["phase"] in ("walking", "arrival") and m["stop"] != k],
                                     "current": [m["text"] for m in conv if m["role"] == "user" and m["phase"] in ("walking", "arrival") and m["stop"] == k]},
                      "label": label,
                      "predicted_label": None, "predicted": None, "interest": interest, "fatigue": fatigue, "created_at": iso(t, False)})
        ratings.append({"stop_id": n, "stop_name": k, "practice": False, "modality": "voice", "interest": interest,
                        "fatigue": fatigue, "created_at": iso(t, False)})
        script = (tour["stops"][k].get("b") if label == "B" else tour["stops"][k].get("a")) or "Here we are."
        t += 200; M("robot", script, k, "arrival"); E("screen", screen=f"tour:qa:{k}")
        t += (len(script.split()) * 400)
        for _ in range(1 + int(rng.random() < 0.15 * interest)):          # Q&A length follows interest
            t += rng.randint(2000, 5000); M("user", rng.choice(QUEST), k, "qa")
            t += rng.randint(3000, 6000); M("robot", "Good question. " + rng.choice(ROBOT_R), k, "qa")
        t += rng.randint(2000, 4000); M("user", "No more questions, let's go.", k, "qa")
    t += 3000; E("click", el="endTour", text="End Tour", screen=f"tour:qa:{main[-1]}:end-button")
    E("screen", screen="surveyGate:Part 1 of 4"); t += rng.randint(180, 400) * 1000
    E("screen", screen="surveyGate:thanks")
    nB = sum(s["label"] == "B" for s in stops)
    ep = {"episode_id": ep_id, "user_name": f"Sim Person {i:02d}", "participant_id": pid, "user_profile": "SIMULATED - not a participant",
          "stops": stops, "ratings": ratings,
          "pre_survey": {"completed": True, "full_name": f"Sim Person {i:02d}", "email": None, "age": rng.randint(19, 34),
                         "gender": rng.choice(["Female", "Male"]), "robot_experience": rng.choice(["Yes", "No"]),
                         "coda_familiarity": rng.randint(1, 5),
                         "guide_preference": min(7, max(1, round(extr + rng.gauss(0, 1.2)))), "tipi": tipi, "big5": big5,
                         "created_at": iso(t_start, False)},
          "post_survey": {"completed": True, "part": 4, "modality": "voice", "count_A": len(stops) - nB, "count_B": nB,
                          "switched": 0 < nB < len(stops), "ended_early": False,
                          "choices": [{"stop_id": s["stop_id"], "stop_name": s["stop_name"], "label": s["label"]} for s in stops],
                          "answers": [{"key": q, "question": q, "shown": True, "answer": "(simulated)", "has_audio": False} for q in POST_KEYS],
                          "created_at": iso(t, False)},
          "conversation": conv, "events": ev,
          "log": {"started_at": iso(t_start, False), "updated_at": iso(t, False),
                  "client": {"build": "simulated", "input": "voice", "ua": "Simulated (iPhone; Mobile)", "width": 844, "height": 390, "tz": "America/New_York", "query": ""}}}
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    (out / "sessions" / f"web_episodes_{ep_id}.json").write_text(json.dumps(ep, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "raw").mkdir(exist_ok=True)                      # stand-in for the server's raw log: one line per saved stop
    (out / "raw" / f"{ep_id}.jsonl").write_text("".join(json.dumps({"at": x["created_at"], "route": "/save_persona_datapoint",
        "body": {"mode": "research", "episode_id": ep_id, "stop_id": x["stop_id"], "stop_name": x["stop_name"], "label": x["label"]}}) + chr(10)
        for x in stops), encoding="utf-8")
    (out / "consents").mkdir(exist_ok=True)
    (out / "consents" / f"consent_Sim_{ep_id}.pdf").write_bytes(b"simulated placeholder, not a consent form")
    return {"participant_id": pid, "extraversion": extr, "stops": truth_rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(HERE / "data" / "sim"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.resolve() in ((HERE / "data").resolve(), (HERE / "data" / "remote").resolve(), (HERE / "data" / "sessions").resolve()):
        raise SystemExit("Refusing to write simulated sessions into a folder that holds real data.")
    rng = random.Random(a.seed)
    tour = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    t0 = int(datetime(2027, 1, 11, 15, 0, tzinfo=timezone.utc).timestamp() * 1000)
    truth = [person(i, rng, tour, out, t0 + i * 5_400_000) for i in range(1, a.n + 1)]
    (out / "TRUTH.json").write_text(json.dumps({
        "note": "SIMULATED data. Rules: logit P(B) = 0.95*(extraversion-4) + 0.55*(interest-4.2) - 0.45*(fatigue-3.8); "
                "fatigue mean = 1.6 + 0.5*stop_no; P(long line) = sigmoid(0.9*(extraversion-4)); "
                "P(question) = 0.10 + 0.09*(interest-1); latency mean ms = 900 + 260*(fatigue-1), sd 250.",
        "seed": a.seed, "people": truth}, indent=1), encoding="utf-8")
    print(f"{a.n} simulated sessions written to {out} (IDs S001..S{a.n:03d}); rules in TRUTH.json")


if __name__ == "__main__":
    main()
