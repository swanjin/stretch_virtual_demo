"""Label chat lines with a language model, and check the labels against a human coder.

    python analysis/label_turns.py                      label every line in <data>/tables/turns.csv
    python analysis/label_turns.py --sample             write a blind 10% sample for a human to code
    python analysis/label_turns.py --agreement          compare the filled-in sample with the model

    --data data/remote (default) | data/sim

Labels (written to <data>/tables/turn_labels.csv, one row per line):
  visitor lines   is_question   1 = the line asks the robot something
                  q_type        content = about the place, the tour or the robot
                                clarification = asks the robot to repeat or explain what it just said
                                proceed = only about moving on ("shall we go?")
                                none = not a question
  robot lines     asks_question 1 = the line asks the visitor something
                  response      how the visitor's next line answers that question:
                                answered = gives the asked content; minimal = reacts but gives almost nothing;
                                ignored = does not respond to the question;
                                no_reply = the robot spoke again before the visitor did (set by position, not by the model)
The model is asked two separate things: the kind of each line (in the context of its stop), and, for each
robot question, how the visitor's next line replies to it.
The chosen persona line of each stop (segment "script") is not labelled.

Labels are cached in <data>/labels/cache.json by the text sent, so running again only labels new lines.
Human check: fill the human_* columns of <data>/labels/human_check.csv (the model's labels are not in
that file), then run --agreement: percent agreement and Cohen's kappa per label.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MODEL = "gpt-4o"
VERSION = "v2"
Q_TYPES = ("content", "clarification", "proceed", "none")
RESPONSES = ("answered", "minimal", "ignored", "no_reply")
# Two separate, simple tasks. 1: what kind of line is it. 2: did the visitor answer the robot's question.
PROMPT_LINES = """You code lines from a conversation between a tour-guide robot ("robot") and a visitor ("user") on a building tour.
The lines are given in order, each with a number. Code each line by its meaning, using the lines around it as context.

For every line return one object:
- user line:  {"n": <number>, "is_question": true|false, "q_type": "content"|"clarification"|"proceed"|"none"}
    is_question is true only when the visitor asks the robot for information or an answer.
    A reply to the robot's question, a statement, or "no more questions" is NOT a question.
    q_type: "content" = asks about the place, the tour or the robot; "clarification" = asks the robot to repeat or
    explain what it just said; "proceed" = asks only about moving on or what happens next; "none" = not a question.
- robot line: {"n": <number>, "asks_question": true|false}
    asks_question is true only when the robot asks the visitor something and expects a reply.
    A remark such as "Good question." is not a question.

Return JSON: {"lines": [ ... one object per line, in the same order ... ]}"""
PROMPT_PAIRS = """A tour-guide robot asked a visitor a question, and the visitor then said something.
For each numbered pair, judge the visitor's line as a reply to the robot's question:
"answered" = it gives what the question asked for, even briefly ("Have you been here before?" - "No, first time.")
"minimal"  = it reacts to the question but gives almost nothing ("Okay.", "Not really.", "I guess so.", a vague or evasive reply)
"ignored"  = it does not respond to the question at all (it is about something else, or asks its own unrelated question)

Return JSON: {"pairs": [{"n": <number>, "response": "answered"|"minimal"|"ignored"}, ... one per pair, same order ...]}"""


def load_env():
    f = HERE / ".env"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ[k.strip()] = v.strip().strip('"').strip("'")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def chunks(turns):
    """One chunk per session x stop (lines before the tour form their own chunk), script lines left out."""
    out = {}
    for t in turns:
        if t["segment"] == "script":
            continue
        out.setdefault((t["episode_id"], t["stop_key"] or "_pretour"), []).append(t)
    for rows in out.values():
        for i in range(0, len(rows), 30):          # long stops: 30 lines at a time
            yield rows[i:i + 30]


_client = None


def ask(prompt, content, field, n):
    """One request; returns the list under `field` when it has n items, else None."""
    global _client
    if _client is None:
        load_env()
        from openai import OpenAI
        _client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    for attempt in range(3):
        try:
            r = _client.chat.completions.create(model=MODEL, temperature=0, response_format={"type": "json_object"},
                                                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}])
            got = json.loads(r.choices[0].message.content).get(field)
            if isinstance(got, list) and len(got) == n:
                return got
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def run_cached(jobs, cache, cache_path):
    """jobs: list of (key, prompt, content, field, n). Fills cache[key]; returns (new, failed)."""
    from concurrent.futures import ThreadPoolExecutor
    todo = [j for j in jobs if j[0] not in cache]
    failed = 0
    with ThreadPoolExecutor(8) as ex:
        for i, (j, got) in enumerate(zip(todo, ex.map(lambda j: ask(*j[1:]), todo))):
            if got is None:
                failed += 1
            else:
                cache[j[0]] = got
            if (i + 1) % 40 == 0:
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
    if todo:
        cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return len(todo) - failed, failed


def do_label(data):
    turns = read(data / "tables" / "turns.csv")
    cache_path = data / "labels" / "cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    h = lambda *parts: hashlib.sha1("\n".join((VERSION, MODEL) + parts).encode("utf-8")).hexdigest()

    # task 1: kind of line
    jobs, plan = [], []
    for rows in chunks(turns):
        content = "\n".join(f'{i + 1}. {r["role"]}: {r["text"]}' for i, r in enumerate(rows))
        key = h("lines", content)
        jobs.append((key, PROMPT_LINES, content, "lines", len(rows)))
        plan.append((key, rows))
    new1, failed1 = run_cached(jobs, cache, cache_path)
    lab = {}
    for key, rows in plan:
        for r, g in zip(rows, cache.get(key) or []):
            lab[(r["episode_id"], r["turn"])] = g if isinstance(g, dict) else {}

    # task 2: reply to each robot question = the visitor's next line before the robot speaks again
    by_ep = {}
    for t in turns:
        by_ep.setdefault(t["episode_id"], []).append(t)
    pairs, resp = [], {}
    for ep, rows in by_ep.items():
        for i, t in enumerate(rows):
            if t["role"] != "robot" or t["segment"] == "script" or not lab.get((ep, t["turn"]), {}).get("asks_question"):
                continue
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            if nxt is None or nxt["role"] != "user":
                resp[(ep, t["turn"])] = "no_reply"
            else:
                pairs.append(((ep, t["turn"]), t["text"], nxt["text"]))
    jobs, plan2 = [], []
    for i in range(0, len(pairs), 20):
        part = pairs[i:i + 20]
        content = "\n".join(f'{k + 1}. robot: {q}\n   visitor: {u}' for k, (_, q, u) in enumerate(part))
        key = h("pairs", content)
        jobs.append((key, PROMPT_PAIRS, content, "pairs", len(part)))
        plan2.append((key, part))
    new2, failed2 = run_cached(jobs, cache, cache_path)
    for key, part in plan2:
        for (ident, _, _), g in zip(part, cache.get(key) or []):
            v = g.get("response") if isinstance(g, dict) else None
            resp[ident] = v if v in RESPONSES else ""

    out = []
    for t in turns:
        if t["segment"] == "script":
            continue
        g = lab.get((t["episode_id"], t["turn"]))
        if g is None:
            continue                                   # its request failed: not labelled, will be retried next run
        user = t["role"] == "user"
        isq = bool(g.get("is_question")) and g.get("q_type") in Q_TYPES and g.get("q_type") != "none"
        out.append({"participant_id": t["participant_id"], "episode_id": t["episode_id"], "turn": t["turn"], "role": t["role"],
                    "stop_key": t["stop_key"], "stop_no": t["stop_no"], "segment": t["segment"],
                    "is_question": int(isq) if user else "", "q_type": (g.get("q_type") if isq else "none") if user else "",
                    "asks_question": "" if user else int(bool(g.get("asks_question"))),
                    "response": "" if user else resp.get((t["episode_id"], t["turn"]), ""),
                    "model": MODEL, "prompt_version": VERSION})
    out.sort(key=lambda r: (r["participant_id"], r["episode_id"], int(r["turn"])))
    write(data / "tables" / "turn_labels.csv", out, list(out[0].keys()) if out else ["episode_id"])
    n_lines = sum(1 for t in turns if t["segment"] != "script")
    print(f"{len(out)} of {n_lines} lines labelled ({new1 + new2} new request(s), {failed1 + failed2} failed) -> {data / 'tables' / 'turn_labels.csv'}")
    return 1 if failed1 + failed2 else 0


def do_sample(data, share, seed):
    turns = read(data / "tables" / "turns.csv")
    by_ep = {}
    for t in turns:
        by_ep.setdefault(t["episode_id"], []).append(t)
    cand = []
    for ep, rows in by_ep.items():
        for i, t in enumerate(rows):
            if t["segment"] == "script":
                continue
            cand.append({"participant_id": t["participant_id"], "episode_id": ep, "turn": t["turn"], "role": t["role"],
                         "line_before": f'{rows[i - 1]["role"]}: {rows[i - 1]["text"]}' if i else "",
                         "text": t["text"],
                         "line_after": f'{rows[i + 1]["role"]}: {rows[i + 1]["text"]}' if i + 1 < len(rows) else "",
                         "human_is_question": "", "human_q_type": "", "human_asks_question": "", "human_response": ""})
    rng = random.Random(seed)
    pick = []
    for role in ("user", "robot"):
        pool = [c for c in cand if c["role"] == role]
        pick += rng.sample(pool, max(1, round(len(pool) * share))) if pool else []
    pick.sort(key=lambda r: (r["episode_id"], int(r["turn"])))
    path = data / "labels" / "human_check.csv"
    if path.exists():
        print(f"{path} already exists; not overwritten (delete or rename it to draw a new sample).")
        return 1
    write(path, pick, list(pick[0].keys()))
    print(f"{len(pick)} of {len(cand)} lines -> {path}\n"
          "user lines: human_is_question (1/0), human_q_type (content / clarification / proceed / none)\n"
          "robot lines: human_asks_question (1/0), human_response (answered / minimal / ignored / no_reply; empty when no question)")
    return 0


def kappa(a, b):
    n = len(a)
    if not n:
        return None, None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def do_agreement(data):
    human = read(data / "labels" / "human_check.csv")
    model = {(r["episode_id"], r["turn"]): r for r in read(data / "tables" / "turn_labels.csv")}
    res = {}
    for field, col, role in (("is_question", "human_is_question", "user"), ("q_type", "human_q_type", "user"),
                             ("asks_question", "human_asks_question", "robot"), ("response", "human_response", "robot")):
        a, b = [], []
        for h in human:
            m = model.get((h["episode_id"], h["turn"]))
            if h["role"] != role or m is None or (h[col].strip() == "" and field in ("is_question", "asks_question")):
                continue
            if field == "response" and h["human_asks_question"].strip() not in ("1", "1.0"):
                continue
            hv = h[col].strip().lower()
            a.append(str(int(float(hv))) if field in ("is_question", "asks_question") else (hv or "none"))
            b.append(str(m[field]) if field in ("is_question", "asks_question") else (m[field] or "none"))
        po, k = kappa(a, b)
        res[field] = {"n": len(a), "agreement": None if po is None else round(po, 3), "kappa": None if k is None else round(k, 3)}
        print(f"{field:14} n={len(a):4}  agreement={'-' if po is None else f'{po:.3f}'}  kappa={'-' if k is None else f'{k:.3f}'}")
    (data / "labels" / "agreement.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "remote"))
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--agreement", action="store_true")
    ap.add_argument("--share", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    data = Path(a.data)
    if a.sample:
        return do_sample(data, a.share, a.seed)
    if a.agreement:
        return do_agreement(data)
    return do_label(data)


if __name__ == "__main__":
    sys.exit(main())
