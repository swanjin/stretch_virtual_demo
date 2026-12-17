"""Live dashboard for the data collection. Runs on this computer only (127.0.0.1).

    py -3.14 dashboard.py                    then open http://127.0.0.1:5055
    py -3.14 dashboard.py --every 30         download from the server every 30 s (default 60, min 20)
    py -3.14 dashboard.py --no-fetch         no download: show what is already in data/remote
    py -3.14 dashboard.py --llm              also run the language-model steps (question labels, zero-shot baseline);
                                             they are OFF by default because they use the OpenAI API

What it does, in a loop:
  1. downloads new data from the server into data/remote (fetch_data.py; nothing downloaded is ever lost)
  2. when something changed: rebuilds the tables and the metrics (build_tables.py, analysis/analyze.py)
  3. when a stop or a session was completed since the last time: also labels the new lines and re-evaluates
     the models (analysis/label_turns.py, analysis/eval_models.py); these use the OpenAI API and are cached
The page asks for the current state every 10 s and redraws itself.

The page shows participant IDs only, never names. "Simulated" in the page's data menu shows data/sim
(python sim_sessions.py), clearly marked, to try the dashboard without participants. "Test run, 10 agents"
shows the archived end-to-end test of 2026-12-09 (data/remote_step7_test_20261209): sessions that Claude agents
played through the real page. That set is read-only here: its tables carry question labels made by hand in that
run, so the page never rebuilds them.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_data   # noqa: E402
import dash_extra   # noqa: E402
import fetch_data   # noqa: E402

app = Flask(__name__, static_folder=None)
SETS = {"remote": HERE / "data" / "remote",                          # Data Collection Study (the visitor chooses the persona)
        "evaluation": HERE / "data" / "remote_evaluation",           # Evaluation Study (the model chooses); its own server folder
        "claude10": HERE / "data" / "claude_sim_20261209"}
READONLY = {"claude10"}                                             # shown as computed; never rebuilt from the page
BANNERS = {"evaluation": "EVALUATION STUDY - the robot used the persona the model predicted; the visitor did not choose. "
                         "Where a chart says \"chose\" or \"choice\", read \"the persona the robot used\". Prediction accuracy does not apply here.",
           "claude10": "SIMULATED - not participants. 10 sessions played by two Claude agents each (robot, visitor); no OpenAI chat call. "
                       "The visitor agent got gender and five trait levels only. Recompute is off for this set."}
ST = {"fetch": {"enabled": True, "last_ok": None, "last_try": None, "error": None, "last_change": None, "every": 60},
      "pipeline": {"running": False, "step": "", "last_done": None, "error": None, "heavy_last": None},
      "llm": False}
LOCK = threading.Lock()
N_STOPS = 8


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def step(args):
    ST["pipeline"]["step"] = args[0]
    r = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(f"{args[0]}: {(r.stderr or r.stdout).strip()[-400:]}")


def signature(data: Path):
    """Changes when a stop gets a label or a post-survey is finished: the moment the costly steps are worth running."""
    n = 0
    for f in sorted((data / "sessions").glob("web_episodes_*.json")):
        try:
            ep = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if ep.get("participant_id"):
            n += sum(1 for s in ep.get("stops") or [] if s.get("label") in ("A", "B")) + 100 * bool((ep.get("post_survey") or {}).get("completed"))
    return n


def pipeline(data: Path, heavy: bool):
    with LOCK:
        p = ST["pipeline"]
        p.update(running=True, error=None)
        try:
            d = ["--data", str(data)]
            step(["build_tables.py", *d])
            if heavy:
                if ST["llm"]:
                    step(["analysis/label_turns.py", *d])
                step(["analysis/eval_models.py", *d] + ([] if ST["llm"] else ["--no-llm"]))
                p["heavy_last"] = now()
            step(["analysis/analyze.py", *d, "--no-figures"])
            p["last_done"] = now()
        except Exception as e:
            p["error"] = str(e)[:500]
        finally:
            p.update(running=False, step="")


def loop(every: int):
    data = SETS["remote"]
    conf = HERE / "deploy" / "server.local.json"
    local = json.loads(conf.read_text(encoding="utf-8")) if conf.exists() else {}
    last_sig, first = None, True
    while True:
        f = ST["fetch"]
        changed = False
        if f["enabled"]:
            f["last_try"] = now()
            try:
                if not local.get("host") or not local.get("admin_key"):
                    raise RuntimeError("deploy/server.local.json has no host or admin_key")
                c = fetch_data.fetch(f"https://{local['host']}", local["admin_key"], data, "sessions,raw,survey_audio,consents,participants")
                f.update(last_ok=now(), error=None)
                changed = bool(c["new"] or c["changed"])
                if changed:
                    f["last_change"] = now()
            except Exception as e:
                f["error"] = f"{type(e).__name__}: {e}"[:300]
        if (data / "sessions").exists() and (changed or first or not (data / "analysis" / "results.json").exists()):
            sig = signature(data)
            pipeline(data, heavy=(sig != last_sig))
            if not ST["pipeline"]["error"]:
                last_sig = sig
        # Evaluation Study: same download, its own folder; tables and descriptive metrics only (no prediction test).
        ev = SETS["evaluation"]
        try:
            if f["enabled"] and local.get("host") and local.get("admin_key"):
                c2 = fetch_data.fetch(f"https://{local['host']}", local["admin_key"], ev, "sessions,raw,survey_audio,consents,participants", "evaluation")
                if (ev / "sessions").exists() and (c2["new"] or c2["changed"] or first or not (ev / "analysis" / "results.json").exists()):
                    pipeline(ev, heavy=False)
        except Exception as e:
            ST["eval_fetch_error"] = f"{type(e).__name__}: {e}"[:300]
        else:
            ST["eval_fetch_error"] = None
        first = False
        time.sleep(every)


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def session_rows(data: Path, all_as_people: bool = False):
    """One row per session for the monitoring table, test sessions included (marked). No names.
    all_as_people: a set made only of test sessions - show them under the T-xxxxxx IDs its tables use."""
    rows = []
    dropped = set()
    if all_as_people and (data / "tables" / "sessions.csv").exists():
        with open(data / "tables" / "sessions.csv", encoding="utf-8-sig", newline="") as fh:
            dropped = {r["episode_id"] for r in csv.DictReader(fh) if r.get("excluded") == "1"}
    for f in sorted((data / "sessions").glob("web_episodes_*.json")) if (data / "sessions").exists() else []:
        try:
            ep = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            rows.append({"episode_id": f.stem.replace("web_episodes_", ""), "participant_id": "", "missing": "file cannot be read", "test": False})
            continue
        r = check_data.check(ep, data, N_STOPS)
        r["test"] = not ep.get("participant_id")
        if all_as_people and str(ep.get("episode_id", "")) in dropped: continue   # inspection runs left out of this set
        if all_as_people and r["test"]:
            r["participant_id"] = "T-" + "".join(c for c in str(ep.get("episode_id", "")) if c.isalnum())[:6]
            r["test"] = False
            left = [m for m in str(r.get("missing") or "").split("; ") if m and m != "participant ID"]   # these sessions never had an ID
            r["missing"] = "; ".join(left)
            if "complete" in r: r["complete"] = int(not left)
            if left: continue                                  # this set shows (and analyses) finished sessions only
        if r["test"]: continue                                 # test sessions (no participant ID) are not listed; their files stay
        r["episode_id"] = r["episode_id"][:8]
        ev = ep.get("events") or []
        last = max([e.get("t") or 0 for e in ev] + [m.get("t") or 0 for m in ep.get("conversation") or []] + [0])
        age = round(time.time() - last / 1000) if last else None
        r["last_activity_s"] = age if age is None or age >= 0 else None   # a clock in the future (simulated data) is not "live"
        scr = next((e.get("screen") for e in reversed(ev) if e.get("type") == "screen"), "")
        r["screen"] = scr or ""
        rows.append(r)
    rows.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    return rows


@app.route("/")
def index():
    return send_from_directory(HERE / "dashboard", "index.html", max_age=0)


def _extra(data: Path, all_as_people: bool):
    try:
        return dash_extra.build(data, all_as_people)
    except Exception as e:           # these tabs must never take the rest of the page down
        return {"error": f"{type(e).__name__}: {e}"[:300]}


@app.route("/tabs.js")
def tabs_js():
    return send_from_directory(HERE / "dashboard", "tabs.js", max_age=0)


@app.route("/api/state")
def state():
    name = request.args.get("data", "remote")
    data = SETS.get(name, SETS["remote"])
    res = data / "analysis" / "results.json"
    results = None
    if res.exists():
        try:
            results = json.loads(res.read_text(encoding="utf-8"))
        except ValueError:
            results = None
    truth = data / "TRUTH.json"
    if name not in SETS:
        name = "remote"
    return jsonify({"data": name, "simulated": name == "sim", "banner": BANNERS.get(name), "readonly": name in READONLY,
                    "now": now(), "n_stops": N_STOPS,
                    "fetch": ST["fetch"] if name in ("remote", "evaluation") else None, "eval_fetch_error": ST.get("eval_fetch_error"), "pipeline": ST["pipeline"], "llm": ST["llm"],
                    "sessions": session_rows(data, all_as_people=name in READONLY), "results": results,
                    "extra": _extra(data, name in READONLY),   # Time / Tokens / Pre-survey tabs (dash_extra.py)
                    "sim_rules": json.loads(truth.read_text(encoding="utf-8")).get("note") if truth.exists() else None,
                    "sets": {k: (v / "sessions").exists() for k, v in SETS.items()}})


@app.route("/api/refresh", methods=["POST"])
def refresh():
    """Rebuild tables and metrics now (the data menu's set); heavy steps included."""
    name = request.args.get("data", "remote")
    data = SETS.get(name, SETS["remote"])
    if name in READONLY:
        return jsonify({"ok": False, "why": "this data set is read-only"})
    if ST["pipeline"]["running"]:
        return jsonify({"ok": False, "why": "already running"})
    if not (data / "sessions").exists():
        return jsonify({"ok": False, "why": "no sessions in this data set"})
    threading.Thread(target=pipeline, args=(data, True), daemon=True).start()
    return jsonify({"ok": True})


def main():
    global N_STOPS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=5055)
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--llm", action="store_true", help="run the language-model steps (OpenAI API); off by default")
    ap.add_argument("--no-llm", action="store_true", help="kept for old commands; this is the default now")
    a = ap.parse_args()
    tour = json.loads((HERE / "data" / "tour_content.json").read_text(encoding="utf-8"))
    N_STOPS = len([k for k in tour["sequence"] if k not in set(tour.get("practice") or [])])
    ST["fetch"].update(enabled=not a.no_fetch, every=max(20, a.every))
    ST["llm"] = bool(a.llm) and not a.no_llm
    threading.Thread(target=loop, args=(max(20, a.every),), daemon=True).start()
    print(f"Dashboard: http://127.0.0.1:{a.port}   (download every {max(20, a.every)} s: {'on' if not a.no_fetch else 'off'})", flush=True)
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
