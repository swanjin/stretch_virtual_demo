"""Check that each downloaded session is complete.

    python check_data.py                      (checks data/remote)
    python check_data.py --data data          (checks the local data folder)
    python check_data.py --all                (also lists test sessions: names starting with zz, no ID)

One row per session: what was saved and what is missing. Also writes <data>/_check.csv.
A session is COMPLETE when it has: a participant ID, a signed consent, a finished pre-survey with all
ten TIPI items, a label and both ratings for every main-tour stop, a finished post-survey, a
conversation and event log, and a raw log that holds every stop of the session file.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent



def input_override(ep_id: str, recorded: str) -> str:
    """Input mode to show for a session: data/input_overrides.json (researcher decisions) wins over the
    recorded mode. The session files themselves are never changed."""
    try:
        o = json.loads((HERE / "data" / "input_overrides.json").read_text(encoding="utf-8")).get(ep_id) or {}
    except (OSError, ValueError):
        o = {}
    return o.get("input") or recorded

def load_raw(path: Path) -> list:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append({"route": "?", "body": {}})   # a cut-off last line
    return rows


def _eastern(iso):
    """UTC time of the data -> US Eastern wall time for the printed list (EDT from the second Sunday of March 2:00
    to the first Sunday of November 2:00, else EST). Done by hand: this Python has no time-zone database on Windows."""
    import datetime as dt
    try:
        u = dt.datetime.strptime(str(iso)[:19], "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return str(iso)[:19]
    def nth_sunday(month, n):
        d = dt.datetime(u.year, month, 1)
        return d + dt.timedelta(days=(6 - d.weekday()) % 7 + 7 * (n - 1))
    edt = nth_sunday(3, 2) + dt.timedelta(hours=7) <= u < nth_sunday(11, 1) + dt.timedelta(hours=6)   # 2:00 local, in UTC
    return (u - dt.timedelta(hours=4 if edt else 5)).strftime("%Y-%m-%d %H:%M:%S")


def check(ep: dict, data: Path, n_stops: int) -> dict:
    ep_id = str(ep.get("episode_id", ""))
    miss = []
    stops = [s for s in ep.get("stops") or [] if str(s.get("stop_id", "")).isdigit()]
    labelled = [s for s in stops if s.get("label") in ("A", "B")]
    rated = [s for s in labelled if s.get("interest") and s.get("fatigue")]
    pre, post = ep.get("pre_survey") or {}, ep.get("post_survey") or {}
    tipi_ok = len([v for v in pre.get("tipi") or [] if v]) == 10
    consent = sorted((data / "consents").glob(f"consent_*_{ep_id}.pdf")) if ep_id else []
    conv, ev = ep.get("conversation") or [], ep.get("events") or []
    audio = ep.get("post_survey_audio") or {}
    audio_missing = [k for k, r in audio.items() if isinstance(r, dict) and r.get("file")
                     and not (data / "survey_audio" / ep_id / str(r["file"])).exists()
                     and not (data / "survey_audio" / str(r["file"])).exists()]
    audio_pending = [k for k, r in audio.items() if isinstance(r, dict) and r.get("stt_status") != "done"]
    raw = load_raw(data / "raw" / f"{ep_id}.jsonl")
    raw_stops = {str((r.get("body") or {}).get("stop_id")) for r in raw if r.get("route") == "/save_persona_datapoint"}
    raw_missing = [str(s.get("stop_id")) for s in labelled if str(s.get("stop_id")) not in raw_stops]
    speech = [e for e in ev if e.get("type") == "speech"]
    errors = [e for e in ev if e.get("type") == "error"]

    if not ep.get("participant_id"): miss.append("participant ID")
    if not consent: miss.append("consent")
    if not pre.get("completed"): miss.append("pre-survey")
    elif not tipi_ok: miss.append("TIPI items")
    if len(labelled) < n_stops: miss.append(f"choices {len(labelled)}/{n_stops}")
    if len(rated) < len(labelled): miss.append(f"ratings {len(rated)}/{len(labelled)}")
    if not post.get("completed"): miss.append("post-survey")
    if post.get("ended_early"): miss.append("ended early")
    if not conv: miss.append("conversation log")
    if not ev: miss.append("event log")
    elif not speech: miss.append("timing events")
    if not raw: miss.append("raw log")
    elif raw_missing: miss.append("raw log lacks stops " + ",".join(raw_missing))
    if audio_missing: miss.append("audio files " + ",".join(audio_missing))
    log = ep.get("log") or {}
    return {"participant_id": ep.get("participant_id") or "", "episode_id": ep_id,
            "started_at": log.get("started_at") or (stops[0].get("created_at") if stops else "") or "",
            "updated_at": log.get("updated_at") or "", "input": input_override(ep_id, (log.get("client") or {}).get("input", "")),
            "build": (log.get("client") or {}).get("build", ""),
            "consent": int(bool(consent)), "pre_survey": int(bool(pre.get("completed"))), "tipi": int(tipi_ok),
            "stops_labelled": len(labelled), "stops_rated": len(rated), "post_survey": int(bool(post.get("completed"))),
            "messages": len(conv), "events": len(ev), "timing_events": len(speech), "raw_lines": len(raw),
            "audio": len(audio), "audio_untranscribed": len(audio_pending), "page_errors": len(errors),
            "complete": int(not miss), "missing": "; ".join(miss)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "remote"))
    ap.add_argument("--stops", type=int, default=8, help="main-tour stops per session (default 8)")
    ap.add_argument("--all", action="store_true", help="include test sessions")
    a = ap.parse_args()
    data = Path(a.data)
    files = sorted((data / "sessions").glob("web_episodes_*.json"))
    if not files:
        print(f"No session files in {data / 'sessions'}.")
        return 0
    rows, bad, skipped = [], [], 0
    seen = set()
    for f in files:
        try:
            ep = json.loads(f.read_text(encoding="utf-8"))
        except ValueError as e:
            bad.append(f"{f.name}: cannot be read ({e})")
            continue
        seen.add(str(ep.get("episode_id", "")))
        test = str(ep.get("user_name", "")).strip().lower().startswith("zz")
        if test and not a.all:
            skipped += 1
            continue
        rows.append(check(ep, data, a.stops))
    # sessions that reached the server (raw log) but have no session file
    for r in sorted((data / "raw").glob("*.jsonl")) if (data / "raw").exists() else []:
        if r.stem not in seen:
            bad.append(f"raw/{r.name}: no session file for this raw log")
    # one person, several sessions
    by_pid: dict = {}
    for r in rows:
        if r["participant_id"]:
            by_pid.setdefault(r["participant_id"], []).append(r)
    rows.sort(key=lambda r: (r["participant_id"] or "~", r["started_at"]))

    print(f"{'ID':5} {'started (US Eastern)':20} {'in':5} {'cons':4} {'pre':3} {'stops':5} {'post':4} {'msgs':5} {'events':6} {'raw':4}  status")
    for r in rows:
        print(f"{r['participant_id'] or '-':5} {_eastern(r['started_at']):20} {r['input']:5} {r['consent']:^4} {r['pre_survey']:^3} "
              f"{r['stops_labelled']:>2}/{a.stops:<2} {r['post_survey']:^4} {r['messages']:5} {r['events']:6} {r['raw_lines']:4}  "
              + ("COMPLETE" if r["complete"] else "missing: " + r["missing"]))
    done = sum(r["complete"] for r in rows)
    print(f"\n{len(rows)} session(s), {done} complete, {len(rows) - done} incomplete; {len(by_pid)} participant ID(s)"
          + (f"; {skipped} test session(s) not listed (--all)" if skipped else ""))
    for pid, rs in by_pid.items():
        if len(rs) > 1:
            print(f"NOTE: {pid} has {len(rs)} sessions ({sum(x['complete'] for x in rs)} complete): decide which one to analyse")
    for b in bad:
        print("PROBLEM:", b)
    out = data / "_check.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["episode_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"written: {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
