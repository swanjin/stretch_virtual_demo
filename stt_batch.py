"""Transcribe the post-survey recordings that are still "pending" (run on the machine with the GPU).

    C:\\Users\\jinsw\\stt_env\\Scripts\\python.exe stt_batch.py --data data/remote

Reads <data>/sessions/web_episodes_*.json, transcribes each pending recording under <data>/survey_audio/
with the same model and settings as stt_server.py, and writes the transcript back into the session file
(post_survey_audio[key]: transcript, stt_status "done", stt_model, transcribed_at). It also writes
<data>/survey_transcripts.csv with one row per recording. --redo transcribes every recording again.
Do not run it on the folder of a tour app that is running: the app writes the same session files.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data"), help="data folder holding sessions/ and survey_audio/ (default: data)")
    ap.add_argument("--redo", action="store_true", help="transcribe every recording again, not only the pending ones")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    sessions = sorted((data / "sessions").glob("web_episodes_*.json"))
    if not sessions:
        print(f"No session files under {data / 'sessions'}", file=sys.stderr)
        return 1

    todo = []
    for p in sessions:
        try:
            ep = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"skip {p.name}: {e}", file=sys.stderr)
            continue
        for key, rec in (ep.get("post_survey_audio") or {}).items():
            if isinstance(rec, dict) and (a.redo or rec.get("stt_status") != "done"):
                todo.append((p, key))
    print(f"{len(todo)} recording(s) to transcribe in {len(sessions)} session file(s)")
    if todo:
        os.environ.setdefault("STT_ROOT", str(data / "survey_audio"))
        from stt_server import transcribe_file   # loads the model

    done = missing = failed = 0
    for p, key in todo:
        ep = json.loads(p.read_text(encoding="utf-8"))
        rec = ep["post_survey_audio"][key]
        wav = data / "survey_audio" / str(rec.get("file", ""))
        if not wav.is_file():
            rec["stt_status"] = "error"; rec["stt_error"] = "audio file not found"
            missing += 1
        else:
            try:
                out = transcribe_file(wav)
                rec.pop("stt_error", None)
                rec.update({"stt_status": "done", "transcript": out["text"], "stt_model": out["model"],
                            "transcribed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                done += 1
                print(f"  {ep.get('user_name')} / {key} ({out['seconds']} s): {out['text'][:70]}")
            except Exception as e:
                rec["stt_status"] = "error"; rec["stt_error"] = f"{type(e).__name__}: {e}"[:300]
                failed += 1
        tmp = p.with_suffix(".json.part")
        tmp.write_text(json.dumps(ep, ensure_ascii=False, indent=2), encoding="utf-8")
        _replace(tmp, p)

    # one row per recording, with the question text from the post-survey
    rows = []
    for p in sessions:
        try:
            ep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        asked = {q.get("key"): q for q in (ep.get("post_survey") or {}).get("answers", []) if isinstance(q, dict)}
        for key, rec in (ep.get("post_survey_audio") or {}).items():
            if isinstance(rec, dict):
                q = asked.get(key, {})
                rows.append({"episode_id": ep.get("episode_id"), "user_name": ep.get("user_name"), "key": key,
                             "question": q.get("question", ""), "seconds": rec.get("seconds"),
                             "stt_status": rec.get("stt_status"), "transcript": rec.get("transcript") or "",
                             "typed_answer": q.get("answer", ""), "audio_file": rec.get("file", "")})
    if rows:
        with open(data / "survey_transcripts.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    print(f"done {done}, audio missing {missing}, failed {failed}; {len(rows)} row(s) in {data / 'survey_transcripts.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
