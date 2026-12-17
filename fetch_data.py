"""Download the data collected on the remote server (sessions, raw log, survey recordings, signed
consents, participant ID table).

    python fetch_data.py                                  (server and key from deploy/server.local.json)
    python fetch_data.py --watch 60                       (keep running: download again every 60 s)
    python fetch_data.py https://your-app.example.com     (another server)

The server must have ADMIN_KEY set. Here the key comes from deploy/server.local.json (written by
deploy/deploy.py env), else from the ADMIN_KEY environment variable, else it is asked for (not shown
while typing). Files are unpacked into data/remote/ (git-ignored), next to the local data, never over
it. Nothing already downloaded is lost:

  - a file that is no longer on the server stays in data/remote/;
  - before a changed file is replaced, the old copy goes to data/remote/_replaced/<time>/;
  - a raw log (raw/*.jsonl, lines are only ever added) is replaced only when the server copy begins
    with the local one; otherwise the local copy stays, the server copy goes to
    data/remote/_conflict/<time>/, and a warning is printed;
  - transcripts written into a session file by stt_batch.py are carried over to the new copy;
  - each downloaded zip is kept in data/remote/_snapshots/ (the newest 30).

Then check the data and transcribe the recordings:

    python check_data.py
    C:\\Users\\jinsw\\stt_env\\Scripts\\python.exe stt_batch.py --data data/remote
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP_SNAPSHOTS = 30


def _replace(tmp: Path, dest: Path) -> None:
    for i in range(20):                      # a sync client (Dropbox) can hold the file for a moment
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.25)


def _keep_transcripts(old: bytes, new: bytes) -> bytes:
    """Session file: where the server copy has no transcript for a recording and the local copy has
    one (written by stt_batch.py), keep the local one."""
    try:
        o, n = json.loads(old.decode("utf-8")), json.loads(new.decode("utf-8"))
        changed = False
        for key, rec in (o.get("post_survey_audio") or {}).items():
            tgt = (n.get("post_survey_audio") or {}).get(key)
            if (isinstance(rec, dict) and isinstance(tgt, dict) and rec.get("stt_status") == "done"
                    and tgt.get("stt_status") != "done" and rec.get("file") == tgt.get("file")
                    and rec.get("seconds") == tgt.get("seconds")):
                for k in ("stt_status", "transcript", "stt_model", "transcribed_at"):
                    if k in rec:
                        tgt[k] = rec[k]
                tgt.pop("stt_error", None)
                changed = True
        return json.dumps(n, ensure_ascii=False, indent=2).encode("utf-8") if changed else new
    except Exception:
        return new


def fetch(url: str, key: str, out: Path, what: str, study: str = "") -> dict:
    """One download + merge. Returns counts: new, changed, same, kept (not replaced), files (on server).
    study "evaluation" = the Evaluation Study's data (server folder data/evaluation); "" = the Data Collection Study.
    The two are never unpacked into the same folder: the server names the study it sent, and a server that does
    not know about studies yet (it would send the collection data) is refused."""
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    zip_path = out / "_download.zip.part"
    req = urllib.request.Request(url.rstrip("/") + "/admin/export",
                                 data=urllib.parse.urlencode({"what": what, **({"study": study} if study else {})}).encode(),
                                 headers={"X-Admin-Key": key}, method="POST")
    with urllib.request.urlopen(req, timeout=1800) as r, open(zip_path, "wb") as f:
        if study and r.headers.get("X-Study") != study:
            raise OSError(f"the server did not send the {study} study (it answered for {r.headers.get('X-Study') or 'an older version'})")
        while chunk := r.read(1 << 20):
            f.write(chunk)

    c = {"new": 0, "changed": 0, "same": 0, "kept": 0, "files": 0}
    root = out.resolve()
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise OSError("the downloaded zip is damaged; nothing was unpacked")
        for info in z.infolist():
            dest = (root / info.filename).resolve()
            if info.is_dir() or root not in dest.parents or info.filename.startswith("_"):   # nothing outside the folder
                continue
            c["files"] += 1
            data = z.read(info)
            old = dest.read_bytes() if dest.exists() else None
            if old is not None and dest.parent.name == "sessions" and dest.suffix == ".json":
                data = _keep_transcripts(old, data)
            if old == data:
                c["same"] += 1
                continue
            if old is not None:
                if dest.suffix == ".jsonl" and dest.parent.name == "raw":
                    if not data.startswith(old):     # lines are only ever added: the server copy must begin with ours
                        other = root / "_conflict" / stamp / info.filename
                        other.parent.mkdir(parents=True, exist_ok=True)
                        other.write_bytes(data)
                        print(f"WARNING: {info.filename} on the server does not continue the local copy "
                              f"(server {len(data)} bytes, local {len(old)}). Local copy kept; server copy saved in {other}",
                              file=sys.stderr)
                        c["kept"] += 1
                        continue
                    c["changed"] += 1                # only grew: nothing to keep from the old copy
                    tmp = dest.with_name(dest.name + ".part")
                    tmp.write_bytes(data)
                    _replace(tmp, dest)
                    continue
                bak = root / "_replaced" / stamp / info.filename
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, bak)
                c["changed"] += 1
            else:
                c["new"] += 1
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            _replace(tmp, dest)

    snaps = root / "_snapshots"
    if c["new"] or c["changed"] or not snaps.exists():
        snaps.mkdir(exist_ok=True)
        _replace(zip_path, snaps / f"tour_data_{stamp}.zip")
        for old_zip in sorted(snaps.glob("tour_data_*.zip"))[:-KEEP_SNAPSHOTS]:
            old_zip.unlink()
    else:
        zip_path.unlink()
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url", nargs="?", help="address of the server; default: the one in deploy/server.local.json")
    ap.add_argument("--study", default="", choices=["", "evaluation"], help="evaluation = the Evaluation Study's data (unpacked into data/remote_evaluation)")
    ap.add_argument("--out", default="", help="folder to unpack into (default: data/remote, or data/remote_evaluation with --study evaluation)")
    ap.add_argument("--what", default="sessions,raw,survey_audio,consents,participants",
                    help="comma-separated: sessions, raw, survey_audio, consents, participants")
    ap.add_argument("--watch", type=int, default=0, metavar="SECONDS", help="keep running and download again every SECONDS (min 20)")
    a = ap.parse_args()

    local = {}
    conf = HERE / "deploy" / "server.local.json"
    if conf.exists():
        local = json.loads(conf.read_text(encoding="utf-8"))
    url = a.url or (f"https://{local['host']}" if local.get("host") else "")
    if not url:
        print("No server address: pass one, or create deploy/server.local.json.", file=sys.stderr)
        return 1
    same = not a.url or urllib.parse.urlparse(a.url).hostname == local.get("host")   # the stored key is for that server only
    key = (local.get("admin_key") if same else None) or os.environ.get("ADMIN_KEY") or getpass.getpass("ADMIN_KEY: ")
    out = Path(a.out) if a.out else HERE / "data" / ("remote_evaluation" if a.study == "evaluation" else "remote")

    def once() -> int:
        try:
            c = fetch(url, key, out, a.what, a.study)
        except urllib.error.HTTPError as e:
            why = {403: "wrong ADMIN_KEY", 404: "ADMIN_KEY is not set on the server"}.get(e.code, str(e))
            print(f"Download failed: {why}", file=sys.stderr)
            return 1
        except (urllib.error.URLError, OSError, zipfile.BadZipFile) as e:
            print(f"Download failed: {e}", file=sys.stderr)
            return 1
        if not a.watch or c["new"] or c["changed"] or c["kept"]:
            print(f"{time.strftime('%H:%M:%S')}  {c['files']} files on the server: {c['new']} new, {c['changed']} changed, "
                  f"{c['same']} unchanged" + (f", {c['kept']} NOT replaced (see warning)" if c["kept"] else "") + f"  -> {out}",
                  flush=True)
        return 0

    if not a.watch:
        return once()
    print(f"Downloading every {max(20, a.watch)} s. Ctrl+C to stop.", flush=True)
    try:
        while True:
            once()
            time.sleep(max(20, a.watch))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
