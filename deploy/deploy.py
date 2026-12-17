#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Deploy the Mimi tour web app to its Ubuntu server.

  python deploy/deploy.py setup        once: packages, service, HTTPS (safe to repeat)
  python deploy/deploy.py env          write the server's .env from the local .env (+ STT_URL=off, ADMIN_KEY)
  python deploy/deploy.py videos       upload the tour videos named in data/tour_content.json (skips unchanged files)
  python deploy/deploy.py code         upload code, install requirements, restart; refuses while a session is active
  python deploy/deploy.py status       services, disk, memory, last session activity
  python deploy/deploy.py logs [-n N]  last N lines of the app log
  python deploy/deploy.py files        list what "code" would upload (nothing is sent)

The server address, SSH user and key, and the admin key are read from deploy/server.local.json (never in git):
  {"host": "name.region.cloudapp.azure.com", "user": "azureuser", "key": "C:/Users/me/.ssh/mimi_azure", "admin_key": "..."}
Files travel over ssh's standard input, so local paths with spaces or drive letters are not a problem.
Participant data on the server (data/sessions, data/survey_audio, data/consents) is never touched by a deploy;
"code" first stores a copy of it under /srv/mimi/backups.
"""
import argparse, hashlib, io, json, re, secrets, shlex, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONF = HERE / "server.local.json"
APP = "/srv/mimi/app"
# What the server needs to run. Everything else (data/, .env, local STT scripts, notes) stays on this computer.
CODE = ["app.py", "requirements.txt", "templates", "static", "ml/embed_predictor.py", "ml/train_ours.py",
        "ml/models", "data/tour_content.json"]
ACTIVE_S = 600   # "code" refuses when participant data was written less than this many seconds ago


def conf():
    if not CONF.exists():
        sys.exit(f"Missing {CONF}. Create it with host, user and key (see the top of deploy.py).")
    c = json.loads(CONF.read_text(encoding="utf-8"))
    for k in ("host", "user", "key"):
        if not c.get(k):
            sys.exit(f"{CONF.name}: '{k}' is missing")
    return c


def _ssh(c):
    return ["ssh", "-i", c["key"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", f'{c["user"]}@{c["host"]}']


def ssh(c, command, data=None, capture=False, check=True):
    """Run one command line on the server; data (bytes) goes to its standard input."""
    p = subprocess.run(_ssh(c) + [command], input=data, stdin=None if data is not None else subprocess.DEVNULL,
                       stdout=subprocess.PIPE if capture else None, stderr=subprocess.PIPE if capture else None)
    out = (p.stdout or b"").decode("utf-8", "replace") if capture else ""
    if check and p.returncode != 0:
        err = (p.stderr or b"").decode("utf-8", "replace") if capture else ""
        sys.exit(f"remote command failed ({p.returncode}): {command[:100]}\n{out}{err}")
    return out


def sh(c, script, capture=False, check=True):
    """Run a bash script on the server (sent on standard input, so quoting and newlines are not an issue)."""
    return ssh(c, "bash -s", data=("set -euo pipefail\n" + script + "\n").encode("utf-8"), capture=capture, check=check)


def upload(c, local: Path, remote: str):
    """Stream a local file to a path on the server, with progress."""
    size, sent, t0, last = local.stat().st_size, 0, time.time(), 0.0
    p = subprocess.Popen(_ssh(c) + [f"cat > {shlex.quote(remote)}"], stdin=subprocess.PIPE)
    try:
        with open(local, "rb") as f:
            while True:
                b = f.read(1 << 20)
                if not b:
                    break
                p.stdin.write(b)
                sent += len(b)
                if time.time() - last > 2:
                    last = time.time()
                    print(f"\r  {local.name}: {sent / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
        p.stdin.close()
    except (BrokenPipeError, OSError) as e:
        p.kill()
        sys.exit(f"\nupload failed: {local.name} ({e})")
    if p.wait() != 0:
        sys.exit(f"\nupload failed: {local.name}")
    dt = max(time.time() - t0, 0.001)
    print(f"\r  {local.name}: {size / 1e6:.1f} MB in {dt:.0f} s ({size / 1e6 / dt:.1f} MB/s)" + " " * 10)


def code_files():
    def keep(name):
        return not (name == "__pycache__" or name.endswith(".pyc") or ".tmp." in name or name.startswith("zz_"))
    out = []
    for rel in CODE:
        src = ROOT / rel
        if not src.exists():
            print(f"  (not found, skipped: {rel})")
            continue
        for f in ([src] if src.is_file() else sorted(q for q in src.rglob("*") if q.is_file())):
            relp = f.relative_to(ROOT)
            if all(keep(part) for part in relp.parts):
                out.append((f, relp.as_posix()))
    return out


def pack() -> bytes:
    def norm(ti):
        ti.uid = ti.gid = 0
        ti.uname = ti.gname = ""
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f, arc in code_files():
            tar.add(f, arcname=arc, filter=norm)
    return buf.getvalue()


def idle_seconds(c):
    """Seconds since participant data was last written on the server; None when there is none."""
    out = sh(c, "last=$(sudo sh -c 'find " + " ".join(f"{APP}/data/{d}" for d in ("sessions", "survey_audio", "consents", "evaluation/sessions", "evaluation/survey_audio", "evaluation/consents")) +
             " -type f -printf \"%T@\\n\" 2>/dev/null | sort -n | tail -1')\n"
             "[ -n \"$last\" ] && echo $(( $(date +%s) - ${last%.*} )) || echo none", capture=True).strip()
    return None if out in ("", "none") else int(out)


def check_public(c):
    base = f"https://{c['host']}"
    try:
        with urllib.request.urlopen(base + "/tour_content", timeout=30) as r:
            t = json.loads(r.read().decode("utf-8"))
        print(f"public: {base} answers ({len(t.get('sequence', []))} stops)")
    except Exception as e:
        print(f"public: {base} did NOT answer: {e}")
        return False
    return True


def cmd_setup(c, a):
    sh(c, "rm -rf /tmp/mimi_setup && mkdir -p /tmp/mimi_setup")
    for name in ("server_setup.sh", "mimi.service", "Caddyfile.tmpl", "mimi-backup.sh", "mimi-backup.service", "mimi-backup.timer"):
        ssh(c, f"cat > /tmp/mimi_setup/{name}", data=(HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    sh(c, f"sudo bash /tmp/mimi_setup/server_setup.sh {shlex.quote(c['host'])}")


def cmd_env(c, a):
    src = ROOT / ".env"
    if not src.exists():
        sys.exit("No local .env to take the OpenAI key from.")
    drop = {"PORT", "FLASK_DEBUG", "STT_URL", "ADMIN_KEY"}
    lines = []
    for line in src.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#") and "=" in s and s.split("=", 1)[0].strip() not in drop:
            lines.append(s)
    if not c.get("admin_key"):
        c["admin_key"] = secrets.token_urlsafe(32)
        CONF.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
        print("admin key: created, stored in deploy/server.local.json")
    lines += ["STT_URL=off", f"ADMIN_KEY={c['admin_key']}"]
    ssh(c, f"sudo sh -c 'umask 077; cat > {APP}/.env; chown mimi:mimi {APP}/.env'", data=("\n".join(lines) + "\n").encode("utf-8"))
    print("server .env written:", ", ".join(l.split("=", 1)[0].strip() for l in lines), "(values not shown)")
    sh(c, "if systemctl is-active -q mimi; then sudo systemctl restart mimi; fi")


def video_ids():
    t = json.loads((ROOT / "data" / "tour_content.json").read_text(encoding="utf-8"))
    ids = [t["stops"][k].get("video") for k in t["sequence"]] + [t.get("farewell_video")]
    ids = [i for i in dict.fromkeys(ids) if i]
    bad = [i for i in ids if not re.fullmatch(r"[A-Za-z0-9_-]+", i)]
    if bad:
        sys.exit(f"unexpected video ids: {bad}")
    return ids


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_videos(c, a):
    vdir = ROOT / "data" / "video_tour"
    out = sh(c, f"sudo sh -c 'cd {APP}/data/video_tour && ls *.mp4 >/dev/null 2>&1 && sha256sum *.mp4 || true'", capture=True)
    have = {}
    for ln in out.splitlines():
        p = ln.split()
        if len(p) == 2:
            have[p[1].lstrip("*")] = p[0]
    todo, total = [], 0
    # <id>_lq.mp4 = the lighter set the app changes to on a slow connection (static/app.js, setVideoQuality)
    for vid in [v for i in video_ids() for v in (i, i + "_lq")]:
        f = vdir / f"{vid}.mp4"
        if not f.exists():
            print(f"  MISSING on this computer: {f.name}")
            continue
        d = sha256(f)
        if have.get(f.name) == d:
            print(f"  {f.name}: already on the server")
        else:
            todo.append((f, d))
            total += f.stat().st_size
    if todo:
        print(f"uploading {len(todo)} file(s), {total / 1e6:.0f} MB")
    for f, d in todo:
        tmp = f"/tmp/{f.name}.part"
        upload(c, f, tmp)
        sh(c, f"echo '{d}  {tmp}' | sha256sum -c --quiet -\n"
              f"sudo install -o mimi -g mimi -m 640 {tmp} {APP}/data/video_tour/{f.name}\nrm -f {tmp}")
    print(sh(c, f"sudo sh -c 'ls {APP}/data/video_tour | wc -l; du -sh {APP}/data/video_tour | cut -f1'", capture=True).split())


REMOTE_CODE = r"""
ts=$(date -u +%Y%m%dT%H%M%SZ)
if sudo test -d /srv/mimi/app/data/sessions; then      # copy of participant data before anything changes
  sudo tar -czf /srv/mimi/backups/data_$ts.tgz -C /srv/mimi/app --exclude=data/video_tour data
  sudo sh -c 'ls -1t /srv/mimi/backups/data_*.tgz | tail -n +31 | xargs -r rm -f'
  echo "backup: /srv/mimi/backups/data_$ts.tgz"
fi
stage=$(mktemp -d)
tar -xzf /tmp/mimi_code.tgz -C "$stage"
sudo rsync -a --delete --chown=mimi:mimi --chmod=D750,F640 --exclude=/data --exclude=/.env "$stage"/ /srv/mimi/app/
sudo chmod 750 /srv/mimi/app      # rsync copies the staging folder's own mode (700); Caddy (group mimi) must get through to the videos
sudo install -o mimi -g mimi -m 644 "$stage/data/tour_content.json" /srv/mimi/app/data/tour_content.json
rm -rf "$stage" /tmp/mimi_code.tgz
sudo -u mimi /srv/mimi/venv/bin/pip install -q -r /srv/mimi/app/requirements.txt
sudo systemctl restart mimi
for i in $(seq 1 40); do curl -fsS -o /dev/null http://127.0.0.1:8000/tour_content 2>/dev/null && break; sleep 1; done
if curl -fsS -o /dev/null http://127.0.0.1:8000/tour_content; then echo "app: running"
else echo "app: NOT answering"; sudo journalctl -u mimi -n 40 --no-pager; exit 1; fi
"""


def cmd_code(c, a):
    if not a.force:
        idle = idle_seconds(c)
        if idle is not None and idle < ACTIVE_S:
            sys.exit(f"Participant data was written {idle // 60} min ago. A deploy restarts the app and can cut into a "
                     "running session.\nWait until nobody is in a session, or run again with --force.")
    blob = pack()
    print(f"code: {len(blob) / 1e6:.2f} MB")
    ssh(c, "cat > /tmp/mimi_code.tgz", data=blob)
    sh(c, REMOTE_CODE)
    check_public(c)


def cmd_status(c, a):
    sh(c, r"""
echo "services: mimi=$(systemctl is-active mimi || true) caddy=$(systemctl is-active caddy || true)"
echo "up: $(uptime -p)"
df -h / | awk 'NR==2{print "disk: " $3 " used of " $2 " (" $5 ")"}'
free -m | awk '/^Mem:/{print "memory: " $3 " MB used of " $2 " MB"}'
echo "videos: $(sudo sh -c 'ls /srv/mimi/app/data/video_tour 2>/dev/null | wc -l')"
echo "session files: $(sudo sh -c 'ls /srv/mimi/app/data/sessions 2>/dev/null | wc -l')"
echo "backups: $(sudo sh -c 'ls /srv/mimi/backups 2>/dev/null | wc -l')"
""")
    idle = idle_seconds(c)
    print("last participant data:", "none yet" if idle is None else f"{idle // 60} min ago")
    check_public(c)


def cmd_logs(c, a):
    sh(c, f"sudo journalctl -u mimi -n {int(a.n)} --no-pager")


def cmd_files(c, a):
    files = code_files()
    for f, arc in files:
        print(f"{f.stat().st_size:>9}  {arc}")
    print(f"{len(files)} files, {sum(f.stat().st_size for f, _ in files) / 1e6:.2f} MB (before compression)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "env", "videos", "status", "files"):
        sub.add_parser(name)
    p = sub.add_parser("code")
    p.add_argument("--force", action="store_true", help="deploy even if a session wrote data in the last 10 minutes")
    p = sub.add_parser("logs")
    p.add_argument("-n", type=int, default=80)
    a = ap.parse_args()
    c = None if a.cmd == "files" else conf()
    {"setup": cmd_setup, "env": cmd_env, "videos": cmd_videos, "code": cmd_code,
     "status": cmd_status, "logs": cmd_logs, "files": cmd_files}[a.cmd](c, a)


if __name__ == "__main__":
    main()
