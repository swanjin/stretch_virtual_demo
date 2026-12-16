#!/usr/bin/env bash
# Set up an Ubuntu server for the Mimi tour web app. Safe to run again (changes nothing that is already in place).
#   sudo bash server_setup.sh <public-hostname>
# Layout on the server:
#   /srv/mimi/app      the app (code, .env, data/)          owner: mimi
#   /srv/mimi/venv     Python packages
#   /srv/mimi/backups  copies of data/ made before each code update
# gunicorn listens on 127.0.0.1:8000 only; Caddy answers on 80/443, gets the HTTPS certificate by itself,
# serves the tour videos straight from disk and passes everything else to gunicorn.
set -euo pipefail
HOST="${1:?usage: sudo bash server_setup.sh <public-hostname>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export DEBIAN_FRONTEND=noninteractive

apt-get update -y -q
apt-get install -y -q python3-venv python3-pip caddy rsync

# 1 GB of swap: the smallest VM sizes have 1 GB of memory.
if ! swapon --show | grep -q '/swapfile'; then
  [ -f /swapfile ] || { fallocate -l 1G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null; }
  swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

id mimi >/dev/null 2>&1 || useradd --system --create-home --home-dir /srv/mimi --shell /usr/sbin/nologin mimi
chmod 750 /srv/mimi
install -d -o mimi -g mimi -m 750 /srv/mimi/app /srv/mimi/app/data /srv/mimi/app/data/video_tour /srv/mimi/backups
[ -x /srv/mimi/venv/bin/python ] || sudo -u mimi python3 -m venv /srv/mimi/venv
sudo -u mimi /srv/mimi/venv/bin/pip install -q --upgrade pip

install -m 644 "$HERE/mimi.service" /etc/systemd/system/mimi.service
install -m 755 "$HERE/mimi-backup.sh" /usr/local/bin/mimi-backup
install -m 644 "$HERE/mimi-backup.service" "$HERE/mimi-backup.timer" /etc/systemd/system/
sed "s/__HOST__/$HOST/g" "$HERE/Caddyfile.tmpl" > /etc/caddy/Caddyfile
usermod -aG mimi caddy          # Caddy reads the videos under /srv/mimi/app/data/video_tour
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null

systemctl daemon-reload
systemctl enable -q mimi caddy
systemctl enable -q --now mimi-backup.timer
systemctl restart caddy
echo "setup done: $HOST"
