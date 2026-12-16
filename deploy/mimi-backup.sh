#!/bin/bash
# Hourly copy of the participant data (everything under data/ except the tour videos) into
# /srv/mimi/backups/auto_<UTC time>.tgz. Skipped when nothing changed since the last copy.
# Keeps the newest 72 copies. Run by mimi-backup.timer.
set -euo pipefail
DATA=/srv/mimi/app/data
OUT=/srv/mimi/backups
STAMP="$OUT/.auto_last"
mkdir -p "$OUT"
if [ -e "$STAMP" ] && [ -z "$(find "$DATA" -path "$DATA/video_tour" -prune -o -type f -newer "$STAMP" -print -quit)" ]; then
  exit 0
fi
if [ -z "$(find "$DATA" -path "$DATA/video_tour" -prune -o -type f ! -name tour_content.json -print -quit)" ]; then
  exit 0   # no participant data yet
fi
touch "$STAMP.new"
F="$OUT/auto_$(date -u +%Y%m%dT%H%M%SZ).tgz"
tar -czf "$F.part" -C /srv/mimi/app --exclude=data/video_tour data
mv "$F.part" "$F"
chmod 600 "$F"
mv "$STAMP.new" "$STAMP"
ls -1t "$OUT"/auto_*.tgz | tail -n +73 | xargs -r rm -f
