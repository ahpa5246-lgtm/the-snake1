#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${SNAKE_PYTHON:-$ROOT/.venv/bin/python}"
BASE="research/snakity/checkpoints/ckpt_ep88599.pt"
mkdir -p league/models league/reports league/logs
if [[ ! -f "$BASE" ]]; then "$PY" research/snakity/bootstrap.py --output "$BASE"; fi
echo "3e0939660e66dc11914091e68d1b2883b6578e50c149cb0421aa52ab79128d25  $BASE" | sha256sum -c -
CHAMP="$BASE"
if [[ -f league/champion.path ]]; then CHAMP="$(cat league/champion.path)"; test -f "$CHAMP"; fi
case "${1:-}" in
  collect)
    exec "$PY" research/snakity/collect_ranked.py
    ;;
  train)
    exec 9>league/compute.lock
    flock -n 9 || { echo "Training/evaluation already running"; exit 0; }
    # Do not spend GPU time on rejected or missing replay data.
    "$PY" research/snakity/collect_ranked.py || echo "Replay collection unavailable; on-policy self-play remains valid."
    "$PY" research/snakity/live_adapt_ranked.py --base "$CHAMP"
    TRAINBASE="$CHAMP"
    if [[ -f league/latest-gpu.path ]]; then TRAINBASE="$(cat league/latest-gpu.path)"; test -f "$TRAINBASE"; fi
    "$PY" research/snakity/train_standard_gpu.py --base "$TRAINBASE" --device cuda --batches "${SNAKE_BATCHES:-100}" --batch-size "${SNAKE_BATCH_SIZE:-32}" --seed "$(date +%s)" | tee league/logs/latest-gpu.log
    awk '/^SNAPSHOT / {p=$2} END {if (p=="") exit 1; print p}' league/logs/latest-gpu.log > league/latest-gpu.path.tmp
    mv league/latest-gpu.path.tmp league/latest-gpu.path
    ;;
  weekly)
    exec 9>league/compute.lock
    flock -n 9 || { echo "Training/evaluation already running; retry manually"; exit 1; }
    WEEK="$(date +%G%V)"
    OUT="league/reports/$WEEK-$(date +%s)"
    "$PY" research/snakity/weekly_league.py --base "$BASE" --champion "$CHAMP" --games 8000 --gate-games 2000 --seed "$(( 10000000 + 10#$WEEK * 100000 ))" --output "$OUT"
    ;;
  *) echo "Usage: bash research/snakity/league.sh {collect|train|weekly}"; exit 2;;
esac
