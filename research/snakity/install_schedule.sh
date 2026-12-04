#!/usr/bin/env bash
# Run on Linux/WSL, not on the Render service. Requires CUDA PyTorch already installed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${SNAKE_PYTHON:-$ROOT/.venv/bin/python}"
"$PY" -c 'import torch; assert torch.cuda.is_available(), "Install CUDA-enabled PyTorch first"; print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/2**30)'
"$PY" -m pip install numpy numba hisss fastapi uvicorn pydantic httpx
mkdir -p league/logs
# Remove only previous tagged entries; preserve the user's other cron tasks.
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
(crontab -l 2>/dev/null || true) | grep -v '# snake1-league-managed$' > "$TMP" || true
printf '*/10 * * * * cd "%s" && bash research/snakity/league.sh collect >> league/logs/collect.log 2>&1 # snake1-league-managed\n' "$ROOT" >> "$TMP"
printf '0 20 * * 0-3,5,6 cd "%s" && bash research/snakity/league.sh train >> league/logs/train.log 2>&1 # snake1-league-managed\n' "$ROOT" >> "$TMP"
printf '0 2 * * 4 cd "%s" && bash research/snakity/league.sh weekly >> league/logs/weekly.log 2>&1 # snake1-league-managed\n' "$ROOT" >> "$TMP"
crontab "$TMP"
echo "Installed collector every ten minutes; training at 20:00 except Thursday; weekly league Thursday 02:00 local clock. Machine and cron must remain running."
