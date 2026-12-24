#!/usr/bin/env bash
# Run from the repository root. All logs, samples and checkpoints stay in an ignored directory.
set -euo pipefail
: "${DATA_DIR:?Set DATA_DIR to the prepared corpus root}"
run=${1:-runs/hysparse2-loom-305m-full}
if (( $# )); then shift; fi
baseline=${BASELINE:-runs/hysparse2-305m-full}
corpus="$DATA_DIR/processed/smollm2"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/.venv-cu126}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
extra=()
resume=0
while (( $# )); do
  case "$1" in
    --resume) resume=1; extra+=("$1"); shift ;;
    --loom-embed-address-norm) extra+=("$1"); shift ;;
    --loom-embed-bias-clip)
      [[ -n ${2:-} ]] || { echo "Expected a bias norm limit" >&2; exit 2; }
      extra+=("$1" "$2"); shift 2 ;;
    --stop-after)
      [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive step" >&2; exit 2; }
      extra+=("$1" "$2"); shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if (( resume )); then
  test -f "$run/train/latest.pt"
elif [[ -e "$run" ]]; then
  echo "Use a fresh output directory or specify RUN --resume" >&2
  exit 2
fi
test -f "$baseline/metrics.jsonl"
python3 - "$baseline/config.json" "$corpus/manifest.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
config, manifest = map(Path, sys.argv[1:])
base = json.loads(config.read_text())
if (base["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
        or base["wsd"]["total_steps"] != 67857 or base["tokens_per_step"] != 196608):
    raise SystemExit("Baseline data or token budget differs from the 305M experiment")
PY
mkdir -p "$run"
exec 9>"$run/lock"
flock -n 9 || { echo "This run is already active" >&2; exit 1; }
if (( resume )); then
  archive="$run/previous-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$archive"
  for f in start-utc end-utc code exit-code train.pid launcher.pid; do
    if [[ -f "$run/$f" ]]; then mv "$run/$f" "$archive/"; fi
  done
fi
echo "$$" >"$run/launcher.pid"
date -u +%FT%TZ >"$run/start-utc"
git rev-parse HEAD >"$run/code"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,temperature.gpu \
  --format=csv,noheader,nounits -l 1 >>"$run/gpu.csv" 2>>"$run/gpu.err" &
sampler=$!
compare() {
  python3 HySparse2-Loom/compare.py --baseline "$baseline" --run "$run/train" >>"$run/comparison.log" 2>&1
}
(
  exec 9>&-
  while sleep 60; do
    if [[ -s "$run/train/metrics.jsonl" ]]; then compare || true; fi
  done
) &
monitor=$!
cleanup() {
  rc=$?
  trap - EXIT
  kill "$sampler" "$monitor" 2>/dev/null || true
  wait "$sampler" "$monitor" 2>/dev/null || true
  date -u +%FT%TZ >"$run/end-utc"
  echo "$rc" >"$run/exit-code"
  if [[ -s "$run/train/metrics.jsonl" ]]; then compare || echo "Check comparison.log" >&2; fi
  exit "$rc"
}
trap cleanup EXIT
uv run --locked --offline --extra cu126 torchrun --standalone --nproc-per-node=8 \
  scripts/train.py --architecture hysparse2-loom --device cuda --precision bf16 --seed 42 \
  --data-dir "$corpus" --output-dir "$run/train" --steps 67857 \
  --seq-len 2048 --batch-size 4 --grad-accum 3 --lr 0.001 --grad-clip 1.0 \
  --log-every 1 --eval-every 100 --eval-batches 3 --save-every 100 "${extra[@]}" \
  >>"$run/launcher.log" 2>&1 &
worker=$!
echo "$worker" >"$run/train.pid"
trap 'kill -TERM "$worker" 2>/dev/null || true' TERM INT
wait "$worker"
