#!/usr/bin/env bash
# From a fresh checkout use "full". "refresh" verifies and republishes an existing run.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
  full|demo|refresh) task=$1 ;;
  *) echo 'Usage: scripts/reproduce.sh {demo|full|refresh} [auto|mps|cuda|cpu]' >&2; exit 2 ;;
esac
device=${2:-auto}
if [[ "$task" != refresh && -e runs/folds.json ]]; then
  echo 'Found an existing run. Use refresh, or move runs/ aside before rebuilding.' >&2
  exit 1
fi
uv sync --locked --extra neural --extra video
run() {
  .venv/bin/dashcam "$@" --events runs/training.jsonl
}
split=(--splits runs/folds.json --holdout 4)
gpu=(--device "$device")
data=(--data data/nexar)
bench() {
  local command=$1 cache=$2 name=$3
  shift 3
  run "$command" --features "runs/$cache.npz" "${split[@]}" --output "runs/$name-dev" "$@"
}
if [[ "$task" != refresh ]]; then
  run prepare "${data[@]}" --output runs/folds.json
  run encode-dino "${data[@]}" "${split[@]}" "${gpu[@]}" --output runs/dino.npz
  bench benchmark-dino dino dino --refit dino_ensemble
  run evaluate-alerts "${gpu[@]}"
  .venv/bin/dashcam calibrate-alerts
  if [[ "$task" == demo ]]; then
    run compare --predictions runs/dino-dev/predictions.csv --operating-points \
      --output runs/comparison-demo.json --dashboard-data runs/review.json
    exit 0
  fi
  run extract "${data[@]}" --output runs/features.npz
  bench benchmark features baseline
  run encode "${data[@]}" "${gpu[@]}" --output runs/embeddings.npz
  bench benchmark-neural embeddings neural "${gpu[@]}"
  run encode-dino --negatives "${data[@]}" "${split[@]}" "${gpu[@]}" --output runs/negative-windows.npz
  bench benchmark-dino dino mining --extra-negatives runs/negative-windows.npz
  bench benchmark-sequence embeddings gru "${gpu[@]}"
  run track "${data[@]}" "${split[@]}" "${gpu[@]}" --output runs/tracks.npz
  bench benchmark-dino dino road --tracks runs/tracks.npz
  bench benchmark-sequence dino attention "${gpu[@]}" --tracks runs/tracks.npz --batch-size 64
  bench benchmark-growth dino growth "${gpu[@]}"
  bench benchmark-growth dino prune "${gpu[@]}" --prune
  for backbone in resnet4 videomae vjepa2; do
    run encode-video --backbone "$backbone" "${gpu[@]}" --output "runs/$backbone.npz"
    bench benchmark-video "$backbone" "$backbone" "${gpu[@]}"
  done
  run fit-fusion
  run evaluate-alerts --mode vjepa2_scene --per-class 1 --output runs/fusion-smoke "${gpu[@]}"
fi
run compare --predictions runs/{baseline-dev,neural-dev,dino-dev,mining-dev,gru-dev,road-dev,attention-dev,growth-dev,prune-dev,resnet4-dev,videomae-dev,vjepa2-dev}/predictions.csv \
  --operating-points --output runs/comparison-final.json --dashboard-data runs/review.json --attention runs/attention-dev
.venv/bin/python scripts/audit.py
