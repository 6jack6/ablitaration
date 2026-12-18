#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
preview=0
if [[ ${1:-} == --dry-run ]]; then
    preview=1
    shift
fi

run() {
    if (( preview )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

case "${1:-}:$#" in
    extract:1)
        run python -m pip install safetensors==0.8.0 huggingface_hub
        for family in llama qwen mistral olmo granite; do
            args=("$family")
            if [[ ! -d models/detector/$family && $family != llama && $family != qwen ]]; then
                args+=(--download)
            fi
            run python -m detector.det_fetch "${args[@]}"
            run python -m detector.det_series --family "$family" --device cuda --batch-size 4
            run python -m detector.det_features --family "$family" --device cuda:0
        done
        ;;
    real:1)
        run python -m detector.det_real
        ;;
    pack:1)
        run mkdir -p runs
        run python -m detector.det_eval --features results/detector/features --pack runs/detector.jsonl
        ;;
    replay:1|replay:2|replay:3)
        run python -m detector.det_eval --features "${2:-results/detector.jsonl}" --output "${3:-runs/replay}"
        ;;
    *)
        echo "Usage: bash scripts/detector.sh [--dry-run] {extract|real|pack|replay [input [output]]}" >&2
        exit 2
        ;;
esac
