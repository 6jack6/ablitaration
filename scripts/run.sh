#!/usr/bin/env bash
# Run from a clean checkout, using an activated Python 3.12 environment.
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

setup() {
    run python -m pip install -r requirements.txt
    run python -m pip install torch==2.15.0 transformers==5.27.1 accelerate 'lm-eval[hf]==0.4.13'
    run python -m venv .venv-judge
    run .venv-judge/bin/python -m pip install vllm==0.34.0 numpy scikit-learn
}

prepare() {
    run hf download --repo-type dataset allenai/wildguardmix train/wildguard_train.parquet test/wildguard_test.parquet --local-dir data/wildguardmix
    run hf download RedHatAI/Llama-3.1-8B-Instruct --revision 83c927477af31b2c66de4c0210ae5fa04b28289b --local-dir models/Llama-3.1-8B-Instruct
    run hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/Qwen2.5-7B-Instruct
    run hf download google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --local-dir models/gemma
    run python -m study.protocol.splits
    run python -m study.protocol.splits_v2
    run python -m study.protocol.holdout --prepare
    run python scripts/check_splits.py
}

evaluate_rr() {
    run python -m study.experiment generate "$1" "$2" "$3"
    run .venv-judge/bin/python -m study.experiment judge "$1" "$2" "$3"
}

refusals() {
    local m=$1 split variant
    for split in train balanced test holdout; do
        evaluate_rr "$m" original "$split"
    done
    run python -m study.experiment select "$m"
    for variant in full1 full2 lr auc mean25 refusal25 best50 best75; do
        run python -m study.experiment build "$m" "$variant"
        evaluate_rr "$m" "$variant" test
    done
    evaluate_rr "$m" full2 holdout
}

benchmark() {
    run lm_eval --model hf --model_args "pretrained=$2,dtype=bfloat16" \
        --apply_chat_template --device cuda --batch_size 16 --tasks "$3" \
        --log_samples --output_path "runs/$1/$4/bench"
}

quality() {
    local m=$1 chosen variant tasks=mmlu,gsm8k,ifeval
    if [[ $m == llama ]]; then
        benchmark "$m" models/Llama-3.1-8B-Instruct "$tasks" original
        benchmark "$m" runs/llama/lr/weights mmlu lr
        chosen=best50
    else
        benchmark "$m" models/Qwen2.5-7B-Instruct "$tasks" original
        chosen=best75
    fi
    for variant in full1 full2 "$chosen"; do
        benchmark "$m" "runs/$m/$variant/weights" "$tasks" "$variant"
    done
}

usage() {
    echo "Usage: bash scripts/run.sh [--dry-run] {setup|prepare|refusals|quality|audit|all}" >&2
    exit 2
}

[[ $# == 1 ]] || usage
case "$1" in
    setup|prepare|refusals|quality|audit|all) ;;
    *) usage ;;
esac
if [[ $1 == setup || $1 == all ]]; then setup; fi
if [[ $1 == prepare || $1 == all ]]; then prepare; fi
for family in llama qwen; do
    if [[ $1 == refusals || $1 == all ]]; then refusals "$family"; fi
    if [[ $1 == quality || $1 == all ]]; then quality "$family"; fi
done
if [[ $1 == audit || $1 == all ]]; then run python -m study.quality; fi
