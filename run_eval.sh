#!/bin/bash
#SBATCH --job-name=run_eval
#SBATCH --output=logs/run_eval-%x-%A_%a.out
#SBATCH --partition=gpucompute-a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --time=5-00:00:00
#
# Unified OOD benchmark runner around evaluate.py.
#
# Benchmarks (OOD set names as stored in <cache>/scores/metrics.json):
#   near       ssb_hard, NINCO                 \
#   far        inaturalist, texture, openimages_o  > openood9 (OpenOOD v1.5)
#   covariate  imagenet_c, imagenet_r, imagenet_v2, imagenet_es /
#   extra      places (MOS 10k subset), imagenet_o, sun
#   all        openood9 + extra (12 sets)
# Texture is the OpenOOD v1.5 list (data/texture.csv, 5,160 images).
#
# Usage (directly, or as `sbatch run_eval.sh ...`):
#   ./run_eval.sh --models LIST_FILE|"m1 m2 ..." [--id imagenet1k|imagenet_lt]
#                 [--datasets GROUP|"set1 set2 ..."] [--methods all|"MSP,Energy,..."]
#                 [--batch_size N] [--overwrite no|notrain|ood|all] [--dry_run]
#
#   --id         ID set (default imagenet1k); sets data root, cache and the
#                `--methods all` list (see ID_CONFIGS in evaluate.py).
#   --models     (required) a model-list file that defines a bash MODELS array and
#                optionally METHODS (e.g. scripts/patchmaha_models.sh), or an
#                explicit space-separated list of utils.timm_models keys.
#   --datasets   group name(s) or set names, space-separated (default: all).
#   --methods    `all` or a comma-separated list (default: the list file's
#                METHODS if it sets one, else all).
#   --overwrite  forwarded to --overwrite_model_outputs (default: no). Anything
#                but `no` re-extracts cached features -- use with care.
#
# One evaluate.py process per (model, dataset): train features are loaded once
# per dataset and already-complete (model, dataset, method) entries in
# metrics.json are skipped, so reruns resume.
#
# SLURM array: one task per model of the selected list, e.g.
#   sbatch --array=0-45 run_eval.sh --id imagenet_lt --models scripts/patchmaha_models.sh
# (the #SBATCH --output above needs logs/ to exist; run `mkdir -p logs` first).
#
# Examples:
#   ./run_eval.sh --id imagenet_lt --models vit_base_patch16_224.augreg2_in21k_ft_in1k --datasets openood9
#   ./run_eval.sh --id imagenet1k --datasets "near extra" --methods "MSP,Mahalanobis_norm,PatchMaha"

set -uo pipefail

# Repo = the script's own directory; under sbatch the script runs from a spool
# copy, so fall back to the submit directory there.
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
if [ -f "$(dirname "${SCRIPT_PATH}")/evaluate.py" ]; then
    REPO_ROOT="$(dirname "${SCRIPT_PATH}")"
elif [ -f "${SLURM_SUBMIT_DIR:-}/evaluate.py" ]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
    echo "Cannot locate the repo (evaluate.py); submit from the repo root." >&2; exit 1
fi
cd "${REPO_ROOT}" || exit 1
PY="${PY:-/data/home/mislambhuian/miniforge3/envs/NINCO_maha/bin/python}"
OOD_PREFIX="${REPO_ROOT}/OpenOOD/data"

# ── Benchmark datasets ────────────────────────────────────────────────────────
declare -A BENCH=(
    [near]="ssb_hard NINCO"
    [far]="inaturalist texture openimages_o"
    [covariate]="imagenet_c imagenet_r imagenet_v2 imagenet_es"
    [extra]="places imagenet_o sun"
)
BENCH[openood9]="${BENCH[near]} ${BENCH[far]} ${BENCH[covariate]}"
BENCH[all]="${BENCH[openood9]} ${BENCH[extra]}"

# set name -> evaluate.py --dataset argument (NINCO is a built-in dataset; every
# other set is a CSV whose paths are relative to OpenOOD/data).
dataset_arg() {
    case "$1" in
        NINCO) echo "NINCO" ;;
        ssb_hard|inaturalist|texture|openimages_o|imagenet_c|imagenet_r|imagenet_v2|imagenet_es|places|places365|imagenet_o|sun)
            echo "./data/$1.csv" ;;
        *) return 1 ;;
    esac
}

# ── Arguments ─────────────────────────────────────────────────────────────────
ID="imagenet1k"; MODELS_ARG=""; DATASETS_ARG="all"; METHODS=""
BATCH_SIZE=256; OVERWRITE="no"; DRY_RUN=0
while [ $# -gt 0 ]; do
    case "$1" in
        --id) ID="$2"; shift 2 ;;
        --models) MODELS_ARG="$2"; shift 2 ;;
        --datasets) DATASETS_ARG="$2"; shift 2 ;;
        --methods) METHODS="$2"; shift 2 ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --overwrite) OVERWRITE="$2"; shift 2 ;;
        --dry_run) DRY_RUN=1; shift ;;
        -h|--help) sed -n '10,44p' "${SCRIPT_PATH}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "${ID}" in imagenet1k|imagenet_lt) ;; *) echo "--id must be imagenet1k or imagenet_lt" >&2; exit 2 ;; esac
case "${OVERWRITE}" in no|notrain|ood|all) ;; *) echo "--overwrite must be no|notrain|ood|all" >&2; exit 2 ;; esac

[ -z "${MODELS_ARG}" ] && { echo "--models is required (a list file or model names)" >&2; exit 2; }
if [ -f "${MODELS_ARG}" ]; then
    # Read MODELS / METHODS in a subshell so the list file cannot clobber our variables.
    mapfile -t MODELS < <(bash -c 'source "$1" >/dev/null; printf "%s\n" "${MODELS[@]}"' _ "${MODELS_ARG}")
    LIST_METHODS="$(bash -c 'source "$1" >/dev/null; printf "%s" "${METHODS:-}"' _ "${MODELS_ARG}")"
    [ -z "${METHODS}" ] && METHODS="${LIST_METHODS}"
    [ "${#MODELS[@]}" -eq 0 ] && { echo "${MODELS_ARG} defines no MODELS" >&2; exit 2; }
else
    read -r -a MODELS <<< "${MODELS_ARG}"
fi
[ -z "${METHODS}" ] && METHODS="all"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#MODELS[@]}" ]; then
        echo "Array index ${SLURM_ARRAY_TASK_ID} >= ${#MODELS[@]} models; nothing to do."; exit 0
    fi
    MODELS=("${MODELS[${SLURM_ARRAY_TASK_ID}]}")
fi

DATASETS=()
for tok in ${DATASETS_ARG}; do
    if [ -n "${BENCH[$tok]:-}" ]; then
        DATASETS+=(${BENCH[$tok]})
    elif dataset_arg "${tok}" >/dev/null; then
        DATASETS+=("${tok}")
    else
        echo "Unknown dataset or group: ${tok} (groups: ${!BENCH[*]})" >&2; exit 2
    fi
done
# de-duplicate, keep order
mapfile -t DATASETS < <(printf '%s\n' "${DATASETS[@]}" | awk '!seen[$0]++')

echo "run_eval: id=${ID} models=${#MODELS[@]} datasets=${DATASETS[*]} methods=${METHODS}"
echo "          batch_size=${BATCH_SIZE} overwrite=${OVERWRITE} host=$(hostname) job=${SLURM_JOB_ID:-local}"
mkdir -p logs

# ── Run ───────────────────────────────────────────────────────────────────────
FAILED=()
for model in "${MODELS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        arg="$(dataset_arg "${ds}")"
        cmd=("${PY}" -u evaluate.py --id "${ID}" --model_name "${model}" --method "${METHODS}"
             --dataset "${arg}" --batch_size "${BATCH_SIZE}"
             --overwrite_model_outputs "${OVERWRITE}")
        [ "${ds}" != NINCO ] && cmd+=(--dataset_paths_prefix "${OOD_PREFIX}")
        echo; echo "=== [$(date '+%F %T')] ${model} / ${ds} ==="
        echo "${cmd[*]}"
        [ "${DRY_RUN}" = 1 ] && continue
        "${cmd[@]}" || FAILED+=("${model}/${ds}")
    done
done

echo
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "run_eval: ${#FAILED[@]} failed run(s): ${FAILED[*]}"; exit 1
fi
echo "run_eval: done."
