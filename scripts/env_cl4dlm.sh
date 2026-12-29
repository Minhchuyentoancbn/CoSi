#!/usr/bin/env bash
# Source for server commands. No shell options are changed.
_cl4dlm_env() {
    local repo runtime path
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
    if [[ -n "${CL4DLM_ROOT:-}" ]]; then
        runtime="$CL4DLM_ROOT"
    else
        runtime="$repo/.runtime"
    fi
    case "$runtime" in /tmp|/tmp/*) printf 'Do not use host /tmp.\n' >&2; return 1;; esac
    export CL4DLM_REPO="$repo" CL4DLM_ROOT="$runtime"
    export CL4DLM_DATA_DIR="$repo/data" CL4DLM_RUNS_DIR="$repo/runs"
    export CL4DLM_VENV="$runtime/venv" CL4DLM_MODELS_DIR="$runtime/models"
    export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
    export XDG_CACHE_HOME="$runtime/cache" PIP_CACHE_DIR="$runtime/cache/pip"
    export HF_HOME="$runtime/cache/huggingface" TORCH_HOME="$runtime/cache/torch"
    export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
    export HF_ASSETS_CACHE="$HF_HOME/assets" HF_MODULES_CACHE="$HF_HOME/modules" HF_XET_CACHE="$HF_HOME/xet"
    export TORCH_EXTENSIONS_DIR="$runtime/cache/torch_extensions"
    export TORCHINDUCTOR_CACHE_DIR="$runtime/cache/torchinductor"
    export TRITON_CACHE_DIR="$runtime/cache/triton" CUDA_CACHE_PATH="$runtime/cache/cuda"
    export PYTHONPYCACHEPREFIX="$runtime/cache/pycache"
    export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
    export CL4DLM_DIST_TIMEOUT_MINUTES="${CL4DLM_DIST_TIMEOUT_MINUTES:-180}"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export PATH="$runtime/bwrap/usr/bin:$PATH"
    unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
    unset HUGGINGFACE_HUB_CACHE HUGGINGFACE_ASSETS_CACHE
    for path in "$CL4DLM_DATA_DIR" "$CL4DLM_RUNS_DIR" "$TMPDIR" "$CL4DLM_MODELS_DIR" \
        "$PIP_CACHE_DIR" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_ASSETS_CACHE" \
        "$HF_MODULES_CACHE" "$HF_XET_CACHE" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" \
        "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" \
        "$PYTHONPYCACHEPREFIX" "$runtime/environment"; do
        mkdir -p "$path" || return 1
    done
}
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf 'Use: source scripts/env_cl4dlm.sh\n' >&2
else
    _cl4dlm_env
    _cl4dlm_status=$?
    unset -f _cl4dlm_env
    return "$_cl4dlm_status"
fi
