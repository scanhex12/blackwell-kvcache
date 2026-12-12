#!/usr/bin/env bash
# The whole Blackwell run in one go: Python environment, model download, checks, benchmarks, end-to-end decode,
# summary. Every step runs in its own process with a timeout, and a failed step does not stop the others.
# Results: results/summary.md (read this first), results/*.json, results/log_*.log, results/status.txt.
#   bash run_all.sh                 (downloads data/ from the data-v1 release unless data/ or bw-data.tar is here;
#                                    DATA_URL=<url of bw-data.tar> [DATA_SHA256=<sum>] bash run_all.sh for another copy)
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT=$PWD
RES=$ROOT/results
mkdir -p "$RES"
exec > >(tee -a "$RES/run_all.log") 2>&1
export HF_HOME=${HF_HOME:-$ROOT/hf}
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
unset PYTORCH_CUDA_ALLOC_CONF                       # expandable segments allocate with cuMemCreate without the DE flag
note() { echo "[$(date -Is)] $*" | tee -a "$RES/status.txt"; }
note "start in $ROOT"

# ---------------------------------------------------------------- data
DATA_URL_DEFAULT=https://github.com/scanhex12/blackwell-kvcache/releases/download/data-v1/bw-data.tar
DATA_SHA256_DEFAULT=11618562846a3ca1d30e7c300ab4a6845b9a59e9aac6ca30fe1286fb08ead3fe
if [ -z "${DATA_URL:-}" ]; then
    DATA_URL=$DATA_URL_DEFAULT
    DATA_SHA256=${DATA_SHA256:-$DATA_SHA256_DEFAULT}
fi
if [ ! -f data/SHA256SUMS ]; then
    if [ ! -f bw-data.tar ]; then
        note "downloading data from $DATA_URL"
        curl -fL --retry 5 --retry-delay 5 -C - "$DATA_URL" -o bw-data.tar.part || { note "FATAL: data download failed"; exit 1; }
        mv bw-data.tar.part bw-data.tar
    fi
    if [ -n "${DATA_SHA256:-}" ]; then
        echo "$DATA_SHA256  bw-data.tar" | sha256sum --quiet -c - \
            || { note "FATAL: bw-data.tar checksum does not match; delete it and rerun"; exit 1; }
    fi
    tar xf bw-data.tar || { note "FATAL: could not unpack bw-data.tar"; exit 1; }
    rm -f bw-data.tar
fi
(cd data && sha256sum --quiet -c SHA256SUMS) || { note "FATAL: data checksums do not match"; exit 1; }
note "data ok"

# ---------------------------------------------------------------- system
nvidia-smi || { note "FATAL: nvidia-smi failed"; exit 1; }
nvidia-smi -q > "$RES/nvidia-smi-q.txt" 2>&1
lscpu > "$RES/lscpu.txt" 2>&1; numactl -H > "$RES/numa.txt" 2>&1 || true
if ! command -v cc >/dev/null && ! command -v gcc >/dev/null; then
    note "no C compiler (Triton builds a small launcher with it); trying apt-get"
    if [ "$(id -u)" = 0 ]; then apt-get update -qq && apt-get install -y -qq gcc; else sudo -n apt-get update -qq && sudo -n apt-get install -y -qq gcc; fi
    command -v cc >/dev/null || command -v gcc >/dev/null || { note "FATAL: install gcc and rerun"; exit 1; }
fi
FREE_GB=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
[ "${FREE_GB:-0}" -ge 40 ] || note "WARNING: only ${FREE_GB} GB free here; the model and the environment need about 30 GB"

# ---------------------------------------------------------------- Python environment
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh || { note "FATAL: could not install uv"; exit 1; }
    export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
fi
if [ ! -x venv/bin/python ]; then
    uv venv -p 3.12 venv || { note "FATAL: uv venv failed"; exit 1; }
fi
PY=$ROOT/venv/bin/python
uv pip install -p "$PY" --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0 || { note "FATAL: torch install failed"; exit 1; }
uv pip install -p "$PY" -r requirements.txt || { note "FATAL: requirements install failed"; exit 1; }
"$PY" -c "import torch, triton, transformers; from nvidia import nvcomp; from cuda.bindings import driver; import snappy, lz4.block; \
print('torch', torch.__version__, 'cuda ok', torch.cuda.is_available(), torch.cuda.get_device_name(0))" || { note "FATAL: imports failed"; exit 1; }
note "environment ok"

# ---------------------------------------------------------------- model
"$PY" -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-7B-Instruct', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*'])" \
    || { note "FATAL: model download failed"; exit 1; }
export HF_HUB_OFFLINE=1
note "model ok"

# ---------------------------------------------------------------- measurements
step() {
    local name=$1; shift
    note "begin $name"
    timeout "${STEP_TIMEOUT:-2400}" "$PY" "$@" > "$RES/log_$name.log" 2>&1
    local rc=$?
    note "end $name exit $rc"
}
for p in $("$PY" preflight.py --list); do step "preflight_$p" preflight.py --part "$p"; done
for p in $("$PY" bench_de.py --list); do step "bench_${p//:/_}" bench_de.py --part "$p"; done
RUNS=$("$PY" e2e.py --list)
step e2e_reference e2e.py --runs exact,base,sel,selasync
for r in $RUNS; do
    case $r in exact|base|sel|selasync) continue ;; esac
    step "e2e_${r//:/_}" e2e.py --runs "$r"
done
step summary summarize.py
note "done; results in $RES/summary.md"
tar czf "$ROOT/bw-results.tgz" -C "$ROOT" results && note "packed $ROOT/bw-results.tgz"
