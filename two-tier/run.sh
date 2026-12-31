#!/usr/bin/env bash
# The two-tier KV cache against KVTC on one or more models: the environment, the shared bases, the runs and the summary.
#   bash run.sh                      # qwen2.5-7b and llama3.1-8b
#   bash run.sh llama3.1-8b          # one model
#   LIMIT=1 bash run.sh qwen2.5-7b   # a quick check: the first sequence of each domain
#   SETUP_ONLY=1 bash run.sh         # only the environment (for run_tasks.sh)
set -euo pipefail
cd "$(dirname "$0")"
MODELS=("${@:-qwen2.5-7b llama3.1-8b}")
read -r -a MODELS <<< "${MODELS[*]}"

if [ ! -x .venv/bin/python ]; then
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    # the Gated DeltaNet kernels of Qwen3.5 without their dependencies (they would replace torch)
    uv pip install --python .venv/bin/python --no-deps flash-linear-attention==0.6.2 fla-core==0.6.2 einops==0.8.2
fi
export HF_HOME="${HF_HOME:-$PWD/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs results
[ -n "${SETUP_ONLY:-}" ] && exit 0

for m in "${MODELS[@]}"; do
    .venv/bin/python calibrate.py --model "$m" 2>&1 | tee "logs/calibrate_$m.log"
    .venv/bin/python two_tier.py --model "$m" --limit "${LIMIT:-0}" 2>&1 | tee "logs/two_tier_$m.log"
done
.venv/bin/python summarize.py
