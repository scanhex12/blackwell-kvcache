#!/usr/bin/env bash
# The task evaluations of README.md (section "Tasks"), one job after another on one GPU. Every job resumes from its
# .jsonl, so the script can be stopped and started again. Each line of a queue file is a job:
#   <task> <method> [limit]         our methods, run_tasks.py (vanilla, kvtc:<b>, tt:<b>:<eps>:<S>)
#   <task> kivi2 | xkv | shadowkv   a baseline with the authors' code (baselines/), then scored by run_tasks.py
#   calibrate                       the shared basis of the model (calibrate.py --cal wiki)
#   dump <task> [limit]             the requests of a task for the baselines (prompts.jsonl)
# Usage: ./run_tasks.sh queue.txt      (default: the queue below)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-llama3.1-8b-base}
LOGS=${LOGS:-logs/tasks}
mkdir -p "$LOGS"
export HF_HOME=${HF_HOME:-$PWD/hf} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

default_queue() {
cat <<'EOF'
calibrate
dump litm 500
dump ruler_vt 500
dump gsm8k_cot 500
dump qasper
dump qasper
dump mmlu_cot 9
litm vanilla 500
litm kvtc:1.0 500
litm kvtc:0.5 500
litm kvtc:0.25 500
ruler_vt vanilla 500
ruler_vt kvtc:1.0 500
ruler_vt kvtc:0.5 500
ruler_vt kvtc:0.25 500
litm tt:0.5:1.0:0.3 500
litm tt:0.25:1.0:0.1 500
litm tt:0.2:1.5:0.05 500
ruler_vt tt:0.5:1.0:0.3 500
ruler_vt tt:0.25:1.0:0.1 500
ruler_vt tt:0.2:1.5:0.05 500
litm kivi2
litm xkv
ruler_vt kivi2
ruler_vt xkv
gsm8k_cot vanilla 500
gsm8k_cot kvtc:1.0 500
gsm8k_cot kvtc:0.5 500
gsm8k_cot kvtc:0.25 500
gsm8k_cot tt:0.5:1.0:0.3 500
gsm8k_cot tt:0.25:1.0:0.1 500
gsm8k_cot tt:0.2:1.5:0.05 500
gsm8k_cot kivi2 500
gsm8k_cot xkv 500
qasper vanilla
qasper kvtc:1.0
qasper kvtc:0.5
qasper kvtc:0.25
qasper tt:0.5:1.0:0.3
qasper tt:0.25:1.0:0.1
qasper tt:0.2:1.5:0.05
qasper kivi2
qasper xkv
mmlu_cot vanilla 9
mmlu_cot kvtc:1.0 9
mmlu_cot kvtc:0.5 9
mmlu_cot kvtc:0.25 9
mmlu_cot tt:0.5:1.0:0.3 9
mmlu_cot tt:0.25:1.0:0.1 9
mmlu_cot tt:0.2:1.5:0.05 9
mmlu_cot kivi2 9
mmlu_cot xkv 9
litm xkv-fullsvd 50
ruler_vt xkv-fullsvd 20
EOF
}

run_job() {
    local a=$1 b=${2:-} c=${3:-}
    local tag
    tag=$(echo "$a ${b} ${c}" | tr ' :' '__')
    case $a in
    calibrate)
        $PY calibrate.py --model "$MODEL" --cal wiki ;;
    dump)
        $PY run_tasks.py --model "$MODEL" --task "$b" --method dump ${c:+--limit $c} ;;
    *)
        case $b in
        kivi2)
            # the generations for all requests of prompts.jsonl, then scored on the requests of the same limit
            baselines/venv-kivi/bin/python baselines/kivi_run.py --model "$MODEL" --task "$a" &&
            $PY run_tasks.py --model "$MODEL" --task "$a" --method replay:kivi2 ${c:+--limit $c} ;;
        xkv)
            baselines/venv-xkv/bin/python baselines/xkv_run.py --model "$MODEL" --task "$a" &&
            $PY run_tasks.py --model "$MODEL" --task "$a" --method replay:xkv ${c:+--limit $c} ;;
        shadowkv)
            # prompts of at most 4096 tokens (GSM8K, MMLU) run with the exact cache: ShadowKV compresses only longer ones
            baselines/venv-shadowkv/bin/python baselines/shadowkv_run.py --model "$MODEL" --task "$a" &&
            $PY run_tasks.py --model "$MODEL" --task "$a" --method replay:shadowkv ${c:+--limit $c} ;;
        xkv-fullsvd)
            # a check of gram_fake_svd: the first c requests with the authors' full SVD (xkv_fullsvd.jsonl)
            baselines/venv-xkv/bin/python baselines/xkv_run.py --model "$MODEL" --task "$a" --svd full ${c:+--limit $c} ;;
        *)
            $PY run_tasks.py --model "$MODEL" --task "$a" --method "$b" ${c:+--limit $c} ;;
        esac ;;
    esac > "$LOGS/$tag.log" 2>&1
}

queue=${1:-}
while read -r a b c; do
    [ -z "$a" ] || [ "${a:0:1}" = "#" ] && continue
    echo "$(date -u +%FT%TZ) start $a $b $c"
    if run_job "$a" "$b" "$c"; then
        echo "$(date -u +%FT%TZ) done  $a $b $c"
    else
        echo "$(date -u +%FT%TZ) FAILED $a $b $c (see $LOGS)"
    fi
    [ -n "${AFTER_JOB:-}" ] && $AFTER_JOB || true
done < <(if [ -n "$queue" ]; then cat "$queue"; else default_queue; fi)
$PY summarize_tasks.py || true
