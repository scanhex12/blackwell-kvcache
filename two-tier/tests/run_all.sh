#!/usr/bin/env bash
# All CPU tests of the Qwen3.5 port, and the Llama regression against the original code in ORIG (another checkout of
# two-tier/, by default the live one; it is only imported, never written).
#   PY=... ORIG=... bash tests/run_all.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/data/ClickHouse-gpu-aggregation-text/tmp/kvde/venv/bin/python}
ORIG=${ORIG:-/data/ClickHouse-gpu-aggregation-text/tmp/blackwell-kvcache/two-tier}
W=${QWEN35_PORT_TMP:-/data/ClickHouse-gpu-aggregation-text/tmp/qwen35-port}
export HF_HOME=${HF_HOME:-/data/ClickHouse-gpu-aggregation-text/tmp/kvde/hf} CUDA_VISIBLE_DEVICES=
mkdir -p "$W/out"
st=0
step() { echo "== $*"; "$@" > "$W/out/last.log" 2>&1; local r=$?; grep -E '^(PASS|FAIL|ALL|FAILED| {5})' "$W/out/last.log"; [ $r = 0 ] || { st=1; tail -5 "$W/out/last.log"; }; }
for k in qwen35 llama; do [ -f "$W/bases/$k.pt" ] || $PY tests/make_basis.py $k > /dev/null 2>&1; done

step $PY tests/test_qwen35.py
# Qwen3.5: all methods (ng 512 < p = 2048), near-lossless with ng = p, and bf16 (the dtype of the real model)
$PY tests/run_engine.py qwen35 --ng 512 --basis "$W/bases/qwen35.pt" --out "$W/out/qwen35_fp32_ng512.json" > "$W/out/q1.log" 2>&1 || st=1
$PY tests/run_engine.py qwen35 --ng 2048 --methods vanilla kvtc:10 tt:10:0.01:1.0 tt:10:0.01:1.0@fsel1 \
    --basis "$W/bases/qwen35.pt" --out "$W/out/qwen35_fp32_ng2048.json" > "$W/out/q2.log" 2>&1 || st=1
$PY tests/run_engine.py qwen35 --dtype bf16 --ng 512 --basis "$W/bases/qwen35.pt" --out "$W/out/qwen35_bf16_ng512.json" > "$W/out/q3.log" 2>&1 || st=1
step $PY tests/check_stats.py "$W/out/qwen35_fp32_ng512.json"
step $PY tests/check_stats.py "$W/out/qwen35_fp32_ng2048.json" --lossless kvtc:10 tt:10:0.01:1.0@fsel1
step $PY tests/check_stats.py "$W/out/qwen35_bf16_ng512.json"

# Llama: the original and this tree on the same tiny model and basis, in fp16 (the dtype of the runs), and in fp32
# with the reconstruction written through fp16 as the original does for any dtype
for t in new orig; do
    T=$PWD; [ $t = orig ] && T=$ORIG
    $PY tests/run_engine.py llama --tree "$T" --dtype fp16 --basis "$W/bases/llama.pt" --out "$W/out/llama_${t}_fp16.json" > "$W/out/l_$t.log" 2>&1 || st=1
done
$PY tests/run_engine.py llama --tree "$ORIG" --basis "$W/bases/llama.pt" --out "$W/out/llama_orig_fp32.json" > "$W/out/l_o32.log" 2>&1 || st=1
$PY tests/run_engine.py llama --write-fp16 --basis "$W/bases/llama.pt" --out "$W/out/llama_new_fp32w16.json" > "$W/out/l_n32.log" 2>&1 || st=1
for a in fp16:fp16 fp32w16:fp32; do
    if cmp -s "$W/out/llama_new_${a%:*}.json" "$W/out/llama_orig_${a#*:}.json"; then echo "PASS Llama regression ${a%:*}: identical output"
    else echo "FAIL Llama regression ${a%:*}"; st=1; fi
done
step $PY tests/check_stats.py "$W/out/llama_new_fp16.json"
echo "exit $st"
exit $st
