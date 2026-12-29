#!/usr/bin/env bash
# The baselines with the authors' code, each in its own environment on top of the main one (.venv of run.sh): the
# packages of the main environment are visible through a .pth file, and only the versions that the baseline pins are
# installed over them, so torch is shared.
#   KIVI  github.com/jy-yuan/KIVI          transformers 4.43.1, its CUDA kernel kivi_gemv built here
#   xKV   github.com/abdelfattah-lab/xKV   transformers 4.51.0 (only its xKV package is used: the patch and the cache)
#   ShadowKV github.com/ByteDance-Seed/ShadowKV  transformers 4.43.1, its CUDA kernels built here against CUTLASS
#         v3.6.0 (only the headers); flash-attn, flashinfer, vLLM and MInference are replaced by shadowkv_shim
# The kernel is built with the CUDA toolkit of CUDA_HOME (default /usr/local/cuda), whose nvcc must accept the host
# compiler; torch's check that the toolkit matches the CUDA version of torch is skipped (the kernel links its own
# cudart), which this setup has been run with: CUDA 13.1 and gcc 15 against torch 2.11 cu128.
set -euo pipefail
cd "$(dirname "$0")"
MAIN=${MAIN_VENV:-../.venv}
PY=$MAIN/bin/python
SITE=$($PY -c 'import site; print(site.getsitepackages()[0])')
KIVI_COMMIT=876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6
XKV_COMMIT=05d91ecb0d698279aa4220fda5d7a5108036d692
SHADOWKV_COMMIT=e51904cdeab7d4d34013370f09f2cf5fcd655e15

fetch() {   # repo dir commit
    [ -d "$2/.git" ] || git clone -q "$1" "$2"
    git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || true
    git -C "$2" checkout -q "$3"
}
overlay() { # dir packages...
    local d=$1; shift
    [ -x "$d/bin/python" ] || uv venv -q --python "$PY" "$d"
    echo "$SITE" > "$d/lib/python$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')/site-packages/zz_main_venv.pth"
    uv pip install -q --no-deps --python "$d/bin/python" "$@"
}

fetch https://github.com/jy-yuan/KIVI.git KIVI $KIVI_COMMIT
overlay venv-kivi transformers==4.43.1 tokenizers==0.19.1 huggingface-hub==0.24.6 accelerate==0.33.0
if ! ls KIVI/quant/kivi_gemv*.so > /dev/null 2>&1; then
    CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    ARCH=$(venv-kivi/bin/python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
    (cd KIVI/quant && CUDA_HOME=$CUDA_HOME PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=$ARCH MAX_JOBS=8 \
        ../../venv-kivi/bin/python -c "
import sys, torch.utils.cpp_extension as ce
ce._check_cuda_version = lambda *a, **k: None
sys.argv = ['setup.py', 'build_ext', '--inplace']
exec(open('setup.py').read())")
fi

fetch https://github.com/abdelfattah-lab/xKV.git xKV $XKV_COMMIT
overlay venv-xkv transformers==4.51.0 tokenizers==0.21.1 huggingface-hub==0.30.2 accelerate==1.6.0 loguru==0.7.2
fetch https://github.com/ByteDance-Seed/ShadowKV.git ShadowKV $SHADOWKV_COMMIT
overlay venv-shadowkv transformers==4.43.1 tokenizers==0.19.1 huggingface-hub==0.24.6 accelerate==0.33.0
if [ ! -d ShadowKV/3rdparty/cutlass/include ]; then
    git clone -q --depth 1 --branch v3.6.0 --filter=blob:none --sparse https://github.com/NVIDIA/cutlass.git \
        ShadowKV/3rdparty/cutlass
    git -C ShadowKV/3rdparty/cutlass sparse-checkout set include tools/util/include examples/common
fi
if ! ls ShadowKV/kernels/shadowkv*.so > /dev/null 2>&1; then
    CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    ARCH=$(venv-shadowkv/bin/python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
    (cd ShadowKV && CUDA_HOME=$CUDA_HOME PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=$ARCH MAX_JOBS=6 \
        ../venv-shadowkv/bin/python -c "
import os, sys, torch.utils.cpp_extension as ce
ce._check_cuda_version = lambda *a, **k: None
sys.argv = ['setup.py', 'build_ext', '--inplace']
exec(compile(open('setup.py').read(), os.path.abspath('setup.py'), 'exec'), {'__file__': os.path.abspath('setup.py'), '__name__': '__main__'})")
fi
echo "baselines ready: venv-kivi, venv-xkv, venv-shadowkv"
