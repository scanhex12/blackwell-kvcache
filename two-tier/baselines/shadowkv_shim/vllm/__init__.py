"""A stand-in for `vllm` for the official ShadowKV code, which uses only two of its CUDA ops in models/llama.py:
`vllm._custom_ops.rotary_embedding` (RoPE of the queries and keys) and `vllm._custom_ops.silu_and_mul` (the MLP
activation). See _custom_ops.py."""
from . import _custom_ops  # noqa: F401

__version__ = '0.5.3.post1+torch'
