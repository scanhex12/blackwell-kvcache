"""A stand-in for `minference`, which the official ShadowKV code imports unconditionally (models/tensor_op.py,
models/llama.py) but uses only with `--minference` (sparse prefill), which shadowkv_run.py does not enable: the
prefill is the exact attention, as in the paper's accuracy results. Calling any of it is an error."""


def _not_used(*a, **kw):
    raise NotImplementedError('MInference is not used: shadowkv_run.py runs the exact prefill (minference=False)')


vertical_slash_sparse_attention = block_sparse_attention = streaming_forward = _not_used
