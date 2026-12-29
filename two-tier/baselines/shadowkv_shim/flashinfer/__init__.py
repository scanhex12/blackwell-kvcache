"""A stand-in for `flashinfer` for the official ShadowKV code, which uses only `flashinfer.norm.rmsnorm` (the RMSNorm
of every layer, models/tensor_op.py `layer_norm`). See norm.py."""
from . import norm  # noqa: F401

__version__ = '0.1.6+torch'
