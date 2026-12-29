import torch


def rmsnorm(input, weight, eps=1e-6, out=None):
    """flashinfer's RMSNorm of a [tokens, hidden] tensor: in fp32, x * rsqrt(mean(x^2) + eps) * w, then one rounding
    to the dtype of the input (flashinfer's kernel multiplies by the weight in fp32 too, unlike the HF Llama module,
    which rounds before the multiplication)."""
    assert input.dim() == 2 and weight.shape == (input.shape[-1],)
    x = input.float()
    y = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(input.dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y
