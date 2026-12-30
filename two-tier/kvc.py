"""KVTC and A64 for one model: the shared cross-layer basis, the per-sequence additions of A64, the bit allocation by
dynamic programming, min-max quantization, the byte layout for Deflate and the NLL of the continuation.

KVTC (arXiv 2511.01815) is reimplemented from the paper; the authors' code is not public.
  Separately for K and V: RoPE is removed from K, all layers and heads are concatenated into one vector per token
  (p = L * H * D over the layers with a KV cache, `kv_layers`), PCA from calibration texts of another domain, the coordinates are quantized in aligned groups of
  16/64/256/1024 consecutive coordinates by per-token min-max with an fp16 shift and scale, and the number of bits
  0..8 of each group is chosen by dynamic programming that minimises the reconstruction error on the calibration
  samples under a budget that counts the shift and the scale. The first SINK and the last WIN tokens stay in fp16
  and are not counted in the bits, as in the paper.
Hybrid models (Qwen3.5: 3 Gated DeltaNet layers per full-attention layer) have a growing KV cache only in their
  full-attention layers; L counts those (Qwen3.5-9B: p = 8 * 4 * 256 = 8192). The linear-attention layers keep a
  fixed-size convolution and recurrent state, which is neither compressed nor counted, exactly as the protocol leaves
  out everything but the K and V of the cache. The shared basis has min(R_MAX, p) components (8192 for Qwen3.5-9B).
  Partial RoPE (Qwen3.5: the first 64 of 256 dimensions) is removed only from the rotated dimensions; the rest pass.
A64: the first NG components of the shared basis, plus the mean of the residual of the sequence and its first m
  principal directions (randomized SVD), stored in int8 with an fp16 scale per vector; the error table of the dynamic
  programming is computed on the sequence itself. The bits of the vectors and of the mean are counted.
"""
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

DEV = 'cuda'
SINK, WIN = 4, 128
SIZES = (1, 4, 16, 64)          # group sizes in units of 16 coordinates
BMAX = 8
R_MAX = 10240                   # components of the shared basis (the paper: 10K)
NCHUNK = 20                     # calibration chunks of 8192 tokens, about 160K tokens as in the paper
NKEEP = 2                       # chunks kept as samples for the error table of the dynamic programming
NG = 2048                       # shared components that A64 keeps (the default; gen.Engine takes it per model)
CHUNK = 65536                   # Deflate in independent chunks of 64 KiB

_POOL = None


def pool():
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(16)
    return _POOL


# ------------------------------------------------------------------ RoPE and layout

def kv_layers(config):
    """Indices of the layers with a KV cache: all of them, or the full-attention layers of a hybrid model (the layers
    of type `linear_attention` hold a fixed-size state instead). Other layer types are not supported."""
    cfg = config.get_text_config(decoder=True) if hasattr(config, 'get_text_config') else config
    types = getattr(cfg, 'layer_types', None)
    if types is None:
        return list(range(cfg.num_hidden_layers))
    types = list(types)[:cfg.num_hidden_layers]
    bad = set(types) - {'full_attention', 'linear_attention'}
    if bad:
        raise ValueError(f'unsupported layer types {sorted(bad)}')
    return [i for i, t in enumerate(types) if t == 'full_attention']


def rotary(model, T):
    """cos and sin [T, R] of the model's own rotary embedding (with its scaling, e.g. the llama3 one, and the
    interleaved multimodal sections of Qwen3.5, which coincide for text: all position components are equal). R is the
    number of rotated dimensions: D, or less with partial RoPE."""
    rot = model.model.rotary_emb
    x = torch.zeros(1, 1, T, 1, device=DEV)
    c, s = rot(x, torch.arange(T, device=DEV)[None])
    return c[0].float(), s[0].float()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def unrope(k, c, s):
    """The key before RoPE; with partial RoPE (c, s narrower than k) only the first c.shape[-1] dimensions rotate, as
    in the apply_rotary_pos_emb of Qwen3.5 (rotate_half within them)."""
    r = c.shape[-1]
    if r != k.shape[-1]:
        return torch.cat([unrope(k[..., :r], c, s), k[..., r:]], -1)
    return k * c - rotate_half(k) * s


def rope(k, c, s):
    r = c.shape[-1]
    if r != k.shape[-1]:
        return torch.cat([rope(k[..., :r], c, s), k[..., r:]], -1)
    return k * c + rotate_half(k) * s


def flat(X):            # [L, H, T, D] -> [T, L*H*D]
    return X.permute(2, 0, 1, 3).reshape(X.shape[2], -1)


def flat_host(E, mid, c=None, s=None):
    """flat(E[:, :, mid]) in fp32 in pinned host memory, layer by layer; RoPE removed if c, s are given (keys)."""
    L, H, _, D = E.shape
    n = len(range(*mid.indices(E.shape[2])))
    out = torch.empty(n, L, H * D).pin_memory()
    for l in range(L):
        x = E[l].float()
        if c is not None:
            x = unrope(x, c, s)
        out[:, l] = x[:, mid].permute(1, 0, 2).reshape(n, H * D).cpu()
        del x
    return out.view(n, L * H * D)


def unflat(Y, shape):   # [T, L*H*D] -> [L, H, T, D]
    L, H, T, D = shape
    return Y.reshape(T, L, H, D).permute(1, 2, 0, 3)


def prefill(model, ids):
    """K (after RoPE, as the cache holds it) and V of every layer with a KV cache (`kv_layers`): [L, H, T, D] in the
    model's dtype."""
    with torch.no_grad():
        o = model.model(input_ids=ids[None].to(DEV), use_cache=True)
    cache = o.cache if hasattr(o, 'cache') else o.past_key_values
    del o
    li = kv_layers(model.config)
    K = torch.stack([cache.layers[i].keys[0] for i in li])
    V = torch.stack([cache.layers[i].values[0] for i in li])
    del cache
    return K, V


# ------------------------------------------------------------------ quantization and the basis

def minmax_group(Y, g, b):
    """Y [n, m*g] -> reconstruction and codes (uint8): per token and group min-max with fp16 shift and scale."""
    n = Y.shape[0]
    Z = Y.reshape(n, -1, g)
    if b == 0:
        return torch.zeros_like(Y), None
    mn = Z.min(-1, keepdim=True).values.half().float()
    sc = ((Z.max(-1, keepdim=True).values - mn) / (2 ** b - 1)).clamp_min(1e-8).half().float()
    q = ((Z - mn) / sc).round().clamp(0, 2 ** b - 1)
    return (q * sc + mn).reshape(n, -1), q.to(torch.uint8).reshape(n, -1)


class Basis:
    """mu [p], Vt [r, p] with r a multiple of 1024, and the error table of the dynamic programming."""

    @classmethod
    def saved(cls, z, rows=None):
        b = cls.__new__(cls)
        b.mu = z['mu'].to(DEV).float()
        b.Vt = (z['Vt'][:rows] if rows else z['Vt']).to(DEV).float()
        b.err = z['err']
        b.U = b.Vt.shape[0] // 16
        return b

    def __init__(self, mu, Vt, Xs):
        """Xs [n, p]: samples of which the error table is measured."""
        self.mu, self.Vt = mu, Vt
        self.U = Vt.shape[0] // 16
        Yc = torch.cat([(x - mu) @ Vt.T for _, x in _chunks(Xs)])
        n = Yc.shape[0]
        self.err = {}
        for s in SIZES:
            for b in range(BMAX + 1):
                R, _ = minmax_group(Yc, 16 * s, b)
                self.err[(s, b)] = ((R - Yc) ** 2).reshape(n, -1, 16 * s).sum((0, 2)).div(n).cpu().tolist()
                del R
        del Yc

    def allocate(self, budget_units):
        """Groups (unit, size, bits) by dynamic programming over unit positions; the cost per token in units of 16 bits
        is b*s + 2 (fp16 shift and scale) for b > 0."""
        U, B = self.U, int(budget_units)
        inf = float('inf')
        dp = torch.full((U + 1, B + 1), inf, device=DEV, dtype=torch.float64)
        dp[0, 0] = 0
        choice = torch.zeros((U + 1, B + 1, 3), dtype=torch.long, device=DEV)
        ar = torch.arange(B + 1, device=DEV)
        for i in range(1, U + 1):
            best = torch.full((B + 1,), inf, device=DEV, dtype=torch.float64)
            arg = torch.zeros((B + 1, 3), dtype=torch.long, device=DEV)
            for s in SIZES:
                if i % s:
                    continue
                j = i // s - 1
                for b in range(BMAX + 1):
                    cost = b * s + 2 if b else 0
                    if cost > B:
                        continue
                    cand = torch.full((B + 1,), inf, device=DEV, dtype=torch.float64)
                    cand[cost:] = dp[i - s, :B + 1 - cost] + self.err[(s, b)][j]
                    m = cand < best
                    best = torch.where(m, cand, best)
                    arg[m] = torch.stack([torch.full_like(ar[m], s), torch.full_like(ar[m], b), ar[m] - cost], 1)
            dp[i] = best
            choice[i] = arg
        c = int(dp[U].argmin())
        i = U
        groups = []
        while i > 0:
            s, b, pc = (int(v) for v in choice[i, c])
            groups.append((i - s, s, b))
            i -= s
            c = pc
        return groups[::-1]

    def encode(self, X, groups, emit=None):
        """Reconstruction [n, p], code streams [(codes [n, 16*s], bits)] and the bytes of the shifts and scales. With
        emit, the reconstruction is not kept: emit(i, rows) gets it in chunks of rows starting at row i."""
        Vt, step = self.Vt, 4096
        Y = torch.cat([((X[i:i + step].to(DEV, non_blocking=True) - self.mu).to(Vt.dtype) @ Vt.T).float()
                       for i in range(0, X.shape[0], step)])
        Yh = torch.zeros_like(Y)
        streams = []
        side = 0
        for u, s, b in groups:
            if b == 0:
                continue
            a, e = 16 * u, 16 * (u + s)
            R, q = minmax_group(Y[:, a:e], 16 * s, b)
            Yh[:, a:e] = R
            streams.append((q, b))
            side += Y.shape[0] * 4
        del Y
        out = None if emit else torch.empty(Yh.shape[0], Vt.shape[1], device=DEV)
        for i in range(0, Yh.shape[0], step):
            R = (Yh[i:i + step].to(Vt.dtype) @ Vt).float() + self.mu
            if emit:
                emit(i, R)
            else:
                out[i:i + step] = R
            del R
        del Yh
        return out, streams, side


def top_eigh(C, r, oversample=512, iters=6):
    """The r largest eigenvalues (descending) and their eigenvectors as rows of a symmetric PSD C. cuSOLVER `syevd`
    takes a 32-bit workspace size of about 2 p^2, so for p > 16384 (Llama: 32768) the full `eigh` fails; there, a
    block subspace iteration with Rayleigh-Ritz on r + oversample vectors."""
    p = C.shape[0]
    if p <= 16384:
        w, E = torch.linalg.eigh(C)
        res = w.flip(0)[:r].clone(), E[:, -r:].flip(1).T.contiguous()
        del w, E
        torch.cuda.empty_cache()
        return res
    k = min(p, r + oversample)
    g = torch.Generator(device=C.device).manual_seed(0)
    Q = torch.randn(p, k, device=C.device, generator=g)
    for _ in range(iters):
        Q = torch.linalg.qr(C @ Q).Q
        torch.cuda.empty_cache()
    B = Q.T @ (C @ Q)
    w, U = torch.linalg.eigh((B + B.T) / 2)
    del B
    V = (Q @ U[:, -r:].flip(1)).T.contiguous()
    res = w.flip(0)[:r].clone(), V
    del Q, U, w
    torch.cuda.empty_cache()
    return res


def calibrate(chunks):
    """chunks: list of [n_i, p] fp16 CPU tensors. The shared basis: the mean, the first R_MAX eigenvectors of the
    covariance, and the error table on the last NKEEP chunks."""
    p = chunks[0].shape[1]
    shift = chunks[0].to(DEV).float().mean(0)
    C = torch.zeros(p, p, device=DEV)
    s = torch.zeros(p, device=DEV, dtype=torch.float64)
    n = 0
    for x in chunks:
        X = x.to(DEV).float() - shift
        C.addmm_(X.T, X)
        s += X.sum(0).double()
        n += X.shape[0]
        del X
    d_mu = (s / n).float()
    C.div_(n).sub_(d_mu[:, None] * d_mu[None, :])
    mu = shift + d_mu
    r = min(R_MAX, p // 1024 * 1024)
    trace = float(C.diagonal().sum())
    w, Vt = top_eigh(C, r)
    del C
    Vt = Vt.half().float()
    energy = float(w.sum() / trace)
    del w
    torch.cuda.empty_cache()
    Xs = torch.cat(chunks[-NKEEP:]).to(DEV).float()
    b = Basis(mu, Vt, Xs)
    del Xs
    return dict(mu=mu.cpu(), Vt=Vt.half().cpu(), err=b.err), energy


ROWS = 2048     # row chunks of X (on the host or the GPU) in the functions below


def _chunks(X):
    for i in range(0, X.shape[0], ROWS):
        yield i, X[i:i + ROWS].to(DEV, non_blocking=True).float()


def residual_svd(bg, X, m, ng=NG):
    """The first m principal directions of what the first ng shared components leave of X, centred."""
    Vg = bg.Vt[:ng]
    R = torch.empty(X.shape, device=DEV)
    for i, x in _chunks(X):
        x = x - bg.mu
        R[i:i + ROWS] = x - (x @ Vg.T) @ Vg
        del x
    R -= R.mean(0)
    U, S, Vr = torch.svd_lowrank(R, q=m + 32, niter=4)
    del R, U, S
    return Vr[:, :m].T.contiguous()


def adapted(bg, X, m, Ua, ng=NG):
    """A{m}: ng shared components + the first m of Ua in int8, the mean shifted by the residual mean; the error table
    from X itself. Returns the basis and its bits (int8 vectors, fp16 scales, fp16 mean)."""
    Vg = bg.Vt[:ng]
    n = X.shape[0]
    rs = torch.zeros(X.shape[1], device=DEV, dtype=torch.float64)
    for _, x in _chunks(X):
        x = x - bg.mu
        rs += (x - (x @ Vg.T) @ Vg).sum(0).double()
        del x
    rm = (rs / n).float().half().float()
    parts = [Vg]
    if m:
        U = Ua[:m]
        sc = (U.abs().amax(1, keepdim=True) / 127).half().float()
        parts.append((U / sc).round().clamp(-127, 127) * sc)
    Vt = torch.cat(parts)
    s1 = torch.zeros(Vt.shape[0], device=DEV, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for _, x in _chunks(X):
        y = ((x - bg.mu - rm) @ Vt.T).double()
        s1 += y.sum(0)
        s2 += (y * y).sum(0)
        del x, y
    var = ((s2 - s1 * s1 / n) / (n - 1)).float()
    Vt = Vt[var.argsort(descending=True)]
    Vt = torch.cat([Vt, torch.zeros((-Vt.shape[0]) % 1024, Vt.shape[1], device=DEV)])
    p = X.shape[1]
    return Basis(bg.mu + rm, Vt, X), m * p * 8 + m * 16 + p * 16


# ------------------------------------------------------------------ bits

def _deflate(buf):
    out = 0
    for off in range(0, len(buf), CHUNK):
        c = buf[off:off + CHUNK]
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        out += min(len(c), len(co.compress(c) + co.flush()))
    return out


def deflate_bytes(arr_u8):
    b = arr_u8.tobytes()
    step = CHUNK * 64
    return sum(pool().map(_deflate, [b[i:i + step] for i in range(0, len(b), step)]))


def packed_codes(streams):
    """Codes of one coordinate of consecutive tokens, 8 // bits of them per byte, coordinate after coordinate."""
    parts = []
    for q, b in streams:
        z = q.long().T.contiguous()
        k = max(1, 8 // b)
        z = torch.nn.functional.pad(z, (0, (-z.shape[1]) % k)).view(z.shape[0], -1, k)
        parts.append(sum(z[:, :, i] << (b * i) for i in range(k)).to(torch.uint8).cpu().numpy().reshape(-1))
    return np.concatenate(parts)


def encode_cache(basis_of, budget, X, K, V, c, s, mid):
    """The prefix cache with the tokens of `mid` reconstructed from the basis of each name at `budget` nominal bits per
    element. X: {'k', 'v'} -> [n, p] on the host (K without RoPE). Returns K, V [L, H, T, D] fp16 and the bits of the
    codes after Deflate plus the shift and scale; the bits of the basis are the caller's."""
    L, H, _, D = K.shape
    n, p = X['k'].shape
    a = mid.start
    out = {}
    bits = 0
    for nm, E in (('k', K), ('v', V)):
        B = basis_of(nm)
        groups = B.allocate(budget * p / 16)
        out[nm] = E.clone()
        dst = out[nm]

        def emit(i, R):
            m = R.shape[0]
            R = unflat(R, (L, H, m, D))
            for l in range(L):
                dst[l, :, a + i:a + i + m] = (rope(R[l], c[a + i:a + i + m], s[a + i:a + i + m]) if nm == 'k' else R[l]).half()
        # X on the host: moved to the GPU in row chunks; the reconstruction goes to the cache in row chunks
        _, streams, side = B.encode(X[nm], groups, emit)
        bits += (deflate_bytes(packed_codes(streams)) + side) * 8
        del streams, B
        torch.cuda.empty_cache()
    return out['k'], out['v'], bits


# ------------------------------------------------------------------ quality

def tok_nll(model, ids, K, V, T, chunk=256):
    """NLL of each token of the continuation ids[T:] after the prefix cache K, V (after RoPE) [L, H, T, D]."""
    from transformers import DynamicCache
    if len(kv_layers(model.config)) != model.config.num_hidden_layers:
        raise NotImplementedError('tok_nll: a hybrid model needs the states of its linear-attention layers')
    c = DynamicCache(config=model.config)
    for l in range(K.shape[0]):
        c.update(K[l][None].half(), V[l][None].half(), l)
    cont = ids[T:].to(DEV)
    pos = torch.arange(T, T + cont.numel(), device=DEV)[None]
    with torch.no_grad():
        h = model.model(input_ids=cont[None], cache=c, position_ids=pos).last_hidden_state[0]
        out = []
        for i in range(0, cont.numel() - 1, chunk):
            j = min(i + chunk, cont.numel() - 1)
            lp = torch.log_softmax(model.lm_head(h[i:j]).float(), -1)
            out.append(-lp.gather(1, cont[i + 1:j + 1, None])[:, 0])
    del c, h
    return torch.cat(out)


def tok_nll_noprefix(model, ids, T):
    """NLL of the same tokens without the prefix: tokens where it grows the most depend on the prefix the most."""
    cont = ids[T:].to(DEV)
    with torch.no_grad():
        h = model.model(input_ids=cont[None]).last_hidden_state[0]
        lp = torch.cat([torch.log_softmax(model.lm_head(h[i:i + 256]).float(), -1).gather(1, cont[i + 1:i + 257, None])[:, 0]
                        for i in range(0, cont.numel() - 1, 256)])
    return -lp[:cont.numel() - 1]
