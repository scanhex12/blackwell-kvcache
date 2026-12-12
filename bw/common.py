"""Shared code of the Blackwell run.

- CUDA driver helpers: memory that the Decompression Engine (DE) may read and write (cuMemAlloc on the device,
  cuMemCreate on a host NUMA node with CU_MEM_CREATE_USAGE_HW_DECOMPRESS), and the DE itself through
  cuMemBatchDecompressAsync (called with ctypes: the cuda-python wrapper takes a single struct, not an array).
- Stores of compressed page chunks, CPU compressors (raw Deflate, zlib Deflate, Snappy, LZ4 block).
- Decompression engines with one interface: DE (driver API), nvCOMP with the hardware backend, nvCOMP on the SMs.
- The GPU kernel that turns decompressed page bytes into the refinement and adds it to the K/V cache in place.
"""
import os, ctypes, json, time, zlib, traceback, collections
import numpy as np
import torch
import triton
import triton.language as tl
from cuda.bindings import driver as cu

DEV = 'cuda'
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('BW_DATA') or os.path.join(HERE, 'data')
RES = os.path.join(HERE, 'results')
ALIGN = 16
ALGO = {'deflate': 1, 'snappy': 2, 'lz4': 4}                           # CUmemDecompressAlgorithm bits


# ---------------------------------------------------------------- CUDA driver

def check(r):
    if not isinstance(r, tuple):
        r = (r,)
    if r[0] != cu.CUresult.CUDA_SUCCESS:
        try:
            name = cu.cuGetErrorName(r[0])[1]
        except Exception:
            name = b'?'
        raise RuntimeError(f'CUDA driver error {int(r[0])} {name.decode() if isinstance(name, bytes) else name}')
    if len(r) == 1:
        return None
    return r[1] if len(r) == 2 else r[1:]


def init():
    torch.cuda.init()
    torch.zeros(1, device=DEV)
    torch.cuda.synchronize()
    check(cu.cuInit(0))


def attr(name, dev=0):
    return int(check(cu.cuDeviceGetAttribute(getattr(cu.CUdevice_attribute, name), dev)))


def hw_capable(ptr):
    """CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE of a pointer; None if the driver cannot tell."""
    try:
        v = check(cu.cuPointerGetAttribute(cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE, ptr))
        return int(v)
    except Exception as e:
        return None


def device_info():
    p = torch.cuda.get_device_properties(0)
    out = dict(name=p.name, cc=f'{p.major}.{p.minor}', sms=p.multi_processor_count, mem_gb=p.total_memory / 2 ** 30,
               driver=int(check(cu.cuDriverGetVersion())), torch=torch.__version__, torch_cuda=torch.version.cuda)
    for a in ('CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK', 'CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH',
              'CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID', 'CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED',
              'CU_DEVICE_ATTRIBUTE_NUMA_CONFIG', 'CU_DEVICE_ATTRIBUTE_PCI_BUS_ID'):
        try:
            out[a.replace('CU_DEVICE_ATTRIBUTE_', '').lower()] = attr(a)
        except Exception as e:
            out[a.replace('CU_DEVICE_ATTRIBUTE_', '').lower()] = f'error: {e}'
    return out


def de_algos():
    """Names of the algorithms the DE of device 0 supports (empty without a DE)."""
    try:
        mask = attr('CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK')
    except Exception:
        return []
    return [k for k, v in ALGO.items() if mask & v]


def de_max_len():
    try:
        return attr('CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH')
    except Exception:
        return 0


class Buf:
    """Raw memory accessible from the device, exposed through __cuda_array_interface__ (one byte per element)."""
    def __init__(self, ptr, nbytes, kind, free):
        self.ptr, self.nbytes, self.kind, self._free = int(ptr), int(nbytes), kind, free

    @property
    def __cuda_array_interface__(self):
        return dict(shape=(self.nbytes,), typestr='|u1', data=(self.ptr, False), version=3, strides=None)

    def tensor(self):
        """A torch uint8 view of the memory (only for device memory)."""
        return torch.as_tensor(self, device=DEV)

    def upload(self, arr, off=0):
        arr = np.ascontiguousarray(arr)
        assert off + arr.nbytes <= self.nbytes
        check(cu.cuMemcpyHtoD(self.ptr + off, arr.ctypes.data, arr.nbytes))

    def download(self, nbytes=None, off=0):
        nbytes = self.nbytes - off if nbytes is None else nbytes
        out = np.empty(nbytes, np.uint8)
        check(cu.cuMemcpyDtoH(out.ctypes.data, self.ptr + off, nbytes))
        return out

    def free(self):
        if self._free is not None:
            self._free(); self._free = None


def dev_alloc(nbytes):
    """cuMemAlloc: device memory the DE may use (CUDA driver documentation of cuMemBatchDecompressAsync)."""
    ptr = int(check(cu.cuMemAlloc(max(int(nbytes), 1))))
    return Buf(ptr, nbytes, 'cuMemAlloc', lambda: check(cu.cuMemFree(ptr)))


def host_numa_alloc(nbytes, hw=True, dev=0):
    """Pinned host memory on the NUMA node of the GPU, mapped for the GPU through the virtual memory API;
    with hw=True created with CU_MEM_CREATE_USAGE_HW_DECOMPRESS, so the DE reads it directly over PCIe/C2C."""
    numa = attr('CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID', dev)
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = numa if numa >= 0 else 0
    if hw:
        prop.allocFlags.usage = int(cu.CU_MEM_CREATE_USAGE_HW_DECOMPRESS)
    gran = int(check(cu.cuMemGetAllocationGranularity(prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)))
    size = (max(int(nbytes), 1) + gran - 1) // gran * gran
    handle = check(cu.cuMemCreate(size, prop, 0))
    va = int(check(cu.cuMemAddressReserve(size, gran, 0, 0)))
    check(cu.cuMemMap(va, size, 0, handle, 0))
    acc = cu.CUmemAccessDesc()
    acc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    acc.location.id = dev
    acc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    check(cu.cuMemSetAccess(va, size, [acc], 1))

    def free():
        check(cu.cuMemUnmap(va, size)); check(cu.cuMemAddressFree(va, size)); check(cu.cuMemRelease(handle))
    return Buf(va, nbytes, 'host_numa_hw' if hw else 'host_numa', free)


PARAM_DT = np.dtype([('srcNumBytes', '<u8'), ('dstNumBytes', '<u8'), ('dstActBytes', '<u8'), ('src', '<u8'),
                     ('dst', '<u8'), ('algo', '<u4'), ('padding', 'V20')])
assert PARAM_DT.itemsize == 64
_lib = ctypes.CDLL('libcuda.so.1')
_de_fn = getattr(_lib, 'cuMemBatchDecompressAsync', None)
if _de_fn is not None:
    _de_fn.restype = ctypes.c_int
    _de_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p]


def de_submit(params, stream):
    """Enqueues the decompressions described by params (PARAM_DT array) on a CUDA stream (an int cudaStream_t)."""
    if _de_fn is None:
        raise RuntimeError('libcuda has no cuMemBatchDecompressAsync (driver older than CUDA 12.8)')
    assert params.dtype == PARAM_DT and params.flags['C_CONTIGUOUS']
    ei = ctypes.c_size_t(0)
    r = _de_fn(params.ctypes.data, len(params), 0, ctypes.byref(ei), stream)
    if r != 0:
        raise RuntimeError(f'cuMemBatchDecompressAsync returned {r} (error index {ei.value})')


# ---------------------------------------------------------------- CPU compressors

def compress_bytes(codec, b):
    if codec == 'deflate_raw':
        co = zlib.compressobj(9, zlib.DEFLATED, -15); return co.compress(b) + co.flush()
    if codec == 'deflate_zlib':
        return zlib.compress(b, 9)
    if codec == 'snappy':
        import snappy
        return snappy.compress(b)
    if codec == 'lz4':
        import lz4.block
        return lz4.block.compress(b, mode='high_compression', compression=12, store_size=False)
    raise ValueError(codec)


def decompress_bytes(codec, b, raw_size):
    if codec == 'deflate_raw':
        return zlib.decompress(b, -15)
    if codec == 'deflate_zlib':
        return zlib.decompress(b)
    if codec == 'snappy':
        import snappy
        return snappy.uncompress(b)
    if codec == 'lz4':
        import lz4.block
        return lz4.block.decompress(b, uncompressed_size=raw_size)
    raise ValueError(codec)


def _compress_part(args):
    codec, chunks = args
    return [compress_bytes(codec, c) for c in chunks]


def compress_all(codec, chunks, procs=None):
    """chunks: list of bytes -> list of compressed bytes (in order), on a process pool."""
    from concurrent.futures import ProcessPoolExecutor
    procs = procs or max(1, min(32, (os.cpu_count() or 2) - 1))
    step = (len(chunks) + procs - 1) // procs
    parts = [(codec, chunks[i:i + step]) for i in range(0, len(chunks), step)]
    out = []
    with ProcessPoolExecutor(procs) as ex:
        for r in ex.map(_compress_part, parts):
            out += r
    return out


def de_algo_of(codec):
    return {'deflate_raw': 'deflate', 'deflate_zlib': 'deflate', 'snappy': 'snappy', 'lz4': 'lz4'}[codec]


class Store:
    """Compressed chunks of one codec, each at a 16-byte aligned offset of one buffer.
    host: numpy copy (pageable); bufs: copies in device-accessible memory by kind."""
    def __init__(self, codec, comp, raw_sizes):
        self.codec = codec
        self.sizes = np.array([len(x) for x in comp], np.int64)
        self.raw = np.asarray(raw_sizes, np.int64)
        al = (self.sizes + ALIGN - 1) // ALIGN * ALIGN
        self.offs = np.concatenate([[0], np.cumsum(al)[:-1]]).astype(np.int64)
        self.total = int(al.sum())
        self.host = np.zeros(self.total, np.uint8)
        for o, x in zip(self.offs, comp):
            self.host[o:o + len(x)] = np.frombuffer(x, np.uint8)
        self.bufs = {}

    def place(self, kind):
        if kind in self.bufs:
            return self.bufs[kind]
        if kind == 'dev':
            b = dev_alloc(self.total)
        elif kind == 'host_hw':
            b = host_numa_alloc(self.total, hw=True)
        elif kind == 'host':
            b = host_numa_alloc(self.total, hw=False)
        else:
            raise ValueError(kind)
        b.upload(self.host)
        self.bufs[kind] = b
        return b

    def free(self):
        for b in self.bufs.values():
            b.free()
        self.bufs = {}


# ---------------------------------------------------------------- decompression engines
# run(ids, dst_offs, stream): enqueue decompression of chunks `ids` of the store into dst at byte offsets dst_offs
# (dst: a Buf from dev_alloc); the caller synchronizes. act: a dev_alloc Buf of >= 4 bytes per in-flight chunk.

class DEEngine:
    """The Decompression Engine through cuMemBatchDecompressAsync; source in host NUMA memory or on the device."""
    def __init__(self, store, src_kind, dst, act):
        self.name = f'de_{src_kind}'
        self.store, self.src = store, store.place(src_kind)
        self.dst, self.act = dst, act
        self.algo = ALGO[de_algo_of(store.codec)]
        self.keep = collections.deque(maxlen=256)                        # params alive until long after submission

    def run(self, ids, dst_offs, stream, act_slots=None):
        k = len(ids)
        if k == 0:
            return
        p = np.zeros(k, PARAM_DT)
        p['srcNumBytes'] = self.store.sizes[ids]
        p['dstNumBytes'] = self.store.raw[ids]
        slots = np.arange(k) if act_slots is None else np.asarray(act_slots)
        p['dstActBytes'] = self.act.ptr + 4 * slots
        p['src'] = self.src.ptr + self.store.offs[ids]
        p['dst'] = self.dst.ptr + np.asarray(dst_offs, np.int64)
        p['algo'] = self.algo
        self.keep.append(p)
        de_submit(p, stream)


class _Wrap:
    """A Buf region as an object with __cuda_array_interface__ (for nvcomp.as_arrays)."""
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = dict(shape=(int(nbytes),), typestr='|u1', data=(int(ptr), False), version=3, strides=None)


def nvcomp_codec(store_codec, backend, stream, policy='LATENCY'):
    from nvidia import nvcomp
    B = {'sm': nvcomp.DecompressBackend.NVCOMP_DECOMPRESS_BACKEND_CUDA,
         'hw': nvcomp.DecompressBackend.NVCOMP_DECOMPRESS_BACKEND_HARDWARE}[backend]
    alg = {'deflate_raw': 'Deflate', 'snappy': 'Snappy', 'lz4': 'LZ4'}[store_codec]
    return nvcomp.Codec(algorithm=alg, bitstream_kind=nvcomp.BitstreamKind.RAW, decompress_backend=B,
                        execution_policy=getattr(nvcomp.ExecutionPolicy, policy), cuda_stream=stream)


def _nvcomp_lib():
    import nvidia, glob
    for d in nvidia.__path__:
        f = sorted(glob.glob(os.path.join(d, 'libnvcomp', 'lib64', 'libnvcomp.so*')))
        if f:
            return ctypes.CDLL(f[0])
    raise RuntimeError('libnvcomp.so not found in the nvidia-libnvcomp-cu12 package')


class _NvOpts(ctypes.Structure):
    """nvcompBatched{Deflate,Snappy,LZ4}DecompressOpts_t: backend, sort_before_hw_decompress, then zeros (for LZ4 the
    zeros are data_type NVCOMP_TYPE_CHAR and bitshuffle NVCOMP_BITSHUFFLE_NONE)."""
    _fields_ = [('backend', ctypes.c_int), ('sort', ctypes.c_int), ('reserved', ctypes.c_char * 56)]


assert ctypes.sizeof(_NvOpts) == 64
_NV = None


class NvcompEngine:
    """nvCOMP batched C API (nvcompBatched*DecompressAsync) on RAW chunks, called with ctypes: one launch per batch,
    no parsing and no synchronization. backend 'sm' (CUDA kernels on the SMs) or 'hw' (nvCOMP's hardware path).
    src_kind: 'dev' (chunks resident on the GPU), 'host' / 'host_hw' (host NUMA memory read in place), 'h2d' (chunks
    gathered on the CPU into pinned memory and copied to a device staging buffer, then decompressed)."""
    ALG = {'deflate_raw': 'Deflate', 'snappy': 'Snappy', 'lz4': 'LZ4'}

    def __init__(self, store, backend, src_kind, dst, stream, policy='LATENCY', max_chunks=None):
        global _NV
        if _NV is None:
            _NV = _nvcomp_lib()
        self.name = f'nvcomp_{backend}_{src_kind}'
        self.store, self.dst, self.kind, self.stream = store, dst, src_kind, int(stream)
        alg = self.ALG[store.codec]
        self.fn = getattr(_NV, f'nvcompBatched{alg}DecompressAsync')
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                    _NvOpts, ctypes.c_void_p, ctypes.c_void_p]
        tmp_fn = getattr(_NV, f'nvcompBatched{alg}DecompressGetTempSize')
        tmp_fn.restype = ctypes.c_int
        tmp_fn.argtypes = [ctypes.c_size_t, ctypes.c_size_t, _NvOpts, ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t, ctypes.c_void_p]
        self.opts = _NvOpts(backend={'hw': 1, 'sm': 2}[backend], sort=0)
        n = len(store.sizes) if max_chunks is None else int(max_chunks)
        self.cap = n
        tb = ctypes.c_size_t(0)
        r = tmp_fn(n, int(store.raw.max()), self.opts, ctypes.byref(tb), int(store.raw.sum()), self.stream)
        if r != 0:
            raise RuntimeError(f'nvcompBatched{alg}DecompressGetTempSize returned {r}')
        self.temp_bytes = int(tb.value)
        self.temp = dev_alloc(max(self.temp_bytes, 256))
        self.arr = dev_alloc(8 * 5 * n + 4 * n)                          # 5 int64 arrays + statuses
        self.arr_t = self.arr.tensor()
        self.ring = [None] * 64; self.ring_ev = [torch.cuda.Event() for _ in range(64)]; self.ring_used = [False] * 64; self.ri = 0
        self.es = torch.cuda.ExternalStream(self.stream)
        if src_kind == 'h2d':
            cap = int(min(store.total, n * (int(store.sizes.max()) + ALIGN)))
            self.pin = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
            self.stage = dev_alloc(cap); self.stage_t = self.stage.tensor()
        else:
            self.src = store.place(src_kind)

    def _host_slot(self, nbytes):
        j = self.ri; self.ri = (self.ri + 1) % len(self.ring)
        if self.ring_used[j]:
            self.ring_ev[j].synchronize()
        if self.ring[j] is None or self.ring[j].numel() < nbytes:
            self.ring[j] = torch.empty(max(nbytes, 4096), dtype=torch.uint8, pin_memory=True)
        return j

    def run(self, ids, dst_offs, stream=None, act_slots=None):
        assert stream is None or int(stream) == self.stream, 'the engine is bound to its stream'
        k = len(ids)
        if k == 0:
            return
        assert k <= self.cap
        ids = np.asarray(ids)
        sizes = self.store.sizes[ids]
        es = self.es
        if self.kind == 'h2d':
            al = (sizes + ALIGN - 1) // ALIGN * ALIGN
            offs = np.concatenate([[0], np.cumsum(al)[:-1]]).astype(np.int64)
            tot = int(al.sum())
            pin = self.pin.numpy(); h = self.store.host
            es.synchronize()                                             # the pinned gather buffer is reused
            for o, so, sz in zip(offs, self.store.offs[ids], sizes):
                pin[o:o + sz] = h[so:so + sz]
            with torch.cuda.stream(es):
                self.stage_t[:tot].copy_(self.pin[:tot], non_blocking=True)
            src_ptrs = self.stage.ptr + offs
        else:
            src_ptrs = self.src.ptr + self.store.offs[ids]
        j = self._host_slot(8 * 5 * k)
        hb = self.ring[j][:8 * 5 * k].view(torch.int64).numpy().reshape(5, k)
        hb[0] = src_ptrs; hb[1] = sizes; hb[2] = self.store.raw[ids]; hb[3] = 0
        hb[4] = self.dst.ptr + np.asarray(dst_offs, np.int64)
        with torch.cuda.stream(es):
            self.arr_t[:8 * 5 * k].copy_(self.ring[j][:8 * 5 * k], non_blocking=True)
            self.ring_ev[j].record(es); self.ring_used[j] = True
        a = self.arr.ptr
        r = self.fn(a, a + 8 * k, a + 16 * k, a + 24 * k, k, self.temp.ptr, self.temp_bytes, a + 32 * k, self.opts,
                    a + 8 * 5 * self.cap, self.stream)
        if r != 0:
            raise RuntimeError(f'{self.name}: nvcomp decompress returned {r}')

    def statuses(self, k):
        torch.cuda.synchronize()
        return self.arr.download(4 * k, off=8 * 5 * self.cap).view(np.int32)


class NvpyEngine:
    """nvCOMP through its Python API (for reference: it parses and synchronizes on every call).
    nvCOMP batched decompression of RAW chunks. backend 'sm' (CUDA kernels on the SMs) or 'hw' (nvCOMP's own DE
    path). src_kind: 'dev' (chunks already on the GPU), 'host_hw' (host NUMA memory, read in place), 'h2d' (chunks
    gathered on the CPU into pinned memory, then one copy to a device staging buffer: the usual path without a DE)."""
    def __init__(self, store, backend, src_kind, dst, stream, policy='LATENCY', max_chunks=65536):
        from nvidia import nvcomp
        self.nv = nvcomp
        self.name = f'nvpy_{backend}_{src_kind}' + ('' if policy == 'LATENCY' else '_conc')
        self.store, self.dst, self.kind = store, dst, src_kind
        self.codec = nvcomp_codec(store.codec, backend, stream, policy)
        self.stream = stream
        if src_kind == 'h2d':
            cap = int(min(store.total, max(1, max_chunks) * (int(store.sizes.max()) + ALIGN)))
            self.pin = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
            self.stage = dev_alloc(cap)
            self.stage_t = self.stage.tensor()
        else:
            self.src = store.place(src_kind)

    def run(self, ids, dst_offs, stream=None, act_slots=None):
        assert stream is None or stream == self.stream, 'an nvCOMP codec is bound to its stream'
        k = len(ids)
        if k == 0:
            return
        sizes = self.store.sizes[ids]
        if self.kind == 'h2d':
            al = (sizes + ALIGN - 1) // ALIGN * ALIGN
            offs = np.concatenate([[0], np.cumsum(al)[:-1]]).astype(np.int64)
            tot = int(al.sum())
            pin = self.pin.numpy()
            h = self.store.host
            for o, so, sz in zip(offs, self.store.offs[ids], sizes):
                pin[o:o + sz] = h[so:so + sz]
            with torch.cuda.stream(torch.cuda.ExternalStream(self.stream)):
                self.stage_t[:tot].copy_(self.pin[:tot], non_blocking=True)
            base = self.stage.ptr
            src = _Wrap(base, tot)
        else:
            offs = self.store.offs[ids]
            src = _Wrap(self.src.ptr, self.src.nbytes)
        srcs = self.nv.as_arrays(src, [int(x) for x in offs], [int(x) for x in sizes], cuda_stream=self.stream)
        outs = self.nv.as_arrays(_Wrap(self.dst.ptr, self.dst.nbytes), [int(x) for x in dst_offs],
                                 [int(x) for x in self.store.raw[ids]], cuda_stream=self.stream)
        self.codec.decode(srcs, out=outs)


# ---------------------------------------------------------------- refinement: unpack + add, in place

@triton.jit
def _apply_kernel(buf, meta, kc_t, bo_t, B_t, m_t, st_t, cache, sH, sT, tok0, n, SLOT,
                  PAGE: tl.constexpr, D: tl.constexpr):
    """One program per page: bytes of the page in buf at slot*SLOT -> codes [PAGE, D] -> cache[h, tok0 + g*PAGE + t, c]
    += code * step[h, c]. meta: int32 [3, P] = slot, kv head, page index."""
    i = tl.program_id(0)
    P = tl.num_programs(0)
    slot = tl.load(meta + i)
    h = tl.load(meta + P + i)
    g = tl.load(meta + 2 * P + i)
    t = tl.arange(0, PAGE)[:, None]
    c = tl.arange(0, D)[None, :]
    kc = tl.load(kc_t + h * D + c)
    bo = tl.load(bo_t + h * D + c)
    Bc = tl.load(B_t + h * D + c)
    mc = tl.load(m_t + h * D + c)
    st = tl.load(st_t + h * D + c)
    o = slot * SLOT
    kk = tl.maximum(kc, 1)
    is2 = kc >= 2
    is1 = kc == 1
    is0 = kc == 0
    b2 = tl.load(buf + o + bo + t // kk, mask=is2, other=0).to(tl.int32)
    r = t % kk
    pw = tl.full([PAGE, D], 1, tl.int32)
    for j in tl.static_range(4):
        pw = tl.where(r > j, pw * Bc, pw)
    d2 = (b2 // pw) % tl.maximum(Bc, 1) - mc
    b1 = tl.load(buf + o + bo + t, mask=is1, other=0).to(tl.int32)
    d1 = tl.where(b1 >= 128, b1 - 256, b1)
    lo = tl.load(buf + o + bo + 2 * t, mask=is0, other=0).to(tl.int32)
    hi = tl.load(buf + o + bo + 2 * t + 1, mask=is0, other=0).to(tl.int32)
    v = lo + 256 * hi
    d0 = tl.where(v >= 32768, v - 65536, v)
    code = tl.where(is2, d2, tl.where(is1, d1, d0))
    pos = g * PAGE + t
    ok = (pos < n) & (c < D)
    ptr = cache + h * sH + (tok0 + pos) * sT + c
    x = tl.load(ptr, mask=ok, other=0.0).to(tl.float32)
    y = x + code.to(tl.float32) * st
    tl.store(ptr, y.to(tl.float16), mask=ok)


class Tables:
    """Per-layer channel tables of one sample on the GPU."""
    def __init__(self, z):
        self.kc = torch.from_numpy(z['kc']).to(DEV)                    # [2, L, H, D] int32
        self.bo = torch.from_numpy(z['bo']).to(DEV)
        self.B = torch.from_numpy(z['B']).to(DEV)
        self.m = torch.from_numpy(z['m']).to(DEV)
        self.step = torch.from_numpy(z['step']).to(DEV).float()


def apply_pages(stage_t, meta_t, P, tabs, l, K, V, tok0, n, SLOT, PAGE):
    """stage_t: uint8 tensor of decompressed pages; meta_t: int32 [3, P] (slot, head, page) on the GPU; K, V: [1, H, T, D]
    fp16 cache tensors of layer l, refined in place."""
    if P == 0:
        return
    for i, X in enumerate((K, V)):
        assert X.dtype == torch.float16 and X.stride(3) == 1
        _apply_kernel[(P,)](stage_t, meta_t, tabs.kc[i, l], tabs.bo[i, l], tabs.B[i, l], tabs.m[i, l], tabs.step[i, l],
                            X, X.stride(1), X.stride(2), tok0, n, SLOT, PAGE=PAGE, D=X.shape[3])


# ---------------------------------------------------------------- samples

def samples():
    return sorted(d for d in os.listdir(DATA) if os.path.exists(os.path.join(DATA, d, 'meta.json')))


def load_sample(name, kv=True):
    d = os.path.join(DATA, name)
    s = dict(meta=json.load(open(os.path.join(d, 'meta.json'))), tables=dict(np.load(os.path.join(d, 'tables.npz'))),
             pages=np.load(os.path.join(d, 'pages.npy'), mmap_mode='r'), ids=np.load(os.path.join(d, 'ids.npy')),
             checks=dict(np.load(os.path.join(d, 'checks.npz'))))
    if kv:
        s['kb'] = np.load(os.path.join(d, 'kb.npy'), mmap_mode='r'); s['vb'] = np.load(os.path.join(d, 'vb.npy'), mmap_mode='r')
    return s


def page_chunks(s):
    """Raw bytes of every page chunk, in the order (layer, kv head, page): the global page id is (l*H + h)*npg + g."""
    m, z = s['meta'], s['tables']
    L, H, npg = m['L'], m['H'], m['npg']
    pages = s['pages']
    out = []
    for l in range(L):
        for h in range(H):
            o, lp = int(z['blk_off'][l, h]), int(z['LP'][l, h])
            blk = np.asarray(pages[o:o + npg * lp]).reshape(npg, lp)
            out += [blk[g].tobytes() for g in range(npg)]
    return out


def slot_bytes(s):
    return int((s['tables']['LP'].max() + ALIGN - 1) // ALIGN * ALIGN)


# ---------------------------------------------------------------- preflight results

def preflight():
    p = os.path.join(RES, 'preflight.json')
    return json.load(open(p)) if os.path.exists(p) else {}


def pf_ok(pj, key):
    v = pj.get(key)
    return isinstance(v, dict) and v.get('ok') is True


def de_format(pj):
    """The Deflate framing the DE accepted (raw first), from host memory or else from device memory."""
    for kind in ('host_hw', 'dev'):
        for fmt in ('deflate_raw', 'deflate_zlib'):
            if pf_ok(pj, f'{kind}/{fmt}'):
                return fmt
    return None


def working_engines(pj, codec):
    """Engines that passed the preflight for a codec, the DE ones first."""
    e = [f'de_{k}' for k in ('host_hw', 'dev') if pf_ok(pj, f'{k}/{codec}')]
    if codec != 'deflate_zlib':
        e += [f'nvcomp_hw_{k}' for k in ('host_hw', 'dev') if pf_ok(pj, f'nvcomp_hw/{codec}/{k}')]
        e += ['nvcomp_sm_dev', 'nvcomp_sm_host']
    return e


# ---------------------------------------------------------------- timing and results

def cuda_time(fn, n=20, warm=2):
    """Median wall time (s) of fn() followed by a device synchronize."""
    for _ in range(warm):
        fn(); torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


class Results:
    """Results of one script as JSON, rewritten after every entry so that a crash keeps what was measured."""
    def __init__(self, name):
        os.makedirs(RES, exist_ok=True)
        self.path = os.path.join(RES, f'{name}.json')
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def put(self, key, val):
        self.d[key] = val
        tmp = self.path + '.tmp'
        json.dump(self.d, open(tmp, 'w'), indent=1, default=float)
        os.replace(tmp, self.path)
        print(key, json.dumps(val, default=float)[:400], flush=True)

    def guard(self, key, fn):
        """Runs fn() and stores its result under key, or the error with the traceback; never raises."""
        try:
            self.put(key, fn())
        except Exception as e:
            tb = traceback.format_exc()[-3000:]
            try:
                torch.cuda.synchronize()
            except Exception as e2:
                tb += f'\nsynchronize after the error: {e2}'
            self.put(key, dict(error=f'{type(e).__name__}: {e}', traceback=tb))
