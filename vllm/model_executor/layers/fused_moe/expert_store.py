# SPDX-License-Identifier: Apache-2.0
"""NVMe tier for the MoE expert cache (experimental, off unless VLLM_MOE_STORE_DIRS is set).

Without this tier every layer's experts live in pinned host RAM, so the whole model must fit in RAM. With it, expert weights live in
files (one per layer and tensor, expert after expert, each record a multiple of 4 KiB) and RAM holds a pool of pinned expert buffers that
is filled from the files by O_DIRECT reads on a thread pool. Reading an expert that is not in the pool is a "miss" of the host tier.

    GPU slots (per layer)  <-  pinned RAM pool (one, shared by all layers, LFRU)  <-  expert files on NVMe

Loading: the checkpoint loader writes into file-backed (mmap) tensors, so RAM use during load is bounded by the kernel's write-back, not
by the model size. ``finalize`` flushes the pages and drops them from the page cache; later reads go straight to the drives.

Flags (OffloadConfig; each falls back to the environment variable named in brackets when the flag is not given):
    --moe-expert-store-dirs      [VLLM_MOE_STORE_DIRS] comma separated directories for the expert files, used round robin (put them on different drives)
    --moe-expert-store-ram-gib   [VLLM_MOE_STORE_RAM_GIB] size of the pinned pool; 0 or unset picks 40% of the memory available to the process
    --moe-expert-store-threads   [VLLM_MOE_STORE_THREADS] reader threads (default 24)
    --moe-expert-store-tag       [VLLM_MOE_STORE_TAG] if set, the files are persistent and named by this tag (one tag per model and revision): a later run with the same
                             tag finds them complete (marker file written after a layer's files were flushed) and skips writing the experts
                             while loading, which is most of the load time. Without a tag the files are per process and are not reused.
"""

from __future__ import annotations

import concurrent.futures as cf
import math
import mmap
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DIRS: list[str] = []
_RAM_GIB = 0.0  # 0: auto
_THREADS = 24
_TAG = ""
_RANKS = 1  # processes on this node that share the host RAM (TP x PP)
_LAYERS = 0  # estimated MoE layers on this rank, for the start-up pool check
_TOPK = 0
_AVAIL = 0  # memory available when the store was configured, before any pool exists
_first_recs: list[int] = []
_RANK = ""  # parallel rank, in the file names: every rank of a model holds a different slice and needs its own files
_AUTO_FRACTION = 0.4
_ALIGN = 4096

_files: dict[int, "FileTensor"] = {}  # data_ptr of the tensor -> its file
_counter = 0
_uid = 0
_pool: "HostPool | None" = None


def configure(dirs: str = "", ram_gib: float = 0.0, threads: int = 0, tag: str = "", rank: str = "",
              ranks: int = 1, layers: int = 0, top_k: int = 0) -> None:
    """Apply the offload config (a flag that is not given falls back to its environment variable). Called before any expert tensor is allocated."""
    global _DIRS, _RAM_GIB, _THREADS, _TAG, _RANK, _RANKS, _LAYERS, _TOPK, _AVAIL
    env = os.environ.get
    _DIRS = [d.strip() for d in (dirs or env("VLLM_MOE_STORE_DIRS", "")).split(",") if d.strip()]
    _RAM_GIB = ram_gib or float(env("VLLM_MOE_STORE_RAM_GIB", "0") or 0)
    _THREADS = threads or int(env("VLLM_MOE_STORE_THREADS", "24") or 24)
    _TAG = tag or env("VLLM_MOE_STORE_TAG", "")
    _RANKS, _LAYERS, _TOPK = max(ranks, 1), layers, top_k
    _RANK = rank if _RANKS > 1 else ""  # one process: keep the plain file names, so files from earlier runs and backups still match
    if _DIRS and not _AVAIL:
        _AVAIL = _available_bytes()  # once, before any rank has allocated its pool


def enabled() -> bool:
    return bool(_DIRS)


def _pool_bytes() -> int:
    """Pinned pool size: the flag, else 40% of the memory available at start-up shared between the ranks on this node."""
    if _RAM_GIB > 0:
        return int(_RAM_GIB * 2**30)
    return int(_AVAIL * _AUTO_FRACTION / _RANKS) if _AVAIL else 8 * 2**30


def _early_check(rec13: int, rec2: int) -> None:
    """Called when the first layer's two tensors exist: fail before loading if the pool cannot hold one token's experts."""
    if not (_LAYERS and _TOPK):
        return
    slot = _round_up(rec13) + _round_up(rec2)
    have, need = _pool_bytes() // slot, _LAYERS * _TOPK
    if need > have:
        raise RuntimeError(
            f"expert store: the RAM pool would hold {have} experts ({have * slot / 2**30:.1f} GiB) but one token needs about {need} "
            f"({_LAYERS} MoE layers x top-k {_TOPK}, {need * slot / 2**30:.1f} GiB). Raise --moe-expert-store-ram-gib to at least "
            f"{math.ceil(need * slot / 2**30 * 1.5)} (one token's working set plus headroom){'' if _RAM_GIB else ' or free memory: the size was chosen automatically'}."
        )


def _available_bytes() -> int:
    """Memory this process may still use: MemAvailable, capped by the cgroup limit (a pod) minus what the cgroup already uses."""
    avail = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    for lim, cur in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                     ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            with open(lim) as f:
                v = f.read().strip()
            if v.isdigit() and int(v) < 2**60:
                with open(cur) as f:
                    left = int(v) - int(f.read().strip())
                avail = min(avail, left) if avail else left
            break
        except OSError:
            continue
    return avail


def _round_up(n: int, a: int = _ALIGN) -> int:
    return (n + a - 1) // a * a


class FileTensor:
    """A tensor backed by a file: ``[num_experts, ...]``, expert ``e`` at byte ``e * rec``."""

    def __init__(self, path: str, shape: tuple[int, ...], dtype: torch.dtype):
        self.path = path
        self.shape = tuple(shape)
        self.dtype = dtype
        self.rec = math.prod(shape[1:]) * torch.empty((), dtype=dtype).element_size()
        self.nbytes = shape[0] * self.rec
        self.complete = False  # True: the file already holds this layer's experts (persistent mode, marker present, size matches)
        if _TAG and os.path.exists(path + ".ok") and os.path.exists(path) and os.path.getsize(path) == self.nbytes:
            fd = os.open(path, os.O_RDWR)
            self.complete = True
        else:
            if _TAG and os.path.exists(path + ".ok"):
                os.remove(path + ".ok")  # stale marker: the file is gone or has another size
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(fd, self.nbytes)
        self.mm = mmap.mmap(fd, self.nbytes)
        os.close(fd)
        self.tensor = torch.frombuffer(self.mm, dtype=dtype).view(self.shape)
        self.fd = -1
        self.direct = False

    def finalize(self) -> None:
        """After loading: write the pages out, drop them from the page cache, open for direct reads."""
        if self.fd >= 0:
            return
        if not self.complete:
            self.mm.flush()
        try:
            self.mm.madvise(mmap.MADV_DONTNEED)
        except Exception:  # not fatal: the pages just stay mapped
            pass
        fd = os.open(self.path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
        flags = os.O_RDONLY
        self.direct = self.rec % _ALIGN == 0 and hasattr(os, "O_DIRECT")
        if self.direct:
            flags |= os.O_DIRECT
        self.fd = os.open(self.path, flags)
        if _TAG and not self.complete:
            with open(self.path + ".ok", "w") as f:  # written last: a crashed load leaves no marker
                f.write(f"{self.nbytes}\n")
            self.complete = True


def alloc(shape: tuple[int, ...], dtype: torch.dtype, name: str) -> torch.Tensor:
    """Allocate an expert weight tensor in a file (round robin over the store directories)."""
    global _counter
    d = _DIRS[_counter % len(_DIRS)]
    _counter += 1
    os.makedirs(d, exist_ok=True)
    r = f"-{_RANK}" if _RANK else ""
    stem = f"{_TAG}{r}-{_counter}-{name}" if _TAG else f"{os.getpid()}-{_counter}-{name}"
    ft = FileTensor(os.path.join(d, f"{stem}.bin"), shape, dtype)
    _files[ft.tensor.data_ptr()] = ft
    if len(_first_recs) < 2:
        _first_recs.append(ft.rec)
        if len(_first_recs) == 2:
            _early_check(*_first_recs)
    return ft.tensor


def _fp8_mode() -> bool:
    return os.environ.get("VLLM_MOE_CACHE_LINK_FP8", "0") == "1"


def _int8_mode() -> bool:
    """int8-resident slots: on by default; VLLM_MOE_CACHE_INT8=0 turns them off. Asking for the fp8 link
    (VLLM_MOE_CACHE_LINK_FP8=1) without setting INT8 selects fp8 instead."""
    v = os.environ.get("VLLM_MOE_CACHE_INT8")
    if v is not None:
        return v == "1"
    return os.environ.get("VLLM_MOE_CACHE_LINK_FP8", "0") != "1"


def _int8_copy(ft: "FileTensor") -> tuple["FileTensor", torch.Tensor]:
    """int8 (symmetric, per-output-row scale) twin of a bf16/fp16 expert file; scales [E, R] in the weight dtype on the GPU.

    The GPU slots hold int8 directly and the kernel runs its int8 weight-only path, so reads, PCIe copies and VRAM all
    halve and nothing is dequantized. Persistent with the tag like the original (about 0.9% relative weight error).
    """
    path = ft.path[:-4] + "-i8.bin"
    fq = FileTensor(path, tuple(ft.shape), torch.int8)
    spath = path + ".scale"
    if fq.complete and os.path.exists(spath):
        sc = torch.load(spath)
    else:
        fq.complete = False
        E, R, C = ft.shape
        sc = torch.empty((E, R), dtype=ft.dtype)
        dev = torch.device("cuda")
        for e in range(E):
            x = ft.tensor[e].to(dev, torch.float32)
            sce = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-12).to(ft.dtype)
            q = torch.clamp(torch.round(x / sce.float()[:, None]), -127, 127).to(torch.int8)
            fq.tensor[e].copy_(q.cpu())
            sc[e] = sce.cpu()
        torch.save(sc, spath)
    return fq, sc.to("cuda")


def _quantized_copy(ft: "FileTensor") -> tuple["FileTensor", torch.Tensor]:
    """fp8 (e4m3, per-row scale) twin of a bf16/fp16 expert file, and its scales on the GPU.

    The twin is half the size, so the host pool holds twice the experts and each read or PCIe copy moves
    half the bytes. It is built once from the full-precision file (persistent with the tag, like the original) and the
    scales sit next to it. Lossy (about 2.6% relative weight error).
    """
    path = ft.path[:-4] + "-q.bin"
    qshape = tuple(ft.shape)
    fq = FileTensor(path, qshape, torch.float8_e4m3fn)
    spath = path + ".scale"
    if fq.complete and os.path.exists(spath):
        sc = torch.load(spath)
    else:
        fq.complete = False
        E, R, C = qshape
        sc = torch.empty((E, R, 1), dtype=ft.dtype)
        dev = torch.device("cuda")
        for e in range(E):
            x = ft.tensor[e].to(dev, torch.float32)
            sce = (x.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-12).to(ft.dtype)
            fq.tensor[e].copy_(torch.clamp(x / sce.float(), -448.0, 448.0).to(torch.float8_e4m3fn).cpu())
            sc[e] = sce.cpu()
        torch.save(sc, spath)
    return fq, sc.to("cuda")


class _Entry:
    __slots__ = ("slot", "freq", "last", "fut", "ev")

    def __init__(self, slot: int):
        self.slot = slot
        self.freq = 0
        self.last = 0
        self.fut: cf.Future | None = None
        self.ev: torch.cuda.Event | None = None  # recorded after the copy to the GPU that reads this buffer


class HostPool:
    """Pinned expert buffers shared by every layer, filled from the expert files, evicted by LFRU."""

    def __init__(self, slot_bytes: int):
        self.slot_bytes = slot_bytes
        pool_bytes = _pool_bytes()
        if _RAM_GIB <= 0:
            logger.info("Expert store: --moe-expert-store-ram-gib not set, using %.1f GiB (%d%% of the %.1f GiB available at start, shared by %d rank(s))",
                        pool_bytes / 2**30, int(_AUTO_FRACTION * 100), _AVAIL / 2**30, _RANKS)
        self.n = max(pool_bytes // slot_bytes, 8)
        self.need = 0  # buffers one token needs: layers x top-k (grows as layers register)
        self.buf = torch.empty(self.n * slot_bytes, dtype=torch.uint8, pin_memory=True)
        assert self.buf.data_ptr() % _ALIGN == 0, "pinned pool is not 4 KiB aligned"
        self.np = self.buf.numpy()
        self.ex = cf.ThreadPoolExecutor(_THREADS, thread_name_prefix="moe-store")
        self.map: dict[tuple[int, int], _Entry] = {}
        self.owner: dict[int, tuple[int, int]] = {}
        self.free = list(range(self.n))
        self.clock = 0
        self.hits = 0  # demanded expert was in the pool
        self.misses = 0  # demanded expert had to be read (or was already being read for a promotion)
        self.promoted = 0  # reads started ahead of demand
        self.promoted_used = 0
        self.bytes_read = 0
        self._promo: set[tuple[int, int]] = set()
        logger.info(
            "Expert store: %d pinned buffers of %.1f MiB (%.1f GiB), %d reader threads, dirs %s",
            self.n, slot_bytes / 2**20, self.n * slot_bytes / 2**30, _THREADS, _DIRS,
        )

    def _read(self, st: "ExpertStore", e: int, slot: int) -> None:
        base = slot * self.slot_bytes
        for ft, off in ((st.f13, 0), (st.f2, st.pad13)):
            mv = memoryview(self.np[base + off : base + off + ft.rec])
            pos, want = e * ft.rec, ft.rec
            got = 0
            while got < want:
                n = os.preadv(ft.fd, [mv[got:]], pos + got)
                if n <= 0:
                    raise OSError(f"short read from {ft.path} at {pos + got}")
                got += n
        self.bytes_read += st.f13.rec + st.f2.rec

    def _take(self) -> int:
        if self.free:
            return self.free.pop()
        best, bs = None, float("inf")
        for k, ent in self.map.items():
            if (ent.fut is not None and not ent.fut.done()) or (ent.ev is not None and not ent.ev.query()):
                continue
            sc = ent.freq / (self.clock - ent.last + 1)
            if sc < bs:
                best, bs = k, sc
        if best is None:  # everything busy: wait for the least recently used
            best = min(self.map, key=lambda k: self.map[k].last)
            ent = self.map[best]
            if ent.fut is not None:
                ent.fut.result()
            if ent.ev is not None:
                ent.ev.synchronize()
        ent = self.map.pop(best)
        self._promo.discard(best)
        self.owner.pop(ent.slot, None)
        return ent.slot

    def acquire(self, st: "ExpertStore", e: int, wait: bool = True, kind: str = "get") -> _Entry:
        """kind: "promo" (read ahead of demand), "demand" (the GPU needs it now; start the read, count hit or miss), "get" (collect it)."""
        key = (st.uid, e)
        ent = self.map.get(key)
        if ent is None:
            ent = _Entry(self._take())
            ent.fut = self.ex.submit(self._read, st, e, ent.slot)
            self.map[key] = ent
            self.owner[ent.slot] = key
            if kind == "promo":
                self.promoted += 1
                self._promo.add(key)
            elif kind == "demand":
                self.misses += 1
        elif kind == "demand":
            self.hits += 1
            if key in self._promo:
                self._promo.discard(key)
                self.promoted_used += 1
        self.clock += 1
        if kind != "promo":
            ent.freq += 1
        ent.last = self.clock
        if ent.fut is not None and (wait or ent.fut.done()):
            ent.fut.result()
            ent.fut = None
        return ent

    def stats(self) -> str:
        tot = self.hits + self.misses
        return (
            f"host pool: {self.hits} hits, {self.misses} reads ({100.0 * self.hits / max(tot, 1):.1f}% hit rate), "
            f"{self.promoted} promoted ({self.promoted_used} used), {self.bytes_read / 2**30:.1f} GiB read"
        )


def pool() -> "HostPool | None":
    return _pool


class ExpertStore:
    """The expert files of one layer, and how to get one expert into a pinned buffer."""

    def __init__(self, f13: FileTensor, f2: FileTensor, top_k: int = 0):
        global _pool, _uid
        self.sc13: torch.Tensor | None = None  # fp8 mode: row scales of the fp8 twin files, on the GPU
        self.sc2: torch.Tensor | None = None
        self.i8 = False  # the twin files are int8 (VLLM_MOE_CACHE_INT8): slots take them as they are
        if (_fp8_mode() or _int8_mode()) and f13.dtype in (torch.bfloat16, torch.float16):
            orig13, orig2 = f13, f2
            self.i8 = _int8_mode()
            conv = _int8_copy if self.i8 else _quantized_copy
            f13, self.sc13 = conv(orig13)
            f2, self.sc2 = conv(orig2)
            orig13.finalize()  # the full-precision files are only read to build the twins
            orig2.finalize()
        self.f13, self.f2 = f13, f2
        self.pad13 = _round_up(f13.rec)
        slot_bytes = self.pad13 + _round_up(f2.rec)
        _uid += 1
        self.uid = _uid
        if _pool is None:
            _pool = HostPool(slot_bytes)
        elif _pool.slot_bytes != slot_bytes:
            raise RuntimeError("expert store: layers with different expert sizes are not supported yet")
        self.pool = _pool
        # One token touches top_k experts in every layer; a pool smaller than that cannot even serve a single token without
        # evicting experts it still needs, so refuse to start instead of running at a fraction of the speed.
        _pool.need += top_k
        if _pool.need > _pool.n:
            raise RuntimeError(
                f"expert store: the RAM pool holds {_pool.n} experts ({_pool.n * slot_bytes / 2**30:.1f} GiB) but one token needs "
                f"{_pool.need} so far ({self.uid} layers x top-k {top_k}, {_pool.need * slot_bytes / 2**30:.1f} GiB). "
                f"Raise --moe-expert-store-ram-gib to at least {math.ceil(_pool.need * slot_bytes / 2**30 * 1.5)} (one token's working set plus headroom)."
            )
        f13.finalize()
        f2.finalize()

    def prefetch(self, ids: list[int], demand: bool = False) -> None:
        """Start reading these experts into the pool (no wait). demand=True: the GPU is about to need them (counted as pool hits or reads)."""
        for e in ids:
            self.pool.acquire(self, e, wait=False, kind="demand" if demand else "promo")

    def get(self, e: int) -> tuple[_Entry, torch.Tensor, torch.Tensor]:
        """The pinned buffers holding expert ``e`` (waits for the read)."""
        ent = self.pool.acquire(self, e, wait=True, kind="get")
        base = ent.slot * self.pool.slot_bytes
        b = self.pool.buf
        w13 = b[base : base + self.f13.rec].view(self.f13.dtype).view(self.f13.shape[1:])
        w2 = b[base + self.pad13 : base + self.pad13 + self.f2.rec].view(self.f2.dtype).view(self.f2.shape[1:])
        return ent, w13, w2


def is_file_backed(t: torch.Tensor) -> bool:
    """True for a tensor made by ``alloc``: loaders must leave it where it is (not move it to the GPU or re-pin it)."""
    return t.numel() > 0 and t.data_ptr() in _files


def is_complete(t: torch.Tensor) -> bool:
    """True if ``t`` is a file-backed expert tensor whose file already holds valid data (persistent mode): the loader may skip writing it."""
    ft = _files.get(t.data_ptr()) if t.numel() > 0 else None
    return ft is not None and ft.complete


def make_store(w13: torch.Tensor, w2: torch.Tensor, top_k: int = 0) -> ExpertStore | None:
    """An ExpertStore if both tensors were allocated by ``alloc``, else None."""
    a, b = _files.get(w13.data_ptr()), _files.get(w2.data_ptr())
    if a is None or b is None:
        return None
    return ExpertStore(a, b, top_k)
