# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_STATS_LOG_INTERVAL = 1000

# --moe-expert-cache-prefetch: one side stream per device carries every expert copy, and the
# providers of a process are chained in layer order so a layer can prefetch for the next one.
_COPY_STREAMS: dict = {}
_CHAIN: list = []


def register_pregate_gate(runner, gate) -> None:
    """Let the expert cache see a layer's router, for the pre-gating predictor (a no-op for anything but a runner with routed experts)."""
    routed = getattr(runner, "routed_experts", None)
    if routed is not None:
        routed._pregate_gate = gate

# Routing trace for offline predictor evaluation (VLLM_MOE_TRACE=<file>, off by default): single-token decode steps only, with the
# MoE input and the routed experts of every layer, capped at VLLM_MOE_TRACE_STEPS steps per layer.
import os as _tos
_TRACE_PATH = _tos.environ.get("VLLM_MOE_TRACE", "")
_TRACE_STEPS = int(_tos.environ.get("VLLM_MOE_TRACE_STEPS", "300"))
_TRACE_FH = None


def _copy_stream_for(device: torch.device):
    key = (device.type, device.index)
    stream = _COPY_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _COPY_STREAMS[key] = stream
    return stream


_FP8_MAX = 448.0
_LQ_STAGE: dict = {}  # shared (fp8 staging, bf16 scratch) pairs for link compression, per (device, shape, dtype)


def _quantize_rows_fp8(w: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row (output channel) fp8 quantization of an ``[E, R, C]`` expert tensor.

    Returns a pinned host fp8 tensor and the row scales, ``[E, R, 1]`` in the
    weight dtype, resident on ``device``. Scales are rounded to the weight dtype
    before quantizing so the dequantize multiply is exactly what was divided by.
    """
    E, R, C = w.shape
    q = torch.empty((E, R, C), dtype=torch.float8_e4m3fn, device="cpu", pin_memory=True)
    sc = torch.empty((E, R, 1), dtype=w.dtype, device=device)
    for e in range(E):
        x = w[e].to(device=device, dtype=torch.float32)
        s = (x.abs().amax(dim=1, keepdim=True) / _FP8_MAX).clamp_min(1e-12).to(w.dtype)
        q[e].copy_(torch.clamp(x / s.float(), -_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn))
        sc[e] = s
    return q, sc


def _quantize_rows_int8(w: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row (output channel) symmetric int8 quantization of an ``[E, R, C]`` expert tensor.

    Returns a pinned host int8 tensor and ``[E, R]`` scales in the weight dtype on ``device``. The scale is rounded to
    the weight dtype before quantizing, so the kernel's multiply by it is exactly what was divided by.
    """
    E, R, C = w.shape
    q = torch.empty((E, R, C), dtype=torch.int8, device="cpu", pin_memory=True)
    sc = torch.empty((E, R), dtype=w.dtype, device=device)
    for e in range(E):
        x = w[e].to(device=device, dtype=torch.float32)
        s = (x.abs().amax(dim=1) / 127.0).clamp_min(1e-12).to(w.dtype)
        q[e].copy_(torch.clamp((x / s.float()[:, None]).round(), -127, 127).to(torch.int8))
        sc[e] = s
    return q, sc


def _pinned_cpu_copy(src: torch.Tensor) -> torch.Tensor:
    """Pinned CPU copy of *src* with exactly one cross-device transfer.

    ``src.cpu().pin_memory()`` stages GPU tensors through pageable memory,
    copying twice; copying straight into a pinned allocation halves init
    time and transient host RAM for multi-GB expert tensors.
    """
    if src.device.type == "cpu":
        return src if src.is_pinned() else src.pin_memory()
    dst = torch.empty_like(src, device="cpu", pin_memory=True)
    dst.copy_(src)
    return dst


# How a forward too wide for the cache is broken up.
#   "token"  -- split the rows; every token's full sum still happens inside one
#               kernel call, so output matches the uncached path exactly. Costs
#               one launch per chunk, which approaches one per token as
#               capacity approaches top_k.
#   "expert" -- split the experts; one launch per ceil(experts/capacity)
#               regardless of batch size, and each expert is fetched at most
#               once per forward. Each group's partial sum is rounded to the
#               model dtype before being accumulated, so results differ from
#               the uncached path at rounding level.
MoECacheSplit = Literal["token", "expert"]

# Every row: what the expert split passes, since it never cuts the batch.
_ALL_ROWS = slice(None)
_CPU_PROF = [0.0] * 8
import threading as _threading_mod
_CPU_TLS = _threading_mod.local()


@dataclass
class ExpertWeightResult:
    """GPU-resident expert weights ready for kernel consumption.

    ``expert_map`` follows the expert-parallel convention the kernels already
    understand: global expert id to buffer slot, or -1 for experts that are not
    resident. Pairs routed to -1 are dropped during alignment, which is what
    lets one forward be evaluated a group of experts at a time.
    """

    w1: torch.Tensor
    w2: torch.Tensor
    expert_map: torch.Tensor
    w1_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None


class CachedWeightProvider:
    """GPU LRU cache backed by CPU pinned memory.

    Keeps capacity expert weight tensors in a fixed-size GPU scratch
    buffer. All expert weights reside in CPU pinned memory; only the N
    hottest experts are mirrored into the GPU buffer.

    Uses LFRU (frequency-weighted LRU) eviction: score = freq / age.
    This prevents early layers from monopolizing the cache — a known
    problem with pure LRU in sequential MoE execution where early
    layers always appear "recently used."

    prepare() copies any missing experts from CPU to GPU, evicting the
    lowest-scored resident entry when the buffer is full, and returns an
    ExpertWeightResult whose expert_map selects them. Forwards needing more
    experts than fit are handled by run_with_expert_cache(), which splits
    them according to ``split``.
    """

    def __init__(
        self,
        capacity: int,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        split: MoECacheSplit = "token",
        prefetch: bool = False,
        prefetch_max_tokens: int = 16,
        top_k: int = 0,
    ) -> None:
        num_experts = w13_weight.size(0)

        self.capacity = capacity
        self.split: MoECacheSplit = split
        self._num_experts = num_experts
        self.hits = 0
        self.misses = 0
        self._prepare_calls = 0

        if w13_weight.device.type == "cpu":
            cuda_device = torch.accelerator.current_accelerator()
        else:
            cuda_device = w13_weight.device
        from vllm.model_executor.layers.fused_moe import expert_store

        self._store = expert_store.make_store(w13_weight, w2_weight, top_k) if expert_store.enabled() else None
        # Link compression (opt-in, lossy): the host mirror holds fp8 weights with
        # per-row scales, so each miss moves half the bytes over PCIe; the scales stay
        # on the GPU and the slot is dequantized into the usual bf16/fp16 buffer.
        self._lq = (
            _tos.environ.get("VLLM_MOE_CACHE_LINK_FP8", "0") == "1"
            and self._store is None
            and w13_scale is None
            and w13_weight.dtype in (torch.bfloat16, torch.float16)
        )
        # int8-resident slots (opt-in, lossy): host mirror AND GPU slots hold int8 with per-row scales and the kernel
        # runs its int8 w8a16 path directly, so a slot takes half the VRAM (twice the experts in the same budget)
        # and a miss moves half the bytes with no dequantize step.
        self._i8 = (
            _tos.environ.get("VLLM_MOE_CACHE_INT8", "0") == "1"
            and (self._store is None or getattr(self._store, "i8", False))
            and w13_scale is None
            and w13_weight.dtype in (torch.bfloat16, torch.float16)
        )
        if self._i8 and self._store is not None:
            self._lq = False
            self._is13, self._is2 = self._store.sc13, self._store.sc2
            if not getattr(CachedWeightProvider, "_i8_logged", False):
                CachedWeightProvider._i8_logged = True
                logger.info("Expert cache: int8-resident slots active; NVMe tier reads int8 twin files")
        elif self._i8:
            self._lq = False
            self._i13, self._is13 = _quantize_rows_int8(w13_weight, cuda_device)
            self._i2, self._is2 = _quantize_rows_int8(w2_weight, cuda_device)
            if not getattr(CachedWeightProvider, "_i8_logged", False):
                CachedWeightProvider._i8_logged = True
                ref = w13_weight[0].to(cuda_device, torch.float32)
                deq = self._i13[0].to(cuda_device).to(torch.float32) * self._is13[0].float()[:, None]
                logger.info("Expert cache: int8-resident slots active; expert 0 w13 relative error %.4f", ((ref - deq).norm() / ref.norm()).item())
        if self._lq or self._i8 or self._store is not None:  # NVMe tier: no host mirror of the whole layer; experts are read into a shared pinned pool
            self._cpu_w13 = None
            self._cpu_w2 = None
        else:
            self._cpu_w13: torch.Tensor = _pinned_cpu_copy(w13_weight)
            self._cpu_w2: torch.Tensor = _pinned_cpu_copy(w2_weight)

        self._sq = self._store is not None and getattr(self._store, "sc13", None) is not None and not self._i8  # NVMe tier holding fp8 twins
        if self._lq or self._sq:
            if self._lq:
                self._q13, self._s13 = _quantize_rows_fp8(w13_weight, cuda_device)
                self._q2, self._s2 = _quantize_rows_fp8(w2_weight, cuda_device)
            else:
                self._s13, self._s2 = self._store.sc13, self._store.sc2
            for w in (w13_weight, w2_weight):
                key = (str(cuda_device), tuple(w.shape[1:]), w.dtype)
                if key not in _LQ_STAGE:
                    _LQ_STAGE[key] = (
                        torch.empty(w.shape[1:], dtype=torch.float8_e4m3fn, device=cuda_device),
                        torch.empty(w.shape[1:], dtype=w.dtype, device=cuda_device),
                    )
            if self._lq and not getattr(CachedWeightProvider, "_lq_logged", False):
                CachedWeightProvider._lq_logged = True
                ref = w13_weight[0].to(cuda_device, torch.float32)
                deq = self._q13[0].to(cuda_device).to(torch.float32) * self._s13[0].float()
                logger.info(
                    "Expert cache link compression: fp8 host mirror active (%.2f GiB pinned/layer-w13+w2 x layers); "
                    "expert 0 w13 relative error %.4f",
                    (self._q13.numel() + self._q2.numel()) / 2**30,
                    ((ref - deq).norm() / ref.norm()).item(),
                )
            if self._sq and not getattr(CachedWeightProvider, "_sq_logged", False):
                CachedWeightProvider._sq_logged = True
                logger.info("Expert cache: NVMe tier reads fp8 twin files (half the bytes per expert), dequantized on the GPU")
            self._st13 = _LQ_STAGE[(str(cuda_device), tuple(w13_weight.shape[1:]), w13_weight.dtype)]
            self._st2 = _LQ_STAGE[(str(cuda_device), tuple(w2_weight.shape[1:]), w2_weight.dtype)]

        self._buf_w13: torch.Tensor = torch.empty(
            capacity,
            *w13_weight.shape[1:],
            dtype=torch.int8 if self._i8 else w13_weight.dtype,
            device=cuda_device,
        )
        self._buf_w2: torch.Tensor = torch.empty(
            capacity,
            *w2_weight.shape[1:],
            dtype=torch.int8 if self._i8 else w2_weight.dtype,
            device=cuda_device,
        )

        if w13_scale is not None and w2_scale is not None:
            # Pinned for the same reason the weights are: these are copied on
            # every miss, and pageable source memory forces a staging copy.
            self._cpu_w13_scale: torch.Tensor | None = _pinned_cpu_copy(w13_scale)
            self._cpu_w2_scale: torch.Tensor | None = _pinned_cpu_copy(w2_scale)
            self._buf_w13_scale: torch.Tensor | None = torch.empty(
                capacity,
                *w13_scale.shape[1:],
                dtype=w13_scale.dtype,
                device=cuda_device,
            )
            self._buf_w2_scale: torch.Tensor | None = torch.empty(
                capacity,
                *w2_scale.shape[1:],
                dtype=w2_scale.dtype,
                device=cuda_device,
            )
        elif self._i8:
            self._cpu_w13_scale = None
            self._cpu_w2_scale = None
            self._buf_w13_scale = torch.zeros(capacity, w13_weight.shape[1], dtype=w13_weight.dtype, device=cuda_device)
            self._buf_w2_scale = torch.zeros(capacity, w2_weight.shape[1], dtype=w2_weight.dtype, device=cuda_device)
        else:
            self._cpu_w13_scale = None
            self._cpu_w2_scale = None
            self._buf_w13_scale = None
            self._buf_w2_scale = None

        # LFRU state: {expert_id: [slot, freq, last_access_clock]}
        # Eviction score = freq / (clock - last_access + 1). Lower = evict first.
        self._lru: dict[int, list] = {}
        self._clock: int = 0
        self._free_slots: list[int] = list(range(capacity))

        # Expert map handed to the kernel: expert id to slot for the group
        # being evaluated, -1 for everything else. Rebuilt each prepare() --
        # it must expose exactly the requested group, not whatever else
        # happens to still be resident, or experts already summed in an
        # earlier group would be counted twice. Residency itself lives in
        # _lru; this is only the view the kernel gets. Built in a pinned host
        # mirror and uploaded once, rather than a transfer per entry.
        self._mapping: torch.Tensor = torch.full(
            (num_experts,), -1, dtype=torch.int32, device=cuda_device
        )
        self._mapping_host: torch.Tensor = torch.full(
            (num_experts,), -1, dtype=torch.int32
        ).pin_memory()

        # ---- prefetch state (all inert unless prefetch=True) ----
        self._prefetch = prefetch
        self._prefetch_max_tokens = prefetch_max_tokens
        self._copy_stream = None
        self._use_event = None  # recorded on the compute stream after this layer's kernel
        self._mapping_host_np = self._mapping_host.numpy()
        self._cgraph = _tos.environ.get("VLLM_MOE_CACHE_GRAPH", "0") == "1"  # per-layer kernel graphs, decode-sized batches
        self._cgraph_max = int(_tos.environ.get("VLLM_MOE_CACHE_GRAPH_MAX", "8"))
        self._cg: dict = {}
        self._map_event = None  # host-visible: the last mapping upload finished reading _mapping_host
        self._cs_dirty = False  # copies queued on the copy stream the compute stream has not waited for
        self._last_unique: list[int] = []  # experts this layer used on its last call
        self._prefetched: set[int] = set()  # resident because of a prefetch, not used yet
        self._next = None
        # Predictor (VLLM_MOE_PREFETCH_PRED = last (default: issues nothing, only the side stream helps) | cross | freq | pregate; the others issued mostly unused copies in tests; K = VLLM_MOE_PREFETCH_K, 0 = as many as the last call used).
        # cross: co-occurrence of the previous layer's experts with this layer's, learned online from the routing itself.
        # freq: this layer's most used experts that are not resident.  last: the original (always empty in practice).
        import os as _os
        import numpy as _np
        self._np = _np
        self._pred_mode = _os.environ.get("VLLM_MOE_PREFETCH_PRED", "last")
        self._pred_k = int(_os.environ.get("VLLM_MOE_PREFETCH_K", "0"))
        self._cooc = _np.zeros((num_experts, num_experts), dtype=_np.int32)  # [previous layer expert, this layer expert]
        self._marg = _np.zeros(num_experts, dtype=_np.int64)  # how often this layer used each expert
        self._gate = None  # this layer's router (set by routed_experts), used by the previous layer to pre-gate
        self._pg_buf = None
        self._pg_event = None
        self._pg_scores = None  # host scores for the NEXT layer's experts, computed from this layer's input
        self._pred_ctx: list[int] | None = None  # previous layer's experts for the current decode step, set by that layer
        self.pf_issued = 0
        self.pf_used = 0
        if prefetch:
            self._copy_stream = _copy_stream_for(cuda_device)
            if _CHAIN:
                _CHAIN[-1]._next = self
            _CHAIN.append(self)
            self._next = _CHAIN[0]

        # ---- CPU assist (VLLM_MOE_CACHE_CPU=1, with VLLM_MOE_CACHE_INT8=1, RAM tier): a decode-sized call computes the
        # experts that are not resident on the CPU from the pinned int8 mirror, while the GPU runs the resident ones,
        # and starts the copies that would have made them resident in the background (so a miss no longer holds up
        # the layer). The CPU result is uploaded and added to the layer output.
        self._cpu = (
            _tos.environ.get("VLLM_MOE_CACHE_CPU", "0") == "1"
            and self._i8
            and self._store is None
            and w13_weight.dtype == torch.bfloat16
        )
        self._rows_host = None  # the decode-sized routing rows plan_chunks read back
        self.cpu_experts = 0
        self.cpu_calls = 0
        if self._cpu:
            self._cpu_max_tokens = int(_tos.environ.get("VLLM_MOE_CACHE_CPU_MAX_TOKENS", "8"))
            self._cpu_max_experts = int(_tos.environ.get("VLLM_MOE_CACHE_CPU_MAX_EXPERTS", "24"))
            threads = int(_tos.environ.get("VLLM_MOE_CACHE_CPU_THREADS", "16"))
            self._cpu_threads = threads
            hid = w2_weight.shape[1]
            self._cpu_I = w13_weight.shape[1] // 2
            self._is13_cpu = self._is13.cpu()
            self._is2_cpu = self._is2.cpu()
            self._x_pin = torch.empty((self._cpu_max_tokens, w13_weight.shape[2]), dtype=w13_weight.dtype).pin_memory()
            self._w_pin = torch.empty((self._cpu_max_tokens, 64), dtype=torch.float32).pin_memory()
            self._y_pin = torch.empty((self._cpu_max_tokens, hid), dtype=w13_weight.dtype).pin_memory()
            self._y_dev = torch.empty((self._cpu_max_tokens, hid), dtype=w13_weight.dtype, device=cuda_device)
            self._cpu_ev = None
            if self._copy_stream is None:
                self._copy_stream = _copy_stream_for(cuda_device)
            if not getattr(CachedWeightProvider, "_cpu_logged", False):
                CachedWeightProvider._cpu_logged = True
                logger.info("Expert cache: CPU assist active (%d threads, up to %d tokens per call)", threads, self._cpu_max_tokens)

    @property
    def buf_w13(self) -> torch.Tensor:
        return self._buf_w13

    @property
    def buf_w2(self) -> torch.Tensor:
        return self._buf_w2

    @property
    def buf_w13_scale(self) -> torch.Tensor | None:
        return self._buf_w13_scale

    @property
    def buf_w2_scale(self) -> torch.Tensor | None:
        return self._buf_w2_scale

    def invalidate(self, expert_id: int) -> None:
        """Remove *expert_id* from the cache, returning its slot to the free
        list.  No-op if the expert is not currently cached."""
        if expert_id in self._lru:
            entry = self._lru.pop(expert_id)
            self._free_slots.append(entry[0])

    @torch.compiler.disable
    def plan_chunks(self, topk_ids: torch.Tensor) -> list[tuple[slice, list[int]]]:
        """Row ranges whose combined unique expert count fits the cache.

        Routing is per token, so evaluating a subset of rows and concatenating
        the results is equivalent to evaluating the whole batch -- and every
        token's sum still happens in a single kernel call, which is why this
        split reproduces the uncached output exactly.

        Returns a single full-width slice when the batch already fits, which is
        the common case, so callers pay nothing extra for it. Each slice comes
        with the expert ids it needs, computed from host data this method
        already has, so ``prepare()`` need not synchronize again per chunk.

        Args:
            topk_ids: Shape ``[num_tokens, top_k]``, global expert IDs.

        Returns:
            ``(row slice, unique expert ids)`` pairs covering ``topk_ids``.

        Raises:
            RuntimeError: if one token alone routes to more experts than the
                cache can hold, which no amount of splitting can fix.
        """
        num_rows = topk_ids.size(0)
        self._rows_host = None
        if num_rows == 0:
            return [(slice(0, 0), [])]

        # The common case only needs the distinct ids, which the device can
        # reduce far more cheaply than transferring every row.
        if topk_ids.numel() <= 64:
            # Decode-sized: one device-to-host copy of the ids, deduplicated on
            # the host. Skips the device-side sort that unique() launches.
            rows = topk_ids.tolist()
            self._rows_host = rows
            flat = sorted({e for r in rows for e in r})
            if len(flat) <= self.capacity:
                return [(slice(0, num_rows), flat)]
        else:
            unique = topk_ids.unique()
            if unique.numel() <= self.capacity:
                return [(slice(0, num_rows), unique.tolist())]
            rows = topk_ids.tolist()
        chunks: list[tuple[slice, list[int]]] = []
        start = 0
        seen: set[int] = set()
        for i, row in enumerate(rows):
            row_ids = set(row)
            if len(seen | row_ids) > self.capacity:
                if i == start:
                    raise RuntimeError(
                        f"CachedWeightProvider: one token routes to "
                        f"{len(row_ids)} experts but "
                        f"--moe-expert-cache-size={self.capacity}. "
                        f"Set --moe-expert-cache-size >= {len(row_ids)}."
                    )
                chunks.append((slice(start, i), sorted(seen)))
                start = i
                seen = row_ids
            else:
                seen |= row_ids
        chunks.append((slice(start, num_rows), sorted(seen)))
        return chunks

    @torch.compiler.disable
    def plan_expert_groups(self, topk_ids: torch.Tensor) -> list[list[int]]:
        """Split the forward's experts into groups the cache can hold at once.

        A token's output is the weighted sum of its experts' outputs, so the
        sum can be taken a few experts at a time and accumulated: run the
        kernel once per group with an ``expert_map`` that hides the others,
        then add the results. Every (token, expert) pair is still computed
        exactly once, in whichever group owns its expert.

        Cost is ``ceil(experts_used / capacity)`` kernel launches, independent
        of how many tokens are in the batch, and each expert is fetched at most
        once per forward. Splitting the token axis instead costs one launch per
        chunk -- one per token once capacity approaches ``top_k`` -- and
        refetches experts as the cache thrashes.

        Args:
            topk_ids: Shape ``[num_tokens, top_k]``, global expert IDs.

        Returns:
            Groups of global expert ids, each no larger than ``capacity``. A
            single group when everything already fits, which is the common
            case.
        """
        unique = topk_ids.unique().tolist()
        if len(unique) <= self.capacity:
            return [unique]
        return [
            unique[i : i + self.capacity] for i in range(0, len(unique), self.capacity)
        ]

    @torch.compiler.disable
    def _take_slot(self, protect: set[int]) -> int | None:
        """A free slot, else the slot of the lowest-score resident expert outside ``protect``."""
        if self._free_slots:
            return self._free_slots.pop()
        best_key = None
        best_score = float("inf")
        for k, (s, freq, last) in self._lru.items():
            if k in protect:
                continue
            score = freq / (self._clock - last + 1)
            if score < best_score:
                best_score = score
                best_key = k
        if best_key is None:
            return None
        self._prefetched.discard(best_key)
        return self._lru.pop(best_key)[0]

    def _copy_expert(self, slot: int, expert_id: int) -> None:
        if self._store is not None:
            ent, h13, h2 = self._store.get(expert_id)
            if self._i8:
                self._buf_w13[slot].copy_(h13, non_blocking=True)
                self._buf_w2[slot].copy_(h2, non_blocking=True)
                self._buf_w13_scale[slot].copy_(self._is13[expert_id])
                self._buf_w2_scale[slot].copy_(self._is2[expert_id])
            elif self._sq:
                for src, sc, (stage, tmp), buf in (
                    (h13, self._s13, self._st13, self._buf_w13),
                    (h2, self._s2, self._st2, self._buf_w2),
                ):
                    stage.copy_(src, non_blocking=True)
                    tmp.copy_(stage)
                    torch.mul(tmp, sc[expert_id], out=buf[slot])
            else:
                self._buf_w13[slot].copy_(h13, non_blocking=True)
                self._buf_w2[slot].copy_(h2, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()  # the pool buffer may not be reused before these copies finish
            ent.ev = ev
        elif self._i8:
            self._buf_w13[slot].copy_(self._i13[expert_id], non_blocking=True)
            self._buf_w2[slot].copy_(self._i2[expert_id], non_blocking=True)
            self._buf_w13_scale[slot].copy_(self._is13[expert_id])  # device to device: the scales stay on the GPU
            self._buf_w2_scale[slot].copy_(self._is2[expert_id])
        elif self._lq:
            for q, sc, (stage, tmp), buf in (
                (self._q13, self._s13, self._st13, self._buf_w13),
                (self._q2, self._s2, self._st2, self._buf_w2),
            ):
                stage.copy_(q[expert_id], non_blocking=True)
                tmp.copy_(stage)
                torch.mul(tmp, sc[expert_id], out=buf[slot])
        else:
            self._buf_w13[slot].copy_(self._cpu_w13[expert_id], non_blocking=True)
            self._buf_w2[slot].copy_(self._cpu_w2[expert_id], non_blocking=True)
        if self._buf_w13_scale is not None and not self._i8:
            assert self._cpu_w13_scale is not None
            assert self._cpu_w2_scale is not None
            assert self._buf_w2_scale is not None
            self._buf_w13_scale[slot].copy_(
                self._cpu_w13_scale[expert_id], non_blocking=True
            )
            self._buf_w2_scale[slot].copy_(
                self._cpu_w2_scale[expert_id], non_blocking=True
            )

    def trace(self, x: torch.Tensor, topk_ids: torch.Tensor) -> None:
        """Append (layer, step, x, topk_ids) for single-token decode steps; a debugging aid, not for production."""
        global _TRACE_FH
        if x.shape[0] != 1:
            return
        n = getattr(self, "_trace_n", 0)
        if n >= _TRACE_STEPS:
            return
        self._trace_n = n + 1
        import pickle
        if _TRACE_FH is None:
            _TRACE_FH = open(_TRACE_PATH, "ab")
        layer = _CHAIN.index(self) if self in _CHAIN else -1
        pickle.dump(
            (layer, n, x[0].float().cpu().numpy().astype("float16"), topk_ids[0].cpu().numpy().astype("int16")),
            _TRACE_FH,
        )
        _TRACE_FH.flush()

    def mark_used(self) -> None:
        """Record that this layer's kernel has been issued; copies into its slots wait for it."""
        if self._prefetch or self._cpu:
            ev = torch.cuda.Event()
            ev.record()
            self._use_event = ev

    @torch.compiler.disable
    def compute_pregate(self, hidden: torch.Tensor, top_k: int) -> None:
        """Apply the next layer's router to this layer's input: the residual stream changes slowly, so its top-k predicts the next layer's.

        Costs one small matmul and one host copy, which the host needs anyway (routing is read back each layer). Scores are the router
        probabilities of each token's top-k experts, summed over tokens; everything else scores 0.
        """
        nxt = self._next
        self._pg_scores = None
        if (
            nxt is None
            or self is _CHAIN[-1]  # the next layer is layer 0 of the next token: no signal
            or nxt._gate is None
            or hidden.shape[0] > self._prefetch_max_tokens
        ):
            return
        w = nxt._gate.weight
        probs = torch.softmax(torch.nn.functional.linear(hidden.to(w.dtype), w).float(), dim=-1)
        vals, idx = probs.topk(min(top_k, probs.shape[-1]), dim=-1)
        score = torch.zeros_like(probs[0]).scatter_add_(0, idx.reshape(-1), vals.reshape(-1))
        # Enqueued ahead of this layer's routing readback, so the one host wait the cache already does covers it: no extra sync.
        if self._pg_buf is None:
            self._pg_buf = torch.empty(score.shape, dtype=torch.float32, pin_memory=True)
            self._pg_event = torch.cuda.Event()
        self._pg_buf.copy_(score, non_blocking=True)
        self._pg_event.record()
        self._pg_scores = self._pg_buf

    def _predict(self, prev_ids: list[int], scores=None) -> list[int]:
        """Experts this layer is likely to need next that are not resident, best first."""
        np = self._np
        k = self._pred_k or (2 if self._pred_mode == "pregate" else max(len(self._last_unique), 1))
        if self._pred_mode == "pregate":
            if scores is None or self._pred_k < 0:  # K < 0: compute the scores but issue nothing (isolates the predictor's own cost)
                return []
            return [int(e) for e in np.argsort(-scores) if scores[e] > 0 and int(e) not in self._lru][:k]
        if self._pred_mode == "last":
            return [e for e in self._last_unique if e not in self._lru][:k]
        if self._pred_mode == "freq":
            score = self._marg.astype(np.float64)
        else:  # cross
            score = self._cooc[prev_ids].sum(axis=0).astype(np.float64)
            tot = score.sum()
            if tot > 0:
                score = score / tot + 1e-3 * self._marg / max(self._marg.sum(), 1)  # marginal breaks ties
            else:
                score = self._marg.astype(np.float64)
        order = np.argsort(-score)
        out = []
        for e in order:
            if score[e] <= 0:
                break
            e = int(e)
            if e not in self._lru:
                out.append(e)
                if len(out) >= k:
                    break
        return out

    def _prefetch_experts(self, prev_ids: list[int], scores=None) -> None:
        """Queue copies of the experts this layer is predicted to need, while the previous layer computes.

        The prediction uses only host state (the previous layer's routing, already known), so no device sync is added.
        """
        self._pred_ctx = prev_ids
        cs = self._copy_stream
        if cs is None:
            return
        predicted = self._predict(prev_ids, scores)[: self.capacity]
        if not predicted:
            return
        if self._store is not None:  # NVMe tier: bring the predicted experts into the pinned pool; the GPU copy happens on demand
            self._store.prefetch(predicted)
            return
        protect = set(predicted)
        with torch.cuda.stream(cs):
            if self._use_event is not None:
                cs.wait_event(self._use_event)  # the kernel that last read these slots
            for expert_id in predicted:
                slot = self._take_slot(protect)
                if slot is None:
                    break
                self._copy_expert(slot, expert_id)
                self._clock += 1
                self._lru[expert_id] = [slot, 0, self._clock]
                self._prefetched.add(expert_id)
                self.pf_issued += 1
                self._cs_dirty = True

    @torch.compiler.disable
    @torch.compiler.disable
    def run_cpu_assist(self, run, unique_ids, topk_ids, x, topk_weights):
        """Decode-sized call with experts missing: GPU runs the resident ones, the CPU the rest. None = not applicable."""
        miss = [e for e in unique_ids if e >= 0 and e not in self._lru]
        if not miss or len(miss) > self._cpu_max_experts:
            return None
        B = x.shape[0]
        rows = self._rows_host
        if rows is None or len(rows) != B or topk_weights.shape[1] > self._w_pin.shape[1]:
            return None
        import threading as _th
        import time as _t
        t0 = _t.perf_counter()
        if getattr(_CPU_TLS, "n", None) != self._cpu_threads:
            torch.set_num_threads(self._cpu_threads)  # OpenMP's thread count is per calling thread: set it where the matmuls run
            _CPU_TLS.n = self._cpu_threads
            logger.info("CPU assist: %d intra-op threads on thread %s (torch reports %d)", self._cpu_threads, _th.current_thread().name, torch.get_num_threads())
        if self._cpu_ev is not None:
            self._cpu_ev.synchronize()  # the previous upload has read _y_pin
        K = topk_weights.shape[1]
        self._x_pin[:B].copy_(x, non_blocking=True)
        self._w_pin[:B, :K].copy_(topk_weights, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        t1 = _t.perf_counter()
        res = self.prepare(topk_ids, unique_ids, cpu_skip=set(miss))
        t2 = _t.perf_counter()
        if self._cgraph and B <= self._cgraph_max:
            out = self.run_graphed(run, res, x, topk_weights, topk_ids)
        else:
            out = run(res, _ALL_ROWS, True)
        t3 = _t.perf_counter()
        ev.synchronize()  # x and the weights are on the host
        t4 = _t.perf_counter()
        import torch.nn.functional as F

        wnp = self._w_pin[:B].numpy()
        acc = torch.zeros((B, self._y_pin.shape[1]), dtype=torch.float32)
        I = self._cpu_I
        for e in miss:
            toks = [t for t, r in enumerate(rows) for ee in r if ee == e]
            ws = [float(wnp[t, k]) for t, r in enumerate(rows) for k, ee in enumerate(r) if ee == e]
            ti = torch.tensor(toks)
            xe = self._x_pin[ti]
            h = torch._weight_int8pack_mm(xe, self._i13[e], self._is13_cpu[e])
            a = F.silu(h[:, :I]) * h[:, I:]
            y = torch._weight_int8pack_mm(a, self._i2[e], self._is2_cpu[e]).float()
            acc.index_add_(0, ti, y * torch.tensor(ws, dtype=torch.float32)[:, None])
        t5 = _t.perf_counter()
        self._y_pin[:B].copy_(acc.to(self._y_pin.dtype))
        self._y_dev[:B].copy_(self._y_pin[:B], non_blocking=True)
        self._cpu_ev = torch.cuda.Event()
        self._cpu_ev.record()
        out += self._y_dev[:B]
        self.mark_used()
        self.cpu_experts += len(miss)
        self.cpu_calls += 1
        t6 = _t.perf_counter()
        pr = _CPU_PROF
        for i, v in enumerate((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, float(len(miss)))):
            pr[i] += v
        pr[7] += 1
        if pr[7] % 2000 == 0:
            n = pr[7]
            logger.info(
                "CPU assist per call (ms): pre %.3f prepare %.3f gpu-launch %.3f d2h-wait %.3f cpu-compute %.3f upload %.3f; misses/call %.2f",
                *(1e3 * pr[i] / n for i in range(6)), pr[6] / n,
            )
        return out

    def run_graphed(self, run, res, x, topk_weights, topk_ids):
        """Run the expert kernels through a CUDA graph private to this layer.

        The weights buffer and expert map live at fixed addresses and only their
        contents change between steps, so the launch sequence of one decode-sized
        forward can be recorded once per batch size and replayed: the ~0.4 ms of
        host time per layer that launching the Triton kernels costs is replaced
        by three small input copies and one replay. First call at a size runs
        eagerly (compiles, warms); the second records; later calls replay.
        """
        n = x.shape[0]
        st = self._cg.get(n)
        if st is None:
            self._cg[n] = 0
            return run(res, _ALL_ROWS, True)
        if st == 0:
            sx, stw, sti = x.clone(), topk_weights.clone(), topk_ids.clone()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = run(res, _ALL_ROWS, True, (sx, stw, sti))
            self._cg[n] = (g, sx, stw, sti, out)
            g.replay()
            return out
        g, sx, stw, sti, out = st
        sx.copy_(x)
        stw.copy_(topk_weights)
        sti.copy_(topk_ids)
        g.replay()
        return out

    def prepare(
        self,
        topk_ids: torch.Tensor,
        unique_ids: list[int] | None = None,
        cpu_skip: set[int] | None = None,
    ) -> ExpertWeightResult:
        """Make a set of experts resident and return the map selecting them.

        Args:
            topk_ids: Shape ``[num_tokens, top_k]``, global expert IDs. Only
                read when ``unique_ids`` is not supplied.
            unique_ids: The experts to make resident. Both planners already
                know this, and passing it avoids a device synchronization --
                which matters, because a split forward calls this once per
                piece.

        Returns:
            ExpertWeightResult holding the GPU buffers and an ``expert_map``
            exposing exactly these experts, everything else -1.

        Raises:
            RuntimeError: if more experts are requested than the cache holds.
        """
        if unique_ids is None:
            unique_ids = topk_ids.unique().tolist()
        # A negative id means "no expert" (padding or a dummy forward). It has
        # no weights to load; indexing with it would read the last expert (RAM
        # tier) or a negative file offset (NVMe tier).
        if unique_ids and unique_ids[0] < 0:
            unique_ids = [e for e in unique_ids if e >= 0]
        if len(unique_ids) > self.capacity:
            raise RuntimeError(
                f"CachedWeightProvider: {len(unique_ids)} unique experts "
                f"requested but --moe-expert-cache-size={self.capacity}. "
                f"Set --moe-expert-cache-size >= {len(unique_ids)}."
            )

        # Experts requested here must never be evicted to make room for
        # another one in the same call -- their slot would be handed to a
        # different expert while they are still expected to be resident.
        needed = set(unique_ids)

        cs = self._copy_stream
        with torch.cuda.stream(cs) if cs is not None else nullcontext():
            if cs is not None and self._use_event is not None:
                cs.wait_event(self._use_event)  # slots may still be read by the last kernel
            if self._store is not None:
                self._store.prefetch([e for e in unique_ids if e not in self._lru], demand=True)  # reads run in parallel
            for expert_id in unique_ids:
                if expert_id in self._lru:
                    # Cache hit: update frequency and recency
                    self._clock += 1
                    entry = self._lru[expert_id]
                    entry[1] += 1  # freq
                    entry[2] = self._clock  # last access
                    self.hits += 1
                    if expert_id in self._prefetched:
                        self._prefetched.discard(expert_id)
                        self.pf_used += 1
                else:
                    # Cache miss: need to load expert
                    slot = self._take_slot(needed)
                    # len(unique_ids) <= capacity is enforced above, so a slot
                    # outside `needed` exists whenever a miss remains to be served.
                    assert slot is not None
                    self._copy_expert(slot, expert_id)
                    if cs is not None:
                        self._cs_dirty = True
                    self._clock += 1
                    self._lru[expert_id] = [slot, 1, self._clock]
                    self.misses += 1

        if cs is not None and self._cs_dirty and not cpu_skip:
            # GPU-side wait: the host keeps launching while the copies finish. (With cpu_skip the experts being copied
            # are not part of this call's kernel; the next call waits for them.)
            ev = torch.cuda.Event()
            ev.record(cs)
            torch.cuda.current_stream().wait_event(ev)
            self._cs_dirty = False

        self._prepare_calls += 1
        if self._prepare_calls % _STATS_LOG_INTERVAL == 0:
            total = self.hits + self.misses
            if total > 0:
                logger.debug(
                    "Expert cache: %d hits, %d misses (%.1f%% hit rate)",
                    self.hits,
                    self.misses,
                    100.0 * self.hits / total,
                )
        if self._prefetch and _CHAIN and self is _CHAIN[0] and self._prepare_calls % 500 == 0:
            h = sum(p.hits for p in _CHAIN)
            m = sum(p.misses for p in _CHAIN)
            logger.info(
                "Expert cache (all layers): %d hits, %d misses (%.1f%% hit rate); prefetch issued %d, used %d",
                h, m, 100.0 * h / max(h + m, 1),
                sum(p.pf_issued for p in _CHAIN), sum(p.pf_used for p in _CHAIN),
            )
            if self._store is not None:
                logger.info("Expert store: %s", self._store.pool.stats())

        # Expose exactly this group. The upload below is asynchronous, so the
        # pinned host mirror may still be read by the previous group's copy:
        # wait on that copy's event before rewriting it.
        if self._map_event is not None:
            self._map_event.synchronize()
        mh = self._mapping_host_np
        mh.fill(-1)  # numpy view of the pinned mirror: a torch setitem per expert costs ~10 us of host time each
        lru = self._lru
        for expert_id in unique_ids:
            if cpu_skip and expert_id in cpu_skip:
                continue  # computed on the CPU this call; resident from the next one
            mh[expert_id] = lru[expert_id][0]
        # Upload without blocking the host, with or without prefetch: a
        # synchronous copy stalls the stream once per layer per step. The
        # event orders the next rewrite of the pinned mirror after this read.
        self._mapping.copy_(self._mapping_host, non_blocking=True)
        if self._map_event is None:
            self._map_event = torch.cuda.Event()
        self._map_event.record()  # re-recorded in place; the next rewrite synchronized on the previous record

        if self._prefetch:
            np = self._np
            self._marg[unique_ids] += 1
            if self._pred_ctx is not None:  # learn: previous layer's experts -> this layer's, on decode steps only
                self._cooc[np.ix_(self._pred_ctx, unique_ids)] += 1
                self._pred_ctx = None
        self._last_unique = list(unique_ids)
        if (
            cs is not None
            and self._next is not None
            and topk_ids.shape[0] <= self._prefetch_max_tokens
        ):
            pg = None
            if self._pg_scores is not None:
                self._pg_event.synchronize()  # already complete: the routing readback above waited behind it
                pg = self._pg_scores.numpy()
            self._next._prefetch_experts(self._last_unique, pg)

        return ExpertWeightResult(
            w1=self._buf_w13,
            w2=self._buf_w2,
            expert_map=self._mapping,
            w1_scale=self._buf_w13_scale,
            w2_scale=self._buf_w2_scale,
        )


def run_with_expert_cache(
    provider: CachedWeightProvider,
    topk_ids: torch.Tensor,
    run: Callable[[ExpertWeightResult, slice, bool], torch.Tensor],
    hidden: torch.Tensor | None = None,
    graph_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate a MoE forward through the expert cache.

    ``run`` receives the resident weights with the ``expert_map`` selecting
    them, the rows it should evaluate, and whether it should include work that
    belongs to the forward as a whole rather than to this call -- shared
    experts, most importantly. It sees the original ``topk_ids``; the map is
    what restricts each call to the resident experts.

    The two splits differ only in what is cut. ``"token"`` cuts rows and
    concatenates, so each token's sum stays inside one kernel call and the
    result matches the uncached path exactly. ``"expert"`` cuts the expert set
    and sums, which costs far fewer launches when capacity is small but rounds
    each group's partial sum to the model dtype.

    When everything fits -- the common case for both splits -- ``run`` is
    called exactly once and its result returned untouched.
    """
    if _TRACE_PATH and hidden is not None:
        provider.trace(hidden, topk_ids)
    if provider._prefetch and provider._pred_mode == "pregate" and hidden is not None:
        provider.compute_pregate(hidden, topk_ids.shape[1])
    raw_run = run
    if provider._prefetch:
        inner = run

        def run(res, rows, include_shared, _inner=inner):  # noqa: F811
            out = _inner(res, rows, include_shared)
            provider.mark_used()  # copies into this layer's slots now wait for this kernel
            return out

    if provider.split == "expert":
        groups = provider.plan_expert_groups(topk_ids)
        if len(groups) == 1:
            return run(provider.prepare(topk_ids, groups[0]), _ALL_ROWS, True)

        # Accumulate in fp32. It does not recover what each group already lost
        # rounding to the model dtype, but it keeps the sum from losing more.
        accumulator: torch.Tensor | None = None
        out_dtype: torch.dtype | None = None
        for i, expert_ids in enumerate(groups):
            part = run(provider.prepare(topk_ids, expert_ids), _ALL_ROWS, i == 0)
            if accumulator is None:
                accumulator, out_dtype = part.float(), part.dtype
            else:
                accumulator += part.float()
        assert accumulator is not None and out_dtype is not None
        return accumulator.to(out_dtype)

    plan = provider.plan_chunks(topk_ids)
    if len(plan) == 1:
        rows, unique_ids = plan[0]
        if provider._cpu and graph_inputs is not None and topk_ids.shape[0] <= provider._cpu_max_tokens:
            out = provider.run_cpu_assist(raw_run, unique_ids, topk_ids, graph_inputs[0], graph_inputs[1])
            if out is not None:
                return out
        res = provider.prepare(topk_ids, unique_ids)
        if provider._cgraph and graph_inputs is not None and topk_ids.shape[0] <= provider._cgraph_max:
            out = provider.run_graphed(raw_run, res, graph_inputs[0], graph_inputs[1], topk_ids)
            if provider._prefetch:
                provider.mark_used()  # recorded after the replay, never inside the capture
            return out
        return run(res, rows, True)
    return torch.cat(
        [
            run(provider.prepare(topk_ids[rows], unique_ids), rows, True)
            for rows, unique_ids in plan
        ],
        dim=0,
    )
