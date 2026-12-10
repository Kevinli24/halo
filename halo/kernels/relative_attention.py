"""Inkling 2's attention as fused Triton kernels: causal attention with a learned bias over the last ``extent``
distances, grouped key/value heads, and per-query key bounds (``first[q] <= k <= q``: the document start or the
sliding window's edge) under a key padding mask. Nothing ``[q_len, kv_len]`` is built. The forward returns the output
and the natural-log ``logsumexp``, so the caller applies the sinks."""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634

# Head widths the kernels take: one ``tl.arange`` spans the head.
RELATIVE_ATTENTION_HEAD_DIMS = (64, 128)


# Per kernel: ``BM`` queries and ``BN`` keys per tile, warps and pipeline stages. On an H200 (SM 9.0), swept over
# 64/128 queries, 32/64/128 keys, 4/8 warps and 2/3 stages at 8,192 tokens, 8 KV heads of 128 and extent 1024: one call
# forward and backward takes 19.6 ms against 23.0 at 64x64 tiles on two stages, with 48 query heads.
_HOPPER = {
    "fwd": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 3},
    "dkdv": {"BM": 64, "BN": 32, "num_warps": 4, "num_stages": 3},
    "dq": {"BM": 64, "BN": 32, "num_warps": 4, "num_stages": 3},
}
# Every other GPU: tiles that fit SM 12.0's 99 KiB of shared memory per block.
_DEFAULT = {
    "fwd": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 2},
    "dkdv": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 2},
    "dq": {"BM": 64, "BN": 64, "num_warps": 4, "num_stages": 2},
}


# Queries per program of the kernel that reads ``rowsum(dO * O)``.
_DELTA_ROWS = 64
_QUERY_STOPS_ATTR = "_relative_attention_query_stops"

# Triton compiles one more binary where an integer argument is 1 or a multiple of 16, and loads a row as whole
# vectors only where it knows the row starts at such a multiple. The batch, head and row strides of the bias and
# the sinks, whose layout is the caller's and whose entries are read apart, and the query stops' stride key none.
# The length and the bounds' stride keep the key, so the warm-up launches a length of each kind; a head-wide
# tensor's strides are multiples of the head width at every length, and the bias's last one is always 1.
_UNKEYED = ["sqstop_b"] + [f"s{tensor}{dimension}" for tensor in ("r", "s", "ds", "dr") for dimension in "bhm"]


@functools.cache
def _launches(device_index: int) -> dict[str, dict]:
    return _HOPPER if torch.cuda.get_device_capability(device_index) == (9, 0) else _DEFAULT


@triton.jit
def _scores(q, k, rel_rows, stride_re, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, BAND: tl.constexpr):
    """A ``[BM, BN]`` tile's scores in log2 units, masked keys at ``-inf``; the bias is read only on a tile within
    ``E`` distances of its diagonal (``BAND``)."""
    s = tl.dot(q, tl.trans(k)) * qk_scale
    d = offs_m[:, None] - offs_n[None, :]
    mask = (d >= 0) & (offs_n[None, :] >= first_q[:, None]) & (valid_n[None, :] > 0) & (offs_n[None, :] < L)
    if BAND:
        distance = tl.minimum(tl.maximum(d, 0), E - 1)
        bias = tl.load(rel_rows[:, None] + distance * stride_re, mask=mask & (d < E), other=0.0)
        s += bias.to(tl.float32) * 1.4426950408889634
    return tl.where(mask, s, float("-inf")), mask, d


@triton.jit(do_not_specialize=_UNKEYED)
def _fwd(
    Q, K, V, REL, FIRST, VALID, OUT, LSE, SINK,
    sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, srb, srh, srm, sre, sob, soh, som, sfb, svalb, ssb, ssh, ssm,
    H, KVH, L, E, qk_scale,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, HAS_SINK: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    kvh = h // (H // KVH)
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_live = offs_m < L
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=row_live[:, None], other=0.0)
    first_q = tl.load(FIRST + b * sfb + offs_m, mask=row_live, other=L)
    rel_rows = REL + b * srb + h * srh + offs_m * srm
    # ``first`` is nondecreasing along a row, so the block's first query reaches the earliest key.
    k_lo = tl.load(FIRST + b * sfb + start_m * BM)
    k_hi = tl.minimum((start_m + 1) * BM, L)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for start_n in range((k_lo // BN) * BN, k_hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        col_live = offs_n < L
        k = tl.load(
            K + b * skb + kvh * skh + offs_n[:, None] * skn + offs_d[None, :], mask=col_live[:, None], other=0.0
        )
        v = tl.load(
            V + b * svb + kvh * svh + offs_n[:, None] * svn + offs_d[None, :], mask=col_live[:, None], other=0.0
        )
        valid_n = tl.load(VALID + b * svalb + offs_n, mask=col_live, other=0)
        if start_m * BM - (start_n + BN - 1) < E:
            s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, True)
        else:
            s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, False)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if HAS_SINK:
        # The sink is one more logit with a zero value: it joins the normalizer and the logsumexp, so the output is
        # already scaled by the keys' share and the backward kernels read the probabilities they need.
        sink = tl.load(SINK + b * ssb + h * ssh + offs_m * ssm, mask=row_live, other=0.0).to(tl.float32)
        sink = sink * 1.4426950408889634
        m_all = tl.maximum(m_i, sink)
        keys = tl.exp2(m_i - m_all)
        l_all = l_i * keys + tl.exp2(sink - m_all)
        lse = (m_all + tl.log2(l_all)) / 1.4426950408889634
        out = (acc * (keys / l_all)[:, None]).to(OUT.dtype.element_ty)
    else:
        reached = l_i > 0
        l_safe = tl.where(reached, l_i, 1.0)
        lse = tl.where(reached, (m_i + tl.log2(l_safe)) / 1.4426950408889634, float("-inf"))
        out = (acc / l_safe[:, None]).to(OUT.dtype.element_ty)
    tl.store(OUT + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :], out, mask=row_live[:, None])
    tl.store(LSE + bh * L + offs_m, lse, mask=row_live)


@triton.jit(do_not_specialize=_UNKEYED)
def _delta(
    DO, OUT, LSE, DLSE, SINK, DELTA, DSINK,
    sdob, sdoh, sdom, sob, soh, som, ssb, ssh, ssm, sdsb, sdsh, sdsm,
    H, L,
    D: tl.constexpr, BM: tl.constexpr, HAS_DLSE: tl.constexpr, HAS_SINK: tl.constexpr,
):  # fmt: skip
    """The softmax backward's ``rowsum(dO * O)`` per query, less the gradient reaching the logsumexp, read off the
    output and its gradient where they lie. With sinks it also writes their gradient, ``-p_sink * delta``."""
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_live = offs_m < L
    rows = offs_m[:, None]
    do = tl.load(DO + b * sdob + h * sdoh + rows * sdom + offs_d[None, :], mask=row_live[:, None], other=0.0)
    o = tl.load(OUT + b * sob + h * soh + rows * som + offs_d[None, :], mask=row_live[:, None], other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    if HAS_DLSE:
        delta -= tl.load(DLSE + bh * L + offs_m, mask=row_live, other=0.0)
    tl.store(DELTA + bh * L + offs_m, delta, mask=row_live)
    if HAS_SINK:
        sink = tl.load(SINK + b * ssb + h * ssh + offs_m * ssm, mask=row_live, other=0.0).to(tl.float32)
        lse = tl.load(LSE + bh * L + offs_m, mask=row_live, other=0.0)
        dsink = -tl.exp(sink - lse) * delta
        tl.store(DSINK + b * sdsb + h * sdsh + offs_m * sdsm, dsink.to(DSINK.dtype.element_ty), mask=row_live)


@triton.jit(do_not_specialize=_UNKEYED)
def _bwd_dkdv(
    Q, K, V, REL, FIRST, VALID, DO, LSE, DELTA, DK, DV, QSTOP,
    sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, srb, srh, srm, sre, sdob, sdoh, sdom, sfb, svalb,
    sdkb, sdkh, sdkn, sdvb, sdvh, sdvn, sqstop_b,
    H, KVH, L, E, qk_scale, scale,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    start_n = tl.program_id(0)
    bkv = tl.program_id(1)
    b, kvh = bkv // KVH, bkv % KVH
    group = H // KVH
    offs_n = start_n * BN + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    col_live = offs_n < L
    k = tl.load(K + b * skb + kvh * skh + offs_n[:, None] * skn + offs_d[None, :], mask=col_live[:, None], other=0.0)
    v = tl.load(V + b * svb + kvh * svh + offs_n[:, None] * svn + offs_d[None, :], mask=col_live[:, None], other=0.0)
    valid_n = tl.load(VALID + b * svalb + offs_n, mask=col_live, other=0)
    # One past the last query whose first key is at or before this block's last key.
    q_stop = tl.load(QSTOP + b * sqstop_b + start_n)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for g in range(group):
        h = kvh * group + g
        for start_m in range(((start_n * BN) // BM) * BM, q_stop, BM):
            offs_m = start_m + tl.arange(0, BM)
            row_live = offs_m < L
            rows = offs_m[:, None] * sqm + offs_d[None, :]
            q = tl.load(Q + b * sqb + h * sqh + rows, mask=row_live[:, None], other=0.0)
            do_rows = offs_m[:, None] * sdom + offs_d[None, :]
            do = tl.load(DO + b * sdob + h * sdoh + do_rows, mask=row_live[:, None], other=0.0)
            first_q = tl.load(FIRST + b * sfb + offs_m, mask=row_live, other=L)
            lse2 = tl.load(LSE + (b * H + h) * L + offs_m, mask=row_live, other=float("inf")) * 1.4426950408889634
            delta = tl.load(DELTA + (b * H + h) * L + offs_m, mask=row_live, other=0.0)
            rel_rows = REL + b * srb + h * srh + offs_m * srm
            if start_m - (start_n * BN + BN - 1) < E:
                s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, True)
            else:
                s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, False)
            p = tl.where(mask, tl.exp2(s - lse2[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    dk_cols = offs_n[:, None] * sdkn + offs_d[None, :]
    tl.store(DK + b * sdkb + kvh * sdkh + dk_cols, (dk * scale).to(DK.dtype.element_ty), mask=col_live[:, None])
    dv_cols = offs_n[:, None] * sdvn + offs_d[None, :]
    tl.store(DV + b * sdvb + kvh * sdvh + dv_cols, dv.to(DV.dtype.element_ty), mask=col_live[:, None])


@triton.jit(do_not_specialize=_UNKEYED)
def _bwd_dq(
    Q, K, V, REL, FIRST, VALID, DO, LSE, DELTA, DQ, DREL,
    sqb, sqh, sqm, skb, skh, skn, svb, svh, svn, srb, srh, srm, sre, sdob, sdoh, sdom, sfb, svalb,
    sdqb, sdqh, sdqm, sdrb, sdrh, sdrm, sdre,
    H, KVH, L, E, qk_scale, scale,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    kvh = h // (H // KVH)
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    row_live = offs_m < L
    q = tl.load(Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :], mask=row_live[:, None], other=0.0)
    do = tl.load(
        DO + b * sdob + h * sdoh + offs_m[:, None] * sdom + offs_d[None, :], mask=row_live[:, None], other=0.0
    )
    first_q = tl.load(FIRST + b * sfb + offs_m, mask=row_live, other=L)
    lse2 = tl.load(LSE + bh * L + offs_m, mask=row_live, other=float("inf")) * 1.4426950408889634
    delta = tl.load(DELTA + bh * L + offs_m, mask=row_live, other=0.0)
    rel_rows = REL + b * srb + h * srh + offs_m * srm
    drel_rows = DREL + b * sdrb + h * sdrh + offs_m * sdrm
    k_lo = tl.load(FIRST + b * sfb + start_m * BM)
    k_hi = tl.minimum((start_m + 1) * BM, L)
    dq = tl.zeros([BM, D], tl.float32)
    for start_n in range((k_lo // BN) * BN, k_hi, BN):
        offs_n = start_n + tl.arange(0, BN)
        col_live = offs_n < L
        k = tl.load(
            K + b * skb + kvh * skh + offs_n[:, None] * skn + offs_d[None, :], mask=col_live[:, None], other=0.0
        )
        v = tl.load(
            V + b * svb + kvh * svh + offs_n[:, None] * svn + offs_d[None, :], mask=col_live[:, None], other=0.0
        )
        valid_n = tl.load(VALID + b * svalb + offs_n, mask=col_live, other=0)
        band = start_m * BM - (start_n + BN - 1) < E
        if band:
            s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, True)
        else:
            s, mask, d = _scores(q, k, rel_rows, sre, offs_m, offs_n, first_q, valid_n, L, E, qk_scale, False)
        p = tl.where(mask, tl.exp2(s - lse2[:, None]), 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
        if band:
            # The bias entry at (query, distance) serves one key, so this tile is its only writer.
            distance = tl.minimum(tl.maximum(d, 0), E - 1)
            tl.store(drel_rows[:, None] + distance * sdre, ds.to(DREL.dtype.element_ty), mask=mask & (d < E))
    dq_rows = offs_m[:, None] * sdqm + offs_d[None, :]
    tl.store(DQ + b * sdqb + h * sdqh + dq_rows, (dq * scale).to(DQ.dtype.element_ty), mask=row_live[:, None])


def _strides(tensor: torch.Tensor, dims: tuple[int, ...]) -> list[int]:
    return [tensor.stride(dim) for dim in dims]


def _last_dim_dense(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _query_stops(first: torch.Tensor, block: int) -> torch.Tensor:
    """Int32 ``[B, key blocks]``: per block of ``block`` keys, the first query whose reach starts past its last key.
    Kept on ``first``, which the layers of one forward share, so its nine launches run once and not in every layer's
    backward."""
    stops = getattr(first, _QUERY_STOPS_ATTR, None)
    if stops is None or stops[0] != block:
        B, L = first.shape
        block_last = (torch.arange(triton.cdiv(L, block), device=first.device) * block + block - 1).clamp(max=L - 1)
        reach = torch.searchsorted(first.to(torch.int64), block_last.expand(B, -1).contiguous(), right=True)
        stops = (block, reach.to(torch.int32))
        setattr(first, _QUERY_STOPS_ATTR, stops)
    return stops[1]


class RelativeLogits(NamedTuple):
    """The relative logits before they are built: ``states`` ``[B, L, H, rank]`` and ``proj`` ``[rank, extent]``,
    whose product is the ``[B, H, L, extent]`` logits once transposed. Handed these, ``relative_attention`` builds the
    logits itself, forward and backward, and keeps the states instead: Inkling-2-Mini's 24 heads of 1,024 distances
    are ten hidden states' worth of memory a layer would hold until its backward."""

    states: torch.Tensor
    proj: torch.Tensor

    @property
    def shape(self) -> tuple[int, ...]:
        batch, length, heads, _ = self.states.shape
        return (batch, heads, length, self.proj.shape[-1])

    def dense(self) -> torch.Tensor:
        return (self.states @ self.proj).transpose(1, 2)


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel, proj, first, valid, scale, sinks):
        B, H, L, D = q.shape
        states = rel
        if proj is not None:
            rel = RelativeLogits(states, proj).dense()
        KVH, E = k.shape[1], rel.shape[-1]
        q, k, v, rel = (_last_dim_dense(t) for t in (q, k, v, rel))
        launch = _launches(q.device.index)["fwd"]
        # Laid out ``[B, L, H, D]``, the order the attention's caller reads it in, so its transpose copies nothing.
        o = torch.empty((B, L, H, D), device=q.device, dtype=q.dtype).transpose(1, 2)
        lse = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        sink = q if sinks is None else sinks
        _fwd[(triton.cdiv(L, launch["BM"]), B * H)](
            q, k, v, rel, first, valid, o, lse, sink,
            *_strides(q, (0, 1, 2)), *_strides(k, (0, 1, 2)), *_strides(v, (0, 1, 2)), *_strides(rel, (0, 1, 2, 3)),
            *_strides(o, (0, 1, 2)), first.stride(0), valid.stride(0), *_strides(sink, (0, 1, 2)),
            H, KVH, L, E, scale * _LOG2E, D=D, **launch, HAS_SINK=sinks is not None,
        )  # fmt: skip
        ctx.save_for_backward(q, k, v, rel if proj is None else states, proj, first, valid, o, lse, sinks)
        ctx.scale = scale
        if sinks is not None:
            # The sinks' gradient comes from the output's alone: the logsumexp that holds them is not a second path.
            ctx.mark_non_differentiable(lse)
        return o, lse

    @staticmethod
    def backward(ctx, do, dlse):
        """Two kernels: one per key block for the key and value gradients, looping over its group's query heads, and
        one per query block for the query gradient, which also stores the compact ``[.., q_len, extent]`` bias
        gradient, each (query, distance) entry once, with no atomics. A block loop stops at the query block's first
        reachable key, so a sliding-window layer reads its window alone. Each gradient is written in its input's
        memory layout, so the transposes around the call copy nothing on the way back."""
        q, k, v, rel, proj, first, valid, o, lse, sinks = ctx.saved_tensors
        B, H, L, D = q.shape
        states = rel
        if proj is not None:
            rel = RelativeLogits(states, proj).dense()
        KVH, E = k.shape[1], rel.shape[-1]
        launches = _launches(q.device.index)
        do = _last_dim_dense(do)
        delta = torch.empty((B, H, L), device=q.device, dtype=torch.float32)
        dlse = None if dlse is None or sinks is not None else dlse.float().contiguous()
        sink = q if sinks is None else sinks
        dsink = None if sinks is None else torch.empty_like(sinks)
        _delta[(triton.cdiv(L, _DELTA_ROWS), B * H)](
            do, o, lse, delta if dlse is None else dlse, sink, delta, delta if dsink is None else dsink,
            *_strides(do, (0, 1, 2)), *_strides(o, (0, 1, 2)), *_strides(sink, (0, 1, 2)),
            *_strides(q if dsink is None else dsink, (0, 1, 2)),
            H, L, D=D, BM=_DELTA_ROWS, HAS_DLSE=dlse is not None, HAS_SINK=sinks is not None,
        )  # fmt: skip
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        # Entries past a query's first key, or at padded keys, get no store.
        drel = torch.zeros_like(rel)
        qk_scale = ctx.scale * _LOG2E
        bn = launches["dkdv"]["BN"]
        q_stop = _query_stops(first, bn)
        _bwd_dkdv[(triton.cdiv(L, bn), B * KVH)](
            q, k, v, rel, first, valid, do, lse, delta, dk, dv, q_stop,
            *_strides(q, (0, 1, 2)), *_strides(k, (0, 1, 2)), *_strides(v, (0, 1, 2)), *_strides(rel, (0, 1, 2, 3)),
            *_strides(do, (0, 1, 2)), first.stride(0), valid.stride(0),
            *_strides(dk, (0, 1, 2)), *_strides(dv, (0, 1, 2)), q_stop.stride(0),
            H, KVH, L, E, qk_scale, ctx.scale, D=D, **launches["dkdv"],
        )  # fmt: skip
        _bwd_dq[(triton.cdiv(L, launches["dq"]["BM"]), B * H)](
            q, k, v, rel, first, valid, do, lse, delta, dq, drel,
            *_strides(q, (0, 1, 2)), *_strides(k, (0, 1, 2)), *_strides(v, (0, 1, 2)), *_strides(rel, (0, 1, 2, 3)),
            *_strides(do, (0, 1, 2)), first.stride(0), valid.stride(0),
            *_strides(dq, (0, 1, 2)), *_strides(drel, (0, 1, 2, 3)),
            H, KVH, L, E, qk_scale, ctx.scale, D=D, **launches["dq"],
        )  # fmt: skip
        if proj is None:
            return dq, dk, dv, drel, None, None, None, None, dsink
        # The gradients of the product the forward built, as autograd's own matmul gives them.
        drel = drel.transpose(1, 2)
        dproj = states.flatten(0, 2).t() @ drel.flatten(0, 2) if ctx.needs_input_grad[4] else None
        return dq, dk, dv, drel @ proj.t(), dproj, None, None, None, dsink


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor | RelativeLogits,
    first: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``query`` ``[B, H, L, D]``, ``key``/``value`` ``[B, KVH, L, D]``, ``relative`` the ``[B, H, L, extent]``
    logits (any strides) or the ``RelativeLogits`` they are built from, ``first`` and ``valid`` contiguous int32 ``[B, L]``: each query's first reachable key,
    nondecreasing along a row, and 1 at the keys a query may read. Returns the output ``[B, H, L, D]``, laid out
    ``[B, L, H, D]`` in memory, and the natural-log ``logsumexp`` ``[B, H, L]`` in fp32, ``-inf`` at a query with no
    key in reach (whose output is 0). ``sinks`` (``[B, H, L]``, any strides) adds each query one logit with a zero
    value: the output is then the keys' share of the attention, and the logsumexp, which covers the sink, carries no
    gradient."""
    if query.shape[-1] not in RELATIVE_ATTENTION_HEAD_DIMS:
        raise ValueError(
            f"relative_attention takes head widths {RELATIVE_ATTENTION_HEAD_DIMS}, got {query.shape[-1]}."
        )
    if (
        first.dtype != torch.int32
        or valid.dtype != torch.int32
        or not (first.is_contiguous() and valid.is_contiguous())
    ):
        raise ValueError("relative_attention takes contiguous int32 first and valid bounds.")
    built = isinstance(relative, torch.Tensor)
    relative, proj = (relative, None) if built else relative
    return _RelativeAttention.apply(query, key, value, relative, proj, first, valid, scale, sinks)
