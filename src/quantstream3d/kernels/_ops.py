"""Triton kernel bodies, curated from the evaluated implementation."""

import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@tr.jit
def _encode_pair(
    K,
    V,
    KC,
    VC,
    KS,
    KZ,
    VS,
    VZ,
    Flags,
    N: tl.constexpr,
    H: tl.constexpr,
    HEADS: tl.constexpr,
    KSB: tl.constexpr,
    KSH: tl.constexpr,
    KST: tl.constexpr,
    KSD: tl.constexpr,
    VSB: tl.constexpr,
    VSH: tl.constexpr,
    VST: tl.constexpr,
    VSD: tl.constexpr,
    BITS: tl.constexpr,
    CHANNEL: tl.constexpr,
):
    h = tl.program_id(0)
    g = tl.program_id(1)
    t = g * 64 + tl.arange(0, 64)
    d = tl.arange(0, 64)
    side = tl.program_id(2)
    if side == 0:
        x = tl.load(
            K
            + (h // HEADS) * KSB
            + (h % HEADS) * KSH
            + tl.minimum(t, N - 1)[:, None] * KST
            + d[None, :] * KSD
        ).to(tl.float32)
        Codes = KC
        Scale = KS
        Zero = KZ
    else:
        x = tl.load(
            V
            + (h // HEADS) * VSB
            + (h % HEADS) * VSH
            + tl.minimum(t, N - 1)[:, None] * VST
            + d[None, :] * VSD
        ).to(tl.float32)
        Codes = VC
        Scale = VS
        Zero = VZ
    Finite = Flags + side * H * tl.cdiv(N, 64)
    finite = tl.sum((tl.abs(x) < float("inf")).to(tl.int32), 1)
    all_finite = tl.sum((finite == 64).to(tl.int32), 0) == 64
    tl.store(Finite + h * tl.cdiv(N, 64) + g, all_finite)
    if CHANNEL:
        lo = tl.min(x, 0)
        hi = tl.max(x, 0)
    else:
        lo = tl.min(x, 1)
        hi = tl.max(x, 1)
    delta = (hi - lo) * (1.0 / ((1 << BITS) - 1))
    variable = delta > 0
    safe = tl.where(variable, delta, 1.0)
    negative_lo = (lo.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)
    z = lib.nearbyint(tl.div_rn(negative_lo, safe))
    if CHANNEL:
        q = lib.nearbyint(tl.div_rn(x, safe[None, :])) + z[None, :]
        q = tl.where(variable[None, :], q, 0.0)
        off = (h * tl.cdiv(N, 64) + g) * 64 + d
        tl.store(Scale + off, safe)
        tl.store(Zero + off, tl.where(variable, z, negative_lo))
    else:
        q = lib.nearbyint(tl.div_rn(x, safe[:, None])) + z[:, None]
        q = tl.where(variable[:, None], q, 0.0)
        off = h * N + t
        tl.store(Scale + off, safe, t < N)
        tl.store(Zero + off, tl.where(variable, z, negative_lo), t < N)
    q = tl.minimum(tl.maximum(q, 0.0), (1 << BITS) - 1).to(tl.int32)
    PER: tl.constexpr = 8 // BITS
    byte = tl.sum(tl.reshape(q, (64, 64 // PER, PER)) << tl.arange(0, PER)[None, None, :] * BITS, 2)
    c = tl.arange(0, 64 // PER)
    rows: tl.constexpr = tl.cdiv(N, 64) * 64 if CHANNEL else N
    off = (h * rows + t[:, None]) * (64 // PER) + c[None, :]
    tl.store(Codes + off, byte.to(tl.uint8), (t < rows)[:, None])


@tr.jit
def _history_cat_integer_batch(
    TABLE,
    KC,
    VC,
    OK,
    OV,
    FRAMES: tl.constexpr,
    TOKENS: tl.constexpr,
    PAD: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    VB: tl.constexpr,
    VH: tl.constexpr,
    VT: tl.constexpr,
    VD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    head = tl.program_id(1)
    frame = tl.program_id(2)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = index // 64
    channel = index % 64
    valid = token < TOKENS
    if frame < FRAMES:
        kp = tl.load(TABLE + frame * 7 + 0).to(tl.pointer_type(tl.uint8))
        vp = tl.load(TABLE + frame * 7 + 1).to(tl.pointer_type(tl.uint8))
        ks = tl.load(TABLE + frame * 7 + 2).to(tl.pointer_type(tl.float32))
        kz = tl.load(TABLE + frame * 7 + 3).to(tl.pointer_type(tl.float32))
        vs = tl.load(TABLE + frame * 7 + 4).to(tl.pointer_type(tl.float32))
        vz = tl.load(TABLE + frame * 7 + 5).to(tl.pointer_type(tl.float32))
        bits = tl.load(TABLE + frame * 7 + 6).to(tl.int32)
        per_byte = tl.where(bits == 4, 2, 4)
        linear = (head * PAD + token) * 64 + channel
        shift = (linear & (per_byte - 1)) * bits
        mask = (1 << bits) - 1
        kcode = (
            tl.load(kp + (linear >> tl.where(bits == 4, 1, 2)), valid, other=0).to(tl.int32)
            >> shift
        ) & mask
        vcode = (
            tl.load(vp + (linear >> tl.where(bits == 4, 1, 2)), valid, other=0).to(tl.int32)
            >> shift
        ) & mask
        meta = (head * (PAD // 64) + (token >> 6)) * 64 + channel
        kval = tl.load(ks + meta, valid, other=1) * (
            kcode.to(tl.float32) - tl.load(kz + meta, valid, other=0)
        )
        vval = tl.load(vs + meta, valid, other=1) * (
            vcode.to(tl.float32) - tl.load(vz + meta, valid, other=0)
        )
    else:
        kval = tl.load(
            KC + (head // 16) * KB + (head % 16) * KH + token * KT + channel * KD, valid, other=0
        ).to(tl.float32)
        vval = tl.load(
            VC + (head // 16) * VB + (head % 16) * VH + token * VT + channel * VD, valid, other=0
        ).to(tl.float32)
    output = (head.to(tl.int64) * ((FRAMES + 1) * TOKENS) + frame * TOKENS + token) * 64 + channel
    tl.store(OK + output, kval.to(OK.dtype.element_ty), valid)
    tl.store(OV + output, vval.to(OV.dtype.element_ty), valid)


@tr.jit
def _h64_pair(
    Q,
    K,
    OQ,
    OK,
    N: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QT: tl.constexpr,
    QD: tl.constexpr,
    KB: tl.constexpr,
    KH: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = i % 64
    row = i // 64
    token = row % T
    head = row // T % H
    batch = row // (T * H)
    side = tl.program_id(1)
    if side == 0:
        y = tl.load(Q + batch * QB + head * QH + token * QT + channel * QD, i < N, other=0).to(
            tl.float32
        )
    else:
        y = tl.load(K + batch * KB + head * KH + token * KT + channel * KD, i < N, other=0).to(
            tl.float32
        )
    lane = tl.arange(0, BLOCK)
    for stage in tl.static_range(0, 6):
        stride = 1 << stage
        partner = tl.gather(y, lane ^ stride, 0)
        y = tl.where(channel & stride == 0, y + partner, partner - y)
    if side == 0:
        tl.store(OQ + i, (y * 0.125).to(OQ.dtype.element_ty), i < N)
    else:
        tl.store(OK + i, (y * 0.125).to(OK.dtype.element_ty), i < N)
