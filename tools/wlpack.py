# -*- coding: utf-8 -*-
"""Shared numpy helpers for the .wlm weight packing (used by convert.py, ref.py, tests).

A group is G (32 or 64) consecutive weights.  Dequantization is
    w = rscale * s * q + rmin * z
with per-row float32 rscale/rmin and per-group uint8 s/z.  The packed payload
of one group is laid out so that the PPC kernel can expand it with byte masks:
  4-bit: 8-weight octets, 4 bytes each: byte j = q[j] | (q[j+4] << 4)
  2-bit: 16-weight words, 4 bytes each: byte j has weights j, j+4, j+8, j+12
         in 2-bit fields k=0..3
  3-bit: low 2 bits in the 2-bit layout, then 1 high bit per weight packed
         into bytes (bit k of byte b is weight 8b+k)
"""
import numpy as np

GROUP = 32


def pack_payload(q, bits, group=GROUP):
    """q: uint8 [R, Ng, group] -> uint8 [R, Ng, payload_bytes]"""
    R, Ng, G = q.shape
    if bits == 4:
        o = G // 8
        t = q.reshape(R, Ng, o, 2, 4).astype(np.uint8)
        b = (t[..., 0, :] | (t[..., 1, :] << 4)).astype(np.uint8)
        return b.reshape(R, Ng, o * 4)
    if bits == 2:
        w = G // 16
        t = q.reshape(R, Ng, w, 4, 4).astype(np.uint8)
        b = np.zeros((R, Ng, w, 4), np.uint8)
        for k in range(4):
            b |= ((t[..., k, :] & 3) << (2 * k)).astype(np.uint8)
        return b.reshape(R, Ng, w * 4)
    if bits == 3:
        w = G // 16
        tl = (q & 3).reshape(R, Ng, w, 4, 4).astype(np.uint8)
        bl = np.zeros((R, Ng, w, 4), np.uint8)
        for k in range(4):
            bl |= ((tl[..., k, :] & 3) << (2 * k)).astype(np.uint8)
        th = ((q >> 2) & 1).reshape(R, Ng, G // 8, 8).astype(np.uint8)
        bh = np.zeros((R, Ng, G // 8), np.uint8)
        for k in range(8):
            bh |= ((th[..., k] & 1) << k).astype(np.uint8)
        return np.concatenate([bl.reshape(R, Ng, w * 4), bh], axis=-1)
    raise ValueError(bits)


def unpack_payload(pk, bits, group=GROUP):
    """pk: uint8 [R, Ng, pb] -> uint8 [R, Ng, group]"""
    R, Ng, pb = pk.shape
    q = np.zeros((R, Ng, group), np.uint8)
    if bits == 4:
        o = group // 8
        b = pk.reshape(R, Ng, o, 4)
        t = q.reshape(R, Ng, o, 2, 4)
        t[..., 0, :] = b & 0x0F
        t[..., 1, :] = (b >> 4) & 0x0F
        return q
    if bits == 2:
        w = group // 16
        b = pk.reshape(R, Ng, w, 4)
        t = q.reshape(R, Ng, w, 4, 4)
        for k in range(4):
            t[..., k, :] = (b >> (2 * k)) & 3
        return q
    if bits == 3:
        w = group // 16
        lowb = w * 4
        bl = pk[:, :, :lowb].reshape(R, Ng, w, 4)
        tl = q.reshape(R, Ng, w, 4, 4)
        for k in range(4):
            tl[..., k, :] = (bl >> (2 * k)) & 3
        bh = pk[:, :, lowb:lowb + group // 8]
        hi = np.zeros((R, Ng, group // 8, 8), np.uint8)
        for k in range(8):
            hi[..., k] = (bh >> k) & 1
        q |= (hi.reshape(R, Ng, group) << 2).astype(np.uint8)
        return q
    raise ValueError(bits)


def row_bytes_for(bits, cols, group=GROUP):
    """Rows are padded to 8 bytes so that every row's float header is aligned
    for paired-single float-pair loads (psq_l type 0)."""
    if bits == 8:
        return (8 + cols + 7) & ~7
    ng = (cols + group - 1) // group
    pk = group * bits // 8
    return (8 + ng * (2 + pk) + 7) & ~7


def f32_bytes(arr):
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def quantize_matrix(W, bits, group=GROUP, alpha=None, lsq=True):
    """Affine per-group quantization of W [rows, cols].

    alpha: optional per-column importance weights [cols] (e.g. mean squared input
    activation for that column).  Returns (block_bytes, stats)."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    rows, cols = W.shape
    ss_total = float((W.astype(np.float64) ** 2).sum())
    if bits == 8:
        wmin = W.min(axis=1)
        wmax = W.max(axis=1)
        scale = (wmax - wmin) / 255.0
        scale = np.where(scale < 1e-12, 0.0, scale)
        inv = np.where(scale > 0, 1.0 / np.maximum(scale, 1e-30), 0.0)
        q = np.clip(np.rint((W - wmin[:, None]) * inv[:, None]), 0, 255).astype(np.uint8)
        q[scale <= 0] = 0
        deq = scale[:, None] * q.astype(np.float32) + wmin[:, None]
        sse = float(((W.astype(np.float64) - deq.astype(np.float64)) ** 2).sum())
        rb = row_bytes_for(8, cols, group)
        out = np.zeros((rows, rb), np.uint8)
        hdr = np.frombuffer(f32_bytes(np.stack([scale, wmin], axis=1)), np.uint8).reshape(rows, 8)
        out[:, :8] = hdr
        out[:, 8:8 + cols] = q
        return out.tobytes(), dict(sse=sse, ss=ss_total, row_bytes=rb)

    ng = (cols + group - 1) // group
    pcols = ng * group
    if pcols != cols:
        Wp = np.zeros((rows, pcols), np.float32)
        Wp[:, :cols] = W
    else:
        Wp = W
    G3 = Wp.reshape(rows, ng, group)
    qmax = (1 << bits) - 1
    mn = G3.min(-1)
    mx = G3.max(-1)
    a0 = (mx - mn) / qmax
    a = a0.copy()
    b = mn.copy()
    if alpha is not None and lsq:
        al = np.asarray(alpha, dtype=np.float32)
        if al.size != cols:
            raise ValueError("alpha size mismatch")
        if pcols != cols:
            alp = np.ones(pcols, np.float32)
            alp[:cols] = al
        else:
            alp = al
        alp = np.maximum(alp.reshape(1, ng, group), 1e-12)
        asum = alp.sum(-1)
        for _ in range(6):
            inv = np.where(a > 1e-12, 1.0 / np.maximum(a, 1e-12), 0.0)
            qf = np.clip(np.rint((G3 - b[..., None]) * inv[..., None]), 0, qmax).astype(np.float32)
            mw = (alp * G3).sum(-1) / asum
            mq = (alp * qf).sum(-1) / asum
            cov = (alp * G3 * qf).sum(-1) / asum - mw * mq
            var = (alp * qf * qf).sum(-1) / asum - mq * mq
            ok = var > 1e-8
            a_new = np.where(ok, cov / np.maximum(var, 1e-8), a0)
            a_new = np.maximum(a_new, 0.0)
            const = (~ok) | (a0 <= 1e-12)
            a = np.where(const, a0, a_new)
            b = np.where(const, mn, mw - a * mq)
    elif lsq:
        for _ in range(4):
            inv = np.where(a > 1e-12, 1.0 / np.maximum(a, 1e-12), 0.0)
            qf = np.clip(np.rint((G3 - b[..., None]) * inv[..., None]), 0, qmax).astype(np.float32)
            mw = G3.mean(-1)
            mq = qf.mean(-1)
            cov = (G3 * qf).mean(-1) - mw * mq
            var = (qf * qf).mean(-1) - mq * mq
            ok = var > 1e-8
            a_new = np.where(ok, cov / np.maximum(var, 1e-8), a0)
            a_new = np.maximum(a_new, 0.0)
            const = (~ok) | (a0 <= 1e-12)
            a = np.where(const, a0, a_new)
            b = np.where(const, mn, mw - a * mq)

    # encode a,b as rscale*s, rmin*z with 8-bit s,z
    amax = a.max(axis=1)
    rscale = amax / 255.0
    s = np.where(rscale[:, None] > 0, np.rint(a / np.maximum(rscale, 1e-30)[:, None]), 0.0)
    s = np.clip(s, 0, 255)
    bmin = b.min(axis=1)
    bmax = b.max(axis=1)
    rmin = np.where(bmin < 0, bmin, bmax) / 255.0
    z = np.where(np.abs(rmin[:, None]) > 1e-30, np.rint(b / np.where(rmin != 0, rmin, 1.0)[:, None]), 0.0)
    z = np.clip(z, 0, 255)
    ae = rscale[:, None] * s
    be = rmin[:, None] * z
    inv = np.where(ae > 1e-30, 1.0 / np.maximum(ae, 1e-30), 0.0)
    q = np.clip(np.rint((G3 - be[..., None]) * inv[..., None]), 0, qmax).astype(np.uint8)
    q[ae <= 1e-30] = 0
    deq = ae[..., None].astype(np.float32) * q.astype(np.float32) + be[..., None].astype(np.float32)
    diff = (Wp - deq.reshape(rows, pcols))[:, :cols].astype(np.float64)
    sse = float((diff ** 2).sum())

    payload = pack_payload(q, bits, group)
    pb = payload.shape[-1]
    gsz = 2 + pb
    grp = np.zeros((rows, ng, gsz), np.uint8)
    grp[:, :, 0] = s.astype(np.uint8)
    grp[:, :, 1] = z.astype(np.uint8)
    grp[:, :, 2:] = payload.reshape(rows, ng, pb)
    body = grp.reshape(rows, ng * gsz)
    hdr = np.frombuffer(f32_bytes(np.stack([rscale, rmin], axis=1)), np.uint8).reshape(rows, 8)
    rb = row_bytes_for(bits, cols, group)
    out = np.zeros((rows, rb), np.uint8)
    out[:, :8] = hdr
    out[:, 8:8 + ng * gsz] = body
    return out.tobytes(), dict(sse=sse, ss=ss_total, row_bytes=rb)


# ---------------------------------------------------------------------------
# GPU texture layouts (Wii GX).  These tensors store weights directly as GX
# textures so the TEV can consume them with zero copies.
#   bits = 16 (T4): GX_TF_I4  (4-bit intensity, value = 17*q); one weight per
#                   texel, one output row per framebuffer pixel (R=G=B).
#   bits = 17 (T8): GX_TF_RGBA8 (8-bit weight q in R/G/B); three output rows
#                   per framebuffer pixel (R=row 3p, G=3p+1, B=3p+2).
# Block = [f32 scale[rows] | f32 bias[rows]] padded to 32 bytes, then one
# texture per pass of 8 input columns.
# ---------------------------------------------------------------------------
def tex_geom(rows, cols, bits):
    npx = rows if bits == 16 else (rows + 2) // 3
    best = None
    for pw in (4, 8, 16, 32, 64, 128):
        ph = ((npx + pw - 1) // pw + 7) & ~7
        if ph > 480 or ph < 8:
            continue
        area = pw * ph
        if best is None or area < best[0]:
            best = (area, pw, ph)
    if best is None:
        raise ValueError("matrix too large for EFB slots: rows=%d cols=%d" % (rows, cols))
    _, pw, ph = best
    passes = cols // 8
    pass_bytes = (4 * pw * ph) if bits == 16 else (32 * pw * ph)
    hdr32 = (8 * rows + 31) & ~31
    return dict(npx=npx, pw=pw, ph=ph, passes=passes, hdr32=hdr32,
                pass_bytes=pass_bytes, total=hdr32 + passes * pass_bytes)


def tex_block(q, a, b, bits):
    """q uint8 [rows, cols] -> full GPU tensor block bytes."""
    rows, cols = q.shape
    G = tex_geom(rows, cols, bits)
    pw, ph, passes = G["pw"], G["ph"], G["passes"]
    tw = 8 * pw
    area = pw * ph
    hdr = np.frombuffer(f32_bytes(a), np.uint8).tobytes() + np.frombuffer(f32_bytes(b), np.uint8).tobytes()
    hdr += b"\0" * (G["hdr32"] - len(hdr))
    out = bytearray(hdr)
    if bits == 16:
        qp = np.zeros((area, cols), np.uint8)
        qp[:rows, :] = q
        # [ph, pw, passes, 8] -> [passes, ph, 8(j), pw] -> [passes, ph, tw]
        t = qp.reshape(ph, pw, passes, 8).transpose(2, 0, 3, 1)
        t = np.ascontiguousarray(t).reshape(passes, ph, tw)
        # I4 8x8 tiles: [passes, ty, 8, tx, 8] -> [passes, ty, tx, 8, 8]
        t = t.reshape(passes, ph // 8, 8, tw // 8, 8).transpose(0, 1, 3, 2, 4)
        t = np.ascontiguousarray(t)
        nib = (t[..., 0::2] << 4) | t[..., 1::2]          # even texel = high nibble
        out += nib.astype(np.uint8).tobytes()
    else:
        npx = G["npx"]
        qp = np.zeros((area * 3, cols), np.uint8)
        qp[:rows, :] = q
        # rows are r = pix*3 + ch: [area, 3, passes, 8] -> [passes, area, 8, 3]
        t = qp.reshape(area, 3, passes, 8).transpose(2, 0, 3, 1)
        # [passes, ph, pw, 8, 3] -> [passes, ph, 8(j), pw, 3] -> [passes, ph, tw, 3]
        t = t.reshape(passes, ph, pw, 8, 3).transpose(0, 1, 3, 2, 4)
        t = np.ascontiguousarray(t).reshape(passes, ph, tw, 3)
        tex = np.zeros((passes, ph, tw, 4), np.uint8)
        tex[..., 0:3] = t
        # RGBA8 4x4 tiles: AR pairs then GB pairs
        t4 = tex.reshape(passes, ph // 4, 4, tw // 4, 4, 4).transpose(0, 1, 3, 2, 4, 5)
        t4 = np.ascontiguousarray(t4).reshape(passes, ph // 4, tw // 4, 16, 4)
        ar = np.stack([t4[..., 3], t4[..., 0]], -1).reshape(passes, ph // 4, tw // 4, 32)
        gb = np.stack([t4[..., 1], t4[..., 2]], -1).reshape(passes, ph // 4, tw // 4, 32)
        tile = np.concatenate([ar, gb], -1).astype(np.uint8)
        out += tile.tobytes()
    assert len(out) == G["total"], (len(out), G["total"])
    return bytes(out), G


def tex_dequant(block, rows, cols, bits):
    """GPU texture block -> [rows, cols] float32 dequantized weights (scale*q+bias)."""
    G = tex_geom(rows, cols, bits)
    pw, ph, passes = G["pw"], G["ph"], G["passes"]
    tw = 8 * pw
    area = pw * ph
    a = np.frombuffer(block[:4 * rows], "<f4").astype(np.float32)
    b = np.frombuffer(block[4 * rows:8 * rows], "<f4").astype(np.float32)
    raw = np.frombuffer(block, np.uint8)[G["hdr32"]:]
    if bits == 16:
        nib = raw.reshape(passes, ph // 8, tw // 8, 8, 4)
        t = np.empty((passes, ph // 8, tw // 8, 8, 8), np.uint8)
        t[..., 0::2] = nib >> 4
        t[..., 1::2] = nib & 0x0F
        t = t.transpose(0, 1, 3, 2, 4).reshape(passes, ph, tw)
        t = t.reshape(passes, ph, 8, pw).transpose(0, 1, 3, 2).reshape(passes, area, 8)
        q = t.transpose(1, 0, 2).reshape(area, passes * 8)[:rows, :]     # [rows, cols]
    else:
        tile = raw.reshape(passes, ph // 4, tw // 4, 64)
        ar = tile[..., :32].reshape(passes, ph // 4, tw // 4, 16, 2)
        gb = tile[..., 32:].reshape(passes, ph // 4, tw // 4, 16, 2)
        t4 = np.empty((passes, ph // 4, tw // 4, 16, 3), np.uint8)
        t4[..., 0] = ar[..., 1]
        t4[..., 1] = gb[..., 0]
        t4[..., 2] = gb[..., 1]
        t = t4.reshape(passes, ph // 4, tw // 4, 4, 4, 3).transpose(0, 1, 3, 2, 4, 5)
        t = t.reshape(passes, ph, tw, 3)
        t = t.reshape(passes, ph, 8, pw, 3).transpose(0, 1, 3, 2, 4).reshape(passes, area, 8, 3)
        # [passes, area, 8, 3] -> [area, 3, passes, 8] -> [area*3, passes*8]
        t = t.transpose(1, 3, 0, 2).reshape(area * 3, passes * 8)
        q = t[:rows, :]
    qf = q.astype(np.float32)
    return qf * a[:, None] + b[:, None]


def quantize_row_tex(W, bits, alpha=None):
    """Per-row affine quantizer for GPU tensors.  qmax = 15 (I4) or 255 (RGBA8).
    Returns q uint8 [rows, cols], a [rows], b [rows] (float32), stats."""
    W = np.ascontiguousarray(W, dtype=np.float32)
    rows, cols = W.shape
    qmax = 15 if bits == 16 else 255
    mn = W.min(axis=1)
    mx = W.max(axis=1)
    a0 = (mx - mn) / qmax
    a = a0.copy()
    b = mn.copy()
    if alpha is not None:
        al = np.asarray(alpha, dtype=np.float32).reshape(1, cols)
        al = np.maximum(al, 1e-12)
        asum = al.sum(axis=1)
        for _ in range(6 if bits == 16 else 4):
            inv = np.where(a > 1e-12, 1.0 / np.maximum(a, 1e-12), 0.0)
            qf = np.clip(np.rint((W - b[:, None]) * inv[:, None]), 0, qmax).astype(np.float32)
            mw = (al * W).sum(axis=1) / asum
            mq = (al * qf).sum(axis=1) / asum
            cov = (al * W * qf).sum(axis=1) / asum - mw * mq
            var = (al * qf * qf).sum(axis=1) / asum - mq * mq
            ok = var > 1e-8
            a_new = np.where(ok, cov / np.maximum(var, 1e-8), a0)
            a_new = np.maximum(a_new, 0.0)
            const = (~ok) | (a0 <= 1e-12)
            a = np.where(const, a0, a_new)
            b = np.where(const, mn, mw - a * mq)
    inv = np.where(a > 1e-12, 1.0 / np.maximum(a, 1e-12), 0.0)
    q = np.where(a[:, None] > 1e-12, np.rint((W - b[:, None]) * inv[:, None]), 0.0)
    q = np.clip(q, 0, qmax).astype(np.uint8)
    deq = a[:, None].astype(np.float32) * q.astype(np.float32) + b[:, None].astype(np.float32)
    diff = W.astype(np.float64) - deq.astype(np.float64)
    sse = float((diff ** 2).sum())
    ss = float((W.astype(np.float64) ** 2).sum())
    return q, a.astype(np.float32), b.astype(np.float32), dict(sse=sse, ss=ss)


def dequant_block(block, rows, cols, bits, group=GROUP):
    """Inverse of quantize_matrix for reference evaluation."""
    if bits in (16, 17):
        return tex_dequant(block, rows, cols, bits)
    if bits == 8:
        rb = row_bytes_for(8, cols, group)
        arr = np.frombuffer(block, np.uint8).reshape(rows, rb)
        hdr = np.frombuffer(np.ascontiguousarray(arr[:, :8]).tobytes(), "<f4").reshape(rows, 2)
        q = arr[:, 8:8 + cols].astype(np.float32)
        return hdr[:, 0:1] * q + hdr[:, 1:2]
    ng = (cols + group - 1) // group
    pk = group * bits // 8
    gsz = 2 + pk
    rb = row_bytes_for(bits, cols, group)
    arr = np.frombuffer(block, np.uint8).reshape(rows, rb)
    hdr = np.frombuffer(np.ascontiguousarray(arr[:, :8]).tobytes(), "<f4").reshape(rows, 2)
    body = arr[:, 8:8 + ng * gsz].reshape(rows, ng, gsz)
    s = body[:, :, 0].astype(np.float32)
    z = body[:, :, 1].astype(np.float32)
    q = unpack_payload(body[:, :, 2:], bits, group)
    w = (hdr[:, 0:1] * s)[:, :, None] * q.astype(np.float32) + (hdr[:, 1:2] * z)[:, :, None]
    return w.reshape(rows, ng * group)[:, :cols].astype(np.float32)
