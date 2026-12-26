# -*- coding: utf-8 -*-
"""Create small synthetic .wlm models with random weights."""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from wlpack import quantize_matrix, quantize_row_tex, tex_block  # noqa: E402

ROLE = dict(EMBED=1, OUT_NORM=2, LM_HEAD=3, ATTN_NORM=4, WQ=5, WK=6, WV=7, WO=8,
            FFN_NORM=9, WGATE=10, WUP=11, WDOWN=12)
NO_LAYER = 0xFFFFFFFF


def build_tokenizer_bytes(n_vocab=259, with_specials=True):
    """Byte-level tokenizer with no merges: ids 0..255 are raw bytes, then specials."""
    out = bytearray()
    pieces = [bytes([b]) for b in range(256)]
    specials = []
    if with_specials and n_vocab >= 259:
        for k, s in enumerate([b"<|im_start|>", b"<|im_end|>", b"<|endoftext|>"]):
            pieces.append(s)
            specials.append((256 + k, s))
    while len(pieces) < n_vocab:
        pieces.append(("<t%d>" % len(pieces)).encode())
    pieces = pieces[:n_vocab]
    byte_ids = np.arange(256, dtype="<u2")
    voff = [0]
    blob = bytearray()
    for p in pieces:
        blob += p
        voff.append(len(blob))
    sp = sorted(specials, key=lambda x: -len(x[1]))
    sblob = bytearray()
    sp_rec = []
    for idx, s in sp:
        sp_rec.append((idx, len(sblob), len(s)))
        sblob += s
    out += struct.pack("<IIII", 0, n_vocab, 0, len(sp_rec))
    out += byte_ids.tobytes()
    out += np.asarray(voff, dtype="<u4").tobytes()
    for idx, off, ln in sp_rec:
        out += struct.pack("<III", idx, off, ln)
    out += struct.pack("<II", len(blob), len(sblob))
    out += blob + sblob
    while len(out) & 3:
        out += b"\0"
    return bytes(out)


def write_wlm(path, cfg, tensors, tok_blob):
    """tensors: list of (role, layer, rows, cols, bits, group, bytes) or without group"""
    fixed = []
    for t in tensors:
        if len(t) == 6:
            fixed.append((t[0], t[1], t[2], t[3], t[4], 0, t[5]))
        else:
            fixed.append(t)
    tensors = fixed
    n_t = len(tensors)
    tok_off = 128 + n_t * 32
    data_off = (tok_off + len(tok_blob) + 31) & ~31
    entries = []
    off = data_off
    for role, layer, rows, cols, bits, grp, blob in tensors:
        entries.append((role, layer, rows, cols, bits, grp, off, len(blob)))
        off += len(blob)
        off = (off + 31) & ~31
    file_size = off
    hdr = bytearray(128)
    hdr[0:4] = b"WLM1"
    struct.pack_into("<III", hdr, 4, 1, file_size, 128)
    struct.pack_into("<IIIIIII", hdr, 16, cfg["dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"],
                     cfg["head_dim"], cfg["mlp_dim"], cfg["vocab_size"])
    struct.pack_into("<I", hdr, 44, cfg.get("max_seq", 256))
    struct.pack_into("<f", hdr, 48, cfg.get("rope_theta", 10000.0))
    struct.pack_into("<f", hdr, 52, cfg.get("rms_eps", 1e-5))
    struct.pack_into("<I", hdr, 56, cfg.get("sliding_window", 0))
    struct.pack_into("<I", hdr, 60, cfg["tie_embeddings"])
    struct.pack_into("<IIII", hdr, 64, cfg.get("bos_id", 256), cfg.get("eos_id", 257),
                     cfg.get("pad_id", 257), cfg.get("chat_format", 1))
    struct.pack_into("<II", hdr, 80, cfg.get("im_start_id", 256), cfg.get("im_end_id", 257))
    struct.pack_into("<IIII", hdr, 88, n_t, 128, tok_off, len(tok_blob))
    stops = cfg.get("stops", [257, 258])
    struct.pack_into("<I", hdr, 104, len(stops))
    for i, s in enumerate(stops):
        struct.pack_into("<I", hdr, 108 + 4 * i, s)
    with open(path, "wb") as f:
        f.write(hdr)
        for role, layer, rows, cols, bits, grp, doff, dsize in entries:
            f.write(struct.pack("<IIIIIIII", role, layer, rows, cols, bits, grp, doff, dsize))
        f.write(tok_blob)
        f.write(b"\0" * (data_off - f.tell()))
        for _, _, _, _, _, _, blob in tensors:
            f.write(blob)
            f.write(b"\0" * ((-f.tell()) & 31))


def qblock(rng, shape, bits, group=32, scale=0.08):
    w = (rng.standard_normal(shape) * scale).astype(np.float32)
    blk, _ = quantize_matrix(w, bits, group=group)
    return blk


def make_test_model(path, bits=4, embed_bits=None, n_layers=2, n_heads=4, n_kv_heads=2,
                    head_dim=16, mlp_dim=128, vocab_size=512, tie=True, sliding_window=0,
                    seed=1, tied_bits_mix=False, group=32, gpu=0):
    rng = np.random.default_rng(seed)
    embed_bits = embed_bits or bits
    dim = n_heads * head_dim
    q_dim = dim
    kv_dim = n_kv_heads * head_dim
    cfg = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
               mlp_dim=mlp_dim, vocab_size=vocab_size, tie_embeddings=1 if tie else 0,
               sliding_window=sliding_window, max_seq=256, rope_theta=10000.0, rms_eps=1e-5,
               stops=[257, 258], eos_id=257, chat_format=1, im_start_id=256, im_end_id=257)
    tok = build_tokenizer_bytes(vocab_size if vocab_size >= 259 else 259)
    tensors = []

    def qt(role, layer, rows, cols, b):
        nonlocal rng
        if gpu:
            W = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
            q, a, bb, _ = quantize_row_tex(W, gpu)
            blk, _ = tex_block(q, a, bb, gpu)
            tensors.append((role, layer, rows, cols, gpu, 0, blk))
            return
        blk = qblock(rng, (rows, cols), b, group)
        grp = group if b in (2, 3, 4) else 0
        tensors.append((role, layer, rows, cols, b, grp, blk))

    qt(ROLE["EMBED"], NO_LAYER, vocab_size, dim, embed_bits)
    tensors.append((ROLE["OUT_NORM"], NO_LAYER, 1, dim, 32, 0,
                    (1.0 + 0.1 * rng.standard_normal(dim)).astype("<f4").tobytes()))
    if not tie:
        qt(ROLE["LM_HEAD"], NO_LAYER, vocab_size, dim, bits)
    for l in range(n_layers):
        lb = bits
        if tied_bits_mix and l == 0:
            lb = 8
        norm = lambda: (1.0 + 0.1 * rng.standard_normal(dim)).astype("<f4").tobytes()
        tensors.append((ROLE["ATTN_NORM"], l, 1, dim, 32, 0, norm()))
        qt(ROLE["WQ"], l, q_dim, dim, lb)
        qt(ROLE["WK"], l, kv_dim, dim, lb)
        qt(ROLE["WV"], l, kv_dim, dim, lb)
        qt(ROLE["WO"], l, dim, q_dim, lb)
        tensors.append((ROLE["FFN_NORM"], l, 1, dim, 32, 0, norm()))
        qt(ROLE["WGATE"], l, mlp_dim, dim, lb)
        qt(ROLE["WUP"], l, mlp_dim, dim, lb)
        qt(ROLE["WDOWN"], l, dim, mlp_dim, lb)
    write_wlm(path, cfg, tensors, tok)
    return cfg


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--embed-bits", type=int, default=0)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--hd", type=int, default=16)
    ap.add_argument("--mlp", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--untied", action="store_true")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--group", type=int, default=32, choices=[32, 64])
    ap.add_argument("--gpu", type=int, default=0, choices=[0, 16, 17])
    a = ap.parse_args()
    make_test_model(a.out, bits=a.bits, embed_bits=a.embed_bits or a.bits, n_layers=a.layers,
                    n_heads=a.heads, n_kv_heads=a.kv, head_dim=a.hd, mlp_dim=a.mlp, vocab_size=a.vocab,
                    tie=not a.untied, sliding_window=a.window, seed=a.seed, group=a.group, gpu=a.gpu)
    print("wrote", a.out)
