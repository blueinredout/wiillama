#!/usr/bin/env python3
"""Convert a HuggingFace Llama/Mistral/SmolLM checkpoint to the .wlm format.

  python tools/convert.py <hf_dir_or_repo_id> <out.wlm> [--bits 3] [--group 32]
                          [--embed-bits 4] [--calib tools/data/calib.txt]
                          [--gpu4 | --gpu8]

Weight groups of G=32/64 share an affine grid w = rscale*s*q + rmin*z, fitted
by least squares weighted by the mean squared activation of each input column
(calibration text).  --gpu4/--gpu8 emit per-row affine weights directly in GX
texture layout (bits 16/17).
"""
import argparse
import io
import json
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wlpack import quantize_matrix, quantize_row_tex, tex_block, dequant_block  # noqa: E402

ROLE = dict(EMBED=1, OUT_NORM=2, LM_HEAD=3, ATTN_NORM=4, WQ=5, WK=6, WV=7, WO=8,
            FFN_NORM=9, WGATE=10, WUP=11, WDOWN=12)
NO_LAYER = 0xFFFFFFFF
DEFAULT_CALIB = os.path.join(HERE, "data", "calib.txt")


def load_config(model_dir):
    with io.open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    archs = cfg.get("architectures") or []
    if cfg.get("model_type") not in ("llama", "mistral", "qwen2") and not any("Llama" in a for a in archs):
        raise SystemExit("unsupported architecture: %s / %s" % (cfg.get("model_type"), archs))
    if cfg.get("rope_scaling") not in (None, {}):
        raise SystemExit("rope_scaling is not supported")
    if cfg.get("attention_bias") or cfg.get("mlp_bias"):
        raise SystemExit("biases are not supported")
    if cfg.get("hidden_act", "silu") != "silu":
        raise SystemExit("only SiLU MLPs are supported")
    if cfg.get("model_type") == "qwen2":
        raise SystemExit("Qwen2 uses q/k/v biases; not supported")
    return cfg


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def build_tokenizer(model_dir, vocab_size):
    with io.open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    if tj.get("normalizer") is not None:
        raise SystemExit("tokenizers with a normalizer are not supported")
    if tj["model"]["type"] != "BPE":
        raise SystemExit("only BPE tokenizers are supported")
    vocab = tj["model"]["vocab"]
    if len(vocab) != vocab_size:
        raise SystemExit("vocab size mismatch: model %d vs tokenizer %d" % (vocab_size, len(vocab)))
    if vocab_size > 65535:
        raise SystemExit("vocab_size must fit in 16 bits")
    id2tok = {v: k for k, v in vocab.items()}
    added = {a["id"]: a for a in tj.get("added_tokens", [])}
    dec = {v: k for k, v in bytes_to_unicode().items()}
    pieces, specials = [], []
    for i in range(vocab_size):
        if i in added:
            a = added[i]
            piece = a["content"].encode("utf-8")
            pieces.append(piece)
            if a.get("special", False) and piece:
                specials.append((i, piece))
        else:
            tok = id2tok.get(i)
            if tok is None:
                raise SystemExit("token id %d missing from vocab" % i)
            try:
                pieces.append(bytes(dec[c] for c in tok))
            except KeyError:
                raise SystemExit("token %d (%r) is not byte-level encoded" % (i, tok))
    byte_ids = np.full(256, 0xFFFF, dtype="<u2")
    seen = np.zeros(256, dtype=bool)
    for i, piece in enumerate(pieces):
        if len(piece) == 1 and i not in added and not seen[piece[0]]:
            byte_ids[piece[0]] = i
            seen[piece[0]] = True
    if not seen.all():
        print("[convert] note: %d bytes have no single-byte token (skipped like HF tokenizers)" % int((~seen).sum()))
    merges = tj["model"]["merges"]
    if len(merges) > 65535:
        raise SystemExit("too many merges for 16-bit ranks")
    mlist = []
    for rank, m in enumerate(merges):
        a_str, b_str = m.split(" ") if isinstance(m, str) else (m[0], m[1])
        a_id, b_id = vocab[a_str], vocab[b_str]
        merged_id = vocab.get(a_str + b_str)
        if merged_id is None:
            raise SystemExit("merge %r has no merged token" % (m,))
        if max(a_id, b_id, merged_id, rank) > 65535:
            raise SystemExit("ids/ranks exceed 16 bits")
        mlist.append((a_id | (b_id << 16), merged_id | (rank << 16)))
    mlist.sort(key=lambda x: x[0])
    vblob, voff = bytearray(), [0]
    for piece in pieces:
        vblob += piece
        voff.append(len(vblob))
    sblob, sp = bytearray(), []
    for idx, piece in specials:
        sp.append((idx, len(sblob), len(piece)))
        sblob += piece
    sp.sort(key=lambda x: -x[2])
    out = bytearray()
    out += struct.pack("<IIII", 0, vocab_size, len(mlist), len(sp))
    out += byte_ids.tobytes()
    out += np.asarray(voff, dtype="<u4").tobytes()
    for ab, mr in mlist:
        out += struct.pack("<II", ab, mr)
    for idx, off, ln in sp:
        out += struct.pack("<III", idx, off, ln)
    out += struct.pack("<II", len(vblob), len(sblob))
    out += vblob + sblob
    while len(out) & 3:
        out += b"\0"
    return bytes(out), dict(n_vocab=vocab_size, n_merges=len(mlist), n_specials=len(sp), specials=specials)


def collect_alpha(model_dir, calib_text, max_tokens=1024, seq=256):
    """Per-linear input column mean-square activation (importance weights)."""
    from transformers import AutoModelForCausalLM
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    ids = tk.encode(calib_text, add_special_tokens=False).ids[:max_tokens]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(dev).eval()
    acc = {}
    hooks = []

    def mk(name):
        def hook(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            s = acc.setdefault(name, [0, torch.zeros(x.shape[1], device=x.device)])
            s[0] += x.shape[0]
            s[1] += (x * x).sum(0)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            hooks.append(mod.register_forward_hook(mk(name)))
    with torch.no_grad():
        for i in range(0, len(ids), seq):
            chunk = ids[i:i + seq]
            if len(chunk) < 4:
                break
            model(torch.tensor([chunk], device=dev))
    for h in hooks:
        h.remove()
    alpha = {k: (v[1] / max(1, v[0])).cpu().numpy().astype(np.float32) for k, v in acc.items()}
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return alpha, len(ids)


def load_state(model_dir):
    from safetensors import safe_open
    path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(path):
        raise SystemExit("model.safetensors not found in %s" % model_dir)
    return safe_open(path, framework="pt", device="cpu")


def get_weight(handle, name):
    if name not in handle.keys():
        return None
    return handle.get_tensor(name).float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=3, choices=[2, 3, 4, 8])
    ap.add_argument("--embed-bits", type=int, default=0, choices=[0, 2, 3, 4, 8])
    ap.add_argument("--head-bits", type=int, default=0, choices=[0, 2, 3, 4, 8])
    ap.add_argument("--group", type=int, default=32, choices=[32, 64])
    ap.add_argument("--calib", default=DEFAULT_CALIB, help="calibration text file, or 'none'")
    ap.add_argument("--calib-tokens", type=int, default=1024)
    ap.add_argument("--no-lsq", action="store_true")
    ap.add_argument("--ctx", type=int, default=0)
    ap.add_argument("--gpu4", action="store_true",
                    help="store all matrices as GX I4 textures (per-row 4-bit, TEV GPU path)")
    ap.add_argument("--gpu8", action="store_true",
                    help="store all matrices as GX RGBA8 textures (per-row 8-bit, TEV GPU path)")
    args = ap.parse_args()
    if args.gpu4 and args.gpu8:
        raise SystemExit("choose one of --gpu4 / --gpu8")
    gpu_bits = 16 if args.gpu4 else (17 if args.gpu8 else 0)

    model_dir = args.model
    if not os.path.isdir(model_dir):
        from huggingface_hub import snapshot_download
        print("downloading %s ..." % model_dir, flush=True)
        model_dir = snapshot_download(model_dir, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    cfg = load_config(model_dir)
    dim = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg.get("num_key_value_heads", n_heads)
    head_dim = cfg.get("head_dim") or (dim // n_heads)
    mlp = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    max_seq = args.ctx or cfg.get("max_position_embeddings", 2048)
    theta = float(cfg.get("rope_theta", 10000.0))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    window = cfg.get("sliding_window") or 0
    tie = bool(cfg.get("tie_word_embeddings", False))
    embed_bits = args.embed_bits or args.bits
    head_bits = args.head_bits or args.bits
    if n_heads * head_dim != dim:
        raise SystemExit("q_dim != hidden_size is not supported")

    tok_blob, tok_info = build_tokenizer(model_dir, vocab)
    specials = {piece.decode("utf-8", "ignore"): idx for idx, piece in tok_info["specials"]}
    im_start = specials.get("<|im_start|>", 0xFFFFFFFF)
    im_end = specials.get("<|im_end|>", 0xFFFFFFFF)
    chat_format = 1 if (im_start != 0xFFFFFFFF and im_end != 0xFFFFFFFF) else 0
    eos_cfg = cfg.get("eos_token_id", 2)
    eos_list = eos_cfg if isinstance(eos_cfg, list) else [eos_cfg]
    eos = eos_list[0]
    bos = cfg.get("bos_token_id", eos)
    pad = cfg.get("pad_token_id", eos)
    stops = []
    for s in eos_list + ([im_end] if chat_format else []) + ([0] if 0 < vocab else []):
        if isinstance(s, int) and 0 <= s < vocab and s not in stops:
            stops.append(s)
    stops = stops[:4]

    alpha = {}
    if args.calib and args.calib.lower() != "none":
        calib_path = args.calib
        if not os.path.exists(calib_path):
            raise SystemExit("calibration text not found: %s (use --calib none to disable)" % calib_path)
        text = io.open(calib_path, encoding="utf-8").read()
        alpha, n_cal = collect_alpha(model_dir, text, args.calib_tokens)
        print("[convert] calibration: %d tokens, stats for %d linears" % (n_cal, len(alpha)), flush=True)
    else:
        print("[convert] WARNING: no calibration; 3-bit quality will be poor", flush=True)

    sf = load_state(model_dir)
    ents = []
    tot = dict(sse=0.0, ss=0.0, wsse=0.0, wss=0.0, wbytes=0, params=0)

    def add_matrix(role, layer, name, bits, alpha_key):
        W = get_weight(sf, name)
        if W is None:
            raise SystemExit("missing tensor %s" % name)
        W = np.ascontiguousarray(W, dtype=np.float32)
        al = alpha.get(alpha_key) if alpha_key else None
        if al is not None and al.size != W.shape[1]:
            al = None
        if bits in (16, 17):
            q, a, b, st = quantize_row_tex(W, bits, al)
            block, geom = tex_block(q, a, b, bits)
        elif bits == 8:
            block, st = quantize_matrix(W, 8, args.group, alpha=None, lsq=False)
        else:
            block, st = quantize_matrix(W, bits, args.group, alpha=al, lsq=not args.no_lsq)
        D = dequant_block(block, W.shape[0], W.shape[1], bits, args.group)
        diff2 = (W.astype(np.float64) - D.astype(np.float64)) ** 2
        sse = float(diff2.sum())
        rel = (sse / st["ss"]) ** 0.5 if st["ss"] > 0 else 0.0
        if al is not None:
            w = al.astype(np.float64)[None, :]
            wsse = float((diff2 * w).sum())
            wss = float(((W.astype(np.float64) ** 2) * w).sum())
            wrel = (wsse / wss) ** 0.5 if wss > 0 else 0.0
            tot["wsse"] += wsse
            tot["wss"] += wss
        else:
            wrel = rel
        tot["sse"] += sse
        tot["ss"] += st["ss"]
        tot["wbytes"] += len(block)
        tot["params"] += W.size
        ents.append((role, layer, W.shape[0], W.shape[1], bits, block))
        qlabel = {16: "I4", 17: "T8"}.get(bits, "q%d" % bits)
        print("  %-46s %5dx%-5d %-3s %-4s %8.1f KB  rel %.4f (weighted %.4f)" %
              (name, W.shape[0], W.shape[1], qlabel, ("g%d" % args.group) if bits in (2, 3, 4) else "",
               len(block) / 1024.0, rel, wrel), flush=True)

    def add_norm(role, layer, name):
        w = get_weight(sf, name)
        if w is None:
            raise SystemExit("missing tensor %s" % name)
        w = np.ascontiguousarray(w, dtype="<f4").ravel()
        if w.size != dim:
            raise SystemExit("norm %s has wrong size" % name)
        ents.append((role, layer, 1, dim, 32, w.tobytes()))

    print("[convert] embedding / head", flush=True)
    add_matrix(ROLE["EMBED"], NO_LAYER, "model.embed_tokens.weight", gpu_bits or embed_bits, "lm_head")
    add_norm(ROLE["OUT_NORM"], NO_LAYER, "model.norm.weight")
    if not tie:
        add_matrix(ROLE["LM_HEAD"], NO_LAYER, "lm_head.weight", gpu_bits or head_bits, "lm_head")

    for l in range(n_layers):
        p = "model.layers.%d." % l
        print("[convert] layer %d/%d" % (l + 1, n_layers), flush=True)
        lb = gpu_bits or args.bits
        add_norm(ROLE["ATTN_NORM"], l, p + "input_layernorm.weight")
        add_matrix(ROLE["WQ"], l, p + "self_attn.q_proj.weight", lb, p + "self_attn.q_proj")
        add_matrix(ROLE["WK"], l, p + "self_attn.k_proj.weight", lb, p + "self_attn.k_proj")
        add_matrix(ROLE["WV"], l, p + "self_attn.v_proj.weight", lb, p + "self_attn.v_proj")
        add_matrix(ROLE["WO"], l, p + "self_attn.o_proj.weight", lb, p + "self_attn.o_proj")
        add_norm(ROLE["FFN_NORM"], l, p + "post_attention_layernorm.weight")
        add_matrix(ROLE["WGATE"], l, p + "mlp.gate_proj.weight", lb, p + "mlp.gate_proj")
        add_matrix(ROLE["WUP"], l, p + "mlp.up_proj.weight", lb, p + "mlp.up_proj")
        add_matrix(ROLE["WDOWN"], l, p + "mlp.down_proj.weight", lb, p + "mlp.down_proj")

    n_t = len(ents)
    table_off = 128
    tok_off = table_off + n_t * 32
    data_off = (tok_off + len(tok_blob) + 31) & ~31
    entries, blobs = [], []
    off = data_off
    for role, layer, rows, cols, bits, blob in ents:
        entries.append((role, layer, rows, cols, bits, off, len(blob)))
        blobs.append(blob)
        off += len(blob)
        off = (off + 31) & ~31
    file_size = off
    hdr = bytearray(128)
    hdr[0:4] = b"WLM1"
    struct.pack_into("<III", hdr, 4, 1, file_size, 128)
    struct.pack_into("<IIIIIII", hdr, 16, dim, n_layers, n_heads, n_kv, head_dim, mlp, vocab)
    struct.pack_into("<I", hdr, 44, max_seq)
    struct.pack_into("<f", hdr, 48, theta)
    struct.pack_into("<f", hdr, 52, eps)
    struct.pack_into("<I", hdr, 56, window)
    struct.pack_into("<I", hdr, 60, 1 if tie else 0)
    struct.pack_into("<IIII", hdr, 64, bos, eos, pad, chat_format)
    struct.pack_into("<II", hdr, 80, im_start, im_end)
    struct.pack_into("<IIII", hdr, 88, n_t, table_off, tok_off, len(tok_blob))
    struct.pack_into("<I", hdr, 104, len(stops))
    for i, s in enumerate(stops):
        struct.pack_into("<I", hdr, 108 + 4 * i, s)

    with open(args.out, "wb") as f:
        f.write(hdr)
        for role, layer, rows, cols, bits, doff, dsize in entries:
            grp = args.group if bits in (2, 3, 4) else 0
            f.write(struct.pack("<IIIIIIII", role, layer, rows, cols, bits, grp, doff, dsize))
        f.write(tok_blob)
        f.write(b"\0" * (data_off - f.tell()))
        for blob in blobs:
            f.write(blob)
            f.write(b"\0" * ((-f.tell()) & 31))

    bpw = args.bits + (16.0 / args.group if args.bits != 8 else 0.0)
    wrel = (tot["wsse"] / tot["wss"]) ** 0.5 if tot["wss"] > 0 else 0.0
    print("[convert] wrote %s: %.2f MB total, weight blocks %.2f MB (%.2f M params, %.2f bpw avg), weighted rel.err %.4f" %
          (args.out, file_size / 1048576.0, tot["wbytes"] / 1048576.0, tot["params"] / 1e6,
           tot["wbytes"] * 8.0 / max(1, tot["params"]), wrel))
    print("[convert] tokenizer: %d vocab, %d merges, %d specials; chat_format=%d; ctx=%d" %
          (tok_info["n_vocab"], tok_info["n_merges"], tok_info["n_specials"], chat_format, max_seq))


if __name__ == "__main__":
    main()
