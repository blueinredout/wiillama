# -*- coding: utf-8 -*-
"""Reference implementation of the .wlm format numerics in PyTorch.

Loads the quantized weights lazily row-by-row and provides a Llama-architecture
forward pass (GQA, RoPE rotate-half, RMSNorm, SwiGLU, causal attention with
optional sliding window and optional int8 KV-cache emulation).
"""
import struct
import numpy as np
import torch

from wlpack import dequant_block

ROLE = dict(EMBED=1, OUT_NORM=2, LM_HEAD=3, ATTN_NORM=4, WQ=5, WK=6, WV=7, WO=8,
            FFN_NORM=9, WGATE=10, WUP=11, WDOWN=12)
def _f32(b, off):
    return struct.unpack_from("<f", b, off)[0]


def _u32(b, off):
    return struct.unpack_from("<I", b, off)[0]


class WlmModel:
    def __init__(self, path, device="cpu"):
        self.path = path
        self.dev = device
        with open(path, "rb") as f:
            data = f.read()
        self.raw = data
        h = data[:128]
        assert h[:4] == b"WLM1", "bad magic"
        self.cfg = dict(
            dim=_u32(h, 16), n_layers=_u32(h, 20), n_heads=_u32(h, 24),
            n_kv_heads=_u32(h, 28), head_dim=_u32(h, 32), mlp_dim=_u32(h, 36),
            vocab_size=_u32(h, 40), max_seq=_u32(h, 44), rope_theta=_f32(h, 48),
            rms_eps=_f32(h, 52), sliding_window=_u32(h, 56), tie_embeddings=_u32(h, 60),
            bos_id=_u32(h, 64), eos_id=_u32(h, 68), pad_id=_u32(h, 72),
            chat_format=_u32(h, 76), im_start_id=_u32(h, 80), im_end_id=_u32(h, 84),
            n_tensors=_u32(h, 88), table_off=_u32(h, 92), tok_off=_u32(h, 96),
            tok_size=_u32(h, 100), n_stops=_u32(h, 104),
            stops=[_u32(h, 108 + 4 * i) for i in range(4)])
        self.tensors = {}
        self.meta = []
        t = self.cfg["table_off"]
        for i in range(self.cfg["n_tensors"]):
            role, layer, rows, cols, bits, grp, doff, dsize = struct.unpack_from("<IIIIIIII", data, t + 32 * i)
            rec = dict(role=role, layer=layer, rows=rows, cols=cols, bits=bits, group=grp, off=doff, size=dsize)
            self.meta.append(rec)
            self.tensors[(role, layer)] = rec
        # decoder for weights: dequantize on demand, memoized
        self.cache = {}

    def block(self, role, layer):
        return self.raw[self.tensors[(role, layer)]["off"]:][:self.tensors[(role, layer)]["size"]]

    def norm(self, role, layer):
        t = self.tensors[(role, layer)]
        assert t["bits"] == 32
        return torch.from_numpy(np.frombuffer(self.block(role, layer), "<f4").astype(np.float32).copy()).to(self.dev)

    def dequant(self, role, layer):
        t = self.tensors[(role, layer)]
        r, c, bits = t["rows"], t["cols"], t["bits"]
        arr = dequant_block(self.block(role, layer), r, c, bits, t["group"] or 32)
        return torch.from_numpy(arr.astype(np.float32)).to(self.dev)

    @staticmethod
    def _q8(t):
        """Emulate the engine's symmetric int8 KV quantization (round half away from zero)."""
        amax = t.abs().amax(-1, keepdim=True)
        tiny = amax < 1e-8
        s = (amax / 127.0).clamp_min(1e-8)
        x = t / s
        q = torch.where(x >= 0, torch.floor(x + 0.5), torch.ceil(x - 0.5)).clamp(-127, 127)
        q = torch.where(tiny, torch.zeros_like(q), q)
        return q * s

    def forward(self, ids, all_logits=False, kv_emu=True, dtype=torch.float32):
        c = self.cfg
        dim, nh, nkv, hd = c["dim"], c["n_heads"], c["n_kv_heads"], c["head_dim"]
        half = hd // 2
        grp = nh // nkv
        T = len(ids)
        dev = self.dev
        ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
        embed = self.dequant(ROLE["EMBED"], 0xFFFFFFFF)
        x = embed[ids_t].clone()  # [T, dim]
        pos = torch.arange(T, dtype=torch.float32, device=dev)
        inv = torch.tensor([c["rope_theta"] ** (-i / half) for i in range(half)], dtype=torch.float32, device=dev)
        ang = pos[:, None] * inv[None, :]
        cos = torch.cos(ang)[:, None, :]   # [T,1,half]
        sin = torch.sin(ang)[:, None, :]

        def rope(t):  # [T, H, hd]
            a = t[..., :half]
            b = t[..., half:]
            return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)

        def rms(v, w):
            return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + c["rms_eps"]) * w

        mask = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        if c["sliding_window"]:
            idx = torch.arange(T, device=dev)
            mask &= (idx[:, None] - idx[None, :]) < c["sliding_window"]

        for l in range(c["n_layers"]):
            an = self.norm(ROLE["ATTN_NORM"], l)
            h = rms(x, an)
            wq = self.dequant(ROLE["WQ"], l)
            wk = self.dequant(ROLE["WK"], l)
            wv = self.dequant(ROLE["WV"], l)
            wo = self.dequant(ROLE["WO"], l)
            q = (h @ wq.T).view(T, nh, hd)
            k = (h @ wk.T).view(T, nkv, hd)
            v = (h @ wv.T).view(T, nkv, hd)
            q = rope(q)
            k = rope(k)
            if kv_emu:
                km, vm = self._q8(k), self._q8(v)
            else:
                km, vm = k, v
            # [nh, T, hd] by repeating kv heads
            qh = q.transpose(0, 1)  # [nh,T,hd]
            kh = km.transpose(0, 1).repeat_interleave(grp, dim=0)
            vh = vm.transpose(0, 1).repeat_interleave(grp, dim=0)
            sc = torch.matmul(qh, kh.transpose(1, 2)) / (hd ** 0.5)
            sc = sc.masked_fill(~mask[None, :, :], float("-inf"))
            p = torch.softmax(sc, dim=-1)
            o = torch.matmul(p, vh).transpose(0, 1).reshape(T, nh * hd)
            x = x + o @ wo.T
            fn = self.norm(ROLE["FFN_NORM"], l)
            h = rms(x, fn)
            wg = self.dequant(ROLE["WGATE"], l)
            wu = self.dequant(ROLE["WUP"], l)
            wd = self.dequant(ROLE["WDOWN"], l)
            g = h @ wg.T
            u = h @ wu.T
            x = x + (torch.nn.functional.silu(g) * u) @ wd.T

        xn = self.norm(ROLE["OUT_NORM"], 0xFFFFFFFF)
        h = rms(x, xn)
        head = embed if (c["tie_embeddings"] and (ROLE["LM_HEAD"], 0xFFFFFFFF) not in self.tensors) \
            else self.dequant(ROLE["LM_HEAD"], 0xFFFFFFFF)
        logits = h @ head.T
        return logits if all_logits else logits[-1]
