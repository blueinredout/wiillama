# -*- coding: utf-8 -*-
"""Generate paired-single kernel test vectors for the Wii test harness."""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from wlpack import quantize_matrix, dequant_block  # noqa: E402

rng = np.random.default_rng(12345)
cases = []


def add_case(bits, group, cols, scale=0.08, zero=False, weight_scale=None):
    if zero:
        W = np.zeros((1, cols), np.float32)
    else:
        W = (rng.standard_normal((1, cols)) * scale).astype(np.float32)
        if weight_scale is not None:
            W *= weight_scale
    block, _ = quantize_matrix(W, bits, group=group, lsq=False)
    rb = len(block)
    if bits == 8:
        arg = cols
        pcols = (cols + 1) & ~1
        x = rng.standard_normal(pcols).astype(np.float32)
        if pcols > cols:
            x[cols:] = 0.0
        xsum = np.zeros(2, np.float32)
        xsum[0] = x[:cols].sum()
    else:
        ng = (cols + group - 1) // group
        arg = ng
        pcols = ng * group
        x = rng.standard_normal(pcols).astype(np.float32)
        x[cols:] = 0.0            # engine prep_x zero-pads the tail of the last group
        xsum = np.zeros(2 * ng, np.float32)
        xsum[0::2] = x.reshape(ng, group).sum(1)
    D = dequant_block(block, 1, cols, bits, group)
    exp = float(np.dot(D.ravel().astype(np.float64), x[:cols].astype(np.float64)))
    cases.append((bits, group, arg, block, x, xsum, exp))


for bits in (2, 3, 4):
    for group in (32, 64):
        for ng in (1, 2, 3, 5, 7):
            add_case(bits, group, ng * group)
            add_case(bits, group, ng * group - 11)
            add_case(bits, group, ng * group - 1)
        add_case(bits, group, 5 * group, scale=0.4)
        add_case(bits, group, 2 * group, zero=True)
for cols in (8, 64, 96, 130, 288, 576):
    add_case(8, 0, cols, scale=0.05)

out = bytearray()
out += struct.pack("<II", 0x574C5631, len(cases))
for bits, group, arg, block, x, xsum, exp in cases:
    rb = len(block)
    out += struct.pack("<IIIIIIIf", bits, group, arg, rb, len(x), len(xsum), 0, exp)
    out += block + b"\0" * ((-len(block)) & 3)
    out += np.asarray(x, "<f4").tobytes()
    out += np.asarray(xsum, "<f4").tobytes()
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "wiitest", "vectors.bin")
os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "wb") as f:
    f.write(out)
print("wrote", dst, len(cases), "cases,", len(out), "bytes")
