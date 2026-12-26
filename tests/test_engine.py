# -*- coding: utf-8 -*-
"""Compare the C engine (host build) against the PyTorch reference on random models."""
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)

from ref import WlmModel  # noqa: E402
from make_test_model import make_test_model  # noqa: E402


def find_exe():
    env = os.environ.get("WIILLAMA_HOST")
    if env:
        return env
    for name in ("wiillama-host.exe", "wiillama-host"):
        path = os.path.join(ROOT, "build", name)
        if os.path.exists(path):
            return path
    return os.path.join(ROOT, "build", "wiillama-host")


EXE = find_exe()
OUTDIR = os.path.join(ROOT, "build", "test_models")
os.makedirs(OUTDIR, exist_ok=True)


def run_exe(args):
    p = subprocess.run([EXE] + args, capture_output=True, timeout=600)
    return p.stdout, p.stderr.decode("utf-8", "replace"), p.returncode


def parse_logits(stdout):
    for line in stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("LOGITS"):
            return np.array([float(x) for x in line.split()[1:]], dtype=np.float64)
    raise RuntimeError("no LOGITS in output")


def parse_ids(stderr):
    for line in stderr.splitlines():
        if line.startswith("IDS"):
            return [int(x) for x in line.split()[1:]]
    raise RuntimeError("no IDS in stderr:\n" + stderr)


def check_case(name, **kw):
    path = os.path.join(OUTDIR, name + ".wlm")
    make_test_model(path, **kw)
    prompt = "hello world"
    ids = list(prompt.encode())
    ref = WlmModel(path)
    out, err, rc = run_exe([path, "-p", prompt, "--logits", "512"])
    if rc != 0:
        raise RuntimeError("exe failed: " + err)
    cl = parse_logits(out)
    test_forward(ref, path, ids, cl, name)

    n_gen = 12
    out, err, rc = run_exe([path, "-p", prompt, "--greedy", "--max", str(n_gen), "--ids", "--repeat", "1.0"])
    if rc != 0:
        raise RuntimeError("exe failed: " + err)
    cids = parse_ids(err)
    rids = []
    seq = list(ids)
    with torch.no_grad():
        for _ in range(n_gen):
            lg = ref.forward(seq)
            t = int(torch.argmax(lg).item())
            if t in (257, 258):
                break
            rids.append(t)
            seq.append(t)
    ok = cids == rids
    print("  greedy ids match:", ok, "| C:", cids[:8], "| ref:", rids[:8])
    if not ok:
        raise AssertionError("greedy mismatch for " + name)


def test_forward(ref, path, ids, cl, name):
    with torch.no_grad():
        lg = ref.forward(ids).numpy().astype(np.float64)
    diff = np.abs(lg - cl)
    rel = diff.max() / (np.abs(lg).max() + 1e-6)
    print("  logits: max|diff|=%.4g  rel=%.3g  (ref max %.3g, range %.3g..%.3g)" %
          (diff.max(), rel, np.abs(lg).max(), lg.min(), lg.max()))
    ct = np.argsort(-cl)[:5]
    rt = np.argsort(-lg)[:5]
    print("  top5 C:", list(ct), " top5 ref:", list(rt))
    if rel > 0.08 and diff.max() > 3e-2:
        raise AssertionError("logits differ too much for " + name)


def main():
    cases = [
        ("q4_tie_gqa", dict(bits=4, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, mlp_dim=128,
                            vocab_size=512, tie=True, seed=1, group=32)),
        ("q3_untied_mha", dict(bits=3, embed_bits=4, n_layers=2, n_heads=2, n_kv_heads=2, head_dim=32,
                               mlp_dim=140, vocab_size=300, tie=False, seed=2, group=32)),
        ("q2_tie_window", dict(bits=2, n_layers=2, n_heads=4, n_kv_heads=1, head_dim=16, mlp_dim=96,
                               vocab_size=512, tie=True, sliding_window=5, seed=3, group=64)),
        ("q8_untied", dict(bits=8, embed_bits=8, n_layers=3, n_heads=3, n_kv_heads=3, head_dim=32,
                           mlp_dim=130, vocab_size=400, tie=False, seed=4, group=64)),
        ("mixed_q8q3", dict(bits=3, embed_bits=4, n_layers=3, n_heads=2, n_kv_heads=1, head_dim=16,
                            mlp_dim=64, vocab_size=512, tie=True, seed=5, tied_bits_mix=True, group=64)),
        ("q3_g32_pad", dict(bits=3, embed_bits=3, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=16,
                            mlp_dim=100, vocab_size=300, tie=True, seed=6, group=32)),
        ("gpu4_i4", dict(bits=4, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=16, mlp_dim=128,
                         vocab_size=512, tie=True, seed=7, gpu=16)),
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for name, kw in cases:
        if only and only not in name:
            continue
        print("==", name)
        check_case(name, **kw)
    print("ALL OK")


if __name__ == "__main__":
    main()
