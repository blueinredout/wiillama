# -*- coding: utf-8 -*-
"""Perplexity of a .wlm model (or an HF checkpoint) on a text corpus."""
import argparse
import io
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref import WlmModel  # noqa: E402

DEFAULT_HF = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_TEXT = os.path.join(HERE, "data", "eval.txt")


def get_ids(text_file, n_tokens, hf):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(hf)
    with io.open(text_file, encoding="utf-8") as f:
        txt = f.read()
    return tk(txt, add_special_tokens=False).input_ids[:n_tokens]


def eval_hf(ids, ctx, threads, hf):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    model.eval()
    nll_sum, ntok = 0.0, 0
    t0 = time.time()
    start = 0
    while start < len(ids):
        win = ids[start:start + ctx]
        if len(win) < 8:
            break
        x = torch.tensor([win], dtype=torch.long)
        with torch.no_grad():
            lg = model(x).logits[0, :-1].float()
        lp = torch.log_softmax(lg, dim=-1)
        tgt = torch.tensor(win[1:], dtype=torch.long)
        nll_sum += -lp[torch.arange(len(tgt)), tgt].sum().item()
        ntok += len(tgt)
        print("  win %d..%d ppl %.3f (%.1fs)" % (start, start + len(win), math.exp(nll_sum / ntok), time.time() - t0), flush=True)
        start += ctx
    return math.exp(nll_sum / ntok), ntok


def eval_wlm(path, ids, ctx, threads, kv_emu=True):
    torch.set_num_threads(threads)
    m = WlmModel(path)
    nll_sum, ntok = 0.0, 0
    t0 = time.time()
    start = 0
    while start < len(ids):
        win = ids[start:start + ctx]
        if len(win) < 8:
            break
        with torch.no_grad():
            lg = m.forward(win, all_logits=True, kv_emu=kv_emu)[:-1].float()
        lp = torch.log_softmax(lg, dim=-1)
        tgt = torch.tensor(win[1:], dtype=torch.long)
        nll_sum += -lp[torch.arange(len(tgt)), tgt].sum().item()
        ntok += len(tgt)
        print("  win %d..%d ppl %.3f (%.1fs)" % (start, start + len(win), math.exp(nll_sum / ntok), time.time() - t0), flush=True)
        start += ctx
    return math.exp(nll_sum / ntok), ntok


def main():
    ap = argparse.ArgumentParser(description="Perplexity of a .wlm model or HF checkpoint")
    ap.add_argument("model", help="path to .wlm, or 'hf' for the original checkpoint")
    ap.add_argument("--hf", default=DEFAULT_HF, help="HF checkpoint directory or hub id (tokenizer, and model for 'hf')")
    ap.add_argument("--text", default=DEFAULT_TEXT, help="UTF-8 text file")
    ap.add_argument("--ntok", type=int, default=1022)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-kv-emu", action="store_true")
    args = ap.parse_args()
    ids = get_ids(args.text, args.ntok, args.hf)
    if args.model == "hf":
        ppl, n = eval_hf(ids, args.ctx, args.threads, args.hf)
    else:
        ppl, n = eval_wlm(args.model, ids, args.ctx, args.threads, not args.no_kv_emu)
    print("PPL %.3f over %d tokens (%s)" % (ppl, n, args.model))


if __name__ == "__main__":
    main()
