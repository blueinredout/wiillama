# -*- coding: utf-8 -*-
"""Token-parity test: C tokenizer vs HuggingFace tokenizers on a converted model."""
import os
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TESTS = [
    "Hello world",
    "I have 123 apples and 42 oranges.",
    "a  b   c",
    "  leading and trailing  ",
    "line1\nline2\n\nline3\r\n",
    "don't it's I'll he'd we're I've you've they'll can't won't",
    "x=1+2*3; y = foo(bar, baz);",
    "hi!! what?! ok...",
    "The quick brown fox jumps over the lazy dog.",
    "Caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u2014 \u00fcber",
    "smile \U0001F600 ok \U0001F680",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "<|im_start|>user\nhi<|im_end|>\n",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "Numbers: 0 1 22 333 4444 55555 1234567890",
    "tabs\tand  spaces   here",
    "a   \n b",
    "\n\n\n",
    "   ",
    " 's",
    "Hello, world! How are you today?",
    "{\"key\": [1, 2, 3], \"nested\": {\"a\": true}}",
]


def find_exe():
    env = os.environ.get("WIILLAMA_HOST")
    if env:
        return env
    for name in ("wiillama-host.exe", "wiillama-host"):
        path = os.path.join(ROOT, "build", name)
        if os.path.exists(path):
            return path
    return os.path.join(ROOT, "build", "wiillama-host")


def load_tokenizer(src):
    if os.path.isdir(src):
        return Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
    return Tokenizer.from_pretrained(src)


def main():
    model = os.environ.get("WIILLAMA_MODEL", os.path.join(ROOT, "build", "models", "smollm2-135m-q3g32.wlm"))
    hf = os.environ.get("WIILLAMA_HF", "HuggingFaceTB/SmolLM2-135M-Instruct")
    if len(sys.argv) > 1:
        model = sys.argv[1]
    if len(sys.argv) > 2:
        hf = sys.argv[2]
    tk = load_tokenizer(hf)
    exe = find_exe()
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "tok.txt")
        for s in TESTS:
            with open(tmp, "wb") as f:
                f.write(s.encode("utf-8"))
            p = subprocess.run([exe, model, "--tokenize-file", tmp], capture_output=True, timeout=60)
            line = p.stdout.decode("utf-8", "replace")
            if not line.startswith("IDS"):
                print("FAIL (no IDS) for", ascii(s), p.stderr.decode("utf-8", "replace")[-300:])
                bad += 1
                continue
            cids = [int(x) for x in line.split()[1:]]
            ref = tk.encode(s, add_special_tokens=False).ids
            if cids != ref:
                bad += 1
                print("MISMATCH", ascii(s))
                ref_toks = tk.encode(s, add_special_tokens=False).tokens
                print("   ref:", list(zip(ref_toks, ref))[:24])
                print("   C  :", cids[:24])
            else:
                print("ok", ascii(s)[:60])
    print("tokenizer mismatches:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
