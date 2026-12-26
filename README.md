# wiillama

A from-scratch LLM inference engine for the Nintendo Wii (and a host CLI for
PC), built to be lean first: the file format, int8 KV cache and runtime are
sized so a **135M-parameter** instruction-tuned model fits and runs on the
console's 729 MHz PowerPC with 88 MB of RAM.

It includes a CPU **paired-single** kernel path for 2/3/4/8-bit group-quantized
weights, and a **GX/TEV GPU matvec** path that stores weights directly as GX
textures and evaluates dot products with the fixed-point TEV pipeline.

| Build (SmolLM2-135M-Instruct) | Weights | File | Wii context | RAM used | Demo turn* |
|---|---|---|---|---|---|
| CPU paired-single | 3-bit, group 32 | 59.4 MB | 1094 tokens | 74150 / 76601 KB | 47.36 s (0.15 tok/s) |
| GPU4 (GX I4 textures + TEV) | 4-bit per row, I4 | 66.7 MB | 616 tokens | 75106 / 76037 KB | **4.45 s (1.57 tok/s)** |

\* "What is the capital of France?" (37 prompt + 7 generated tokens = 44
forwards). Both builds answer **"The capital of France is Paris."** on the
emulated Wii (Dolphin 2609b). The GPU4 demo averages 101 ms per forward
including a one-time ~1.1 s cache write-back; steady state is ~75 ms/forward
(about 14x faster than the CPU 3-bit path).

```
gx: TEV GPU matvec ready
kernel=ppc-ps  ctx=616 tokens  KV=7363 KB  scratch=223 KB
RAM used: MEM1 20042 KB + MEM2 55064 KB = 75106 KB (of 76037 KB)
you> What is the capital of France?
bot> The capital of France is Paris.
[7 tokens in 4.45 s, 1.57 tok/s, 635.1 ms/tok]
```

## How a 135M model fits

- **Weight format** (`.wlm`, documented in [`docs/format.md`](docs/format.md)):
  per-tensor bit width (2, 3, 4, 8, or raw f32), groups of 32 or 64 weights
  sharing an affine grid. Rows are padded so every header is a legal
  paired-single float-pair load. 3-bit group-32 averages 3.64 bits/parameter
  including scales and headers.
- **Calibration-aware quantization**: per-group grids are fitted by
  column-weighted least squares, where each input column is weighted by its
  mean squared activation on about 1K tokens of calibration text. On
  SmolLM2-135M this gives PPL 25.33 for 3-bit group-32 (fp32: 17.19).
- **No duplicate weight copies**: GPU4 weights live in the model bytes in GX
  tiled texture layout and are read by the TEV directly. The only GPU
  allocations are the 128 KB command FIFO and a 384 KB EFB readback buffer.
- **int8 KV cache** with one fp32 scale per (layer, KV head, position):
  12,240 bytes/token for this model. On the Wii the cache size determines the
  usable context (1094 tokens for CPU 3-bit, 616 for GPU4).

Memory plan, SmolLM2-135M on Wii:

| Region | CPU 3-bit g32 | GPU4 I4 |
|---|---|---|
| weights (+ tokenizer/norms) | 59.4 MB (MEM2 + part of MEM1) | 66.7 MB (MEM2 + part of MEM1) |
| tokenizer | ~0.9 MB | ~0.9 MB |
| int8 KV cache | 13.1 MB @ 1094 tokens | 7.2 MB @ 616 tokens |
| activations + logits + scratch | 225 KB | 223 KB |
| GPU FIFO + EFB copy buffers | - | 512 KB |
| **total** | **74.2 MB of 76.6 MB** | **75.1 MB of 76.0 MB** |

## Measured results

**Perplexity** on the first 1022 tokens of *Pride and Prejudice*
(`tools/data/eval.txt`), 512-token windows, SmolLM2-135M-Instruct, evaluated
with `tools/eval_ppl.py`:

| Model | bits/param (avg) | PPL |
|---|---|---|
| original fp32 | 32 | 17.19 |
| 3-bit g32, column-weighted LSQ | 3.64 | 25.33 |
| GPU4: per-row 4-bit I4, exact dequantized weights | 4.10 | 25.77 |

The host CLI evaluates GPU4 tensors with the TEV software model; the PyTorch
reference used for the last row dequantizes the texture blocks exactly.

**GPU speed progression** (Dolphin, per forward pass, 44-forward demo):

| Version | reduce | wait+copy | issue | steady total |
|---|---|---|---|---|
| CPU paired-single, 3-bit g32 | - | - | - | 1076 ms |
| GPU v1: RGBA8 readback, scalar reduce | 1360 ms | 42 ms | 50 ms | ~1470 ms |
| + R8 EFB copy, raw BP writes, tile-order reduce | 197 ms | 11 ms | 24 ms* | 246 ms |
| + folded beta, paired-single reduce | 138 ms | 10.8 ms | 2.4 ms | ~165 ms |
| + `/256` high draw, wide128 PS reduce, PS attention/SwiGLU | **56.8 ms** | **10.8 ms** | **2.4 ms** | **~75 ms** |

\* issue includes one-time Dolphin JIT compilation in short profiles; the
44-forward app run shows 2.4 ms/forward.

The remaining steady-state time is dominated by the CPU reduce kernels
(41.6 ms tile8 + 13.6 ms wide for the tied lm_head). Each 2-pixel reduce step
is four instructions: two `psq_l` loads (u8 low byte, s8 high byte) and two
`ps_madd`.

## Design highlights

### CPU paired-single kernels (`src/wl_ppc.S`)

Leaf functions for PowerPC 750CL paired-single: `psq_l` quantized loads expand
weight bytes and activation float pairs, four FMA accumulators per row, and
per-group scale/offset applied once per group. 3-bit high bits are expanded
with a multiply-mask trick. Quantized activation prep and group sums live in
`src/wl_kernels.c`.

Attention (`wl_ppc_attn_dot`, `wl_ppc_attn_accum`) and SwiGLU
(`wl_ppc_swiglu`) also have paired-single kernels on the Wii; the portable C
implementations in `src/wl_ops.c` remain the reference and host path.

### GX/TEV GPU matvec (`wii/common/gx_matvec.c`)

Each 8-column pass of a weight matrix is computed by the TEV as a 16-stage
pipeline in two draws:

- **Product stages 0..7**: 8 weight columns (4-bit I4 texels expanded to
  `TEXC = 17*q`, or RGBA8 bytes) multiplied by re-quantized activation bytes
  held in KONST, accumulated into an exact 11-bit sum `S`.
- **Low draw (8 stages, unclamped)**: stores the low byte of `S` in the EFB.
- **High draw (16 stages, unclamped)**: the same product stages followed by
  eight arithmetic `>>1` stages; stores `floor(S/256)` as a two's-complement
  byte. Decode is simply `S = 256*(int8_t)hi + lo`, exact for `|S| <= 1016`.

Many passes are batched into EFB slots (up to 80 passes for `pw=4` layer
matrices; two passes for the 49152-row tied lm_head at `pw=128`), copied back
with `GX_CopyTex` in R8 (1 byte/pixel, I8-tiled) for T4 or RGBA8 for T8, and
reduced by the CPU:

- `wl_gx_reduce_t4_tile8_ps` for `pw=4` (`rows % 16 == 0`), 8 pair
  accumulators;
- `wl_gx_reduce_t4_wide128_ps` for `pw=128`, 16 pair accumulators over 32-row
  chunks;
- scalar fallbacks for other row counts and T8.

The TEV arithmetic model used for host testing and verification is
`wl_tex_matvec_tev` in `src/wl_tex.c`.

### Engine

- Single bump-allocated arena per bank; weights placed largest-first across
  MEM2 then MEM1; KV cache shrinks context in steps until it fits; scratch is
  one aligned block.
- Prompt reuse: `wl_set_prompt` keeps the longest common token prefix in the
  KV cache.
- Sampling: greedy/temperature, repetition penalty, top-k/top-p via bisection,
  min-p, xorshift32 RNG.
- GPT-2 byte-level BPE tokenizer with ChatML templating and greedy special
  token matching.

## Repository layout

```
src/                 portable C core + PPC assembly
  wl.h               public API
  wl_format.h        .wlm constants
  wl_internal.h      shared structures and prototypes
  wl_model.c         header, tensor table, bank placement, endian fix-up
  wl_kernels.c       reference row kernels, packing helpers, matvec driver
  wl_kernels_ppc.c   PPC kernel table and HID2/GQR setup
  wl_ppc.S           paired-single kernels (row dots, GX reduce, attention, SwiGLU)
  wl_ops.c           norms, RoPE, softmax, SwiGLU, int8 quant, attention, sampling
  wl_tokenizer.c     byte-level BPE tokenizer and ChatML templates
  wl_tex.c           GX texture layout, reference matvec, TEV software model
  wl_engine.c        memory planner, forward pass, KV cache, generation, chat
host/                PC CLI and platform helpers
wii/                 devkitPPC app
  source/main.c      console UI, keyboard/remote input, demo mode
  common/gx_matvec.c GX/TEV matvec engine
  common/wl_platform_wii.c
  test/              Wii test harness (logs through OSReport)
  build.sh, env.sh, Makefile, meta.xml
tools/
  convert.py         HF checkpoint -> .wlm
  wlpack.py          packing, quantization, GX texture layout helpers
  ref.py             PyTorch reference forward of .wlm
  eval_ppl.py        perplexity evaluation
  data/              calibration and evaluation text (public domain)
tests/
  test_engine.py     C engine vs PyTorch reference on synthetic models
  test_tokenizer.py  C tokenizer vs HuggingFace tokenizers
  make_test_model.py synthetic .wlm model generator
  gen_vectors.py     kernel test vectors for the Wii harness
docs/format.md       .wlm binary format specification
```

## Quick start (host)

Requirements: C11 compiler, GNU make (optional), Python 3 with `numpy`,
`torch`, `tokenizers`, `transformers`, `safetensors`, `huggingface_hub`.

```sh
make                      # builds build/wiillama-host
# or directly:
gcc -O2 -std=c11 -Isrc src/wl_kernels.c src/wl_model.c src/wl_ops.c \
    src/wl_tokenizer.c src/wl_engine.c src/wl_tex.c \
    host/wl_platform_host.c host/main.c -o build/wiillama-host -lm
```

Convert SmolLM2-135M-Instruct and chat:

```sh
# CPU 3-bit group 32 (59.4 MB)
python tools/convert.py HuggingFaceTB/SmolLM2-135M-Instruct \
    build/models/smollm2-135m-q3g32.wlm --bits 3 --group 32

# GPU4: per-row 4-bit GX I4 textures (66.7 MB)
python tools/convert.py HuggingFaceTB/SmolLM2-135M-Instruct \
    build/models/smollm2-135m-gpu4.wlm --gpu4

# chat (host: GPU4 tensors run through the TEV software model)
./build/wiillama-host build/models/smollm2-135m-q3g32.wlm \
    --chatml -p "What is the capital of France?" --greedy --max 48 --repeat 1.0

# options
./build/wiillama-host model.wlm --info --mem 75       # memory report for a 75 MB budget
./build/wiillama-host model.wlm --bench 32 --ctx 512  # timed generation
./build/wiillama-host model.wlm --chat --system "You are a helpful assistant."
./build/wiillama-host model.wlm -p "..." --logits 8 --exact
```

Converter options: `--bits {2,3,4,8}` for layer matrices, `--embed-bits` and
`--head-bits` to raise precision of the embedding/head, `--group {32,64}`,
`--calib FILE|none`, `--ctx N`, `--gpu4` or `--gpu8` (GPU texture tensors,
bits 16/17), `--no-lsq`. `--gpu8` is lossless-ish but 2.6x larger, intended
for tiny models.

Evaluate perplexity (uses `tools/data/eval.txt` and the HF tokenizer by
default; pass `--hf PATH_OR_ID` for a local checkpoint or other tokenizer):

```sh
python tools/eval_ppl.py build/models/smollm2-135m-q3g32.wlm
python tools/eval_ppl.py hf --ntok 512 --ctx 512
```

Tests:

```sh
make test     # tests/test_engine.py + tests/test_tokenizer.py
```

`test_engine.py` builds synthetic models and compares host-C logits and greedy
tokens against the PyTorch reference; `test_tokenizer.py` compares the C
tokenizer with HuggingFace tokenizers (expects a converted model at
`build/models/smollm2-135m-q3g32.wlm` or `WIILLAMA_MODEL`; set `WIILLAMA_HF`
for an alternate tokenizer source, `WIILLAMA_HOST` for an alternate binary).

## Building and running on the Wii

Requires devkitPro's devkitPPC/libogc (tested with gcc 16.2.0 / binutils
2.47). `wii/env.sh` points at the usual devkitPro install paths.

```sh
sh wii/build.sh app     # -> wii/wiillama.dol
sh wii/build.sh test    # -> wii/test/wiillama-test.dol
```

SD card layout for the app:

```
sd:/wiillama/model.wlm       converted model (q3g32 CPU or gpu4)
sd:/wiillama/system.txt      optional system prompt (single line)
sd:/wiillama/prompt.txt      optional: run one demo turn at boot and exit
sd:/apps/wiillama/boot.dol   built wii/wiillama.dol
sd:/apps/wiillama/meta.xml   wii/meta.xml
```

Controls: USB keyboard types, Enter sends, Backspace deletes; Wii Remote A
sends the typed text (or a default prompt if empty); HOME exits. Demo mode
writes the reply to `sd:/wiillama/last_reply.txt` and prints timing plus GX
phase counters (`[gx] ...`).

### Wii test harness

Copy `vectors.bin` and the test models into `sd:/wiitest/` and run
`wii/test/wiillama-test.dol`. The harness (#1 kernel vectors, #2 synthetic GPU
tensor matvecs against the TEV model, #3 tiny CPU/GPU models, #4 SmolLM2 CPU)
logs through OSReport and ends with `DONE fails=0`.

```sh
python tests/gen_vectors.py                                # sd:/wiitest/vectors.bin
python tests/make_test_model.py sd:/wiitest/tiny_g32.wlm  --bits 3 --group 32
python tests/make_test_model.py sd:/wiitest/tiny_g64.wlm  --bits 4 --group 64
python tests/make_test_model.py sd:/wiitest/tiny_gpu4.wlm --gpu 16
python tests/make_test_model.py sd:/wiitest/tiny_gpu8.wlm --gpu 17
```

Dolphin notes:

- Enable SD folder sync (`User/Config/Dolphin.ini`: `WiiSDCard = True`,
  `WiiSDCardEnableFolderSync = True`, `WiiSDCardAllowWrites = True`,
  `WiiSDCardSyncFolder = <repo>/build/sd`).
- The GPU tests read EFB copies back to RAM. Dolphin's default EFB hacks skip
  or defer those copies, so set in `User/Config/GFX.ini`:

  ```ini
  [Hacks]
  DeferEFBCopies = False
  EFBToTextureEnable = False
  ```

- The harness writes through OSReport (`User/Config/Logger.ini`: `WriteToFile =
  True`, `Verbosity = 5`, `[Logs] OSREPORT = True`), which Dolphin writes to
  `User/Logs/dolphin.log`.

## Limitations and roadmap

- All Wii timings above are from Dolphin 2609b; physical hardware has not been
  measured yet.
- Supported models: Llama/Mistral/SmolLM2-style checkpoints without biases or
  `rope_scaling`, SiLU MLP, byte-level BPE tokenizers (GPT-2 style). Qwen2
  biases and SentencePiece tokenizers are rejected.
- Possible GPU follow-ups: overlap CPU reduce with GPU draws using two copy
  buffers, a 32-row tile8 reduce variant, and real hardware measurements.
- Not implemented: an OpenAI-compatible HTTP server over Wii WiFi.

## Sources and acknowledgements

Everything in this repository is written from scratch (MIT licensed); no code
was copied from `llama.cpp`, `llama2.c`, or Dolphin. External sources consulted
for behavior and specifications:

- **PowerPC 750CL paired-single instructions and GQRs**: IBM Gekko User's
  Manual / PowerPC 750CL documentation; libogc headers (`ogc/gx.h`,
  `ogc/cache.h`); Dolphin's interpreter/JIT sources used to verify paired-single
  lane and quantized load/store behavior.
- **GX/TEV behavior**: libogc `gx.h` constants and register setters; Dolphin
  emulator sources (`SWTev.cpp`, texture decoders, BP/PE register definitions)
  used to match TEV combiner rounding (`c + (c>>7)`, bias halves, divide-2),
  I4/RGBA8 tile layouts, EFB color format conversion and EFB copy layout.
  Dolphin is licensed GPLv2+; it is not linked or included here.
- **Tokenizer and model behavior**: HuggingFace `transformers` and `tokenizers`
  were used as behavioral references and as test oracles (SmolLM2 tokenizer,
  ChatML template and logits comparisons); the GPT-2 byte-level BPE
  pre-tokenization rules follow the public GPT-2 specification.
- **Model and text data**: `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0,
  not included); calibration/evaluation excerpts from Jane Austen's *Pride and
  Prejudice* (Project Gutenberg, public domain) in `tools/data/`.
- **Python tooling**: PyTorch, NumPy, HuggingFace `tokenizers`/`transformers`/
  `safetensors`/`huggingface_hub`.

## License

MIT - see [`LICENSE`](LICENSE).
