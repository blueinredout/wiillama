# .wlm model format (version 1)

All multi-byte integers and floats in the file are **little-endian**. The loader
converts metadata floats to native order in RAM on big-endian machines (the Wii);
packed weight bit-streams are byte arrays and need no conversion.

## Header (128 bytes)

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `WLM1` |
| 4 | 4 | version = 1 |
| 8 | 4 | file size |
| 12 | 4 | header size = 128 |
| 16 | 4 | `dim` (hidden size; must equal `n_heads * head_dim`) |
| 20 | 4 | `n_layers` |
| 24 | 4 | `n_heads` |
| 28 | 4 | `n_kv_heads` (divides `n_heads`) |
| 32 | 4 | `head_dim` (even) |
| 36 | 4 | `mlp_dim` |
| 40 | 4 | `vocab_size` (<= 65535) |
| 44 | 4 | `max_seq` (hint; runtime may cap lower to fit RAM) |
| 48 | 4 | `rope_theta` (f32) |
| 52 | 4 | `rms_eps` (f32) |
| 56 | 4 | `sliding_window` (0 = full causal) |
| 60 | 4 | `tie_embeddings` (0/1) |
| 64 | 4 | `bos_id` |
| 68 | 4 | `eos_id` |
| 72 | 4 | `pad_id` |
| 76 | 4 | `chat_format` (0 raw, 1 ChatML) |
| 80 | 4 | `im_start_id` (0xFFFFFFFF if none) |
| 84 | 4 | `im_end_id` |
| 88 | 4 | `n_tensors` |
| 92 | 4 | tensor table offset (file, normally 128) |
| 96 | 4 | tokenizer section offset |
| 100 | 4 | tokenizer section size |
| 104 | 4 | `n_stops` (<= 4) |
| 108 | 16 | `stop_ids[4]` (generation stops; eos is added automatically) |
| 124 | 4 | reserved |

## Tensor table

`n_tensors` entries of 32 bytes at `table_offset`:

| offset | field |
|---|---|
| 0 | role |
| 4 | layer (0..n_layers-1) or 0xFFFFFFFF |
| 8 | rows |
| 12 | cols |
| 16 | bits: 2, 3, 4, 8, 32 (raw f32 vector), 16 (T4: GX I4 textures), 17 (T8: GX RGBA8 textures) |
| 20 | group: 32 or 64 for bits 2/3/4, else 0 |
| 24 | data offset (file) |
| 28 | data size (bytes) |

Roles: 1 EMBED (vocab x dim), 2 OUT_NORM (f32, 1 x dim), 3 LM_HEAD (only when
untied), per layer: 4 ATTN_NORM, 5 WQ, 6 WK, 7 WV, 8 WO, 9 FFN_NORM, 10 WGATE,
11 WUP, 12 WDOWN.

Expected shapes: WQ `q_dim x dim`; WK/WV `kv_dim x dim`; WO `dim x q_dim`;
WGATE/WUP `mlp_dim x dim`; WDOWN `dim x mlp_dim`; norms 1 x dim f32.

## Weight blocks

G = `group` (32 or 64). Rows are padded to a multiple of 8 bytes so every row
starts 8-byte aligned (needed for `psq_l` type-0 pair loads of the row header).

### bits 2, 3, 4

```
row      := [f32 rscale][f32 rmin]  then ngroups records, zero padded to align8
ngroups  := ceil(cols / G)
record g := [u8 s][u8 z][payload]              (size 2 + G*bits/8)
dequant  : w[i] = rscale * s * q[i] + rmin * z     (q in 0..2^bits-1)
```

Rows are independent (own rscale/rmin). Within a record the payload is:

- **4-bit** (`G/8` octets of 4 bytes): octet `o` covers weights `8o..8o+7`;
  byte `j` (0..3) = `q[8o+j] | (q[8o+4+j] << 4)`. Four bytes form a LE u32; the
  PPC kernel reads with `lwbrx`, masks `0x0F0F0F0F` (low nibbles) and
  `(v>>4)&0x0F0F0F0F` (high nibbles), stores with `stwbrx`.
- **2-bit** (`G/16` words of 4 bytes): word `w` covers `16w..16w+15`; byte `j`
  holds weights `j, j+4, j+8, j+12` in 2-bit fields `k=0..3`:
  `byte_j = sum_k q[16w + 4k + j] << 2k`.
- **3-bit** (`G/8` bytes): low plane is exactly the 2-bit layout of `q & 3`
  (`G/8` bytes); followed by `G/8` high bytes where bit `i&7` of byte `i>>3`
  is `(q[i] >> 2) & 1`. The PPC kernel expands the high nibble of each high byte
  with `((n & 0xF) * 0x00204081) & 0x01010101` and shifts left 2.

Padding weights beyond `cols` are zero. The engine zero-pads the activation
vector to `ngroups*G` and computes group sums over the full group, so the
`rmin*z` offset of a partial last group is harmless.

### bits 8

```
row    := [f32 scale][f32 bias][u8 q * cols]  zero padded to align8
dequant: w[i] = scale * q[i] + bias
```

### bits 32

Raw `f32` `rows*cols` (norms: 1 row x dim), LE in file, byte-swapped in place on
big-endian by the loader.

### bits 16 / 17 — GPU texture tensors (GX/TEV)

Weights are stored directly in the Wii GX tiled texture layout so the TEV can
consume them with no unpacking or copying. `group = 0`; `cols % 16 == 0`; the
data size must equal `geom.total` below.

Per-row affine quantization: `w[r,c] = scale[r] * q[r,c] + bias[r]`, with
`q` in `0..15` for **bits 16** (GX_TF_I4, TEV `TEXC = 17*q`) or `0..255` for
**bits 17** (GX_TF_RGBA8, `TEXC = q`).

```
block  := header (hdr32 bytes) | texture[0] | ... | texture[passes-1]
header := f32 scale[rows] | f32 bias[rows]  (LE in file, byte-swapped on BE)
          zero padded to hdr32 = align32(8*rows)
passes := cols / 8            (pass p holds weight columns 8p..8p+7)
npx    := rows                (bits 16, one output row per framebuffer pixel)
        | ceil(rows / 3)      (bits 17, output rows 3*pix .. 3*pix+2 in RGB)
geom   := choose pw in {4,8,16,32,64,128} and
          ph = align8(ceil(npx / pw)) with ph <= 480, minimizing pw*ph
tw     := 8 * pw              (texture width in texels; ph = texture height)
pass_bytes := 4*pw*ph (bits 16) | 32*pw*ph (bits 17)
total  := hdr32 + passes * pass_bytes
```

Each pass texture has plane `j` (`0..7`) at x in `[j*pw, (j+1)*pw)`, texel
`y` at row `y`; plane `j` holds weight column `8*pass + j`.

- **bits 16 — GX_TF_I4** (4 bpp, 8x8 tiles of 32 bytes):
  weight row `r` is texel `x = j*pw + (r % pw)`, `y = r / pw`.
  ```
  tile = (y/8)*(tw/8) + (x/8)
  off  = tile*32 + (y%8)*4 + ((x%8)/2)
  even x -> high nibble (q << 4), odd x -> low nibble (q)
  ```
- **bits 17 — GX_TF_RGBA8** (32 bpp, 4x4 tiles of 64 bytes):
  weight row `r` is pixel `pix = r/3`, channel `ch = r%3` (0=R, 1=G, 2=B):
  `x = j*pw + (pix % pw)`, `y = pix / pw`.
  ```
  tile = (y/4)*(tw/4) + (x/4);  in = (y%4)*4 + (x%4)
  off  = tile*64 + 2*in            -> A (unused)
         tile*64 + 2*in + 1        -> R (ch 0)
         tile*64 + 32 + 2*in       -> G (ch 1)
         tile*64 + 32 + 2*in + 1   -> B (ch 2)
  ```

TEV evaluation of an 8-column pass (`src/wl_tex.c`: `wl_tex_matvec_tev` model;
`wii/common/gx_matvec.c`: GPU implementation):

```
m = max_k |x[8p+k]|;  xscale = m / 254
xq_k = round(254 * x / m), clamped to [-254, 254], +-128 mapped to +-127
c_k  = |xq_k|;  c'_k = c_k + (c_k >> 7)       (TEV hardware constant quirk)
stage k (0..7):  T = 17*q (bits 16) or q (bits 17)
   positive xq:  S += floor(((T - 128) * c' + 128) / 256)
   negative xq:  S -= floor(((T - 128) * c' + 127) / 256)
draw A (8 stages, unclamped) stores the low byte of S (S mod 256); draw B
   (16 stages: the same 8 product stages + 8 arithmetic >>1 stages, unclamped)
   stores floor(S/256) as a two's-complement byte, so
   S = 256*(int8_t)hi + lo, exact for |S| <= 1016. Clamp stays off so negative
   values wrap at the EFB byte write; the paired-single reduce loads hi as s8.
pass contribution: alpha*S + beta, with
   alpha = xscale * 256 / mult,  beta = xscale * 128 * sum(xq) / mult,
   mult = 17 (bits 16) or 1 (bits 17)
final: dst[r] = scale[r] * sum_p(contrib) + bias[r] * sum_c x[c]
```

The engine dispatches T4/T8 tensors to `wl_gpu_matvec_hook` when the Wii GX
module is initialized (`wl_gx_init`), and otherwise uses `wl_tex_matvec_tev`
(or the exact dequantized `wl_tex_matvec_ref` with `WL_FLAG_CPU_EXACT`).

## Tokenizer section

```
u32 kind (0 = GPT-2 byte-level BPE)
u32 n_vocab, n_merges, n_specials
u16 byte_ids[256]          id of the single-byte token for each byte, 0xFFFF = skipped
u32 voff[n_vocab+1]        byte offsets into vblob
u32 merges[n_merges*2]     { ab = a | b<<16, mr = merged | rank<<16 }, sorted by ab
u32 specials[n_specials*3] { id, off (into sblob), len }
u32 vblob_len, sblob_len
bytes vblob, bytes sblob
```

`vblob` holds the decoded byte string of every token id (including special
tokens, stored literally); `sblob` holds special token strings for greedy
matching during encoding. Longest special is matched first.

## ChatML formatting

For `chat_format = 1` the engine emits, per message:
`im_start_id`, "role\n", content, `im_end_id`, "\n"; then `im_start_id`,
"assistant\n". All text is encoded with the tokenizer's special-token aware
BPE.
