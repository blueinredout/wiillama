/* wiillama - internal definitions shared by the engine sources */
#ifndef WL_INTERNAL_H
#define WL_INTERNAL_H

#include <string.h>
#include "wl.h"
#include "wl_format.h"

typedef struct wl_engine wl_engine;

#define WL_GROUP        64
#define WL_MAX_LAYERS   64
#define WL_MAX_TENSORS  1024
#define WL_STAGE_SIZE   64     /* scratch bytes handed to row kernels */
#define WL_MAX_STOPS    8

#define WL_FLAG_NO_ASM    2u   /* force portable C kernels */
#define WL_FLAG_CPU_EXACT 8u   /* exact dequantization for texture tensors */

/* ------------------------------------------------------------------ */
/* endian-safe scalar helpers                                          */
/* ------------------------------------------------------------------ */
static inline uint32_t wl_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t wl_rd16(const uint8_t *p) {
    return (uint16_t)(p[0] | (p[1] << 8));
}
static inline void wl_wr32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline float wl_bits_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t wl_f32_to_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* ------------------------------------------------------------------ */
/* model description                                                   */
/* ------------------------------------------------------------------ */
typedef struct {
    uint32_t dim, n_layers, n_heads, n_kv_heads, head_dim, mlp_dim, vocab_size, max_seq;
    float    rope_theta;
    float    rms_eps;
    uint32_t sliding_window;
    uint32_t tie_embeddings;
    uint32_t bos_id, eos_id, pad_id;
    uint32_t chat_format, im_start_id, im_end_id;
    uint32_t n_stops;
    uint32_t stops[WL_MAX_STOPS];   /* generation stops (includes eos) */
    /* derived */
    uint32_t q_dim, kv_dim, half_dim;
} wl_config;

typedef struct {
    uint32_t role, layer, rows, cols, bits;
    uint32_t group;        /* 32 or 64 for bits 2/3/4, 0 otherwise */
    uint32_t ngroups;      /* per row, bits 2/3/4 only */
    uint32_t row_bytes;
    uint32_t data_size;
    uint32_t data_offset;  /* file offset */
    uint8_t *data;         /* RAM */
} wl_tensor;

typedef struct {
    wl_tensor *embed, *out_norm, *lm_head;
    struct {
        wl_tensor *attn_norm, *wq, *wk, *wv, *wo, *ffn_norm, *wgate, *wup, *wdown;
    } layer[WL_MAX_LAYERS];
    wl_tensor *all;
    uint32_t n_tensors;
} wl_weights;

typedef struct { uint32_t id, off, len; } wl_special;

typedef struct {
    uint32_t kind, n_vocab, n_merges, n_specials;
    uint16_t byte_ids[256];
    uint32_t *voff;        /* n_vocab + 1 offsets into vblob */
    uint8_t  *vblob;
    uint32_t vblob_len;
    uint32_t *merges;      /* 2 u32 per merge: ab = a | b<<16, mr = merged | rank<<16 ; sorted by ab */
    wl_special *specials;
    uint8_t  *sblob;
    uint32_t sblob_len;
} wl_tokenizer;

typedef struct {
    wl_config  cfg;
    wl_weights w;
    wl_tokenizer tok;
} wl_model;

/* kernels */
/* rowdot: dot product of one stored weight row with vector x.
 *  bits<8: row = [f32 rscale][f32 rmin] then ngroups records
 *           [u8 s][u8 z][packed]; x padded to ngroups*group floats;
 *           xsum[2*g] = sum of x over group g (even slots used).
 *  bits=8: row = [f32 scale][f32 bias][u8 q ...]; xsum[0] = sum(x).
 *  group: 32 or 64 for bits 2/3/4 (ignored otherwise).
 *  stage: WL_STAGE_SIZE bytes of 8-byte aligned scratch. */
typedef float (*wl_rowdot_fn)(const uint8_t *row, int ngroups, const float *x,
                              const float *xsum, uint8_t *stage, int group);

typedef struct {
    const char  *name;
    wl_rowdot_fn dot8, dot4, dot3, dot2;
} wl_kernels;

extern const wl_kernels wl_kernels_ref;
const wl_kernels *wl_kernels_select(uint32_t flags);

void  wl_unpack_group(int bits, const uint8_t *pk, uint8_t *out, int group);
uint32_t wl_tensor_pcols(const wl_tensor *t);
void  wl_prep_x(const wl_tensor *t, const float *x, float *xpad, float *xsum);
void  wl_matvec(const wl_kernels *k, float *dst, const wl_tensor *t,
                const float *xpad, const float *xsum, uint8_t *stage);
void  wl_fixup_tensor(wl_tensor *t);

/* GPU-native texture tensors (wl_tex.c) */
typedef struct {
    uint32_t rows, cols, npx, pw, ph, passes, area, hdr32, pass_bytes, total;
} wl_tex_geom;

int    wl_tex_geom_calc(uint32_t rows, uint32_t cols, uint32_t bits, wl_tex_geom *g);
uint32_t wl_tex_q(const wl_tensor *t, uint32_t row, uint32_t col);
void   wl_tex_matvec_ref(float *dst, const wl_tensor *t, const float *x);
int    wl_tex_matvec_tev(float *dst, const wl_tensor *t, const float *x);
/* platform hook installed by the Wii GX module; returns 0 if it handled the matvec */
extern int (*wl_gpu_matvec_hook)(float *dst, const wl_tensor *t, const float *x);

/* PPC specific (wl_kernels_ppc.c) */
void wl_ppc_init(void);
extern const wl_kernels wl_kernels_ppc;

/* ops (wl_ops.c) */
void wl_rmsnorm(float *out, const float *x, const float *w, int n, float eps);
void wl_rope_apply(float *v, int n_heads, int head_dim, const float *cosT, const float *sinT);
void wl_softmax(float *x, int n);
void wl_swiglu(float *h, const float *gate, const float *up, int n);
void wl_add(float *dst, const float *src, int n);
void wl_quant_i8(int8_t *dst, float *scale_out, const float *src, int d);
/* exp approximation shared by ops */
float wl_expf(float x);

/* view of one KV head's cache for the first T positions (row-major [T][head_dim]) */
typedef struct {
    const int8_t *k;
    const int8_t *v;
    const float  *ks;      /* per position scale */
    const float  *vs;
    int T, head_dim;
    float scale;           /* 1/sqrt(head_dim), folded into scores */
} wl_kv_view;

/* attention for one query head: q_head[head_dim] -> out_head[head_dim] */
void wl_attn_head(const float *q_head, const wl_kv_view *kv, float *scores, float *out_head);
#ifdef WL_HAVE_PPC_ASM
/* paired-single attention kernels (wl_ppc.S) */
void wl_ppc_attn_dot(const float *q, const wl_kv_view *kv, float *scores);
void wl_ppc_attn_accum(const float *w, const int8_t *v, int T, int d, float *out);
void wl_ppc_swiglu(float *h, const float *gate, const float *up, int n);
#endif

/* sampling */
uint32_t wl_sample(const float *logits, int n, const wl_gen_params *p,
                   const uint32_t *recent, int n_recent, uint32_t *rng);

/* tokenizer */
int  wl_tok_load(wl_tokenizer *t, wl_reader *r, uint32_t off, uint32_t size, wl_engine *e);
/* returns token count, or negative error */
int  wl_tok_encode(const wl_tokenizer *t, const char *text, int len,
                   uint32_t *out, int cap, uint16_t *scratch, int scratch_cap);
int  wl_tok_piece(const wl_tokenizer *t, uint32_t id, const uint8_t **bytes, uint32_t *len);
int  wl_tok_lookup_special(const wl_tokenizer *t, const char *s, int len);
int  wl_chat_encode(wl_engine *e, const wl_chat_msg *msgs, int n_msgs,
                    uint32_t *out, int cap, uint16_t *scratch, int scratch_cap);

/* engine */
typedef struct {
    wl_reader *reader;
    wl_arena  *arena0;     /* fast bank (Wii MEM1); may be NULL */
    wl_arena  *arena1;     /* big bank  (Wii MEM2); may be NULL */
    uint32_t   max_seq;    /* 0 = use a safe default */
    int        kv_bits;    /* 8 (supported), 4 reserved */
    uint32_t   flags;
} wl_engine_params;

typedef struct {
    uint32_t scratch_bytes, kv_bytes, placed0, placed1;
} wl_mem_report;

struct wl_engine {
    wl_model m;
    wl_reader *rd;
    const wl_kernels *kern;
    wl_arena *a0, *a1;
    uint32_t flags;

    int max_seq;
    int n_cached;
    uint32_t *cache_tok;       /* token ids currently in the KV cache */

    int8_t  *kcache, *vcache;
    float   *kscale, *vscale;

    /* activation scratch (all 8 byte aligned, in the fast bank when possible) */
    float *x;       /* dim */
    float *xb;      /* dim */
    float *xpad;    /* pad_max floats */
    float *xsum;    /* 2 * max_groups + 2 */
    float *q;       /* q_dim */
    float *kvec;    /* kv_dim */
    float *vvec;    /* kv_dim */
    float *att;     /* q_dim */
    float *gate;    /* mlp_dim */
    float *up;      /* mlp_dim */
    float *logits;  /* vocab */
    float *scores;  /* max_seq */
    float *rcos, *rsin; /* half_dim */
    float *inv_freq;    /* half_dim */
    uint8_t *stage; /* WL_STAGE_SIZE, 8 aligned */

    uint32_t *prompt_ids;   /* max_seq */
    uint16_t *tok_scratch;  /* tokenizer chunk scratch */
    int tok_scratch_cap;

    wl_mem_report mem;
    uint16_t load_order[WL_MAX_TENSORS];

    uint32_t rng;
};

/* arena helpers used by the loader */
uint8_t *wl_take(wl_engine *e, int pref, uint32_t size, uint32_t align);

/* model */
int  wl_model_load(wl_engine *e, wl_reader *r);
void wl_model_info(const wl_model *m, char *buf, int cap);

/* engine API */
int  wl_engine_init(wl_engine *e, const wl_engine_params *p);
int  wl_set_prompt(wl_engine *e, const uint32_t *ids, int n);
int  wl_generate(wl_engine *e, const wl_gen_params *gp, wl_piece_cb cb, void *ud,
                 uint32_t *out_ids, int out_cap);
int  wl_chat(wl_engine *e, const wl_chat_msg *msgs, int n_msgs, const wl_gen_params *gp,
             wl_piece_cb cb, void *ud, uint32_t *out_ids, int out_cap);
int  wl_forward(wl_engine *e, uint32_t token, int pos);

/* platform */
uint64_t wl_platform_now_us(void);
int  wl_platform_log(const char *fmt, ...);

#endif /* WL_INTERNAL_H */
