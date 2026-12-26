/* wiillama - portable reference kernels and tensor helpers
 *
 * Packed weight layout (canonical, endian independent).  A group is G (32 or
 * 64) consecutive weights; a row is an 8-byte header followed by ngroups
 * group records.  See tools/wlpack.py for the matching packer.
 *
 *   bits = 4: payload = G/8 octets; octet o is 4 LE bytes B0..B3 where
 *             B_j = q[8o+j] | (q[8o+4+j] << 4).  (one LE u32 per octet)
 *   bits = 2: payload = G/16 words of 4 LE bytes; word w covers weights
 *             16w..16w+15; byte j carries weights j, j+4, j+8, j+12 in 2-bit
 *             fields k=0..3.
 *   bits = 3: payload = low plane (same as bits=2) followed by G/8 high bytes;
 *             bit (i&7) of high byte (i>>3) is bit 2 of weight i.
 *   bits = 8: row = [f32 scale][f32 bias][u8 q * cols] (+1 pad if cols odd)
 *
 *   bits 2/3/4 row = [f32 rscale][f32 rmin] then per group [u8 s][u8 z][payload]
 *             padded to a multiple of 4 bytes;  w = rscale * s * q + rmin * z
 */
#include "wl_internal.h"

void wl_arena_init(wl_arena *a, void *base, uint32_t size, int bank) {
    a->base = (uint8_t *)base;
    a->size = size;
    a->used = 0;
    a->bank = bank;
}

void *wl_arena_alloc(wl_arena *a, uint32_t size, uint32_t align) {
    uint32_t off;
    if (!a || align == 0 || (align & (align - 1)) != 0) return NULL;
    off = (a->used + (align - 1)) & ~(align - 1);
    if (off > a->size || size > a->size - off) return NULL;
    a->used = off + size;
    return a->base + off;
}

/* expand one packed group (32 or 64 weights) into bytes */
void wl_unpack_group(int bits, const uint8_t *pk, uint8_t *out, int group) {
    int w, j, k;
    if (bits == 4) {
        int oct = group / 8;
        for (w = 0; w < oct; w++) {
            uint32_t v = wl_rd32(pk + 4 * w);
            for (j = 0; j < 4; j++) {
                out[8 * w + j]     = (uint8_t)((v >> (8 * j)) & 0x0F);
                out[8 * w + 4 + j] = (uint8_t)((v >> (8 * j + 4)) & 0x0F);
            }
        }
    } else if (bits == 2) {
        int words = group / 16;
        for (w = 0; w < words; w++) {
            uint32_t v = wl_rd32(pk + 4 * w);
            for (j = 0; j < 4; j++)
                for (k = 0; k < 4; k++)
                    out[16 * w + 4 * k + j] = (uint8_t)((v >> (8 * j + 2 * k)) & 3);
        }
    } else if (bits == 3) {
        int words = group / 16, lowb = words * 4;
        for (w = 0; w < words; w++) {
            uint32_t v = wl_rd32(pk + 4 * w);
            for (j = 0; j < 4; j++)
                for (k = 0; k < 4; k++) {
                    int i = 16 * w + 4 * k + j;
                    uint8_t lo = (uint8_t)((v >> (8 * j + 2 * k)) & 3);
                    uint8_t hi = (uint8_t)((pk[lowb + (i >> 3)] >> (i & 7)) & 1);
                    out[i] = (uint8_t)(lo | (hi << 2));
                }
        }
    } else {
        memcpy(out, pk, (size_t)group);
    }
}

static float rowdot_ref_q(const uint8_t *row, int ngroups, const float *x,
                          const float *xsum, int bits, int group, uint8_t *stage) {
    float rscale, rmin, acc = 0.0f;
    int pk = group * bits / 8;
    int gsz = 2 + pk, g;
    const uint8_t *gp = row + 8;
    (void)stage;
    memcpy(&rscale, row, 4);
    memcpy(&rmin, row + 4, 4);
    for (g = 0; g < ngroups; g++, gp += gsz) {
        uint8_t q[64];
        const float *xg = x + (size_t)group * g;
        float s = (float)gp[0], z = (float)gp[1];
        float raw = 0.0f;
        int i;
        wl_unpack_group(bits, gp + 2, q, group);
        for (i = 0; i < group; i++) raw += (float)q[i] * xg[i];
        acc += (rscale * s) * raw + (rmin * z) * xsum[2 * g];
    }
    return acc;
}

static float rowdot_ref_q4(const uint8_t *row, int ng, const float *x, const float *xs,
                           uint8_t *st, int group) {
    return rowdot_ref_q(row, ng, x, xs, 4, group, st);
}
static float rowdot_ref_q3(const uint8_t *row, int ng, const float *x, const float *xs,
                           uint8_t *st, int group) {
    return rowdot_ref_q(row, ng, x, xs, 3, group, st);
}
static float rowdot_ref_q2(const uint8_t *row, int ng, const float *x, const float *xs,
                           uint8_t *st, int group) {
    return rowdot_ref_q(row, ng, x, xs, 2, group, st);
}

static float rowdot_ref_q8(const uint8_t *row, int cols, const float *x,
                           const float *xsum, uint8_t *stage, int group) {
    float scale, bias, raw = 0.0f;
    const uint8_t *q = row + 8;
    int i;
    (void)stage; (void)group;
    memcpy(&scale, row, 4);
    memcpy(&bias, row + 4, 4);
    for (i = 0; i < cols; i++) raw += (float)q[i] * x[i];
    return scale * raw + bias * xsum[0];
}

const wl_kernels wl_kernels_ref = {
    "c-ref",
    rowdot_ref_q8, rowdot_ref_q4, rowdot_ref_q3, rowdot_ref_q2
};

const wl_kernels *wl_kernels_select(uint32_t flags) {
#ifdef WL_HAVE_PPC_ASM
    if (!(flags & WL_FLAG_NO_ASM)) return &wl_kernels_ppc;
#else
    (void)flags;
#endif
    return &wl_kernels_ref;
}

uint32_t wl_tensor_pcols(const wl_tensor *t) {
    if (t->bits == 8) return (t->cols + 1u) & ~1u;
    if (t->bits == 32) return t->cols;
    if (t->bits == WL_BITS_T4 || t->bits == WL_BITS_T8) return (t->cols + 15u) & ~15u;
    return t->ngroups * t->group;
}

void wl_prep_x(const wl_tensor *t, const float *x, float *xpad, float *xsum) {
    uint32_t i, g, G = t->group;
    if (t->bits == 8) {
        float s = 0.0f;
        for (i = 0; i < t->cols; i++) { xpad[i] = x[i]; s += x[i]; }
        if (t->cols & 1u) xpad[t->cols] = 0.0f;
        xsum[0] = s;
        return;
    }
    for (i = 0; i < t->cols; i++) xpad[i] = x[i];
    for (; i < t->ngroups * G; i++) xpad[i] = 0.0f;
    for (g = 0; g < t->ngroups; g++) {
        float s = 0.0f;
        const float *xg = xpad + (size_t)g * G;
        for (i = 0; i < G; i++) s += xg[i];
        xsum[2 * g] = s;
        xsum[2 * g + 1] = 0.0f;
    }
}

void wl_matvec(const wl_kernels *k, float *dst, const wl_tensor *t,
               const float *xpad, const float *xsum, uint8_t *stage) {
    const uint8_t *row = t->data;
    wl_rowdot_fn fn;
    int arg, group = (int)t->group;
    uint32_t r;
#ifdef WL_HAVE_PPC_ASM
    wl_ppc_init();
#endif
    switch (t->bits) {
    case 8:  fn = k->dot8; arg = (int)t->cols;    break;
    case 4:  fn = k->dot4; arg = (int)t->ngroups; break;
    case 3:  fn = k->dot3; arg = (int)t->ngroups; break;
    case 2:  fn = k->dot2; arg = (int)t->ngroups; break;
    default: return;
    }
    for (r = 0; r < t->rows; r++, row += t->row_bytes)
        dst[r] = fn(row, arg, xpad, xsum, stage, group);
}

/* endian fix-up for metadata stored in weight blocks */
void wl_fixup_tensor(wl_tensor *t) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    uint32_t r, i;
    if (t->bits == WL_BITS_T4 || t->bits == WL_BITS_T8) {
        uint8_t *p = t->data;
        for (i = 0; i < 2u * t->rows; i++) {
            uint8_t a = p[4 * i], b = p[4 * i + 3];
            p[4 * i] = b; p[4 * i + 3] = a;
            a = p[4 * i + 1]; b = p[4 * i + 2];
            p[4 * i + 1] = b; p[4 * i + 2] = a;
        }
        return;
    }
    for (r = 0; r < t->rows; r++) {
        uint8_t *p = t->data + (size_t)r * t->row_bytes;
        if (t->bits == 32) {
            for (i = 0; i < t->cols; i++) {
                uint8_t a = p[4 * i], b = p[4 * i + 3];
                p[4 * i] = b; p[4 * i + 3] = a;
                a = p[4 * i + 1]; b = p[4 * i + 2];
                p[4 * i + 1] = b; p[4 * i + 2] = a;
            }
            break;
        } else {
            uint32_t k;
            for (k = 0; k < 2; k++) {   /* rscale and rmin (or scale and bias) */
                uint8_t *q = p + 4 * k;
                uint8_t a = q[0], b = q[3];
                q[0] = b; q[3] = a;
                a = q[1]; b = q[2];
                q[1] = b; q[2] = a;
            }
        }
    }
#else
    (void)t;
#endif
}
