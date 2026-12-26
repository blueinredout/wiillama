/* wiillama - GPU-native texture tensors (GX I4 / RGBA8 layouts)
 *
 * Layout of a texture tensor (bits 16 = T4 "I4", bits 17 = T8 "RGBA8"):
 *
 *   [f32 scale[rows] | f32 bias[rows]]  padded to 32 bytes
 *   for pass p in 0..cols/8-1:  one GX texture of tw = 8*pw, ph
 *
 * T4 (bits 16): GX_TF_I4, 4 bits per texel, one texel = one weight q in 0..15,
 *   TEXC = 17*q.  One framebuffer pixel holds one output row (R=G=B).
 * T8 (bits 17): GX_TF_RGBA8, 1 byte per texel, one texel = q in 0..255,
 *   TEXC = q.  One pixel holds three output rows: R=row 3p, G=3p+1, B=3p+2.
 *
 * Draw A stores the low byte of the exact 11-bit pass sum S; draw B stores
 * floor(S/256), so S = 256*(int8_t)hi + lo.  This file holds the layout
 * decoder, the exact dequantized reference matvec and a software model of
 * the TEV arithmetic (wl_tex_matvec_tev).
 */
#include <math.h>
#include "wl_internal.h"

int (*wl_gpu_matvec_hook)(float *dst, const wl_tensor *t, const float *x) = 0;

int wl_tex_geom_calc(uint32_t rows, uint32_t cols, uint32_t bits, wl_tex_geom *g) {
    uint32_t npx, best_w = 0, best_h = 0, best_area = 0;
    static const uint32_t pws[6] = { 4, 8, 16, 32, 64, 128 };
    int i;
    if ((bits != WL_BITS_T4 && bits != WL_BITS_T8) || rows == 0 || cols == 0 || (cols & 15u))
        return WL_ERR_ARG;
    npx = (bits == WL_BITS_T4) ? rows : (rows + 2u) / 3u;
    for (i = 0; i < 6; i++) {
        uint32_t pw = pws[i];
        uint32_t ph = ((npx + pw - 1u) / pw + 7u) & ~7u;
        uint32_t area;
        if (ph > 480u || ph < 8u) continue;
        area = pw * ph;
        if (best_w == 0 || area < best_area) { best_w = pw; best_h = ph; best_area = area; }
    }
    if (best_w == 0) return WL_ERR_UNSUP;
    g->rows = rows; g->cols = cols;
    g->npx = npx; g->pw = best_w; g->ph = best_h; g->area = best_area;
    g->passes = cols / 8u;
    g->hdr32 = (8u * rows + 31u) & ~31u;
    g->pass_bytes = (bits == WL_BITS_T4) ? (4u * best_w * best_h) : (32u * best_w * best_h);
    g->total = g->hdr32 + g->passes * g->pass_bytes;
    return WL_OK;
}

uint32_t wl_tex_q(const wl_tensor *t, uint32_t row, uint32_t col) {
    wl_tex_geom g;
    uint32_t pass, j, tw, x, y, tile, off, pix, ch, in;
    const uint8_t *tex;
    wl_tex_geom_calc(t->rows, t->cols, t->bits, &g);
    tex = t->data + g.hdr32;
    tw = 8u * g.pw;
    pass = col >> 3; j = col & 7u;
    if (t->bits == WL_BITS_T4) {
        x = j * g.pw + (row % g.pw);
        y = row / g.pw;
        tile = (y >> 3) * (tw >> 3) + (x >> 3);
        off = pass * g.pass_bytes + tile * 32u + (y & 7u) * 4u + ((x & 7u) >> 1);
        in = tex[off];
        return (x & 1u) ? (in & 15u) : (in >> 4);
    } else {
        pix = row / 3u; ch = row % 3u;
        x = j * g.pw + (pix % g.pw);
        y = pix / g.pw;
        tile = (y >> 2) * (tw >> 2) + (x >> 2);
        in = ((y & 3u) << 2) | (x & 3u);
        off = pass * g.pass_bytes + tile * 64u;
        if (ch == 0u) return tex[off + 2u * in + 1u];
        if (ch == 1u) return tex[off + 32u + 2u * in];
        return tex[off + 32u + 2u * in + 1u];
    }
}

/* exact dequantized reference: dst[r] = sum_c (scale[r]*q[r,c] + bias[r]) * x[c] */
void wl_tex_matvec_ref(float *dst, const wl_tensor *t, const float *x) {
    const float *sc = (const float *)t->data;
    const float *bi = sc + t->rows;
    uint32_t r, c;
    float xs = 0.0f;
    for (c = 0; c < t->cols; c++) xs += x[c];
    for (r = 0; r < t->rows; r++) {
        float acc = 0.0f;
        for (c = 0; c < t->cols; c++) acc += (float)wl_tex_q(t, r, c) * x[c];
        dst[r] = sc[r] * acc + bi[r] * xs;
    }
}

/* software model of the TEV GPU matvec (truncation toward zero: v / 256) */
static inline int32_t fdiv256(int32_t v) {
    return (v >= 0) ? (v >> 8) : -(((-v) + 255) >> 8);
}

int wl_tex_matvec_tev(float *dst, const wl_tensor *t, const float *x) {
    wl_tex_geom g;
    const float *sc = (const float *)t->data;
    const float *bi = sc + t->rows;
    uint32_t r, p, k, c;
    float xs = 0.0f;
    int mult = (t->bits == WL_BITS_T4) ? 17 : 1;
    if (wl_tex_geom_calc(t->rows, t->cols, t->bits, &g) != WL_OK) return WL_ERR_ARG;
    for (c = 0; c < t->cols; c++) xs += x[c];
    for (r = 0; r < t->rows; r++) dst[r] = 0.0f;

    for (p = 0; p < g.passes; p++) {
        float xv[8], m = 0.0f, inv, xscale, alpha, beta;
        int cp[8], neg[8], csum = 0;
        for (k = 0; k < 8; k++) {
            xv[k] = x[8u * p + k];
            if (fabsf(xv[k]) > m) m = fabsf(xv[k]);
        }
        if (m == 0.0f) continue;
        inv = 254.0f / m;
        for (k = 0; k < 8; k++) {
            int v = (int)(xv[k] * inv + (xv[k] >= 0.0f ? 0.5f : -0.5f));
            if (v > 254) v = 254; else if (v < -254) v = -254;
            if (v == 128) v = 127; else if (v == -128) v = -127;
            neg[k] = (v < 0); cp[k] = v < 0 ? -v : v; csum += v;
        }
        xscale = m / 254.0f;
        alpha = xscale * 256.0f / (float)mult;
        beta  = xscale * 128.0f * (float)csum / (float)mult;
        for (r = 0; r < t->rows; r++) {
            int32_t S = 0;
            for (k = 0; k < 8; k++) {
                int32_t w = mult * (int32_t)wl_tex_q(t, r, 8u * p + k) - 128;
                int32_t cs = cp[k] + (cp[k] >> 7);   /* TEV c' = c + (c>>7) */
                int32_t v = w * cs;
                if (neg[k]) S -= fdiv256(v + 127);
                else        S += fdiv256(v + 128);
            }
            dst[r] += alpha * (float)S + beta;
        }
    }
    for (r = 0; r < t->rows; r++) dst[r] = sc[r] * dst[r] + bi[r] * xs;
    return WL_OK;
}
