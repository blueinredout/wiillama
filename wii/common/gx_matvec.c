/* wiillama - Wii GX/TEV matvec for GPU-native texture tensors
 *
 * Each 8-column pass is evaluated by the TEV in two unclamped draws:
 *   - draw A (stages 0..7) stores the low byte of the exact 11-bit sum S
 *   - draw B (stages 0..15: the product stages + eight >>1 shifts) stores
 *     floor(S/256) as a two's-complement byte, so S = 256*(int8_t)hi + lo,
 *     exact for |S| <= 1016
 * T4 (I4) stores one output row per EFB pixel, T8 (RGBA8) stores three rows
 * per pixel.  Passes are batched into EFB slots, copied back with GX_CopyTex
 * and reduced on the CPU with per-row scale/bias.  Textures are read from the
 * model bytes directly (no weight copies).
 */
#include <gccore.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "wl_internal.h"

/* GX phase timing counters (microseconds) */
static uint64_t gx_t_issue, gx_t_wait, gx_t_reduce, gx_t_red_ps, gx_t_red_wide;
static uint64_t gx_n_copy_bytes;
static uint32_t gx_n_matvecs, gx_n_batches, gx_n_passes, gx_n_pixels, gx_n_px_ps, gx_n_px_wide;
void wl_gx_stats_report(void) {
    printf("[gx] matvecs=%u batches=%u passes=%u reduce_px=%u | issue %.0f ms, wait+copy %.0f ms, reduce %.0f ms (ps %.0f ms/%u px, wide %.0f ms/%u px), copied %.1f MB\n",
           (unsigned)gx_n_matvecs, (unsigned)gx_n_batches, (unsigned)gx_n_passes,
           (unsigned)gx_n_pixels, (double)gx_t_issue / 1000.0, (double)gx_t_wait / 1000.0,
           (double)gx_t_reduce / 1000.0, (double)gx_t_red_ps / 1000.0, (unsigned)gx_n_px_ps,
           (double)gx_t_red_wide / 1000.0, (unsigned)gx_n_px_wide,
           (double)gx_n_copy_bytes / 1048576.0);
}

#define GX_FIFO_BYTES  (128 * 1024)
#define GX_COPY_BYTES  (384 * 1024)
#define EFB_W 640
#define EFB_H 480

static uint8_t gx_fifo[GX_FIFO_BYTES] __attribute__((aligned(32)));
static uint8_t gx_copy[GX_COPY_BYTES] __attribute__((aligned(32)));
static int gx_ready = 0;

/* T4 draw decode: draw A stores lo = S mod 256, draw B stores hi = floor(S/256)
 * as a signed byte (two's complement). */
static inline float gx_t4_s(uint8_t hi, uint8_t lo) {
    return (float)((int)(int8_t)hi * 256 + (int)lo);
}

static inline void gx_bp(uint32_t v) {
    wgPipe->U8 = 0x61;
    __asm__ volatile("" ::: "memory");
    wgPipe->U32 = v;
    __asm__ volatile("" ::: "memory");
}

/* TEV color env register for product stage k without the op/bias bits */
static uint32_t gx_tev_base[8];
#define GX_OP_ADD_BITS ((uint32_t)((GX_TEV_ADD << 18) | (GX_TB_SUBHALF << 16)))
#define GX_OP_SUB_BITS ((uint32_t)((GX_TEV_SUB << 18) | (GX_TB_ADDHALF << 16)))

/* same writes as GX_SetTevKColor (which needs the two extra 0xe1 writes) */
static inline void gx_set_kcolor(int kc, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    uint32_t bg;
    gx_bp((uint32_t)(0xE0 + 2 * kc) << 24 | 1u << 23 | (uint32_t)a << 12 | (uint32_t)r);
    bg = (uint32_t)(0xE1 + 2 * kc) << 24 | 1u << 23 | (uint32_t)g << 12 | (uint32_t)b;
    gx_bp(bg);
    gx_bp(bg);
    gx_bp(bg);
}

/* texture geometry currently programmed into the GX unit for TEXMAP0 */
static int gx_tex_pw = -1, gx_tex_ph = -1, gx_tex_fmt = -1;
/* raw BP genMode values for 8 and 16 TEV stages (8 texgens, 1 color channel) */
static uint32_t gx_genmode_8, gx_genmode_16;

/* T4 reduce from a GX_CTF_R8 (I8-tiled) EFB copy.
 *
 * The copy is a grid of 8x4-pixel tiles of 32 bytes: 4 rows of 8 bytes.
 * A slot pair (lo at x, hi at x+pw with pw==4, single slot row) occupies one
 * 8-pixel tile column per pass: bytes 0..3 of each 8-byte row are the lo
 * slot's 4 pixels and bytes 4..7 the hi slot's 4 pixels.
 *   S = 256*(int8_t)hi + lo;  dst[row] += alpha*S + beta
 */
/* Beta terms do not depend on the row: dst[r] += sum_i (alpha_i*S_i[r] + beta_i)
 * is evaluated as dst[r] += sum_i alpha_i*S_i[r], then + sum_i beta_i once at
 * the end (per batch), so the inner loop is a single fmadd per pixel. */
static void gx_reduce_t4_tile8(float *dst, uint32_t rows, const uint8_t *buf,
                               int np, int ph, const float *alpha, float beta_sum) {
    int tr, r, i;
    for (tr = 0; tr < ph; tr += 4) {
        uint32_t row0 = (uint32_t)tr * 4u;
        const uint8_t *rp = buf + (size_t)(tr >> 2) * (size_t)np * 32u;
        if (row0 >= rows) break;
        if (row0 + 16u <= rows) {
            float *d = dst + row0;
            float a0  = d[0],  a1  = d[1],  a2  = d[2],  a3  = d[3];
            float a4  = d[4],  a5  = d[5],  a6  = d[6],  a7  = d[7];
            float a8  = d[8],  a9  = d[9],  a10 = d[10], a11 = d[11];
            float a12 = d[12], a13 = d[13], a14 = d[14], a15 = d[15];
            const uint8_t *q = rp;
            for (i = 0; i < np; i++, q += 32) {
                float al = alpha[i];
                a0  += al * gx_t4_s(q[4], q[0]);
                a1  += al * gx_t4_s(q[5], q[1]);
                a2  += al * gx_t4_s(q[6], q[2]);
                a3  += al * gx_t4_s(q[7], q[3]);
                a4  += al * gx_t4_s(q[12], q[8]);
                a5  += al * gx_t4_s(q[13], q[9]);
                a6  += al * gx_t4_s(q[14], q[10]);
                a7  += al * gx_t4_s(q[15], q[11]);
                a8  += al * gx_t4_s(q[20], q[16]);
                a9  += al * gx_t4_s(q[21], q[17]);
                a10 += al * gx_t4_s(q[22], q[18]);
                a11 += al * gx_t4_s(q[23], q[19]);
                a12 += al * gx_t4_s(q[28], q[24]);
                a13 += al * gx_t4_s(q[29], q[25]);
                a14 += al * gx_t4_s(q[30], q[26]);
                a15 += al * gx_t4_s(q[31], q[27]);
            }
            d[0]  = a0  + beta_sum; d[1]  = a1  + beta_sum; d[2]  = a2  + beta_sum; d[3]  = a3  + beta_sum;
            d[4]  = a4  + beta_sum; d[5]  = a5  + beta_sum; d[6]  = a6  + beta_sum; d[7]  = a7  + beta_sum;
            d[8]  = a8  + beta_sum; d[9]  = a9  + beta_sum; d[10] = a10 + beta_sum; d[11] = a11 + beta_sum;
            d[12] = a12 + beta_sum; d[13] = a13 + beta_sum; d[14] = a14 + beta_sum; d[15] = a15 + beta_sum;
        } else {
            for (r = 0; r < 4; r++) {
                uint32_t row = row0 + (uint32_t)r * 4u;
                const uint8_t *qb = rp + (size_t)r * 8u;
                if (row >= rows) break;
                if (row + 4u <= rows) {
                    float a0 = dst[row + 0], a1 = dst[row + 1], a2 = dst[row + 2], a3 = dst[row + 3];
                    const uint8_t *q = qb;
                    for (i = 0; i < np; i++, q += 32) {
                        float al = alpha[i];
                        a0 += al * gx_t4_s(q[4], q[0]);
                        a1 += al * gx_t4_s(q[5], q[1]);
                        a2 += al * gx_t4_s(q[6], q[2]);
                        a3 += al * gx_t4_s(q[7], q[3]);
                    }
                    dst[row + 0] = a0 + beta_sum; dst[row + 1] = a1 + beta_sum;
                    dst[row + 2] = a2 + beta_sum; dst[row + 3] = a3 + beta_sum;
                } else {
                    int j;
                    for (j = 0; j < 4 && row + (uint32_t)j < rows; j++) {
                        float acc = dst[row + (uint32_t)j];
                        const uint8_t *q = qb + j;
                        for (i = 0; i < np; i++, q += 32)
                            acc += alpha[i] * gx_t4_s(q[4], q[0]);
                        dst[row + (uint32_t)j] = acc + beta_sum;
                    }
                }
            }
        }
    }
}

/* T4 reduce for pw >= 8 (slot width is a whole number of 8-pixel tiles):
 * one pass, slotA = lo, slotB = hi, both in the first slot row. */
static void gx_reduce_t4_wide(float *dst, uint32_t rows, const uint8_t *buf,
                              int tiles_x, int pw, int ph,
                              uint32_t slotA, uint32_t slotB, float alpha, float beta) {
    const int ax_t = (int)(slotA * (uint32_t)pw) >> 3;
    const int bx_t = (int)(slotB * (uint32_t)pw) >> 3;
    const int ntx = pw >> 3;
    const size_t row_stride = (size_t)tiles_x * 32u;
    int py, tx, j;
    for (py = 0; py < ph; py++) {
        uint32_t row0 = (uint32_t)py * (uint32_t)pw;
        const uint8_t *ta, *tb;
        if (row0 >= rows) break;
        ta = buf + (size_t)(py >> 2) * row_stride + (size_t)ax_t * 32u + (size_t)(py & 3) * 8u;
        tb = buf + (size_t)(py >> 2) * row_stride + (size_t)bx_t * 32u + (size_t)(py & 3) * 8u;
        for (tx = 0; tx < ntx; tx++) {
            uint32_t row = row0 + (uint32_t)tx * 8u;
            const uint8_t *qa = ta + (size_t)tx * 32u;
            const uint8_t *qb = tb + (size_t)tx * 32u;
            if (row >= rows) break;
            if (row + 8u <= rows) {
                float *d = dst + row;
                for (j = 0; j < 8; j++)
                    d[j] += alpha * gx_t4_s(qb[j], qa[j]) + beta;
            } else {
                for (j = 0; j < 8 && row + (uint32_t)j < rows; j++)
                    dst[row + (uint32_t)j] += alpha * gx_t4_s(qb[j], qa[j]) + beta;
            }
        }
    }
}

/* tensors whose texture bytes were already flushed to main memory */
#define GX_FLUSH_MAX 512
static const void *gx_flushed[GX_FLUSH_MAX];
static int gx_flushed_n = 0;

static void gx_flush_tex(const void *ptr, uint32_t bytes) {
    int i;
    for (i = 0; i < gx_flushed_n; i++)
        if (gx_flushed[i] == ptr) return;
    DCFlushRange((void *)ptr, bytes);
    if (gx_flushed_n < GX_FLUSH_MAX) gx_flushed[gx_flushed_n++] = ptr;
}

static void gx_draw_quad(int x0, int y0, int w, int h) {
    GX_Begin(GX_QUADS, GX_VTXFMT0, 4);
    GX_Position2f32((f32)x0, (f32)y0);
    GX_TexCoord2f32(0.0f, 0.0f);
    GX_Position2f32((f32)(x0 + w), (f32)y0);
    GX_TexCoord2f32(1.0f / 8.0f, 0.0f);
    GX_Position2f32((f32)(x0 + w), (f32)(y0 + h));
    GX_TexCoord2f32(1.0f / 8.0f, 1.0f);
    GX_Position2f32((f32)x0, (f32)(y0 + h));
    GX_TexCoord2f32(0.0f, 1.0f);
    GX_End();
}

int  wl_gx_matvec(float *dst, const wl_tensor *t, const float *x);

static void gx_apply_layout(void) {
    int k;
    /* product stages 0..7: PREV += lerp(HALF, TEXC, KONST) - HALF (sign in the op) */
    for (k = 0; k < 8; k++) {
        u8 st = GX_TEVSTAGE0 + k;
        GX_SetTevOrder(st, GX_TEXCOORD0 + k, GX_TEXMAP0, GX_COLORNULL);
        GX_SetTevColorIn(st, GX_CC_HALF, GX_CC_TEXC, GX_CC_KONST, k == 0 ? GX_CC_ZERO : GX_CC_CPREV);
        GX_SetTevColorOp(st, GX_TEV_ADD, GX_TB_SUBHALF, GX_CS_SCALE_1, GX_FALSE, GX_TEVPREV);
        /* K register (k>>2) channel (k&3): K0.R,G,B,A,K1.R,G,B,A -> stages 0..7 */
        GX_SetTevKColorSel(st, (u8)(GX_TEV_KCSEL_K0_R + 4 * (k & 3) + (k >> 2)));
        GX_SetTevAlphaIn(st, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO);
        GX_SetTevAlphaOp(st, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
        GX_SetTevSwapMode(st, GX_TEV_SWAP0, GX_TEV_SWAP0);
        /* raw TEV color env value: same fields as GX_SetTevColorIn/Op, op/bias
         * bits are supplied per pass (0x00030000 region) */
        gx_tev_base[k] = ((uint32_t)(0xC0 + 2 * k) << 24)
                       | ((uint32_t)GX_TEVPREV << 22)
                       | ((uint32_t)GX_CS_SCALE_1 << 20)
                       | ((uint32_t)GX_CC_HALF << 12)
                       | ((uint32_t)GX_CC_TEXC << 8)
                       | ((uint32_t)GX_CC_KONST << 4)
                       | (uint32_t)(k == 0 ? GX_CC_ZERO : GX_CC_CPREV);
    }
    /* stages 8..15 (high draw): eight arithmetic shifts right of the 11-bit
     * sum: x8 = floor(S/256), range [-4, 3].  Clamp stays off (as in the low
     * draw) so the EFB byte is the two's-complement value; the PS reduce
     * loads it as s8 (GQR7). */
    for (k = 8; k < 16; k++) {
        u8 st = GX_TEVSTAGE0 + k;
        GX_SetTevOrder(st, GX_TEXCOORDNULL, GX_TEXMAP_NULL, GX_COLORNULL);
        GX_SetTevColorIn(st, GX_CC_ZERO, GX_CC_ZERO, GX_CC_ZERO, GX_CC_CPREV);
        GX_SetTevKColorSel(st, GX_TEV_KCSEL_1);
        GX_SetTevColorOp(st, GX_TEV_ADD, GX_TB_ZERO, GX_CS_DIVIDE_2, GX_FALSE, GX_TEVPREV);
        GX_SetTevAlphaIn(st, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO, GX_CA_ZERO);
        GX_SetTevAlphaOp(st, GX_TEV_ADD, GX_TB_ZERO, GX_CS_SCALE_1, GX_TRUE, GX_TEVPREV);
        GX_SetTevSwapMode(st, GX_TEV_SWAP0, GX_TEV_SWAP0);
    }
    GX_SetNumTevStages(16);
}

int wl_gx_init(void) {
    GXColor black = { 0, 0, 0, 0 };
    Mtx44 proj;
    Mtx id, tm;
    int k, j;

    if (gx_ready) return 0;
    memset(gx_fifo, 0, sizeof(gx_fifo));
    GX_Init(MEM_K0_TO_K1(gx_fifo), sizeof(gx_fifo));

    GX_SetCopyClear(black, GX_MAX_Z24);
    GX_SetPixelFmt(GX_PF_RGB8_Z24, GX_ZC_LINEAR);
    GX_SetViewport(0, 0, EFB_W, EFB_H, 0, 1);
    GX_SetScissor(0, 0, EFB_W, EFB_H);
    guOrtho(proj, 0, EFB_H, 0, EFB_W, 0, 1);
    GX_LoadProjectionMtx(proj, GX_ORTHOGRAPHIC);
    guMtxIdentity(id);
    GX_LoadPosMtxImm(id, GX_PNMTX0);
    GX_SetCurrentMtx(GX_PNMTX0);

    GX_SetCullMode(GX_CULL_NONE);
    GX_SetClipMode(GX_CLIP_DISABLE);
    GX_SetZMode(GX_FALSE, GX_ALWAYS, GX_FALSE);
    GX_SetBlendMode(GX_BM_NONE, GX_BL_ONE, GX_BL_ZERO, GX_LO_CLEAR);
    GX_SetAlphaCompare(GX_ALWAYS, 0, GX_AOP_AND, GX_ALWAYS, 0);
    GX_SetColorUpdate(GX_TRUE);
    GX_SetAlphaUpdate(GX_FALSE);
    GX_SetDither(GX_FALSE);
    GX_SetFog(GX_FOG_NONE, 0, 1, 0, 1, black);
    GX_SetCopyFilter(GX_FALSE, NULL, GX_FALSE, NULL);
    GX_SetNumChans(1);
    GX_SetChanCtrl(GX_COLOR0A0, GX_DISABLE, GX_SRC_REG, GX_SRC_REG, 0, GX_DF_NONE, GX_AF_NONE);
    GX_SetNumIndStages(0);
    for (k = 0; k < 16; k++) GX_SetTevDirect(GX_TEVSTAGE0 + k);

    GX_ClearVtxDesc();
    GX_SetVtxDesc(GX_VA_POS, GX_DIRECT);
    GX_SetVtxDesc(GX_VA_TEX0, GX_DIRECT);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_POS, GX_POS_XY, GX_F32, 0);
    GX_SetVtxAttrFmt(GX_VTXFMT0, GX_VA_TEX0, GX_TEX_ST, GX_F32, 0);

    /* texcoord j samples plane j of a pass texture: u in [j/8, (j+1)/8] */
    GX_SetNumTexGens(8);
    for (j = 0; j < 8; j++) {
        guMtxTrans(tm, (f32)j / 8.0f, 0.0f, 0.0f);
        GX_LoadTexMtxImm(tm, GX_TEXMTX0 + 3 * j, GX_MTX2x4);
        GX_SetTexCoordGen(GX_TEXCOORD0 + j, GX_TG_MTX2x4, GX_TG_TEX0, GX_TEXMTX0 + 3 * j);
    }

    gx_apply_layout();
    GX_Flush();   /* push the layout's shadow state (genMode etc.) once */
    gx_genmode_8 = 8u | (1u << 4) | (7u << 10);
    gx_genmode_16 = 8u | (1u << 4) | (15u << 10);

    wl_gpu_matvec_hook = wl_gx_matvec;
    gx_ready = 1;
    return 0;
}

void wl_gx_forget_textures(void) { gx_flushed_n = 0; }

/* RGB bytes of EFB pixel (x,y) from an RGBA8 texture copy of width cw */
static inline void gx_read_rgb(const uint8_t *buf, int cw, int x, int y, int rgb[3]) {
    size_t tile = (size_t)((y >> 2) * (cw >> 2) + (x >> 2));
    const uint8_t *tp = buf + (tile << 6);
    int i = ((y & 3) << 2) | (x & 3);
    rgb[0] = tp[2 * i + 1];
    rgb[1] = tp[32 + 2 * i];
    rgb[2] = tp[32 + 2 * i + 1];
}

#define GX_MAX_PASSES 256
static float gx_alpha[GX_MAX_PASSES], gx_beta[GX_MAX_PASSES];
static float gx_alpha2[GX_MAX_PASSES][2] __attribute__((aligned(8)));
static float gx_const2[2] __attribute__((aligned(8)));
extern void wl_gx_reduce_t4_tile8_ps(float *dst, uint32_t rows, const uint8_t *buf,
                                     int np, int ph, const float *alpha2, const float *const2);
extern void wl_gx_reduce_t4_wide128_ps(float *dst, const uint8_t *buf, int np, int ph,
                                       const float *alpha2);

int wl_gx_matvec(float *dst, const wl_tensor *t, const float *x) {
    wl_tex_geom g;
    const float *sc, *bi;
    const uint8_t *tex;
    uint32_t r, c, p, p0, passes;
    int pw, ph, tw, slots_x, slots_y, fmt, mult, is_t4, bpp, use_wide_ps;
    float xs = 0.0f, wide_beta;

    if (!gx_ready) return -1;
    if (wl_tex_geom_calc(t->rows, t->cols, t->bits, &g) != WL_OK) return -1;
    passes = g.passes;
    if (passes > GX_MAX_PASSES) return -1;

    sc = (const float *)t->data;
    bi = sc + t->rows;
    tex = t->data + g.hdr32;
    gx_flush_tex(tex, passes * g.pass_bytes);

    is_t4 = (t->bits == WL_BITS_T4);
    fmt = is_t4 ? GX_TF_I4 : GX_TF_RGBA8;
    mult = is_t4 ? 17 : 1;
    bpp = is_t4 ? 1 : 4;                 /* EFB copy bytes per pixel (R8 vs RGBA8) */
    pw = (int)g.pw; ph = (int)g.ph; tw = 8 * pw;
    slots_x = EFB_W / pw; slots_y = EFB_H / ph;

    for (c = 0; c < t->cols; c++) xs += x[c];
    for (r = 0; r < t->rows; r++) dst[r] = 0.0f;
    /* wide128 leaves the per-pass beta to the C caller (added once at the end) */
    use_wide_ps = is_t4 && pw == 128 && t->rows == 128u * (uint32_t)ph;
    wide_beta = 0.0f;

    gx_n_matvecs++;
    for (p0 = 0; p0 < passes; ) {
        uint32_t np = passes - p0, used, i;
        int cw, ch;
        uint64_t tb = wl_platform_now_us(), ts1, ts2;
        if (is_t4) {
            /* T4 copies only the red channel (GX_CTF_R8, I8-tiled): 1 byte per
             * pixel, so a batch fits easily and all slots stay in one slot row
             * (needed by the tile8/wide reduce kernels). */
            uint32_t maxp = (uint32_t)(slots_x / 2);
            if (maxp < 1) maxp = 1;
            if (np > maxp) np = maxp;
            cw = (int)(2 * np) * pw;
            ch = ph;
        } else {
            if (np > (uint32_t)(slots_x * slots_y / 2)) np = (uint32_t)(slots_x * slots_y / 2);
            for (;;) {
                used = 2 * np;
                cw = (int)(used < (uint32_t)slots_x ? used : (uint32_t)slots_x) * pw;
                ch = (int)((used + (uint32_t)slots_x - 1) / (uint32_t)slots_x) * ph;
                if ((uint32_t)cw * (uint32_t)ch * 4u <= GX_COPY_BYTES || np <= 1) break;
                np--;
            }
        }
        if (np == 0 || (uint32_t)cw * (uint32_t)ch * (uint32_t)bpp > GX_COPY_BYTES) return -1;
        gx_n_batches++;

        for (i = 0; i < np; i++) {
            float xv[8], m = 0.0f, inv, xscale;
            int cbyte[8], neg[8], csum = 0;
            uint8_t kc[8];
            uint32_t slotA, slotB;
            int k;
            p = p0 + i;
            for (k = 0; k < 8; k++) {
                xv[k] = x[8u * p + (uint32_t)k];
                if (fabsf(xv[k]) > m) m = fabsf(xv[k]);
            }
            if (m == 0.0f) {
                gx_alpha[p] = 0.0f; gx_beta[p] = 0.0f;
                gx_alpha2[p][0] = 0.0f; gx_alpha2[p][1] = 0.0f;
                for (k = 0; k < 8; k++) { cbyte[k] = 0; neg[k] = 0; }
                csum = 0;
                continue;
            }
            inv = 254.0f / m;
            for (k = 0; k < 8; k++) {
                int v = (int)(xv[k] * inv + (xv[k] >= 0.0f ? 0.5f : -0.5f));
                if (v > 254) v = 254; else if (v < -254) v = -254;
                if (v == 128) v = 127; else if (v == -128) v = -127;
                neg[k] = (v < 0); cbyte[k] = v < 0 ? -v : v; csum += v;
            }
            xscale = m / 254.0f;
            gx_alpha[p] = xscale * 256.0f / (float)mult;
            gx_beta[p] = xscale * 128.0f * (float)csum / (float)mult;
            gx_alpha2[p][0] = gx_alpha[p];
            gx_alpha2[p][1] = gx_alpha[p];
            for (k = 0; k < 8; k++) kc[k] = (uint8_t)cbyte[k];
            gx_set_kcolor(0, kc[0], kc[1], kc[2], kc[3]);
            gx_set_kcolor(1, kc[4], kc[5], kc[6], kc[7]);
            for (k = 0; k < 8; k++)
                gx_bp(gx_tev_base[k] | (neg[k] ? GX_OP_SUB_BITS : GX_OP_ADD_BITS));
            if (pw != gx_tex_pw || ph != gx_tex_ph || fmt != gx_tex_fmt) {
                GXTexObj obj;
                GX_InitTexObj(&obj, (void *)(tex + (size_t)p * g.pass_bytes), (u16)tw, (u16)ph,
                              (u8)fmt, GX_CLAMP, GX_CLAMP, GX_FALSE);
                GX_InitTexObjFilterMode(&obj, GX_NEAR, GX_NEAR);
                GX_LoadTexObj(&obj, GX_TEXMAP0);
                gx_tex_pw = pw; gx_tex_ph = ph; gx_tex_fmt = fmt;
            } else {
                /* same size/format: only the base address (BP 0x94) changes */
                uint32_t addr = MEM_VIRTUAL_TO_PHYSICAL(tex + (size_t)p * g.pass_bytes) >> 5;
                gx_bp(0x94000000u | (addr & 0xFFFFFFu));
            }

            slotA = 2 * i; slotB = 2 * i + 1;
            gx_n_passes++;
            gx_bp(gx_genmode_8);
            gx_draw_quad((int)(slotA % (uint32_t)slots_x) * pw, (int)(slotA / (uint32_t)slots_x) * ph, pw, ph);
            gx_bp(gx_genmode_16);
            gx_draw_quad((int)(slotB % (uint32_t)slots_x) * pw, (int)(slotB / (uint32_t)slots_x) * ph, pw, ph);
        }

        ts1 = wl_platform_now_us();
        gx_t_issue += ts1 - tb;
        GX_SetTexCopySrc(0, 0, (u16)cw, (u16)ch);
        GX_SetTexCopyDst((u16)cw, (u16)ch, is_t4 ? GX_CTF_R8 : GX_TF_RGBA8, GX_FALSE);
        GX_CopyTex(gx_copy, GX_FALSE);
        GX_DrawDone();
        DCInvalidateRange(gx_copy, (u32)(cw * ch * bpp));
        gx_n_copy_bytes += (uint64_t)cw * (uint64_t)ch * (uint64_t)bpp;
        ts2 = wl_platform_now_us();
        gx_t_wait += ts2 - ts1;

        if (is_t4) {
            if (pw == 4) {
                float beta_sum = 0.0f;
                uint64_t tr0 = wl_platform_now_us();
                for (i = 0; i < np; i++) beta_sum += gx_beta[p0 + i];
                if ((t->rows & 15u) == 0u) {
                    gx_const2[0] = beta_sum; gx_const2[1] = beta_sum;
                    wl_ppc_init();   /* GQR/HID2 state must be fresh right before the PS kernel */
                    wl_gx_reduce_t4_tile8_ps(dst, t->rows, gx_copy, (int)np, ph,
                                             &gx_alpha2[p0][0], gx_const2);
                } else {
                    gx_reduce_t4_tile8(dst, t->rows, gx_copy, (int)np, ph, gx_alpha + p0, beta_sum);
                }
                gx_t_red_ps += wl_platform_now_us() - tr0;
                gx_n_px_ps += (uint32_t)(ph * pw) * np;
            } else {
                uint64_t tr0 = wl_platform_now_us();
                if (use_wide_ps) {
                    uint32_t j;
                    for (j = 0; j < np; j++) wide_beta += gx_beta[p0 + j];
                    wl_ppc_init();
                    wl_gx_reduce_t4_wide128_ps(dst, gx_copy, (int)np, ph, &gx_alpha2[p0][0]);
                } else {
                    for (i = 0; i < np; i++) {
                        p = p0 + i;
                        if (gx_alpha[p] == 0.0f && gx_beta[p] == 0.0f) continue;
                        gx_reduce_t4_wide(dst, t->rows, gx_copy, cw >> 3, pw, ph,
                                          2 * i, 2 * i + 1, gx_alpha[p], gx_beta[p]);
                    }
                }
                gx_t_red_wide += wl_platform_now_us() - tr0;
                {
                    uint32_t j;
                    for (j = 0; j < np; j++)
                        if (gx_alpha[p0 + j] != 0.0f || gx_beta[p0 + j] != 0.0f)
                            gx_n_px_wide += (uint32_t)(ph * pw);
                }
            }
            {
                uint32_t j;
                for (j = 0; j < np; j++)
                    if (gx_alpha[p0 + j] != 0.0f || gx_beta[p0 + j] != 0.0f)
                        gx_n_pixels += (uint32_t)(ph * pw);
            }
        } else {
            for (i = 0; i < np; i++) {
                float alpha, beta;
                uint32_t slotA, slotB;
                int px, py;
                p = p0 + i;
                alpha = gx_alpha[p]; beta = gx_beta[p];
                if (alpha == 0.0f && beta == 0.0f) continue;
                gx_n_pixels += (uint32_t)(ph * pw);
                slotA = 2 * i; slotB = 2 * i + 1;
                for (py = 0; py < ph; py++) {
                    for (px = 0; px < pw; px++) {
                        int lo[3], hi[3];
                        int pix = py * pw + px;
                        int ax = (int)(slotA % (uint32_t)slots_x) * pw + px;
                        int ay = (int)(slotA / (uint32_t)slots_x) * ph + py;
                        int bx = (int)(slotB % (uint32_t)slots_x) * pw + px;
                        int by = (int)(slotB / (uint32_t)slots_x) * ph + py;
                        int chn;
                        gx_read_rgb(gx_copy, cw, ax, ay, lo);
                        gx_read_rgb(gx_copy, cw, bx, by, hi);
                        for (chn = 0; chn < 3; chn++) {
                            uint32_t row = (uint32_t)(3 * pix + chn);
                            if (row < t->rows) {
                                int S = 256 * (int)(int8_t)hi[chn] + lo[chn];
                                dst[row] += alpha * (float)S + beta;
                            }
                        }
                    }
                }
            }
        }
        gx_t_reduce += wl_platform_now_us() - ts2;
        p0 += np;
    }
    if (use_wide_ps && wide_beta != 0.0f)
        for (r = 0; r < t->rows; r++) dst[r] += wide_beta;

    for (r = 0; r < t->rows; r++) dst[r] = sc[r] * dst[r] + bi[r] * xs;
    return 0;
}
