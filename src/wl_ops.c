/* wiillama - transformer ops, attention and sampling (portable C) */
#include <math.h>
#include "wl_internal.h"

/* degree-6 Cody-Waite expf for [-87.3, 88.7] */
float wl_expf(float x) {
    float t, r, p;
    int32_t k;
    uint32_t bits;
    if (x < -87.3f) return 0.0f;
    if (x > 88.7f) x = 88.7f;
    t = x * 1.4426950408889634f;
    k = (int32_t)(t >= 0.0f ? t + 0.5f : t - 0.5f);
    r = x - (float)k * 0.6931471805599453f;
    p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f +
        r * (0.008333334f + r * 0.0013888889f)))));
    if (k < -126) return 0.0f;
    if (k > 127) k = 127;
    bits = (uint32_t)(k + 127) << 23;
    { float s; memcpy(&s, &bits, 4); return p * s; }
}

void wl_add(float *dst, const float *src, int n) {
    int i;
    for (i = 0; i < n; i++) dst[i] += src[i];
}

void wl_rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f, inv;
    int i;
    for (i = 0; i < n; i++) ss += x[i] * x[i];
    inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

/* Llama rotate_half: pairs (i, i + half) */
void wl_rope_apply(float *v, int n_heads, int head_dim,
                   const float *cosT, const float *sinT) {
    int h, i, half = head_dim / 2;
    for (h = 0; h < n_heads; h++) {
        float *b = v + (size_t)h * head_dim;
        for (i = 0; i < half; i++) {
            float a = b[i], c = b[i + half];
            b[i]        = a * cosT[i] - c * sinT[i];
            b[i + half] = a * sinT[i] + c * cosT[i];
        }
    }
}

void wl_swiglu(float *h, const float *gate, const float *up, int n) {
    int i;
#ifdef WL_HAVE_PPC_ASM
    if (n > 0 && (n & 1) == 0) {
        wl_ppc_init();
        wl_ppc_swiglu(h, gate, up, n);
        return;
    }
#endif
    for (i = 0; i < n; i++) {
        float g = gate[i];
        h[i] = (g / (1.0f + wl_expf(-g))) * up[i];
    }
}

void wl_softmax(float *x, int n) {
    float m = x[0], s = 0.0f, inv;
    int i;
    for (i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (i = 0; i < n; i++) { x[i] = wl_expf(x[i] - m); s += x[i]; }
    inv = 1.0f / s;
    for (i = 0; i < n; i++) x[i] *= inv;
}

/* symmetric int8 quantization with absmax scale */
void wl_quant_i8(int8_t *dst, float *scale_out, const float *src, int d) {
    float amax = 0.0f, inv, s;
    int i;
    for (i = 0; i < d; i++) { float a = src[i] < 0 ? -src[i] : src[i]; if (a > amax) amax = a; }
    if (amax < 1e-8f) { *scale_out = 1e-8f; for (i = 0; i < d; i++) dst[i] = 0; return; }
    s = amax / 127.0f;
    inv = 127.0f / amax;
    *scale_out = s;
    for (i = 0; i < d; i++) {
        float v = src[i] * inv;
        int q = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

/* single-head attention over T cached int8 KV positions */
void wl_attn_head(const float *q_head, const wl_kv_view *kv, float *scores, float *out_head) {
    int d = kv->head_dim, T = kv->T, t, i;
    const int8_t *k = kv->k, *v = kv->v;
    float scale = kv->scale;
#ifdef WL_HAVE_PPC_ASM
    if (d > 0 && (d & 15) == 0) {
        wl_ppc_init();
        wl_ppc_attn_dot(q_head, kv, scores);
        wl_softmax(scores, T);
        for (t = 0; t < T; t++) scores[t] *= kv->vs[t];
        wl_ppc_attn_accum(scores, v, T, d, out_head);
        return;
    }
#endif
    for (t = 0; t < T; t++) {
        const int8_t *kt = k + (size_t)t * d;
        float dot = 0.0f;
        for (i = 0; i < d; i++) dot += q_head[i] * (float)kt[i];
        scores[t] = dot * kv->ks[t] * scale;
    }
    wl_softmax(scores, T);
    for (i = 0; i < d; i++) out_head[i] = 0.0f;
    for (t = 0; t < T; t++) {
        const int8_t *vt = v + (size_t)t * d;
        float w = scores[t] * kv->vs[t];
        for (i = 0; i < d; i++) out_head[i] += w * (float)vt[i];
    }
}

static inline uint32_t rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static inline float rng_f32(uint32_t *s) {
    return (float)(rng_next(s) >> 8) * (1.0f / 16777216.0f);
}

uint32_t wl_sample(const float *logits_in, int n, const wl_gen_params *p,
                   const uint32_t *recent, int n_recent, uint32_t *rng) {
    float *w = (float *)logits_in; /* caller lets us clobber the logits buffer */
    float temp = p->temperature, maxv, sum = 0.0f, inv_max;
    uint32_t best = 0;
    int i, k;

    if (p->repeat_penalty > 1.0f) {
        for (k = 0; k < n_recent; k++) {
            uint32_t id = recent[k];
            if (id < (uint32_t)n) {
                float v = w[id];
                w[id] = (v > 0.0f) ? v / p->repeat_penalty : v * p->repeat_penalty;
            }
        }
    }
    maxv = w[0]; best = 0;
    for (i = 1; i < n; i++) if (w[i] > maxv) { maxv = w[i]; best = (uint32_t)i; }
    if (temp <= 0.0f) return best;

    /* weights relative to the maximum */
    inv_max = 1.0f / temp;
    for (i = 0; i < n; i++) {
        float v = w[i];
        if (v < maxv - 88.0f * temp) v = 0.0f; else v = wl_expf((v - maxv) * inv_max);
        w[i] = v;
    }
    if (p->min_p > 0.0f) {
        float thr = p->min_p;
        for (i = 0; i < n; i++) if (w[i] < thr) w[i] = 0.0f;
    }
    for (i = 0; i < n; i++) sum += w[i];
    if (!(sum > 0.0f)) return best;

    /* top-k / top-p are applied as one weight cutoff found by bisection */
    {
        float cutoff = 0.0f;   /* keep weights >= cutoff */
        if (p->top_p > 0.0f && p->top_p < 1.0f) {
            float lo = 0.0f, hi = 1.0f, target = p->top_p * sum;
            for (k = 0; k < 24; k++) {
                float mid = 0.5f * (lo + hi), s = 0.0f;
                for (i = 0; i < n; i++) if (w[i] > mid) s += w[i];
                if (s > target) lo = mid; else hi = mid;
            }
            if (lo > cutoff) cutoff = lo;
        }
        if (p->top_k > 0 && p->top_k < n) {
            float lo = 0.0f, hi = 1.0f;
            for (k = 0; k < 24; k++) {
                float mid = 0.5f * (lo + hi);
                int c = 0;
                for (i = 0; i < n; i++) if (w[i] > mid) c++;
                if (c >= p->top_k) lo = mid; else hi = mid;
            }
            /* keep all weights >= lo; lo is (about) the k-th largest weight */
            if (lo > cutoff) cutoff = lo;
        }
        if (cutoff > 0.0f) {
            sum = 0.0f;
            for (i = 0; i < n; i++) {
                if (w[i] < cutoff) w[i] = 0.0f;
                sum += w[i];
            }
            if (!(sum > 0.0f)) return best;
        }
    }

    {
        float u = rng_f32(rng) * sum, acc = 0.0f;
        for (i = 0; i < n; i++) {
            acc += w[i];
            if (acc >= u && w[i] > 0.0f) return (uint32_t)i;
        }
    }
    return best;
}
