/* wiillama - engine: memory planning, forward pass, generation, chat */
#include <math.h>
#include "wl_internal.h"

/* pref 0: fast bank first; pref 1: big bank first */
uint8_t *wl_take(wl_engine *e, int pref, uint32_t size, uint32_t align) {
    wl_arena *first  = pref ? e->a1 : e->a0;
    wl_arena *second = pref ? e->a0 : e->a1;
    void *p;
    if (size == 0) size = 1;
    if (first) { p = wl_arena_alloc(first, size, align); if (p) return (uint8_t *)p; }
    if (second && second != first) { p = wl_arena_alloc(second, size, align); if (p) return (uint8_t *)p; }
    return NULL;
}

void wl_gen_default(wl_gen_params *p) {
    memset(p, 0, sizeof(*p));
    p->max_tokens = 128;
    p->temperature = 0.7f;
    p->top_p = 0.9f;
    p->top_k = 40;
    p->min_p = 0.0f;
    p->repeat_penalty = 1.1f;
    p->repeat_last_n = 64;
    p->seed = 0x9E3779B9u;
}

static void wl_embed_row(const wl_engine *e, uint32_t id, float *out) {
    const wl_tensor *t = e->m.w.embed;
    const wl_config *c = &e->m.cfg;
    const uint8_t *row = t->data + (size_t)id * t->row_bytes;
    uint32_t i, g, cols = c->dim;
    if (id >= c->vocab_size) { for (i = 0; i < cols; i++) out[i] = 0.0f; return; }
    if (t->bits == WL_BITS_T4 || t->bits == WL_BITS_T8) {
        const float *sc = (const float *)t->data;
        float scale = sc[id], bias = sc[t->rows + id];
        for (i = 0; i < cols; i++) out[i] = scale * (float)wl_tex_q(t, id, i) + bias;
        return;
    }
    if (t->bits == WL_BITS_Q8) {
        float sc, bi;
        memcpy(&sc, row, 4); memcpy(&bi, row + 4, 4);
        for (i = 0; i < cols; i++) out[i] = sc * (float)row[8 + i] + bi;
        return;
    }
    {
        float rs, rm;
        uint32_t G = t->group;
        int gsz = 2 + (int)(G * t->bits / 8u);
        const uint8_t *gp = row + 8;
        uint8_t q[64];
        memcpy(&rs, row, 4); memcpy(&rm, row + 4, 4);
        for (g = 0; g < t->ngroups; g++, gp += gsz) {
            float gs = rs * (float)gp[0], gb = rm * (float)gp[1];
            wl_unpack_group(t->bits, gp + 2, q, (int)G);
            for (i = 0; i < G; i++) {
                uint32_t o = g * G + i;
                if (o < cols) out[o] = gs * (float)q[i] + gb;
            }
        }
    }
}

static inline void project(wl_engine *e, float *dst, const wl_tensor *t, const float *x) {
    if (t->bits == WL_BITS_T4 || t->bits == WL_BITS_T8) {
        if (!(e->flags & WL_FLAG_CPU_EXACT)) {
            if (wl_gpu_matvec_hook && wl_gpu_matvec_hook(dst, t, x) == 0) return;
            wl_tex_matvec_tev(dst, t, x);
            return;
        }
        wl_tex_matvec_ref(dst, t, x);
        return;
    }
    wl_prep_x(t, x, e->xpad, e->xsum);
    wl_matvec(e->kern, dst, t, e->xpad, e->xsum, e->stage);
}

/* run one token at position pos == n_cached */
int wl_forward(wl_engine *e, uint32_t token, int pos) {
    const wl_config *c = &e->m.cfg;
    const wl_weights *w = &e->m.w;
    const int dim = (int)c->dim, hd = (int)c->head_dim;
    const int nh = (int)c->n_heads, nkv = (int)c->n_kv_heads, grp = nh / nkv;
    const int mlp = (int)c->mlp_dim, half = (int)c->half_dim;
    const float a_scale = 1.0f / sqrtf((float)hd);
    int l, h;
    uint32_t i;

    if (pos != e->n_cached || pos >= e->max_seq) return WL_ERR_STATE;
    if (token >= c->vocab_size) return WL_ERR_ARG;

    wl_embed_row(e, token, e->x);

    for (i = 0; i < (uint32_t)half; i++) {
        float ang = (float)pos * e->inv_freq[i];
        e->rcos[i] = cosf(ang);
        e->rsin[i] = sinf(ang);
    }

    for (l = 0; l < (int)c->n_layers; l++) {
        const wl_tensor *tn = w->layer[l].attn_norm;
        wl_rmsnorm(e->xb, e->x, (const float *)tn->data, dim, c->rms_eps);

        project(e, e->q, w->layer[l].wq, e->xb);
        project(e, e->kvec, w->layer[l].wk, e->xb);
        project(e, e->vvec, w->layer[l].wv, e->xb);

        wl_rope_apply(e->q, nh, hd, e->rcos, e->rsin);
        wl_rope_apply(e->kvec, nkv, hd, e->rcos, e->rsin);

        for (h = 0; h < nkv; h++) {
            size_t head_row = (size_t)(l * nkv + h) * e->max_seq + (size_t)pos;
            int8_t *kdst = e->kcache + head_row * (size_t)hd;
            int8_t *vdst = e->vcache + head_row * (size_t)hd;
            wl_quant_i8(kdst, &e->kscale[head_row], e->kvec + (size_t)h * hd, hd);
            wl_quant_i8(vdst, &e->vscale[head_row], e->vvec + (size_t)h * hd, hd);
        }

        for (h = 0; h < nh; h++) {
            int kvh = h / grp;
            size_t head_row = (size_t)(l * nkv + kvh) * e->max_seq;
            int T = pos + 1, start = 0;
            wl_kv_view kv;
            if (c->sliding_window && T > (int)c->sliding_window) start = T - (int)c->sliding_window;
            kv.k  = e->kcache + (head_row + (size_t)start) * (size_t)hd;
            kv.v  = e->vcache + (head_row + (size_t)start) * (size_t)hd;
            kv.ks = e->kscale + head_row + (size_t)start;
            kv.vs = e->vscale + head_row + (size_t)start;
            kv.T = T - start;
            kv.head_dim = hd;
            kv.scale = a_scale;
            wl_attn_head(e->q + (size_t)h * hd, &kv, e->scores, e->att + (size_t)h * hd);
        }

        project(e, e->xb, w->layer[l].wo, e->att);
        wl_add(e->x, e->xb, dim);

        tn = w->layer[l].ffn_norm;
        wl_rmsnorm(e->xb, e->x, (const float *)tn->data, dim, c->rms_eps);
        project(e, e->gate, w->layer[l].wgate, e->xb);
        project(e, e->up, w->layer[l].wup, e->xb);
        wl_swiglu(e->gate, e->gate, e->up, mlp);
        project(e, e->xb, w->layer[l].wdown, e->gate);
        wl_add(e->x, e->xb, dim);
    }

    wl_rmsnorm(e->xb, e->x, (const float *)w->out_norm->data, dim, c->rms_eps);
    project(e, e->logits, w->lm_head, e->xb);

    e->cache_tok[pos] = token;
    e->n_cached = pos + 1;
    return WL_OK;
}

static uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

int wl_engine_init(wl_engine *e, const wl_engine_params *p) {
    const wl_config *c;
    uint32_t i, pad_max = 0, max_groups = 1;
    uint32_t nfloats = 0, off;
    uint32_t kvq_bytes, kvs_bytes, want_seq;
    int rc;

    memset(e, 0, sizeof(*e));
    e->rd = p->reader;
    e->a0 = p->arena0;
    e->a1 = p->arena1;
    e->flags = p->flags;
    if (p->kv_bits != 0 && p->kv_bits != 8) return WL_ERR_UNSUP;
    e->kern = wl_kernels_select(p->flags);
    if (!e->rd || !e->kern) return WL_ERR_ARG;

    rc = wl_model_load(e, p->reader);
#ifdef WL_DEBUG
    wl_platform_log("wl_model_load -> %d\n", rc);
#endif
    if (rc != WL_OK) return rc;
    c = &e->m.cfg;

    /* geometry for scratch sizing */
    for (i = 0; i < e->m.w.n_tensors; i++) {
        const wl_tensor *t = &e->m.w.all[i];
        if (t->bits == WL_BITS_F32) continue;
        if (t->role == WL_ROLE_EMBED && !c->tie_embeddings) continue; /* lookup only */
        pad_max = max_u32(pad_max, wl_tensor_pcols(t));
        if (t->bits != WL_BITS_Q8 && t->ngroups > max_groups) max_groups = t->ngroups;
    }

    /* KV cache and context length: shrink max_seq until the cache fits */
    want_seq = c->max_seq;
    if (p->max_seq && p->max_seq < want_seq) want_seq = p->max_seq;
    if (want_seq == 0) return WL_ERR_FORMAT;
    for (;;) {
        uint64_t qb = (uint64_t)2 * c->n_layers * c->kv_dim * want_seq;
        uint64_t sb = (uint64_t)2 * c->n_layers * c->n_kv_heads * want_seq * 4u;
        if (want_seq >= 16 && qb < 0x40000000u && sb < 0x40000000u) {
            uint8_t *blk;
            kvq_bytes = (uint32_t)qb;
            kvs_bytes = (uint32_t)sb;
            /* one block for int8 data + float scales so a failure consumes nothing */
            blk = wl_take(e, 0, kvq_bytes + kvs_bytes, 32);
            if (blk) {
                e->kcache = (int8_t *)blk;
                e->vcache = (int8_t *)(blk + kvq_bytes / 2);
                e->kscale = (float *)(blk + kvq_bytes);
                e->vscale = e->kscale + kvs_bytes / 8;
                break;
            }
        }
        if (want_seq <= 16) return WL_ERR_NOMEM;
        want_seq -= want_seq / 4;
        if (want_seq < 16) want_seq = 16;
    }
    e->max_seq = (int)want_seq;

    /* float scratch: one block, 8-byte aligned regions, counts rounded to even */
    {
        uint32_t n = 0;
        n += c->dim + c->dim + pad_max + 2 * max_groups + 2;
        n += c->q_dim + c->kv_dim + c->kv_dim + c->q_dim;
        n += c->mlp_dim + c->mlp_dim + c->vocab_size + want_seq;
        n += 3 * c->half_dim + (WL_STAGE_SIZE + 16) / 4;
        nfloats = (n + 1u) & ~1u;
    }
    {
        float *blk = (float *)wl_take(e, 0, nfloats * 4u, 32);
        if (!blk) return WL_ERR_NOMEM;
        off = 0;
        #define CARVE(field_, count_) do { \
            e->field_ = blk + off; \
            off += ((count_) + 1u) & ~1u; \
        } while (0)
        CARVE(x, c->dim);
        CARVE(xb, c->dim);
        CARVE(xpad, pad_max);
        CARVE(xsum, 2 * max_groups + 2);
        CARVE(q, c->q_dim);
        CARVE(kvec, c->kv_dim);
        CARVE(vvec, c->kv_dim);
        CARVE(att, c->q_dim);
        CARVE(gate, c->mlp_dim);
        CARVE(up, c->mlp_dim);
        CARVE(logits, c->vocab_size);
        CARVE(scores, want_seq);
        CARVE(rcos, c->half_dim);
        CARVE(rsin, c->half_dim);
        CARVE(inv_freq, c->half_dim);
        e->stage = (uint8_t *)(blk + off);
        off += (WL_STAGE_SIZE + 16) / 4;
        #undef CARVE
        memset(e->stage, 0, WL_STAGE_SIZE);
    }

    e->cache_tok = (uint32_t *)wl_take(e, 0, want_seq * 4u, 4);
    e->prompt_ids = (uint32_t *)wl_take(e, 0, want_seq * 4u, 4);
    e->tok_scratch_cap = 2048;
    e->tok_scratch = (uint16_t *)wl_take(e, 0, (uint32_t)e->tok_scratch_cap * 2u, 8);
    if (!e->cache_tok || !e->prompt_ids || !e->tok_scratch) return WL_ERR_NOMEM;

    for (i = 0; i < c->half_dim; i++) {
        double f = pow((double)c->rope_theta, -(double)i / (double)c->half_dim);
        e->inv_freq[i] = (float)f;
    }
    e->n_cached = 0;
    e->rng = 0x1234567u;

    e->mem.scratch_bytes = nfloats * 4u;
    e->mem.kv_bytes = kvq_bytes + kvs_bytes;
    e->mem.placed0 = e->a0 ? e->a0->used : 0;
    e->mem.placed1 = (e->a1 && e->a1 != e->a0) ? e->a1->used : 0;
    return WL_OK;
}

/* keep the longest common prefix of the prompt in the KV cache */
int wl_set_prompt(wl_engine *e, const uint32_t *ids, int n) {
    int p = 0, i, rc;
    if (n <= 0 || n > e->max_seq) return WL_ERR_ARG;
    while (p < n && p < e->n_cached && e->cache_tok[p] == ids[p]) p++;
    e->n_cached = p;
    for (i = p; i < n; i++) {
        rc = wl_forward(e, ids[i], i);
        if (rc != WL_OK) return rc;
    }
    return n;
}

static int is_stop_id(const wl_engine *e, const wl_gen_params *gp, uint32_t id) {
    uint32_t i; int k;
    for (i = 0; i < e->m.cfg.n_stops; i++) if (e->m.cfg.stops[i] == id) return 1;
    if (gp) for (k = 0; k < gp->n_stop_ids; k++) if (gp->stop_ids[k] == id) return 1;
    return 0;
}

int wl_generate(wl_engine *e, const wl_gen_params *gp, wl_piece_cb cb, void *ud,
                uint32_t *out_ids, int out_cap) {
    const wl_config *c = &e->m.cfg;
    int ngen = 0, rc;
    int limit = gp && gp->max_tokens > 0 ? gp->max_tokens : (1 << 30);
    if (e->n_cached <= 0) return WL_ERR_STATE;
    if (gp && gp->seed) e->rng = (uint32_t)gp->seed * 2654435761u + 0x7F4A7C15u;

    while (ngen < limit && e->n_cached < e->max_seq) {
        int last_n = gp && gp->repeat_last_n > 0 ? gp->repeat_last_n : 64;
        int navail = e->n_cached < last_n ? e->n_cached : last_n;
        const uint32_t *recent = e->cache_tok + (e->n_cached - navail);
        uint32_t tok;
        wl_gen_params defp;
        if (!gp) { wl_gen_default(&defp); gp = &defp; }
        tok = wl_sample(e->logits, (int)c->vocab_size, gp, recent, navail, &e->rng);
        if (is_stop_id(e, gp, tok)) break;
        if (cb) {
            const uint8_t *bytes; uint32_t len;
            if (wl_tok_piece(&e->m.tok, tok, &bytes, &len) == 0) {
                if (cb(ud, tok, bytes, (int)len)) break;
            }
        }
        if (out_ids && ngen < out_cap) out_ids[ngen] = tok;
        ngen++;
        rc = wl_forward(e, tok, e->n_cached);
        if (rc != WL_OK) return rc;
    }
    return ngen;
}

int wl_chat(wl_engine *e, const wl_chat_msg *msgs, int n_msgs, const wl_gen_params *gp,
            wl_piece_cb cb, void *ud, uint32_t *out_ids, int out_cap) {
    int first = 0, n, rc;
    if (n_msgs <= 0 || !msgs) return WL_ERR_ARG;
    for (;;) {
        n = wl_chat_encode(e, msgs + first, n_msgs - first, e->prompt_ids, e->max_seq,
                           e->tok_scratch, e->tok_scratch_cap);
        if (n >= 0) break;
        if (n != WL_ERR_NOMEM || n_msgs - first <= 1) return n;
        /* drop the oldest message, but keep a leading system prompt */
        first++;
        if (first == 1 && n_msgs > 1 && msgs[0].role && strcmp(msgs[0].role, "system") == 0) first = 2;
        if (first >= n_msgs) return WL_ERR_NOMEM;
    }
    rc = wl_set_prompt(e, e->prompt_ids, n);
    if (rc < 0) return rc;
    return wl_generate(e, gp, cb, ud, out_ids, out_cap);
}
