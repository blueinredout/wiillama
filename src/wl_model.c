/* wiillama - model loader: header, tensor table, bank placement, fix-ups */
#include <stdio.h>
#include "wl_internal.h"

static int check_2d(const wl_tensor *t, uint32_t rows, uint32_t cols, int allow_quant) {
    if (!t) return WL_ERR_FORMAT;
    if (t->rows != rows || t->cols != cols) return WL_ERR_FORMAT;
    if (!allow_quant && t->bits != 32) return WL_ERR_FORMAT;
    if (allow_quant && t->bits == 32) return WL_ERR_FORMAT;
    return WL_OK;
}

int wl_model_load(wl_engine *e, wl_reader *r) {
    uint8_t h[WL_HEADER_SIZE];
    uint8_t ent[WL_TENSOR_ENTRY_SIZE];
    wl_config *c = &e->m.cfg;
    uint32_t n_tensors, table_off, tok_off, tok_size, file_size, i;
    uint32_t file_max = 0;
    int rc;

    if (r->read_at(r->ctx, 0, h, WL_HEADER_SIZE)) return WL_ERR_IO;
    if (h[0] != WL_MAGIC0 || h[1] != WL_MAGIC1 || h[2] != WL_MAGIC2 || h[3] != WL_MAGIC3)
        return WL_ERR_FORMAT;
    if (wl_rd32(h + WL_H_VERSION) != WL_VERSION) return WL_ERR_FORMAT;
    if (wl_rd32(h + WL_H_HEADER_SIZE) < WL_HEADER_SIZE) return WL_ERR_FORMAT;
    file_size = wl_rd32(h + WL_H_FILE_SIZE);

    memset(c, 0, sizeof(*c));
    c->dim            = wl_rd32(h + WL_H_DIM);
    c->n_layers       = wl_rd32(h + WL_H_N_LAYERS);
    c->n_heads        = wl_rd32(h + WL_H_N_HEADS);
    c->n_kv_heads     = wl_rd32(h + WL_H_N_KV_HEADS);
    c->head_dim       = wl_rd32(h + WL_H_HEAD_DIM);
    c->mlp_dim        = wl_rd32(h + WL_H_MLP_DIM);
    c->vocab_size     = wl_rd32(h + WL_H_VOCAB);
    c->max_seq        = wl_rd32(h + WL_H_MAX_SEQ);
    c->rope_theta     = wl_bits_to_f32(wl_rd32(h + WL_H_ROPE_THETA));
    c->rms_eps        = wl_bits_to_f32(wl_rd32(h + WL_H_RMS_EPS));
    c->sliding_window = wl_rd32(h + WL_H_SLIDING_WIN);
    c->tie_embeddings = wl_rd32(h + WL_H_TIE_EMBED);
    c->bos_id         = wl_rd32(h + WL_H_BOS);
    c->eos_id         = wl_rd32(h + WL_H_EOS);
    c->pad_id         = wl_rd32(h + WL_H_PAD);
    c->chat_format    = wl_rd32(h + WL_H_CHAT_FORMAT);
    c->im_start_id    = wl_rd32(h + WL_H_IM_START);
    c->im_end_id      = wl_rd32(h + WL_H_IM_END);
    n_tensors         = wl_rd32(h + WL_H_N_TENSORS);
    table_off         = wl_rd32(h + WL_H_TABLE_OFF);
    tok_off           = wl_rd32(h + WL_H_TOK_OFF);
    tok_size          = wl_rd32(h + WL_H_TOK_SIZE);

    if (c->dim == 0 || c->head_dim == 0 || (c->head_dim & 1u) || c->n_heads == 0 ||
        c->n_kv_heads == 0 || c->n_heads % c->n_kv_heads != 0 || c->mlp_dim == 0 ||
        c->vocab_size == 0 || c->vocab_size > 65535u || c->max_seq == 0 ||
        c->n_layers == 0 || c->n_layers > WL_MAX_LAYERS)
        return WL_ERR_FORMAT;
    c->q_dim    = c->n_heads * c->head_dim;
    c->kv_dim   = c->n_kv_heads * c->head_dim;
    c->half_dim = c->head_dim / 2;
    if (c->q_dim != c->dim) return WL_ERR_UNSUP;
    if (!(c->rope_theta > 0.0f) || !(c->rms_eps > 0.0f)) return WL_ERR_FORMAT;

    c->n_stops = wl_rd32(h + WL_H_N_STOPS);
    if (c->n_stops > 4) c->n_stops = 4;
    for (i = 0; i < c->n_stops; i++) c->stops[i] = wl_rd32(h + WL_H_STOP_IDS + 4 * i);
    {   /* make sure eos is always a stop */
        int have = 0;
        for (i = 0; i < c->n_stops; i++) if (c->stops[i] == c->eos_id) have = 1;
        if (!have && c->n_stops < WL_MAX_STOPS) c->stops[c->n_stops++] = c->eos_id;
    }

    if (n_tensors == 0 || n_tensors > WL_MAX_TENSORS) return WL_ERR_FORMAT;
    if (table_off + n_tensors * WL_TENSOR_ENTRY_SIZE > file_size) return WL_ERR_FORMAT;

    e->m.w.n_tensors = n_tensors;
    e->m.w.all = (wl_tensor *)wl_take(e, 0, n_tensors * sizeof(wl_tensor), 8);
    if (!e->m.w.all) return WL_ERR_NOMEM;
    memset(e->m.w.all, 0, n_tensors * sizeof(wl_tensor));

    for (i = 0; i < n_tensors; i++) {
        wl_tensor *t = &e->m.w.all[i];
        if (r->read_at(r->ctx, table_off + i * WL_TENSOR_ENTRY_SIZE, ent, WL_TENSOR_ENTRY_SIZE))
            return WL_ERR_IO;
        t->role        = wl_rd32(ent + WL_T_ROLE);
        t->layer       = wl_rd32(ent + WL_T_LAYER);
        t->rows        = wl_rd32(ent + WL_T_ROWS);
        t->cols        = wl_rd32(ent + WL_T_COLS);
        t->bits        = wl_rd32(ent + WL_T_BITS);
        t->group       = wl_rd32(ent + WL_T_GROUP);
        t->data_offset = wl_rd32(ent + WL_T_DATA_OFF);
        t->data_size   = wl_rd32(ent + WL_T_DATA_SIZE);
        t->ngroups     = 0;
        if (t->rows == 0 || t->cols == 0 || t->data_size == 0) return WL_ERR_FORMAT;
        if (t->data_offset + t->data_size < t->data_offset ||
            t->data_offset + t->data_size > file_size) return WL_ERR_FORMAT;

        switch (t->bits) {
        case WL_BITS_F32:
            t->row_bytes = t->cols * 4u;
            if (t->rows != 1 || t->data_size != t->row_bytes) return WL_ERR_FORMAT;
            break;
        case WL_BITS_Q8:
            t->group = 0;
            t->row_bytes = (8u + t->cols + 7u) & ~7u;
            if ((uint64_t)t->row_bytes * t->rows != t->data_size) return WL_ERR_FORMAT;
            break;
        case WL_BITS_Q2:
        case WL_BITS_Q3:
        case WL_BITS_Q4: {
            uint32_t pk, gsz;
            if (t->group != 32u && t->group != 64u) return WL_ERR_FORMAT;
            pk = t->group * t->bits / 8u;
            gsz = 2u + pk;
            t->ngroups = (t->cols + t->group - 1u) / t->group;
            t->row_bytes = (8u + t->ngroups * gsz + 7u) & ~7u;
            if (t->row_bytes < 8u + t->ngroups * gsz) return WL_ERR_FORMAT;
            if ((uint64_t)t->row_bytes * t->rows != t->data_size) return WL_ERR_FORMAT;
            break;
        }
        case WL_BITS_T4:
        case WL_BITS_T8: {
            wl_tex_geom g;
            if (t->group != 0u) return WL_ERR_FORMAT;
            if (wl_tex_geom_calc(t->rows, t->cols, t->bits, &g) != WL_OK) return WL_ERR_FORMAT;
            t->row_bytes = 0;
            if (t->data_size != g.total) return WL_ERR_FORMAT;
            break;
        }
        default:
            return WL_ERR_UNSUP;
        }
        if (t->data_offset + t->data_size > file_max) file_max = t->data_offset + t->data_size;
        if (t->layer != WL_LAYER_NONE && t->layer >= c->n_layers) return WL_ERR_FORMAT;
    }

    /* place tensors big-first across the banks and read them in */
    {
        uint16_t *ord = e->load_order;
        uint8_t done[WL_MAX_TENSORS];
        uint32_t nplaced = 0;
        memset(done, 0, n_tensors);
        for (i = 0; i < n_tensors; i++) ord[i] = (uint16_t)i;
        while (nplaced < n_tensors) {
            uint32_t best = 0xFFFFFFFFu, best_sz = 0;
            for (i = 0; i < n_tensors; i++) {
                if (!done[i] && e->m.w.all[i].data_size >= best_sz) {
                    best_sz = e->m.w.all[i].data_size;
                    best = i;
                }
            }
            done[best] = 1;
            nplaced++;
            {
                wl_tensor *t = &e->m.w.all[best];
                uint8_t *dst = wl_take(e, 1, t->data_size, 32);
                if (!dst) return WL_ERR_NOMEM;
                t->data = dst;
                if (r->read_at(r->ctx, t->data_offset, dst, t->data_size)) return WL_ERR_IO;
                wl_fixup_tensor(t);
            }
        }
    }

    /* bind roles */
    {
        wl_weights *w = &e->m.w;
        for (i = 0; i < n_tensors; i++) {
            wl_tensor *t = &w->all[i];
            uint32_t l = t->layer;
            if (l == WL_LAYER_NONE) {
                switch (t->role) {
                case WL_ROLE_EMBED:    w->embed = t; break;
                case WL_ROLE_OUT_NORM: w->out_norm = t; break;
                case WL_ROLE_LM_HEAD:  w->lm_head = t; break;
                default: break;
                }
            } else {
                switch (t->role) {
                case WL_ROLE_ATTN_NORM: w->layer[l].attn_norm = t; break;
                case WL_ROLE_WQ:        w->layer[l].wq = t; break;
                case WL_ROLE_WK:        w->layer[l].wk = t; break;
                case WL_ROLE_WV:        w->layer[l].wv = t; break;
                case WL_ROLE_WO:        w->layer[l].wo = t; break;
                case WL_ROLE_FFN_NORM:  w->layer[l].ffn_norm = t; break;
                case WL_ROLE_WGATE:     w->layer[l].wgate = t; break;
                case WL_ROLE_WUP:       w->layer[l].wup = t; break;
                case WL_ROLE_WDOWN:     w->layer[l].wdown = t; break;
                default: break;
                }
            }
        }
        if (!w->embed || w->embed->rows != c->vocab_size || w->embed->cols != c->dim ||
            w->embed->bits == WL_BITS_F32)
            return WL_ERR_FORMAT;
        if (!w->out_norm || w->out_norm->bits != WL_BITS_F32 || w->out_norm->rows != 1 ||
            w->out_norm->cols != c->dim)
            return WL_ERR_FORMAT;
        if (!c->tie_embeddings) {
            if (!w->lm_head || w->lm_head->rows != c->vocab_size || w->lm_head->cols != c->dim ||
                w->lm_head->bits == WL_BITS_F32)
                return WL_ERR_FORMAT;
        } else {
            w->lm_head = w->embed;
        }
        for (i = 0; i < c->n_layers; i++) {
            if (check_2d(w->layer[i].attn_norm, 1, c->dim, 0)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].ffn_norm, 1, c->dim, 0)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wq, c->q_dim, c->dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wk, c->kv_dim, c->dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wv, c->kv_dim, c->dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wo, c->dim, c->q_dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wgate, c->mlp_dim, c->dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wup, c->mlp_dim, c->dim, 1)) return WL_ERR_FORMAT;
            if (check_2d(w->layer[i].wdown, c->dim, c->mlp_dim, 1)) return WL_ERR_FORMAT;
        }
    }

    rc = wl_tok_load(&e->m.tok, r, tok_off, tok_size, e);
#ifdef WL_DEBUG
    if (rc != WL_OK) wl_platform_log("wl_tok_load failed %d (off=%u size=%u)\n", rc, tok_off, tok_size);
#endif
    if (rc != WL_OK) return rc;
    return WL_OK;
}

void wl_model_info(const wl_model *m, char *buf, int cap) {
    const wl_config *c = &m->cfg;
    uint32_t i, total_bytes = 0;
    for (i = 0; i < m->w.n_tensors; i++) total_bytes += m->w.all[i].data_size;
    snprintf(buf, (size_t)cap,
             "dim=%u layers=%u heads=%u/%u hd=%u mlp=%u vocab=%u ctx=%u tie=%u weights=%.2fMB",
             c->dim, c->n_layers, c->n_heads, c->n_kv_heads, c->head_dim,
             c->mlp_dim, c->vocab_size, c->max_seq, c->tie_embeddings,
             (double)total_bytes / (1024.0 * 1024.0));
}
