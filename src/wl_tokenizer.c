/* wiillama - GPT-2 style byte-level BPE tokenizer and chat templating */
#include "wl_internal.h"

/* offsets inside the tokenizer section (relative to tok_off) */
#define TOK_BYTE_IDS_OFF  16u
#define TOK_ARR_OFF       528u

static int rd_u32s(wl_reader *r, uint32_t off, uint32_t *dst, uint32_t n) {
    uint32_t i;
    if (r->read_at(r->ctx, off, dst, n * 4u)) return -1;
    for (i = 0; i < n; i++) dst[i] = wl_rd32((const uint8_t *)&dst[i]);
    return 0;
}

static uint32_t align8u(uint32_t v) { return (v + 7u) & ~7u; }

int wl_tok_load(wl_tokenizer *t, wl_reader *r, uint32_t off, uint32_t size, wl_engine *e) {
    uint8_t hdr[16], tmp[8];
    uint8_t *mem, *p;
    uint32_t pos, i, j, vblob_len, sblob_len, total, spec_bytes;

    memset(t, 0, sizeof(*t));
    if (r->read_at(r->ctx, off, hdr, 16)) return WL_ERR_IO;
    t->kind       = wl_rd32(hdr + WL_TOK_HDR_KIND);
    t->n_vocab    = wl_rd32(hdr + WL_TOK_HDR_N_VOCAB);
    t->n_merges   = wl_rd32(hdr + WL_TOK_HDR_N_MERGES);
    t->n_specials = wl_rd32(hdr + WL_TOK_HDR_N_SPEC);
    if (t->kind != WL_TOK_BPE_GPT2) return WL_ERR_UNSUP;
    if (t->n_vocab == 0 || t->n_vocab > 65535u || t->n_specials > 64u || t->n_merges > t->n_vocab)
        return WL_ERR_FORMAT;

    /* section size arithmetic with overflow care */
    {
        uint64_t arr_end = (uint64_t)TOK_ARR_OFF + (uint64_t)(t->n_vocab + 1u) * 4u +
                           (uint64_t)t->n_merges * 8u + (uint64_t)t->n_specials * 12u;
        if (arr_end + 8u > size || arr_end + 8u > 0xFFFFFFFFull) return WL_ERR_FORMAT;
        if (r->read_at(r->ctx, off + (uint32_t)arr_end, tmp, 8)) return WL_ERR_IO;
        vblob_len = wl_rd32(tmp);
        sblob_len = wl_rd32(tmp + 4);
        if (arr_end + 8u + (uint64_t)vblob_len + (uint64_t)sblob_len > size) return WL_ERR_FORMAT;
    }

    spec_bytes = t->n_specials * (uint32_t)sizeof(wl_special);
    total = align8u(512u) + align8u((t->n_vocab + 1u) * 4u) + align8u(t->n_merges * 8u) +
            align8u(spec_bytes) + 8u + align8u(vblob_len) + sblob_len + 16u;
    mem = (uint8_t *)wl_take(e, 1, total, 8);
    if (!mem) return WL_ERR_NOMEM;
    p = mem;

    if (r->read_at(r->ctx, off + TOK_BYTE_IDS_OFF, p, 512)) return WL_ERR_IO;
    for (i = 0; i < 256; i++) t->byte_ids[i] = wl_rd16(p + 2u * i);
    p += 512;

    t->voff = (uint32_t *)p;
    if (rd_u32s(r, off + TOK_ARR_OFF, t->voff, t->n_vocab + 1u)) return WL_ERR_IO;
    if (t->voff[t->n_vocab] != vblob_len) return WL_ERR_FORMAT;
    for (i = 0; i < t->n_vocab; i++) if (t->voff[i] > t->voff[i + 1]) return WL_ERR_FORMAT;
    p += align8u((t->n_vocab + 1u) * 4u);

    t->merges = (uint32_t *)p;
    if (rd_u32s(r, off + TOK_ARR_OFF + (t->n_vocab + 1u) * 4u, t->merges, t->n_merges * 2u))
        return WL_ERR_IO;
    p += align8u(t->n_merges * 8u);

    t->specials = (wl_special *)p;
    {
        uint32_t raw[64 * 3];
        if (t->n_specials) {
            if (rd_u32s(r, off + TOK_ARR_OFF + (t->n_vocab + 1u) * 4u + t->n_merges * 8u,
                        raw, t->n_specials * 3u)) return WL_ERR_IO;
            for (i = 0; i < t->n_specials; i++) {
                t->specials[i].id = raw[3 * i];
                t->specials[i].off = raw[3 * i + 1];
                t->specials[i].len = raw[3 * i + 2];
            }
        }
    }
    p += align8u(spec_bytes);

    /* header for blob lens sits right after the arrays in the file */
    {
        uint32_t lens_off = off + TOK_ARR_OFF + (t->n_vocab + 1u) * 4u + t->n_merges * 8u + t->n_specials * 12u;
        if (r->read_at(r->ctx, lens_off, tmp, 8)) return WL_ERR_IO;
    }
    pos = off + TOK_ARR_OFF + (t->n_vocab + 1u) * 4u + t->n_merges * 8u + t->n_specials * 12u + 8u;
    t->vblob = p;
    t->vblob_len = vblob_len;
    if (r->read_at(r->ctx, pos, t->vblob, vblob_len)) return WL_ERR_IO;
    p += align8u(vblob_len);
    t->sblob = p;
    t->sblob_len = sblob_len;
    if (r->read_at(r->ctx, pos + vblob_len, t->sblob, sblob_len)) return WL_ERR_IO;

    /* longest special first so matching is greedy */
    for (i = 0; i < t->n_specials; i++)
        for (j = i + 1; j < t->n_specials; j++)
            if (t->specials[j].len > t->specials[i].len) {
                wl_special s = t->specials[i]; t->specials[i] = t->specials[j]; t->specials[j] = s;
            }
    for (i = 0; i < t->n_specials; i++)
        if (t->specials[i].off + t->specials[i].len > sblob_len) return WL_ERR_FORMAT;
    return WL_OK;
}

int wl_tok_piece(const wl_tokenizer *t, uint32_t id, const uint8_t **bytes, uint32_t *len) {
    if (id < t->n_vocab) {
        uint32_t a = t->voff[id], b = t->voff[id + 1];
        *bytes = t->vblob + a;
        *len = b - a;
        return 0;
    }
    return -1;
}

int wl_tok_lookup_special(const wl_tokenizer *t, const char *s, int len) {
    uint32_t i;
    for (i = 0; i < t->n_specials; i++) {
        if ((int)t->specials[i].len == len &&
            memcmp(t->sblob + t->specials[i].off, s, (size_t)len) == 0)
            return (int)t->specials[i].id;
    }
    return -1;
}

static int merge_find(const wl_tokenizer *t, uint16_t a, uint16_t b, uint16_t *merged, uint16_t *rank) {
    uint32_t key = (uint32_t)a | ((uint32_t)b << 16);
    uint32_t lo = 0, hi = t->n_merges;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t k = t->merges[2u * mid];
        if (k < key) lo = mid + 1u;
        else if (k > key) hi = mid;
        else {
            uint32_t mr = t->merges[2u * mid + 1u];
            *merged = (uint16_t)(mr & 0xFFFFu);
            *rank = (uint16_t)(mr >> 16);
            return 1;
        }
    }
    return 0;
}

/* BPE on one pre-tokenized chunk of raw bytes */
static int bpe_chunk(const wl_tokenizer *t, const uint8_t *s, int n,
                     uint16_t *sym, uint32_t *out, int cap, int *n_out) {
    int i, len = 0;
    for (i = 0; i < n; i++) {
        uint16_t id = t->byte_ids[s[i]];
        if (id != 0xFFFFu) sym[len++] = id;   /* bytes without a token are skipped */
    }
    for (;;) {
        uint16_t best_a = 0, best_b = 0, best_m = 0, best_r = 0xFFFF;
        int best_i = -1, newlen;
        for (i = 0; i + 1 < len; i++) {
            uint16_t m, r;
            if (!merge_find(t, sym[i], sym[i + 1], &m, &r)) continue;
            if (r < best_r) { best_r = r; best_a = sym[i]; best_b = sym[i + 1]; best_m = m; best_i = i; }
        }
        if (best_i < 0) break;
        newlen = 0;
        for (i = 0; i < len; i++) {
            if (i + 1 < len && sym[i] == best_a && sym[i + 1] == best_b) {
                sym[newlen++] = best_m;
                i++;
            } else {
                sym[newlen++] = sym[i];
            }
        }
        len = newlen;
    }
    if (*n_out + len > cap) return WL_ERR_NOMEM;
    for (i = 0; i < len; i++) out[(*n_out)++] = sym[i];
    return WL_OK;
}

static int is_letter(uint8_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
}
static int is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
static int is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

static int lower(uint8_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* length of a GPT-2 style contraction starting at s[i] (which is '\''), or 0 */
static int contraction_len(const uint8_t *s, int i, int len) {
    if (i + 1 >= len) return 0;
    {
        uint8_t a = lower(s[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (i + 2 < len) {
            uint8_t b = lower(s[i + 2]);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        }
    }
    return 0;
}

/* one pre-tokenizer chunk length starting at i.
 * SmolLM2-style tokenizers run a Digits(individual_digits) split first and then
 * the GPT-2 ByteLevel regex: contractions, optional leading space + letters or
 * punctuation, letter runs, punctuation runs, whitespace runs. */
static int chunk_len(const uint8_t *s, int i, int len) {
    uint8_t c = s[i];
    int j;
    if (c == '\'') {
        int cl = contraction_len(s, i, len);
        if (cl) return cl;
    }
    if (c == ' ' && i + 1 < len) {
        uint8_t n = s[i + 1];
        if (is_letter(n)) { j = i + 2; while (j < len && is_letter(s[j])) j++; return j - i; }
        if (!is_space(n) && !is_digit(n)) {
            j = i + 2;
            while (j < len && !is_space(s[j]) && !is_letter(s[j]) && !is_digit(s[j])) j++;
            return j - i;
        }
    }
    if (is_letter(c)) { j = i + 1; while (j < len && is_letter(s[j])) j++; return j - i; }
    if (is_digit(c)) return 1;   /* individual digits */
    if (!is_space(c)) {
        j = i + 1;
        while (j < len && !is_space(s[j]) && !is_letter(s[j]) && !is_digit(s[j])) j++;
        return j - i;
    }
    /* whitespace run: if followed by text, leave the last whitespace to attach */
    j = i + 1;
    while (j < len && is_space(s[j])) j++;
    if (j < len && j - i > 1) j--;
    return j - i;
}

int wl_tok_encode(const wl_tokenizer *t, const char *text, int len,
                  uint32_t *out, int cap, uint16_t *scratch, int scratch_cap) {
    const uint8_t *s = (const uint8_t *)text;
    int i = 0, n_out = 0, rc;
    if (len < 0) len = (int)strlen(text);
    while (i < len) {
        int sp = -1, sp_len = 0, cl;
        uint32_t k;
        for (k = 0; k < t->n_specials; k++) {
            uint32_t sl = t->specials[k].len;
            if ((int)sl <= len - i && (int)sl > sp_len &&
                memcmp(s + i, t->sblob + t->specials[k].off, sl) == 0) {
                sp = (int)t->specials[k].id; sp_len = (int)sl;
                break;  /* sorted longest first, keep scanning for a longer one */
            }
        }
        if (sp >= 0) {
            if (n_out >= cap) return WL_ERR_NOMEM;
            out[n_out++] = (uint32_t)sp;
            i += sp_len;
            continue;
        }
        cl = chunk_len(s, i, len);
        /* very long chunk: BPE in pieces of scratch_cap (rare: unbroken runs) */
        while (cl > 0) {
            int piece = cl > scratch_cap ? scratch_cap : cl;
            rc = bpe_chunk(t, s + i, piece, scratch, out, cap, &n_out);
            if (rc != WL_OK) return rc;
            i += piece;
            cl -= piece;
        }
    }
    return n_out;
}

/* chat formatting */
typedef struct { uint32_t *ids; int n, cap; } idbuf;
static int emit_id(idbuf *b, uint32_t id) {
    if (b->n >= b->cap) return WL_ERR_NOMEM;
    b->ids[b->n++] = id;
    return WL_OK;
}
static int emit_text(const wl_tokenizer *t, idbuf *b, const char *s, uint16_t *scratch, int scap) {
    int n = wl_tok_encode(t, s, -1, b->ids + b->n, b->cap - b->n, scratch, scap);
    if (n < 0) return n;
    b->n += n;
    return WL_OK;
}

int wl_chat_encode(wl_engine *e, const wl_chat_msg *msgs, int n_msgs,
                   uint32_t *out, int cap, uint16_t *scratch, int scratch_cap) {
    const wl_tokenizer *t = &e->m.tok;
    const wl_config *c = &e->m.cfg;
    idbuf b; int i, rc;
    b.ids = out; b.n = 0; b.cap = cap;
    if (c->chat_format != WL_CHAT_CHATML) {
        for (i = 0; i < n_msgs; i++) {
            rc = emit_text(t, &b, msgs[i].content, scratch, scratch_cap);
            if (rc != WL_OK) return rc;
        }
        return b.n;
    }
    if (c->im_start_id == 0xFFFFFFFFu || c->im_end_id == 0xFFFFFFFFu) return WL_ERR_UNSUP;
    for (i = 0; i < n_msgs; i++) {
        rc = emit_id(&b, c->im_start_id); if (rc) return rc;
        rc = emit_text(t, &b, msgs[i].role ? msgs[i].role : "user", scratch, scratch_cap); if (rc) return rc;
        rc = emit_text(t, &b, "\n", scratch, scratch_cap); if (rc) return rc;
        rc = emit_text(t, &b, msgs[i].content ? msgs[i].content : "", scratch, scratch_cap); if (rc) return rc;
        rc = emit_id(&b, c->im_end_id); if (rc) return rc;
        rc = emit_text(t, &b, "\n", scratch, scratch_cap); if (rc) return rc;
    }
    rc = emit_id(&b, c->im_start_id); if (rc) return rc;
    rc = emit_text(t, &b, "assistant", scratch, scratch_cap); if (rc) return rc;
    rc = emit_text(t, &b, "\n", scratch, scratch_cap); if (rc) return rc;
    return b.n;
}
