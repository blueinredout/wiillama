/* wiillama-host: CLI for testing and benchmarking the engine on a PC */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wl_internal.h"

int  wl_host_open(const char *path, wl_reader *rd, void **ctx_out);
void wl_host_close(void *ctx);

static int cb_stdout(void *ud, uint32_t id, const uint8_t *bytes, int len) {
    (void)id;
    if (fwrite(bytes, 1, (size_t)len, stdout) != (size_t)len) return 0;
    fflush(stdout);
    (void)ud;
    return 0;
}

typedef struct { char *buf; int cap, len; } cap_buf;
static int cb_capture(void *ud, uint32_t id, const uint8_t *bytes, int len) {
    cap_buf *c = (cap_buf *)ud;
    (void)id;
    if (c->len + len < c->cap) { memcpy(c->buf + c->len, bytes, (size_t)len); c->len += len; c->buf[c->len] = 0; }
    fwrite(bytes, 1, (size_t)len, stdout); fflush(stdout);
    return 0;
}

static wl_engine g_eng;

static char *dup_str(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static void usage(void) {
    fprintf(stderr,
        "usage: wiillama-host <model.wlm> [command] [options]\n"
        "  -p, --prompt TEXT     raw completion prompt\n"
        "  --chatml              wrap --prompt as one ChatML user message\n"
        "  --chat                interactive multi-turn chat on stdin (ChatML)\n"
        "  --system TEXT         system prompt for chat\n"
        "  --info                print model and memory report\n"
        "  --bench N             time N generated tokens after the prompt\n"
        "  --logits N            after prompt (and generation) dump first N logits\n"
        "  --ids                 print generated token ids\n"
        "  --tokenize TEXT       print token ids for TEXT\n"
        "  --tokenize-file FILE  print token ids for the bytes in FILE\n"
        "  --exact               evaluate texture tensors by exact dequantization\n"
        "  --max N --temp X --top-p X --top-k N --min-p X --repeat X --seed N\n"
        "  --ctx N               cap context length\n"
        "  --mem MB              host arena size (default 128)\n");
}

int main(int argc, char **argv) {
    const char *path = NULL, *prompt = NULL, *system = NULL, *arg_tok = NULL, *arg_tok_file = NULL;
    int info = 0, chat = 0, chatml = 0, bench = 0, logits_n = 0, print_ids = 0, exact = 0;
    uint32_t ctx_cap = 0, mem_mb = 128;
    wl_gen_params gp;
    wl_engine_params ep;
    wl_reader rd; void *fctx = NULL;
    wl_arena a0;
    uint8_t *memblk;
    int i, rc;

    wl_gen_default(&gp);
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define NEXT() (++i < argc ? argv[i] : "")
        if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) prompt = NEXT();
        else if (!strcmp(a, "--system")) system = NEXT();
        else if (!strcmp(a, "--tokenize")) arg_tok = NEXT();
        else if (!strcmp(a, "--tokenize-file")) arg_tok_file = NEXT();
        else if (!strcmp(a, "--info")) info = 1;
        else if (!strcmp(a, "--chat")) chat = 1;
        else if (!strcmp(a, "--chatml")) chatml = 1;
        else if (!strcmp(a, "--ids")) print_ids = 1;
        else if (!strcmp(a, "--bench")) bench = atoi(NEXT());
        else if (!strcmp(a, "--logits")) logits_n = atoi(NEXT());
        else if (!strcmp(a, "--max")) gp.max_tokens = atoi(NEXT());
        else if (!strcmp(a, "--temp")) gp.temperature = (float)atof(NEXT());
        else if (!strcmp(a, "--greedy")) gp.temperature = 0.0f;
        else if (!strcmp(a, "--top-p")) gp.top_p = (float)atof(NEXT());
        else if (!strcmp(a, "--top-k")) gp.top_k = atoi(NEXT());
        else if (!strcmp(a, "--min-p")) gp.min_p = (float)atof(NEXT());
        else if (!strcmp(a, "--repeat")) gp.repeat_penalty = (float)atof(NEXT());
        else if (!strcmp(a, "--seed")) gp.seed = (uint32_t)strtoul(NEXT(), NULL, 0);
        else if (!strcmp(a, "--ctx")) ctx_cap = (uint32_t)strtoul(NEXT(), NULL, 0);
        else if (!strcmp(a, "--exact")) exact = 1;
        else if (!strcmp(a, "--mem")) mem_mb = (uint32_t)strtoul(NEXT(), NULL, 0);
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(); return 0; }
        else if (a[0] != '-' && !path) path = a;
        else { fprintf(stderr, "unknown option %s\n", a); usage(); return 1; }
    }
    if (!path) { usage(); return 1; }

    if (wl_host_open(path, &rd, &fctx)) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    memblk = (uint8_t *)malloc((size_t)mem_mb * 1024u * 1024u);
    if (!memblk) { fprintf(stderr, "out of memory\n"); return 1; }
    wl_arena_init(&a0, memblk, mem_mb * 1024u * 1024u, -1);

    memset(&ep, 0, sizeof(ep));
    ep.reader = &rd; ep.arena0 = &a0; ep.arena1 = NULL; ep.max_seq = ctx_cap; ep.kv_bits = 8;
    ep.flags = exact ? WL_FLAG_CPU_EXACT : 0;
    rc = wl_engine_init(&g_eng, &ep);
    if (rc != WL_OK) { fprintf(stderr, "engine init failed: %d\n", rc); return 2; }

    {
        char info_buf[256];
        wl_model_info(&g_eng.m, info_buf, sizeof(info_buf));
        if (info || bench || chat)
            fprintf(stderr, "[wl] %s | ctx=%d kern=%s mem: weights+tok=%uKB KV=%uKB scratch=%uKB total=%uKB\n",
                    info_buf, g_eng.max_seq, g_eng.kern->name,
                    (g_eng.mem.placed0 + g_eng.mem.placed1) / 1024u,
                    g_eng.mem.kv_bytes / 1024u, g_eng.mem.scratch_bytes / 1024u,
                    (g_eng.mem.placed0 + g_eng.mem.placed1) / 1024u);
    }
    if (info && !prompt && !chat && !bench && !arg_tok && !arg_tok_file) return 0;

    if (arg_tok || arg_tok_file) {
        uint32_t ids[2048]; int n, k;
        static char tbuf[8192];
        const char *tp = arg_tok; int tlen = -1;
        if (arg_tok_file) {
            FILE *tf = fopen(arg_tok_file, "rb");
            if (!tf) { fprintf(stderr, "cannot open %s\n", arg_tok_file); return 3; }
            tlen = (int)fread(tbuf, 1, sizeof(tbuf), tf); fclose(tf); tbuf[tlen] = 0; tp = tbuf;
        }
        n = wl_tok_encode(&g_eng.m.tok, tp, tlen, ids, 2048, g_eng.tok_scratch, g_eng.tok_scratch_cap);
        if (n < 0) { fprintf(stderr, "encode failed %d\n", n); return 3; }
        printf("IDS");
        for (k = 0; k < n; k++) printf(" %u", ids[k]);
        printf("\n");
        return 0;
    }

    if (chat) {
        char line[1024], reply[8192];
        wl_chat_msg msgs[64];
        int n_msgs = 0;
        if (system) { msgs[n_msgs].role = "system"; msgs[n_msgs].content = system; n_msgs++; }
        for (;;) {
            char *nl;
            if (n_msgs >= 60) break;
            fprintf(stderr, "you> ");
            if (!fgets(line, sizeof(line), stdin)) break;
            nl = strchr(line, '\n'); if (nl) *nl = 0;
            if (!line[0]) continue;
            msgs[n_msgs].role = "user"; msgs[n_msgs].content = dup_str(line); n_msgs++;
            {
                cap_buf cap = { reply, (int)sizeof(reply), 0 };
                uint64_t t0, t1;
                int n;
                fprintf(stderr, "bot> ");
                t0 = wl_platform_now_us();
                n = wl_chat(&g_eng, msgs, n_msgs, &gp, cb_capture, &cap, NULL, 0);
                t1 = wl_platform_now_us();
                fprintf(stderr, "\n[%d tok, %.2fs, %.1f tok/s]\n", n, (double)(t1 - t0) / 1e6,
                        n > 0 ? n * 1e6 / (double)(t1 - t0) : 0.0);
                if (n < 0) { fprintf(stderr, "chat error %d\n", n); break; }
                msgs[n_msgs].role = "assistant"; msgs[n_msgs].content = dup_str(reply); n_msgs++;
            }
        }
        return 0;
    }

    if (prompt) {
        uint64_t t0, t1;
        int n, only = 0;
        if (chatml) {
            wl_chat_msg m;
            m.role = "user"; m.content = prompt;
            n = wl_chat_encode(&g_eng, &m, 1, g_eng.prompt_ids, g_eng.max_seq, g_eng.tok_scratch, g_eng.tok_scratch_cap);
            if (n < 0) { fprintf(stderr, "encode failed %d\n", n); return 3; }
        } else {
            n = wl_tok_encode(&g_eng.m.tok, prompt, -1, g_eng.prompt_ids, g_eng.max_seq,
                              g_eng.tok_scratch, g_eng.tok_scratch_cap);
            if (n < 0) { fprintf(stderr, "encode failed %d\n", n); return 3; }
        }
        t0 = wl_platform_now_us();
        rc = wl_set_prompt(&g_eng, g_eng.prompt_ids, n);
        t1 = wl_platform_now_us();
        if (rc < 0) { fprintf(stderr, "prompt failed %d\n", rc); return 4; }
        if (bench || info)
            fprintf(stderr, "[wl] prompt %d tok in %.3fs (%.1f tok/s)\n", n,
                    (double)(t1 - t0) / 1e6, n * 1e6 / (double)(t1 - t0 + 1));
        if (logits_n > 0) {
            int k, lim = logits_n < (int)g_eng.m.cfg.vocab_size ? logits_n : (int)g_eng.m.cfg.vocab_size;
            printf("LOGITS");
            for (k = 0; k < lim; k++) printf(" %.6g", g_eng.logits[k]);
            printf("\n");
            only = 1;
        }
        if (bench) {
            wl_gen_params g2 = gp; g2.max_tokens = bench;
            t0 = wl_platform_now_us();
            rc = wl_generate(&g_eng, &g2, NULL, NULL, NULL, 0);
            t1 = wl_platform_now_us();
            fprintf(stderr, "[wl] gen %d tok in %.3fs (%.2f tok/s, %.1f ms/tok)\n", rc,
                    (double)(t1 - t0) / 1e6, rc > 0 ? rc * 1e6 / (double)(t1 - t0) : 0.0,
                    rc > 0 ? (double)(t1 - t0) / 1e3 / rc : 0.0);
            goto done;
        }
        if (only && !print_ids) goto done;
        {
            uint32_t *ids = (uint32_t *)malloc((size_t)(gp.max_tokens > 0 ? gp.max_tokens : 1) * 4u);
            t0 = wl_platform_now_us();
            rc = wl_generate(&g_eng, &gp, cb_stdout, NULL, ids, gp.max_tokens);
            t1 = wl_platform_now_us();
            fprintf(stderr, "\n[%d tok, %.2fs, %.1f tok/s]\n", rc,
                    (double)(t1 - t0) / 1e6, rc > 0 ? rc * 1e6 / (double)(t1 - t0) : 0.0);
            if (print_ids) { int k; fprintf(stderr, "IDS"); for (k = 0; k < rc; k++) fprintf(stderr, " %u", ids[k]); fprintf(stderr, "\n"); }
            if (logits_n > 0) {
                int k, lim = logits_n < (int)g_eng.m.cfg.vocab_size ? logits_n : (int)g_eng.m.cfg.vocab_size;
                printf("LOGITS");
                for (k = 0; k < lim; k++) printf(" %.6g", g_eng.logits[k]);
                printf("\n");
            }
            free(ids);
        }
    }
done:
    wl_host_close(fctx);
    free(memblk);
    return 0;
}
