/* wiillama - Wii homebrew app: chat with a tiny LLM on the console / TV
 *
 * Controls:
 *   USB keyboard : type a message, Enter sends, Backspace deletes
 *   Wii Remote A : send the default prompt (or whatever is typed)
 *   Wii Remote HOME : exit
 *
 * Model file: sd:/wiillama/model.wlm  (or sd:/model.wlm)
 * Optional  : sd:/wiillama/system.txt  default system prompt
 * Demo mode : if sd:/wiillama/prompt.txt exists, one chat turn is run on
 *             boot and the reply is written to sd:/wiillama/last_reply.txt.
 */
#include <gccore.h>
#include <wiiuse/wpad.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>
#include <ogc/lwp_watchdog.h>
#include "wl_internal.h"
#include "wiikeyboard/keyboard.h"

#define MAX_MSGS 24
#define LINE_MAX 512

static void *xfb = NULL;
static GXRModeObj *rmode = NULL;
static wl_engine g_eng;

static char in_line[LINE_MAX + 1];
static volatile int in_len = 0;
static volatile int in_enter = 0;

static void on_key(char sym) {
    unsigned char c = (unsigned char)sym;
    if (c == '\r' || c == '\n') { in_enter = 1; return; }
    if (c == 0x08 || c == 0x7F) { if (in_len > 0) in_len--; return; }
    if (c >= 0x20 && c < 0x7F && in_len < LINE_MAX) {
        in_line[in_len++] = (char)c;
    }
}

int wl_wii_open(const char *path, wl_reader *rd, void **ctx);
void wl_wii_close(void *ctx);
int wl_gx_init(void);
void wl_gx_stats_report(void);

typedef struct { char *buf; int cap, len; } capture_t;
static int cb_out(void *ud, uint32_t id, const uint8_t *bytes, int len) {
    capture_t *c = (capture_t *)ud;
    (void)id;
    fwrite(bytes, 1, (size_t)len, stdout);
    if (c && c->buf && c->len + len < c->cap) {
        memcpy(c->buf + c->len, bytes, (size_t)len);
        c->len += len;
        c->buf[c->len] = 0;
    }
    return 0;
}

static int file_exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) { fclose(f); return 1; } return 0; }

static int read_line_file(const char *path, char *buf, int cap) {
    FILE *f = fopen(path, "rb");
    int n = 0;
    if (!f) return -1;
    n = (int)fread(buf, 1, (size_t)(cap - 1), f);
    fclose(f);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) n--;
    buf[n] = 0;
    return n;
}

int main(void) {
    wl_arena bank0, bank1;
    uint8_t *a1lo, *a1hi, *a2lo, *a2hi;
    wl_reader rd; void *fctx = NULL;
    wl_engine_params ep;
    char info[200];
    const char *model_path = NULL;
    int rc;

    VIDEO_Init();
    WPAD_Init();
    rmode = VIDEO_GetPreferredMode(NULL);
    xfb = MEM_K0_TO_K1(SYS_AllocateFramebuffer(rmode));
    console_init(xfb, 20, 20, rmode->fbWidth, rmode->xfbHeight, rmode->fbWidth * VI_DISPLAY_PIX_SZ);
    VIDEO_Configure(rmode);
    VIDEO_SetNextFramebuffer(xfb);
    VIDEO_SetBlack(false);
    VIDEO_Flush();
    VIDEO_WaitVSync();
    if (rmode->viTVMode & VI_NON_INTERLACE) VIDEO_WaitVSync();

    if (!fatInitDefault()) {
        printf("wiillama: FAT init failed\n");
        while (1) VIDEO_WaitVSync();
    }
    printf("wiillama - tiny LLM on the Nintendo Wii\n\n");

    wl_ppc_init();
    if (wl_gx_init() == 0) printf("gx: TEV GPU matvec ready\n");

    if (file_exists("sd:/wiillama/model.wlm")) model_path = "sd:/wiillama/model.wlm";
    else if (file_exists("sd:/model.wlm")) model_path = "sd:/model.wlm";
    if (!model_path) {
        printf("No model found.\nPut a converted model at sd:/wiillama/model.wlm\n");
        while (1) { WPAD_ScanPads(); if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) exit(0); VIDEO_WaitVSync(); }
    }
    printf("loading %s ...\n", model_path);
    if (wl_wii_open(model_path, &rd, &fctx)) { printf("cannot open model\n"); goto idle; }

    /* MEM1: leave the bottom 1 MB to libogc/libfat; the rest is our fast bank.
     * MEM2: the whole arena is ours. */
    a1lo = (uint8_t *)SYS_GetArena1Lo(); a1hi = (uint8_t *)SYS_GetArena1Hi();
    a2lo = (uint8_t *)SYS_GetArena2Lo(); a2hi = (uint8_t *)SYS_GetArena2Hi();
    wl_arena_init(&bank0, a1lo + 1024 * 1024, (uint32_t)(a1hi - a1lo) - 1024 * 1024, 0);
    wl_arena_init(&bank1, a2lo, (uint32_t)(a2hi - a2lo), 1);

    memset(&ep, 0, sizeof(ep));
    ep.reader = &rd; ep.arena0 = &bank0; ep.arena1 = &bank1; ep.kv_bits = 8; ep.flags = 0;
    rc = wl_engine_init(&g_eng, &ep);
    if (rc != WL_OK) {
        printf("model load failed (%d). Need %s\n", rc,
               rc == WL_ERR_NOMEM ? "a smaller model / fewer bits" : "a valid WLM1 file");
        goto idle;
    }
    wl_model_info(&g_eng.m, info, sizeof(info));
    printf("%s\n", info);
    printf("kernel=%s  ctx=%d tokens  KV=%u KB  scratch=%u KB\n",
           g_eng.kern->name, g_eng.max_seq, g_eng.mem.kv_bytes / 1024, g_eng.mem.scratch_bytes / 1024);
    printf("RAM used: MEM1 %u KB + MEM2 %u KB = %u KB (of %u KB)\n",
           bank0.used / 1024, bank1.used / 1024, (bank0.used + bank1.used) / 1024,
           (bank0.size + bank1.size) / 1024);
    printf("\n");

    /* demo mode */
    if (read_line_file("sd:/wiillama/prompt.txt", in_line, LINE_MAX) > 0) {
        wl_chat_msg msgs[3];
        int n_msgs = 0, n;
        wl_gen_params gp;
        capture_t cap;
        static char reply[4096];
        static char sysbuf[512];
        uint64_t t0, t1;
        int syslen = read_line_file("sd:/wiillama/system.txt", sysbuf, sizeof(sysbuf));
        if (syslen > 0) { msgs[n_msgs].role = "system"; msgs[n_msgs].content = sysbuf; n_msgs++; }
        msgs[n_msgs].role = "user"; msgs[n_msgs].content = in_line; n_msgs++;
        wl_gen_default(&gp);
        gp.max_tokens = 48; gp.temperature = 0.0f; gp.repeat_penalty = 1.0f;
        cap.buf = reply; cap.cap = sizeof(reply); cap.len = 0; reply[0] = 0;
        printf("you> %s\nbot> ", in_line);
        t0 = wl_platform_now_us();
        n = wl_chat(&g_eng, msgs, n_msgs, &gp, cb_out, &cap, NULL, 0);
        t1 = wl_platform_now_us();
        printf("\n[%d tokens in %.2f s, %.2f tok/s, %.1f ms/tok]\n", n, (double)(t1 - t0) / 1e6,
               n > 0 ? n * 1e6 / (double)(t1 - t0) : 0.0,
               n > 0 ? (double)(t1 - t0) / 1000.0 / n : 0.0);
        wl_gx_stats_report();
        {
            FILE *f = fopen("sd:/wiillama/last_reply.txt", "wb");
            if (f) { fwrite(reply, 1, (size_t)cap.len, f); fclose(f); }
        }
        wl_wii_close(fctx);
        exit(0);
    }

    /* interactive chat */
    {
        wl_chat_msg msgs[MAX_MSGS];
        char msg_buf[MAX_MSGS][LINE_MAX + 1];
        char sysbuf[LINE_MAX + 1];
        int n_msgs = 0, syslen;
        wl_gen_params gp;
        wl_gen_default(&gp);
        gp.max_tokens = 160; gp.temperature = 0.7f; gp.top_p = 0.9f; gp.top_k = 40; gp.repeat_penalty = 1.1f; gp.seed = 0xC0FFEE;

        syslen = read_line_file("sd:/wiillama/system.txt", sysbuf, sizeof(sysbuf));
        if (syslen > 0) { msgs[n_msgs].role = "system"; msgs[n_msgs].content = sysbuf; n_msgs++; }

        KEYBOARD_Init(on_key);
        printf("Type with a USB keyboard and press Enter (or press A on the Wii Remote).\nHOME exits.\n\n");
        while (SYS_MainLoop()) {
            char line_copy[LINE_MAX + 1];
            int len, n, i, go = 0;
            uint32_t pad;
            WPAD_ScanPads();
            pad = WPAD_ButtonsDown(0);
            if (pad & WPAD_BUTTON_HOME) break;
            if (in_enter || (pad & WPAD_BUTTON_A)) {
                len = in_len;
                memcpy(line_copy, in_line, (size_t)len);
                line_copy[len] = 0;
                in_len = 0; in_enter = 0;
                if (len == 0 && (pad & WPAD_BUTTON_A)) {
                    strcpy(line_copy, "What is the capital of France?");
                    len = (int)strlen(line_copy);
                }
                if (len > 0) { go = 1; }
            }
            if (!go) {
                printf("\ryou> %-60s", in_line);
                VIDEO_WaitVSync();
                continue;
            }
            printf("\ryou> %s\n", line_copy);
            if (n_msgs >= MAX_MSGS - 1) {
                /* drop the oldest user/assistant pair after an optional system prompt */
                int keep = (msgs[0].role && strcmp(msgs[0].role, "system") == 0) ? 1 : 0;
                for (i = keep + 2; i < n_msgs; i++) {
                    msgs[i - 2] = msgs[i];
                    memcpy(msg_buf[i - 2], msg_buf[i], sizeof(msg_buf[i]));
                    msgs[i - 2].content = msg_buf[i - 2];
                }
                n_msgs -= 2;
            }
            memcpy(msg_buf[n_msgs], line_copy, (size_t)len + 1);
            msgs[n_msgs].role = "user"; msgs[n_msgs].content = msg_buf[n_msgs]; n_msgs++;

            printf("bot> ");
            {
                capture_t cap;
                static char reply[LINE_MAX + 1];
                uint64_t t0 = wl_platform_now_us(), t1;
                wl_gen_params g2 = gp;
                cap.buf = reply; cap.cap = sizeof(reply); cap.len = 0; reply[0] = 0;
                g2.seed = gp.seed++;
                n = wl_chat(&g_eng, msgs, n_msgs, &g2, cb_out, &cap, NULL, 0);
                t1 = wl_platform_now_us();
                printf("\n[%d tokens, %.2f s, %.2f tok/s]\n\n", n, (double)(t1 - t0) / 1e6,
                       n > 0 ? n * 1e6 / (double)(t1 - t0) : 0.0);
                if (n >= 0) {
                    memcpy(msg_buf[n_msgs], reply, (size_t)cap.len + 1);
                    msgs[n_msgs].role = "assistant"; msgs[n_msgs].content = msg_buf[n_msgs]; n_msgs++;
                } else {
                    n_msgs--;   /* drop the failed user turn */
                }
            }
            printf("bot> ");
        }
    }

idle:
    printf("\nPress HOME to exit.\n");
    while (SYS_MainLoop()) {
        WPAD_ScanPads();
        if (WPAD_ButtonsDown(0) & WPAD_BUTTON_HOME) break;
        VIDEO_WaitVSync();
    }
    exit(0);
}
