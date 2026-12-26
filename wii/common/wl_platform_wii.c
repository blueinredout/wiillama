/* wiillama - Wii platform helpers (timing, logging, libfat file reader) */
#include <gccore.h>
#include <ogc/lwp_watchdog.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include "wl_internal.h"

uint64_t wl_platform_now_us(void) {
    /* Wii timebase ticks at 1/4 bus clock = 60.75 MHz */
    return gettime() / 61;
}

int wl_platform_log(const char *fmt, ...) {
    va_list ap;
    int r;
    va_start(ap, fmt);
    r = vprintf(fmt, ap);
    va_end(ap);
    return r;
}

typedef struct {
    FILE *f;
    uint32_t size;
} wii_file;

static int wii_read_at(void *ctx, uint32_t off, void *dst, uint32_t len) {
    wii_file *wf = (wii_file *)ctx;
    if (off > wf->size || len > wf->size - off) return -1;
    if (fseek(wf->f, (long)off, SEEK_SET) != 0) return -1;
    if (len == 0) return 0;
    return fread(dst, 1, len, wf->f) == len ? 0 : -1;
}

int wl_wii_open(const char *path, wl_reader *rd, void **ctx_out) {
    wii_file *wf = (wii_file *)calloc(1, sizeof(wii_file));
    if (!wf) return -1;
    wf->f = fopen(path, "rb");
    if (!wf->f) { free(wf); return -1; }
    fseek(wf->f, 0, SEEK_END);
    wf->size = (uint32_t)ftell(wf->f);
    rd->ctx = wf;
    rd->read_at = wii_read_at;
    *ctx_out = wf;
    return 0;
}

void wl_wii_close(void *ctx) {
    wii_file *wf = (wii_file *)ctx;
    if (wf) { if (wf->f) fclose(wf->f); free(wf); }
}
