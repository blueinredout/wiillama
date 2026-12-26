/* wiillama - host platform helpers (timing, logging, stdio reader) */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include "wl_internal.h"

#ifdef _WIN32
#include <windows.h>
static double g_qpf = 0.0;
uint64_t wl_platform_now_us(void) {
    LARGE_INTEGER c;
    if (g_qpf == 0.0) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); g_qpf = (double)f.QuadPart; }
    QueryPerformanceCounter(&c);
    return (uint64_t)((double)c.QuadPart * 1e6 / g_qpf);
}
#else
#include <time.h>
#include <sys/time.h>
uint64_t wl_platform_now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000000ull + (uint64_t)tv.tv_usec;
}
#endif

int wl_platform_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    return 0;
}

/* ---- FILE* backed reader ---- */
typedef struct {
    FILE *f;
    uint32_t size;
} host_file;

static int host_read_at(void *ctx, uint32_t off, void *dst, uint32_t len) {
    host_file *hf = (host_file *)ctx;
    if (off > hf->size || len > hf->size - off) return -1;
    if (fseek(hf->f, (long)off, SEEK_SET) != 0) return -1;
    return fread(dst, 1, len, hf->f) == len ? 0 : -1;
}

int wl_host_open(const char *path, wl_reader *rd, void **ctx_out) {
    host_file *hf = (host_file *)calloc(1, sizeof(host_file));
    if (!hf) return -1;
    hf->f = fopen(path, "rb");
    if (!hf->f) { free(hf); return -1; }
    fseek(hf->f, 0, SEEK_END);
    hf->size = (uint32_t)ftell(hf->f);
    rd->ctx = hf;
    rd->read_at = host_read_at;
    *ctx_out = hf;
    return 0;
}

void wl_host_close(void *ctx) {
    host_file *hf = (host_file *)ctx;
    if (hf) { if (hf->f) fclose(hf->f); free(hf); }
}
