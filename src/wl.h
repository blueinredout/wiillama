/* wiillama - public API */
#ifndef WL_H
#define WL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WL_OK          0
#define WL_ERR_ARG    -1
#define WL_ERR_IO     -2
#define WL_ERR_FORMAT -3
#define WL_ERR_NOMEM  -4
#define WL_ERR_UNSUP  -5
#define WL_ERR_STATE  -6

/* ------------------------------------------------------------------ */
/* A simple bump arena.  On the Wii two of these map the two RAM banks. */
/* ------------------------------------------------------------------ */
typedef struct {
    uint8_t *base;
    uint32_t size;
    uint32_t used;
    int      bank;      /* 0 = fast (MEM1), 1 = big (MEM2), -1 = heap */
} wl_arena;

void  wl_arena_init(wl_arena *a, void *base, uint32_t size, int bank);
void *wl_arena_alloc(wl_arena *a, uint32_t size, uint32_t align);

/* ------------------------------------------------------------------ */
/* Random access reader (file on SD card, memory on host)             */
/* ------------------------------------------------------------------ */
typedef struct {
    void *ctx;
    /* read len bytes at absolute file offset off; return 0 on success */
    int (*read_at)(void *ctx, uint32_t off, void *dst, uint32_t len);
} wl_reader;

/* ------------------------------------------------------------------ */
/* Sampling / generation parameters                                   */
/* ------------------------------------------------------------------ */
typedef struct {
    int      max_tokens;      /* <= 0: until stop / context full */
    float    temperature;     /* 0 = greedy */
    float    top_p;           /* <= 0 or >= 1: off */
    int      top_k;           /* <= 0: off */
    float    min_p;           /* <= 0: off */
    float    repeat_penalty;  /* 1.0 = off */
    int      repeat_last_n;   /* tokens to consider for penalty */
    uint32_t seed;
    const uint32_t *stop_ids; /* optional extra stop token ids */
    int      n_stop_ids;
} wl_gen_params;

void wl_gen_default(wl_gen_params *p);

/* streaming callback: receives the raw bytes of every generated token.
 * Return non-zero to stop generation early (token is still in the cache). */
typedef int (*wl_piece_cb)(void *ud, uint32_t token_id, const uint8_t *bytes, int len);

typedef struct {
    const char *role;      /* "system" / "user" / "assistant" */
    const char *content;   /* UTF-8 text */
} wl_chat_msg;

#ifdef __cplusplus
}
#endif
#endif /* WL_H */
