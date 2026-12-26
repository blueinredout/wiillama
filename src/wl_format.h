/* wiillama - .wlm model file format, version 1
 *
 * All integers are little-endian.  Weight bit-streams are byte arrays whose
 * layout is defined by wl_kernels.c (canonical, endian independent); floats
 * stored in the file are little-endian IEEE-754 and are converted to native
 * order by the loader on big-endian machines.
 */
#ifndef WL_FORMAT_H
#define WL_FORMAT_H

#define WL_MAGIC0 'W'
#define WL_MAGIC1 'L'
#define WL_MAGIC2 'M'
#define WL_MAGIC3 '1'
#define WL_VERSION 1u
#define WL_HEADER_SIZE 128u
#define WL_TENSOR_ENTRY_SIZE 32u

#define WL_H_MAGIC        0
#define WL_H_VERSION      4
#define WL_H_FILE_SIZE    8
#define WL_H_HEADER_SIZE  12
#define WL_H_DIM          16
#define WL_H_N_LAYERS     20
#define WL_H_N_HEADS      24
#define WL_H_N_KV_HEADS   28
#define WL_H_HEAD_DIM     32
#define WL_H_MLP_DIM      36
#define WL_H_VOCAB        40
#define WL_H_MAX_SEQ      44
#define WL_H_ROPE_THETA   48
#define WL_H_RMS_EPS      52
#define WL_H_SLIDING_WIN  56
#define WL_H_TIE_EMBED    60
#define WL_H_BOS          64
#define WL_H_EOS          68
#define WL_H_PAD          72
#define WL_H_CHAT_FORMAT  76
#define WL_H_IM_START     80
#define WL_H_IM_END       84
#define WL_H_N_TENSORS    88
#define WL_H_TABLE_OFF    92
#define WL_H_TOK_OFF      96
#define WL_H_TOK_SIZE     100
#define WL_H_N_STOPS      104
#define WL_H_STOP_IDS     108   /* 4 x u32, 108..123 */
/* 124..127 reserved */

#define WL_T_ROLE         0
#define WL_T_LAYER        4
#define WL_T_ROWS         8
#define WL_T_COLS         12
#define WL_T_BITS         16
#define WL_T_GROUP        20
#define WL_T_DATA_OFF     24
#define WL_T_DATA_SIZE    28

enum {
    WL_ROLE_EMBED     = 1,
    WL_ROLE_OUT_NORM  = 2,
    WL_ROLE_LM_HEAD   = 3,
    WL_ROLE_ATTN_NORM = 4,
    WL_ROLE_WQ        = 5,
    WL_ROLE_WK        = 6,
    WL_ROLE_WV        = 7,
    WL_ROLE_WO        = 8,
    WL_ROLE_FFN_NORM  = 9,
    WL_ROLE_WGATE     = 10,
    WL_ROLE_WUP       = 11,
    WL_ROLE_WDOWN     = 12,
    WL_ROLE__MAX      = 13
};

#define WL_LAYER_NONE 0xFFFFFFFFu

#define WL_BITS_Q2   2
#define WL_BITS_Q3   3
#define WL_BITS_Q4   4
#define WL_BITS_Q8   8
#define WL_BITS_T4   16   /* GPU-native GX_TF_I4 texture + per-row affine (4-bit) */
#define WL_BITS_T8   17   /* GPU-native GX_TF_RGBA8 texture + per-row affine (8-bit) */
#define WL_BITS_F32  32

#define WL_TOK_BPE_GPT2 0

#define WL_CHAT_RAW    0
#define WL_CHAT_CHATML 1

#define WL_TOK_HDR_KIND     0
#define WL_TOK_HDR_N_VOCAB  4
#define WL_TOK_HDR_N_MERGES 8
#define WL_TOK_HDR_N_SPEC   12

#endif /* WL_FORMAT_H */
