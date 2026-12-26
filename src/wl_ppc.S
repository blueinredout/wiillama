/* wiillama - PowerPC 750CL paired-single kernels
 *
 * Row-dot kernels: float rowdot(const uint8_t *row, int ngroups, const float *x,
 *   const float *xsum, uint8_t *stage, int group)
 *   r3 row, r4 ngroups (cols for bits=8), r5 x, r6 xsum, r7 stage, r8 group
 *
 * GQR0 = float pairs, GQR6 = u8 pairs (0x00040004), GQR7 = s8 pairs
 * (0x00060006); wl_ppc_init() sets HID2.PSE/LSQE and the GQRs before use.
 * Float pairs are loaded with psq_l type 0 (not lfd) so the architected
 * format is used on hardware and in Dolphin's expanded-double FPR model.
 */
    .text

/* 16 unpacked weight bytes at r7-16..r7-1 x 8 x-pairs from r8; r8 += 64 */
.macro FMA16
    psq_l   8, -16(7), 0, 6
    psq_l   9, -14(7), 0, 6
    psq_l   10, 0(8), 0, 0
    psq_l   11, 8(8), 0, 0
    ps_madd 5, 8, 10, 5
    ps_madd 6, 9, 11, 6
    psq_l   8, -12(7), 0, 6
    psq_l   9, -10(7), 0, 6
    psq_l   10, 16(8), 0, 0
    psq_l   11, 24(8), 0, 0
    ps_madd 12, 8, 10, 12
    ps_madd 13, 9, 11, 13
    psq_l   8, -8(7), 0, 6
    psq_l   9, -6(7), 0, 6
    psq_l   10, 32(8), 0, 0
    psq_l   11, 40(8), 0, 0
    ps_madd 5, 8, 10, 5
    ps_madd 6, 9, 11, 6
    psq_l   8, -4(7), 0, 6
    psq_l   9, -2(7), 0, 6
    psq_l   10, 48(8), 0, 0
    psq_l   11, 56(8), 0, 0
    ps_madd 12, 8, 10, 12
    ps_madd 13, 9, 11, 13
    addi    8, 8, 64
.endm

/* combine group accumulators, apply gs/gb and xsum_g; leaves CR0 for bne */
.macro GROUP_END gsz, rewind, xs
    ps_add  5, 5, 6
    ps_add  12, 12, 13
    ps_add  5, 5, 12
    ps_sum0 3, 5, 5, 5
    psq_l   8, 0(\xs), 0, 0
    ps_merge00 9, 3, 8
    ps_mul  10, 4, 9
    ps_add  1, 1, 10
    addi    \xs, \xs, 8
    addi    3, 3, \gsz
    addi    7, 7, -\rewind
    addi    4, 4, -1
    cmpwi   4, 0
.endm

/* 4-bit: 16 weights from two LE words at r10 -> bytes at r7.. ; r7 += 16 */
.macro Q4_CHUNK
    lwbrx   0, 0, 10
    addi    10, 10, 4
    and     9, 0, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    rlwinm  9, 0, 28, 4, 31
    and     9, 9, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    lwbrx   0, 0, 10
    addi    10, 10, 4
    and     9, 0, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    rlwinm  9, 0, 28, 4, 31
    and     9, 9, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    FMA16
.endm

/* 2-bit: 16 weights from one LE word at r10 (fields 0,2,4,6) */
.macro Q2_CHUNK
    lwbrx   0, 0, 10
    addi    10, 10, 4
    and     9, 0, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    rlwinm  9, 0, 30, 2, 31
    and     9, 9, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    rlwinm  9, 0, 28, 4, 31
    and     9, 9, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    rlwinm  9, 0, 26, 6, 31
    and     9, 9, 6
    stwbrx  9, 0, 7
    addi    7, 7, 4
    FMA16
.endm

/* 3-bit: low word at r10 (2-bit fields), high bytes at r3 + hb0 / hb1.
 * r11 = 0x00204081, r15 = 0x01010101, r6 = 0x03030303, r5/r9/r16 = temp. */
.macro Q3_CHUNK hb0, hb1
    lwbrx   0, 0, 10
    addi    10, 10, 4
    lbz     9, \hb0(3)
    and     5, 0, 6
    andi.   16, 9, 15
    mullw   16, 16, 11
    and     16, 16, 15
    slwi    16, 16, 2
    or      5, 5, 16
    stwbrx  5, 0, 7
    addi    7, 7, 4
    rlwinm  5, 0, 30, 2, 31
    and     5, 5, 6
    srwi    16, 9, 4
    mullw   16, 16, 11
    and     16, 16, 15
    slwi    16, 16, 2
    or      5, 5, 16
    stwbrx  5, 0, 7
    addi    7, 7, 4
    lbz     9, \hb1(3)
    rlwinm  5, 0, 28, 4, 31
    and     5, 5, 6
    andi.   16, 9, 15
    mullw   16, 16, 11
    and     16, 16, 15
    slwi    16, 16, 2
    or      5, 5, 16
    stwbrx  5, 0, 7
    addi    7, 7, 4
    rlwinm  5, 0, 26, 6, 31
    and     5, 5, 6
    srwi    16, 9, 4
    mullw   16, 16, 11
    and     16, 16, 15
    slwi    16, 16, 2
    or      5, 5, 16
    stwbrx  5, 0, 7
    addi    7, 7, 4
    FMA16
.endm

/* prologue: f2 = [rscale, rmin] via GQR0 float pair, r3 -> first group,
 * r8 = x cursor, f0 = zero pair (all-zero bits are zero in any format) */
.macro PROLOG_Q
    psq_l   2, 0(3), 0, 0
    addi    3, 3, 8
    mr      8, 5
    li      0, 0
    stw     0, 0(7)
    stw     0, 4(7)
    psq_l   0, 0(7), 0, 0        /* proper paired load: both lanes zero */
    ps_add  1, 0, 0
.endm

/* return: horizontal sum in ps0 -> stfs stores ps0 as single -> lfs gives
 * the double-format scalar the PPC32 ABI expects in f1 */
.macro EPILOG_Q
    ps_sum0 1, 1, 1, 1
    stfs    1, 0(7)
    lfs     1, 0(7)
.endm

/* ================================================================== */
/* bits = 8 : r4 = cols (even)                                          */
/* ================================================================== */
    .globl wl_ppc_rowdot_q8
    .type wl_ppc_rowdot_q8, @function
wl_ppc_rowdot_q8:
    psq_l   2, 0(3), 0, 0
    addi    3, 3, 8
    li      0, 0
    stw     0, 0(7)
    stw     0, 4(7)
    psq_l   0, 0(7), 0, 0
    ps_add  1, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    ps_add  14, 0, 0
    srwi    4, 4, 1
    cmpwi   4, 4
    blt     .Lq8_tail
.Lq8_loop4:
    psq_l   8, 0(3), 0, 6
    psq_l   9, 2(3), 0, 6
    psq_l   10, 0(5), 0, 0
    psq_l   11, 8(5), 0, 0
    ps_madd 1, 8, 10, 1
    ps_madd 12, 9, 11, 12
    psq_l   8, 4(3), 0, 6
    psq_l   9, 6(3), 0, 6
    psq_l   10, 16(5), 0, 0
    psq_l   11, 24(5), 0, 0
    ps_madd 13, 8, 10, 13
    ps_madd 14, 9, 11, 14
    addi    3, 3, 8
    addi    5, 5, 32
    addi    4, 4, -4
    cmpwi   4, 4
    bge     .Lq8_loop4
.Lq8_tail:
    cmpwi   4, 0
    beq     .Lq8_done
.Lq8_tail1:
    psq_l   8, 0(3), 0, 6
    psq_l   10, 0(5), 0, 0
    ps_madd 1, 8, 10, 1
    addi    3, 3, 2
    addi    5, 5, 8
    addi    4, 4, -1
    cmpwi   4, 0
    bne     .Lq8_tail1
.Lq8_done:
    ps_add  1, 1, 12
    ps_add  13, 13, 14
    ps_add  1, 1, 13
    ps_sum0 3, 1, 1, 1
    psq_l   8, 0(6), 0, 0
    ps_merge00 9, 3, 8
    ps_mul  10, 2, 9
    ps_sum0 1, 10, 10, 10
    stfs    1, 0(7)
    lfs     1, 0(7)
    blr
    .size wl_ppc_rowdot_q8, .-wl_ppc_rowdot_q8

/* ================================================================== */
/* bits = 4                                                             */
/* ================================================================== */
    .globl wl_ppc_rowdot_q4
    .type wl_ppc_rowdot_q4, @function
wl_ppc_rowdot_q4:
    mr      12, 8
    PROLOG_Q
    mr      5, 6
    lis     6, 0x0F0F
    ori     6, 6, 0x0F0F
    cmpwi   12, 32
    beq     .Lq4_g32
    cmpwi   4, 0
    beq     .Lq4_done
.Lq4_g64_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q4_CHUNK
    Q4_CHUNK
    Q4_CHUNK
    Q4_CHUNK
    GROUP_END 34, 64, 5
    bne     .Lq4_g64_grp
    b       .Lq4_done
.Lq4_g32:
    cmpwi   4, 0
    beq     .Lq4_done
.Lq4_g32_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q4_CHUNK
    Q4_CHUNK
    GROUP_END 18, 32, 5
    bne     .Lq4_g32_grp
.Lq4_done:
    EPILOG_Q
    blr
    .size wl_ppc_rowdot_q4, .-wl_ppc_rowdot_q4

/* ================================================================== */
/* bits = 2                                                             */
/* ================================================================== */
    .globl wl_ppc_rowdot_q2
    .type wl_ppc_rowdot_q2, @function
wl_ppc_rowdot_q2:
    mr      12, 8
    PROLOG_Q
    mr      5, 6
    lis     6, 0x0303
    ori     6, 6, 0x0303
    cmpwi   12, 32
    beq     .Lq2_g32
    cmpwi   4, 0
    beq     .Lq2_done
.Lq2_g64_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q2_CHUNK
    Q2_CHUNK
    Q2_CHUNK
    Q2_CHUNK
    GROUP_END 18, 64, 5
    bne     .Lq2_g64_grp
    b       .Lq2_done
.Lq2_g32:
    cmpwi   4, 0
    beq     .Lq2_done
.Lq2_g32_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q2_CHUNK
    Q2_CHUNK
    GROUP_END 10, 32, 5
    bne     .Lq2_g32_grp
.Lq2_done:
    EPILOG_Q
    blr
    .size wl_ppc_rowdot_q2, .-wl_ppc_rowdot_q2

/* ================================================================== */
/* bits = 3  (saved r14 = xsum, r15 = 0x01010101, r16/17 temps)         */
/* ================================================================== */
    .globl wl_ppc_rowdot_q3
    .type wl_ppc_rowdot_q3, @function
wl_ppc_rowdot_q3:
    stwu    1, -32(1)
    stw     14, 8(1)
    stw     15, 12(1)
    stw     16, 16(1)
    stw     17, 20(1)
    mr      12, 8
    PROLOG_Q
    mr      14, 6
    lis     6, 0x0303
    ori     6, 6, 0x0303
    lis     11, 0x0020
    ori     11, 11, 0x4081
    lis     15, 0x0101
    ori     15, 15, 0x0101
    cmpwi   12, 32
    beq     .Lq3_g32
    cmpwi   4, 0
    beq     .Lq3_done
.Lq3_g64_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q3_CHUNK 18, 19
    Q3_CHUNK 20, 21
    Q3_CHUNK 22, 23
    Q3_CHUNK 24, 25
    GROUP_END 26, 64, 14
    bne     .Lq3_g64_grp
    b       .Lq3_done
.Lq3_g32:
    cmpwi   4, 0
    beq     .Lq3_done
.Lq3_g32_grp:
    psq_l   3, 0(3), 0, 6
    ps_mul  4, 3, 2
    ps_add  5, 0, 0
    ps_add  6, 0, 0
    ps_add  12, 0, 0
    ps_add  13, 0, 0
    addi    10, 3, 2
    Q3_CHUNK 10, 11
    Q3_CHUNK 12, 13
    GROUP_END 14, 32, 14
    bne     .Lq3_g32_grp
.Lq3_done:
    EPILOG_Q
    lwz     14, 8(1)
    lwz     15, 12(1)
    lwz     16, 16(1)
    lwz     17, 20(1)
    addi    1, 1, 32
    blr
    .size wl_ppc_rowdot_q3, .-wl_ppc_rowdot_q3

/* GX T4 reduce.  hi = floor(S/256) is loaded as s8 (GQR7), lo = S mod 256
 * as u8 (GQR6): per pixel pair S' = hi*256 + lo, acc += alpha*S'.
 * tile8 adds sum(beta) per batch; wide128 leaves beta to the C caller. */
.macro GX_SPAIR acc, lo, hi, base
    psq_l   7, \lo(\base), 0, 6
    psq_l   8, \hi(\base), 0, 7
    ps_madd 9, 8, 2, 7
    ps_madd \acc, 10, 9, \acc
.endm

/* pw == 4, one slot row: pass i = tile column i; bytes 0..3 lo, 4..7 hi.
 * void wl_gx_reduce_t4_tile8_ps(float *dst, uint32_t rows, const uint8_t *buf,
 *        int np, int ph, const float *alpha2, const float *const2)
 * r3 dst, r4 rows (multiple of 16), r5 buf, r6 np, r7 ph, r8 alpha2, r9 const2 */
    .text
    .align 2
    .globl wl_gx_reduce_t4_tile8_ps
    .type wl_gx_reduce_t4_tile8_ps, @function
wl_gx_reduce_t4_tile8_ps:
    stwu    1, -96(1)
    psq_st  14, 8(1), 0, 0
    psq_st  15, 16(1), 0, 0
    psq_st  16, 24(1), 0, 0
    psq_st  17, 32(1), 0, 0
    psq_st  18, 40(1), 0, 0
    psq_st  19, 48(1), 0, 0
    psq_st  20, 56(1), 0, 0
    psq_st  21, 64(1), 0, 0
    mr      12, 5              /* rp = buf */
    mulli   11, 6, 32          /* np * 32 bytes per tile row */
    lis     5, .Lgx_ps_consts@ha
    addi    5, 5, .Lgx_ps_consts@l
    psq_l   2, 0(5), 0, 0      /* f2 = [256, 256] */
.Lgx_tr:
    cmpwi   4, 0
    ble     .Lgx_done
    psq_l   14, 0(3), 0, 0
    psq_l   15, 8(3), 0, 0
    psq_l   16, 16(3), 0, 0
    psq_l   17, 24(3), 0, 0
    psq_l   18, 32(3), 0, 0
    psq_l   19, 40(3), 0, 0
    psq_l   20, 48(3), 0, 0
    psq_l   21, 56(3), 0, 0
    mr      10, 12             /* q = rp */
    mr      5, 8               /* alpha cursor */
    cmpwi   6, 0
    ble     .Lgx_after
    mtctr   6
.Lgx_pl:
    psq_l   10, 0(5), 0, 0
    addi    5, 5, 8
    GX_SPAIR 14, 0, 4, 10
    GX_SPAIR 15, 2, 6, 10
    GX_SPAIR 16, 8, 12, 10
    GX_SPAIR 17, 10, 14, 10
    GX_SPAIR 18, 16, 20, 10
    GX_SPAIR 19, 18, 22, 10
    GX_SPAIR 20, 24, 28, 10
    GX_SPAIR 21, 26, 30, 10
    addi    10, 10, 32
    bdnz    .Lgx_pl
.Lgx_after:
    psq_l   1, 0(9), 0, 0
    ps_add  14, 14, 1
    ps_add  15, 15, 1
    ps_add  16, 16, 1
    ps_add  17, 17, 1
    ps_add  18, 18, 1
    ps_add  19, 19, 1
    ps_add  20, 20, 1
    ps_add  21, 21, 1
    psq_st  14, 0(3), 0, 0
    psq_st  15, 8(3), 0, 0
    psq_st  16, 16(3), 0, 0
    psq_st  17, 24(3), 0, 0
    psq_st  18, 32(3), 0, 0
    psq_st  19, 40(3), 0, 0
    psq_st  20, 48(3), 0, 0
    psq_st  21, 56(3), 0, 0
    addi    3, 3, 64
    add     12, 12, 11
    addi    4, 4, -16
    b       .Lgx_tr
.Lgx_done:
    psq_l   14, 8(1), 0, 0
    psq_l   15, 16(1), 0, 0
    psq_l   16, 24(1), 0, 0
    psq_l   17, 32(1), 0, 0
    psq_l   18, 40(1), 0, 0
    psq_l   19, 48(1), 0, 0
    psq_l   20, 56(1), 0, 0
    psq_l   21, 64(1), 0, 0
    addi    1, 1, 96
    blr
    .size wl_gx_reduce_t4_tile8_ps, .-wl_gx_reduce_t4_tile8_ps

/* pw == 128, rows == 128*ph (embed / tied lm_head): 4-tile chunks (32 rows)
 * with 16 pair accumulators f14-f29 across np passes.
 * void wl_gx_reduce_t4_wide128_ps(float *dst, const uint8_t *buf, int np, int ph,
 *        const float *alpha2)
 * r3 dst, r4 buf, r5 np, r6 ph, r7 alpha2 (beta is added once by C) */
    .align 2
    .globl wl_gx_reduce_t4_wide128_ps
    .type wl_gx_reduce_t4_wide128_ps, @function
wl_gx_reduce_t4_wide128_ps:
    stwu    1, -160(1)
    stw     14, 0(1)
    stw     15, 4(1)
    stw     16, 8(1)
    stw     17, 12(1)
    stw     18, 16(1)
    stw     19, 20(1)
    stw     20, 24(1)
    stw     21, 28(1)
    psq_st  14, 32(1), 0, 0
    psq_st  15, 40(1), 0, 0
    psq_st  16, 48(1), 0, 0
    psq_st  17, 56(1), 0, 0
    psq_st  18, 64(1), 0, 0
    psq_st  19, 72(1), 0, 0
    psq_st  20, 80(1), 0, 0
    psq_st  21, 88(1), 0, 0
    psq_st  22, 96(1), 0, 0
    psq_st  23, 104(1), 0, 0
    psq_st  24, 112(1), 0, 0
    psq_st  25, 120(1), 0, 0
    psq_st  26, 128(1), 0, 0
    psq_st  27, 136(1), 0, 0
    psq_st  28, 144(1), 0, 0
    psq_st  29, 152(1), 0, 0
    lis     17, .Lgx_ps_consts@ha
    addi    17, 17, .Lgx_ps_consts@l
    psq_l   2, 0(17), 0, 0     /* f2 = [256, 256] */
    mr      20, 4              /* rowtile = buf */
    slwi    15, 5, 10          /* row_stride = np * 1024 bytes */
    addi    21, 15, -32        /* row_stride - 32 */
    mr      16, 6              /* py counter = ph */
    li      12, 4
.Lwp_py:
    mr      18, 3              /* D = dst + py*512 */
    mr      14, 20             /* chunk tile pointer = rowtile + ch*128 */
    li      19, 4              /* 4 chunks of 32 rows */
.Lwp_chunk:
    psq_l   14, 0(18), 0, 0
    psq_l   15, 8(18), 0, 0
    psq_l   16, 16(18), 0, 0
    psq_l   17, 24(18), 0, 0
    psq_l   18, 32(18), 0, 0
    psq_l   19, 40(18), 0, 0
    psq_l   20, 48(18), 0, 0
    psq_l   21, 56(18), 0, 0
    psq_l   22, 64(18), 0, 0
    psq_l   23, 72(18), 0, 0
    psq_l   24, 80(18), 0, 0
    psq_l   25, 88(18), 0, 0
    psq_l   26, 96(18), 0, 0
    psq_l   27, 104(18), 0, 0
    psq_l   28, 112(18), 0, 0
    psq_l   29, 120(18), 0, 0
    mr      9, 14              /* qbase = chunk tile pointer */
    mr      10, 7              /* alpha cursor */
    mtctr   5
.Lwp_pass:
    psq_l   10, 0(10), 0, 0
    addi    10, 10, 8
    GX_SPAIR 14, 0, 512, 9
    GX_SPAIR 15, 2, 514, 9
    GX_SPAIR 16, 4, 516, 9
    GX_SPAIR 17, 6, 518, 9
    GX_SPAIR 18, 32, 544, 9
    GX_SPAIR 19, 34, 546, 9
    GX_SPAIR 20, 36, 548, 9
    GX_SPAIR 21, 38, 550, 9
    GX_SPAIR 22, 64, 576, 9
    GX_SPAIR 23, 66, 578, 9
    GX_SPAIR 24, 68, 580, 9
    GX_SPAIR 25, 70, 582, 9
    GX_SPAIR 26, 96, 608, 9
    GX_SPAIR 27, 98, 610, 9
    GX_SPAIR 28, 100, 612, 9
    GX_SPAIR 29, 102, 614, 9
    addi    9, 9, 1024
    bdnz    .Lwp_pass
    psq_st  14, 0(18), 0, 0
    psq_st  15, 8(18), 0, 0
    psq_st  16, 16(18), 0, 0
    psq_st  17, 24(18), 0, 0
    psq_st  18, 32(18), 0, 0
    psq_st  19, 40(18), 0, 0
    psq_st  20, 48(18), 0, 0
    psq_st  21, 56(18), 0, 0
    psq_st  22, 64(18), 0, 0
    psq_st  23, 72(18), 0, 0
    psq_st  24, 80(18), 0, 0
    psq_st  25, 88(18), 0, 0
    psq_st  26, 96(18), 0, 0
    psq_st  27, 104(18), 0, 0
    psq_st  28, 112(18), 0, 0
    psq_st  29, 120(18), 0, 0
    addi    18, 18, 128
    addi    14, 14, 128
    addi    19, 19, -1
    cmpwi   19, 0
    bne     .Lwp_chunk
    addi    3, 3, 512
    addi    20, 20, 8
    addi    12, 12, -1
    cmpwi   12, 0
    bne     .Lwp_no_tr
    add     20, 20, 21
    li      12, 4
.Lwp_no_tr:
    addi    16, 16, -1
    cmpwi   16, 0
    bne     .Lwp_py
    psq_l   14, 32(1), 0, 0
    psq_l   15, 40(1), 0, 0
    psq_l   16, 48(1), 0, 0
    psq_l   17, 56(1), 0, 0
    psq_l   18, 64(1), 0, 0
    psq_l   19, 72(1), 0, 0
    psq_l   20, 80(1), 0, 0
    psq_l   21, 88(1), 0, 0
    psq_l   22, 96(1), 0, 0
    psq_l   23, 104(1), 0, 0
    psq_l   24, 112(1), 0, 0
    psq_l   25, 120(1), 0, 0
    psq_l   26, 128(1), 0, 0
    psq_l   27, 136(1), 0, 0
    psq_l   28, 144(1), 0, 0
    psq_l   29, 152(1), 0, 0
    lwz     14, 0(1)
    lwz     15, 4(1)
    lwz     16, 8(1)
    lwz     17, 12(1)
    lwz     18, 16(1)
    lwz     19, 20(1)
    lwz     20, 24(1)
    lwz     21, 28(1)
    addi    1, 1, 160
    blr
    .size wl_gx_reduce_t4_wide128_ps, .-wl_gx_reduce_t4_wide128_ps

    .section .rodata
    .align 3
.Lgx_ps_consts:
    .long 0x43800000, 0x43800000   /* 256.0 */


/* Attention kernels (wl_ops.c wl_attn_head)
 *   dot:   scores[t] = (sum_i q[i] * (float)k[t*d+i]) * ks[t] * scale
 *          q float pairs (GQR0), k s8 pairs (GQR7), 4 pairs per iteration,
 *          ps_sum0 horizontal sum, single-element psq_st.
 *   accum: out[i] = sum_t w[t] * (float)v[t*d+i], d % 16 == 0,
 *          chunks of 16 elements with 8 pair accumulators (ps_madds0).
 * All FPRs/GPRs used are volatile. */
    .text
    .align 2
    .globl wl_ppc_attn_dot
    .type wl_ppc_attn_dot, @function
/* void wl_ppc_attn_dot(const float *q, const wl_kv_view *kv, float *scores)
 * r3 q, r4 kv, r5 scores; kv: k@0 v@4 ks@8 vs@12 T@16 d@20 scale@24 */
wl_ppc_attn_dot:
    lwz     7, 0(4)            /* k */
    lwz     9, 8(4)            /* ks */
    lwz     6, 16(4)           /* T */
    lwz     8, 20(4)           /* d */
    psq_l   2, 24(4), 1, 0     /* [scale, 1.0] */
    ps_merge00 2, 2, 2         /* [scale, scale] */
    cmpwi   6, 0
    ble     .Ldot_done
    srwi    12, 8, 3           /* d/8 = iterations of 4 pairs */
.Ldot_t:
    mr      10, 3              /* q cursor */
    mr      11, 7              /* k cursor */
    ps_sub  4, 2, 2
    ps_sub  5, 2, 2
    ps_sub  6, 2, 2
    ps_sub  7, 2, 2
    mtctr   12
.Ldot_i:
    psq_l   0, 0(10), 0, 0
    psq_l   1, 0(11), 0, 7
    psq_l   8, 8(10), 0, 0
    psq_l   9, 2(11), 0, 7
    ps_madd 4, 0, 1, 4
    ps_madd 5, 8, 9, 5
    psq_l   0, 16(10), 0, 0
    psq_l   1, 4(11), 0, 7
    psq_l   8, 24(10), 0, 0
    psq_l   9, 6(11), 0, 7
    ps_madd 6, 0, 1, 6
    ps_madd 7, 8, 9, 7
    addi    10, 10, 32
    addi    11, 11, 8
    bdnz    .Ldot_i
    ps_add  4, 4, 5
    ps_add  6, 6, 7
    ps_add  4, 4, 6
    ps_sum0 10, 4, 4, 4        /* lane0 = f4[0] + f4[1] */
    psq_l   11, 0(9), 1, 0     /* [ks[t], 1.0] */
    ps_mul  10, 10, 11
    ps_mul  10, 10, 2
    psq_st  10, 0(5), 1, 0     /* scores[t] */
    addi    5, 5, 4
    addi    9, 9, 4
    add     7, 7, 8
    addi    6, 6, -1
    cmpwi   6, 0
    bne     .Ldot_t
.Ldot_done:
    blr
    .size wl_ppc_attn_dot, .-wl_ppc_attn_dot

    .align 2
    .globl wl_ppc_attn_accum
    .type wl_ppc_attn_accum, @function
/* void wl_ppc_attn_accum(const float *w, const int8_t *v, int T, int d, float *out)
 * r3 w, r4 v, r5 T, r6 d, r7 out; r10 = chunk offset (0,16,...) */
wl_ppc_attn_accum:
    cmpwi   5, 0
    ble     .Lacc_done
    lis     11, .Lgx_zero@ha
    addi    11, 11, .Lgx_zero@l
    psq_l   0, 0(11), 0, 0     /* f0 = zero pair */
    mr      8, 7               /* out cursor */
    li      10, 0              /* chunk offset */
.Lacc_chunk:
    ps_mr   1, 0
    ps_mr   2, 0
    ps_mr   3, 0
    ps_mr   4, 0
    ps_mr   5, 0
    ps_mr   6, 0
    ps_mr   7, 0
    ps_mr   8, 0
    mr      11, 5              /* t counter */
    mr      7, 3               /* w cursor */
    add     12, 4, 10          /* v + chunk offset */
.Lacc_t:
    psq_l   11, 0(7), 1, 0     /* [w[t], 1.0] */
    addi    7, 7, 4
    psq_l   9, 0(12), 0, 7
    psq_l   10, 2(12), 0, 7
    ps_madds0 1, 9, 11, 1
    ps_madds0 2, 10, 11, 2
    psq_l   9, 4(12), 0, 7
    psq_l   10, 6(12), 0, 7
    ps_madds0 3, 9, 11, 3
    ps_madds0 4, 10, 11, 4
    psq_l   9, 8(12), 0, 7
    psq_l   10, 10(12), 0, 7
    ps_madds0 5, 9, 11, 5
    ps_madds0 6, 10, 11, 6
    psq_l   9, 12(12), 0, 7
    psq_l   10, 14(12), 0, 7
    ps_madds0 7, 9, 11, 7
    ps_madds0 8, 10, 11, 8
    add     12, 12, 6
    addi    11, 11, -1
    cmpwi   11, 0
    bne     .Lacc_t
    psq_st  1, 0(8), 0, 0
    psq_st  2, 8(8), 0, 0
    psq_st  3, 16(8), 0, 0
    psq_st  4, 24(8), 0, 0
    psq_st  5, 32(8), 0, 0
    psq_st  6, 40(8), 0, 0
    psq_st  7, 48(8), 0, 0
    psq_st  8, 56(8), 0, 0
    addi    8, 8, 64
    addi    10, 10, 16
    cmpw    10, 6
    blt     .Lacc_chunk
.Lacc_done:
    blr
    .size wl_ppc_attn_accum, .-wl_ppc_attn_accum

    .section .rodata
    .align 3
.Lgx_zero:
    .long 0, 0


/* SwiGLU (wl_ops.c wl_swiglu, n even)
 *   h[i] = gate[i] * sigmoid(gate[i]) * up[i], two lanes per pass.
 * e = exp(-|g|); g >= 0: g/(1+e)*u, g < 0: g*e/(1+e)*u.
 * Same degree-6 Cody-Waite polynomial as wl_expf; 2^k is built from the
 * mantissa of q = round(t) + 1.5*2^23.  ps_sel selects its 3rd operand
 * when the 2nd is >= -0.0. */
    .text
    .align 2
    .globl wl_ppc_swiglu
    .type wl_ppc_swiglu, @function
/* void wl_ppc_swiglu(float *h, const float *gate, const float *up, int n) */
wl_ppc_swiglu:
    stwu    1, -112(1)
    psq_st  14, 8(1), 0, 0
    psq_st  15, 16(1), 0, 0
    psq_st  16, 24(1), 0, 0
    psq_st  17, 32(1), 0, 0
    psq_st  18, 40(1), 0, 0
    psq_st  19, 48(1), 0, 0
    psq_st  20, 56(1), 0, 0
    psq_st  21, 64(1), 0, 0
    psq_st  22, 72(1), 0, 0
    psq_st  23, 80(1), 0, 0
    psq_st  24, 88(1), 0, 0
    srwi    6, 6, 1
    cmpwi   6, 0
    ble     .Lsw_done
    lis     12, .Lsw_consts@ha
    addi    12, 12, .Lsw_consts@l
    psq_l   14, 0(12), 0, 0      /* log2(e) */
    psq_l   15, 8(12), 0, 0      /* magic 1.5*2^23 */
    psq_l   16, 16(12), 0, 0     /* -ln 2 */
    psq_l   17, 24(12), 0, 0     /* c6 */
    psq_l   18, 32(12), 0, 0     /* c5 */
    psq_l   19, 40(12), 0, 0     /* c4 */
    psq_l   20, 48(12), 0, 0     /* c3 */
    psq_l   21, 56(12), 0, 0     /* c2 */
    psq_l   22, 64(12), 0, 0     /* 1.0 */
    psq_l   23, 72(12), 0, 0     /* 87.3 */
    psq_l   24, 80(12), 0, 0     /* 0.0 */
.Lsw_loop:
    psq_l   0, 0(4), 0, 0        /* g */
    psq_l   1, 0(5), 0, 0        /* u */
    ps_abs  2, 0
    ps_neg  2, 2                 /* x = -|g| */
    ps_mul  3, 2, 14             /* t = x * log2(e) */
    ps_add  4, 3, 15             /* q = t + magic */
    ps_sub  5, 4, 15             /* kf = q - magic */
    ps_madd 6, 5, 16, 2          /* r = kf*(-ln2) + x */
    ps_madd 7, 17, 6, 18
    ps_madd 7, 7, 6, 19
    ps_madd 7, 7, 6, 20
    ps_madd 7, 7, 6, 21
    ps_madd 7, 7, 6, 22
    ps_madd 7, 7, 6, 22
    psq_st  4, 96(1), 0, 0       /* q bits -> GPR for 2^k */
    lwz     7, 96(1)
    lwz     8, 100(1)
    slwi    7, 7, 23
    slwi    8, 8, 23
    addis   7, 7, 0x3f80
    addis   8, 8, 0x3f80
    stw     7, 96(1)
    stw     8, 100(1)
    psq_l   8, 96(1), 0, 0       /* 2^k pair */
    ps_mul  7, 7, 8              /* e_poly */
    ps_add  9, 2, 23             /* x + 87.3 */
    ps_sel  10, 9, 7, 24         /* e = x + 87.3 >= 0 ? e_poly : 0 */
    ps_sel  12, 0, 22, 10        /* f = g >= 0 ? 1.0 : e */
    ps_add  13, 10, 22           /* 1 + e */
    ps_mul  11, 0, 12            /* g * f */
    ps_div  11, 11, 13           /* / (1+e) */
    ps_mul  11, 11, 1            /* * u */
    psq_st  11, 0(3), 0, 0
    addi    3, 3, 8
    addi    4, 4, 8
    addi    5, 5, 8
    addi    6, 6, -1
    cmpwi   6, 0
    bne     .Lsw_loop
.Lsw_done:
    psq_l   14, 8(1), 0, 0
    psq_l   15, 16(1), 0, 0
    psq_l   16, 24(1), 0, 0
    psq_l   17, 32(1), 0, 0
    psq_l   18, 40(1), 0, 0
    psq_l   19, 48(1), 0, 0
    psq_l   20, 56(1), 0, 0
    psq_l   21, 64(1), 0, 0
    psq_l   22, 72(1), 0, 0
    psq_l   23, 80(1), 0, 0
    psq_l   24, 88(1), 0, 0
    addi    1, 1, 112
    blr
    .size wl_ppc_swiglu, .-wl_ppc_swiglu

    .section .rodata
    .align 3
.Lsw_consts:
    .long 0x3fb8aa3b, 0x3fb8aa3b   /* 1.4426950408889634 */
    .long 0x4b400000, 0x4b400000   /* 12582912.0 */
    .long 0xbf317218, 0xbf317218   /* -0.6931471805599453 */
    .long 0x3ab60b61, 0x3ab60b61   /* 0.0013888889 */
    .long 0x3c088889, 0x3c088889   /* 0.008333334 */
    .long 0x3d2aaaab, 0x3d2aaaab   /* 0.041666668 */
    .long 0x3e2aaaab, 0x3e2aaaab   /* 0.16666667 */
    .long 0x3f000000, 0x3f000000   /* 0.5 */
    .long 0x3f800000, 0x3f800000   /* 1.0 */
    .long 0x42ae999a, 0x42ae999a   /* 87.3 */
    .long 0x00000000, 0x00000000   /* 0.0 */
