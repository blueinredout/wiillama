/* wiillama - PPC paired-single kernel table and hardware setup */
#include "wl_internal.h"

#if defined(__powerpc__) || defined(__PPC__) || defined(__ppc__)

extern float wl_ppc_rowdot_q8(const uint8_t *row, int ngroups, const float *x,
                              const float *xsum, uint8_t *stage, int group);
extern float wl_ppc_rowdot_q4(const uint8_t *row, int ngroups, const float *x,
                              const float *xsum, uint8_t *stage, int group);
extern float wl_ppc_rowdot_q3(const uint8_t *row, int ngroups, const float *x,
                              const float *xsum, uint8_t *stage, int group);
extern float wl_ppc_rowdot_q2(const uint8_t *row, int ngroups, const float *x,
                              const float *xsum, uint8_t *stage, int group);

const wl_kernels wl_kernels_ppc = {
    "ppc-ps",
    wl_ppc_rowdot_q8, wl_ppc_rowdot_q4, wl_ppc_rowdot_q3, wl_ppc_rowdot_q2
};

/* HID2.LSQE/PSE on; GQR0 float pairs, GQR6 u8->float, GQR7 s8->float. */
void wl_ppc_init(void) {
    uint32_t v;
    __asm__ volatile("mfspr %0, 920" : "=r"(v));
    v |= 0xA0000000u;            /* HID2_LSQE | HID2_PSE */
    __asm__ volatile("mtspr 920, %0" : : "r"(v));
    v = 0x00000000u;             /* GQR0: float pairs */
    __asm__ volatile("mtspr 912, %0" : : "r"(v));
    v = 0x00040004u;             /* GQR6: type u8 (4), scale 0 */
    __asm__ volatile("mtspr 918, %0" : : "r"(v));
    v = 0x00060006u;             /* GQR7: type s8 (6), scale 0 */
    __asm__ volatile("mtspr 919, %0" : : "r"(v));
    __asm__ volatile("isync" ::: "memory");
}

#else

void wl_ppc_init(void) {}
const wl_kernels wl_kernels_ppc = { "ppc-none", 0, 0, 0, 0 };

#endif
