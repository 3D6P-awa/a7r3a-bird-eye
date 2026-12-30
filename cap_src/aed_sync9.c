/* A7R3A (ILCE-7RM3A FW 1.00) aed_sync v9: same-job full-b0 + param + OUT q capture.
 *
 * Hooks (same two function-pointer slots as aed_sync8):
 *   - AedDrv::setSaInputParam at AedDrv vtable +0x5c
 *   - AedDriver result listener thunk at secondary vtable +0x08
 *
 * Metadata rings always record all calls (IN/OUT), so angles and counters can
 * be inspected without arming. When g_sync9_arm==1, the first IN latches its
 * complete AedInputParam and full b0 frame into static module memory and sets
 * arm=2. OUT records q[0..11]; when q[11] (tag) equals the latched IN p[13]
 * (execId), it latches that exact q[0..11] and sets capture complete (arm=3).
 * A reader module copies these static buffers into kmalloc chunks and exposes
 * only their physical addresses through dmesg; image/param/q data are fetched
 * from /dev/mem, never printed to dmesg.
 *
 * The full b0 copy covers 320x213 UYVY (stride up to 4096, <=136320 bytes);
 * 160x106 frames are copied in full at their own stride as well.
 * Pure RAM only. Do not rmmod after installation.
 */
#include <stdint.h>

extern int printk(const char *fmt, ...);
extern int stop_machine(int (*fn)(void *), void *data, const void *cpus);

#define AED_IN_VTABLE_VA   0x646ac704u
#define AED_IN_ORIG_FN     0x6378db01u
#define AED_OUT_VTABLE_VA  0x646b38ecu
#define AED_OUT_ORIG_FN    0x63d96a81u

#define DMAP_BASE          0x60000000u
#define MAX_W              320u
#define MAX_H              213u
#define MAX_FRAME_BYTES    (MAX_W * MAX_H * 2u)
#define RING_N             32u
#define RING_STRIDE        20u

volatile uint32_t g_sync9_arm = 0;
volatile uint32_t g_sync9_in_hits = 0;
volatile uint32_t g_sync9_out_hits = 0;

/* IN entry: [0]=seq, [1..14]=p[0..13], [15]=out_hits at entry,
 * [16]=arm at entry, [17..19]=0. */
volatile uint32_t g_ring_in[RING_N * RING_STRIDE] = {0};
/* OUT entry: [0]=seq, [1]=in_hits at entry, [2]=q pointer,
 * [3..14]=q[0..11], [15]=arm, [16]=capture state, [17..19]=0. */
volatile uint32_t g_ring_out[RING_N * RING_STRIDE] = {0};

/* cap_info: [0]=state(0 none,1 in latched,2 complete),
 * [1]=IN seq, [2]=OUT seq, [3]=IN p[13] tag, [4]=OUT q[11] tag,
 * [5]=frame bytes, [6]=frame stride, [7]=b0 dims w|(h<<16). */
volatile uint32_t g_cap_info[8] = {0};
volatile uint32_t g_cap_param[14] = {0};
volatile uint32_t g_cap_q[12] = {0};
uint8_t g_frame_b0[MAX_FRAME_BYTES] __attribute__((aligned(32)));

static void r9_cache_sync(uintptr_t addr, uint32_t len)
{
    uintptr_t p = addr & ~31u;
    uintptr_t end = addr + len;
    while (p < end) {
        __asm__ volatile("mcr p15, 0, %0, c7, c14, 1" :: "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile(".inst 0xf57ff04f" ::: "memory");
    p = addr & ~31u;
    while (p < end) {
        __asm__ volatile("mcr p15, 0, %0, c7, c5, 1" :: "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile("mcr p15, 0, %0, c7, c5, 6" :: "r"(0) : "memory");
    __asm__ volatile(".inst 0xf57ff04f" ::: "memory");
    __asm__ volatile(".inst 0xf57ff06f" ::: "memory");
}

/* Copy the complete b0 frame (all rows, at the declared stride). */
static uint32_t r9_copy_b0(volatile uint32_t *p)
{
    uint32_t pa = p[1];
    uint32_t wh = p[2];
    uint32_t stride = p[3] & 0xffffu;
    uint32_t w = wh & 0xffffu;
    uint32_t h = (wh >> 16) & 0xffffu;
    uint32_t len, i;
    const volatile uint8_t *src;

    if (pa == 0u || pa >= 0x40000000u)
        return 0u;
    if (w == 0u || h == 0u || w > MAX_W || h > MAX_H)
        return 0u;
    if (stride < w * 2u || stride > 4096u)
        return 0u;
    len = stride * h;
    if (len == 0u || len > MAX_FRAME_BYTES)
        return 0u;

    src = (const volatile uint8_t *)(uintptr_t)(DMAP_BASE + pa);
    r9_cache_sync((uintptr_t)src, len);
    for (i = 0u; i < len; i++)
        g_frame_b0[i] = src[i];
    return len;
}

void r9_rec_in(uint32_t *p)
{
    uint32_t s = g_sync9_in_hits; /* read-only hit counter; ring index kept below */
    static volatile uint32_t in_idx = 0;
    uint32_t seq = in_idx++;
    volatile uint32_t *e = g_ring_in + (seq & (RING_N - 1u)) * RING_STRIDE;
    uint32_t i;
    s = seq;
    e[0] = s;
    for (i = 0u; i < 14u; i++)
        e[1u + i] = p[i];
    e[15] = g_sync9_out_hits;
    e[16] = g_sync9_arm;
    e[17] = 0u;
    e[18] = 0u;
    e[19] = 0u;

    if (g_sync9_arm == 1u && g_cap_info[0] == 0u) {
        uint32_t len;
        for (i = 0u; i < 14u; i++)
            g_cap_param[i] = p[i];
        g_cap_info[1] = seq;
        g_cap_info[2] = 0xffffffffu;
        g_cap_info[3] = p[13];
        g_cap_info[4] = 0u;
        g_cap_info[5] = 0u;
        g_cap_info[6] = p[3] & 0xffffu;
        g_cap_info[7] = p[2];
        len = r9_copy_b0(p);
        if (len != 0u) {
            g_cap_info[5] = len;
            g_cap_info[0] = 1u;
            g_sync9_arm = 2u;
        }
    }
}

void r9_rec_out(uint32_t *r)
{
    static volatile uint32_t out_idx = 0;
    uint32_t seq = out_idx++;
    volatile uint32_t *e = g_ring_out + (seq & (RING_N - 1u)) * RING_STRIDE;
    uint32_t q[12];
    uint32_t w = r[0];
    uint32_t i;
    int valid = (w >= 0x60000000u && w < 0x80000000u);

    for (i = 0u; i < 12u; i++)
        q[i] = valid ? ((const volatile uint32_t *)(uintptr_t)w)[i] : 0u;

    e[0] = seq;
    e[1] = g_sync9_in_hits;
    e[2] = w;
    for (i = 0u; i < 12u; i++)
        e[3u + i] = q[i];
    e[15] = g_sync9_arm;
    e[16] = g_cap_info[0];
    e[17] = 0u;
    e[18] = 0u;
    e[19] = 0u;

    if (g_sync9_arm == 2u && g_cap_info[0] == 1u && valid &&
        q[11] == g_cap_info[3]) {
        for (i = 0u; i < 12u; i++)
            g_cap_q[i] = q[i];
        g_cap_info[2] = seq;
        g_cap_info[4] = q[11];
        g_cap_info[0] = 2u;
        g_sync9_arm = 3u;
    }
}

__attribute__((naked)) static void hook_sync_in(void)
{
    __asm__ volatile(
        "push {r0-r5, r12, lr}\n\t"
        "mov r0, r1\n\t"
        "ldr r12, L_rec_in\n\t"
        "blx r12\n\t"
        "ldr r0, [sp, #0]\n\t"
        "ldr r1, [sp, #4]\n\t"

        "ldr r2, L_in_hits\n\t"
        "ldr r3, [r2]\n\t"
        "add r3, r3, #1\n\t"
        "str r3, [r2]\n\t"

        "pop {r0-r5, r12, lr}\n\t"
        "ldr r12, L_in_orig\n\t"
        "bx r12\n\t"

        ".balign 4\n\t"
        "L_in_hits: .word g_sync9_in_hits\n\t"
        "L_in_orig: .word 0x6378db01\n\t"
        "L_rec_in:  .word r9_rec_in\n\t"
    );
}

__attribute__((naked)) static void hook_sync_out(void)
{
    __asm__ volatile(
        "push {r0-r5, r12, lr}\n\t"
        "mov r0, r1\n\t"
        "ldr r12, L_rec_out\n\t"
        "blx r12\n\t"
        "ldr r0, [sp, #0]\n\t"
        "ldr r1, [sp, #4]\n\t"

        "ldr r2, L_out_hits\n\t"
        "ldr r3, [r2]\n\t"
        "add r3, r3, #1\n\t"
        "str r3, [r2]\n\t"

        "pop {r0-r5, r12, lr}\n\t"
        "ldr r12, L_out_orig\n\t"
        "bx r12\n\t"

        ".balign 4\n\t"
        "L_out_hits: .word g_sync9_out_hits\n\t"
        "L_out_orig: .word 0x63d96a81\n\t"
        "L_rec_out:  .word r9_rec_out\n\t"
    );
}

static int do_apply(void *arg)
{
    volatile uint32_t *in_entry = (volatile uint32_t *)(uintptr_t)AED_IN_VTABLE_VA;
    volatile uint32_t *out_entry = (volatile uint32_t *)(uintptr_t)AED_OUT_VTABLE_VA;
    uint32_t cur_in = *in_entry;
    uint32_t cur_out = *out_entry;
    (void)arg;

    if (cur_in != AED_IN_ORIG_FN) {
        printk("aed_sync9: in vtable mismatch at %08x: got %08x\n",
               AED_IN_VTABLE_VA, cur_in);
        return -1;
    }
    if (cur_out != AED_OUT_ORIG_FN) {
        printk("aed_sync9: out vtable mismatch at %08x: got %08x\n",
               AED_OUT_VTABLE_VA, cur_out);
        return -1;
    }

    r9_cache_sync(AED_IN_VTABLE_VA, 4u);
    r9_cache_sync(AED_OUT_VTABLE_VA, 4u);
    *in_entry = ((uint32_t)(uintptr_t)hook_sync_in) & ~1u;
    *out_entry = ((uint32_t)(uintptr_t)hook_sync_out) & ~1u;
    r9_cache_sync(AED_IN_VTABLE_VA, 4u);
    r9_cache_sync(AED_OUT_VTABLE_VA, 4u);
    return 0;
}

int init_module(void)
{
    int ret;
    g_sync9_arm = 0u;
    g_sync9_in_hits = 0u;
    g_sync9_out_hits = 0u;
    g_cap_info[0] = 0u;
    ret = stop_machine(do_apply, 0, 0);
    printk("aed_sync9: apply=%d arm_va=%08x in_hits=%08x out_hits=%08x ring_in=%08x ring_out=%08x cap_info=%08x cap_param=%08x cap_q=%08x frame=%08x frame_max=%u\n",
           ret,
           (uint32_t)(uintptr_t)&g_sync9_arm,
           (uint32_t)(uintptr_t)&g_sync9_in_hits,
           (uint32_t)(uintptr_t)&g_sync9_out_hits,
           (uint32_t)(uintptr_t)g_ring_in,
           (uint32_t)(uintptr_t)g_ring_out,
           (uint32_t)(uintptr_t)g_cap_info,
           (uint32_t)(uintptr_t)g_cap_param,
           (uint32_t)(uintptr_t)g_cap_q,
           (uint32_t)(uintptr_t)g_frame_b0,
           (unsigned)MAX_FRAME_BYTES);
    return ret;
}

void cleanup_module(void)
{
    /* Intentionally no-op: do not rmmod after vtable installation. */
}
