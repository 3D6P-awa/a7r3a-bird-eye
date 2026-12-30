#!/usr/bin/env python3
"""Generate r9_rearm.c and r9_read.c from a fresh aed_sync9 dmesg address line.

Only addresses are taken from dmesg. The reader copies aed_sync9 static buffers
into small kmalloc chunks and exposes their physical addresses; userspace reads
the actual metadata/frame data through /dev/mem.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
DEFAULT_DMESG = D.parent / "r9_sync_dmesg.txt"

RE_LINE = re.compile(
    r"aed_sync9: apply=(-?\d+)\s+arm_va=([0-9a-f]+)\s+in_hits=([0-9a-f]+)\s+"
    r"out_hits=([0-9a-f]+)\s+ring_in=([0-9a-f]+)\s+ring_out=([0-9a-f]+)\s+"
    r"cap_info=([0-9a-f]+)\s+cap_param=([0-9a-f]+)\s+cap_q=([0-9a-f]+)\s+"
    r"frame=([0-9a-f]+)\s+frame_max=(\d+)"
)

REARM_TEMPLATE = r'''/* generated from fresh dmesg; rearm aed_sync9 and reset the one-shot latch */
#include <stdint.h>
extern int printk(const char *fmt, ...);
#define ARM_VA      0x{arm:08x}u
#define CAP_INFO_VA 0x{cap_info:08x}u

int init_module(void)
{{
    volatile uint32_t *arm = (volatile uint32_t *)(uintptr_t)ARM_VA;
    volatile uint32_t *ci = (volatile uint32_t *)(uintptr_t)CAP_INFO_VA;
    uint32_t i;
    for (i = 0u; i < 8u; i++)
        ci[i] = (i == 1u || i == 2u) ? 0xffffffffu : 0u;
    *arm = 1u;
    printk("r9_rearm: arm=%u cap=%u\n", *arm, ci[0]);
    return -1;
}}
void cleanup_module(void) {{}}
'''

READ_TEMPLATE = r'''/* generated from fresh dmesg; copies aed_sync9 buffers to kmalloc chunks */
#include <stdint.h>
extern int printk(const char *fmt, ...);
extern unsigned long kallsyms_lookup_name(const char *name);

#define DMAP_BASE    0x60000000u
#define CAP_INFO_VA  0x{cap_info:08x}u
#define CAP_PARAM_VA 0x{cap_param:08x}u
#define CAP_Q_VA     0x{cap_q:08x}u
#define RING_IN_VA   0x{ring_in:08x}u
#define RING_OUT_VA  0x{ring_out:08x}u
#define FRAME_VA     0x{frame:08x}u
#define META_WORDS   1314u
#define META_BYTES   (META_WORDS * 4u)
#define FRAME_CHUNK  32768u
#define FRAME_CHUNKS 5u

typedef void *(*kmfn_t)(unsigned long, unsigned int);
typedef void (*kffn_t)(const void *);
static void *g_keep[16];
static uint32_t g_nkeep = 0u;
static kffn_t g_free;

static void r9_copy_bytes(volatile uint8_t *dst, const volatile uint8_t *src, uint32_t len)
{{
    uint32_t i;
    for (i = 0u; i < len; i++)
        dst[i] = src[i];
}}

static void r9_copy_words(volatile uint32_t *dst, const volatile uint32_t *src, uint32_t n)
{{
    uint32_t i;
    for (i = 0u; i < n; i++)
        dst[i] = src[i];
}}

int init_module(void)
{{
    kmfn_t km = (kmfn_t)kallsyms_lookup_name("__kmalloc");
    uint32_t *m;
    uint32_t i;

    g_free = (kffn_t)kallsyms_lookup_name("kfree");
    if (!km) {{
        printk("r9read: no __kmalloc\n");
        return -1;
    }}

    m = (uint32_t *)km(8192u, 0xd0u);
    if (!m) {{
        printk("r9read: kmalloc meta failed\n");
        return -1;
    }}
    g_keep[g_nkeep++] = (void *)m;
    r9_copy_words(m + 0u,    (const volatile uint32_t *)(uintptr_t)CAP_INFO_VA, 8u);
    r9_copy_words(m + 8u,    (const volatile uint32_t *)(uintptr_t)CAP_PARAM_VA, 14u);
    r9_copy_words(m + 22u,   (const volatile uint32_t *)(uintptr_t)CAP_Q_VA, 12u);
    r9_copy_words(m + 34u,   (const volatile uint32_t *)(uintptr_t)RING_IN_VA, 640u);
    r9_copy_words(m + 674u,  (const volatile uint32_t *)(uintptr_t)RING_OUT_VA, 640u);
    printk("r9read: meta idx=0 pa=%08x len=%u\n",
           (uint32_t)((uintptr_t)m - DMAP_BASE), META_BYTES);

    for (i = 0u; i < FRAME_CHUNKS; i++) {{
        uint32_t off = i * FRAME_CHUNK;
        uint32_t len = {frame_max}u - off;
        uint8_t *b;
        if (len > FRAME_CHUNK)
            len = FRAME_CHUNK;
        b = (uint8_t *)km(len, 0xd0u);
        if (!b) {{
            printk("r9read: kmalloc frame idx=%u failed\n", i);
            return -1;
        }}
        g_keep[g_nkeep++] = (void *)b;
        r9_copy_bytes(b, (const volatile uint8_t *)(uintptr_t)(FRAME_VA + off), len);
        printk("r9read: frame idx=%u pa=%08x len=%u off=%u\n",
               i, (uint32_t)((uintptr_t)b - DMAP_BASE), len, off);
    }}
    return 0;
}}

void cleanup_module(void)
{{
    uint32_t i;
    if (g_free)
        for (i = 0u; i < g_nkeep; i++)
            g_free(g_keep[i]);
    g_nkeep = 0u;
}}
'''


def main() -> int:
    dmesg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DMESG
    text = dmesg_path.read_text(encoding="utf-8", errors="ignore")
    m = RE_LINE.search(text)
    if not m:
        raise SystemExit(f"aed_sync9 address line not found in {dmesg_path}")
    names = ["apply", "arm", "in_hits", "out_hits", "ring_in", "ring_out",
             "cap_info", "cap_param", "cap_q", "frame", "frame_max"]
    vals = dict(zip(names, m.groups()))
    for k in names:
        vals[k] = int(vals[k], 16) if k not in ("apply", "frame_max") else int(vals[k])
    if vals["apply"] != 0:
        raise SystemExit(f"aed_sync9 apply failed: {vals['apply']}")
    print("parsed:", vals)

    (D / "r9_rearm.c").write_text(REARM_TEMPLATE.format(**vals), encoding="utf-8")
    (D / "r9_read.c").write_text(READ_TEMPLATE.format(**vals), encoding="utf-8")
    modinfo = (D / "meta_aed_sync9.S").read_text(encoding="utf-8")
    for name in ("r9_rearm", "r9_read"):
        s = modinfo.replace("aed_sync9", name)
        (D / f"meta_{name}.S").write_text(s, encoding="utf-8")
    print("wrote r9_rearm.c, r9_read.c and meta_r9_*.S")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
