// Pre-spawned resurrection worker for PG_PUNCHED guest texture pages.
// Fault handler path (nvn_resurrect_from_fault) is strictly async-signal-safe:
// pre-allocated 64-slot table + atomic CAS + Mach semaphore_signal/semaphore_wait.
#include "nvn_resurrect.h"
#include "nvn_dirty.h"
#include "nvn_pkg_residency.h"
#include "../tex/nvn_deswizzle.h"
#include "../../host/dm.h"
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum { RESURRECT_SLOTS = 64 };
enum { RSLOT_FREE = 0, RSLOT_FILLING = 1, RSLOT_PENDING = 2, RSLOT_WORKING = 3, RSLOT_DONE = 4 };

typedef struct {
    _Atomic uint32_t status;
    uintptr_t page_addr;
    int is_write;
    int result;
    semaphore_t done_sem;
} resurrect_slot_t;

static resurrect_slot_t g_slots[RESURRECT_SLOTS];
static semaphore_t g_work_sem;
static _Atomic uint32_t g_rr;
static _Atomic int g_started;
static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static mach_timebase_info_data_t g_tb;

static _Atomic uint64_t g_res_count, g_res_reads, g_res_writes, g_res_ticks;

__attribute__((weak)) void crash_thread_init(void) {}
__attribute__((weak)) int nvn_mtl_readback_tex_sync(CFTypeRef tex_cf, uint64_t up_gen, unsigned level, unsigned layer,
                                                    uint32_t w, uint32_t h, uint32_t slices, size_t pitch,
                                                    uint32_t rows, uint32_t bh, uint8_t *dst_lin, size_t dst_bytes) {
    (void)tex_cf; (void)up_gen; (void)level; (void)layer; (void)w; (void)h;
    (void)slices; (void)pitch; (void)rows; (void)bh; (void)dst_lin; (void)dst_bytes;
    return -1;
}

static int write_all_pwrite(int fd, const uint8_t *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, buf + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int resurrect_one_page(uintptr_t page_addr, int is_write) {
    size_t pg = (size_t)getpagesize();
    int want_prot = is_write ? (PROT_READ | PROT_WRITE) : PROT_READ;
    nvn_pkg_res_t *res = nvn_pkg_res_find_and_retain(page_addr);
    if (!res) {
        // Pool/texture was concurrently finalized; restore access without GPU readback.
        return mprotect((void *)page_addr, pg, want_prot) == 0 ? 0 : -1;
    }
    if (!nvn_pkg_res_try_begin_resurrect(res)) {
        nvn_pkg_res_release(res);
        return mprotect((void *)page_addr, pg, want_prot) == 0 ? 0 : -1;
    }

    int rc = -1;
    CFTypeRef tex_cf = res->tex_cf;
    const nvn_pkg_res_meta_t *meta = (const nvn_pkg_res_meta_t *)res->tex_meta;
    uintptr_t pkg_base = res->pkg_base;
    size_t pkg_size = res->pkg_size;
    uint64_t up_gen = res->up_gen;

    if (!tex_cf || !meta || !pkg_size || page_addr < pkg_base || page_addr + pg > pkg_base + pkg_size) {
        nvn_pkg_res_abort_resurrect(res);
        nvn_pkg_res_release(res);
        return -1;
    }

    uint8_t *swz = calloc(1, pkg_size);
    if (!swz) {
        nvn_pkg_res_abort_resurrect(res);
        nvn_pkg_res_release(res);
        return -1;
    }

    size_t off_lo = (size_t)(page_addr - pkg_base);
    size_t off_hi = off_lo + pg;
    unsigned levels = meta->d.levels ? meta->d.levels : 1u;
    unsigned layers = meta->L.layers ? meta->L.layers : 1u;
    int is3d = meta->d.target == 2;
    int one_d = meta->d.target == 0 || meta->d.target == 3;
    int bw_px = 1, bh_px = 1;
    nvn_fmt_bpb(meta->d.format, &bw_px, &bh_px);

    int rb_ok = 1;
    for (unsigned layer = 0; layer < layers && rb_ok; layer++) {
        for (unsigned level = 0; level < levels && rb_ok; level++) {
            uint32_t row_bytes = 0, rows = 0, slices = 0, bpb = 0;
            uint64_t base = 0;
            unsigned th = 0, td = 0;
            if (nvn_deswizzle_geom(&meta->d, level, layer, &row_bytes, &rows, &slices, &base, &th, &td, &bpb)) {
                rb_ok = 0;
                break;
            }
            uint32_t lb = nvn_tex_level_gobs(&meta->d, level) * 64u;
            if (lb < row_bytes) lb = row_bytes;
            uint32_t bh = 1u << th, bd = 1u << td;
            uint64_t block = 512ull * bh * bd;
            uint64_t gobs_x = (lb + 63u) >> 6;
            uint64_t blocks_y = ((uint64_t)rows + 8u * bh - 1u) >> (3 + th);
            uint64_t blocks_z = ((uint64_t)slices + bd - 1u) >> td;
            uint64_t swz_bytes = gobs_x * blocks_y * blocks_z * block;
            if (base >= off_hi || base + swz_bytes <= off_lo) continue;

            uint32_t w = level < 32 && (meta->d.width >> level) ? (meta->d.width >> level) : 1u;
            uint32_t h = one_d ? 1u : (level < 32 && (meta->d.height >> level) ? (meta->d.height >> level) : 1u);
            size_t pitch = row_bytes;
            size_t lin_bytes = (size_t)slices * rows * pitch;
            uint8_t *lin = malloc(lin_bytes ? lin_bytes : 16);
            if (!lin) { rb_ok = 0; break; }
            if (nvn_mtl_readback_tex_sync(tex_cf, up_gen, level, is3d ? 0 : layer,
                                          w, h, slices, pitch, rows, (uint32_t)bh_px, lin, lin_bytes) != 0) {
                free(lin);
                rb_ok = 0;
                break;
            }
            if (nvn_swizzle(&meta->d, level, layer, lin, pitch, swz) != 0) {
                free(lin);
                rb_ok = 0;
                break;
            }
            free(lin);
        }
    }

    if (rb_ok) {
        int fd = -1;
        off_t foff = 0;
        if (dm_guest_file_backing(page_addr, &fd, &foff)) {
            if (write_all_pwrite(fd, swz + off_lo, pg, foff) == 0 &&
                mprotect((void *)page_addr, pg, want_prot) == 0) {
                rc = 0;
            }
        } else {
            void *stage = mmap(NULL, pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (stage != MAP_FAILED) {
                memcpy(stage, swz + off_lo, pg);
                if (mprotect(stage, pg, want_prot) == 0) {
                    mach_vm_address_t dst = (mach_vm_address_t)page_addr;
                    vm_prot_t cur_prot = 0, max_prot = 0;
                    kern_return_t kr = mach_vm_remap(mach_task_self(), &dst, pg, 0,
                                                     VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE,
                                                     mach_task_self(), (mach_vm_address_t)stage,
                                                     FALSE, &cur_prot, &max_prot, VM_INHERIT_DEFAULT);
                    if (kr == KERN_SUCCESS) rc = 0;
                    else LOG("[RED] nvn_resurrect: mach_vm_remap(%p) failed kr=%d", (void *)page_addr, kr);
                }
                munmap(stage, pg);
            }
        }
    }

    free(swz);
    if (rc == 0) {
        nvn_pkg_res_commit_resurrect_page(res);
    } else {
        nvn_pkg_res_abort_resurrect(res);
    }
    nvn_pkg_res_release(res);
    return rc;
}

static void *nvn_resurrect_worker(void *arg) {
    (void)arg;
    pthread_setname_np("dm-nvn-resurrect");
    crash_thread_init();
    for (;;) {
        kern_return_t kr = semaphore_wait(g_work_sem);
        if (kr == KERN_ABORTED) continue;
        if (kr != KERN_SUCCESS) break;

        int picked = -1;
        for (int spin = 0; spin < 64 && picked < 0; spin++) {
            for (int i = 0; i < RESURRECT_SLOTS; i++) {
                uint32_t expect = RSLOT_PENDING;
                if (atomic_compare_exchange_strong_explicit(&g_slots[i].status, &expect, RSLOT_WORKING,
                                                            memory_order_acq_rel, memory_order_relaxed)) {
                    picked = i;
                    break;
                }
            }
            if (picked < 0) sched_yield();
        }
        if (picked < 0) continue;

        uint64_t t0 = mach_absolute_time();
        uintptr_t pg_addr = g_slots[picked].page_addr;
        int is_write = g_slots[picked].is_write;
        int res = resurrect_one_page(pg_addr, is_write);
        uint64_t dt = mach_absolute_time() - t0;

        atomic_fetch_add_explicit(&g_res_count, 1, memory_order_relaxed);
        if (is_write) atomic_fetch_add_explicit(&g_res_writes, 1, memory_order_relaxed);
        else atomic_fetch_add_explicit(&g_res_reads, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_res_ticks, dt, memory_order_relaxed);

        g_slots[picked].result = res;
        atomic_store_explicit(&g_slots[picked].status, RSLOT_DONE, memory_order_release);
        semaphore_signal(g_slots[picked].done_sem);
    }
    return NULL;
}

static void init_worker_once(void) {
    mach_timebase_info(&g_tb);
    if (semaphore_create(mach_task_self(), &g_work_sem, SYNC_POLICY_FIFO, 0) != KERN_SUCCESS) {
        die("nvn_resurrect: semaphore_create work failed");
    }
    for (int i = 0; i < RESURRECT_SLOTS; i++) {
        atomic_init(&g_slots[i].status, RSLOT_FREE);
        if (semaphore_create(mach_task_self(), &g_slots[i].done_sem, SYNC_POLICY_FIFO, 0) != KERN_SUCCESS) {
            die("nvn_resurrect: semaphore_create slot failed");
        }
    }
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &attr, nvn_resurrect_worker, NULL) != 0) {
        die("nvn_resurrect: pthread_create failed");
    }
    pthread_attr_destroy(&attr);
    atomic_store_explicit(&g_started, 1, memory_order_release);
}

void nvn_resurrect_ensure_started(void) {
    pthread_once(&g_init_once, init_worker_once);
}

int nvn_resurrect_from_fault(uintptr_t page_addr, int is_write) {
    if (!atomic_load_explicit(&g_started, memory_order_acquire)) return -1;
    int idx = -1;
    for (;;) {
        uint32_t start = atomic_fetch_add_explicit(&g_rr, 1, memory_order_relaxed);
        for (uint32_t k = 0; k < RESURRECT_SLOTS; k++) {
            uint32_t i = (start + k) & (RESURRECT_SLOTS - 1);
            uint32_t expect = RSLOT_FREE;
            if (atomic_compare_exchange_strong_explicit(&g_slots[i].status, &expect, RSLOT_FILLING,
                                                        memory_order_acq_rel, memory_order_relaxed)) {
                idx = (int)i;
                break;
            }
        }
        if (idx >= 0) break;
        sched_yield();
    }
    g_slots[idx].page_addr = page_addr;
    g_slots[idx].is_write = is_write;
    g_slots[idx].result = -1;
    atomic_store_explicit(&g_slots[idx].status, RSLOT_PENDING, memory_order_release);
    semaphore_signal(g_work_sem);
    for (;;) {
        kern_return_t kr = semaphore_wait(g_slots[idx].done_sem);
        if (kr == KERN_SUCCESS) break;
        if (kr != KERN_ABORTED) {
            atomic_store_explicit(&g_slots[idx].status, RSLOT_FREE, memory_order_release);
            return -1;
        }
    }
    int res = g_slots[idx].result;
    atomic_store_explicit(&g_slots[idx].status, RSLOT_FREE, memory_order_release);
    return res;
}

void nvn_resurrect_stats(uint64_t *count, uint64_t *read_faults, uint64_t *write_faults, uint64_t *ns_total) {
    if (count) *count = atomic_load_explicit(&g_res_count, memory_order_relaxed);
    if (read_faults) *read_faults = atomic_load_explicit(&g_res_reads, memory_order_relaxed);
    if (write_faults) *write_faults = atomic_load_explicit(&g_res_writes, memory_order_relaxed);
    if (ns_total) {
        uint64_t ticks = atomic_load_explicit(&g_res_ticks, memory_order_relaxed);
        *ns_total = g_tb.denom ? ticks * g_tb.numer / g_tb.denom : 0;
    }
}

static int punch_and_start(uintptr_t lo, size_t len) {
    nvn_resurrect_ensure_started();
    return dm_guest_reclaim_punch(lo, len);
}

__attribute__((constructor)) static void resurrect_hooks_reg(void) {
    nvn_dirty_set_resurrect_hooks(nvn_resurrect_from_fault, punch_and_start);
}
