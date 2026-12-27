#import <Foundation/Foundation.h>
#include "nvn_ram_prof.h"
#include "../../host/dm.h"

#include <TargetConditionals.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#if TARGET_OS_OSX
#include <libproc.h>
#include <sys/resource.h>
#endif

#define RLOG(...) dm_log("[dm] [nvn-ram-prof] " __VA_ARGS__)

static _Atomic uint64_t g_fin_calls, g_fin_excl_b;
void nvn_ram_prof_note_finalize(uint64_t excl_bytes) {
    atomic_fetch_add_explicit(&g_fin_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_fin_excl_b, excl_bytes, memory_order_relaxed);
}
void nvn_ram_prof_finalize_stats(uint64_t *calls, uint64_t *excl_bytes) {
    if (calls) *calls = atomic_load_explicit(&g_fin_calls, memory_order_relaxed);
    if (excl_bytes) *excl_bytes = atomic_load_explicit(&g_fin_excl_b, memory_order_relaxed);
}

int nvn_ram_prof_enabled(void) {
    const char *e = getenv("DM_NVN_RAM_CENSUS");
    return e && atoi(e) > 0;
}

uint64_t nvn_ram_prof_mincore(uintptr_t lo, uintptr_t hi) {
    if (hi <= lo) return 0;
    uintptr_t pg = (uintptr_t)getpagesize();
    if (!pg) return 0;
    uintptr_t a = lo & ~(pg - 1);
    uintptr_t b = (hi + pg - 1) & ~(pg - 1);
    if (b <= a) return 0;
    uint64_t res = 0;
    char vec[4096];
    for (uintptr_t cur = a; cur < b; ) {
        size_t np = (size_t)((b - cur) / pg);
        if (np > sizeof vec) np = sizeof vec;
        if (mincore((void *)cur, np * pg, vec) == 0) {
            for (size_t i = 0; i < np; i++) {
                if (vec[i] & 1) res += pg;
            }
        }
        cur += np * pg;
    }
    return res;
}

int nvn_ram_prof_should_tick(uint64_t now_ns) {
    if (!nvn_ram_prof_enabled()) return 0;
    static _Atomic uint64_t last_ns;
    uint64_t prev = atomic_load_explicit(&last_ns, memory_order_relaxed);
    if (prev && now_ns >= prev && now_ns - prev < 30000000000ull) return 0;
    if (!atomic_compare_exchange_strong_explicit(&last_ns, &prev, now_ns, memory_order_acq_rel, memory_order_relaxed)) return 0;
    return 1;
}

static void ram_prof_vm_walk(double mib) {
#if TARGET_OS_OSX
    uint64_t bimg_v = 0, bimg_r = 0, bimg_d = 0;
    uint64_t pso_v = 0, pso_r = 0, pso_d = 0;
    uint64_t rom_v = 0, rom_r = 0, rom_d = 0;
    uint64_t oth_file_v = 0, oth_file_r = 0, oth_file_d = 0;
    uint64_t ioacc_v = 0, ioacc_r = 0, ioacc_d = 0;
    uint64_t iosurf_v = 0, iosurf_r = 0, iosurf_d = 0;
    uint64_t mal_v = 0, mal_r = 0, mal_d = 0;
    uint64_t unt_v = 0, unt_r = 0, unt_d = 0;

    vm_address_t a = 0;
    vm_size_t sz = 0;
    natural_t depth = 0;
    vm_size_t pg = vm_page_size;
    pid_t pid = getpid();

    for (;;) {
        vm_region_submap_info_data_64_t in;
        mach_msg_type_number_t cnt = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (vm_region_recurse_64(mach_task_self(), &a, &sz, &depth, (vm_region_recurse_info_t)&in, &cnt) != KERN_SUCCESS) break;
        if (in.is_submap) {
            if (in.user_tag == VM_MEMORY_SHARED_PMAP || in.user_tag == VM_MEMORY_UNSHARED_PMAP) {
                if (!sz || sz > UINT64_MAX - (uint64_t)a) break;
                a += sz;
                continue;
            }
            depth++;
            continue;
        }
        uint64_t r = (uint64_t)in.pages_resident * pg;
        uint64_t d = ((uint64_t)in.pages_dirtied + in.pages_swapped_out) * pg;
        if (in.external_pager) {
            char fn[PATH_MAX] = "";
            if (proc_regionfilename(pid, (uint64_t)a, fn, sizeof fn) > 0) {
                const char *base = strrchr(fn, '/');
                base = base ? base + 1 : fn;
                if (strstr(base, ".img") && strstr(base, "b-")) { bimg_v += sz; bimg_r += r; bimg_d += d; }
                else if (strstr(base, ".mtl4a")) { pso_v += sz; pso_r += r; pso_d += d; }
                else if (strcasestr(base, "romfs")) { rom_v += sz; rom_r += r; rom_d += d; }
                else { oth_file_v += sz; oth_file_r += r; oth_file_d += d; }
            } else {
                oth_file_v += sz; oth_file_r += r; oth_file_d += d;
            }
        } else if (in.user_tag == VM_MEMORY_IOACCELERATOR) {
            ioacc_v += sz; ioacc_r += r; ioacc_d += d;
        } else if (in.user_tag == VM_MEMORY_IOSURFACE) {
            iosurf_v += sz; iosurf_r += r; iosurf_d += d;
        } else if (in.user_tag >= VM_MEMORY_MALLOC && in.user_tag <= VM_MEMORY_MALLOC_MEDIUM) {
            mal_v += sz; mal_r += r; mal_d += d;
        } else if (in.user_tag == 0) {
            unt_v += sz; unt_r += r; unt_d += d;
        }
        if (!sz || sz > UINT64_MAX - (uint64_t)a) break;
        a += sz;
    }

    RLOG("[RAM_CENSUS] vm_files b_img(V=%.1f R=%.1f D=%.1f) mtl4a(V=%.1f R=%.1f D=%.1f) romfs(V=%.1f R=%.1f D=%.1f) oth(V=%.1f R=%.1f D=%.1f)",
         bimg_v / mib, bimg_r / mib, bimg_d / mib,
         pso_v / mib, pso_r / mib, pso_d / mib,
         rom_v / mib, rom_r / mib, rom_d / mib,
         oth_file_v / mib, oth_file_r / mib, oth_file_d / mib);
    RLOG("[RAM_CENSUS] vm_tags IOAccel(V=%.1f R=%.1f D=%.1f) IOSurf(V=%.1f R=%.1f D=%.1f) Malloc(V=%.1f R=%.1f D=%.1f) Untagged(V=%.1f R=%.1f D=%.1f)",
         ioacc_v / mib, ioacc_r / mib, ioacc_d / mib,
         iosurf_v / mib, iosurf_r / mib, iosurf_d / mib,
         mal_v / mib, mal_r / mib, mal_d / mib,
         unt_v / mib, unt_r / mib, unt_d / mib);
#else
    (void)mib;
#endif
}

void nvn_ram_prof_emit(const char *why, const nvn_ram_census_t *c) {
    if (!c) return;
    const double M = 1048576.0;
    task_vm_info_data_t vi = {0};
    mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
    int vi_ok = task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &vcnt) == KERN_SUCCESS;
    double peak_mib = -1.0;
#if TARGET_OS_OSX
    struct rusage_info_v4 ru = {0};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ru) == 0) {
        peak_mib = (double)ru.ri_lifetime_max_phys_footprint / M;
    }
#endif
    RLOG("[RAM_CENSUS] summary why=%s phys_footprint=%.1f internal=%.1f compressed=%.1f external=%.1f peak=%.1f",
         why ? why : "?",
         vi_ok ? (double)vi.phys_footprint / M : -1.0,
         vi_ok ? (double)vi.internal / M : -1.0,
         vi_ok ? (double)vi.compressed / M : -1.0,
         vi_ok ? (double)vi.external / M : -1.0,
         peak_mib);

    RLOG("[RAM_CENSUS] shaders c1_cnt=%llu c1_alloc=%.1f c1_data=%.1f shcache=%llu nvshader=%llu fnoff=%llu lib_cum=%llu(%.1fMB) slice_cum=%llu(%.1fMB) map=%llu(%.1fMB) lru_live=%llu(%.1fMB/cap=%.0fMB) lru_tot=%llu evict=%llu rehyd=%llu arch_bundle=%llu arch_prewarm=%llu arch_dev=%llu(%.1fMB) arch_ix=%llu",
         (unsigned long long)c->c1_cnt, c->c1_alloc_b / M, c->c1_data_b / M,
         (unsigned long long)c->shcache_n, (unsigned long long)c->nvshader_n, (unsigned long long)c->fnoff_n,
         (unsigned long long)c->lib_n, c->lib_b / M,
         (unsigned long long)c->lib_slice_n, c->lib_slice_b / M,
         (unsigned long long)c->lib_map_n, c->lib_map_b / M,
         (unsigned long long)c->sh_lru_hydrated_n, c->sh_lru_hydrated_b / M, c->sh_lru_cap_b / M,
         (unsigned long long)c->sh_lru_total_n,
         (unsigned long long)c->sh_lru_evictions,
         (unsigned long long)c->sh_lru_rehydrations,
         (unsigned long long)c->arch_bundle_n, (unsigned long long)c->arch_prewarm_n,
         (unsigned long long)c->arch_dev_n, c->arch_dev_disk_b / M,
         (unsigned long long)c->arch_ix_n);

    RLOG("[RAM_CENSUS] pools gmem_only=%llu(%.1fMB, mc=%.1fMB) vbuf=%.1f vtouch_gm=%.1f part_vtex=%.1f no_vtex=%.1f | vtouch=%llu(%.1fMB) | none_res=%llu(%.1fMB) none_nr=%llu(%.1fMB)",
         (unsigned long long)c->gmem_only_n, c->gmem_only_b / M, c->gmem_only_mc / M,
         c->gmem_vbuf_b / M, c->gmem_vtouch_b / M, c->gmem_vtex_b / M, c->gmem_empty_b / M,
         (unsigned long long)c->vtouch_n, c->vtouch_b / M,
         (unsigned long long)c->pools_none_res_n, c->pools_none_res_b / M,
         (unsigned long long)c->pools_none_nr_n, c->pools_none_nr_b / M);

    RLOG("[RAM_CENSUS] nvpkg total=%llu(guest=%.1fMB, mtl=%.1fMB) el=%llu int=%.1f excl=%.1f(mc=%.1fMB) vis=%.1f(mc=%.1fMB) cna=%.1f(mc=%.1fMB) punched=%llu(%.1fMB) volatile=%llu(%.1fMB)",
         (unsigned long long)c->nvpkg_n, c->nvpkg_guest_b / M, c->nvpkg_mtl_b / M,
         (unsigned long long)c->nvpkg_el_n, c->nvpkg_int_b / M,
         c->nvpkg_excl_b / M, c->nvpkg_excl_mc / M,
         c->nvpkg_vis_excl_b / M, c->nvpkg_vis_mc / M,
         c->nvpkg_cna_excl_b / M, c->nvpkg_cna_mc / M,
         (unsigned long long)c->nvpkg_punched_n, c->nvpkg_punched_b / M,
         (unsigned long long)c->nvpkg_volatile_n, c->nvpkg_volatile_b / M);

    RLOG("[RAM_CENSUS] rt_rh rh=%llu(%.1fMB, volatile=%.1fMB) | go_cna=%llu(mtl=%.1fMB, guest=%.1fMB, wired=%.1fMB) go_vis=%llu(mtl=%.1fMB, guest=%.1fMB) go_virt=%llu(mtl=%.1fMB, guest=%.1fMB)",
         (unsigned long long)c->rh_n, c->rh_b / M, c->rh_volatile_b / M,
         (unsigned long long)c->gpu_only_cna_n, c->gpu_only_cna_mtl_b / M, c->gpu_only_cna_guest_b / M, c->gpu_only_cna_wired_b / M,
         (unsigned long long)c->gpu_only_vis_n, c->gpu_only_vis_mtl_b / M, c->gpu_only_vis_guest_b / M,
         (unsigned long long)c->gpu_only_virt_n, c->gpu_only_virt_mtl_b / M, c->gpu_only_virt_guest_b / M);

    RLOG("[RAM_CENSUS] finalize calls=%llu excl=%.1f still_dead=%.1f(mc=%.1fMB)",
         (unsigned long long)c->fin_calls, c->fin_excl_b / M, c->fin_still_dead_b / M, c->fin_still_dead_mc / M);

    ram_prof_vm_walk(M);
}
