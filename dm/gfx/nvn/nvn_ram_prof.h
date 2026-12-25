#pragma once
// Cross-layer RAM profiler telemetry (DM_NVN_RAM_CENSUS=1).
// Logs structured [RAM_CENSUS] lines inside mem_census and tracks optional
// periodic snapshots off the submit thread without impacting normal runs.
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nvn_ram_census_s {
    // Shaders, c1 constant buffer banks, and pipeline archives
    uint64_t c1_cnt;
    uint64_t c1_alloc_b;
    uint64_t c1_data_b;
    uint64_t shcache_n;
    uint64_t nvshader_n;
    uint64_t fnoff_n;
    uint64_t lib_n;
    uint64_t lib_b;
    uint64_t lib_slice_n;
    uint64_t lib_slice_b;
    uint64_t lib_map_n;
    uint64_t lib_map_b;
    uint64_t sh_lru_hydrated_n;
    uint64_t sh_lru_hydrated_b;
    uint64_t sh_lru_cap_b;
    uint64_t sh_lru_total_n;
    uint64_t sh_lru_evictions;
    uint64_t sh_lru_rehydrations;
    uint64_t arch_bundle_n;
    uint64_t arch_prewarm_n;
    uint64_t arch_dev_n;
    uint64_t arch_dev_disk_b;
    uint64_t arch_ix_n;

    // Memory pools, gmem_map, and vtouch
    uint64_t gmem_only_n;
    uint64_t gmem_only_b;
    uint64_t gmem_only_mc;
    uint64_t gmem_vbuf_b;
    uint64_t gmem_vtouch_b;
    uint64_t gmem_vtex_b;
    uint64_t gmem_empty_b;
    uint64_t vtouch_n;
    uint64_t vtouch_b;
    uint64_t pools_none_res_n;
    uint64_t pools_none_res_b;
    uint64_t pools_none_nr_n;
    uint64_t pools_none_nr_b;

    // NvPkg uploaded textures (double-held guest + Metal, interior/punched/volatile)
    uint64_t nvpkg_n;
    uint64_t nvpkg_guest_b;
    uint64_t nvpkg_mtl_b;
    uint64_t nvpkg_el_n;
    uint64_t nvpkg_int_b;
    uint64_t nvpkg_excl_b;
    uint64_t nvpkg_excl_mc;
    uint64_t nvpkg_vis_excl_b;
    uint64_t nvpkg_vis_mc;
    uint64_t nvpkg_cna_excl_b;
    uint64_t nvpkg_cna_mc;
    uint64_t nvpkg_punched_n;
    uint64_t nvpkg_punched_b;
    uint64_t nvpkg_volatile_n;
    uint64_t nvpkg_volatile_b;

    // Recycled RT heaps and GPU-only render targets
    uint64_t rh_n;
    uint64_t rh_b;
    uint64_t rh_volatile_b;
    uint64_t gpu_only_cna_n;
    uint64_t gpu_only_cna_mtl_b;
    uint64_t gpu_only_cna_guest_b;
    uint64_t gpu_only_cna_wired_b;
    uint64_t gpu_only_vis_n;
    uint64_t gpu_only_vis_mtl_b;
    uint64_t gpu_only_vis_guest_b;
    uint64_t gpu_only_virt_n;
    uint64_t gpu_only_virt_mtl_b;
    uint64_t gpu_only_virt_guest_b;

    // Memory pool finalization / dead pages
    uint64_t fin_calls;
    uint64_t fin_excl_b;
    uint64_t fin_still_dead_b;
    uint64_t fin_still_dead_mc;
} nvn_ram_census_t;

// Non-zero when DM_NVN_RAM_CENSUS > 0.
int nvn_ram_prof_enabled(void);

// Resident bytes in [lo, hi) measured via chunked mincore(2) aligned to host pages.
uint64_t nvn_ram_prof_mincore(uintptr_t lo, uintptr_t hi);

// Emit structured [RAM_CENSUS] log lines (VM summary, subsystem census, mincore, vm_files/vm_tags).
void nvn_ram_prof_emit(const char *why, const nvn_ram_census_t *c);

// Lightweight rate-limiter check (returns 1 at most once every ~30 s when DM_NVN_RAM_CENSUS=1).
int nvn_ram_prof_should_tick(uint64_t now_ns);

void nvn_ram_prof_note_finalize(uint64_t excl_bytes);
void nvn_ram_prof_finalize_stats(uint64_t *calls, uint64_t *excl_bytes);

#ifdef __cplusplus
}
#endif
