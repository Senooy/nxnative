// Metal 4 Runtime Integration for the Pure-C Submission Render Graph (dm/gfx/nvn/nvn_rg.c).
// Included by dm/gfx/nvn/nvn_mtl.m after lookahead / hoist / preattach helpers so it shares
// static replay state and stays 100% compatible with direct-include GPU unit tests and iOS builds.

static nvn_rg_t g_srg;
static nvn_rg_stats_t g_srg_stats;
static int g_srg_inited;
static int g_srg_alias_dirty = 1;
static int32_t g_srg_cur_pass_node = NVN_RG_NODE_NONE;
static int32_t g_srg_split_resume_node = NVN_RG_NODE_NONE;
static const uint8_t *g_srg_rph_p1_op;
static int32_t g_srg_rph_p2_node = NVN_RG_NODE_NONE;
static int g_srg_cur_pass_mid;
static int32_t g_srg_cur_comp_node = NVN_RG_NODE_NONE;
static uint32_t g_srg_pass_draw_ord;

// Forward batch reuse across consecutive NQ_COMMANDS already ingested through g_rest,
// eliminating O(S^2) re-walks when games queue many command buffers per frame.
static const uint8_t *g_srg_cmds[18];
static int g_srg_ncmds;
static int g_srg_next_cmd;
static uint64_t g_srg_built_queue;
static uint64_t g_srg_built_reg_gen;
static uint64_t g_srg_built_ser_gen;
static uint64_t g_srg_built_prog_gen, g_srg_built_pool_gen, g_srg_built_sp_gen, g_srg_built_buftex_gen;
static uint64_t g_srg_built_frame;
static int g_srg_built_global_aliases;

// Negative membership filter for the queued suffix. A collision simply
// forces a new walk. Unresolved/bindless reads and lost journal entries
// cannot prove that a new registration is unrelated.
static uint64_t g_srg_batch_tids[64];
static int srg_batch_reg_current(uint64_t reg_g) {
    if (reg_g == g_srg_built_reg_gen) return 1;
    if (reg_g - g_srg_built_reg_gen > REG_LOG) return 0;
    for (uint32_t i = 0; i < g_srg.n_nodes; ++i)
        if (g_srg.nodes[i].flags & (NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE)) return 0;
    for (uint64_t g = g_srg_built_reg_gen; g != reg_g;) {
        int tid, kind;
        if (!reg_read(++g, &tid, &kind) || kind == REG_POOL || tid < 0) return 0;
        if (!kind && (g_srg_batch_tids[(tid >> 6) & 63] & (1ull << (tid & 63)))) return 0;
    }
    g_srg_built_reg_gen = reg_g;
    return 1;
}

// Serial ownership, descriptor registration, sparse mappings and pool topology
// change independently. Never infer identity from the number of live pools.
static uint64_t g_srg_meta_sp_gen = UINT64_MAX;
static struct srg_buf_topology {
    uint64_t pool, sparse, buftex_gen;
    unsigned big, chunked, rows, overlapping, buftex, aliases;
} g_srg_buf_topology;
static uint64_t g_srg_cur_ser_gen;
static uint64_t g_srg_changed[4096];
static inline int srg_serial_current(uint64_t serial, uint64_t stamp, int volatile_heap) {
    return stamp == g_srg_cur_ser_gen || (!volatile_heap && stamp >= g_srg_changed[serial & 4095]);
}
static int      g_srg_meta_aliases = -1;
static uint32_t g_srg_sp_mgen = 1;
static uint32_t g_srg_buf_meta_gen = 1;

static struct { uint64_t ser, gen; __weak NvProg *program; } g_srg_prog_cache[1024];
static struct {
    uint32_t sp_mgen;
    uint64_t res_epoch;
    uint64_t ser_g;
    int32_t  tid;
    int32_t  res_id;
    uint8_t  ok;
    uint8_t  alias_vol;
    nvn_rg_res_t r;
} g_srg_tid_cache[8192];
static struct {
    uint32_t sp_mgen;
    uint64_t res_epoch;
    uint64_t ser, ser_g;
    uint32_t lv, sl, nl, fmt;
    uint8_t  dp, ov_ok, alias_vol;
    int32_t  res_id;
    nvn_rg_res_t r;
} g_srg_tex_cache[1024];
static struct {
    uint32_t bmgen;
    uint64_t res_epoch;
    uint64_t lo, hi;
    uint8_t  is_sparse, is_aliased;
    int32_t  res_id;
} g_srg_buf_cache[1024];
static struct {
    uint32_t bmgen;
    uint64_t res_epoch;
    uint64_t page, pool_gen, lo, hi;
    int32_t  res_id;
    uint8_t  is_sparse, is_aliased;
} g_srg_buf_page_cache[4096];
// Only registrations of this texture ID can invalidate the saved guest
// descriptor. The journal includes removals even when tid_ser stays the
// same. A racing writer or a wrapped journal invalidates the cache in full.
static uint64_t g_srg_reg_seen;
static void srg_sync_registrations(uint64_t reg_g) {
    int known = reg_g - g_srg_reg_seen <= REG_LOG;
    for (uint64_t g = g_srg_reg_seen; known && g != reg_g;) {
        int tid, kind;
        known = reg_read(++g, &tid, &kind) && kind != REG_POOL;
        if (known && !kind && tid >= 0) g_srg_tid_cache[(unsigned)tid & 8191u].ok = 0;
    }
    if (!known && ++g_srg_sp_mgen == 0) {
        memset(g_srg_tid_cache, 0, sizeof g_srg_tid_cache);
        memset(g_srg_tex_cache, 0, sizeof g_srg_tex_cache);
        g_srg_sp_mgen = 1;
    }
    g_srg_reg_seen = reg_g;
}

static void srg_refresh_meta_gens(uint64_t ser_g, uint64_t sp_g, uint64_t pool_g, int global_aliases) {
    // A replacement may turn an ordinary texture into an alias even if its
    // TID and serial stay fixed. A lost note expires every descriptor.
    int known = ser_g - g_srg_cur_ser_gen <= SER_LOG;
    for (uint64_t g = g_srg_cur_ser_gen; known && g != ser_g;) {
        uint64_t serial;
        known = own_note_at(++g, &serial);
        if (known && serial) g_srg_changed[serial & 4095] = g;
    }
    g_srg_cur_ser_gen = ser_g;
    if (!known || sp_g != g_srg_meta_sp_gen || global_aliases != g_srg_meta_aliases
        || pool_g != g_srg_buf_topology.pool) {
        g_srg_meta_sp_gen = sp_g;
        g_srg_meta_aliases = global_aliases;
        if (++g_srg_sp_mgen == 0u) {
            memset(g_srg_tid_cache, 0, sizeof g_srg_tid_cache);
            memset(g_srg_tex_cache, 0, sizeof g_srg_tex_cache);
            g_srg_sp_mgen = 1u;
        }
    }
    struct srg_buf_topology topology = {
        pool_g, sp_g, atomic_load_explicit(&g_buftex_gen, memory_order_acquire),
        atomic_load_explicit(&g_big_n, memory_order_relaxed),
        atomic_load_explicit(&g_big_chunked_n, memory_order_relaxed),
        atomic_load_explicit(&g_rows_alias_n, memory_order_relaxed),
        atomic_load_explicit(&g_pool_overlap_n, memory_order_relaxed),
        atomic_load_explicit(&g_buftex_n, memory_order_relaxed), (unsigned)global_aliases
    };
    if (memcmp(&topology, &g_srg_buf_topology, sizeof topology)) {
        g_srg_buf_topology = topology;
        if (++g_srg_buf_meta_gen == 0u) {
            memset(g_srg_buf_cache, 0, sizeof g_srg_buf_cache);
            memset(g_srg_buf_page_cache, 0, sizeof g_srg_buf_page_cache);
            g_srg_buf_meta_gen = 1u;
        }
    }
}

// Coalescing dirty-range append for whole-submission ingestion: merges overlapping or <= 4 KB
// adjacent ranges so sequential ring-buffer OP_UPDATE_UB bursts stay compact instead of tripping dirty_all.
static inline void srg_dirty_add(sd_scan_st *st, uint64_t addr, uint64_t size) {
    if (!size || st->dirty_all) return;
    if (size > UINT64_MAX - addr) { st->dirty_all = 1; return; }
    uint64_t lo = addr, hi = addr + size;
    for (int i = 0; i < st->ndirty; i++) {
        uint64_t dlo = st->dirty_lo[i], dhi = st->dirty_hi[i];
        uint64_t ext_hi = dhi <= UINT64_MAX - 4096ull ? dhi + 4096ull : UINT64_MAX;
        uint64_t ext_lo = dlo >= 4096ull ? dlo - 4096ull : 0ull;
        if (lo <= ext_hi && hi >= ext_lo) {
            if (lo < dlo) st->dirty_lo[i] = lo;
            if (hi > dhi) st->dirty_hi[i] = hi;
            return;
        }
    }
    if (st->ndirty >= 16) { st->dirty_all = 1; return; }
    st->dirty_lo[st->ndirty] = lo;
    st->dirty_hi[st->ndirty] = hi;
    st->ndirty++;
}

// Tile-aligned dirty-rect tracker for fb_pool_depth (bindless depth pool snapshots),
// mirroring g_fbc[i].r[] for slot-based depth sampling.
static struct {
    int valid, dfull, nr;
    const void *src, *heap;
    uint64_t sp_gen;
    uint32_t r[16][4];
} g_fb_pool_rect;

static int srg_on(void) {
    static int v = -1;
    if (__builtin_expect(v < 0, 0)) {
        v = sw_mode("DM_NVN_RG", 1);
        if (v != 1) MLOG("DM_NVN_RG=%s: submission render graph %s",
                         getenv("DM_NVN_RG") ?: "0", v ? "alternates with DM_AB" : "off (legacy per-pass scans)");
    }
    return sw_on(v);
}

static int srg_alias_on(void) {
    static int v = -1;
    if (__builtin_expect(v < 0, 0)) {
        v = sw_mode("DM_NVN_RG_ALIAS", 1);
        if (v != 1) MLOG("DM_NVN_RG_ALIAS=%s: exact ResourceAlias narrowing %s",
                         getenv("DM_NVN_RG_ALIAS") ?: "0", v ? "alternates with DM_AB" : "off");
    }
    return srg_on() && sw_on(v);
}

static int srg_pool_depth_on(void) {
    static int v = -1;
    if (__builtin_expect(v < 0, 0)) {
        v = sw_mode("DM_NVN_RG_POOL_DEPTH", 1);
        if (v != 1) MLOG("DM_NVN_RG_POOL_DEPTH=%s: pool-depth tail elision & dirty-rect blits %s",
                         getenv("DM_NVN_RG_POOL_DEPTH") ?: "0", v ? "alternates with DM_AB" : "off");
    }
    return srg_on() && sw_on(v);
}

void mtl_rg_stats(nvn_rg_stats_t *out) {
    if (out) *out = g_srg_stats;
}

void mtl_rg_stats_reset(void) {
    memset(&g_srg_stats, 0, sizeof g_srg_stats);
    g_srg_ncmds = 0;
    g_srg_next_cmd = 0;
}

static void srg_end_sub(void) {
    g_srg_cur_pass_node = NVN_RG_NODE_NONE;
    g_srg_split_resume_node = NVN_RG_NODE_NONE;
    g_srg_rph_p1_op = NULL;
    g_srg_rph_p2_node = NVN_RG_NODE_NONE;
    g_srg_cur_pass_mid = 0;
    g_srg_cur_comp_node = NVN_RG_NODE_NONE;
    g_srg_pass_draw_ord = 0;
}

static void srg_reset_sub(void) {
    g_srg.valid = 0;
    g_srg_ncmds = 0;
    g_srg_next_cmd = 0;
    srg_end_sub();
}

static void srg_note_alias_cleared(void) {
    g_srg_alias_dirty = 0;
}

static void srg_log_stat(void) {
    static nvn_rg_stats_t prev;
    if (g_srg_stats.submissions == prev.submissions) return;
    uint64_t subs = g_srg_stats.submissions - prev.submissions;
    uint64_t nodes = g_srg_stats.nodes_built - prev.nodes_built;
    uint64_t passes = g_srg_stats.passes_built - prev.passes_built;
    uint64_t ns = g_srg_stats.build_ns - prev.build_ns;
    uint64_t hits = g_srg_stats.rg_hits - prev.rg_hits;
    uint64_t misses = g_srg_stats.rg_misses - prev.rg_misses;
    uint64_t ds = g_srg_stats.dead_store_hits - prev.dead_store_hits;
    uint64_t ds_fs = g_srg_stats.dead_store_fs_ov - prev.dead_store_fs_ov;
    uint64_t ml = g_srg_stats.memoryless_hits - prev.memoryless_hits;
    uint64_t unw = g_srg_stats.unwritten_hits - prev.unwritten_hits;
    uint64_t hskip = g_srg_stats.hoist_skip_fast - prev.hoist_skip_fast;
    uint64_t hext = g_srg_stats.hoist_rp_extended - prev.hoist_rp_extended;
    uint64_t an = g_srg_stats.alias_vis_narrowed - prev.alias_vis_narrowed;
    uint64_t ak = g_srg_stats.alias_vis_kept - prev.alias_vis_kept;
    uint64_t pde = g_srg_stats.pool_depth_elided - prev.pool_depth_elided;
    uint64_t pdeb = g_srg_stats.pool_depth_elided_bytes - prev.pool_depth_elided_bytes;
    uint64_t pdr = g_srg_stats.pool_depth_rect_copies - prev.pool_depth_rect_copies;
    uint64_t pdrb = g_srg_stats.pool_depth_rect_saved - prev.pool_depth_rect_saved;
    MLOG("[rg] subs %llu (%llu nodes, %llu passes, %.1f us/sub): hits %llu misses %llu | dead_store %llu (fs_ov %llu) mless %llu unw %llu | hoist_fastskip %llu ext_hoist %llu | alias_vis narrowed %llu kept %llu | pool_depth elided %llu (%.1f MB) rect %llu (saved %.1f MB)",
         (unsigned long long)subs, (unsigned long long)nodes, (unsigned long long)passes,
         subs ? (double)ns / ((double)subs * 1e3) : 0.0,
         (unsigned long long)hits, (unsigned long long)misses,
         (unsigned long long)ds, (unsigned long long)ds_fs, (unsigned long long)ml, (unsigned long long)unw,
         (unsigned long long)hskip, (unsigned long long)hext,
         (unsigned long long)an, (unsigned long long)ak,
         (unsigned long long)pde, pdeb / 1048576.0, (unsigned long long)pdr, pdrb / 1048576.0);
    uint64_t solve = g_srg_stats.solve_ns - prev.solve_ns;
    MLOG("[rg-prof] us/sub walk=%.1f solve=%.1f | compute_only=%llu queued=%llu reused=%llu ops=%llu edges=%llu res=%llu",
         (ns - solve) / (subs * 1e3), solve / (subs * 1e3),
         (unsigned long long)(g_srg_stats.compute_only - prev.compute_only),
         (unsigned long long)(g_srg_stats.queued - prev.queued),
         (unsigned long long)(g_srg_stats.reused - prev.reused),
         (unsigned long long)(g_srg_stats.ops_walked - prev.ops_walked),
         (unsigned long long)(g_srg_stats.edges_built - prev.edges_built),
         (unsigned long long)(g_srg_stats.resources_built - prev.resources_built));
    prev = g_srg_stats;
}

// ---------- Resource interning & alias classification ----------

static inline uint64_t srg_hash_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

// own_peek_ref returns a borrowed pointer. Acquire the strong reference under
// the serial table lock, without touching ghost use stamps or realizing assets.
static id srg_peek_object(uint64_t ser) {
    if (!ser) return nil;
    os_unfair_lock_lock(&g_smu);
    id obj = (__bridge id)own_peek_ref_locked(ser);
    os_unfair_lock_unlock(&g_smu);
    return obj;
}

static NvProg *srg_peek_prog_ref(uint64_t ser) {
    if (!ser) return nil;
    uint32_t slot = (uint32_t)srg_hash_mix(ser, 0x243f6a8885a308d3ULL) & 1023u;
    uint64_t gen = atomic_load_explicit(&g_prog_ser_gen, memory_order_acquire);
    if (g_srg_prog_cache[slot].ser == ser && g_srg_prog_cache[slot].gen == gen)
        return g_srg_prog_cache[slot].program;
    id obj = srg_peek_object(ser);
    NvProg *pr = [obj isKindOfClass:[NvProg class]] ? obj : nil;
    g_srg_prog_cache[slot].ser = ser;
    g_srg_prog_cache[slot].gen = gen;
    g_srg_prog_cache[slot].program = pr;
    return pr;
}

// Most draws alternate among a small set of programs. Hold each of these
// once for the walk, so a change of stage does not require another weak
// load, retain and release. A collision uses an owned per-stage slot. No
// entry can evict a program still in use by another stage.
typedef struct {
    uint64_t serial[64], gen[64];
    NvProg *__strong program[64], *__strong collision[5];
} srg_programs;
static inline void *srg_walk_program(srg_programs *refs, uint64_t ser, unsigned stage) {
    unsigned slot = (unsigned)(ser * 0x9e3779b97f4a7c15ull >> 58);
    uint64_t gen = atomic_load_explicit(&g_prog_ser_gen, memory_order_acquire);
    if (refs->serial[slot] == ser && refs->gen[slot] == gen)
        return (__bridge void *)refs->program[slot];
    if (!refs->serial[slot]) {
        refs->program[slot] = srg_peek_prog_ref(ser);
        refs->serial[slot] = ser;
        refs->gen[slot] = gen;
        return (__bridge void *)refs->program[slot];
    }
    refs->collision[stage] = srg_peek_prog_ref(ser);
    return (__bridge void *)refs->collision[stage];
}

static id<MTLTexture> srg_peek_texture(uint64_t ser, int *packaged) {
    id obj = srg_peek_object(ser);
    *packaged = [obj isKindOfClass:[NvPkg class]];
    if (*packaged) {
        NvPkg *pk = obj;
        // A sparse package may change its first mapped mip during replay.
        if (pk->sparse || pk->retired) return nil;
        obj = pk->view ?: pk->tex;
    }
    return is_mtl_tex_fast(obj) ? obj : nil;
}

// All guest pool dereferences for a registered texture happen while g_rmu
// protects its registration. Only attachments need the GPU-store decision.
typedef struct { int sparse, from_storage, gsb; } srg_tex_meta;
static srg_tex_meta srg_tex_metadata(const tex_t *t, int attachment) {
    int sparse = t->pool && nvn_sparse_pool(t->pool);
    return (srg_tex_meta){sparse, tex_from_storage(t), attachment && !sparse && gsb_target(t)};
}

static void srg_classify_tex(const tex_t *t, uint32_t lv, uint32_t sl, uint32_t nl, uint32_t fmt,
                             uint8_t depth_plane, int global_aliases, srg_tex_meta meta, nvn_rg_res_t *out_r,
                             uint8_t *out_ov_ok, uint8_t *out_alias_vol) {
    nvn_rg_res_t r;
    memset(&r, 0, sizeof r);
    r.kind = NVN_RG_RES_TEX;
    r.depth_plane = depth_plane;
    r.target = (uint8_t)t->d.target;
    r.samples = (uint8_t)(t->d.samples > 1 ? t->d.samples : 1);
    r.format = fmt;
    r.width = t->d.width;
    r.height = t->d.height;
    r.depth = t->d.depth;
    r.levels = t->d.levels;
    r.lv = lv;
    r.sl = sl;
    r.nl = nl;
    r.pool_id = (uint64_t)(uintptr_t)t->pool;
    r.pool_off = (int64_t)t->off;
    r.serial = t->serial;
    r.mem_lo = (uint64_t)(uintptr_t)t->mem;
    if (r.mem_lo) {
        if (t->L.size && t->L.size <= UINT64_MAX - r.mem_lo) r.mem_hi = r.mem_lo + t->L.size;
        else {
            uint64_t plo = 0, phi = 0;
            if (dsr_pool_span(r.mem_lo, &plo, &phi) && phi > r.mem_lo) r.mem_hi = phi;
            else r.mem_hi = r.mem_lo + 16ull;
        }
    }
    r.is_sparse = (uint8_t)(meta.sparse || (r.mem_lo && r.mem_hi > r.mem_lo && nvn_sparse_alias(r.mem_lo, r.mem_hi)));
    int from_stor = meta.from_storage;
    int is_gsb = meta.gsb;
    int gpu_only = !r.is_sparse && t->serial && t->serial < (1ull << 62)
                   && !from_stor && !is_gsb
                   && !(t->d.flags & (NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE))
                   && (t->d.target == NVN_TEXTURE_TARGET_2D || t->d.target == NVN_TEXTURE_TARGET_2D_MULTISAMPLE);
    r.is_gpu_only = (uint8_t)gpu_only;

    int ov_ok = !r.is_sparse && t->serial && t->serial < (1ull << 62)
                && !from_stor && !is_gsb
                && !(t->d.flags & (NVN_TEXTURE_FLAGS_DISPLAY | NVN_TEXTURE_FLAGS_VIDEO_DECODE))
                && !nvn_fmt_bc(t->d.format)
                && r.nl == 1u;
    int packaged = 0;
    id<MTLTexture> mt = srg_peek_texture(t->serial, &packaged);
    // A package uploaded from guest storage already uses the catch-all
    // alias domain and cannot prove an overwrite. Rotating its private
    // upload texture changes no graph fact. Its own serial is still checked.
    uint8_t alias_vol = !mt || (packaged && !from_stor);
    if (!mt) {
        r.is_opaque = 1;
        r.is_aliased = 1;
        r.alias_group = UINT64_MAX;
        r.is_gpu_only = ov_ok = 0;
    } else {
        if (mt.parentTexture && (mt.parentRelativeLevel || mt.parentRelativeSlice)) ov_ok = 0;
        if (mt.storageMode != MTLStorageModePrivate) r.is_gpu_only = 0;
        if (packaged) r.is_gpu_only = ov_ok = 0;
        if (global_aliases) {
            int indirect = r.is_sparse || from_stor;
            for (id<MTLTexture> u = mt; u && !indirect; u = u.parentTexture)
                indirect = u.isSparse || u.buffer != nil;
            if (indirect) {
                r.is_aliased = 1;
                r.alias_group = UINT64_MAX;
            } else {
                void *base = NULL;
                void *owner = ad_owner(mt, &base);
                if (owner) {
                    r.is_aliased = 1;
                    r.alias_group = (uint64_t)(uintptr_t)owner;
                    r.metal_root = ((__bridge id<MTLTexture>)base).gpuResourceID._impl;
                    alias_vol = 1;   // replacing a serial can change the root without changing its heap
                } else if (mt.heap || mt.parentTexture) {
                    // A recycled single-tenant heap can gain a second tenant.
                    alias_vol = 1;
                }
            }
        }
    }
    *out_r = r;
    if (out_ov_ok) *out_ov_ok = (uint8_t)ov_ok;
    if (out_alias_vol) *out_alias_vol = alias_vol;
}

static int32_t srg_intern_tex(const tex_t *t, const view_t *v, int hv, uint8_t depth_plane,
                              int global_aliases, uint8_t *out_ov_ok) {
    if (!t || t->magic != MAGIC('T', 'E', 'X', 0)) {
        if (out_ov_ok) *out_ov_ok = 0;
        return NVN_RG_RES_NONE;
    }
    uint32_t lv = (hv && v && v->set_levels) ? (uint32_t)v->base_level : 0u;
    uint32_t sl = (hv && v && v->set_layers) ? (uint32_t)v->min_layer : 0u;
    uint32_t nl = (uint32_t)rt_view_layers(t, v, hv, (int)lv, (int)sl);
    uint32_t fmt = (hv && v && v->set_format) ? (uint32_t)v->format : (uint32_t)t->d.format;
    if (t->serial) {
        uint32_t slot = (uint32_t)srg_hash_mix(t->serial, ((uint64_t)lv << 32) ^ ((uint64_t)sl << 16) ^ ((uint64_t)depth_plane << 8) ^ fmt) & 1023u;
        if (g_srg_tex_cache[slot].sp_mgen == g_srg_sp_mgen && g_srg_tex_cache[slot].ser == t->serial
            && g_srg_tex_cache[slot].lv == lv && g_srg_tex_cache[slot].sl == sl
            && g_srg_tex_cache[slot].nl == nl && g_srg_tex_cache[slot].fmt == fmt
            && g_srg_tex_cache[slot].dp == depth_plane
            && srg_serial_current(t->serial, g_srg_tex_cache[slot].ser_g, g_srg_tex_cache[slot].alias_vol)) {
            if (out_ov_ok) *out_ov_ok = g_srg_tex_cache[slot].ov_ok;
            if (g_srg_tex_cache[slot].res_epoch == g_srg.epoch) return g_srg_tex_cache[slot].res_id;
            int32_t rid = nvn_rg_intern_res(&g_srg, &g_srg_tex_cache[slot].r);
            g_srg_tex_cache[slot].res_epoch = g_srg.epoch;
            g_srg_tex_cache[slot].res_id = rid;
            return rid;
        }
    }
    nvn_rg_res_t r;
    uint8_t ov_ok = 0, alias_vol = 0;
    srg_classify_tex(t, lv, sl, nl, fmt, depth_plane, global_aliases, srg_tex_metadata(t, 1), &r, &ov_ok, &alias_vol);
    if (out_ov_ok) *out_ov_ok = ov_ok;
    int32_t rid = nvn_rg_intern_res(&g_srg, &r);
    if (t->serial && rid >= 0) {
        uint32_t slot = (uint32_t)srg_hash_mix(t->serial, ((uint64_t)lv << 32) ^ ((uint64_t)sl << 16) ^ ((uint64_t)depth_plane << 8) ^ fmt) & 1023u;
        g_srg_tex_cache[slot].sp_mgen = g_srg_sp_mgen;
        g_srg_tex_cache[slot].res_epoch = g_srg.epoch;
        g_srg_tex_cache[slot].ser = t->serial;
        g_srg_tex_cache[slot].ser_g = g_srg_cur_ser_gen;
        g_srg_tex_cache[slot].lv = lv;
        g_srg_tex_cache[slot].sl = sl;
        g_srg_tex_cache[slot].nl = nl;
        g_srg_tex_cache[slot].fmt = fmt;
        g_srg_tex_cache[slot].dp = depth_plane;
        g_srg_tex_cache[slot].ov_ok = ov_ok;
        g_srg_tex_cache[slot].alias_vol = alias_vol;
        g_srg_tex_cache[slot].res_id = rid;
        g_srg_tex_cache[slot].r = r;
    }
    return rid;
}

static int32_t srg_intern_buf(uint64_t addr, uint64_t size, int global_aliases, int coarsen_64k);

// A negative result applies to every contained slice. Positive results
// still need the exact range for SSBOs, copies and compute dependencies.
static inline uint32_t srg_page_screen(uint64_t pg, uint64_t lo, uint64_t hi, uint64_t pool_gen, int global_aliases) {
    uint64_t clo = pg << 16, chi = MIN(UINT64_MAX - clo, 0x10000ull) + clo;
    uint64_t span_lo, span_hi, first = MAX(clo, lo), last = MIN(chi, hi);
    uint32_t slot = (uint32_t)(pg ^ (pg >> 12)) & 4095u;
    if (g_srg_buf_page_cache[slot].bmgen != g_srg_buf_meta_gen || g_srg_buf_page_cache[slot].page != pg
        || g_srg_buf_page_cache[slot].pool_gen != pool_gen
        || first < g_srg_buf_page_cache[slot].lo || last > g_srg_buf_page_cache[slot].hi) {
        // Only reuse a screen that contains the entire requested slice.
        // Two pools on the same page can have different alias status.
        if (dsr_pool_span(first, &span_lo, &span_hi) && last <= span_hi) {
            clo = MAX(clo, span_lo);
            chi = MIN(chi, span_hi);
        }
        uint8_t sp = (uint8_t)(nvn_sparse_alias(clo, chi) != 0);
        uint8_t al = sp;
        if (!al && global_aliases) {
            al = (uint8_t)(range_has_alias_buf(clo, chi) || buftex_overlaps(clo, chi));
        }
        g_srg_buf_page_cache[slot].bmgen = g_srg_buf_meta_gen;
        g_srg_buf_page_cache[slot].res_epoch = 0;
        g_srg_buf_page_cache[slot].page = pg;
        g_srg_buf_page_cache[slot].pool_gen = pool_gen;
        g_srg_buf_page_cache[slot].lo = clo;
        g_srg_buf_page_cache[slot].hi = chi;
        g_srg_buf_page_cache[slot].res_id = NVN_RG_RES_NONE;
        g_srg_buf_page_cache[slot].is_sparse = sp;
        g_srg_buf_page_cache[slot].is_aliased = al;
    }
    return slot;
}

// Fast 64 KB page-granularity alias screen & edge emission for read-only graphics UBOs (CBUF/UBOP).
// Caches both alias status AND per-epoch res_id per 64 KB page so hot dynamic UBO rings pay one
// array lookup and zero hash/intern work.
static inline void srg_ubo_emit_if_aliased(int32_t node_idx, uint64_t addr, uint64_t size, int global_aliases) {
    if (!addr) return;
    uint64_t lo = addr;
    uint64_t hi = (size && size <= UINT64_MAX - lo) ? (lo + size) : (lo + 16ull);
    uint64_t p0 = lo >> 16, p1 = (hi - 1ull) >> 16;
    if (p1 - p0 > 8ull) {
        int32_t rid = srg_intern_buf(lo, size, global_aliases, 1);
        if (rid >= 0 && (g_srg.res[rid].is_aliased || g_srg.res[rid].is_sparse)) {
            nvn_rg_add_edge(&g_srg, node_idx, rid, NVN_RG_ACC_READ | NVN_RG_ACC_ALIAS_READ);
        }
        return;
    }
    uint64_t pool_gen = pool_gen_cur();
    for (uint64_t pg = p0; pg <= p1; pg++) {
        uint32_t slot = srg_page_screen(pg, lo, hi, pool_gen, global_aliases);
        if (!g_srg_buf_page_cache[slot].is_aliased) continue;
        int32_t rid;
        if (g_srg_buf_page_cache[slot].res_epoch == g_srg.epoch) {
            rid = g_srg_buf_page_cache[slot].res_id;
        } else {
            nvn_rg_res_t r;
            memset(&r, 0, sizeof r);
            r.kind = NVN_RG_RES_BUF;
            r.mem_lo = g_srg_buf_page_cache[slot].lo;
            r.mem_hi = g_srg_buf_page_cache[slot].hi;
            r.is_sparse = g_srg_buf_page_cache[slot].is_sparse;
            r.is_aliased = 1;
            rid = nvn_rg_intern_res(&g_srg, &r);
            g_srg_buf_page_cache[slot].res_epoch = g_srg.epoch;
            g_srg_buf_page_cache[slot].res_id = rid;
        }
        if (rid >= 0) nvn_rg_add_edge(&g_srg, node_idx, rid, NVN_RG_ACC_READ | NVN_RG_ACC_ALIAS_READ);
    }
}

static int32_t srg_intern_buf(uint64_t addr, uint64_t size, int global_aliases, int coarsen_64k) {
    if (!addr) return NVN_RG_RES_NONE;
    uint64_t lo = addr, hi = 0;
    if (size && size <= UINT64_MAX - lo) {
        hi = lo + size;
    } else {
        uint64_t plo = 0, phi = 0;
        if (dsr_pool_span(lo, &plo, &phi) && phi > lo) hi = phi;
        else hi = lo + 16ull;
    }
    if (coarsen_64k) {
        lo &= ~0xFFFFULL;
        hi = (hi <= UINT64_MAX - 0xFFFFULL) ? ((hi + 0xFFFFULL) & ~0xFFFFULL) : UINT64_MAX;
    }
    // Most addresses are aligned, often to a whole page.
    uint32_t slot = (uint32_t)(((lo >> 4) ^ (lo >> 16) ^ (lo >> 25) ^ (hi - lo)) * 2654435761u) >> 22;
    if (g_srg_buf_cache[slot].bmgen == g_srg_buf_meta_gen
        && g_srg_buf_cache[slot].lo == lo && g_srg_buf_cache[slot].hi == hi) {
        if (g_srg_buf_cache[slot].res_epoch == g_srg.epoch) return g_srg_buf_cache[slot].res_id;
        nvn_rg_res_t r;
        memset(&r, 0, sizeof r);
        r.kind = NVN_RG_RES_BUF;
        r.mem_lo = lo;
        r.mem_hi = hi;
        r.is_sparse = g_srg_buf_cache[slot].is_sparse;
        r.is_aliased = g_srg_buf_cache[slot].is_aliased;
        int32_t rid = nvn_rg_intern_res(&g_srg, &r);
        g_srg_buf_cache[slot].res_epoch = g_srg.epoch;
        g_srg_buf_cache[slot].res_id = rid;
        return rid;
    }
    nvn_rg_res_t r;
    memset(&r, 0, sizeof r);
    r.kind = NVN_RG_RES_BUF;
    r.mem_lo = lo;
    r.mem_hi = hi;
    int clean = 0;
    if (global_aliases && hi > lo && (lo >> 16) == ((hi - 1) >> 16)) {
        uint32_t page = srg_page_screen(lo >> 16, lo, hi, pool_gen_cur(), global_aliases);
        clean = !g_srg_buf_page_cache[page].is_aliased;
    }
    if (!clean) {
        r.is_sparse = (uint8_t)(nvn_sparse_alias(lo, hi) != 0);
        if (global_aliases)
            r.is_aliased = (uint8_t)(r.is_sparse || range_has_alias_buf(lo, hi) || buftex_overlaps(lo, hi));
    }
    int32_t rid = nvn_rg_intern_res(&g_srg, &r);
    if (rid >= 0) {
        g_srg_buf_cache[slot].bmgen = g_srg_buf_meta_gen;
        g_srg_buf_cache[slot].res_epoch = g_srg.epoch;
        g_srg_buf_cache[slot].lo = lo;
        g_srg_buf_cache[slot].hi = hi;
        g_srg_buf_cache[slot].is_sparse = r.is_sparse;
        g_srg_buf_cache[slot].is_aliased = r.is_aliased;
        g_srg_buf_cache[slot].res_id = rid;
    }
    return rid;
}

static uint64_t srg_compute_rt_hash(const nvn_rg_node_t *nd) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int s = 0; s < NVN_RG_MAX_ATT; s++) {
        int32_t rid = nd->att[s].res_id;
        if (rid == NVN_RG_RES_NONE) { h = srg_hash_mix(h, (uint64_t)s * 31u + 7u); continue; }
        const nvn_rg_res_t *r = &g_srg.res[rid];
        h = srg_hash_mix(h, ((uint64_t)s << 56) ^ r->serial ^ r->pool_id ^ (uint64_t)r->pool_off);
        h = srg_hash_mix(h, ((uint64_t)r->format << 32) | ((uint64_t)r->lv << 16) | r->sl);
    }
    return h ? h : 1ULL;
}

// treg_gone leaves the serial in g_tser. Its registration generation also
// participates in a hit, even when that serial has not changed.
static int srg_add_tid_edge(sd_scan_st *st, int32_t node_idx, int tid, uint32_t acc,
                            int global_aliases, int *out_rid) {
    if (g_srg_ncmds > 1) {
        // An absent slot zero depends on the active pool's base ID too.
        unsigned id = (unsigned)(tid < 0 && st ? st->tex_base : tid);
        g_srg_batch_tids[(id >> 6) & 63] |= 1ull << (id & 63);
    }
    if (tid < 0) { if (out_rid) *out_rid = NVN_RG_RES_NONE; return 1; }
    uint32_t slot = (uint32_t)tid & 8191u;
    int32_t rid = NVN_RG_RES_NONE;
    int ok = 0;
    uint64_t reg_g = atomic_load_explicit(&g_reg_gen, memory_order_acquire);
    if (__builtin_expect(g_srg_reg_seen != reg_g, 0)) srg_sync_registrations(reg_g);
    uint64_t live_ser = tid_ser(tid);
    if (live_ser == 0) {
        if (out_rid) *out_rid = NVN_RG_RES_NONE;
        return 0;
    }
    if (g_srg_tid_cache[slot].sp_mgen == g_srg_sp_mgen
        && g_srg_tid_cache[slot].tid == tid && g_srg_tid_cache[slot].ok
        && g_srg_tid_cache[slot].r.serial == live_ser
        && srg_serial_current(live_ser, g_srg_tid_cache[slot].ser_g, g_srg_tid_cache[slot].alias_vol)) {
        ok = 1;
        if (g_srg_tid_cache[slot].res_epoch == g_srg.epoch) {
            rid = g_srg_tid_cache[slot].res_id;
        } else {
            rid = nvn_rg_intern_res(&g_srg, &g_srg_tid_cache[slot].r);
            g_srg_tid_cache[slot].res_epoch = g_srg.epoch;
            g_srg_tid_cache[slot].res_id = rid;
            if (rid < 0) ok = 0;
        }
    } else {
        tex_t stt = {0};
        srg_tex_meta meta = {0};
        os_unfair_lock_lock(&g_rmu);
        ok = tid < g_ntreg && g_treg[tid].ok && !g_treg[tid].gone && g_treg[tid].t.serial == live_ser;
        if (ok) {
            stt = g_treg[tid].t;
            if (stt.magic == MAGIC('T', 'E', 'X', 0)) meta = srg_tex_metadata(&stt, 0);
        }
        os_unfair_lock_unlock(&g_rmu);
        nvn_rg_res_t r;
        memset(&r, 0, sizeof r);
        uint8_t alias_vol = 0;
        if (ok && stt.magic == MAGIC('T', 'E', 'X', 0)) {
            uint32_t nl = (uint32_t)rt_view_layers(&stt, NULL, 0, 0, 0);
            srg_classify_tex(&stt, 0, 0, nl, (uint32_t)stt.d.format, fmt_depth(stt.d.format) ? 1 : 0,
                             global_aliases, meta, &r, NULL, &alias_vol);
            rid = nvn_rg_intern_res(&g_srg, &r);
            if (rid < 0) ok = 0;
        } else {
            ok = 0;
        }
        g_srg_tid_cache[slot].sp_mgen = g_srg_sp_mgen;
        g_srg_tid_cache[slot].res_epoch = g_srg.epoch;
        g_srg_tid_cache[slot].ser_g = g_srg_cur_ser_gen;
        g_srg_tid_cache[slot].tid = tid;
        g_srg_tid_cache[slot].res_id = rid;
        g_srg_tid_cache[slot].ok = (uint8_t)ok;
        g_srg_tid_cache[slot].alias_vol = alias_vol;
        g_srg_tid_cache[slot].r = r;
    }
    if (!ok || rid < 0) { if (out_rid) *out_rid = NVN_RG_RES_NONE; return 0; }
    if (g_srg.res[rid].is_opaque) {
        g_srg.nodes[node_idx].flags |= NVN_RG_NF_LAZY_TEX | NVN_RG_NF_OPAQUE_READ
                                    | ((acc & NVN_RG_ACC_WRITE) ? NVN_RG_NF_OPAQUE_WRITE : 0u);
    }
    if (g_srg.res[rid].is_aliased || g_srg.res[rid].is_sparse) {
        if (acc & NVN_RG_ACC_READ) acc |= NVN_RG_ACC_ALIAS_READ;
        if (acc & NVN_RG_ACC_WRITE) acc |= NVN_RG_ACC_ALIAS_WRITE;
    }
    nvn_rg_add_edge(&g_srg, node_idx, rid, acc);
    if (out_rid) *out_rid = rid;
    return 1;
}

// Inspect one shader stage and emit deduplicated texture, image, UBO, and SSBO edges onto node_idx.
// For graphics passes, ubo_mask/ssbo_mask filter buffer inspection to changed slots only, and read-only
// CBUF/UBOP bindings skip resource interning unless buf_alias_possible and the 64 KB page cache marks
// the range aliased/sparse.
static void srg_add_stage_edges(sd_scan_st *st, int32_t node_idx, int st_idx,
                                __unsafe_unretained NvShader *sh, int global_aliases,
                                int buf_alias_possible, int is_gfx,
                                uint16_t ubo_mask, uint16_t ssbo_mask, uint32_t tex_slot_mask) {
    if (!sh || node_idx < 0) return;
    nvn_rg_node_t *nd = &g_srg.nodes[node_idx];
    uint8_t kind = sh->lc_kind ? sh->lc_kind : lc_classify_sh(sh);
    if (kind > 2 || sh->rf.dyn || sh->rf.pool || (sh->rf.bindless && !sh->rf.nb)) {
        nd->flags |= NVN_RG_NF_OPAQUE_READ;
        if (sh->rf.img_pool_rw || sh_has_gmem(sh)) {
            nd->flags |= NVN_RG_NF_OPAQUE_WRITE;
            if (is_gfx) nd->flags |= NVN_RG_NF_SHADER_WRITE;
        }
    }
    sh_lists(sh);
    // For ordinary graphics bindings the masks already name the exact
    // changed slots. Avoid walking every reflection record per dynamic UBO.
    // The high bit also covers TEXA and indirect handles, which still need
    // their full decoding below (including a low slot inside an array).
    if (is_gfx && !sh->rg_complex_buf && !(sh->rg_tex_mask & (1u << 31))) {
        const p_bind_buf *row = st->ubo_copied ? st->ubo[st_idx] : S.ubo[st_idx];
        for (unsigned m = ubo_mask; m; m &= m - 1) {
            const p_bind_buf *u = &row[__builtin_ctz(m)];
            if (u->addr) srg_ubo_emit_if_aliased(node_idx, u->addr, u->size, global_aliases);
        }
        const p_bind_buf *ssbo = st->ssbo_copied ? st->ssbo[st_idx] : S.ssbo[st_idx];
        for (unsigned m = ssbo_mask & sh->rg_ssbo_mask; m; m &= m - 1) {
            const p_bind_buf *u = &ssbo[__builtin_ctz(m)];
            if (!u->addr) continue;
            int32_t rid = srg_intern_buf(u->addr, u->size, global_aliases, 0);
            if (rid < 0) { nd->flags |= NVN_RG_NF_OPAQUE_READ; continue; }
            const nvn_rg_res_t *r = &g_srg.res[rid];
            nvn_rg_add_edge(&g_srg, node_idx, rid, NVN_RG_ACC_READ |
                            (r->is_sparse || r->is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u));
        }
        if (!tex_slot_mask || kind > 2) return;
        const uint64_t *tex = (st->tex_copied_mask >> st_idx & 1) ? st->tex[st_idx] : S.tex[st_idx];
        for (unsigned m = tex_slot_mask; m; m &= m - 1) {
            int tid = sd_bound_tex_id(st, sd_bound_handle(st, tex[__builtin_ctz(m)]));
            if (!srg_add_tid_edge(st, node_idx, tid, NVN_RG_ACC_READ, global_aliases, NULL))
                nd->flags |= NVN_RG_NF_OPAQUE_READ;
        }
        return;
    }
    int need_bufs = is_gfx
        ? ((buf_alias_possible && (ubo_mask & sh->ab_gmem_cb_mask)) || (sh->has_unk_buf && (ssbo_mask != 0 || ubo_mask != 0)))
        : (sh->buf_n > 0);
    if (need_bufs) {
        const uint8_t *bufs = sh->buf_idx;
        int nbufs = sh->buf_n;
        for (int bi = 0; bi < nbufs; bi++) {
            const nvn_rbind *b = &sh->rf.b[bufs[bi]];
            if (b->kind == NVN_RB_CBUF || b->kind == NVN_RB_UBOP) {
                if (b->reg < 16 && ((ubo_mask >> b->reg) & 1u)) {
                    const p_bind_buf *u = st->ubo_copied ? &st->ubo[st_idx][b->reg] : &S.ubo[st_idx][b->reg];
                    if (u->addr) {
                        if (is_gfx) {
                            if (buf_alias_possible) srg_ubo_emit_if_aliased(node_idx, u->addr, u->size, global_aliases);
                        } else {
                            int32_t rid = srg_intern_buf(u->addr, u->size, global_aliases, 1);
                            if (rid >= 0) {
                                uint32_t acc = NVN_RG_ACC_READ | (g_srg.res[rid].is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u);
                                nvn_rg_add_edge(&g_srg, node_idx, rid, acc);
                            }
                        }
                    }
                }
                continue;
            }
            if (b->kind == NVN_RB_SBUFP) {
                if (b->reg < 16 && !((ssbo_mask >> b->reg) & 1u)) continue;
                const p_bind_buf *u = b->reg < 16 ? (st->ssbo_copied ? &st->ssbo[st_idx][b->reg] : &S.ssbo[st_idx][b->reg]) : NULL;
                int rw = b->rw && (b->reg >= 32 || !(sh->sb_ro >> b->reg & 1));
                if (rw) {
                    if (is_gfx) nd->flags |= NVN_RG_NF_SHADER_WRITE;
                    if (u && u->addr && u->size && u->size <= UINT64_MAX - u->addr)
                        srg_dirty_add(st, u->addr, u->size);
                    else {
                        st->dirty_all = 1;
                        nd->flags |= NVN_RG_NF_OPAQUE_WRITE;
                    }
                }
                if (u && u->addr) {
                    int32_t rid = srg_intern_buf(u->addr, u->size, global_aliases, 0);
                    if (rid >= 0) {
                        uint32_t acc = NVN_RG_ACC_READ | (rw ? NVN_RG_ACC_WRITE : 0u);
                        if (g_srg.res[rid].is_aliased || g_srg.res[rid].is_sparse) {
                            acc |= NVN_RG_ACC_ALIAS_READ | (rw ? NVN_RG_ACC_ALIAS_WRITE : 0u);
                        }
                        nvn_rg_add_edge(&g_srg, node_idx, rid, acc);
                    } else {
                        nd->flags |= NVN_RG_NF_OPAQUE_READ | (rw ? NVN_RG_NF_OPAQUE_WRITE : 0u);
                    }
                } else if (rw) {
                    nd->flags |= NVN_RG_NF_OPAQUE_WRITE;
                }
                continue;
            }
            if (b->kind == NVN_RB_SBUFU || b->kind == NVN_RB_SBUFQ || b->kind == NVN_RB_GMEM) {
                nd->flags |= NVN_RG_NF_OPAQUE_READ;
                if (b->rw || b->kind == NVN_RB_GMEM) {
                    st->dirty_all = 1;
                    nd->flags |= NVN_RG_NF_OPAQUE_WRITE;
                    if (is_gfx) nd->flags |= NVN_RG_NF_SHADER_WRITE;
                }
                continue;
            }
        }
    }
    if (!tex_slot_mask || kind > 2 || !sh->tex_n) return;
    const uint64_t *tex_row = (st->tex_copied_mask >> st_idx & 1) ? st->tex[st_idx] : S.tex[st_idx];
    const uint64_t *img_row = (st->img_copied_mask >> st_idx & 1) ? st->img[st_idx] : S.img[st_idx];
    const uint8_t *texs = sh->tex_idx;
    int ntexs = sh->tex_n;
    int hi_or_all = (tex_slot_mask & (1u << 31)) != 0;
    for (int ti = 0; ti < ntexs; ti++) {
        const nvn_rbind *b = &sh->rf.b[texs[ti]];
        uint32_t acc = NVN_RG_ACC_READ;
        int is_img_w = (b->kind == NVN_RB_IMG || b->kind == NVN_RB_IMGU || b->kind == NVN_RB_IMGP || b->kind == NVN_RB_IMGQ) && (b->rw || b->atom);
        if (is_img_w) {
            acc |= NVN_RG_ACC_WRITE;
            if (is_gfx) nd->flags |= NVN_RG_NF_SHADER_WRITE;
        }
        if (b->kind == NVN_RB_TEX || b->kind == NVN_RB_IMG || b->kind == NVN_RB_TBUF) {
            if (b->kind != NVN_RB_IMG && !hi_or_all) {
                if (b->reg < 31 && !((tex_slot_mask >> b->reg) & 1u)) continue;
                if (b->reg >= 31) continue;
            }
            uint64_t hnd = b->kind == NVN_RB_IMG
                ? (b->reg < 32 ? img_row[b->reg] : 0)
                : (b->reg < NTEX ? tex_slot_h(tex_row, img_row, b->reg) : 0);
            int tid = sd_bound_tex_id(st, sd_bound_handle(st, hnd));
            if (!srg_add_tid_edge(st, node_idx, tid, acc, global_aliases, NULL)) {
                nd->flags |= NVN_RG_NF_OPAQUE_READ | (is_img_w ? NVN_RG_NF_OPAQUE_WRITE : 0u);
            }
            continue;
        }
        if (b->kind == NVN_RB_TEXU || b->kind == NVN_RB_IMGU || b->kind == NVN_RB_TBUFU) {
            if (!hi_or_all) continue;
            if (b->reg >= 16 || b->n > 512) {
                nd->flags |= NVN_RG_NF_OPAQUE_READ | (is_img_w ? NVN_RG_NF_OPAQUE_WRITE : 0u);
                continue;
            }
            int cnt = b->n ? b->n : 1;
            for (int k = 0; k < cnt; k++) {
                uint32_t uh = 0;
                if (!sd_ubo_tex_handle(st, st_idx, b, k, &uh)) {
                    nd->flags |= NVN_RG_NF_OPAQUE_READ | (is_img_w ? NVN_RG_NF_OPAQUE_WRITE : 0u);
                    break;
                }
                int tid = sd_ubo_tex_id(st, uh);
                if (!srg_add_tid_edge(st, node_idx, tid, acc, global_aliases, NULL)) {
                    nd->flags |= NVN_RG_NF_OPAQUE_READ | (is_img_w ? NVN_RG_NF_OPAQUE_WRITE : 0u);
                    break;
                }
            }
            continue;
        }
        if (b->kind == NVN_RB_TEXA) {
            // rg_tex_mask includes each low C2 slot covered by this array.
            if (!b->n || b->n > 512) {
                nd->flags |= NVN_RG_NF_OPAQUE_READ;
                continue;
            }
            for (int k = 0; k < b->n; k++) {
                int tid = sd_bound_tex_id(st, sd_c2_handle(st, st_idx, b->off + 8u * (unsigned)k));
                if (!srg_add_tid_edge(st, node_idx, tid, acc, global_aliases, NULL)) {
                    nd->flags |= NVN_RG_NF_OPAQUE_READ;
                    break;
                }
            }
            continue;
        }
    }
}

// Check if the opening draw of pass node_idx provably overwrites attachments with a fullscreen
// gl_VertexIndex triangle (fs_cov.kind == 1) without reading those attachments.
static void srg_check_first_draw_overwrite(int32_t node_idx, __unsafe_unretained NvProg *pr,
                                           const p_draw *dw, const p_draw_idx *di,
                                           const fdc_state *st, uint32_t draw_edge_lo) {
    nvn_rg_node_t *nd = &g_srg.nodes[node_idx];
    if (!fdc_on() || !pr->sh[0] || pr->sh[0]->fs_cov.kind != 1
        || (nd->flags & (NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_COND_UNKNOWN | NVN_RG_NF_MESH_TASKS))) return;
    // Replay may choose either duplicate. Neither slot alone proves coverage.
    if (rt_dup_omit(st->rt, 0)) return;
    NSUInteger pw, ph;
    int flip;
    uint32_t cand = fdc_candidates(st, pr, dw, di, 0, &pw, &ph, &flip);
    for (uint32_t m = cand; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        nvn_rg_att_t *a = &nd->att[i];
        if (a->res_id < 0 || a->load_kind != NVN_RG_LOAD_LOAD || a->written) continue;
        const nvn_rg_res_t *tr = &g_srg.res[a->res_id];
        if (tr->is_opaque || mip_extent(tr->width, tr->lv) != pw || mip_extent(tr->height, tr->lv) != ph) continue;
        int self_read = 0;
        for (uint32_t ei = draw_edge_lo; ei < nd->edge_hi; ei++) {
            if (nvn_rg_res_storage_overlap(tr, &g_srg.res[g_srg.edges[ei].res_id])) { self_read = 1; break; }
        }
        if (!self_read) {
            a->load_kind = NVN_RG_LOAD_OVERWRITE;
            a->full_cover_first = 1;
        }
    }
}

// Helper: open a new NVN_RG_NODE_PASS for the current shadow RT + pending clears/discards.
static int32_t srg_open_pass_node(const uint8_t *op_ptr, uint8_t call_depth, uint16_t cmd_idx,
                                  int rc_known_on, const p_set_rt *srt,
                                  uint8_t clear_c[8], uint8_t *clear_d, uint8_t *clear_s,
                                  uint8_t disc_c[8], uint8_t *disc_d, uint8_t *disc_s,
                                  int global_aliases, int clear_only) {
    int32_t pi = nvn_rg_add_node(&g_srg, NVN_RG_NODE_PASS, op_ptr, call_depth);
    if (pi < 0) return NVN_RG_NODE_NONE;
    nvn_rg_node_t *nd = &g_srg.nodes[pi];
    nd->cmd_idx = cmd_idx;
    if (cmd_idx != 0) nd->flags |= NVN_RG_NF_CROSSED_REST;
    if (!rc_known_on) nd->flags |= NVN_RG_NF_COND_UNKNOWN;
    nd->scissor_bounded = clear_only ? 0 : 1;

    int nc = srt->n < 8 ? srt->n : 8;
    for (int i = 0; i < nc; i++) {
        const tex_t *t = srt->color[i];
        if (!t) continue;
        if (clear_only && !clear_c[i] && !disc_c[i]) continue;
        uint8_t ov_ok = 0;
        int32_t rid = srg_intern_tex(t, &srt->cview[i], srt->has_cview[i], 0, global_aliases, &ov_ok);
        if (rid < 0) continue;
        nd->att[i].res_id = rid;
        nd->att[i].ov_ok = ov_ok;
        nd->att[i].load_kind = clear_c[i] ? NVN_RG_LOAD_CLEAR : (disc_c[i] && discard_on()) ? NVN_RG_LOAD_DISCARD : NVN_RG_LOAD_LOAD;
        if (clear_c[i]) { nd->att[i].written = 1; nd->att[i].used = 1; }
        nd->flags |= NVN_RG_NF_HAS_COLOR_ATT;
    }
    if (srt->depth && (!clear_only || *clear_d || *clear_s || *disc_d || *disc_s)) {
        const tex_t *dt = srt->depth;
        uint32_t nf = srt->has_dview && srt->dview.set_format ? srt->dview.format : dt->d.format;
        uint32_t pf = 0; uint8_t swz[4];
        int has_d = 1, has_s = 0;
        if (nvn_fmt_to_mtl((int)nf, &pf, swz) && pf) {
            int comb = (MTLPixelFormat)pf == MTLPixelFormatDepth32Float_Stencil8;
            has_d = comb || (MTLPixelFormat)pf == MTLPixelFormatDepth16Unorm || (MTLPixelFormat)pf == MTLPixelFormatDepth32Float;
            has_s = comb || (MTLPixelFormat)pf == MTLPixelFormatStencil8 || (MTLPixelFormat)pf == MTLPixelFormatX32_Stencil8;
        }
        if (has_d && (!clear_only || *clear_d || *disc_d)) {
            uint8_t ov_ok = 0;
            int32_t rid = srg_intern_tex(dt, &srt->dview, srt->has_dview, 1, global_aliases, &ov_ok);
            if (rid >= 0) {
                nd->att[8].res_id = rid;
                nd->att[8].ov_ok = ov_ok;
                nd->att[8].load_kind = *clear_d ? NVN_RG_LOAD_CLEAR : (*disc_d && discard_on()) ? NVN_RG_LOAD_DISCARD : NVN_RG_LOAD_LOAD;
                if (*clear_d) { nd->att[8].written = 1; nd->att[8].used = 1; }
                nd->flags |= NVN_RG_NF_HAS_DEPTH_ATT;
            }
        }
        if (has_s && (!clear_only || *clear_s || *disc_s)) {
            uint8_t ov_ok = 0;
            int32_t rid = srg_intern_tex(dt, &srt->dview, srt->has_dview, 2, global_aliases, &ov_ok);
            if (rid >= 0) {
                nd->att[9].res_id = rid;
                nd->att[9].ov_ok = ov_ok;
                nd->att[9].load_kind = *clear_s ? NVN_RG_LOAD_CLEAR : (*disc_s && discard_on()) ? NVN_RG_LOAD_DISCARD : NVN_RG_LOAD_LOAD;
                if (*clear_s) { nd->att[9].written = 1; nd->att[9].used = 1; }
                nd->flags |= NVN_RG_NF_HAS_DEPTH_ATT;
            }
        }
    }
    nd->rt_hash = srg_compute_rt_hash(nd);
    memset(clear_c, 0, 8); *clear_d = 0; *clear_s = 0;
    memset(disc_c, 0, 8); *disc_d = 0; *disc_s = 0;
    return pi;
}

// Only the vertex slot depends on the program's contents. Summarized
// draws can skip shader inspection, so find the last effective vertex
// bind when a draw needs it or the bounded list of candidates fills.
enum { SRG_VS_BINDS = 32 };
static uint8_t srg_bind_vertex(sd_scan_st *st, const prog_t **pending, unsigned count) {
    while (count) {
        const prog_t *p = pending[--count];
        if (!effective_gfx_stages(p, 1)) continue;
        if (st->bst[0] == p) return 0;
        st->bst[0] = p;
        return 1;
    }
    return 0;
}

// Single-pass submission ingestion: walks the entire submission (including OP_CALL, OP_JUMP, and
// cross-submission g_rest lookahead) once, builds the Render Graph IR, and executes all 4 global solvers.
// Consecutive command buffers already ingested via g_rest reuse the analyzed graph in O(1) without
// re-walking the tail (eliminating O(S^2) blowup on multi-submission games).
static void srg_ingest_submission(const uint8_t *entry) {
    if (!entry || !srg_on() || g_classic) {
        g_srg.valid = 0;
        g_srg_ncmds = 0;
        g_srg_next_cmd = 0;
        g_srg_cur_pass_node = NVN_RG_NODE_NONE;
        return;
    }
    if (!g_srg_inited) {
        nvn_rg_init(&g_srg);
        g_srg_inited = 1;
    }
    int global_aliases = (resource_vis() & MTL4VisibilityOptionResourceAlias) != 0;
    uint64_t reg_g = atomic_load_explicit(&g_reg_gen, memory_order_relaxed);
    uint64_t ser_g = atomic_load_explicit(&g_ser_gen, memory_order_relaxed);
    uint64_t prog_g = atomic_load_explicit(&g_prog_ser_gen, memory_order_acquire);
    uint64_t pool_g = pool_gen_cur(), sp_g = nvn_sparse_gen();
    uint64_t frm = atomic_load_explicit(&g_cur_frame, memory_order_relaxed);

    // A newly published fence can shorten the visible suffix. Reuse an
    // earlier plan only if every command it looked through is still visible.
    int remaining = g_srg_ncmds - g_srg_next_cmd - 1;
    if (g_srg.valid && remaining >= 0 && remaining <= g_nrest && g_srg_cmds[g_srg_next_cmd] == entry
        && (!remaining || !memcmp(&g_srg_cmds[g_srg_next_cmd + 1], g_rest, (size_t)remaining * sizeof(*g_rest)))
        && g_srg_built_queue == g_cur_serial
        && g_srg_built_ser_gen == ser_g && g_srg_built_frame == frm
        && g_srg_built_prog_gen == prog_g && g_srg_built_pool_gen == pool_g && g_srg_built_sp_gen == sp_g
        && g_srg_built_buftex_gen == atomic_load_explicit(&g_buftex_gen, memory_order_acquire)
        && g_srg_built_global_aliases == global_aliases
        && (g_srg_ncmds - g_srg_next_cmd > 2 || g_nrest == 0)
        && srg_batch_reg_current(reg_g)) {
        if (g_enc) g_srg_cur_pass_node = NVN_RG_NODE_NONE;
        g_srg_next_cmd++;
        g_srg_stats.reused++;
        return;
    }

    if (g_enc) {
        // Coalesced NQ_COMMANDS arrived while an earlier render pass stayed open: detach old pass node
        // cleanly so its sd_finish falls back to legacy while all subsequent passes use the fresh graph.
        g_srg_cur_pass_node = NVN_RG_NODE_NONE;
    }
    uint64_t t0 = commit_now();
    ad_sync_ext();
    srg_refresh_meta_gens(ser_g, sp_g, pool_g, global_aliases);
    int init_alias_dirty = g_srg_alias_dirty || g_ad_alias_all || g_ad_n > 0 || g_blit_alias;
    nvn_rg_reset(&g_srg, global_aliases, init_alias_dirty);

    g_srg_cmds[0] = entry;
    int nc = 1;
    for (int i = 0; i < g_nrest && i < 16; i++) g_srg_cmds[nc++] = (const uint8_t *)g_rest[i];
    g_srg_ncmds = nc;
    if (nc > 1) memset(g_srg_batch_tids, 0, sizeof g_srg_batch_tids);
    g_srg_next_cmd = 1;
    g_srg_built_queue = g_cur_serial;
    g_srg_built_reg_gen = reg_g;
    g_srg_built_ser_gen = ser_g;
    g_srg_built_prog_gen = prog_g;
    g_srg_built_pool_gen = pool_g;
    g_srg_built_sp_gen = sp_g;
    g_srg_built_buftex_gen = g_srg_buf_topology.buftex_gen;
    g_srg_built_frame = frm;
    g_srg_built_global_aliases = global_aliases;

    // Lightweight shadow replay state seeded from current S / R.
    sd_scan_st st;
    sd_st_init(&st);
    p_set_rt srt = g_unb ? g_unb_rt : R.rt;
    p_set_rt srt_super = g_rt_sub ? g_rt_super : srt;
    p_set_rt sunb_rt = g_unb_rt;
    int shas_rt = R.has_rt || g_unb;
    int sunb = g_unb;
    int srt_sub = g_rt_sub;
    p_scissor ssc = R.sc;
    int shas_sc = R.has_sc;
    float svp[4] = {S.vp[0][0], S.vp[0][1], S.vp[0][2], S.vp[0][3]};
    int shas_vp = S.has_vp;
    uint8_t svp_origin = S.vp_origin[0];
    uint8_t svp_sw[4]; memcpy(svp_sw, S.vp_sw[0], 4);
    uint32_t schmask = S.chmask.mask;
    ds_st sds = S.ds;
    poly_st spoly = S.poly;
    ms_st sms = S.ms;
    color_st scol = S.color;
    blend_st sblend[8]; memcpy(sblend, S.blend, sizeof sblend);
    uint32_t st_wmask[2] = {S.st_wmask[0], S.st_wmask[1]};
    int sdbnd = S.dbnd.on != 0;
    int srast = S.rast_discard != 0;
    int stf = S.tf_on != 0;
    int sdepth_clamp = S.depth_clamp != 0;
    int s_lop = scol.logic_op != NVN_LOGIC_OP_COPY;
    int rc_known_on = !g_rc_skip;
    int rc_skip = g_rc_skip;

    uint8_t clear_c[8]; memcpy(clear_c, R.clear_c, 8);
    uint8_t clear_d = R.clear_d != 0, clear_s = R.clear_s != 0;
    uint8_t disc_c[8]; memcpy(disc_c, R.discard_c, 8);
    uint8_t disc_d = R.discard_d != 0, disc_s = R.discard_s != 0;

    int32_t cur_pass = NVN_RG_NODE_NONE;
    int can_cont = rtc_on();
    int can_unb = can_cont && unb_on();
    int can_sub = can_cont && (rtsub_on() || rt_sub_depth_on());
    int can_ubd = ubd_on();
    int buf_alias_possible = global_aliases && (
        atomic_load_explicit(&g_sparse_n, memory_order_relaxed) != 0
        || atomic_load_explicit(&g_big_chunked_n, memory_order_relaxed) != 0
        || atomic_load_explicit(&g_rows_alias_n, memory_order_relaxed) != 0
        || atomic_load_explicit(&g_pool_overlap_n, memory_order_relaxed) != 0
        || atomic_load_explicit(&g_buftex_n, memory_order_relaxed) != 0);

    // Per-pass emitted-slot tracking + per-stage dirty masks:
    // - emitted_ubo[s] & emitted_tex_slots[s] record bindings ALREADY emitted onto cur_pass, so
    //   OP_BIND_PROGRAM switches within a pass never re-walk unchanged UBOs or texture slots!
    // - A new UBO address can name a different pool even within one 64 KB page.
    uint8_t prog_dirty_st = 0x1Fu;
    const prog_t *pending_vs[SRG_VS_BINDS];
    unsigned nvs = 0;
    uint16_t emitted_ubo[5] = {0};
    uint32_t emitted_tex_slots[5] = {0};
    uint16_t dirty_ssbo[5] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    uint8_t dirty_tex_hi = 0x1Fu;
    uint8_t bind_opaque_st = 0, img_opaque_st = 0;
    int pass_cw_dirty = 1, pass_ds_dirty = 1;
    int32_t copy_pass = NVN_RG_NODE_NONE;
    srg_programs refs = {0};
    __unsafe_unretained NvProg *cached_pr[5] = {nil};
    __unsafe_unretained NvShader *cached_sh[5] = {nil};
    __unsafe_unretained NvShader *cached_fs = nil;
    uint16_t cached_texu_ubo[5] = {0};
    uint16_t cached_cb_mask[5] = {0};
    uint32_t cached_rg_tex_mask[5] = {0};
    uint8_t cached_has_unk_buf[5] = {0};
    uint8_t active_st = 0, opaque_read_st = 0, opaque_write_st = 0, pool_st = 0;
    uint8_t cached_prog_opaque_st = 0;
    int cached_fs_known = 1;
    uint8_t cached_cw = 0;
    int cached_uses_ds = 0, cached_writes_d = 0, cached_writes_s = 0;

    op_cursor cur = { .p = entry, .ret_n = 0, .rest_i = 0, .bad = 0, .pass_multi = 1 };
    const uint8_t *p = NULL;
    op_hdr h;
    const void *a = NULL;

#define SRG_HAS_PEND_CLEAR() (clear_d || clear_s || disc_d || disc_s \
    || clear_c[0] || clear_c[1] || clear_c[2] || clear_c[3] || clear_c[4] || clear_c[5] || clear_c[6] || clear_c[7] \
    || disc_c[0] || disc_c[1] || disc_c[2] || disc_c[3] || disc_c[4] || disc_c[5] || disc_c[6] || disc_c[7])

#define SRG_FLUSH_CLEAR_ONLY(op_ptr, cdepth, cidx) do { \
        if (cur_pass == NVN_RG_NODE_NONE && shas_rt && SRG_HAS_PEND_CLEAR()) { \
            (void)srg_open_pass_node((op_ptr), (uint8_t)(cdepth), (uint16_t)(cidx), rc_known_on, &srt, \
                                     clear_c, &clear_d, &clear_s, disc_c, &disc_d, &disc_s, \
                                     global_aliases, 1); \
        } \
    } while (0)

#define SRG_CLOSE_PASS(end_ptr) do { \
        if (cur_pass != NVN_RG_NODE_NONE) { \
            g_srg.nodes[cur_pass].end_op = (end_ptr); \
            cur_pass = NVN_RG_NODE_NONE; \
            srt_sub = 0; \
        } \
        if (sunb) { srt = sunb_rt; sunb = 0; } \
    } while (0)

    unsigned budget = 65536;
    while (!g_srg.overflowed) {
        int prev_rest = cur.rest_i;
        // Fast inline straight-line op decode (avoids 50k+ non-inline op_next calls per frame).
        for (;;) {
            if (__builtin_expect(!cur.p, 0)) { cur.bad = 1; p = NULL; break; }
            p = cur.p;
            memcpy(&h, p, sizeof h);
            if (h.op != OP_END && (!budget-- || h.size < sizeof h)) { cur.bad = 1; p = NULL; break; }
            a = p + 8;
            if (__builtin_expect(h.op == OP_END, 0)) {
                if (cur.ret_n) cur.p = cur.ret[--cur.ret_n];
                else if (cur.rest_i < g_nrest) cur.p = (const uint8_t *)g_rest[cur.rest_i++];
                else { cur.p = NULL; p = NULL; break; }
                continue;
            }
            if (__builtin_expect(h.op == OP_JUMP, 0)) {
                memcpy(&cur.p, a, 8);
                continue;
            }
            if (__builtin_expect(h.op == OP_CALL, 0)) {
                uint64_t tgt; memcpy(&tgt, a, 8);
                if (cur.ret_n >= 8) { cur.bad = 1; p = NULL; break; }
                cur.ret[cur.ret_n++] = p + h.size;
                cur.p = (const uint8_t *)tgt;
                continue;
            }
            cur.p = p + h.size;
            break;
        }
        if (!p) break;
        uint16_t cmd_idx = (uint16_t)cur.rest_i;
        int crossed_rest = cur.rest_i != 0;
        if (crossed_rest) st.crossed_rest = 1;
        if (cur.rest_i != prev_rest) {
            // Separate passes cleanly across queued command buffers so reused g_rest commands always
            // have their own opening first_draw_op bound in op_map.
            SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, (uint16_t)prev_rest);
            SRG_CLOSE_PASS(p);
        } else if (sunb && !unb_keeps(h.op) && !(rc_skip && unb_skippable(h.op))) {
            SRG_CLOSE_PASS(p);
        }

        // The copy can force an encoder boundary. Only a subsequent tile
        // operation in that same pass can require the prefix to be reloaded.
        // An update at the end of a pass does not make its dead tiles live.
        if (cur_pass >= 0 && cur_pass == copy_pass && unb_skippable(h.op) && !rc_skip)
            g_srg.nodes[cur_pass].flags |= NVN_RG_NF_MAY_SPLIT;

        switch (h.op) {
            case OP_BEGIN:
            case OP_BIND_VATTR: case OP_BIND_VSTREAM: case OP_BIND_VBUF: case OP_BIND_VBUF1:
            case OP_BIND_SAMP:
            case OP_POLY_OFFSET: case OP_COPY_STRIDE: case OP_BLEND_COLOR:
            case OP_DEPTH_RANGE: case OP_PRIM_RESTART: case OP_ALPHA_REF: case OP_PUSH_CONST:
            case OP_PATCH_SIZE: case OP_LINE_WIDTH: case OP_TF_BIND: case OP_BIND_AS:
                break;

            case OP_DEPTH_CLAMP:
                sdepth_clamp = ((const p_depth_clamp *)a)->on != 0;
                break;
            case OP_DEPTH_BOUNDS:
                sdbnd = ((const p_depth_bounds *)a)->on != 0;
                pass_ds_dirty = 1;
                break;
            case OP_RAST_DISCARD:
                srast = ((const p_rast_discard *)a)->on != 0;
                pass_cw_dirty = 1; pass_ds_dirty = 1;
                break;
            case OP_SCISSOR:
                ssc = *(const p_scissor *)a; shas_sc = 1;
                break;
            case OP_VIEWPORTS: {
                const p_viewports *vp = a;
                if (vp->first == 0 && vp->n > 0) { memcpy(svp, vp->v[0], sizeof svp); svp_origin = vp->origin; }
                shas_vp = 1;
                break;
            }
            case OP_VP_SWIZZLE: {
                const p_vp_swizzle *sw = a;
                if (sw->first == 0 && sw->n > 0) memcpy(svp_sw, sw->sw[0], 4);
                break;
            }
            case OP_STENCIL: {
                const p_stencil *ss = a;
                if (ss->which == 1) {
                    if (ss->face & 1) st_wmask[0] = (uint32_t)ss->mask;
                    if (ss->face & 2) st_wmask[1] = (uint32_t)ss->mask;
                    pass_ds_dirty = 1;
                }
                break;
            }
            case OP_BIND_STATE: {
                const p_bind_state *b = a;
                if (b->kind == 0) { blend_st bs; memcpy(&bs, b->bytes, sizeof bs); if (bs.target < 8) sblend[bs.target] = bs; }
                else if (b->kind == 1) { memcpy(&scol, b->bytes, sizeof scol); s_lop = scol.logic_op != NVN_LOGIC_OP_COPY; pass_cw_dirty = 1; }
                else if (b->kind == 2) { chmask_st cm; memcpy(&cm, b->bytes, sizeof cm); schmask = cm.mask; pass_cw_dirty = 1; }
                else if (b->kind == 3) { memcpy(&sms, b->bytes, sizeof sms); pass_cw_dirty = 1; }
                else if (b->kind == 4) { memcpy(&spoly, b->bytes, sizeof spoly); }
                else if (b->kind == 5) { memcpy(&sds, b->bytes, sizeof sds); pass_ds_dirty = 1; }
                break;
            }
            case OP_SET_SAMP_POOL:
                st.samp_base = nvn_dpool_base(((const p_set_pool *)a)->pool, 0);
                break;
            case OP_SET_TEX_POOL: {
                int nb = nvn_dpool_base(((const p_set_pool *)a)->pool, 1);
                if (nb != st.tex_base) {
                    st.tex_base = nb;
                    memset(emitted_tex_slots, 0, sizeof emitted_tex_slots);
                    dirty_tex_hi = 0x1Fu;
                }
                break;
            }
            case OP_BIND_TEX1: {
                const p_bind_tex1 *bt = a;
                if ((unsigned)bt->stage < 6 && (unsigned)bt->slot < NTEX) {
                    const uint64_t *row = (st.tex_copied_mask >> bt->stage & 1) ? st.tex[bt->stage] : S.tex[bt->stage];
                    uint64_t nv = (uint32_t)bt->h;
                    if (row[bt->slot] != nv) {
                        if (!(st.tex_copied_mask >> bt->stage & 1)) {
                            memcpy(st.tex[bt->stage], S.tex[bt->stage], sizeof st.tex[0]);
                            st.tex_copied_mask |= (uint8_t)(1u << bt->stage);
                        }
                        st.tex[bt->stage][bt->slot] = nv;
                        if (bt->stage < 5) {
                            if (bt->slot < 31) emitted_tex_slots[bt->stage] &= ~(1u << bt->slot);
                            else dirty_tex_hi |= (uint8_t)(1u << bt->stage);
                        }
                    }
                }
                break;
            }
            case OP_BIND_TEX: {
                p_bind_handles t1; const p_bind_handles *b = bind_rec(h.op, a, &t1);
                if (b->n > 32 || !resource_range_fits(b->stage, b->first, b->n, NTEX)
                    || (b->defer && (!b->src || st.crossed_rest))) {
                    if ((unsigned)b->stage < 6) {
                        bind_opaque_st |= (uint8_t)(1u << b->stage);
                    }
                } else if (b->stage < 6) {
                    const uint64_t *src_h = b->defer ? (const uint64_t *)(uintptr_t)b->src : b->h;
                    const uint64_t *row = (st.tex_copied_mask >> b->stage & 1) ? st.tex[b->stage] : S.tex[b->stage];
                    uint32_t smask = 0;
                    for (int k = 0; k < b->n; k++) {
                        int sl = b->first + k;
                        if (row[sl] != src_h[k]) smask |= (sl < 31 ? (1u << sl) : (1u << 31));
                    }
                    if (smask) {
                        if (!(st.tex_copied_mask >> b->stage & 1)) {
                            memcpy(st.tex[b->stage], S.tex[b->stage], sizeof st.tex[0]);
                            st.tex_copied_mask |= (uint8_t)(1u << b->stage);
                        }
                        memcpy(&st.tex[b->stage][b->first], src_h, (size_t)b->n * 8u);
                        if (b->stage < 5) {
                            emitted_tex_slots[b->stage] &= ~(smask & 0x7FFFFFFFu);
                            if (smask & (1u << 31)) dirty_tex_hi |= (uint8_t)(1u << b->stage);
                        }
                    }
                }
                break;
            }
            case OP_BIND_IMG: {
                const p_bind_handles *b = a;
                if (b->n > 32 || !resource_range_fits(b->stage, b->first, b->n, 32)
                    || (b->defer && (!b->src || st.crossed_rest))) {
                    if ((unsigned)b->stage < 6) {
                        bind_opaque_st |= (uint8_t)(1u << b->stage);
                        img_opaque_st |= (uint8_t)(1u << b->stage);
                    }
                } else if (b->stage < 6) {
                    const uint64_t *src_h = b->defer ? (const uint64_t *)(uintptr_t)b->src : b->h;
                    const uint64_t *row = (st.img_copied_mask >> b->stage & 1) ? st.img[b->stage] : S.img[b->stage];
                    int changed = 0;
                    for (int k = 0; k < b->n; k++) {
                        if (row[b->first + k] != src_h[k]) { changed = 1; break; }
                    }
                    if (changed) {
                        if (!(st.img_copied_mask >> b->stage & 1)) {
                            memcpy(st.img[b->stage], S.img[b->stage], sizeof st.img[0]);
                            st.img_copied_mask |= (uint8_t)(1u << b->stage);
                        }
                        memcpy(&st.img[b->stage][b->first], src_h, (size_t)b->n * 8u);
                        if (b->stage < 5) dirty_tex_hi |= (uint8_t)(1u << b->stage);
                    }
                }
                break;
            }
            case OP_BIND_PROGRAM: {
                const p_bind_program *bp = a;
                if (bp->stages & 1) {
                    if (nvs == SRG_VS_BINDS) {
                        prog_dirty_st |= srg_bind_vertex(&st, pending_vs, nvs);
                        nvs = 0;
                    }
                    pending_vs[nvs++] = bp->prog;
                }
                for (unsigned m = effective_gfx_stages(bp->prog, bp->stages & ~1); m; m &= m - 1) {
                    unsigned s = __builtin_ctz(m);
                    if (st.bst[s] != bp->prog) {
                        st.bst[s] = bp->prog;
                        prog_dirty_st |= (uint8_t)(1u << s);
                        if (s == 1 && (cur_pass < 0 || !(g_srg.nodes[cur_pass].flags & NVN_RG_NF_WIDE_READ))) pass_cw_dirty = 1;
                    }
                }
                if (bp->stages & 0x20) st.bst[5] = bp->prog;
                break;
            }
            case OP_BIND_UBO: {
                const p_bind_buf *b = a;
                if ((unsigned)b->stage < 6 && (unsigned)b->index < 16) {
                    const p_bind_buf *cur_u = st.ubo_copied ? &st.ubo[b->stage][b->index] : &S.ubo[b->stage][b->index];
                    if (cur_u->addr != b->addr || cur_u->size != b->size) {
                        if (!st.ubo_copied) { memcpy(st.ubo, S.ubo, sizeof st.ubo); st.ubo_copied = 1; }
                        st.ubo[b->stage][b->index] = *b;
                        if (b->stage < 5) {
                            uint16_t bit = (uint16_t)(1u << b->index);
                            if (cached_texu_ubo[b->stage] & bit) dirty_tex_hi |= (uint8_t)(1u << b->stage);
                            emitted_ubo[b->stage] &= (uint16_t)~bit;
                        }
                    }
                }
                break;
            }
            case OP_BIND_UBO_SMALL: {
                const p_bind_ubo_small *b = a;
                if (b->stage < 6 && b->index < 16) {
                    const p_bind_buf *cur_u = st.ubo_copied ? &st.ubo[b->stage][b->index] : &S.ubo[b->stage][b->index];
                    if (cur_u->addr != b->addr || cur_u->size != b->size) {
                        if (!st.ubo_copied) { memcpy(st.ubo, S.ubo, sizeof st.ubo); st.ubo_copied = 1; }
                        p_bind_buf *d = &st.ubo[b->stage][b->index];
                        d->stage = (int32_t)b->stage; d->index = (int32_t)b->index; d->addr = b->addr; d->size = b->size;
                        if (b->stage < 5) {
                            uint16_t bit = (uint16_t)(1u << b->index);
                            if (cached_texu_ubo[b->stage] & bit) dirty_tex_hi |= (uint8_t)(1u << b->stage);
                            emitted_ubo[b->stage] &= (uint16_t)~bit;
                        }
                    }
                }
                break;
            }
            case OP_BIND_SSBO: {
                const p_bind_buf *b = a;
                if ((unsigned)b->stage < 6 && (unsigned)b->index < 16) {
                    const p_bind_buf *cur_s = st.ssbo_copied ? &st.ssbo[b->stage][b->index] : &S.ssbo[b->stage][b->index];
                    if (cur_s->addr != b->addr || cur_s->size != b->size) {
                        if (!st.ssbo_copied) { memcpy(st.ssbo, S.ssbo, sizeof st.ssbo); st.ssbo_copied = 1; }
                        st.ssbo[b->stage][b->index] = *b;
                        if (b->stage < 5) dirty_ssbo[b->stage] |= (uint16_t)(1u << b->index);
                    }
                }
                break;
            }
            case OP_RENDER_COND: {
                const p_render_cond *rc = a;
                if (rc->mode == 2) { rc_known_on = 1; rc_skip = 0; }
                else if (rc->mode == 3) { rc_known_on = 0; rc_skip = 1; }
                else { rc_known_on = 0; rc_skip = 0; }
                break;
            }
            case OP_FENCE_SYNC: case OP_SIGNAL_EVENT: {
                // NQ_FENCE stops queue lookahead. Direct command streams
                // can also carry a signal observed by a different queue.
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                int32_t sn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_SYNC, p, (uint8_t)cur.ret_n);
                if (sn >= 0) {
                    g_srg.nodes[sn].op_code = h.op;
                    g_srg.nodes[sn].cmd_idx = cmd_idx;
                    g_srg.nodes[sn].flags = NVN_RG_NF_SYNC_HARD_STOP | (crossed_rest ? NVN_RG_NF_CROSSED_REST : 0u);
                }
                break;
            }
            case OP_RESET_COUNTER: {
                uint64_t t = 0; memcpy(&t, a, 8);
                if ((t & ~(3ull << 62)) == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) SRG_CLOSE_PASS(p);
                break;
            }
            case OP_REPORT_COUNTER: {
                uint64_t t = 0, ad = 0; memcpy(&t, a, 8); memcpy(&ad, (const uint8_t *)a + 8, 8);
                srg_dirty_add(&st, ad, 16);
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                if ((t & ~(3ull << 62)) == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) SRG_CLOSE_PASS(p);
                break;
            }
            case OP_REPORT_VALUE: {
                const p_report_value *rv = a;
                srg_dirty_add(&st, rv->addr, 4);
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                break;
            }
            case OP_BARRIER: {
                uint32_t bits = 0;
                if (h.size >= 12) memcpy(&bits, a, 4);
                if (cur_pass != NVN_RG_NODE_NONE) {
                    nvn_rg_node_t *nd = &g_srg.nodes[cur_pass];
                    nd->flags |= NVN_RG_NF_SYNC_BARRIER;
                    nd->barrier_bits |= bits;
                    int order = (bits & (NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT)) != 0;
                    if ((nd->flags & NVN_RG_NF_WIDE_READ) && (order || (bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT))) {
                        // An unknown write can split at this barrier, but is
                        // not evidence that replay actually closes the pass.
                        nd->flags |= NVN_RG_NF_MAY_SPLIT;
                    } else if ((nd->flags & NVN_RG_NF_SHADER_WRITE) && (order || (bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT))) {
                        SRG_CLOSE_PASS(p);
                        int32_t bn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_SYNC, p, (uint8_t)cur.ret_n);
                        if (bn >= 0) {
                            g_srg.nodes[bn].op_code = h.op;
                            g_srg.nodes[bn].cmd_idx = cmd_idx;
                            g_srg.nodes[bn].barrier_bits = bits;
                            g_srg.nodes[bn].flags = NVN_RG_NF_SYNC_BARRIER | (crossed_rest ? NVN_RG_NF_CROSSED_REST : 0u);
                        }
                    }
                } else {
                    int32_t bn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_SYNC, p, (uint8_t)cur.ret_n);
                    if (bn >= 0) {
                        g_srg.nodes[bn].op_code = h.op;
                        g_srg.nodes[bn].cmd_idx = cmd_idx;
                        g_srg.nodes[bn].barrier_bits = bits;
                        g_srg.nodes[bn].flags = NVN_RG_NF_SYNC_BARRIER | (crossed_rest ? NVN_RG_NF_CROSSED_REST : 0u);
                        if (bits & ~(uint32_t)CSH_BAR) g_srg.nodes[bn].flags |= NVN_RG_NF_SYNC_HARD_STOP;
                    }
                }
                break;
            }
            case OP_SET_RT: {
                const p_set_rt *nr = a;
                int nr_empty = !nr->depth;
                for (int k = 0; k < nr->n && k < 8 && nr_empty; k++) if (nr->color[k]) nr_empty = 0;
                int has_pend_c = clear_d || clear_s;
                for (int k = 0; k < 8; k++) has_pend_c |= clear_c[k];
                if (nr_empty && cur_pass != NVN_RG_NODE_NONE && !has_pend_c && can_unb) {
                    sunb = 1; sunb_rt = *nr;
                    break;
                }
                if (sunb) sunb = 0;
                if (cur_pass != NVN_RG_NODE_NONE && !nr_empty && !has_pend_c && can_cont) {
                    const p_set_rt *base_rt = srt_sub ? &srt_super : &srt;
                    if (rt_same(base_rt, nr)) {
                        srt = *nr; srt_sub = 0;
                        pass_cw_dirty = 1; pass_ds_dirty = 1;
                        break;
                    }
                    if (can_sub && rt_prefix(base_rt, nr)) {
                        if (!srt_sub) srt_super = srt;
                        srt = *nr; srt_sub = 1;
                        g_srg.nodes[cur_pass].flags |= NVN_RG_NF_IS_PREFIX_SUB;
                        pass_cw_dirty = 1; pass_ds_dirty = 1;
                        break;
                    }
                }
                // Like mtl_exec, keep the old encoder until a non-skipped
                // command uses the new targets. A -> B -> A alone must not
                // turn a later draw on A into a new load action.
                if (cur_pass >= 0 && !has_pend_c && can_unb) {
                    sunb = 1;
                    sunb_rt = *nr;
                    break;
                }
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                srt = *nr; shas_rt = 1;
                pass_cw_dirty = 1; pass_ds_dirty = 1;
                memset(disc_c, 0, sizeof disc_c); disc_d = 0; disc_s = 0;
                break;
            }
            case OP_CLEAR_COLOR: {
                if (rc_skip) break;
                const p_clear_color *c = a;
                if (c->index < 0 || c->index >= srt.n || !srt.color[c->index]) break;
                const tex_t *ct = srt.color[c->index];
                int full = rc_known_on && c->mask == 0xf && sd_scissor_full(ct, &srt.cview[c->index], srt.has_cview[c->index], shas_sc, ssc);
                if (cur_pass != NVN_RG_NODE_NONE) {
                    // Mid-pass color clear (triangle): writes slot c->index without being a pass load clear.
                    nvn_rg_node_t *nd = &g_srg.nodes[cur_pass];
                    nd->att[c->index].written = 1;
                    nd->att[c->index].used = 1;
                    nd->att[c->index].discarded_mid = 0;
                } else if (full) {
                    clear_c[c->index] = 1; disc_c[c->index] = 0;
                } else {
                    // Scissored / partial mask clear before pass opens: opens a partial-write pass.
                    int32_t pi = srg_open_pass_node(p, (uint8_t)cur.ret_n, cmd_idx, rc_known_on, &srt,
                                                    clear_c, &clear_d, &clear_s, disc_c, &disc_d, &disc_s,
                                                    global_aliases, 0);
                    if (pi >= 0) {
                        cur_pass = pi;
                        g_srg.nodes[pi].att[c->index].written = 1;
                        g_srg.nodes[pi].att[c->index].used = 1;
                    }
                }
                break;
            }
            case OP_CLEAR_DS: {
                if (rc_skip) break;
                const p_clear_ds *c = a;
                if (!srt.depth) break;
                const tex_t *dt = srt.depth;
                int full = rc_known_on && sd_scissor_full(dt, &srt.dview, srt.has_dview, shas_sc, ssc);
                unsigned sm = (unsigned)c->stencil_mask & 0xffu;
                if (full && (!sm || sm == 0xffu)) {
                    // Full DS clear splits an open pass (matching mtl_exec OP_CLEAR_DS) and becomes next pass's load action.
                    if (cur_pass != NVN_RG_NODE_NONE) {
                        g_srg.nodes[cur_pass].flags |= NVN_RG_NF_HAS_DS_CLEAR;
                        SRG_CLOSE_PASS(p);
                    }
                    if (c->depth_mask) { clear_d = 1; disc_d = 0; }
                    if (sm) { clear_s = 1; disc_s = 0; }
                } else {
                    // Partial DS clear (triangle).
                    if (cur_pass == NVN_RG_NODE_NONE) {
                        if (c->depth_mask && sm && sm != 0xffu && full) clear_d = 1;
                        cur_pass = srg_open_pass_node(p, (uint8_t)cur.ret_n, cmd_idx, rc_known_on, &srt,
                                                      clear_c, &clear_d, &clear_s, disc_c, &disc_d, &disc_s,
                                                      global_aliases, 0);
                    }
                    if (cur_pass >= 0) {
                        nvn_rg_node_t *nd = &g_srg.nodes[cur_pass];
                        nd->flags |= NVN_RG_NF_HAS_DS_CLEAR;
                        if (c->depth_mask) { nd->att[8].written = 1; nd->att[8].used = 1; nd->att[8].discarded_mid = 0; }
                        if (sm) { nd->att[9].written = 1; nd->att[9].used = 1; nd->att[9].discarded_mid = 0; }
                    }
                }
                break;
            }
            case OP_DISCARD_COLOR: {
                if (!discard_on() || !rc_known_on) break;
                const p_discard_color *c = a;
                if (c->index < 0 || c->index >= srt.n || !srt.color[c->index]) break;
                if (cur_pass != NVN_RG_NODE_NONE) {
                    g_srg.nodes[cur_pass].att[c->index].discarded_mid = 1;
                    pass_cw_dirty = 1;
                } else {
                    clear_c[c->index] = 0; disc_c[c->index] = 1;
                }
                break;
            }
            case OP_DISCARD_DS: {
                if (!discard_on() || !rc_known_on || !srt.depth) break;
                if (cur_pass != NVN_RG_NODE_NONE) {
                    g_srg.nodes[cur_pass].att[8].discarded_mid = 1;
                    g_srg.nodes[cur_pass].att[9].discarded_mid = 1;
                    pass_ds_dirty = 1;
                } else {
                    clear_d = 0; clear_s = 0; disc_d = 1; disc_s = 1;
                }
                break;
            }
            case OP_DRAW: case OP_DRAW_IDX: case OP_MULTI_DRAW: {
                if (rc_skip) break;
                if (!shas_rt) break;
                p_draw tdw; p_draw_idx tdi;
                const p_draw *dw = (h.op == OP_DRAW) ? draw_rec(a, h.size, &tdw) : NULL;
                const p_draw_idx *di = (h.op == OP_DRAW_IDX) ? draw_idx_rec(a, h.size, &tdi) : NULL;
                int is_mesh = dw && DM_IS_MESH_TASKS(dw->prim);
                int is_ind = (dw && (dw->ind || dw->mdi_cnt)) || (di && (di->ind || di->mdi_cnt)) || (h.op == OP_MULTI_DRAW);
                if (!is_ind && ((dw && dw->count <= 0) || (di && di->count <= 0))) break;

                int opened_here = 0;
                if (cur_pass == NVN_RG_NODE_NONE) {
                    cur_pass = srg_open_pass_node(p, (uint8_t)cur.ret_n, cmd_idx, rc_known_on, &srt,
                                                  clear_c, &clear_d, &clear_s, disc_c, &disc_d, &disc_s,
                                                  global_aliases, 0);
                    if (cur_pass < 0) break;
                    opened_here = 1;
                }
                // A partial clear also opens a pass. Its first draw must emit
                // all bindings and recompute writes even if nothing changed.
                if (!g_srg.nodes[cur_pass].first_draw_op) {
                    g_srg.nodes[cur_pass].first_draw_op = p;
                    if (!opened_here) nvn_rg_bind_op(&g_srg, p, cur_pass);
                    memset(emitted_ubo, 0, sizeof emitted_ubo);
                    memset(emitted_tex_slots, 0, sizeof emitted_tex_slots);
                    for (int s = 0; s < 5; s++) dirty_ssbo[s] = 0xFFFFu;
                    dirty_tex_hi = 0x1Fu;
                    pass_cw_dirty = 1; pass_ds_dirty = 1;
                }

                nvn_rg_node_t *nd = &g_srg.nodes[cur_pass];
                uint32_t draw_ord = ++nd->draw_count;
                if (!rc_known_on) nd->flags |= NVN_RG_NF_COND_UNKNOWN;
                if (is_mesh) nd->flags |= NVN_RG_NF_MESH_TASKS;
                if (is_ind) nd->flags |= NVN_RG_NF_INDIRECT;
                if (stf) nd->flags |= NVN_RG_NF_TRANSFORM_FB;

                // Scissor union tracking for O(1) rpa_scan replacement.
                if (shas_sc) {
                    uint32_t sw = (uint32_t)MAX((long)ssc.x + ssc.w, 1l);
                    uint32_t sh = (uint32_t)MAX((long)ssc.y + ssc.h, 1l);
                    if (sw > nd->scissor_max_w) nd->scissor_max_w = sw;
                    if (sh > nd->scissor_max_h) nd->scissor_max_h = sh;
                } else {
                    nd->scissor_bounded = 0;
                }

                // Mesh work may use translated stages absent from the bound
                // program. Conditional and opaque regions cannot supply a
                // complete static footprint either. Summarize them, bounding
                // the work on high-fanout passes as well. A summarized tail
                // may write any storage, including a future indirect handle.
                // Keep shadow bindings current for the next pass and retain
                // the exact depth, scissor and color-mask state below.
                int summarized = (nd->flags & NVN_RG_NF_WIDE_READ) != 0;
                const unsigned opaque_rw = NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE;
                if (!summarized && ((nd->flags & (NVN_RG_NF_MESH_TASKS | NVN_RG_NF_TRANSFORM_FB)) ||
                    (draw_ord > 1 && ((nd->flags & opaque_rw) == opaque_rw ||
                                      (nd->flags & NVN_RG_NF_COND_UNKNOWN))) ||
                    nd->edge_hi - nd->edge_lo >= 256)) {
                    nd->flags |= NVN_RG_NF_WIDE_READ | NVN_RG_NF_OPAQUE_READ |
                                 NVN_RG_NF_OPAQUE_WRITE;
                    for (int i = 0; i < NVN_RG_MAX_ATT; ++i) nd->att[i].ov_ok = 0;
                    st.dirty_all = 1;
                    pass_cw_dirty = 1;
                    summarized = 1;
                }
                if (summarized && (nd->flags & (NVN_RG_NF_LATE_POOL | NVN_RG_NF_MESH_TASKS |
                                                NVN_RG_NF_TRANSFORM_FB | NVN_RG_NF_COND_UNKNOWN)))
                    goto track_writes;

                // Resolve bound shaders only for stages whose program pointer changed; cache per-stage
                // binding masks (ab_gmem_cb_mask, rg_tex_mask, dsr_ubo_mask, has_unk_buf, opaque flags).
                if (nvs) {
                    prog_dirty_st |= srg_bind_vertex(&st, pending_vs, nvs);
                    nvs = 0;
                }
                if (prog_dirty_st) {
                    for (uint32_t m = prog_dirty_st; m; m &= m - 1u) {
                        int s = __builtin_ctz(m);
                        cached_sh[s] = nil;
                        cached_texu_ubo[s] = 0;
                        cached_cb_mask[s] = 0;
                        cached_rg_tex_mask[s] = 0;
                        cached_has_unk_buf[s] = 0;
                        active_st &= ~(1u << s);
                        pool_st &= ~(1u << s);
                        opaque_read_st &= ~(1u << s);
                        opaque_write_st &= ~(1u << s);
                        cached_prog_opaque_st &= (uint8_t)~(1u << s);
                        if (s == 1) { cached_fs = nil; cached_fs_known = !st.bst[1]; }
                        const prog_t *bp = st.bst[s];
                        if (!bp) {
                            cached_pr[s] = nil;
                            if (s == 0) cached_prog_opaque_st |= 1u;
                            continue;
                        }
                        if (!bp->serial) { cached_pr[s] = nil; cached_prog_opaque_st |= (uint8_t)(1u << s); continue; }
                        cached_pr[s] = (__bridge NvProg *)srg_walk_program(&refs, bp->serial, s);
                        __unsafe_unretained NvProg *pr = cached_pr[s];
                        if (!pr) { cached_prog_opaque_st |= (uint8_t)(1u << s); continue; }
                        __unsafe_unretained NvShader *sh = pr->sh[s];
                        cached_sh[s] = sh;
                        if (s == 1) { cached_fs = sh; cached_fs_known = 1; }
                        if (sh) {
                            sh_lists(sh);
                            cached_texu_ubo[s] = sh->dsr_ubo_bad ? 0xFFFFu : sh->dsr_ubo_mask;
                            cached_cb_mask[s] = sh->ab_gmem_cb_mask;
                            cached_rg_tex_mask[s] = sh->rg_tex_mask;
                            cached_has_unk_buf[s] = sh->has_unk_buf;
                            active_st |= (uint8_t)(1u << s);
                            if (sh->rf.pool || (sh->rf.bindless && !sh->rf.nb)) pool_st |= (uint8_t)(1u << s);
                            uint8_t kind = sh->lc_kind ? sh->lc_kind : lc_classify_sh(sh);
                            if (kind > 2 || sh->rf.dyn || sh->rf.pool || (sh->rf.bindless && !sh->rf.nb)) {
                                opaque_read_st |= (uint8_t)(1u << s);
                                if (sh->rf.img_pool_rw || sh_has_gmem(sh)) opaque_write_st |= (uint8_t)(1u << s);
                            }
                            if (sh->has_unk_buf) dirty_ssbo[s] = 0xFFFFu;
                            if (sh->rg_tex_mask & (1u << 31)) dirty_tex_hi |= (uint8_t)(1u << s);
                        }
                    }
                    prog_dirty_st = 0;
                }
                if (pool_st && draw_ord > 1) nd->flags |= NVN_RG_NF_LATE_POOL;
                if (summarized) goto track_writes;
                {
                    uint32_t draw_edge_lo = nd->edge_hi;
                    if (cached_prog_opaque_st | opaque_read_st | (bind_opaque_st & active_st))
                        nd->flags |= NVN_RG_NF_OPAQUE_READ;
                    if (opaque_write_st | (img_opaque_st & active_st))
                        nd->flags |= NVN_RG_NF_OPAQUE_WRITE | NVN_RG_NF_SHADER_WRITE;
                    int any_tex_emitted = 0;
                    for (unsigned stages = active_st; stages; stages &= stages - 1) {
                        int s = __builtin_ctz(stages);
                        __unsafe_unretained NvShader *sh = cached_sh[s];
                        uint16_t um = buf_alias_possible ? (uint16_t)((~emitted_ubo[s]) & cached_cb_mask[s]) : 0u;
                        uint16_t sm = cached_has_unk_buf[s] ? dirty_ssbo[s] : 0u;
                        uint32_t rtm = cached_rg_tex_mask[s];
                        uint32_t tm = ((~emitted_tex_slots[s]) & rtm & 0x7FFFFFFFu)
                                    | (((dirty_tex_hi >> s) & 1u) ? (rtm & (1u << 31)) : 0u);
                        if (um | sm | tm) {
                            srg_add_stage_edges(&st, cur_pass, s, sh, global_aliases,
                                                buf_alias_possible, 1, um, sm, tm);
                            emitted_ubo[s] |= um;
                            emitted_tex_slots[s] |= (tm & 0x7FFFFFFFu);
                            if (sm) dirty_ssbo[s] = 0;
                            if (tm) {
                                any_tex_emitted = 1;
                                if (tm & (1u << 31)) dirty_tex_hi &= (uint8_t)~(1u << s);
                            }
                        }
                    }

                    // Fullscreen overwrite check on the very first draw of a pass (unlocks downstream dead-store & memoryless!).
                    // Must run BEFORE setting att[i].written = 1 for this draw so load_kind == NVN_RG_LOAD_LOAD is still intact.
                    if (__builtin_expect(opened_here && cached_pr[0] && cached_pr[0]->sh[1] == cached_fs && !is_mesh, 0)) {
                        fdc_state state = {&srt, &spoly, &sds, &sms, &scol, sblend, shas_vp ? svp : NULL, svp_sw,
                                           schmask, svp_origin, sdbnd, srast, stf, sdepth_clamp, shas_sc ? &ssc : NULL};
                        if (!cached_sh[2] && !cached_sh[3] && !cached_sh[4])
                            srg_check_first_draw_overwrite(cur_pass, cached_pr[0], dw, di, &state, draw_edge_lo);
                    }

                    // Soundness guard against mid-pass feedback splits (fb_prepare / fb_pool_depth):
                    // if a draw reads an attachment of this pass or uses a bindless pool while depth is bound,
                    // prevent promoting that attachment to memoryless at pass-open time.
                    if ((any_tex_emitted || opened_here) && cached_fs && cached_fs->rf.pool && srt.depth) {
                        nd->att[8].ov_ok = 0;
                        nd->att[9].ov_ok = 0;
                    }
                    if (__builtin_expect(nd->edge_hi > draw_edge_lo, 0)) {
                        for (uint32_t ei = draw_edge_lo; ei < nd->edge_hi; ei++) {
                            const nvn_rg_res_t *er = &g_srg.res[g_srg.edges[ei].res_id];
                            if (er->kind != NVN_RG_RES_TEX && !er->is_sparse && !er->is_aliased) continue;
                            for (int s = 0; s < NVN_RG_MAX_ATT; s++) {
                                if (nd->att[s].res_id != NVN_RG_RES_NONE && nd->att[s].ov_ok
                                    && nvn_rg_res_storage_overlap(&g_srg.res[nd->att[s].res_id], er)) {
                                    nd->att[s].ov_ok = 0;
                                }
                            }
                        }
                    }
                }

            track_writes:
                // Depth/stencil read & write tracking (unwritten_mask + last_depth_write_ord).
                if (pass_ds_dirty || opened_here) {
                    cached_uses_ds = 0; cached_writes_d = 0; cached_writes_s = 0;
                    if (!srast && srt.depth) {
                        cached_uses_ds = ds_draw_uses(&sds, sdbnd) != 0;
                        cached_writes_d = (sds.dt && sds.dw);
                        cached_writes_s = sds.st && (st_wmask[0] || st_wmask[1])
                            && (sds.fail_f != NVN_STENCIL_OP_KEEP || sds.zfail_f != NVN_STENCIL_OP_KEEP || sds.zpass_f != NVN_STENCIL_OP_KEEP
                                || sds.fail_b != NVN_STENCIL_OP_KEEP || sds.zfail_b != NVN_STENCIL_OP_KEEP || sds.zpass_b != NVN_STENCIL_OP_KEEP);
                        if (cached_uses_ds) { nd->att[8].used = 1; nd->att[9].used = 1; }
                        if (cached_writes_d) { nd->att[8].written = 1; nd->att[8].discarded_mid = 0; }
                        if (cached_writes_s) { nd->att[9].written = 1; nd->att[9].discarded_mid = 0; }
                    }
                    pass_ds_dirty = 0;
                }
                if (cached_writes_d || cached_writes_s) nd->last_depth_write_ord = draw_ord;

                // Color write tracking (for unwritten_mask + discarded_mid clearing).
                // Match unwritten_c_scan: mesh-task draws treat fs_known=0 while still honoring chmask==0 / rast_discard.
                if (pass_cw_dirty || opened_here) {
                    cached_cw = unwritten_c_draw_writes(schmask, srast, sms.cov2color_en, s_lop, &srt, summarized ? nil : cached_fs, (summarized || is_mesh) ? 0 : cached_fs_known);
                    for (uint32_t m = cached_cw; m; m &= m - 1u) {
                        int i = __builtin_ctz(m);
                        nd->att[i].written = 1;
                        nd->att[i].used = 1;
                        nd->att[i].discarded_mid = 0;
                    }
                    pass_cw_dirty = 0;
                }
                break;
            }
            case OP_DISPATCH: {
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                const p_dispatch *dp = a;
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COMPUTE, p, (uint8_t)cur.ret_n);
                if (cn < 0) break;
                g_srg.nodes[cn].op_code = h.op;
                g_srg.nodes[cn].cmd_idx = cmd_idx;
                g_srg.nodes[cn].end_op = p + h.size;
                if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                if (dp->ind) g_srg.nodes[cn].flags |= NVN_RG_NF_INDIRECT;
                NvProg *pr = st.bst[5] ? srg_peek_prog_ref(st.bst[5]->serial) : nil;
                NvShader *cs = pr ? pr->sh[5] : nil;
                if (bind_opaque_st & (1u << 5)) g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_READ;
                if (img_opaque_st & (1u << 5)) g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_WRITE;
                if (!cs || cs->builtin) {
                    g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE;
                } else {
                    srg_add_stage_edges(&st, cn, 5, cs, global_aliases, buf_alias_possible, 0, 0xFFFFu, 0xFFFFu, UINT32_MAX);
                }
                break;
            }
            case OP_CLEAR_TEX: {
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                const p_clear_tex *ct = a;
                int32_t tn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_CLEAR_TEX, p, (uint8_t)cur.ret_n);
                if (tn < 0) break;
                g_srg.nodes[tn].op_code = h.op;
                g_srg.nodes[tn].cmd_idx = cmd_idx;
                g_srg.nodes[tn].end_op = p + h.size;
                if (crossed_rest) g_srg.nodes[tn].flags |= NVN_RG_NF_CROSSED_REST;
                if (!rc_known_on) g_srg.nodes[tn].flags |= NVN_RG_NF_COND_UNKNOWN;
                if (!ct->tex || ct->tex->magic != MAGIC('T', 'E', 'X', 0)) {
                    g_srg.nodes[tn].flags |= NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE;
                    break;
                }
                view_t cv = ct->view;
                int hv = ct->has_view;
                uint32_t clv = hv && cv.set_levels ? (uint32_t)cv.base_level : 0u;
                uint32_t csl = (hv && cv.set_layers ? (uint32_t)cv.min_layer : 0u) + (uint32_t)MAX(ct->r.zoffset, 0);
                uint32_t cnz = ct->r.depth > 0 ? (uint32_t)ct->r.depth : 1u;
                uint32_t lw = 0, lh = 0; tex_lsize(ct->tex, MIN(clv, 32u), &lw, &lh, NULL);
                int full = rc_known_on && (ct->mask & 0xf) == 0xf && ct->r.xoffset <= 0 && ct->r.yoffset <= 0
                        && (int64_t)ct->r.xoffset + ct->r.width >= (int64_t)lw
                        && (int64_t)ct->r.yoffset + ct->r.height >= (int64_t)lh;
                nvn_rg_res_t tr;
                uint32_t fmt = hv && cv.set_format ? (uint32_t)cv.format : (uint32_t)ct->tex->d.format;
                srg_classify_tex(ct->tex, clv, csl, cnz, fmt, 0, global_aliases,
                                 srg_tex_metadata(ct->tex, 0), &tr, NULL, NULL);
                if (tr.is_opaque) {
                    full = 0;
                    g_srg.nodes[tn].flags |= NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE;
                }
                int32_t rid = nvn_rg_intern_res(&g_srg, &tr);
                if (rid >= 0) {
                    uint32_t acc = NVN_RG_ACC_WRITE | (full ? NVN_RG_ACC_FULL_KILL : 0u)
                                 | (tr.is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u);
                    nvn_rg_add_edge(&g_srg, tn, rid, acc);
                }
                break;
            }
            case OP_UPDATE_UB: {
                uint64_t dst = 0, n = 0; memcpy(&dst, a, 8); memcpy(&n, (const uint8_t *)a + 8, 8);
                srg_dirty_add(&st, dst, n);
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                if (cur_pass != NVN_RG_NODE_NONE && can_ubd) {
                    copy_pass = cur_pass;
                    if (g_srg.nodes[cur_pass].flags & NVN_RG_NF_WIDE_READ) break;
                    int32_t dr = srg_intern_buf(dst, n, global_aliases, 0);
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cur_pass, dr, NVN_RG_ACC_WRITE);
                    break;
                }
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t dr = srg_intern_buf(dst, n, global_aliases, 0);
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                }
                break;
            }
            case OP_COPY_B2B: {
                uint64_t s_ = 0, d = 0, n = 0;
                memcpy(&s_, a, 8); memcpy(&d, (const uint8_t *)a + 8, 8); memcpy(&n, (const uint8_t *)a + 16, 8);
                srg_dirty_add(&st, d, n);
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                if (cur_pass != NVN_RG_NODE_NONE && can_ubd && n && n <= UBQ_MAX) {
                    // sub_copy_defer_ub checks GPU writes, conflicts, CPU access
                    // and queue capacity at replay. Size alone proves nothing.
                    copy_pass = cur_pass;
                    int32_t sr = srg_intern_buf(s_, n, global_aliases, 0);
                    int32_t dr = srg_intern_buf(d, n, global_aliases, 0);
                    if (sr >= 0) nvn_rg_add_edge(&g_srg, cur_pass, sr, NVN_RG_ACC_READ);
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cur_pass, dr, NVN_RG_ACC_WRITE);
                    break;
                }
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t sr = srg_intern_buf(s_, n, global_aliases, 0);
                    int32_t dr = srg_intern_buf(d, n, global_aliases, 0);
                    if (sr >= 0) nvn_rg_add_edge(&g_srg, cn, sr, NVN_RG_ACC_READ | (g_srg.res[sr].is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u));
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                }
                break;
            }
            case OP_CLEAR_BUF: {
                const p_clear_buf *cb = a;
                srg_dirty_add(&st, cb->addr, cb->size);
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t dr = srg_intern_buf(cb->addr, cb->size, global_aliases, 0);
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                }
                break;
            }
            case OP_COPY_T2T: {
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                const p_copy_t2t *c = a;
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t sr = srg_intern_tex(c->src, &c->sv, c->has_sv, 0, global_aliases, NULL);
                    int32_t dr = srg_intern_tex(c->dst, &c->dv, c->has_dv, 0, global_aliases, NULL);
                    if (sr >= 0) nvn_rg_add_edge(&g_srg, cn, sr, NVN_RG_ACC_READ | (g_srg.res[sr].is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u));
                    else g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_READ;
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                    else g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_WRITE;
                }
                break;
            }
            case OP_COPY_B2T: {
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                const p_copy_b2t *c = a;
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t sr = srg_intern_buf(c->src, 0, global_aliases, 0);
                    int32_t dr = srg_intern_tex(c->tex, &c->view, c->has_view, 0, global_aliases, NULL);
                    if (sr >= 0) nvn_rg_add_edge(&g_srg, cn, sr, NVN_RG_ACC_READ | (g_srg.res[sr].is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u));
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                    else g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_WRITE;
                }
                break;
            }
            case OP_COPY_T2B: {
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                const p_copy_b2t *c = a;
                srg_dirty_add(&st, c->src, 0);
                st.dirty_all = 1;
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                int32_t cn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COPY, p, (uint8_t)cur.ret_n);
                if (cn >= 0) {
                    g_srg.nodes[cn].op_code = h.op;
                    g_srg.nodes[cn].cmd_idx = cmd_idx;
                    if (crossed_rest) g_srg.nodes[cn].flags |= NVN_RG_NF_CROSSED_REST;
                    int32_t sr = srg_intern_tex(c->tex, &c->view, c->has_view, 0, global_aliases, NULL);
                    int32_t dr = srg_intern_buf(c->src, 0, global_aliases, 0);
                    if (sr >= 0) nvn_rg_add_edge(&g_srg, cn, sr, NVN_RG_ACC_READ | (g_srg.res[sr].is_aliased ? NVN_RG_ACC_ALIAS_READ : 0u));
                    else g_srg.nodes[cn].flags |= NVN_RG_NF_OPAQUE_READ;
                    if (dr >= 0) nvn_rg_add_edge(&g_srg, cn, dr, NVN_RG_ACC_WRITE | (g_srg.res[dr].is_aliased ? NVN_RG_ACC_ALIAS_WRITE : 0u));
                }
                break;
            }
            default: {
                // OP_DRAW_TEX, OP_DLSS, OP_RT_DISPATCH, OP_AS_BUILD, OP_AS_COPY, OP_TF_STATE, etc.: hard sync stop.
                if (h.op == OP_TF_STATE) {
                    const p_tf_state *ts = a;
                    stf = (ts->what == 0 || ts->what == 3);
                }
                SRG_FLUSH_CLEAR_ONLY(p, cur.ret_n, cmd_idx);
                SRG_CLOSE_PASS(p);
                int32_t sn = nvn_rg_add_node(&g_srg, NVN_RG_NODE_SYNC, p, (uint8_t)cur.ret_n);
                if (sn >= 0) {
                    g_srg.nodes[sn].op_code = h.op;
                    g_srg.nodes[sn].cmd_idx = cmd_idx;
                    g_srg.nodes[sn].flags = NVN_RG_NF_SYNC_HARD_STOP | NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE
                                          | (crossed_rest ? NVN_RG_NF_CROSSED_REST : 0u);
                }
                st.dirty_all = 1;
                for (int s = 0; s < 5; s++) if (cached_texu_ubo[s]) dirty_tex_hi |= (uint8_t)(1u << s);
                break;
            }
        }
    }
    if (cur.bad || cur.p || g_srg.overflowed) {
        // A truncated pass can hide a later write or read. Publish no plan
        // or forward batch reuse until the whole walk succeeded.
        g_srg.overflowed = 1;
        g_srg_ncmds = 0;
    } else {
        SRG_FLUSH_CLEAR_ONLY(NULL, 0, (uint16_t)cur.rest_i);
        SRG_CLOSE_PASS(NULL);
    }

#undef SRG_HAS_PEND_CLEAR
#undef SRG_FLUSH_CLEAR_ONLY
#undef SRG_CLOSE_PASS

    uint64_t walked = commit_now();
    nvn_rg_analyze(&g_srg);
    if (g_srg.valid) {
        uint64_t done = commit_now();
        g_srg_stats.queued += (unsigned)(nc - 1);
        g_srg_stats.ops_walked += 65536 - budget;
        g_srg_stats.edges_built += g_srg.n_edges;
        g_srg_stats.resources_built += g_srg.n_res;
        g_srg_stats.solve_ns += done - walked;
        g_srg_alias_dirty = g_srg.final_alias_dirty;
        g_srg_stats.submissions++;
        g_srg_stats.nodes_built += g_srg.n_nodes;
        g_srg_stats.passes_built += g_srg.analyzed_passes;
        g_srg_stats.build_ns += done - t0;
    }
}

// ---------- O(1) Runtime Pass Queries ----------

static int srg_node_matches_current_rt(const nvn_rg_node_t *nd) {
    if (!nd || nd->kind != NVN_RG_NODE_PASS || !R.has_rt) return 0;
    int rph_ok = (g_rph_skip_n == 1 && !g_rph_active_end && !g_rph_in
                  && g_srg_rph_p1_op && g_srg_rph_p1_op == nd->first_draw_op);
    if ((g_rph_skip_n && !rph_ok) || g_rph_active_end || g_rph_in || g_rt_sub || g_sm_pass || g_fsp_pass || g_rp_layered) return 0;
    // The standalone compute scan can move more dispatches than the
    // graph planned. Its store proof only covers the planned continuation.
    for (int i = 0; i < g_csh_n; i++) {
        int32_t moved = nvn_rg_find_node(&g_srg, g_csh_op[i]);
        if (moved <= nd - g_srg.nodes || moved >= nd->hoist_p2_node) return 0;
    }
    int nc = R.rt.n < 8 ? R.rt.n : 8;
    for (int i = 0; i < nc; i++) {
        const tex_t *t = R.rt.color[i];
        int32_t rid = nd->att[i].res_id;
        if (!t && rid == NVN_RG_RES_NONE) continue;
        if (!t || rid == NVN_RG_RES_NONE) return 0;
        const nvn_rg_res_t *r = &g_srg.res[rid];
        uint32_t lv = R.rt.has_cview[i] && R.rt.cview[i].set_levels ? (uint32_t)R.rt.cview[i].base_level : 0u;
        uint32_t sl = R.rt.has_cview[i] && R.rt.cview[i].set_layers ? (uint32_t)R.rt.cview[i].min_layer : 0u;
        if (r->serial != t->serial || r->lv != lv || r->sl != sl) return 0;
    }
    for (int i = nc; i < 8; i++) if (nd->att[i].res_id != NVN_RG_RES_NONE) return 0;
    if (!R.rt.depth) {
        if (nd->att[8].res_id != NVN_RG_RES_NONE || nd->att[9].res_id != NVN_RG_RES_NONE) return 0;
    } else {
        int32_t drid = nd->att[8].res_id != NVN_RG_RES_NONE ? nd->att[8].res_id : nd->att[9].res_id;
        if (drid == NVN_RG_RES_NONE) return 0;
        const nvn_rg_res_t *r = &g_srg.res[drid];
        uint32_t lv = R.rt.has_dview && R.rt.dview.set_levels ? (uint32_t)R.rt.dview.base_level : 0u;
        uint32_t sl = R.rt.has_dview && R.rt.dview.set_layers ? (uint32_t)R.rt.dview.min_layer : 0u;
        if (r->serial != R.rt.depth->serial || r->lv != lv || r->sl != sl) return 0;
    }
    return 1;
}

// This is an early positive hint only. The normal per-draw clear checks
// remain in force for skipped draws, split encoders and stale plans.
static int srg_late_pool(const uint8_t *op_ptr) {
    if (!g_srg.valid || !op_ptr || !srg_on()) return 0;
    int32_t i = nvn_rg_find_node(&g_srg, op_ptr);
    if (i < 0 || (uint32_t)i >= g_srg.n_nodes) return 0;
    const nvn_rg_node_t *nd = &g_srg.nodes[i];
    return nd->first_draw_op == op_ptr && (nd->flags & NVN_RG_NF_LATE_POOL)
        && srg_node_matches_current_rt(nd);
}

static void srg_enter_pass(const uint8_t *op_ptr, int clear_only, int pre_depth) {
    g_srg_cur_pass_node = NVN_RG_NODE_NONE;
    g_srg_cur_pass_mid = 0;
    g_srg_pass_draw_ord = 0;
    if (!g_srg.valid || !op_ptr || pre_depth || !srg_on()) {
        g_srg_split_resume_node = NVN_RG_NODE_NONE;
        return;
    }
    int32_t idx = nvn_rg_find_node(&g_srg, op_ptr);
    if (idx < 0 || (uint32_t)idx >= g_srg.n_nodes) {
        // Check if this pass is reopening the remaining suffix after a mid-pass split
        // (e.g. fb_prepare or srg_pool_depth_elide_tail). Keep O(1) dead-store at true pass end,
        // while letting unwritten_c_scan / rpa_scan analyze the exact remaining suffix.
        int32_t sr = g_srg_split_resume_node;
        g_srg_split_resume_node = NVN_RG_NODE_NONE;
        if (!clear_only && sr >= 0 && (uint32_t)sr < g_srg.n_nodes
            && srg_node_matches_current_rt(&g_srg.nodes[sr])) {
            g_srg_cur_pass_node = sr;
            g_srg_cur_pass_mid = 1;
            g_srg_stats.rg_hits++;
            return;
        }
        g_srg_stats.rg_misses++;
        return;
    }
    g_srg_split_resume_node = NVN_RG_NODE_NONE;
    const nvn_rg_node_t *nd = &g_srg.nodes[idx];
    if (nd->kind != NVN_RG_NODE_PASS) {
        g_srg_stats.rg_misses++;
        return;
    }
    if (!clear_only && !srg_node_matches_current_rt(nd)) {
        g_srg_stats.rg_misses++;
        return;
    }
    g_srg_cur_pass_node = idx;
    g_srg_stats.rg_hits++;
}

static void srg_leave_pass(void) {
    g_srg_cur_pass_node = NVN_RG_NODE_NONE;
    g_srg_cur_pass_mid = 0;
    g_srg_rph_p1_op = NULL;
    g_srg_rph_p2_node = NVN_RG_NODE_NONE;
    g_srg_pass_draw_ord = 0;
}

static void srg_note_draw_issued(void) {
    if (g_srg_cur_pass_node >= 0) g_srg_pass_draw_ord++;
}

// Returns 1 if O(1) Render Graph answered memoryless_mask, 0 to fall back to sd_open_scan.
static int srg_query_memoryless(uint32_t cmask, const sd_att mcand[10], uint32_t *out_dead) {
    if (!g_srg.valid || g_srg_cur_pass_node < 0 || g_srg_cur_pass_mid || !srg_on()) return 0;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->kind != NVN_RG_NODE_PASS) return 0;
    if (nd->flags & NVN_RG_NF_WIDE_READ) { *out_dead = 0; return 1; }
    // The encoder has now resolved its actual Metal attachments. If the
    // graph lacked a backing at ingestion, use the bounded guest-storage
    // scan on these validated candidates. Never substitute a proof across
    // a split or a reordered command range.
    uint32_t rescan = 0, dead = 0;
    for (uint32_t m = cmask; m; m &= m - 1u) {
        int s = __builtin_ctz(m);
        int32_t rid = nd->att[s].res_id;
        if (rid == NVN_RG_RES_NONE) continue;
        const nvn_rg_res_t *r = &g_srg.res[rid];
        if (r->serial != mcand[s].ser || r->lv != mcand[s].lv || r->sl != mcand[s].sl) return 0;
        if (r->is_opaque) {
            int packaged;
            if (srg_peek_texture(r->serial, &packaged) && !packaged) rescan |= 1u << s;
        } else if (nd->att[s].ov_ok) {
            if (nd->memoryless_mask & (1u << s)) dead |= 1u << s;
            else if (nd->flags & NVN_RG_NF_LAZY_TEX) rescan |= 1u << s;
        }
    }
    if (dead) g_srg_stats.memoryless_hits += (uint64_t)__builtin_popcount(dead);
    if (rescan && !(nd->flags & NVN_RG_NF_MAY_SPLIT) && !g_csh_n && !g_rph_skip_n && !g_rph_active_end)
        dead |= sd_open_scan(rescan, mcand);
    *out_dead = dead;
    return 1;
}

// Returns 1 if O(1) Render Graph answered unwritten_mask, 0 to fall back to unwritten_c_scan.
static int srg_query_unwritten(uint32_t ucand, uint32_t *out_unw) {
    if (!g_srg.valid || g_srg_cur_pass_node < 0 || g_srg_cur_pass_mid || !srg_on()) return 0;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->kind != NVN_RG_NODE_PASS) return 0;
    if (g_rph_active_end) return 0;
    uint32_t mask = nd->unwritten_mask;
    if (g_rph_skip_n) {
        if (g_rph_skip_n != 1 || g_srg_rph_p2_node < 0 || (uint32_t)g_srg_rph_p2_node >= g_srg.n_nodes) return 0;
        mask &= g_srg.nodes[g_srg_rph_p2_node].unwritten_mask;
    }
    uint32_t unw = mask & ucand;
    *out_unw = unw;
    if (unw) g_srg_stats.unwritten_hits += (uint64_t)__builtin_popcount(unw);
    return 1;
}

// Returns 1 (bounded: *pw/*ph set), 0 (use full target), or -1 (miss -> run legacy rpa_scan).
static int srg_query_rpa(NSUInteger tw, NSUInteger th, NSUInteger *pw, NSUInteger *ph) {
    if (!g_srg.valid || g_srg_cur_pass_node < 0 || g_srg_cur_pass_mid || !srg_on() || g_rph_skip_n || g_rph_active_end) return -1;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->kind != NVN_RG_NODE_PASS) return -1;
    if (!nd->scissor_bounded || !nd->scissor_max_w || !nd->scissor_max_h) return 0;
    NSUInteger w = MIN(tw, (NSUInteger)nd->scissor_max_w);
    NSUInteger h = MIN(th, (NSUInteger)nd->scissor_max_h);
    if (w * h * 2 > tw * th) return 0;
    *pw = w; *ph = h;
    g_srg_stats.rpa_hits++;
    return 1;
}

// Returns 0 (definitely no preattach -> skip 512-op scan), 1 (candidate -> run rt_depth_preattach_try), -1 (miss).
static int srg_can_preattach_depth(const uint8_t *op_ptr) {
    if (!g_srg.valid || !op_ptr || !srg_on()) return -1;
    int32_t idx = nvn_rg_find_node(&g_srg, op_ptr);
    if (idx < 0 || (uint32_t)idx >= g_srg.n_nodes) return -1;
    const nvn_rg_node_t *nd = &g_srg.nodes[idx];
    if (nd->kind != NVN_RG_NODE_PASS) return -1;
    return nd->can_preattach_depth ? 1 : 0;
}

// O(1) dead-store application inside sd_finish(): returns 1 if handled by the Render Graph,
// or 0 to fall back cleanly to legacy sd_dead_store_scan().
static int srg_apply_dead_store(void) {
    if (!g_srg.valid || g_srg_cur_pass_node < 0 || !srg_on()) return 0;
    // Mid-pass split guard: if rp_end() was triggered mid-pass by an OP_DRAW / OP_DRAW_IDX /
    // OP_MULTI_DRAW / OP_CLEAR_COLOR (e.g. fb_prepare, srg_pool_depth_elide_tail, unwritten_c_guard,
    // order_draw, texture upgrade), remaining draws of this pass still need this first half's outputs!
    // Save g_srg_split_resume_node so the reopened tail inherits this node's end-of-pass dead-store plan.
    if (g_exec_cur) {
        op_hdr ch; memcpy(&ch, g_exec_cur, sizeof ch);
        if ((ch.op == OP_COPY_B2B || ch.op == OP_UPDATE_UB)
            && (g_srg.nodes[g_srg_cur_pass_node].flags & NVN_RG_NF_MAY_SPLIT)) {
            g_srg_split_resume_node = g_srg_cur_pass_node;
            return 1; // Store the prefix. The tail may need it before any later kill.
        }
        if (ch.op == OP_DRAW || ch.op == OP_DRAW_IDX || ch.op == OP_MULTI_DRAW || ch.op == OP_CLEAR_COLOR) {
            g_srg_split_resume_node = g_srg_cur_pass_node;
            return 0;
        }
    }
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->kind != NVN_RG_NODE_PASS) return 0;

    for (int i = 0; i < g_nsd; i++) {
        sd_att *t = &g_sd[i];
        if (!t->ov_ok || t->state || !t->wrote || t->discarded || (t->load && !t->wrote)
            || (t->depth == 0 && t->load && t->img && !t->rast))
            continue;
        int slot = t->depth == 1 ? 8 : t->depth == 2 ? 9 : t->idx;
        if (slot < 0 || slot >= NVN_RG_MAX_ATT) continue;
        int32_t rid = nd->att[slot].res_id;
        if (rid == NVN_RG_RES_NONE) continue;
        const nvn_rg_res_t *r = &g_srg.res[rid];
        if (r->serial != t->ser || r->lv != t->lv || r->sl != t->sl) continue;
        if (nd->dead_store_mask & (1u << slot)) {
            t->state = 2;
            g_srg_stats.dead_store_hits++;
            if (nd->dead_store_fs_mask & (1u << slot)) g_srg_stats.dead_store_fs_ov++;
        }
    }
    return 1;
}

// ---------- O(1) Hoist Hints & Extended Mixed Compute + Offscreen Pass Hoister ----------

static void srg_note_hoist_fastskip(void) {
    g_srg_stats.hoist_skip_fast++;
}

static void srg_hoist_hints(const uint8_t *op_ptr, int *cs_hint, int *rp_hint) {
    *cs_hint = -1;
    *rp_hint = -1;
    if (!g_srg.valid || !op_ptr || !srg_on()) return;
    int32_t idx = nvn_rg_find_node(&g_srg, op_ptr);
    if (idx < 0 || (uint32_t)idx >= g_srg.n_nodes) return;
    const nvn_rg_node_t *nd = &g_srg.nodes[idx];
    if (nd->kind != NVN_RG_NODE_PASS) return;
    *cs_hint = nd->has_cs_hoist ? 1 : 0;
    *rp_hint = nd->has_rp_hoist ? 1 : 0;
}

// Extended graph-guided sandwich hoister: hoists up to 16 independent Q nodes (offscreen render passes,
// compute dispatches, and full CLEAR_TEX ops) across up to 1024 P1 draws and 256 Q draws so P1 and P2
// stay in a single Metal 4 render pass. Validates full hardware safety before executing Q ahead of P1.
static int srg_rp_hoist_try(NvProg *pr0, const p_draw *dw0, const p_draw_idx *di0) {
    if (!rphoist_on() || g_enc || g_geo_program || g_mtk.on || g_geo_mesh.on || g_pvm.on || g_wl.on || g_sm_pass || g_fsp_pass) return 0;
    if (g_nlc || g_csh_n || g_rph_in || g_rph_skip_n >= RPH_SKIP_MAX || g_rph_active_end) return 0;
    if (!g_exec_cur || !g_exec_next || g_ret_n > 8 || !R.has_rt) return 0;
    if (g_rph_skip_n != 0) return 0;
    const p_set_rt p1_rt = R.rt;
    int p1_empty = !p1_rt.depth;
    for (int k = 0; k < p1_rt.n && k < 8; k++) if (p1_rt.color[k]) p1_empty = 0;
    if (p1_empty) return 0;
    if (draw_samples_rt(pr0)) return 0;

    static const tex_t *p1_att[9]; int np1_att = 0;
    static csh_rng p1_att_rng[9]; int np1_att_rng = 0;
    for (int k = 0; k < 9; k++) {
        const tex_t *t = k == 8 ? p1_rt.depth : (k < p1_rt.n ? p1_rt.color[k] : NULL);
        if (!t) continue;
        if (!t->mem || !t->L.size) return 0;
        p1_att[np1_att++] = t;
        if (!csh_add(p1_att_rng, &np1_att_rng, (uint64_t)t->mem, t->L.size)) return 0;
    }
    static csh_rng p1_rd[CSH_RN]; int np1_rd = 0, p1_pool_rd = 0;
    if (!csh_draw_reads(pr0, dw0, di0, p1_rd, &np1_rd, &p1_pool_rd) || p1_pool_rd) return 0;

    static typeof(S) Ssave, S_at_q, S_at_ct; memcpy(&Ssave, &S, sizeof S);
    typeof(R) Rsave = R, R_at_ct = R;
    int pso_dirty = g_pso_dirty, dss_dirty = g_dss_dirty, rc_save = g_rc_skip;
    int rc_cur = g_rc_skip, rc_at_ct = g_rc_skip;
    int p1_draws = 1;
    int p1_dwrote = (p1_rt.depth && (S.ds.dw || S.ds.st)) || R.clear_d || R.clear_s;
    op_cursor cur = {.p = g_exec_next};
    for (int k = 0; k < g_ret_n; k++) cur.ret[cur.ret_n++] = g_ret[k];
    const uint8_t *q_start = NULL, *q_end = NULL, *pend_ct_q = NULL;

    // Phase 1: Walk P1 up to first Q action (SET_RT(other), DISPATCH, or CLEAR_TEX), up to 1024 P1 draws.
    for (int guard = 0; guard < 8192; guard++) {
        const uint8_t *q; op_hdr hq; const void *aq;
        if (!op_next(&cur, &q, &hq, &aq) || cur.rest_i) break;
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) break;
            if (!rt_same(&p1_rt, r)) { q_start = pend_ct_q ? pend_ct_q : q; break; }
            continue;
        }
        if (hq.op == OP_DISPATCH) {
            q_start = pend_ct_q ? pend_ct_q : q;
            break;
        }
        if (hq.op == OP_BEGIN) continue;
        if (hq.op == OP_BARRIER) {
            uint32_t bits; memcpy(&bits, aq, 4);
            if (bits & ~(uint32_t)CSH_BAR) break;
            continue;
        }
        if (hq.op == OP_RENDER_COND) {
            const p_render_cond *rc = aq;
            if (rc->mode >= 2) rc_cur = (rc->mode == 3);
            else { uint64_t x = 0, y = 0; int known = rc_value(rc->addr, &x) & rc_value(rc->addr + 16, &y); rc_cur = known && (rc->mode ? x == y : x != y); }
            continue;
        }
        if (hq.op == OP_CLEAR_TEX) {
            const p_clear_tex *ct = aq;
            if (!ct->tex || !ct->tex->mem || !ct->tex->L.size || ct->tex->d.target == NVN_TEXTURE_TARGET_3D
                || tex_from_storage(ct->tex) || gsb_target(ct->tex) || nvn_fmt_bc(ct->tex->d.format)
                || (ct->tex->pool && nvn_sparse_pool(ct->tex->pool))) break;
            int ov = 0; for (int k = 0; k < np1_att && !ov; k++) if (tex_storage_overlap(ct->tex, p1_att[k])) ov = 1;
            csh_rng ctr[1]; int nctr = 0;
            if (ov || !csh_add(ctr, &nctr, (uint64_t)ct->tex->mem, ct->tex->L.size)
                || csh_hit(ctr, nctr, p1_att_rng, np1_att_rng) || csh_hit(ctr, nctr, p1_rd, np1_rd)) break;
            if (!pend_ct_q) { pend_ct_q = q; memcpy(&S_at_ct, &S, sizeof S); R_at_ct = R; rc_at_ct = rc_cur; }
            continue;
        }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            if (pend_ct_q) break;
            p_draw tdw; p_draw_idx tdi;
            const p_draw *d = hq.op == OP_DRAW ? draw_rec(aq, hq.size, &tdw) : NULL;
            const p_draw_idx *x = hq.op == OP_DRAW_IDX ? draw_idx_rec(aq, hq.size, &tdi) : NULL;
            if (d && DM_IS_MESH_TASKS(d->prim)) break;
            prog_resolve(); __unsafe_unretained NvProg *pr = S.prog ? prog_get(S.prog) : nil;
            if (!csh_draw_reads(pr, d, x, p1_rd, &np1_rd, &p1_pool_rd) || p1_pool_rd || draw_samples_rt(pr)) break;
            if (p1_rt.depth && (S.ds.dw || S.ds.st)) p1_dwrote = 1;
            if (++p1_draws > 1024) break;
            continue;
        }
        if (hq.op == OP_TF_STATE || hq.op == OP_TF_BIND) break;
        if (state_op(hq.op, aq)) continue;
        break;
    }
    if (!q_start) {
        memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty; g_dss_dirty = dss_dirty;
        state_restore_caches(); prog_resolve();
        return 0;
    }

    if (pend_ct_q) { memcpy(&S_at_q, &S_at_ct, sizeof S); memcpy(&S, &S_at_ct, sizeof S); R = R_at_ct; }
    else memcpy(&S_at_q, &S, sizeof S);
    typeof(R) R_at_q = pend_ct_q ? R_at_ct : R;
    R_at_q.has_rt = 0; memset(&R_at_q.rt, 0, sizeof R_at_q.rt);
    memset(R_at_q.clear_c, 0, sizeof R_at_q.clear_c); R_at_q.clear_d = R_at_q.clear_s = 0;
    int rc_at_q = pend_ct_q ? rc_at_ct : rc_cur;

    // Phase 2: Linearly validate Q[q_start .. q_end) up to 16 Q nodes (mixed passes + compute dispatches + CLEAR_TEX) and 256 Q draws.
    int q_nodes = 0, q_passes = 0, q_dispatches = 0, q_draws = 0;
    static csh_rng q_rd[CSH_RN], q_wr[CSH_RN];
    int nq_rd = 0, q_pool_rd = 0, nq_wr = 0;
    const uint8_t *seq = q_start;
    for (int guard = 0; guard < 4096; guard++) {
        op_hdr hq; memcpy(&hq, seq, sizeof hq);
        if (hq.size < 8 || hq.op == OP_END || hq.op == OP_JUMP || hq.op == OP_CALL) break;
        const void *aq = seq + 8;
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) break;
            if (q_nodes > 0 && rt_same(&p1_rt, r)) { q_end = seq; break; }
            if (++q_nodes > 16 || !rph_rt_disjoint(r, p1_att, np1_att, p1_rd, np1_rd, q_wr, &nq_wr)) break;
            q_passes++;
            R.rt = *r; R.has_rt = 1; memset(R.clear_c, 0, sizeof R.clear_c); R.clear_d = R.clear_s = 0;
            seq += hq.size; continue;
        }
        if (hq.op == OP_DISPATCH) {
            if (!cshoist_on() || ++q_nodes > 16) break;
            const p_dispatch *dp = aq;
            prog_resolve();
            __unsafe_unretained NvShader *cs = S.cprog && prog_get(S.cprog) ? prog_get(S.cprog)->sh[5] : nil;
            static csh_rng cs_w[CSH_RN], cs_r[CSH_RN];
            int ncs_w = 0, ncs_r = 0, cs_depth = 0;
            p_set_rt q_rt_save = R.rt;
            R.rt = p1_rt;   // check compute reads/writes against P1's attachments, not Q's own RT!
            int cs_ok = csh_cs(cs, dp, cs_w, &ncs_w, cs_r, &ncs_r, &cs_depth);
            R.rt = q_rt_save;
            if (!cs_ok) break;
            if (cs_depth && p1_dwrote) break;
            if (csh_hit(cs_w, ncs_w, p1_rd, np1_rd) || csh_hit(cs_w, ncs_w, p1_att_rng, np1_att_rng)
                || csh_hit(cs_r, ncs_r, p1_att_rng, np1_att_rng)) break;
            int add_ok = 1;
            for (int k = 0; k < ncs_w && add_ok; k++) add_ok = csh_read(q_wr, &nq_wr, cs_w[k].lo, cs_w[k].hi - cs_w[k].lo);
            for (int k = 0; k < ncs_r && add_ok; k++) add_ok = csh_read(q_rd, &nq_rd, cs_r[k].lo, cs_r[k].hi - cs_r[k].lo);
            if (!add_ok) break;
            q_dispatches++;
            seq += hq.size; continue;
        }
        if (hq.op == OP_CLEAR_TEX) {
            if (++q_nodes > 16) break;
            const p_clear_tex *ct = aq;
            if (!ct->tex || !ct->tex->mem || !ct->tex->L.size || ct->tex->d.target == NVN_TEXTURE_TARGET_3D
                || tex_from_storage(ct->tex) || gsb_target(ct->tex) || nvn_fmt_bc(ct->tex->d.format)
                || (ct->tex->pool && nvn_sparse_pool(ct->tex->pool))) break;
            int ov = 0; for (int k = 0; k < np1_att && !ov; k++) if (tex_storage_overlap(ct->tex, p1_att[k])) ov = 1;
            csh_rng ctr[1]; int nctr = 0;
            if (ov || !csh_add(ctr, &nctr, (uint64_t)ct->tex->mem, ct->tex->L.size)
                || csh_hit(ctr, nctr, p1_att_rng, np1_att_rng) || csh_hit(ctr, nctr, p1_rd, np1_rd)
                || !csh_add(q_wr, &nq_wr, (uint64_t)ct->tex->mem, ct->tex->L.size)) break;
            seq += hq.size; continue;
        }
        if (hq.op == OP_BARRIER) {
            uint32_t bits; memcpy(&bits, aq, 4);
            if (bits & ~(uint32_t)CSH_BAR) break;
            seq += hq.size; continue;
        }
        if (hq.op == OP_BEGIN || hq.op == OP_CLEAR_COLOR || hq.op == OP_CLEAR_DS) { seq += hq.size; continue; }
        if (hq.op == OP_RENDER_COND) {
            const p_render_cond *rc = aq;
            if (rc->mode >= 2) rc_cur = (rc->mode == 3);
            else { uint64_t x = 0, y = 0; int known = rc_value(rc->addr, &x) & rc_value(rc->addr + 16, &y); rc_cur = known && (rc->mode ? x == y : x != y); }
            seq += hq.size; continue;
        }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            p_draw tdw; p_draw_idx tdi;
            const p_draw *d = hq.op == OP_DRAW ? draw_rec(aq, hq.size, &tdw) : NULL;
            const p_draw_idx *x = hq.op == OP_DRAW_IDX ? draw_idx_rec(aq, hq.size, &tdi) : NULL;
            if (d && DM_IS_MESH_TASKS(d->prim)) break;
            prog_resolve(); __unsafe_unretained NvProg *pr = S.prog ? prog_get(S.prog) : nil;
            if (!csh_draw_reads(pr, d, x, q_rd, &nq_rd, &q_pool_rd) || q_pool_rd) break;
            if (csh_hit(q_rd, nq_rd, p1_att_rng, np1_att_rng)) break;
            if (++q_draws > 256) break;
            seq += hq.size; continue;
        }
        if (hq.op == OP_TF_STATE || hq.op == OP_TF_BIND) break;
        if (state_op(hq.op, aq)) { seq += hq.size; continue; }
        break;
    }

    if (!q_end || (!q_draws && !q_dispatches)) {
        memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty; g_dss_dirty = dss_dirty;
        state_restore_caches(); prog_resolve();
        return 0;
    }

    // Verify P2 after q_end (OP_SET_RT(P2)) does not immediately CLEAR/DISCARD before its first draw
    // (a clear forces a new Metal render pass anyway, so hoisting Q would save zero passes).
    {
        op_hdr h2; memcpy(&h2, q_end, sizeof h2);
        const uint8_t *p2s = (h2.size >= 8) ? (q_end + h2.size) : NULL;
        int p2_clears = 0;
        for (int g2 = 0; p2s && g2 < 64; g2++) {
            op_hdr hq; memcpy(&hq, p2s, sizeof hq);
            if (hq.size < 8 || hq.op == OP_END || hq.op == OP_JUMP || hq.op == OP_CALL
                || hq.op == OP_DRAW || hq.op == OP_DRAW_IDX || hq.op == OP_MULTI_DRAW || hq.op == OP_SET_RT)
                break;
            if (hq.op == OP_CLEAR_COLOR || hq.op == OP_CLEAR_DS || hq.op == OP_DISCARD_COLOR || hq.op == OP_DISCARD_DS) {
                p2_clears = 1; break;
            }
            p2s += hq.size;
        }
        if (p2_clears) {
            memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty; g_dss_dirty = dss_dirty;
            state_restore_caches(); prog_resolve();
            return 0;
        }
    }

    // Execute hoisted Q[q_start .. q_end) ahead of P1 cleanly!
    const uint8_t *exec_cur_save = g_exec_cur, *exec_next_save = g_exec_next;
    int32_t p1_idx = g_srg.valid ? nvn_rg_find_node(&g_srg, g_exec_cur) : NVN_RG_NODE_NONE;
    int32_t p2_idx = (p1_idx >= 0 && (uint32_t)p1_idx < g_srg.n_nodes) ? g_srg.nodes[p1_idx].hoist_p2_node : NVN_RG_NODE_NONE;
    memcpy(&S, &S_at_q, sizeof S); R = R_at_q; g_rc_skip = rc_at_q;
    g_pso_dirty = 1; g_dss_dirty = 1; state_restore_caches(); prog_resolve();
    g_rph_in = 1; g_rph_stop = q_end;
    mtl_exec(q_start);
    g_rph_stop = NULL;
    if (g_nlc) lc_land();
    rp_flush();
    g_rph_in = 0;
    g_exec_cur = exec_cur_save; g_exec_next = exec_next_save;
    memcpy(&S, &Ssave, sizeof S); R = Rsave; g_rc_skip = rc_save;
    g_pso_dirty = 1; g_dss_dirty = 1; state_restore_caches(); prog_resolve();

    g_rph_skip[g_rph_skip_n].lo = q_start;
    g_rph_skip[g_rph_skip_n].hi = q_end;
    g_rph_skip_n++;
    g_srg_rph_p1_op = g_exec_cur;
    g_srg_rph_p2_node = p2_idx;
    g_rph_hoisted += (uint64_t)(q_passes + q_dispatches);
    g_srg_stats.hoist_rp_extended++;
    PD("H %llu rg_rp_hoist moved %d passes + %d dispatches (%d draws) ahead of %d-draw pass",
       g_stat_pass + 1, q_passes, q_dispatches, q_draws, p1_draws);
    return 1;
}

// ---------- Exact MTL4VisibilityOptionResourceAlias Narrowing ----------

static int srg_defer_attachment_notes(void) {
    return g_nsd && g_srg.valid && g_srg_cur_pass_node >= 0 && srg_alias_on();
}

// Returns 1 when the Render Graph AND live alias state jointly prove every draw/attachment/edge
// in the current render pass is disjoint from all unflushed aliased writes.
static int srg_pass_alias_clean(void) {
    if (!srg_alias_on() || !g_srg.valid || g_srg_cur_pass_node < 0 || g_srg_cur_pass_mid) return 0;
    if (g_rph_skip_n || g_rph_active_end || g_rph_in) return 0;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    ad_sync_ext();
    int opt = sync_opt_on();
    return !nd->need_alias_vis && !g_ad_n && !(opt ? g_ad_alias_all : g_ad_all);
}

// Compute barrier visibility for a non-relaxed render pass entry (enc_r_begin_pass_ex).
// Returns MTL4VisibilityOptionDevice (and *narrowed = 1) when the Render Graph AND live alias
// tracker jointly prove no unflushed aliased write can be observed by this pass.
static MTL4VisibilityOptions srg_pass_vis(MTL4RenderPassDescriptor *d, uint32_t att_mask, int *narrowed) {
    *narrowed = 0;
    MTL4VisibilityOptions vis = resource_vis();
    if (!(vis & MTL4VisibilityOptionResourceAlias)) return vis;
    if (!srg_alias_on() || !g_srg.valid || g_srg_cur_pass_node < 0 || g_srg_cur_pass_mid
        || g_rph_skip_n || g_rph_active_end || g_rph_in) {
        g_srg_stats.alias_vis_kept++;
        return vis;
    }
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    ad_sync_ext();
    int opt = sync_opt_on();
    if (!nd->need_alias_vis && !g_ad_n && !(opt ? g_ad_alias_all : g_ad_all) && !ad_pass(d, att_mask)) {
        *narrowed = 1;
        g_srg_stats.alias_vis_narrowed++;
        return MTL4VisibilityOptionDevice;
    }
    g_srg_stats.alias_vis_kept++;
    return vis;
}

// Compute barrier visibility for a compute encoder entry (enc_c_begin / dispatch_enc_cs).
static MTL4VisibilityOptions srg_comp_vis(int *narrowed) {
    *narrowed = 0;
    MTL4VisibilityOptions vis = resource_vis();
    if (!(vis & MTL4VisibilityOptionResourceAlias)) return vis;
    if (!srg_alias_on() || !g_srg.valid || g_srg_cur_comp_node < 0) {
        if (g_srg_cur_comp_node >= 0) g_srg_stats.alias_vis_kept++;
        return vis;
    }
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_comp_node];
    ad_sync_ext();
    if (!nd->need_alias_vis && !g_ad_n && !g_ad_alias_all) {
        *narrowed = 1;
        g_srg_stats.alias_vis_narrowed++;
        return MTL4VisibilityOptionDevice;
    }
    g_srg_stats.alias_vis_kept++;
    return vis;
}

static void srg_enter_dispatch(const uint8_t *op_ptr) {
    g_srg_cur_comp_node = NVN_RG_NODE_NONE;
    g_srg_split_resume_node = NVN_RG_NODE_NONE;
    if (!g_srg.valid || !op_ptr || !srg_on()) return;
    int32_t idx = nvn_rg_find_node(&g_srg, op_ptr);
    if (idx >= 0 && (uint32_t)idx < g_srg.n_nodes && g_srg.nodes[idx].kind == NVN_RG_NODE_COMPUTE) {
        g_srg_cur_comp_node = idx;
    }
}

static void srg_leave_dispatch(void) {
    g_srg_cur_comp_node = NVN_RG_NODE_NONE;
}

// ---------- fb_pool_depth Read-Only Tail Elision & Dirty-Rect Blitting ----------

// Prong A: If the current draw reads depth through a bindless pool with dsw == 0 after earlier
// depth writes in the open pass, and the Render Graph proves NO remaining draw/clear in this pass
// writes depth or stencil, skip fb_pool_depth (no snapshot texture, no 1080p blit copy, no pool table copy)
// and instead close the depth-writing pass once so the read-only tail samples the real depth target directly.
static int srg_pool_depth_elide_tail(uint32_t dsw) {
    if (!srg_pool_depth_on() || dsw != 0 || !g_enc || !g_fb_dwrote || R.clear_d || R.clear_s || !R.rt.depth) return 0;
    if (!g_srg.valid || g_srg_cur_pass_node < 0) return 0;
    if (g_nlc && (!lc_sel_on() || lc_overlaps_tex(R.rt.depth))) return 0;
    // Closing loses every transient tile. The read-only depth tail can
    // still load a color (for blending) or use a stencil plane.
    for (int i = 0; i < g_nsd; i++) if (g_sd[i].mless) return 0;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->kind != NVN_RG_NODE_PASS) return 0;
    if (nd->flags & (NVN_RG_NF_MESH_TASKS | NVN_RG_NF_COND_UNKNOWN | NVN_RG_NF_HAS_DS_CLEAR | NVN_RG_NF_OPAQUE_WRITE)) return 0;
    // g_srg_pass_draw_ord is the count of draws already issued before this draw.
    // If last_depth_write_ord <= g_srg_pass_draw_ord, neither this draw nor any later draw in this pass writes D/S.
    if (nd->last_depth_write_ord > g_srg_pass_draw_ord) return 0;

    uint64_t saved_bytes = 0;
    id<MTLTexture> root = tex_get(R.rt.depth->serial);
    if (root) {
        // If fb_pool_depth already holds a valid snapshot for this barrier/submission (0 pass split, 0 copy),
        // let fb_pool_depth reuse it for free instead of splitting the pass!
        int lc_dirty = g_nlc && (!lc_sel_on() || lc_overlaps_tex(R.rt.depth));
        if (g_fb_pool_copied && g_fb_pool_root == root && g_fb_pool_ser == R.rt.depth->serial
            && g_fb_pool_bar == g_fb_tex_bar && g_fb_pool_sub == g_sub_serial && !lc_dirty) {
            return 0;
        }
        size_t bpp = root.pixelFormat == MTLPixelFormatDepth16Unorm ? 2 : root.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? 5 : 4;
        saved_bytes = (uint64_t)root.width * (uint64_t)root.height * (uint64_t)bpp;
    }
    rp_end();
    fb_pass_sync();
    g_fb_dread_pool = 1;
    g_fb_dread |= FB_DS_BOTH;
    g_srg_stats.pool_depth_elided++;
    g_srg_stats.pool_depth_elided_bytes += saved_bytes;
    PD("N %llu rg pool-depth read-only tail elided snapshot copy (%.1f MB saved)", g_stat_pass, saved_bytes / 1048576.0);
    return 1;
}

// Prong B: Tile-aligned 16px dirty-rect tracking for fb_pool_depth snapshots.
static int srg_pool_rect_active(void) {
    return g_fb_pool_rect.valid;
}

static void srg_pool_rect_mark_full(void) {
    g_fb_pool_rect.dfull = 1;
}

static void srg_pool_rect_arm(id<MTLTexture> root, int sparse) {
    if (srg_pool_depth_on() && fbd_on() && !sparse && root) {
        g_fb_pool_rect.valid = 1;
        g_fb_pool_rect.dfull = 0;
        g_fb_pool_rect.nr = 0;
        g_fb_pool_rect.src = (__bridge const void *)root;
        g_fb_pool_rect.heap = (__bridge const void *)root.heap;
        g_fb_pool_rect.sp_gen = nvn_sparse_gen();
    } else {
        g_fb_pool_rect.valid = 0;
    }
}

static int srg_pool_rect_try_copy(id<MTLTexture> root, const tex_t *depth, int sparse, int target_changed, int snap_changed) {
    if (!srg_pool_depth_on() || !fbd_on() || sparse || target_changed || snap_changed || g_fb_mode == 2) return 0;
    if (!g_fb_pool_rect.valid || g_fb_pool_rect.dfull) return 0;
    if (g_fb_pool_rect.src != (__bridge const void *)root || g_fb_pool_rect.sp_gen != nvn_sparse_gen()) return 0;
    NSUInteger w = root.width, h = root.height;
    size_t bpp = root.pixelFormat == MTLPixelFormatDepth16Unorm ? 2 : root.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? 5 : 4;
    uint64_t whole_area = (uint64_t)w * (uint64_t)h;
    int nr = g_fb_pool_rect.nr;
    if (nr == 0) {
        g_srg_stats.pool_depth_rect_copies++;
        g_srg_stats.pool_depth_rect_saved += whole_area * (uint64_t)bpp;
        return 1;
    }
    uint64_t area = 0;
    for (int k = 0; k < nr; k++) {
        area += (uint64_t)(g_fb_pool_rect.r[k][2] - g_fb_pool_rect.r[k][0])
              * (uint64_t)(g_fb_pool_rect.r[k][3] - g_fb_pool_rect.r[k][1]);
    }
    if (area * 4 >= whole_area * 3) return 0;
    if (g_nlc && (!lc_sel_on() || lc_overlaps_tex(depth))) { if (lc_sel_on()) lc_land_tex(depth); else lc_land(); }
    rp_flush();
    id<MTL4ComputeCommandEncoder> bl = blit();
    for (int k = 0; k < nr; k++) {
        uint32_t *q = g_fb_pool_rect.r[k];
        enc_b_copy_texture(bl, root, 0, 0, MTLOriginMake(q[0], q[1], 0), MTLSizeMake(q[2] - q[0], q[3] - q[1], 1),
                           g_fb_pool_snapshot, 0, 0, MTLOriginMake(q[0], q[1], 0));
    }
    fb_pass_sync();
    g_srg_stats.pool_depth_rect_copies++;
    if (whole_area > area) g_srg_stats.pool_depth_rect_saved += (whole_area - area) * (uint64_t)bpp;
    return 1;
}

static void srg_pool_rect_invalidate_tex(id t) {
    if (!g_fb_pool_rect.valid || !t) return;
    id<MTLTexture> root = (id<MTLTexture>)t;
    while (root.parentTexture) root = root.parentTexture;
    if (root == g_fb_pool_snapshot) return;
    const void *b = (__bridge const void *)root, *h = (__bridge const void *)root.heap;
    if (g_fb_pool_rect.src == b || (g_fb_pool_rect.heap && h && g_fb_pool_rect.heap == h)) {
        g_fb_pool_rect.dfull = 1;
    }
}

static void srg_pool_rect_full_pass(void) {
    if (!g_fb_pool_rect.valid || !g_pass.dsrc) return;
    if (g_fb_pool_rect.src == g_pass.dsrc || (g_fb_pool_rect.heap && g_pass.dheap && g_fb_pool_rect.heap == g_pass.dheap)) {
        g_fb_pool_rect.dfull = 1;
    }
}

static void srg_pool_rect_add(long x0, long y0, long x1, long y1) {
    if (!g_fb_pool_rect.valid || g_fb_pool_rect.dfull || !g_pass.dsrc) return;
    if (g_fb_pool_rect.src != g_pass.dsrc) {
        if (g_fb_pool_rect.heap && g_pass.dheap && g_fb_pool_rect.heap == g_pass.dheap) g_fb_pool_rect.dfull = 1;
        return;
    }
    if (g_pass.dlv != 0 || g_pass.dsl != 0) return;
    long ax0 = x0, ay0 = y0, ax1 = x1, ay1 = y1;
    int covered = 0;
    for (;;) {
        int merged = 0;
        for (int k = 0; k < g_fb_pool_rect.nr; k++) {
            uint32_t *q = g_fb_pool_rect.r[k];
            if ((long)q[0] < ax1 && ax0 < (long)q[2] && (long)q[1] < ay1 && ay0 < (long)q[3]) {
                if ((long)q[0] <= ax0 && (long)q[1] <= ay0 && (long)q[2] >= ax1 && (long)q[3] >= ay1) { covered = 1; break; }
                ax0 = MIN(ax0, (long)q[0]); ay0 = MIN(ay0, (long)q[1]);
                ax1 = MAX(ax1, (long)q[2]); ay1 = MAX(ay1, (long)q[3]);
                g_fb_pool_rect.nr--;
                if (k < g_fb_pool_rect.nr) memcpy(g_fb_pool_rect.r[k], g_fb_pool_rect.r[g_fb_pool_rect.nr], sizeof g_fb_pool_rect.r[0]);
                merged = 1;
                break;
            }
        }
        if (covered || !merged) break;
    }
    if (covered) return;
    if (g_fb_pool_rect.nr == 16) {
        for (int k = 0; k < g_fb_pool_rect.nr; k++) {
            ax0 = MIN(ax0, (long)g_fb_pool_rect.r[k][0]); ay0 = MIN(ay0, (long)g_fb_pool_rect.r[k][1]);
            ax1 = MAX(ax1, (long)g_fb_pool_rect.r[k][2]); ay1 = MAX(ay1, (long)g_fb_pool_rect.r[k][3]);
        }
        g_fb_pool_rect.nr = 0;
    }
    g_fb_pool_rect.r[g_fb_pool_rect.nr][0] = (uint32_t)ax0;
    g_fb_pool_rect.r[g_fb_pool_rect.nr][1] = (uint32_t)ay0;
    g_fb_pool_rect.r[g_fb_pool_rect.nr][2] = (uint32_t)ax1;
    g_fb_pool_rect.r[g_fb_pool_rect.nr][3] = (uint32_t)ay1;
    g_fb_pool_rect.nr++;
}
