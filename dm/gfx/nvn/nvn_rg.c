// Pure-C Submission Render Graph Engine for NVN -> Metal 4 (Chantier 2).
// Replaces bounded, redundant per-pass forward op scans with a single-pass submission IR
// and four global graph analysis passes: TBDR liveness, hoist/sandwich planning,
// [C] -> [C, D] depth pre-attachment, and exact MTL4VisibilityOptionResourceAlias dataflow.
#include "nvn_rg.h"
#include <stdlib.h>
#include <string.h>

enum {
    RG_MAX_NODES         = 16384,
    RG_MAX_RES           = 16384,
    RG_MAX_EDGES         = 131072,
    RG_HOIST_MAX_P1_DRAW = 1024,
    RG_HOIST_MAX_Q_NODES = 16,
    RG_HOIST_MAX_Q_DRAW  = 256,
    RG_ALIAS_DIRTY_CAP   = 64,
};

// All three indices contain the nearest following node plus one (zero
// means no use). A collision in a serial/heap bucket can only add a use:
// a kill is always checked against the actual resource and subresource.
struct rg_live {
    uint32_t group, next_span, next_serial, next_heap;
};

static inline uint64_t rg_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static uint64_t rg_res_hash(const nvn_rg_res_t *r) {
    // The full descriptor is compared on a hit. Hash the discriminating
    // fields together, avoiding a long dependency chain on every lookup.
    uint64_t h = rg_mix64(r->serial ^ r->mem_lo ^ ((uint64_t)r->lv << 48)
                          ^ ((uint64_t)r->sl << 32) ^ ((uint64_t)r->depth_plane << 60));
    h ^= rg_mix64(r->mem_hi ^ r->pool_id ^ ((uint64_t)r->format << 32) ^ (uint64_t)r->pool_off);
    return h ? h : 1ULL;
}

static int rg_res_eq(const nvn_rg_res_t *a, const nvn_rg_res_t *b) {
    return a->kind == b->kind
        && a->is_aliased == b->is_aliased
        && a->is_sparse == b->is_sparse
        && a->is_opaque == b->is_opaque
        && a->is_gpu_only == b->is_gpu_only
        && a->depth_plane == b->depth_plane
        && a->target == b->target
        && a->samples == b->samples
        && a->format == b->format
        && a->width == b->width
        && a->height == b->height
        && a->depth == b->depth
        && a->levels == b->levels
        && a->lv == b->lv
        && a->sl == b->sl
        && a->nl == b->nl
        && a->pool_id == b->pool_id
        && a->pool_off == b->pool_off
        && a->serial == b->serial
        && a->mem_lo == b->mem_lo
        && a->mem_hi == b->mem_hi
        && a->metal_root == b->metal_root
        && a->alias_group == b->alias_group;
}

static int rg_grow_res_map(nvn_rg_t *rg, uint32_t new_cap) {
    struct nvn_rg_res_slot *tab = (struct nvn_rg_res_slot *)calloc((size_t)new_cap, sizeof(*tab));
    if (!tab) return 0;
    uint32_t mask = new_cap - 1u;
    if (rg->res_map) {
        for (uint32_t i = 0; i < rg->res_map_cap; i++) {
            if (rg->res_map[i].epoch != rg->epoch) continue;
            uint32_t idx = (uint32_t)rg->res_map[i].hash & mask;
            while (tab[idx].epoch == rg->epoch) idx = (idx + 1u) & mask;
            tab[idx] = rg->res_map[i];
        }
        free(rg->res_map);
    }
    rg->res_map = tab;
    rg->res_map_cap = new_cap;
    return 1;
}

static int rg_grow_op_map(nvn_rg_t *rg, uint32_t new_cap) {
    nvn_rg_op_slot_t *tab = (nvn_rg_op_slot_t *)calloc((size_t)new_cap, sizeof(*tab));
    if (!tab) return 0;
    uint32_t mask = new_cap - 1u;
    if (rg->op_map) {
        for (uint32_t i = 0; i < rg->op_map_cap; i++) {
            if (rg->op_map[i].epoch != rg->epoch) continue;
            uint32_t idx = (uint32_t)rg_mix64((uintptr_t)rg->op_map[i].key >> 3) & mask;
            while (tab[idx].epoch == rg->epoch) idx = (idx + 1u) & mask;
            tab[idx] = rg->op_map[i];
        }
        free(rg->op_map);
    }
    rg->op_map = tab;
    rg->op_map_cap = new_cap;
    return 1;
}

void nvn_rg_init(nvn_rg_t *rg) {
    memset(rg, 0, sizeof(*rg));
    rg->epoch = 1;
}

void nvn_rg_destroy(nvn_rg_t *rg) {
    if (!rg) return;
    free(rg->res);
    free(rg->nodes);
    free(rg->edges);
    free(rg->last_edge);
    free(rg->live);
    free(rg->op_map);
    free(rg->res_map);
    memset(rg, 0, sizeof(*rg));
}

void nvn_rg_reset(nvn_rg_t *rg, int global_aliases_active, int initial_alias_dirty) {
    rg->n_res = 0;
    rg->n_nodes = 0;
    rg->n_edges = 0;
    rg->op_map_count = 0;
    rg->res_map_count = 0;
    rg->valid = 0;
    rg->overflowed = 0;
    rg->analyzed_passes = 0;
    rg->hoist_groups = 0;
    rg->global_aliases_active = (uint8_t)(global_aliases_active != 0);
    rg->initial_alias_dirty = (uint8_t)(initial_alias_dirty != 0);
    rg->final_alias_dirty = rg->initial_alias_dirty;
    if (++rg->epoch == 0) {
        rg->epoch = 1;
        if (rg->op_map && rg->op_map_cap) memset(rg->op_map, 0, (size_t)rg->op_map_cap * sizeof(*rg->op_map));
        if (rg->res_map && rg->res_map_cap) memset(rg->res_map, 0, (size_t)rg->res_map_cap * sizeof(*rg->res_map));
    }
}

int32_t nvn_rg_intern_res(nvn_rg_t *rg, const nvn_rg_res_t *desc) {
    if (!rg || !desc || rg->overflowed) return NVN_RG_RES_NONE;
    if (rg->res_map_cap == 0 || (rg->res_map_count + 1u) * 2u >= rg->res_map_cap) {
        uint32_t nc = rg->res_map_cap ? rg->res_map_cap * 2u : 256u;
        if (!rg_grow_res_map(rg, nc)) { rg->overflowed = 1; return NVN_RG_RES_NONE; }
    }
    uint64_t h = rg_res_hash(desc);
    uint32_t mask = rg->res_map_cap - 1u;
    uint32_t idx = (uint32_t)h & mask;
    while (rg->res_map[idx].epoch == rg->epoch) {
        if (rg->res_map[idx].hash == h && rg_res_eq(&rg->res[rg->res_map[idx].res_id], desc)) {
            return rg->res_map[idx].res_id;
        }
        idx = (idx + 1u) & mask;
    }
    if (rg->n_res >= RG_MAX_RES) { rg->overflowed = 1; return NVN_RG_RES_NONE; }
    if (rg->n_res == rg->cap_res) {
        uint32_t nc = rg->cap_res ? rg->cap_res * 2u : 256u;
        if (nc > RG_MAX_RES) nc = RG_MAX_RES;
        void *tmp = realloc(rg->res, (size_t)nc * sizeof(*rg->res));
        if (!tmp) { rg->overflowed = 1; return NVN_RG_RES_NONE; }
        rg->res = (nvn_rg_res_t *)tmp;
        tmp = realloc(rg->last_edge, (size_t)nc * sizeof(*rg->last_edge));
        if (!tmp) { rg->overflowed = 1; return NVN_RG_RES_NONE; }
        rg->last_edge = tmp;
        // The sort arrays live after the per-resource liveness records.
        tmp = realloc(rg->live, (size_t)nc * (sizeof(*rg->live) + 2 * sizeof(uint32_t)));
        if (!tmp) { rg->overflowed = 1; return NVN_RG_RES_NONE; }
        rg->live = tmp;
        rg->order = (uint32_t *)(rg->live + nc);
        rg->tmp = rg->order + nc;
        rg->cap_res = nc;
    }
    int32_t id = (int32_t)rg->n_res++;
    rg->res[id] = *desc;
    rg->last_edge[id] = UINT32_MAX;
    rg->res_map[idx].hash = h;
    rg->res_map[idx].res_id = id;
    rg->res_map[idx].epoch = rg->epoch;
    rg->res_map_count++;
    return id;
}

int32_t nvn_rg_add_node(nvn_rg_t *rg, nvn_rg_node_kind_t kind, const uint8_t *first_op, uint8_t call_depth) {
    if (!rg || rg->overflowed) return NVN_RG_NODE_NONE;
    if (rg->n_nodes >= RG_MAX_NODES) { rg->overflowed = 1; return NVN_RG_NODE_NONE; }
    if (rg->n_nodes == rg->cap_nodes) {
        uint32_t nc = rg->cap_nodes ? rg->cap_nodes * 2u : 128u;
        if (nc > RG_MAX_NODES) nc = RG_MAX_NODES;
        void *tmp = realloc(rg->nodes, (size_t)nc * sizeof(*rg->nodes));
        if (!tmp) { rg->overflowed = 1; return NVN_RG_NODE_NONE; }
        rg->nodes = (nvn_rg_node_t *)tmp;
        rg->cap_nodes = nc;
    }
    int32_t id = (int32_t)rg->n_nodes++;
    nvn_rg_node_t *nd = &rg->nodes[id];
    memset(nd, 0, sizeof(*nd));
    nd->kind = (uint8_t)kind;
    nd->call_depth = call_depth;
    nd->need_alias_vis = rg->global_aliases_active;
    nd->first_op = first_op;
    nd->edge_lo = rg->n_edges;
    nd->edge_hi = rg->n_edges;
    nd->preattach_node = NVN_RG_NODE_NONE;
    nd->hoist_q_lo = NVN_RG_NODE_NONE;
    nd->hoist_q_hi = NVN_RG_NODE_NONE;
    nd->hoist_p2_node = NVN_RG_NODE_NONE;
    for (int i = 0; i < NVN_RG_MAX_ATT; i++) nd->att[i].res_id = NVN_RG_RES_NONE;
    if (first_op) nvn_rg_bind_op(rg, first_op, id);
    return id;
}

int nvn_rg_add_edge(nvn_rg_t *rg, int32_t node_idx, int32_t res_id, uint32_t access) {
    if (!rg || rg->overflowed || node_idx < 0 || (uint32_t)node_idx >= rg->n_nodes || res_id < 0 || (uint32_t)res_id >= rg->n_res)
        return 0;
    nvn_rg_node_t *nd = &rg->nodes[node_idx];
    if ((uint32_t)node_idx + 1 != rg->n_nodes || nd->edge_hi != rg->n_edges) {
        rg->overflowed = 1;  // appending to an older range would splice two nodes
        return 0;
    }
    uint32_t prev = rg->last_edge[res_id];
    if (prev >= nd->edge_lo && prev < nd->edge_hi) {
        rg->edges[prev].access |= access;
        return 1;
    }
    if (rg->n_edges >= RG_MAX_EDGES) { rg->overflowed = 1; return 0; }
    if (rg->n_edges == rg->cap_edges) {
        uint32_t nc = rg->cap_edges ? rg->cap_edges * 2u : 512u;
        if (nc > RG_MAX_EDGES) nc = RG_MAX_EDGES;
        void *tmp = realloc(rg->edges, (size_t)nc * sizeof(*rg->edges));
        if (!tmp) { rg->overflowed = 1; return 0; }
        rg->edges = (nvn_rg_edge_t *)tmp;
        rg->cap_edges = nc;
    }
    rg->last_edge[res_id] = rg->n_edges;
    rg->edges[rg->n_edges].res_id = res_id;
    rg->edges[rg->n_edges].access = access;
    rg->n_edges++;
    nd->edge_hi = rg->n_edges;
    return 1;
}

void nvn_rg_bind_op(nvn_rg_t *rg, const uint8_t *op_ptr, int32_t node_idx) {
    if (!rg || !op_ptr || rg->overflowed) return;
    if (rg->op_map_cap == 0 || (rg->op_map_count + 1u) * 2u >= rg->op_map_cap) {
        uint32_t nc = rg->op_map_cap ? rg->op_map_cap * 2u : 256u;
        if (!rg_grow_op_map(rg, nc)) { rg->overflowed = 1; return; }
    }
    uint32_t mask = rg->op_map_cap - 1u;
    uint32_t idx = (uint32_t)rg_mix64((uintptr_t)op_ptr >> 3) & mask;
    while (rg->op_map[idx].epoch == rg->epoch) {
        if (rg->op_map[idx].key == op_ptr) {
            rg->op_map[idx].node_idx = node_idx;
            return;
        }
        idx = (idx + 1u) & mask;
    }
    rg->op_map[idx].key = op_ptr;
    rg->op_map[idx].node_idx = node_idx;
    rg->op_map[idx].epoch = rg->epoch;
    rg->op_map_count++;
}

int32_t nvn_rg_find_node(const nvn_rg_t *rg, const uint8_t *op_ptr) {
    if (!rg || !op_ptr || !rg->valid || !rg->op_map || !rg->op_map_cap) return NVN_RG_NODE_NONE;
    uint32_t mask = rg->op_map_cap - 1u;
    uint32_t idx = (uint32_t)rg_mix64((uintptr_t)op_ptr >> 3) & mask;
    while (rg->op_map[idx].epoch == rg->epoch) {
        if (rg->op_map[idx].key == op_ptr) return rg->op_map[idx].node_idx;
        idx = (idx + 1u) & mask;
    }
    return NVN_RG_NODE_NONE;
}

int nvn_rg_res_storage_overlap(const nvn_rg_res_t *a, const nvn_rg_res_t *b) {
    if (!a || !b) return 1;
    // Fast exact serial match for textures.
    if (a->kind == NVN_RG_RES_TEX && b->kind == NVN_RG_RES_TEX && a->serial && b->serial && a->serial == b->serial)
        return 1;
    // Sparse virtual resources can alias arbitrary backing pages regardless of guest VA.
    if (a->is_sparse || b->is_sparse) return 1;
    // Direct guest VA overlap when both spans are known.
    if (a->mem_lo && b->mem_lo && a->mem_hi > a->mem_lo && b->mem_hi > b->mem_lo) {
        return a->mem_lo < b->mem_hi && b->mem_lo < a->mem_hi;
    }
    // Same pool without resolved VA: compare pool offset + size when available.
    if (a->pool_id && b->pool_id && a->pool_id == b->pool_id) {
        uint64_t asz = a->mem_hi > a->mem_lo ? a->mem_hi - a->mem_lo : 0;
        uint64_t bsz = b->mem_hi > b->mem_lo ? b->mem_hi - b->mem_lo : 0;
        if (!asz || !bsz) return 1;
        uint64_t alo = (uint64_t)a->pool_off, blo = (uint64_t)b->pool_off;
        if (asz > UINT64_MAX - alo || bsz > UINT64_MAX - blo) return 1;
        return alo < blo + bsz && blo < alo + asz;
    }
    // Missing guest VA metadata: textures with distinct serials and no guest memory cannot alias guest VAs.
    if (a->kind == NVN_RG_RES_TEX && b->kind == NVN_RG_RES_TEX) {
        if (a->pool_id && b->pool_id && a->pool_id != b->pool_id) return 0;
        if ((!a->mem_lo || !b->mem_lo) && a->serial && b->serial && a->serial != b->serial
            && (!a->pool_id || !b->pool_id)) return 0;
    }
    if ((a->kind == NVN_RG_RES_TEX && !a->mem_lo && !a->pool_id && a->serial)
        || (b->kind == NVN_RG_RES_TEX && !b->mem_lo && !b->pool_id && b->serial))
        return 0;
    return (!a->mem_lo || !b->mem_lo);
}

int nvn_rg_res_sub_covers(const nvn_rg_res_t *target, const nvn_rg_res_t *killer) {
    if (!target || !killer || target->kind != NVN_RG_RES_TEX || killer->kind != NVN_RG_RES_TEX) return 0;
    if (target->depth_plane != killer->depth_plane) return 0;
    int same_backing = 0;
    if (target->pool_id && killer->pool_id) {
        same_backing = (target->pool_id == killer->pool_id && target->pool_off == killer->pool_off);
    } else if (target->serial && killer->serial) {
        same_backing = (target->serial == killer->serial);
    }
    if (!same_backing) return 0;
    // A recycled pool address alone cannot establish identity after a
    // remap. A conservative serial/heap bucket collision must never turn
    // two different byte ranges into a full overwrite.
    if (target->mem_lo && killer->mem_lo && target->mem_lo != killer->mem_lo) return 0;
    // GOB alignment can give different texel widths the same allocation size.
    if (target->format != killer->format || target->target != killer->target
        || target->width != killer->width || target->height != killer->height
        || target->depth != killer->depth || target->levels != killer->levels
        || target->samples != killer->samples)
        return 0;
    if (target->lv != killer->lv) return 0;
    uint32_t knl = killer->nl ? killer->nl : 1u;
    uint32_t tnl = target->nl ? target->nl : 1u;
    return target->sl >= killer->sl && (uint64_t)target->sl + tnl <= (uint64_t)killer->sl + knl;
}

static int rg_att_same_res(const nvn_rg_t *rg, int32_t ra, int32_t rb) {
    if (ra == rb) return 1;
    if (ra < 0 || rb < 0) return 0;
    const nvn_rg_res_t *a = &rg->res[ra], *b = &rg->res[rb];
    return a->serial == b->serial && a->pool_id == b->pool_id && a->pool_off == b->pool_off
        && a->format == b->format && a->lv == b->lv && a->sl == b->sl && a->nl == b->nl
        && a->width == b->width && a->height == b->height && a->samples == b->samples
        && a->depth_plane == b->depth_plane;
}

int nvn_rg_pass_rt_same(const nvn_rg_t *rg, const nvn_rg_node_t *a, const nvn_rg_node_t *b) {
    if (!rg || !a || !b || a->kind != NVN_RG_NODE_PASS || b->kind != NVN_RG_NODE_PASS) return 0;
    if (a->rt_hash != b->rt_hash) return 0;
    for (int i = 0; i < NVN_RG_MAX_ATT; i++) {
        if (!rg_att_same_res(rg, a->att[i].res_id, b->att[i].res_id)) return 0;
    }
    return 1;
}

// A clear-only node names just the cleared slots, even when the open
// encoder has more colors or depth. Only store planning allows this subset.
static int rg_pass_rt_subset(const nvn_rg_t *rg, const nvn_rg_node_t *open, const nvn_rg_node_t *tail) {
    if (tail->kind != NVN_RG_NODE_PASS) return 0;
    int shared = 0;
    for (int i = 0; i < NVN_RG_MAX_ATT; i++) {
        int32_t id = tail->att[i].res_id;
        if (id < 0) continue;
        if (!rg_att_same_res(rg, open->att[i].res_id, id)) return 0;
        shared = 1;
    }
    return shared;
}

// ---------- Pass 1: reverse tile liveness ----------
// A read through a different serial (or an aliased buffer) can overlap the
// middle of a render target. Group intersecting guest spans, without adding
// a pairwise overlap scan. A chain of overlaps can only keep extra stores.
// The common tiny case uses a bounded insertion sort. Large graphs take at
// most eight byte-radix passes, independent of span size and graph depth.
static void rg_storage_groups(nvn_rg_t *rg) {
    uint32_t *ids = rg->order, *tmp = rg->tmp, n = 0;
    uint64_t diff = 0;
    for (uint32_t i = 0; i < rg->n_res; ++i) {
        const nvn_rg_res_t *r = &rg->res[i];
        rg->live[i].group = i;
        rg->live[i].next_span = 0;
        if (r->serial) rg->live[r->serial & (rg->cap_res - 1)].next_serial = 0;
        if (r->alias_group && r->alias_group != UINT64_MAX)
            rg->live[rg_mix64(r->alias_group) & (rg->cap_res - 1)].next_heap = 0;
        if (r->kind == NVN_RG_RES_BUF && !r->is_sparse && !r->is_aliased) continue;
        if (!r->mem_lo || r->mem_hi <= r->mem_lo || r->is_sparse) continue;
        ids[n++] = i;
        diff |= r->mem_lo ^ rg->res[ids[0]].mem_lo;
    }
    if (n <= 24) {
        for (uint32_t i = 1; i < n; ++i) {
            uint32_t id = ids[i], j = i;
            while (j && rg->res[ids[j-1]].mem_lo > rg->res[id].mem_lo) {
                ids[j] = ids[j-1];
                --j;
            }
            ids[j] = id;
        }
    } else {
        for (unsigned shift = 0; diff; shift += 8, diff >>= 8) {
            if (!(diff & 255)) continue;
            uint32_t count[256] = {0};
            for (uint32_t i = 0; i < n; ++i) ++count[(rg->res[ids[i]].mem_lo >> shift) & 255];
            uint32_t sum = 0;
            for (unsigned i = 0; i < 256; ++i) {
                uint32_t cnt = count[i];
                count[i] = sum;
                sum += cnt;
            }
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t id = ids[i];
                tmp[count[(rg->res[id].mem_lo >> shift) & 255]++] = id;
            }
            uint32_t *swap = ids; ids = tmp; tmp = swap;
        }
    }
    uint64_t hi = 0;
    uint32_t group = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t id = ids[i];
        if (rg->res[id].mem_lo >= hi) group = id;
        if (rg->res[id].mem_hi > hi) hi = rg->res[id].mem_hi;
        rg->live[id].group = group;
    }
}

static inline uint32_t rg_earlier(uint32_t a, uint32_t b) {
    return !a || (b && b < a) ? b : a;
}

// The same texture can have several descriptors, and unrelated guest VAs
// can share one placement heap. Keep both identities in addition to the VA.
static inline uint32_t rg_next_use(nvn_rg_t *rg, int32_t id, uint32_t at) {
    const nvn_rg_res_t *r = &rg->res[id];
    uint32_t *span = &rg->live[rg->live[id].group].next_span;
    uint32_t next = *span;
    if (at) *span = at;
    if (r->serial) {
        uint32_t *ser = &rg->live[r->serial & (rg->cap_res - 1)].next_serial;
        next = rg_earlier(next, *ser);
        if (at) *ser = at;
    }
    if (r->alias_group && r->alias_group != UINT64_MAX) {
        uint32_t *heap = &rg->live[rg_mix64(r->alias_group) & (rg->cap_res - 1)].next_heap;
        next = rg_earlier(next, *heap);
        if (at) *heap = at;
    }
    return next;
}

static int rg_unknown_span(const nvn_rg_res_t *r) {
    if (r->is_sparse) return 1;
    if (r->mem_lo && r->mem_hi > r->mem_lo) return 0;
    return !(r->kind == NVN_RG_RES_TEX && !r->pool_id && !r->mem_lo && r->serial);
}

// Examine only the next touching node. Opening actions precede opaque
// shader reads. Depth and stencil have independent load actions, even when
// the two aspects share one allocation. A hard stop precedes all actions.
static uint8_t rg_opening_kill(const nvn_rg_t *rg, const nvn_rg_node_t *q, const nvn_rg_res_t *r) {
    if (q->flags & (NVN_RG_NF_SYNC_HARD_STOP | NVN_RG_NF_COND_UNKNOWN)) return 0;
    if (q->kind == NVN_RG_NODE_CLEAR_TEX && q->edge_hi == q->edge_lo + 1) {
        const nvn_rg_edge_t *e = &rg->edges[q->edge_lo];
        const nvn_rg_res_t *k = &rg->res[e->res_id];
        if ((e->access & NVN_RG_ACC_FULL_KILL) && !k->is_opaque && !k->is_sparse
            && nvn_rg_res_sub_covers(r, k)) return NVN_RG_LOAD_CLEAR;
    }
    if (q->kind != NVN_RG_NODE_PASS) return 0;
    for (unsigned s = 0; s < NVN_RG_MAX_ATT; ++s) {
        const nvn_rg_att_t *a = &q->att[s];
        if (a->res_id < 0) continue;
        const nvn_rg_res_t *k = &rg->res[a->res_id];
        if (a->load_kind != NVN_RG_LOAD_LOAD && !k->is_opaque && !k->is_sparse
            && nvn_rg_res_sub_covers(r, k)) return a->load_kind;
        if (nvn_rg_res_storage_overlap(r, k)) {
            if (r->depth_plane && k->depth_plane && r->depth_plane != k->depth_plane
                && r->serial && r->serial == k->serial) continue;
            return 0;
        }
    }
    return 0;
}

void nvn_rg_solve_tbdr(nvn_rg_t *rg) {
    if (!rg || rg->overflowed) return;
    rg->analyzed_passes = 0;
    uint32_t stop = 0;
    if (rg->n_nodes > 1) rg_storage_groups(rg);
    for (uint32_t pi = rg->n_nodes; pi-- > 0;) {
        nvn_rg_node_t *p = &rg->nodes[pi];
        if (p->kind == NVN_RG_NODE_PASS) {
            rg->analyzed_passes++;
            // 1) Unwritten color slots and unused depth/stencil across the entire pass (unbounded).
            uint32_t unw = 0;
            for (int s = 0; s < 8; s++) {
                if (p->att[s].res_id != NVN_RG_RES_NONE && p->att[s].load_kind == NVN_RG_LOAD_LOAD && !p->att[s].written) {
                    unw |= 1u << s;
                }
            }
            int has_d = p->att[8].res_id != NVN_RG_RES_NONE;
            int has_s = p->att[9].res_id != NVN_RG_RES_NONE;
            if ((has_d || has_s)
                && (!has_d || (p->att[8].load_kind == NVN_RG_LOAD_LOAD && !p->att[8].used && !p->att[8].written))
                && (!has_s || (p->att[9].load_kind == NVN_RG_LOAD_LOAD && !p->att[9].used && !p->att[9].written))) {
                unw |= 1u << 8;
            }
            // A copy whose deferral depends on live GPU state can end the physical
            // encoder. Its continuation may consume any tile, including depth.
            p->unwritten_mask = (p->flags & NVN_RG_NF_MAY_SPLIT) ? 0 : unw;

            uint32_t dead = 0, dead_fs = 0, mless_cand = 0;
            for (unsigned s = 0; s < NVN_RG_MAX_ATT; ++s) {
                const nvn_rg_att_t *a = &p->att[s];
                if (a->res_id < 0 || !a->ov_ok) continue;
                const nvn_rg_res_t *r = &rg->res[a->res_id];
                if (a->discarded_mid) {
                    dead |= 1u << s;
                } else if (pi + 1 < rg->n_nodes && !r->is_opaque && !rg_unknown_span(r)) {
                    uint32_t next = rg_next_use(rg, a->res_id, 0);
                    if (stop && (!next || stop < next)) {
                        if (rg->nodes[stop-1].flags & NVN_RG_NF_LAZY_TEX) p->flags |= NVN_RG_NF_LAZY_TEX;
                    } else if (next) {
                        uint8_t kill = rg_opening_kill(rg, &rg->nodes[next-1], r);
                        if (kill) dead |= 1u << s;
                        if (kill == NVN_RG_LOAD_OVERWRITE) dead_fs |= 1u << s;
                    }
                }
                if (a->load_kind != NVN_RG_LOAD_LOAD && r->is_gpu_only) mless_cand |= 1u << s;
            }

            // Combined depth-stencil memoryless safety: if slots 8 and 9 share the same backing serial/pool,
            // both planes must be proved dead to promote to memoryless.
            uint32_t mless = dead & mless_cand;
            if (has_d && has_s && (mless & (3u << 8)) != 0) {
                const nvn_rg_res_t *dr = &rg->res[p->att[8].res_id];
                const nvn_rg_res_t *sr = &rg->res[p->att[9].res_id];
                if (dr->serial == sr->serial && dr->pool_id == sr->pool_id && dr->pool_off == sr->pool_off
                    && ((mless >> 8) & 3u) != 3u) {
                    mless &= ~(3u << 8);
                }
            }
            p->dead_store_mask = dead;
            p->dead_store_fs_mask = dead_fs;
            p->memoryless_mask = (p->flags & NVN_RG_NF_MAY_SPLIT) ? 0 : mless;
        }

        // Publish this node only after all of its outputs have been solved.
        if (!pi) break;
        if (p->flags & (NVN_RG_NF_SYNC_HARD_STOP | NVN_RG_NF_OPAQUE_READ)) stop = pi + 1;
        if (p->flags & NVN_RG_NF_SYNC_HARD_STOP) continue;
        if (p->kind == NVN_RG_NODE_PASS) {
            for (int s = 0; s < NVN_RG_MAX_ATT; ++s) {
                int32_t id = p->att[s].res_id;
                if (id < 0) continue;
                if (rg_unknown_span(&rg->res[id])) stop = pi + 1;
                rg_next_use(rg, id, pi + 1);
            }
        }
        if (p->flags & NVN_RG_NF_OPAQUE_READ) continue;
        for (uint32_t i = p->edge_lo; i < p->edge_hi; ++i) {
            int32_t id = rg->edges[i].res_id;
            const nvn_rg_res_t *r = &rg->res[id];
            if (r->kind == NVN_RG_RES_BUF && !r->is_aliased && !r->is_sparse) continue;
            if (rg_unknown_span(r)) stop = pi + 1;
            rg_next_use(rg, id, pi + 1);
        }
    }
}

// Check if two nodes a and b have any RAW/WAR/WAW hazard over their resources (including RT attachments).
static int rg_nodes_conflict(const nvn_rg_t *rg, const nvn_rg_node_t *a, const nvn_rg_node_t *b) {
    if ((a->flags | b->flags) & NVN_RG_NF_WIDE_READ) return 1;
    if ((a->flags & NVN_RG_NF_OPAQUE_WRITE) || (b->flags & NVN_RG_NF_OPAQUE_WRITE)) return 1;
    if ((a->flags & NVN_RG_NF_OPAQUE_READ) && (b->flags & (NVN_RG_NF_SHADER_WRITE | NVN_RG_NF_OPAQUE_WRITE))) return 1;
    if ((b->flags & NVN_RG_NF_OPAQUE_READ) && (a->flags & (NVN_RG_NF_SHADER_WRITE | NVN_RG_NF_OPAQUE_WRITE))) return 1;

    // Collect writes & reads from both nodes (attachments + edges).
    // Check a's attachments against b's attachments & edges.
    if (a->kind == NVN_RG_NODE_PASS) {
        for (int sa = 0; sa < NVN_RG_MAX_ATT; sa++) {
            int32_t ra = a->att[sa].res_id;
            if (ra == NVN_RG_RES_NONE) continue;
            const nvn_rg_res_t *ta = &rg->res[ra];
            int a_writes = a->att[sa].written || a->att[sa].load_kind == NVN_RG_LOAD_CLEAR || a->att[sa].discarded_mid;
            // Opaque read in b conflicts with any write in a.
            if (a_writes && (b->flags & NVN_RG_NF_OPAQUE_READ)) return 1;
            if (b->kind == NVN_RG_NODE_PASS) {
                for (int sb = 0; sb < NVN_RG_MAX_ATT; sb++) {
                    int32_t rb = b->att[sb].res_id;
                    if (rb == NVN_RG_RES_NONE) continue;
                    int b_writes = b->att[sb].written || b->att[sb].load_kind == NVN_RG_LOAD_CLEAR || b->att[sb].discarded_mid;
                    if ((a_writes || b_writes) && nvn_rg_res_storage_overlap(ta, &rg->res[rb])) return 1;
                }
            }
            for (uint32_t eb = b->edge_lo; eb < b->edge_hi; eb++) {
                const nvn_rg_edge_t *e = &rg->edges[eb];
                int b_writes = (e->access & (NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL | NVN_RG_ACC_RT_WRITE)) != 0;
                if ((a_writes || b_writes) && nvn_rg_res_storage_overlap(ta, &rg->res[e->res_id])) return 1;
            }
        }
    }
    if (b->kind == NVN_RG_NODE_PASS) {
        for (int sb = 0; sb < NVN_RG_MAX_ATT; sb++) {
            int32_t rb = b->att[sb].res_id;
            if (rb == NVN_RG_RES_NONE) continue;
            const nvn_rg_res_t *tb = &rg->res[rb];
            int b_writes = b->att[sb].written || b->att[sb].load_kind == NVN_RG_LOAD_CLEAR || b->att[sb].discarded_mid;
            if (b_writes && (a->flags & NVN_RG_NF_OPAQUE_READ)) return 1;
            for (uint32_t ea = a->edge_lo; ea < a->edge_hi; ea++) {
                const nvn_rg_edge_t *e = &rg->edges[ea];
                int a_writes = (e->access & (NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL | NVN_RG_ACC_RT_WRITE)) != 0;
                if ((a_writes || b_writes) && nvn_rg_res_storage_overlap(tb, &rg->res[e->res_id])) return 1;
            }
        }
    }
    // Check explicit edge x edge pairs.
    for (uint32_t ea = a->edge_lo; ea < a->edge_hi; ea++) {
        const nvn_rg_edge_t *xa = &rg->edges[ea];
        int aw = (xa->access & (NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL | NVN_RG_ACC_RT_WRITE)) != 0;
        const nvn_rg_res_t *ra = &rg->res[xa->res_id];
        for (uint32_t eb = b->edge_lo; eb < b->edge_hi; eb++) {
            const nvn_rg_edge_t *xb = &rg->edges[eb];
            int bw = (xb->access & (NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL | NVN_RG_ACC_RT_WRITE)) != 0;
            if (!aw && !bw) continue;
            if (nvn_rg_res_storage_overlap(ra, &rg->res[xb->res_id])) return 1;
        }
    }
    return 0;
}

// ---------- Pass 2: Global Compute & Render-Pass Sandwich Hoisting Planner ----------
// Detects P1 -> [Q_1 .. Q_k] -> P2 patterns in O(nodes) where P1 and P2 share identical RTs
// and every Q_j (compute dispatch, independent offscreen pass, or full CLEAR_TEX) has zero
// RAW/WAR/WAW hazard against P1. Also gives every non-candidate pass an O(1) negative answer
// so replay skips speculative 3,072 / 4,096-op lookahead scans completely.
void nvn_rg_plan_hoist(nvn_rg_t *rg) {
    if (!rg || rg->overflowed) return;
    rg->hoist_groups = 0;
    for (uint32_t i = 0; i < rg->n_nodes; i++) {
        nvn_rg_node_t *p1 = &rg->nodes[i];
        if (p1->kind != NVN_RG_NODE_PASS) continue;
        if (p1->flags & (NVN_RG_NF_MESH_TASKS | NVN_RG_NF_TRANSFORM_FB | NVN_RG_NF_SHADER_WRITE)) continue;
        if (!p1->draw_count || p1->draw_count > RG_HOIST_MAX_P1_DRAW) continue;

        int has_cs = 0;
        int has_standalone_cs = 0;
        int has_rp = 0;
        uint32_t q_draws = 0;
        uint32_t q_count = 0;
        uint32_t q_lo = i + 1u;
        int32_t p2_idx = NVN_RG_NODE_NONE;
        int ok = 1;

        for (uint32_t j = q_lo; j < rg->n_nodes && q_count <= RG_HOIST_MAX_Q_NODES; j++) {
            const nvn_rg_node_t *q = &rg->nodes[j];
            if (q->cmd_idx != p1->cmd_idx) { ok = 0; break; }
            if (q->kind == NVN_RG_NODE_PASS && nvn_rg_pass_rt_same(rg, p1, q)) {
                if (j > q_lo) {
                    // A continuation pass P2 that opens with CLEAR/DISCARD cannot merge into P1
                    // in Metal 4, and merging P1+P2 when P2 writes slots that P1 left unwritten
                    // would defeat P1's unwritten-attachment memoryless load elision.
                    int can_merge = 1;
                    for (int s = 0; s < NVN_RG_MAX_ATT; s++) {
                        if (q->att[s].res_id != NVN_RG_RES_NONE
                            && (q->att[s].load_kind == NVN_RG_LOAD_CLEAR
                                || q->att[s].load_kind == NVN_RG_LOAD_DISCARD)) {
                            can_merge = 0;
                            break;
                        }
                    }
                    if (can_merge && (p1->unwritten_mask & ~q->unwritten_mask) != 0) can_merge = 0;
                    if (can_merge) p2_idx = (int32_t)j;
                    else ok = 0;
                    break;
                }
                // Back-to-back same-RT pass with nothing in between: already merged by rt_same.
                ok = 0;
                break;
            }
            if (q->flags & (NVN_RG_NF_SYNC_HARD_STOP | NVN_RG_NF_MESH_TASKS | NVN_RG_NF_TRANSFORM_FB)) {
                ok = 0;
                break;
            }
            if (q->kind == NVN_RG_NODE_SYNC) {
                // Only pure ordering/invalidation barriers that do not carry hard sync stops are hoist-compatible.
                if (!(q->flags & NVN_RG_NF_SYNC_BARRIER)) { ok = 0; break; }
                continue;
            }
            if (q->kind == NVN_RG_NODE_COPY) {
                // Plain UBO update / small copy inside sandwich stops general hoisting unless handled by ubd.
                ok = 0;
                break;
            }
            if (q->call_depth != p1->call_depth) { ok = 0; break; }
            if (q->kind == NVN_RG_NODE_COMPUTE) {
                if (q->flags & NVN_RG_NF_INDIRECT) { ok = 0; break; }
                if (rg_nodes_conflict(rg, p1, q)) { ok = 0; break; }
                has_cs = 1;
                if (!has_rp) has_standalone_cs = 1;
                q_count++;
                continue;
            }
            if (q->kind == NVN_RG_NODE_PASS) {
                if (q->draw_count > RG_HOIST_MAX_Q_DRAW || q_draws + q->draw_count > RG_HOIST_MAX_Q_DRAW) { ok = 0; break; }
                if (rg_nodes_conflict(rg, p1, q)) { ok = 0; break; }
                q_draws += q->draw_count;
                has_rp = 1;
                q_count++;
                continue;
            }
            if (q->kind == NVN_RG_NODE_CLEAR_TEX) {
                if (rg_nodes_conflict(rg, p1, q)) { ok = 0; break; }
                q_count++;
                continue;
            }
            ok = 0;
            break;
        }

        if (has_standalone_cs) {
            p1->has_cs_hoist = 1;
        }
        if (ok && p2_idx != NVN_RG_NODE_NONE && q_count > 0) {
            if (has_cs) p1->has_cs_hoist = 1;
            if (has_cs || has_rp) p1->hoist_p2_node = p2_idx;
            if (has_rp) {
                p1->has_rp_hoist = 1;
                p1->hoist_q_lo = (int32_t)q_lo;
                p1->hoist_q_hi = p2_idx;
                rg->hoist_groups++;
            }
        }
    }

    // A proposed fusion may still be declined by replay. Keep the input of P1,
    // but only drop a store if it is dead both separately and at the end of P2.
    // In particular, a fullscreen P2 kills P1's pixels, never its own. Work
    // backwards so successive continuations inherit the last output requirement.
    for (uint32_t i = rg->n_nodes; i-- > 0;) {
        nvn_rg_node_t *p = &rg->nodes[i];
        if (p->kind != NVN_RG_NODE_PASS) continue;
        int32_t next = p->hoist_p2_node;
        if (next < 0) {
            // A list boundary or an ordering barrier can leave the encoder
            // open. Even a full color clear can then be an in-pass draw.
            uint32_t j = i + 1;
            while (j < rg->n_nodes && rg->nodes[j].kind == NVN_RG_NODE_SYNC
                   && (rg->nodes[j].flags & NVN_RG_NF_SYNC_BARRIER)
                   && !(rg->nodes[j].flags & NVN_RG_NF_SYNC_HARD_STOP)) ++j;
            if (j < rg->n_nodes && (j != i + 1 || rg->nodes[j].cmd_idx != p->cmd_idx)
                && rg_pass_rt_subset(rg, p, &rg->nodes[j])) next = (int32_t)j;
        }
        if (next < 0) continue;
        const nvn_rg_node_t *tail = &rg->nodes[next];
        p->dead_store_mask &= tail->dead_store_mask;
        p->dead_store_fs_mask &= p->dead_store_mask;
        p->memoryless_mask &= p->dead_store_mask;
        p->unwritten_mask &= tail->unwritten_mask;
        p->flags |= tail->flags & NVN_RG_NF_MAY_SPLIT;
        if (p->flags & NVN_RG_NF_MAY_SPLIT) p->memoryless_mask = 0;
    }
}

// ---------- Pass 3: [C] -> [C, D] Depth Pre-Attachment Solver ----------
// Identifies color-only passes immediately followed by a pass with identical (or prefix) color
// attachments plus a depth attachment, eliminating 512-op forward scans on all other passes.
void nvn_rg_solve_preattach(nvn_rg_t *rg) {
    if (!rg || rg->overflowed) return;
    for (uint32_t i = 0; i + 1u < rg->n_nodes; i++) {
        nvn_rg_node_t *p = &rg->nodes[i];
        if (p->kind != NVN_RG_NODE_PASS) continue;
        if (!(p->flags & NVN_RG_NF_HAS_COLOR_ATT) || (p->flags & NVN_RG_NF_HAS_DEPTH_ATT)) continue;
        if (p->draw_count > 32) continue;

        for (uint32_t j = i + 1u; j < rg->n_nodes && j <= i + 4u; j++) {
            const nvn_rg_node_t *q = &rg->nodes[j];
            if (q->kind == NVN_RG_NODE_SYNC && (q->flags & NVN_RG_NF_SYNC_BARRIER) && !(q->flags & NVN_RG_NF_SYNC_HARD_STOP))
                continue;
            if (q->kind != NVN_RG_NODE_PASS || !(q->flags & NVN_RG_NF_HAS_DEPTH_ATT) || !(q->flags & NVN_RG_NF_HAS_COLOR_ATT))
                break;
            if (!q->draw_count || (q->flags & NVN_RG_NF_HAS_DS_CLEAR)) break;
            // Check color prefix compatibility: every bound color slot in q must match p's color slot.
            int ok = 1;
            int nc_p = 0, nc_q = 0;
            for (int s = 0; s < 8; s++) {
                if (p->att[s].res_id != NVN_RG_RES_NONE) nc_p = s + 1;
                if (q->att[s].res_id != NVN_RG_RES_NONE) nc_q = s + 1;
            }
            if (nc_q < 1 || nc_q > nc_p) ok = 0;
            for (int s = 0; s < nc_q && ok; s++) {
                if (!rg_att_same_res(rg, p->att[s].res_id, q->att[s].res_id)) ok = 0;
            }
            // Depth target in q must not overlap any color attachment or read in p.
            int32_t drid = q->att[8].res_id != NVN_RG_RES_NONE ? q->att[8].res_id : q->att[9].res_id;
            if (ok && drid != NVN_RG_RES_NONE) {
                const nvn_rg_res_t *dr = &rg->res[drid];
                for (int s = 0; s < nc_p && ok; s++) {
                    if (p->att[s].res_id != NVN_RG_RES_NONE && nvn_rg_res_storage_overlap(dr, &rg->res[p->att[s].res_id]))
                        ok = 0;
                }
                for (uint32_t ei = p->edge_lo; ei < p->edge_hi && ok; ei++) {
                    if (nvn_rg_res_storage_overlap(dr, &rg->res[rg->edges[ei].res_id])) ok = 0;
                }
                if (p->flags & NVN_RG_NF_OPAQUE_READ) ok = 0;
            }
            if (ok) {
                p->can_preattach_depth = 1;
                p->preattach_node = (int32_t)j;
            }
            break;
        }
    }
}

// Two views of one Metal texture use normal Device visibility. This
// says nothing about a *different* tenant of the same heap, so seeing the
// writer again never retires it. Sparse and untyped aliases stay opaque.
static int rg_alias_conflict(const nvn_rg_res_t *a, const nvn_rg_res_t *b) {
    if (a->alias_group == UINT64_MAX || b->alias_group == UINT64_MAX
        || a->is_sparse || b->is_sparse || a->is_opaque || b->is_opaque) return 1;
    if (a->alias_group && a->alias_group == b->alias_group)
        return !a->metal_root || a->metal_root != b->metal_root;
    return nvn_rg_res_storage_overlap(a, b);
}

// ---------- Pass 4: Exact MTL4VisibilityOptionResourceAlias Dataflow Solver ----------
// Tracks which storage-aliased resources were written since the last ResourceAlias flush.
// Any node whose read set (attachments + shader/copy edges) is provably disjoint from all
// unflushed aliased/opaque writers gets need_alias_vis = 0 (narrowing its Metal 4 entry barrier
// from MTL4VisibilityOptionDevice | ResourceAlias to MTL4VisibilityOptionDevice).
void nvn_rg_solve_alias_vis(nvn_rg_t *rg) {
    if (!rg || rg->overflowed) return;
    if (!rg->global_aliases_active) {
        for (uint32_t i = 0; i < rg->n_nodes; i++) rg->nodes[i].need_alias_vis = 0;
        rg->final_alias_dirty = 0;
        return;
    }

    int32_t dirty_res[RG_ALIAS_DIRTY_CAP];
    uint32_t n_dirty = 0;
    int dirty_all = rg->initial_alias_dirty != 0;

    for (uint32_t i = 0; i < rg->n_nodes; i++) {
        nvn_rg_node_t *nd = &rg->nodes[i];

        // 1) Determine whether this node can observe any currently unflushed aliased write.
        int need_flush = 0;
        if (dirty_all || n_dirty > 0) {
            if (nd->flags & (NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE | NVN_RG_NF_SYNC_HARD_STOP)) {
                need_flush = 1;
            } else {
                // Check loaded attachments on a render pass.
                if (nd->kind == NVN_RG_NODE_PASS) {
                    for (int s = 0; s < NVN_RG_MAX_ATT && !need_flush; s++) {
                        int32_t rid = nd->att[s].res_id;
                        if (rid == NVN_RG_RES_NONE) continue;
                        const nvn_rg_res_t *r = &rg->res[rid];
                        if (!r->is_aliased && !r->is_sparse) continue;
                        if (dirty_all) { need_flush = 1; break; }
                        for (uint32_t d = 0; d < n_dirty; d++) {
                            const nvn_rg_res_t *dr = &rg->res[dirty_res[d]];
                            if (rg_alias_conflict(r, dr)) { need_flush = 1; break; }
                        }
                    }
                }
                // Check all read/alias edges on the node.
                for (uint32_t ei = nd->edge_lo; ei < nd->edge_hi && !need_flush; ei++) {
                    const nvn_rg_edge_t *e = &rg->edges[ei];
                    const nvn_rg_res_t *r = &rg->res[e->res_id];
                    int alias_acc = r->is_aliased || r->is_sparse || ((e->access & (NVN_RG_ACC_ALIAS_READ | NVN_RG_ACC_ALIAS_WRITE)) != 0);
                    if (!alias_acc) continue;
                    if (dirty_all) { need_flush = 1; break; }
                    for (uint32_t d = 0; d < n_dirty; d++) {
                        const nvn_rg_res_t *dr = &rg->res[dirty_res[d]];
                        if (rg_alias_conflict(r, dr)) { need_flush = 1; break; }
                    }
                }
            }
        }

        nd->need_alias_vis = (uint8_t)need_flush;
        // A requirement is not an encoded barrier. A relaxed same-object
        // read can satisfy it without flushing the heap's other aliases.
        if (nd->flags & NVN_RG_NF_ALIAS_BARRIER) {
            dirty_all = 0;
            n_dirty = 0;
        }

        // 2) Record any aliased or opaque writes performed by this node for downstream nodes.
        if (nd->flags & (NVN_RG_NF_OPAQUE_WRITE | NVN_RG_NF_SYNC_HARD_STOP)) {
            dirty_all = 1;
            continue;
        }
        if (nd->kind == NVN_RG_NODE_PASS) {
            for (int s = 0; s < NVN_RG_MAX_ATT && !dirty_all; s++) {
                int32_t rid = nd->att[s].res_id;
                if (rid == NVN_RG_RES_NONE) continue;
                int wrote = nd->att[s].written || nd->att[s].load_kind == NVN_RG_LOAD_CLEAR;
                if (!wrote) continue;
                const nvn_rg_res_t *r = &rg->res[rid];
                if (!r->is_aliased && !r->is_sparse) continue;
                int seen = 0;
                for (uint32_t d = 0; d < n_dirty; d++) if (dirty_res[d] == rid) { seen = 1; break; }
                if (!seen) {
                    if (n_dirty < RG_ALIAS_DIRTY_CAP) dirty_res[n_dirty++] = rid;
                    else dirty_all = 1;
                }
            }
        }
        for (uint32_t ei = nd->edge_lo; ei < nd->edge_hi && !dirty_all; ei++) {
            const nvn_rg_edge_t *e = &rg->edges[ei];
            if (!(e->access & (NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL | NVN_RG_ACC_RT_WRITE | NVN_RG_ACC_ALIAS_WRITE)))
                continue;
            const nvn_rg_res_t *r = &rg->res[e->res_id];
            if (!r->is_aliased && !r->is_sparse && !(e->access & NVN_RG_ACC_ALIAS_WRITE)) continue;
            int seen = 0;
            for (uint32_t d = 0; d < n_dirty; d++) if (dirty_res[d] == e->res_id) { seen = 1; break; }
            if (!seen) {
                if (n_dirty < RG_ALIAS_DIRTY_CAP) dirty_res[n_dirty++] = e->res_id;
                else dirty_all = 1;
            }
        }
    }

    rg->final_alias_dirty = (uint8_t)(dirty_all || n_dirty > 0);
}

void nvn_rg_analyze(nvn_rg_t *rg) {
    if (!rg || rg->overflowed) {
        if (rg) rg->valid = 0;
        return;
    }
    nvn_rg_solve_tbdr(rg);
    nvn_rg_plan_hoist(rg);
    nvn_rg_solve_preattach(rg);
    nvn_rg_solve_alias_vis(rg);
    rg->valid = 1;
}

int nvn_rg_query_pass(const nvn_rg_t *rg, const uint8_t *op_ptr, nvn_pass_plan_t *out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    out->node_idx = NVN_RG_NODE_NONE;
    out->hoist_q_lo = NVN_RG_NODE_NONE;
    out->hoist_q_hi = NVN_RG_NODE_NONE;
    out->need_alias_vis = rg ? rg->global_aliases_active : 1;
    if (!rg || !rg->valid || !op_ptr) return 0;
    int32_t idx = nvn_rg_find_node(rg, op_ptr);
    if (idx < 0 || (uint32_t)idx >= rg->n_nodes) return 0;
    const nvn_rg_node_t *nd = &rg->nodes[idx];
    if (nd->kind != NVN_RG_NODE_PASS) return 0;
    out->node_idx = idx;
    out->unwritten_mask = nd->unwritten_mask;
    out->memoryless_mask = nd->memoryless_mask;
    out->dead_store_mask = nd->dead_store_mask;
    out->scissor_max_w = nd->scissor_max_w;
    out->scissor_max_h = nd->scissor_max_h;
    out->last_depth_write_ord = nd->last_depth_write_ord;
    out->draw_count = nd->draw_count;
    out->hoist_q_lo = nd->hoist_q_lo;
    out->hoist_q_hi = nd->hoist_q_hi;
    out->scissor_bounded = nd->scissor_bounded;
    out->can_preattach_depth = nd->can_preattach_depth;
    out->has_cs_hoist = nd->has_cs_hoist;
    out->has_rp_hoist = nd->has_rp_hoist;
    out->need_alias_vis = nd->need_alias_vis;
    out->has_later_ds_clear = (uint8_t)((nd->flags & NVN_RG_NF_HAS_DS_CLEAR) != 0);
    return 1;
}
