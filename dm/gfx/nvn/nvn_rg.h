// Pure-C Submission Render Graph IR and TBDR / Dependency / Barrier Solver for NVN -> Metal 4.
// Compiles standalone (no Objective-C or Metal headers) so host, iOS, and ASan/UBSan unit tests
// exercise the exact same graph representation and optimization passes.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "nvn_replay_ctx.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NVN_RG_MAX_ATT = 10,             // 0..7 color, 8 depth, 9 stencil
    NVN_RG_RES_NONE = -1,
    NVN_RG_NODE_NONE = -1,
};

typedef enum nvn_rg_res_kind {
    NVN_RG_RES_TEX = 1,
    NVN_RG_RES_BUF = 2,
} nvn_rg_res_kind_t;

typedef enum nvn_rg_node_kind {
    NVN_RG_NODE_PASS = 1,
    NVN_RG_NODE_COMPUTE = 2,
    NVN_RG_NODE_COPY = 3,
    NVN_RG_NODE_CLEAR_TEX = 4,
    NVN_RG_NODE_SYNC = 5,
} nvn_rg_node_kind_t;

typedef enum nvn_rg_load_kind {
    NVN_RG_LOAD_LOAD = 0,
    NVN_RG_LOAD_CLEAR = 1,
    NVN_RG_LOAD_DISCARD = 2,
    NVN_RG_LOAD_OVERWRITE = 3,       // statically proven full-viewport overwrite (first_draw_dontcare / fs_cover)
} nvn_rg_load_kind_t;

// Resource access flags on graph edges.
enum {
    NVN_RG_ACC_READ          = 1u << 0,   // texture/image/buffer/copy read
    NVN_RG_ACC_WRITE         = 1u << 1,   // shader/copy/clear write (partial or full)
    NVN_RG_ACC_FULL_KILL     = 1u << 2,   // provably overwrites or discards the entire exact subresource before reading
    NVN_RG_ACC_RT_LOAD       = 1u << 3,   // attached as RT with load (or partial scissor clear)
    NVN_RG_ACC_RT_WRITE      = 1u << 4,   // written via rasterization or full clear in a render pass
    NVN_RG_ACC_RT_DISCARD    = 1u << 5,   // explicitly discarded (OP_DISCARD_*)
    NVN_RG_ACC_RT_FS_OVERWR  = 1u << 6,   // full-screen first draw overwrite without load/blend/discard
    NVN_RG_ACC_ALIAS_WRITE   = 1u << 7,   // write through a storage-aliased Metal resource
    NVN_RG_ACC_ALIAS_READ    = 1u << 8,   // read through a storage-aliased Metal resource
};

// Synchronisation / opaque flags on nodes.
enum {
    NVN_RG_NF_OPAQUE_READ     = 1u << 0,  // bindless pool / GMEM / unknown texture/buffer read
    NVN_RG_NF_OPAQUE_WRITE    = 1u << 1,  // bindless image / GMEM / unknown SSBO / indirect write
    NVN_RG_NF_SHADER_WRITE    = 1u << 2,  // pass contains graphics shader storage/image writes
    NVN_RG_NF_MESH_TASKS      = 1u << 3,  // pass contains task/mesh draw
    NVN_RG_NF_INDIRECT        = 1u << 4,  // pass/compute contains indirect draw/dispatch
    NVN_RG_NF_TRANSFORM_FB    = 1u << 5,  // transform feedback active
    NVN_RG_NF_COND_UNKNOWN    = 1u << 6,  // conditional rendering state unknown (kills cannot be assumed unconditional)
    NVN_RG_NF_CROSSED_REST    = 1u << 7,  // node comes from g_rest (later queued submission lookahead, not executed in this call)
    NVN_RG_NF_SYNC_BARRIER    = 1u << 8,  // explicit barrier node or pass containing a barrier
    NVN_RG_NF_SYNC_HARD_STOP  = 1u << 9,  // event signal / fence / DLSS / RT / AS / TF / readback: stops cross-node dead-store & hoist
    NVN_RG_NF_HAS_DS_CLEAR    = 1u << 10, // pass has a clear on depth/stencil
    NVN_RG_NF_IS_PREFIX_SUB   = 1u << 11, // pass shares a leading-prefix RT subset
    NVN_RG_NF_HAS_DEPTH_ATT   = 1u << 12, // pass binds a depth/stencil attachment
    NVN_RG_NF_HAS_COLOR_ATT   = 1u << 13, // pass binds at least one color attachment
    NVN_RG_NF_DEPTH_READ_ONLY = 1u << 14, // pass has depth attached but no draw writes depth/stencil
    NVN_RG_NF_ALIAS_BARRIER   = 1u << 15, // known unconditional ResourceAlias flush at entry
    NVN_RG_NF_MAY_SPLIT       = 1u << 16, // deferred update/copy can force a store and reopen during replay
    NVN_RG_NF_LAZY_TEX        = 1u << 17, // a Metal backing was unavailable during the liveness proof
    NVN_RG_NF_WIDE_READ       = 1u << 18, // tail conservatively reads and writes arbitrary storage
    NVN_RG_NF_LATE_POOL       = 1u << 19, // a later draw can observe all pre-barrier texture clears
};

typedef struct nvn_rg_res {
    uint8_t  kind;                   // nvn_rg_res_kind_t
    uint8_t  is_aliased;             // 1 if backed by image family heap, big-pool chunk, pair, sparse, or overlapping buffer
    uint8_t  is_sparse;              // 1 if backed by a sparse virtual pool (guest address disjointness cannot be assumed)
    uint8_t  is_gpu_only;            // 1 if eligible for transient memoryless / overwrite elimination (CPU_NO_ACCESS private 2D)
    uint8_t  depth_plane;            // 0 = color, 1 = depth, 2 = stencil
    uint8_t  target;                 // NVN texture target
    uint8_t  samples;                // sample count (>= 1)
    uint8_t  is_opaque;              // no stable, typed Metal texture to inspect
    uint32_t format;                 // NVN format
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t levels;
    uint32_t lv;                     // attached/targeted mip level
    uint32_t sl;                     // attached/targeted base layer
    uint32_t nl;                     // attached/targeted layer count
    uint64_t pool_id;                // opaque pool pointer/id (0 if unknown)
    int64_t  pool_off;               // byte offset within pool
    uint64_t serial;                 // NVN texture serial (0 for buffers)
    uint64_t mem_lo;                 // guest VA inclusive start (0 if unknown)
    uint64_t mem_hi;                 // guest VA exclusive end
    uint64_t metal_root;             // root texture GPU resource ID for placed views, zero if unknown
    uint64_t alias_group;            // opaque Metal placement-heap / alias-domain ID (0 if unaliased)
} nvn_rg_res_t;

typedef struct nvn_rg_att {
    int32_t  res_id;                 // NVN_RG_RES_NONE if unbound
    uint8_t  load_kind;              // nvn_rg_load_kind_t
    uint8_t  ov_ok;                  // 1 if eligible for overwrite dead-store & memoryless proofs
    uint8_t  written;                // 1 if any draw/clear in the pass writes this slot
    uint8_t  used;                   // 1 if depth/stencil tested/written or color written
    uint8_t  discarded_mid;          // 1 if OP_DISCARD_* occurred after pass open with no later write
    uint8_t  full_cover_first;       // 1 if first draw provably covers whole attachment without load/blend
    uint8_t  _pad[2];
} nvn_rg_att_t;

typedef struct nvn_rg_edge {
    int32_t  res_id;
    uint32_t access;                 // NVN_RG_ACC_* bitmask
} nvn_rg_edge_t;

typedef struct nvn_rg_node {
    uint8_t  kind;                   // nvn_rg_node_kind_t
    uint8_t  op_code;                // originating NVN op for single-op nodes
    uint8_t  call_depth;             // OP_CALL nesting depth at node start
    uint8_t  need_alias_vis;         // output of nvn_rg_solve_alias_vis: 1 = requires ResourceAlias, 0 = Device only
    uint32_t flags;                  // NVN_RG_NF_* bitmask
    uint32_t barrier_bits;           // NVN barrier bits on sync/compute/pass nodes
    uint32_t draw_count;             // number of draw ops inside pass
    uint32_t last_depth_write_ord;   // 1-based draw ordinal of last depth/stencil-writing draw in pass (0 = none)
    uint32_t edge_lo;                // first edge index in rg->edges
    uint32_t edge_hi;                // exclusive end edge index in rg->edges
    const uint8_t *first_op;         // first command pointer in the raw stream
    const uint8_t *first_draw_op;    // first draw op pointer inside a render pass (NULL if clear-only)
    const uint8_t *end_op;           // pointer right after the last op of this node (NULL if crossed call/list boundary)
    uint64_t rt_hash;                // fast structural hash of bound RT set for pass matching
    uint32_t scissor_max_w;          // union of draw scissors (x + w)
    uint32_t scissor_max_h;          // union of draw scissors (y + h)
    uint8_t  scissor_bounded;        // 1 if every draw in this pass had an explicit scissor
    uint8_t  has_cs_hoist;           // output of nvn_rg_plan_hoist: compute dispatch(es) can hoist ahead
    uint8_t  has_rp_hoist;           // output of nvn_rg_plan_hoist: offscreen pass(es) can hoist ahead
    uint8_t  can_preattach_depth;    // output of nvn_rg_solve_preattach: [C] -> [C, D] merge candidate
    uint16_t cmd_idx;                // command buffer index within the ingested [entry, g_rest...] batch
    uint16_t _pad_cmd;
    int32_t  preattach_node;         // target [C, D] node index (or NVN_RG_NODE_NONE)
    int32_t  hoist_q_lo;             // first node index of hoistable sandwich Q (or NVN_RG_NODE_NONE)
    int32_t  hoist_q_hi;             // exclusive end node index of hoistable sandwich Q
    int32_t  hoist_p2_node;          // continuation node P2 after hoisted sandwich (or NVN_RG_NODE_NONE)
    uint32_t unwritten_mask;         // bits 0..7 color never written; bit 8 depth/stencil never used
    uint32_t memoryless_mask;        // output of nvn_rg_solve_tbdr: bits 0..9 transient memoryless
    uint32_t dead_store_mask;        // output of nvn_rg_solve_tbdr: bits 0..9 dead store (DontCare)
    uint32_t dead_store_fs_mask;     // subset of dead_store_mask killed specifically by downstream fullscreen overwrite
    nvn_rg_att_t att[NVN_RG_MAX_ATT];
} nvn_rg_node_t;

typedef struct nvn_rg_op_slot {
    const uint8_t *key;
    int32_t        node_idx;
    uint64_t       epoch;
} nvn_rg_op_slot_t;

typedef struct nvn_rg {
    nvn_rg_res_t     *res;
    uint32_t          n_res, cap_res;

    nvn_rg_node_t    *nodes;
    uint32_t          n_nodes, cap_nodes;

    nvn_rg_edge_t    *edges;
    uint32_t          n_edges, cap_edges;
    // The tail node's contiguous edge range is its stamp. Reset each slot
    // once, when its resource ID is issued for the current graph epoch.
    uint32_t         *last_edge;
    struct rg_live   *live;           // reusable reverse liveness scratch
    uint32_t         *order, *tmp;

    // Open-addressed O(1) map from command pointer -> node_idx (lazily reset via epoch).
    nvn_rg_op_slot_t *op_map;
    uint32_t          op_map_cap;    // power of two
    uint32_t          op_map_count;
    uint64_t          epoch;

    // Open-addressed O(1) resource deduplication map (lazily reset via epoch).
    struct nvn_rg_res_slot {
        uint64_t hash;
        int32_t  res_id;
        uint64_t epoch;
    } *res_map;
    uint32_t          res_map_cap;
    uint32_t          res_map_count;

    // Submission-level alias visibility input/output state.
    uint8_t           global_aliases_active; // 1 if any global alias pool/heap/pair/sparse exists
    uint8_t           initial_alias_dirty;   // 1 if prior submission may have left unflushed aliased writes
    uint8_t           final_alias_dirty;     // output: 1 if this submission leaves unflushed aliased writes
    uint8_t           valid;                 // 1 when graph analysis succeeded and is active for current submission
    uint8_t           overflowed;            // 1 if safety cap was hit (conservative fallback)
    uint8_t           _pad[3];
    uint32_t          analyzed_passes;
    uint32_t          hoist_groups;
} nvn_rg_t;

// Lifecycle (zero steady-state malloc after first warm submission).
void nvn_rg_init(nvn_rg_t *rg);
void nvn_rg_destroy(nvn_rg_t *rg);
void nvn_rg_reset(nvn_rg_t *rg, int global_aliases_active, int initial_alias_dirty);

// Resource & node building API.
int32_t nvn_rg_intern_res(nvn_rg_t *rg, const nvn_rg_res_t *desc);
int32_t nvn_rg_add_node(nvn_rg_t *rg, nvn_rg_node_kind_t kind, const uint8_t *first_op, uint8_t call_depth);
int     nvn_rg_add_edge(nvn_rg_t *rg, int32_t node_idx, int32_t res_id, uint32_t access);
void    nvn_rg_bind_op(nvn_rg_t *rg, const uint8_t *op_ptr, int32_t node_idx);

// Fast O(1) op -> node lookup and exact storage-overlap primitives.
int32_t nvn_rg_find_node(const nvn_rg_t *rg, const uint8_t *op_ptr);
int     nvn_rg_res_storage_overlap(const nvn_rg_res_t *a, const nvn_rg_res_t *b);
int     nvn_rg_res_sub_covers(const nvn_rg_res_t *target, const nvn_rg_res_t *killer);
int     nvn_rg_pass_rt_same(const nvn_rg_t *rg, const nvn_rg_node_t *a, const nvn_rg_node_t *b);

// Global analysis passes (run once per submission after ingestion).
void nvn_rg_solve_tbdr(nvn_rg_t *rg);
void nvn_rg_plan_hoist(nvn_rg_t *rg);
void nvn_rg_solve_preattach(nvn_rg_t *rg);
void nvn_rg_solve_alias_vis(nvn_rg_t *rg);
void nvn_rg_analyze(nvn_rg_t *rg);

// O(1) runtime query helper populating nvn_pass_plan_t for a pass starting at op_ptr.
int nvn_rg_query_pass(const nvn_rg_t *rg, const uint8_t *op_ptr, nvn_pass_plan_t *out);

#ifdef __cplusplus
}
#endif
