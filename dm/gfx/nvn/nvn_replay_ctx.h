// Structured replay / Render Graph context, policy switches, and live telemetry
// for the NVN -> Metal 4 translation layer (Chantier 2).
#pragma once

#include <stdint.h>

// Per-pass O(1) Render Graph query result consumed by rp_begin_ex_ / rp_end / draw_body.
typedef struct nvn_pass_plan {
    int32_t  node_idx;               // index in nvn_rg_t (-1 when not backed by a graph node)
    uint32_t unwritten_mask;         // bits 0..7 color never written; bit 8 depth/stencil never used
    uint32_t memoryless_mask;        // bits 0..7 color, 8 depth, 9 stencil proved transient dead-after-pass
    uint32_t dead_store_mask;        // bits 0..7 color, 8 depth, 9 stencil proved overwritten/discarded before any read
    uint32_t scissor_max_w;          // union of draw scissors in this pass (for rpa_scan fast path)
    uint32_t scissor_max_h;
    uint32_t last_depth_write_ord;   // 1-based draw ordinal of the last depth/stencil-writing draw in this pass (0 = none)
    uint32_t draw_count;             // total draws in this pass node
    int32_t  hoist_q_lo;             // first graph node of a hoistable sandwich (-1 if none)
    int32_t  hoist_q_hi;             // exclusive end graph node of the hoistable sandwich
    uint8_t  scissor_bounded;        // 1 if every draw in the pass had an explicit scissor
    uint8_t  can_preattach_depth;    // 1 if an upcoming compatible [C, D] pass exists in this submission
    uint8_t  has_cs_hoist;           // 1 if an independent compute dispatch splits this pass
    uint8_t  has_rp_hoist;           // 1 if independent offscreen pass(es) split this pass
    uint8_t  need_alias_vis;         // 1 if MTL4VisibilityOptionResourceAlias is required at pass entry
    uint8_t  has_later_ds_clear;     // 1 if a mid-pass OP_CLEAR_DS occurs inside this pass
} nvn_pass_plan_t;

// Live Render Graph telemetry aggregated per frame / periodic summary line.
typedef struct nvn_rg_stats {
    uint64_t submissions;            // submissions ingested by the Render Graph
    uint64_t nodes_built;            // total graph nodes built
    uint64_t passes_built;           // render-pass nodes built
    uint64_t build_ns;               // cumulative CPU time spent in single-pass ingest + solve (ns)
    uint64_t solve_ns;               // time in the four solvers, included in build_ns
    uint64_t compute_only;           // secondary lists handled by the opcode preflight alone
    uint64_t queued, reused;         // command lists looked ahead and subsequently reused
    uint64_t edges_built, resources_built, ops_walked;
    uint64_t rg_hits;                // O(1) graph query hits replacing legacy op_cursor scans
    uint64_t rg_misses;              // fallback to legacy scanner (e.g. recursive/hoisted/incomplete)
    uint64_t dead_store_hits;        // dead stores proved by the Render Graph
    uint64_t dead_store_fs_ov;       // dead stores proved specifically via downstream fullscreen overwrite
    uint64_t memoryless_hits;        // transient memoryless promotions proved by the Render Graph
    uint64_t unwritten_hits;         // unwritten color / unused depth elisions served O(1)
    uint64_t rpa_hits;               // render-area bounds served O(1)
    uint64_t hoist_skip_fast;        // O(1) negative fast-path exits skipping speculative cs/rp hoist scans
    uint64_t hoist_rp_extended;      // extended/mixed sandwiches hoisted via Render Graph
    uint64_t alias_vis_narrowed;     // encoder start barriers narrowed from ResourceAlias -> Device
    uint64_t alias_vis_kept;         // encoder start barriers keeping ResourceAlias due to graph hazard
    uint64_t pool_depth_elided;      // fb_pool_depth full copies elided via read-only tail proof
    uint64_t pool_depth_elided_bytes;// bytes saved by fb_pool_depth read-only tail elision
    uint64_t pool_depth_rect_copies; // fb_pool_depth copies narrowed to dirty tile-aligned rectangles
    uint64_t pool_depth_rect_saved;  // bytes saved by fb_pool_depth dirty-rect copies
} nvn_rg_stats_t;
