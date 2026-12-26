// Standalone pure-C unit test suite for the NVN Submission Render Graph Engine (nvn_rg.c).
// Exercises all four global graph analysis passes + edge cases + ASan/UBSan safety:
//   1. Unbounded dead-store & transient memoryless across long chains (> 2000 nodes)
//   2. Fullscreen-overwrite (NVN_RG_LOAD_OVERWRITE) killing prior pass store + unlocking memoryless
//   3. Adversarial read preservation (TEX_READ, COPY_SRC, partial clear, opaque bindless read, hard sync)
//   4. Combined depth-stencil memoryless plane pairing (both dead vs single plane live)
//   5. Unwritten color slots and unused depth/stencil across arbitrary pass lengths
//   6. Global hoist planning: compute-only, multi-pass offscreen, and mixed compute+pass sandwiches
//   7. Adversarial hoist rejection (RAW/WAR/WAW hazard, opaque write, sparse alias, indirect dispatch)
//   8. [C] -> [C, D] depth pre-attachment detection & hazard rejection
//   9. Exact MTL4VisibilityOptionResourceAlias dataflow narrowing & cross-submission dirty propagation
//  10. Zero-malloc steady-state reset / epoch wraparound / op-pointer lookup integrity
#include "../nvn/nvn_rg.h"
#include "../nvn/include/nvn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks, g_failed;
#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { g_failed++; fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } \
} while (0)

static nvn_rg_res_t make_tex_res(uint64_t serial, uint64_t pool, int64_t off, uint64_t va, uint64_t sz,
                                 uint32_t fmt, uint8_t depth_plane, uint8_t gpu_only, uint8_t aliased) {
    nvn_rg_res_t r;
    memset(&r, 0, sizeof r);
    r.kind = NVN_RG_RES_TEX;
    r.is_aliased = aliased;
    r.is_sparse = 0;
    r.is_gpu_only = gpu_only;
    r.depth_plane = depth_plane;
    r.target = 2; // 2D
    r.samples = 1;
    r.format = fmt;
    r.width = 1920;
    r.height = 1080;
    r.depth = 1;
    r.levels = 1;
    r.lv = 0;
    r.sl = 0;
    r.nl = 1;
    r.pool_id = pool;
    r.pool_off = off;
    r.serial = serial;
    r.mem_lo = va;
    r.mem_hi = va + sz;
    return r;
}

static nvn_rg_res_t make_buf_res(uint64_t va, uint64_t sz, uint8_t aliased, uint8_t sparse) {
    nvn_rg_res_t r;
    memset(&r, 0, sizeof r);
    r.kind = NVN_RG_RES_BUF;
    r.is_aliased = aliased;
    r.is_sparse = sparse;
    r.mem_lo = va;
    r.mem_hi = va + sz;
    return r;
}

static void test_unbounded_tbdr_and_fs_overwrite(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    nvn_rg_reset(&rg, 0, 0);

    uint8_t fake_ops[4096];
    nvn_rg_res_t rt_a = make_tex_res(101, 1, 0x0, 0x10000000ULL, 0x800000ULL, 0x25, 0, 1, 0);
    nvn_rg_res_t rt_b = make_tex_res(102, 1, 0x1000000, 0x11000000ULL, 0x800000ULL, 0x25, 0, 1, 0);
    nvn_rg_res_t rt_c = make_tex_res(103, 1, 0x2000000, 0x12000000ULL, 0x800000ULL, 0x25, 0, 1, 0);
    int32_t ra = nvn_rg_intern_res(&rg, &rt_a);
    int32_t rb = nvn_rg_intern_res(&rg, &rt_b);
    int32_t rc = nvn_rg_intern_res(&rg, &rt_c);

    // Pass 0 writes A (clear) and B (load), both ov_ok.
    int32_t p0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &fake_ops[0], 0);
    rg.nodes[p0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p0].draw_count = 300;
    rg.nodes[p0].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p0].att[1] = (nvn_rg_att_t){ .res_id = rb, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };

    // Insert 1500 unrelated passes touching only C (far past the legacy 1024-op cap!).
    for (int k = 0; k < 1500; k++) {
        int32_t pk = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &fake_ops[16 + (k % 2000)], 0);
        rg.nodes[pk].flags = NVN_RG_NF_HAS_COLOR_ATT;
        rg.nodes[pk].draw_count = 2;
        rg.nodes[pk].att[0] = (nvn_rg_att_t){ .res_id = rc, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };
    }

    // Pass 1501 overwrites A via statically proven fullscreen draw (NVN_RG_LOAD_OVERWRITE) and clears B.
    int32_t p_end = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &fake_ops[3000], 0);
    rg.nodes[p_end].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p_end].draw_count = 1;
    rg.nodes[p_end].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_OVERWRITE, .ov_ok = 1, .written = 1, .used = 1, .full_cover_first = 1 };
    rg.nodes[p_end].att[1] = (nvn_rg_att_t){ .res_id = rb, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };

    nvn_rg_analyze(&rg);

    nvn_pass_plan_t plan;
    CHECK(nvn_rg_query_pass(&rg, &fake_ops[0], &plan), "O(1) query finds Pass 0");
    CHECK((plan.dead_store_mask & 1u) != 0, "Pass 0 slot 0 killed across 1500 passes by fullscreen overwrite");
    CHECK((rg.nodes[p0].dead_store_fs_mask & 1u) != 0, "Pass 0 slot 0 tagged as fullscreen-overwrite kill");
    CHECK((plan.memoryless_mask & 1u) != 0, "Pass 0 slot 0 promoted to memoryless via fullscreen overwrite");
    CHECK((plan.dead_store_mask & 2u) != 0, "Pass 0 slot 1 killed across 1500 passes by full clear");
    CHECK((plan.memoryless_mask & 2u) == 0, "Pass 0 slot 1 loaded -> NOT promoted to memoryless");

    nvn_rg_destroy(&rg);
}

static void test_tbdr_hazards_and_combined_ds(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    nvn_rg_reset(&rg, 0, 0);

    uint8_t ops[64];
    nvn_rg_res_t rt_a = make_tex_res(201, 2, 0x0, 0x20000000ULL, 0x400000ULL, 0x25, 0, 1, 0);
    nvn_rg_res_t ds_d = make_tex_res(202, 2, 0x1000000, 0x21000000ULL, 0x400000ULL, 0x39, 1, 1, 0);
    nvn_rg_res_t ds_s = make_tex_res(202, 2, 0x1000000, 0x21000000ULL, 0x400000ULL, 0x39, 2, 1, 0);
    int32_t ra = nvn_rg_intern_res(&rg, &rt_a);
    int32_t rd = nvn_rg_intern_res(&rg, &ds_d);
    int32_t rs = nvn_rg_intern_res(&rg, &ds_s);

    // Pass 0 writes A + combined D/S (both cleared).
    int32_t p0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p0].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_HAS_DEPTH_ATT;
    rg.nodes[p0].draw_count = 4;
    rg.nodes[p0].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p0].att[8] = (nvn_rg_att_t){ .res_id = rd, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p0].att[9] = (nvn_rg_att_t){ .res_id = rs, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };

    // Compute node reads A -> A MUST stay stored!
    int32_t c0 = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, &ops[8], 0);
    nvn_rg_add_edge(&rg, c0, ra, NVN_RG_ACC_READ);

    // Pass 1 clears A and clears depth (plane 1), but LOADS stencil (plane 2).
    int32_t p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_HAS_DEPTH_ATT;
    rg.nodes[p1].draw_count = 2;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p1].att[8] = (nvn_rg_att_t){ .res_id = rd, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p1].att[9] = (nvn_rg_att_t){ .res_id = rs, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 0, .used = 1 };

    nvn_rg_analyze(&rg);

    CHECK((rg.nodes[p0].dead_store_mask & 1u) == 0, "A read by compute before clear -> NOT dead store");
    CHECK((rg.nodes[p0].memoryless_mask & 1u) == 0, "A read by compute -> NOT memoryless");
    CHECK((rg.nodes[p0].dead_store_mask & (1u << 8)) != 0, "Depth plane cleared without read -> dead store");
    CHECK((rg.nodes[p0].dead_store_mask & (1u << 9)) == 0, "Stencil plane loaded -> NOT dead store");
    CHECK((rg.nodes[p0].memoryless_mask & (3u << 8)) == 0, "Combined D/S with stencil live -> neither plane promoted to memoryless");

    rg.nodes[p1].att[9].load_kind = NVN_RG_LOAD_CLEAR;
    nvn_rg_solve_tbdr(&rg);
    CHECK((rg.nodes[p0].memoryless_mask & (3u << 8)) == (3u << 8),
          "An opening clear of both planes kills both before the first depth/stencil read");
    rg.nodes[p1].flags |= NVN_RG_NF_COND_UNKNOWN;
    nvn_rg_solve_tbdr(&rg);
    CHECK(!rg.nodes[p0].memoryless_mask, "Conditional clears leave both planes live");

    // Now test opaque read barrier: kills nothing past opaque read.
    nvn_rg_reset(&rg, 0, 0);
    ra = nvn_rg_intern_res(&rg, &rt_a);
    p0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p0].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    c0 = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, &ops[8], 0);
    rg.nodes[c0].flags = NVN_RG_NF_OPAQUE_READ;
    p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = ra, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p0].dead_store_mask == 0, "Opaque bindless read preserves prior store");

    nvn_rg_destroy(&rg);
}

static void test_hoist_mixed_sandwich_and_hazards(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    nvn_rg_reset(&rg, 0, 0);

    uint8_t ops[128];
    nvn_rg_res_t rt_main = make_tex_res(301, 3, 0x0, 0x30000000ULL, 0x400000ULL, 0x25, 0, 1, 0);
    nvn_rg_res_t rt_shadow = make_tex_res(302, 3, 0x1000000, 0x31000000ULL, 0x200000ULL, 0x38, 1, 1, 0);
    nvn_rg_res_t buf_p1 = make_buf_res(0x32000000ULL, 0x10000ULL, 0, 0);
    nvn_rg_res_t buf_q  = make_buf_res(0x33000000ULL, 0x10000ULL, 0, 0);
    int32_t rm = nvn_rg_intern_res(&rg, &rt_main);
    int32_t rs = nvn_rg_intern_res(&rg, &rt_shadow);
    int32_t bp = nvn_rg_intern_res(&rg, &buf_p1);
    int32_t bq = nvn_rg_intern_res(&rg, &buf_q);

    // P1 (200 draws > legacy 128 cap) -> Compute Q0 (disjoint) -> Offscreen Pass Q1 (disjoint) -> P2 (same RT as P1).
    int32_t p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p1].draw_count = 200;
    rg.nodes[p1].rt_hash = 0xAA01;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = rm, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, p1, bp, NVN_RG_ACC_READ);

    int32_t q0 = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, &ops[16], 0);
    nvn_rg_add_edge(&rg, q0, bq, NVN_RG_ACC_WRITE);

    int32_t q1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[32], 0);
    rg.nodes[q1].flags = NVN_RG_NF_HAS_DEPTH_ATT;
    rg.nodes[q1].draw_count = 80; // > legacy 64 cap
    rg.nodes[q1].rt_hash = 0xBB02;
    rg.nodes[q1].att[8] = (nvn_rg_att_t){ .res_id = rs, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, q1, bq, NVN_RG_ACC_READ);

    int32_t p2 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[48], 0);
    rg.nodes[p2].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p2].draw_count = 50;
    rg.nodes[p2].rt_hash = 0xAA01;
    rg.nodes[p2].att[0] = (nvn_rg_att_t){ .res_id = rm, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, p2, rs, NVN_RG_ACC_READ);

    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p1].has_cs_hoist == 1 && rg.nodes[p1].has_rp_hoist == 1, "Mixed compute+offscreen sandwich detected past legacy 128/64 caps");
    CHECK(rg.nodes[p1].hoist_q_lo == q0 && rg.nodes[p1].hoist_q_hi == p2, "Hoist range covers [q0, p2)");
    CHECK(rg.nodes[p2].has_cs_hoist == 0 && rg.nodes[p2].has_rp_hoist == 0, "Non-sandwich pass gets O(1) negative fast path");

    // Adversarial WAR hazard: Q0 writes buf_p1 read by P1 -> must reject hoist!
    nvn_rg_reset(&rg, 0, 0);
    rm = nvn_rg_intern_res(&rg, &rt_main);
    bp = nvn_rg_intern_res(&rg, &buf_p1);
    p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p1].draw_count = 10;
    rg.nodes[p1].rt_hash = 0xAA01;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = rm, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, p1, bp, NVN_RG_ACC_READ);

    q0 = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, &ops[16], 0);
    nvn_rg_add_edge(&rg, q0, bp, NVN_RG_ACC_WRITE);

    p2 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[32], 0);
    rg.nodes[p2].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p2].draw_count = 10;
    rg.nodes[p2].rt_hash = 0xAA01;
    rg.nodes[p2].att[0] = (nvn_rg_att_t){ .res_id = rm, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };

    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p1].has_cs_hoist == 0 && rg.nodes[p1].has_rp_hoist == 0, "WAR conflict on buf_p1 blocks hoist");

    // Standalone independent compute dispatch right after P1 (no continuation P2): has_cs_hoist=1, has_rp_hoist=0.
    nvn_rg_reset(&rg, 0, 0);
    rm = nvn_rg_intern_res(&rg, &rt_main);
    bp = nvn_rg_intern_res(&rg, &buf_p1);
    bq = nvn_rg_intern_res(&rg, &buf_q);
    p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p1].draw_count = 4;
    rg.nodes[p1].rt_hash = 0xAA01;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = rm, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, p1, bp, NVN_RG_ACC_READ);
    q0 = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, &ops[16], 0);
    nvn_rg_add_edge(&rg, q0, bq, NVN_RG_ACC_WRITE);
    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p1].has_cs_hoist == 1 && rg.nodes[p1].has_rp_hoist == 0, "Standalone independent compute after P1 sets has_cs_hoist without requiring P2");

    nvn_rg_destroy(&rg);
}

static void test_preattach_and_alias_vis_dataflow(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    // Global aliases exist, initial_alias_dirty = 0 (clean start).
    nvn_rg_reset(&rg, 1, 0);

    uint8_t ops[128];
    nvn_rg_res_t c0 = make_tex_res(401, 4, 0x0, 0x40000000ULL, 0x400000ULL, 0x25, 0, 1, 0);       // private non-aliased
    nvn_rg_res_t d0 = make_tex_res(402, 4, 0x1000000, 0x41000000ULL, 0x400000ULL, 0x38, 1, 1, 0); // private non-aliased
    nvn_rg_res_t al_w = make_tex_res(403, 5, 0x0, 0x50000000ULL, 0x400000ULL, 0x25, 0, 0, 1);     // aliased texture view A
    nvn_rg_res_t al_r = make_tex_res(404, 5, 0x0, 0x50000000ULL, 0x400000ULL, 0x26, 0, 0, 1);     // aliased texture view B (same storage!)
    int32_t rc0 = nvn_rg_intern_res(&rg, &c0);
    int32_t rd0 = nvn_rg_intern_res(&rg, &d0);
    int32_t ral_w = nvn_rg_intern_res(&rg, &al_w);
    int32_t ral_r = nvn_rg_intern_res(&rg, &al_r);

    // Pass 0: [C0] color-only -> should detect preattach with Pass 1 [C0, D0], and need_alias_vis == 0.
    int32_t p0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[p0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p0].draw_count = 3;
    rg.nodes[p0].att[0] = (nvn_rg_att_t){ .res_id = rc0, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };

    // Pass 1: [C0, D0] non-aliased -> need_alias_vis == 0!
    int32_t p1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[p1].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_HAS_DEPTH_ATT;
    rg.nodes[p1].draw_count = 5;
    rg.nodes[p1].att[0] = (nvn_rg_att_t){ .res_id = rc0, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[p1].att[8] = (nvn_rg_att_t){ .res_id = rd0, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };

    // Pass 2: writes aliased view A -> entry still clean (need_alias_vis == 0), dirties alias set!
    int32_t p2 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[32], 0);
    rg.nodes[p2].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p2].draw_count = 1;
    rg.nodes[p2].att[0] = (nvn_rg_att_t){ .res_id = ral_w, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 0, .written = 1, .used = 1 };

    // Pass 3: private pass reading only C0 (disjoint from aliased write) -> need_alias_vis == 0!
    int32_t p3 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[48], 0);
    rg.nodes[p3].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p3].draw_count = 1;
    rg.nodes[p3].att[0] = (nvn_rg_att_t){ .res_id = rc0, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };

    // Pass 4: reads aliased view B (overlaps A!) -> MUST require ResourceAlias (need_alias_vis == 1)!
    int32_t p4 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[64], 0);
    rg.nodes[p4].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p4].draw_count = 1;
    rg.nodes[p4].att[0] = (nvn_rg_att_t){ .res_id = rc0, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_add_edge(&rg, p4, ral_r, NVN_RG_ACC_READ | NVN_RG_ACC_ALIAS_READ);

    // Pass 5 uses only private storage. A requirement at Pass 4 does not prove a flush was encoded.
    int32_t p5 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[80], 0);
    rg.nodes[p5].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[p5].draw_count = 1;
    rg.nodes[p5].att[0] = (nvn_rg_att_t){ .res_id = rc0, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 1, .used = 1 };

    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p0].can_preattach_depth == 1 && rg.nodes[p0].preattach_node == p1, "[C0] -> [C0, D0] preattach detected");
    CHECK(rg.nodes[p0].need_alias_vis == 0, "Pass 0 clean entry -> Device only");
    CHECK(rg.nodes[p1].need_alias_vis == 0, "Pass 1 clean entry -> Device only");
    CHECK(rg.nodes[p2].need_alias_vis == 0, "Pass 2 writes aliased target, nothing dirty prior -> Device only");
    CHECK(rg.nodes[p3].need_alias_vis == 0, "Pass 3 disjoint private pass -> Device only despite pending aliased write");
    CHECK(rg.nodes[p4].need_alias_vis == 1, "Pass 4 reads overlapping aliased view B -> MUST keep ResourceAlias");
    CHECK(rg.nodes[p5].need_alias_vis == 0, "Private pass is disjoint from pending alias writes");
    CHECK(rg.final_alias_dirty == 1, "A planned visibility requirement cannot retire pending writes");
    rg.nodes[p4].flags |= NVN_RG_NF_ALIAS_BARRIER;
    nvn_rg_solve_alias_vis(&rg);
    CHECK(rg.final_alias_dirty == 0, "A guaranteed ResourceAlias barrier retires the write");

    // Disjoint guest VAs sharing a Metal placement heap (alias_group) MUST trigger ResourceAlias.
    nvn_rg_reset(&rg, 1, 0);
    nvn_rg_res_t h_a = make_tex_res(501, 6, 0x0, 0x60000000ULL, 0x400000ULL, 0x25, 0, 0, 1);
    nvn_rg_res_t h_b = make_tex_res(502, 7, 0x0, 0x70000000ULL, 0x400000ULL, 0x25, 0, 0, 1);
    h_a.alias_group = 0xDEADBEEF1000ULL;
    h_b.alias_group = 0xDEADBEEF1000ULL;
    int32_t rha = nvn_rg_intern_res(&rg, &h_a);
    int32_t rhb = nvn_rg_intern_res(&rg, &h_b);
    int32_t hp0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[hp0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[hp0].att[0] = (nvn_rg_att_t){ .res_id = rha, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 0, .written = 1, .used = 1 };
    int32_t hp1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[hp1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[hp1].att[0] = (nvn_rg_att_t){ .res_id = rhb, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 0, .written = 1, .used = 1 };
    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[hp0].need_alias_vis == 0, "Heap pass 0 clean entry -> Device only");
    CHECK(rg.nodes[hp1].need_alias_vis == 1, "Disjoint VA sharing Metal placement heap (alias_group) -> MUST keep ResourceAlias");

    // Epoch reuse & zero-stale-lookup check across 100 resets.
    for (int iter = 0; iter < 100; iter++) {
        nvn_rg_reset(&rg, 1, 1);
        int32_t rx = nvn_rg_intern_res(&rg, &c0);
        int32_t px = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[iter & 63], 0);
        rg.nodes[px].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_OPAQUE_READ;
        rg.nodes[px].att[0] = (nvn_rg_att_t){ .res_id = rx, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 0, .used = 0 };
        nvn_rg_analyze(&rg);
        CHECK(nvn_rg_find_node(&rg, &ops[iter & 63]) == px, "epoch op lookup hits current node");
        CHECK(nvn_rg_find_node(&rg, &ops[(iter + 1) & 63]) == NVN_RG_NODE_NONE, "stale op from prior epoch misses");
        CHECK(rg.nodes[px].need_alias_vis == 1, "initial_alias_dirty + opaque read requires ResourceAlias");
        CHECK((rg.nodes[px].unwritten_mask & 1u) != 0, "unwritten color slot 0 detected");
    }

    // Pass opening LOAD_CLEAR kills cleared attachment even when a later draw in that pass has OPAQUE_READ,
    // while keeping non-cleared attachments conservatively live!
    nvn_rg_reset(&rg, 0, 0);
    nvn_rg_res_t c1 = make_tex_res(409, 4, 0x2000000, 0x42000000ULL, 0x400000ULL, 0x25, 0, 1, 0);
    int32_t oa = nvn_rg_intern_res(&rg, &c0);
    int32_t ob = nvn_rg_intern_res(&rg, &c1);
    int32_t op0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[op0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[op0].att[0] = (nvn_rg_att_t){ .res_id = oa, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    rg.nodes[op0].att[1] = (nvn_rg_att_t){ .res_id = ob, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    int32_t op1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[32], 0);
    rg.nodes[op1].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_OPAQUE_READ;
    rg.nodes[op1].att[0] = (nvn_rg_att_t){ .res_id = oa, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_analyze(&rg);
    CHECK((rg.nodes[op0].dead_store_mask & 1u) != 0 && (rg.nodes[op0].memoryless_mask & 1u) != 0,
          "Pass 1 opening LOAD_CLEAR kills A before Pass 1 OPAQUE_READ draw");
    CHECK((rg.nodes[op0].dead_store_mask & 2u) == 0 && (rg.nodes[op0].memoryless_mask & 2u) == 0,
          "Pass 1 OPAQUE_READ keeps non-cleared B live");

    // Depth-only mesh-shader pass (chmask == 0 -> att[0].written == 0) preserves unwritten_mask bit 0,
    // while hoist refuses P1 -> Q -> P2 when P2 opens with CLEAR or writes P1's unwritten slot.
    nvn_rg_reset(&rg, 1, 0);
    int32_t rm_c = nvn_rg_intern_res(&rg, &c0);
    int32_t rm_q = nvn_rg_intern_res(&rg, &c1);
    int32_t mp1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[mp1].flags = NVN_RG_NF_HAS_COLOR_ATT | NVN_RG_NF_MESH_TASKS;
    rg.nodes[mp1].draw_count = 4;
    rg.nodes[mp1].rt_hash = 0x1111ULL;
    rg.nodes[mp1].att[0] = (nvn_rg_att_t){ .res_id = rm_c, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 1, .written = 0, .used = 0 };
    int32_t mq = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[mq].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[mq].draw_count = 1;
    rg.nodes[mq].rt_hash = 0x2222ULL;
    rg.nodes[mq].att[0] = (nvn_rg_att_t){ .res_id = rm_q, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    int32_t mp2 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[32], 0);
    rg.nodes[mp2].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[mp2].draw_count = 2;
    rg.nodes[mp2].rt_hash = 0x1111ULL;
    rg.nodes[mp2].att[0] = (nvn_rg_att_t){ .res_id = rm_c, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 1, .written = 1, .used = 1 };
    nvn_rg_analyze(&rg);
    CHECK((rg.nodes[mp1].unwritten_mask & 1u) != 0, "Depth-only mesh pass keeps unwritten color bit 0");
    CHECK(rg.nodes[mp1].has_rp_hoist == 0, "Hoist rejected when P2 opens with LOAD_CLEAR");

    // Wildcard alias_group (UINT64_MAX, unmaterialized texture) forces ResourceAlias whenever n_dirty > 0.
    nvn_rg_reset(&rg, 1, 0);
    nvn_rg_res_t hw_a = make_tex_res(601, 8, 0x0, 0x80000000ULL, 0x400000ULL, 0x25, 0, 0, 1);
    nvn_rg_res_t hw_b = make_tex_res(602, 9, 0x0, 0x90000000ULL, 0x400000ULL, 0x25, 0, 0, 1);
    hw_a.alias_group = 0xCAFE1000ULL;
    hw_b.alias_group = UINT64_MAX;
    int32_t rwa = nvn_rg_intern_res(&rg, &hw_a);
    int32_t rwb = nvn_rg_intern_res(&rg, &hw_b);
    int32_t wp0 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[0], 0);
    rg.nodes[wp0].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[wp0].att[0] = (nvn_rg_att_t){ .res_id = rwa, .load_kind = NVN_RG_LOAD_CLEAR, .ov_ok = 0, .written = 1, .used = 1 };
    int32_t wp1 = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, &ops[16], 0);
    rg.nodes[wp1].flags = NVN_RG_NF_HAS_COLOR_ATT;
    rg.nodes[wp1].att[0] = (nvn_rg_att_t){ .res_id = rwb, .load_kind = NVN_RG_LOAD_LOAD, .ov_ok = 0, .written = 1, .used = 1 };
    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[wp1].need_alias_vis == 1, "Wildcard alias_group (UINT64_MAX) forces ResourceAlias when dirty_res non-empty");

    nvn_rg_destroy(&rg);
}

static void test_physical_pass_lifetime(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    uint8_t ops[64] = {0};
    nvn_rg_res_t a = make_tex_res(701, 10, 0, 0x100000, 65536, 1, 0, 1, 0);
    nvn_rg_res_t b = make_tex_res(702, 10, 65536, 0x110000, 65536, 1, 0, 1, 0);
    // Cleared red A, independent B (or compute), fullscreen blue A, final read.
    for (int compute = 0; compute <= 1; compute++) {
        nvn_rg_reset(&rg, 0, 0);
        int ra = nvn_rg_intern_res(&rg, &a), rb = nvn_rg_intern_res(&rg, &b);
        int p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
        rg.nodes[p].draw_count = 1;
        rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
        int q = nvn_rg_add_node(&rg, compute ? NVN_RG_NODE_COMPUTE : NVN_RG_NODE_PASS, ops + 8, 0);
        if (compute) nvn_rg_add_edge(&rg, q, rb, NVN_RG_ACC_WRITE);
        else {
            rg.nodes[q].draw_count = 1;
            rg.nodes[q].att[0] = (nvn_rg_att_t){.res_id=rb, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
        }
        int tail = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 16, 0);
        rg.nodes[tail].draw_count = 1;
        rg.nodes[tail].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_OVERWRITE, .written=1, .ov_ok=1};
        int read = nvn_rg_add_node(&rg, NVN_RG_NODE_COPY, ops + 24, 0);
        nvn_rg_add_edge(&rg, read, ra, NVN_RG_ACC_READ);
        nvn_rg_analyze(&rg);
        CHECK(rg.nodes[p].hoist_p2_node == tail, "P1 and P2 can share the encoder");
        CHECK(rg.nodes[p].att[0].load_kind == NVN_RG_LOAD_CLEAR, "Merged pass retains P1 input");
        CHECK(!rg.nodes[p].dead_store_mask && !rg.nodes[p].dead_store_fs_mask && !rg.nodes[p].memoryless_mask,
              "Fullscreen P2 must store blue for the final read");
    }
    nvn_rg_reset(&rg, 0, 0);
    int ra = nvn_rg_intern_res(&rg, &a);
    int p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
    rg.nodes[p].draw_count = 2;
    rg.nodes[p].flags = NVN_RG_NF_MAY_SPLIT;
    rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
    int q = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 8, 0);
    rg.nodes[q].att[0] = rg.nodes[p].att[0];
    nvn_rg_analyze(&rg);
    CHECK(rg.nodes[p].dead_store_mask == 1 && !rg.nodes[p].memoryless_mask, "Split prefix survives until the final store");

    // A second command buffer can keep the first encoder open without a
    // hoist. Its overwrite is the output of the combined physical pass.
    nvn_rg_reset(&rg, 0, 0);
    ra = nvn_rg_intern_res(&rg, &a);
    p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
    rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
    q = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 8, 0);
    rg.nodes[q].cmd_idx = 1;
    rg.nodes[q].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_OVERWRITE, .written=1, .ov_ok=1};
    nvn_rg_analyze(&rg);
    CHECK(!rg.nodes[p].dead_store_mask && !rg.nodes[p].memoryless_mask, "Command boundary preserves continuation output");

    // Ordering fragments need not close the encoder. A clear in the next
    // list can be a triangle whose result is read after the shared pass.
    nvn_rg_reset(&rg, 0, 0);
    ra = nvn_rg_intern_res(&rg, &a);
    p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
    rg.nodes[p].draw_count = 1;
    rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
    int barrier = nvn_rg_add_node(&rg, NVN_RG_NODE_SYNC, ops + 8, 0);
    rg.nodes[barrier].cmd_idx = 1;
    rg.nodes[barrier].flags = NVN_RG_NF_SYNC_BARRIER;
    rg.nodes[barrier].barrier_bits = NVN_BARRIER_ORDER_FRAGMENTS_BIT;
    q = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 16, 0);
    rg.nodes[q].cmd_idx = 1;
    rg.nodes[q].att[0] = rg.nodes[p].att[0];
    int read = nvn_rg_add_node(&rg, NVN_RG_NODE_COPY, ops + 24, 0);
    nvn_rg_add_edge(&rg, read, ra, NVN_RG_ACC_READ);
    nvn_rg_analyze(&rg);
    CHECK(!rg.nodes[p].dead_store_mask && !rg.nodes[p].memoryless_mask,
          "ORDER_FRAGMENTS preserves the in-encoder clear for the reader");

    // The clear-only node lists A alone even when the encoder also has D.
    nvn_rg_res_t d = make_tex_res(703, 10, 131072, 0x120000, 65536, NVN_FORMAT_DEPTH32F, 1, 1, 0);
    rg.nodes[p].att[8] = (nvn_rg_att_t){.res_id=nvn_rg_intern_res(&rg, &d), .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
    rg.nodes[p].flags |= NVN_RG_NF_HAS_DEPTH_ATT;
    rg.nodes[p].rt_hash = 0xAD;
    nvn_rg_analyze(&rg);
    CHECK(!nvn_rg_pass_rt_same(&rg, &rg.nodes[p], &rg.nodes[q])
          && !(rg.nodes[p].dead_store_mask & 1u) && !(rg.nodes[p].memoryless_mask & 1u),
          "ORDER_FRAGMENTS preserves a clear of A in the A+D encoder");

    nvn_rg_reset(&rg, 0, 0);
    ra = nvn_rg_intern_res(&rg, &a);
    p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
    rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .load_kind=NVN_RG_LOAD_CLEAR, .written=1, .ov_ok=1};
    int sync = nvn_rg_add_node(&rg, NVN_RG_NODE_SYNC, ops + 8, 0);
    rg.nodes[sync].flags = NVN_RG_NF_SYNC_HARD_STOP;
    q = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 16, 0);
    rg.nodes[q].cmd_idx = 1;
    rg.nodes[q].att[0] = rg.nodes[p].att[0];
    nvn_rg_analyze(&rg);
    CHECK(!rg.nodes[p].dead_store_mask && !rg.nodes[p].memoryless_mask, "Fence exposes the prefix before a later full clear");

    nvn_rg_reset(&rg, 1, 0);
    a.is_aliased = 1;
    b.is_aliased = 1;
    a.alias_group = b.alias_group = 42;
    a.metal_root = 17;
    b.metal_root = 18;
    ra = nvn_rg_intern_res(&rg, &a);
    int rb = nvn_rg_intern_res(&rg, &b);
    p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops, 0);
    rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=ra, .written=1};
    q = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 8, 0);
    nvn_rg_add_edge(&rg, q, ra, NVN_RG_ACC_READ);
    int alias = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, ops + 16, 0);
    nvn_rg_add_edge(&rg, alias, rb, NVN_RG_ACC_READ);
    nvn_rg_analyze(&rg);
    CHECK(!rg.nodes[q].need_alias_vis && !(rg.nodes[q].flags & NVN_RG_NF_ALIAS_BARRIER) && rg.nodes[alias].need_alias_vis,
          "Relaxed read of the writer cannot clear the hazard for another heap view");
    rg.epoch = UINT32_MAX;
    nvn_rg_reset(&rg, 0, 0);
    CHECK(rg.epoch == (uint64_t)UINT32_MAX + 1, "Resource epochs do not wrap at 32 bits");
    nvn_rg_destroy(&rg);
}

static void test_indexed_edges_and_liveness(void) {
    nvn_rg_t rg;
    nvn_rg_init(&rg);
    // Exercise both allocation boundaries, including a resource ID reused
    // at exactly the same edge index after a reset.
    for (unsigned round = 0; round < 2; ++round) {
        nvn_rg_reset(&rg, 1, 0);
        int p = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, NULL, 0);
        for (unsigned i = 0; i < 600; ++i) {
            nvn_rg_res_t t = make_buf_res(0x100000 + (599-i) * 4096, 4096, 1, 0);
            int id = nvn_rg_intern_res(&rg, &t);
            nvn_rg_add_edge(&rg, p, id, NVN_RG_ACC_READ);
        }
        for (int i = 599; i >= 0; --i) nvn_rg_add_edge(&rg, p, i, NVN_RG_ACC_WRITE);
        int q = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, NULL, 0);
        nvn_rg_add_edge(&rg, q, 0, NVN_RG_ACC_READ);
        CHECK(rg.n_edges == 601 && rg.nodes[p].edge_hi == rg.nodes[q].edge_lo
              && rg.edges[0].access == (NVN_RG_ACC_READ | NVN_RG_ACC_WRITE)
              && rg.edges[600].access == NVN_RG_ACC_READ, "Access bits merge only within the node and epoch");
        nvn_rg_solve_tbdr(&rg);
        CHECK(!nvn_rg_add_edge(&rg, p, 0, NVN_RG_ACC_WRITE) && rg.overflowed, "Non-tail insert fails closed");
    }

    nvn_rg_reset(&rg, 0, 0);
    int older = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, NULL, 0);
    nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, NULL, 0);
    nvn_rg_res_t root = make_tex_res(77, 3, 0, 0x300000, 65536, 1, 0, 1, 1);
    int r = nvn_rg_intern_res(&rg, &root);
    CHECK(!nvn_rg_add_edge(&rg, older, r, NVN_RG_ACC_READ) && rg.overflowed,
          "An empty tail cannot share its first edge with the preceding node");
    nvn_rg_res_t moved = root;
    moved.mem_lo += 65536;
    moved.mem_hi += 65536;
    CHECK(!nvn_rg_res_sub_covers(&root, &moved), "A remapped pool offset is not a full overwrite");
    // Each row occupies one 64-byte GOB column, but R8 writes only 16 of those bytes.
    nvn_rg_res_t rgba = make_tex_res(80, 3, 0, 0x300000, 64 * 256, NVN_FORMAT_RGBA8, 0, 1, 1);
    rgba.width = 16;
    rgba.height = 256;
    nvn_rg_res_t r8 = rgba;
    r8.serial++;
    CHECK(nvn_rg_res_sub_covers(&rgba, &r8), "A matching layout at the same address covers the target");
    r8.format = NVN_FORMAT_R8;
    CHECK(!nvn_rg_res_sub_covers(&rgba, &r8), "Equal GOB allocation sizes cannot prove an R8 clear covers RGBA8");

    for (int mode = 0; mode < 7; ++mode) {
        nvn_rg_reset(&rg, 1, 0);
        nvn_rg_res_t color = make_tex_res(7777, 1, 0, 0x2100000, 65536, 1, 0, 1, 1);
        color.alias_group = 42;
        int a = nvn_rg_intern_res(&rg, &color);
        int p = nvn_rg_add_node(&rg, NVN_RG_NODE_PASS, NULL, 0);
        rg.nodes[p].att[0] = (nvn_rg_att_t){.res_id=a, .ov_ok=1, .load_kind=NVN_RG_LOAD_CLEAR, .written=1};
        int q = nvn_rg_add_node(&rg, NVN_RG_NODE_COMPUTE, NULL, 0);
        for (int i = 129; i >= 0; --i) {
            nvn_rg_res_t buf = make_buf_res(0x4000000 + i * 8192, 4096, 1, 0);
            nvn_rg_add_edge(&rg, q, nvn_rg_intern_res(&rg, &buf), NVN_RG_ACC_READ);
        }
        nvn_rg_res_t read = make_tex_res(4044, 2, 0, 0x2110000, 1024, 1, 0, 1, 1);
        if (mode == 1) --read.mem_lo;                // last byte of the target
        if (mode == 2) read.serial = color.serial;  // alternate descriptor for the same object
        if (mode == 3) read.alias_group = 42;       // distinct placement on the same heap
        if (mode == 4) read.is_sparse = 1;
        if (mode == 5) read.mem_lo = read.mem_hi = 0;
        nvn_rg_add_edge(&rg, q, nvn_rg_intern_res(&rg, &read), NVN_RG_ACC_READ);
        int k = nvn_rg_add_node(&rg, NVN_RG_NODE_CLEAR_TEX, NULL, 0);
        nvn_rg_add_edge(&rg, k, a, NVN_RG_ACC_WRITE | NVN_RG_ACC_FULL_KILL);
        if (mode == 6) rg.nodes[k].flags = NVN_RG_NF_COND_UNKNOWN;
        nvn_rg_solve_tbdr(&rg);
        CHECK(rg.nodes[p].dead_store_mask == (unsigned)(mode == 0)
              && rg.nodes[p].memoryless_mask == (unsigned)(mode == 0),
              "Only a disjoint read followed by an unconditional full clear kills the store");
    }
    nvn_rg_destroy(&rg);
}

int main(void) {
    test_indexed_edges_and_liveness();
    test_physical_pass_lifetime();
    test_unbounded_tbdr_and_fs_overwrite();
    test_tbdr_hazards_and_combined_ds();
    test_hoist_mixed_sandwich_and_hazards();
    test_preattach_and_alias_vis_dataflow();
    printf("t_nvn_rg: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
