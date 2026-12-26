// ---------- Compute dispatches moved ahead of the render pass they would split (DM_NVN_CS_HOIST) ----------
// Metal cannot run a compute dispatch inside a render pass, so a dispatch between two draws of one pass ends it, and on a tile-based GPU every attachment is stored and loaded again:
// Breath of the Wild runs one GPU particle dispatch per emitter between the G-buffer's effect draws, six to eight splits of a 1600x900 G-buffer a frame (about 350 MB of attachment
// traffic). When a draw opens a pass, the ops after it are scanned up to the first op that would end the pass anyway; each dispatch met on the way runs right away, before the pass
// opens, if moving it ahead of the draws before it in that stretch changes nothing they read or write: it writes no memory those draws read (vertex, index, indirect, uniform and
// storage buffers; storage buffers count as written by the dispatch), samples no colour attachment of the pass, writes no image, and the draws write no memory (no storage buffer,
// image or transform feedback). Replay then skips it, and the pass stays open across it. A dispatch that samples the pass's depth attachment sees it as the pass began, so it moves
// only while no draw before it in the pass has depth writes on (until then that depth is the same; Breath of the Wild's particle collision samples the G-buffer depth). On by default
// (0 off): Breath of the Wild at 900p on an M2 Max, 28 → 8 compute encoders and 149 → 129 render passes a frame, frame p50 10.2 → 8.8 ms
// A game barrier of CSH_BAR's bits alone does not stop the scan: it orders memory, the draws scanned write none, what a moved dispatch would overwrite of their reads is compared
// (csh_hit), and a dispatch moved from behind the barrier keeps it against the dispatches moved before it (g_dsp_game_bar). Link's Awakening puts each cut-grass emitter's dispatch
// between two barriers (0x20 before it, 0x1 after it) inside the 2048x2048 shadow pass: eight splits a frame, 20 MB loaded and 16 MB stored each
enum { CSH_BAR = NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT
               | NVN_BARRIER_INVALIDATE_TEXTURE_BIT | NVN_BARRIER_INVALIDATE_SHADER_BIT | NVN_BARRIER_INVALIDATE_ZCULL_BIT };
static int cshoist_on(void) { static int m = -1; if (m < 0) { const char *e = getenv("DM_NVN_CS_HOIST"); m = !(e && !strcmp(e, "0")); if (!m) MLOG("DM_NVN_CS_HOIST=0: compute dispatches between the draws of a pass end it"); } return m; }
typedef struct { uint64_t lo, hi; } csh_rng;
enum { CSH_RN = 1024, CSH_MAX = 64 };
static const uint8_t *g_csh_op[CSH_MAX]; static int g_csh_n; static uint64_t g_csh_moved, g_csh_depth, g_csh_stop[8];   // dispatches run ahead and not yet met by replay; moved, of them sampling the pass's depth; why scans stopped
static int csh_has(const uint8_t *p) { for (int i = 0; i < g_csh_n; i++) if (g_csh_op[i] == p) return 1; return 0; }
static int csh_take(const uint8_t *p) { for (int i = 0; i < g_csh_n; i++) if (g_csh_op[i] == p) { g_csh_op[i] = g_csh_op[--g_csh_n]; return 1; } return 0; }
static int csh_add(csh_rng *r, int *n, uint64_t a, uint64_t sz) {
    if (!a) return 1;
    // Sparse virtual addresses can name the same storage through different
    // pools. A guest-address comparison cannot establish independence there.
    if (!sz || sz > UINT64_MAX - a || *n >= CSH_RN || nvn_sparse_alias(a, a + sz)) return 0;
    r[(*n)++] = (csh_rng){a, a + sz}; return 1;
}
// A range a draw reads, listed once: scan all entries up to CSH_RN so shared buffers across >64 draws still deduplicate
static int csh_read(csh_rng *r, int *n, uint64_t a, uint64_t sz) {
    for (int i = 0; i < *n; i++) { if (r[i].lo == a && r[i].hi == a + sz) return 1; }
    return csh_add(r, n, a, sz);
}
static int csh_hit(const csh_rng *a, int na, const csh_rng *b, int nb) { for (int i = 0; i < na; i++) for (int j = 0; j < nb; j++) if (a[i].lo < b[j].hi && b[j].lo < a[i].hi) return 1; return 0; }
static int csh_attachment_hit(uint64_t addr, uint64_t size) {
    if (!addr) return 0;
    csh_rng access[1]; int na = 0; if (!csh_add(access, &na, addr, size)) return 1;
    for (int k = 0; k < 9; k++) {
        const tex_t *t = k == 8 ? R.rt.depth : k < R.rt.n ? R.rt.color[k] : NULL;
        if (!t || !t->mem) continue;
        csh_rng storage[1]; int ns = 0;
        if (!csh_add(storage, &ns, (uint64_t)t->mem, t->L.size) || csh_hit(access, na, storage, ns)) return 1;
    }
    return 0;
}
static int csh_ubo_tex_id(int st, const nvn_rbind *b, int k, int *tid_out) {
    uint32_t h = 0;
    if (b->n) {
        if (!ubo_read(st, b->reg, b->off + 8 * k, 4, &h)) return 0;
    } else {
        if (!ubo_read(st, b->reg, b->off, 4, &h)) return 0;
        if (b->soff && b->sreg != DMSH_SREG_C2) {
            uint32_t other = 0;
            if (!ubo_read(st, b->sreg, b->soff - 1, 4, &other)) return 0;
            h |= b->raw_id ? other << 20 : other;
        }
    }
    *tid_out = ubo_tex_id(h);
    return 1;
}
static int csh_add_tex_reads(int tid, csh_rng *r, int *n) {
    if (tid < 0) return 1;
    os_unfair_lock_lock(&g_rmu); tex_t t = tid < g_ntreg && g_treg[tid].ok && !g_treg[tid].gone ? g_treg[tid].t : (tex_t){0}; os_unfair_lock_unlock(&g_rmu);
    if (!t.serial || !csh_read(r, n, (uint64_t)t.mem, t.L.size)) return 0;
    return 1;
}
static int csh_wr_hits_any_tex(const csh_rng *wr, int nwr) {
    if (!nwr) return 0;
    for (int i = 0; i < nwr; i++) if (nvn_sparse_alias(wr[i].lo, wr[i].hi)) return 1;
    os_unfair_lock_lock(&g_rmu);
    for (int tid = 0; tid < g_ntreg; tid++) {
        if (!g_treg[tid].ok || g_treg[tid].gone) continue;
        const tex_t *t = &g_treg[tid].t;
        if (!t->serial || (t->pool && t->pool->magic != MAGIC('P', 'O', 'O', 'L'))) continue;
        if (!tex_from_storage(t) && !gsb_target(t)) continue;
        if (!t->mem || !t->L.size || g_treg[tid].sp || (t->pool && nvn_sparse_pool(t->pool))) { os_unfair_lock_unlock(&g_rmu); return 1; }
        uint64_t tlo = (uint64_t)(uintptr_t)t->mem, thi = tlo + t->L.size;
        for (int i = 0; i < nwr; i++) {
            if (wr[i].lo < thi && tlo < wr[i].hi) { os_unfair_lock_unlock(&g_rmu); return 1; }
        }
    }
    os_unfair_lock_unlock(&g_rmu);
    return 0;
}
// The memory a draw reads besides textures; 0 when it cannot be listed or the draw may write memory
static int g_csh_fail_why, g_csh_fail_kind;
static int csh_draw_reads(NvProg *pr, const p_draw *dw, const p_draw_idx *di, csh_rng *r, int *n, int *pool_rd) {
    g_csh_fail_why = 0; g_csh_fail_kind = 0;
    if (!pr || pr->sh[2] || pr->sh[3] || pr->sh[4] || S.rast_discard || S.tf_on || (dw && dw->mdi_cnt) || (di && (di->mdi_cnt || di->ind))) { g_csh_fail_why = 1; return 0; }
    for (int k = 0; k < 16; k++) if (S.vbuf[k].size && !csh_read(r, n, S.vbuf[k].address, S.vbuf[k].size)) { g_csh_fail_why = 2; g_csh_fail_kind = k; return 0; }   // an empty stream reads no guest memory
    if (di && !csh_read(r, n, di->ibuf, (uint64_t)(di->count > 0 ? di->count : 0) * 4 + 16)) { g_csh_fail_why = 3; return 0; }
    if (!csh_read(r, n, dw ? dw->ind : di ? di->ind : 0, 32)) { g_csh_fail_why = 4; return 0; }
    for (int st = 0; st < 2; st++) { __unsafe_unretained NvShader *sh = pr->sh[st]; if (!sh) continue;
        if (sh->rf.bindless && !sh->rf.nb) { g_csh_fail_why = 5; g_csh_fail_kind = st; return 0; }
        if (sh->rf.pool || sh->rf.htab) *pool_rd = 1;
        for (int i = 0; i < sh->rf.nb; i++) { const nvn_rbind *b = &sh->rf.b[i];
            switch (b->kind) {
                case NVN_RB_CBUF: case NVN_RB_UBOP: if (b->reg < 16 && !csh_read(r, n, S.ubo[st][b->reg].addr, S.ubo[st][b->reg].size)) { g_csh_fail_why = 6; g_csh_fail_kind = b->kind; return 0; } break;
                case NVN_RB_TEXH: if (b->reg < 16 && !csh_read(r, n, S.ubo[st][b->reg].addr, S.ubo[st][b->reg].size)) { g_csh_fail_why = 7; g_csh_fail_kind = b->kind; return 0; } *pool_rd = 1; break;
                case NVN_RB_TEX: case NVN_RB_TBUF: { uint64_t h = bound_tex(st, b->reg); int tid = bound_tex_id(h);
                    if (!csh_add_tex_reads(tid, r, n)) { g_csh_fail_why = 8; g_csh_fail_kind = b->kind; return 0; }
                    break; }
                case NVN_RB_TEXU: case NVN_RB_TBUFU: {
                    if (b->reg >= 16 || b->n > 512) { g_csh_fail_why = 9; g_csh_fail_kind = b->kind; return 0; }
                    if (!csh_read(r, n, S.ubo[st][b->reg].addr, S.ubo[st][b->reg].size)) { g_csh_fail_why = 10; g_csh_fail_kind = b->kind; return 0; }
                    if (!b->n && b->soff && b->sreg != DMSH_SREG_C2 && b->sreg < 16 && !csh_read(r, n, S.ubo[st][b->sreg].addr, S.ubo[st][b->sreg].size)) { g_csh_fail_why = 11; g_csh_fail_kind = b->kind; return 0; }
                    for (int k = 0, cnt = b->n ? b->n : 1; k < cnt; k++) {
                        int tid = -1;
                        if (!csh_ubo_tex_id(st, b, k, &tid) || !csh_add_tex_reads(tid, r, n)) { g_csh_fail_why = 12; g_csh_fail_kind = b->kind; return 0; }
                    }
                    break; }
                case NVN_RB_TEXA: {
                    if (!b->n || b->n > 512) { g_csh_fail_why = 13; g_csh_fail_kind = b->kind; return 0; }
                    for (int k = 0; k < b->n; k++) {
                        int tid = bound_tex_id(c2_handle(st, b->off + 8u * (unsigned)k));
                        if (!csh_add_tex_reads(tid, r, n)) { g_csh_fail_why = 14; g_csh_fail_kind = b->kind; return 0; }
                    }
                    break; }
                case NVN_RB_TEXD: {
                    int cnt = b->n < 128 ? b->n : 128;
                    for (int k = 0; k < cnt; k++) {
                        uint64_t hk = S.tex[st][k] ? S.tex[st][k] : S.tex[st][NVN_SEPTEX_SLOT0 + k];
                        int tid = bound_tex_id(bound_handle(hk));
                        if (!csh_add_tex_reads(tid, r, n)) { g_csh_fail_why = 15; g_csh_fail_kind = b->kind; return 0; }
                    }
                    break; }
                case NVN_RB_SBUFP: if (b->reg >= 16 || (b->rw && !(sh->sb_ro >> b->reg & 1)) || !csh_read(r, n, S.ssbo[st][b->reg].addr, S.ssbo[st][b->reg].size)) { g_csh_fail_why = 16; g_csh_fail_kind = b->reg; return 0; } break;   // one the shader only reads (light lists) is a read like a uniform buffer's
                case NVN_RB_SBUFU: case NVN_RB_SBUFQ: case NVN_RB_IMG: case NVN_RB_IMGU: case NVN_RB_IMGQ: case NVN_RB_IMGP: case NVN_RB_GMEM: g_csh_fail_why = 17; g_csh_fail_kind = b->kind; return 0;   // may write memory, or reads memory not listed here
                default: break; } } }
    return 1;
}
static int csh_cs_check_tex(int tid, csh_rng *cs_rd, int *ncs_rd, int *depth) {
    if (tid < 0) return 1;
    os_unfair_lock_lock(&g_rmu); tex_t t = tid < g_ntreg && g_treg[tid].ok && !g_treg[tid].gone ? g_treg[tid].t : (tex_t){0}; os_unfair_lock_unlock(&g_rmu);
    if (!t.serial || !csh_read(cs_rd, ncs_rd, (uint64_t)t.mem, t.L.size)) return 0;
    for (int k = 0; k < R.rt.n && k < 8; k++) if (tex_storage_overlap(&t, R.rt.color[k])) return 0;
    if (tex_storage_overlap(&t, R.rt.depth)) *depth = 1;
    return 1;
}
// A dispatch at its place in the stream (S as it is there): its storage buffers (counted as written), read ranges (cs_rd), and whether it samples a colour attachment of the pass (fail) or only the depth (*depth=1)
static int csh_cs(NvShader *cs, const p_dispatch *dp, csh_rng *w, int *nw, csh_rng *cs_rd, int *ncs_rd, int *depth) {
    if (!cs || cs->builtin || dp->ind || cs->rf.pool || (cs->rf.bindless && !cs->rf.nb)) return 0;
    for (int i = 0; i < cs->rf.nb; i++) { const nvn_rbind *b = &cs->rf.b[i];
        switch (b->kind) {
            case NVN_RB_SBUFP: {
                if (b->reg >= 16 || csh_attachment_hit(S.ssbo[5][b->reg].addr, S.ssbo[5][b->reg].size)) return 0;
                int rw = b->rw && (b->reg >= 32 || !(cs->sb_ro >> b->reg & 1));
                if (rw) { if (!csh_add(w, nw, S.ssbo[5][b->reg].addr, S.ssbo[5][b->reg].size)) return 0; }
                else { if (!csh_read(cs_rd, ncs_rd, S.ssbo[5][b->reg].addr, S.ssbo[5][b->reg].size)) return 0; }
                break; }
            case NVN_RB_CBUF: case NVN_RB_UBOP:
                if (b->reg >= 16 || csh_attachment_hit(S.ubo[5][b->reg].addr, S.ubo[5][b->reg].size) || !csh_read(cs_rd, ncs_rd, S.ubo[5][b->reg].addr, S.ubo[5][b->reg].size)) return 0;
                break;
            case NVN_RB_SBUFU: case NVN_RB_SBUFQ: case NVN_RB_IMG: case NVN_RB_IMGU: case NVN_RB_IMGQ: case NVN_RB_IMGP: case NVN_RB_GMEM: return 0;
            case NVN_RB_TEXD: {
                int cnt = b->n < 128 ? b->n : 128;
                for (int k = 0; k < cnt; k++) {
                    uint64_t hk = S.tex[5][k] ? S.tex[5][k] : S.tex[5][NVN_SEPTEX_SLOT0 + k];
                    int tid = bound_tex_id(bound_handle(hk));
                    if (!csh_cs_check_tex(tid, cs_rd, ncs_rd, depth)) return 0;
                }
                break; }
            case NVN_RB_TEX: case NVN_RB_TBUF: { uint64_t h = bound_tex(5, b->reg); int tid = bound_tex_id(h);
                if (!csh_cs_check_tex(tid, cs_rd, ncs_rd, depth)) return 0;
                break; }
            case NVN_RB_TEXU: case NVN_RB_TBUFU: {
                if (b->reg >= 16 || b->n > 512) return 0;
                if (csh_attachment_hit(S.ubo[5][b->reg].addr, S.ubo[5][b->reg].size) || !csh_read(cs_rd, ncs_rd, S.ubo[5][b->reg].addr, S.ubo[5][b->reg].size)) return 0;
                if (!b->n && b->soff && b->sreg != DMSH_SREG_C2 && b->sreg < 16) {
                    if (csh_attachment_hit(S.ubo[5][b->sreg].addr, S.ubo[5][b->sreg].size) || !csh_read(cs_rd, ncs_rd, S.ubo[5][b->sreg].addr, S.ubo[5][b->sreg].size)) return 0;
                }
                for (int k = 0, cnt = b->n ? b->n : 1; k < cnt; k++) {
                    int tid = -1;
                    if (!csh_ubo_tex_id(5, b, k, &tid) || !csh_cs_check_tex(tid, cs_rd, ncs_rd, depth)) return 0;
                }
                break; }
            case NVN_RB_TEXA: {
                if (!b->n || b->n > 512) return 0;
                for (int k = 0; k < b->n; k++) {
                    int tid = bound_tex_id(c2_handle(5, b->off + 8u * (unsigned)k));
                    if (!csh_cs_check_tex(tid, cs_rd, ncs_rd, depth)) return 0;
                }
                break; }
            default: break; } }
    return 1;
}
// Whether a dispatch comes before the first op that would stop cs_hoist_try's scan, looking at op codes only. Most passes have none: the scan then saved and restored the
// whole replay state (S, R) and marked every argument table dirty at each pass's first draw for nothing (BotW: 2.5% of the submit thread in those copies alone).
// Ops it cannot rule out (draws whose reads may stop the full scan) count as passable, so a 1 here only means the full scan may move something
static int csh_dispatch_ahead(void) {
    op_cursor cur = {.p = g_exec_next}; for (int k = 0; k < g_ret_n; k++) cur.ret[cur.ret_n++] = g_ret[k];
    for (int guard = 0; guard < 4096; guard++) {
        const uint8_t *q; op_hdr hq; const void *aq;
        if (!op_next(&cur, &q, &hq, &aq) || cur.rest_i) return 0;
        switch (hq.op) {
            case OP_DISPATCH: return 1;
            case OP_BARRIER: { uint32_t bits; memcpy(&bits, aq, sizeof bits); if (bits & ~(uint32_t)CSH_BAR) return 0; continue; }
            case OP_SET_RT: { if (!rt_same(&R.rt, (const p_set_rt *)aq)) return 0; continue; }
            case OP_RESET_COUNTER: {
                uint64_t t = 0; memcpy(&t, aq, 8); t &= ~(3ull << 62);
                if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) return 0;
                continue; }
            case OP_REPORT_COUNTER: {
                uint64_t t = 0; memcpy(&t, aq, 8); t &= ~(3ull << 62);
                if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) return 0;
                continue; }
            case OP_UPDATE_UB:
                if (!ubd_on()) return 0;
                continue;
            case OP_COPY_B2B: {
                uint64_t cn = 0;
                if (hq.size >= 32) memcpy(&cn, (const uint8_t *)aq + 16, 8);
                if (!ubd_on() || !cn || cn > UBQ_MAX) return 0;
                continue; }
            case OP_CLEAR_TEX: {
                const p_clear_tex *ct = aq;
                if (!ct->tex || !lc_sel_on()) return 0;
                continue; }
            case OP_DRAW: case OP_DRAW_IDX:
            case OP_ALPHA_REF: case OP_BIND_IMG: case OP_BIND_PROGRAM: case OP_BIND_SAMP: case OP_BIND_SSBO: case OP_BIND_STATE: case OP_BIND_TEX: case OP_BIND_TEX1:
            case OP_BIND_UBO: case OP_BIND_UBO_SMALL: case OP_BIND_VATTR: case OP_BIND_VBUF: case OP_BIND_VBUF1: case OP_BIND_VSTREAM: case OP_BLEND_COLOR: case OP_COPY_STRIDE:
            case OP_DEPTH_CLAMP: case OP_DEPTH_BOUNDS: case OP_DEPTH_RANGE: case OP_POLY_OFFSET: case OP_PRIM_RESTART: case OP_PUSH_CONST: case OP_RAST_DISCARD: case OP_SCISSOR: case OP_SET_SAMP_POOL:
            case OP_SET_TEX_POOL: case OP_STENCIL: case OP_TF_BIND: case OP_VIEWPORTS: case OP_VP_SWIZZLE:
            case OP_REPORT_VALUE: case OP_FENCE_SYNC: case OP_SIGNAL_EVENT: case OP_RENDER_COND: case OP_BEGIN:
                continue;
            default: return 0;   // OP_TF_STATE and everything state_op does not take stop the full scan too
        }
    }
    return 0;   // cs_hoist_try also stops at 4096 ops, so no dispatch past the guard can be reached
}
static int cs_hoist_try(NvProg *pr0, const p_draw *dw0, const p_draw_idx *di0) {
    if (g_rph_in || !g_exec_next || g_ret_n > 8 || (g_nlc && !lc_sel_on()) || R.clear_d || R.clear_s) return 0;
    for (int i = 0; i < 8; i++) if (R.clear_c[i]) return 0;   // a clear this pass takes as its load action comes before anything a moved dispatch could read
    if (!csh_dispatch_ahead()) { g_csh_stop[5]++; return 0; }
    static csh_rng rd[CSH_RN]; int nrd = 0, pool_rd = 0;
    static csh_rng ubw[CSH_RN]; int nubw = 0;
    if (!csh_draw_reads(pr0, dw0, di0, rd, &nrd, &pool_rd)) { g_csh_stop[0]++; return 0; }
    op_cursor cur = {.p = g_exec_next}; for (int k = 0; k < g_ret_n; k++) cur.ret[cur.ret_n++] = g_ret[k];
    static typeof(S) Ssave; memcpy(&Ssave, &S, sizeof S); typeof(R) Rsave = R; int pso_dirty = g_pso_dirty, dss_dirty = g_dss_dirty, moved = 0;
    int dwrote = (R.rt.depth && (S.ds.dw || S.ds.st)) || R.clear_d || R.clear_s, bar = 0;   // dwrote: either plane, or pending depth/stencil clear; bar: a game barrier passed since the last dispatch
    int nub_ops = g_nubd, can_ubd = ubd_on();
    int nran = g_csh_n; uint64_t ran = 0; _Static_assert(CSH_MAX <= 64, "ran holds a bit for each");   // dispatches an earlier scan ran, not yet met by replay: the pass they were moved ahead of ended (a snapshot, a write) and opens again before them
    for (int guard = 0; guard < 4096; guard++) {
        const uint8_t *q; op_hdr hq; const void *aq;
        if (!op_next(&cur, &q, &hq, &aq)) break;
        if (cur.rest_i) { g_csh_stop[5]++; PD("H %llu stop=5(rest_i=%d) op=%u", g_stat_pass + 1, cur.rest_i, (unsigned)hq.op); break; }
        if (hq.op == OP_BARRIER) { uint32_t bits; memcpy(&bits, aq, sizeof bits); if (bits & ~(uint32_t)CSH_BAR) { g_csh_stop[5]++; PD("H %llu stop=5(bar=%#x)", g_stat_pass + 1, bits); break; } bar |= bits != 0; continue; }
        if (hq.op == OP_SET_RT) { if (!rt_same(&R.rt, (const p_set_rt *)aq)) { g_csh_stop[5]++; PD("H %llu stop=5(set_rt)", g_stat_pass + 1); break; } continue; }
        if (hq.op == OP_BEGIN || hq.op == OP_FENCE_SYNC || hq.op == OP_SIGNAL_EVENT) continue;
        if (hq.op == OP_RESET_COUNTER) {
            uint64_t t = 0; memcpy(&t, aq, 8); t &= ~(3ull << 62);
            if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_REPORT_COUNTER) {
            uint64_t t = 0, ad = 0; memcpy(&t, aq, 8); memcpy(&ad, (const uint8_t *)aq + 8, 8); t &= ~(3ull << 62);
            if ((t == NVN_COUNTER_TYPE_SAMPLES_PASSED && !g_vis_on) || !csh_read(rd, &nrd, ad, 16)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_REPORT_VALUE) {
            const p_report_value *rv = aq;
            if (!csh_read(rd, &nrd, rv->addr, 4)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_RENDER_COND) {
            const p_render_cond *rc = aq;
            if (rc->mode < 2 && !csh_read(rd, &nrd, rc->addr, 32)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_UPDATE_UB) {
            uint64_t d = 0, n = 0; memcpy(&d, aq, 8); memcpy(&n, (const uint8_t *)aq + 8, 8);
            if (!can_ubd || !n || ++nub_ops >= UBD_MAX || !csh_add(ubw, &nubw, d, n)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_COPY_B2B) {
            uint64_t s_ = 0, d = 0, n = 0;
            if (hq.size < 32) { g_csh_stop[5]++; break; }
            memcpy(&s_, aq, 8); memcpy(&d, (const uint8_t *)aq + 8, 8); memcpy(&n, (const uint8_t *)aq + 16, 8);
            if (!can_ubd || !n || n > UBQ_MAX || ++nub_ops >= UBD_MAX || !csh_read(rd, &nrd, s_, n) || !csh_add(ubw, &nubw, d, n)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_CLEAR_TEX) {
            const p_clear_tex *ct = aq;
            if (!ct->tex || !lc_sel_on() || ct->tex->d.target == NVN_TEXTURE_TARGET_3D || ct->r.depth > 1
                || ct->r.xoffset != 0 || ct->r.yoffset != 0
                || tex_from_storage(ct->tex) || gsb_target(ct->tex) || nvn_fmt_bc(ct->tex->d.format)
                || (ct->tex->pool && nvn_sparse_pool(ct->tex->pool))) { g_csh_stop[5]++; break; }
            uint32_t clv = ct->has_view && ct->view.set_levels ? (uint32_t)ct->view.base_level : 0;
            uint32_t lw = 0, lh = 0; tex_lsize(ct->tex, MIN(clv, 32u), &lw, &lh, NULL);
            if (!lw || !lh || (uint32_t)ct->r.width != lw || (uint32_t)ct->r.height != lh) { g_csh_stop[5]++; break; }
            int rt_hit = R.rt.depth && tex_storage_overlap(ct->tex, R.rt.depth);
            for (int k = 0; k < R.rt.n && k < 8 && !rt_hit; k++) if (R.rt.color[k] && tex_storage_overlap(ct->tex, R.rt.color[k])) rt_hit = 1;
            if (rt_hit || !csh_add(ubw, &nubw, (uint64_t)ct->tex->mem, ct->tex->L.size)) { g_csh_stop[5]++; break; }
            continue;
        }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            p_draw tdw; p_draw_idx tdi; const p_draw *d = hq.op == OP_DRAW ? draw_rec(aq, hq.size, &tdw) : NULL; const p_draw_idx *x = hq.op == OP_DRAW_IDX ? draw_idx_rec(aq, hq.size, &tdi) : NULL;
            prog_resolve(); __unsafe_unretained NvProg *pr = S.prog ? prog_get(S.prog) : nil;
            if (!csh_draw_reads(pr, d, x, rd, &nrd, &pool_rd)) { g_csh_stop[1]++; PD("H %llu stop=1 why=%d kind=%d vs=%.16s fs=%.16s sh2=%d sh3=%d sh4=%d", g_stat_pass + 1, g_csh_fail_why, g_csh_fail_kind, pr && pr->sh[0] ? pr->sh[0]->key : "-", pr && pr->sh[1] ? pr->sh[1]->key : "-", pr && pr->sh[2] != nil, pr && pr->sh[3] != nil, pr && pr->sh[4] != nil); break; }
            if (R.rt.depth && (S.ds.dw || S.ds.st)) dwrote = 1;
            continue; }
        if (hq.op == OP_DISPATCH) {
            int done = 0; for (int i = 0; i < nran && !done; i++) if (!(ran >> i & 1) && g_csh_op[i] == q) { ran |= 1ull << i; done = 1; }
            if (done) continue;   // not a second time
            const p_dispatch *dp = aq; __unsafe_unretained NvShader *cs = S.cprog && prog_get(S.cprog) ? prog_get(S.cprog)->sh[5] : nil;
            static csh_rng wr[CSH_RN], cs_rd[CSH_RN]; int nwr = 0, ncs_rd = 0, depth = 0;
            if (!csh_cs(cs, dp, wr, &nwr, cs_rd, &ncs_rd, &depth)) { g_csh_stop[2]++; PD("H %llu stop=2 cs=%.16s", g_stat_pass + 1, cs ? cs->key : "-"); break; }
            if (depth && dwrote) { g_csh_stop[7]++; PD("H %llu stop=7 cs=%.16s", g_stat_pass + 1, cs ? cs->key : "-"); break; }   // it would miss depth the draws or clears before it wrote
            if (csh_hit(wr, nwr, rd, nrd) || csh_hit(wr, nwr, ubw, nubw) || csh_hit(cs_rd, ncs_rd, ubw, nubw) || (pool_rd && csh_wr_hits_any_tex(wr, nwr))) { g_csh_stop[3]++; PD("H %llu stop=3 cs=%.16s pool=%d", g_stat_pass + 1, cs ? cs->key : "-", pool_rd); break; }   // hazard against draws or deferred updates
            if (g_nlc && lc_stage_conflicts(cs, 5)) { g_csh_stop[5]++; break; }   // would need to land a waiting clear ahead of earlier draws
            if (g_csh_n >= CSH_MAX) { g_csh_stop[4]++; break; }
            PD("H %llu dispatch %s moved ahead of the pass%s", g_stat_pass + 1, cs->key, depth ? " (samples the pass's depth, which no draw before it wrote)" : "");
            if (bar) { g_dsp_game_bar = 1; bar = 0; }   // after the dispatches moved before it, as the game ordered them
            dispatch(dp); g_csh_op[g_csh_n++] = q; g_csh_moved++; g_csh_depth += depth; moved++;
            continue; }
        if (hq.op == OP_TF_STATE) { g_csh_stop[5]++; break; }   // saves/restores counters in GPU memory
        if (state_op(hq.op, aq)) continue;
        g_csh_stop[5]++; break;   // anything else may end the pass, write memory or depend on the order (copies, clears, targets, queries)
    }
    if (cur.bad) g_csh_stop[6]++;
    memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty || moved; g_dss_dirty = dss_dirty || moved; state_restore_caches(); prog_resolve();
    { static int once; if (moved && !once++) MLOG("compute dispatches moved ahead of the render pass they would split (DM_NVN_CS_HOIST): first case pass %llu, %d dispatches", g_stat_pass + 1, moved); }
    return moved;
}
// ---------- Small independent render passes hoisted ahead of an interrupting pass (DM_NVN_RP_HOIST) ----------
// When an opening pass P1 (using targets A) is immediately followed by 1..6 self-contained offscreen passes Q
// whose targets and reads are completely disjoint from A and P1's reads, and Q ends by setting targets back to A
// (P2), hoisting Q ahead of P1 lets P1 and P2 stay in one open render pass (avoiding storing and reloading A).
void mtl_exec(const uint8_t *p);
static uint32_t draw_color_writes(__unsafe_unretained NvProg *pr);
static int rphoist_on(void) { static int m = -1; if (m < 0) { const char *e = getenv("DM_NVN_RP_HOIST"); m = !(e && !strcmp(e, "0")); if (!m) MLOG("DM_NVN_RP_HOIST=0: offscreen passes between same-target draws keep splitting the pass"); } return m; }
enum { RPH_SKIP_MAX = 8 };
static struct { const uint8_t *lo, *hi; } g_rph_skip[RPH_SKIP_MAX];
static int g_rph_skip_n;
static const uint8_t *g_rph_active_end, *g_rph_stop;
static uint64_t g_rph_hoisted;
void rph_reset_sub(void) { g_rph_skip_n = 0; g_rph_active_end = NULL; g_rph_stop = NULL; g_rph_in = 0; }
static int rph_rt_disjoint(const p_set_rt *r, const tex_t *const *atts, int natts, const csh_rng *rd, int nrd, csh_rng *wr, int *nwr) {
    for (int k = 0; k < 9; k++) {
        const tex_t *t = k == 8 ? r->depth : (k < r->n ? r->color[k] : NULL);
        if (!t) continue;
        if (!t->mem || !t->L.size) return 0;
        for (int j = 0; j < natts; j++) if (tex_storage_overlap(t, atts[j])) return 0;
        csh_rng tr[1]; int ntr = 0;
        if (!csh_add(tr, &ntr, (uint64_t)t->mem, t->L.size)) return 0;
        if (csh_hit(tr, ntr, rd, nrd)) return 0;
        if (!csh_read(wr, nwr, (uint64_t)t->mem, t->L.size)) return 0;
    }
    return 1;
}
// Read-only header pre-scan mirroring csh_dispatch_ahead: verify a P1 -> Q(1..6) -> P1 render-target
// sandwich actually exists ahead before copying S (~tens of KB), calling draw_samples_rt / csh_draw_reads,
// or invalidating every argument/PSO/vertex cache via state_restore_caches on every pass that has nothing to hoist.
static inline int rph_state_op_kind(uint8_t op) {
    switch (op) {
        case OP_ALPHA_REF: case OP_BIND_IMG: case OP_BIND_PROGRAM: case OP_BIND_SAMP: case OP_BIND_SSBO:
        case OP_BIND_STATE: case OP_BIND_TEX: case OP_BIND_TEX1: case OP_BIND_UBO: case OP_BIND_UBO_SMALL:
        case OP_BIND_VATTR: case OP_BIND_VBUF: case OP_BIND_VBUF1: case OP_BIND_VSTREAM: case OP_BLEND_COLOR:
        case OP_COPY_STRIDE: case OP_DEPTH_BOUNDS: case OP_DEPTH_CLAMP: case OP_DEPTH_RANGE: case OP_LINE_WIDTH:
        case OP_PATCH_SIZE: case OP_POLY_OFFSET: case OP_PRIM_RESTART: case OP_PUSH_CONST: case OP_RAST_DISCARD:
        case OP_SCISSOR: case OP_SET_SAMP_POOL: case OP_SET_TEX_POOL: case OP_STENCIL: case OP_VIEWPORTS:
        case OP_VP_SWIZZLE:
            return 1;
        default:
            return 0;
    }
}
static int rph_pattern_ahead(const p_set_rt *p1_rt) {
    op_cursor cur = {.p = g_exec_next};
    for (int k = 0; k < g_ret_n; k++) cur.ret[cur.ret_n++] = g_ret[k];
    int p1_draws = 1;
    const uint8_t *q_start = NULL, *pend_ct_q = NULL;
    for (int guard = 0; guard < 2048; guard++) {
        const uint8_t *q; op_hdr hq; const void *aq;
        if (!op_next(&cur, &q, &hq, &aq) || cur.rest_i) return 0;
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) return 0;
            if (!rt_same(p1_rt, r)) { q_start = pend_ct_q ? pend_ct_q : q; break; }
            continue;
        }
        if (hq.op == OP_BEGIN || hq.op == OP_FENCE_SYNC || hq.op == OP_SIGNAL_EVENT || hq.op == OP_RENDER_COND) continue;
        if (hq.op == OP_CLEAR_TEX) {
            const p_clear_tex *ct = aq;
            if (!ct->tex || !ct->tex->mem || !ct->tex->L.size || ct->tex->d.target == NVN_TEXTURE_TARGET_3D) return 0;
            if (!pend_ct_q) pend_ct_q = q;
            continue;
        }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            if (pend_ct_q) return 0;
            if (hq.op == OP_DRAW) {
                p_draw tdw; const p_draw *d = draw_rec(aq, hq.size, &tdw);
                if (d && DM_IS_MESH_TASKS(d->prim)) return 0;
            }
            if (++p1_draws > 128) return 0;
            continue;
        }
        if (rph_state_op_kind(hq.op)) continue;
        return 0;
    }
    if (!q_start) return 0;
    int q_passes = 0, q_draws = 0;
    const uint8_t *seq = q_start;
    for (int guard = 0; guard < 1024; guard++) {
        op_hdr hq; memcpy(&hq, seq, sizeof hq);
        if (hq.size < 8 || hq.op == OP_END || hq.op == OP_JUMP || hq.op == OP_CALL) return 0;
        const void *aq = seq + 8;
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) return 0;
            if (q_passes > 0 && rt_same(p1_rt, r)) return q_draws > 0;
            if (++q_passes > 6) return 0;
            seq += hq.size; continue;
        }
        if (hq.op == OP_CLEAR_TEX) {
            const p_clear_tex *ct = aq;
            if (!ct->tex || !ct->tex->mem || !ct->tex->L.size || ct->tex->d.target == NVN_TEXTURE_TARGET_3D) return 0;
            seq += hq.size; continue;
        }
        if (hq.op == OP_BARRIER) {
            uint32_t bits; memcpy(&bits, aq, 4);
            if (bits & ~(uint32_t)CSH_BAR) return 0;
            seq += hq.size; continue;
        }
        if (hq.op == OP_BEGIN || hq.op == OP_RENDER_COND || hq.op == OP_CLEAR_COLOR || hq.op == OP_CLEAR_DS) { seq += hq.size; continue; }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            if (hq.op == OP_DRAW) {
                p_draw tdw; const p_draw *d = draw_rec(aq, hq.size, &tdw);
                if (d && DM_IS_MESH_TASKS(d->prim)) return 0;
            }
            if (++q_draws > 64) return 0;
            seq += hq.size; continue;
        }
        if (rph_state_op_kind(hq.op)) { seq += hq.size; continue; }
        return 0;
    }
    return 0;
}
static void rp_hoist_try(NvProg *pr0, const p_draw *dw0, const p_draw_idx *di0) {
    if (!rphoist_on() || g_enc || g_geo_program || g_mtk.on || g_geo_mesh.on || g_pvm.on || g_wl.on || g_sm_pass || g_fsp_pass) return;
    if (g_nlc || g_csh_n || g_rph_in || g_rph_skip_n || g_rph_active_end) return;
    if (!g_exec_cur || !g_exec_next || g_ret_n > 8 || !R.has_rt) return;
    const p_set_rt p1_rt = R.rt;
    int p1_empty = !p1_rt.depth; for (int k = 0; k < p1_rt.n && k < 8; k++) if (p1_rt.color[k]) p1_empty = 0;
    if (p1_empty) return;
    if (!rph_pattern_ahead(&p1_rt)) return;
    if (draw_samples_rt(pr0)) return;
    static const tex_t *p1_att[9]; int np1_att = 0;
    static csh_rng p1_att_rng[9]; int np1_att_rng = 0;
    for (int k = 0; k < 9; k++) {
        const tex_t *t = k == 8 ? p1_rt.depth : (k < p1_rt.n ? p1_rt.color[k] : NULL);
        if (!t) continue;
        if (!t->mem || !t->L.size) return;
        p1_att[np1_att++] = t;
        if (!csh_add(p1_att_rng, &np1_att_rng, (uint64_t)t->mem, t->L.size)) return;
    }
    static csh_rng p1_rd[CSH_RN]; int np1_rd = 0, p1_pool_rd = 0;
    if (!csh_draw_reads(pr0, dw0, di0, p1_rd, &np1_rd, &p1_pool_rd) || p1_pool_rd) return;
    static typeof(S) Ssave, S_at_q, S_at_ct; memcpy(&Ssave, &S, sizeof S);
    typeof(R) Rsave = R, R_at_ct = R; int pso_dirty = g_pso_dirty, dss_dirty = g_dss_dirty, rc_save = g_rc_skip;
    int rc_cur = g_rc_skip, rc_at_ct = g_rc_skip, p1_draws = 1, p1_stop_why = 0, p1_stop_op = 0;
    op_cursor cur = {.p = g_exec_next}; for (int k = 0; k < g_ret_n; k++) cur.ret[cur.ret_n++] = g_ret[k];
    const uint8_t *q_start = NULL, *q_end = NULL, *pend_ct_q = NULL;
    for (int guard = 0; guard < 2048; guard++) {
        const uint8_t *q; op_hdr hq; const void *aq;
        if (!op_next(&cur, &q, &hq, &aq)) { p1_stop_why = 1; break; }
        if (cur.rest_i) { p1_stop_why = 2; p1_stop_op = (int)hq.op; break; }
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) { p1_stop_why = 3; break; }
            if (!rt_same(&p1_rt, r)) { q_start = pend_ct_q ? pend_ct_q : q; break; }
            continue;
        }
        if (hq.op == OP_BEGIN || hq.op == OP_FENCE_SYNC || hq.op == OP_SIGNAL_EVENT) continue;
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
                || (ct->tex->pool && nvn_sparse_pool(ct->tex->pool))) { p1_stop_why = 10; p1_stop_op = (int)hq.op; break; }
            int ov = 0; for (int k = 0; k < np1_att && !ov; k++) if (tex_storage_overlap(ct->tex, p1_att[k])) ov = 1;
            csh_rng ctr[1]; int nctr = 0;
            if (ov || !csh_add(ctr, &nctr, (uint64_t)ct->tex->mem, ct->tex->L.size)
                || csh_hit(ctr, nctr, p1_att_rng, np1_att_rng) || csh_hit(ctr, nctr, p1_rd, np1_rd)) { p1_stop_why = 11; p1_stop_op = (int)hq.op; break; }
            if (!pend_ct_q) { pend_ct_q = q; memcpy(&S_at_ct, &S, sizeof S); R_at_ct = R; rc_at_ct = rc_cur; }
            continue;
        }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            if (pend_ct_q) { p1_stop_why = 12; break; }
            p_draw tdw; p_draw_idx tdi;
            const p_draw *d = hq.op == OP_DRAW ? draw_rec(aq, hq.size, &tdw) : NULL;
            const p_draw_idx *x = hq.op == OP_DRAW_IDX ? draw_idx_rec(aq, hq.size, &tdi) : NULL;
            if (d && DM_IS_MESH_TASKS(d->prim)) { p1_stop_why = 4; break; }
            prog_resolve(); __unsafe_unretained NvProg *pr = S.prog ? prog_get(S.prog) : nil;
            if (!csh_draw_reads(pr, d, x, p1_rd, &np1_rd, &p1_pool_rd) || p1_pool_rd || draw_samples_rt(pr)) { p1_stop_why = 5; break; }
            if (++p1_draws > 128) { p1_stop_why = 6; break; }
            continue;
        }
        if (hq.op == OP_TF_STATE || hq.op == OP_TF_BIND) { p1_stop_why = 7; p1_stop_op = (int)hq.op; break; }
        if (state_op(hq.op, aq)) continue;
        p1_stop_why = 8; p1_stop_op = (int)hq.op; break;
    }
    if (!q_start) {
        if (p1_draws >= 10) PD("H %llu rp_hoist p1_stop=%d op=%d draws=%d", g_stat_pass + 1, p1_stop_why ? p1_stop_why : 9, p1_stop_op, p1_draws);
        memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty; g_dss_dirty = dss_dirty; state_restore_caches(); prog_resolve(); return;
    }
    if (pend_ct_q) { memcpy(&S_at_q, &S_at_ct, sizeof S); memcpy(&S, &S_at_ct, sizeof S); R = R_at_ct; }
    else memcpy(&S_at_q, &S, sizeof S);
    typeof(R) R_at_q = pend_ct_q ? R_at_ct : R; R_at_q.has_rt = 0; memset(&R_at_q.rt, 0, sizeof R_at_q.rt); memset(R_at_q.clear_c, 0, sizeof R_at_q.clear_c); R_at_q.clear_d = R_at_q.clear_s = 0;
    int rc_at_q = pend_ct_q ? rc_at_ct : rc_cur, q_passes = 0, q_draws = 0, q_stop_why = 0, q_stop_op = 0;
    static csh_rng q_rd[CSH_RN], q_wr[CSH_RN]; int nq_rd = 0, q_pool_rd = 0, nq_wr = 0;
    const uint8_t *seq = q_start;
    for (int guard = 0; guard < 1024; guard++) {
        op_hdr hq; memcpy(&hq, seq, sizeof hq);
        if (hq.size < 8 || hq.op == OP_END || hq.op == OP_JUMP || hq.op == OP_CALL) { q_stop_why = 1; q_stop_op = (int)hq.op; break; }
        const void *aq = seq + 8;
        if (hq.op == OP_SET_RT) {
            const p_set_rt *r = aq;
            int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
            if (empty) { q_stop_why = 2; break; }
            if (q_passes > 0 && rt_same(&p1_rt, r)) { q_end = seq; break; }
            if (++q_passes > 6 || !rph_rt_disjoint(r, p1_att, np1_att, p1_rd, np1_rd, q_wr, &nq_wr)) { q_stop_why = 3; break; }
            R.rt = *r; R.has_rt = 1; memset(R.clear_c, 0, sizeof R.clear_c); R.clear_d = R.clear_s = 0;
            seq += hq.size; continue;
        }
        if (hq.op == OP_CLEAR_TEX) {
            const p_clear_tex *ct = aq;
            if (!ct->tex || !ct->tex->mem || !ct->tex->L.size || ct->tex->d.target == NVN_TEXTURE_TARGET_3D
                || tex_from_storage(ct->tex) || gsb_target(ct->tex) || nvn_fmt_bc(ct->tex->d.format)
                || (ct->tex->pool && nvn_sparse_pool(ct->tex->pool))) { q_stop_why = 11; q_stop_op = (int)hq.op; break; }
            int ov = 0; for (int k = 0; k < np1_att && !ov; k++) if (tex_storage_overlap(ct->tex, p1_att[k])) ov = 1;
            csh_rng ctr[1]; int nctr = 0;
            if (ov || !csh_add(ctr, &nctr, (uint64_t)ct->tex->mem, ct->tex->L.size)
                || csh_hit(ctr, nctr, p1_att_rng, np1_att_rng) || csh_hit(ctr, nctr, p1_rd, np1_rd)
                || !csh_add(q_wr, &nq_wr, (uint64_t)ct->tex->mem, ct->tex->L.size)) { q_stop_why = 12; q_stop_op = (int)hq.op; break; }
            seq += hq.size; continue;
        }
        if (hq.op == OP_BARRIER) {
            uint32_t bits; memcpy(&bits, aq, 4);
            if (bits & ~(uint32_t)CSH_BAR) { q_stop_why = 4; q_stop_op = (int)bits; break; }
            seq += hq.size; continue;
        }
        if (hq.op == OP_BEGIN) { seq += hq.size; continue; }
        if (hq.op == OP_RENDER_COND) {
            const p_render_cond *rc = aq;
            if (rc->mode >= 2) rc_cur = (rc->mode == 3);
            else { uint64_t x = 0, y = 0; int known = rc_value(rc->addr, &x) & rc_value(rc->addr + 16, &y); rc_cur = known && (rc->mode ? x == y : x != y); }
            seq += hq.size; continue;
        }
        if (hq.op == OP_CLEAR_COLOR || hq.op == OP_CLEAR_DS) { seq += hq.size; continue; }
        if (hq.op == OP_DRAW || hq.op == OP_DRAW_IDX) {
            p_draw tdw; p_draw_idx tdi;
            const p_draw *d = hq.op == OP_DRAW ? draw_rec(aq, hq.size, &tdw) : NULL;
            const p_draw_idx *x = hq.op == OP_DRAW_IDX ? draw_idx_rec(aq, hq.size, &tdi) : NULL;
            if (d && DM_IS_MESH_TASKS(d->prim)) { q_stop_why = 5; break; }
            prog_resolve(); __unsafe_unretained NvProg *pr = S.prog ? prog_get(S.prog) : nil;
            if (!csh_draw_reads(pr, d, x, q_rd, &nq_rd, &q_pool_rd) || q_pool_rd) { q_stop_why = 6; break; }
            if (csh_hit(q_rd, nq_rd, p1_att_rng, np1_att_rng)) { q_stop_why = 7; break; }
            if (++q_draws > 64) { q_stop_why = 8; break; }
            seq += hq.size; continue;
        }
        if (hq.op == OP_TF_STATE || hq.op == OP_TF_BIND) { q_stop_why = 9; q_stop_op = (int)hq.op; break; }
        if (state_op(hq.op, aq)) { seq += hq.size; continue; }
        q_stop_why = 10; q_stop_op = (int)hq.op; break;
    }
    if (!q_end || !q_draws) {
        if (p1_draws >= 10) PD("H %llu rp_hoist q_stop=%d op=%d q_passes=%d q_draws=%d", g_stat_pass + 1, q_stop_why, q_stop_op, q_passes, q_draws);
        memcpy(&S, &Ssave, sizeof S); R = Rsave; g_pso_dirty = pso_dirty; g_dss_dirty = dss_dirty; state_restore_caches(); prog_resolve(); return;
    }
    const uint8_t *exec_cur_save = g_exec_cur, *exec_next_save = g_exec_next;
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
    g_rph_skip[g_rph_skip_n].lo = q_start; g_rph_skip[g_rph_skip_n].hi = q_end; g_rph_skip_n++;
    g_rph_hoisted += (uint64_t)q_passes;
    PD("H %llu rp_hoist moved %d passes (%d draws) ahead of the pass", g_stat_pass + 1, q_passes, q_draws);
    { static int once; if (!once++) MLOG("render passes hoisted ahead of an interrupting pass (DM_NVN_RP_HOIST): first case pass %llu, %d passes (%d draws)", g_stat_pass + 1, q_passes, q_draws); }
}
void mtl_geomesh_stats(uint64_t *n, uint64_t *wait, uint64_t *run_draws, uint64_t *runs, uint64_t ends[5]) { *n = g_geo_mesh_n; *wait = g_geo_mesh_wait; *run_draws = g_mrun_draws; *runs = g_mrun_runs; memcpy(ends, g_mrun_ends, sizeof g_mrun_ends); }
// Geometry draws the compute path drew since the last call, by reason, and the three pairs that drew most of them: "<n> draws; <reason> <n>, ...; most: <vertex>+<geometry> (<reason>) <n>, ..."
// → the draws (0: none, nothing written)
uint64_t mtl_geocomp_stats(char *out, size_t cap) {
    static uint64_t prev[GCP_N]; uint64_t total = 0; size_t o = 0; out[0] = 0;
    os_unfair_lock_lock(&g_gcp_lk);   // gcp_count runs on the encoding thread
    for (int w = 0; w < GCP_N; w++) total += g_gcp[w] - prev[w];
    if (!total) { g_gcp_npair = 0; os_unfair_lock_unlock(&g_gcp_lk); return 0; }
    o += (size_t)snprintf(out + o, o < cap ? cap - o : 0, "%llu draws;", (unsigned long long)total);
    int first = 1;
    for (int w = 0; w < GCP_N; w++) if (g_gcp[w] != prev[w]) { o += (size_t)snprintf(out + o, o < cap ? cap - o : 0, "%s %s %llu", first ? "" : ",", g_gcp_name[w], (unsigned long long)(g_gcp[w] - prev[w])); first = 0; prev[w] = g_gcp[w]; }
    o += (size_t)snprintf(out + o, o < cap ? cap - o : 0, "; most:");
    for (int k = 0; k < 3; k++) {
        int best = -1; for (int i = 0; i < g_gcp_npair; i++) if (g_gcp_pair[i].n && (best < 0 || g_gcp_pair[i].n > g_gcp_pair[best].n)) best = i;
        if (best < 0) break;
        o += (size_t)snprintf(out + o, o < cap ? cap - o : 0, "%s %s+%s (%s) %llu", k ? "," : "", g_gcp_pair[best].vs ? g_gcp_pair[best].vs->key : "-", g_gcp_pair[best].gs ? g_gcp_pair[best].gs->key : "-",
                              g_gcp_name[g_gcp_pair[best].why], (unsigned long long)g_gcp_pair[best].n);
        g_gcp_pair[best].n = 0;
    }
    g_gcp_npair = 0; os_unfair_lock_unlock(&g_gcp_lk);
    return total;
}
void mtl_geohoist_stats(uint64_t *moved, uint64_t *runs, uint64_t *stops) { *moved = g_geo_hoisted; *runs = g_geo_hoist_runs; memset(stops, 0, 6 * sizeof *stops); stops[3] = g_geo_dependency_splits; }
void mtl_cshoist_stats(uint64_t *moved, uint64_t *depth, uint64_t *stops) { *moved = g_csh_moved; *depth = g_csh_depth; for (int i = 0; i < 8; i++) stops[i] = g_csh_stop[i]; }
