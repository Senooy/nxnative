// A run of copies ends. Stamp its pages before any later operation checks
// cached texture data. The upload path decides whether to submit the prefix.
static void b2b_flush(void) {
    if (!g_b2b_n) return;
    for (int i = 0; i < g_b2b_n; i++) { nvn_dirty_gpu_written(g_b2b_lo[i], g_b2b_hi[i] - g_b2b_lo[i]); g_b2b_bytes += g_b2b_hi[i] - g_b2b_lo[i]; }
    if (++g_b2b_runs <= 3 || g_b2b_runs % 500 == 0) MLOG("buffer copy runs %llu: %llu prefixes submitted for dependent GPU uploads, %.1f MB stamped%s",
        (unsigned long long)g_b2b_runs, (unsigned long long)g_b2b_cuts, g_b2b_bytes / 1048576.0, g_b2b_over ? ", range list overflowed (merged)" : "");
    g_b2b_n = 0; g_b2b_over = 0;
    g_b2b_notes_pend = 1;   // notify bindless pool tables outside g_rmu at the next command boundary in mtl_exec
}
static inline int exec_has_pending(void) {
    return (g_unb | g_nlc | g_mrun.n | g_b2b_n | g_b2b_notes_pend | g_ndraw_copy) != 0;
}
// Canonical per-command pending-deferral drain in mtl_exec(): lands any deferred unbind,
// lazy clears, batched mesh run, copy-run page stamps, sparse/package notes, or mid-pass
// deferred copies that cannot cross op.
static void exec_drain_pending(uint32_t op, const void *a) {
    int sub_end = op == OP_END && g_ret_n;   // a sub-list's end returns to its caller
    if (g_unb) {
        int unb_skip = g_rc_skip && unb_skippable(op);
        if (!unb_keeps(op) && !unb_skip && !sub_end) { PD("M %llu unbound targets land before op %u", g_stat_pass, (unsigned)op); rp_flush(); if (op != OP_END) sub_cut(); }   // see g_unb
    }
    if (g_nlc && !lc_keeps(op) && !(op == OP_END && (g_ret_n || g_nrest))) lc_land();   // see lc_keeps (a sub-list's end returns to its caller)
    if (g_mrun.n && !geo_mesh_keeps(op) && !sub_end) geo_mesh_flush();   // see geo_mesh_keeps
    if (g_b2b_n && op != OP_COPY_B2B && !sub_end) b2b_flush();
    if (g_b2b_notes_pend && op != OP_COPY_B2B && !sub_end) { g_b2b_notes_pend = 0; treg_sparse_notes(); treg_sampled_pkg_notes(0); }
    if (g_ndraw_copy && op != OP_COPY_B2B && op != OP_DRAW_IDX) {
        int keep = draw_binding_op(op);
        if (op == OP_UPDATE_UB) { uint64_t range[2]; memcpy(range, a, sizeof range); keep = !draw_copy_hit(range[0], range[1], 1); }
        if (op == OP_BARRIER) { uint32_t bits; memcpy(&bits, a, 4); keep = !(bits & ~NVN_BARRIER_INVALIDATE_SHADER_BIT); }
        if (!keep) rp_end();
    }
}
static inline int queue_op_is_comp_only(uint32_t op, const void *a) {
    switch (op) {
        case OP_END: case OP_BEGIN: case OP_JUMP: case OP_CALL:
        case OP_SIGNAL_EVENT: case OP_REPORT_COUNTER: case OP_REPORT_VALUE:
        case OP_RENDER_COND: case OP_FENCE_SYNC: case OP_RESET_COUNTER:
        case OP_CLEAR_BUF: case OP_COPY_B2B: case OP_UPDATE_UB:
        case OP_COPY_B2T: case OP_COPY_T2B: case OP_COPY_T2T:
        case OP_CLEAR_TEX: case OP_COPY_STRIDE:
        case OP_BARRIER: case OP_DISPATCH:
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL:
            return 1;
        case OP_BIND_PROGRAM: return ((const p_bind_program *)a)->stages == 0x20;
        case OP_BIND_UBO_SMALL: return ((const p_bind_ubo_small *)a)->stage == 5;
        case OP_BIND_UBO: case OP_BIND_SSBO: return ((const p_bind_buf *)a)->stage == 5;
        case OP_BIND_TEX1: return ((const p_bind_tex1 *)a)->stage == 5;
        case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: return ((const p_bind_handles *)a)->stage == 5;
        case OP_PUSH_CONST: return ((const p_push_const *)a)->compute != 0;
        default: return 0;
    }
}
// A secondary queue initially owns only compute and shared bindings. A
// straight-line compute or upload list has no render pass to plan. Keep the
// graphics owner's state warm and let normal replay handle its barriers.
// Calls and jumps take the full path, including graphics restoration.
static int queue_list_compute_only(const uint8_t *p) {
    while (p) {
        op_hdr h;
        memcpy(&h, p, sizeof h);
        if (h.op == OP_END) return 1;
        if (h.size < sizeof h || h.op == OP_JUMP || h.op == OP_CALL
            || !queue_op_is_comp_only(h.op, p + 8)) return 0;
        p += h.size;
    }
    return 0;
}
// Consume a run of bindings inside a planned multi-draw pass. All
// draw_binding_op setters preserve the pending unbind, lazy clears and
// deferred draw copies. They use the normal state_op setters, including
// their dirty generations. Calls, jumps, redirects, copies, hoist ranges
// and actual draws always go back through the full replay loop.
static inline const uint8_t *srg_replay_bindings(const uint8_t *p) {
    if (g_srg_cur_pass_node < 0 || !g_srg.valid || g_rph_in || g_rph_skip_n || g_rph_active_end
        || g_rph_stop || g_b2b_n || g_b2b_notes_pend || (g_active_queue && g_gfx_owner != g_active_queue)) return p;
    const nvn_rg_node_t *nd = &g_srg.nodes[g_srg_cur_pass_node];
    if (nd->draw_count < 2) return p;
    while (p && p != nd->end_op) {
        op_hdr h; memcpy(&h, p, sizeof h);
        if (!draw_binding_op(h.op) || h.size < sizeof h || (g_mrun.n && !geo_mesh_keeps(h.op))) break;
        g_exec_cur = p;
        if (h.op == OP_DEPTH_BOUNDS) g_dbnd_ops++;
        // The small setters dominate long binding runs. Use the same
        // inline setters as the main interpreter without dispatching twice.
        switch (g_replay_fast ? h.op : OP_END) {
            case OP_BIND_UBO_SMALL: state_bind_ubo_small(p + 8); break;
            case OP_BIND_UBO: state_bind_ubo(p + 8); break;
            case OP_BIND_TEX1: state_bind_tex1(p + 8); break;
            case OP_BIND_VBUF1: state_bind_vbuf1(p + 8); break;
            case OP_SCISSOR: state_scissor(p + 8); break;
            default: if (!state_op(h.op, p + 8)) return p;
        }
        p += h.size;
    }
    return p;
}
// Only one replay owns the graph and report table. Keep the async
// region strictly inside graph construction, after queue activation and
// before the very first replayed command, including graph fallback paths.
static void replay_ingest(const uint8_t *p, const nvn_exec_info *info) {
    if (!info || info->count < 128 || !g_rc_reports.n || !rec_on() || g_classic || !srg_on()) {
        srg_ingest_submission(p);
        return;
    }
    static dispatch_group_t group;
    if (!group) group = dispatch_group_create();
    dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        rc_predecode(info);
    });
    @try {
        srg_ingest_submission(p);
    } @finally {
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }
    g_rc_nlook = info->count;
    g_rc_ilook = 0;
    g_rc_batches++;
}

static void mtl_exec_impl(const uint8_t *p, const nvn_exec_info *info);
void mtl_exec(const uint8_t *p) { mtl_exec_impl(p, NULL); }

// Only the queue producer can prove a command list has no jumps or
// calls and bound its indirect suffix. Direct users and captures keep
// the ordinary lookahead, as do redirected commands outside the list.
void mtl_exec_flat(const uint8_t *bytes, size_t length, const nvn_exec_info *info) {
    if (g_replay_fast && info->indirect_end < length) {
        g_direct_begin = (uintptr_t)(bytes + info->indirect_end);
        g_direct_end = (uintptr_t)(bytes + length);
    }
    mtl_exec_impl(bytes, g_replay_fast ? info : NULL);
    g_rc_ilook = g_rc_nlook = 0;
    g_direct_begin = g_direct_end = 0;
}
static void mtl_exec_impl(const uint8_t *p, const nvn_exec_info *info) {
    g_in_exec++;
    g_tess_nrun = 0;
    if (!g_state_inited) state_reset();
    if (__builtin_expect(g_in_exec == 1 && !g_rph_in && !g_rph_active_end && !g_rph_skip_n, 1)) {
        // Activation initially swaps only compute fields. The graph reads
        // graphics bindings and attachments before the first replayed op.
        if (g_active_queue && g_gfx_owner != g_active_queue && !g_classic && srg_on()) {
            uint64_t started = commit_now();
            if (queue_list_compute_only(p)) {
                srg_reset_sub();
                g_srg_alias_dirty = 1;
                g_srg_stats.compute_only++;
                g_srg_stats.submissions++;
                g_srg_stats.build_ns += commit_now() - started;
            } else {
                g_srg_stats.build_ns += commit_now() - started;
                queue_take_gfx_slow();
                replay_ingest(p, info);
            }
        } else replay_ingest(p, info);
    }
    static int dump_all = -1; if (dump_all < 0) dump_all = getenv("DM_NVN_PASSDUMP_ALL") != NULL;
    int trace = dump_all && passdump();   // Normal mode does not check the frame range per operation; the full command position is only used for the designated diagnostic frames
    int ap = allocprof_level();
    for (;;) {
        if (__builtin_expect(g_rph_stop != NULL && p == g_rph_stop, 0)) { g_exec_cur = NULL; g_in_exec--; return; }
        op_hdr h; memcpy(&h, p, sizeof h);
        if (__builtin_expect(g_rph_skip_n != 0 || g_rph_active_end != NULL, 0)) {
            if (!g_rph_active_end && g_rph_skip_n && p == g_rph_skip[0].lo) {
                g_rph_active_end = g_rph_skip[0].hi;
                if (--g_rph_skip_n > 0) memmove(&g_rph_skip[0], &g_rph_skip[1], (size_t)g_rph_skip_n * sizeof g_rph_skip[0]);
            }
            if (g_rph_active_end) {
                if (p == g_rph_active_end) {
                    g_rph_active_end = NULL;
                } else if (!draw_binding_op(h.op) && h.op != OP_SET_TEX_POOL && h.op != OP_SET_SAMP_POOL && h.op != OP_RENDER_COND && h.op != OP_BEGIN) {
                    p += h.size; continue;
                }
            }
        }
        g_exec_cur = p;
        if (__builtin_expect(trace, 0)) PD("o cmd=%p pass=%llu op=%u size=%u", p, g_stat_pass, (unsigned)h.op, (unsigned)h.size);
        // Diagnostic DM_NVN_ALLOCPROF=1: growth of the GPU allocated size is charged to the previous operation's type (rough: allocations on other threads are counted too); the memory report line appends the top 4
        if (__builtin_expect(ap, 0)) {
            if (ap == 2) { static int prev = -1; id<MTL4CommandAllocator> ca = g_alloc4[g_alloc_cur]; uint64_t now = ca ? ca.allocatedSize : 0; if (prev >= 0 && prev < 64 && now > g_cm_last) g_cm_op[prev] += now - g_cm_last; g_cm_last = now; prev = (int)h.op; if (h.op < 64) g_cm_opn[h.op]++; }
            { static uint64_t last; static int prev = -1; uint64_t now = g_dev.currentAllocatedSize; if (prev >= 0 && prev < 64 && now > last) g_ap_bytes[prev] += now - last; last = now; prev = h.op; }
        }
        const void *a = p + 8;
        if (__builtin_expect(g_active_queue && g_gfx_owner != g_active_queue && !queue_op_is_comp_only(h.op, a), 0))
            queue_take_gfx_slow();
        if (__builtin_expect(exec_has_pending(), 0)) exec_drain_pending(h.op, a);
        switch (h.op) {
            case OP_END: g_exec_cur = NULL;
                if (!g_rph_in && !g_ret_n) rph_reset_sub();
                g_in_exec--;
                return;   // An end-of-pass triggered outside a list (present / CPU readback etc.) must not scan expired command memory: a null start point means store everything
            case OP_BEGIN: break;
            case OP_JUMP: { const uint8_t *t; memcpy(&t, a, 8); p = t; continue; }
            case OP_CALL: { uint64_t t; memcpy(&t, a, 8);
                if (g_ret_n < 16) g_ret[g_ret_n] = p + h.size; g_ret_n++;   // Return stack for lookahead: after a sub-list ends, continue looking at the caller
                mtl_exec((const uint8_t *)t); g_ret_n--; break; }
            case OP_SIGNAL_EVENT: { volatile uint32_t *val; uint32_t m, v; memcpy(&val, a, 8); memcpy(&m, (const uint8_t *)a + 8, 4); memcpy(&v, (const uint8_t *)a + 12, 4);
                PD("Y signal_event cmd=%p dst=%p mode=%u value=%u", p, val, m, v); mtl_sub_event(val, m, v); break; }
            case OP_REPORT_COUNTER: { uint64_t t, ad; memcpy(&t, a, 8); memcpy(&ad, (const uint8_t *)a + 8, 8);
                uint32_t vis_hint = (uint32_t)(t >> 62); t &= ~(3ull << 62); g_cnt_report[t & 31]++;
                PD("Q report type=%llu cmd=%p dst=%#llx", (unsigned long long)t, p, (unsigned long long)ad);
                rc_note(ad, t == 0 || t == 0x10 ? 1 : t == NVN_COUNTER_TYPE_SAMPLES_PASSED ? 2 : 3);
                if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) {
                    if (!g_vis_on) {   // a report with no reset before it: the counter runs from the queue's creation, so counting starts here (Occlusion queries)
                        g_vis_on = 1; g_vis_counting = 1; MLOG("occlusion queries: samples passed reported with no ResetCounter before it: counting from this report");
                        if (g_enc && !g_rp.has_vis) { PD("M %llu occlusion query counting starts at a report: render pass split here", g_stat_pass); rp_end(); } }
                    nvn_shadow_arm(ad, 16); hw_note(ad); vis_post(VIS_REPORT, ad);
                    if (vis_hint) g_vis_need = vis_hint == 2; else vis_need_scan(p + h.size); }   // written at completion, as a counter report
                else mtl_sub_counter(ad, (uint32_t)t);
                break; }
            case OP_REPORT_VALUE: { const p_report_value *rv = a;
                PD("Q report_value value=%u cmd=%p dst=%#llx", rv->value, p, (unsigned long long)rv->addr);
                rc_note_val(rv->addr, 1, (uint64_t)rv->value);
                mtl_sub_report_value(rv->addr, rv->value);
                break; }
            case OP_RENDER_COND: { const p_render_cond *rc = a;   // SetRenderEnable / SetRenderEnableConditional (hle_nvn.c)
                if (rc->mode >= 2) { g_rc_skip = rc->mode == 3; PD("E %llu render enable %d", g_stat_pass, rc->mode == 2); }
                else { uint64_t x = 0, y = 0; int known = rc_value_at(rc->addr, &x, rc_hint(rc->addr));
                    known &= rc_value_at(rc->addr + 16, &y, rc_hint(rc->addr + 16));
                    g_rc_skip = known && (rc->mode ? x == y : x != y);
                    PD("E %llu conditional render %s addr=%#llx values %llu / %llu%s%s", g_stat_pass, rc->mode ? "draw if not equal" : "draw if equal", (unsigned long long)rc->addr, (unsigned long long)x, (unsigned long long)y, known ? "" : " (unknown, drawn)", g_rc_skip ? " → not drawn" : ""); }
                break; }
            case OP_FENCE_SYNC: { sync_t *s; memcpy(&s, a, 8); s->fence = g_fence + 1; s->fenced = 1;   // the fence value this submission (segment) commits with
                PD("Y fence_sync cmd=%p sync=%p fence=%llu", p, (void *)s, (unsigned long long)s->fence); break; }
            case OP_RESET_COUNTER: { uint64_t t; memcpy(&t, a, 8);
                uint32_t vis_hint = (uint32_t)(t >> 62); t &= ~(3ull << 62); g_cnt_reset[t & 31]++; PD("Q reset type=%llu cmd=%p", (unsigned long long)t, p);
                if (t == NVN_COUNTER_TYPE_SAMPLES_PASSED) {
                    g_vis_on = 1; g_vis_counting = 1; vis_clear(); post((post_op){3, NULL, VIS_ZERO, 0, 0, (uint32_t)t, NULL});
                    if (vis_hint) g_vis_need = vis_hint == 2; else vis_need_scan(p + h.size);
                    // The first reset can come inside a render pass that was begun without a visibility buffer (Octopath Traveler 0: Unreal's occlusion queries, once at boot): split the pass
                    // here, so the continuation is begun with the buffer and its samples are counted (they used not to be: RED "occlusion query counting began in a pass without a visibility buffer")
                    if (g_enc && !g_rp.has_vis) { PD("M %llu occlusion query counting starts: render pass split here", g_stat_pass); rp_end(); } }
                break; }
            case OP_CLEAR_BUF: { const p_clear_buf *cb = a; mtl_sub_fill(cb->addr, cb->size, cb->value); break; }
            case OP_COPY_B2B: { uint64_t s_, d, n; memcpy(&s_, a, 8); memcpy(&d, (const uint8_t *)a + 8, 8); memcpy(&n, (const uint8_t *)a + 16, 8);
                PD("Y copy_b2b cmd=%p src=%#llx dst=%#llx bytes=%llu", p, (unsigned long long)s_, (unsigned long long)d, (unsigned long long)n);
                as_note_b2b(s_, d, n); sub_copy(s_, d, n, 1); break; }
            case OP_UPDATE_UB: { uint64_t d, n; memcpy(&d, a, 8); memcpy(&n, (const uint8_t *)a + 8, 8);
                mdx_note_update(p, d, n);   // invalidates cached mdx_mask copies if this update writes a record or count (or hits the lookahead stop)
                PD("Y update_ub cmd=%p src=%#llx dst=%#llx bytes=%llu f=%g,%g,%g,%g", p, (unsigned long long)((const uint8_t *)a + 16), (unsigned long long)d, (unsigned long long)n,
                   n >= 4 ? ((const float *)((const uint8_t *)a + 16))[0] : 0.f, n >= 8 ? ((const float *)((const uint8_t *)a + 16))[1] : 0.f, n >= 12 ? ((const float *)((const uint8_t *)a + 16))[2] : 0.f, n >= 16 ? ((const float *)((const uint8_t *)a + 16))[3] : 0.f); mtl_sub_update((const uint8_t *)a + 16, d, n); break; }
            case OP_SET_RT: {
                const p_set_rt *r = a; g_setrt_n++; g_split_resume = 0;   // a split's resume is for its own pass only
                int pend = R.clear_d || R.clear_s; for (int i = 0; i < 8; i++) pend |= R.clear_c[i];
                int empty = !r->depth; for (int k = 0; k < r->n && k < 8; k++) if (r->color[k]) empty = 0;
                PD("M %llu set_rt n=%d depth=%d empty=%d enc=%d", g_stat_pass, r->n, !!r->depth, empty, !!g_enc);
                if (empty && g_enc && g_rp.mode != 1 && !g_rp.dual_c0 && !pend && R.has_rt && rtc_on() && unb_on()) { g_unb = 1; g_unb_rt = *r; g_fb_tiled_bar = 0;
                    if (!g_unb_n++) MLOG("deferred unbind: first case pass %llu", g_stat_pass); break; }
                if (g_unb) g_unb = 0;   // targets again: compared with the open pass's below
                // Do not continue a render pass opened only for a clear; one with fewer depth / stencil attachments can be continued (check the planes before drawing)
                if (g_enc && R.has_rt && !empty) {
                    const p_set_rt *cur_rt = g_rp.rt_sub ? &g_rp.rt_super : &R.rt;
                    int same = rt_same(cur_rt, r), can_continue = g_rp.mode != 1 && !g_rp.dual_c0 && !pend && rtc_on();
                    if (same && can_continue) {
                        int depth_changed = !R.rt.depth != !r->depth;
                        if (g_rp.rt_sub) { g_rp.rt_sub = 0; g_rp.rt_merged = 1; PD("M %llu the pass's own targets again", g_stat_pass); }
                        else { g_rp.rt_merged = 1; if (!g_rt_merge_n++) MLOG("same-target continuation: first case pass %llu", g_stat_pass); PD("M %llu same-target continuation pass", g_stat_pass); }
                        R.rt = *r;
                        if (depth_changed) g_dss_dirty = 1;
                        break;
                    }
                    if (!same && can_continue && (rtsub_on() || rt_sub_depth_on()) && !g_rp.sm_pass && !g_rp.fsp_pass && !g_nbcrt && !g_pass.dup_omit && rt_prefix(cur_rt, r)) {
                        int depth_changed = !R.rt.depth != !r->depth;
                        if (!g_rp.rt_sub) g_rp.rt_super = R.rt;
                        g_rp.rt_sub = 1; g_rp.rt_sub_ever = 1; g_rp.rt_merged = 1; R.rt = *r; g_rt_sub_n++;
                        if (depth_changed) g_dss_dirty = 1;
                        if (g_rt_sub_n == 1) MLOG("leading-target continuation: the game's targets are the first %d of the open pass's; it goes on (first case pass %llu)", rt_ncolor(r), g_stat_pass);
                        PD("M %llu leading-target continuation: the first %d targets of the pass", g_stat_pass, rt_ncolor(r)); break;
                    }
                    if (!same && can_continue) { static int nd; if (nd++ < 8) MLOG("same-target continuation refused (%s) pass %llu", g_rt_diff ?: "?", g_stat_pass); PD("M %llu new targets (%s)", g_stat_pass, g_rt_diff ?: "?"); }
                    if (same) { static int nw; if (nw++ < 8) MLOG("same targets, no continuation: enc_mode=%d pend=%d rtc=%d pass %llu", g_rp.mode, pend, rtc_on(), g_stat_pass); }
                }
                if (g_enc && g_rp.sm_pass && !pend && !(g_game_barrier & ~(int)(g_rp.sm_safe_bar ? SM_BAR : 0))) { int sl;   // another layer of the slice-merged pass's level (sm_scan planned it)
                    if (sm_rt_slice(&R.rt, r, &sl) && sl >= g_rp.sm_lo && sl <= g_rp.sm_hi) { R.rt = *r; g_rp.sm_cur = sl; g_sm_ncont++; g_fb_tiled_bar = 0;
                        { void td_note_layer(id<MTLTexture>, uint64_t, NSUInteger, NSUInteger);
                          for (int k = 0; k < r->n && k < 8 && r->color[k]; k++)
                              td_note_layer(tex_mtl_replay(r->color[k]), r->color[k]->serial, r->cview[k].set_levels ? r->cview[k].base_level : 0, (NSUInteger)sl); }
                        PD("M %llu slice-merged pass goes on in layer %d", g_stat_pass, sl); break; } }
                if (pend && !g_enc && g_cb && lc_on()) lc_push(); else if (!empty && g_enc && g_rp.mode != 1 && !g_rp.dual_c0 && !g_rp.sm_pass && !g_rp.fsp_pass && !pend && R.has_rt && rtc_on() && unb_on()) { g_unb = 1; g_unb_rt = *r; g_fb_tiled_bar = 0; break; } else rp_flush();   // clears with no draw wait for the next pass that attaches their targets (lc_push); non-empty target switches wait until a non-skipped draw or clear uses them
                g_fb_tiled_bar = 0; sub_cut(); R.rt = *r; R.has_rt = 1; R.dup_prefer = 0;
                memset(R.discard_c, 0, sizeof R.discard_c); R.discard_d = R.discard_s = 0; break;
            }
            case OP_CLEAR_COLOR: {
                const p_clear_color *c = a;
                if (g_rc_skip) { PD("c %llu color clear skipped by conditional rendering slot%d", g_stat_pass, c->index); break; }
                g_fb_tiled_bar = 0;
                // A scissored clear to 0 outside a pass with all channels (SMBW clears pyramid levels as sub-rectangles of 480×272 and other targets): copy from the zero buffer into the scissor rectangle in the replay stream
                if (!g_enc && c->mask == 0xf && !c->rgba[0] && !c->rgba[1] && !c->rgba[2] && !c->rgba[3] && R.has_sc && c->index >= 0 && c->index < R.rt.n && R.rt.color[c->index]
                    && !scissor_full(R.rt.color[c->index], &R.rt.cview[c->index], R.rt.has_cview[c->index]) && clear_rect_zero(c->index)) break;
                if (g_rp.rt_merged || g_rp.sm_pass || g_rp.fsp_pass || (g_rp.dual_c0 && c->index >= 1) || (g_enc && c->index >= 0 && c->index < 8 && (g_enc_unwritten_c >> c->index & 1))) rp_end();   // A clear arrived in a continued, color-0-only, or unwritten-color render pass: end it here, and the clear is attached to the start of the next render pass as usual
                if (c->index < 0 || c->index >= R.rt.n || !R.rt.color[c->index]) { RED_ONCE(5, "color clear target %d invalid", c->index); break; }
                if (g_enc || c->mask != 0xf || !scissor_full(R.rt.color[c->index], &R.rt.cview[c->index], R.rt.has_cview[c->index])) {
                    // Inside a pass, with a partial mask or a partial scissor: drawn as a triangle (clear_color_tri)
                    static uint64_t n; static int clog = -1; if (clog < 0) clog = getenv("DM_NVN_CLEARLOG") != NULL; if (clog && n++ < 40) MLOG("color clear drawn as a triangle frame %llu pass %llu target %d ser=%llu %ux%u mid=%d mask=%#x scissor=%d,%d,%d,%d color=%g,%g,%g,%g", (unsigned long long)atomic_load(&g_cur_frame), g_stat_pass, c->index,
                        (unsigned long long)R.rt.color[c->index]->serial, R.rt.color[c->index]->d.width, R.rt.color[c->index]->d.height, g_enc != nil, c->mask, R.sc.x, R.sc.y, R.sc.w, R.sc.h, c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]);
                    clear_color_tri(c); break; }
                fb_snap_invalidate(R.rt.color[c->index]->serial);
                R.clear_c[c->index] = 1; R.clear_c_bar[c->index] = g_fb_bar + 1; R.cc[c->index] = MTLClearColorMake(c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3]); R.discard_c[c->index] = 0;
                PD("c %llu color clear recorded slot%d ser=%llu mask=%#x scissor=%d:%d,%d,%d,%d", g_stat_pass, c->index, (unsigned long long)R.rt.color[c->index]->serial, c->mask, R.has_sc, R.sc.x, R.sc.y, R.sc.w, R.sc.h);
                break;
            }
            case OP_CLEAR_DS: {
                const p_clear_ds *c = a;
                if (g_rc_skip) { PD("c %llu depth-stencil clear skipped by conditional rendering", g_stat_pass); break; }
                g_fb_tiled_bar = 0;
                if (g_rp.rt_merged || g_rp.sm_pass || g_rp.fsp_pass || (g_enc && g_enc_unused_d)) rp_end();
                // A load-action clear covers the whole attachment and every stencil bit. A clear whose scissor does not cover the depth target, or whose stencil mask is partial, is drawn as a triangle
                // (clear_ds_tri), in or before a pass: before the first draw and for a partial stencil mask in a pass it used to clear the whole target (PR #108)
                unsigned sm = (unsigned)c->stencil_mask & 0xff;
                // A partial stencil mask with no pass open and a depth clear over the whole target: only the stencil needs the triangle, and the depth half is the pass's load action, so
                // the depth plane is not loaded only to be cleared (Donkey Kong Bananza: 22.8 MB of depth and stencil loaded a frame for a stencil mask of 1, 4.6 MB this way)
                if (R.rt.depth && !g_enc && c->depth_mask && sm && sm != 0xff && scissor_full(R.rt.depth, &R.rt.dview, R.rt.has_dview)) {
                    fb_snap_invalidate(R.rt.depth->serial);
                    R.clear_d = 1; R.cd = c->depth; p_clear_ds s = *c; s.depth_mask = 0; clear_ds_tri(&s); break;
                }
                if (R.rt.depth && (!scissor_full(R.rt.depth, &R.rt.dview, R.rt.has_dview) || (sm && sm != 0xff))) { clear_ds_tri(c); break; }
                // A full clear in the middle of a pass: end the pass and attach the clear to the start of the next one (color attachments load as usual, as a continued pass does above when a clear arrives).
                // It used to be skipped, and later draws depth-tested against stale depth
                if (g_enc) {
                    { static int once; if (!once++) MLOG("mid-pass depth-stencil clear: ending this pass; the clear moves to the start of the next pass (first case pass %llu)", g_stat_pass); }
                    rp_end();
                }
                if (R.rt.depth && (c->depth_mask || c->stencil_mask)) fb_snap_invalidate(R.rt.depth->serial);
                if (c->depth_mask) { R.clear_d = 1; R.cd = c->depth; R.discard_d = 0; }
                if (c->stencil_mask) { R.clear_s = 1; R.cs = (uint32_t)c->stencil; R.discard_s = 0; }
                PD("c %llu depth-stencil clear recorded ser=%llu depth=%g depth_mask=%d stencil=%d stencil_mask=%#x", g_stat_pass, R.rt.depth ? (unsigned long long)R.rt.depth->serial : 0ull, c->depth, c->depth_mask, c->stencil, c->stencil_mask);
                break;
            }
            case OP_DISCARD_COLOR: {
                const p_discard_color *c = a;
                if (!discard_on() || c->index < 0 || c->index >= R.rt.n || !R.rt.color[c->index]) break;
                g_discard_ops++;
                if (g_enc) {
                    if (!g_rp.sm_pass && !g_rp.fsp_pass && !(g_rp.dual_c0 && c->index >= 1))
                        for (int k = 0; k < g_nsd; k++) if (g_sd[k].depth == 0 && g_sd[k].idx == c->index) { g_sd[k].discarded = 1; g_sd_pend |= (1u << c->index) | (1u << 10); }
                } else {
                    if (g_nlc) lc_land_tex(R.rt.color[c->index]);
                    R.clear_c[c->index] = 0; R.clear_c_bar[c->index] = 0; R.discard_c[c->index] = 1;
                }
                break;
            }
            case OP_DISCARD_DS: {
                if (!discard_on() || !R.rt.depth) break;
                g_discard_ops++;
                if (g_enc) {
                    if (!g_rp.sm_pass && !g_rp.fsp_pass)
                        for (int k = 0; k < g_nsd; k++) if (g_sd[k].depth == 1 || g_sd[k].depth == 2) { g_sd[k].discarded = 1; g_sd_pend |= (1u << 8) | (1u << 9) | (1u << 10); }
                } else {
                    if (g_nlc) lc_land_tex(R.rt.depth);
                    R.clear_d = 0; R.clear_s = 0; R.discard_d = 1; R.discard_s = 1;
                }
                break;
            }
            case OP_MULTI_DRAW:
                g_exec_cur = p; g_exec_next = p + h.size;
                if (!g_rc_skip) draw_multi(a);
                g_exec_next = NULL;
                break;
            case OP_DRAW: { if (g_rc_skip) break; if (g_fsm_ntaken && fsm_take(p)) { PD("L %llu face-split draw already drawn in an earlier pass (DM_NVN_FACE_MERGE)", g_stat_pass); break; }
                p_draw t; g_exec_cur = p; g_exec_next = p + h.size; const p_draw *dw = draw_rec(a, h.size, &t); cp_stamp cs = cp_begin(); if (__builtin_expect(DM_IS_MESH_TASKS(dw->prim), 0)) { unwritten_c_guard(S.prog ? PROG_GET(S.prog) : nil); mesh_tasks_draw(dw); } else draw_(dw, NULL); cp_end(5, cs); g_exec_next = NULL; break; }   // Lookahead start point
            case OP_DRAW_IDX: { if (g_rc_skip) break; if (g_fsm_ntaken && fsm_take(p)) { PD("L %llu face-split draw already drawn in an earlier pass (DM_NVN_FACE_MERGE)", g_stat_pass); break; }
                p_draw_idx t; g_exec_cur = p; g_exec_next = p + h.size; cp_stamp cs = cp_begin();
                const p_draw_idx *di = draw_idx_rec(a, h.size, &t);
                if (g_ndraw_copy) draw_copy_indexed(di); else draw_(NULL, di);
                g_rp.draw_copy_ib = g_enc ? di->ibuf : 0;
                cp_end(5, cs); g_exec_next = NULL; break; }
            // Do not mark dirty if the state did not change (the game often re-sends the same program / state block / vertex format before each draw; the dirty flag only decides whether to re-fetch the pipeline / depth-stencil object, and equal values mean the same object)
            case OP_BIND_PROGRAM: { state_bind_program(a);
                if (__builtin_expect(passdump(), 0)) { const p_bind_program *b = a; NvProg *pr = S.prog ? prog_get(S.prog) : nil;
                    PD("Y bind_program cmd=%p program=%p stages=%#x vs=%s fs=%s gs=%s",p,(void *)b->prog,b->stages,
                       pr && pr->sh[0] ? pr->sh[0]->key : "-", pr && pr->sh[1] ? pr->sh[1]->key : "-",pr && pr->sh[2] ? pr->sh[2]->key : "-"); }
                break; }
            case OP_SCISSOR: state_scissor(a); break;
            case OP_BIND_STATE: state_bind_state(a); break;
            case OP_BIND_VATTR: state_bind_vattr(a); break;
            case OP_BIND_VSTREAM: state_bind_vstream(a); break;
            case OP_BIND_VBUF1: state_bind_vbuf1(a); break;
            case OP_BIND_UBO_SMALL: state_bind_ubo_small(a); break;
            case OP_BIND_UBO: state_bind_ubo(a); break;
            case OP_BIND_SSBO: state_bind_ssbo(a); break;
            case OP_BIND_TEX1: state_bind_tex1(a); break;
            case OP_BIND_VBUF: case OP_BIND_TEX: case OP_BIND_SAMP: case OP_BIND_IMG: case OP_STENCIL:
            case OP_POLY_OFFSET: case OP_DEPTH_RANGE: case OP_DEPTH_CLAMP: case OP_DEPTH_BOUNDS: case OP_PATCH_SIZE: case OP_LINE_WIDTH: case OP_VP_SWIZZLE: case OP_BLEND_COLOR: case OP_ALPHA_REF: case OP_PUSH_CONST: case OP_COPY_STRIDE:
                if (h.op == OP_DEPTH_BOUNDS) g_dbnd_ops++;
                state_op(h.op, a); break;
            // PASSDUMP O lines: the viewports the game sets, with the pass they fall in (one set before its pass opens takes that pass's number, as the P lines do). The D line
            // prints the one a draw used, so a viewport the pass set is told from one carried over. Printed here, not in state_op: look-ahead scans replay state_op too
            case OP_VIEWPORTS: { const p_viewports *b = a; state_op(h.op, a);
                if (passdump()) { unsigned long long pn = g_enc ? g_stat_pass : g_stat_pass + 1; PD("O %llu set_viewports first=%d n=%d", pn, b->first, b->n);
                    for (int i = 0; i < b->n && i < 4; i++) PD("O %llu   vp[%d] = %.0f,%.0f,%.0f,%.0f", pn, b->first + i, b->v[i][0], b->v[i][1], b->v[i][2], b->v[i][3]); }
                break; }
            case OP_TF_BIND: { const p_tf_bind *b = a; PD("Y tf bind %d addr=%#llx size=%llu", b->index, (unsigned long long)b->addr, (unsigned long long)b->size); state_op(h.op, a); break; }
            case OP_TF_STATE: { const p_tf_state *b = a; static const char *const w[4] = {"begin", "end", "pause", "resume"}; PD("Y tf %s ctl=%#llx", w[b->what & 3], (unsigned long long)b->ctl);
                state_op(h.op, a); tf_state_gpu(b); break; }
            case OP_PRIM_RESTART: state_op(h.op, a); break;
            case OP_RAST_DISCARD: PD("Y rasterizer discard %d", ((const p_rast_discard *)a)->on); state_op(h.op, a); break;
            case OP_COPY_B2T: g_fb_tiled_bar = 0; copy_b2t(a, h.size); break;
            case OP_COPY_T2B: g_fb_tiled_bar = 0; copy_t2b(a, h.size); break;
            case OP_COPY_T2T: {
                g_fb_tiled_bar = 0;
                const uint8_t *next = copy_t2t_mip_batch(p);
                if (next != p) { p = next; continue; }
                copy_t2t(a);
                break; }
            case OP_DRAW_TEX: g_fb_tiled_bar = 0; draw_tex(a); break;
            case OP_CLEAR_TEX: {
                g_fb_tiled_bar = 0;
                const uint8_t *next = clear_tex_batch(p);
                if (next != p) { p = next; continue; }
                clear_tex(a);
                break; }
            case OP_DLSS: g_fb_tiled_bar = 0; dlss_eval(a); break;
            case OP_AS_BUILD: as_exec_build(a); break;
            case OP_AS_COPY: as_exec_copy(a); break;
            case OP_BIND_AS: as_exec_bind(a); break;
            case OP_RT_DISPATCH: g_fb_tiled_bar = 0; if (__builtin_expect(g_nvrs_live != 0, 0)) vrs_resolve_all(); dispatch_rays(a); break;
            case OP_DISPATCH: if (g_csh_n && csh_take(p)) { PD("H %llu dispatch already run ahead of the pass", g_stat_pass); break; }
                g_fb_tiled_bar = 0; dispatch(a); break;
            case OP_BARRIER: { int32_t bits; memcpy(&bits, a, 4);   // ordered at the next draw pass (barrier_game); inside a pass with shader writes, the pass ends first (swrite_note); in one without, before its next write (prog_swrites)
                int order = g_enc && (bits & (NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT));
                int split = g_enc && g_pass_swrite && (order || (bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT));
                // The pass's writes all came from vertex stages (Monolith's skinning draws, one per character, each writing the bone matrices of one shared buffer, then the barrier
                // before the next one): a barrier inside the pass from the vertex stage to the vertex and fragment stages orders them for every later draw and orders the earlier draws'
                // vertex reads before a later write. It cannot order fragments back to vertices or indirect draw argument fetch, so ORDER_INDIRECT_DATA or a fragment barrier after draws
                // that read memory in later stages (order_note) still ends the pass. DM_NVN_VBAR_PASS=0 ends the pass, as before; ab alternates with DM_AB
                int vbar_keep = split && g_pass_swst == 1 && !(bits & NVN_BARRIER_ORDER_INDIRECT_DATA_BIT)
                    && !((bits & (NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT)) && g_rp.late_res)
                    && !g_rp.sm_pass && !g_rp.fsp_pass && !(g_rp.vdraws & 2) && vbar_pass_on();
                PD("I %llu barrier bits %#x%s", g_stat_pass, bits, vbar_keep ? " (render pass open; vertex barrier keeps the pass)" : split ? ": ends the pass (shader writes)" : order ? " (render pass open; a later shader write is ordered after its draws)" : g_enc ? " (render pass open)" : "");
                if (vbar_keep) {
                    [g_enc barrierAfterEncoderStages:MTLStageVertex beforeEncoderStages:MTLStageVertex | MTLStageFragment visibilityOptions:resource_vis()];
                    g_order_vbar++; g_rp.vbar = 1; g_rp.vdraws = 0;
                    static int once; if (!once++) MLOG("a game barrier (bits %#x) after vertex-stage shader writes in a draw pass: a barrier from the vertex stage keeps the pass (first case pass %llu)", bits, (unsigned long long)g_stat_pass);
                    PD("M %llu vertex-stage writes before the barrier: a barrier from the vertex stage, the pass goes on", g_stat_pass);
                } else if (split) { rp_end(); static int once; if (!once++) MLOG("a game barrier (bits %#x) after shader writes in a draw pass: the pass ends there (first case pass %llu)", bits, (unsigned long long)g_stat_pass); }
                else if (order) g_rp.order |= (bits & NVN_BARRIER_ORDER_PRIMITIVES_BIT ? 1 : 0) | (bits & (NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT) ? 2 : 0);
                if (g_tf_enc && (bits & (NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT))) g_tf_bar = 1;   // the next capture of the open capture pass waits for its earlier ones (tf_order)
                if (bits & GAME_BARRIER_FULL) {
                    if (g_mdx_wr != ~0ull && g_mdx_wr != g_vbuf_write_epoch) g_mdx_epoch++;   // a draw may have written a record or count that was copied before it (g_mdx_wr)
                    if (g_ixc_wr != ~0ull && g_ixc_wr != g_vbuf_write_epoch) { g_ixc_n = 0; g_ixc_wr = ~0ull; }   // indirect quad / fan / 8-bit conversions read GPU-written records and index buffers
                    if (g_wide_wr != ~0ull && g_wide_wr != g_vbuf_write_epoch) { g_wide_n = 0; g_wide_wr = ~0ull; }
                    if (g_trst_wr != ~0ull && g_trst_wr != g_vbuf_write_epoch) { g_trst_n = 0; g_trst_wr = ~0ull; }
                    if (g_mdi_wr != ~0ull && g_mdi_wr != g_vbuf_write_epoch) { g_mdi_epoch = ~0ull; g_mdi_wr = ~0ull; }
                }
                if (bits & (NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_PRIMITIVES_BIT)) g_fb_tiled_bar = 0;   // full fragment/primitive barrier permits cross-pixel reads
                else if (bits & NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT) g_fb_tiled_bar = 1;   // fb_tile_plan's 'tiled' calls
                // Pure ordering / descriptor / zcull barriers (e.g. 0x3 ORDER_PRIMITIVES | ORDER_FRAGMENTS) do not invalidate texture or shader caches;
                // advance g_fb_bar only on cache-invalidating, tiled-feedback, or unknown higher barrier bits.
                enum { FB_BAR_NON_CACHE = NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_ORDER_INDIRECT_DATA_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_DESCRIPTOR_BIT | NVN_BARRIER_INVALIDATE_ZCULL_BIT };
                if (bits) { g_game_barrier |= bits; if (bits & ~FB_BAR_NON_CACHE) g_fb_bar++; if (bits & ~(FB_BAR_NON_CACHE | NVN_BARRIER_INVALIDATE_SHADER_BIT)) g_fb_tex_bar++; g_dsp_game_bar = 1; } break; }   // g_fb_bar / g_fb_tex_bar: snapshots taken before a cache-invalidating barrier are stale (see fb_prepare)
            case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: state_op(h.op, a); break;
            default: break;
        }
        p += h.size;
        if (g_rg_redirect) { p = g_rg_redirect; g_rg_redirect = NULL; }   // a level-grouped run (rg_plan) replays from its copy
        else if ((h.op == OP_DRAW || h.op == OP_DRAW_IDX || h.op == OP_MULTI_DRAW)
                 && g_srg_cur_pass_node >= 0 && !ap && !trace && !passdump())
            p = srg_replay_bindings(p);
    }
}

int mtl_sub_can_coalesce(int has_write) {
    // Only coalesce consecutive NQ_COMMANDS nodes when no compute/blit/TF encoder, tracked GPU write
    // outside an open render pass, shader write, dirty bindless alias, or pending mtl_sub_begin()
    // CPU->GPU sync requires a submission boundary.
    if (g_blit || g_tf_enc || g_b2b_n || g_b2b_notes_pend || g_pass_swrite || g_nua_bdirty || g_pkg_kept || g_nmovie_kept) return 0;
    if (has_write && !g_enc) return 0;
    if (atomic_load_explicit(&g_wt_pending, memory_order_acquire)) return 0;
    if (atomic_load_explicit(&g_big_retire_n, memory_order_acquire)) return 0;
    if (nvn_sparse_gen() != g_sp_noted || atomic_load_explicit(&g_prun_gen, memory_order_acquire) != g_prun_noted ||
        nvn_sparse_shadow_gen() != g_sp_sh_noted || nvn_dirty_sparse_log_now() != g_sp_dlog_noted) return 0;
    { int nvn_shadow_pending(void); if (nvn_shadow_pending()) return 0; }
    return 1;
}
void mtl_sub_coalesce_step(void) {
    g_ubs_gen++;
    g_mdx_epoch++; g_mdx_stop = NULL;
}
