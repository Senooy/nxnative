// ---------- Opt-in Hardware Foveated VRS (MTLRasterizationRateMap, Apple7+, DM_NVN_VRS=0|1|2) ----------
// 0 = off (default, lossless visual parity), 1 = gentle foveated (~73% shading: center 50% 1x1, mid 0.75x, outer 0.5x),
// 2 = strong foveated (~60% shading: center 40% 1x1, mid 0.625x, outer 0.5x).
// Textures rendered with a VRS map stay in physical VRS coordinates across consecutive VRS passes and auto-resolve
// via copy.metal (fs_vrs_c / fs_vrs_d) before any non-VRS read, copy, compute dispatch, or submission commit.
static int vrs_mode(void) {
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("DM_NVN_VRS");
        int v = e && *e ? atoi(e) : 0;
        if (v < 0) v = 0; if (v > 2) v = 2;
        int ok = g_dev && [g_dev supportsRasterizationRateMapWithLayerCount:1];
        m = ok ? v : 0;
        if (v && !ok) MLOG("VRS: device lacks MTLRasterizationRateMap support; DM_NVN_VRS=%d ignored", v);
        else if (m) MLOG("VRS: hardware foveated variable-rate shading active (DM_NVN_VRS=%d)", m);
    }
    return m;
}
// Every unresolved target may have a different map. Leave room for the next candidate even then.
enum { VRS_LIVE_MAX = 32, VRS_RRM_MAX = VRS_LIVE_MAX + 1, VRS_SCRATCH_MAX = VRS_LIVE_MAX };
typedef struct {
    id<MTLRasterizationRateMap> rrm;
    id<MTLBuffer> pbuf;
    NSUInteger sw, sh, pw, ph;
    int mode;
    uint64_t used;
} vrs_rrm_ent;
typedef struct {
    id<MTLTexture> tex;   // base or view texture holding VRS physical contents at (lv, sl)
    id<MTLTexture> root;  // vrs_root_tex(tex) precomputed
    NSUInteger lv, sl;
    vrs_rrm_ent *rrm;
    uint64_t serial;      // rt_t->serial from rp_begin_ex (0 if unavailable)
    int is_depth;
} vrs_live_ent;
typedef struct {
    id<MTLTexture> tex;
    MTLPixelFormat pf;
    NSUInteger w, h;
    uint64_t used, size_used;   // last use of at least half the allocation, for pressure trims
} vrs_scratch_ent;
static vrs_rrm_ent g_vrs_rrm[VRS_RRM_MAX];
static int g_nvrs_rrm;
static uint64_t g_vrs_tick, g_vrs_passes, g_vrs_resolves;
static vrs_live_ent g_vrs_live[VRS_LIVE_MAX];
static vrs_scratch_ent g_vrs_sc[VRS_SCRATCH_MAX];
static int g_nvrs_sc;
static vrs_rrm_ent *g_pass_vrs;   // non-NULL while the open render pass has a VRS rate map attached
static int g_vrs_resolving;
static vrs_rrm_ent *vrs_rrm_get(NSUInteger w, NSUInteger h, int mode) {
    if (!g_dev || !w || !h || mode <= 0) return NULL;
    uint64_t now = ++g_vrs_tick;
    for (int i = 0; i < g_nvrs_rrm; i++) {
        if (g_vrs_rrm[i].sw == w && g_vrs_rrm[i].sh == h && g_vrs_rrm[i].mode == mode) {
            g_vrs_rrm[i].used = now;
            return &g_vrs_rrm[i];
        }
    }
    const NSUInteger nx = 16, ny = 16;
    float hx[16], vy[16];
    for (NSUInteger i = 0; i < nx; i++) {
        if (mode >= 2) hx[i] = (i >= 5 && i < 11) ? 1.0f : (i >= 3 && i < 13) ? 0.625f : 0.5f;
        else           hx[i] = (i >= 4 && i < 12) ? 1.0f : (i >= 2 && i < 14) ? 0.75f  : 0.5f;
    }
    for (NSUInteger j = 0; j < ny; j++) {
        if (mode >= 2) vy[j] = (j >= 5 && j < 11) ? 1.0f : (j >= 3 && j < 13) ? 0.625f : 0.5f;
        else           vy[j] = (j >= 4 && j < 12) ? 1.0f : (j >= 2 && j < 14) ? 0.75f  : 0.5f;
    }
    MTLRasterizationRateLayerDescriptor *layer = [[MTLRasterizationRateLayerDescriptor alloc] initWithSampleCount:MTLSizeMake(nx, ny, 0) horizontal:hx vertical:vy];
    MTLRasterizationRateMapDescriptor *desc = [MTLRasterizationRateMapDescriptor rasterizationRateMapDescriptorWithScreenSize:MTLSizeMake(w, h, 0) layer:layer];
    id<MTLRasterizationRateMap> rrm = [g_dev newRasterizationRateMapWithDescriptor:desc];
    if (!rrm) return NULL;
    MTLSize phys = [rrm physicalSizeForLayer:0];
    if (!phys.width || !phys.height || (phys.width >= w && phys.height >= h)) return NULL;
    MTLSizeAndAlign sa = [rrm parameterBufferSizeAndAlign];
    id<MTLBuffer> pbuf = [g_dev newBufferWithLength:MAX(sa.size, (NSUInteger)64) options:MTLResourceStorageModeShared];
    if (!pbuf) return NULL;
    [rrm copyParameterDataToBuffer:pbuf offset:0];
    res_add(pbuf);
    int idx = g_nvrs_rrm;
    if (idx < VRS_RRM_MAX) g_nvrs_rrm++;
    else {
        // Live entries point into this array across submissions. Replacing one changes both its
        // copy extent and the decoder for the pixels the earlier pass actually wrote.
        uint8_t pinned[VRS_RRM_MAX] = {0};
        for (int i = 0; i < g_nvrs_live; i++) pinned[g_vrs_live[i].rrm - g_vrs_rrm] = 1;
        for (int i = 0; i < VRS_RRM_MAX; i++)
            if (!pinned[i] && (idx == VRS_RRM_MAX || g_vrs_rrm[i].used < g_vrs_rrm[idx].used)) idx = i;
    }
    if (g_vrs_rrm[idx].pbuf) defer_obj_release(g_vrs_rrm[idx].pbuf);
    g_vrs_rrm[idx] = (vrs_rrm_ent){rrm, pbuf, w, h, phys.width, phys.height, mode, now};
    return &g_vrs_rrm[idx];
}
static id<MTLTexture> vrs_scratch_get_excl(MTLPixelFormat pf, NSUInteger w, NSUInteger h, __strong id<MTLTexture> *excl, int nexcl) {
    uint64_t now = ++g_vrs_tick;
    // The blit overwrites only [0,w) x [0,h). A changing shadow or screen size can reuse a
    // larger scratch of the same format, but concurrent copies in this batch need distinct ones.
    int lru = -1, best = -1, grow = -1;
    for (int i = 0; i < g_nvrs_sc; i++) {
        vrs_scratch_ent *s = &g_vrs_sc[i];
        int used_in_batch = 0;
        for (int e = 0; e < nexcl && !used_in_batch; e++) if (excl[e] == s->tex) used_in_batch = 1;
        if (used_in_batch) continue;
        if (lru < 0 || s->used < g_vrs_sc[lru].used) lru = i;
        if (s->pf != pf) continue;
        if (s->w >= w && s->h >= h) {
            if (best < 0 || s->w * s->h < g_vrs_sc[best].w * g_vrs_sc[best].h) best = i;
            if (s->w == w && s->h == h) break;
        } else if (s->w <= w && s->h <= h && (grow < 0 || s->used < g_vrs_sc[grow].used)) {
            grow = i;   // replace a smaller allocation instead of caching every step up in size
        }
    }
    if (best >= 0) {
        vrs_scratch_ent *s = &g_vrs_sc[best];
        s->used = now;
        if (2 * w * h >= s->w * s->h) s->size_used = now;
        return s->tex;
    }
    int idx = grow >= 0 ? grow : g_nvrs_sc < VRS_SCRATCH_MAX ? g_nvrs_sc : lru;
    if ((unsigned)idx >= VRS_SCRATCH_MAX) return nil;   // no unreserved slot in a full cache
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [g_dev newTextureWithDescriptor:td];
    if (!t) return nil;
    t.label = @"vrs resolve scratch";
    res_add(t);
    uint64_t allocated = t.allocatedSize;
    os_unfair_lock_lock(&g_res_mu);
    g_vrs_scratch_made++; g_vrs_scratch_bytes += allocated;
    os_unfair_lock_unlock(&g_res_mu);
    if (idx == g_nvrs_sc) g_nvrs_sc++;
    if (g_allocprof > 0) MLOG("VRS scratch: frame %llu, %lux%lu format %lu, slot %d of %d (%s)",
                              (unsigned long long)atomic_load(&g_cur_frame), (unsigned long)w, (unsigned long)h,
                              (unsigned long)pf, idx, g_nvrs_sc, grow >= 0 ? "grow" : g_vrs_sc[idx].tex ? "evict" : "new");
    if (g_vrs_sc[idx].tex) defer_obj_release(g_vrs_sc[idx].tex);
    g_vrs_sc[idx] = (vrs_scratch_ent){t, pf, w, h, now, now};
    return t;
}
void vrs_scratch_trim(int all) {
    int k = 0;
    for (int i = 0; i < g_nvrs_sc; i++) {
        if (!all && g_vrs_tick - g_vrs_sc[i].size_used <= 512) {
            if (k != i) g_vrs_sc[k] = g_vrs_sc[i];
            k++;
            continue;
        }
        defer_obj_release(g_vrs_sc[i].tex);
    }
    // Compaction copied strong references. Do not retain duplicate owners past the new end.
    for (int i = k; i < g_nvrs_sc; i++) g_vrs_sc[i] = (vrs_scratch_ent){0};
    g_nvrs_sc = k;
}
static inline id<MTLTexture> vrs_root_tex(__unsafe_unretained id<MTLTexture> t) {
    while (t && t.parentTexture) t = t.parentTexture;
    return t;
}
static int vrs_live_find(__unsafe_unretained id<MTLTexture> t, NSUInteger lv, NSUInteger sl, int any_sub) {
    id<MTLTexture> rt = vrs_root_tex(t);
    if (!rt) return -1;
    for (int i = 0; i < g_nvrs_live; i++) {
        if (g_vrs_live[i].root == rt && (any_sub || (g_vrs_live[i].lv == lv && g_vrs_live[i].sl == sl))) return i;
    }
    return -1;
}
static void vrs_live_untrack(__unsafe_unretained id<MTLTexture> t, NSUInteger lv, NSUInteger sl, int any_sub) {
    id<MTLTexture> rt = vrs_root_tex(t);
    if (!rt || !g_nvrs_live) return;
    for (int i = g_nvrs_live - 1; i >= 0; i--) {
        if (g_vrs_live[i].root == rt && (any_sub || (g_vrs_live[i].lv == lv && g_vrs_live[i].sl == sl))) {
            g_vrs_live[i] = g_vrs_live[--g_nvrs_live];
            g_vrs_live[g_nvrs_live] = (vrs_live_ent){0};
        }
    }
}
void vrs_live_prune_dead(void) {
    if (__builtin_expect(!g_nvrs_live || g_vrs_resolving, 1)) return;
    for (int i = g_nvrs_live - 1; i >= 0; i--) {
        uint64_t ser = g_vrs_live[i].serial;
        if (ser && !own_tex_live(ser) && !tex_get(ser)) {
            g_vrs_live[i] = g_vrs_live[--g_nvrs_live];
            g_vrs_live[g_nvrs_live] = (vrs_live_ent){0};
        }
    }
}
static void vrs_resolve_marked(const uint8_t *mark);
static void vrs_live_track(id<MTLTexture> t, NSUInteger lv, NSUInteger sl, vrs_rrm_ent *rrm, int is_depth, uint64_t serial) {
    if (!t || !rrm) return;
    id<MTLTexture> rt = vrs_root_tex(t);
    int i = vrs_live_find(t, lv, sl, 0);
    if (i >= 0) { g_vrs_live[i].tex = t; g_vrs_live[i].root = rt; g_vrs_live[i].rrm = rrm; g_vrs_live[i].serial = serial; g_vrs_live[i].is_depth = is_depth; return; }
    if (g_nvrs_live >= VRS_LIVE_MAX) vrs_live_prune_dead();
    if (g_nvrs_live >= VRS_LIVE_MAX) {
        uint8_t m[VRS_LIVE_MAX] = {0}; m[0] = 1;
        vrs_resolve_marked(m);
    }
    g_vrs_live[g_nvrs_live++] = (vrs_live_ent){t, rt, lv, sl, rrm, serial, is_depth};
}
static NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *g_vrs_pso;
static id<MTLFunction> g_vrs_vf, g_vrs_fc, g_vrs_fd, g_vrs_fcd;
static id<MTLSamplerState> g_vrs_samp;
static id<MTL4ArgumentTable> g_vrs_at;
static id<MTLDepthStencilState> g_vrs_dss;
static int g_vrs_failed;
static int vrs_init_pipelines(void) {
    if (g_vrs_failed) return 0;
    if (g_vrs_pso) return 1;
    NSError *e = nil; id<MTLLibrary> lib = host_lib("copy", &e);
    g_vrs_vf = [lib newFunctionWithName:@"vs"];
    g_vrs_fc = [lib newFunctionWithName:@"fs_vrs_c"];
    g_vrs_fd = [lib newFunctionWithName:@"fs_vrs_d"];
    g_vrs_fcd = [lib newFunctionWithName:@"fs_vrs_cd"];
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways; dd.depthWriteEnabled = YES;
    g_vrs_dss = [g_dev newDepthStencilStateWithDescriptor:dd];
    MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
    ad.maxTextureBindCount = 2; ad.maxSamplerStateBindCount = 1; ad.maxBufferBindCount = 2;
    g_vrs_at = rec_table([g_dev newArgumentTableWithDescriptor:ad error:&e]);
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    // fs_vrs_c/cd clamp to [0.5, physical size - 0.5]. Sample in texels with unit scale so the
    // last bilinear tap stays inside the copy even when the scratch extends past the map.
    // fs_vrs_d/cd read integer depth texels clamped to physical size - 1.
    sd.normalizedCoordinates = NO;
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.supportArgumentBuffers = YES;
    g_vrs_samp = [g_dev newSamplerStateWithDescriptor:sd];
    if (!g_vrs_vf || !g_vrs_fc || !g_vrs_fd || !g_vrs_fcd || !g_vrs_dss || !g_vrs_at || !g_vrs_samp) {
        g_vrs_failed = 1;
        MLOG("[RED] VRS: cannot create resolve pipelines from copy.metal: %s", e ? e.localizedDescription.UTF8String : "missing function");
        return 0;
    }
    g_vrs_pso = [NSMutableDictionary dictionary];
    return 1;
}
static id<MTLRenderPipelineState> vrs_pso_for(MTLPixelFormat cpf, MTLPixelFormat dpf) {
    NSNumber *pk = @(((uint64_t)cpf << 20) | (uint64_t)dpf);
    id<MTLRenderPipelineState> ps = g_vrs_pso[pk];
    if (ps) return ps;
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = g_vrs_vf;
    pd.fragmentFunction = (cpf && dpf) ? g_vrs_fcd : dpf ? g_vrs_fd : g_vrs_fc;
    if (cpf) pd.colorAttachments[0].pixelFormat = cpf;
    if (dpf) pd.depthAttachmentPixelFormat = dpf;
    NSError *e = nil; ps = dev_rps(pd, &e);
    if (!ps) { RED_ONCE(158, "VRS resolve: cannot build pipeline for formats %lu/%lu: %s", (unsigned long)cpf, (unsigned long)dpf, e ? e.localizedDescription.UTF8String : "?"); return nil; }
    g_vrs_pso[pk] = ps;
    return ps;
}
static void vrs_resolve_ents(const vrs_live_ent *ents, int nents) {
    if (nents <= 0 || g_vrs_resolving || !g_cb) return;
    if (!vrs_init_pipelines()) return;
    id<MTLTexture> sc[VRS_LIVE_MAX];
    for (int i = 0; i < VRS_LIVE_MAX; i++) sc[i] = nil;
    int any_sc = 0;
    for (int i = 0; i < nents; i++) {
        if (!ents[i].tex || !ents[i].rrm) continue;
        sc[i] = vrs_scratch_get_excl(ents[i].tex.pixelFormat, ents[i].rrm->pw, ents[i].rrm->ph, sc, i);
        if (sc[i]) any_sc = 1;
    }
    if (!any_sc) return;
    g_vrs_resolving = 1;
    rp_end();
    id<MTL4ComputeCommandEncoder> bl = blit();
    for (int i = 0; i < nents; i++) {
        if (!sc[i]) continue;
        enc_b_copy_texture(bl, ents[i].tex, ents[i].sl, ents[i].lv,
                           MTLOriginMake(0, 0, 0), MTLSizeMake(ents[i].rrm->pw, ents[i].rrm->ph, 1),
                           sc[i], 0, 0, MTLOriginMake(0, 0, 0));
    }
    if (g_blit) { enc_b_end(g_blit); g_blit = nil; }
    uint8_t done[VRS_LIVE_MAX] = {0};
    int did_render = 0;
    for (int i = 0; i < nents; i++) {
        if (done[i] || !sc[i]) continue;
        int pair = -1;
        for (int j = i + 1; j < nents; j++) {
            if (!done[j] && sc[j] && ents[j].is_depth != ents[i].is_depth && ents[j].rrm == ents[i].rrm) { pair = j; break; }
        }
        if (pair >= 0) {
            int ci = ents[i].is_depth ? pair : i;
            int di = ents[i].is_depth ? i : pair;
            id<MTLRenderPipelineState> ps = vrs_pso_for(ents[ci].tex.pixelFormat, ents[di].tex.pixelFormat);
            if (ps) {
                NSUInteger pw = ents[ci].rrm->pw, ph = ents[ci].rrm->ph, sw = ents[ci].rrm->sw, sh = ents[ci].rrm->sh;
                id<MTLBuffer> pb; size_t po = arena_alloc(16, &pb);
                if (pb) {
                    float *fp = (float *)((uint8_t *)pb.contents + po);
                    fp[0] = (float)pw - 0.5f; fp[1] = (float)ph - 0.5f;
                    fp[2] = (float)(pw - 1); fp[3] = (float)(ph - 1);
                    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
                    rp.colorAttachments[0].texture = ents[ci].tex; rp.colorAttachments[0].level = ents[ci].lv; rp.colorAttachments[0].slice = ents[ci].sl;
                    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.depthAttachment.texture = ents[di].tex; rp.depthAttachment.level = ents[di].lv; rp.depthAttachment.slice = ents[di].sl;
                    rp.depthAttachment.loadAction = MTLLoadActionDontCare; rp.depthAttachment.storeAction = MTLStoreActionStore;
                    id<MTL4RenderCommandEncoder> en = enc_r_begin(rp);
                    [en setDepthStencilState:g_vrs_dss];
                    [en setArgumentTable:g_vrs_at atStages:MTLRenderStageFragment];
                    [g_vrs_at setTexture:sc[ci].gpuResourceID atIndex:0];
                    [g_vrs_at setTexture:sc[di].gpuResourceID atIndex:1];
                    [g_vrs_at setSamplerState:g_vrs_samp.gpuResourceID atIndex:0];
                    at_addr(g_vrs_at, ents[ci].rrm->pbuf.gpuAddress, 0, "vrs rrm data", 0);
                    at_addr(g_vrs_at, pb.gpuAddress + po, 1, "vrs resolve params", 0);
                    [en setViewport:(MTLViewport){0, 0, (double)sw, (double)sh, 0, 1}];
                    [en setScissorRect:(MTLScissorRect){0, 0, sw, sh}];
                    [en setRenderPipelineState:ps];
                    [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    enc_r_end(en);
                    g_vrs_resolves += 2;
                    did_render = 1;
                }
            }
            done[i] = done[pair] = 1;
            continue;
        }
        vrs_live_ent ent = ents[i];
        id<MTLRenderPipelineState> ps = vrs_pso_for(ent.is_depth ? MTLPixelFormatInvalid : ent.tex.pixelFormat,
                                                    ent.is_depth ? ent.tex.pixelFormat : MTLPixelFormatInvalid);
        if (ps) {
            NSUInteger pw = ent.rrm->pw, ph = ent.rrm->ph, sw = ent.rrm->sw, sh = ent.rrm->sh;
            id<MTLBuffer> pb; size_t po = arena_alloc(16, &pb);
            if (pb) {
                float *fp = (float *)((uint8_t *)pb.contents + po);
                fp[0] = ent.is_depth ? (float)(pw - 1) : (float)pw - 0.5f;
                fp[1] = ent.is_depth ? (float)(ph - 1) : (float)ph - 0.5f;
                fp[2] = fp[3] = 0.0f;
                MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
                if (ent.is_depth) {
                    rp.depthAttachment.texture = ent.tex; rp.depthAttachment.level = ent.lv; rp.depthAttachment.slice = ent.sl;
                    rp.depthAttachment.loadAction = MTLLoadActionDontCare; rp.depthAttachment.storeAction = MTLStoreActionStore;
                } else {
                    rp.colorAttachments[0].texture = ent.tex; rp.colorAttachments[0].level = ent.lv; rp.colorAttachments[0].slice = ent.sl;
                    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                }
                id<MTL4RenderCommandEncoder> en = enc_r_begin(rp);
                if (ent.is_depth) [en setDepthStencilState:g_vrs_dss];
                [en setArgumentTable:g_vrs_at atStages:MTLRenderStageFragment];
                [g_vrs_at setTexture:sc[i].gpuResourceID atIndex:0];
                if (!ent.is_depth) [g_vrs_at setSamplerState:g_vrs_samp.gpuResourceID atIndex:0];
                at_addr(g_vrs_at, ent.rrm->pbuf.gpuAddress, 0, "vrs rrm data", 0);
                at_addr(g_vrs_at, pb.gpuAddress + po, 1, "vrs resolve params", 0);
                [en setViewport:(MTLViewport){0, 0, (double)sw, (double)sh, 0, 1}];
                [en setScissorRect:(MTLScissorRect){0, 0, sw, sh}];
                [en setRenderPipelineState:ps];
                [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                enc_r_end(en);
                g_vrs_resolves++;
                did_render = 1;
            }
        }
        done[i] = 1;
    }
    if (did_render) { args_dirty_all(); g_dss_dirty = 1; PSO_DIRTY(); }
    g_vrs_resolving = 0;
}
static void vrs_resolve_marked(const uint8_t *mark) {
    if (__builtin_expect(!g_nvrs_live || g_vrs_resolving, 1)) return;
    vrs_live_ent ents[VRS_LIVE_MAX];
    int nents = 0, w = 0;
    for (int i = 0; i < g_nvrs_live; i++) {
        if (mark[i]) ents[nents++] = g_vrs_live[i];
        else { if (w != i) g_vrs_live[w] = g_vrs_live[i]; w++; }
    }
    for (int i = w; i < g_nvrs_live; i++) g_vrs_live[i] = (vrs_live_ent){0};
    g_nvrs_live = w;
    if (nents) vrs_resolve_ents(ents, nents);
}
static void vrs_resolve_tex(__unsafe_unretained id<MTLTexture> t) {
    if (__builtin_expect(!g_nvrs_live || !t || g_vrs_resolving, 1)) return;
    id<MTLTexture> rt = vrs_root_tex(t);
    uint8_t mark[VRS_LIVE_MAX] = {0}; int any = 0;
    for (int i = 0; i < g_nvrs_live; i++) if (g_vrs_live[i].root == rt) { mark[i] = 1; any = 1; }
    if (any) vrs_resolve_marked(mark);
}
static void vrs_resolve_tex2(__unsafe_unretained id<MTLTexture> a, __unsafe_unretained id<MTLTexture> b) {
    if (__builtin_expect(!g_nvrs_live || g_vrs_resolving, 1)) return;
    id<MTLTexture> ra = vrs_root_tex(a), rb = vrs_root_tex(b);
    if (!ra && !rb) return;
    uint8_t mark[VRS_LIVE_MAX] = {0}; int any = 0;
    for (int i = 0; i < g_nvrs_live; i++) {
        if ((ra && g_vrs_live[i].root == ra) || (rb && g_vrs_live[i].root == rb)) { mark[i] = 1; any = 1; }
    }
    if (any) vrs_resolve_marked(mark);
}
void vrs_resolve_all(void) {
    if (__builtin_expect(!g_nvrs_live || g_vrs_resolving, 1)) return;
    uint8_t mark[VRS_LIVE_MAX]; memset(mark, 1, (size_t)g_nvrs_live);
    vrs_resolve_marked(mark);
}
static void vrs_resolve_tex_sync(__unsafe_unretained id<MTLTexture> t) {
    if (__builtin_expect(!g_nvrs_live || !t || g_vrs_resolving, 1)) return;
    id<MTLTexture> rt = vrs_root_tex(t);
    vrs_live_ent ents[VRS_LIVE_MAX]; int nents = 0, w = 0;
    for (int i = 0; i < g_nvrs_live; i++) {
        if (g_vrs_live[i].root == rt) ents[nents++] = g_vrs_live[i];
        else { if (w != i) g_vrs_live[w] = g_vrs_live[i]; w++; }
    }
    for (int i = w; i < g_nvrs_live; i++) g_vrs_live[i] = (vrs_live_ent){0};
    g_nvrs_live = w;
    if (!nents || !vrs_init_pipelines()) return;
    mtl_finish_gpu();
    g_vrs_resolving = 1;
    id<MTLCommandBuffer> cb = q_cb();
    for (int i = 0; i < nents; i++) {
        vrs_live_ent ent = ents[i];
        if (!ent.tex || !ent.rrm) continue;
        NSUInteger pw = ent.rrm->pw, ph = ent.rrm->ph, sw = ent.rrm->sw, sh = ent.rrm->sh;
        id<MTLTexture> sc = vrs_scratch_get_excl(ent.tex.pixelFormat, pw, ph, NULL, 0);
        id<MTLRenderPipelineState> ps = sc ? vrs_pso_for(ent.is_depth ? MTLPixelFormatInvalid : ent.tex.pixelFormat,
                                                         ent.is_depth ? ent.tex.pixelFormat : MTLPixelFormatInvalid) : nil;
        if (!ps) continue;
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:ent.tex sourceSlice:ent.sl sourceLevel:ent.lv sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(pw, ph, 1)
                  toTexture:sc destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        float fp[4] = {ent.is_depth ? (float)(pw - 1) : (float)pw - 0.5f, ent.is_depth ? (float)(ph - 1) : (float)ph - 0.5f,
                       0.0f, 0.0f};
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (ent.is_depth) {
            rp.depthAttachment.texture = ent.tex; rp.depthAttachment.level = ent.lv; rp.depthAttachment.slice = ent.sl;
            rp.depthAttachment.loadAction = MTLLoadActionDontCare; rp.depthAttachment.storeAction = MTLStoreActionStore;
        } else {
            rp.colorAttachments[0].texture = ent.tex; rp.colorAttachments[0].level = ent.lv; rp.colorAttachments[0].slice = ent.sl;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
        id<MTLRenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp];
        if (ent.is_depth) [en setDepthStencilState:g_vrs_dss];
        [en setFragmentTexture:sc atIndex:0];
        if (!ent.is_depth) [en setFragmentSamplerState:g_vrs_samp atIndex:0];
        [en setFragmentBuffer:ent.rrm->pbuf offset:0 atIndex:0];
        [en setFragmentBytes:fp length:sizeof fp atIndex:1];
        [en setViewport:(MTLViewport){0, 0, (double)sw, (double)sh, 0, 1}];
        [en setScissorRect:(MTLScissorRect){0, 0, sw, sh}];
        [en setRenderPipelineState:ps];
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [en endEncoding];
        g_vrs_resolves++;
    }
    [cb commit]; [cb waitUntilCompleted];
    g_vrs_resolving = 0;
}
static int fmt_int_or_ds(MTLPixelFormat f);
static int mtl_fmt_block(MTLPixelFormat f);
static int vrs_fmt_color_ok(MTLPixelFormat pf) {
    if (fmt_int_or_ds(pf) || mtl_fmt_block(pf)) return 0;
    return 1;
}
static int vrs_fmt_depth_ok(MTLPixelFormat pf) {
    return pf == MTLPixelFormatDepth32Float || pf == MTLPixelFormatDepth16Unorm;
}
static id<MTLTexture> mless_tex_get(MTLPixelFormat pf, uint32_t w, uint32_t h, uint32_t samples) {
    if (!g_dev || !w || !h) return nil;
    os_unfair_lock_lock(&g_mless_lk);
    uint64_t now = ++g_mless_tick;
    int lru = 0;
    for (int i = 0; i < g_nmless; i++) {
        if (g_mless[i].pf == pf && g_mless[i].w == w && g_mless[i].h == h && g_mless[i].samples == samples) {
            g_mless[i].used = now;
            id<MTLTexture> hit = g_mless[i].tex;
            os_unfair_lock_unlock(&g_mless_lk);
            return hit;
        }
        if (g_mless[i].used < g_mless[lru].used) lru = i;
    }
    os_unfair_lock_unlock(&g_mless_lk);
    MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    if (samples > 1) { md.textureType = MTLTextureType2DMultisample; md.sampleCount = samples; }
    md.storageMode = MTLStorageModeMemoryless;
    md.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> nt = [g_dev newTextureWithDescriptor:md];
    if (!nt) return nil;
    id<MTLTexture> evict = nil;
    os_unfair_lock_lock(&g_mless_lk);
    now = ++g_mless_tick;
    for (int i = 0; i < g_nmless; i++) {
        if (g_mless[i].pf == pf && g_mless[i].w == w && g_mless[i].h == h && g_mless[i].samples == samples) {
            g_mless[i].used = now;
            id<MTLTexture> hit = g_mless[i].tex;
            os_unfair_lock_unlock(&g_mless_lk);
            return hit;
        }
        if (g_mless[i].used < g_mless[lru].used) lru = i;
    }
    if (g_nmless < MLESS_CACHE_MAX) {
        g_mless[g_nmless++] = (mless_ent){nt, pf, w, h, samples, now};
    } else {
        evict = g_mless[lru].tex;
        g_mless[lru] = (mless_ent){nt, pf, w, h, samples, now};
    }
    os_unfair_lock_unlock(&g_mless_lk);
    if (evict) defer_obj_unref(evict);   // Memoryless textures are never in MTLResidencySet; drop reference only
    return nt;
}
