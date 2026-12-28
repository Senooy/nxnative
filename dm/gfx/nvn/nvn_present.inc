// ---------- Present: draw the swapchain texture to the CAMetalLayer; optional screenshot ----------
static uint64_t g_present_n;
static uint64_t g_present_ser;   // serial of the texture present_now last showed (tests: which of a present's pictures the display link showed)
// A window of 8-bit channels: its bytes are what a screenshot saves, and what the SDR present shows as they are
static int present_fmt_8bit(MTLPixelFormat pf) {
    return pf == MTLPixelFormatRGBA8Unorm || pf == MTLPixelFormatRGBA8Unorm_sRGB || pf == MTLPixelFormatBGRA8Unorm || pf == MTLPixelFormatBGRA8Unorm_sRGB;
}
uint64_t mtl_present_count(void) { return g_present_n; }   // Actual present count (heat attribution DM_HEAT computes the present frame rate)
void mtl_res_snapshot(mtl_res_count *out) {
    memset(out, 0, sizeof *out);
    out->pso = g_pso.n + g_pso_warm.n;
    out->cps = g_cps.n + g_cps_warm.n;
    out->dss = g_dss.n;
    os_unfair_lock_lock(&g_shcache_lock);
    out->shaders = (uint32_t)(g_shcache ? g_shcache.count : 0);
    os_unfair_lock_unlock(&g_shcache_lock);
    os_unfair_lock_lock(&g_c1_lock);
    out->c1_bufs = (uint32_t)g_c1_banks.count; out->c1_alloc = g_c1_alloc_bytes; out->c1_data = g_c1_data_bytes;
    os_unfair_lock_unlock(&g_c1_lock);
    os_unfair_lock_lock(&g_smu);
    out->live_tex = own_stats_locked().live;
    os_unfair_lock_unlock(&g_smu);
    os_unfair_lock_lock(&g_mu);
    out->pools = (uint32_t)g_npool;
    out->pool_adds = g_pool_adds;
    os_unfair_lock_unlock(&g_mu);
    os_unfair_lock_lock(&g_rmu);
    out->view_slots = (uint32_t)g_ntreg;
    for (int i = 0; i < g_ntreg; i++) if (g_treg[i].view) out->view_nonnull++;
    for (int i = 0; i < g_nsreg; i++) if (g_sview[i]) out->sview_nonnull++;
    os_unfair_lock_unlock(&g_rmu);
}
// Resource counts (read by long-run stability L3): the host calls it per game tick / event (every 250 ticks, loading screen dismissed, exit), not sampled by wall clock / present count.
// Line format: [nvn] resource counts tick <tick number> <trigger>: <name> <value> ... (names contain no spaces, single-space separated); new fields are appended to the end of this line
void mtl_res_counts(uint32_t tick, const char *why) {
    mtl_res_count c;
    mtl_res_snapshot(&c);
    int dl, du; uint64_t da; nvn_dirty_slot_stats(&dl, &du, &da);
    LOG("[nvn] resource counts tick %u %s: render_pipelines %u compute_pipelines %u shaders %u depth_stencil_states %u views_nonnull %u view_slots %u live_textures %u pools_live %u pools_total %llu sampler_views_nonnull %u dirty_ranges_live %d dirty_ranges_total %llu c1_buffers %u c1_bytes %llu c1_used %llu",
        tick, why, c.pso, c.cps, c.shaders, c.dss, c.view_nonnull, c.view_slots, c.live_tex,
        c.pools, (unsigned long long)c.pool_adds, c.sview_nonnull, dl, (unsigned long long)da, c.c1_bufs, (unsigned long long)c.c1_alloc, (unsigned long long)c.c1_data);
}
// Screenshot on request (used by DM_NVN_SHOT_UI): dm_gfx_shot_at(k, path) = take a screenshot at the kth frame after the current present frame; due requests are checked at every frame's present
#define SHOTQ_MAX 8
static struct { uint64_t frame; char path[1024]; } g_shotq[SHOTQ_MAX]; static int g_nshotq;
static pthread_mutex_t g_shotq_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int t_present_origin_ll;   // the active frame's origin for the draw and all its screen captures
static int present_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, const int crop[4]);
static int present_crop_rect(id<MTLTexture> src, const int crop[4], NSUInteger r[4]);
static void present_shape(double *w, double *h);
enum { PRESENT_FAILED, PRESENT_STANDARD, PRESENT_METALFX };
static int present_offscreen_m4_ex(id<MTLTexture> src, const int crop[4], id<MTLTexture> out, int use_fx, void (^done)(int));
static int present_offscreen_m4(id<MTLTexture> src, const int crop[4], id<MTLTexture> out, void (^done)(int));
static int present_offscreen_wait(id<MTLTexture> src, const int crop[4], id<MTLTexture> out);
// Native game picture size for a clean screenshot: the valid cropped rectangle from src, expanded along one axis when the game draws anamorphically (e.g. Super Mario Galaxy 2's
// 1200x960 storybook crop in a 16:9 layer) so the picture keeps its presented aspect without downscaling either axis or letterboxing into the backing texture's shape.
static int present_capture_size(id<MTLTexture> src, const int crop[4], size_t *out_w, size_t *out_h) {
    NSUInteger r[4]; if (!present_crop_rect(src, crop, r)) return 0;
    double sw, sh; present_shape(&sw, &sh);
    size_t w = r[2], h = r[3];
    if (sw > 0 && sh > 0) {
        double want = sw / sh, have = (double)w / (double)h;
        if (fabs(have / want - 1.0) >= 0.01) {
            if (have < want) w = (size_t)llround((double)h * want);
            else h = (size_t)llround((double)w / want);
        }
    }
    if (!w || !h) return 0;
    *out_w = w; *out_h = h;
    return 1;
}
static void grab_present_into(id<MTLTexture> src, const int crop[4], size_t w, size_t h, int use_fx, void (^cb)(CGImageRef)) {
    size_t row = w * 4;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> out = w && h ? [g_dev newTextureWithDescriptor:d] : nil; id<MTLBuffer> buf = out ? [g_dev newBufferWithLength:row * h options:MTLResourceStorageModeShared] : nil;
    if (!buf) { MLOG("[RED] screenshot capture: cannot create output (%zux%zu)", w, h); cb(NULL); return; }
    // GPU completion starts the readback, keeping the present thread free. Each capture owns its scaler and textures until completion.
    void (^readback)(int) = ^(int ok) {
        if (!ok || atomic_load(&g_present_suspended)) { cb(NULL); dispatch_group_leave(g_present_readbacks); return; }
        id<MTLCommandBuffer> cb2 = q_cb(); id<MTLBlitCommandEncoder> b = [cb2 blitCommandEncoder];
        [b copyFromTexture:out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
        [b endEncoding];
        [cb2 addCompletedHandler:^(id<MTLCommandBuffer> c) {
            CGImageRef img = NULL;
            if (c.status == MTLCommandBufferStatusCompleted) {
                CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                CGContextRef ctx = CGBitmapContextCreate(buf.contents, w, h, 8, row, cs, kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little);
                img = ctx ? CGBitmapContextCreateImage(ctx) : NULL;
                CGContextRelease(ctx); CGColorSpaceRelease(cs);
            }
            cb(img);
            CGImageRelease(img);
            dispatch_group_leave(g_present_readbacks); }];
        [cb2 commit];
    };
    dispatch_group_enter(g_present_readbacks);
    if (g_q4) { if (!present_offscreen_m4_ex(src, crop, out, use_fx, readback)) readback(0); }
    else {
        id<MTLCommandBuffer> draw = q_cb();
        if (!present_encode(draw, src, out, crop)) { readback(0); return; }
        [draw addCompletedHandler:^(id<MTLCommandBuffer> c) { readback(c.status == MTLCommandBufferStatusCompleted); }]; [draw commit];
    }
}
// Game picture needed by the whole-window screenshot (front end window_shot; no longer does drawViewHierarchy on a Metal layer with the display link attached): at the next present, the present thread draws the same frame
// with the same encoding as the present into an offscreen texture of the view's size, and after the GPU finishes hands out a CGImage in the completion callback. Guarded by g_shotq_mu
static void (^g_grab_cb)(CGImageRef img);
void mtl_grab_next_present(void (^cb)(CGImageRef img)) { pthread_mutex_lock(&g_shotq_mu); g_grab_cb = [cb copy]; pthread_mutex_unlock(&g_shotq_mu); }
static void grab_present(id<MTLTexture> src, const int crop[4], CGSize sz) {
    pthread_mutex_lock(&g_shotq_mu); void (^cb)(CGImageRef) = g_grab_cb; g_grab_cb = nil; pthread_mutex_unlock(&g_shotq_mu);
    if (!cb) return;
    grab_present_into(src, crop, (size_t)sz.width, (size_t)sz.height, 1, cb);
}
// Async clean screenshot of the next presented frame at the game's cropped presented size (dm.h dm_gfx_capture_next): skips MetalFX / screen scaling and, for SDR games,
// skips the inverse tone map (BGRA8Unorm -> ROUTE_COPY); PQ HDR games decode to SDR (ROUTE_PQ_SDR). Every non-NULL callback runs once with a CGImageRef or NULL.
static void (*g_cap_cb)(void *, void *); static void *g_cap_ctx; static uint64_t g_cap_id;
static _Atomic int g_cap_pending;
uint64_t dm_gfx_capture_next(void (*cb)(void *cgimage, void *ctx), void *ctx) {
    pthread_mutex_lock(&g_shotq_mu);
    void (*prev_cb)(void *, void *) = g_cap_cb; void *prev_ctx = g_cap_ctx;
    uint64_t id = cb ? ++g_cap_id : 0;
    g_cap_cb = cb; g_cap_ctx = cb ? ctx : NULL;
    atomic_store_explicit(&g_cap_pending, cb != NULL, memory_order_release);
    pthread_mutex_unlock(&g_shotq_mu);
    if (prev_cb) prev_cb(NULL, prev_ctx);
    return id;
}
void dm_gfx_capture_cancel(uint64_t id) {
    pthread_mutex_lock(&g_shotq_mu);
    void (*prev_cb)(void *, void *) = NULL; void *prev_ctx = NULL;
    if (g_cap_cb && (!id || g_cap_id == id)) {
        prev_cb = g_cap_cb; prev_ctx = g_cap_ctx; g_cap_cb = NULL; g_cap_ctx = NULL;
        atomic_store_explicit(&g_cap_pending, 0, memory_order_release);
    }
    pthread_mutex_unlock(&g_shotq_mu);
    if (prev_cb) prev_cb(NULL, prev_ctx);
}
static void grab_capture(id<MTLTexture> src, const int crop[4]) {
    pthread_mutex_lock(&g_shotq_mu);
    void (*cb)(void *, void *) = g_cap_cb; void *ctx = g_cap_ctx; g_cap_cb = NULL; g_cap_ctx = NULL;
    atomic_store_explicit(&g_cap_pending, 0, memory_order_release);
    pthread_mutex_unlock(&g_shotq_mu);
    if (!cb) return;
    size_t w = 0, h = 0;
    if (!present_capture_size(src, crop, &w, &h)) { cb(NULL, ctx); return; }
    grab_present_into(src, crop, w, h, 0, ^(CGImageRef img) { cb((void *)img, ctx); });
}
void dm_gfx_shot_at(long k, const char *path) {
    pthread_mutex_lock(&g_shotq_mu);
    if (g_nshotq < SHOTQ_MAX) { g_shotq[g_nshotq].frame = g_present_n + (uint64_t)(k > 0 ? k : 0); strlcpy(g_shotq[g_nshotq].path, path, sizeof g_shotq[0].path); g_nshotq++; }
    else MLOG("[RED] more than %d screenshot requests; dropping %s", SHOTQ_MAX, path);
    pthread_mutex_unlock(&g_shotq_mu);
}
// DM_NVN_SHOT_OUT=WIDTHxHEIGHT (for picture quality metrics): the present-frame screenshot instead captures the result "upscaled to this resolution by the present pass", i.e. the picture the player sees on a screen
// of that size (with DM_PRESENT_UPSCALE=metalfx through MetalFX, on the Metal 4 queue: present_offscreen_m4); screen=0 (texture dump) is unaffected.
// Without it, a window the game crops (nvnWindowSetCrop) is captured the same way at the window texture's own size: what is outside the crop is never presented and holds
// whatever the texture held before (Bastion crops its 1920x1080 window textures to 1600x900; the strip outside was black in some runs and purple in others, which regress.py
// took for a rendering change). An uncropped 8-bit window is read as it is, so its shots are the texture's own pixels. A window of another format (a PQ window of an HDR game,
// RGB10A2) is drawn the same way at its own size, through the present's route into 8 bits (present_route: fs_pq_to_sdr), so DM_CTL "shot" and regression shots work with DM_HDR=2
static void shot(id<MTLTexture> src, const char *path, int screen, const int crop[4]) {
    static int out_w = -1, out_h;
    if (out_w < 0) {
        out_w = 0;
        const char *e = getenv("DM_NVN_SHOT_OUT"); int w = 0, h = 0; char sep = 0, extra = 0;
        if (e && sscanf(e, "%d%c%d%c", &w, &sep, &h, &extra) == 3 && sep == 'x' && w > 0 && h > 0) { out_w = w; out_h = h; }
    }
    id<MTLTexture> read = src;
    NSUInteger r[4]; int cropped = screen && !out_w && present_crop_rect(src, crop, r) && (r[0] || r[1] || r[2] != src.width || r[3] != src.height);
    if ((out_w || cropped || !present_fmt_8bit(src.pixelFormat)) && screen) {
        NSUInteger ow = out_w ? (NSUInteger)out_w : src.width, oh = out_w ? (NSUInteger)out_h : src.height;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:ow height:oh mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate;
        id<MTLTexture> out = [g_dev newTextureWithDescriptor:d];
        if (!out) { MLOG("[RED] cannot create the screenshot output texture %lux%lu", (unsigned long)ow, (unsigned long)oh); return; }
        if (g_q4) { if (!present_offscreen_wait(src, crop, out)) return; }
        else { id<MTLCommandBuffer> cb = q_cb(); if (!present_encode(cb, src, out, crop)) return; [cb commit]; [cb waitUntilCompleted]; }
        read = out;
    }
    if (!present_fmt_8bit(read.pixelFormat)) { MLOG("[RED] screenshot does not support format %lu", (unsigned long)read.pixelFormat); return; }
    size_t w = read.width, h = read.height, row = w * 4;
    id<MTLBuffer> buf = [g_dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = q_cb();
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:read sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
              toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
    [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { MLOG("[RED] screenshot %s: Metal readback did not complete", path); return; }
    if (screen && read == src && t_present_origin_ll) {   // lower-left origin: the window image is stored bottom-up
        uint8_t *p = buf.contents, *tmp = malloc(row);
        if (tmp) { for (size_t y = 0; y < h / 2; y++) { memcpy(tmp, p + y * row, row); memcpy(p + y * row, p + (h - 1 - y) * row, row); memcpy(p + (h - 1 - y) * row, tmp, row); } free(tmp); } }
    int bgra = read.pixelFormat == MTLPixelFormatBGRA8Unorm || read.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGBitmapInfo bi = bgra ? (kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little) : (CGBitmapInfo)kCGImageAlphaNoneSkipLast;
    CGContextRef ctx = CGBitmapContextCreate(buf.contents, w, h, 8, row, cs, bi);
    CGImageRef img = ctx ? CGBitmapContextCreateImage(ctx) : NULL;
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, strlen(path), false);
    CGImageDestinationRef dst = url ? CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL) : NULL;
    // If any step yields null (directory does not exist / not writable, bitmap context cannot be created), report a failure and return; previously it went straight to CFRelease(NULL) and crashed in CFRelease.cold (hit during a 1952-wide TEXDUMP)
    int ok = 0;
    if (!ctx || !img || !dst) MLOG("[RED] screenshot %s failed: %s", path, !ctx ? "cannot create the bitmap context" : !img ? "cannot get the image" : "cannot write (directory missing or not writable)");
    else { CGImageDestinationAddImage(dst, img, NULL); ok = CGImageDestinationFinalize(dst); }
    if (dst) CFRelease(dst); if (url) CFRelease(url); CGImageRelease(img); CGContextRelease(ctx); CGColorSpaceRelease(cs);
    MLOG("screenshot %zux%zu format %lu → %s %s", w, h, (unsigned long)read.pixelFormat, path, ok ? "ok" : "failed");
}
// ---------- DM_NVN_TEXDUMP=frame number:path (%d in the path is replaced with "index*100+mip level"): save each color render target used by that frame as an image ----------
// Diagnostic: before the first render pass of the next frame is opened, wait for the GPU to finish, then draw each one (the mip level used by that frame) by full-screen sampling into RGBA8 and save as PNG (float formats are clamped to [0,1])
static long g_td_frame = -2; static const char *g_td_path; static NSMutableArray *g_td_list; static int g_td_done;
// DM_NVN_TEXDUMP=layers=<n>:path: the first frame with at least n draws into single layers of small (at most 64x64) array or cube texture levels, counted per pass or slice-merged layer
// (Breath of the Wild's cube map filter frame, every tenth: about 150 against 20): its targets are kept frame by frame and dumped when such a frame ends, the same frame with or without DM_NVN_SLICE_MERGE
static int g_td_layers, g_td_lcount; static long g_td_lframe = -1;
static void td_layer_count(id<MTLTexture> t, NSUInteger lv) { if (t && (t.textureType == MTLTextureType2DArray || t.textureType == MTLTextureTypeCube) && MAX(t.width >> lv, 1ul) <= 64) g_td_lcount++; }
static void td_dump(void);
// DM_NVN_TEXDUMP=size=WxH:path instead picks the frame by content: the first frame that opens a render pass whose first color attachment level is WxH (for one-off work whose frame differs between runs)
static unsigned g_td_w, g_td_h;
void td_note(MTL4RenderPassDescriptor *pd, NSUInteger nc) {
    if (g_td_frame == -2) { const char *e = getenv("DM_NVN_TEXDUMP"), *c = e ? strchr(e, ':') : NULL; g_td_frame = c ? atol(e) : -1; g_td_path = c ? c + 1 : NULL; g_td_list = [NSMutableArray array];
        if (c && !strncmp(e, "size=", 5) && sscanf(e + 5, "%ux%u", &g_td_w, &g_td_h) == 2) g_td_frame = LONG_MAX;
        if (c && !strncmp(e, "layers=", 7)) { g_td_layers = atoi(e + 7); g_td_frame = (long)atomic_load(&g_cur_frame); } }
    if (g_td_frame < 0 || g_td_done) return;
    long f = (long)atomic_load(&g_cur_frame);
    if (g_td_layers) {
        if (f != g_td_lframe) { if (g_td_lframe >= 0 && g_td_lcount >= g_td_layers) { MLOG("[texdump] frame %ld: %d draws into small array / cube layers", g_td_lframe, g_td_lcount); g_td_frame = g_td_lframe; td_dump(); return; }
            g_td_lframe = f; g_td_frame = f; g_td_lcount = 0; [g_td_list removeAllObjects]; }
        if (nc) td_layer_count(pd.colorAttachments[0].texture, pd.colorAttachments[0].level); }
    if (g_td_frame == LONG_MAX) { id<MTLTexture> t0 = nc ? pd.colorAttachments[0].texture : nil; NSUInteger lv = pd.colorAttachments[0].level;
        if (t0 && MAX(t0.width >> lv, 1ul) == g_td_w && MAX(t0.height >> lv, 1ul) == g_td_h) { g_td_frame = f; MLOG("[texdump] first %ux%u render target at frame %ld: dumping this frame", g_td_w, g_td_h, f); } }
    if (f > g_td_frame) { td_dump(); return; }
    if (f != g_td_frame) return;
    for (NSUInteger i = 0; i < nc && i < 8; i++) {
        id<MTLTexture> t = pd.colorAttachments[i].texture; if (!t) continue;
        uint64_t ser = i < (NSUInteger)R.rt.n && R.rt.color[i] ? R.rt.color[i]->serial : 0;
        NSUInteger lv = pd.colorAttachments[i].level, sl = t.textureType == MTLTextureType2DArray ? pd.colorAttachments[i].slice : 0;
        BOOL seen = NO; for (NSArray *e in g_td_list) if (e.count < 5 && [e[1] unsignedLongLongValue] == ser && [e[2] unsignedIntegerValue] == lv && [e[3] unsignedIntegerValue] == sl) seen = YES;
        if (!seen) [g_td_list addObject:@[t, @(ser), @(lv), @(sl)]];
    }
}
void td_note_layer(id<MTLTexture> t, uint64_t ser, NSUInteger lv, NSUInteger sl) {   // a slice-merged pass's other layers (see g_sm_plan)
    if (g_td_frame < 0 || g_td_done || g_td_frame == LONG_MAX || (long)atomic_load(&g_cur_frame) != g_td_frame || !t) return;
    if (g_td_layers) td_layer_count(t, lv);
    if (t.textureType != MTLTextureType2DArray) sl = 0;
    for (NSArray *e in g_td_list) if (e.count < 5 && [e[1] unsignedLongLongValue] == ser && [e[2] unsignedIntegerValue] == lv && [e[3] unsignedIntegerValue] == sl) return;
    [g_td_list addObject:@[t, @(ser), @(lv), @(sl)]];
}
// A diagnostic can run outside a submission. Retain the serial's owner before
// releasing the table lock, then take the package's current backing.
static id<MTLTexture> tex_raw(uint64_t serial) {
    os_unfair_lock_lock(&g_smu);
    id o = (__bridge id)own_peek_ref_locked(serial);
    os_unfair_lock_unlock(&g_smu);
    return [o isKindOfClass:[NvPkg class]] ? pkg_raw_texture(o, NULL, NULL) : o;
}
// The Mac's DM_CTL "texraw <serial> <path>" (hle_hid.c): level 0 of every slice (a cube's six faces) of the host texture behind a serial, raw, after the GPU finishes (header line: width height Metal format bytes per row, then the slice count when above one);
// for a texture that is no render target (a default texture, a lookup table) whose content a shader depends on
void dm_gfx_texraw(uint64_t serial, const char *path) {
    id<MTLTexture> t = tex_raw(serial);
    if (![t conformsToProtocol:@protocol(MTLTexture)]) { MLOG("[texraw] ser=%llu: no host texture", (unsigned long long)serial); return; }
    mtl_finish_gpu();
    if (t.storageMode == MTLStorageModeMemoryless || t.pixelFormat == MTLPixelFormatInvalid) return;
    NSUInteger w = t.width, h = t.height, row = w * 16, sz = row * h;   // 16 bytes a texel: a multiple of every uncompressed texel size
    int d3 = t.textureType == MTLTextureType3D;   // a 3D texture: every depth slice, as slices
    NSUInteger ns = d3 ? MAX(t.depth, 1u) : (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? 6 : 1) * MAX(t.arrayLength, 1u);   // every slice (a cube's six faces), one after another
    id<MTLBuffer> buf = [g_dev newBufferWithLength:sz * ns options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = q_cb(); id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    MTLBlitOption bo = t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;
    for (NSUInteger s = 0; s < ns; s++)
        [b copyFromTexture:t sourceSlice:d3 ? 0 : s sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, d3 ? s : 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:sz * s destinationBytesPerRow:row destinationBytesPerImage:sz options:bo];
    [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
    FILE *f = fopen(path, "wb"); if (f) { fprintf(f, "%lu %lu %lu %lu", (unsigned long)w, (unsigned long)h, (unsigned long)t.pixelFormat, (unsigned long)row); if (ns > 1) fprintf(f, " %lu", (unsigned long)ns); fputc('\n', f); fwrite(buf.contents, 1, sz * ns, f); fclose(f); }
    const uint8_t *p = buf.contents;
    MLOG("[texraw] ser=%llu %lux%lu format %lu type %lu → %s; first bytes %02x %02x %02x %02x %02x %02x %02x %02x", (unsigned long long)serial, (unsigned long)w, (unsigned long)h, (unsigned long)t.pixelFormat, (unsigned long)t.textureType, path, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
}
// The Mac's DM_CTL "texlist <NVN target>" (hle_hid.c): the registered textures of that target (2 = 3D), with their storage (guest address, size) and block-linear layout, for "memdump"
void dm_gfx_texlist(int target) {
    os_unfair_lock_lock(&g_rmu);
    for (int i = 0; i < g_ntreg; i++) { const tex_t *t = &g_treg[i].t; if (!g_treg[i].ok || t->d.target != target) continue;
        MLOG("[texlist] tid=%d ser=%llu target %d %ux%ux%u format %#x levels %u flags %#x storage %p size %#llx block height/depth log2 %u/%u", i, (unsigned long long)t->serial, t->d.target,
             t->d.width, t->d.height, t->d.depth, t->d.format, t->d.levels, t->d.flags, (void *)t->mem, (unsigned long long)t->L.size, t->L.tileH, t->L.tileD); }
    os_unfair_lock_unlock(&g_rmu);
}
// For the crash dump (crash.c) and DM_CTL addr: what is known of an address. Read without the locks (the process is going), so a table being changed at that moment may print nonsense.
// g_pools and g_treg are read through their current pointer and count; g_gww is guarded with os_unfair_lock_trylock(&g_gww_lk) (like nvn_vpool_note) so a concurrent realloc cannot fault
void dm_gfx_addr_note(uint64_t a, char *note, size_t n) {
    size_t k = 0; note[0] = 0;
    #define NOTE(...) do { if (k < n) { int w = snprintf(note + k, n - k, __VA_ARGS__); if (w > 0) k += (size_t)w; } } while (0)
    const pool_ent *pl = g_pools; int np = g_npool;
    for (int i = 0; pl && i < np; i++) if (a >= pl[i].lo && a < pl[i].hi) { NOTE(" memory pool %#lx..%#lx (+%#llx)", (unsigned long)pl[i].lo, (unsigned long)pl[i].hi, (unsigned long long)(a - pl[i].lo)); break; }
    const treg_t *tr = g_treg; int nt = g_ntreg, shown = 0;
    for (int i = 0; tr && i < nt && shown < 2; i++) { const tex_t *t = &tr[i].t; uint64_t m = (uint64_t)(uintptr_t)t->mem;
        if (tr[i].ok && m && a >= m && a < m + t->L.size) { NOTE(" texture ser=%llu %ux%u format %#x storage +%#llx", (unsigned long long)t->serial, t->d.width, t->d.height, t->d.format, (unsigned long long)(a - m)); shown++; } }
    uint64_t pg = a >> 12, done = atomic_load(&g_done); const gw_set *s = &g_gwx[gw_slot(pg)];
    uint64_t wf = 0; int shared = 0;
    for (int w = 0; w < GW_WAYS; w++) if (s->page[w] == pg && s->fence[w] > wf) wf = s->fence[w];
    if (g_um) { const um_ent *m = &g_um[um_slot(pg)]; if (m->page == pg && m->fence > wf) wf = m->fence; }
    if (s->over_fence > wf) { wf = s->over_fence; shared = 1; }
    if (wf) NOTE(" GPU write recorded on the page%s: fence %llu (completed %llu, last %llu)", shared ? " (shared set)" : "", (unsigned long long)wf, (unsigned long long)done, (unsigned long long)mtl_last_fence());
    if (os_unfair_lock_trylock(&g_gww_lk)) {
        int i = gwi_first(&g_gww, a);
        if (i < g_gww.n && a >= g_gww.v[i].lo && a < g_gww.v[i].hi)
            NOTE(" in a large GPU write %#llx..%#llx: fence %llu", (unsigned long long)g_gww.v[i].lo, (unsigned long long)g_gww.v[i].hi, (unsigned long long)g_gww.v[i].fence);
        os_unfair_lock_unlock(&g_gww_lk);
    } else {
        NOTE(" (large GPU writes busy)");
    }
    id<MTLBuffer> gm = g_gmem_buf;   // the raw global memory table (gmem_map): what a raw load or store of the address reaches
    if (gm) { const uint64_t *t = (const uint64_t *)gm.contents; int hit = 0;
        for (int k = 1; k < DMSH_GMEM_MAP_ENTRIES && t[(size_t)k * (DMSH_GMEM_MAP_ENTRY / 8)] != ~0ull; k++) { const uint64_t *e = t + (size_t)k * (DMSH_GMEM_MAP_ENTRY / 8); if (a >= e[0] && a < e[1]) { hit = k; break; } }
        if (hit) NOTE(" raw memory table entry %d", hit);
        else NOTE(" in no raw memory table entry (a raw load reads 0, a store is dropped)%s", addr_meets((uintptr_t)a, (uintptr_t)a + 1) ? "" : "; no pool address given in it"); }
    { char vn[200]; void nvn_vpool_note(uint64_t, char *, size_t); nvn_vpool_note(a, vn, sizeof vn); NOTE("%s", vn); }
    #undef NOTE
}
// The next frame's targets, on request (the Mac's DM_CTL "texdump <path>", hle_hid.c): the path is kept (strdup), the frame number is the one after the current
void dm_gfx_texdump_next(const char *path) {
    if (g_td_frame == -2) td_note(nil, 0);   // read DM_NVN_TEXDUMP first, so it does not override the request
    g_td_path = strdup(path); g_td_list = [NSMutableArray array]; g_td_done = 0; g_td_frame = (long)atomic_load(&g_cur_frame) + 1;
}
static void td_dump(void) {
    g_td_done = 1;
    if (__builtin_expect(g_nvrs_live != 0, 0) && g_cb) vrs_resolve_all();
    rp_end(); enc_close_blit();
    mtl_finish_gpu();
    static id<MTLRenderPipelineState> ps; static id<MTLSamplerState> sp;
    if (!ps) {
        static const char *src_msl =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "struct V { float4 p [[position]]; float2 uv; };\n"
            "vertex V vs(uint id [[vertex_id]]) { float2 uv = float2((id << 1) & 2, id & 2); V o; o.p = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); o.uv = uv; return o; }\n"
            "fragment float4 fs(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { float4 c = t.sample(s, in.uv); return float4(c.rgb, 1); }\n";
        NSError *e = nil; id<MTLLibrary> lib = dev_lib(@(src_msl), &e);
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"]; d.fragmentFunction = [lib newFunctionWithName:@"fs"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        ps = dev_rps(d, &e);
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new]; sp = [g_dev newSamplerStateWithDescriptor:sd];
        if (!ps) { MLOG("[RED] TEXDUMP pipeline failed %s", e.localizedDescription.UTF8String); return; }
    }
    MLOG("[texdump] frame %ld: %lu color targets", g_td_frame, (unsigned long)g_td_list.count);
    // DM_NVN_TEXRAW=index,...: save raw bytes by texture index (including 3D; file: %d in the path is replaced with the index, suffix .raw, first-line text header: width height depth format bytes-per-row)
    for (const char *q = getenv("DM_NVN_TEXRAW"); q && *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : q + strlen(q)) {
        if (!strncmp(q, "info", 4)) {   // DM_NVN_TEXRAW=info: the textures remembered by DM_NVN_TEXINFO
            static char buf[256]; size_t o = 0; for (int i = 0; i < g_texinfo_n; i++) o += snprintf(buf + o, sizeof buf - o, "%s%llu", i ? "," : "", (unsigned long long)g_texinfo_ser[i]);
            if (o) { static char env[300]; snprintf(env, sizeof env, "%s", buf); setenv("DM_NVN_TEXRAW", env, 1); q = getenv("DM_NVN_TEXRAW"); MLOG("[texraw] info → %s", q); } else continue;
        }
        uint64_t ser = (uint64_t)atoll(q);
        id<MTLTexture> t = tex_raw(ser);
        if (!t) { MLOG("[texraw] ser=%llu not in the serial table", ser); continue; }
        int bw, bh; NSUInteger w = t.width, h = t.height, dz = t.depth;
        size_t bpp = mtl_pf_bytes(t.pixelFormat); if (!bpp) bpp = 4; (void)bw; (void)bh;   // the texel size of the format (RG32 is 8 bytes; Depth32F_S8 depth plane is 4)
        size_t row = w * bpp, img = row * h;
        id<MTLBuffer> buf = [g_dev newBufferWithLength:img * dz options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = q_cb(); id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        MTLBlitOption bo = t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone;   // depth-stencil: the 32-bit float depth plane only
        [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, dz) toBuffer:buf destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:img options:bo];
        [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
        char path[1024]; snprintf(path, sizeof path, g_td_path, (int)ser); strlcat(path, ".raw", sizeof path);
        FILE *f = fopen(path, "wb"); if (f) { fprintf(f, "%lu %lu %lu %lu %zu\n", (unsigned long)w, (unsigned long)h, (unsigned long)dz, (unsigned long)t.pixelFormat, row); fwrite(buf.contents, 1, img * dz, f); fclose(f); }
        MLOG("[texraw] ser=%llu %lux%lux%lu format %lu → %s", ser, (unsigned long)w, (unsigned long)h, (unsigned long)dz, (unsigned long)t.pixelFormat, path);
    }
    for (NSArray *e in g_td_list) {
        id<MTLTexture> t = e[0]; uint64_t ser = [e[1] unsignedLongLongValue]; NSUInteger lv = [e[2] unsignedIntegerValue], sl = [e[3] unsignedIntegerValue];
        // 2D arrays are saved by the attached layer (file index ser*100 + layer*10 + level; layer 0 is named like 2D)
        if (t.textureType != MTLTextureType2D && t.textureType != MTLTextureType2DArray) { MLOG("[texdump] ser=%llu type %lu skipped", ser, (unsigned long)t.textureType); continue; }
        if (getenv("DM_NVN_SNAPRAW")) {   // Also save the raw bytes (converting an HDR target to an 8-bit image truncates; first-line text header: width height format bytes-per-row)
            NSUInteger rw = MAX(t.width >> lv, 1u), rh = MAX(t.height >> lv, 1u);
            size_t bpp = t.pixelFormat == MTLPixelFormatRGBA16Float ? 8 : t.pixelFormat == MTLPixelFormatRGBA32Float ? 16 : t.pixelFormat == MTLPixelFormatR16Float || t.pixelFormat == MTLPixelFormatR16Unorm ? 2 : 4;
            id<MTLBuffer> rb = [g_dev newBufferWithLength:rw * rh * bpp options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> rc = q_cb(); id<MTLBlitCommandEncoder> bb = [rc blitCommandEncoder];
            [bb copyFromTexture:t sourceSlice:0 sourceLevel:lv sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(rw, rh, 1) toBuffer:rb destinationOffset:0 destinationBytesPerRow:rw * bpp destinationBytesPerImage:rw * rh * bpp];
            [bb endEncoding]; [rc commit]; [rc waitUntilCompleted];
            char rp_[1024]; snprintf(rp_, sizeof rp_, g_td_path, (int)(ser * 100 + lv));
            if (e.count > 4) { char tail[64]; snprintf(tail, sizeof tail, "_s%03d", [e[4] intValue]); strlcat(rp_, tail, sizeof rp_); }   // TEXSNAP copies of one target: one file per pass
            strlcat(rp_, ".raw", sizeof rp_);
            FILE *f = fopen(rp_, "wb"); if (f) { fprintf(f, "%lu %lu %lu %zu\n", (unsigned long)rw, (unsigned long)rh, (unsigned long)t.pixelFormat, rw * bpp); fwrite(rb.contents, 1, rw * rh * bpp, f); fclose(f); }
        }
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:t.pixelFormat textureType:MTLTextureType2D levels:NSMakeRange(lv, 1) slices:NSMakeRange(sl, 1)];
        NSUInteger w = MAX(t.width >> lv, 1u), h = MAX(t.height >> lv, 1u);
        MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        od.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; od.storageMode = MTLStorageModePrivate;
        id<MTLTexture> o = [g_dev newTextureWithDescriptor:od];
        id<MTLCommandBuffer> cb = q_cb();
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = o; rp.colorAttachments[0].loadAction = MTLLoadActionDontCare; rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp];
        [en setRenderPipelineState:ps]; [en setFragmentTexture:v atIndex:0]; [en setFragmentSamplerState:sp atIndex:0];
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        char path[1024]; snprintf(path, sizeof path, g_td_path, (int)(ser * 100 + sl * 10 + lv));
        if (e.count > 4) { snprintf(path, sizeof path, g_td_path, 0); char *dot = strrchr(path, '.'); char ext[16] = ""; if (dot) { strlcpy(ext, dot, sizeof ext); *dot = 0; }
            char tail[64]; snprintf(tail, sizeof tail, "_s%03d_%llu_%lu%s", [e[4] intValue], (unsigned long long)ser, (unsigned long)lv, ext); strlcat(path, tail, sizeof path); }   // TEXSNAP copy
        MLOG("[texdump] ser=%llu lv=%lu layer %lu format %lu %lux%lu", ser, (unsigned long)lv, (unsigned long)sl, (unsigned long)t.pixelFormat, (unsigned long)w, (unsigned long)h);
        shot(o, path, 0, NULL);
    }
    [g_td_list removeAllObjects];
}
// DM_NVN_TEXSNAP=in-frame index,... (together with the frame number and path of DM_NVN_TEXDUMP): as soon as these render passes end, copy their color attachments and save them together with the end-of-frame dump
// (the same target is often cleared and reused within a frame, so the end-of-frame state cannot reflect the output of intermediate passes); saved as <TEXDUMP path with %d = 0>_s<in-frame index>_<serial>_<level>.png
static int g_ts_idx[64], g_ts_n = -1, g_ts_on; static uint64_t g_ts_first, g_ts_curf = ~0ull;
static __strong id<MTLTexture> g_ts_att[8]; static uint64_t g_ts_ser[8]; static NSUInteger g_ts_lv[8]; static int g_ts_na;
void ts_note(MTL4RenderPassDescriptor *pd, NSUInteger nc) {
    if (g_ts_n < 0) { g_ts_n = 0; const char *e = getenv("DM_NVN_TEXSNAP");
        for (const char *q = e; q && *q && g_ts_n < 64; q = strchr(q, ',') ? strchr(q, ',') + 1 : q + strlen(q)) g_ts_idx[g_ts_n++] = atoi(q); }
    g_ts_on = 0; if (!g_ts_n || g_td_frame < 0 || g_td_done) return;
    uint64_t f = atomic_load(&g_cur_frame); if (f != g_ts_curf) { g_ts_curf = f; g_ts_first = g_stat_pass; }
    if ((long)f != g_td_frame) return;
    int idx = (int)(g_stat_pass - g_ts_first); for (int i = 0; i < g_ts_n; i++) if (g_ts_idx[i] == idx) g_ts_on = idx + 1;
    g_ts_na = 0; if (!g_ts_on) return;
    for (NSUInteger i = 0; i < nc && i < 8; i++) { id<MTLTexture> t = pd.colorAttachments[i].texture; if (!t) continue;
        g_ts_att[g_ts_na] = t; g_ts_ser[g_ts_na] = R.rt.color[i] ? R.rt.color[i]->serial : 0; g_ts_lv[g_ts_na] = pd.colorAttachments[i].level; g_ts_na++; }
}
void ts_after(void) {
    if (!g_ts_on) return;
    // The copy goes into the replay stream (Metal 4 copy encoder, after the pass that just ended). A command buffer of the classic queue, committed here, ran before the
    // Metal 4 command buffer holding the pass was even committed, so every snapshot showed the attachments as they were before the pass (found on Tears of the Kingdom)
    for (int i = 0; i < g_ts_na; i++) {
        id<MTLTexture> t = g_ts_att[i]; if (t.textureType != MTLTextureType2D && t.textureType != MTLTextureType2DArray) continue;   // 2D arrays take slice 0
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t.pixelFormat width:t.width height:t.height mipmapped:t.mipmapLevelCount > 1];
        d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate; d.mipmapLevelCount = t.mipmapLevelCount;
        id<MTLTexture> c = [g_dev newTextureWithDescriptor:d]; if (!c) continue; res_add(c);
        NSUInteger lv = g_ts_lv[i], w = MAX((NSUInteger)1, t.width >> lv), h = MAX((NSUInteger)1, t.height >> lv);
        enc_b_copy_texture(blit(), t, 0, lv, MTLOriginMake(0, 0, 0), MTLSizeMake(w, h, 1), c, 0, lv, MTLOriginMake(0, 0, 0));
        [g_td_list addObject:@[c, @(g_ts_ser[i]), @(g_ts_lv[i]), @0, @(g_ts_on - 1)]];   // the end-of-frame fields (texture, serial, level, layer) plus the in-frame pass index: saved as <path with %d = 0>_s<index>_<serial>_<level>.png
    }
    g_ts_on = 0;
}
// Ring of actual presentation times: present sequence number -> presentedTime (seconds; -1 = dropped by the system, not presented)
#define PRING NVN_PRESENT_HISTORY_CAP
static nvn_present_history g_present_history = NVN_PRESENT_HISTORY_INIT;
// Get the actual presentation time of the nth present (returns 0 if not ready or overwritten, -1 if dropped)
double mtl_presented_time(uint64_t n) { return nvn_present_history_get(&g_present_history, n); }
void mtl_frame_pacing_times(uint64_t n, uint64_t since, double *a, double *b) { nvn_present_history_pacing(&g_present_history, n, since, a, b); }
// The screen's progress, for the acquire's wait without the display link (mtl_present_screen_wait, DM_PRESENT_DEPTH) and the queue-to-screen statistics: by ticket, when the game
// queued the present (CACurrentMediaTime, the presentedTime base), and the newest ticket the system has reported shown or dropped (the drawable's presented handler, on a system thread)
static double g_pres_tin[PRING];
static _Atomic uint64_t g_pres_seen, g_sdw_n, g_sdw_ns, g_sdw_to;   // the newest ticket seen; the acquires that waited for the screen, their time, and those that timed out
static int g_sdw_depth = -1;
static uint64_t g_pres_frm[PRING];   // by ticket: the game frame its present was recorded in (pq_item.frame)
static _Atomic uint64_t g_rec_frame, g_seen_frame;   // the frame of the game's newest recorded present (mtl_present_recorded, the game's thread) and of the newest present shown or dropped
void mtl_present_recorded(uint64_t frame) { uint64_t w = atomic_load(&g_rec_frame); while (frame > w && !atomic_compare_exchange_weak(&g_rec_frame, &w, frame)) {} }
static void pres_seen_frame(uint64_t fr) {
    uint64_t w = atomic_load(&g_seen_frame);
    while (fr > w && !atomic_compare_exchange_weak(&g_seen_frame, &w, fr)) {}
    pthread_mutex_lock(&g_pq_mu); pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu);
}
static void pres_seen(uint64_t pn, double tt) {
    uint64_t was = atomic_load(&g_pres_seen);
    while (pn > was && !atomic_compare_exchange_weak(&g_pres_seen, &was, pn)) {}
    { uint64_t fr = g_pres_frm[pn % PRING], w = atomic_load(&g_seen_frame); while (fr > w && !atomic_compare_exchange_weak(&g_seen_frame, &w, fr)) {} }
    pthread_mutex_lock(&g_pq_mu); pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu);
    double lagms = tt > 0 ? (CACurrentMediaTime() - tt) * 1e3 : -1;   // how late the presented handler runs after the frame reached the screen
    double tin = g_pres_tin[pn % PRING];
    if (!(tt > 0) || !(tin > 0) || tt < tin) return;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static double lat[300], lag[300]; static int n; static uint64_t n0, ns0, to0;
    pthread_mutex_lock(&mu);
    lag[n] = lagms; lat[n++] = (tt - tin) * 1e3;
    if (n == 300) {
        for (int i = 1; i < n; i++) { double x = lat[i]; int j = i - 1; while (j >= 0 && lat[j] > x) { lat[j + 1] = lat[j]; j--; } lat[j + 1] = x; }
        for (int i = 1; i < n; i++) { double x = lag[i]; int j = i - 1; while (j >= 0 && lag[j] > x) { lag[j + 1] = lag[j]; j--; } lag[j + 1] = x; }
        uint64_t wn = atomic_load(&g_sdw_n), wns = atomic_load(&g_sdw_ns), wto = atomic_load(&g_sdw_to);
        MLOG("present: game enqueue to screen p50 %.1f ms, p95 %.1f, max %.1f over 300 frames shown (ticket %llu); waits for the screen at acquire (DM_PRESENT_DEPTH %d): %llu, %.2f ms a frame, %llu timed out; presented handlers run %.1f ms (p50) / %.1f (p95) after the frame reached the screen",
             lat[149], lat[284], lat[299], (unsigned long long)pn, g_sdw_depth, (unsigned long long)(wn - n0), (wns - ns0) / 1e6 / 300, (unsigned long long)(wto - to0), lag[149], lag[284]);
        n0 = wn; ns0 = wns; to0 = wto; n = 0;
    }
    pthread_mutex_unlock(&mu);
}
// Ring of the display-link tick that took each present (written on the display-link callback thread, read 8 presents later for DM_NVN_TSV, as the presentation history): its target display time
// (seconds, CACurrentMediaTime base), how long before it the callback ran, the callbacks since the previous present's (1 = no tick without a frame) and the longest interval between them
int mtl_link_tick(uint64_t n, double *target, double *lead_ms, int *ticks, double *gap_ms) {
    nvn_link_time e; if (!nvn_link_history_get(&g_present_history, n, &e)) return 0;
    *target = e.target; *lead_ms = e.lead_ms; *ticks = e.ticks; *gap_ms = e.gap_ms; return 1;
}
// How long the n-th present's command buffer waited on the queue: its GPU start after its commit (ms, from its commit feedback); 0 = not known (not committed, not completed yet, or overwritten)
int mtl_present_queue_ms(uint64_t n, double *ms) { return nvn_queue_history_get(&g_present_history, n, ms); }
static _Atomic uint64_t g_drawable_ns;   // Accumulated wall clock waiting for nextDrawable in present (timing instrumentation)
uint64_t mtl_drawable_ns_take(void) { return atomic_exchange(&g_drawable_ns, 0); }
// Maximum refresh rate (Hz) of the screen when there is a window; returns 0 without a window. Mac uses CoreGraphics display modes (thread-safe C interface; the present configuration is read on the game thread)
int mtl_display_hz(void) {
    if (!front_metal_layer()) return 0;
#if TARGET_OS_OSX
    CGDisplayModeRef m = CGDisplayCopyDisplayMode(CGMainDisplayID());
    double hz = m ? CGDisplayModeGetRefreshRate(m) : 0; if (m) CGDisplayModeRelease(m);
    return (int)(hz + 0.5);
#else
    int hz = front_screen_max_fps(); return hz > 0 ? hz : 60;   // front_ios.m reads it on the main thread (UIKit is main-thread only, and UIScreen.mainScreen is deprecated); 60 until read
#endif
}
static _Atomic uint64_t g_present_stall_ns;   // For unit tests: an extra pause before each present on the present thread (simulating a drawable that stays unavailable)
void mtl_present_test_stall(uint64_t ns) { g_present_stall_ns = ns; }
// For unit tests: each present's drawable wait is preceded by a wait for g_present_hold to reach this value (a drawable the display has not released yet); 0 = none.
// Set between presents only
static id<MTLSharedEvent> g_present_hold; static _Atomic uint64_t g_present_hold_v;
void mtl_present_test_hold(id<MTLSharedEvent> ev, uint64_t v) {
    if (!ev) { atomic_store(&g_present_hold_v, 0); g_present_hold = nil; return; }
    g_present_hold = ev; atomic_store(&g_present_hold_v, v);
}
// ---------- HDR output (DM_HDR=1 or 2) ----------
// DM_HDR (the launcher's HDR): 0 Off, the SDR present; 1 BT.2446, the inverse tone map for every game: vi always reports SDR, so each game renders SDR; 2 Game's HDR, a game
// that renders HDR when vi reports it does so (the PQ route) and every other window takes the inverse tone map. Either needs a screen with EDR headroom, else the present stays SDR.
// The present draws the window by one of four routes (present.metal), chosen at every present from the window's format, the format of the texture it draws into and vi's last
// answer to the game when the game queued the frame: a window and a drawable that change format on different frames (the game recreates its window, the front end reconfigures
// its layer on its main thread) get the right decode on every frame.
//   8-bit window   -> 8-bit drawable: ROUTE_COPY, the bytes as they are (the SDR present, DM_HDR off)     -> RGBA16Float: ROUTE_ITM, sRGB decode and BT.2446-A
//   PQ window      -> 8-bit drawable: ROUTE_PQ_SDR (an SDR screen, screenshots)                           -> RGBA16Float: ROUTE_PQ_LINEAR, linear BT.709 with paper white at 1.0
// A PQ window is a 10-bit one (RGB10A2, BGR10A2) that the game queued while vi's last answer to it was HDR output (mtl_hdr_vi): Ocarina of Time recreates its window as RGB10A2
// (NVN 0x3d) and writes PQ BT.2100 there once vi reports HDR, and an 8-bit one again when it reports SDR. A 10-bit window queued after an SDR answer is taken as 8-bit values.
// The layer (front_layer_hdr): RGBA16Float with extended range content and no EDR metadata, so the system applies no tone map and clips at the screen's headroom, in
// kCGColorSpaceExtendedLinearSRGB for both HDR routes. The front end labels the SDR layer (BGRA8Unorm) kCGColorSpaceSRGB when it is made and whenever it leaves HDR, so its sRGB
// bytes are colour-matched to the screen; both HDR routes write linear BT.709 values into kCGColorSpaceExtendedLinearSRGB, which shows them as the SDR layer shows its bytes. A PQ window is
// converted from BT.2020 to BT.709 and keeps the negative values of a colour outside BT.709 (Mario Kart World, Donkey Kong Bananza), which that extended colour space shows as drawn;
// clipped at 0, as before, about 2 % of Mario Kart World's title frame moved by a ΔE_ITP above 10 (docs/reference/rendering.md, HDR output). Not a PQ layer (RGB10A2 with ITUR_2100_PQ): there EDR 1.0 is fixed at 100 nits and the output scale is
// ignored for normalized formats (CAEDRMetadata.h), so the paper white vi reports could not be the screen's SDR white. EDR 1.0 is that paper white, MTL_HDR_PAPER_WHITE: vi's peak is
// the screen's headroom x 203 nits, so the game's own tone map targets the range the screen has now
enum { ROUTE_COPY, ROUTE_ITM, ROUTE_PQ_LINEAR, ROUTE_PQ_SDR, ROUTE_N };
static const char *const k_route_fn[ROUTE_N] = {"fs", "fs_hdr_itm", "fs_pq_linear", "fs_pq_to_sdr"};
enum { HDR_LAYER_SDR, HDR_LAYER_HDR };   // front_layer_hdr's modes (front.h)
// DM_HDR as 0, 1 or 2 (anything else is 0): read from the launch environment until a front end's menu or DM_CTL overrides it atomically (no concurrent setenv)
static _Atomic int g_hdr_req = -1;
static int hdr_mode_parse(const char *e) { return e && (!strcmp(e, "1") || !strcmp(e, "2")) ? e[0] - '0' : 0; }
static int hdr_mode(void) { int m = atomic_load_explicit(&g_hdr_req, memory_order_relaxed); return m >= 0 ? m : hdr_mode_parse(getenv("DM_HDR")); }
void mtl_hdr_set_requested(int mode) { atomic_store_explicit(&g_hdr_req, mode >= 0 && mode <= 2 ? mode : 0, memory_order_relaxed); }
// Screen filter (DM_PRESENT_FILTER): off by default; applied in the present pass across NVN, Vulkan, and OpenGL, and switchable while the game runs without restarting.
static const char *const k_present_filter_keys[MTL_PRESENT_FILTER_N] = {
    "off", "sharp", "cas", "crt", "crt_flat", "lcd", "dmg", "gba", "vhs", "vibrance", "warm", "mono"
};
static const char *const k_present_filter_labels[MTL_PRESENT_FILTER_N] = {
    "Off", "Sharp Pixel", "CAS Sharpen", "CRT Scanlines", "CRT Flat (PVM)", "LCD Grid",
    "Game Boy DMG", "GBA SP", "VHS Retro", "Vibrance", "Warm Cinema", "Noir (B&W)"
};
static _Atomic int g_present_filter = -1;
int mtl_present_filter_count(void) { return MTL_PRESENT_FILTER_N; }
int mtl_present_filter_parse(const char *s) {
    if (!s || !*s) return -1;
    if (!strcmp(s, "0")) return MTL_PRESENT_FILTER_OFF;
    for (int i = 0; i < MTL_PRESENT_FILTER_N; i++) if (!strcasecmp(s, k_present_filter_keys[i])) return i;
    return -1;
}
const char *mtl_present_filter_key(int mode) {
    return (mode >= 0 && mode < MTL_PRESENT_FILTER_N) ? k_present_filter_keys[mode] : k_present_filter_keys[0];
}
const char *mtl_present_filter_label(int mode) {
    return (mode >= 0 && mode < MTL_PRESENT_FILTER_N) ? k_present_filter_labels[mode] : k_present_filter_labels[0];
}
int mtl_present_filter_get(void) {
    int m = atomic_load_explicit(&g_present_filter, memory_order_relaxed);
    if (m >= 0) return m;
    const char *e = getenv("DM_PRESENT_FILTER");
    int v = MTL_PRESENT_FILTER_OFF;
    if (e && *e) {
        int p = mtl_present_filter_parse(e);
        if (p >= 0) v = p;
        else MLOG("[RED] DM_PRESENT_FILTER=%s: unknown screen filter; keeping off", e);
    }
    int exp = -1;
    if (atomic_compare_exchange_strong_explicit(&g_present_filter, &exp, v, memory_order_relaxed, memory_order_relaxed)) {
        if (v != MTL_PRESENT_FILTER_OFF) MLOG("present filter (DM_PRESENT_FILTER): %s (%s)", k_present_filter_labels[v], k_present_filter_keys[v]);
        return v;
    }
    return exp;
}
void mtl_present_filter_set(int mode) {
    int v = (mode >= 0 && mode < MTL_PRESENT_FILTER_N) ? mode : MTL_PRESENT_FILTER_OFF;
    atomic_store_explicit(&g_present_filter, v, memory_order_relaxed);
}
int mtl_present_filter_next(int mode) {
    return (mode >= 0 && mode < MTL_PRESENT_FILTER_N) ? (mode + 1) % MTL_PRESENT_FILTER_N : MTL_PRESENT_FILTER_OFF;
}
// Whether the game can render HDR itself: its modules import nn::vi::QueryDisplayHdrStatus (dm_game_imports: main and the NROs), the call a game makes to learn the display
// has HDR. Worked out at the first call and kept: the modules are loaded before the front end starts (main.c host_preload, then front_run), and dm_game_imports counts the
// game's NROs loaded or not. A game without it takes the inverse tone map when Game's HDR is asked for (logged at the first present with DM_HDR set, hdr_layer_update)
// mtl_hdr_game_native() is defined just above #include "nvn_present.inc" in nvn_mtl.m.
// The mode the menus show and the present runs, from the one asked for (DM_HDR): Game's HDR for a game that cannot render HDR is BT.2446. A screen without EDR headroom
// presents SDR whatever the mode, which is kept for a screen that has it (hdr_layer_want, mtl_hdr_vi)
int mtl_hdr_mode_shown(int requested, int game_native) { return requested == 2 && !game_native ? 1 : requested >= 0 && requested <= 2 ? requested : 0; }
// Whether a mode can be chosen (the Mac's HDR menu): Off always; the HDR modes need a screen with EDR headroom, Game's HDR a game that renders HDR too
int mtl_hdr_mode_allowed(int mode, int game_native, int screen_edr) { return mode == 0 || (screen_edr && (mode == 1 || (mode == 2 && game_native))); }
// The next mode a cycling shortcut takes (Off, BT.2446, Game's HDR, Off, ...), skipping those not allowed; the shown mode when no other is allowed, and on a screen without
// EDR headroom, where the chosen mode is kept for the next EDR screen (the shortcut is not offered there)
int mtl_hdr_mode_next(int shown, int game_native, int screen_edr) {
    if (!screen_edr) return shown;
    for (int i = 1; i <= 3; i++) { int m = (shown + i) % 3; if (mtl_hdr_mode_allowed(m, game_native, screen_edr)) return m; }
    return shown;
}
int mtl_hdr_requested(void) { return hdr_mode(); }
// vi's last answer to the game (mtl_hdr_vi): 1 HDR output, 0 SDR. It is read on the game's thread when the game queues a present (nvn_queue_present into nq_node.present_flags;
// mtl_present_ext at its entry) and travels with the frame (pq_item.flags) to present_now, which sets t_present_vi for its thread, so a frame still queued when the answer
// changes keeps the decode it was rendered for. A route chosen on another thread takes the last answer
static _Atomic int g_hdr_vi_on;
static __thread int t_present_vi = -1;
int mtl_hdr_vi_answer(void) { return atomic_load_explicit(&g_hdr_vi_on, memory_order_relaxed); }
static int present_vi_hdr(void) { return t_present_vi >= 0 ? t_present_vi : atomic_load_explicit(&g_hdr_vi_on, memory_order_relaxed); }
static int present_src_pq(MTLPixelFormat pf) { return (pf == MTLPixelFormatRGB10A2Unorm || pf == MTLPixelFormatBGR10A2Unorm) && present_vi_hdr(); }
static int present_route(MTLPixelFormat src, MTLPixelFormat dst) {
    int pq = present_src_pq(src);
    if (src == MTLPixelFormatRGBA16Float && hdr_mode()) RED_ONCE(179, "present: a RGBA16Float window (scRGB) is not supported by the HDR present; its values are shown as 8-bit ones");
    if (dst == MTLPixelFormatRGBA16Float) return pq ? ROUTE_PQ_LINEAR : ROUTE_ITM;
    return pq ? ROUTE_PQ_SDR : ROUTE_COPY;
}
// The screen's EDR headroom, pushed by the front end (mtl_present_edr: front_mac.m screen_refresh, front_ios.m every 32 presents through front_edr_poll): potential, the most the
// screen can show (above 1.0 on an EDR screen), and live, what it shows now (on the Mac above 1.0 only while some layer wants extended range content). Under g_hdr_mu
static pthread_mutex_t g_hdr_mu = PTHREAD_MUTEX_INITIALIZER;
static float g_edr_pot, g_edr_live; static int g_edr_pushed;
static int g_hdr_cap = -1, g_hdr_cap_raw; static uint64_t g_hdr_cap_since;   // whether the screen has EDR headroom, debounced: a change counts once it has held for a second
static double g_hdr_s; static uint64_t g_hdr_s_at;   // the live headroom smoothed, and when (hdr_headroom_locked)
static double g_hdr_test_peak;   // t_present_crop: the headroom the routes take instead of the screen's (0 = the screen's)
void mtl_present_edr(float potential, float live) {
    pthread_mutex_lock(&g_hdr_mu);
    int changed = !g_edr_pushed || (potential > 1.0f) != (g_edr_pot > 1.0f);
    g_edr_pot = potential; g_edr_live = live; g_edr_pushed = 1;
    pthread_mutex_unlock(&g_hdr_mu);
    if (changed && hdr_mode()) MLOG("HDR: the screen's EDR headroom is %.2f at most, %.2f now", potential, live);
}
static int hdr_capable_locked(uint64_t now) {
    if (!g_edr_pushed) return 0;   // no front end yet (headless, before the window): SDR, decided once it pushes
    int raw = g_edr_pot > 1.0f;
    if (g_hdr_cap < 0) { g_hdr_cap = g_hdr_cap_raw = raw; g_hdr_cap_since = now; return raw; }
    if (raw != g_hdr_cap_raw) { g_hdr_cap_raw = raw; g_hdr_cap_since = now; }
    if (raw != g_hdr_cap && now - g_hdr_cap_since >= 1000000000ull) {
        g_hdr_cap = raw; MLOG("HDR: the screen %s EDR headroom (%.2f at most)", raw ? "has" : "has no", g_edr_pot);
    }
    return g_hdr_cap;
}
// The live headroom as vi and the inverse tone map take it: a fall at once (the screen clips above it), a rise over about half a second (exponential, 0.125 s), and in steps of
// 5 % rounded down, so the game's peak does not move with every small change. 1.0 at least: below it the screen shows less than its SDR white, which no EDR value means
static double hdr_headroom_locked(uint64_t now) {
    double live = g_edr_live > 1.0f ? g_edr_live : 1.0;
    if (!g_hdr_s_at || live <= g_hdr_s) g_hdr_s = live;
    else { g_hdr_s += (live - g_hdr_s) * (1 - exp(-(double)(now - g_hdr_s_at) / 1e9 / 0.125)); if (live - g_hdr_s < live * 0.005) g_hdr_s = live; }
    g_hdr_s_at = now;
    double q = pow(1.05, floor(log(g_hdr_s) / log(1.05) + 1e-9));
    static uint64_t logged_at; static double logged = -1;   // a change logged at most once a second (the headroom ramps up over a second or two once the layer wants EDR)
    if (q != logged && now - logged_at >= 1000000000ull && hdr_mode()) { MLOG("HDR: headroom taken as %.2f (the screen's now %.2f)", q, live); logged = q; logged_at = now; }
    return q;
}
static int hdr_capable(void) { pthread_mutex_lock(&g_hdr_mu); int c = hdr_capable_locked(now_ns()); pthread_mutex_unlock(&g_hdr_mu); return c; }
// vi::QueryDisplayHdrStatus (hle_vi.c): HDR output with DM_HDR=2 (Game's HDR) on a screen with EDR headroom, the peak in nits being the live headroom x MTL_HDR_PAPER_WHITE; SDR
// with DM_HDR=1 (BT.2446, the inverse tone map for every game) and on a screen without headroom. The peak stays in PQ's range (10000 nits)
int mtl_hdr_vi(uint16_t *peak) {
    *peak = 0;
    int edr = 0; double nits = 0;
    if (hdr_mode() == 2) {
        pthread_mutex_lock(&g_hdr_mu);
        uint64_t now = now_ns(); edr = hdr_capable_locked(now);
        if (edr) nits = hdr_headroom_locked(now) * MTL_HDR_PAPER_WHITE;
        pthread_mutex_unlock(&g_hdr_mu);
    }
    atomic_store_explicit(&g_hdr_vi_on, edr, memory_order_relaxed);
    if (edr) *peak = (uint16_t)fmin(fmax(round(nits), 1), 10000);
    return edr;
}
// The inverse tone map's peak L_HDR in nits: what the screen shows now, the live headroom x the paper white, so white reaches the screen's peak; at most PQ's range (10000
// nits, a headroom above 49), which is also BT.2446's
#define HDR_ITM_MAX 10000.0
static double hdr_itm_lhdr(void) {
    double h = g_hdr_test_peak;
    if (!(h > 0)) { pthread_mutex_lock(&g_hdr_mu); h = hdr_headroom_locked(now_ns()); pthread_mutex_unlock(&g_hdr_mu); }
    return fmin(HDR_ITM_MAX, fmax(h, 1.0) * MTL_HDR_PAPER_WHITE);
}
// The present pass's 16 constants (present.metal Crop): the crop rectangle of tex and its edges clamped to texel centres (r: x, y, w, h), flipped for the lower-left origin; for
// ROUTE_ITM the BT.2446 terms of L_HDR (mtld3d hdr_uniforms: L_HDR, p_hdr = 1 + 32 (L_HDR / 10000)^(1/2.4), log2 p_hdr, 1 / (p_hdr - 1)); pq.x = paper white, pq.y = screen filter
// mode (MTL_PRESENT_FILTER_*), pq.zw = logical cropped source dimensions before any MetalFX upscale (so CRT scanlines and LCD grid stay aligned to the game's resolution).
static void present_uniforms(float u[PRESENT_UNIFORMS], id<MTLTexture> tex, const NSUInteger r[4], int flipped, int route, int flt, NSUInteger src_cw, NSUInteger src_ch) {
    NSUInteger tw = tex.width, th = tex.height, cx = r[0], cy = r[1], cw = r[2], ch = r[3];
    memset(u, 0, sizeof(float) * PRESENT_UNIFORMS);
    u[0] = (float)cx / tw; u[1] = (float)cy / th; u[2] = (float)cw / tw; u[3] = (float)ch / th;
    u[4] = (cx + 0.5f) / tw; u[5] = (cy + 0.5f) / th; u[6] = (cx + cw - 0.5f) / tw; u[7] = (cy + ch - 0.5f) / th;
    if (flipped) { u[1] += u[3]; u[3] = -u[3]; }   // lower-left origin: the window image is stored bottom-up
    if (route == ROUTE_ITM) {
        double l = hdr_itm_lhdr(), p = 1 + 32 * pow(l / 10000, 1 / 2.4);
        static _Atomic uint64_t logged_at; static _Atomic uint32_t logged; uint64_t now = now_ns();   // a change logged at most once a second
        if ((uint32_t)l != atomic_load(&logged) && now - atomic_load(&logged_at) >= 1000000000ull) {
            atomic_store(&logged, (uint32_t)l); atomic_store(&logged_at, now);
            MLOG("HDR: BT.2446 inverse tone map, L_HDR %.0f nits (white at %.2f x SDR white; %s)", l, l / MTL_HDR_PAPER_WHITE,
                 l >= HDR_ITM_MAX ? "the PQ limit of 10000 nits" : "the screen's headroom x 203"); }
        u[8] = (float)l; u[9] = (float)p; u[10] = (float)log2(p); u[11] = (float)(1 / (p - 1));
    }
    u[12] = MTL_HDR_PAPER_WHITE;
    u[13] = (float)flt;
    u[14] = (float)(src_cw ? src_cw : cw);
    u[15] = (float)(src_ch ? src_ch : ch);
}
// The layer the present wants (front_layer_hdr): HDR with DM_HDR=1 or 2 on a screen with EDR headroom, one layer for both HDR routes
static int hdr_layer_want(void) { return !hdr_mode() || !hdr_capable() ? HDR_LAYER_SDR : HDR_LAYER_HDR; }
__attribute__((weak)) void front_layer_hdr(int mode) { (void)mode; }   // front_mac.m, front_ios.m; graphics unit tests have none
__attribute__((weak)) void front_edr_poll(void) {}                   // the same
// At each present with DM_HDR=1 or 2 (present_now, on the present thread): the screen's headroom asked for every 32 presents, and a new layer mode once it is wanted at two presents
// in a row. DM_HDR turned off asks for the SDR layer again. While the HDR layer is wanted, the window's HDR route (PQ or the inverse tone map) is logged when it changes. In
// Game's HDR, a game that vi told HDR and that still presents an 8-bit window 600 presents later stays on the inverse tone map of that window; that is logged once
static void hdr_layer_update(MTLPixelFormat src) {
    static int asked = HDR_LAYER_SDR, last = HDR_LAYER_SDR, sdr_told, native_told, route_was = -1; static unsigned polls; static uint32_t native_8bit;
    int on = hdr_mode();
    if (on && polls++ % 32 == 0) front_edr_poll();
    if (on && !native_told) { native_told = 1; int v = mtl_hdr_game_native();
        MLOG("HDR: the game %s nn::vi::QueryDisplayHdrStatus: %s", v ? "imports" : "does not import", v ? "Game's HDR offered" : "Game's HDR runs as BT.2446"); }
    native_8bit = hdr_mode() == 2 && present_vi_hdr() && present_fmt_8bit(src) ? native_8bit + 1 : 0;
    if (native_8bit == 600 && !sdr_told) { sdr_told = 1; MLOG("HDR: Game's HDR, but the game still presents an 8-bit window 600 presents after vi reported HDR: that window takes the inverse tone map"); }
    int want = on ? hdr_layer_want() : HDR_LAYER_SDR, again = want == last; last = want;
    // the HDR route present_route takes into the HDR layer's RGBA16Float drawable; none while the layer is SDR (a screen without EDR headroom: the copy or PQ-to-SDR route)
    int route = want == HDR_LAYER_HDR ? present_route(src, MTLPixelFormatRGBA16Float) : -1;
    if (route != route_was && route >= 0) MLOG("HDR: the window (format %lu) takes %s", (unsigned long)src, route == ROUTE_PQ_LINEAR ? "the PQ route (PQ decode, BT.2020 to BT.709)" : "the BT.2446 inverse tone map");
    route_was = route;
    if (want == asked || !again) return;
    MLOG("HDR: the layer %s (window format %lu)", want == HDR_LAYER_HDR ? "RGBA16Float, extended range, extended linear sRGB" : "BGRA8, SDR", (unsigned long)src);
    asked = want; front_layer_hdr(want);
}
// The present's pipelines, by drawable format and route, made once each and kept (several threads present or capture: the present thread, the display link's, screenshots and
// whole-window captures); the sampler once
static pthread_mutex_t g_present_pso_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *g_present_pso;
static id<MTLSamplerState> g_blit_samp;
static uint64_t g_present_pso_made;   // pipelines made (t_present_crop)
static id<MTLRenderPipelineState> present_pipeline(MTLPixelFormat format, int route) {
    NSNumber *key = @((uint64_t)format << 8 | (uint64_t)route);
    pthread_mutex_lock(&g_present_pso_mu);
    id<MTLRenderPipelineState> ps = g_present_pso[key];
    if (!ps) {
        NSError *e = nil;
        id<MTLLibrary> lib = host_lib("present", &e);
        if (!lib) MDIE("present shader compile failed %s", e.localizedDescription.UTF8String);
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"]; pd.fragmentFunction = [lib newFunctionWithName:@(k_route_fn[route])];
        pd.colorAttachments[0].pixelFormat = format;
        ps = dev_rps(pd, &e);
        if (!ps) MDIE("present pipeline %s for format %lu failed %s", k_route_fn[route], (unsigned long)format, e.localizedDescription.UTF8String);
        if (!g_present_pso) g_present_pso = [NSMutableDictionary dictionary];
        g_present_pso[key] = ps; g_present_pso_made++;
        if (!g_blit_samp) {
            MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new]; sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear; sd.supportArgumentBuffers = YES;
            g_blit_samp = [g_dev newSamplerStateWithDescriptor:sd];
        }
    }
    pthread_mutex_unlock(&g_present_pso_mu);
    return ps;
}
static MTLPixelFormat present_raw_pf(MTLPixelFormat f) {   // the format a present samples f's storage in (present_raw_src; MTLPixelFormatInvalid: f itself)
    return f == MTLPixelFormatRGBA8Unorm_sRGB ? MTLPixelFormatRGBA8Unorm : f == MTLPixelFormatBGRA8Unorm_sRGB ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatInvalid;
}
// Present samples only the valid source rectangle declared by NVN; kept separate from the raw swapchain readback screenshot. Edges are clamped to the texel centers of the valid area, so bilinear does not read the black texels outside.
// Present samples the raw bytes stored in the swapchain texture (the Switch's scan-out sends the stored bytes as they are): an sRGB source is replaced by a non-sRGB view of the same storage,
// otherwise sampling decodes to linear first, the BGRA8Unorm layer does not encode again, and the whole picture comes out dark. Other formats are returned as they are (Mario's swapchain is RGBA8 and does not come here).
// View cache of 4 entries: swapchain textures live long and are few; a view holds its parent, so an equal parent pointer means the same object. A replaced view is released after the submissions that used it complete (Metal 4 does not retain resources)
static id<MTLTexture> present_raw_src(id<MTLTexture> src) {
    MTLPixelFormat pf = present_raw_pf(src.pixelFormat);
    if (pf == MTLPixelFormatInvalid) return src;
    static __strong id<MTLTexture> views[4]; static int next; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    id<MTLTexture> v = nil;
    for (int i = 0; i < 4 && !v; i++) if (views[i] && views[i].parentTexture == src) v = views[i];
    if (!v && (v = [src newTextureViewWithPixelFormat:pf])) { if (views[next]) defer_obj_unref(views[next]); views[next] = v; next = (next + 1) & 3; }
    pthread_mutex_unlock(&mu);
    if (!v) { RED_ONCE(69, "present: cannot create a non-sRGB view of the sRGB swapchain texture (format %lu); presenting the decoded values", (unsigned long)src.pixelFormat); return src; }
    return v;
}
// The rectangle of the canvas (dw x dh) the picture (pw x ph) is drawn into: the picture's aspect ratio kept and centred, black bars in the rest (no stretching when the screen's ratio
// differs from the game's, e.g. iPhone about 19.5:9 against the game's 16:9); when the ratios differ by under 1 % (the remainder from a game width that is a multiple of 8 in the
// full-screen setup, e.g. 1952x900 against 2868x1320 differs by 0.17 %) the whole canvas, leaving no border of a few pixels
static MTLViewport present_viewport(double pw, double ph, double dw, double dh) {
    double s = fmin(dw / pw, dh / ph), w = round(pw * s), h = round(ph * s);   // the size first: pw * s can land a hair over the canvas (1600 * 1710 / 1600 = 1710.0000000000002) and floor of half the negative rest put the picture at x = -1, its first column off the left edge
    MTLViewport vp = {floor((dw - w) / 2), floor((dh - h) / 2), w, h, 0, 1};
    if (fabs((dw / dh) / (pw / ph) - 1) < 0.01) vp = (MTLViewport){0, 0, dw, dh, 0, 1};
    return vp;
}
// The shape the picture is shown in, whatever part of the texture it comes from. The Switch's compositor stretches a buffer's crop to the layer, so a crop only picks texels: Super
// Mario Galaxy 2 draws its storybook cutscenes anamorphically into 1200x960 of a 1920x1080 swapchain (800x640 handheld). The layer fills the display, 16:9, unless the game sized it
// (vi::CreateLayer with a size, hle_vi.c).
static _Atomic uint64_t g_layer_shape;   // w | h << 32, 0 = none
void mtl_present_layer(uint32_t w, uint32_t h) { atomic_store(&g_layer_shape, (uint64_t)w | (uint64_t)h << 32); }
static void present_shape(double *w, double *h) {
    uint64_t v = atomic_load(&g_layer_shape);
    *w = v ? (double)(uint32_t)v : 1920; *h = v ? (double)(v >> 32) : 1080;
}
// The valid source rectangle of a present (x, y, width, height; the crop of nvnWindowSetCrop, zero = the whole texture); 0 when it lies outside the texture
static int present_crop_rect(id<MTLTexture> src, const int crop[4], NSUInteger r[4]) {
    r[0] = 0; r[1] = 0; r[2] = src.width; r[3] = src.height;
    if (!crop || !(crop[2] || crop[3])) return 1;
    if (crop[0] < 0 || crop[1] < 0 || crop[2] <= 0 || crop[3] <= 0 ||
        (uint64_t)crop[0] + crop[2] > src.width || (uint64_t)crop[1] + crop[3] > src.height) {
        MLOG("[RED] present crop out of bounds: %d,%d %dx%d / source texture %lux%lu", crop[0], crop[1], crop[2], crop[3], (unsigned long)src.width, (unsigned long)src.height); return 0;
    }
    r[0] = crop[0]; r[1] = crop[1]; r[2] = crop[2]; r[3] = crop[3]; return 1;
}
static int present_encode(id<MTLCommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, const int crop[4]) {
    NSUInteger r[4]; if (!present_crop_rect(src, crop, r)) return 0;
    double dw = dst.width, dh = dst.height, pw, ph;
    present_shape(&pw, &ph);
    MTLViewport vp = present_viewport(pw, ph, dw, dh);
    NSUInteger cx = r[0], cy = r[1], cw = r[2], ch = r[3];
    static uint64_t last_crop[8]; uint64_t meta[8] = {src.width, src.height, cx, cy, cw, ch, dst.width, dst.height};
    if (memcmp(meta, last_crop, sizeof meta)) { memcpy(last_crop, meta, sizeof meta);
        MLOG("present crop: source texture %lux%lu, valid %lu,%lu %lux%lu → target %lux%lu", (unsigned long)src.width, (unsigned long)src.height,
             (unsigned long)cx, (unsigned long)cy, (unsigned long)cw, (unsigned long)ch, (unsigned long)dst.width, (unsigned long)dst.height); }
    int route = present_route(src.pixelFormat, dst.pixelFormat);
    id<MTLRenderPipelineState> ps = present_pipeline(dst.pixelFormat, route);
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    int full = vp.originX == 0 && vp.originY == 0 && vp.width == dw && vp.height == dh;
    static double last_vp[4];   // Log one line when the viewport changes (used by the real-device screen-level acceptance screen_check.py to check the aspect ratio)
    if (memcmp(last_vp, &vp, sizeof last_vp)) { memcpy(last_vp, &vp, sizeof last_vp);
        MLOG("present viewport %.0f,%.0f %.0fx%.0f / canvas %.0fx%.0f (game image %lux%lu)", vp.originX, vp.originY, vp.width, vp.height, dw, dh, (unsigned long)src.width, (unsigned long)src.height); }
    rp.colorAttachments[0].texture = dst; rp.colorAttachments[0].loadAction = full ? MTLLoadActionDontCare : MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp];
    [en setViewport:vp];
    [en setRenderPipelineState:ps]; [en setFragmentTexture:present_raw_src(src) atIndex:0]; [en setFragmentSamplerState:g_blit_samp atIndex:0];
    int flt = mtl_present_filter_get();
    float uv[PRESENT_UNIFORMS]; present_uniforms(uv, src, r, t_present_origin_ll, route, flt, cw, ch);
    [en setFragmentBytes:uv length:sizeof uv atIndex:0];
    [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [en endEncoding];
    return 1;
}
// ---------- Upscaling in the present (DM_PRESENT_UPSCALE) ----------
// Opt-in spatial scaling of the valid content to its letterboxed viewport, in perceptual mode (present_raw_src supplies gamma bytes). The scaler reads the presented texture itself
// when the picture is all of it (DM_FX_INPLACE), else a copy of the crop at the origin of a texture of its own (MetalFX reads from the origin); it writes the canvas itself when
// the picture fills it unflipped and the canvas takes the scaler's output (DM_FX_DIRECT), else a texture of its own that the present pass draws 1:1 with the usual origin and output
// format. Each texture of its own is made when a present first needs it. Queue barriers serialize both the frame's rendering and reuse of the scaler's textures across presents.
// Replacing the scaler waits for earlier presents; throttle replacement during resizing, and keep standard scaling for refused sizes. Offscreen captures own separate state.
#define FX_REMAKE_PRESENTS 30
// in, out: the scaler's own input and output (nil until needed); in_place_n, direct_n: presents that read the presented texture, wrote the canvas
typedef struct { id<MTL4FXSpatialScaler> sc; id<MTLTexture> in, out; uint64_t made_at, in_place_n, direct_n; int made; NSUInteger refused[6]; } fx_state;
static fx_state g_fx_present;   // only the present thread encodes or replaces the scaler
static id<MTL4Compiler> g_fx_comp;
static int g_fx_mode = -1;   // 1 = metalfx, 0 = off
static int fg_on(void); static double fg_fixed_scale(void);
static int fx_mode(void) {
    if (g_fx_mode >= 0) return g_fx_mode;
    const char *e = getenv("DM_PRESENT_UPSCALE"); int v = 0;
    if (e && (!strcmp(e, "metalfx") || !strcmp(e, "1"))) v = 1;
    else if (e && (!strcmp(e, "off") || !strcmp(e, "0"))) v = 0;
    else if (e && *e) MLOG("[RED] DM_PRESENT_UPSCALE=%s: metalfx or off; keeping %s", e, v ? "metalfx" : "off");
    if (!v && fg_on() && fg_fixed_scale() > 0 && fg_fixed_scale() < 1.0) { v = 1; MLOG("present upscaling: metalfx, as frame generation scales its frames below shown size (DM_FRAMEGEN_SCALE)"); }
    if (v && !(g_q4 && [MTLFXSpatialScalerDescriptor supportsMetal4FX:g_dev])) { MLOG("present upscaling: this GPU has no Metal 4 MetalFX spatial scaler; the present scales bilinearly"); v = 0; }
    MLOG("present upscaling (DM_PRESENT_UPSCALE): %s", v ? "metalfx, MetalFX's spatial scaler where the picture is shown larger than the game renders it" : "off, bilinear");
    return g_fx_mode = v;
}
// MetalFX scales the content (cw x ch) to its rectangle on the canvas (vp) when the rectangle is at least as large in both directions and larger in one
static int fx_wanted(MTLViewport vp, NSUInteger cw, NSUInteger ch) {
    NSUInteger w = (NSUInteger)vp.width, h = (NSUInteger)vp.height;
    return cw && ch && w >= cw && h >= ch && (w > cw || h > ch);
}
// A texture of the scaler's own (private, resident), made on first use; nil when it cannot be made
static id<MTLTexture> fx_tex(__strong id<MTLTexture> *slot, MTLPixelFormat pf, NSUInteger w, NSUInteger h, MTLTextureUsage usage, NSString *label) {
    if (*slot) return *slot;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = usage;
    id<MTLTexture> t = [g_dev newTextureWithDescriptor:td];
    if (!t) { MLOG("[RED] present upscaling: cannot create the %s (%lux%lu format %lu)", label.UTF8String, (unsigned long)w, (unsigned long)h, (unsigned long)pf); return nil; }
    t.label = label; res_add(t); res_commit();
    return *slot = t;
}
// Encodes the upscale of the rectangle r of raw into cb (see above). Returns the scaled picture, which the present pass draws 1:1 into vp; or the canvas, when the scaler wrote it
// (*wrote = 1: no pass); or nil (the bilinear pass). canvas: the present's target when the picture fills it unflipped (else nil), written by the scaler where it takes it.
// remake_wait: fx is the present thread's, whose textures presents still on the GPU may read: a new scaler waits for them and for FX_REMAKE_PRESENTS presents since the last.
// iPad Pro 13" M4, Breath of the Wild 1920x1440 → 2752x2064: writing the canvas took the present command buffer from 1.61 to 1.34 ms
static id<MTLTexture> fx_encode(fx_state *fx, id<MTL4CommandBuffer> cb, id<MTLTexture> raw, const NSUInteger r[4], MTLViewport vp, MTLPixelFormat out_pf, int remake_wait, id<MTLTexture> canvas, int *wrote) {
    NSUInteger cw = r[2], ch = r[3], ow = (NSUInteger)vp.width, oh = (NSUInteger)vp.height;
    if (fx_mode() != 1 || !fx_wanted(vp, cw, ch)) return nil;
    NSUInteger key[6] = {cw, ch, raw.pixelFormat, ow, oh, out_pf};
    id<MTL4FXSpatialScaler> sc = fx->sc;
    if (!sc || sc.inputWidth != cw || sc.inputHeight != ch || sc.colorTextureFormat != raw.pixelFormat || sc.outputWidth != ow || sc.outputHeight != oh || sc.outputTextureFormat != out_pf) {
        if (!memcmp(key, fx->refused, sizeof key)) return nil;
        if (remake_wait && fx->made && g_present_n < fx->made_at + FX_REMAKE_PRESENTS) return nil;
        if (remake_wait) { pthread_mutex_lock(&g_pq_mu); while (g_pq_inflight) pthread_cond_wait(&g_pq_cv, &g_pq_mu); pthread_mutex_unlock(&g_pq_mu); }
        res_remove(fx->in); res_remove(fx->out); fx->sc = nil; fx->in = fx->out = nil;
        uint64_t t0 = now_ns(); NSError *e = nil;
        if (!g_fx_comp) g_fx_comp = [g_dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
        d.colorTextureFormat = raw.pixelFormat; d.outputTextureFormat = out_pf; d.inputWidth = cw; d.inputHeight = ch; d.outputWidth = ow; d.outputHeight = oh;
        d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;
        sc = g_fx_comp ? [d newSpatialScalerWithDevice:g_dev compiler:g_fx_comp] : nil;
        fx->made_at = g_present_n; fx->made++;
        if (!sc) { memcpy(fx->refused, key, sizeof key);
            MLOG("present upscaling: MetalFX makes no spatial scaler for %lux%lu format %lu → %lux%lu format %lu%s; this size is scaled bilinearly", (unsigned long)cw, (unsigned long)ch, (unsigned long)raw.pixelFormat,
                 (unsigned long)ow, (unsigned long)oh, (unsigned long)out_pf, g_fx_comp ? "" : " (no Metal 4 compiler)"); return nil; }
        fx->sc = sc;
        MLOG("present upscaling: MetalFX spatial scaler %lux%lu → %lux%lu (format %lu → %lu, scaler #%d, made in %.1f ms)", (unsigned long)cw, (unsigned long)ch, (unsigned long)ow, (unsigned long)oh,
             (unsigned long)raw.pixelFormat, (unsigned long)out_pf, fx->made, (now_ns() - t0) / 1e6);
    }
    // The picture is the whole presented texture, which the scaler can read: it reads that texture (the copy only moved the rectangle to the origin)
    static int in_place_ok = -1; if (in_place_ok < 0) { const char *e = getenv("DM_FX_INPLACE"); in_place_ok = !(e && !strcmp(e, "0")); }
    int in_place = in_place_ok && !r[0] && !r[1] && raw.width == cw && raw.height == ch && (raw.usage & sc.colorTextureUsage) == sc.colorTextureUsage && raw.storageMode == MTLStorageModePrivate;
    // The canvas has the picture's size and the scaler can write it: the scaler writes it (the present pass would only copy its output 1:1)
    int direct = canvas && canvas.width == ow && canvas.height == oh && canvas.pixelFormat == out_pf && (canvas.usage & sc.outputTextureUsage) == sc.outputTextureUsage;
    id<MTLTexture> in = in_place ? raw : fx_tex(&fx->in, raw.pixelFormat, cw, ch, sc.colorTextureUsage | MTLTextureUsageShaderRead, @"present upscale input");
    id<MTLTexture> out = direct ? canvas : fx_tex(&fx->out, out_pf, ow, oh, sc.outputTextureUsage | MTLTextureUsageShaderRead, @"present upscale output");
    if (!in || !out) { memcpy(fx->refused, key, sizeof key); return nil; }
    // The scaler after the queue's earlier work (the frame's rendering, the last present's scaler): behind the copy of the crop, or reading in place behind one word (mfx_order)
    mfx_order(cb, raw, MTLOriginMake(r[0], r[1], 0), MTLSizeMake(cw, ch, 1), in_place ? nil : in);
    sc.colorTexture = in; sc.inputContentWidth = cw; sc.inputContentHeight = ch; sc.outputTexture = out;
    [sc encodeToCommandBuffer:cb];
    if (in_place && !fx->in_place_n++ && remake_wait) MLOG("present upscaling: MetalFX reads the presented texture itself (%lux%lu), no copy (DM_FX_INPLACE=0 copies it)", (unsigned long)cw, (unsigned long)ch);
    if (direct && !fx->direct_n++ && remake_wait) MLOG("present upscaling: MetalFX writes the drawable itself (%lux%lu), no present pass after it (DM_FX_DIRECT=0 keeps the pass)", (unsigned long)ow, (unsigned long)oh);
    *wrote = direct;
    return out;
}
// ---------- A game's own upscaler drawn by MetalFX (DM_UPSCALER) ----------
// Donkey Kong Bananza upscales its frame with agl's NDSR network: one compute dispatch (agl_ndsr.pck, 24 variants; Splatoon Raiders ships 20) reading the scene colour (texture slot 0, R11G11B10F; see up_mfx_color)
// and writing the output picture (image slot 1), between the render-resolution passes and the output-resolution ones, which draw the UI over it. Its push constants (c[24], S.push[1])
// give the two rectangles: input origin x, y and last texel relative to it (inclusive), then the same for the output. On an M1 the network takes 3.5-5 ms a frame in handheld mode
// (960x540 → 1920x1080), MetalFX's spatial scaler about 1 ms. With DM_UPSCALER=metalfx (the launcher's Game's upscaler: MetalFX), a dispatch of one of the game's upscaler shaders
// (DM_GAME_UPSCALER_KEYS: game.py takes the compute shaders the shader map found in an NDSR pack, whatever engine ships it) is replaced by the spatial scaler from the input rectangle to the output rectangle, in the colour mode of that shader. MetalFX takes whole textures: each side is the
// game's own texture where it can be (up_mfx_encode; the input in its own format), else a texture of the scaler's own (RGBA16F; RGBA8Unorm for the output of sRGB input), which the input rectangle is drawn
// into first or which is drawn into the output rectangle after (copy_t2t_draw, a render pass each). An output rectangle not larger than the input in both directions, an indirect dispatch, or anything
// the checks below refuse runs the game's shader. The look changes (Apple's scaler instead of the game's network), so it is the player's choice; DM_UPSCALER=game (the default)
// keeps the network. Found with the iPhone port's NDSR replacement (PR #1073), which decoded the rectangles. The network's own cost on the GPU is the translator's
// LDSM / MOVM shuffles, open in docs/reference/shaders.md (Ampere HMMA through simdgroup_matrix)
// key: input w, h, output w, h, colour mode (0 HDR, 1 sRGB→linear, 2 same display encoding), colour format, output format. in, out: the scaler's own input and output, made on first use (up_mfx_scratch) by a side that cannot take the game's texture;
// read: what the game's image is drawn from (out, or its sRGB view).
// A game with dynamic resolution moves its input rectangle inside one texture as often as each frame, and a scaler made for each new size cost a Metal compile and new textures every
// time: on a 16 GB M2 Air, Splatoon Raiders and Donkey Kong Bananza made 306 scalers per 1,000 frames; sizes rounded up to 16 texels made 147, and the submit thread's median went
// from 13.2 to 7.0 ms (GitHub issue #1290). The scaler is now keyed by the input box, MIN(in.width, orr.width) x MIN(in.height, orr.height) (every valid rectangle fits inside it,
// and inputWidth/Height never exceed outputWidth/Height), and each dispatch sets its content size (inputContentWidth / Height), as NVN2's DLSS keys its temporal scalers by texture
// size: one scaler for every rectangle of that texture (and shared with whole_in when the game's texture is RGBA16F). MetalFX's spatial scaler reads UP_MFX_EDGE texels past the
// content, right and below, with clamp-to-edge on the texture bounds: the copy repeats the content's last column and row for up to UP_MFX_EDGE texels clamped to the box's size
// (COPY_T2T_EDGE), so both interior bands and boundaries (content == box or box - 1) match a scaler made for exactly the content's size bit for bit (verified on M2 Max / macOS 26.6
// and M4 Pro / macOS 27.3 across HDR and perceptual modes, RGBA16F and RGBA8Unorm outputs, with NaN beyond the band; 1 texel leaves 8,000–56,000 texels off, none 20,000–174,000)
typedef struct { id<MTL4FXSpatialScaler> sc; id<MTLTexture> in, out, read; NSUInteger key[7]; uint64_t used; int refused; } up_mfx_scaler;
enum { UP_MFX_SCALERS = 8 };   // a few output sizes and colour modes, and a format MetalFX refuses keeps its slot (refused) beside the RGBA16F scaler that stands in
enum { UP_MFX_EDGE = 2 };   // texels of the band past the content that MetalFX's spatial scaler reads (see above)
static up_mfx_scaler g_up_mfx[UP_MFX_SCALERS]; static uint64_t g_up_mfx_use;
static uint64_t g_up_mfx_n, g_up_mfx_kept, g_up_mfx_straight[2];   // dispatches drawn by MetalFX, dispatches of a named shader left to it, of the drawn: input and output that were the game's own textures
void mtl_up_mfx_stats(uint64_t *n, uint64_t *kept) { *n = g_up_mfx_n; *kept = g_up_mfx_kept; }
static int g_up_mfx_mode;   // DM_UPSCALER as a switch mode (sw_mode): 1 metalfx; ab, with DM_AB, MetalFX in every second phase and the game's network in the others (a measurement in one process)
static int up_mfx_key_count(void);
static int up_mfx_on(void) {   // whether MetalFX may stand in at all (metalfx, or ab with DM_AB); sw_on(g_up_mfx_mode) at each dispatch says whether it does now
    static int v = -1;
    if (v >= 0) return v;
    const char *e = getenv("DM_UPSCALER");
    g_up_mfx_mode = e && !strncmp(e, "ab", 2) ? sw_mode("DM_UPSCALER", 0) : e && !strcmp(e, "metalfx");
    v = g_up_mfx_mode != 0;
    if (e && *e && strcmp(e, "metalfx") && strcmp(e, "game") && strncmp(e, "ab", 2)) MLOG("[RED] DM_UPSCALER=%s: metalfx or game; keeping the game's", e);
    if (v && !(g_q4 && [MTLFXSpatialScalerDescriptor supportsMetal4FX:g_dev])) { MLOG("upscaler: this GPU has no Metal 4 MetalFX spatial scaler; the game's own upscaler draws"); v = 0; g_up_mfx_mode = 0; }
    if (v) MLOG("upscaler (DM_UPSCALER): %s, the game's upscaler shaders (%d, from the shader map) are drawn by MetalFX's spatial scaler%s", e, up_mfx_key_count(), g_up_mfx_mode >= 2 ? " in the DM_AB phases it is on" : "");
    return v;
}
// The colour a variant of the network takes and writes, from the sRGB curves in its code (their constants are immediates, whole bytes in the code). The variants differ inside a pack, so this is the shader's and not the game's:
// Bananza's all encode linear input (0.0031308, 1 / 2.4 as floats) and come in threes: no decode at the end (the output stays encoded), a decode clamped to 0-1, a decode up to 128. Splatoon Raiders' all read colour that is encoded
// already and come in twos: no decode, a decode clamped to 0-1 (as half floats: 0.04045, 2.4 and 1 / 12.92 rounded to 0.0404358, 2.3984375 and 0.0774536). A constant counts from 8 uses, far fewer than a curve per channel of every output tile:
// two bytes also match by chance.
// A third shape converts by squaring: Ocarina of Time's agl_ndsr_vr.pck and agl_ndsr_vr_light.pck networks read colour a pass before them square-rooted (gamma 2, into RGB9E5) and
// write their result squared with its sign kept, x * |x| (FMUL in _vr, HMUL2 in _vr_light; up_mfx_squares), into R11G11B10F: square-rooted input, linear output, with no power and no
// curve constant. Drawn as linear, MetalFX left the result root-encoded (a washed-out picture, PR #1459); its input is squared on the copy into the scaler's RGBA16F texture instead
// (COPY_T2T_SQUARE), then HDR mode. Of the two packs' 37 compute shaders in that game: 18 square-rooted networks (10 in _vr, 8 in _vr_light), 12 that square and then encode (the curve
// in floats with its powers: kept) and 7 small pre-passes (no HMMA, >1 texture: kept).
// A fourth shape (UP_COLOR_SAME) is an HMMA network with no colour transform at all (up_mfx_plain): it writes its output in the encoding it reads. Its code alone does not say the colour
// is display-encoded 0-1, so up_mfx_encode takes this shape only when either input or output is a normalized (UNORM) 8- or 10-bit colour format and the input is not sRGB-sampled:
// Xenoblade Chronicles DE Switch 2's f809de4b7aab2c96 (RGBA8Unorm → RGBA8Unorm) and Star Fox's ddc729bcdb4c8df9 (sRGB-encoded RGBA16F → RGBA8_SRGB image, viewed as RGBA8Unorm by img_binding).
// Any other shape, or a non-network / multi-texture shader inside an NDSR pack (Ocarina's VR pre-passes, NDVE's c2fc2ddd604c25e7 and 4f41ccf24f163e0d), keeps the game's shader
enum { UP_COLOR_UNREAD, UP_COLOR_LINEAR, UP_COLOR_SRGB, UP_COLOR_KEEP, UP_COLOR_ROOT, UP_COLOR_SAME };   // linear in and out: HDR mode; sRGB in, linear out: perceptual mode, then decoded;
                                                                                                         // square-rooted in, linear out: squared into linear, then HDR mode; same display encoding in and out:
                                                                                                         // perceptual mode, not decoded; UP_COLOR_KEEP, UP_COLOR_UNREAD: the game's shader
static int up_mfx_uses(const void *code, size_t n, const void *v, size_t w) {
    const uint8_t *p = code, *end = p + n; int hits = 0;
    while (hits < 8 && (p = memmem(p, end - p, v, w))) { hits++; p += w; }
    return hits == 8;
}
// Whether the code has a MUFU.EX2 or MUFU.LG2 (Ampere: opcode 0x108 in the low 9 bits, any form; the function at bits 74..79, EX2 2 and LG2 3), the instructions every power takes
static int up_mfx_has_pow(const void *code, size_t n) {
    for (size_t o = 0; o + 16 <= n; o += 16) {
        uint64_t lo, hi; memcpy(&lo, (const uint8_t *)code + o, 8); memcpy(&hi, (const uint8_t *)code + o + 8, 8);
        if ((lo & 0x1ff) == 0x108 && ((hi >> 10) & 0x3f) - 2 < 2) return 1;
    }
    return 0;
}
// Whether the code squares a value keeping its sign, from 8 times: FMUL (0x220) or HMUL2 (0x232) of a register by itself (not RZ), with |x| on exactly one side (Ra 24..31, Rb 32..39;
// Rb's abs at bit 62, Ra's at 73), and for HMUL2 the same lanes on both sides (A's swizzle at 74..75, B's at 60..61). Ocarina of Time's square-rooted networks have 32 to 108
static int up_mfx_squares(const void *code, size_t n) {
    int hits = 0;
    for (size_t o = 0; o + 16 <= n && hits < 8; o += 16) {
        uint64_t lo, hi; memcpy(&lo, (const uint8_t *)code + o, 8); memcpy(&hi, (const uint8_t *)code + o + 8, 8);
        unsigned op = lo & 0xfff, ra = (lo >> 24) & 0xff, rb = (lo >> 32) & 0xff;
        if ((op != 0x220 && op != 0x232) || ra != rb || ra == 0xff || ((hi >> 9) & 1) == ((lo >> 62) & 1)) continue;
        if (op == 0x232 && ((hi >> 10) & 3) != ((lo >> 60) & 3)) continue;
        hits++;
    }
    return hits == 8;
}
// Whether the code is an Ampere HMMA (0x23c) network showing no colour transform: no curve constant (f32 even once; f16 via part's 8-use threshold, since two bytes match by chance in 25 KB of code),
// no MUFU that a power, square root or reciprocal square root takes (EX2 2, LG2 3, RSQ 5, SQRT 8), and no FMUL / HMUL2 of a register by itself in any form.
// Requiring HMMA keeps non-network helpers inside NDSR packs out (Ocarina's VR pre-passes, including the two with MUFU.RCP only, and NDVE's c2fc2ddd604c25e7)
static int up_mfx_plain(const void *code, size_t n, int part) {
    if (part) return 0;
    static const float f32[] = {0.0031308f, 1 / 2.4f, 0.04045f, 2.4f, 12.92f, 1 / 12.92f};
    for (size_t i = 0; i < sizeof f32 / sizeof *f32; i++) if (memmem(code, n, &f32[i], 4)) return 0;
    int hmma = 0;
    for (size_t o = 0; o + 16 <= n; o += 16) {
        uint64_t lo, hi; memcpy(&lo, (const uint8_t *)code + o, 8); memcpy(&hi, (const uint8_t *)code + o + 8, 8);
        unsigned op = lo & 0xfff, fn = (hi >> 10) & 0x3f;
        if ((lo & 0x1ff) == 0x108 && (fn == 2 || fn == 3 || fn == 5 || fn == 8)) return 0;
        if ((op == 0x220 || op == 0x232) && ((lo >> 24) & 0xff) == ((lo >> 32) & 0xff)) return 0;
        if (op == 0x23c) hmma = 1;
    }
    return hmma;
}
static int up_mfx_color(const void *code, size_t n) {
#define UP_F32(x) ({ float f_ = (x); up_mfx_uses(code, n, &f_, 4); })
#define UP_F16(x) ({ __fp16 f_ = (x); up_mfx_uses(code, n, &f_, 2); })
    int enc32 = UP_F32(0.0031308f) && UP_F32(1 / 2.4f), dec32 = UP_F32(0.04045f) && UP_F32(2.4f);
    int enc16 = UP_F16(0.41650390625f) || UP_F16(0.416748046875f), dec16 = UP_F16(0.040435791015625f) && UP_F16(2.3984375f) && UP_F16(0.07745361328125f);   // enc16 (1 / 2.4 either way rounded): no pack has it; it must not read as encoded input
    // Square-rooted input: squares, and no part of a curve, neither a constant of one (each counted alone, from 8 uses as above) nor a power, which every curve takes wherever its constants come from
    int part = UP_F32(0.0031308f) || UP_F32(1 / 2.4f) || UP_F32(0.04045f) || UP_F32(2.4f) || UP_F32(12.92f) || UP_F32(1 / 12.92f) || enc16 || UP_F16(0.040435791015625f) || UP_F16(2.3984375f) ||
               UP_F16(0.07745361328125f) || UP_F16(12.92f);
#undef UP_F32
#undef UP_F16
    if (!part && !up_mfx_has_pow(code, n) && up_mfx_squares(code, n)) return UP_COLOR_ROOT;
    if (enc32 && dec32 && !enc16 && !dec16) return UP_COLOR_LINEAR;
    if (dec16 && !enc16 && !enc32 && !dec32) return UP_COLOR_SRGB;
    return up_mfx_plain(code, n, part) ? UP_COLOR_SAME : UP_COLOR_KEEP;
}
// Whether cs is one of the game's upscaler shaders (compile-time DM_GAME_UPSCALER_KEYS or runtime #NDSR@0x entries from DM_NVN_SHMAP)
static int up_mfx_has_keys(void) { return DM_GAME_UPSCALER_N || (g_up_keys && g_up_keys.count); }
static int up_mfx_key_count(void) {
    int n = g_up_keys ? (int)g_up_keys.count : 0;
    for (const char *k = DM_GAME_UPSCALER_KEYS; *k; k += k[16] == ',' ? 17 : 16) {
        if (!g_up_keys) { n++; continue; }
        NSString *s = [[NSString alloc] initWithBytes:k length:strnlen(k, 16) encoding:NSUTF8StringEncoding];
        if (![g_up_keys containsObject:s]) n++;
    }
    return n;
}
static int up_mfx_named(NvShader *cs) {
    for (const char *k = DM_GAME_UPSCALER_KEYS; *k; k += k[16] == ',' ? 17 : 16) if (!strncmp(k, cs->key, 16)) return 1;
    if (g_up_keys && cs->key[0]) {
        NSString *k = [[NSString alloc] initWithBytes:cs->key length:strnlen(cs->key, 16) encoding:NSUTF8StringEncoding];
        if ([g_up_keys containsObject:k]) return 1;
    }
    return 0;
}
// Whether cs binds exactly one texture and one image (rejects multi-texture shaders inside an NDSR pack, such as Ocarina's VR pre-passes and NDVE's 4f41ccf24f163e0d resampler)
static int up_mfx_1tex_1img(NvShader *cs, int *ti_out, int *oi_out) {
    int ti = -1, oi = -1;
    for (int i = 0; i < cs->rf.nb; i++) {
        int k = cs->rf.b[i].kind;
        if (k == NVN_RB_TEX && ti < 0) ti = i;
        else if (k == NVN_RB_IMG && oi < 0) oi = i;
        else if (k == NVN_RB_TEX || k == NVN_RB_IMG) return 0;
    }
    if (ti < 0 || oi < 0) return 0;
    if (ti_out) *ti_out = ti;
    if (oi_out) *oi_out = oi;
    return 1;
}
static void up_mfx_read_color(NvShader *cs, const prog_t *p, unsigned st) {
    if (cs->up_color || !up_mfx_has_keys() || !up_mfx_on() || !up_mfx_named(cs)) return;
    if (!up_mfx_1tex_1img(cs, NULL, NULL)) {
        cs->up_color = UP_COLOR_KEEP;
        MLOG("upscaler %s: not one texture and one image; the game's shader runs", cs->key);
        return;
    }
    uint32_t ncode = prog_code_len(p, st);
    cs->up_color = p->sd[st].data && ncode && ncode < (1u << 24) ? up_mfx_color((const void *)(uintptr_t)p->sd[st].data, ncode) : UP_COLOR_KEEP;
    MLOG("upscaler %s: %s", cs->key, cs->up_color == UP_COLOR_LINEAR ? "linear input and output, MetalFX in HDR mode" : cs->up_color == UP_COLOR_SRGB ? "sRGB-encoded input, linear output, MetalFX in perceptual mode" :
                            cs->up_color == UP_COLOR_ROOT ? "square-rooted input, linear output (the shader squares): squared into linear, then MetalFX in HDR mode" :
                            cs->up_color == UP_COLOR_SAME ? "no colour conversion: with a display-encoded UNORM input or output, MetalFX in perceptual mode, output not decoded" : "none of the colour shapes MetalFX draws; the game's shader runs");
}
// Whether cs is one of the game's upscaler shaders, the player chose MetalFX and its colour is one MetalFX draws
static int up_mfx_wanted(NvShader *cs) {
    if (cs->up_mfx) return cs->up_mfx == 1;
    cs->up_mfx = 2;
    if (!up_mfx_has_keys() || !up_mfx_on()) return 0;
    if (up_mfx_named(cs) && (cs->up_color == UP_COLOR_LINEAR || cs->up_color == UP_COLOR_SRGB || cs->up_color == UP_COLOR_ROOT || cs->up_color == UP_COLOR_SAME)) cs->up_mfx = 1;
    return cs->up_mfx == 1;
}
// The scaler for these sizes, colour mode (0 HDR, 1 sRGB input decoded on draw-back, 2 same display encoding in and out: both 1 and 2 run MetalFX in perceptual mode) and formats:
// cf, the colour texture's, and of, the output's; NULL when MetalFX made none (remembered)
static up_mfx_scaler *up_mfx_scaler_for(NSUInteger iw, NSUInteger ih, NSUInteger ow, NSUInteger oh, int mode, MTLPixelFormat cf, MTLPixelFormat of) {
    NSUInteger key[7] = {iw, ih, ow, oh, (NSUInteger)mode, (NSUInteger)cf, (NSUInteger)of};
    up_mfx_scaler *e = NULL;
    for (int i = 0; i < UP_MFX_SCALERS; i++) {
        if (!memcmp(g_up_mfx[i].key, key, sizeof key)) { g_up_mfx[i].used = ++g_up_mfx_use; return g_up_mfx[i].refused ? NULL : &g_up_mfx[i]; }
        if (!e || g_up_mfx[i].used < e->used) e = &g_up_mfx[i];
    }
    if (e->read && e->read != e->out) defer_obj_unref(e->read);
    // The scaler the cache gives up may still be referenced by a recorded, queued or in-flight submission: its textures are retired through defer_obj_release so they stay
    // alive and resident until the submissions encoded up to now have completed (defer_drain), as every retirement is. Taken out here, at once (res_remove), they were outside
    // the residency set while a command buffer still wrote and read them
    if (e->in) defer_obj_release(e->in);
    if (e->out) defer_obj_release(e->out);
    if (e->sc) defer_obj_release(e->sc);   // the scaler too: a Metal 4 command buffer does not retain what is encoded into it (DLSS scalers released under their encoders)
    *e = (up_mfx_scaler){.key = {iw, ih, ow, oh, (NSUInteger)mode, (NSUInteger)cf, (NSUInteger)of}, .used = ++g_up_mfx_use, .refused = 1};
    NSError *err = nil; uint64_t t0 = now_ns();
    if (!g_fx_comp) g_fx_comp = [g_dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    MTLFXSpatialScalerDescriptor *d = [MTLFXSpatialScalerDescriptor new];
    d.colorTextureFormat = cf; d.outputTextureFormat = of; d.inputWidth = iw; d.inputHeight = ih; d.outputWidth = ow; d.outputHeight = oh;
    d.colorProcessingMode = mode ? MTLFXSpatialScalerColorProcessingModePerceptual : MTLFXSpatialScalerColorProcessingModeHDR;
    id<MTL4FXSpatialScaler> sc = nil;
    @try { sc = g_fx_comp ? [d newSpatialScalerWithDevice:g_dev compiler:g_fx_comp] : nil; } @catch (NSException *x) { sc = nil; }   // a format it does not take may throw
    int own = cf == MTLPixelFormatRGBA16Float && (of == MTLPixelFormatRGBA16Float || (mode && of == MTLPixelFormatRGBA8Unorm));   // the scaler's own formats, which every Metal 4 MetalFX takes
    MLOG("%supscaler: MetalFX spatial scaler (%s) %lux%lu format %lu → %lux%lu format %lu%s, %.1f ms", sc || !own ? "" : "[RED] ", mode ? "perceptual" : "HDR", (unsigned long)iw, (unsigned long)ih, (unsigned long)cf,
         (unsigned long)ow, (unsigned long)oh, (unsigned long)of, sc ? "" : own ? ": MetalFX made none; the game's upscaler draws this size" : ": MetalFX made none; the scaler's own format stands in", (now_ns() - t0) / 1e6);
    if (!sc) return NULL;
    e->sc = sc; e->refused = 0;
    return e;
}
// The scaler's own texture for one side (output 0: its input, 1: its output, returning what the game's image is drawn from), made on first use in the scaler's format; nil when it cannot be made.
// The output of sRGB input (mode 1) stays encoded, in 0-1 as the network clamps it, and an sRGB view of it decodes it for the draw into the game's image; mode 2 (UP_COLOR_SAME) is read as it is
static id<MTLTexture> up_mfx_scratch(up_mfx_scaler *e, int output) {
    if (output ? e->read : e->in) return output ? e->read : e->in;
    id<MTL4FXSpatialScaler> sc = e->sc; int decode = e->key[4] == 1;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:output ? sc.outputTextureFormat : sc.colorTextureFormat width:e->key[output ? 2 : 0] height:e->key[output ? 3 : 1] mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = output ? sc.outputTextureUsage | MTLTextureUsageShaderRead | (decode ? MTLTextureUsagePixelFormatView : 0) : sc.colorTextureUsage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> t = [g_dev newTextureWithDescriptor:td], view = output && decode ? [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB] : t;
    if (!t || !view) { MLOG("[RED] upscaler: cannot create MetalFX's %s (%lux%lu format %lu); the game's upscaler draws", output ? "output" : "input", (unsigned long)td.width, (unsigned long)td.height, (unsigned long)td.pixelFormat); return nil; }
    t.label = output ? @"upscaler output" : @"upscaler input"; res_add(t); res_commit();
    if (!output) return e->in = t;
    e->out = t; return e->read = view;
}
// A normalized 8- or 10-bit colour format, not sRGB: colour stored for display (UP_COLOR_SAME's colour-range check; an sRGB image is already viewed as its linear twin by img_binding)
static int pf_unorm_color(MTLPixelFormat f) {
    switch ((int)f) { case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm: return 1; }
    return 0;
}
// A rectangle of the push constants (origin, inclusive last texel relative to it) inside a w x h texture
static int up_mfx_rect(const uint32_t v[4], NSUInteger w, NSUInteger h, NVNcopyRegion *r) {
    uint64_t rw = (uint64_t)v[2] + 1, rh = (uint64_t)v[3] + 1;
    if (v[0] > INT_MAX || v[1] > INT_MAX || rw > INT_MAX || rh > INT_MAX || (uint64_t)v[0] + rw > w || (uint64_t)v[1] + rh > h) return 0;
    *r = (NVNcopyRegion){(int)v[0], (int)v[1], 0, (int)rw, (int)rh, 1}; return 1;
}
// The dispatch of upscaler cs as MetalFX's spatial scaler from its texture slot's rectangle to its image slot's (see above): 1 when drawn, 0 to run the shader
enum { PRESENT_SKIP_FX = 1u << 16 };
static _Atomic int g_up_mfx_pend;
static int fx_skip_double_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("DM_FX_SKIP_DOUBLE");
        on = !(e && !strcmp(e, "0"));
        if (!on) MLOG("present upscaling: double MetalFX allowed (DM_FX_SKIP_DOUBLE=0)");
    }
    return on;
}
static int up_mfx_encode(NvShader *cs) {
    int ti = -1, oi = -1;
    if (!up_mfx_1tex_1img(cs, &ti, &oi)) return 0;
    int tin = bound_tex_id(bound_tex(5, cs->rf.b[ti].reg)), tout = cs->rf.b[oi].reg < 32 ? bound_tex_id(bound_img(5, cs->rf.b[oi].reg)) : -1;
    id<MTLTexture> in, out;
    os_unfair_lock_lock(&g_rmu);
    int ok = tin >= 0 && tin < g_ntreg && g_treg[tin].ok && tout >= 0 && tout < g_ntreg && g_treg[tout].ok;
    in = ok ? tex_by_id(tin) : nil;
    // The sampled view can be read-only (channel swizzle) even when the image backing is writable.
    // Use the shader's image binding so its level and slice survive without replacing the backing with a sampled view.
    uint64_t rid = 0; int real = 0;
    out = ok ? img_binding(tout, &cs->rf.b[oi], &rid, &real) : nil;
    if (!real) out = nil;
    os_unfair_lock_unlock(&g_rmu);
    uint32_t v[8]; memcpy(v, S.push[1], sizeof v);
    NVNcopyRegion ir, orr;
    if (!in || !out || in == out || in.textureType != MTLTextureType2D || out.textureType != MTLTextureType2D || in.sampleCount != 1 || out.sampleCount != 1 ||
        fmt_int_or_ds(in.pixelFormat) || fmt_int_or_ds(out.pixelFormat) || mtl_fmt_block(out.pixelFormat) || !up_mfx_rect(v, in.width, in.height, &ir) || !up_mfx_rect(v + 4, out.width, out.height, &orr) ||
        orr.width < ir.width || orr.height < ir.height || (orr.width == ir.width && orr.height == ir.height)) { g_up_mfx_kept++; return 0; }
    int srgb = cs->up_color == UP_COLOR_SRGB, root = cs->up_color == UP_COLOR_ROOT, same = cs->up_color == UP_COLOR_SAME;
    // UP_COLOR_SAME has no curve in code, so require a display-encoded 8-/10-bit UNORM format on input or output (and no sRGB hardware decode on input) to bound colour to [0, 1] perceptual
    if (same && (pf_srgb_linear(in.pixelFormat) != MTLPixelFormatInvalid || (!pf_unorm_color(in.pixelFormat) && !pf_unorm_color(out.pixelFormat)))) {
        static int once; if (!once++) MLOG("upscaler %s: input format %lu → output format %lu is not display-encoded UNORM colour; the game's shader runs", cs->key, (unsigned long)in.pixelFormat, (unsigned long)out.pixelFormat);
        g_up_mfx_kept++; return 0;
    }
    // Each side is the game's own texture when MetalFX can take it as it is: the rectangle is the whole texture (MetalFX reads and writes from the origin) and the format is not sRGB (as the
    // copies, which keep its decode). The input in any format MetalFX takes, unless it is square-rooted: only the copy squares it (COPY_T2T_SQUARE). The output, private, only in the
    // scaler's own: MetalFX's own writes of R11G11B10F come out about two steps of its mantissa low (2.0 as 1.94, 0.5 as 0.484), where its RGBA16F output drawn back gives 1.98 and 0.496
    // (t_upscaler_mfx), so a packed output stays drawn back. sRGB input's output is always the scaler's own, for its decode. Else the scaler's own texture, through a copy
    MTLPixelFormat c16 = MTLPixelFormatRGBA16Float, of = srgb || (same && out.pixelFormat == MTLPixelFormatRGBA8Unorm) ? MTLPixelFormatRGBA8Unorm : c16;
    int whole_in = !root && !ir.xoffset && !ir.yoffset && (NSUInteger)ir.width == in.width && (NSUInteger)ir.height == in.height && pf_srgb_linear(in.pixelFormat) == MTLPixelFormatInvalid && !mtl_fmt_block(in.pixelFormat);
    int whole_out = !srgb && !orr.xoffset && !orr.yoffset && (NSUInteger)orr.width == out.width && (NSUInteger)orr.height == out.height && out.storageMode == MTLStorageModePrivate && out.pixelFormat == of;
    MTLPixelFormat cf = whole_in ? in.pixelFormat : c16;
    NSUInteger bw = MIN(in.width, (NSUInteger)orr.width), bh = MIN(in.height, (NSUInteger)orr.height);   // box size: fits every upscaled rectangle of in (and equals in when whole_in) without exceeding orr
    int mode = srgb ? 1 : same ? 2 : 0;
    up_mfx_scaler *e = NULL; int sin = 0, sout = 0;
    for (int t = 0; t < 2 && !e; t++) {   // the game's format first; one MetalFX refuses (no scaler made, or a usage the game's texture lacks) falls back to the scaler's own
        if (t && cf == c16) break;
        MTLPixelFormat c = t ? c16 : cf;
        if (!(e = up_mfx_scaler_for(bw, bh, (NSUInteger)orr.width, (NSUInteger)orr.height, mode, c, of))) continue;
        sin = whole_in && c == in.pixelFormat && (in.usage & e->sc.colorTextureUsage) == e->sc.colorTextureUsage;
        sout = whole_out && (out.usage & e->sc.outputTextureUsage) == e->sc.outputTextureUsage;
        if (c != c16 && !sin) {
            static int once; if (!once++) MLOG("upscaler: MetalFX's colour usage %#lx is not the game's texture's (%#lx): the input goes through RGBA16F", (unsigned long)e->sc.colorTextureUsage, (unsigned long)in.usage);
            e = NULL;
        }
    }
    if (!e || (!sout && !(out.usage & MTLTextureUsageRenderTarget))) { g_up_mfx_kept++; return 0; }
    if (__builtin_expect(g_nvrs_live != 0, 0)) vrs_resolve_tex2(in, out);
    id<MTL4FXSpatialScaler> sc = e->sc;
    id<MTLTexture> color = sin ? in : up_mfx_scratch(e, 0), drawn = sout ? out : up_mfx_scratch(e, 1), result = sout ? out : e->out;
    if (!color || !drawn) { g_up_mfx_kept++; return 0; }
    rp_end(); enc_close_blit();
    ubd_land_compute();
    NVNcopyRegion at0 = {0, 0, 0, (int)MIN((NSUInteger)ir.width + UP_MFX_EDGE, color.width), (int)MIN((NSUInteger)ir.height + UP_MFX_EDGE, color.height), 1}, at0o = {0, 0, 0, orr.width, orr.height, 1};
    if (!sin && !copy_t2t_draw(in, color, 0, 0, 0, 0, &ir, &at0, 0, COPY_T2T_EDGE | (root ? COPY_T2T_SQUARE : 0))) { g_up_mfx_kept++; return 0; }   // to the origin of the scaler's input, with up to UP_MFX_EDGE repeated edge texels (hardware clamp covers the rest)
    mfx_order(g_cb, nil, MTLOriginMake(0, 0, 0), MTLSizeMake(0, 0, 0), nil);   // the scaler after the frame's work so far, and the next pass after the scaler
    NSUInteger cw = (NSUInteger)ir.width, ch = (NSUInteger)ir.height;
    rec_cb_block(g_cb, ^(id<MTL4CommandBuffer> cb) {   // the real command buffer, on the encoding thread when it runs (iOS's default)
        sc.colorTexture = color; sc.outputTexture = result; sc.inputContentWidth = cw; sc.inputContentHeight = ch;
        [sc encodeToCommandBuffer:cb];
    });
    if (!sout && !copy_t2t_draw(drawn, out, 0, 0, 0, 0, &at0o, &orr, 0, 0)) {
        args_dirty_all(); g_up_mfx_kept++; return 0;   // only the scratch image was scaled; the game's shader can still produce the output
    }
    args_dirty_all();
    g_up_mfx_straight[0] += sin; g_up_mfx_straight[1] += sout;
    if (!g_up_mfx_n++) MLOG("upscaler: first dispatch of %s drawn by MetalFX, %dx%d at %d,%d of %lux%lu (format %lu, %s) → %dx%d at %d,%d of %lux%lu (format %lu, %s)%s", cs->key, ir.width, ir.height, ir.xoffset, ir.yoffset,
                            (unsigned long)in.width, (unsigned long)in.height, (unsigned long)in.pixelFormat, sin ? "straight" : "copied", orr.width, orr.height, orr.xoffset, orr.yoffset, (unsigned long)out.width,
                            (unsigned long)out.height, (unsigned long)out.pixelFormat, sout ? "straight" : "drawn back", srgb ? ", decoded from sRGB" : root ? ", squared from its square roots" : same ? ", same encoding" : "");
    atomic_store_explicit(&g_up_mfx_pend, 1, memory_order_release);
    return 1;
}
// The present pass: src's valid rectangle drawn into dst (the drawable, or a screenshot's texture) as present_encode draws it, through MetalFX first where fx_encode takes it
// (fx: the scaler state to use, nil = bilinear). uvb: the pass's crop constants (one buffer per present allocator, written by the CPU)
static int present_encode_m4(id<MTL4CommandBuffer> cb, id<MTLTexture> src, id<MTLTexture> dst, const int crop[4], id<MTLBuffer> uvb, fx_state *fx) {
    NSUInteger r[4]; if (!present_crop_rect(src, crop, r)) return 0;
    int route = present_route(src.pixelFormat, dst.pixelFormat);   // from the window's format: after MetalFX the picture is in the scaler's output format
    id<MTLRenderPipelineState> ps = present_pipeline(dst.pixelFormat, route);
    double dw = dst.width, dh = dst.height, pw, ph;
    present_shape(&pw, &ph);
    MTLViewport vp = present_viewport(pw, ph, dw, dh);
    int full = vp.originX == 0 && vp.originY == 0 && vp.width == dw && vp.height == dh;
    int flipped = t_present_origin_ll, wrote = 0;
    int flt = mtl_present_filter_get();
    NSUInteger src_cw = r[2], src_ch = r[3];
    static int direct_ok = -1; if (direct_ok < 0) { const char *e = getenv("DM_FX_DIRECT"); direct_ok = !(e && !strcmp(e, "0")); }
    // The picture fills dst unflipped: MetalFX may write dst itself, as the pass would only copy its output 1:1 (fx_encode). Not on another route (MetalFX scales the window's
    // own perceptual values, which the route's pass then decodes) and not while a screen filter is active (the pass applies the filter after scaling). Sharp Pixel skips MetalFX so
    // it operates directly on the crisp source texels.
    MTLPixelFormat fx_pf = route == ROUTE_COPY ? dst.pixelFormat : MTLPixelFormatRGBA16Float;
    id<MTLTexture> fx_canvas = direct_ok && full && !flipped && route == ROUTE_COPY && flt == MTL_PRESENT_FILTER_OFF ? dst : nil;
    id<MTLTexture> tex = present_raw_src(src), up = (fx && flt != MTL_PRESENT_FILTER_SHARP) ? fx_encode(fx, cb, tex, r, vp, fx_pf, fx == &g_fx_present, fx_canvas, &wrote) : nil;
    if (wrote) return PRESENT_METALFX;
    if (up && fx == &g_fx_present) { static int once; if (!once++)
        MLOG("present upscaling: the present pass draws MetalFX's output into the drawable: %s (drawable %lux%lu format %lu usage %#lx, picture %lux%lu)",
             !direct_ok ? "DM_FX_DIRECT=0" : route != ROUTE_COPY ? "the HDR route converts it" : flt != MTL_PRESENT_FILTER_OFF ? "a screen filter is active" : !full ? "the picture does not fill it" : flipped ? "the lower-left origin flips it" : "the scaler cannot write it",
             (unsigned long)dst.width, (unsigned long)dst.height, (unsigned long)dst.pixelFormat, (unsigned long)dst.usage, (unsigned long)up.width, (unsigned long)up.height); }
    if (up) { tex = up; r[0] = r[1] = 0; r[2] = up.width; r[3] = up.height; }   // the scaled picture, the viewport's size: drawn 1:1
    MTL4RenderPassDescriptor *rp = [MTL4RenderPassDescriptor new];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = full ? MTLLoadActionDontCare : MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    id<MTL4RenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp];
    if (!en) { MLOG("[RED] failed to create the M4 present render encoder"); return 0; }
    [en barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:resource_vis()];
    [en setArgumentTable:g_present_args atStages:MTLRenderStageFragment];
    [g_present_args setTexture:tex.gpuResourceID atIndex:0];
    [g_present_args setSamplerState:g_blit_samp.gpuResourceID atIndex:0];
    present_uniforms(uvb.contents, tex, r, flipped, route, flt, src_cw, src_ch);
    at_addr(g_present_args, uvb.gpuAddress, 0, "present table slot", 1);
    [en setViewport:vp]; [en setRenderPipelineState:ps];
    [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    // present_encode_m4 runs on the display/present thread with its own command buffer;
    // m4_end() mutates submit-thread state (g_last_end_relaxed, g_rpw, g_prim_pend,
    // g_rp_wrote_buf, g_cb_enc, gp_end, cm_enc_mark). Keep the end barrier local.
    m4_end_local(en);
    return up ? PRESENT_METALFX : PRESENT_STANDARD;
}
// The present's picture drawn into an offscreen texture (out: private, render target) the way present_now draws it into the drawable, MetalFX optional (use_fx), on the Metal 4 queue;
// returns whether it was submitted. Completion reports the encoding kind, or PRESENT_FAILED on a GPU error. Resources remain resident and retained until GPU completion.
static int present_offscreen_m4_ex(id<MTLTexture> src, const int crop[4], id<MTLTexture> out, int use_fx, void (^done)(int)) {
    id<MTL4CommandAllocator> al = [g_dev newCommandAllocator]; id<MTL4CommandBuffer> cb = [g_dev newCommandBuffer];
    id<MTLBuffer> uvb = [g_dev newBufferWithLength:sizeof(float) * PRESENT_UNIFORMS options:MTLResourceStorageModeShared];
    if (!al || !cb || !uvb) { MLOG("[RED] offscreen present: no command allocator or buffer"); return 0; }
    id<MTLTexture> raw = present_raw_src(src);
    fx_state fx = {0};
    res_add(out); res_add(uvb); res_commit();
    [cb beginCommandBufferWithAllocator:al];
    int kind = present_encode_m4(cb, raw, out, crop, uvb, use_fx ? &fx : NULL);
    cb_end(cb, nil);
    if (!kind) { res_remove(out); res_remove(uvb); res_remove(fx.in); res_remove(fx.out); return 0; }
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        (void)al; (void)cb; (void)raw; (void)fx.sc;   // keep the Metal 4 commands, source view and scaler alive too
        res_remove(out); res_remove(uvb); res_remove(fx.in); res_remove(fx.out);
        if (f.error) { MLOG("[RED] offscreen present: %s", f.error.description.UTF8String); gpu_lost_check(f.error, "offscreen present"); }
        done(f.error ? PRESENT_FAILED : kind);
    }];
    os_unfair_lock_lock(&g_res_commit_mu);
    [g_q4 commit:&cb count:1 options:options];
    os_unfair_lock_unlock(&g_res_commit_mu);
    return 1;
}
static int present_offscreen_m4(id<MTLTexture> src, const int crop[4], id<MTLTexture> out, void (^done)(int)) {
    return present_offscreen_m4_ex(src, crop, out, 1, done);
}
// Diagnostic readback and tests wait for the same asynchronous capture used by whole-window screenshots. A timeout leaves cleanup with the GPU completion handler.
static int present_offscreen_wait(id<MTLTexture> src, const int crop[4], id<MTLTexture> out) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0); __block int kind = PRESENT_FAILED;
    if (!present_offscreen_m4(src, crop, out, ^(int k) { kind = k; dispatch_semaphore_signal(sem); })) return 0;
    if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC))) { MLOG("[RED] offscreen present: the GPU did not finish within 10 s"); return 0; }
    return kind;
}
// The present command buffer's GPU time (its commit feedback: from its first to its last command, the MetalFX scaler and the present pass), every 600 presents as p50 / p95, apart
// for presents through MetalFX and through the bilinear pass. Under g_pq_mu (the feedback handler)
static void present_gpu_note(double s, int fx) {
    static double v[2][600]; static int n[2];
    if (!(s > 0 && s < 1)) return;
    g_present_gpu_s = g_present_gpu_s > 0 ? g_present_gpu_s * 0.75 + s * 0.25 : s;
    v[fx][n[fx]++] = s * 1e3;
    if (n[fx] < 600) return;
    double *a = v[fx]; for (int i = 1; i < 600; i++) { double x = a[i]; int j = i - 1; while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; } a[j + 1] = x; }
    MLOG("present command buffer GPU time over 600 presents %s: p50 %.3f ms, p95 %.3f ms, max %.3f ms", fx ? "through MetalFX" : "through the bilinear pass", a[299], a[569], a[599]);
    n[fx] = 0;
}
static void present_drain_inflight(void) {
    pthread_mutex_lock(&g_pq_mu);
    while (g_pq_inflight) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
    pthread_mutex_unlock(&g_pq_mu);
}
// A present command buffer completed on the GPU (its feedback f): its error reported, its ticket and its allocator done, one present fewer in flight, and the external textures
// released while presents were in flight retired once none is. fx_kind: whether it went through MetalFX, for present_gpu_note (-1: a command buffer that drew nothing, not noted).
// on_pq: whether the present ran on g_pq4; on error, raise g_pres_ev so a snapshot slot reuse waiting on g_q4 cannot hang.
// pin_serial: the NVN/snapshot texture serial pinned for this present (0 for external textures), released once GPU execution finishes and before g_pq_inflight / g_pq_done publish completion.
static void pq_done_catchup_locked(void) {   // Under g_pq_mu: advance g_pq_done past untaken tickets dropped while an earlier present was in flight, once nothing <= g_pq_read is active or in flight
    if (!g_pq_inflight && !g_classic_busy && !atomic_load(&g_link_presenting) && g_pq_done < g_pq_read) {
        g_pq_done = g_pq_read;
        pthread_cond_broadcast(&g_pq_cv);
    }
}
static void present_completed(uint64_t ticket, int alloc_i, id<MTL4CommitFeedback> f, int fx_kind, uint64_t pq_ev, uint64_t pin_serial) {
    if (f.error) {
        MLOG("[RED] display command buffer error: %s", f.error.description.UTF8String); gpu_lost_check(f.error, "display");
        if (pq_ev && g_pres_ev) {
            static os_unfair_lock lk = OS_UNFAIR_LOCK_INIT;
            os_unfair_lock_lock(&lk); if (g_pres_ev.signaledValue < pq_ev) g_pres_ev.signaledValue = pq_ev; os_unfair_lock_unlock(&lk);
        }
    }
    if (pin_serial) mtl_tex_unpin(pin_serial);
    pthread_mutex_lock(&g_pq_mu); if (ticket > g_pq_done) g_pq_done = ticket; if (ticket > g_present_alloc_done[alloc_i]) g_present_alloc_done[alloc_i] = ticket; g_pq_inflight--; pq_done_catchup_locked(); pthread_cond_broadcast(&g_pq_cv);
    NSArray *retire = nil; if (!g_pq_inflight && g_ext_retire.count) { retire = g_ext_retire; g_ext_retire = nil; }   // every present committed before their release has completed
    if (fx_kind >= 0) present_gpu_note(f.GPUEndTime - f.GPUStartTime, fx_kind);
    pthread_mutex_unlock(&g_pq_mu);
    if (retire) ext_retire(retire);
}
static uint64_t g_fg_shown;   // frame generation: pictures shown after their generated frames (see g_fg_owe)
static uint64_t g_present_alloc_wait_ns;   // present_now's waits for a present allocator (display link thread: slow-callback log)
static int g_fg_owing;   // frame generation: present_now is showing a present's own picture after its generated frame (display link thread only)
static uint64_t g_pres_ev_seq;   // presenting thread only: monotonic sequence for g_pres_ev (supports two presents per ticket under frame generation)
static double g_link_it_tin;   // Enqueue time of the frame the display-link callback is presenting (read and written only on the display-link thread)
// External presents wait on g_q4, but diagnostic readback can use another queue. Wait for the producer before any read of that frame.
static id<MTLSharedEvent> g_ext_ev;
static void present_shot(id<MTLTexture> src, const char *path, const int crop[4], uint64_t ev_val, int *ready) {
    if (*ready < 0) {
        id<MTLSharedEvent> producer = g_ext_ev;
        *ready = !ev_val || (producer && [producer waitUntilSignaledValue:ev_val timeoutMS:5000]);
        if (*ready) mtl_finish_gpu();
        else MLOG("[RED] screenshot skipped: the frame producer did not signal event %llu within 5 s", (unsigned long long)ev_val);
    }
    if (*ready) shot(src, path, 1, crop);
}
static void snap_note_present(uint64_t snap_v, uint64_t ticket);
static id<MTLSharedEvent> g_snap_ev;
// The present's picture copied into ring slot k on g_q4 (DM_PRESENT_QUEUE, non-snapshot presents), behind the frame's work and ahead of the game's next, then g_pring_ev signalled
// to ticket there. Returns what the present samples, or nil, and that present stays on g_q4, when the slot cannot be made or the source is not a single-sample 2D texture.
// The copy is all of level 0, the only level the present samples (its sampler has no mip filter); the crop applies to it as to the source. Sampling decodes nothing the source
// would not: a view of the slot takes the source's swizzle and, for sRGB, the non-sRGB format present_raw_src gives. The caller has waited for the slot's last present, which ran
// after the slot's last copy (its last reader and writer), and reset the slot's allocator, which encodes this copy and then the present: a remade slot's old texture can go at once.
static id<MTLTexture> present_copy(id<MTLTexture> src, int k, uint64_t ticket) {
    if (src.textureType != MTLTextureType2D || src.sampleCount != 1) {
        static int once; if (!once++) MLOG("present: a source of texture type %lu with %lu samples is presented on the game's queue", (unsigned long)src.textureType, (unsigned long)src.sampleCount);
        return nil;
    }
    MTLTextureSwizzleChannels sw = src.swizzle;
    MTLPixelFormat vf = present_raw_pf(src.pixelFormat);
    int plain = sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleGreen && sw.blue == MTLTextureSwizzleBlue && sw.alpha == MTLTextureSwizzleAlpha;
    int need_view = vf != MTLPixelFormatInvalid || !plain;
    if (vf == MTLPixelFormatInvalid) vf = src.pixelFormat;
    id<MTLTexture> t = g_pring[k].tex;
    if (!t || t.width != src.width || t.height != src.height || t.pixelFormat != src.pixelFormat || need_view != !!(t.usage & MTLTextureUsagePixelFormatView)) {
        if (t) res_remove(t);
        g_pring[k].tex = g_pring[k].view = nil;
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat width:src.width height:src.height mipmapped:NO];
        d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead | (need_view ? MTLTextureUsagePixelFormatView : 0);
        if (!(t = [g_dev newTextureWithDescriptor:d])) { RED_ONCE(180, "present: no texture for the copy's ring slot %d (%lux%lu format %lu); presented on the game's queue", k, (unsigned long)src.width, (unsigned long)src.height, (unsigned long)src.pixelFormat); return nil; }
        t.label = @"present copy"; res_add(t); res_commit(); g_pring[k].tex = t;
        MLOG("present: copy ring slot %d %lux%lu format %lu", k, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat);
    }
    id<MTLTexture> v = g_pring[k].view;
    MTLTextureSwizzleChannels vs = v.swizzle;
    if (!need_view) v = t;
    else if (!v || v == t || v.pixelFormat != vf || memcmp(&vs, &sw, sizeof sw)) {
        v = [t newTextureViewWithPixelFormat:vf textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1) swizzle:sw];
        if (!v) { RED_ONCE(181, "present: no view of the copy's ring slot %d (format %lu); presented on the game's queue", k, (unsigned long)vf); return nil; }
    }
    g_pring[k].view = v;
    id<MTL4CommandBuffer> cb = g_pring[k].cb;
    [cb beginCommandBufferWithAllocator:g_present_alloc4[k]];
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];   // after the frame's work
    [ce copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(src.width, src.height, 1) toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];   // the game's next writes to its texture come after the copy
    [ce endEncoding]; cb_end(cb, nil);
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        if (!f.error) return;
        MLOG("[RED] present copy command buffer error: %s", f.error.description.UTF8String); gpu_lost_check(f.error, "present copy");
        // The GPU may skip the signal after a failed command buffer (fence_ev_raise): the present waiting for it goes on. Only then: a raise from here ahead of the queue's own
        // signal of an earlier ticket would let that signal lower the value
        static os_unfair_lock lk = OS_UNFAIR_LOCK_INIT;
        os_unfair_lock_lock(&lk); if (g_pring_ev.signaledValue < ticket) g_pring_ev.signaledValue = ticket; os_unfair_lock_unlock(&lk);
    }];
    os_unfair_lock_lock(&g_res_commit_mu);   // apart from the residency set's commit, as the snapshot copy's (snap_take)
    uint64_t elapsed = q4_commit_elapsed(&cb, 1, o);
    [g_q4 signalEvent:g_pring_ev value:ticket];
    os_unfair_lock_unlock(&g_res_commit_mu);
    q4_commit_slow(elapsed, "present_copy (present copy)");
    return v;
}
static int g_pq_used_q4 = 1;   // presenting thread only: 1 when the last committed present ran on g_q4, 0 on g_pq4 (drains across queue switches for shared g_fx_present)
int front_fullscreen(void);
int front_screen_builtin(void);
static void present_ring_free(void) {   // caller drained g_pq_inflight (every copy and present reading g_pring has completed)
    int freed = 0;
    for (int k = 0; k < 3; k++) if (g_pring[k].tex) { res_remove(g_pring[k].tex); g_pring[k].tex = g_pring[k].view = nil; freed = 1; }
    if (freed) res_commit();
}
static int present_now(id<MTLTexture> src, uint64_t serial, double period, uint64_t frame, uint64_t ticket, const int crop[4], uint64_t ev_val, unsigned flags, id<CAMetalDrawable> supplied, double target_ts, double latch_ts, uint64_t snap_v, uint64_t pin_serial, int *pin_handed) {
    t_present_vi = (flags & PRESENT_VI_HDR) != 0;
    t_present_origin_ll = (flags & PRESENT_ORIGIN_LL) != 0;
    if (g_present_stall_ns) { struct timespec ts = {0, (long)g_present_stall_ns}; nanosleep(&ts, NULL); }
    g_present_n++;
    if (!g_fg_owing) gpu_keep_note(period);
    if (bootprof() && (g_present_n == 1 || g_present_n % 120 == 0)) {
        if (g_present_n == 1) g_bp_first_present = bp_now() - g_bp_t0;
        MLOG("[bootprof] t=%.3f s present #%llu: metallibs loaded %llu / %.1f ms; pipelines created %llu / %.1f ms (all synchronous on the submit thread); prewarmed and used: shaders %llu / render pipelines %llu / compute pipelines %llu; "
             "texture uploads %.1f MB / %llu first uploads + %llu re-uploads / %.1f ms; first present t=%.3f s", (bp_now() - g_bp_t0) / 1e9, g_present_n,
             g_bp_lib_n, g_bp_lib_ns / 1e6, g_bp_pso_n, g_bp_pso_ns / 1e6, g_warm_claim_shaders, g_warm_claim_rps, g_warm_claim_cps,
             g_bp_up_bytes / 1048576.0, g_pkg_uploads, g_pkg_reuploads,
             g_up_total_ns / 1e6, g_bp_first_present / 1e9);
    }
    PD("X ser=%llu", serial);
    g_present_ser = serial;
    if (!src) return 0;
    // The picture's shape for the front end's layout (front.h front_picture_shape): reported when its width / height changes by more than 0.1 %, not on a size change of the same
    // shape (1280x720 handheld, 1920x1080 docked)
    { static double last; double w, h; present_shape(&w, &h); double a = w / h;
      if (fabs(a - last) > last * 0.001) { last = a; MLOG("present: picture shape %.0fx%.0f (%.3f:1) for the front end's layout", w, h, a); front_picture_shape((int)w, (int)h); } }
    // A texture made on first resolution joins the residency set (res_add), which a submission commits; a window texture presented before any submission has used it was still
    // outside the committed set when the display command buffer sampled it. Super Smash Bros. Ultimate presents its window texture in its first frames before drawing into it:
    // the display queue page-faulted (kIOGPUCommandBufferCallbackErrorPageFault) and macOS then ignored every later command buffer of the process, so the window stayed pink
    // (headless runs never present, and every game before drew into a window texture before presenting it). A commit with nothing new costs nothing.
    // Snapshot and generated textures (serials 2^61 + n) live in g_snap_res (committed at creation), so skipping res_commit() avoids contending on g_res_commit_mu on the display link.
    if ((serial >> 61) != 1) res_commit_lazy();
    // DM_NVN_REGLUM=x0,y0,x1,y1:file (normalized coordinates): read back this region on every present and record "present sequence number, present time ns, region mean luminance, subsampled grayscale thumbnail (hex)" (diagnostic: verify that animation speed is independent of frame rate).
    // A separate command buffer is queued after this frame's rendering (the same queue executes in submit order); does not wait for the GPU and does not disturb frame pacing
    static int rl = -1; static float rr[4]; static FILE *rlf; static pthread_mutex_t rlmu = PTHREAD_MUTEX_INITIALIZER;
    if (rl < 0) { const char *e = getenv("DM_NVN_REGLUM"), *c = e ? strchr(e, ':') : NULL;
        rl = c && sscanf(e, "%f,%f,%f,%f", &rr[0], &rr[1], &rr[2], &rr[3]) == 4 && (rlf = fopen(c + 1, "w")) != NULL;
        if (e && !rl) MLOG("[RED] DM_NVN_REGLUM argument or file invalid: %s", e); }
    if (rl && (src.pixelFormat == MTLPixelFormatRGBA8Unorm || src.pixelFormat == MTLPixelFormatBGRA8Unorm || src.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB || src.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB)) {
        NSUInteger x0 = (NSUInteger)(rr[0] * src.width), y0 = (NSUInteger)(rr[1] * src.height), w = (NSUInteger)(rr[2] * src.width) - x0, h = (NSUInteger)(rr[3] * src.height) - y0;
        id<MTLBuffer> rb = [g_dev newBufferWithLength:w * h * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = q_cb(); id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(x0, y0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:rb destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:w * h * 4];
        [b endEncoding];
        unsigned long long n = g_present_n, tns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        dispatch_group_enter(g_present_readbacks);
        [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { (void)c; const uint8_t *q = rb.contents; uint64_t sum = 0;
            uint8_t g[4096]; NSUInteger ng = 0;   // Subsampled grayscale thumbnail (every 4th row / column, at most 4096 points), recorded along with the mean, for per-frame image correlation analysis
            for (NSUInteger y = 0; y < h; y += 4) for (NSUInteger x = 0; x < w && ng < sizeof g; x += 4) { const uint8_t *px = q + 4 * (y * w + x); g[ng++] = (uint8_t)((px[0] + px[1] + px[2]) / 3); }
            for (NSUInteger k = 0; k < w * h; k++) sum += q[4 * k] + q[4 * k + 1] + q[4 * k + 2];
            pthread_mutex_lock(&rlmu); fprintf(rlf, "%llu\t%llu\t%.4f\t", n, tns, sum / (3.0 * w * h));
            for (NSUInteger k = 0; k < ng; k++) fprintf(rlf, "%02x", g[k]);
            fputc('\n', rlf); fflush(rlf); pthread_mutex_unlock(&rlmu);
            dispatch_group_leave(g_present_readbacks); }];
        [cb commit];
    }
    // DM_NVN_SHOT=frame number[,frame number...]:path (%d in the path is replaced with the frame number)
    static long shots[4096]; static int nshot = -1; static const char *shot_path;   // up to 4096 frames (a burst over a frame range, for scoring frame by frame)
    if (nshot < 0) {
        nshot = 0; const char *e = getenv("DM_NVN_SHOT"), *c = e ? strchr(e, ':') : NULL;
        if (c) { shot_path = c + 1; for (const char *q = e; q < c && nshot < 4096; q = strchr(q, ',') ? strchr(q, ',') + 1 : c) shots[nshot++] = atol(q); }
    }
    int shot_ready = -1;
    for (int i = 0; i < nshot; i++) if ((long)g_present_n == shots[i]) { char path[1024]; snprintf(path, sizeof path, shot_path, (int)g_present_n); present_shot(src, path, crop, ev_val, &shot_ready);
        if (fg_on()) MLOG("frame generation: present %llu shot: %s", (unsigned long long)g_present_n, (serial >> 61) == 1 && (serial & (1ull << 40)) ? "a generated frame" : g_fg_owing ? "its present's own picture, after its generated frame" : "a present's own picture"); }
    pthread_mutex_lock(&g_shotq_mu);
    for (int i = 0; i < g_nshotq;) if (g_present_n >= g_shotq[i].frame) { present_shot(src, g_shotq[i].path, crop, ev_val, &shot_ready); g_shotq[i] = g_shotq[--g_nshotq]; } else i++;
    pthread_mutex_unlock(&g_shotq_mu);

    if (atomic_load(&g_gpu_lost) || atomic_load(&g_present_suspended)) return 0;
    CAMetalLayer *layer = (__bridge CAMetalLayer *)front_metal_layer();
    if (!layer) return 0;
#if TARGET_OS_OSX
    if (!layer.displaySyncEnabled) layer.displaySyncEnabled = YES;   // Windowed mode follows the display's vsync to prevent tearing
#endif
    hdr_layer_update(src.pixelFormat);   // DM_HDR: the layer the window's route wants, and the screen's headroom
    present_pipeline(layer.pixelFormat, present_route(src.pixelFormat, layer.pixelFormat));   // Same as the original path: the first frame compiles the pipeline before taking the drawable
    if (g_grab_cb) grab_present(src, crop, layer.drawableSize);   // Game picture needed by the whole-window screenshot (peek without the lock first; the real take locks inside the function)
    if (atomic_load_explicit(&g_cap_pending, memory_order_acquire)) grab_capture(src, crop);   // Clean native-resolution screenshot (dm_gfx_capture_next)
    uint64_t dt0 = now_ns();
    id<CAMetalDrawable> dr = supplied ? supplied : [layer nextDrawable];
    if (!supplied) g_drawable_ns += now_ns() - dt0;
    if (!dr) return 0;
    int alloc_i = g_fg_owing ? 3 + (int)(g_fg_shown % 3) : (int)(ticket % 3);
    if (!g_present_alloc4[alloc_i]) {   // frame generation's own three, at its first picture after a generated frame
        NSError *ae = nil; MTL4CommandAllocatorDescriptor *pad = [MTL4CommandAllocatorDescriptor new];
        pad.label = [NSString stringWithFormat:@"nvn-mtl present allocator %d (frame generation)", alloc_i];
        g_present_alloc4[alloc_i] = [g_dev newCommandAllocatorWithDescriptor:pad error:&ae]; g_present_cb[alloc_i] = [g_dev newCommandBuffer];
        g_present_uv[alloc_i] = [g_dev newBufferWithLength:sizeof(float) * PRESENT_UNIFORMS options:MTLResourceStorageModeShared];
        if (!g_present_alloc4[alloc_i] || !g_present_cb[alloc_i] || !g_present_uv[alloc_i]) MDIE("failed to create present allocator %d: %s", alloc_i, ae.localizedDescription.UTF8String);
        res_add(g_present_uv[alloc_i]); res_commit();
    }
    if (g_present_alloc_fence[alloc_i]) {
        uint64_t w0 = now_ns();
        pthread_mutex_lock(&g_pq_mu);
        while (g_present_alloc_done[alloc_i] < g_present_alloc_fence[alloc_i]) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
        pthread_mutex_unlock(&g_pq_mu);
        g_present_alloc_wait_ns += now_ns() - w0;
    }
    if (atomic_load(&g_present_suspended)) return 0;
    [g_present_alloc4[alloc_i] reset];
    // With DM_PRESENT_QUEUE active, presents run on g_pq4 so waitForDrawable: cannot hold back g_q4.
    // A snapshot present (snap_v != 0) reads its g_snap slot directly (no second copy; ordered via g_snap_ev / g_pres_ev);
    // a non-snapshot present copies into g_pring on g_q4 first (present_copy, ordered via g_pring_ev).
    // External producers (Vulkan/GL, serial >= EXT_SERIAL) already render off g_q4 and always stay on g_q4.
    int pq_mode = present_queue_mode(), ext_prod = serial >= EXT_SERIAL;
#if TARGET_OS_OSX
    const int is_osx = 1;
#else
    const int is_osx = 0;
#endif
    int want_pq = front_mac_present_queue_want(pq_mode, is_osx, front_fullscreen(), front_screen_builtin(), layer.opaque, ext_prod, pq_mode >= 2 ? sw_on(pq_mode) : 0);
    if (want_pq) want_pq = present_queue_ensure();
    if (pq_mode == FRONT_MAC_PQ_AUTO && !ext_prod) {
        static int auto_was;
        if (want_pq != auto_was) {
            auto_was = want_pq;
            MLOG("present: %s (DM_PRESENT_QUEUE=auto; frame %llu)", want_pq ? "external opaque fullscreen uses a queue of its own" : "back to the game's queue", (unsigned long long)atomic_load(&g_cur_frame));
        }
    }
    id<MTL4CommandQueue> q = g_q4; id<MTLTexture> show = src; int copied = 0;
    if (want_pq) {
        NSUInteger cr[4]; if (!present_crop_rect(src, crop, cr)) return 0;
        if (snap_v) {
            if (g_pq_used_q4) present_drain_inflight();   // an earlier g_q4 present may still use g_fx_present
            q = g_pq4;
            if (g_snap_ev && g_snap_ev.signaledValue < snap_v) [q waitForEvent:g_snap_ev value:snap_v];
        } else if ((show = present_copy(src, alloc_i, ticket))) {
            q = g_pq4; copied = 1;
            [q waitForEvent:g_pring_ev value:ticket];
        } else {   // on g_q4 for once: presents still on g_pq4 run first, as they share g_fx_present's scaler textures
            show = src;
            if (!g_pq_used_q4) present_drain_inflight();
        }
    } else if (!g_pq_used_q4) {
        present_drain_inflight();   // switched back to g_q4 (auto exit or DM_PRESENT_QUEUE=ab): drain g_pq4 presents first
        if (pq_mode == FRONT_MAC_PQ_AUTO) present_ring_free();
    }
    uint64_t hold_v = atomic_load(&g_present_hold_v); id<MTLSharedEvent> hold = hold_v ? g_present_hold : nil;
    if (hold) [q waitForEvent:hold value:hold_v];
    [q waitForDrawable:dr];
    id<MTL4CommandBuffer> cb = g_present_cb[alloc_i];
    [cb beginCommandBufferWithAllocator:g_present_alloc4[alloc_i]];
    int skip_fx = (flags & PRESENT_SKIP_FX) != 0 && fx_skip_double_on();
    if (skip_fx) {
        static _Atomic int once;
        if (!atomic_exchange(&once, 1)) MLOG("present upscaling: bypassed for frames already upscaled by DM_UPSCALER=metalfx (DM_FX_SKIP_DOUBLE=1)");
    }
    int kind = present_encode_m4(cb, show, dr.texture, crop, g_present_uv[alloc_i], skip_fx ? NULL : &g_fx_present);
    id<MTLResidencySet> drs = ((CAMetalLayer *)dr.layer).residencySet;   // the drawable's
    id<MTL4CommandBuffer> buffers[] = {cb};
    if (!kind) {
        if (copied) {
            // Its copy is already on g_q4 and reads the game's texture: encode a minimal blit so cb is non-empty and
            // ordered behind g_pring_ev on g_pq4, keeping the ticket in flight until the copy completes (g_ext_retire, the slot, the pin).
            mfx_order(cb, nil, MTLOriginMake(0, 0, 0), MTLSizeMake(0, 0, 0), nil);
            cb_end(cb, drs);
            if (pin_handed) *pin_handed = 1;
            MTL4CommitOptions *eo = [MTL4CommitOptions new];
            [eo addFeedbackHandler:^(id<MTL4CommitFeedback> f) { (void)src; present_completed(ticket, alloc_i, f, -1, 0, pin_serial); }];
            pthread_mutex_lock(&g_pq_mu); g_pq_inflight++; pthread_mutex_unlock(&g_pq_mu);
            os_unfair_lock_lock(&g_res_commit_mu);
            [q commit:buffers count:1 options:eo];
            os_unfair_lock_unlock(&g_res_commit_mu);
            g_present_alloc_fence[alloc_i] = ticket;
            g_pq_used_q4 = 0;
        } else {
            cb_end(cb, drs);
        }
        [q signalDrawable:dr]; return 0;
    }
    int fx_kind = kind == PRESENT_METALFX;
    cb_end(cb, drs);
    int on_pq = q == g_pq4;
    uint64_t pq_ev = on_pq && snap_v ? ++g_pres_ev_seq : 0;
    if (pq_ev) snap_note_present(snap_v, pq_ev);   // after encoding succeeded, so signalEvent(g_pres_ev) below is guaranteed
    if (pin_handed) *pin_handed = 1;
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    __block double committed = 0;   // CACurrentMediaTime right before the commit, the GPU times' base
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        (void)src;   // keep the presented texture alive until the GPU finishes executing the present
        if (!f.error && gpu_time_valid(f.GPUStartTime, f.GPUEndTime) && f.GPUStartTime >= committed) nvn_queue_history_put(&g_present_history, ticket, (f.GPUStartTime - committed) * 1e3);
        if (latch_ts > 0 && f.GPUEndTime > latch_ts) atomic_fetch_add(&g_link_latch_late_gpu, 1);
        present_completed(ticket, alloc_i, f, fx_kind, pq_ev, pin_serial);
    }];
    pthread_mutex_lock(&g_pq_mu); g_pq_inflight++; pthread_mutex_unlock(&g_pq_mu);
    os_unfair_lock_lock(&g_res_commit_mu);
    committed = CACurrentMediaTime();
    [q commit:buffers count:1 options:o];
    os_unfair_lock_unlock(&g_res_commit_mu);
    g_pq_used_q4 = !on_pq;
    if (target_ts > 0 && !g_fg_owing) {
        static double leads[300], e2e[300];   // e2e: game enqueue -> system-scheduled present (including the time waiting in the queue for the display-link callback), the full span of input latency that our side can read
        static uint64_t lead_n;
        leads[lead_n % 300] = (target_ts - CACurrentMediaTime()) * 1000.0; e2e[lead_n % 300] = g_link_it_tin > 0 ? (target_ts - g_link_it_tin) * 1000.0 : 0;
        lead_n++;
        if (lead_n % 300 == 0) {
            double a[300]; memcpy(a, leads, sizeof a);
            for (int i = 1; i < 300; i++) { double v = a[i]; int j = i - 1; while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
            double b[300]; memcpy(b, e2e, sizeof b);
            for (int i = 1; i < 300; i++) { double v = b[i]; int j = i - 1; while (j >= 0 && b[j] > v) { b[j + 1] = b[j]; j--; } b[j + 1] = v; }
            MLOG("display link up to tick %llu: ticks 300, presents %llu, empty ticks %llu (held for the present interval %llu), old frames dropped by merging %llu; submission ahead of target display p50 %.3f ms / min %.3f ms; game enqueue to target display p50 %.3f ms / min %.3f / max %.3f ms; standing frames drained %llu times; late latch took %llu presents, timed out %llu times",
                 (unsigned long long)g_link_tick_n, (unsigned long long)g_present_n, (unsigned long long)g_link_empty, (unsigned long long)g_link_held,
                 (unsigned long long)g_link_dropped, a[149], a[0], b[149], b[0], b[299], (unsigned long long)atomic_load(&g_link_drained), (unsigned long long)g_link_latched, (unsigned long long)g_link_latch_out);
        }
    }
    if (pq_ev) [q signalEvent:g_pres_ev value:pq_ev];
    g_present_alloc_fence[alloc_i] = ticket;
    // A drawable made before the front end changed the layer's format (front_layer_hdr, on its main thread) would be shown with the layer's new colour space and EDR setting,
    // which its route did not write for: checked as the last step before the present, so only a change landing between here and the present can still show one such frame
    if (dr.texture.pixelFormat != layer.pixelFormat) {
        [q signalDrawable:dr];
        MLOG("HDR: a drawable of format %lu after the layer changed to %lu: not presented", (unsigned long)dr.texture.pixelFormat, (unsigned long)layer.pixelFormat); return 0; }
#if TARGET_OS_SIMULATOR   // The iOS simulator SDK has no presentation-time callback and no minimum display duration (used only for picture acceptance, display-link ticks are not counted)
    [q signalDrawable:dr];
    (void)period; [dr present];
#else
    uint64_t pn = ticket;   // Record the present time by the game's present sequence number (ticket number): hle's present statistics are taken by "the game's nth present"; in the display link path the actual present count != the game's present count (old frames get merged and dropped)
    if (!g_fg_owing) [dr addPresentedHandler:^(id<MTLDrawable> d) {   // Actual presentation time (the time this frame is really put on screen, CACurrentMediaTime base)
        CFTimeInterval tt = d.presentedTime;
        nvn_present_history_put(&g_present_history, pn, tt > 0 ? tt : NVN_PRESENT_UNTIMED);
        pres_seen(pn, tt);
    }];
    // Each frame is displayed for at least one present period: when the GPU completion time jitters around a 120 Hz refresh boundary, the paired "25 ms + 8.33 ms" stutter no longer appears
#if TARGET_OS_OSX
    // Compatibility with Steam: its overlay hooks MTLCommandBuffer presentation,
    // not Metal 4's direct drawable presentation. Order its overlay work after
    // the Metal 4 rendering with a shared event and let the classic present
    // signal the drawable; keep the direct path unchanged without Steam.
    static int steam_present = -1;
    static id<MTLCommandQueue> steam_queue;
    static id<MTLSharedEvent> steam_event;
    static uint64_t steam_seq;
    if (steam_present < 0) {
        const char *enabled = getenv("DM_STEAM_OVERLAY_PRESENT");
        steam_present = (enabled && *enabled) ? atoi(enabled) != 0 : dlsym(RTLD_DEFAULT, "IsOverlayEnabled") != NULL;
        if (steam_present) {
            steam_queue = [g_dev newCommandQueue];
            steam_event = [g_dev newSharedEvent];
            if (!steam_queue || !steam_event) MDIE("cannot create Steam overlay presentation queue");
            MLOG("Steam overlay: presenting through a classic Metal command buffer");
        }
    }
    id<MTLCommandBuffer> steam_cb = steam_present ? [steam_queue commandBuffer] : nil;
    if (steam_cb) {
        uint64_t ev = ++steam_seq;
        [q signalEvent:steam_event value:ev];
        [steam_cb encodeWaitForEvent:steam_event value:ev];
        if (target_ts <= 0 && period > 0) [steam_cb presentDrawable:dr afterMinimumDuration:period];
        else [steam_cb presentDrawable:dr];
        [steam_cb commit];
    } else
#endif
    {
        [q signalDrawable:dr];
        if (target_ts > 0) [dr present];
        else if (period > 0) [dr presentAfterMinimumDuration:period]; else [dr present];
    }
#endif
    (void)frame;
    return 1;
}
// ---------- Present thread ----------
// NVN semantics: QueuePresentTexture only queues the present and returns immediately (the game often calls it while holding a lock; iOS real device: synchronously waiting for nextDrawable inside it
// takes about 30 ms, the lock is held about 90% of the time, and the loading thread starves). Taking the drawable, blit and present are all done on this thread in enqueue order.
// Ticket number = which enqueue it is (starting from 1); g_pq_done = the ticket number that has been processed (blit committed to the GPU queue).
// Swapchain texture return: before AcquireTexture gets a texture it waits for the ticket of that texture's previous present to be processed (mtl_present_wait), after which the commands the game draws into it
// are necessarily ordered after that blit on the GPU queue.
#define PQ 8
typedef struct { tex_t t; void *src; double period; uint64_t frame; int crop[4]; double t_in; uint64_t ev_val, snap_v, sub_v, gen; void *gen_src; unsigned flags; } pq_item;   // src: CFBridgingRetain'ed MTLTexture resolved at enqueue; gen/gen_src: frame generation's synthesized picture (0/NULL = none); flags: the frame's HDR answer and origin; snap_v: its snapshot copy (snap_commit_wait); sub_v: the submissions a present of the game's own texture follows (sub_commit_wait); t_in: the time the game queued the frame (CACurrentMediaTime); ev_val: see g_ext_ev
static void pq_drop_item(pq_item *it) {
    uint64_t ser = it->t.serial; void *src = it->src, *gsrc = it->gen_src; it->src = NULL; it->gen_src = NULL;
    if (ser && ser < EXT_SERIAL) mtl_tex_unpin(ser);
    if (src) CFRelease(src);
    if (gsrc) CFRelease(gsrc);
}
// External producer (the Vulkan layer, dm/gfx/vk) renders on its own queue and signals this event when a frame's rendering is done: the present of that frame waits for the value on g_q4
static void ext_wait(uint64_t v) { if (v && g_ext_ev) [g_q4 waitForEvent:g_ext_ev value:v]; }
static void snap_commit_wait(uint64_t v);
static pq_item g_pq[PQ];
static uint64_t g_pq_in;
static double g_link_vperiod, g_link_vhalf;   // virtual ticks (link_range): seconds per counted tick (0 = every callback is a tick) and half a refresh of the screen
// Frame generation on the display link (DM_FRAMEGEN, see fg_on): a present whose generated frame was shown owes its own picture half its present hold later (g_fg_owe_at).
// Under g_pq_mu; g_fg_owing (display link thread only) marks that present for present_now.
static pq_item g_fg_owe; static uint64_t g_fg_owe_tk, g_fg_owe_tick; static double g_fg_owe_at; static int g_fg_owed;
static uint64_t g_fg_late;
#define FG_STEADY 3
static int g_fg_steady, g_fg_starved; static uint64_t g_fg_paused_late, g_fg_paused_behind;
static void fg_owe_clear_locked(void) {
    void *s = g_fg_owe.src; g_fg_owe.src = NULL; g_fg_owed = 0;
    if (s) CFRelease(s);
}
static void link_slow_note(const char *what, uint64_t snap, uint64_t present, uint64_t alloc) {
    static uint64_t n;
    if (snap + present < 50000000ull) return;
    if (++n <= 20 || !(n % 100)) MLOG("display link callback took %.1f ms showing %s: %.1f ms waiting for its snapshot's commit, %.1f ms presenting (%.1f ms of it for a present allocator; #%llu)",
                                     (snap + present) / 1e6, what, snap / 1e6, present / 1e6, alloc / 1e6, (unsigned long long)n);
}

@interface NvMetalDisplayLinkDelegate : NSObject <CAMetalDisplayLinkDelegate>
@end

// Fallback for the display link going silent while in the foreground (two smoke-test hangs before merge: the display link stopped calling back while the app was in the foreground, nobody takes the queued frames, and the game waits forever for its previous present to be processed before "acquiring the next swapchain texture"):
// when mtl_present_wait has waited longer than STALL_NS and the display link has not called back for that long, drop the waiting frame and earlier queued frames as when entering the background (accounted as dropped frames) and let the game keep running; when the display link comes back things return to normal automatically.
// One stall logs one hint line, and one line on recovery (neither is a failure); only when the same stall lasts longer than STALL_RED_NS is it a failure. All under g_pq_mu
#define STALL_NS 100000000ull
#define STALL_RED_NS 2000000000ull
static uint64_t g_stall_t0, g_stall_drop, g_stall_n; static int g_stall_red, g_stall_logged;
// When the display link stays silent for LINK_RESCUE_NS while the app is active, presents stop waiting for it: mode 0 (the present thread takes drawables itself), so the
// picture keeps moving instead of standing still on dropped frames (d2r-mobile afad65c, via MacNativeGames cf1e629: an iPhone's link stopped while active and the picture
// froze for 80 s; macOS also pauses the link of a window it takes for covered). The link is tried again after g_rescue_back_ns (link_sync), which doubles on each new
// stall up to 60 s. The requested g_dm_present_link stays unchanged; all rescue state changes take g_pq_mu, and link_sync handles the link object on the enqueue thread.
#define LINK_RESCUE_NS 500000000ull
static _Atomic int g_rescue_mode;   // Also read by link_on without g_pq_mu, to stop pacing on silent ticks immediately
static uint64_t g_rescue_back_at, g_rescue_back_ns = 3000000000ull, g_rescue_n;
// A link tried again after a rescue is on probation: once attached to its run loop, one that has not called back within link_probe_ns() of active time goes back to the rescue
// at once instead of waiting STALL_NS (100 ms) and dropping frames for LINK_RESCUE_NS (500 ms). The first accepted callback ends probation. Under g_pq_mu
#define LINK_PROBE_NS 67000000ull
static int g_link_probe_pending;
static uint64_t g_link_probe_at, g_link_probe_fail;
// The display link watchdog only recognizes the "active" state: when the App loses active status (pulling down Control Center / notifications, incoming call, system popup) and in the background the system does not call back anyway, and the picture is covered too -- the frame-drop fallback stays as before,
// but it is not counted as stuck and no failure is reported; the stall is measured from the later of "the most recent callback / the most recent activation" (A16 logs: 8–17 seconds inactive and 17 seconds in the background were both reported as "stuck in foreground")
__attribute__((weak)) int dm_focus_now(void) { return 1; }   // The host's hle_oe.c provides the strong definition; when graphics unit tests do not link the host it is treated as always active
__attribute__((weak)) uint64_t dm_focus_in_since(void) { return 0; }
// A covered Mac window (no part on screen): macOS fires its display link about once a second, so a game the link paces drops to a few frames a second (Star Fox:
// 333 ms frames while the player typed in another app; Breath of the Wild stepped up to 3 vsyncs behind another window and stayed there). While the front end says
// so, link_sync runs mode 0, as a rescue does: the present thread takes drawables itself and the acquire waits for the host's own clock at the present interval
// (nvnWindowAcquireTexture in hle_nvn.c), the same frame step and targets as with the link. Visible again, the requested mode returns with a fresh stall clock.
// Focus is not involved: the window may be covered while the game keeps focus (DM_FOCUS_KEEP) and in front while another app is active
__attribute__((weak)) int front_window_covered(void) { return 0; }   // front_mac.m; graphics unit tests and iOS have none
static _Atomic int g_covered;   // link_sync's sample of front_window_covered; also read by link_on, NvMetalDisplayLinkDelegate and mtl_present_wait without g_pq_mu
// Bypass CAMetalDisplayLink for plain 60/30 fps in fullscreen on a multiple-of-120 Hz variable-refresh screen (ProMotion, issue #3816): on macOS 27.2.1 (M2 Max and M4 Pro),
// presenting on every 2nd tick of a 120 Hz CAMetalDisplayLink shifts the link's targetPresentationTimestamp cadence from 8.33 ms to 12.50/20.83 ms after ~96-110 s (53.3-58.6 fps,
// +4.17 ms offset), even at 2 ms GPU, SDR, no HUD, and classic Metal 3. Set by link_sync; also read by link_on, NvMetalDisplayLinkDelegate and link_watchdog_active without g_pq_mu
static _Atomic int g_vrr_no_link;
static int link_watchdog_active(void) { return dm_focus_now() == 1 && !atomic_load(&g_covered) && !front_window_covered() && !atomic_load(&g_vrr_no_link); }
// DM_PRESENT_DRAIN=1 / 0: whether frames standing in the present queue are drained (nvn_link_drain.h). On by default on the Mac; off on iOS, where it has not been measured
static int g_link_drain_on = -1;   // -1 = not read yet (file-level so that t_present_rescue can set it)
static int link_drain_on(void) {
    if (g_link_drain_on < 0) {
        const char *e = getenv("DM_PRESENT_DRAIN"); g_link_drain_on = e ? atoi(e) != 0 : TARGET_OS_OSX;
        MLOG("display link: frames standing in the present queue are %s (DM_PRESENT_DRAIN)", g_link_drain_on ? "drained: the acquire waits them out once the game has kept up for 2 s" : "left standing");
    }
    return g_link_drain_on;
}
// DM_PRESENT_LATCH=1 / 0: whether the callback that woke the game's acquire waits for its present (nvn_link_latch.h). On by default on the Mac; off on iOS, where it has not been measured
static int g_link_latch_on = -1;   // -1 = not read yet
static int link_latch_on(void) {
    if (g_link_latch_on < 0) {
        const char *e = getenv("DM_PRESENT_LATCH"); g_link_latch_on = e ? atoi(e) != 0 : TARGET_OS_OSX;
        MLOG("display link: %s (DM_PRESENT_LATCH)", g_link_latch_on ? "the callback that woke the acquire waits briefly for its present and takes it" : "each callback takes the frame already queued");
    }
    return g_link_latch_on;
}
// Estimated seconds from wk_cb to GPU completion (game draws + present pass) if `frame` had been latched on wk_cb; -1 when GPU timing for `frame` is unavailable
// (external Vulkan / GL producers or synthetic tests with no NVN draw submissions). Uses g_gpu[frame % GRING], whose t1 shares the CACurrentMediaTime base with wk_cb
static double link_gpu_lead(uint64_t frame, double t_in, double cb, double wk_cb, double pres_gpu, int external) {
    if (external || wk_cb < 0) return -1;
    unsigned k = frame % GRING; uint64_t tag = frame + 1;
    if (atomic_load_explicit(&g_gpu[k].frame, memory_order_acquire) != tag) return -1;
    int pend = atomic_load_explicit(&g_gpu[k].pending, memory_order_acquire);
    uint64_t t1 = atomic_load_explicit(&g_gpu[k].t1, memory_order_relaxed);
    if (atomic_load_explicit(&g_gpu[k].frame, memory_order_acquire) != tag) return -1;
    double end;
    if (pend) end = cb;
    else if (t1) end = t1 / 1e9;
    else return -1;
    if (t_in > end) end = t_in;
    return end + pres_gpu - wk_cb;
}
// Once per frame the display-link callback takes (its thread): cb the callback's time, age how long the frame waited in the queue, tick the display link's actual tick period
// (all seconds, nvn_link_tick_period), dropped whether older frames were merged away on this tick, lead, gpu_lead and room the frame's CPU present and GPU completion after the
// callback that woke its acquire and that callback's room (nvn_link_latch_spare; room 0 when the latch does not run for it, gpu_lead < 0 when GPU timing is unavailable). Asks
// the next acquire for the ticks the queued frames have to spare (g_link_drain_req). Not with present snapshots, which run the game a frame ahead on purpose. On the 120 Hz link
// the late latch stays off (room 0), so only genuinely standing ticks (age >= 1/120 s + LINK_DRAIN_MARGIN) are drained, preserving the normal ~6.8 ms queue slack while clearing
// standing frames after startup or hitches
static void link_drain_note(double cb, double age, double tick, int dropped, double lead, double gpu_lead, double room) {
    if (!link_drain_on()) return;
    int ok = !dropped && !mtl_snap_on();
    int k = nvn_link_drain_next(&g_link_drain, cb, age, tick, atomic_load(&g_link_blocked_ns) / 1e9, ok, lead, gpu_lead, room);
    if (k) atomic_store(&g_link_drain_req, k);
    if (k & LINK_DRAIN_LATCH) g_link_latch_misses = 0;   // its early frames show the presents come in time again: the end of the drain latches whatever the give-up said
}
static int link_screen_slow(int rate) { return nvn_screen_too_slow(rate, front_screen_max_fps()); }
static int period_screen_slow(double period) { return link_screen_slow(period > 0 ? nvn_period_hz(period) : mtl_fps_target()); }
int mtl_link_screen_slow(int rate) { return link_screen_slow(rate); }
static void slow_screen_note(int slow, int rate) {
    static _Atomic int was;
    if (atomic_exchange(&was, slow) == slow) return;
    int hz = front_screen_max_fps();
    if (slow) MLOG("present: screen %d Hz is slower than %d fps: the host paces the game at %d fps and shows the newest frame each refresh", hz, rate, rate);
    else if (hz > 0) MLOG("present: screen %d Hz keeps up with %d fps again: back to display-paced presentation", hz, rate);
}
static struct timespec link_deadline(uint64_t ns);
@implementation NvMetalDisplayLinkDelegate
- (void)metalDisplayLink:(CAMetalDisplayLink *)link needsUpdate:(CAMetalDisplayLinkUpdate *)update {
    (void)link;
    double cb = CACurrentMediaTime();
    pthread_mutex_lock(&g_pq_mu);
    // A callback that cannot take a present must not reset the watchdog or count a pacing tick. The next enqueue that hands off the layer may be waiting for a texture.
    if (!g_dm_present_link || g_rescue_mode || atomic_load(&g_covered) || atomic_load(&g_vrr_no_link)) { pthread_mutex_unlock(&g_pq_mu); return; }
    g_link_probe_at = 0;   // the tried link called back: off probation
    if (g_stall_t0) { uint64_t since = dm_focus_in_since(), t = now_ns();
        MLOG("display link recovered: stalled %.0f ms (%.0f ms of it active), fallback dropped %llu frames (stall #%llu)", (t - g_stall_t0) / 1e6, (t - (g_stall_t0 > since ? g_stall_t0 : since)) / 1e6, (unsigned long long)g_stall_drop, (unsigned long long)g_stall_n); g_stall_t0 = 0; }
    pthread_mutex_unlock(&g_pq_mu);
    double vp = g_link_vperiod, tick_time = update.targetPresentationTimestamp;
    if (vp > 0) {   // virtual ticks: only the refresh nearest each slot of a steady clock at the wanted rate counts (link_range)
        static double next, vp_was;
        if (vp != vp_was || tick_time > next + vp) { next = tick_time; vp_was = vp; }   // the first callback, a new rate, or after a stall: the clock starts again here
        if (tick_time < next - g_link_vhalf) return;
        tick_time = next;   // the hold follows counted slots even when their physical refreshes are unevenly spaced
        next += vp;
    }
    const int rate = mtl_link_rate();
    const double tick_period = nvn_link_tick_period(rate, vp, front_screen_max_fps(), front_screen_variable_refresh());
    static double cb_prev, gap_max; static int nticks;   // for link history: callbacks counted as ticks since the previous present, and the longest interval between them
    const double cb_gap = cb_prev > 0 ? cb - cb_prev : 0;
    if (cb_gap > gap_max) gap_max = cb_gap;
    cb_prev = cb; nticks++;
    pthread_mutex_lock(&g_link_mu);
    __atomic_store_n(&g_link_tick_ns, now_ns(), __ATOMIC_RELAXED);
    const uint64_t tick = ++g_link_tick_n;
    const int woke = g_link_waiter && tick >= g_link_waiter;   // this tick wakes an acquire, whose present follows shortly
    const int drain_end = woke && g_link_waiter_end;   // and it ends a drain into the latch (mtl_link_wait_ticks): the queue has run empty for it
    pthread_cond_broadcast(&g_link_cv);
    pthread_mutex_unlock(&g_link_mu);
    pthread_mutex_lock(&g_pq_mu);
    // Checked again: the queue lock was released to publish the tick, and rescue or a mode change can take the queue away from this callback in that interval.
    if (!g_dm_present_link || g_rescue_mode || atomic_load(&g_covered) || atomic_load(&g_vrr_no_link)) { fg_owe_clear_locked(); pthread_mutex_unlock(&g_pq_mu); return; }
    // Keep a multi-tick frame on screen until its hold ends, even if the next frame is already queued.
    // Release once either the counted hold ticks have elapsed (matching mtl_link_wait_ticks even when CAMetalDisplayLink callbacks jitter slightly short of the nominal period) or the wall-clock presentation hold has elapsed (when macOS skipped a callback).
    const int hold = g_link_hold_until > 0 && tick < g_link_hold_tick && tick_time < g_link_hold_until - 0.002;
    // Frame generation: show the real picture owed after its generated frame once half the hold has elapsed (unless the hold is over and a newer present already waits).
    if (g_fg_owed && (tick >= g_fg_owe_tick || tick_time >= g_fg_owe_at - 0.002)) {
        int newer = !hold && g_pq_read != g_pq_in;
        pq_item ow = g_fg_owe; uint64_t tk = g_fg_owe_tk;
        g_fg_owe.src = NULL; g_fg_owed = 0;
        if (!newer && !atomic_load(&g_present_suspended)) {
            if (!(++g_fg_shown % 1800)) MLOG("frame generation on the display link: %llu generated frames shown, each followed by its present's own picture; %llu of those skipped for a newer present; "
                                             "presents shown without theirs while frames dropped: %llu late or after a late one, %llu taken over dropped ones or after them", (unsigned long long)g_fg_shown, (unsigned long long)g_fg_late,
                                             (unsigned long long)g_fg_paused_late, (unsigned long long)g_fg_paused_behind);
            atomic_fetch_add(&g_link_presenting, 1);
            pthread_mutex_unlock(&g_pq_mu);
            g_fg_owing = 1; uint64_t p0 = now_ns(), a0 = g_present_alloc_wait_ns;
            @autoreleasepool {
                id<MTLTexture> osrc = ow.src ? CFBridgingRelease(ow.src) : nil; ow.src = NULL;
                if (!atomic_load(&g_present_suspended) && osrc) present_now(osrc, ow.t.serial, 0, ow.frame, tk, ow.crop, ow.ev_val, ow.flags, update.drawable, update.targetPresentationTimestamp, 0, ow.snap_v, 0, NULL);
            }
            g_fg_owing = 0;
            pthread_mutex_lock(&g_pq_mu);
            atomic_fetch_sub(&g_link_presenting, 1);
            pq_done_catchup_locked();
            if (atomic_load(&g_present_suspended)) pthread_cond_broadcast(&g_pq_cv);
            pthread_mutex_unlock(&g_pq_mu);
            link_slow_note("a picture after its generated frame", 0, now_ns() - p0, g_present_alloc_wait_ns - a0);
            return;
        }
        if (ow.src) CFRelease(ow.src);
        g_fg_late++;
    }
    // The late latch (nvn_link_latch.h): wait briefly for the woken acquire's present (g_pq_mu is released while waiting, so present_enqueue can queue it; a present that
    // finds the queue full waits for this callback, and the wait is bounded). Not with present snapshots, which run the game a frame ahead of the screen on purpose.
    // Only into an empty queue: a frame that stands (one that missed the previous tick) goes out first, in order as without the latch, until a drain (link_drain_note) lets
    // the queue run empty again. Taking the latched present over it dropped that frame: about 3 a second on a built-in ProMotion screen, where presents came late more often
    // Only on the 60 Hz link, where it was measured. Not on the 120 Hz link (where plain standing-frame drains run with room 0) and not on the 30 Hz power-saving link
    const int latch = link_latch_on() && rate == 60 && !mtl_snap_on() && !link_screen_slow(rate);
    const double room = latch ? update.targetTimestamp - cb : 0;   // read only with the latch: the update's targetTimestamp is all it needs it for
    static uint64_t woken_n; if (woke) woken_n++;   // woken callbacks: the probe counts these, whatever ticks the acquire waits
    static uint64_t seen_late_gpu;
    int force_exit = 0;
    if (latch) {
        uint64_t lg = atomic_load(&g_link_latch_late_gpu);
        int gpu_missed = lg != seen_late_gpu; seen_late_gpu = lg;
        int fresh = g_link_drain.in && g_link_drain.held < LINK_LATCH_GIVE_UP;
        force_exit = nvn_link_latch_check(&g_link_latch_health, cb_gap, tick_period, gpu_missed, fresh);
        if (force_exit) { g_link_latch_misses = LINK_LATCH_GIVE_UP; g_link_latch_exits++; }
    } else {
        seen_late_gpu = atomic_load(&g_link_latch_late_gpu);
        g_link_latch_health = (nvn_link_latch_health){0};
    }
    if (latch) {   // the room the latch has: the time from the callback to its targetTimestamp, logged every 300 ticks
        static double rmin = 1e9, rsum; static int rn; double r = room;
        if (r < rmin) rmin = r;
        rsum += r;
        if (++rn == 300) { MLOG("display link: from the callback to its targetTimestamp over 300 ticks: min %.2f ms, mean %.2f ms (late latch: %llu presents taken, %llu timeouts, %llu exits (%llu late GPU), entered by %llu drains, the next needs %.0f s of early frames)", rmin * 1e3, rsum / rn * 1e3, (unsigned long long)g_link_latched, (unsigned long long)g_link_latch_out, (unsigned long long)g_link_latch_exits, (unsigned long long)atomic_load(&g_link_latch_late_gpu), (unsigned long long)g_link_drain.entries, LINK_DRAIN_SECS * (double)(1u << g_link_drain.back)); rmin = 1e9; rsum = 0; rn = 0; }
    }
    // The drain's clock with the latch (nvn_link_latch_spare): the last two callbacks that woke an acquire and their room to targetTimestamp, so each frame taken is timed from the wake before it
    static double wk_cb[2] = {-1, -1}, wk_room[2];
    if (woke && latch) { wk_cb[1] = wk_cb[0]; wk_room[1] = wk_room[0]; wk_cb[0] = cb; wk_room[0] = room; }
    int latched_now = 0;
    if (!force_exit && woke && !hold && g_pq_read == g_pq_in && latch) {
        double w = nvn_link_latch_wait(cb, cb + room, tick_period, g_link_latch_misses, woken_n, drain_end);
        if (w > 0) {
            const uint64_t in0 = g_pq_in; struct timespec ts = link_deadline((uint64_t)(w * 1e9));
            while (g_pq_in == in0) if (pthread_cond_timedwait(&g_pq_cv, &g_pq_mu, &ts) == ETIMEDOUT) break;
            if (g_pq_in > in0) { g_link_latched++; g_link_latch_misses = 0; latched_now = 1; } else { g_link_latch_out++; g_link_latch_misses++; }
        }
    }
    if (g_pq_read == g_pq_in || atomic_load(&g_present_suspended)) { g_link_latch_health.prev = 0; g_link_empty++; if (g_pq_read == g_pq_in && !hold) g_fg_starved = 1; pthread_mutex_unlock(&g_pq_mu); return; }
    if (hold) { g_link_latch_health.prev = 0; g_link_held++; pthread_mutex_unlock(&g_pq_mu); return; }
    uint64_t first = g_pq_read + 1, ticket = g_pq_in;
    // In order, one frame per tick and at most one behind the newest: two waiting, the older now and the newer on the next tick; three or more, the older ones are dropped. Taking the newest
    // dropped the one before whenever two frames landed in the same refresh, as frames of a 60 fps game that take 16-17.5 ms do, and the next frame then stayed up 33 ms
    // (Dark Souls Remastered, from PR #31: presents within 14.7-18.7 ms 98.2 -> 99.98 %, about 2 ms more from enqueue to display). DM_PRESENT_FIFO=0 takes the newest, as before
    static int fifo = -1; if (fifo < 0) { const char *e = getenv("DM_PRESENT_FIFO"); fifo = !(e && !strcmp(e, "0")); MLOG("display link: %s", fifo ? "frames in order, at most one behind" : "the newest frame each tick (DM_PRESENT_FIFO=0)"); }
    const int slow_screen = period_screen_slow(g_pq[(ticket - 1) % PQ].period);
    if (fifo && !slow_screen && ticket > first) ticket = ticket - first >= 2 ? g_pq_in - 1 : first;
    pq_item *slot = &g_pq[(ticket - 1) % PQ]; pq_item it = *slot; slot->src = NULL; slot->gen_src = NULL; g_link_it_tin = it.t_in;
    const double pres_gpu = g_present_gpu_s;
    {   // Frame generation pauses while frames drop (FG_STEADY): a late present or one taken over dropped older presents shows its own picture until FG_STEADY consecutive presents arrive on time.
        int behind = ticket > first, late = g_fg_starved; g_fg_starved = 0;
        g_fg_steady = behind || late ? 0 : g_fg_steady + 1;
        if (it.gen && g_fg_steady < FG_STEADY) {
            it.gen = 0; if (it.gen_src) { CFRelease(it.gen_src); it.gen_src = NULL; }
            if (behind) g_fg_paused_behind++; else g_fg_paused_late++;
        }
    }
    g_pq_read = ticket;
    atomic_fetch_add(&g_link_presenting, 1);
    if (ticket > first) { g_link_dropped += ticket - first; for (uint64_t k = first; k < ticket; k++) { nvn_present_history_put(&g_present_history, k, -1); pq_drop_item(&g_pq[(k - 1) % PQ]); } }   // Old frames merged and dropped are recorded as "not presented", so the present statistics honestly count them as dropped frames
    if (ticket > 1 && g_pq_done < ticket - 1) g_pq_done = ticket - 1;
    nvn_link_history_put(&g_present_history, (nvn_link_time){ticket, update.targetPresentationTimestamp, (update.targetPresentationTimestamp - cb) * 1e3, gap_max * 1e3, nticks}); nticks = 0; gap_max = 0;
    pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
    // Hold the whole ticks of the frame's period. The acquire distributes fractional ticks (e.g. 75 fps on a 120 Hz link), and present_period truncates to whole nanoseconds.
    const double hold_ticks = floor((it.period + 1e-9) / tick_period);
    // The drain (nvn_link_drain.h), with the latch's rule for frames of one vsync: a frame the callback holds for two ticks (present interval 2) is taken on a tick that woke
    // no acquire, so the latch cannot run there. A drain into the latch asks the next acquire to wait the ticks the queued frames have to spare: the callback shows them on the
    // ticks between, so the screen neither repeats nor drops a frame (the game loses those ticks of wall time once), the queue runs empty, and the callback that ends the drain
    // latches its own present, as do the woken callbacks after it. A frame that comes late after that stands again: the callback goes back to taking frames in order, and a
    // fallback soon after the drain backs it off (nvn_link_drain_next)
    if (!slow_screen) {
        const int k = !latch || hold_ticks >= 2 ? -1 : it.t_in >= wk_cb[0] ? 0 : it.t_in >= wk_cb[1] ? 1 : -1;
        const double gl = k < 0 ? -1 : link_gpu_lead(it.frame, it.t_in, cb, wk_cb[k], pres_gpu, it.ev_val != 0);
        link_drain_note(cb, cb - it.t_in, tick_period, ticket > first, k < 0 || wk_cb[k] < 0 ? -1 : it.t_in - wk_cb[k], gl, k < 0 ? 0 : wk_room[k]);
    }
    int submitted; uint64_t s0 = now_ns();
    ext_wait(it.ev_val); snap_commit_wait(it.snap_v); sub_commit_wait(it.sub_v);
    uint64_t p0 = now_ns(), a0 = g_present_alloc_wait_ns;
    int gen = it.gen && it.gen_src && hold_ticks >= 2;
    @autoreleasepool {
        id<MTLTexture> show_src = nil;
        if (gen) {
            show_src = CFBridgingRelease(it.gen_src); it.gen_src = NULL;
        } else {
            if (it.gen_src) { CFRelease(it.gen_src); it.gen_src = NULL; }
            show_src = it.src ? CFBridgingRelease(it.src) : nil; it.src = NULL;
        }
        uint64_t pin_ser = it.t.serial < EXT_SERIAL ? it.t.serial : 0; int pin_handed = 0;
        submitted = !atomic_load(&g_present_suspended) && show_src && present_now(show_src, gen ? it.gen : it.t.serial, it.period, it.frame, ticket, it.crop, it.ev_val, it.flags, update.drawable, update.targetPresentationTimestamp, latched_now ? update.targetTimestamp : 0, it.snap_v, pin_ser, &pin_handed);
        if (pin_ser && !pin_handed) mtl_tex_unpin(pin_ser);
    }
    g_link_latch_health.prev = submitted && latched_now;
    g_link_hold_until = submitted && hold_ticks >= 2 ? tick_time + hold_ticks * tick_period : 0;
    g_link_hold_tick = g_link_hold_until > 0 ? tick + (uint64_t)hold_ticks : 0;
    void *drop_src = NULL;
    pthread_mutex_lock(&g_pq_mu);
    atomic_fetch_sub(&g_link_presenting, 1);
    if (gen) {
        if (submitted && !atomic_load(&g_present_suspended)) {
            fg_owe_clear_locked();
            g_fg_owe = it; g_fg_owe_tk = ticket; g_fg_owe_at = tick_time + hold_ticks * tick_period / 2.0; g_fg_owe_tick = tick + (uint64_t)ceil(hold_ticks / 2.0); g_fg_owed = 1;
        } else {
            drop_src = it.src; it.src = NULL;
        }
    }
    if (!submitted && ticket > g_pq_done) g_pq_done = ticket;
    pq_done_catchup_locked();
    if (!submitted || atomic_load(&g_present_suspended)) pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
    if (drop_src) CFRelease(drop_src);
    link_slow_note(gen ? "a generated frame" : "a present", p0 - s0, now_ns() - p0, g_present_alloc_wait_ns - a0);
}
@end

static CAMetalDisplayLink *g_link; static CFRunLoopRef g_link_rl; static int g_link_started;
static int g_link_owns_layer;   // Under g_pq_mu: nextDrawable throws while the layer has the display link object attached, so the present thread that takes its own drawable and the display link object are mutually exclusive
static int link_on(void) { return g_dm_present_link && !atomic_load(&g_rescue_mode) && !atomic_load(&g_covered) && !atomic_load(&g_vrr_no_link) && g_link != nil; }
// Screens whose refresh rate is not a multiple of the link's (144 or 165 Hz against 60 or 30): asked for 60 Hz, the system fires the link on every third refresh of a 165 Hz screen,
// 55 Hz, and a game paced by the link runs at 55 fps (27.5 at 30). There the link runs at the screen's rate and only the refreshes nearest a steady clock of the wanted rate count as
// ticks (g_link_vperiod, NvMetalDisplayLinkDelegate): 60 a second on average, each frame shown on the refreshes nearest its 1/60 s slot. DM_LINK_VTICK=0 keeps the system's choice.
// In fullscreen the Mac front end switches such a screen to a rate that is a multiple where it has one (front_screen_match), and the range is set again for it (link_sync)
__attribute__((weak)) int front_screen_settling(void) { return 0; }   // front_mac.m: startup fullscreen not entered yet, fullscreen match pending, or mode switched under 1 s ago
__attribute__((weak)) int front_screen_max_fps(void) { return 0; }   // front_mac.m, front_ios.m; some graphics unit tests supply their own
__attribute__((weak)) int front_screen_capable_fps(void) { return front_screen_max_fps(); }   // front_mac.m: native rate before front_screen_match; iOS and unit tests follow front_screen_max_fps
__attribute__((weak)) void front_screen_match(int fps) { (void)fps; }   // front_mac.m; graphics unit tests and iOS have none
__attribute__((weak)) void front_picture_shape(int w, int h) { (void)w; (void)h; }   // front_mac.m, front_ios.m; graphics unit tests have none
static CAFrameRateRange link_range(int mode) {
    static int on = -1; if (on < 0) { const char *e = getenv("DM_LINK_VTICK"); on = !(e && !strcmp(e, "0")); }
    int rate = mode == 3 ? 30 : mode == 2 ? 120 : 60, hz = on ? front_screen_max_fps() : 0;
    if (hz > rate && hz % rate) {   // at 120 fps too: a game stepping by its target must not get 144 ticks a second
        if (g_link_vperiod != 1.0 / rate) MLOG("display link at the screen's %d Hz, counting a tick every 1/%d s (the screen's rate is not a multiple of it)", hz, rate);
        g_link_vhalf = 0.5 / hz; g_link_vperiod = 1.0 / rate;
        return CAFrameRateRangeMake(rate, hz, hz);
    }
    g_link_vperiod = 0;
    return mode == 3 ? CAFrameRateRangeMake(30, 30, 30) : mode == 2 ? CAFrameRateRangeMake(60, 120, 120) : CAFrameRateRangeMake(60, 60, 60);
}
// The display link's frame latency: 2 in variable-refresh fullscreen, 1 otherwise (DM_PRESENT_LATENCY overrides both). In a window the system calls back about 50 ms before the target display
// time; in fullscreen it shows the layer directly and, at latency 1, calls back only one 60 Hz period (16 ms) ahead. There, on ProMotion screens (M4 Pro, M5 Max), it shows some
// presents one 120 Hz refresh late and the link skips its next tick, though the callbacks run on time and no GPU work is in the way; the frame step read the late frames as load
// and stepped to 20 fps on frames costing 0.1-0.6 vsyncs, and the game presented 15 frames a second (issues #347, #348). Latency 2 gives 33 ms and removed most of the misses on
// both machines, for one more frame of input lag in variable-refresh fullscreen only. Fixed-rate screens do not need this workaround (#822). Why the system misses at 16 ms,
// and why a fixed-rate screen still has about 20 ms more presentation delay with the link at either latency, remain open (docs/reference/frame-rate.md)
__attribute__((weak)) int front_fullscreen(void) { return 0; }   // front_mac.m; graphics unit tests and iOS have none
__attribute__((weak)) int front_screen_variable_refresh(void) { return 0; }   // front_mac.m; graphics unit tests and iOS have none
__attribute__((weak)) int front_screen_builtin(void) { return 1; }   // front_mac.m; graphics unit tests and iOS have none
// Latency 2 also while the automatic 60 Hz link shows the late frames of a 30 fps cap at the next vsync (hle_nvn.c fstep_tick, mtl_set_fstep_fine): at latency 1 it calls back
// 16.5 ms before the target time and takes a frame whose GPU work is still running, so on a ProMotion screen the present lands one 120 Hz refresh late and the link skips its next
// tick; the acquire, which counts ticks, then held each frame 50 ms (Ocarina of Time's title on an M1 iPad: 40 ms frames, 25 → 20 fps) or the screen showed them 33 / 38 / 42 ms
// apart. Latency 2 is the 33 ms lead the 30 Hz link has at latency 1, so the input lag is that of the cap's own link. An explicit DM_PRESENT_LINK keeps its own latency policy.
static _Atomic int g_fstep_fine;
void mtl_set_fstep_fine(int on) { atomic_store(&g_fstep_fine, on != 0); }
static _Atomic int g_vrr_active_fps;   // active Switch 2 VRR rate from hle_nvn.c (0 = none)
void mtl_set_vrr_fps(int fps) {
    int v = fps > 0 ? fps : 0;
    if (atomic_load_explicit(&g_vrr_active_fps, memory_order_relaxed) != v)
        atomic_store_explicit(&g_vrr_active_fps, v, memory_order_relaxed);
}
static int mtl_vrr_fps(void) { return atomic_load_explicit(&g_vrr_active_fps, memory_order_relaxed); }
static _Atomic int g_present_cap_fps;   // active host frame-rate cap from hle_nvn.c (0 = uncapped)
void mtl_set_present_cap_fps(int fps) {
    int v = fps > 0 ? fps : 0;
    if (atomic_load_explicit(&g_present_cap_fps, memory_order_relaxed) != v)
        atomic_store_explicit(&g_present_cap_fps, v, memory_order_relaxed);
}
static int mtl_present_cap_fps(void) { return atomic_load_explicit(&g_present_cap_fps, memory_order_relaxed); }
static int link_fine_lat(void) { return !g_present_link_env && atomic_load(&g_fstep_fine); }
// CAMetalDisplayLink accepts only 1 or 2. Compare its readback with the supported request, or an oversized override rewrites and logs every frame.
static int link_latency(void) { return g_present_latency > 0 ? MIN(g_present_latency, 2) : (front_fullscreen() && front_screen_variable_refresh()) || link_fine_lat() ? 2 : 1; }
static const char *link_latency_why(void) { return g_present_latency > 0 ? "DM_PRESENT_LATENCY" : link_fine_lat() ? "late frames of a 30 fps cap at the next vsync" : !front_fullscreen() ? "window" : front_screen_variable_refresh() ? "fullscreen, variable refresh" : "fullscreen, fixed refresh"; }
// The 30 Hz link at a 30 fps target, except in fullscreen on a fixed-rate screen. There the link skipped ticks: Ocarina of Time at a 30 fps cap on a MacBook Air M4 (60 Hz) got
// 16.5-25 callbacks a second over stretches of 300 frames, also on frames with under 1 ms of GPU, and each skipped tick kept a frame on screen 66.7 ms (a 180 s walk: 388 and 996
// frames over 50 ms; 3-4 in a window, where the same link held 30.0). Why is open (docs/reference/frame-rate.md). The 60 Hz link paces the 30 through the present interval, as it
// does interval-2 frames (two ticks per acquire, mtl_link_wait_tick; each frame held for its period, g_link_hold_until): 7 frames over 50 ms on the same walk
// In a window the 30 Hz link is kept only while standing frames are not drained (DM_PRESENT_DRAIN=0, iOS) or present snapshots run the game ahead. With the drain a
// frame presented right after a tick waits one tick of the link whatever the frame rate, and the drain moves the game onto the 60 Hz ticks between the callback's takes:
// 15.5 ms in the queue at 30 fps on the 60 Hz link against 32.2 ms on the 30 Hz one (Ocarina of Time in a window: 65 against 82 ms from the game's present to the screen),
// for 60 callbacks a second instead of 30. Without the drain the 60 Hz link gains nothing reliably: the takes stay on the acquire's ticks or not as the last late frame left them
static int link_30hz(void) { return front_fullscreen() ? front_screen_variable_refresh() : !link_drain_on() || mtl_snap_on(); }
// Fullscreen on a variable-refresh screen whose rate is a multiple of 120 Hz (a ProMotion screen), unless DM_PRESENT_LINK chose the mode:
// - The 60 Hz display link misses targets there (every present +8.33 ms late and every other tick skipped -> 40 fps on M5 Pro at latency 2; 1 -> 2 -> 3 vsync steps at latency 1, #347).
// - The 120 Hz display link (mode 2) avoids the 40 fps miss initially, but on macOS 27.2.1 (M2 Max and M4 Pro, #3816) presenting every 2nd tick shifts CAMetalDisplayLink's own
//   targetPresentationTimestamp cadence from 8.33 ms to 12.50/20.83 ms after ~96-110 s (53.3-58.6 fps, +4.17 ms offset), even at 2 ms GPU, SDR, no HUD, and classic Metal 3.
// - Therefore link_sync bypasses CAMetalDisplayLink (mode 0: present thread + nvn_pace + DM_PRESENT_SCREEN + presentAfterMinimumDuration) for plain 60 and 30 fps while keeping
//   the variable-refresh mode (front_screen_match, mtl_link_vrr_120_hz) when switching would drop the screen below 120 Hz, avoiding fixed-60 Hz latency and mid-gameplay mode switches.
//   Frame generation (fg_on), Switch 2 VRR (mtl_vrr_fps), 40 fps, and 120 fps keep the 120 Hz display link; a window keeps the 60 Hz link (docs/reference/frame-rate.md)
int mtl_link_vrr_120_hz(int hz) { return !g_present_link_env && hz >= 120 && hz % 120 == 0; }   // whether VRR fullscreen at this rate is handled without dropping to fixed 60 Hz (front_mac.m asks on its main thread)
static int link_vrr_120(void) { return front_fullscreen() && front_screen_variable_refresh() && mtl_link_vrr_120_hz(front_screen_max_fps()); }
static _Atomic int g_test_link_hold;   // DM_TEST_LINK_STALL: a link made during the stall (tried again after a rescue) starts paused, silent from its start as one that never calls back
static int g_link_mode = 1;   // Current mode of the display link object: 1 / 2 same as g_dm_present_link, 3 = power-saving mode 30 Hz
static uint64_t link_probe_ns(void) { return g_link_mode == 3 ? 2 * LINK_PROBE_NS : LINK_PROBE_NS; }   // 4 refreshes at 60 Hz (~67 ms) or 30 Hz (~134 ms); 67 ms floor at 120 Hz
static void *link_main(void *arg) {   // Display link thread: started when switching to display-link mode, exits when switching back to 0
    (void)arg;
    pthread_setname_np("nvn-present-link");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    CAMetalLayer *layer = (__bridge CAMetalLayer *)front_metal_layer();
    pthread_mutex_lock(&g_pq_mu); g_link_owns_layer = 1; while (g_classic_busy) pthread_cond_wait(&g_pq_cv, &g_pq_mu); pthread_mutex_unlock(&g_pq_mu);   // Wait for the present thread to finish handing over the frame it holds
    NvMetalDisplayLinkDelegate *delegate = [NvMetalDisplayLinkDelegate new];
    CAMetalDisplayLink *link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
    link.preferredFrameRateRange = link_range(g_link_mode);
    link.preferredFrameLatency = link_latency(); MLOG("display link: frame latency %d (%s)", link_latency(), link_latency_why());
    link.delegate = delegate;
    if (atomic_load(&g_test_link_hold)) link.paused = YES;
    [link addToRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];
    pthread_mutex_lock(&g_pq_mu);
    g_link_rl = CFRunLoopGetCurrent(); g_link = link;
    if (g_link_probe_pending) {
        g_link_probe_pending = 0;
        if (!g_rescue_mode && !atomic_load(&g_covered) && !atomic_load(&g_vrr_no_link) && g_dm_present_link) {
            g_stall_t0 = 0; g_link_probe_at = now_ns();
            __atomic_store_n(&g_link_tick_ns, g_link_probe_at, __ATOMIC_RELAXED);
        }
        pthread_cond_broadcast(&g_pq_cv);
    }
    pthread_mutex_unlock(&g_pq_mu);
    CFRunLoopRun();   // When switching back to mode 0 the display link object is invalidated and this thread exits (nextDrawable cannot get a drawable while the layer still has the display link object attached, so pausing alone is not enough)
    g_link_started = 0;
    return NULL;
}
static void link_sync(void) {   // Called every frame by the game's present thread: aligns the display link object's state to g_dm_present_link and the power-saving mode (can change at run time)
    static int applied;
    pthread_mutex_lock(&g_pq_mu);
    int want = g_dm_present_link;
    if (want < 0 || want > 2) { g_dm_present_link = applied == 3 ? 1 : applied; pthread_mutex_unlock(&g_pq_mu); return; }
    int cov = front_window_covered() != 0;
    if (g_rescue_mode && (want != g_rescue_mode || (!cov && now_ns() >= g_rescue_back_at))) {
        g_rescue_mode = 0; g_stall_t0 = 0; __atomic_store_n(&g_link_tick_ns, now_ns(), __ATOMIC_RELAXED);
        g_link_probe_pending = want != 0 && !cov; g_link_probe_at = 0;   // probation starts once the link is live on its run loop
        if (cov) MLOG("display link: rescue ended (window covered; pacing mode %d waits, frame %llu)", want, (unsigned long long)atomic_load(&g_cur_frame));
        else MLOG("display link: rescue ended, trying pacing mode %d (frame %llu)", want, (unsigned long long)atomic_load(&g_cur_frame));
    }
    if (cov != atomic_load(&g_covered)) {
        atomic_store(&g_covered, cov);
        if (!cov) { g_stall_t0 = 0; __atomic_store_n(&g_link_tick_ns, now_ns(), __ATOMIC_RELAXED); }   // the link's silence while covered is not a stall
        if (want && !g_rescue_mode) MLOG("display link: window %s (frame %llu)", cov ? "covered, presents follow the host's clock" : "visible, back to the display link", (unsigned long long)atomic_load(&g_cur_frame));
    }
    if (g_rescue_mode || cov) want = 0;
    if (!want) { g_link_probe_pending = 0; g_link_probe_at = 0; }
    pthread_mutex_unlock(&g_pq_mu);
    int tgt = mtl_fps_target();
    int vrr120 = link_vrr_120();
    if (!g_present_link_env && want && tgt == 30 && !vrr120 && link_30hz() && !fg_on()) want = 3;   // 30 Hz power-saving mode when the link rate is automatic (not with frame generation, which shows a frame on every 60 Hz tick)
    if (!g_present_link_env && want && (tgt == 40 || tgt == 120)) want = 2;   // 3 ticks at 40 fps, 1 at native 120 fps
    if (want) front_screen_match(want == 3 ? 30 : want == 2 ? 120 : 60);   // the game's rate: a variable-refresh screen goes to a fixed-rate mode at a multiple where it has one
    int vrr_keep_link = want == 1 && vrr120 && (fg_on() || mtl_vrr_fps() > 0);
    int vrr_no_link = want == 1 && vrr120 && !vrr_keep_link;
    if (vrr_no_link != atomic_load(&g_vrr_no_link)) {
        pthread_mutex_lock(&g_pq_mu);
        atomic_store(&g_vrr_no_link, vrr_no_link);
        if (vrr_no_link) { g_link_probe_pending = 0; g_link_probe_at = 0; }
        else { g_stall_t0 = 0; __atomic_store_n(&g_link_tick_ns, now_ns(), __ATOMIC_RELAXED); }
        pthread_mutex_unlock(&g_pq_mu);
        if (vrr_no_link || want) MLOG("display link: %s (frame %llu)", vrr_no_link ? "bypassed in fullscreen on a variable-refresh screen (presents follow the host's clock; DM_PRESENT_LINK=2 forces the 120 Hz link, DM_SCREEN_MATCH=1 switches to fixed 60 Hz)" : "back to the display link (window, fixed-rate screen or another pacing mode)", (unsigned long long)atomic_load(&g_cur_frame));
    }
    if (vrr_no_link) want = 0;
    static int vrr_was;
    if (vrr_keep_link != vrr_was) { vrr_was = vrr_keep_link; MLOG("display link: %s (frame %llu)", vrr_keep_link ? "120 Hz in fullscreen on a variable-refresh screen (framegen or VRR; DM_PRESENT_LINK=1 keeps 60 Hz)" : "60 Hz again (window, fixed-rate screen or another frame rate)", (unsigned long long)atomic_load(&g_cur_frame)); }
    if (vrr_keep_link) want = 2;
    // Active Switch 2 VRR rate in a window (in fullscreen on ProMotion, vrr_keep_link above already holds the 120 Hz link): run the 120 Hz link without touching g_dm_present_link or front_screen_match
    static int gvrr_was; int gvrr = !g_present_link_env && want == 1 && mtl_vrr_fps() > 0 && front_screen_max_fps() >= 120;
    if (gvrr != gvrr_was) { gvrr_was = gvrr; MLOG("display link: %s (frame %llu)", gvrr ? "120 Hz for the game's VRR rate (DM_PRESENT_LINK=1 keeps 60 Hz)" : "60 Hz again (game VRR cleared or screen below 120 Hz)", (unsigned long long)atomic_load(&g_cur_frame)); }
    if (gvrr) want = 2;
    // The screen's rate changed (switched by front_screen_match, or another screen): the range again, virtual ticks or none. Taken only once the link object exists, so a change
    // while its thread starts (after link_main read the rate) is not lost
    static int hz_was; int hz = front_screen_max_fps(); CAMetalDisplayLink *lk = g_link;
    if (lk && want) {   // existing link kept alive across a mode change that ended rescue: arm probation now
        pthread_mutex_lock(&g_pq_mu);
        if (g_link_probe_pending) {
            g_link_probe_pending = 0; g_link_probe_at = now_ns();
            __atomic_store_n(&g_link_tick_ns, g_link_probe_at, __ATOMIC_RELAXED);
            pthread_cond_broadcast(&g_pq_cv);
        }
        pthread_mutex_unlock(&g_pq_mu);
    }
    if (lk && hz != hz_was) { hz_was = hz; if (want && want == applied) { lk.preferredFrameRateRange = link_range(want); MLOG("display link: the screen runs at %d Hz now, range set again (frame %llu)", hz, (unsigned long long)atomic_load(&g_cur_frame)); } }
    int lat = link_latency();   // fullscreen, screen or refresh mode changed: a link created since took the current policy
    if (lk && lk.preferredFrameLatency != lat) { lk.preferredFrameLatency = lat; MLOG("display link: frame latency %d (%s; frame %llu)", lat, link_latency_why(), (unsigned long long)atomic_load(&g_cur_frame)); }
    // Rescue can ask for mode 0 after link_main has attached the layer but before an enqueue has applied the link's first mode, so applied is still 0 while a link owns the layer. Mode 0 with a link present still has to invalidate it, or the layer is never handed back.
    if (want == applied && (want || !lk)) return;
    g_link_mode = want;
    if (!g_link_started) {
        if (!want) { applied = 0; return; }
        if (!front_metal_layer()) return;
        // Not while the screen settles (front_screen_settling): startup fullscreen and the screen match's mode switch come first, so the link starts on the final mode and not
        // mid-switch. The present thread shows frames meanwhile
        static int waited;
        if (front_screen_settling()) { if (!waited++) MLOG("display link: waits for fullscreen and the screen's mode to settle (frame %llu)", (unsigned long long)atomic_load(&g_cur_frame)); return; }
        if (waited) { MLOG("display link: the screen settled after %d frames", waited); waited = 0; }
        g_link_started = 1; pthread_t th; if (pthread_create(&th, NULL, link_main, NULL)) MDIE("cannot start the display link thread"); pthread_detach(th);
        return;   // The display link object is created on a new thread; align again next frame
    }
    CAMetalDisplayLink *link = g_link; if (!link) return;
    if (want) link.preferredFrameRateRange = link_range(want);
    else { CFRunLoopRef rl = g_link_rl; g_link = nil; CFRunLoopPerformBlock(rl, kCFRunLoopDefaultMode, ^{ [link invalidate]; pthread_mutex_lock(&g_pq_mu); g_link_owns_layer = 0; pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu); CFRunLoopStop(rl); }); CFRunLoopWakeUp(rl); }
    if (want == applied) MLOG("display link: returning the layer to the present thread during startup (frame %llu)", (unsigned long long)atomic_load(&g_cur_frame));
    else MLOG("present pacing mode %d → %d (frame %llu)", applied, want, (unsigned long long)atomic_load(&g_cur_frame));
    applied = want;
    pthread_mutex_lock(&g_pq_mu); pthread_cond_broadcast(&g_pq_cv); pthread_mutex_unlock(&g_pq_mu);
}
// Before going to the background (mtl_drain): when the display link drives presents, frames queued but not yet presented can only be taken by the display-link callback, and in the background the system no longer calls back --
// waiting as-is for "the present queue to empty" would wait forever, the enter-background callback would not return, and the system would kill the process (the process disappears within 22 seconds after switching to another App).
// These frames will not be seen anyway: discard them directly (accounted as dropped frames) and only wait for the one present already submitted to the GPU to finish.
static uint64_t drop_queued_presents_locked(void) {
    uint64_t n = g_pq_in - g_pq_read;
    for (uint64_t k = g_pq_read + 1; k <= g_pq_in; k++) {
        nvn_present_history_put(&g_present_history, k, -1);
        pq_drop_item(&g_pq[(k - 1) % PQ]);
    }
    g_link_dropped += n;
    g_pq_read = g_pq_in;
    return n;
}
static void present_drop_for_suspend(void) {
    pthread_mutex_lock(&g_pq_mu);
    fg_owe_clear_locked();
    if (g_link_owns_layer) {
        uint64_t n = drop_queued_presents_locked();
        while (g_pq_inflight) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
        if (g_pq_done < g_pq_in) g_pq_done = g_pq_in;
        pthread_cond_broadcast(&g_pq_cv);
        if (n) MLOG("entering the background: dropping %llu queued frames not yet displayed (the display link does not fire in the background)", (unsigned long long)n);
    }
    pthread_mutex_unlock(&g_pq_mu);
}
void mtl_set_present_suspended(int on) { atomic_store(&g_present_suspended, on != 0); if (on) gpu_keep_wake(); }
void mtl_drop_queued_presents(void) {
    pthread_mutex_lock(&g_pq_mu);
    fg_owe_clear_locked();
    drop_queued_presents_locked();
    pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
}
static void present_suspend_wait(void) {
    pthread_mutex_lock(&g_pq_mu);
    while (atomic_load(&g_link_presenting) || g_classic_busy || g_pq_inflight) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
    g_pq_done = g_pq_in;
    pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
    // Every copy runs before a present command buffer counted in g_pq_inflight, so the copy ring is idle now: it goes while the game is suspended and is made again at the next
    // present. None is running (above), and none starts until the resume clears g_present_suspended (present_now returns at it)
    if (g_pq4 && atomic_load(&g_present_suspended)) present_ring_free();
}
static void *present_main(void *arg) {
    (void)arg;
    pthread_setname_np("nvn-present");
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    qos_class_t qc = QOS_CLASS_UNSPECIFIED; int rp = 0; pthread_get_qos_class_np(pthread_self(), &qc, &rp); atomic_store(&g_present_qos, (uint32_t)qc);
    for (;;) {
        pthread_mutex_lock(&g_pq_mu);
        while (g_pq_read == g_pq_in || g_link_owns_layer || atomic_load(&g_present_suspended)) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
        uint64_t first = g_pq_read + 1, ticket = g_pq_in;
        if (ticket > first && period_screen_slow(g_pq[(ticket - 1) % PQ].period)) {
            for (uint64_t k = first; k < ticket; k++) {
                nvn_present_history_put(&g_present_history, k, -1);
                pq_drop_item(&g_pq[(k - 1) % PQ]);
            }
            g_link_dropped += ticket - first;
            g_pq_read = ticket;
        } else {
            ticket = ++g_pq_read;
        }
        pq_item *slot = &g_pq[(ticket - 1) % PQ]; pq_item it = *slot; slot->src = NULL; slot->gen_src = NULL;
        g_classic_busy = 1;
        fg_owe_clear_locked();   // frame generation: a picture the display link owed before it fell silent is older than this one
        pthread_mutex_unlock(&g_pq_mu);
        int submitted;
        ext_wait(it.ev_val); snap_commit_wait(it.snap_v); sub_commit_wait(it.sub_v);
        @autoreleasepool {
            if (it.gen_src) { CFRelease(it.gen_src); it.gen_src = NULL; }
            id<MTLTexture> src = it.src ? CFBridgingRelease(it.src) : nil; it.src = NULL;
            uint64_t pin_ser = it.t.serial < EXT_SERIAL ? it.t.serial : 0; int pin_handed = 0;
            submitted = !atomic_load(&g_present_suspended) && src && present_now(src, it.t.serial, it.period, it.frame, ticket, it.crop, it.ev_val, it.flags, nil, 0, 0, it.snap_v, pin_ser, &pin_handed);
            if (pin_ser && !pin_handed) mtl_tex_unpin(pin_ser);
        }
        pthread_mutex_lock(&g_pq_mu);
        g_classic_busy = 0;
        if (!submitted && ticket > g_pq_done) g_pq_done = ticket;
        pq_done_catchup_locked();
        pthread_cond_broadcast(&g_pq_cv);
        pthread_mutex_unlock(&g_pq_mu);
        if (!submitted) pres_seen(ticket, -1);   // never reaches the screen: the screen wait must not wait for it
    }
    return NULL;
}
uint32_t mtl_present_qos(void) { return atomic_load(&g_present_qos); }
static void present_start(void) { pthread_t th; if (pthread_create(&th, NULL, present_main, NULL)) MDIE("cannot start the present thread"); pthread_detach(th); }
static _Atomic int g_present_discard;
void mtl_link_pause(int on);
// The short period when the front end goes to the background and waits for the game to save: presents are dropped directly (the display link does not call back in the background, enqueueing would block the game thread; nobody sees the picture anyway).
// When turned on, also clear the frames already queued: the system first stops the display-link callback and only afterwards notifies about going to the background, and in that gap the game has already filled the swapchain and is stuck at "before acquiring the next texture, wait for its previous present to be processed"
// (hle_nvn.c nvnWindowAcquireTexture -> mtl_present_wait). Without clearing, the game cannot advance a single tick during those 2.5 seconds of waiting for the save, and the save is not written (the same pattern three times in player logs: 3 frames queued, 0 submits)
void mtl_present_discard(int on) { atomic_store(&g_present_discard, on != 0); if (on) { present_drop_for_suspend(); gpu_keep_wake(); } }

// ---------- GPU clock keeper (Mac) ----------
// macOS lowers the GPU's clock when frames held for two vsyncs leave it idle half the time, and a game's frame-rate controller that waits for its frames to fit one vsync again
// then stays at 30 fps (nvn_gpu_keep.h has the case and the decisions; Donkey Kong Bananza). The host already declares the shorter deadline to the CPU scheduler for the same
// reason (hle_nvn.c rt_period_ns); this is the GPU's side. The thread is started lazily on the first longer hold, and its compute kernel is compiled lazily on the first probe, so
// games that stay at their shortest hold, Vulkan/GL games and unit tests pay zero thread or compiler cost. While a probe runs it keeps one threadgroup of 32 threads spinning on a
// command queue of its own, only while the game's queue has nothing in flight (rx_inflight), each spin about 0.8 ms at the top clock, so the GPU never idles and its clock rises,
// and the spin never stands in front of a frame for long (PR #1847's first form spun 3-4 ms whatever was in flight). Every GK_TICK_NS it checks whether it may run (gk_allowed):
// the window focused (dm_focus_now 1: not out of focus, minimized or suspended) and not covered, a present in the last GK_PRESENT_NS, graphics not suspended (g_present_suspended)
// and presents not discarded (g_present_discard), GPU access not revoked (g_gpu_lost), thermal pressure under heavy and thermal state under serious, Low Power Mode off.
// Suspend (mtl_suspend_drain) waits for any active spin command buffer to finish; quit (atexit and mtl_warm_stop / dm_gfx_quit_begin) stops and joins the thread.
// The thermal pressure level (gk_pressure: kOSThermalNotificationPressureLevelName through notify(3); nominal, moderate, heavy, trapping, sleeping) is what powermetrics -s thermal
// and menu bar monitors show; heavy is macOS slowing the Mac for heat. NSProcessInfo's thermal state is coarser and its mapping to those levels is not documented, so it stays as a
// backstop only. While frames are held longer, a line says when heat or Low Power Mode starts and stops holding the keeper back, and each probe's line names the pressure level.
// DM_GPU_KEEP=0 turns it off
#if TARGET_OS_OSX
enum { GK_SPIN = 35000, GK_LINES = 40 };
#define GK_TICK_NS 50000000ull
#define GK_PRESENT_NS 250000000ull
static nvn_gpu_keep g_gk;   // under g_gk_mu
static pthread_mutex_t g_gk_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_gk_cv = PTHREAD_COND_INITIALIZER, g_gk_idle_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int g_gk_on, g_gk_stop;
static _Atomic uint64_t g_gk_present_ns;
static int g_gk_started, g_gk_joined, g_gk_busy;   // under g_gk_mu
static dispatch_semaphore_t g_gk_done;             // under g_gk_mu
static void *gpu_keep_main(void *arg);
static void gpu_keep_note(double period) {   // present_now, each present
    if (!atomic_load_explicit(&g_gk_on, memory_order_relaxed)) return;
    uint64_t now = now_ns();
    atomic_store_explicit(&g_gk_present_ns, now, memory_order_relaxed);
    int vrr = mtl_vrr_fps() != 0;
    int cap_fps = mtl_present_cap_fps();
    double cap_period = cap_fps > 0 ? 1.0 / cap_fps : 0;
    pthread_mutex_lock(&g_gk_mu);
    static int vrr_was;
    int was = nvn_gpu_keep_longer(&g_gk);
    nvn_gpu_keep_cap(&g_gk, cap_period);
    nvn_gpu_keep_period(&g_gk, period, now);
    int now_longer = nvn_gpu_keep_longer(&g_gk);
    int wake = was != now_longer || (now_longer && !vrr && vrr_was) || g_gk.cap_raised;
    vrr_was = vrr;
    if (now_longer && !vrr && !g_gk_started && !atomic_load(&g_gk_stop)) {
        g_gk_done = dispatch_semaphore_create(0);
        pthread_t th;
        if (!pthread_create(&th, NULL, gpu_keep_main, NULL)) {
            pthread_detach(th); g_gk_started = 1; atexit(gpu_keep_quit);
        } else {
            g_gk_done = nil; atomic_store(&g_gk_on, 0); MLOG("[RED] GPU clock keeper: cannot start its thread; off");
        }
    }
    int signal = wake && g_gk_started;
    pthread_mutex_unlock(&g_gk_mu);
    if (signal) pthread_cond_signal(&g_gk_cv);
}
static void gpu_keep_wake(void) {
    if (!atomic_load_explicit(&g_gk_on, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_gk_mu);
    if (g_gk_started) pthread_cond_broadcast(&g_gk_cv);
    pthread_mutex_unlock(&g_gk_mu);
}
static void gpu_keep_drain(void) {
    pthread_mutex_lock(&g_gk_mu);
    while (g_gk_busy) pthread_cond_wait(&g_gk_idle_cv, &g_gk_mu);
    pthread_mutex_unlock(&g_gk_mu);
}
static int gk_pressure(void) {   // the thermal pressure level (kOSThermalPressureLevel*: 0 nominal .. 4 sleeping on the Mac), -1 when not known; the keeper's thread only
    static int tok, reg = -1;
    if (reg < 0) reg = notify_register_check(kOSThermalNotificationPressureLevelName, &tok) == NOTIFY_STATUS_OK;
    uint64_t st = 0;
    return reg && notify_get_state(tok, &st) == NOTIFY_STATUS_OK && st <= 4 ? (int)st : -1;
}
static const char *gk_pressure_name(int p) {
    static const char *const names[] = {"nominal", "moderate", "heavy", "trapping", "sleeping"};
    return p >= 0 && p <= 4 ? names[p] : "not known";
}
static const char GK_WHY_HEAVY[] = "the thermal pressure is heavy or worse", GK_WHY_SERIOUS[] = "the thermal state is serious", GK_WHY_LOW_POWER[] = "Low Power Mode is on";   // compared by address (gk_why_held)
static const char *gk_allowed(uint64_t now, int pressure) {   // NULL when the keeper may run, else why not
    if (mtl_vrr_fps()) return "VRR pacing is active";
    if (dm_focus_now() != 1) return "the window is not focused";
    if (front_window_covered()) return "the window is covered";
    if (atomic_load(&g_present_suspended)) return "graphics are suspended";
    if (atomic_load(&g_present_discard)) return "the app is being suspended";
    if (atomic_load(&g_gpu_lost)) return "GPU access was revoked";
    uint64_t p = atomic_load_explicit(&g_gk_present_ns, memory_order_relaxed);   // a present may stamp a time after now was read
    if (p < now && now - p > GK_PRESENT_NS) return "nothing is presented";
    if (pressure >= kOSThermalPressureLevelHeavy) return GK_WHY_HEAVY;   // macOS is slowing the Mac for heat: spinning would add to it
    NSProcessInfo *pi = NSProcessInfo.processInfo;
    if (pi.thermalState >= NSProcessInfoThermalStateSerious) return GK_WHY_SERIOUS;
    if (@available(macOS 12.0, *)) { if (pi.lowPowerModeEnabled) return GK_WHY_LOW_POWER; }
    return NULL;
}
static int gk_why_held(const char *why) { return why == GK_WHY_HEAVY || why == GK_WHY_SERIOUS || why == GK_WHY_LOW_POWER; }   // heat or Low Power Mode, not the window
static double gk_gpu_ms(void) {   // a frame's GPU time over the last 30 frames, 8 frames back as the timing line takes it (< 0: not known)
    uint64_t f = atomic_load(&g_cur_frame); double sum = 0; int n = 0;
    for (uint64_t d = 8; d < 38 && f > d; d++) { double g = mtl_gpu_ms(f - d); if (g >= 0) { sum += g; n++; } }
    return n >= 4 ? sum / n : -1;
}
static void gk_log(int ev, const nvn_gpu_keep *k, double gpu, const char *why, double spun_ms, double probe_s, int pressure) {
    static unsigned lines, slines;
    if (ev == GPU_KEEP_EV_NONE) return;
    double f = k->period * 1e3, s = nvn_gpu_keep_min(k) * 1e3;
    if (ev == GPU_KEEP_EV_SUSTAIN || ev == GPU_KEEP_EV_SUSTAIN_END) {   // the first GK_LINES, then at sustains 64, 128, ...
        if (slines++ >= GK_LINES && (k->sustains & (k->sustains - 1))) return;
        if (ev == GPU_KEEP_EV_SUSTAIN) MLOG("GPU clock keeper: sustain %u: a frame's GPU time %.1f ms at the shortest hold (%.1f ms) after a won probe; keeping the clock up", k->sustains, gpu, s);
        else if (!why && nvn_gpu_keep_scripted(k)) MLOG("GPU clock keeper: sustain %u ended after %.1f s, %.0f ms of spinning: frames held %.1f ms, %.1f times the shortest, a hold the game chose", k->sustains, probe_s, spun_ms, f, f / s);
        else if (!why && nvn_gpu_keep_longer(k)) MLOG("GPU clock keeper: sustain %u ended after %.1f s, %.0f ms of spinning: frames held %.1f ms anyway%s", k->sustains, probe_s, spun_ms, f,
                                              k->armed ? "" : "; it did not hold the shortest hold, so it is disarmed");
        else MLOG("GPU clock keeper: sustain %u ended after %.1f s, %.0f ms of spinning: %s", k->sustains, probe_s, spun_ms, why ? why : "the GPU stayed light");
        return;
    }
    if (lines++ >= GK_LINES && (k->probes & (k->probes - 1))) return;   // the first GK_LINES events, then at probes 64, 128, ...
    if (ev == GPU_KEEP_EV_START) MLOG("GPU clock keeper: probe %u: frames held %.1f ms against %.1f ms at the shortest, a frame's GPU time %.1f ms, thermal pressure %s; keeping the GPU busy",
                                      k->probes, f, s, gpu, gk_pressure_name(pressure));
    else if (ev == GPU_KEEP_EV_WON) MLOG("GPU clock keeper: probe %u won: frames back to %.1f ms after %.1f s, %.0f ms of spinning (%u won, %u lost so far)%s", k->probes, f, probe_s, spun_ms, k->won, k->lost,
                                         k->state == GPU_KEEP_SUSTAIN ? "; sustaining the clock at the shortest hold" : "");
    else if (ev == GPU_KEEP_EV_LOST) MLOG("GPU clock keeper: probe %u lost: frames still held %.1f ms, a frame's GPU time %.1f ms, %.0f ms of spinning; %s (%u won, %u lost so far)", k->probes, f, gpu, spun_ms,
                                          k->state == GPU_KEEP_DONE ? "no more tries until the hold shortens" : "next try after a wait", k->won, k->lost);
    else if (ev == GPU_KEEP_EV_SCRIPTED) MLOG("GPU clock keeper: probe %u stopped: frames held %.1f ms, %.1f times the shortest, a hold the game chose (not probed)", k->probes, f, f / s);
    else MLOG("GPU clock keeper: probe %u stopped: %s", k->probes, why ? why : "?");
}
static void *gpu_keep_main(void *arg) {
    (void)arg; pthread_setname_np("dm-gpu-keep");
    id<MTLComputePipelineState> ps = nil; id<MTLCommandQueue> q = nil; id<MTLBuffer> o = nil;
    uint32_t n = GK_SPIN; uint64_t next = 0, probe_t0 = 0, spun_ns = 0; int spin = 0, held = 0; unsigned held_lines = 0;
    while (!atomic_load(&g_gk_stop)) { @autoreleasepool {
        uint64_t now = now_ns();
        if (now >= next) {
            int pressure = gk_pressure(); const char *why = gk_allowed(now, pressure); double gpu = gk_gpu_ms();
            pthread_mutex_lock(&g_gk_mu);
            int was_armed = g_gk.armed; uint32_t was_rearms = g_gk.rearms;
            int cap_raised = g_gk.cap_raised;
            int ev = nvn_gpu_keep_step(&g_gk, now, gpu, !why); nvn_gpu_keep k = g_gk;
            spin = nvn_gpu_keep_spin(&g_gk);
            pthread_mutex_unlock(&g_gk_mu);
            if (ev == GPU_KEEP_EV_START) {
                if (!ps) {   // compiled once, on the first probe, off the game and present threads
                    NSError *e = nil;
                    id<MTLLibrary> lib = [g_dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void dm_keep(device float *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint t [[thread_position_in_grid]]) { float x = t; for (uint i = 0; i < n; i++) x = fma(x, 1.0000001f, 0.5f); if (x == 12345.f) o[t] = x; }\n" options:nil error:&e];
                    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"dm_keep"] : nil;
                    ps = fn ? [g_dev newComputePipelineStateWithFunction:fn error:&e] : nil;
                    q = ps ? [g_dev newCommandQueue] : nil;
                    o = q ? [g_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate] : nil;
                    if (!ps || !q || !o) {
                        atomic_store(&g_gk_on, 0); MLOG("[RED] GPU clock keeper: cannot make its kernel (%s); off", e ? e.localizedDescription.UTF8String : "no error");
                        break;
                    }
                    probe_t0 = now_ns();
                    pthread_mutex_lock(&g_gk_mu); if (g_gk.state == GPU_KEEP_PROBE) g_gk.t_state = probe_t0; pthread_mutex_unlock(&g_gk_mu);
                    if (atomic_load(&g_gk_stop)) break;
                } else {
                    probe_t0 = now;
                }
                spun_ns = 0;
            }
            if (k.armed && !was_armed && k.relapses + k.rearms <= GK_LINES) {   // before the probe's line: the lapse or relapse is why the next win sustains
                if (k.rearms != was_rearms) MLOG("GPU clock keeper: sustain armed again: a won probe after a lapse (re-arm %u)", k.rearms);
                else MLOG("GPU clock keeper: sustain armed: frames held %.1f ms again %.1f s after a won probe (relapse %u)", k.period * 1e3, k.relapse_s, k.relapses);
            }
            gk_log(ev, &k, gpu, why ? why : (cap_raised ? "the frame rate cap changed" : NULL), spun_ns / 1e6, now >= probe_t0 ? (now - probe_t0) / 1e9 : 0, pressure);   // before any sleep below: a won probe's line waited for the next longer hold, never written when none came
            if (!k.armed && was_armed && k.relapses + k.rearms <= GK_LINES) {
                if (k.t_block > now) MLOG("GPU clock keeper: sustain disarmed: %d sustains in a row were stepped out of within %.0f s; not armed again for %.0f s",
                                          GPU_KEEP_SUSTAIN_TRIES, GPU_KEEP_RELAPSE_NS / 1e9, k.block_ns / 1e9);
                else MLOG("GPU clock keeper: sustain disarmed: %.0f s at the shortest hold with nothing to keep up; the next won probe arms it again", GPU_KEEP_ARMED_NS / 1e9);
            }
            if (ev == GPU_KEEP_EV_SUSTAIN || (ev == GPU_KEEP_EV_WON && k.state == GPU_KEEP_SUSTAIN)) { probe_t0 = now; spun_ns = 0; }   // a sustain's own time and spinning
            else if (ev == GPU_KEEP_EV_SUSTAIN_END) spun_ns = 0;   // its total is logged; a probe that follows sets its own start
            if (nvn_gpu_keep_longer(&k)) {   // only while frames are held longer, where it would act: heat or Low Power Mode holding it back, logged as it starts and ends (the window's reasons come and go with the player, not logged)
                int h = gk_why_held(why);
                if (h != held && held_lines++ < GK_LINES * 2) {
                    if (h) MLOG("GPU clock keeper: held back: %s (thermal pressure %s); frames held %.1f ms, a frame's GPU time %.1f ms", why, gk_pressure_name(pressure), k.period * 1e3, gpu);
                    else MLOG("GPU clock keeper: no longer held back by heat or Low Power Mode (thermal pressure %s)", gk_pressure_name(pressure));
                }
                held = h;
            }
            if (!spin) {   // no probe or sustain: asleep at the shortest hold until a longer one, else until the next check (both looked at again under the lock: gpu_keep_note signals under it)
                if (ev == GPU_KEEP_EV_SUSTAIN_END && nvn_gpu_keep_longer(&k) && !nvn_gpu_keep_scripted(&k)) { next = 0; continue; }   // stepped out of a sustain: let the probe decide right away without a 200 ms idle gap
                pthread_mutex_lock(&g_gk_mu);
                if (atomic_load(&g_gk_stop) || nvn_gpu_keep_spin(&g_gk)) {}
                else if (!nvn_gpu_keep_longer(&g_gk) && !g_gk.armed) pthread_cond_wait(&g_gk_cv, &g_gk_mu);   // armed sustain is checked every 4 ticks at the shortest hold, until it starts or lapses (GPU_KEEP_ARMED_NS)
                else { struct timespec ts = {0, (long)(GK_TICK_NS * 4)}; pthread_cond_timedwait_relative_np(&g_gk_cv, &g_gk_mu, &ts); }
                pthread_mutex_unlock(&g_gk_mu);
            }
            next = spin ? now_ns() + GK_TICK_NS : 0;   // after a sleep, check again at once
            continue;
        }
        if (!spin) continue;
        if (rx_inflight() > 0) { usleep(500); continue; }   // the game's work keeps the GPU busy itself
        pthread_mutex_lock(&g_gk_mu);
        int abort_spin = atomic_load(&g_gk_stop) || atomic_load(&g_present_suspended) || atomic_load(&g_present_discard) || atomic_load(&g_gpu_lost) || g_gk.cap_raised || (!nvn_gpu_keep_longer(&g_gk) && g_gk.state != GPU_KEEP_SUSTAIN);   // at the shortest hold only a sustain spins
        if (!abort_spin) g_gk_busy = 1;
        pthread_mutex_unlock(&g_gk_mu);
        if (abort_spin) { next = 0; continue; }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = cb ? [cb computeCommandEncoder] : nil;
        if (!ce) {
            pthread_mutex_lock(&g_gk_mu); g_gk_busy = 0; pthread_cond_broadcast(&g_gk_idle_cv); pthread_mutex_unlock(&g_gk_mu);
            atomic_store(&g_gk_on, 0); MLOG("[RED] GPU clock keeper: cannot encode spin command buffer; off");
            break;
        }
        [ce setComputePipelineState:ps]; [ce setBuffer:o offset:0 atIndex:0]; [ce setBytes:&n length:4 atIndex:1];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [ce endEncoding];
        uint64_t t0 = now_ns(); [cb commit]; [cb waitUntilCompleted]; spun_ns += now_ns() - t0;
        NSError *err = cb.error;
        pthread_mutex_lock(&g_gk_mu); g_gk_busy = 0; pthread_cond_broadcast(&g_gk_idle_cv); pthread_mutex_unlock(&g_gk_mu);
        if (err) {
            MLOG("[RED] GPU clock keeper: spin command buffer failed (%s); off", err.localizedDescription.UTF8String);
            gpu_lost_check(err, "GPU clock keeper");
            atomic_store(&g_gk_on, 0);
            break;
        }
    } }
    dispatch_semaphore_signal(g_gk_done);
    return NULL;
}
static void gpu_keep_quit(void) {   // atexit and mtl_warm_stop (dm_gfx_quit_begin): no spin left running or committed as the process goes
    pthread_mutex_lock(&g_gk_mu);
    atomic_store(&g_gk_stop, 1);
    int wait = g_gk_started && !g_gk_joined;
    if (wait) g_gk_joined = 1;
    dispatch_semaphore_t done = wait ? g_gk_done : nil;
    if (g_gk_started) pthread_cond_broadcast(&g_gk_cv);
    pthread_mutex_unlock(&g_gk_mu);
    if (done && dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 200 * NSEC_PER_MSEC)))
        MLOG("GPU clock keeper: its thread did not stop within 200 ms at quit");
}
static void gpu_keep_init(void) {   // mtl_init_once, after the device (thread and kernel stay uncreated until a longer hold arrives)
    const char *e = getenv("DM_GPU_KEEP");
    if (e && !strcmp(e, "0")) { MLOG("GPU clock keeper: off (DM_GPU_KEEP=0)"); return; }
    g_gk.sustain = e && !strcmp(e, "sustain");
    atomic_store(&g_gk_on, 1);
    MLOG("GPU clock keeper: on%s; it keeps the GPU busy for a few seconds when frames are held longer than the shortest hold and their GPU time may not fit it at the lowered clock%s (DM_GPU_KEEP=0 turns it off%s)",
         g_gk.sustain ? " (DM_GPU_KEEP=sustain)" : "",
         g_gk.sustain ? ", and once the frames step back to the longer hold soon after a won probe, keeps the clock up at the shortest hold while the GPU stays loaded" : "",
         g_gk.sustain ? "" : ", DM_GPU_KEEP=sustain also keeps the clock up at the shortest hold after a relapse");
}
#else
static void gpu_keep_init(void) {}   // the Mac's only: an iPhone's heat and battery were not measured with it
static void gpu_keep_note(double period) { (void)period; }
static void gpu_keep_wake(void) {}
static void gpu_keep_drain(void) {}
static void gpu_keep_quit(void) {}
#endif
static uint64_t present_enqueue(const tex_t *t, double period, const int crop[4], uint64_t ev_val, unsigned flags, uint64_t *copy);
uint64_t mtl_present(const tex_t *t, double period, const int crop[4], unsigned flags, uint64_t *copy) { return present_enqueue(t, period, crop, 0, flags, copy); }
void *mtl_device(void) { mtl_init(); return (__bridge void *)g_dev; }
void *mtl_nvn_event(void) { return (__bridge void *)g_ev; }
void mtl_wait_gl_event(void *event, uint64_t value) {
    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)event;
    // Under g_res_commit_mu, as the queue's commits: not between a present's copy and its signal (present_copy), where the present would wait for the GL producer too.
    // Taken in the block, which runs here or on the encode thread (RO_Q_BLOCK), neither holding it
    if (value > ev.signaledValue) rec_queue_block(^{ os_unfair_lock_lock(&g_res_commit_mu); [g_q4 waitForEvent:ev value:value]; os_unfair_lock_unlock(&g_res_commit_mu); });
}
// GL and Vulkan also accept a device without Metal 4. The classic fallback drops presents.
void *mtl_device_classic(void) {
    atomic_store_explicit(&g_classic_ok, 1, memory_order_relaxed);
    return mtl_device();
}
// An external producer's texture (the Vulkan layer's swapchain images, the GL layer's window surface): a serial the present path resolves (serial_put), resident for the Metal 4
// queue, never collected by the cross-submit ledger. The present path owns it until mtl_ext_tex_release: its presents do not pin it, since a pin's release goes to the
// deferred-release queue, which only NVN submissions drain, and the Vulkan and GL layers make none: one entry per frame stayed there for the whole session, holding the texture
uint64_t mtl_ext_tex(void *tex) {
    static _Atomic uint64_t n; id<MTLTexture> t = (__bridge id<MTLTexture>)tex; uint64_t ser = EXT_SERIAL + atomic_fetch_add(&n, 1) + 1;
    res_add(t); serial_put(ser, t); return ser;
}
static void ext_retire(NSArray *textures) { @autoreleasepool {   // no present still reads them: out of the residency set, then released with the array
    for (id<MTLTexture> t in textures) res_remove(t);
    res_commit();
} }
// Each swap chain recreation (a console mode switch from the iPhone's in-game menu, a TV connected) or window surface of another size left its textures in the serial table and
// the residency set for good: 64x32 swap chains, 140 recreations, all 420 images alive (t_vk_swapchain_life); about 24 MB a time for three 1920x1080 RGBA8 images
void mtl_ext_tex_release(uint64_t serial) {
    if (serial < EXT_SERIAL) return;
    pthread_mutex_lock(&g_pq_mu); uint64_t tk = g_pq_in; pthread_mutex_unlock(&g_pq_mu);
    mtl_present_wait(tk);   // every present queued so far is done: dropped, or completed on the GPU (a submitted present's ticket counts once its feedback handler runs)
    id o = own_ext_take(serial); if (!o) return;
    pthread_mutex_lock(&g_pq_mu);
    if (g_pq_inflight) { if (!g_ext_retire) g_ext_retire = [NSMutableArray array]; [g_ext_retire addObject:o]; o = nil; }   // a ticket counts the latest completion: an earlier present still on the GPU may read it, so after the last one completes
    pthread_mutex_unlock(&g_pq_mu);
    if (o) ext_retire(@[o]);
}
// Present an external texture after the producer's event reaches ev_val (its rendering of the frame is done); returns the ticket for mtl_present_wait
uint64_t mtl_present_ext(uint64_t serial, double period, void *ev, uint64_t ev_val, const int crop[4], int origin_ll) {
    unsigned flags = (mtl_hdr_vi_answer() ? PRESENT_VI_HDR : 0) | (origin_ll ? PRESENT_ORIGIN_LL : 0);
    tex_t t; memset(&t, 0, sizeof t); t.magic = MAGIC('T', 'E', 'X', 0); t.serial = serial;
    if (ev && !g_ext_ev) g_ext_ev = (__bridge id<MTLSharedEvent>)ev;
    return present_enqueue(&t, period, crop, ev ? ev_val : 0, flags, NULL);
}
// Present snapshots (DM_PRESENT_SNAP). A game with two swapchain textures (Breath of the Wild) gets one back only when the display link has taken its previous present on a
// tick, so the next frame's CPU work starts on the tick and the GPU idles from the end of one frame to the first work of the next. macOS reads that idle time as room and holds the GPU
// at its lowest clock (444 MHz on an M2 Max) even while frames miss the screen, and there 12 ms of GPU work a frame plus the time to the frame's first submission often missed 16.7 ms.
// With snapshots each present is copied on the game's queue, right after the frame's work, into a texture of the host's own (a ring of g_snap_n), the display link shows the copy, and
// the game's texture is free at once: the game runs up to a frame ahead of the screen, and a frame whose GPU work runs long is absorbed instead of shown late. A ring slot is reused
// once its present has been processed and its copy has completed; AcquireTexture waits for that capacity and counts it as pacing, not as the frame's cost.
// A present that reaches a busy slot (several textures acquired ahead of time) keeps the original texture and its ticket instead of waiting while the game may hold a lock.
// With Metal encoding on its own thread (DM_NVN_ENC_THREAD) the copy is a block of the encode thread's queue (rec_own_push): it runs behind everything the game submitted before
// the present, the presenting thread does not wait for the encode thread, and the frame's present waits only until that block is encoded (snap_commit_wait), before its blit.
// The ring's length is the number of frames the game may run ahead of the screen: DM_PRESENT_SNAP=<n> (2 to SNAP_MAX; 1 = 2). Off by default; the iOS launcher's Frame buffering toggle enables it.
#define SNAP_MAX 4
#define FGW_LEVELS 5
// old: the slot's texture before the presented size or format last changed, resident until the slot's next use (snap_take);
// gen / gen_old / gen_serial / gen_ok: frame generation's synthesized picture between the previous snapshot and this one;
// pyr / pyr_old: per-slot luma pyramid for motion estimation; seq: present sequence number;
// pq: the g_pres_ev sequence of the last present of the slot on g_pq4 (0: none), which the slot's next copy waits for via g_pres_ev
static struct {
    id<MTLTexture> tex, old, gen, gen_old;
    id<MTLTexture> pyr[FGW_LEVELS], pyr_old[FGW_LEVELS];
    uint64_t serial, gen_serial, seq;
    int gen_ok;
    _Atomic uint64_t ticket, ev, pq;
} g_snap[SNAP_MAX];
static id<MTL4CommandAllocator> g_snap_alloc[SNAP_MAX]; static id<MTL4CommandBuffer> g_snap_cb[SNAP_MAX];
static uint64_t g_snap_v;
static _Atomic uint64_t g_snap_next, g_snap_cmt;   // g_snap_cmt: the last copy the encode thread has committed (its g_snap_v)
static int g_snap_n = 2;
static void snap_note_present(uint64_t snap_v, uint64_t ticket) {
    for (int i = 0; i < g_snap_n; i++) if (atomic_load(&g_snap[i].ev) == snap_v) atomic_store(&g_snap[i].pq, ticket);
}
#include "nvn_fg.inc"
int mtl_snap_on(void) {
    static int v = -1; if (v >= 0) return v;
    const char *e = getenv("DM_PRESENT_SNAP");
    int n = e ? atoi(e) : DM_GAME_PRESENT_SNAP ? 2 : 0;   // the profile's present_snap (a ring of 2)
    if (fg_on() && n < 3) { MLOG("frame generation: present snapshots on with a ring of 3 (DM_PRESENT_SNAP=%d)", n); n = 3; }
    v = n > 0; g_snap_n = n < 2 ? 2 : n > SNAP_MAX ? SNAP_MAX : n;
    if (v) MLOG("present snapshots (DM_PRESENT_SNAP=%d): each present is copied into a ring of %d host textures, so the screen never samples the game's texture", n, g_snap_n);
    return v;
}
unsigned mtl_snap_capacity(void) { return mtl_snap_on() && !atomic_load(&g_present_discard) ? (unsigned)g_snap_n : 0; }
static void snap_commit_wait(uint64_t v) { if (v) rec_note_wait(&g_snap_cmt, v); }
static void snap_drain(int strict) {
    // Display tickets may have been dropped during suspend, but their copies still belong to the Metal 4 queue.
    uint64_t v = g_snap_v; if (!v) return;
    snap_commit_wait(v);
    while (![g_snap_ev waitUntilSignaledValue:v timeoutMS:10000]) {
        if (strict) MDIE("present snapshots: GPU did not drain within 10 s");
    }
    fgw_retire_drain();
}
static int present_wait_timeout(uint64_t tk, uint64_t timeout_ns, int taken);
// Under g_pq_mu: with frame generation a slot's ticket is tk + 1 (its owed real picture runs before tk + 1 is taken, or is skipped when it is), so the slot is free once
// the display link (or present thread) has taken tk + 1 without waiting for tk + 1's GPU completion behind the game's next frame (#2582).
static int snap_slot_free(uint64_t ticket) { return ticket <= g_pq_done || (fg_on() && ticket <= g_pq_read); }
int mtl_snap_acquire_wait_timeout(uint64_t timeout_ns, uint64_t *waited_ns) {
    if (waited_ns) *waited_ns = 0;
    if (!mtl_snap_on() || atomic_load(&g_present_discard)) return 1;
    int k = (int)(atomic_load(&g_snap_next) % (uint64_t)g_snap_n);
    uint64_t ticket = atomic_load(&g_snap[k].ticket), ev = atomic_load(&g_snap[k].ev), w0 = ws_t0();
    uint64_t start = now_ns();
    uint64_t deadline = timeout_ns == UINT64_MAX || timeout_ns > UINT64_MAX - start ? UINT64_MAX : start + timeout_ns;
    pthread_mutex_lock(&g_pq_mu); int blocked = !snap_slot_free(ticket); pthread_mutex_unlock(&g_pq_mu);
    if (ticket) {
        if (!present_wait_timeout(ticket, timeout_ns, fg_on())) {
            if (ws_on()) ws_put(WS_SNAP, w0, blocked);
            if (waited_ns) *waited_ns = ws_t0() - w0;
            return 0;
        }
    }
    if (ev && !atomic_load(&g_present_discard) && g_snap_ev.signaledValue < ev) {
        blocked = 1;
        if (timeout_ns == UINT64_MAX) {
            // On timeout present falls back to its original texture; the busy allocator is never reset.
            if (![g_snap_ev waitUntilSignaledValue:ev timeoutMS:2000]) RED_ONCE(111, "present snapshots: the previous copy into a ring slot did not finish within 2 s");
        } else {
            uint64_t now = now_ns(), rem = now >= deadline ? 0 : deadline - now;
            if (!rem) {
                if (ws_on()) ws_put(WS_SNAP, w0, blocked);
                if (waited_ns) *waited_ns = ws_t0() - w0;
                return 0;
            }
            uint64_t ms = (rem + 999999ull) / 1000000ull;
            if (ms > 2000) ms = 2000;
            if (![g_snap_ev waitUntilSignaledValue:ev timeoutMS:ms]) {
                if (rem > 2000000000ull) RED_ONCE(111, "present snapshots: the previous copy into a ring slot did not finish within 2 s");
                if (g_snap_ev.signaledValue < ev && !atomic_load(&g_present_discard)) {
                    if (ws_on()) ws_put(WS_SNAP, w0, blocked);
                    if (waited_ns) *waited_ns = ws_t0() - w0;
                    return 0;
                }
            }
        }
    }
    if (ws_on()) ws_put(WS_SNAP, w0, blocked);
    if (waited_ns) *waited_ns = ws_t0() - w0;
    return 1;
}
uint64_t mtl_snap_acquire_wait(void) {
    uint64_t w = 0;
    mtl_snap_acquire_wait_timeout(UINT64_MAX, &w);
    return w;
}
int mtl_snap_acquire_ready(void) {
    if (!mtl_snap_on() || atomic_load(&g_present_discard)) return 1;
    int k = (int)(atomic_load(&g_snap_next) % (uint64_t)g_snap_n);
    uint64_t ticket = atomic_load(&g_snap[k].ticket), ev = atomic_load(&g_snap[k].ev);
    pthread_mutex_lock(&g_pq_mu); int busy = !snap_slot_free(ticket); pthread_mutex_unlock(&g_pq_mu);
    return !busy && (!ev || g_snap_ev.signaledValue >= ev);
}
// Copy the presented texture into the next ring slot; returns the slot's serial (0 = no snapshot: the game's texture is presented as before).
static uint64_t snap_take(id<MTLTexture> src, double period, const int crop[4], int *whole, id<MTLTexture> *out_tex) {
    if (!src) return 0;
    int k = (int)(atomic_load(&g_snap_next) % (uint64_t)g_snap_n);
    pthread_mutex_lock(&g_pq_mu); int busy = !snap_slot_free(atomic_load(&g_snap[k].ticket)); pthread_mutex_unlock(&g_pq_mu);
    uint64_t ev = atomic_load(&g_snap[k].ev);
    if (busy || (ev && g_snap_ev.signaledValue < ev)) return 0;
    fgw_retire_drain();
    // The completed replacement copy followed the old texture's last present by queue order on g_q4 or by g_pres_ev from g_pq4.
    // Hold removed allocations alive until after [g_snap_res commit] and unlock g_res_commit_mu so no concurrent Metal 4 commit reads a freed allocation.
    NSMutableArray<id<MTLAllocation>> *rm = nil;
    if (g_snap[k].old) { if (!rm) rm = [NSMutableArray arrayWithCapacity:2 + FGW_LEVELS]; [rm addObject:g_snap[k].old]; g_snap[k].old = nil; }
    if (g_snap[k].gen_old) { if (!rm) rm = [NSMutableArray arrayWithCapacity:2 + FGW_LEVELS]; [rm addObject:g_snap[k].gen_old]; g_snap[k].gen_old = nil; }
    for (int l = 0; l < FGW_LEVELS; l++) if (g_snap[k].pyr_old[l]) {
        if (!rm) rm = [NSMutableArray arrayWithCapacity:2 + FGW_LEVELS];
        [rm addObject:g_snap[k].pyr_old[l]]; g_snap[k].pyr_old[l] = nil;
    }
    if (rm) snap_res_remove_many(rm);
    g_snap[k].gen_ok = 0;
    // A present of the current texture may still be pending on g_pq4. The next copy waits for it on the GPU.
    uint64_t pt = atomic_load(&g_snap[k].pq); int pwait = pt && g_pres_ev && g_pres_ev.signaledValue < pt;
    // The copy reads the source before present_now runs, so it needs the same commit as present_now: a window texture presented before any submission has used it was made just
    // now and is outside the committed residency set. DRAGON QUEST XI S presents three times before its first submission; on an A17 Pro the copy faulted silently (its command buffer
    // has no error handler) and every later command buffer of the process was ignored (GitHub issue #626). Only small removals can wait.
    res_commit_lazy();
    if (!g_snap_ev) {
        g_snap_ev = [g_dev newSharedEvent];
        if (!g_snap_ev) MDIE("present snapshots: no shared event");
        for (int i = 0; i < g_snap_n; i++) {
            g_snap_alloc[i] = [g_dev newCommandAllocator]; g_snap_cb[i] = [g_dev newCommandBuffer];
            if (!g_snap_alloc[i] || !g_snap_cb[i]) MDIE("present snapshots: no command allocator / buffer");
        }
    }
    // Scan-out and present_encode_m4 read the raw stored bytes of an sRGB swapchain without decoding (present_raw_src).
    // Snapshotting through that non-sRGB view stores the same sRGB-encoded bytes in a compute-writable format (RGBA8Unorm / BGRA8Unorm),
    // so frame generation (fg_scale, fgwarp.metal) and presentation (SDR, MetalFX perceptual, HDR BT.2446) all see the same encoding.
    id<MTLTexture> raw = present_raw_src(src);
    MTLPixelFormat dst_pf = raw.pixelFormat;
    NSUInteger tw = raw.width, th = raw.height, cr[4];
    int fgc = fg_on() && !atomic_load_explicit(&g_origin_ll, memory_order_relaxed) && present_crop_rect(raw, crop, cr);
    int scaled = fgc && fg_shown_size(cr[2], cr[3], &tw, &th);
    int sub = fgc && !scaled && (cr[0] || cr[1] || cr[2] != raw.width || cr[3] != raw.height);
    if (!scaled) { tw = sub ? cr[2] : raw.width; th = sub ? cr[3] : raw.height; }
    if (whole) *whole = scaled || sub;
    id<MTLTexture> dst = g_snap[k].tex;
    MTLTextureUsage want_u = MTLTextureUsageShaderRead | (fg_on() ? MTLTextureUsageRenderTarget : 0);
    if (!dst || dst.width != tw || dst.height != th || dst.pixelFormat != dst_pf || (dst.usage & want_u) != want_u) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dst_pf width:tw height:th mipmapped:NO];
        d.storageMode = MTLStorageModePrivate; d.usage = want_u;
        id<MTLTexture> nt = [g_dev newTextureWithDescriptor:d]; if (!nt) { RED_ONCE(112, "present snapshots: no texture"); return 0; }
        // The old texture stays resident (and referenced) until the slot's next use: the busy check above means its last present was committed, not that the GPU has run it,
        // and a texture removed here was sampled outside the residency set by a display command buffer still queued
        g_snap[k].old = dst; dst = nt;
        snap_res_add(dst);
        if (!g_snap[k].serial) { static _Atomic uint64_t n; g_snap[k].serial = (1ull << 61) + atomic_fetch_add(&n, 1) + 1; }
        serial_put(g_snap[k].serial, dst); g_snap[k].tex = dst;
        MLOG("present snapshots: ring slot %d %lux%lu format %lu%s%s", k, (unsigned long)dst.width, (unsigned long)dst.height, (unsigned long)dst.pixelFormat,
             dst_pf != src.pixelFormat ? " (raw bytes of sRGB)" : "",
             scaled ? " (the crop at the size it is shown at: frame generation)" : sub ? " (the crop alone: frame generation)" : "");
    }
    [g_snap_alloc[k] reset];
    id<MTL4CommandBuffer> cb = g_snap_cb[k];
    [cb beginCommandBufferWithAllocator:g_snap_alloc[k]];
    if (scaled) {
        if (!fg_scale(cb, k, raw, dst, cr)) { cb_end(cb, nil); return 0; }
    } else {
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];   // after the frame's work and the slot's last blit to the screen
        [ce copyFromTexture:raw sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(sub ? cr[0] : 0, sub ? cr[1] : 0, 0) sourceSize:MTLSizeMake(tw, th, 1) toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];   // the game's next writes to its texture come after the copy
        [ce endEncoding];
    }
    if (fg_on()) {
        int pk = (int)((atomic_load(&g_snap_next) + (uint64_t)g_snap_n - 1) % (uint64_t)g_snap_n);
        g_snap[k].seq = g_fg_seq;
        fg_snap_encode(cb, k, pk, period);
    }
    cb_end(cb, nil);
    MTL4CommitOptions *o = nil;
    if (g_snap[k].gen_ok && g_fg_heap) {
        o = [MTL4CommitOptions new]; id<MTL4CounterHeap> heap = g_fg_heap; int slot = k; NSUInteger gw = dst.width, gh = dst.height;
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            if (f.error) { MLOG("[RED] frame generation: %s", f.error.description.UTF8String); return; }
            NSData *r = [heap resolveCounterRange:NSMakeRange(2 * slot, 2)]; const uint64_t *ts = r.bytes;
            if (ts && ts[1] > ts[0]) fg_gpu_note((ts[1] - ts[0]) * (1.0 / (double)[g_dev queryTimestampFrequency]), gw, gh);
        }];
    }
    uint64_t v = ++g_snap_v;
    if (rec_on() && g_rb_started) {   // a block of the encode thread's queue, behind the frame's work (see above)
        if (on_sub_thread()) rec_publish();   // what the submitting thread recorded outside a submission goes first
        rec_blk *b = rec_own_begin();
        uint64_t *q;
        if (pwait) { id<MTLSharedEvent> pe = g_pres_ev; q = rec_own_putn(b, RO_Q_BLOCK, 1, 1); q[0] = rec_obj([^{ os_unfair_lock_lock(&g_res_commit_mu); [g_q4 waitForEvent:pe value:pt]; os_unfair_lock_unlock(&g_res_commit_mu); } copy]); }
        q = rec_own_putn(b, RO_COMMIT_REAL, 2, 3); q[0] = o ? rec_obj(o) : 0; q[1] = rec_obj(cb); q[2] = (uintptr_t)"encode thread (snapshot copy)";
        q = rec_own_putn(b, RO_SIGNAL, 1, 2); q[0] = rec_obj(g_snap_ev); q[1] = v;
        q = rec_own_putn(b, RO_NOTE, 0, 2); q[0] = (uint64_t)(uintptr_t)&g_snap_cmt; q[1] = v;
        rec_own_push(b);
    } else {
        os_unfair_lock_lock(&g_res_commit_mu);
        if (pwait) [g_q4 waitForEvent:g_pres_ev value:pt];
        uint64_t elapsed = q4_commit_elapsed(&cb, 1, o);
        [g_q4 signalEvent:g_snap_ev value:v];
        os_unfair_lock_unlock(&g_res_commit_mu);
        atomic_store(&g_snap_cmt, v);
        q4_commit_slow(elapsed, "snap_take (snapshot copy)");
    }
    g_snap[k].ev = v;
    if (out_tex) *out_tex = dst;
    return g_snap[k].serial;
}
// copy (may be NULL): the g_snap_ev value of the snapshot copy this present took, 0 when it took none (mtl_present_wait_texture)
static uint64_t present_enqueue(const tex_t *t, double period, const int crop[4], uint64_t ev_val, unsigned flags, uint64_t *copy) {
    atomic_store(&dm_present_ns, now_ns()); if (copy) *copy = 0;
    if (!ev_val && t && t->serial < EXT_SERIAL && atomic_exchange_explicit(&g_up_mfx_pend, 0, memory_order_acq_rel))
        flags |= PRESENT_SKIP_FX;
    if (!t || !t->serial || g_classic || atomic_load(&g_present_discard) || atomic_load(&g_present_suspended)) return 0;
    // Resolve the concrete Metal texture here rather than lazily on the display thread:
    // - A texture whose content comes from its storage is uploaded on the submit thread (Bastion WriteTexels, unwritten Smash window textures), and flushed before the present reads it.
    // - An already-finalized texture (!own_tex_live, e.g., splash swapchain destroyed right after nvnQueuePresentTexture in Streets of Rage 4) must neither dereference t->pool (which may
    //   also be finalized or freed) nor allocate an uninitialized Metal texture off the submit thread; only an already-materialized (pinned/ghost) texture is presented, else the stale ticket drops cleanly.
    id<MTLTexture> src = nil;
    if (ev_val || t->serial >= EXT_SERIAL) {
        src = tex_made(t);
    } else if (!own_tex_live(t->serial)) {
        src = tex_made(t);
        if (src && on_sub_thread() && g_up_cb) up_flush();
    } else if (on_sub_thread()) {
        src = tex_mtl(t);
        if (src && tex_from_storage(t)) up_flush();
    } else {
        src = tex_made(t);
    }
    if (!src) { pres_seen_frame(atomic_load(&g_cur_frame)); return 0; }
    if (!ev_val && on_sub_thread() && __builtin_expect(g_nvrs_live != 0, 0) && vrs_live_find(src, 0, 0, 1) >= 0) vrs_resolve_tex_sync(src);
    static pthread_once_t once = PTHREAD_ONCE_INIT; pthread_once(&once, present_start);
    link_sync();
    {   // Test switch DM_TEST_LINK_STALL=start seconds,duration seconds: counting from the first present, pause the display link at that point (imitating the display link not calling back while in the foreground) and release it when the duration is up. For verifying the fallback; not set in the product
        static double t0, at = -1, dur; static int st; double now = CACurrentMediaTime();
        if (at < 0) { at = 0; const char *e = getenv("DM_TEST_LINK_STALL"); if (e && sscanf(e, "%lf,%lf", &at, &dur) == 2 && at > 0 && dur > 0) { t0 = now; st = 1; } else at = 0; }
        if (st == 1 && link_on() && now - t0 >= at) { st = 2; atomic_store(&g_test_link_hold, 1); mtl_link_pause(1); MLOG("DM_TEST_LINK_STALL: pausing the display link for %.1f s (frame %llu)", dur, (unsigned long long)atomic_load(&g_cur_frame)); }
        else if (st == 2 && now - t0 >= at + dur) { st = 3; atomic_store(&g_test_link_hold, 0); mtl_link_pause(0); MLOG("DM_TEST_LINK_STALL: resuming the display link (frame %llu)", (unsigned long long)atomic_load(&g_cur_frame)); }
    }
    if (ws_on()) { static uint64_t f0; uint64_t f = atomic_load(&g_cur_frame); if (!f0) f0 = f; else if (f >= f0 + 300) { ws_report(f, f - f0); f0 = f; } }
    tex_t snap; uint64_t ss = 0; int slot = 0, whole = 0;
    if (!ev_val && mtl_snap_on()) {
        slot = (int)(atomic_load(&g_snap_next) % (uint64_t)g_snap_n); g_fg_seq++;
        id<MTLTexture> snap_tex = nil;
        if ((ss = snap_take(src, period, crop, &whole, &snap_tex))) { memset(&snap, 0, sizeof snap); snap.magic = MAGIC('T', 'E', 'X', 0); snap.serial = ss; t = &snap; src = snap_tex; }
    }
    int slow_rate = period > 0 ? nvn_period_hz(period) : mtl_fps_target();
    int slow_screen = link_screen_slow(slow_rate);
    slow_screen_note(slow_screen, slow_rate);
    if (t->serial < EXT_SERIAL) mtl_tex_pin(t->serial);   // an external texture is the present path's until mtl_ext_tex_release, which waits for its presents (the unpins find no pin)
    pthread_mutex_lock(&g_pq_mu);
    if (slow_screen && g_pq_read < g_pq_in) {
        fg_owe_clear_locked();
        drop_queued_presents_locked();
        pq_done_catchup_locked();
    }
    while (g_pq_in - g_pq_done >= PQ && !atomic_load(&g_present_suspended)) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
    if (atomic_load(&g_present_suspended)) {
        if (ss) {
            g_snap[slot].ticket = 0;
            atomic_fetch_add(&g_snap_next, 1);
            if (copy) *copy = g_snap[slot].ev;
        }
        pthread_mutex_unlock(&g_pq_mu);
        if (t->serial < EXT_SERIAL) mtl_tex_unpin(t->serial);
        return 0;
    }
    pq_item *it = &g_pq[g_pq_in % PQ]; *it = (pq_item){*t, (void *)CFBridgingRetain(src), period, atomic_load(&g_cur_frame), {0}, CACurrentMediaTime(), ev_val, ss ? g_snap[slot].ev : 0, !ss && !ev_val && on_sub_thread() ? g_fence : 0, 0, NULL, flags};
    if (crop && !(ss && whole)) memcpy(it->crop, crop, sizeof it->crop);   // (a snapshot that holds the crop alone is shown whole) The current frame's state is enqueued with the ticket number, rather than reading the mutable window late on the present thread
    if (ss && g_snap[slot].gen_ok && g_snap[slot].gen) { it->gen = g_snap[slot].gen_serial; it->gen_src = (void *)CFBridgingRetain(g_snap[slot].gen); }
    uint64_t tk = ++g_pq_in;
    g_pres_tin[tk % PRING] = it->t_in;
    g_pres_frm[tk % PRING] = it->frame;
    if (ss) { g_snap[slot].ticket = tk + (fg_on() ? 1 : 0); atomic_fetch_add(&g_snap_next, 1); if (copy) *copy = g_snap[slot].ev; }
    pthread_cond_broadcast(&g_pq_cv);
    pthread_mutex_unlock(&g_pq_mu);
    // A snapshot present returns its ticket and, in *copy, its copy: the game's next acquire of this texture waits for the copy (mtl_present_wait_texture), not for the screen
    return tk;
}
// For the layer's frame history (hle_vi.c): the ticket of the last present queued, and the last one the present queue has handed on (to the GPU and the display, or dropped)
void mtl_present_progress(uint64_t *queued, uint64_t *done) { pthread_mutex_lock(&g_pq_mu); *queued = g_pq_in; *done = g_pq_done; pthread_mutex_unlock(&g_pq_mu); }
// Do not wait during discard: the frame enqueued only after the flag was set (the present thread had just passed the flag check) has nobody to take it, and waiting for it would stall again; it is left for the following mtl_drain to clear
// Do not wait indefinitely in display-link mode: see the note at STALL_NS. Only frames "not yet taken by the display link" are dropped; the one already on its way to the screen is waited for until handed to the GPU (same dropping as when entering the background)
// The game's next acquire of the texture a present showed (nvn_queue_present_wait), and nvnQueueFinish after a present (nvn_queue_finish); tk and ev are what mtl_present
// returned for that present. Without a snapshot (ev 0) the screen samples that texture: wait for the present (below).
// With one, the texture is the game's again once its copy has run on the GPU, and with it the frame that drew into it: the game never has more frames in flight than
// its swapchain holds, and still need not wait for the screen. Before, a snapshot present handed the texture back at once (ticket 0) and only the ring slot paced the
// acquire. The slot is counted when the queue worker replays the present, so a game that acquires its next texture before presenting the current frame, or before the
// worker has replayed that present, then ran a frame further ahead of the GPU per ring slot, and one that sizes its
// CPU-written per-frame buffers on the swapchain's depth rewrote data a queued frame's draws still read: Xenoblade Chronicles 3's scene came out one flat colour in a
// third to a half of the frames (2 slots 32/80, 4 slots 49/80, snapshots off 0/80; LNPANDY/NX2Apple#1117)
// Without the display link (DM_PRESENT_LINK=0) the acquire paces the game on the host's own clock (hle_nvn.c: the texture's slot time, nvn_pace), and the present thread holds
// each frame on screen for its period (presentAfterMinimumDuration). Nothing ties the two clocks to what the screen really shows: a texture is the game's again once its
// present is committed, not shown. At a cap the game holds, both run at the same rate, so each present that reaches the screen late adds a period to the queue for good
// (frames waiting in the present queue and in the layer's drawables), until the swapchain and the layer's drawables are full: Ocarina of Time at a 30 fps cap showed its
// frames 92-155 ms after queuing them, against 32-45 ms when the game ran slower than the cap. On the Switch the acquire blocks until the screen has let go of the texture.
// The acquire now also waits until at most DM_PRESENT_DEPTH (default 1) presents queued are not yet on screen or dropped, as the presented handlers report. 0 is the
// Switch's double buffering; a larger depth trades latency for slack. The wait gives up after two periods and then stays off until the handlers report again (a covered
// window, a screen asleep or a headless run report rarely or never). DM_PRESENT_SCREEN=0 turns it off (ab with DM_AB). The display link has its own pacing and is left alone
// (it drains frames standing in its queue instead, nvn_link_drain.h), and so are present snapshots, which run the game a frame ahead of the screen on purpose and are paced by
// their ring (mtl_snap_acquire_wait). The time waited is the frame's pacing for the frame step (hle_nvn.c g_screen_at): a frame it lengthens is one the screen showed late
static int g_sdw_mode = -1, g_sdw_silent;
static uint64_t g_sdw_silent_seen;   // g_sdw_silent: the wait gave up while the newest present seen was g_sdw_silent_seen (0 when the screen has reported none yet)
static void present_screen_init(void) {
    if (g_sdw_mode >= 0) return;
    const char *e = getenv("DM_PRESENT_DEPTH"); int d = e && *e ? atoi(e) : 1; g_sdw_depth = d < 0 ? 0 : d > PQ ? PQ : d;
    g_sdw_mode = sw_mode("DM_PRESENT_SCREEN", 1);
    MLOG("present: without the display link the acquire waits until at most %d present(s) queued are not yet on screen (DM_PRESENT_DEPTH; DM_PRESENT_SCREEN %s)", g_sdw_depth, g_sdw_mode == 1 ? "on" : g_sdw_mode ? "ab" : "off");
}
int mtl_present_screen_ready(void) {
    present_screen_init();
    if (!sw_on(g_sdw_mode) || link_on() || link_screen_slow(mtl_fps_target()) || atomic_load(&g_covered) || front_window_covered() || g_classic || mtl_snap_on() || atomic_load(&g_present_discard)) return 1;
    pthread_mutex_lock(&g_pq_mu);
    if (g_sdw_silent && atomic_load(&g_pres_seen) == g_sdw_silent_seen) { pthread_mutex_unlock(&g_pq_mu); return 1; }
    uint64_t rf = atomic_load(&g_rec_frame), want, have;
    if (rf > 0) { want = rf > (uint64_t)g_sdw_depth ? rf - (uint64_t)g_sdw_depth : 0; have = atomic_load(&g_seen_frame); }
    else { want = g_pq_in > (uint64_t)g_sdw_depth ? g_pq_in - (uint64_t)g_sdw_depth : 0; have = atomic_load(&g_pres_seen); }
    pthread_mutex_unlock(&g_pq_mu);
    return have >= want;
}
int mtl_present_screen_wait_timeout(double period, uint64_t timeout_ns, uint64_t *waited_ns) {
    if (waited_ns) *waited_ns = 0;
    present_screen_init();
    if (!sw_on(g_sdw_mode) || link_on() || period_screen_slow(period) || atomic_load(&g_covered) || front_window_covered() || g_classic || mtl_snap_on() || atomic_load(&g_present_discard)) return 1;
    if (!(period > 0)) period = 1.0 / 60;
    uint64_t t0 = now_ns(); int waited = 0, to = 0, ok = 1;
    pthread_mutex_lock(&g_pq_mu);
    // A flag, not the ticket: a screen that has reported no present at all (newest seen 0: a window covered from its first frame, a headless run) is silent too, and with 0 read
    // as "not silent" every acquire waited the whole two periods, a third of the frame rate for the run
    if (g_sdw_silent && atomic_load(&g_pres_seen) == g_sdw_silent_seen) { pthread_mutex_unlock(&g_pq_mu); return 1; }
    uint64_t sil_tmo = (uint64_t)(2 * period * 1e9);
    int caller_capped = timeout_ns < sil_tmo;
    uint64_t wait_tmo = caller_capped ? timeout_ns : sil_tmo;
    uint64_t stop = wait_tmo > UINT64_MAX - t0 ? UINT64_MAX : t0 + wait_tmo;
    // Counted in the game's presents, not the replay's: g_pq_in grows only when the queue worker replays a present, a variable time after the game recorded it, and against
    // that stale count the acquire was released early (a short frame) and then held (a long one): the game's present calls ran 25, 25, 48 ms apart at a 30 fps cap while the
    // replay and the screen were even. A present recorded in game frame f waits until the present of frame f - depth is shown. Without recorded presents: the replay's count
    for (;;) {
        uint64_t rf = atomic_load(&g_rec_frame), want, have; int byframe = rf > 0;
        if (byframe) { want = rf > (uint64_t)g_sdw_depth ? rf - (uint64_t)g_sdw_depth : 0; have = atomic_load(&g_seen_frame); }
        else { want = g_pq_in > (uint64_t)g_sdw_depth ? g_pq_in - (uint64_t)g_sdw_depth : 0; have = atomic_load(&g_pres_seen); }
        if (have >= want || atomic_load(&g_present_discard)) { g_sdw_silent = 0; break; }
        uint64_t now = now_ns();
        if (now >= stop) {
            if (caller_capped) ok = 0;   // caller's own deadline expired before the 2-period screen-silence threshold: do not latch g_sdw_silent
            else { to = 1; g_sdw_silent = 1; g_sdw_silent_seen = atomic_load(&g_pres_seen); }
            break;
        }
        g_sdw_silent = 0;
        waited = 1;
        uint64_t left = stop - now;
        struct timespec rel = {(time_t)(left / 1000000000ull), (long)(left % 1000000000ull)};
        pthread_cond_timedwait_relative_np(&g_pq_cv, &g_pq_mu, &rel);
    }
    pthread_mutex_unlock(&g_pq_mu);
    uint64_t dt = now_ns() - t0;
    if (waited) { atomic_fetch_add(&g_sdw_n, 1); atomic_fetch_add(&g_sdw_ns, dt); if (waited_ns) *waited_ns = dt; }
    if (to) { atomic_fetch_add(&g_sdw_to, 1); static int nred; if (nred++ < 3) MLOG("present: the screen reported no frame for %.0f ms while %llu presents wait (newest seen %llu); the acquire stops waiting for the screen until it reports again", 2 * period * 1e3, (unsigned long long)g_pq_in, (unsigned long long)atomic_load(&g_pres_seen)); }
    return ok;
}
uint64_t mtl_present_screen_wait(double period) {
    uint64_t dt = 0;
    mtl_present_screen_wait_timeout(period, UINT64_MAX, &dt);
    return dt;
}
void mtl_present_wait_texture(uint64_t tk, uint64_t ev) {
    if (!ev) { mtl_present_wait(tk); return; }
    if (atomic_load(&g_present_discard) || g_snap_ev.signaledValue >= ev) return;
    if (![g_snap_ev waitUntilSignaledValue:ev timeoutMS:2000]) RED_ONCE(164, "present snapshots: a texture's copy did not finish within 2 s; the game draws into it again");
}
int mtl_present_texture_ready(uint64_t tk, uint64_t ev) {
    if (atomic_load(&g_present_discard)) return 1;
    if (ev) return g_snap_ev.signaledValue >= ev;
    if (!tk) return 1;
    pthread_mutex_lock(&g_pq_mu);
    int ok = g_pq_done >= tk;
    pthread_mutex_unlock(&g_pq_mu);
    return ok;
}
static int present_wait_timeout(uint64_t tk, uint64_t timeout_ns, int taken) {
    uint64_t start = timeout_ns == UINT64_MAX ? 0 : now_ns();
    uint64_t dl = timeout_ns == UINT64_MAX || timeout_ns > UINT64_MAX - start ? UINT64_MAX : start + timeout_ns;
    pthread_mutex_lock(&g_pq_mu);
    while (g_pq_done < tk && !atomic_load(&g_present_discard)) {
        if (taken && g_pq_read >= tk) break;
        uint64_t left = UINT64_MAX;
        if (dl != UINT64_MAX) {
            uint64_t now0 = now_ns();
            if (now0 >= dl) { pthread_mutex_unlock(&g_pq_mu); return 0; }
            left = dl - now0;
        }
        if (!g_link_owns_layer || g_pq_read >= tk) {   // without link, or already taken by display link: wait until handed to GPU
            if (left == UINT64_MAX) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
            else { struct timespec rel = {(time_t)(left / 1000000000ull), (long)(left % 1000000000ull)}; pthread_cond_timedwait_relative_np(&g_pq_cv, &g_pq_mu, &rel); }
            continue;
        }
        uint64_t pns = link_probe_ns(), wait_ns = STALL_NS;
        if (g_link_probe_at && link_watchdog_active()) {
            uint64_t pnow = now_ns(), psince = dm_focus_in_since(), pfrom = g_link_probe_at > psince ? g_link_probe_at : psince;
            uint64_t pel = pnow >= pfrom ? pnow - pfrom : 0, rem = pel >= pns ? 0 : pns - pel;
            if (rem < wait_ns) wait_ns = rem;
        }
        if (!g_stall_t0 && left < wait_ns) {   // caller's deadline is shorter than the stall threshold: wait without triggering a stall drop, unless the frame has stood here that long, over several such waits
            double t_in = g_pq[(tk - 1) % PQ].t_in;
            if (t_in > 0 && CACurrentMediaTime() - t_in >= STALL_NS / 1e9) wait_ns = 0;
            else {
                struct timespec rel = {(time_t)(left / 1000000000ull), (long)(left % 1000000000ull)};
                pthread_cond_timedwait_relative_np(&g_pq_cv, &g_pq_mu, &rel);
                continue;
            }
        }
        struct timespec ts = link_deadline(wait_ns);
        // Already determined to be in a stall (when the display link comes back the callback first clears g_stall_t0, then records the display-link tick time): no longer wait 100 ms in vain every frame, drop directly, and the game proceeds by its own display-link wait timeout (about two ticks)
        if (!g_stall_t0 && wait_ns && (pthread_cond_timedwait(&g_pq_cv, &g_pq_mu, &ts) != ETIMEDOUT || g_pq_done >= tk)) continue;
        uint64_t now = now_ns(), last = __atomic_load_n(&g_link_tick_ns, __ATOMIC_RELAXED);
        if (dl != UINT64_MAX) left = now >= dl ? 0 : dl - now;   // at 0 a silent link's frame is still dropped; if it is not dropped below, return 0 at once
        if (g_pq_read >= tk) continue;
        // A covered window's link is silent until link_sync lets it go (front_window_covered): no stall of an active app, no probation fail, no rescue
        int active = link_watchdog_active(); uint64_t since = dm_focus_in_since();
        uint64_t pfrom = g_link_probe_at > since ? g_link_probe_at : since;
        uint64_t pelapsed = now >= pfrom ? now - pfrom : 0;
        int probe_failed = active && g_link_probe_at && pelapsed >= pns;
        if (!probe_failed && (now < last || now - last < STALL_NS)) {
            if (!left) { pthread_mutex_unlock(&g_pq_mu); return 0; }
            uint64_t w = wait_ns ? wait_ns : STALL_NS;
            if (left < w) w = left;
            struct timespec rel = {(time_t)(w / 1000000000ull), (long)(w % 1000000000ull)};
            pthread_cond_timedwait_relative_np(&g_pq_cv, &g_pq_mu, &rel);
            continue;
        }   // The display link is still running, it is just not this one's turn yet: keep waiting (bounded, no busy spinning)
        if (dl != UINT64_MAX && g_pq_inflight) {   // wait for an active present to finish before dropping later tickets, honoring caller deadline
            if (!left) { pthread_mutex_unlock(&g_pq_mu); return 0; }
            struct timespec rel = {(time_t)(left / 1000000000ull), (long)(left % 1000000000ull)};
            pthread_cond_timedwait_relative_np(&g_pq_cv, &g_pq_mu, &rel);
            continue;
        }
        uint64_t n = tk - g_pq_read;
        for (uint64_t k = g_pq_read + 1; k <= tk; k++) { nvn_present_history_put(&g_present_history, k, -1); pq_drop_item(&g_pq[(k - 1) % PQ]); }
        g_link_dropped += n; g_pq_read = tk; fg_owe_clear_locked();
        while (g_pq_inflight) pthread_cond_wait(&g_pq_cv, &g_pq_mu);
        if (g_pq_done < tk) g_pq_done = tk;
        pthread_cond_broadcast(&g_pq_cv);
        if (!g_stall_t0) { g_stall_t0 = last ? last : now; g_stall_drop = 0; g_stall_red = 0; g_stall_logged = 0; g_stall_n++; }
        g_stall_drop += n;
        active = link_watchdog_active(); since = dm_focus_in_since();
        uint64_t from = g_stall_t0 > since ? g_stall_t0 : since;
        uint64_t elapsed = now >= from ? now - from : 0;   // Focus can return after the earlier now sample, including while waiting for an in-flight present
        pfrom = g_link_probe_at > since ? g_link_probe_at : since;
        pelapsed = now >= pfrom ? now - pfrom : 0;
        probe_failed = active && g_link_probe_at && pelapsed >= pns;
        if (active && !g_stall_logged && elapsed >= STALL_NS) { g_stall_logged = 1;
            MLOG("display link silent for %.0f ms (active): dropping %llu queued frames not yet displayed, the game continues (stall #%llu; back to normal when the link returns)", elapsed / 1e6, (unsigned long long)n, (unsigned long long)g_stall_n); }
        if (active && !g_rescue_mode && g_dm_present_link && (probe_failed || elapsed >= LINK_RESCUE_NS)) {
            g_rescue_mode = g_dm_present_link; g_rescue_n++; g_rescue_back_at = now + g_rescue_back_ns;
            if (probe_failed) { g_link_probe_fail++; MLOG("display link tried again and silent for %.0f ms: the present thread takes drawables again (rescue #%llu, %llu tries failed), the link is tried again in %.0f s", pelapsed / 1e6, (unsigned long long)g_rescue_n, (unsigned long long)g_link_probe_fail, g_rescue_back_ns / 1e9); }
            else MLOG("display link silent for %.0f ms while active: the present thread takes drawables itself (rescue #%llu), the link is tried again in %.0f s", elapsed / 1e6, (unsigned long long)g_rescue_n, g_rescue_back_ns / 1e9);
            g_link_probe_pending = 0; g_link_probe_at = 0;
            g_rescue_back_ns = g_rescue_back_ns < 30000000000ull ? g_rescue_back_ns * 2 : 60000000000ull;
        }
        if (active && !g_stall_red && elapsed >= STALL_RED_NS) { g_stall_red = 1; MLOG("[RED] display link silent for %.1f s while active; presenting relies entirely on fallback frame drops, the picture is frozen", elapsed / 1e9); }
    }
    pthread_mutex_unlock(&g_pq_mu);
    return 1;
}
int mtl_present_wait_timeout(uint64_t tk, uint64_t timeout_ns) { return present_wait_timeout(tk, timeout_ns, 0); }
void mtl_present_wait(uint64_t tk) { present_wait_timeout(tk, UINT64_MAX, 0); }
// Wait until all queued presents have been processed (used by mtl_finish = nvnQueueFinish etc.): goes through mtl_present_wait, so there is still a fallback when the display link stops (real device: the game called QueueFinish once while the display link was stopped,
// and this used to wait here without a timeout; nobody took the 3 queued frames and the game stalled; those two runs on Mac did not hit this call)
void mtl_present_flush(void) { pthread_mutex_lock(&g_pq_mu); uint64_t h = g_pq_in; pthread_mutex_unlock(&g_pq_mu); mtl_present_wait(h); }
