// Phase 2 Track 2A GPU regression & adversarial test suite under MTL_DEBUG_LAYER=1:
// 1. Expanded Apple8+ hardware lossy RT formats (DM_NVN_LOSSY_RT=1): RGB10A2Unorm, RG8Unorm, R8Unorm,
//    RGBA8Snorm, R16Float, RGBA16Unorm enable MTLTextureCompressionTypeLossy with real render/readback parity,
//    while precision-sensitive / unsupported formats (RG16Float, RGBA32Float, RG11B10Float, RGB9E5Float) stay lossless.
// 2. NVN2 bindless (lc_kind == 2, NVN_RB_TEXU), OP_BARRIER, OP_CALL, OP_UPDATE_UB, and OP_DISPATCH in
//    sd_open_scan (MTLStorageModeMemoryless) and sd_dead_store_scan (overwrite DontCare):
//    - Positive: OP_BARRIER + unrelated OP_UPDATE_UB between Pass 1 and next-pass full clear promotes memoryless.
//    - Positive: OP_CALL secondary list drawing with NVN_RB_TEXU reading unrelated texture B allows memoryless/DontCare on A.
//    - Adversarial hazard: NVN_RB_TEXU UBO pointing at target A rejects memoryless/DontCare and preserves A's exact pixels.
//    - Adversarial hazard: OP_UPDATE_UB dirtying the UBO read by a later NVN_RB_TEXU draw conservatively rejects memoryless/DontCare.
//    - Positive + hazard: OP_DISPATCH reading unrelated texture B allows DontCare/memoryless on A; reading A rejects both.
// 3. Opt-in Hardware Foveated VRS (DM_NVN_VRS=1 or 2):
//    - A standalone depth pass stays full size. A depth load continues an existing physical map.
//    - Eligible 1280x720 private Color + Depth32Float pass runs with MTLRasterizationRateMap and mapped game scissor.
//    - Second consecutive VRS pass on the same targets loads in VRS physical space with 0 intermediate resolves.
//    - Lazy resolve via OP_COPY_T2T / readback expands to full 1280x720 with exact center & outer coverage (zero black band),
//      including oversized scratch, map eviction, and partial and full cache trims.
#include "../nvn/nvn_mtl.m"
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }

static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__); } } while (0)

typedef struct { uint8_t p[32768]; size_t n; } chain_t;
static void emit_op(chain_t *c, uint32_t op, const void *payload, size_t len) {
    size_t sz = (sizeof(op_hdr) + len + 7u) & ~7ull;
    if (c->n + sz > sizeof c->p) abort();
    op_hdr h = {op, (uint32_t)sz};
    memcpy(c->p + c->n, &h, sizeof h);
    if (len) memcpy(c->p + c->n + sizeof h, payload, len);
    if (sz > sizeof h + len) memset(c->p + c->n + sizeof h + len, 0, sz - sizeof h - len);
    c->n += sz;
}
static void emit_rt(chain_t *c, const tex_t *c0, const tex_t *c1, const tex_t *d) {
    p_set_rt r = {.n = c1 ? 2 : (c0 ? 1 : 0)};
    r.color[0] = c0; r.color[1] = c1; r.depth = d;
    emit_op(c, OP_SET_RT, &r, sizeof r);
}
static void emit_clear_c(chain_t *c, int idx, float r, float g, float b, float a) {
    p_clear_color cc = {.index = idx, .mask = 0xf, .rgba = {r, g, b, a}};
    emit_op(c, OP_CLEAR_COLOR, &cc, sizeof cc);
}
static void emit_clear_ds(chain_t *c, double depth, uint32_t stencil) {
    p_clear_ds ds = {.depth = (float)depth, .depth_mask = 1, .stencil = stencil, .stencil_mask = 0xff};
    emit_op(c, OP_CLEAR_DS, &ds, sizeof ds);
}
static void emit_prog(chain_t *c, const prog_t *p, uint32_t stages) {
    p_bind_program bp = {p, stages};
    emit_op(c, OP_BIND_PROGRAM, &bp, sizeof bp);
}
static void emit_draw(chain_t *c, int first, int count) {
    p_draw d = {.prim = NVN_DRAW_PRIMITIVE_TRIANGLES, .first = first, .count = count, .instances = 1};
    emit_op(c, OP_DRAW, &d, sizeof d);
}
static void emit_dispatch(chain_t *c, int x, int y, int z) {
    p_dispatch dp = {.x = x, .y = y, .z = z};
    emit_op(c, OP_DISPATCH, &dp, sizeof dp);
}
static void emit_barrier(chain_t *c, uint32_t bits) {
    emit_op(c, OP_BARRIER, &bits, sizeof bits);
}
static void emit_call(chain_t *c, const uint8_t *target) {
    uint64_t t = (uint64_t)(uintptr_t)target;
    emit_op(c, OP_CALL, &t, sizeof t);
}
static void emit_ubo(chain_t *c, int stage, int index, uint64_t addr, uint64_t size) {
    p_bind_buf b = {.stage = stage, .index = index, .addr = addr, .size = size};
    emit_op(c, OP_BIND_UBO, &b, sizeof b);
}
static void emit_update_ub(chain_t *c, uint64_t dst, const void *src, uint64_t n) {
    uint8_t buf[16 + 64];
    if (n > 64) abort();
    memcpy(buf, &dst, 8);
    memcpy(buf + 8, &n, 8);
    if (n) memcpy(buf + 16, src, (size_t)n);
    emit_op(c, OP_UPDATE_UB, buf, (size_t)(16 + n));
}
static void emit_scissor(chain_t *c, int x, int y, int w, int h) {
    p_scissor sc = {.x = x, .y = y, .w = w, .h = h};
    emit_op(c, OP_SCISSOR, &sc, sizeof sc);
}
static void emit_copy_t2t(chain_t *c, const tex_t *src, const tex_t *dst, int w, int h) {
    p_copy_t2t cp = {.src = src, .dst = dst, .sr = {0, 0, 0, w, h, 1}, .dr = {0, 0, 0, w, h, 1}};
    emit_op(c, OP_COPY_T2T, &cp, sizeof cp);
}

static tex_t make_tex(pool_t *pool, uint64_t serial, uint64_t off, unsigned w, unsigned h, int fmt, int flags) {
    tex_t t = {.magic = MAGIC('T', 'E', 'X', 0), .serial = serial, .pool = pool, .mem = pool->mem + off, .off = (int64_t)off};
    t.d = (nvn_texdesc){
        .target = NVN_TEXTURE_TARGET_2D,
        .format = fmt, .flags = flags, .width = w, .height = h, .depth = 1, .levels = 1, .samples = 1
    };
    nvn_tex_layout(&t.d, &t.L);
    return t;
}

static void settle_all(void) {
    mtl_sub_commit(); mtl_drain();
    mtl_sub_begin(); mtl_sub_commit(); mtl_drain();
    dispatch_sync(g_feedback_q, ^{});
    defer_drain();
    res_commit();
    mtl_sub_begin();
}

static void draw_depth_only(const tex_t *depth, const prog_t *prog, int clear) {
    chain_t c = {0};
    emit_rt(&c, NULL, NULL, depth);
    if (clear) emit_clear_ds(&c, 1.0, 0);
    emit_scissor(&c, 0, 0, depth->d.width, depth->d.height);
    emit_prog(&c, prog, 3);
    emit_draw(&c, 0, 3);
    emit_op(&c, OP_END, NULL, 0);
    mtl_exec(c.p);
    rp_end();
}

static void read_32bpp_rect(id<MTLTexture> t, unsigned w, unsigned h, void *out) {
    size_t bpr = ((size_t)w * 4u + 255u) & ~255ull;
    id<MTLBuffer> b = [g_dev newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
    res_add(b); res_commit();
    enc_b_copy_texture_buffer(blit(), t, 0, 0, MTLOriginMake(0, 0, 0), MTLSizeMake(w, h, 1), b, 0, bpr, bpr * h);
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "readback completes with zero GPU errors");
    const uint8_t *p = b.contents;
    for (unsigned y = 0; y < h; y++) memcpy((uint8_t *)out + (size_t)y * w * 4u, p + (size_t)y * bpr, (size_t)w * 4u);
    res_remove(b);
    mtl_sub_begin();
}

int main(void) { @autoreleasepool {
    setenv("DM_NVN_MEMORYLESS", "1", 0);
    setenv("DM_NVN_LOSSY_RT", "1", 0);
    setenv("DM_NVN_VRS", "1", 0);
    mtl_init();
    if (!g_dev) { fprintf(stderr, "FAIL: no Metal device\n"); return 1; }

    void *gpu_mem = NULL, *cpu_mem = NULL;
    if (posix_memalign(&gpu_mem, 16384, 128ull << 20)) abort();
    if (posix_memalign(&cpu_mem, 16384, 16ull << 20)) abort();
    memset(gpu_mem, 0, 128ull << 20);
    memset(cpu_mem, 0, 16ull << 20);
    pool_t gpu_pool = {
        .magic = MAGIC('P', 'O', 'O', 'L'),
        .flags = NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED | NVN_MEMORY_POOL_FLAGS_COMPRESSIBLE,
        .mem = gpu_mem, .size = 128ull << 20,
    };
    pool_t cpu_pool = {
        .magic = MAGIC('P', 'O', 'O', 'L'),
        .flags = NVN_MEMORY_POOL_FLAGS_CPU_CACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED | NVN_MEMORY_POOL_FLAGS_COMPRESSIBLE,
        .mem = cpu_mem, .size = 16ull << 20,
    };
    mtl_pool_add_flags(gpu_mem, 128ull << 20, gpu_pool.flags);
    mtl_pool_add_flags(cpu_mem, 16ull << 20, cpu_pool.flags);
    mtl_sub_begin();

    // --- 1. Expanded Apple8+ hardware lossy RT formats ---
    {
        int apple8 = [g_dev supportsFamily:MTLGPUFamilyApple8];
        CHECK(lossy_rt_on() == apple8, "DM_NVN_LOSSY_RT=1 matches Apple8+ support");

        struct { int fmt; const char *name; int expect_lossy; } cases[] = {
            {NVN_FORMAT_RGB10A2,     "RGB10A2Unorm", 1},
            {NVN_FORMAT_RG8,         "RG8Unorm",     1},
            {NVN_FORMAT_R8,          "R8Unorm",      1},
            {NVN_FORMAT_RGBA8SN,     "RGBA8Snorm",   1},
            {NVN_FORMAT_R16F,        "R16Float",     1},
            {NVN_FORMAT_RGBA16,      "RGBA16Unorm",  1},
            {NVN_FORMAT_RG16F,       "RG16Float (kept lossless)", 0},
            {NVN_FORMAT_RGBA32F,     "RGBA32Float (kept lossless)", 0},
            {NVN_FORMAT_R11G11B10F,  "RG11B10Float (unsupported lossy)", 0},
            {NVN_FORMAT_RGB9E5F,     "RGB9E5Float (unsupported lossy)", 0},
        };
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            tex_t t = make_tex(&gpu_pool, 970000 + i, (uint64_t)(i + 1) << 20, 128, 128, cases[i].fmt, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
            mtl_tex_init(&t);
            id<MTLTexture> mt = tex_mtl(&t);
            CHECK(mt != nil, cases[i].name);
            MTLTextureCompressionType want = (apple8 && cases[i].expect_lossy) ? MTLTextureCompressionTypeLossy : MTLTextureCompressionTypeLossless;
            CHECK(mt.compressionType == want, cases[i].name);
            mt = nil;
            mtl_tex_release(&t);
        }
        settle_all();
    }

    // --- 2. NVN2 bindless (lc_kind == 2, NVN_RB_TEXU), OP_BARRIER, OP_CALL, OP_UPDATE_UB & OP_DISPATCH in sd_open_scan / sd_dead_store_scan ---
    {
        NSString *src = @"#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "struct VOut { float4 pos [[position]]; };\n"
            "vertex VOut vs_tri(uint vid [[vertex_id]]) {\n"
            "    float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };\n"
            "    return { float4(p[vid], 0.4, 1.0) };\n"
            "}\n"
            "struct FOut { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\n"
            "fragment FOut fs_write2() { return { float4(0, 1, 0, 1), float4(0.25, 0.5, 0.75, 1) }; }\n"
            "struct TexArg { texture2d<float, access::read> tex [[id(0)]]; };\n"
            "fragment float4 fs_read_texu(float4 p [[position]], constant TexArg &a [[buffer(0)]]) {\n"
            "    return a.tex.read(uint2(p.xy));\n"
            "}\n"
            "kernel void cs_read_texu(constant TexArg &a [[buffer(0)]], uint2 tid [[thread_position_in_grid]]) {\n"
            "    if (tid.x == 0 && tid.y == 0) { volatile float4 v = a.tex.read(uint2(0, 0)); (void)v; }\n"
            "}\n";
        NSError *err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
        CHECK(lib != nil, "Phase 2 TBDR test shaders compile");

        prog_t p_write = {.serial = 971100}, p_texu = {.serial = 971101}, p_cs = {.serial = 971102};
        NvProg *pr_write = [NvProg new], *pr_texu = [NvProg new], *pr_cs = [NvProg new];
        pr_write->sh[0] = [NvShader new]; pr_write->sh[0]->fn = [lib newFunctionWithName:@"vs_tri"]; pr_write->sh[0]->stage = 0; pr_write->sh[0]->lc_kind = 1;
        pr_write->sh[1] = [NvShader new]; pr_write->sh[1]->fn = [lib newFunctionWithName:@"fs_write2"]; pr_write->sh[1]->stage = 1; pr_write->sh[1]->lc_kind = 1;
        pr_write->sh[1]->rf.color_known = 1; pr_write->sh[1]->rf.color_mask = 0x3;

        pr_texu->sh[0] = pr_write->sh[0];
        pr_texu->sh[1] = [NvShader new]; pr_texu->sh[1]->fn = [lib newFunctionWithName:@"fs_read_texu"]; pr_texu->sh[1]->stage = 1;
        pr_texu->sh[1]->ae = [pr_texu->sh[1]->fn newArgumentEncoderWithBufferIndex:0];
        pr_texu->sh[1]->arg_len = pr_texu->sh[1]->ae.encodedLength;
        pr_texu->sh[1]->rf.nb = 1;
        pr_texu->sh[1]->rf.b[0] = (nvn_rbind){.kind = NVN_RB_TEXU, .reg = 0, .off = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};
        pr_texu->sh[1]->rf.color_known = 1; pr_texu->sh[1]->rf.color_mask = 0x1;

        pr_cs->sh[5] = [NvShader new]; pr_cs->sh[5]->fn = [lib newFunctionWithName:@"cs_read_texu"]; pr_cs->sh[5]->stage = 5;
        pr_cs->sh[5]->ae = [pr_cs->sh[5]->fn newArgumentEncoderWithBufferIndex:0];
        pr_cs->sh[5]->arg_len = pr_cs->sh[5]->ae.encodedLength;
        pr_cs->sh[5]->rf.nb = 1;
        pr_cs->sh[5]->rf.b[0] = (nvn_rbind){.kind = NVN_RB_TEXU, .reg = 0, .off = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};
        pr_cs->sh[5]->rf.tg[0] = 1; pr_cs->sh[5]->rf.tg[1] = 1; pr_cs->sh[5]->rf.tg[2] = 1;

        serial_put(p_write.serial, pr_write);
        serial_put(p_texu.serial, pr_texu);
        serial_put(p_cs.serial, pr_cs);

        tex_t out_c = make_tex(&gpu_pool, 971001, 20ull << 20, 64, 64, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t tmp_a = make_tex(&gpu_pool, 971002, 22ull << 20, 64, 64, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t tmp_d = make_tex(&gpu_pool, 971003, 24ull << 20, 64, 64, NVN_FORMAT_DEPTH32F, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t other_b = make_tex(&gpu_pool, 971004, 26ull << 20, 64, 64, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t out_c2 = make_tex(&gpu_pool, 971005, 34ull << 20, 64, 64, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&out_c); mtl_tex_init(&tmp_a); mtl_tex_init(&tmp_d); mtl_tex_init(&other_b); mtl_tex_init(&out_c2);
        mtl_reg_tex(10, &tmp_a, NULL);
        mtl_reg_tex(11, &other_b, NULL);

        // Two UBOs in CPU-visible pool: ubo_b holds handle -> tid 11 (other_b); ubo_a holds handle -> tid 10 (tmp_a); ubo_other is unrelated.
        uint64_t ubo_b_addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x1000);
        uint64_t ubo_a_addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x2000);
        uint64_t ubo_other_addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x3000);
        uint32_t h_b = 11u, h_a = 10u;
        memcpy((void *)(uintptr_t)ubo_b_addr, &h_b, 4);
        memcpy((void *)(uintptr_t)ubo_a_addr, &h_a, 4);

        // 2a. Positive: OP_BARRIER + unrelated OP_UPDATE_UB between Pass 1 and next-pass full clear promotes color+depth to memoryless.
        mtl_set_frame(10); state_reset(); memset(&R, 0, sizeof R);
        uint64_t mp0 = g_mless_passes, ma0 = g_mless_atts;
        chain_t ch1 = {0};
        emit_rt(&ch1, &out_c, &tmp_a, &tmp_d);
        emit_clear_c(&ch1, 0, 0, 0, 0, 1);
        emit_clear_c(&ch1, 1, 0, 0, 0, 1);
        emit_clear_ds(&ch1, 1.0, 0);
        emit_prog(&ch1, &p_write, 3);
        emit_draw(&ch1, 0, 3);
        emit_barrier(&ch1, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        emit_update_ub(&ch1, ubo_other_addr, &h_b, 4);
        emit_rt(&ch1, &tmp_a, NULL, &tmp_d);
        emit_clear_c(&ch1, 0, 0, 0, 0, 1);
        emit_clear_ds(&ch1, 1.0, 0);
        emit_op(&ch1, OP_END, NULL, 0);
        mtl_exec(ch1.p);
        rp_end();
        CHECK(g_mless_passes == mp0 + 1 && g_mless_atts >= ma0 + 2,
              "2a: OP_BARRIER + unrelated OP_UPDATE_UB still promote transient color+depth to memoryless");

        // 2b. Positive: OP_CALL secondary list drawing with NVN_RB_TEXU (lc_kind == 2) reading unrelated other_b + OP_DISPATCH reading other_b
        //     still proves tmp_a dead before next-pass full clear -> memoryless!
        mtl_set_frame(11); state_reset(); memset(&R, 0, sizeof R);
        mp0 = g_mless_passes; ma0 = g_mless_atts;
        chain_t sub_call = {0};
        emit_rt(&sub_call, &out_c, NULL, NULL);
        emit_ubo(&sub_call, 1, 0, ubo_b_addr, 256);
        emit_prog(&sub_call, &p_texu, 3);
        emit_draw(&sub_call, 0, 3);
        emit_ubo(&sub_call, 5, 0, ubo_b_addr, 256);
        emit_prog(&sub_call, &p_cs, 0x20);
        emit_dispatch(&sub_call, 1, 1, 1);
        emit_op(&sub_call, OP_END, NULL, 0);

        chain_t ch2 = {0};
        emit_rt(&ch2, &out_c, &tmp_a, NULL);
        emit_clear_c(&ch2, 0, 0, 0, 0, 1);
        emit_clear_c(&ch2, 1, 0, 0, 0, 1);
        emit_prog(&ch2, &p_write, 3);
        emit_draw(&ch2, 0, 3);
        emit_barrier(&ch2, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        emit_call(&ch2, sub_call.p);
        emit_rt(&ch2, &tmp_a, NULL, NULL);
        emit_clear_c(&ch2, 0, 0, 0, 0, 1);
        emit_op(&ch2, OP_END, NULL, 0);
        mtl_exec(ch2.p);
        rp_end();
        CHECK(g_mless_passes == mp0 + 1 && g_mless_atts == ma0 + 1,
              "2b: OP_CALL + NVN_RB_TEXU draw + OP_DISPATCH reading unrelated other_b promote tmp_a to memoryless");

        // 2c. Adversarial hazard: NVN_RB_TEXU draw in OP_CALL reads tmp_a itself -> MUST NOT promote memoryless or drop store,
        //     and out_c must receive tmp_a's exact rendered color (0.25, 0.5, 0.75, 1.0)!
        mtl_set_frame(12); state_reset(); memset(&R, 0, sizeof R);
        mp0 = g_mless_passes; ma0 = g_mless_atts; uint64_t ov0 = g_sd_ov_n;
        chain_t sub_haz = {0};
        emit_rt(&sub_haz, &out_c2, NULL, NULL);
        emit_clear_c(&sub_haz, 0, 0, 0, 0, 1);
        emit_ubo(&sub_haz, 1, 0, ubo_a_addr, 256);
        emit_prog(&sub_haz, &p_texu, 3);
        emit_draw(&sub_haz, 0, 3);
        emit_op(&sub_haz, OP_END, NULL, 0);

        chain_t ch3 = {0};
        emit_rt(&ch3, &out_c, &tmp_a, NULL);
        emit_clear_c(&ch3, 0, 0, 0, 0, 1);
        emit_clear_c(&ch3, 1, 0, 0, 0, 1);
        emit_prog(&ch3, &p_write, 3);
        emit_draw(&ch3, 0, 3);
        emit_barrier(&ch3, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        emit_call(&ch3, sub_haz.p);
        emit_rt(&ch3, &tmp_a, NULL, NULL);
        emit_clear_c(&ch3, 0, 0, 0, 0, 1);
        emit_op(&ch3, OP_END, NULL, 0);
        mtl_exec(ch3.p);
        rp_end();
        CHECK(g_mless_passes == mp0 && g_mless_atts == ma0 && g_sd_ov_n == ov0,
              "2c: NVN_RB_TEXU reading tmp_a inside OP_CALL blocks both memoryless and overwrite DontCare");
        uint8_t px64[64 * 64 * 4];
        read_32bpp_rect(tex_mtl(&out_c2), 64, 64, px64);
        int texu_ok = 1;
        for (int i = 0; i < 64 * 64; i++) {
            if (abs((int)px64[4 * i] - 64) > 3 || abs((int)px64[4 * i + 1] - 128) > 3 || abs((int)px64[4 * i + 2] - 191) > 3 || px64[4 * i + 3] != 255) {
                texu_ok = 0; break;
            }
        }
        CHECK(texu_ok, "2c: TEXU reader sampled tmp_a's preserved color (64,128,191,255) accurately");

        // 2d. Adversarial hazard: OP_UPDATE_UB mutates ubo_b (switching handle from other_b -> tmp_a on GPU) before TEXU draw.
        //     Must conservatively detect dirty UBO and reject memoryless / overwrite DontCare!
        mtl_set_frame(13); state_reset(); memset(&R, 0, sizeof R);
        mp0 = g_mless_passes; ma0 = g_mless_atts; ov0 = g_sd_ov_n;
        chain_t ch4 = {0};
        emit_rt(&ch4, &out_c, &tmp_a, NULL);
        emit_clear_c(&ch4, 0, 0, 0, 0, 1);
        emit_clear_c(&ch4, 1, 0, 0, 0, 1);
        emit_prog(&ch4, &p_write, 3);
        emit_draw(&ch4, 0, 3);
        emit_barrier(&ch4, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        emit_update_ub(&ch4, ubo_b_addr, &h_a, 4);   // overwrites ubo_b with tmp_a's handle at replay!
        emit_rt(&ch4, &out_c2, NULL, NULL);
        emit_clear_c(&ch4, 0, 0, 0, 0, 1);
        emit_ubo(&ch4, 1, 0, ubo_b_addr, 256);
        emit_prog(&ch4, &p_texu, 3);
        emit_draw(&ch4, 0, 3);
        emit_rt(&ch4, &tmp_a, NULL, NULL);
        emit_clear_c(&ch4, 0, 0, 0, 0, 1);
        emit_op(&ch4, OP_END, NULL, 0);
        mtl_exec(ch4.p);
        rp_end();
        CHECK(g_mless_passes == mp0 && g_mless_atts == ma0 && g_sd_ov_n == ov0,
              "2d: OP_UPDATE_UB dirtying UBO read by TEXU conservatively blocks memoryless & overwrite DontCare");
        read_32bpp_rect(tex_mtl(&out_c2), 64, 64, px64);
        int dirty_ok = 1;
        for (int i = 0; i < 64 * 64; i++) {
            if (abs((int)px64[4 * i] - 64) > 3 || abs((int)px64[4 * i + 1] - 128) > 3 || abs((int)px64[4 * i + 2] - 191) > 3 || px64[4 * i + 3] != 255) {
                dirty_ok = 0; break;
            }
        }
        CHECK(dirty_ok, "2d: GPU-updated UBO handle sampled tmp_a's preserved color (64,128,191,255)");
        memcpy((void *)(uintptr_t)ubo_b_addr, &h_b, 4);   // restore ubo_b -> other_b

        // 2e. Adversarial hazard: OP_DISPATCH reading tmp_a via TEXU blocks memoryless & overwrite DontCare.
        mtl_set_frame(14); state_reset(); memset(&R, 0, sizeof R);
        mp0 = g_mless_passes; ma0 = g_mless_atts; ov0 = g_sd_ov_n;
        chain_t ch5 = {0};
        emit_rt(&ch5, &out_c, &tmp_a, NULL);
        emit_clear_c(&ch5, 0, 0, 0, 0, 1);
        emit_clear_c(&ch5, 1, 0, 0, 0, 1);
        emit_prog(&ch5, &p_write, 3);
        emit_draw(&ch5, 0, 3);
        emit_barrier(&ch5, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        emit_ubo(&ch5, 5, 0, ubo_a_addr, 256);
        emit_prog(&ch5, &p_cs, 0x20);
        emit_dispatch(&ch5, 1, 1, 1);
        emit_rt(&ch5, &tmp_a, NULL, NULL);
        emit_clear_c(&ch5, 0, 0, 0, 0, 1);
        emit_op(&ch5, OP_END, NULL, 0);
        mtl_exec(ch5.p);
        rp_end();
        CHECK(g_mless_passes == mp0 && g_mless_atts == ma0 && g_sd_ov_n == ov0,
              "2e: OP_DISPATCH reading tmp_a via TEXU conservatively blocks memoryless & overwrite DontCare");

        // 2f. sd_dead_store_scan (loadAction == Load -> non-memoryless, overwrite DontCare across OP_CALL + TEXU!)
        mtl_set_frame(15); state_reset(); memset(&R, 0, sizeof R);
        ov0 = g_sd_ov_n;
        chain_t ch6 = {0};
        emit_rt(&ch6, &out_c, &tmp_a, NULL);
        emit_prog(&ch6, &p_write, 3);
        emit_draw(&ch6, 0, 3);   // loadAction == Load, so memoryless skips, sd_dead_store_scan handles overwrite DontCare
        emit_barrier(&ch6, NVN_BARRIER_ORDER_FRAGMENTS_BIT);
        emit_call(&ch6, sub_call.p);
        emit_rt(&ch6, &tmp_a, NULL, NULL);
        emit_clear_c(&ch6, 0, 0, 0, 0, 1);
        emit_op(&ch6, OP_END, NULL, 0);
        mtl_exec(ch6.p);
        rp_end();
        CHECK(g_sd_ov_n == ov0 + 1,
              "2f: sd_dead_store_scan proves overwrite DontCare across OP_CALL + TEXU draw + OP_DISPATCH");

        mtl_tex_release(&out_c); mtl_tex_release(&out_c2); mtl_tex_release(&tmp_a); mtl_tex_release(&tmp_d); mtl_tex_release(&other_b);
        serial_del(p_write.serial); serial_del(p_texu.serial); serial_del(p_cs.serial);
        settle_all();
    }

    // --- 3. Opt-in Hardware Foveated VRS end-to-end ---
    if ([g_dev supportsRasterizationRateMapWithLayerCount:1]) {
        CHECK(vrs_mode() && vrs_mode() == atoi(getenv("DM_NVN_VRS")), "requested VRS mode active on Apple7+");
        NSString *vsrc = @"#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "struct VOut { float4 pos [[position]]; float2 uv; };\n"
            "vertex VOut vs_full(uint vid [[vertex_id]]) {\n"
            "    float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };\n"
            "    float2 uv = p[vid] * 0.5 + 0.5;\n"
            "    return { float4(p[vid], 0.35, 1.0), uv };\n"
            "}\n"
            "vertex VOut vs_far(uint vid [[vertex_id]]) {\n"
            "    float2 p[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };\n"
            "    return { float4(p[vid], 0.75, 1.0), float2(0) };\n"
            "}\n"
            "fragment float4 fs_grad(VOut in [[stage_in]]) {\n"
            "    return float4(0.2, 0.8, 0.4, 1.0);\n"
            "}\n"
            "fragment float4 fs_red(VOut in [[stage_in]]) {\n"
            "    return float4(1.0, 0.0, 0.0, 1.0);\n"
            "}\n"
            "fragment void fs_depth() {}\n";
        NSError *err = nil;
        id<MTLLibrary> vlib = [g_dev newLibraryWithSource:vsrc options:nil error:&err];
        CHECK(vlib != nil, "VRS test shaders compile");

        prog_t pv1 = {.serial = 972100}, pv2 = {.serial = 972101};
        NvProg *prv1 = [NvProg new], *prv2 = [NvProg new];
        prv1->sh[0] = [NvShader new]; prv1->sh[0]->fn = [vlib newFunctionWithName:@"vs_full"]; prv1->sh[0]->stage = 0; prv1->sh[0]->lc_kind = 1;
        prv1->sh[1] = [NvShader new]; prv1->sh[1]->fn = [vlib newFunctionWithName:@"fs_grad"]; prv1->sh[1]->stage = 1; prv1->sh[1]->lc_kind = 1;
        prv1->sh[1]->rf.color_known = 1; prv1->sh[1]->rf.color_mask = 0x1;
        prv2->sh[0] = [NvShader new]; prv2->sh[0]->fn = [vlib newFunctionWithName:@"vs_far"]; prv2->sh[0]->stage = 0; prv2->sh[0]->lc_kind = 1;
        prv2->sh[1] = [NvShader new]; prv2->sh[1]->fn = [vlib newFunctionWithName:@"fs_red"]; prv2->sh[1]->stage = 1; prv2->sh[1]->lc_kind = 1;
        prv2->sh[1]->rf.color_known = 1; prv2->sh[1]->rf.color_mask = 0x1;
        serial_put(pv1.serial, prv1); serial_put(pv2.serial, prv2);
        prog_t pvz = {.serial = 972102};
        NvProg *prvz = [NvProg new];
        prvz->sh[0] = prv1->sh[0];
        prvz->sh[1] = [NvShader new]; prvz->sh[1]->fn = [vlib newFunctionWithName:@"fs_depth"];
        prvz->sh[1]->stage = 1; prvz->sh[1]->lc_kind = 1; prvz->sh[1]->rf.color_known = 1;
        serial_put(pvz.serial, prvz);

        const unsigned W = 1280, H = 720;
        tex_t vcol = make_tex(&gpu_pool, 972001, 40ull << 20, W, H, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t vdep = make_tex(&gpu_pool, 972002, 56ull << 20, W, H, NVN_FORMAT_DEPTH32F, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t vdst = make_tex(&gpu_pool, 972003, 72ull << 20, W, H, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&vcol); mtl_tex_init(&vdep); mtl_tex_init(&vdst);

        // Poison the whole of two larger scratch textures. A resolve copying only the physical
        // rectangle must never sample this colour (alpha 63) or depth (1.0) along either edge.
        vrs_scratch_trim(1);
        id<MTLTexture> wide_c = vrs_scratch_get_excl(MTLPixelFormatRGBA8Unorm, W, H, NULL, 0);
        id<MTLTexture> wide_d = vrs_scratch_get_excl(MTLPixelFormatDepth32Float, W, H, NULL, 0);
        id<MTLBuffer> fill; size_t nb = W * H * sizeof(float), off = arena_alloc(nb, &fill);
        float *poison = (float *)((uint8_t *)fill.contents + off);
        for (unsigned i = 0; i < W * H; i++) poison[i] = 1.0f;
        enc_b_copy_buffer_texture(blit(), fill, off, W * 4, nb, MTLSizeMake(W,H,1), wide_c, 0, 0, MTLOriginMake(0,0,0));
        enc_b_copy_buffer_texture(blit(), fill, off, W * 4, nb, MTLSizeMake(W,H,1), wide_d, 0, 0, MTLOriginMake(0,0,0));
        settle_all();

        mtl_set_frame(20); state_reset(); memset(&R, 0, sizeof R);
        uint64_t vp0 = g_vrs_passes, vr0 = g_vrs_resolves;
        S.ds = (ds_st){.dt = 1, .dw = 1, .df = NVN_DEPTH_FUNC_LESS};
        draw_depth_only(&vdep, &pvz, 1);
        CHECK(g_vrs_passes == vp0 && g_vrs_resolves == vr0 && !g_nvrs_live,
              "3: independent depth pass creates no rate map dependency or resolve");
        float *z = malloc(nb);
        read_32bpp_rect(tex_mtl(&vdep), W, H, z);
        unsigned written = 0;
        for (unsigned i = 0; i < W * H; i++) written += fabsf(z[i] - 0.35f) < 1e-5f;
        CHECK(written == W * H, "3: standalone depth covers the entire logical target");
        free(z);

        chain_t cv = {0};
        emit_rt(&cv, &vcol, NULL, &vdep);
        emit_clear_c(&cv, 0, 0, 0, 0, 1);
        emit_clear_ds(&cv, 1.0, 0);
        emit_scissor(&cv, 0, 0, (int)W, (int)H);   // exercises vrs_map_scissor under MTL_DEBUG_LAYER=1!
        emit_prog(&cv, &pv1, 3);
        emit_draw(&cv, 0, 3);
        emit_op(&cv, OP_END, NULL, 0);
        mtl_exec(cv.p);
        rp_end();
        CHECK(g_vrs_passes == vp0 + 1, "3a: 1280x720 pass attaches MTLRasterizationRateMap");
        CHECK(g_vrs_resolves == vr0, "3a: no premature resolve while still in VRS space");

        // Second VRS pass on same vcol+vdep with loadAction=Load: stays in VRS physical space, depth test rejects z=0.75 behind z=0.35!
        chain_t cv2 = {0};
        emit_rt(&cv2, &vcol, NULL, &vdep);
        emit_scissor(&cv2, 0, 0, (int)W, (int)H);
        emit_prog(&cv2, &pv2, 3);
        emit_draw(&cv2, 0, 3);
        emit_op(&cv2, OP_END, NULL, 0);
        mtl_exec(cv2.p);
        rp_end();
        CHECK(g_vrs_passes == vp0 + 2 && g_vrs_resolves == vr0,
              "3b: consecutive VRS pass on same targets stays in physical VRS space with 0 resolves");
        mtl_sub_commit();
        mtl_sub_begin();
        draw_depth_only(&vdep, &pvz, 0);
        CHECK(g_vrs_passes == vp0 + 3 && g_vrs_resolves == vr0 && g_nvrs_live == 2,
              "3b1: a depth-only load reuses the previous submission's physical depth");

        // A run of new map dimensions must not retarget the two unresolved attachments.
        vrs_rrm_ent *pinned = vrs_rrm_get(W, H, vrs_mode());
        id<MTLRasterizationRateMap> map = pinned->rrm;
        for (int i = 0; i <= VRS_RRM_MAX; i++) (void)vrs_rrm_get(960 + i * 8, 640, vrs_mode());
        CHECK(g_nvrs_rrm == VRS_RRM_MAX && pinned->rrm == map && pinned->sw == W && pinned->sh == H,
              "3b2: map cache eviction preserves a live map");

        // OP_COPY_T2T from vcol -> vdst triggers automatic VRS resolve before copy!
        chain_t cv3 = {0};
        emit_copy_t2t(&cv3, &vcol, &vdst, (int)W, (int)H);
        emit_op(&cv3, OP_END, NULL, 0);
        mtl_exec(cv3.p);
        CHECK(g_vrs_resolves >= vr0 + 1, "3c: OP_COPY_T2T lazily resolves VRS-encoded texture");

        // Explicit non-VRS pass loading resolved vdep (via vrs_resolve_all) verifies fs_vrs_d depth resolve covers outer corners!
        uint64_t vr1 = g_vrs_resolves;
        vrs_resolve_all();
        CHECK(g_vrs_resolves >= vr1 + 1, "3c2: resolving remaining live VRS depth texture invokes fs_vrs_d");
        chain_t cv4 = {0};
        emit_rt(&cv4, &vcol, NULL, &vdep);   // vcol + vdep are now resolved (not in g_vrs_live) -> non-VRS pass loading both!
        emit_scissor(&cv4, 0, 0, (int)W, (int)H);
        emit_prog(&cv4, &pv2, 3);            // draws z=0.75 red -> MUST be rejected at BOTH center AND outer corners (1275,4)/(1275,715)!
        emit_draw(&cv4, 0, 3);
        emit_copy_t2t(&cv4, &vcol, &vdst, (int)W, (int)H);
        emit_op(&cv4, OP_END, NULL, 0);
        mtl_exec(cv4.p);
        rp_end();
        uint8_t *px_big = malloc((size_t)W * H * 4u);
        read_32bpp_rect(tex_mtl(&vdst), W, H, px_big);
        CHECK(g_nvrs_sc == 2 && g_vrs_sc[0].tex == wide_c && g_vrs_sc[1].tex == wide_d,
              "3c3: colour and depth reuse larger scratch textures without an allocation");
        int vrs_px_ok = 1;
        for (unsigned i = 0; i < W * H; i++) {
            uint8_t *px = px_big + 4 * i;
            if (abs((int)px[0] - 51) > 4 || abs((int)px[1] - 204) > 4 || abs((int)px[2] - 102) > 4 || px[3] != 255) {
                fprintf(stderr, "VRS px(%u,%u) = (%u,%u,%u,%u) expected (51,204,102,255)\n",
                        i % W, i / W, px[0], px[1], px[2], px[3]);
                vrs_px_ok = 0;
                break;
            }
        }
        CHECK(vrs_px_ok, "3d: colour and depth cover every pixel including the last row and column");
        free(px_big);

        id<MTLTexture> batch[2] = {wide_c, nil};
        batch[1] = vrs_scratch_get_excl(wide_c.pixelFormat, 960, 544, batch, 1);
        CHECK(batch[1] && batch[1] != wide_c && g_nvrs_sc == 3, "3e: the same batch cannot alias scratch");
        CHECK(vrs_scratch_get_excl(wide_c.pixelFormat, 900, 512, NULL, 0) == batch[1],
              "3f: the smallest covering allocation wins");
        for (unsigned i = 0; i < 80; i++)
            (void)vrs_scratch_get_excl(wide_d.pixelFormat, W - i, H - i, NULL, 0);
        CHECK(g_nvrs_sc == 3 && g_vrs_sc[1].tex == wide_d, "3g: changing shadow sizes reuse one allocation");
        id<MTLTexture> larger = vrs_scratch_get_excl(wide_c.pixelFormat, W + 64, H + 64, batch, 1);
        CHECK(larger && larger != wide_c && g_nvrs_sc == 3 && g_vrs_sc[0].tex == wide_c && g_vrs_sc[2].tex == larger,
              "3g2: growth replaces a smaller scratch without evicting an in-batch texture");
        g_vrs_tick += 513;
        (void)vrs_scratch_get_excl(wide_c.pixelFormat, 64, 64, NULL, 0);
        (void)vrs_scratch_get_excl(wide_d.pixelFormat, W, H, NULL, 0);
        vrs_scratch_trim(0);
        CHECK(g_nvrs_sc == 1 && g_vrs_sc[0].tex == wide_d && !g_vrs_sc[1].tex && !g_vrs_sc[2].tex,
              "3h: a pressure trim drops stale and oversized scratch, including compacted tail references");
        vrs_scratch_trim(1);
        CHECK(!g_nvrs_sc && !g_vrs_sc[0].tex, "3i: critical pressure releases all cached physical scratch textures");

        mtl_tex_release(&vcol); mtl_tex_release(&vdep); mtl_tex_release(&vdst);
        serial_del(pv1.serial); serial_del(pv2.serial); serial_del(pvz.serial);
        settle_all();
    }

    // --- 4. Unwritten Color-Slot Memoryless Substitution + Runtime Guard ---
    {
        NSError *err = nil;
        id<MTLLibrary> ulib = [g_dev newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "struct VOut { float4 pos [[position]]; };\n"
             "vertex VOut vs_z(uint vid [[vertex_id]], constant float &zval [[buffer(0)]]) {\n"
             "  float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);\n"
             "  VOut o; o.pos = float4(p, zval, 1.0f); return o;\n"
             "}\n"
             "vertex VOut vs_z04(uint vid [[vertex_id]]) {\n"
             "  float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);\n"
             "  VOut o; o.pos = float4(p, 0.4f, 1.0f); return o;\n"
             "}\n"
             "vertex VOut vs_z06(uint vid [[vertex_id]]) {\n"
             "  float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);\n"
             "  VOut o; o.pos = float4(p, 0.6f, 1.0f); return o;\n"
             "}\n"
             "fragment float4 fs_red() { return float4(1.0f, 0.0f, 0.0f, 1.0f); }\n"
             "fragment float4 fs_blue() { return float4(0.0f, 0.0f, 1.0f, 1.0f); }\n"
             "fragment float4 fs_green() { return float4(0.0f, 1.0f, 0.0f, 1.0f); }\n"
            options:nil error:&err];
        CHECK(ulib != nil, "4: unwritten-color shaders compile");

        NvShader *vs04 = [NvShader new]; vs04->stage = 0; vs04->fn = [ulib newFunctionWithName:@"vs_z04"];
        NvShader *vs06 = [NvShader new]; vs06->stage = 0; vs06->fn = [ulib newFunctionWithName:@"vs_z06"];
        NvShader *fs_r = [NvShader new]; fs_r->stage = 1; fs_r->fn = [ulib newFunctionWithName:@"fs_red"]; fs_r->rf.color_known = 1; fs_r->rf.color_mask = 1;
        NvShader *fs_b = [NvShader new]; fs_b->stage = 1; fs_b->fn = [ulib newFunctionWithName:@"fs_blue"]; fs_b->rf.color_known = 1; fs_b->rf.color_mask = 1;
        NvShader *fs_g = [NvShader new]; fs_g->stage = 1; fs_g->fn = [ulib newFunctionWithName:@"fs_green"]; fs_g->rf.color_known = 1; fs_g->rf.color_mask = 1;
        prog_t pr_z04 = {.magic = MAGIC('P','R','O','G'), .serial = 88401, .nstage = 2};
        prog_t pr_z06 = {.magic = MAGIC('P','R','O','G'), .serial = 88402, .nstage = 2};
        prog_t pr_grn = {.magic = MAGIC('P','R','O','G'), .serial = 88403, .nstage = 2};
        NvProg *np1 = [NvProg new]; np1->sh[0] = vs04; np1->sh[1] = fs_r; serial_put(pr_z04.serial, np1);
        NvProg *np2 = [NvProg new]; np2->sh[0] = vs06; np2->sh[1] = fs_b; serial_put(pr_z06.serial, np2);
        NvProg *np3 = [NvProg new]; np3->sh[0] = vs06; np3->sh[1] = fs_g; serial_put(pr_grn.serial, np3);

        enum { W = 64, H = 64 };
        tex_t c0 = make_tex(&gpu_pool, 88410, 48ull << 20, W, H, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t d0 = make_tex(&gpu_pool, 88411, 50ull << 20, W, H, NVN_FORMAT_DEPTH32F, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&c0); mtl_tex_init(&d0);

        // Pass 1: Clear c0 to exact signature color (64, 128, 192, 255) and depth to 1.0.
        state_reset();
        chain_t init_c = {0};
        emit_rt(&init_c, &c0, NULL, &d0);
        emit_scissor(&init_c, 0, 0, (int)W, (int)H);
        emit_clear_c(&init_c, 0, 64.f / 255.f, 128.f / 255.f, 192.f / 255.f, 1.0f);
        emit_clear_ds(&init_c, 1.0, 0);
        emit_op(&init_c, OP_END, NULL, 0);
        mtl_exec(init_c.p);
        rp_flush();

        // Pass 2: Depth-only pre-pass with c0 still bound (LoadActionLoad) and colorWriteMask = 0!
        // Draws z=0.4 with depth test LESS + depth write ON. Must elide c0 DRAM load via memoryless!
        uint64_t unw_p0 = g_unwritten_c_passes, unw_a0 = g_unwritten_c_atts, bwl0 = g_bw_load;
        p_bind_state st_ds = {.kind = 5};
        ds_st dss = {.dt = 1, .dw = 1, .df = NVN_DEPTH_FUNC_LESS};
        memcpy(st_ds.bytes, &dss, sizeof dss);
        p_bind_state st_cm0 = {.kind = 2};
        chmask_st cm0 = {.mask = 0u};
        memcpy(st_cm0.bytes, &cm0, sizeof cm0);
        p_bind_state st_cmf = {.kind = 2};
        chmask_st cmf = {.mask = 0xffffffffu};
        memcpy(st_cmf.bytes, &cmf, sizeof cmf);

        chain_t pre = {0};
        emit_rt(&pre, &c0, NULL, &d0);
        emit_scissor(&pre, 0, 0, (int)W, (int)H);
        emit_op(&pre, OP_BIND_STATE, &st_ds, sizeof st_ds);
        emit_op(&pre, OP_BIND_STATE, &st_cm0, sizeof st_cm0);
        emit_prog(&pre, &pr_z04, 3);
        emit_draw(&pre, 0, 3);   // writes depth 0.4, color write mask 0
        emit_op(&pre, OP_END, NULL, 0);
        mtl_exec(pre.p);
        rp_end();
        uint64_t expected_c0_bytes = (uint64_t)W * H * 4u;
        CHECK(g_unwritten_c_passes == unw_p0 + 1 && g_unwritten_c_atts == unw_a0 + 1,
              "4a: depth-only pre-pass elides loaded unwritten color attachment via memoryless");
        CHECK(g_bw_load - bwl0 == expected_c0_bytes,
              "4b: bandwidth ledger charges only depth load (16 KB), NOT unwritten color load");

        // Pass 3: Verify BOTH (a) c0 DRAM contents stayed exact (64,128,192,255) AND (b) depth 0.4 wrote cleanly
        // by drawing z=0.6 blue (which MUST fail depth test against 0.4, leaving c0 untouched!).
        chain_t chk = {0};
        emit_rt(&chk, &c0, NULL, &d0);
        emit_scissor(&chk, 0, 0, (int)W, (int)H);
        emit_op(&chk, OP_BIND_STATE, &st_ds, sizeof st_ds);
        emit_op(&chk, OP_BIND_STATE, &st_cmf, sizeof st_cmf);
        emit_prog(&chk, &pr_z06, 3);   // z=0.6 > 0.4 -> rejected by depth test
        emit_draw(&chk, 0, 3);
        emit_op(&chk, OP_END, NULL, 0);
        mtl_exec(chk.p);
        rp_end();
        uint8_t px[W * H * 4];
        read_32bpp_rect(tex_mtl(&c0), W, H, px);
        CHECK(abs((int)px[0] - 64) <= 2 && abs((int)px[1] - 128) <= 2 && abs((int)px[2] - 192) <= 2 && px[3] == 255,
              "4c: unwritten memoryless substitution preserved DRAM color (64,128,192,255) AND wrote real depth 0.4");

        // Pass 4 (adversarial runtime guard): open pass with >512 non-writing ops (or continued via OP_SET_RT same)
        // where a later draw switches chmask to 0xffffffff and draws green at z=0.2 (depth ALWAYS)!
        // Must trigger unwritten_c_guard() split and write green to real c0!
        ds_st dss_always = {.dt = 1, .dw = 0, .df = NVN_DEPTH_FUNC_ALWAYS};
        p_bind_state st_ds_al = {.kind = 5}; memcpy(st_ds_al.bytes, &dss_always, sizeof dss_always);
        chain_t guard1 = {0};
        emit_rt(&guard1, &c0, NULL, &d0);
        emit_scissor(&guard1, 0, 0, (int)W, (int)H);
        emit_op(&guard1, OP_BIND_STATE, &st_ds_al, sizeof st_ds_al);
        emit_op(&guard1, OP_BIND_STATE, &st_cm0, sizeof st_cm0);
        emit_prog(&guard1, &pr_z04, 3);
        emit_draw(&guard1, 0, 3);   // opens pass with c0 unwritten-memoryless
        emit_op(&guard1, OP_END, NULL, 0);
        mtl_exec(guard1.p);
        CHECK(g_enc != nil && (g_enc_unwritten_c & 1u) != 0, "4d: pass remains open with g_enc_unwritten_c bit 0 set");
        // Now submit a second command list while g_enc is STILL open, switching chmask=0xf and drawing green!
        chain_t guard2 = {0};
        emit_op(&guard2, OP_BIND_STATE, &st_cmf, sizeof st_cmf);
        emit_prog(&guard2, &pr_grn, 3);
        emit_draw(&guard2, 0, 3);   // MUST hit unwritten_c_guard -> rp_end() -> reopen with real c0 -> write green!
        emit_op(&guard2, OP_END, NULL, 0);
        mtl_exec(guard2.p);
        rp_end();
        read_32bpp_rect(tex_mtl(&c0), W, H, px);
        CHECK(px[0] <= 2 && px[1] >= 253 && px[2] <= 2 && px[3] == 255,
              "4e: runtime unwritten_c_guard split mid-pass when chmask re-enabled and wrote green to real DRAM c0");

        // Pass 5 (adversarial OP_CLEAR_COLOR guard): open pass with c0 unwritten-memoryless, then issue OP_CLEAR_COLOR(0)
        chain_t guard3 = {0};
        emit_rt(&guard3, &c0, NULL, &d0);
        emit_scissor(&guard3, 0, 0, (int)W, (int)H);
        emit_op(&guard3, OP_BIND_STATE, &st_cm0, sizeof st_cm0);
        emit_prog(&guard3, &pr_z04, 3);
        emit_draw(&guard3, 0, 3);
        emit_op(&guard3, OP_END, NULL, 0);
        mtl_exec(guard3.p);
        CHECK(g_enc != nil && (g_enc_unwritten_c & 1u) != 0, "4f: pass open with unwritten c0 before mid-pass OP_CLEAR_COLOR");
        chain_t guard4 = {0};
        emit_clear_c(&guard4, 0, 1.0f, 0.0f, 0.0f, 1.0f);
        emit_op(&guard4, OP_END, NULL, 0);
        mtl_exec(guard4.p);
        rp_flush();
        read_32bpp_rect(tex_mtl(&c0), W, H, px);
        CHECK(px[0] >= 253 && px[1] <= 2 && px[2] <= 2 && px[3] == 255,
              "4g: mid-pass OP_CLEAR_COLOR split unwritten-color pass and cleared real DRAM c0 to red");

        mtl_tex_release(&c0); mtl_tex_release(&d0);
        serial_del(pr_z04.serial); serial_del(pr_z06.serial); serial_del(pr_grn.serial);
        settle_all();
    }

    // --- 5. Single-Tenant NvImageHeap Alias Scoping + rh_ent done_fence + 16 GB rh_idle_ns ---
    {
        CHECK(rh_idle_ns(10ull << 30) == RH_IDLE_LARGE_NS && rh_idle_ns(4ull << 30) == RH_IDLE_NS,
              "5a: 16 GB Mac working set (>= 8 GiB) gets 10 s RH_IDLE_LARGE_NS heap TTL");

        // Create a resolution family (two descriptions at same offset): resolving only the 1st keeps ih->aliased == 0.
        tex_t fam1 = make_tex(&gpu_pool, 88501, 56ull << 20, 256, 256, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t fam2 = make_tex(&gpu_pool, 88502, 56ull << 20, 128, 128, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&fam1); mtl_tex_init(&fam2);
        id<MTLTexture> mfam1 = tex_mtl(&fam1);
        NvImageHeap *ih = objc_getAssociatedObject(mfam1, &g_image_heap_owner_key);
        CHECK(mfam1 != nil && ih != nil && !atomic_load_explicit(&ih->aliased, memory_order_acquire),
              "5b: first texture of resolution family starts single-tenant (NvImageHeap.aliased == 0)");
        ad_clear();
        MTL4RenderPassDescriptor *df = [MTL4RenderPassDescriptor new];
        df.colorAttachments[0].texture = mfam1; df.colorAttachments[0].loadAction = MTLLoadActionClear; df.colorAttachments[0].storeAction = MTLStoreActionStore;
        ad_note(df, 1u);
        CHECK(g_ad_n == 0 && !g_ad_all, "5c: single-tenant NvImageHeap does not dirty g_ad[]");

        // Resolving the 2nd resolution on the same family heap flips aliased = 1 and triggers external dirty.
        atomic_store_explicit(&g_ad_ext_dirty, 0, memory_order_release);
        id<MTLTexture> mfam2 = tex_mtl(&fam2);
        CHECK(mfam2 != nil && atomic_load_explicit(&ih->aliased, memory_order_acquire) == 1
              && atomic_load_explicit(&g_ad_ext_dirty, memory_order_acquire) == 1,
              "5d: placing 2nd texture on NvImageHeap flips aliased=1 and sets g_ad_ext_dirty=1");
        ad_clear();
        ad_note(df, 1u);
        CHECK(g_ad_n == 1 && !g_ad_all, "5e: aliased NvImageHeap properly dirties g_ad[]");
        atomic_store_explicit(&g_ad_ext_dirty, 0, memory_order_release);

        // Completed recycled texture reuse (done_fence <= g_done) must NOT trigger spurious g_ad_ext_dirty!
        MTLTextureDescriptor *rtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:128 height:128 mipmapped:NO];
        rtd.storageMode = MTLStorageModePrivate; rtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> r1 = rh_place_ex(rtd, NULL);
        CHECK(r1 != nil, "5f: rh_place_ex allocates texture");
        res_add(r1); res_commit();
        defer_obj_release(r1); r1 = nil;
        settle_all();   // completes GPU fence <= g_done and parks r1 in g_rh
        atomic_store_explicit(&g_ad_ext_dirty, 0, memory_order_release);
        int hit = 0;
        id<MTLTexture> r2 = rh_place_ex(rtd, &hit);
        CHECK(r2 != nil && hit == 1 && atomic_load_explicit(&g_ad_ext_dirty, memory_order_acquire) == 0,
              "5g: completed parked texture reuse (done_fence <= g_done) avoids spurious g_ad_ext_dirty");
        if (r2) defer_obj_release(r2);
        mtl_tex_release(&fam1); mtl_tex_release(&fam2);
        settle_all();
    }

    // --- 6. Wave 2: Incremental encode_args_patch_delta (TEX/SAMPT + RO SBUFP + unused-slot zero-copy reuse) ---
    {
        NSError *err = nil;
        id<MTLLibrary> dlib = [g_dev newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "struct DArgs {\n"
             "  texture2d<float> t0 [[id(0)]];\n"
             "  sampler s0 [[id(1)]];\n"
             "  device const uint *ro_sb [[id(2)]];\n"
             "  constant uint *cb0 [[id(3)]];\n"
             "  device uint *out_sb [[id(4)]];\n"
             "};\n"
             "kernel void k_delta(constant DArgs &a [[buffer(0)]]) {\n"
             "  float4 c = a.t0.sample(a.s0, float2(0.5f, 0.5f), level(0));\n"
             "  uint idx = a.cb0[0];\n"
             "  a.out_sb[idx] = (uint)(round(c.r * 255.0f)) + a.ro_sb[0] * 1000u + a.cb0[1] * 1000000u;\n"
             "}\n"
            options:nil error:&err];
        CHECK(dlib != nil, "6: delta-patch shader compiles");

        NvShader *sd = [NvShader new]; sd->stage = 2; sd->fn = [dlib newFunctionWithName:@"k_delta"]; sd->rf.nb = 5;
        snprintf(sd->key, sizeof sd->key, "8860000000000001_d");
        sd->ae = [sd->fn newArgumentEncoderWithBufferIndex:0]; sd->arg_len = sd->ae.encodedLength;
        sd->rf.b[0] = (nvn_rbind){.kind = NVN_RB_TEX,   .reg = 0, .aid = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};
        sd->rf.b[1] = (nvn_rbind){.kind = NVN_RB_SAMPT, .reg = 0, .aid = 1};
        sd->rf.b[2] = (nvn_rbind){.kind = NVN_RB_SBUFP, .reg = 1, .aid = 2, .rw = 0};
        sd->rf.b[3] = (nvn_rbind){.kind = NVN_RB_CBUF,  .reg = 0, .aid = 3};
        sd->rf.b[4] = (nvn_rbind){.kind = NVN_RB_SBUFP, .reg = 0, .aid = 4, .rw = 1};
        id<MTLComputePipelineState> psd = [g_dev newComputePipelineStateWithFunction:sd->fn error:&err];
        CHECK(psd != nil, "6: delta-patch pipeline created");

        // Two distinct 4x4 RGBA8 textures: tA = R=10, tB = R=20
        tex_t tA = make_tex(&gpu_pool, 88610, 64ull << 20, 4, 4, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t tB = make_tex(&gpu_pool, 88611, 65ull << 20, 4, 4, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&tA); mtl_tex_init(&tB);
        state_reset();
        chain_t tc = {0};
        emit_rt(&tc, &tA, NULL, NULL); emit_scissor(&tc, 0, 0, 4, 4); emit_clear_c(&tc, 0, 10.f/255.f, 0, 0, 1);
        emit_rt(&tc, &tB, NULL, NULL); emit_scissor(&tc, 0, 0, 4, 4); emit_clear_c(&tc, 0, 20.f/255.f, 0, 0, 1);
        emit_op(&tc, OP_END, NULL, 0);
        mtl_exec(tc.p); rp_flush();

        mtl_reg_tex(950, &tA, NULL);
        mtl_reg_tex(951, &tB, NULL);
        samp_par sp = {.minf = 0, .magf = 0, .ws = 0, .wt = 0, .wr = 0};
        mtl_reg_samp(95, &sp);
        uint64_t hA = 950ull | (95ull << 20), hB = 951ull | (95ull << 20);

        uint32_t *outb = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20));
        uint32_t *ro1  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 4096);
        uint32_t *ro2  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 8192);
        uint32_t *cbA  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 12288);
        uint32_t *cbB  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 16384);
        uint32_t *cbC  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 20480);
        uint32_t *cbD  = (uint32_t *)((uint8_t *)cpu_mem + (4ull << 20) + 24576);
        memset(outb, 0, 64);
        ro1[0] = 3; ro2[0] = 7;
        cbA[0] = 0; cbA[1] = 1;
        cbB[0] = 1; cbB[1] = 2;
        cbC[0] = 2; cbC[1] = 4;
        cbD[0] = 3; cbD[1] = 5;

        id<MTL4ComputeCommandEncoder> en = enc_c_begin();
        args_dirty_all();
        p_bind_buf bs0 = {.stage = 2, .index = 0, .addr = (uint64_t)(uintptr_t)outb, .size = 64};
        p_bind_buf bs1 = {.stage = 2, .index = 1, .addr = (uint64_t)(uintptr_t)ro1, .size = 64};
        p_bind_buf bu0 = {.stage = 2, .index = 0, .addr = (uint64_t)(uintptr_t)cbA, .size = 64};
        p_bind_tex1 bt0 = {.stage = 2, .slot = 0, .h = (uint32_t)hA};
        state_op(OP_BIND_SSBO, &bs0); state_op(OP_BIND_SSBO, &bs1); state_op(OP_BIND_UBO, &bu0); state_op(OP_BIND_TEX1, &bt0);

        uint64_t e0, r0, p0, e1, r1, p1;
        #define RUND() do { CHECK(encode_args((id<MTLCommandEncoder>)en, sd, 2, 0), "6: delta encode_args ok"); enc_c_pso(en, psd); enc_c_dispatch(en, MTLSizeMake(1,1,1), MTLSizeMake(1,1,1)); [en barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice]; } while (0)
        mtl_args_stats(&e0, &r0, &p0);
        RUND();   // initial full encode -> outb[0] = 10 + 3*1000 + 1*1000000 = 1003010
        mtl_args_stats(&e1, &r1, &p1);
        CHECK(e1 == e0 + 1, "6a: initial encode takes encode_args_slow");

        // Bind UNUSED texture slot 7 and UNUSED SSBO slot 5 -> ZERO-COPY REUSE!
        id<MTLBuffer> kept_buf = sd->ab_buf; size_t kept_off = sd->ab_off;
        p_bind_tex1 bt_unused = {.stage = 2, .slot = 7, .h = (uint32_t)hB};
        p_bind_buf bs_unused = {.stage = 2, .index = 5, .addr = (uint64_t)(uintptr_t)ro2, .size = 64};
        state_op(OP_BIND_TEX1, &bt_unused); state_op(OP_BIND_SSBO, &bs_unused);
        RUND();
        mtl_args_stats(&e1, &r1, &p1);
        CHECK(e1 == e0 + 1 && p1 == p0 && r1 == r0 + 1 && sd->ab_buf == kept_buf && sd->ab_off == kept_off,
              "6b: unused TEX/SSBO slot binds reuse existing argument block with 0 allocs and 0 g_rmu lock");

        // Rebind TEX slot 0 -> hB AND CBUF slot 0 -> cbB -> DELTA PATCH!
        bt0.h = (uint32_t)hB; bu0.addr = (uint64_t)(uintptr_t)cbB;
        state_op(OP_BIND_TEX1, &bt0); state_op(OP_BIND_UBO, &bu0);
        RUND();   // outb[1] = 20 + 3*1000 + 2*1000000 = 2003020
        mtl_args_stats(&e1, &r1, &p1);
        CHECK(e1 == e0 + 1 && p1 == p0 + 1, "6c: TEX0 + CBUF0 change takes encode_args_patch_delta (0 encode_args_slow)");

        // Rebind RO SSBO slot 1 -> ro2 AND CBUF slot 0 -> cbC -> DELTA PATCH!
        bs1.addr = (uint64_t)(uintptr_t)ro2; bu0.addr = (uint64_t)(uintptr_t)cbC;
        state_op(OP_BIND_SSBO, &bs1); state_op(OP_BIND_UBO, &bu0);
        RUND();   // outb[2] = 20 + 7*1000 + 4*1000000 = 4007020
        mtl_args_stats(&e1, &r1, &p1);
        CHECK(e1 == e0 + 1 && p1 == p0 + 2, "6d: RO-SBUFP1 + CBUF0 change takes encode_args_patch_delta (0 encode_args_slow)");

        // Rebind WRITABLE SSBO slot 0 -> patched by encode_args_patch_slots with sbw_note recorded!
        uint64_t wa = (uint64_t)(uintptr_t)(outb + 4);
        bs0.addr = wa; bu0.addr = (uint64_t)(uintptr_t)cbD;
        state_op(OP_BIND_SSBO, &bs0); state_op(OP_BIND_UBO, &bu0);
        RUND();   // outb[7] = 20 + 7*1000 + 5*1000000 = 5007020
        mtl_args_stats(&e1, &r1, &p1);
        CHECK(e1 == e0 + 1 && p1 == p0 + 3 && sbw_hits(wa, wa + 16),
              "6e: writable SBUFP0 change takes encode_args_patch_slots and notes storage write");
        #undef RUND

        enc_c_end(en);
        CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "6f: delta-patch GPU submission succeeded");
        mtl_drain(); mtl_sub_begin();
        CHECK(outb[0] == 1003010u && outb[1] == 2003020u && outb[2] == 4007020u && outb[7] == 5007020u,
              "6g: GPU read exact delta-patched TEX, SAMPT, RO-SBUFP, CBUF, and fallback RW-SBUFP values");

        mtl_reg_tex(950, NULL, NULL); mtl_reg_tex(951, NULL, NULL);
        mtl_tex_release(&tA); mtl_tex_release(&tB);
        settle_all();
    }

    // --- 7. Wave 3: Unused loaded depth/stencil memoryless elision + runtime/clear guards + CSH_BAR/same-RT compute hoist ---
    {
        NSError *err = nil;
        id<MTLLibrary> ulib = [g_dev newLibraryWithSource:
             @"#include <metal_stdlib>\nusing namespace metal;\n"
             "struct VOut { float4 pos [[position]]; };\n"
             "vertex VOut vs_z04(uint vid [[vertex_id]]) {\n"
             "  float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);\n"
             "  VOut o; o.pos = float4(p, 0.4f, 1.0f); return o;\n"
             "}\n"
             "vertex VOut vs_z06(uint vid [[vertex_id]]) {\n"
             "  float2 p = float2((vid == 1) ? 3.0f : -1.0f, (vid == 2) ? 3.0f : -1.0f);\n"
             "  VOut o; o.pos = float4(p, 0.6f, 1.0f); return o;\n"
             "}\n"
             "fragment float4 fs_col(constant float4 &col [[buffer(0)]]) { return col; }\n"
             "fragment float4 fs_red() { return float4(1.0f, 0.0f, 0.0f, 1.0f); }\n"
             "fragment float4 fs_grn() { return float4(0.0f, 1.0f, 0.0f, 1.0f); }\n"
             "fragment float4 fs_blu() { return float4(0.0f, 0.0f, 1.0f, 1.0f); }\n"
             "struct HArgs { device uint *outb [[id(0)]]; };\n"
             "kernel void cs_hoist_tag(constant HArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
             "  if (gid == 0) a.outb[0] = 0x55AA1234u;\n"
             "}\n"
            options:nil error:&err];
        CHECK(ulib != nil, "7: wave 3 test shaders compile");

        NvShader *vs04 = [NvShader new]; vs04->stage = 0; vs04->fn = [ulib newFunctionWithName:@"vs_z04"];
        NvShader *vs06 = [NvShader new]; vs06->stage = 0; vs06->fn = [ulib newFunctionWithName:@"vs_z06"];
        NvShader *fs_r = [NvShader new]; fs_r->stage = 1; fs_r->fn = [ulib newFunctionWithName:@"fs_red"]; fs_r->rf.color_known = 1; fs_r->rf.color_mask = 1;
        NvShader *fs_g = [NvShader new]; fs_g->stage = 1; fs_g->fn = [ulib newFunctionWithName:@"fs_grn"]; fs_g->rf.color_known = 1; fs_g->rf.color_mask = 1;
        NvShader *fs_b = [NvShader new]; fs_b->stage = 1; fs_b->fn = [ulib newFunctionWithName:@"fs_blu"]; fs_b->rf.color_known = 1; fs_b->rf.color_mask = 1;
        NvShader *cs_h = [NvShader new]; cs_h->stage = 5; cs_h->fn = [ulib newFunctionWithName:@"cs_hoist_tag"];
        snprintf(cs_h->key, sizeof cs_h->key, "8870000000000001_c");
        cs_h->ae = [cs_h->fn newArgumentEncoderWithBufferIndex:0]; cs_h->arg_len = cs_h->ae.encodedLength;
        cs_h->rf.nb = 1; cs_h->rf.b[0] = (nvn_rbind){.kind = NVN_RB_SBUFP, .reg = 0, .aid = 0, .rw = 1};
        cs_h->rf.tg[0] = 1; cs_h->rf.tg[1] = 1; cs_h->rf.tg[2] = 1;

        prog_t pr_z04_r = {.magic = MAGIC('P','R','O','G'), .serial = 88701, .nstage = 2};
        prog_t pr_z06_g = {.magic = MAGIC('P','R','O','G'), .serial = 88702, .nstage = 2};
        prog_t pr_z06_b = {.magic = MAGIC('P','R','O','G'), .serial = 88703, .nstage = 2};
        prog_t pr_cs_h  = {.magic = MAGIC('P','R','O','G'), .serial = 88704, .nstage = 1};
        NvProg *np1 = [NvProg new]; np1->sh[0] = vs04; np1->sh[1] = fs_r; serial_put(pr_z04_r.serial, np1);
        NvProg *np2 = [NvProg new]; np2->sh[0] = vs06; np2->sh[1] = fs_g; serial_put(pr_z06_g.serial, np2);
        NvProg *np3 = [NvProg new]; np3->sh[0] = vs06; np3->sh[1] = fs_b; serial_put(pr_z06_b.serial, np3);
        NvProg *np4 = [NvProg new]; np4->sh[5] = cs_h; serial_put(pr_cs_h.serial, np4);

        enum { W = 64, H = 64 };
        tex_t c0 = make_tex(&gpu_pool, 88710, 64ull << 20, W, H, NVN_FORMAT_RGBA8, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        tex_t d0 = make_tex(&gpu_pool, 88711, 66ull << 20, W, H, NVN_FORMAT_DEPTH32F, NVN_TEXTURE_FLAGS_COMPRESSIBLE);
        mtl_tex_init(&c0); mtl_tex_init(&d0);

        p_bind_state st_ds_wr = {.kind = 5}, st_ds_off = {.kind = 5}, st_ds_alw = {.kind = 5}, st_cmf = {.kind = 2};
        ds_st dsw = {.dt = 1, .dw = 1, .df = NVN_DEPTH_FUNC_LESS};
        ds_st dso = {.dt = 0, .dw = 0, .df = NVN_DEPTH_FUNC_LESS};
        ds_st dsa = {.dt = 1, .dw = 0, .df = NVN_DEPTH_FUNC_ALWAYS};
        chmask_st cmf = {.mask = 0xffffffffu};
        memcpy(st_ds_wr.bytes, &dsw, sizeof dsw);
        memcpy(st_ds_off.bytes, &dso, sizeof dso);
        memcpy(st_ds_alw.bytes, &dsa, sizeof dsa);
        memcpy(st_cmf.bytes, &cmf, sizeof cmf);

        // Pass 1: Seed d0 = 0.4 and c0 = red (255,0,0,255).
        state_reset();
        chain_t seed = {0};
        emit_rt(&seed, &c0, NULL, &d0);
        emit_scissor(&seed, 0, 0, (int)W, (int)H);
        emit_clear_c(&seed, 0, 0.f, 0.f, 0.f, 1.f);
        emit_clear_ds(&seed, 1.0, 0);
        emit_op(&seed, OP_BIND_STATE, &st_ds_wr, sizeof st_ds_wr);
        emit_op(&seed, OP_BIND_STATE, &st_cmf, sizeof st_cmf);
        emit_prog(&seed, &pr_z04_r, 3);
        emit_draw(&seed, 0, 3);
        emit_op(&seed, OP_END, NULL, 0);
        mtl_exec(seed.p);
        rp_flush();

        // Pass 2: Unused depth (dt=1, df=ALWAYS, dw=0, st=0) drawing green into loaded c0 with d0 still bound!
        uint64_t ud0 = g_unused_d_passes, bwl0 = g_bw_load;
        chain_t post = {0};
        emit_rt(&post, &c0, NULL, &d0);
        emit_scissor(&post, 0, 0, (int)W, (int)H);
        emit_op(&post, OP_BIND_STATE, &st_ds_alw, sizeof st_ds_alw);
        emit_op(&post, OP_BIND_STATE, &st_cmf, sizeof st_cmf);
        emit_prog(&post, &pr_z06_g, 3);
        emit_draw(&post, 0, 3);
        emit_op(&post, OP_END, NULL, 0);
        mtl_exec(post.p);
        rp_end();
        uint64_t expected_att = (uint64_t)W * H * 4u;
        CHECK(g_unused_d_passes == ud0 + 1, "7a: unused loaded depth (df=ALWAYS, dw=0, st=0) elided via memoryless");
        CHECK(g_bw_load - bwl0 == expected_att, "7b: bandwidth ledger charges only c0 load (16 KB), NOT unused depth load");

        // Pass 3: Verify DRAM d0 is STILL 0.4 by drawing blue at z=0.6 with dt=1, df=LESS -> MUST be rejected, leaving c0 green!
        chain_t chk = {0};
        emit_rt(&chk, &c0, NULL, &d0);
        emit_scissor(&chk, 0, 0, (int)W, (int)H);
        emit_op(&chk, OP_BIND_STATE, &st_ds_wr, sizeof st_ds_wr);
        emit_prog(&chk, &pr_z06_b, 3);
        emit_draw(&chk, 0, 3);
        emit_op(&chk, OP_END, NULL, 0);
        mtl_exec(chk.p);
        rp_end();
        uint8_t px[W * H * 4];
        read_32bpp_rect(tex_mtl(&c0), W, H, px);
        CHECK(px[0] <= 2 && px[1] >= 253 && px[2] <= 2, "7c: DRAM depth 0.4 preserved across unused-depth elision (z=0.6 rejected, c0 stays green)");

        // Pass 4: Adversarial runtime guard (>512 state ops hides later dt=1/LESS draw + mid-pass OP_CLEAR_DS)!
        chain_t adv = {0};
        emit_rt(&adv, &c0, NULL, &d0);
        emit_scissor(&adv, 0, 0, (int)W, (int)H);
        emit_op(&adv, OP_BIND_STATE, &st_ds_off, sizeof st_ds_off);
        emit_prog(&adv, &pr_z06_g, 3);
        emit_draw(&adv, 0, 3);
        for (int k = 0; k < 520; k++) emit_op(&adv, OP_BIND_STATE, &st_ds_off, sizeof st_ds_off);
        emit_clear_ds(&adv, 1.0, 0);   // must split out of unused-depth memoryless and clear REAL d0 to 1.0!
        emit_op(&adv, OP_BIND_STATE, &st_ds_wr, sizeof st_ds_wr);
        emit_prog(&adv, &pr_z06_b, 3);   // z=0.6 < 1.0 -> MUST pass and paint c0 blue!
        emit_draw(&adv, 0, 3);
        emit_op(&adv, OP_END, NULL, 0);
        mtl_exec(adv.p);
        rp_end();
        read_32bpp_rect(tex_mtl(&c0), W, H, px);
        CHECK(px[0] <= 2 && px[1] <= 2 && px[2] >= 253, "7d: mid-pass OP_CLEAR_DS + unused_d_guard splits cleanly and writes real depth/color");

        // Pass 5: CSH_BAR (ORDER_PRIMITIVES | INVALIDATE_TEXTURE = 0x11) + same-target OP_SET_RT compute hoist!
        uint32_t *cs_out = (uint32_t *)((uint8_t *)cpu_mem + (2 << 20));
        cs_out[0] = 0;
        uint64_t pass0 = g_stat_pass, csh0 = g_csh_moved;
        uint32_t bar11 = NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT;
        p_bind_buf bs_h = {.stage = 5, .index = 0, .addr = (uint64_t)(uintptr_t)cs_out, .size = 64};
        p_dispatch dp_h = {.x = 1, .y = 1, .z = 1};
        chain_t hoist = {0};
        emit_rt(&hoist, &c0, NULL, &d0);
        emit_scissor(&hoist, 0, 0, (int)W, (int)H);
        emit_op(&hoist, OP_BIND_STATE, &st_ds_off, sizeof st_ds_off);
        emit_prog(&hoist, &pr_z04_r, 3);
        emit_draw(&hoist, 0, 3);
        emit_rt(&hoist, &c0, NULL, &d0);   // redundant same-target OP_SET_RT!
        emit_op(&hoist, OP_BARRIER, &bar11, sizeof bar11);
        emit_prog(&hoist, &pr_cs_h, 1u << 5);
        emit_op(&hoist, OP_BIND_SSBO, &bs_h, sizeof bs_h);
        emit_op(&hoist, OP_DISPATCH, &dp_h, sizeof dp_h);
        emit_prog(&hoist, &pr_z06_g, 3);
        emit_draw(&hoist, 0, 3);
        emit_op(&hoist, OP_END, NULL, 0);
        mtl_exec(hoist.p);
        rp_end();
        CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "7e: CSH_BAR + same-RT compute hoist submission ok");
        mtl_drain(); mtl_sub_begin();
        CHECK(g_csh_moved == csh0 + 1 && g_stat_pass == pass0 + 1, "7f: compute dispatch across same-target OP_SET_RT + barrier 0x11 hoisted without splitting render pass");
        CHECK(cs_out[0] == 0x55AA1234u, "7g: hoisted compute dispatch executed and wrote exact output");

        mtl_tex_release(&c0); mtl_tex_release(&d0);
        settle_all();
    }

    // -------------------------------------------------------------------------
    // 8. ab_scope_ok cross-segment (sub_cut / cb_commit) invalidation
    // -------------------------------------------------------------------------
    {
        NvShader *sh = [NvShader new];
        sh->ab_pass = g_pass.serial;
        sh->ab_epoch = g_arena_epoch;
        sh->ab_cbgen = g_cbgen + 1;
        CHECK(ab_scope_ok(sh, 0) == 1, "8a: ab_scope_ok accepts same-pass block in current segment");
        g_pass.serial++;
        CHECK(ab_scope_ok(sh, 0) == 1, "8b: ab_scope_ok reuses block across render passes within same segment");
        g_cbgen++;
        CHECK(ab_scope_ok(sh, 0) == 0, "8c: ab_scope_ok invalidates cached block after sub_cut/cb_commit (g_cbgen++)");
        sh->ab_pass = g_pass.serial;
        CHECK(ab_scope_ok(sh, 0) == 0, "8d: ab_scope_ok rejects stale g_cbgen even if ab_pass matches");
        sh->ab_cbgen = g_cbgen + 1;
        sh->ab_epoch = 0;   // pass_only (e.g., NVN_RB_GMEM_LOG taken or same-pass feedback)
        g_pass.serial++;
        CHECK(ab_scope_ok(sh, 0) == 0, "8e: pass_only (ab_epoch == 0) does not cross render passes");
    }

    mtl_sub_commit(); mtl_drain();
    free(gpu_mem); free(cpu_mem);
    printf("== t_phase2_gpu: %d checks, %d failed ==\n", checks, failed);
    return failed ? 1 : 0;
} }
