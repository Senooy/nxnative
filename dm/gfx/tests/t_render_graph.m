// Submission Render Graph Metal 4 GPU Regression, Adversarial & Benchmark Suite (Chantier 2).
// Exercises every global optimization pass on real Apple Silicon Metal 4 hardware under MTL_DEBUG_LAYER=1:
//   RG-1: Unbounded TBDR dead-store & memoryless (> 1200 ops between write and clear, past legacy 1024-op cap)
//   RG-2: Fullscreen first-draw overwrite (NVN_RG_LOAD_OVERWRITE) killing prior pass store + adversarial self-sample & live-read checks
//   RG-3: Extended mixed compute + offscreen pass sandwich hoisting (> 128 P1 draws, > 64 Q draws) + adversarial WAR rejection
//   RG-4: Exact MTL4VisibilityOptionResourceAlias narrowing on non-relaxed barriers + adversarial aliased placement-heap hazard
//   RG-5: fb_pool_depth read-only tail copy elision (Prong A) & 16px tile-aligned dirty-rect partial copy (Prong B)
//   --bench: Calibrated game-scale multi-pass benchmark comparing DM_NVN_RG=1 vs DM_NVN_RG=0
// As in t_perf_order, include the queue so the fence test exercises the
// actual worker lookahead on a deterministic list of queued commands.
#define nvn_game_fps nvn_game_fps_mtl_default
#include "../nvn/nvn_mtl.m"
#undef nvn_game_fps
#define g_ft g_ft_hle
#include "../nvn/hle_nvn.c"
#undef g_ft
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }

static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__); } } while (0)

typedef struct { uint8_t *p; size_t n, cap; } dchain_t;
static void dc_init(dchain_t *c, size_t cap) { c->p = malloc(cap); if (!c->p) abort(); c->n = 0; c->cap = cap; }
static void dc_reset(dchain_t *c) { c->n = 0; }
static void dc_free(dchain_t *c) { free(c->p); c->p = NULL; c->n = c->cap = 0; }
static void emit_op(dchain_t *c, uint32_t op, const void *payload, size_t len) {
    size_t sz = (sizeof(op_hdr) + len + 7u) & ~7ull;
    if (c->n + sz > c->cap) {
        size_t nc = c->cap * 2;
        while (nc < c->n + sz) nc *= 2;
        c->p = realloc(c->p, nc);
        if (!c->p) abort();
        c->cap = nc;
    }
    op_hdr h = {op, (uint32_t)sz};
    memcpy(c->p + c->n, &h, sizeof h);
    if (len) memcpy(c->p + c->n + sizeof h, payload, len);
    if (sz > sizeof h + len) memset(c->p + c->n + sizeof h + len, 0, sz - sizeof h - len);
    c->n += sz;
}
static void emit_rt(dchain_t *c, const tex_t *c0, const tex_t *c1, const tex_t *d) {
    p_set_rt r = {.n = c1 ? 2 : (c0 ? 1 : 0)};
    r.color[0] = c0; r.color[1] = c1; r.depth = d;
    emit_op(c, OP_SET_RT, &r, sizeof r);
}
static void emit_clear_c(dchain_t *c, int idx, float r, float g, float b, float a) {
    p_clear_color cc = {.index = idx, .mask = 0xf, .rgba = {r, g, b, a}};
    emit_op(c, OP_CLEAR_COLOR, &cc, sizeof cc);
}
static void emit_clear_ds(dchain_t *c, float depth, uint32_t stencil) {
    p_clear_ds ds = {.depth = depth, .depth_mask = 1, .stencil = (int32_t)stencil, .stencil_mask = 0xff};
    emit_op(c, OP_CLEAR_DS, &ds, sizeof ds);
}
static void emit_prog(dchain_t *c, const prog_t *p, uint32_t stages) {
    p_bind_program bp = {p, (int32_t)stages};
    emit_op(c, OP_BIND_PROGRAM, &bp, sizeof bp);
}
static void emit_draw(dchain_t *c, int first, int count) {
    p_draw d = {.prim = NVN_DRAW_PRIMITIVE_TRIANGLES, .first = first, .count = count, .instances = 1};
    emit_op(c, OP_DRAW, &d, sizeof d);
}
static void emit_dispatch(dchain_t *c, int x, int y, int z) {
    p_dispatch dp = {.x = x, .y = y, .z = z};
    emit_op(c, OP_DISPATCH, &dp, sizeof dp);
}
static void emit_barrier(dchain_t *c, uint32_t bits) {
    emit_op(c, OP_BARRIER, &bits, sizeof bits);
}
static void emit_scissor(dchain_t *c, int x, int y, int w, int h) {
    p_scissor sc = {.x = x, .y = y, .w = w, .h = h};
    emit_op(c, OP_SCISSOR, &sc, sizeof sc);
}
static void emit_vp(dchain_t *c, float w, float h) {
    p_viewports vp = {.first = 0, .n = 1};
    vp.v[0][0] = 0; vp.v[0][1] = 0; vp.v[0][2] = w; vp.v[0][3] = h; vp.v[0][4] = 0; vp.v[0][5] = 1;
    emit_op(c, OP_VIEWPORTS, &vp, sizeof vp);
}
static void emit_tex1(dchain_t *c, int stage, int slot, uint64_t h) {
    p_bind_tex1 bt = {stage, slot, h};
    emit_op(c, OP_BIND_TEX1, &bt, sizeof bt);
}
static void emit_ubo(dchain_t *c, int stage, int slot, uint64_t addr, uint64_t size) {
    p_bind_buf b = {stage, slot, addr, size};
    emit_op(c, OP_BIND_UBO, &b, sizeof b);
}
static void emit_ssbo(dchain_t *c, int stage, int slot, uint64_t addr, uint64_t size) {
    p_bind_buf b = {stage, slot, addr, size};
    emit_op(c, OP_BIND_SSBO, &b, sizeof b);
}
static void emit_ds(dchain_t *c, int dt, int dw, int df) {
    ds_st ds = {0};
    ds.dt = (uint8_t)dt; ds.dw = (uint8_t)dw; ds.df = (uint8_t)df;
    p_bind_state bs = {.kind = 5};
    memcpy(bs.bytes, &ds, sizeof ds);
    emit_op(c, OP_BIND_STATE, &bs, sizeof bs);
}
static void emit_chmask(dchain_t *c, uint32_t mask) {
    chmask_st cm = {.mask = mask};
    p_bind_state bs = {.kind = 2};
    memcpy(bs.bytes, &cm, sizeof cm);
    emit_op(c, OP_BIND_STATE, &bs, sizeof bs);
}
static void emit_end(dchain_t *c) {
    emit_op(c, OP_END, NULL, 0);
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

static void submit_and_wait(const dchain_t *c) {
    mtl_sub_begin();
    mtl_exec(c->p);
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "submission completes cleanly without GPU errors");
}

static void read_rgba8(id<MTLTexture> t, unsigned w, unsigned h, uint8_t *out) {
    size_t bpr = ((size_t)w * 4u + 255u) & ~255ull;
    id<MTLBuffer> b = [g_dev newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
    res_add(b); res_commit();
    mtl_sub_begin();
    enc_b_copy_texture_buffer(blit(), t, 0, 0, MTLOriginMake(0, 0, 0), MTLSizeMake(w, h, 1), b, 0, bpr, bpr * h);
    CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "readback completes cleanly");
    const uint8_t *p = b.contents;
    for (unsigned y = 0; y < h; y++) memcpy(out + (size_t)y * w * 4u, p + (size_t)y * bpr, (size_t)w * 4u);
    res_remove(b);
}

static int px_eq(const uint8_t *img, unsigned w, unsigned x, unsigned y, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    const uint8_t *p = img + ((size_t)y * w + x) * 4u;
    return abs((int)p[0] - r) <= 2 && abs((int)p[1] - g) <= 2 && abs((int)p[2] - b) <= 2 && abs((int)p[3] - a) <= 2;
}

static const char *const kMsl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 v_full(uint n [[vertex_id]]) {\n"
    "    float2 p[3] = {float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)};\n"
    "    return float4(p[n], 0.5, 1.0);\n"
    "}\n"
    "vertex float4 v_z25(uint n [[vertex_id]]) {\n"
    "    float2 p[3] = {float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)};\n"
    "    return float4(p[n], 0.25, 1.0);\n"
    "}\n"
    "vertex float4 v_z75(uint n [[vertex_id]]) {\n"
    "    float2 p[3] = {float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0)};\n"
    "    return float4(p[n], 0.75, 1.0);\n"
    "}\n"
    "fragment float4 f_red()   { return float4(1, 0, 0, 1); }\n"
    "fragment float4 f_green() { return float4(0, 1, 0, 1); }\n"
    "fragment float4 f_blue()  { return float4(0, 0, 1, 1); }\n"
    "struct UboColor { constant float4 *c [[id(0)]]; };\n"
    "fragment float4 f_ubo(constant UboColor &a [[buffer(0)]]) { return a.c[0]; }\n"
    "struct TexSlot0 { texture2d<float> t [[id(0)]]; };\n"
    "struct VColor { float4 pos [[position]]; float4 color; };\n"
    "vertex VColor v_read(uint n [[vertex_id]], constant TexSlot0 &a [[buffer(0)]]) {\n"
    "    float2 p[3] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};\n"
    "    return {float4(p[n], 0.5, 1.0), a.t.read(uint2(0))};\n"
    "}\n"
    "fragment float4 f_vcolor(VColor in [[stage_in]]) { return in.color; }\n"
    "fragment float4 f_sample_yellow(constant TexSlot0 &a [[buffer(0)]], float4 pos [[position]]) {\n"
    "    float4 v = a.t.read(uint2(pos.xy));\n"
    "    return float4(v.r, 1.0, 0.0, 1.0);\n"
    "}\n"
    "fragment float4 f_sample_copy(constant TexSlot0 &a [[buffer(0)]], float4 pos [[position]]) {\n"
    "    return a.t.read(uint2(pos.xy));\n"
    "}\n"
    "struct PoolTable { uint n; uint pad; ulong seen_ptr; texture2d<float> t[1]; };\n"
    "struct PoolDepthArgs {\n"
    "    constant uint4 *u [[id(0)]];\n"
    "    constant PoolTable *pool [[id(1)]];\n"
    "};\n"
    "fragment float4 f_pool_depth(constant PoolDepthArgs &a [[buffer(0)]], float4 pos [[position]]) {\n"
    "    uint tid = a.u[0].x;\n"
    "    float d = a.pool->t[tid].read(uint2(pos.xy)).x;\n"
    "    return float4(d, 0.0, 1.0 - d, 1.0);\n"
    "}\n"
    "struct CsWrite { device uint *dst [[id(0)]]; };\n"
    "kernel void c_write_magic(constant CsWrite &a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0) a.dst[0] = 0x12345678u;\n"
    "}\n"
    "struct CsWriteColor { device float4 *dst [[id(0)]]; };\n"
    "kernel void c_write_green(constant CsWriteColor &a [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0) a.dst[0] = float4(0.0, 1.0, 0.0, 1.0);\n"
    "}\n";

static NvShader *mk_sh(id<MTLLibrary> lib, NSString *name, int stage, const char *key) {
    NvShader *s = [NvShader new];
    s->stage = stage;
    s->fn = [lib newFunctionWithName:name];
    if (!s->fn) { fprintf(stderr, "missing shader %s\n", name.UTF8String); abort(); }
    snprintf(s->key, sizeof s->key, "%s", key);
    if (stage == 1) { s->rf.color_known = 1; s->rf.color_mask = 1; }
    if (stage == 5) { s->rf.tg[0] = 1; s->rf.tg[1] = 1; s->rf.tg[2] = 1; }
    return s;
}

static void reg_prog(prog_t *pg, uint64_t serial, NvShader *vs, NvShader *fs, NvShader *cs) {
    memset(pg, 0, sizeof *pg);
    pg->serial = serial;
    NvProg *pr = [NvProg new];
    pr->sh[0] = vs; pr->sh[1] = fs; pr->sh[5] = cs;
    if (vs) pr->stages |= 1u;
    if (fs) pr->stages |= 2u;
    if (cs) pr->stages |= (1u << 5);
    serial_put(serial, pr);
}

int main(int argc, char **argv) { @autoreleasepool {
    int bench_mode = (argc > 1 && !strcmp(argv[1], "--bench"));
    setenv("DM_NVN_MEMORYLESS", "1", 0);
    setenv("DM_NVN_BARRIER", "game", 0);
    mtl_init();
    if (!g_dev) { fprintf(stderr, "FAIL: no Metal device\n"); return 1; }

    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(kMsl) options:nil error:&err];
    if (!lib) { fprintf(stderr, "FAIL: MSL compile: %s\n", err.description.UTF8String); return 1; }

    // Allocate GPU-only (CPU_NO_ACCESS) and CPU-visible memory pools.
    void *gpu_mem = NULL, *cpu_mem = NULL;
    if (posix_memalign(&gpu_mem, 16384, 128ull << 20)) abort();
    if (posix_memalign(&cpu_mem, 16384, 16ull << 20)) abort();
    memset(gpu_mem, 0, 128ull << 20);
    memset(cpu_mem, 0, 16ull << 20);

    pool_t gpu_pool = {.magic = MAGIC('P', 'O', 'O', 'L'), .mem = gpu_mem, .size = 128ull << 20, .flags = NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED};
    pool_t cpu_pool = {.magic = MAGIC('P', 'O', 'O', 'L'), .mem = cpu_mem, .size = 16ull << 20, .flags = NVN_MEMORY_POOL_FLAGS_CPU_UNCACHED | NVN_MEMORY_POOL_FLAGS_GPU_CACHED};
    mtl_pool_add_flags(gpu_mem, gpu_pool.size, gpu_pool.flags);
    mtl_pool_add(cpu_mem, cpu_pool.size);

    // Build shaders & programs.
    NvShader *vs_full = mk_sh(lib, @"v_full", 0, "rg_vs_full");
    vs_full->fs_cov.kind = 1; vs_full->fs_cov.wind = 1; vs_full->fs_cov.zmode = 0;
    NvShader *vs_plain = mk_sh(lib, @"v_full", 0, "rg_vs_plain"); // fs_cov.kind = 0 (standard draw)
    NvShader *vs_z25 = mk_sh(lib, @"v_z25", 0, "rg_vs_z25");
    NvShader *vs_z75 = mk_sh(lib, @"v_z75", 0, "rg_vs_z75");

    NvShader *fs_red = mk_sh(lib, @"f_red", 1, "rg_fs_red");
    NvShader *fs_green = mk_sh(lib, @"f_green", 1, "rg_fs_green");
    NvShader *fs_blue = mk_sh(lib, @"f_blue", 1, "rg_fs_blue");

    NvShader *fs_ubo = mk_sh(lib, @"f_ubo", 1, "rg_fs_ubo");
    fs_ubo->ae = [fs_ubo->fn newArgumentEncoderWithBufferIndex:0];
    fs_ubo->rf.nb = 1;
    fs_ubo->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_CBUF, .reg = 0};

    NvShader *fs_samp_yel = mk_sh(lib, @"f_sample_yellow", 1, "rg_fs_syel");
    fs_samp_yel->ae = [fs_samp_yel->fn newArgumentEncoderWithBufferIndex:0];
    fs_samp_yel->rf.nb = 1;
    fs_samp_yel->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_TEX, .reg = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};

    NvShader *fs_samp_cp = mk_sh(lib, @"f_sample_copy", 1, "rg_fs_scp");
    fs_samp_cp->ae = [fs_samp_cp->fn newArgumentEncoderWithBufferIndex:0];
    fs_samp_cp->rf.nb = 1;
    fs_samp_cp->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_TEX, .reg = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};

    NvShader *fs_pool_d = mk_sh(lib, @"f_pool_depth", 1, "rg_fs_poold");
    fs_pool_d->ae = [fs_pool_d->fn newArgumentEncoderWithBufferIndex:0];
    fs_pool_d->rf.pool = 1;
    fs_pool_d->rf.bindless = 1;
    fs_pool_d->rf.nb = 2;
    fs_pool_d->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_CBUF, .reg = 0};
    fs_pool_d->rf.b[1] = (nvn_rbind){.aid = 1, .kind = NVN_RB_TEXP, .reg = 0, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT};

    NvShader *cs_magic = mk_sh(lib, @"c_write_magic", 5, "rg_cs_magic");
    cs_magic->ae = [cs_magic->fn newArgumentEncoderWithBufferIndex:0];
    cs_magic->rf.nb = 1;
    cs_magic->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_SBUFP, .reg = 0, .rw = 1};

    NvShader *cs_green = mk_sh(lib, @"c_write_green", 5, "rg_cs_green");
    cs_green->ae = [cs_green->fn newArgumentEncoderWithBufferIndex:0];
    cs_green->rf.nb = 1;
    cs_green->rf.b[0] = (nvn_rbind){.aid = 0, .kind = NVN_RB_SBUFP, .reg = 0, .rw = 1};

    prog_t pg_red, pg_green, pg_blue, pg_fs_blue, pg_ubo, pg_samp_yel, pg_fs_samp_yel, pg_samp_cp;
    prog_t pg_z25_red, pg_z75_green, pg_pool_d, pg_cs_magic, pg_cs_green;
    reg_prog(&pg_red,        770001, vs_plain, fs_red, nil);
    reg_prog(&pg_green,      770002, vs_plain, fs_green, nil);
    reg_prog(&pg_blue,       770003, vs_plain, fs_blue, nil);
    reg_prog(&pg_fs_blue,    770004, vs_full,  fs_blue, nil);
    reg_prog(&pg_ubo,        770005, vs_plain, fs_ubo, nil);
    reg_prog(&pg_samp_yel,   770006, vs_plain, fs_samp_yel, nil);
    reg_prog(&pg_fs_samp_yel,770007, vs_full,  fs_samp_yel, nil);
    reg_prog(&pg_samp_cp,    770008, vs_plain, fs_samp_cp, nil);
    reg_prog(&pg_z25_red,    770009, vs_z25,   fs_red, nil);
    reg_prog(&pg_z75_green,  770010, vs_z75,   fs_green, nil);
    reg_prog(&pg_pool_d,     770011, vs_plain, fs_pool_d, nil);
    reg_prog(&pg_cs_magic,   770012, nil, nil, cs_magic);
    reg_prog(&pg_cs_green,   770013, nil, nil, cs_green);

    const unsigned W = 128, H = 128;
    tex_t rt_a = make_tex(&gpu_pool, 771001, 0x0000000, W, H, NVN_FORMAT_RGBA8, 0);
    tex_t rt_b = make_tex(&gpu_pool, 771002, 0x1000000, W, H, NVN_FORMAT_RGBA8, 0);
    tex_t rt_c = make_tex(&gpu_pool, 771003, 0x2000000, W, H, NVN_FORMAT_RGBA8, 0);
    tex_t rt_d = make_tex(&gpu_pool, 771004, 0x3000000, W, H, NVN_FORMAT_DEPTH32F_STENCIL8, 0);
    mtl_reg_tex(10, &rt_a, NULL);
    mtl_reg_tex(11, &rt_b, NULL);
    mtl_reg_tex(12, &rt_d, NULL);
    pool_ds_note(12);

    // Pre-materialize private textures so serial_get/own_peek_ref see exact MTLTexture metadata.
    CHECK(tex_mtl(&rt_a) != nil && tex_mtl(&rt_b) != nil && tex_mtl(&rt_c) != nil && tex_mtl(&rt_d) != nil, "test textures created");
    uint8_t *px = malloc((size_t)W * H * 4u);
    dchain_t ch;
    dc_init(&ch, 262144);
    int rg_enabled = srg_on();

    if (bench_mode) {
        // ---------- RG-6: Calibrated multi-pass game-scale A/B benchmark ----------
        uint32_t *cs_dst = (uint32_t *)((uint8_t *)cpu_mem + 0x10000);
        uint32_t *u_tid = (uint32_t *)((uint8_t *)cpu_mem + 0x20000);
        u_tid[0] = 12;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);

        // 1) 4 unhoistable long-distance (>1200 ops) dead-store + memoryless + fullscreen-overwrite chains
        for (int k = 0; k < 4; k++) {
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 1, 0, 0, 1);
            emit_prog(&ch, &pg_red, 3);
            emit_draw(&ch, 0, 3);
            p_clear_buf cb = {.addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x18000), .size = 64, .value = 0};
            emit_op(&ch, OP_CLEAR_BUF, &cb, sizeof cb);
            emit_rt(&ch, &rt_c, NULL, NULL);
            emit_prog(&ch, &pg_blue, 3);
            for (int d = 0; d < 550; d++) {
                emit_scissor(&ch, 0, 0, (int)W, (int)H);
                emit_draw(&ch, 0, 3);
            }
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_prog(&ch, &pg_fs_blue, 3); // fullscreen overwrite (>1100 ops away!)
            emit_draw(&ch, 0, 3);
        }
        // 2) 10 extended mixed compute + offscreen pass sandwiches (P1: 140 draws -> Q0 compute -> Q1 70 draws -> P2: 10 draws)
        for (int k = 0; k < 10; k++) {
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 0, 0, 0, 1);
            emit_prog(&ch, &pg_red, 3);
            for (int d = 0; d < 140; d++) emit_draw(&ch, 0, 3);
            emit_prog(&ch, &pg_cs_magic, 0x20);
            emit_ssbo(&ch, 5, 0, (uint64_t)(uintptr_t)cs_dst, 256);
            emit_dispatch(&ch, 1, 1, 1);
            emit_rt(&ch, &rt_b, NULL, NULL);
            emit_clear_c(&ch, 0, 0, 1, 0, 1);
            emit_prog(&ch, &pg_green, 3);
            for (int d = 0; d < 70; d++) emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_prog(&ch, &pg_blue, 3);
            for (int d = 0; d < 10; d++) emit_draw(&ch, 0, 3);
        }
        // 3) 20 depth-writing + texture barrier + read-only pool-depth tails
        for (int k = 0; k < 20; k++) {
            emit_rt(&ch, &rt_a, NULL, &rt_d);
            emit_clear_c(&ch, 0, 0, 0, 0, 1);
            emit_clear_ds(&ch, 1.0f, 0);
            emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_LESS);
            emit_prog(&ch, &pg_z25_red, 3);
            emit_draw(&ch, 0, 3);
            emit_barrier(&ch, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
            emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
            emit_ubo(&ch, 1, 0, (uint64_t)(uintptr_t)u_tid, 64);
            emit_prog(&ch, &pg_pool_d, 3);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_c, NULL, NULL);
            emit_prog(&ch, &pg_green, 3);
            emit_draw(&ch, 0, 3);
        }
        emit_end(&ch);

        // Warmup 5 frames, time 30 frames.
        for (int w = 0; w < 5; w++) submit_and_wait(&ch);
        mtl_rg_stats_reset();
        uint64_t p0 = g_stat_pass, d0 = g_stat_draw, bwl0 = g_bw_load, bws0 = g_bw_store, mlb0 = g_mless_bytes, ovb0 = g_sd_ov_bytes;
        uint64_t t0 = bp_now();
        uint64_t replay_ns = 0;
        const int NFRAMES = 30;
        for (int f = 0; f < NFRAMES; f++) {
            mtl_sub_begin();
            uint64_t r0 = bp_now();
            mtl_exec(ch.p);
            replay_ns += bp_now() - r0;
            CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "bench frame completes");
        }
        uint64_t wall_ns = bp_now() - t0;
        nvn_rg_stats_t st;
        mtl_rg_stats(&st);
        printf("BENCH DM_NVN_RG=%d: frames=%d replay_us=%.1f wall_us=%.1f passes/f=%.1f draws/f=%.1f load_MB/f=%.2f store_MB/f=%.2f mless_MB/f=%.2f ov_MB/f=%.2f | rg_build_us=%.1f ds=%llu fs_ov=%llu mless=%llu hskip=%llu hext=%llu pd_elide=%llu (%.2f MB)\n",
               rg_enabled, NFRAMES,
               (double)replay_ns / ((double)NFRAMES * 1e3),
               (double)wall_ns / ((double)NFRAMES * 1e3),
               (double)(g_stat_pass - p0) / (double)NFRAMES,
               (double)(g_stat_draw - d0) / (double)NFRAMES,
               (double)(g_bw_load - bwl0) / ((double)NFRAMES * 1048576.0),
               (double)(g_bw_store - bws0) / ((double)NFRAMES * 1048576.0),
               (double)(g_mless_bytes - mlb0) / ((double)NFRAMES * 1048576.0),
               (double)(g_sd_ov_bytes - ovb0) / ((double)NFRAMES * 1048576.0),
               st.submissions ? (double)st.build_ns / ((double)st.submissions * 1e3) : 0.0,
               (unsigned long long)st.dead_store_hits, (unsigned long long)st.dead_store_fs_ov,
               (unsigned long long)st.memoryless_hits, (unsigned long long)st.hoist_skip_fast,
               (unsigned long long)st.hoist_rp_extended, (unsigned long long)st.pool_depth_elided,
               (double)st.pool_depth_elided_bytes / 1048576.0);
        dc_free(&ch); free(px); free(gpu_mem); free(cpu_mem);
        return failed ? 1 : 0;
    }

    // The fallback scan uses the actual guest layout, including GOB padding.
    {
        tex_t rgba = make_tex(&gpu_pool, 771005, 0x4000000, 16, 256, NVN_FORMAT_RGBA8, 0);
        tex_t r8 = make_tex(&gpu_pool, 771006, 0x4000000, 16, 256, NVN_FORMAT_R8, 0);
        sd_att target = {.tex = rgba, .ov_ok = 1};
        CHECK(rgba.L.size == r8.L.size && !sd_sub_covers(&target, &r8, NULL, 0),
              "The fallback scan rejects equal-size R8 and RGBA8 layouts");
    }

    // ==================== RG-1: Unbounded TBDR dead-store & memoryless (> 1200 ops) ====================
    {
        mtl_rg_stats_reset();
        uint64_t ml0 = g_mless_atts;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        // Pass 0: clears A to red + draws red.
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 1, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        // 650 x 2 = 1300 ops touching only C (past legacy 1024-op cap!).
        emit_rt(&ch, &rt_c, NULL, NULL);
        emit_prog(&ch, &pg_blue, 3);
        for (int k = 0; k < 650; k++) {
            emit_scissor(&ch, 0, 0, (int)W, (int)H);
            emit_draw(&ch, 0, 3);
        }
        // Final pass: clears A to green + draws green.
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 1, 0, 1);
        emit_prog(&ch, &pg_green, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        nvn_rg_stats_t st; mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.memoryless_hits >= 1, "RG-1: Render Graph proves memoryless across > 1200 ops");
            CHECK(g_mless_atts > ml0, "RG-1: Metal 4 promoted Pass 0 target A to MTLStorageModeMemoryless");
        } else {
            CHECK(g_mless_atts == ml0, "RG-1 (RG=0): legacy 1024-op cap misses > 1200 op kill");
        }
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 255, 0, 255), "RG-1: final target A pixels exact green");
    }

    // ==================== RG-2: Fullscreen overwrite kill + adversarial preservation ====================
    {
        mtl_rg_stats_reset();
        uint64_t ml0 = g_mless_atts;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        // Pass 0: clears A to red + draws red.
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 1, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        // Unrelated buffer clear splits Pass 0 from Pass 2 (cannot hoist across OP_CLEAR_BUF) without touching A.
        {
            p_clear_buf cb = {.addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x9000), .size = 64, .value = 0};
            emit_op(&ch, OP_CLEAR_BUF, &cb, sizeof cb);
        }
        // Pass 2: NO clear! Opens with fullscreen triangle (fs_cov.kind = 1) writing solid blue to A!
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        nvn_rg_stats_t st; mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.memoryless_hits >= 1 && g_mless_atts > ml0, "RG-2a: downstream fullscreen overwrite promotes Pass 0 to memoryless");
        }
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 32, 32, 0, 0, 255, 255) && px_eq(px, W, 96, 96, 0, 0, 255, 255), "RG-2a: target A exact blue");

        // RG-2a2: Loaded Pass 0 (cannot be memoryless) -> OP_CLEAR_BUF -> Pass 2 fullscreen overwrite kills Pass 0 store via dead_store_fs_ov!
        mtl_rg_stats_reset();
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        {
            p_clear_buf cb = {.addr = (uint64_t)(uintptr_t)((uint8_t *)cpu_mem + 0x9000), .size = 64, .value = 0};
            emit_op(&ch, OP_CLEAR_BUF, &cb, sizeof cb);
        }
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.dead_store_fs_ov >= 1, "RG-2a2: downstream fullscreen overwrite kills loaded Pass 0 store (dead_store_fs_ov)");
        }
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 0, 255, 255), "RG-2a2: target A exact blue");

        // Adversarial RG-2b: Pass 0 draws red into A -> Pass 1 samples A into B -> Pass 2 fullscreen-overwrites A with blue.
        // Pass 0's store to A MUST be preserved so B gets yellow (red.r, 1, 0, 1)!
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_tex1(&ch, 1, 0, 10u); // rt_a
        emit_prog(&ch, &pg_samp_yel, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 255, 0, 255), "RG-2b adversarial: Pass 1 sampling A preserves Pass 0 store before Pass 2 fullscreen overwrite");

        // Adversarial RG-2c: Pass 0 writes red into A -> Pass 1 fullscreen-triangle samples A itself into A (self-feedback)!
        // Must NOT tag Pass 1 as NVN_RG_LOAD_OVERWRITE -> A must end up yellow (255, 255, 0, 255), NOT green (0, 255, 0, 255)!
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_c, NULL, NULL);
        emit_prog(&ch, &pg_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_tex1(&ch, 1, 0, 10u); // self-sample A!
        emit_prog(&ch, &pg_fs_samp_yel, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 255, 0, 255), "RG-2c adversarial: fullscreen draw self-sampling A preserves Pass 0 red -> yellow");
    }

    // A fullscreen continuation must store blue, both with a hoisted Q
    // and when a target switch was canceled before any draw used B.
    for (int draw_b = 0; draw_b <= 1; draw_b++) {
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 1, 0, 1);
        emit_prog(&ch, &pg_green, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch); // Seed DRAM with a different value.
        mtl_rg_stats_reset();
        uint64_t before = g_stat_pass, ml = g_mless_atts;
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 1, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_b, NULL, NULL);
        if (draw_b) {
            emit_prog(&ch, &pg_green, 3);
            emit_draw(&ch, 0, 3);
        }
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_c, NULL, NULL);
        emit_tex1(&ch, 1, 0, 10);
        emit_prog(&ch, &pg_samp_cp, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        if (rg_enabled) {
            CHECK(g_stat_pass - before == 2 + draw_b, "P1 and fullscreen P2 use one physical encoder");
            CHECK(draw_b ? g_srg_stats.hoist_rp_extended == 1 : g_srg.analyzed_passes == 2,
                  "Hoisted pass or deferred A-B-A continuation exercised");
            CHECK(g_mless_atts == ml, "No live output promoted to memoryless");
        }
        read_rgba8(tex_mtl(&rt_c), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 0, 255, 255), draw_b ? "Hoisted P2 stored blue" : "Deferred A-B-A stored blue");
    }

    // The small copy is ineligible for CPU deferral. It reads a GPU fill
    // in a CPU_NO_ACCESS pool. The draw after the split must load depth 0.25.
    {
        tex_t d = make_tex(&gpu_pool, 771060, 0x5000000, W, H, NVN_FORMAT_DEPTH32F, 0);
        CHECK(tex_mtl(&d) != nil, "Depth for the copy split is private");
        uint64_t src = (uintptr_t)gpu_mem + 0x5100000, dst = (uintptr_t)cpu_mem + 0x32000;
        uint64_t copy[] = {src, dst, 64};
        p_clear_buf fill = {.addr=src, .size=64, .value=0x5a5a5a5a};
        p_clear_ds clear = {.depth=1.0f, .depth_mask=1};
        uint64_t ml = g_mless_atts, before = g_stat_pass;
        dc_reset(&ch);
        emit_op(&ch, OP_CLEAR_BUF, &fill, sizeof fill);
        emit_rt(&ch, &rt_a, NULL, &d);
        emit_clear_c(&ch, 0, 0, 0, 1, 1);
        emit_op(&ch, OP_CLEAR_DS, &clear, sizeof clear);
        emit_chmask(&ch, 0);
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_ALWAYS);
        emit_prog(&ch, &pg_z25_red, 3);
        emit_draw(&ch, 0, 3);
        emit_op(&ch, OP_COPY_B2B, copy, sizeof copy);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 1, 0, NVN_DEPTH_FUNC_EQUAL);
        emit_draw(&ch, 0, 3);
        emit_op(&ch, OP_CLEAR_DS, &clear, sizeof clear);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        emit_end(&ch);
        submit_and_wait(&ch);
        CHECK(g_stat_pass >= before + 2 && *(uint32_t *)(uintptr_t)dst == fill.value, "The mid-pass GPU copy executed");
        CHECK(g_mless_atts == ml, "The first depth attachment must survive the copy");
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "Depth 0.25 survived the non-deferred B2B copy");
        // A fullscreen draw with the depth test disabled only changes color.
        // Force separate passes so both the previous store and the next load
        // are observable through an EQUAL test after the fullscreen draw.
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, &d);
        emit_op(&ch, OP_CLEAR_DS, &clear, sizeof clear);
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_ALWAYS);
        emit_prog(&ch, &pg_z25_red, 3);
        emit_draw(&ch, 0, 3);
        emit_op(&ch, OP_CLEAR_BUF, &fill, sizeof fill);
        emit_ds(&ch, 0, 1, NVN_DEPTH_FUNC_ALWAYS);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_op(&ch, OP_CLEAR_BUF, &fill, sizeof fill);
        emit_ds(&ch, 1, 0, NVN_DEPTH_FUNC_EQUAL);
        emit_prog(&ch, &pg_z25_red, 3);
        emit_draw(&ch, 0, 3);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        emit_end(&ch);
        submit_and_wait(&ch);
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "Fullscreen draw with dt=0, dw=1 preserved depth 0.25");

        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_end(&ch);
        submit_and_wait(&ch);
    }

    // The same relative ID identifies different storage after SET_TEX_POOL.
    {
        dpool_t pool = {.n=32, .base=64};
        p_set_pool set = {.pool=&pool}, reset = {0};
        mtl_reg_tex(pool.base + 11, &rt_a, NULL); // base 0 slot 11 is B
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_c, NULL, NULL);
        emit_op(&ch, OP_SET_TEX_POOL, &set, sizeof set);
        emit_tex1(&ch, 1, 0, 11);
        emit_prog(&ch, &pg_samp_cp, 3);
        emit_draw(&ch, 0, 3);
        emit_op(&ch, OP_SET_TEX_POOL, &reset, sizeof reset);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 1, 1);
        emit_prog(&ch, &pg_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        if (rg_enabled) CHECK(g_srg.valid && g_srg.n_nodes >= 3 && !g_srg.nodes[0].dead_store_mask,
                              "Relative ID 11 resolves in the simulated pool before the later clear");
        read_rgba8(tex_mtl(&rt_c), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "New pool captured red before A was cleared");
        mtl_reg_tex(pool.base + 11, NULL, NULL);
    }

    // Both binds use all graphics bits. The second program supplies only
    // the fragment stage, so the first program's vertex texture stays live.
    {
        NvShader *vs = mk_sh(lib, @"v_read", 0, "rg_vs_read");
        vs->ae = [vs->fn newArgumentEncoderWithBufferIndex:0];
        vs->rf.nb = 1;
        vs->rf.b[0] = fs_samp_cp->rf.b[0];
        prog_t vertex, fragment;
        reg_prog(&vertex, 770016, vs, nil, nil);
        reg_prog(&fragment, 770017, nil, mk_sh(lib, @"f_vcolor", 1, "rg_fs_vcolor"), nil);
        // A single pair, then enough fragment binds to span a full batch.
        for (int count = 1; count <= SRG_VS_BINDS + 1; count += SRG_VS_BINDS) {
            dc_reset(&ch);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 0, 0, 0, 1);
            emit_prog(&ch, &pg_green, 3);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_c, NULL, NULL);
            emit_tex1(&ch, 0, 0, 10);
            emit_prog(&ch, &vertex, 0x1f);
            for (int i = 0; i < count; ++i) emit_prog(&ch, &fragment, 0x1f);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 0, 0, 1, 1);
            emit_prog(&ch, &pg_blue, 0x1f);
            emit_draw(&ch, 0, 3);
            emit_end(&ch);
            submit_and_wait(&ch);
            if (rg_enabled) {
                int saw_a = 0;
                if (g_srg.valid && g_srg.n_nodes == 3) {
                    const nvn_rg_node_t *pass = &g_srg.nodes[1];
                    for (uint32_t i = pass->edge_lo; i < pass->edge_hi; ++i)
                        if ((g_srg.edges[i].access & NVN_RG_ACC_READ) && g_srg.res[g_srg.edges[i].res_id].serial == rt_a.serial) saw_a = 1;
                }
                CHECK(saw_a && !g_srg.nodes[0].dead_store_mask, "The retained VS reads A before the blue clear");
            }
            read_rgba8(tex_mtl(&rt_c), W, H, px);
            CHECK(px_eq(px, W, 64, 64, 0, 255, 0, 255), "Fragment-only bind preserves the VS texture read");
        }
    }

    // ORDER_FRAGMENTS leaves the first list's encoder open. The second
    // list clears only A, even when depth is still attached.
    for (int with_depth = 0; with_depth <= 1; ++with_depth) {
        dchain_t tail;
        dc_init(&tail, 4096);
        emit_barrier(&tail, NVN_BARRIER_ORDER_FRAGMENTS_BIT);
        emit_clear_c(&tail, 0, 1, 1, with_depth, 1);
        emit_rt(&tail, &rt_c, NULL, NULL);
        emit_tex1(&tail, 1, 0, 10);
        emit_prog(&tail, &pg_samp_cp, 3);
        emit_draw(&tail, 0, 3);
        emit_end(&tail);
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, with_depth ? &rt_d : NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        if (with_depth) emit_clear_ds(&ch, 1.0f, 0);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        uint64_t rest = (uintptr_t)tail.p;
        uint64_t before = g_stat_pass;
        mtl_sub_begin();
        mtl_exec_rest(&rest, 1);
        mtl_exec(ch.p);
        if (rg_enabled) CHECK(g_srg.valid && g_srg.n_nodes == 4 && g_srg.nodes[1].kind == NVN_RG_NODE_SYNC
                              && !(g_srg.nodes[0].dead_store_mask & 1u) && !(g_srg.nodes[0].memoryless_mask & 1u),
                              "Shared encoder stores A across ORDER_FRAGMENTS");
        mtl_exec_rest(NULL, 0);
        mtl_exec(tail.p);
        CHECK(mtl_wait(mtl_sub_commit(), 5000000000ull) && !mtl_last_commit_error(), "Both lists complete");
        CHECK(g_stat_pass - before == 2, "The color clear shares the first encoder");
        read_rgba8(tex_mtl(&rt_c), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 255, with_depth ? 255 : 0, 255),
              with_depth ? "Next pass sees the white clear of A with depth attached" : "Next pass sees the yellow clear of A");
        dc_free(&tail);
    }

    // A queued fence exposes the prefix, even if the following list starts
    // with an unconditional full clear. Exercise the same collector as nq_worker.
    {
        dchain_t tail;
        dc_init(&tail, 4096);
        emit_rt(&tail, &rt_a, NULL, NULL);
        emit_clear_c(&tail, 0, 0, 0, 1, 1);
        emit_prog(&tail, &pg_blue, 3);
        emit_draw(&tail, 0, 3);
        emit_end(&tail);
        nq_node commands = {.kind=NQ_COMMANDS, .bytes=tail.p};
        nq_node fence = {.kind=NQ_FENCE, .next=&commands};
        nq_job job = {.first=&fence, .last=&commands};
        nq_queue queue = {.first=&job, .last=&job};
        uint64_t rest[2];
        int nrest = 0;
        nq_collect_rest_locked(&queue, 0, rest, &nrest, 2);
        CHECK(nrest == 0, "NQ_FENCE ends inter-submission lookahead");
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        mtl_exec_rest(rest, nrest);
        submit_and_wait(&ch);
        mtl_exec_rest(NULL, 0);
        if (rg_enabled) CHECK(g_srg.valid && !g_srg.nodes[0].dead_store_mask && !g_srg.nodes[0].memoryless_mask,
                              "Fence observer requires the producer store");
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "Fence observer sees red before the next submission");
        job.first = &commands;
        nq_collect_rest_locked(&queue, 0, rest, &nrest, 2);
        CHECK(nrest == 1 && rest[0] == (uintptr_t)tail.p, "An unfenced command remains visible to lookahead");
        if (rg_enabled) {
            // A fence can shorten an already inspected batch before its
            // next command list starts. No old suffix proof may survive.
            dchain_t first;
            dc_init(&first, 1024);
            emit_end(&first);
            uint64_t window[] = {(uintptr_t)ch.p, (uintptr_t)tail.p};
            mtl_exec_rest(window, 2);
            srg_ingest_submission(first.p);
            uint64_t before = g_srg.epoch;
            mtl_exec_rest(NULL, 0);
            srg_ingest_submission(ch.p);
            CHECK(g_srg.valid && g_srg.epoch != before && g_srg.n_nodes == 1
                  && !g_srg.nodes[0].dead_store_mask, "Shorter queue lookahead invalidates a cached suffix");
            // The same queued list can survive an unrelated registration.
            // Removing a referenced TID keeps its serial but must re-ingest.
            dc_reset(&ch);
            emit_rt(&ch, &rt_c, NULL, NULL);
            emit_prog(&ch, &pg_samp_cp, 3);
            emit_tex1(&ch, 1, 0, 77);
            emit_draw(&ch, 0, 3);
            emit_end(&ch);
            for (int used = 0; used <= 1; ++used) {
                srg_reset_sub();
                mtl_reg_tex(77, &rt_a, NULL);
                mtl_reg_tex(78, &rt_b, NULL);
                mtl_exec_rest(window, 1);
                srg_ingest_submission(first.p);
                before = g_srg.epoch;
                mtl_reg_tex_gone(used ? 77 : 78);
                mtl_exec_rest(NULL, 0);
                srg_ingest_submission(ch.p);
                CHECK(g_srg.valid && (g_srg.epoch != before) == used,
                      "Only a change to the referenced registration invalidates this queued list");
                if (used) CHECK(g_srg.nodes[0].flags & NVN_RG_NF_OPAQUE_READ, "Gone texture becomes opaque");
            }
            mtl_reg_tex(77, NULL, NULL);
            mtl_reg_tex(78, NULL, NULL);
            srg_reset_sub();
            dc_free(&first);
        }
        dc_free(&tail);
    }

    // ==================== RG-3: Extended mixed compute + offscreen pass hoist & WAR hazard ====================
    {
        uint32_t *cs_dst = (uint32_t *)((uint8_t *)cpu_mem + 0x1000);
        *cs_dst = 0;
        mtl_rg_stats_reset();
        uint64_t p0 = g_stat_pass;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        // P1: 150 draws on A left half (past legacy 128 cap).
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_scissor(&ch, 0, 0, (int)(W / 2), (int)H);
        emit_prog(&ch, &pg_red, 3);
        for (int k = 0; k < 150; k++) emit_draw(&ch, 0, 3);
        // Q0: independent compute writing magic to cs_dst.
        emit_prog(&ch, &pg_cs_magic, 0x20);
        emit_ssbo(&ch, 5, 0, (uint64_t)(uintptr_t)cs_dst, 256);
        emit_dispatch(&ch, 1, 1, 1);
        // Q1: independent offscreen pass on B (70 draws > legacy 64 cap).
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_prog(&ch, &pg_green, 3);
        for (int k = 0; k < 70; k++) emit_draw(&ch, 0, 3);
        // P2: back to A right half (blue).
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_scissor(&ch, (int)(W / 2), 0, (int)(W / 2), (int)H);
        emit_prog(&ch, &pg_blue, 3);
        for (int k = 0; k < 5; k++) emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        uint64_t passes_used = g_stat_pass - p0;
        nvn_rg_stats_t st; mtl_rg_stats(&st);
        if (rg_enabled && cshoist_on()) {
            CHECK(st.hoist_rp_extended >= 1, "RG-3a: Render Graph hoists extended mixed compute+offscreen sandwich");
            CHECK(passes_used == 2, "RG-3a: P1 + P2 merged into 1 render pass (2 total: Q1 + merged A)");
        } else {
            CHECK(st.hoist_rp_extended == 0 && passes_used == 3, "RG-3a: no mixed hoist without RG and compute hoisting");
        }
        CHECK(*cs_dst == 0x12345678u, "RG-3a: hoisted compute wrote exact magic value");
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 16, 64, 255, 0, 0, 255) && px_eq(px, W, 96, 64, 0, 0, 255, 255), "RG-3a: target A has exact red left / blue right");
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 255, 0, 255), "RG-3a: hoisted offscreen target B exact green");

        // Adversarial RG-3b (WAR hazard): P1 reads ubo_shared (red), Q0 compute overwrites ubo_shared to green!
        float *ubo_shared = (float *)((uint8_t *)cpu_mem + 0x4000);
        ubo_shared[0] = 1.0f; ubo_shared[1] = 0.0f; ubo_shared[2] = 0.0f; ubo_shared[3] = 1.0f;
        mtl_rg_stats_reset();
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_ubo(&ch, 1, 0, (uint64_t)(uintptr_t)ubo_shared, 64);
        emit_prog(&ch, &pg_ubo, 3);
        emit_draw(&ch, 0, 3);
        // Q0 overwrites ubo_shared -> MUST NOT hoist ahead of P1!
        emit_prog(&ch, &pg_cs_green, 0x20);
        emit_ssbo(&ch, 5, 0, (uint64_t)(uintptr_t)ubo_shared, 64);
        emit_dispatch(&ch, 1, 1, 1);
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 1, 1);
        emit_prog(&ch, &pg_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_scissor(&ch, (int)(W / 2), 0, (int)(W / 2), (int)H);
        emit_prog(&ch, &pg_ubo, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        mtl_rg_stats(&st);
        CHECK(st.hoist_rp_extended == 0, "RG-3b adversarial: WAR hazard on ubo_shared blocks hoist");
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 16, 64, 255, 0, 0, 255) && px_eq(px, W, 96, 64, 0, 255, 0, 255),
              "RG-3b adversarial: P1 saw red before compute, P2 saw green after compute");
    }

    // ==================== RG-4: Exact ResourceAlias narrowing + adversarial aliased heap hazard ====================
    {
        // Create a real aliased placement MTLHeap hosting two textures so resource_vis() has ResourceAlias enabled.
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        MTLSizeAndAlign sa = [g_dev heapTextureSizeAndAlignWithDescriptor:td];
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.storageMode = MTLStorageModePrivate;
        hd.type = MTLHeapTypePlacement;
        hd.size = MAX(sa.size * 2, 65536u);
        id<MTLHeap> heap = [g_dev newHeapWithDescriptor:hd];
        CHECK(heap != nil, "RG-4: placement heap created");
        id<MTLTexture> aliased_w = [heap newTextureWithDescriptor:td offset:0];
        id<MTLTexture> aliased_r = [heap newTextureWithDescriptor:td offset:0];
        CHECK(aliased_w != nil && aliased_r != nil, "RG-4: aliased texture views placed at offset 0");
        res_add(heap); res_add(aliased_w); res_add(aliased_r); res_commit();

        tex_t tx_aw = make_tex(&gpu_pool, 771050, 0x4000000, W, H, NVN_FORMAT_RGBA8, 0);
        tex_t tx_ar = make_tex(&gpu_pool, 771051, 0x4000000, W, H, NVN_FORMAT_RGBA8, 0);
        serial_put(tx_aw.serial, aliased_w);
        serial_put(tx_ar.serial, aliased_r);
        mtl_reg_tex(15, &tx_ar, NULL);

        // Activate global alias flag (mirrors an active image-family heap in real games).
        unsigned prev_ihn = g_image_heap_n;
        g_image_heap_n = prev_ihn + 1;
        ad_clear();
        if (rg_enabled) {
            MTL4RenderPassDescriptor *d = [MTL4RenderPassDescriptor new];
            d.colorAttachments[0].texture = aliased_w;
            d.colorAttachments[0].storeAction = MTLStoreActionUnknown;
            g_ad_mask = 1;
            g_ad_noted = ad_note_start(d, 1, 1);
            CHECK(g_ad_pending == 1 && !g_ad_n, "Unknown tile store is pending until encoder end");
            ad_finish_notes(1);
            CHECK(!g_ad_n && !g_ad_pending && !g_ad_mask, "DontCare publishes no new heap writer");
            g_ad_mask = 1;
            g_ad_noted = ad_note_start(d, 1, 1);
            ad_clear(); // a barrier before a draw cannot discharge the later tile store
            ad_finish_notes(0);
            d.colorAttachments[0].texture = aliased_r;
            CHECK(ad_pass(d, 1), "Stored tile remains dirty after a mid-pass barrier");
            g_ad_noted = ad_note_start(d, 1, 1);
            ad_finish_notes(1);
            CHECK(ad_pass(d, 1), "Discarding a second tenant preserves the earlier writer");
            ad_clear();
        }

        uint32_t *cs_dst = (uint32_t *)((uint8_t *)cpu_mem + 0x1000);
        mtl_rg_stats_reset();
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        // 1) Compute dispatch breaks relaxed pass chain -> next pass takes non-relaxed enc_r_begin_pass_ex!
        emit_prog(&ch, &pg_cs_magic, 0x20);
        emit_ssbo(&ch, 5, 0, (uint64_t)(uintptr_t)cs_dst, 256);
        emit_dispatch(&ch, 1, 1, 1);
        // 2) Clean private pass on rt_a -> should NARROW ResourceAlias to Device!
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 1, 1);
        emit_prog(&ch, &pg_blue, 3);
        emit_draw(&ch, 0, 3);
        // 3) Write aliased_w (red) -> dirties alias domain!
        emit_rt(&ch, &tx_aw, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        // 4) Break relaxed chain with compute, then read aliased_r (same heap offset 0!) into rt_b -> MUST KEEP ResourceAlias!
        emit_prog(&ch, &pg_cs_magic, 0x20);
        emit_ssbo(&ch, 5, 0, (uint64_t)(uintptr_t)cs_dst, 256);
        emit_dispatch(&ch, 1, 1, 1);
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_tex1(&ch, 1, 0, 15u); // aliased_r
        emit_prog(&ch, &pg_samp_cp, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        g_image_heap_n = prev_ihn;
        nvn_rg_stats_t st; mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.alias_vis_narrowed >= 1, "RG-4: clean non-relaxed pass narrowed ResourceAlias -> Device");
            CHECK(st.alias_vis_kept >= 1, "RG-4: aliased hazard pass kept ResourceAlias");
        }
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "RG-4 adversarial: aliased heap read saw exact red written via alias view");

        // The middle relaxed pass reads the exact writer and needs no alias
        // barrier. The last pass reads a distinct object at the same offset.
        g_image_heap_n = prev_ihn + 1;
        mtl_reg_tex(14, &tx_aw, NULL);
        ad_clear();
        uint64_t mid = g_ad_mid, skipped = g_ad_skipped;
        dc_reset(&ch);
        emit_rt(&ch, &tx_aw, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_prog(&ch, &pg_green, 3);
        emit_draw(&ch, 0, 3);
        emit_prog(&ch, &pg_samp_cp, 3);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_tex1(&ch, 1, 0, 14);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_tex1(&ch, 1, 0, 15);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);
        CHECK(g_ad_skipped >= skipped + 2 && g_ad_mid == mid + 1, "Only the third relaxed pass flushes the heap alias");
        if (rg_enabled) CHECK(g_srg.n_nodes == 3 && g_srg.nodes[2].need_alias_vis, "Pending owner survived a same-object read");
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 255, 0, 255), "Third pass reads green through the distinct heap alias");
        g_image_heap_n = prev_ihn;
        res_remove(aliased_w); res_remove(aliased_r); res_remove(heap);
    }

    // A later pool read must see the earlier clear, without spilling B
    // between its two draws. The matching load of B stays in its own pass.
    if (lc_sel_on()) {
        uint32_t *tid = (uint32_t *)((uint8_t *)cpu_mem + 0x8000);
        *tid = 10;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 1, 0, 0, 1);
        emit_rt(&ch, &rt_b, NULL, NULL);
        emit_barrier(&ch, NVN_BARRIER_INVALIDATE_TEXTURE_BIT | NVN_BARRIER_ORDER_FRAGMENTS_BIT);
        emit_prog(&ch, &pg_green, 3);
        emit_draw(&ch, 0, 3);
        emit_ubo(&ch, 1, 0, (uint64_t)(uintptr_t)tid, 64);
        emit_prog(&ch, &pg_pool_d, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        uint64_t before = g_stat_pass;
        submit_and_wait(&ch);
        if (rg_enabled) CHECK(g_stat_pass - before == 2, "Pool read lands the older clear before opening B");
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255), "The late pool read sees the red clear");
    }

    // A direct read of a waiting clear can split the encoder, even when
    // the graph sees a later full overwrite of both depth and stencil.
    if (lc_sel_on()) {
        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_clear_c(&ch, 0, 0, 1, 0, 1);
        emit_rt(&ch, &rt_b, NULL, &rt_d);
        emit_clear_ds(&ch, 1.0f, 0);
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_LESS);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        emit_ds(&ch, 1, 0, NVN_DEPTH_FUNC_EQUAL);
        emit_tex1(&ch, 1, 0, 10);
        emit_prog(&ch, &pg_samp_cp, 3);
        emit_draw(&ch, 0, 3);
        emit_clear_ds(&ch, 1.0f, 0);
        emit_end(&ch);
        uint64_t landed = g_lc_landed, ml = g_mless_atts;
        submit_and_wait(&ch);
        CHECK(g_lc_landed > landed && g_mless_atts == ml, "Deferred A cannot split a memoryless depth pass");
        read_rgba8(tex_mtl(&rt_b), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 0, 255, 0, 255), "The direct read passes EQUAL against the first draw's depth");
    }

    // ==================== RG-5: fb_pool_depth read-only tail elision & dirty-rect partial copy ====================
    {
        uint32_t *u_tid = (uint32_t *)((uint8_t *)cpu_mem + 0x8000);
        u_tid[0] = 12; // registered tid of rt_d
        // Prong A: Pass writes depth = 0.25 (draw 0), then tail draw (dsw = 0) reads depth via pool (no later depth writes!).
        mtl_rg_stats_reset();
        g_fb_pool_copied = 0;
        g_fb_pool_root = nil;
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_chmask(&ch, 0xffffffffu);
        emit_rt(&ch, &rt_a, NULL, &rt_d);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_clear_ds(&ch, 1.0f, 0);
        // Draw 0: writes depth = 0.25.
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_LESS);
        emit_prog(&ch, &pg_z25_red, 3);
        emit_draw(&ch, 0, 3);
        // Draw 1 (tail): depth write OFF (dsw = 0), reads depth via bindless pool -> outputs (d, 0, 1 - d, 1) = (64, 0, 191, 255)!
        emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
        emit_ubo(&ch, 1, 0, (uint64_t)(uintptr_t)u_tid, 64);
        emit_prog(&ch, &pg_pool_d, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        nvn_rg_stats_t st; mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.pool_depth_elided >= 1 && st.pool_depth_elided_bytes > 0, "RG-5a: read-only tail elided full fb_pool_depth snapshot copy");
            CHECK(g_fb_pool_copied == 0, "RG-5a: zero pool depth snapshot texture copied on read-only tail");
        }
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        CHECK(px_eq(px, W, 64, 64, 64, 0, 191, 255), "RG-5a: read-only pool-depth tail sampled exact depth 0.25");

        // A read-only depth tail can still depend on the tile's color via
        // blending. A final discard makes this color genuinely transient.
        if (rg_enabled) {
            uint64_t ml = g_mless_atts;
            mtl_rg_stats_reset();
            g_fb_pool_copied = 0;
            g_fb_pool_root = nil;
            dc_reset(&ch);
            emit_rt(&ch, &rt_a, NULL, &rt_d);
            emit_clear_c(&ch, 0, 0, 0, 0, 1);
            emit_clear_ds(&ch, 1.0f, 0);
            emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_LESS);
            emit_prog(&ch, &pg_z25_red, 3);
            emit_draw(&ch, 0, 3);
            emit_ds(&ch, 0, 0, NVN_DEPTH_FUNC_ALWAYS);
            color_st color = S.color;
            blend_st blend = S.blend[0];
            color.blend_en = 1;
            blend.dst_rgb = NVN_BLEND_FUNC_ONE;
            p_bind_state bc = {.kind=1}, bb = {.kind=0};
            memcpy(bc.bytes, &color, sizeof color);
            memcpy(bb.bytes, &blend, sizeof blend);
            emit_op(&ch, OP_BIND_STATE, &bc, sizeof bc);
            emit_op(&ch, OP_BIND_STATE, &bb, sizeof bb);
            emit_prog(&ch, &pg_pool_d, 3);
            emit_draw(&ch, 0, 3);
            p_discard_color discard = {.index=0};
            emit_op(&ch, OP_DISCARD_COLOR, &discard, sizeof discard);
            memcpy(bc.bytes, &S.color, sizeof S.color);
            memcpy(bb.bytes, &S.blend[0], sizeof S.blend[0]);
            emit_op(&ch, OP_BIND_STATE, &bc, sizeof bc);
            emit_op(&ch, OP_BIND_STATE, &bb, sizeof bb);
            emit_end(&ch);
            submit_and_wait(&ch);
            CHECK(g_mless_atts == ml + 1, "Blended color is transient");
            CHECK(!g_srg_stats.pool_depth_elided && g_fb_pool_copied, "Depth snapshot keeps the blended color tile alive");
        }

        // Prong B: Active depth writer AFTER pool sample (dsw != 0) forces snapshot + arms g_fb_pool_rect;
        // then barrier + small 32x32 top-left scissor depth write (z = 0.75) + second pool-depth sample (dsw != 0)
        // copies ONLY the 32x32 dirty rect while preserving both quadrants!
        mtl_rg_stats_reset();
        dc_reset(&ch);
        emit_vp(&ch, (float)W, (float)H);
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_rt(&ch, &rt_a, NULL, &rt_d);
        emit_clear_c(&ch, 0, 0, 0, 0, 1);
        emit_clear_ds(&ch, 0.25f, 0);
        // Sample pool depth with dsw = FB_DS_DEPTH -> creates initial full snapshot and arms g_fb_pool_rect!
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_NEVER); // depth test fails (leaves depth 0.25), dsw != 0 forces fb_pool_depth!
        emit_ubo(&ch, 1, 0, (uint64_t)(uintptr_t)u_tid, 64);
        emit_prog(&ch, &pg_pool_d, 3);
        emit_draw(&ch, 0, 3);
        // Now write depth = 0.75 ONLY in top-left 32x32 scissor!
        emit_scissor(&ch, 0, 0, 32, 32);
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_ALWAYS);
        emit_prog(&ch, &pg_z75_green, 3);
        emit_draw(&ch, 0, 3);
        // Cache-invalidating texture barrier so fb_pool_depth refreshes snapshot!
        emit_barrier(&ch, NVN_BARRIER_ORDER_FRAGMENTS_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT);
        // Now sample pool depth across full 128x128 with dsw != 0 (using ALWAYS so color writes everywhere, z = 0.5)!
        emit_scissor(&ch, 0, 0, (int)W, (int)H);
        emit_ds(&ch, 1, 1, NVN_DEPTH_FUNC_ALWAYS);
        emit_prog(&ch, &pg_pool_d, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        submit_and_wait(&ch);

        mtl_rg_stats(&st);
        if (rg_enabled) {
            CHECK(st.pool_depth_rect_copies >= 1 && st.pool_depth_rect_saved > 0, "RG-5b: fb_pool_depth refreshed via 16px dirty-rect partial copy");
        }
        read_rgba8(tex_mtl(&rt_a), W, H, px);
        // Top-left (16, 16) was overwritten to 0.75 -> (191, 0, 64, 255); bottom-right (96, 96) remained 0.25 -> (64, 0, 191, 255)!
        CHECK(px_eq(px, W, 16, 16, 191, 0, 64, 255), "RG-5b: modified top-left quadrant saw updated depth 0.75");
        CHECK(px_eq(px, W, 96, 96, 64, 0, 191, 255), "RG-5b: untouched bottom-right quadrant retained depth 0.25");
    }

    if (rg_enabled) {
        // Inspect the graph before replay can upload or replace a package.
        tex_t pkg = make_tex(&gpu_pool, 771061, 0x5200000, W, H, NVN_FORMAT_RGBA8, 0);
        NvPkg *pk = [NvPkg new];
        pk->tex = tex_mtl(&rt_a);
        pk->view = tex_mtl(&rt_b);
        serial_put(pkg.serial, pk);
        int packaged = 0;
        CHECK(srg_peek_texture(pkg.serial, &packaged) == pk->view && packaged, "Package view takes priority");
        pk->view = nil;
        CHECK(srg_peek_texture(pkg.serial, &packaged) == pk->tex && packaged, "Package resolves its backing texture");
        p_clear_tex ct = {.tex=&pkg, .r={.width=W, .height=H, .depth=1}, .mask=15};
        unsigned heaps = g_image_heap_n;
        g_image_heap_n = heaps + 1;
        dc_reset(&ch);
        emit_op(&ch, OP_CLEAR_TEX, &ct, sizeof ct);
        emit_end(&ch);
        for (int k = 0; k < 4; k++) {
            if (k == 1) pk->sparse = 1;
            if (k == 2) { pk->sparse = 0; pk->tex = nil; }
            if (k == 3) serial_put(pkg.serial, [NSObject new]);
            srg_ingest_submission(ch.p);
            CHECK(g_srg.valid && g_srg.n_nodes == 1 && g_srg.n_edges == 1
                  && g_srg.res[g_srg.edges[0].res_id].is_opaque == (k != 0),
                  "CLEAR_TEX inspects only a materialized, non-sparse Metal texture");
            if (k) CHECK(!(g_srg.edges[0].access & NVN_RG_ACC_FULL_KILL), "Opaque clear cannot kill an earlier store");
        }
        g_image_heap_n = heaps;
        serial_del(pkg.serial);

        // A disabled depth test suppresses writes even with dw set.
        for (int dt = 0; dt <= 1; dt++) {
            dc_reset(&ch);
            emit_rt(&ch, &rt_a, NULL, &rt_d);
            emit_ds(&ch, dt, 1, NVN_DEPTH_FUNC_ALWAYS);
            emit_prog(&ch, &pg_fs_blue, 3);
            emit_draw(&ch, 0, 3);
            emit_end(&ch);
            srg_ingest_submission(ch.p);
            CHECK(g_srg.valid && g_srg.n_nodes == 1 && g_srg.nodes[0].att[0].load_kind == NVN_RG_LOAD_OVERWRITE,
                  "Fullscreen color overwrite is proven");
            CHECK(g_srg.nodes[0].att[8].load_kind == (dt ? NVN_RG_LOAD_OVERWRITE : NVN_RG_LOAD_LOAD),
                  "Depth overwrite requires both dt and dw");
        }
        tex_t layers = make_tex(&gpu_pool, 771062, 0x5400000, W, H, NVN_FORMAT_RGBA8, 0);
        layers.d.target = NVN_TEXTURE_TARGET_2D_ARRAY;
        layers.d.depth = 2;
        nvn_tex_layout(&layers.d, &layers.L);
        CHECK(tex_mtl(&layers) != nil, "Two-slice texture initialized");
        dc_reset(&ch);
        emit_rt(&ch, &layers, NULL, NULL);
        emit_prog(&ch, &pg_fs_blue, 3);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        srg_ingest_submission(ch.p);
        CHECK(g_srg.valid && g_srg.nodes[0].att[0].load_kind == NVN_RG_LOAD_LOAD, "A non-layered draw leaves slice 1 intact");
        for (int ll = 0; ll <= 1; ll++) {
            p_viewports vp = {.n=1, .origin=(ll ? NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT : NVN_WINDOW_ORIGIN_MODE_UPPER_LEFT) + 1};
            vp.v[0][2] = W; vp.v[0][3] = H; vp.v[0][5] = 1;
            poly_st poly = S.poly;
            poly.cull = NVN_FACE_BACK; poly.front = NVN_FRONT_FACE_CCW;
            p_bind_state bs = {.kind=4};
            memcpy(bs.bytes, &poly, sizeof poly);
            dc_reset(&ch);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_op(&ch, OP_VIEWPORTS, &vp, sizeof vp);
            emit_op(&ch, OP_BIND_STATE, &bs, sizeof bs);
            emit_prog(&ch, &pg_fs_blue, 3);
            emit_draw(&ch, 0, 3);
            emit_end(&ch);
            srg_ingest_submission(ch.p);
            CHECK(g_srg.valid && (g_srg.nodes[0].att[0].load_kind == NVN_RG_LOAD_OVERWRITE) == (ll == !!g_queue_origin_ll),
                  "Culling follows the recorded viewport origin");
        }

        // Rebinding one low C2 slot must re-read every array covering it.
        // On the next pass a masked clear precedes the first unchanged draw.
        NvShader *array = mk_sh(lib, @"f_sample_copy", 1, "rg_array");
        array->rf.nb = 1;
        array->rf.b[0] = (nvn_rbind){.kind=NVN_RB_TEXA, .off=DMSH_C2_TEX, .n=2};
        prog_t pg_array;
        reg_prog(&pg_array, 770014, vs_plain, array, nil);
        dc_reset(&ch);
        emit_rt(&ch, &rt_c, NULL, NULL);
        emit_prog(&ch, &pg_array, 3);
        emit_tex1(&ch, 1, 0, 10);
        emit_tex1(&ch, 1, 1, 10);
        emit_draw(&ch, 0, 3);
        emit_tex1(&ch, 1, 0, 11);
        emit_draw(&ch, 0, 3);
        emit_rt(&ch, &rt_c, NULL, &rt_d);
        p_clear_color masked = {.index=0, .mask=1};
        emit_op(&ch, OP_CLEAR_COLOR, &masked, sizeof masked);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        srg_ingest_submission(ch.p);
        CHECK(g_srg.valid && g_srg.n_nodes == 2, "Masked clear opens the second pass");
        for (uint32_t i = 0; i < g_srg.n_nodes; i++) {
            const nvn_rg_node_t *nd = &g_srg.nodes[i];
            unsigned seen = 0;
            for (uint32_t e = nd->edge_lo; e < nd->edge_hi; e++) if (g_srg.edges[e].access & NVN_RG_ACC_READ) {
                uint64_t ser = g_srg.res[g_srg.edges[e].res_id].serial;
                seen |= (ser == rt_a.serial) | ((ser == rt_b.serial) << 1);
            }
            CHECK(seen == 3, "Both low TEXA bindings are visible after rebind and masked clear");
        }
        serial_del(pg_array.serial);

        // A deferred compute binding in a queued command cannot be inspected yet.
        dchain_t tail;
        dc_init(&tail, 4096);
        dc_reset(&ch);
        emit_end(&ch);
        uint64_t handle = 10, rest = (uintptr_t)tail.p;
        p_bind_handles bh = {.stage=5, .n=1, .defer=1, .src=(uintptr_t)&handle};
        emit_op(&tail, OP_BIND_IMG, &bh, sizeof bh);
        emit_prog(&tail, &pg_cs_magic, 0x20);
        emit_ssbo(&tail, 5, 0, (uintptr_t)cpu_mem + 0x1000, 64);
        emit_dispatch(&tail, 1, 1, 1);
        emit_end(&tail);
        mtl_exec_rest(&rest, 1);
        srg_ingest_submission(ch.p);
        mtl_exec_rest(NULL, 0);
        uint32_t rw = NVN_RG_NF_OPAQUE_READ | NVN_RG_NF_OPAQUE_WRITE;
        CHECK(g_srg.valid && g_srg.n_nodes == 1 && (g_srg.nodes[0].flags & rw) == rw, "Deferred compute image is opaque");
        srg_reset_sub();
        dc_free(&tail);

        NvProg *old = [NvProg new], *fresh = [NvProg new];
        srg_programs refs = {0};
        prog_serial_put(770015, old);
        CHECK(srg_peek_prog_ref(770015) == old, "Program cache warmed");
        CHECK(srg_walk_program(&refs, 770015, 0) == (__bridge void *)old, "Walk retains the resolved program");
        prog_serial_put(770015, fresh);
        CHECK(srg_peek_prog_ref(770015) == fresh, "Program generation invalidates a reused serial");
        CHECK(srg_walk_program(&refs, 770015, 1) == (__bridge void *)fresh, "Stage lookup observes a replacement during the walk");
        prog_serial_del(770015);
        CHECK(!srg_peek_prog_ref(770015), "Deleted program does not survive in the graph cache");
        CHECK(!srg_walk_program(&refs, 770015, 0) && refs.collision[1] == fresh,
              "Another stage keeps its reference even after the program was removed");
        mtl_reg_tex(77, &rt_b, NULL);
        nvn_rg_reset(&g_srg, 0, 0);
        int32_t idx = nvn_rg_add_node(&g_srg, NVN_RG_NODE_COMPUTE, ch.p, 0);
        CHECK(srg_add_tid_edge(NULL, idx, 77, NVN_RG_ACC_READ, 0, NULL), "TID cache warmed");
        mtl_reg_tex_gone(77);
        CHECK(!srg_add_tid_edge(NULL, idx, 77, NVN_RG_ACC_READ, 0, NULL), "Gone registration rejects a cached TID");
        mtl_reg_tex(77, NULL, NULL);

        if (ubd_on()) {
            // After a wide dependency set, even an omitted plain read can
            // observe the previous pass. Its binding survives into the next.
            dc_reset(&ch);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 1, 0, 0, 1);
            emit_prog(&ch, &pg_red, 3);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_b, NULL, NULL);
            emit_draw(&ch, 0, 3);
            for (int i = 0; i < 256; ++i) {
                uint64_t update[] = {(uintptr_t)cpu_mem + 16 * i, 8, 0};
                emit_op(&ch, OP_UPDATE_UB, update, sizeof update);
            }
            mtl_reg_tex(77, &rt_a, NULL);
            emit_prog(&ch, &pg_samp_cp, 3);
            emit_tex1(&ch, 1, 0, 77);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_c, NULL, NULL);
            emit_draw(&ch, 0, 3);
            emit_rt(&ch, &rt_a, NULL, NULL);
            emit_clear_c(&ch, 0, 0, 1, 0, 1);
            emit_prog(&ch, &pg_green, 3);
            emit_draw(&ch, 0, 3);
            emit_end(&ch);
            srg_reset_sub();
            srg_ingest_submission(ch.p);
            CHECK(g_srg.valid && g_srg.n_nodes == 4 && (g_srg.nodes[1].flags & NVN_RG_NF_WIDE_READ)
                  && !g_srg.nodes[1].att[0].ov_ok && !g_srg.nodes[0].dead_store_mask,
                  "Summarized reads retain the preceding store and prevent feedback promotion");
            CHECK(g_srg.n_nodes >= 3 && g_srg.nodes[2].edge_lo < g_srg.nodes[2].edge_hi
                  && g_srg.res[g_srg.edges[g_srg.nodes[2].edge_lo].res_id].serial == rt_a.serial,
                  "Next pass resolves the binding from the summarized draw");
            mtl_reg_tex(77, NULL, NULL);
            srg_reset_sub();
        }

        // A direct read-only SSBO is still a WAR dependency, even when
        // the range cannot alias a texture. Only changed slots are emitted.
        NvShader *read_buf = [NvShader new];
        read_buf->stage = 1;
        read_buf->rf.nb = 1;
        read_buf->rf.b[0] = (nvn_rbind){.kind=NVN_RB_SBUFP, .reg=3};
        sd_scan_st bindings = {0};
        bindings.ssbo_copied = 1;
        bindings.ssbo[1][3] = (p_bind_buf){.stage=1, .index=3, .addr=(uintptr_t)cpu_mem, .size=64};
        nvn_rg_reset(&g_srg, 0, 0);
        idx = nvn_rg_add_node(&g_srg, NVN_RG_NODE_PASS, ch.p, 0);
        srg_add_stage_edges(&bindings, idx, 1, read_buf, 0, 0, 1, 0, 1, 0);
        CHECK(!g_srg.n_edges && read_buf->rg_ssbo_mask == 8 && !read_buf->rg_complex_buf,
              "Reflection isolates the direct SSBO slot");
        srg_add_stage_edges(&bindings, idx, 1, read_buf, 0, 0, 1, 0, 8, 0);
        CHECK(g_srg.n_edges == 1 && g_srg.edges[0].access == NVN_RG_ACC_READ
              && g_srg.res[g_srg.edges[0].res_id].mem_lo == (uintptr_t)cpu_mem,
              "A direct SSBO read reaches the hazard solver");

        // Two independent 16 KiB pools share one cache page. Only the
        // second pool backs a buffer texture, so only it emits a read.
        void *page = NULL;
        if (posix_memalign(&page, 65536, 65536)) abort();
        void *other = (uint8_t *)page + 16384;
        mtl_pool_add(page, 16384);
        mtl_pool_add(other, 16384);
        void *mb = NULL;
        uint64_t offset = 0;
        CHECK(mtl_addr((uintptr_t)other, 16384, &mb, &offset), "Second UBO pool resolves");
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                    width:64 height:16 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> view = [(__bridge id<MTLBuffer>)mb newTextureWithDescriptor:td offset:offset bytesPerRow:256];
        CHECK(view != nil, "Second UBO pool backs a texture");
        res_add(view);
        srg_refresh_meta_gens(atomic_load(&g_ser_gen), nvn_sparse_gen(), pool_gen_cur(), 1);
        uint32_t gen = g_srg_buf_meta_gen;
        nvn_rg_reset(&g_srg, 1, 0);
        idx = nvn_rg_add_node(&g_srg, NVN_RG_NODE_PASS, ch.p, 0);
        srg_ubo_emit_if_aliased(idx, (uintptr_t)page, 64, 1);
        CHECK(g_srg.n_edges == 0, "First pool on page is clean");
        srg_ubo_emit_if_aliased(idx, (uintptr_t)other, 64, 1);
        CHECK(g_srg.n_edges == 1 && g_srg.res[g_srg.edges[0].res_id].mem_lo == (uintptr_t)other,
              "Second pool on page has its own alias decision");
        res_remove(view);
        CHECK(mtl_addr((uintptr_t)page, 16384, &mb, &offset), "First UBO pool resolves");
        view = [(__bridge id<MTLBuffer>)mb newTextureWithDescriptor:td offset:offset bytesPerRow:256];
        res_add(view);
        srg_refresh_meta_gens(atomic_load(&g_ser_gen), nvn_sparse_gen(), pool_gen_cur(), 1);
        CHECK(g_srg_buf_meta_gen != gen, "Equal-count buffer texture replacement invalidates page screens");
        srg_ubo_emit_if_aliased(idx, (uintptr_t)page, 64, 1);
        CHECK(g_srg.n_edges == 2, "Replacement now aliases the first pool");
        gen = g_srg_buf_meta_gen;
        mtl_pool_del(page);
        mtl_pool_add(page, 16384);
        srg_refresh_meta_gens(atomic_load(&g_ser_gen), nvn_sparse_gen(), pool_gen_cur(), 1);
        CHECK(g_srg_buf_meta_gen != gen, "Equal-count pool replacement changes the topology generation");
        res_remove(view);
        view = nil;
        mtl_pool_del(other);
        mtl_pool_del(page);
        free(page);

        dc_reset(&ch);
        emit_rt(&ch, &rt_a, NULL, NULL);
        emit_prog(&ch, &pg_red, 3);
        emit_draw(&ch, 0, 3);
        for (int i = 0; i < 65536; i++) emit_op(&ch, OP_BEGIN, NULL, 0);
        emit_draw(&ch, 0, 3);
        emit_end(&ch);
        srg_ingest_submission(ch.p);
        CHECK(!g_srg.valid && g_srg.overflowed && !g_srg_ncmds, "Truncated pass invalidates all proofs and forward reuse");
        srg_reset_sub();
    }

    // Queue 901 changes its compute program while 902 owns the graphics
    // state. Leave separate black strips for the two draws without rebinds.
    for (int k = 0; k < 3; k++) {
        mtl_queue_activate(k == 1 ? 902 : 901);
        if (k == 2) {
            dc_reset(&ch);
            emit_prog(&ch, &pg_cs_magic, 0x20);
            emit_ssbo(&ch, 5, 0, (uintptr_t)cpu_mem + 0x1000, 256);
            emit_dispatch(&ch, 1, 1, 1);
            emit_end(&ch);
            submit_and_wait(&ch);
        }
        dc_reset(&ch);
        if (k < 2) {
            emit_vp(&ch, W, H);
            emit_rt(&ch, k ? &rt_b : &rt_a, NULL, NULL);
            emit_prog(&ch, k ? &pg_blue : &pg_red, 3);
            if (!k) {
                emit_clear_c(&ch, 0, 0, 0, 0, 1);
                emit_scissor(&ch, 0, 0, 32, H);
            }
        }
        emit_draw(&ch, 0, 3);
        if (!k) emit_scissor(&ch, 32, 0, 64, H);
        emit_end(&ch);
        submit_and_wait(&ch);
        if (rg_enabled && k == 2) {
            int32_t rid = g_srg.valid && g_srg.n_nodes == 1 ? g_srg.nodes[0].att[0].res_id : -1;
            CHECK(rid >= 0 && g_srg.res[rid].serial == rt_a.serial, "Lookahead uses the resumed queue's saved target");
        }
    }
    read_rgba8(tex_mtl(&rt_a), W, H, px);
    CHECK(px_eq(px, W, 64, 64, 255, 0, 0, 255) && px_eq(px, W, 112, 64, 0, 0, 0, 255),
          "Queue 901 kept its red program across the compute submission");
    mtl_queue_activate(903);
    dc_reset(&ch);
    emit_prog(&ch, &pg_cs_magic, 0x20);
    emit_end(&ch);
    submit_and_wait(&ch);
    CHECK(g_gfx_owner != g_active_queue && !g_active_queue->has_gfx, "Compute-only queue leaves graphics state in place");
    mtl_queue_forget(903);
    mtl_queue_activate(901);
    dc_reset(&ch);
    emit_scissor(&ch, 96, 0, 32, H);
    emit_draw(&ch, 0, 3);
    emit_end(&ch);
    submit_and_wait(&ch);
    read_rgba8(tex_mtl(&rt_a), W, H, px);
    CHECK(px_eq(px, W, 112, 64, 255, 0, 0, 255), "Queue 901 draws to A after compute queue 903 is destroyed");
    mtl_queue_forget(902);

    // Queue 904 has only compute bindings when the active queue is destroyed.
    uint32_t *cs_dst = (uint32_t *)((uint8_t *)cpu_mem + 0x2000);
    *cs_dst = 0;
    mtl_queue_activate(904);
    dc_reset(&ch);
    emit_prog(&ch, &pg_cs_magic, 0x20);
    emit_ssbo(&ch, 5, 0, (uintptr_t)cs_dst, 256);
    emit_end(&ch);
    submit_and_wait(&ch);
    CHECK(!g_active_queue->gfx_inited, "Queue 904 has never acquired graphics state");
    mtl_queue_activate(901);
    mtl_queue_forget(901);
    mtl_queue_activate(904);
    dc_reset(&ch);
    emit_dispatch(&ch, 1, 1, 1);
    emit_end(&ch);
    submit_and_wait(&ch);
    CHECK(*cs_dst == 0x12345678u, "Queue 904 dispatches without rebinding after queue 901 is destroyed");
    mtl_queue_forget(904);

    dc_free(&ch);
    free(px);
    free(gpu_mem);
    free(cpu_mem);
    printf("t_render_graph (RG=%d): %d checks, %d failed\n", rg_enabled, checks, failed);
    return failed ? 1 : 0;
} }
