// Each tile is rendered through one placement-heap texture and copied through
// its alias before the next tile overwrites it. One visible pixel per draw
// makes a reordered, missing or stale draw observable even in the first tile.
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

#define REQUIRE(c) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
enum { W = 37, H = 27, TILES = 20, SUBS = 4, DRAWS = (W * H + 1) * TILES, ROW = 256 };
typedef struct { uint8_t *bytes; size_t size; nvn_exec_info info; } list;
static void emit(list *l, uint32_t op, const void *payload, size_t n) {
    op_hdr h = {op, (uint32_t)((n + 15) & ~(size_t)7)};
    REQUIRE(l->size + h.size <= (2u << 20));
    memcpy(l->bytes + l->size, &h, 8);
    if (n) memcpy(l->bytes + l->size + 8, payload, n);
    if (g_replay_fast) nvn_exec_note(&l->info, l->bytes + l->size, h, l->size);
    l->size += h.size;
}
#define OP(l, op, type, ...) emit(l, op, &(type){__VA_ARGS__}, sizeof(type))
static void target(list *l, tex_t *t) {
    OP(l, OP_SET_RT, p_set_rt, .n = 1, .color = {t});
    OP(l, OP_VIEWPORTS, p_viewports, .n = 1, .v = {{0, 0, W, t->d.height, 0, 1}});
}
static tex_t surface(pool_t *p, uint64_t serial, unsigned off, unsigned height) {
    tex_t t = {.magic = MAGIC('T','E','X',0), .serial = serial, .mem = p->mem + off, .pool = p, .off = off,
               .d = {.target = NVN_TEXTURE_TARGET_2D, .format = NVN_FORMAT_RGBA8, .width = W, .height = height, .depth = 1, .levels = 1, .samples = 1}};
    nvn_tex_layout(&t.d, &t.L);
    return t;
}
static NvShader *shader(id<MTLLibrary> lib, NSString *name, int stage, int kind) {
    NvShader *s = [NvShader new];
    s->stage = stage;
    s->fn = [lib newFunctionWithName:name];
    REQUIRE(s->fn);
    snprintf(s->key, sizeof s->key, "replay_%s", name.UTF8String);
    if (stage == 1) s->rf.color_known = s->rf.color_mask = 1;
    if (stage == 5) s->rf.tg[0] = s->rf.tg[1] = s->rf.tg[2] = 1;
    if (kind >= 0) {
        s->ae = [s->fn newArgumentEncoderWithBufferIndex:0];
        s->rf.nb = 1;
        s->rf.b[0] = (nvn_rbind){.kind = kind, .dtt = MTLTextureType2D, .dpf = NVN_DPF_FLOAT, .rw = stage == 5};
    }
    return s;
}
static prog_t program(uint64_t serial, NvShader *vs, NvShader *other) {
    NvProg *pr = [NvProg new];
    pr->sh[0] = vs;
    pr->sh[other->stage] = other;
    pr->stages = vs ? 3 : 0x20;
    serial_put(serial, pr);
    return (prog_t){.serial = serial};
}

static const char *source =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "vertex float4 vs(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
    "struct U { constant float4 *c [[id(0)]]; };\n"
    "fragment float4 fs(constant U &a [[buffer(0)]]) { return *a.c; }\n"
    "fragment float4 rev(constant U &a [[buffer(0)]]) { return a.c[0].bgra; }\n"
    "struct T { texture2d<float> t [[id(0)]]; };\n"
    "fragment float4 sampleTile(constant T &a [[buffer(0)]], float4 p [[position]]) { return a.t.read(uint2(p.x, uint(p.y) % 27)); }\n"
    "struct C { device float4 *c [[id(0)]]; };\n"
    "kernel void fillColor(constant C &a [[buffer(0)]]) { *a.c = float4(0,1,0,1); }\n";

static uint64_t cpu_ns(thread_t t) {
    if (!t) return 0;
    thread_basic_info_data_t info;
    mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
    REQUIRE(thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&info, &n) == KERN_SUCCESS);
    return 1000000000ull * (info.user_time.seconds + info.system_time.seconds)
        + 1000ull * (info.user_time.microseconds + info.system_time.microseconds);
}

static void check_image(tex_t *image, id<MTLBuffer> out, const uint8_t expected[][4]) {
    mtl_sub_begin();
    enc_b_copy_texture_buffer(blit(), tex_mtl(image), 0, 0, MTLOriginMake(0,0,0), MTLSizeMake(W,H*TILES,1), out, 0, ROW, ROW*H*TILES);
    REQUIRE(mtl_wait_at(mtl_sub_commit(), 10000000000ull, WS_ALLOC) && !mtl_last_commit_error());
    for (unsigned i = 0; i < W * H * TILES; ++i) {
        const uint8_t *v = (const uint8_t *)out.contents + (i / W) * ROW + (i % W) * 4;
        if (memcmp(v, expected[i], 4)) {
            fprintf(stderr, "pixel %u: got %d,%d,%d,%d expected %d,%d,%d,%d\n", i, v[0],v[1],v[2],v[3],
                    expected[i][0],expected[i][1],expected[i][2],expected[i][3]);
            exit(1);
        }
    }
}

// A redirect, skipped op or reset of the report table invalidates any
// positional prediction. A hint must never manufacture a counter value.
static void check_reports(void) {
    uint64_t words[16] = {0}, addr = (uintptr_t)words + 16;
    rc_note_val(addr, 2, 0);
    REQUIRE(rc_find(addr - 16)->gpu_domain && rc_find(addr + 16)->gpu_domain);
    rc_note_val(addr + 16, 2, 0);
    REQUIRE(rc_find(addr + 32)->gpu_domain);
    REQUIRE(g_replay_fast ? g_rc_ndirty == 2 : !g_rc_dirty && g_rc_dirty_head);
    uint64_t refs[] = {addr, addr + 16};
    rc_predecode(&(nvn_exec_info){.count = 2, .addr = refs});
    g_rc_nlook = 2;
    rc_note_val(addr + 48, 1, 21);
    rc_note_val(addr, 1, 42);
    uint64_t v = 0;
    REQUIRE(rc_value(addr, &v) && v == 42);
    REQUIRE(rc_value(addr + 48, &v) && v == 21);
    g_rc_ilook = 0;
    rc_forget();
    REQUIRE(!rc_find(addr) && !rc_hint(addr));
}

// Same hint, different full keys. Replacing or moving the value must
// never return a pointer that belonged to the previous table generation.
static void check_pipelines(void) {
    nvn_hmap saved = g_pso;
    nvn_hm_init(&g_pso, sizeof(pso_key));
    pso_key a = {0}, b = {0};
    b.logic = 1;
    int x, y;
    nvn_hm_put(&g_pso, &a, &x);
    REQUIRE(pso_draw_lookup(&a) == &x && !pso_draw_lookup(&b));
    nvn_hm_put(&g_pso, &b, &y);
    REQUIRE(pso_draw_lookup(&b) == &y && pso_draw_lookup(&a) == &x);
    nvn_hm_grow(&g_pso);
    REQUIRE(pso_draw_lookup(&a) == &x && nvn_hm_del(&g_pso, &a) == &x);
    REQUIRE(!pso_draw_lookup(&a) && pso_draw_lookup(&b) == &y);
    nvn_hm_put(&g_pso, &b, &x);
    REQUIRE(pso_draw_lookup(&b) == &x);
    free(g_pso.keys); free(g_pso.vals);
    g_pso = saved;
}

static void check_queue(tex_t *image, prog_t *color, uint64_t base) {
    _Alignas(8) uint8_t bytes[8192], control[256];
    NVNdevice device = {0};
    ((dev_t_ *)&device)->origin = NVN_WINDOW_ORIGIN_MODE_UPPER_LEFT;
    NVNcommandBuffer cb = {0};
    *CB(&cb) = (cmd_t){.dev = &device, .cur = bytes, .end = bytes + sizeof bytes,
                       .ctl_mem = control, .ctl_size = sizeof control};
    const NVNtexture *rt = (const NVNtexture *)image;
    const uint64_t ind = base + 256, uniform = base + 512, cond = base + 768, samples = base + 800;
    *(uint32_t *)(uintptr_t)(base + 16) = 1;
    memcpy((void *)(uintptr_t)ind, (uint32_t[]){3, 1, 0, 0}, 16);
    memcpy((void *)(uintptr_t)uniform, (float[]){1, 0, 0, 1}, 16);

    h_nvnCommandBufferBeginRecording(&cb);
    h_nvnCommandBufferDrawArraysIndirect(&cb, NVN_DRAW_PRIMITIVE_TRIANGLES, ind);
    REQUIRE(bytes[0] == OPC_DRAW_IND);
    NVNcommandHandle leaf = h_nvnCommandBufferEndRecording(&cb);
    h_nvnCommandBufferBeginRecording(&cb);
    h_nvnCommandBufferMultiDrawArraysIndirectCount(&cb, NVN_DRAW_PRIMITIVE_TRIANGLES, ind, base, 1, 16);
    h_nvnCommandBufferCallCommands(&cb, 1, &leaf);
    NVNcommandHandle child = h_nvnCommandBufferEndRecording(&cb);
    h_nvnCommandBufferBeginRecording(&cb);
    h_nvnCommandBufferCopyBufferToBuffer(&cb, base + 16, base, 4, 0);
    h_nvnCommandBufferSetRenderTargets(&cb, 1, &rt, NULL, NULL, NULL);
    h_nvnCommandBufferSetViewport(&cb, 0, 0, W, H * TILES);
    h_nvnCommandBufferSetScissor(&cb, 0, 0, 1, 1);
    h_nvnCommandBufferBindProgram(&cb, (const NVNprogram *)color, 3);
    h_nvnCommandBufferBindUniformBuffer(&cb, NVN_SHADER_STAGE_FRAGMENT, 0, uniform, 256);
    h_nvnCommandBufferResetCounter(&cb, NVN_COUNTER_TYPE_SAMPLES_PASSED);
    h_nvnCommandBufferCallCommands(&cb, 1, &child);
    // Close the indirect pass so the direct suffix opens its own pass.
    h_nvnCommandBufferCopyTextureToBuffer(&cb, rt, NULL, &(NVNcopyRegion){0,0,0,1,1,1}, base + 1024, 0);
    h_nvnCommandBufferReportValue(&cb, 1, cond);
    h_nvnCommandBufferReportValue(&cb, 2, cond + 16);
    // Enough operands to exercise parallel lookup on the submitted node.
    enum { SKIPPED = 64 };
    for (int i = 0; i < SKIPPED; ++i) {
        h_nvnCommandBufferSetRenderEnableConditional(&cb, NVN_CONDITIONAL_RENDER_MODE_RENDER_IF_EQUAL, cond);
        h_nvnCommandBufferDrawArrays(&cb, NVN_DRAW_PRIMITIVE_TRIANGLES, 0, 3);
    }
    h_nvnCommandBufferSetRenderEnable(&cb, 1);
    h_nvnCommandBufferDrawArrays(&cb, NVN_DRAW_PRIMITIVE_TRIANGLES, 0, 3);
    h_nvnCommandBufferReportCounter(&cb, NVN_COUNTER_TYPE_SAMPLES_PASSED, samples);
    uint64_t handle = h_nvnCommandBufferEndRecording(&cb);

    // CallCommands splices control pieces. Literal OP_CALL belongs only to
    // non-flat replay, so run the same draws through its return stack too.
    uint8_t *linear = nvn_rec_linear(handle, NULL);
    struct call { op_hdr h; const void *target; op_hdr end; };
    struct call inner = {{OP_CALL, 16}, linear, {OP_END, 8}}, outer = {{OP_CALL, 16}, &inner, {OP_END, 8}};
    uint64_t runs = g_mdx_runs, draws = g_stat_draw;
    mtl_sub_begin();
    mtl_exec((const uint8_t *)&outer);
    REQUIRE(mtl_wait_at(mtl_sub_commit(), 10000000000ull, WS_ALLOC) && !mtl_last_commit_error());
    free(linear);
    REQUIRE(g_mdx_runs > runs && g_stat_draw - draws == 3 && *(uint64_t *)(uintptr_t)samples == 3);

    // Hand replay ownership to the queue worker before taking any uniform
    // snapshots. Feed the indirect count from a separate submission.
    queue_t queue = {.serial = nvn_new_serial()};
    *(uint32_t *)(uintptr_t)(base + 16) = 0;
    h_nvnCommandBufferBeginRecording(&cb);
    h_nvnCommandBufferReportValue(&cb, 1, base + 16);
    uint64_t setup = h_nvnCommandBufferEndRecording(&cb);
    nvn_queue_submit(&queue, 1, &setup);
    nvn_queue_finish(&queue);
    REQUIRE(*(uint64_t *)(uintptr_t)(base + 16) == 1);
    uint64_t batches = g_rc_batches, scans = g_mdx_pre;
    runs = g_mdx_runs; draws = g_stat_draw;
    *(uint64_t *)(uintptr_t)samples = 0;
    *(uint32_t *)(uintptr_t)base = 0;
    nvn_queue_test_hold(1);
    nvn_queue_submit(&queue, 1, &handle);
    pthread_mutex_lock(&nq_mu);
    nq_job *job = nq_get(&queue)->first;
    REQUIRE(job);
    nq_node *n = job->first;
    REQUIRE(n && n->kind == NQ_COMMANDS && !n->next);
    if (g_replay_fast) {
        REQUIRE(n->info.count == 2 * SKIPPED + 3 && n->info.addr[0] == cond && n->info.addr[n->info.count - 1] == samples);
        REQUIRE(n->info.indirect_end < n->length && n->info.indirect_end >= 8 + sizeof(p_draw));
        REQUIRE(((op_hdr *)(n->bytes + n->info.indirect_end))->op == OP_COPY_T2B);
    } else REQUIRE(!n->info.addr && !n->info.count && !n->info.indirect_end);
    pthread_mutex_unlock(&nq_mu);
    nvn_queue_test_hold(0);
    nvn_queue_forget(&queue);
    REQUIRE(!mtl_last_commit_error() && g_mdx_runs > runs && g_stat_draw - draws == 3);
    REQUIRE((g_mdx_pre == scans) == g_replay_fast);
    REQUIRE(g_rc_batches - batches == (g_replay_fast && rec_on() && srg_on()));
    REQUIRE(*(uint64_t *)(uintptr_t)samples == 3 && !g_rc_skip && !g_ret_n);
}

int main(int argc, char **argv) { @autoreleasepool {
    int bench = argc > 1 && !strcmp(argv[1], "--bench");
    setenv("DM_NVN_BARRIER", "game", 0);
    setenv("DM_NVN_CUT", "512", 1);
    setenv("DM_NVN_PASS_SPLIT", "0", 1);
    mtl_init();
    REQUIRE(g_dev && g_q4);
    mtl_pc_claim();
    check_reports();
    check_pipelines();
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:@(source) options:nil error:&err];
    if (!lib) fprintf(stderr, "%s\n", err.description.UTF8String);
    REQUIRE(lib);
    NvShader *vs = shader(lib, @"vs", 0, -1);
    prog_t color[] = {program(71001, vs, shader(lib, @"fs", 1, NVN_RB_CBUF)),
                      program(71002, vs, shader(lib, @"rev", 1, NVN_RB_CBUF))};
    prog_t copy = program(71003, vs, shader(lib, @"sampleTile", 1, NVN_RB_TEX));
    prog_t fill = program(71004, nil, shader(lib, @"fillColor", 5, NVN_RB_SBUFP));
    void *data, *storage;
    REQUIRE(!posix_memalign(&data, 16384, 2u << 20));
    REQUIRE(!posix_memalign(&storage, 16384, 4u << 20));
    memset(data, 0, 2u << 20);
    pool_t pool = {.magic = MAGIC('P','O','O','L'), .mem = storage, .size = 4u << 20,
                   .flags = NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS | NVN_MEMORY_POOL_FLAGS_GPU_CACHED};
    mtl_pool_add_flags(storage, pool.size, pool.flags);
    mtl_pool_add(data, 2u << 20);
    tex_t writer = surface(&pool, 71011, 0, H), reader = surface(&pool, 71012, 0, H);
    tex_t image = surface(&pool, 71013, 1u << 20, H * TILES);
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.storageMode = MTLStorageModePrivate;
    hd.type = MTLHeapTypePlacement;
    hd.size = MAX(65536u, [g_dev heapTextureSizeAndAlignWithDescriptor:td].size);
    id<MTLHeap> heap = [g_dev newHeapWithDescriptor:hd];
    id<MTLTexture> a = [heap newTextureWithDescriptor:td offset:0], b = [heap newTextureWithDescriptor:td offset:0];
    REQUIRE(heap && a && b);
    res_add(heap); res_add(a); res_add(b); res_commit();
    serial_put(writer.serial, a); serial_put(reader.serial, b);
    mtl_reg_tex(15, &reader, NULL);
    g_image_heap_n++;
    list lists[SUBS] = {0};
    for (int i = 0; i < SUBS; ++i) { lists[i].bytes = calloc(1, 2u << 20); REQUIRE(lists[i].bytes); }
    uint8_t expected[W * H * TILES][4];
    uint64_t addr = (uintptr_t)data;
    const unsigned barrier = NVN_BARRIER_ORDER_PRIMITIVES_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT | NVN_BARRIER_INVALIDATE_SHADER_BIT;
    // Clear to transparent black. A frame cannot pass by preserving
    // old pixels, and every draw must overwrite the alpha byte.
    target(&lists[0], &image);
    OP(&lists[0], OP_SCISSOR, p_scissor, .w = W, .h = H * TILES);
    OP(&lists[0], OP_CLEAR_COLOR, p_clear_color, .index = 0, .mask = 15);
    for (unsigned tile = 0; tile < TILES; ++tile) {
        list *l = &lists[tile / (TILES / SUBS)];
        uint64_t gpu_color = addr + 256 * tile;
        OP(l, OP_BIND_PROGRAM, p_bind_program, &fill, 0x20);
        OP(l, OP_BIND_SSBO, p_bind_buf, 5, 0, gpu_color, 256);
        OP(l, OP_DISPATCH, p_dispatch, .x = 1, .y = 1, .z = 1);
        emit(l, OP_BARRIER, &barrier, 4);
        target(l, &writer);
        for (unsigned i = 0; i < W * H; ++i) {
            unsigned pixel = tile * W * H + i, flip = (i / 4) & 1;
            unsigned c = (i * 5 + i / 7) % 7;
            uint64_t u = addr + 0x10000 + (tile * 7 + c) * 256;
            expected[pixel][flip ? 2 : 0] = tile + 1;
            expected[pixel][flip ? 0 : 2] = 32 * (c + 1);
            expected[pixel][3] = 255;
            if (!(i % 11)) {
                u = gpu_color;
                expected[pixel][0] = expected[pixel][2] = 0;
                expected[pixel][1] = 255;
            }
            uint64_t query = addr + 0x20000 + pixel * 32;
            if (!(i % 4)) {
                OP(l, OP_BIND_PROGRAM, p_bind_program, &color[flip], 3);
                *(uint64_t *)(uintptr_t)query = 7;   // nonzero sentinel until the first GPU report
                OP(l, OP_RENDER_COND, p_render_cond, .mode = 1, .addr = query);
                OP(l, OP_RESET_COUNTER, uint64_t, NVN_COUNTER_TYPE_SAMPLES_PASSED);
            }
            OP(l, OP_BIND_UBO, p_bind_buf, 1, 0, u, 256);
            OP(l, OP_SCISSOR, p_scissor, .x = i % W, .y = i / W, .w = 1, .h = 1);
            emit(l, OP_DRAW, &(p_draw){.prim = NVN_DRAW_PRIMITIVE_TRIANGLES, .count = 3, .instances = 1}, offsetof(p_draw, ind));
            if (!(i % 4)) {
                emit(l, OP_REPORT_COUNTER, (uint64_t[]){NVN_COUNTER_TYPE_SAMPLES_PASSED, query}, 16);
                OP(l, OP_RENDER_COND, p_render_cond, .mode = 2);
            }
        }
        emit(l, OP_BARRIER, &barrier, 4);
        target(l, &image);
        OP(l, OP_SCISSOR, p_scissor, .x = 0, .y = tile * H, .w = W, .h = H);
        OP(l, OP_BIND_PROGRAM, p_bind_program, &copy, 3);
        OP(l, OP_BIND_TEX1, p_bind_tex1, 1, 0, 15);
        OP(l, OP_DRAW, p_draw, .prim = NVN_DRAW_PRIMITIVE_TRIANGLES, .count = 3, .instances = 1);
        emit(l, OP_BARRIER, &barrier, 4);
    }
    for (int i = 0; i < SUBS; ++i) emit(&lists[i], OP_END, NULL, 0);

    id<MTLBuffer> out = [g_dev newBufferWithLength:ROW * H * TILES options:MTLResourceStorageModeShared];
    REQUIRE(out);
    res_add(out); res_commit();
    __block thread_t encoder = MACH_PORT_NULL;
    uint64_t wall = 0, replay = 0, encode = 0, graph = 0;
    int frames = bench ? 30 : 2;
    for (int f = -2; f < frames; ++f) { @autoreleasepool {
        memset(data, 0, 256 * TILES);
        // Disjoint red/blue ranges survive the channel swap. Green identifies
        // the frame, including warmup, independently of the tile and pattern.
        for (unsigned t = 0; t < TILES; ++t) {
            for (unsigned c = 0; c < 7; ++c) {
                float *v = (float *)(uintptr_t)(addr + 0x10000 + (t * 7 + c) * 256);
                v[0] = (t + 1) / 255.f; v[1] = (f + 3) / 255.f; v[2] = 32 * (c + 1) / 255.f; v[3] = 1.f;
            }
            if (!bench || f == frames - 1) for (unsigned i = 0; i < W * H; ++i)
                if (i % 11) expected[t * W * H + i][1] = f + 3;
        }
        if (!bench) for (unsigned t = 0; t < TILES; ++t)
            for (unsigned j = 0; j < W * H; j += 4)
                *(uint64_t *)(uintptr_t)(addr + 0x20000 + (t * W * H + j) * 32) = 7;
        mtl_set_frame((uint64_t)(f + 3));
        uint64_t draws = g_stat_draw, cuts = g_cuts, fence = 0, build = g_srg_stats.build_ns;
        uint64_t e0 = cpu_ns(encoder), t0 = bp_now(), c0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        for (int i = 0; i < SUBS; ++i) {
            mtl_sub_begin();
            mtl_exec_flat(lists[i].bytes, lists[i].size, &lists[i].info);
            fence = mtl_sub_commit();
            if (rec_on() && f == -2 && !i) rec_queue_block(^{ encoder = pthread_mach_thread_np(pthread_self()); });
        }
        uint64_t c1 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        rec_drain();
        if (f >= 0) {
            wall += bp_now() - t0; replay += c1 - c0; encode += cpu_ns(encoder) - e0;
            graph += g_srg_stats.build_ns - build;
        }
        REQUIRE(mtl_wait_at(fence, 10000000000ull, WS_ALLOC) && !mtl_last_commit_error());
        REQUIRE(g_stat_draw - draws == DRAWS && g_cuts > cuts);
        REQUIRE(!atomic_load(&g_seg_inflight) && !atomic_load(&g_rx_queued) && !atomic_load(&g_rx_held));
        REQUIRE(!g_cb && !g_rx_cb && !g_rx_enc && !g_rx_npend && g_alloc_n <= ALLOC_MAX);
        REQUIRE(!rec_on() || encoder);
        for (int i = 0; i < g_alloc_n; ++i) REQUIRE(g_alloc4[i] && mtl_fence_done(g_alloc_fence[i]));
        if (!bench || f == frames - 1) {
            for (unsigned t = 0; t < TILES; ++t)
                for (unsigned j = 0; j < W * H; j += 4)
                    REQUIRE(*(uint64_t *)(uintptr_t)(addr + 0x20000 + (t * W * H + j) * 32) == 1);
            check_image(&image, out, expected);
        }
    } }
    REQUIRE((g_rc_batches != 0) == (g_replay_fast && rec_on() && srg_on()));
    if (!bench) check_queue(&image, &color[0], addr + 0x100000);
    printf("t_parallel_replay rg=%d enc=%d fast=%d batches=%llu frames=%d draws=%d pixels=%d wall=%.3f replay=%.3f encode=%.3f graph=%.3f ms/frame\n",
           srg_on(), rec_on(), g_replay_fast, (unsigned long long)g_rc_batches, frames, DRAWS, W * H * TILES, wall / (frames * 1e6), replay / (frames * 1e6),
           encode / (frames * 1e6), graph / (frames * 1e6));
    rec_drain();
    res_remove(out); res_remove(a); res_remove(b); res_remove(heap);
    g_image_heap_n--;
    mtl_reg_tex(15, NULL, NULL);
    mtl_pool_del(data); mtl_pool_del(storage);
    for (int i = 0; i < SUBS; ++i) { free(lists[i].info.addr); free(lists[i].bytes); }
    free(data); free(storage);
    return 0;
} }
