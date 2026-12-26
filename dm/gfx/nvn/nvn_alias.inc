// ---------- Compressed-alias pairs: a block-compressed texture and an uncompressed one over the same storage ----------
// On the Switch a texture of 8- or 16-byte texels, made at a BC texture's storage with its size in 4x4 blocks, is that texture's blocks: a write through either is a write of
// both. Here every NVN texture has a Metal texture of its own, and Metal can neither view a compressed format as an uncompressed one nor place the two formats' textures over the
// same bytes with a known layout, so the host keeps a pair's two textures equal by GPU copies, through a staging buffer (a blit copies between a buffer and either, not between the
// two). The pair is found through the registrations by storage address (g_bcp_idx). Every GPU write of a side goes into the other side's texture after it: a texture or buffer
// copy, a texture clear and a scissored zero clear at once; an image store of a dispatch or a draw (image_prepare: the image bindings the host binds), a render target (a compressed
// one is drawn through its shadow, bcrt_attach) and DrawTexture when the dispatch or the pass has ended (bcp_flush). Before a side is written, it is first filled from the other
// side when that one has a texture and the two have not been made equal since either texture was made (bcp_synced), so a write of a part of it keeps the rest. A side made as a GPU
// texture while the other one has a texture is filled from it (bcp_up_fill), and the CPU's bytes uploaded into a side from its storage go into the other side's texture
// (bcp_up_follow), both in the upload batch. The copies go into storage the CPU can read too (gsb_store), as the host's other GPU writes do. The compressed side is made when the
// uncompressed one is written (it is the side shaders sample); an uncompressed side follows only once it has a texture, and a copy into one that has none goes into the compressed
// texture instead and leaves it none (bc_alias_copy).
// Monster Jam Steel Titans 2 copies: Unreal's runtime virtual texture compresses 264x264 tiles to 66x66 RGBA32UI blocks in a compute shader and copies them into a 1386x1386
// RGBA32UI texture at the storage of its 5544x5544 BC3 tile cache (31 MB it does not make); the arena floor was black. Mortal Kombat 11 stores: BC3CompressTexture's compute shader
// writes 320x270 RGBA32UI blocks through an image over a 1280x1080 BC3 character portrait, which showed colourful static (PR #2802). The fills in the upload batch take the other
// side as the segments before left it: a side made and only read in the segment that wrote the other side reads the write before it (docs/reference/rendering.md). DM_NVN_BC_ALIAS=0
// turns pairs off, for an A/B test
static int bcp_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("DM_NVN_BC_ALIAS"); on = !(e && !strcmp(e, "0")); if (!on) MLOG("DM_NVN_BC_ALIAS=0: textures aliasing compressed ones are written alone (diagnostic)"); }
    return on;
}
// A texture's side of a pair: its bytes a texel or a block (8 or 16), negated for a BC format; 0 for none
static int bcp_kind(const tex_t *t) {
    if (!t->mem || (t->d.target != NVN_TEXTURE_TARGET_2D && t->d.target != NVN_TEXTURE_TARGET_CUBEMAP && t->d.target != NVN_TEXTURE_TARGET_2D_ARRAY)
        || t->d.samples > 1 || (t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) return 0;
    int bw = 0, bh = 0, b = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (b != 8 && b != 16) return 0;
    if (bw == 4 && bh == 4 && nvn_fmt_bc(t->d.format)) return -b;
    return bw == 1 && bh == 1 ? b : 0;
}
static int bcp_match(const tex_t *a, int ka, const tex_t *b, int kb) {   // a (side ka) and b (side kb) are the two sides of one pair
    if (!ka || ka + kb || a->mem != b->mem || a->serial == b->serial) return 0;
    const tex_t *bc = ka < 0 ? a : b, *u = ka < 0 ? b : a;
    if ((bc->d.width + 3) / 4 != u->d.width || (bc->d.height + 3) / 4 != u->d.height) return 0;
    if (bc->d.target == NVN_TEXTURE_TARGET_2D || u->d.target == NVN_TEXTURE_TARGET_2D) return bc->d.target == u->d.target;
    // The six faces of a compressed cubemap or layers of a compressed 2D array can be written through an uncompressed 2D array alias. Match the actual layout of the layers.
    if ((bc->d.target != NVN_TEXTURE_TARGET_CUBEMAP && bc->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) || u->d.target != NVN_TEXTURE_TARGET_2D_ARRAY) return 0;
    if (bc->L.layers != u->L.layers || bc->d.levels != u->d.levels || bc->L.layer_size != u->L.layer_size || nvn_gob_order(&bc->d) != nvn_gob_order(&u->d)) return 0;
    for (unsigned l = 0; l < bc->d.levels; l++) {
        unsigned bh, bd, uh, ud;
        nvn_tex_level_tiles(&bc->d, l, &bh, &bd); nvn_tex_level_tiles(&u->d, l, &uh, &ud);
        if (bh != uh || bd != ud || nvn_tex_level_offset(&bc->d, l) != nvn_tex_level_offset(&u->d, l)
            || nvn_tex_level_gobs(&bc->d, l) != nvn_tex_level_gobs(&u->d, l)
            || (MAX(bc->d.width >> l, 1u) + 3) / 4 != MAX(u->d.width >> l, 1u)
            || (MAX(bc->d.height >> l, 1u) + 3) / 4 != MAX(u->d.height >> l, 1u)) return 0;
    }
    return 1;
}
// Where each texture ID sits in a registration index by storage address (g_bcp_idx, g_ua_reg): the address and the ID's index in that address's cell, so a registration finds
// its ID, or that it is absent, without walking the cell. An ID is in one cell at a time (the callers of bcp_idx / ua_reg_idx take it out of the old one first), and only those
// two functions change the cells, keeping their table up to date. KTGL (Age of Calamity) registers a texture into the next ID of a ring before every bind, up to 28,000 times a
// frame in battle, so a few textures gather thousands of IDs: walking the cell for each registration took about 78% of the game's main thread in a battle (ua_reg_idx) and
// another 15% (bcp_idx), at 17-23 fps with frames of 100-400 ms on an M3 Pro.
typedef struct { const void *mem; uint32_t idx; } id_pos;
typedef struct { id_pos *p; uint32_t n; } id_pos_tab;
static uint32_t id_pos_get(const id_pos_tab *tab, int id_, const void *mem) {   // caller holds the index's lock: the index the table gives for id_ at mem, or ~0u (check it against the cell)
    if (id_ < 0 || (uint32_t)id_ >= tab->n || tab->p[id_].mem != mem) return ~0u;
    return tab->p[id_].idx;
}
static void id_pos_set(id_pos_tab *tab, int id_, const void *mem, uint32_t idx) {   // caller holds the index's lock
    if (id_ < 0) return;
    if ((uint32_t)id_ >= tab->n) {
        uint32_t n = MAX(tab->n * 2, MAX((uint32_t)id_ + 1, 1024u));
        tab->p = realloc_or_die(tab->p, n * sizeof *tab->p, "registration positions by ID");
        memset(tab->p + tab->n, 0, (n - tab->n) * sizeof *tab->p);
        tab->n = n;
    }
    tab->p[id_] = (id_pos){mem, idx};
}
// Storage address and side → the registrations there that can be that side (bcp_kind): each one's ID and a copy of its texture, kept by mtl_reg_tex as an ID changes texture, and by treg_gone
// and a registration made again as its pool's storage goes and comes back. The sides are apart so that a registration or a lookup walks only the other side's: thousands of IDs of a
// ring (id_pos above) are all of one side. It replaced a walk of every registration for each copy into a candidate, which image stores would have
// taken after every dispatch writing an 8- or 16-byte image. Under its own leaf lock, so that a lookup needs no g_rmu: tex_mtl_ (a side made, bcp_up_fill) runs under g_rmu as often as not
typedef struct { int id; tex_t t; } bcp_ent;
typedef struct { uint32_t n, cap; bcp_ent e[]; } bcp_cell;
typedef struct { const void *mem; uint64_t bc; } bcp_side;   // bc: 1 the compressed side, 0 the uncompressed one
static nvn_hmap g_bcp_idx = {.klen = sizeof(bcp_side)};
static id_pos_tab g_bcp_pos;   // under g_bcp_lk
static os_unfair_lock g_bcp_lk = OS_UNFAIR_LOCK_INIT;
static bcp_ent *g_bcp_uncomp; static uint32_t g_nbcp_uncomp, g_cap_bcp_uncomp;   // flat list of registered uncompressed bcp-paired sides, under g_bcp_lk, for O(pairs) g_img_seen_buf checks
static void bcp_uncomp_set(int id_, const tex_t *t, int add) {   // caller holds g_bcp_lk
    for (uint32_t i = 0; i < g_nbcp_uncomp; i++) {
        if (g_bcp_uncomp[i].id == id_) {
            if (add) g_bcp_uncomp[i].t = *t;
            else g_bcp_uncomp[i] = g_bcp_uncomp[--g_nbcp_uncomp];
            return;
        }
    }
    if (!add) return;
    if (g_nbcp_uncomp == g_cap_bcp_uncomp) {
        g_cap_bcp_uncomp = g_cap_bcp_uncomp ? g_cap_bcp_uncomp * 2 : 16;
        g_bcp_uncomp = realloc_or_die(g_bcp_uncomp, (size_t)g_cap_bcp_uncomp * sizeof *g_bcp_uncomp, "uncompressed compressed-alias list");
    }
    g_bcp_uncomp[g_nbcp_uncomp++] = (bcp_ent){id_, *t};
}
static void bcp_idx(int id_, const tex_t *t, int add) {   // caller holds g_rmu (the registration's lock), and takes g_bcp_lk here
    int kt = bcp_kind(t);
    if (!kt) return;
    const bcp_side k = {t->mem, kt < 0}, ko = {t->mem, kt > 0};
    os_unfair_lock_lock(&g_bcp_lk);
    bcp_cell *c = nvn_hm_get(&g_bcp_idx, &k);
    uint32_t i = 0; if (c) { i = id_pos_get(&g_bcp_pos, id_, k.mem); if (i >= c->n || c->e[i].id != id_) i = c->n; }
    if (add) {
        if (!c || i == c->n) {
            if (!c || c->n == c->cap) {
                uint32_t cap = c ? c->cap * 2 : 2; bcp_cell *nc = realloc_or_die(c, sizeof *nc + cap * sizeof nc->e[0], "the compressed-alias index");
                if (!c) nc->n = 0;
                nc->cap = cap; c = nc; nvn_hm_put(&g_bcp_idx, &k, c);
            }
            i = c->n++;
        }
        c->e[i] = (bcp_ent){id_, *t};
        id_pos_set(&g_bcp_pos, id_, k.mem, i);
        const bcp_cell *o = nvn_hm_get(&g_bcp_idx, &ko);
        int paired = 0;
        for (uint32_t j = 0; o && j < o->n; j++) if (bcp_match(t, kt, &o->e[j].t, bcp_kind(&o->e[j].t))) {
            paired = 1;
            if (kt > 0) { bcp_uncomp_set(id_, t, 1); break; }
            bcp_uncomp_set(o->e[j].id, &o->e[j].t, 1);
        }
        if (paired) atomic_fetch_add_explicit(&g_bcp_pair_gen, 1, memory_order_release);
    } else if (c && i < c->n) {
        if (kt > 0) bcp_uncomp_set(id_, t, 0);
        id_pos_set(&g_bcp_pos, id_, NULL, 0);
        c->e[i] = c->e[--c->n];
        if (i < c->n) id_pos_set(&g_bcp_pos, c->e[i].id, k.mem, i);   // the last entry moved into the hole
        if (!c->n) { nvn_hm_del(&g_bcp_idx, &k); free(c); }
    }
    os_unfair_lock_unlock(&g_bcp_lk);
}
// The other side of t's pair as registered (*o): 1 when t has one. Takes g_bcp_lk only, so any thread may ask, holding g_rmu or not
static int bcp_find(const tex_t *t, tex_t *o) {
    if (!g_bcp_idx.n || !bcp_on()) return 0;
    int k = bcp_kind(t); if (!k) return 0;
    int got = 0; const bcp_side key = {t->mem, k > 0};   // the other side
    os_unfair_lock_lock(&g_bcp_lk);
    const bcp_cell *c = nvn_hm_get(&g_bcp_idx, &key);
    for (uint32_t i = 0; c && i < c->n && !got; i++) if (bcp_match(t, k, &c->e[i].t, bcp_kind(&c->e[i].t))) { *o = c->e[i].t; got = 1; }
    os_unfair_lock_unlock(&g_bcp_lk);
    return got;
}
// The host texture a side already has, made by nothing: its serial's, else the shared or packaged one of its storage and description; the base texture of a view
static id<MTLTexture> bcp_have(const tex_t *t) {
    id o = tex_made(t);
    if (!o && t->pool) { alias_key k = tex_alias_key(t); o = own_alias_peek(&k); }   // (sharing is by a pool's storage)
    if (!o && t->pool) {
        NvPkg *pk = pkg_shared(t);
        if (pk) o = pkg_snapshot(pk, 1, NULL);
        if (pk && !o && on_sub_thread()) o = tex_mtl(t);   // Empty needs the full upload, including edge snapshots
    }
    if (![o conformsToProtocol:@protocol(MTLTexture)]) return nil;
    id<MTLTexture> m = o; while (m.parentTexture) m = m.parentTexture;
    return m;
}
// Whether two host textures were last made equal to each other (each holds the other's address, compared and never followed: a texture made again is another texture)
static char g_bcp_key;
static int bcp_synced(id<MTLTexture> a, id<MTLTexture> b) { NSValue *v = objc_getAssociatedObject(a, &g_bcp_key); return v && v.pointerValue == (__bridge void *)b; }
static void bcp_mark(id<MTLTexture> a, id<MTLTexture> b) {
    objc_setAssociatedObject(a, &g_bcp_key, [NSValue valueWithPointer:(__bridge void *)b], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    objc_setAssociatedObject(b, &g_bcp_key, [NSValue valueWithPointer:(__bridge void *)a], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}
static uint64_t g_bc_alias_n, g_bcp_copies, g_bcp_fills, g_bcp_ups;   // copies into an uncompressed side that went into the compressed texture; writes copied into the other side; sides filled before a write; upload-batch copies (bcp_up_blocks)
// Blocks [fx, fx + nx) x [fy, fy + ny) of level fl of `from` going to level tl of `to` at block (tx, ty), clipped to both levels. A block is a unit of the pair's bytes: a compressed
// texture's 4x4 pixels and the other texture's one texel of the same size; of two uncompressed textures, a texel of the wider format and as many of the narrower one side by side.
// 0 when the two cannot be copied (formats, levels); 1 with *g filled, g->img 0 when the region lies outside a level
enum { BCP_WHOLE = 1 << 30 };   // a region's block count meaning "to the level's edge"
typedef struct { MTLOrigin fo, too; MTLSize fs, ts; NSUInteger row, img; } bcp_geo;
static int bcp_geom(id<MTLTexture> from, unsigned fl, NSUInteger fx, NSUInteger fy, NSUInteger nx, NSUInteger ny, id<MTLTexture> to, unsigned tl, NSUInteger tx, NSUInteger ty, bcp_geo *g) {
    int fc = mtl_fmt_block(from.pixelFormat), tc = mtl_fmt_block(to.pixelFormat);
    size_t fb = fc ? (size_t)bc_block_bytes(from.pixelFormat) : mtl_pf_bytes(from.pixelFormat), tb = tc ? (size_t)bc_block_bytes(to.pixelFormat) : mtl_pf_bytes(to.pixelFormat), ub = MAX(fb, tb);
    if ((fc && tc) || !fb || !tb || ub % fb || ub % tb || ((fc || tc) && (fb != tb || (ub != 8 && ub != 16))) || mtl_fmt_depth(from.pixelFormat) || mtl_fmt_depth(to.pixelFormat)
        || fl >= from.mipmapLevelCount || tl >= to.mipmapLevelCount) return 0;
    *g = (bcp_geo){0};
    NSUInteger fux = fc ? 4 : ub / fb, fuy = fc ? 4 : 1, tux = tc ? 4 : ub / tb, tuy = tc ? 4 : 1;   // a block's texels on each side
    NSUInteger fw = MAX(from.width >> fl, (NSUInteger)1), fh = MAX(from.height >> fl, (NSUInteger)1), tw = MAX(to.width >> tl, (NSUInteger)1), th = MAX(to.height >> tl, (NSUInteger)1);
    if (!fc && !tc && ((fw % fux) || (tw % tux) || fw * fb != tw * tb)) return 0;
    NSUInteger fbw = (fw + fux - 1) / fux, fbh = (fh + fuy - 1) / fuy, tbw = (tw + tux - 1) / tux, tbh = (th + tuy - 1) / tuy;   // the levels in blocks
    if (fx >= fbw || fy >= fbh || tx >= tbw || ty >= tbh) return 1;
    nx = MIN(nx, MIN(fbw - fx, tbw - tx)); ny = MIN(ny, MIN(fbh - fy, tbh - ty));
    if (!nx || !ny) return 1;
    g->row = nx * ub; g->img = g->row * ny;
    g->fo = MTLOriginMake(fx * fux, fy * fuy, 0); g->too = MTLOriginMake(tx * tux, ty * tuy, 0);
    g->fs = MTLSizeMake(MIN(nx * fux, fw - fx * fux), MIN(ny * fuy, fh - fy * fuy), 1);   // a compressed region may end in a partial block only at the level's edge
    g->ts = MTLSizeMake(MIN(nx * tux, tw - tx * tux), MIN(ny * tuy, th - ty * tuy), 1);
    return 1;
}
// The copy in the replay's own command order: in the copy encoder behind its barrier (blit), through a private staging buffer every copy reuses (blit orders each after the one before),
// with the forms without options: deferred encoding (DM_NVN_ENC_THREAD, on by default on iOS) records only those (nvn_rec.h RO_C_COPY_TB / RO_C_COPY_BT); with options it stopped the
// host. 0 when the two cannot be copied (bcp_geom, no staging buffer), else 1, also when the region lies outside a level
static int bcp_blocks(id<MTLTexture> from, unsigned fl, unsigned fz, NSUInteger fx, NSUInteger fy, NSUInteger nx, NSUInteger ny, id<MTLTexture> to, unsigned tl, unsigned tz, NSUInteger tx, NSUInteger ty) {
    bcp_geo g; if (!bcp_geom(from, fl, fx, fy, nx, ny, to, tl, tx, ty, &g)) return 0;
    if (!g.img) return 1;
    static id<MTLBuffer> st;   // kept resident from copy to copy, replaced (deferred) by a larger one
    if (!st || st.length < g.img) {
        if (st) defer_obj_release(st);
        st = [g_dev newBufferWithLength:g.img options:MTLResourceStorageModePrivate];
        if (!st) { RED_ONCE(156, "compressed alias copy: no %#lx-byte staging buffer", (unsigned long)g.img); return 0; }
        res_add(st);
    }
    if (__builtin_expect(q2_active_sub(), 0)) {
        q2_haz_note_read(from);
        q2_haz_note_write(to);
        q2_haz_note_write_key((uintptr_t)(__bridge void *)st);
    }
    enc_b_copy_texture_buffer(blit(), from, fz, fl, g.fo, g.fs, st, 0, g.row, g.img);
    enc_b_copy_buffer_texture(blit(), st, 0, g.row, g.img, g.ts, to, tz, tl, g.too);
    return 1;
}
// The backing textures are 2D or 2D arrays, including all six faces of a cubemap.
static NSUInteger bcp_slices(id<MTLTexture> a, id<MTLTexture> b) { return MIN(a.arrayLength, b.arrayLength); }
// Every shared subresource of `from` into `to` in the upload batch, which the GPU runs before the replay's segment that follows (as a texture's fill from its storage, tex_init_fill):
// a side made where no copy may be encoded in the replay's order (a texture binding resolved inside a render pass), and a side the CPU's bytes were uploaded into. Submit thread only
static int bcp_up_blocks(id<MTLTexture> from, id<MTLTexture> to) {
    if (!atomic_load(&g_sub_thread_set) || !on_sub_thread()) return 0;   // the upload batch belongs to the submit thread
    NSUInteger levels = MIN(from.mipmapLevelCount, to.mipmapLevelCount), slices = bcp_slices(from, to);
    for (unsigned l = 0; l < levels; l++) {
        bcp_geo g; if (!bcp_geom(from, l, 0, 0, BCP_WHOLE, BCP_WHOLE, to, l, 0, 0, &g) || !g.img) return 0;
        if (slices) tex_wf_note_tex(to);
        for (unsigned s = 0; s < slices; s++) {
            up_begin(); size_t off = 0; id<MTLBuffer> sb = up_alloc(g.img, &off); up_begin();
            up_t2b_add(from, s, l, g.fo, g.fs, sb, off, g.row, g.img);
            up_blit_add_at(sb, off, g.row, g.img, g.ts, to, s, l, g.too); g_up_blits[g_nup_blits - 1].bar = 1;
            g_up_reuse = 1;
            [g_up_texs addObject:to];
        }
    }
    if (!g_cb) up_flush();
    g_bcp_ups++;
    return 1;
}
// Before a GPU write of side t into its host texture m: m is filled from the other side's texture when they are not equal yet. 1 when t has a pair (*o its other side)
static int bcp_before(const tex_t *t, id<MTLTexture> mt, tex_t *o) {
    if (!mt || !bcp_find(t, o)) return 0;
    id<MTLTexture> m = mt; while (m.parentTexture) m = m.parentTexture;
    id<MTLTexture> om = bcp_have(o);
    if (om && om != m && !bcp_synced(m, om)) {
        NSUInteger levels = MIN(m.mipmapLevelCount, om.mipmapLevelCount), slices = bcp_slices(m, om);
        for (unsigned l = 0; l < levels; l++) for (unsigned s = 0; s < slices; s++)
            if (!bcp_blocks(om, l, s, 0, 0, BCP_WHOLE, BCP_WHOLE, m, l, s, 0, 0)) return 1;
        bcp_mark(m, om);
        if (!g_bcp_fills++) MLOG("compressed alias: ser=%llu (%ux%u format %#x) filled from ser=%llu (%ux%u format %#x) before its first write", (unsigned long long)t->serial, t->d.width, t->d.height,
                                 t->d.format, (unsigned long long)o->serial, o->d.width, o->d.height, o->d.format);
        PD("t compressed alias fill: ser=%llu from ser=%llu", (unsigned long long)t->serial, (unsigned long long)o->serial);
    }
    return 1;
}
// After a GPU write of side t: the written blocks of its level `level` go into the other side's level of the same number. r: the written region in t's own texels (blocks of an
// uncompressed side, pixels of a compressed one), starting at face `first`; NULL for the whole level across all faces
static void bcp_after_to(const tex_t *t, const tex_t *op, unsigned level, unsigned first, const NVNcopyRegion *r) {
    tex_t o = *op;
    id<MTLTexture> m = bcp_have(t); if (!m) return;
    int to_bc = bcp_kind(&o) < 0;
    id<MTLTexture> om = to_bc ? tex_mtl_replay(&o) : bcp_have(&o);   // the compressed side is made (shaders sample it); an uncompressed one follows only a texture it has
    while (om.parentTexture) om = om.parentTexture;
    if (!om || om == m) return;
    NSUInteger bx = 0, by = 0, nx = BCP_WHOLE, ny = BCP_WHOLE, end = bcp_slices(m, om);
    if (r) {
        if (r->xoffset < 0 || r->yoffset < 0 || r->width <= 0 || r->height <= 0 || r->depth < 0) return;
        if (to_bc) { bx = (NSUInteger)r->xoffset; by = (NSUInteger)r->yoffset; nx = (NSUInteger)r->width; ny = (NSUInteger)r->height; }
        else { bx = (NSUInteger)r->xoffset / 4; by = (NSUInteger)r->yoffset / 4; nx = ((NSUInteger)r->xoffset + r->width + 3) / 4 - bx; ny = ((NSUInteger)r->yoffset + r->height + 3) / 4 - by; }
        end = MIN(end, (NSUInteger)first + MAX(r->depth, 1));
    }
    bcp_geo g;
    if (first >= end || !bcp_geom(m, level, bx, by, nx, ny, om, level, bx, by, &g) || !g.img) return;
    for (unsigned s = first; s < end; s++)
        if (!bcp_blocks(m, level, s, bx, by, nx, ny, om, level, s, bx, by)) return;
    if (!r && m.mipmapLevelCount == 1 && om.mipmapLevelCount == 1) bcp_mark(m, om);
    // Into storage the CPU can read, as every GPU write the host stores there (gsb_store): a write through the other side that is not stored itself (an image store) reaches the
    // storage this way, and a compressed side taken from its storage, re-uploaded when the CPU writes nearby, keeps it (gsb_held, mtl_tex_cpu_rewritten)
    gsb_store(&o, om, level, first, (unsigned)(end - first), &(NVNcopyRegion){(int)g.too.x, (int)g.too.y, 0, (int)g.ts.width, (int)g.ts.height, (int)(end - first)});
    if (!g_bcp_copies++) MLOG("compressed alias: a GPU write of ser=%llu (%ux%u format %#x) goes into ser=%llu (%ux%u format %#x), level %u%s", (unsigned long long)t->serial, t->d.width, t->d.height,
                              t->d.format, (unsigned long long)o.serial, o.d.width, o.d.height, o.d.format, level, r ? "" : ", whole");
    PD("t compressed alias: ser=%llu → ser=%llu level %u blocks %lu,%lu size %lux%lu", (unsigned long long)t->serial, (unsigned long long)o.serial, level, (unsigned long)bx, (unsigned long)by,
       (unsigned long)MIN(nx, (NSUInteger)99999), (unsigned long)MIN(ny, (NSUInteger)99999));
}
static void bcp_after(const tex_t *t, unsigned level, unsigned first, const NVNcopyRegion *r) { tex_t o; if (bcp_find(t, &o)) bcp_after_to(t, &o, level, first, r); }
// A side's host texture just made as a GPU texture (tex_mtl_, before its fill from storage or zeros): filled from the other side's texture when that one has one, as the storage
// holds those bytes on the console. A side made where no copy may run in the replay's order (a texture binding resolved for a draw inside a render pass) and read before its first
// write saw what it was made with. The fill runs in the upload batch, so it takes the other side as the segments before this one left it; a write of the other side earlier in
// the same segment is not in it. Not marked equal for that reason: the side's first write fills it again in the replay's order (bcp_before)
static int bcp_up_fill(const tex_t *t, id<MTLTexture> mt) {
    tex_t o; if (!mt || !bcp_find(t, &o)) return 0;
    id<MTLTexture> om = bcp_have(&o), m = mt; while (m.parentTexture) m = m.parentTexture;
    if (!om || om == m || !bcp_up_blocks(om, m)) return 0;
    static int nl; if (nl++ < 4) MLOG("compressed alias: ser=%llu (%ux%u format %#x) made after ser=%llu (%ux%u format %#x): filled from it in the upload batch", (unsigned long long)t->serial,
                                    t->d.width, t->d.height, t->d.format, (unsigned long long)o.serial, o.d.width, o.d.height, o.d.format);
    return 1;
}
// A side the CPU's bytes were uploaded into from its storage (a packaged texture, at its first use or after the CPU wrote its pages): the other side's texture, when it has one,
// takes them too, in the same upload batch. On the console the CPU's write is a write of both; an uncompressed side the shaders write is a GPU texture, never taken from its
// storage (tex_storage_ok), and kept its old bytes
static void bcp_up_follow(const tex_t *t, id<MTLTexture> mt) {
    tex_t o; if (!mt || !bcp_find(t, &o)) return;
    id<MTLTexture> om = bcp_have(&o), m = mt; while (m.parentTexture) m = m.parentTexture;
    if (!om || om == m || !bcp_up_blocks(m, om)) return;
    static int nl; if (nl++ < 4) MLOG("compressed alias: the CPU's bytes uploaded into ser=%llu (%ux%u format %#x) go into ser=%llu (%ux%u format %#x) in the upload batch", (unsigned long long)t->serial,
                                    t->d.width, t->d.height, t->d.format, (unsigned long long)o.serial, o.d.width, o.d.height, o.d.format);
}
// Writes that land later in command order: image stores of a dispatch or a draw, render targets. Each side is filled before (bcp_before), and copied into the other side when the
// dispatch or the render pass has ended (bcp_flush from dispatch and rp_end_at), once however often the pass wrote it
enum { BCP_PEND = 16 };
static struct { tex_t written, other; uint32_t levels; } g_bcp_pend[BCP_PEND];   // pair found when noted: the flush runs in rp_end_at and may hold g_rmu
static void bcp_wrote(const tex_t *t, id<MTLTexture> m, unsigned level) {
    if (!g_bcp_idx.n || level >= 32 || !bcp_kind(t)) return;
    tex_t o; if (!bcp_before(t, m, &o)) return;
    uint32_t bit = 1u << level;
    for (int i = 0; i < g_nbcp; i++) if (g_bcp_pend[i].written.serial == t->serial && g_bcp_pend[i].written.mem == t->mem) { g_bcp_pend[i].levels |= bit; return; }
    if (g_nbcp == BCP_PEND) { RED_ONCE(202, "compressed alias: more than %d sides written in one pass; ser=%llu is not copied into its other side", BCP_PEND, (unsigned long long)t->serial); return; }
    g_bcp_pend[g_nbcp++] = (typeof(g_bcp_pend[0])){*t, o, bit};
}
static void bcp_flush(void) {
    int n = g_nbcp; g_nbcp = 0;
    for (int i = 0; i < n; i++) for (uint32_t levels = g_bcp_pend[i].levels; levels; levels &= levels - 1)
        bcp_after_to(&g_bcp_pend[i].written, &g_bcp_pend[i].other, (unsigned)__builtin_ctz(levels), 0, NULL);
}
// Propagate GPU writes to uncompressed compressed-alias textures observed via g_img_seen_buf (dm_pool_mark on writable
// non-buffer bindless image pools). Only runs outside a render pass and without g_rmu; O(registered paired uncompressed sides).
static void bcp_img_seen_scan(void) {
    if (!g_img_seen_buf || !g_bcp_idx.n || g_enc || !g_cb || !bcp_on()) return;
    _Atomic uint32_t *w = (_Atomic uint32_t *)g_img_seen_buf.contents;
    tex_t hits[16]; int nh = 0;
    os_unfair_lock_lock(&g_bcp_lk);
    for (uint32_t i = 0; i < g_nbcp_uncomp && nh < 16; i++) {
        int id_ = g_bcp_uncomp[i].id;
        if (id_ < 0 || (uint32_t)id_ >= POOL_SEEN_WORDS * 32u) continue;
        uint32_t bit = 1u << ((uint32_t)id_ & 31u);
        uint32_t word = atomic_load_explicit(w + ((uint32_t)id_ >> 5), memory_order_relaxed);
        if (!(word & bit)) continue;
        atomic_fetch_and_explicit(w + ((uint32_t)id_ >> 5), ~bit, memory_order_relaxed);
        hits[nh++] = g_bcp_uncomp[i].t;
    }
    os_unfair_lock_unlock(&g_bcp_lk);
    for (int i = 0; i < nh; i++) {
        tex_t o;
        if (!bcp_find(&hits[i], &o)) continue;
        unsigned nl = MAX(hits[i].d.levels, 1u);
        for (unsigned lv = 0; lv < nl; lv++) bcp_after_to(&hits[i], &o, lv, 0, NULL);
    }
}
// A plain copy into an uncompressed side that either has no texture of its own (Monster Jam's caches) or lacks the destination mip level (an uncompressed block view declares the
// compressed texture's levels, more than Metal allows for its smaller size: TIEBREAK's 64x32x2 RGBA32UI declares the 9 levels of a 256x128 BC texture while Metal gives it 7,
// GitHub issue #3593). The blocks go straight into the compressed side's level, layer by layer, and into storage the CPU can read (gsb_store), without making an alias texture or
// losing tail levels to tex_level_ok. Runs before copy_t2t makes the destination's texture. Returns 1 when it took the copy
static uint64_t g_bc_alias_tail_n;
static int bc_alias_copy(const p_copy_t2t *c, id<MTLTexture> s, unsigned sl, unsigned sz0, unsigned dl, unsigned dz0) {
    const tex_t *dt = c->dst; tex_t o;
    if (!dt || !c->src || c->src->d.target == 2 || (c->flags & ~NVN_COPY_FLAGS_ENGINE_2D_BIT) || mtl_fmt_block(s.pixelFormat) || s.sampleCount != 1) return 0;
    int nz = c->sr.depth ? c->sr.depth : 1;
    if (c->sr.width != c->dr.width || c->sr.height != c->dr.height || nz <= 0 || nz != (c->dr.depth ? c->dr.depth : 1) || c->sr.width <= 0 || c->sr.height <= 0
        || c->sr.xoffset < 0 || c->sr.yoffset < 0 || c->sr.zoffset < 0 || c->dr.xoffset < 0 || c->dr.yoffset < 0 || c->dr.zoffset < 0) return 0;
    if (!g_bcp_idx.n || bcp_kind(dt) <= 0 || dl >= MAX(dt->d.levels, 1u) || !bcp_find(dt, &o)) return 0;
    id<MTLTexture> have = bcp_have(dt);
    if (have && dl < have.mipmapLevelCount) return 0;   // an already-backed alias that holds dl takes the copy, and its pair follows (bcp_after)
    id<MTLTexture> bc = tex_mtl_replay(&o); while (bc.parentTexture) bc = bc.parentTexture;
    bcp_geo g;
    if (!bc || dl >= bc.mipmapLevelCount
        || (NSUInteger)sz0 + (NSUInteger)c->sr.zoffset + (NSUInteger)nz > s.arrayLength
        || (NSUInteger)dz0 + (NSUInteger)c->dr.zoffset + (NSUInteger)nz > bc.arrayLength
        || !bcp_geom(s, sl, (NSUInteger)c->sr.xoffset, (NSUInteger)c->sr.yoffset, (NSUInteger)c->sr.width, (NSUInteger)c->sr.height, bc, dl, (NSUInteger)c->dr.xoffset, (NSUInteger)c->dr.yoffset, &g)) return 0;
    for (int z = 0; z < nz; z++)
        if (!bcp_blocks(s, sl, sz0 + (unsigned)c->sr.zoffset + (unsigned)z, (NSUInteger)c->sr.xoffset, (NSUInteger)c->sr.yoffset, (NSUInteger)c->sr.width, (NSUInteger)c->sr.height,
                        bc, dl, dz0 + (unsigned)c->dr.zoffset + (unsigned)z, (NSUInteger)c->dr.xoffset, (NSUInteger)c->dr.yoffset)) return z > 0;
    sparse_gpu_wrote(&o); tu_wrote(bc);
    if (g.img) gsb_store(&o, bc, dl, dz0 + (unsigned)c->dr.zoffset, (unsigned)nz, &(NVNcopyRegion){(int)g.too.x, (int)g.too.y, 0, (int)g.ts.width, (int)g.ts.height, nz});   // into storage the CPU can read, as copy_t2t stores its destination
    if (have && !g_bc_alias_tail_n++) MLOG("texture copy into level %u of a texture aliasing a compressed one, beyond the %lu levels its size holds: %dx%d texels (serial %llu) go into blocks %d,%d of compressed serial %llu's level %u",
                                           dl, (unsigned long)have.mipmapLevelCount, c->sr.width, c->sr.height, (unsigned long long)dt->serial, c->dr.xoffset, c->dr.yoffset, (unsigned long long)o.serial, dl);
    if (!g_bc_alias_n++) MLOG("texture copy into a texture aliasing a compressed one: %dx%d texels of Metal format %lu (serial %llu) go into blocks %d,%d of compressed serial %llu (format %lu, level %u)",
                              c->sr.width, c->sr.height, (unsigned long)s.pixelFormat, (unsigned long long)dt->serial, c->dr.xoffset, c->dr.yoffset, (unsigned long long)o.serial, (unsigned long)bc.pixelFormat, dl);
    PD("t compressed alias: dst=%llu lv%u → ser=%llu at blocks %d,%d size %dx%dx%d", dt->serial, dl, o.serial, c->dr.xoffset, c->dr.yoffset, c->sr.width, c->sr.height, nz);
    return 1;
}
// ---------- Demand-driven uncompressed storage aliases: copy-on-read across uncompressed 2D formats at shared guest storage ----------
// On the Switch, two 2D single-sample block-linear uncompressed colour textures at the same storage address whose row byte widths (width * bytes/texel) and heights match share the
// exact same Tegra GOB rows: Ocarina of Time 1.0.0's NDSR upscaler stores through an R8 image four times as wide as the RGBA8 texture its next pass reads, then stores through an
// R32UI image that the final pass reads as RGB9E5 at storage the scene also uses as R11G11B10F. Metal forbids format views across different texel sizes, and eagerly copying on every
// write wastes whole-level copies on reused transient targets (e.g. 1.1.1's 1080p R11G11B10F scene target sharing storage with RGB9E5/R32UI). Instead, we record the latest writer
// per storage address in O(1) at write time (zero GPU copies), and copy level 0 through bcp_blocks lazily only when a different compatible format at that storage is actually read
// (or partially written, or read-write / atomic-imaged, or write-only imaged after a whole-level clear). Compressed-alias pairs (bcp_*) stay separate so compressed-partner selection
// is never shadowed by uncompressed aliases. DM_NVN_BC_ALIAS=0 disables both for A/B tests.
@interface NvUaStamp : NSObject { @public const void *mem; uint64_t gen; } @end
@implementation NvUaStamp @end
static char g_ua_stamp_key;
// Park a completed, unheld single-tenant rh_texture directly in g_rh while keeping both mt and its heap resident in g_res.
// Returns 1 if parked (or already parked — caller skips res_remove(mt)), 0 to fall back to normal res_remove + heap-only recycling.
static int rh_try_park_tex(id<MTLTexture> mt, NSArray<NvDeferredRelease *> *ready, NSUInteger idx) {
    uint64_t ws = g_dev ? (uint64_t)g_dev.recommendedMaxWorkingSetSize : 0;
    if (!sw_on(rh_mode()) || atomic_load_explicit(&g_mp_cur, memory_order_relaxed) >= (TARGET_OS_IPHONE ? 1 : 2)
        || res_budget_pressure(res_alloc_bytes_total(), ws) >= 2
        || !mt || mt.parentTexture || mt.buffer || mt.isSparse) return 0;
    NvRecycledHeap *ow = objc_getAssociatedObject(mt, &g_rh_owner_key);
    if (!ow || !ow->heap || !ow->has_key || atomic_load_explicit(&ow->aliased, memory_order_acquire)) return 0;
    if (objc_getAssociatedObject(mt, &g_image_heap_owner_key) || objc_getAssociatedObject(mt, &g_pair_key)
        || objc_getAssociatedObject(mt, &g_atomic_raw_key) || objc_getAssociatedObject(mt, &g_bcp_key)
        || objc_getAssociatedObject(mt, &g_sp_key)) return 0;
    // Defer parking if mt appears again later in this drain batch (duplicate retirement) or if any still-in-flight entry in g_deferred references mt or a view rooted at mt.
    for (NSUInteger j = idx + 1, rn = ready.count; j < rn; j++) {
        if (ready[j]->object == mt) return 0;
    }
    int in_def = 0;
    pthread_mutex_lock(&g_deferred_mu);
    for (NvDeferredRelease *x in g_deferred) {
        id xo = x->object;
        if (!xo) continue;
        if (xo == mt) { in_def = 1; break; }
        if ([xo conformsToProtocol:@protocol(MTLTexture)]) {
            id<MTLTexture> rt = (id<MTLTexture>)xo;
            while (rt.parentTexture) rt = rt.parentTexture;
            if (rt == mt) { in_def = 1; break; }
        }
    }
    pthread_mutex_unlock(&g_deferred_mu);
    if (in_def) return 0;
    // Verify no cached child views remain in g_vc without risking completion-handler stalls on g_rmu.
    // Most transient render targets never cache views in g_vc; skip the trylock completely when has_vc == 0.
    if (atomic_load_explicit(&ow->has_vc, memory_order_acquire)) {
        if (!os_unfair_lock_trylock(&g_rmu)) return 0;
        uint64_t va = vc_addr(mt);
        int has_vc = g_vc.n && nvn_hm_get(&g_vc, &va) != NULL;
        os_unfair_lock_unlock(&g_rmu);
        if (has_vc) return 0;
        atomic_store_explicit(&ow->has_vc, 0, memory_order_release);
    }
    if (atomic_exchange_explicit(&ow->parked, 1, memory_order_acq_rel)) return 1;
    // Scrub all per-identity state on mt before returning it to the resident pool.
    objc_setAssociatedObject(mt, &g_ua_stamp_key, nil, OBJC_ASSOCIATION_ASSIGN);
    objc_setAssociatedObject(mt, &g_tex_meta_key, nil, OBJC_ASSOCIATION_ASSIGN);
    objc_setAssociatedObject(mt, &g_bcrt_gpu_key, nil, OBJC_ASSOCIATION_ASSIGN);
    tu_forget(mt);
    uint64_t df = ready[idx]->fence;
    uint64_t done = atomic_load_explicit(&g_done, memory_order_acquire);
    int rh_hot_keep = !small_working_set(ws) && res_budget_pressure(res_alloc_bytes_total(), ws) == 0 && !mp_is_hot();
    uint8_t is_vol = rh_hot_keep ? 0 : (uint8_t)nvn_purgeable_rh_mark_volatile(ow->heap, mt, df, done);
    rh_ent e = {0};
    e.heap = (void *)CFBridgingRetain(ow->heap);
    e.tex = (void *)CFBridgingRetain(mt);
    e.size = ow->heap.size;
    e.t = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    e.done_fence = df;
    e.key = ow->desc_key;
    e.has_tex = 1;
    e.is_volatile = is_vol;
    os_unfair_lock_lock(&g_rh_lk);
    if (g_rh_n == g_rh_cap) { g_rh_cap = g_rh_cap ? 2 * g_rh_cap : 64; g_rh = realloc_or_die(g_rh, g_rh_cap * sizeof *g_rh, "the recycled texture heaps"); }
    g_rh[g_rh_n++] = e; g_rh_bytes += e.size; atomic_store_explicit(&g_rh_bytes_a, g_rh_bytes, memory_order_relaxed);
    os_unfair_lock_unlock(&g_rh_lk);
    return 1;
}
typedef struct {
    const void *mem, *pool;
    tex_t t;
    void *root;          // writer's root MTLTexture address at write time (identity compare only, never dereferenced)
    int bpp;             // bytes per texel: 1, 2, 4, 8 or 16
    uint64_t gen;
    uint64_t bar, sub;   // g_fb_bar and g_sub_serial at write time (~0ull bar for CPU uploads, visible immediately)
    uint64_t hot_gen;    // g_ua_reg_seen when has_alias and g_ua_hot bits for mem were last synced
    uint8_t is_clear, zero_clear, bdirty, bsynced, has_alias;
} ua_entry;
typedef struct { int id; int bpp; nvn_texdesc d; } ua_reg_ent;
typedef struct { uint32_t n, cap, non_comp_n; ua_reg_ent e[]; } ua_reg_cell;
static nvn_hmap g_ua_reg = {.klen = sizeof(const void *)};   // under leaf lock g_ua_reg_lk (never taken before g_rmu): t->mem → live registered uncompressed 2D textures
static os_unfair_lock g_ua_reg_lk = OS_UNFAIR_LOCK_INIT;
static _Atomic uint64_t g_ua_reg_gen;                        // bumped when g_ua_reg changes
static id_pos_tab g_ua_pos;                                  // under g_ua_reg_lk: each ID's place in g_ua_reg (id_pos)
// Registration changes since the replay thread last looked (under g_ua_reg_lk): ua_hot_refresh brings g_ua_hot up to date from these alone. A game that registers textures
// over written storage all the time (Mario Kart World: about 46 changes a frame, 1,800 writer entries) otherwise pays a walk of every writer entry for each draw that follows a change.
enum { UA_REG_EV = 128 };
typedef struct { const void *mem; int id; } ua_reg_ev;
static ua_reg_ev g_ua_reg_ev[UA_REG_EV];
static uint32_t g_nua_reg_ev;
static int g_ua_reg_ev_over;                                 // more changes than the list holds: the next refresh walks every writer entry
enum { UA_RSN_DIRECT = 0, UA_RSN_CLEAR = 1, UA_RSN_BINDLESS = 2, UA_RSN_N = 3 };
static nvn_hmap g_ua_wr = {.klen = sizeof(const void *)};   // replay-thread-only: t->mem → malloc'd ua_entry
static _Atomic uint64_t g_ua_bits[64];                      // 4096-bit bloom filter of keys in g_ua_wr (set on replay thread, tested by ua_reg_idx to avoid spurious refreshes)
static uint64_t *g_ua_hot;                                  // bitmap of the registered tids whose storage a compatible texture of another format wrote last (replay-thread-only);
static uint32_t g_ua_hot_words;                             // it grows to the highest such ID: Mario Kart World's IDs pass 65,536, and a fixed bitmap had to call every ID above it hot
static uint32_t g_ua_hot_n;
static uint64_t g_ua_reg_seen;
static uint64_t g_ua_gen;
static const void **g_ua_bdirty; static uint32_t g_nua_bdirty, g_cua_bdirty;
static os_unfair_lock g_ua_drop_lk = OS_UNFAIR_LOCK_INIT;
static const void **g_ua_drops; static uint32_t g_nua_drops, g_cua_drops;
static _Atomic uint32_t g_ua_drop_n;
static inline uint32_t ua_bit_idx(const void *mem) { return (uint32_t)((((uintptr_t)mem >> 8) * 11400714819323198485ull) >> 52); }
static inline int ua_bit_test(const void *mem) { uint32_t h = ua_bit_idx(mem); return (int)((atomic_load_explicit(&g_ua_bits[h >> 6], memory_order_relaxed) >> (h & 63)) & 1); }
static inline void ua_bit_set(const void *mem) { uint32_t h = ua_bit_idx(mem); atomic_fetch_or_explicit(&g_ua_bits[h >> 6], 1ull << (h & 63), memory_order_relaxed); }
static inline int ua_hot_test(int tid) {
    return tid >= 0 && ((unsigned)tid >> 6) < g_ua_hot_words && ((g_ua_hot[(unsigned)tid >> 6] >> (tid & 63)) & 1);
}
static inline void ua_hot_mark(int tid) {
    if (tid < 0) return;
    uint32_t w = (unsigned)tid >> 6;
    if (w >= g_ua_hot_words) {
        uint32_t nw = MAX(g_ua_hot_words * 2, MAX(w + 1, 1024u));
        g_ua_hot = realloc_or_die(g_ua_hot, nw * sizeof *g_ua_hot, "uncompressed alias hot IDs");
        memset(g_ua_hot + g_ua_hot_words, 0, (nw - g_ua_hot_words) * sizeof *g_ua_hot);
        g_ua_hot_words = nw;
    }
    uint64_t m = 1ull << (tid & 63);
    if (!(g_ua_hot[w] & m)) { g_ua_hot[w] |= m; g_ua_hot_n++; }
}
static inline void ua_hot_clear(int tid) {
    if (tid < 0 || ((unsigned)tid >> 6) >= g_ua_hot_words) return;
    uint64_t m = 1ull << (tid & 63);
    if (g_ua_hot[(unsigned)tid >> 6] & m) { g_ua_hot[(unsigned)tid >> 6] &= ~m; g_ua_hot_n--; }
}
static int ua_kind_desc(const nvn_texdesc *d) {
    if (!d || d->target != NVN_TEXTURE_TARGET_2D || d->samples > 1 || (d->flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET)) || fmt_depth(d->format)) return 0;
    int bw = 0, bh = 0, b = nvn_fmt_bpb(d->format, &bw, &bh);
    return bw == 1 && bh == 1 && b && !(b & (b - 1)) && b <= 16 ? b : 0;
}
static int ua_kind(const tex_t *t) { return t && t->mem ? ua_kind_desc(&t->d) : 0; }
static void ua_reg_changed_locked(const void *mem, int id_) {   // caller holds g_ua_reg_lk: a registration at written storage came or went
    if (g_nua_reg_ev == UA_REG_EV) g_ua_reg_ev_over = 1;
    else g_ua_reg_ev[g_nua_reg_ev++] = (ua_reg_ev){mem, id_};
    atomic_fetch_add_explicit(&g_ua_reg_gen, 1, memory_order_release);
}
static uint32_t ua_reg_find(const ua_reg_cell *c, const void *mem, int id_) {   // caller holds g_ua_reg_lk: id_'s index in c (the cell at mem), or c->n when it is not there
    if (!c) return 0;
    uint32_t i = id_pos_get(&g_ua_pos, id_, mem);
    return i < c->n && c->e[i].id == id_ ? i : c->n;
}
static void ua_reg_idx(int id_, const tex_t *t, int add) {   // caller holds g_rmu; takes leaf lock g_ua_reg_lk
    int bpp = ua_kind(t); if (!bpp) return;
    const void *k = t->mem;
    os_unfair_lock_lock(&g_ua_reg_lk);
    ua_reg_cell *c = nvn_hm_get(&g_ua_reg, &k);
    uint32_t i = ua_reg_find(c, k, id_);
    if (add) {
        if (!c || i == c->n) {
            if (!c || c->n == c->cap) {
                uint32_t cap = c ? c->cap * 2 : 2;
                ua_reg_cell *nc = realloc_or_die(c, sizeof *nc + cap * sizeof nc->e[0], "uncompressed alias registration index");
                if (!c) { nc->n = 0; nc->non_comp_n = 0; }
                nc->cap = cap; c = nc; nvn_hm_put(&g_ua_reg, &k, c);
            }
            i = c->n++;
            if (!(t->d.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE)) c->non_comp_n++;
        } else {
            uint32_t was_nc = !(c->e[i].d.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE);
            uint32_t now_nc = !(t->d.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE);
            c->non_comp_n = c->non_comp_n - was_nc + now_nc;
        }
        c->e[i] = (ua_reg_ent){.id = id_, .bpp = bpp, .d = t->d};
        id_pos_set(&g_ua_pos, id_, k, i);
        if (ua_bit_test(k)) ua_reg_changed_locked(k, id_);
    } else if (c && i < c->n) {
        if (!(c->e[i].d.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE) && c->non_comp_n) c->non_comp_n--;
        id_pos_set(&g_ua_pos, id_, NULL, 0);
        c->e[i] = c->e[--c->n];
        if (i < c->n) id_pos_set(&g_ua_pos, c->e[i].id, k, i);   // the last entry moved into the hole
        if (!c->n) { nvn_hm_del(&g_ua_reg, &k); free(c); }
        if (ua_bit_test(k)) ua_reg_changed_locked(k, id_);
    }
    os_unfair_lock_unlock(&g_ua_reg_lk);
}
static int ua_compat_desc(const nvn_texdesc *a, int ba, const nvn_texdesc *b, int bb) {
    // Hardware delta-color-compression tags are format-specific on Tegra; two distinct COMPRESSIBLE
    // textures of different formats over the same pool address are transient render-graph aliases,
    // not bit-reinterpretation views (sRGB/linear twins already share one Metal texture).
    if ((a->flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE) && (b->flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE)) return 0;
    return ba > 0 && bb > 0 && a->format != b->format && (uint64_t)a->width * (uint64_t)ba == (uint64_t)b->width * (uint64_t)bb && a->height == b->height;
}
// An ID is registered at one storage address (ua_reg_idx takes it out of the old one first), so the writer at that address alone decides its bit: a registration that
// does not match the latest writer has its bit cleared, which also drops the bit of a texture whose storage was written again in its own format.
static int ua_hot_add_locked(const ua_entry *w) {   // caller holds g_ua_reg_lk; returns 1 if any registered compatible alias exists at w->mem
    const ua_reg_cell *c = nvn_hm_get(&g_ua_reg, &w->mem);
    if (!c) return 0;
    if ((w->t.d.flags & NVN_TEXTURE_FLAGS_COMPRESSIBLE) && !c->non_comp_n && !g_ua_hot_n) return 0;
    int any = 0;
    for (uint32_t k = 0; k < c->n; k++) {
        if (!ua_compat_desc(&w->t.d, w->bpp, &c->e[k].d, c->e[k].bpp)) { ua_hot_clear(c->e[k].id); continue; }
        ua_hot_mark(c->e[k].id);
        any = 1;
    }
    return any;
}
static void ua_bdirty_push(ua_entry *e) {
    if (e->bdirty) return;
    e->bdirty = 1;
    if (g_nua_bdirty == g_cua_bdirty) { g_cua_bdirty = g_cua_bdirty ? g_cua_bdirty * 2 : 32; g_ua_bdirty = realloc_or_die(g_ua_bdirty, g_cua_bdirty * sizeof *g_ua_bdirty, "uncompressed alias bindless list"); }
    g_ua_bdirty[g_nua_bdirty++] = e->mem;
}
// Brings g_ua_hot up to date with the registration index (caller holds g_ua_reg_lk). Everything that sets bits from the index runs this first (ua_hot_refresh before a
// read, ua_note_write before it marks its storage's aliases), so a change is never applied over a bit a later state of the index already set.
static void ua_hot_catch_up_locked(void) {
    int whole = g_ua_reg_ev_over || g_ua_reg_seen == ~0ull;   // ~0: ua_drain_drops took writer entries away
    g_ua_reg_seen = atomic_load_explicit(&g_ua_reg_gen, memory_order_relaxed);   // changes are made under this lock
    if (!whole) {
        // only the registrations that changed: each ID's bit follows what is registered now at that address and the writer there (an ID that left has none);
        // a writer that gained a compatible alias is offered to the bindless tables again, as the whole walk does for every writer with one
        for (uint32_t i = 0; i < g_nua_reg_ev; i++) {
            const ua_reg_ev *v = &g_ua_reg_ev[i];
            ua_hot_clear(v->id);
            const ua_reg_cell *c = nvn_hm_get(&g_ua_reg, &v->mem);
            uint32_t k = ua_reg_find(c, v->mem, v->id);
            ua_entry *w = nvn_hm_get(&g_ua_wr, &v->mem);
            if (w) w->hot_gen = ~0ull;
            if (!c || k == c->n) continue;
            if (!w || !ua_compat_desc(&w->t.d, w->bpp, &c->e[k].d, c->e[k].bpp)) continue;
            ua_hot_mark(v->id);
            w->has_alias = 1;
            w->bsynced = 0; ua_bdirty_push(w);
        }
        g_nua_reg_ev = 0;
        return;
    }
    g_nua_reg_ev = 0; g_ua_reg_ev_over = 0;
    if (g_ua_hot_n) { memset(g_ua_hot, 0, g_ua_hot_words * sizeof *g_ua_hot); g_ua_hot_n = 0; }
    for (uint32_t i = 0; i < g_ua_wr.cap; i++) {
        ua_entry *e = g_ua_wr.vals[i];
        if (!e) continue;
        int ha = ua_hot_add_locked(e);
        e->has_alias = (uint8_t)ha;
        e->hot_gen = g_ua_reg_seen;
        if (ha) { e->bsynced = 0; ua_bdirty_push(e); }
    }
}
static void ua_hot_refresh(void) {
    if (atomic_load_explicit(&g_ua_reg_gen, memory_order_acquire) == g_ua_reg_seen) return;
    os_unfair_lock_lock(&g_ua_reg_lk);
    ua_hot_catch_up_locked();
    os_unfair_lock_unlock(&g_ua_reg_lk);
}
static void ua_drop_pool(const void *pool) {
    if (!pool) return;
    os_unfair_lock_lock(&g_ua_drop_lk);
    if (g_nua_drops == g_cua_drops) { g_cua_drops = g_cua_drops ? g_cua_drops * 2 : 16; g_ua_drops = realloc_or_die(g_ua_drops, g_cua_drops * sizeof *g_ua_drops, "uncompressed alias pool drops"); }
    g_ua_drops[g_nua_drops++] = pool;
    atomic_fetch_add_explicit(&g_ua_drop_n, 1, memory_order_release);
    os_unfair_lock_unlock(&g_ua_drop_lk);
}
static void ua_drain_drops(void) {
    if (!atomic_load_explicit(&g_ua_drop_n, memory_order_acquire)) return;
    const void *local[32]; uint32_t n = 0; const void **heap = NULL;
    os_unfair_lock_lock(&g_ua_drop_lk);
    n = g_nua_drops;
    if (n <= 32) { if (n) memcpy(local, g_ua_drops, n * sizeof *local); }
    else { heap = malloc(n * sizeof *heap); if (heap) memcpy(heap, g_ua_drops, n * sizeof *heap); else n = 0; }
    g_nua_drops = 0; atomic_store_explicit(&g_ua_drop_n, 0, memory_order_relaxed);
    os_unfair_lock_unlock(&g_ua_drop_lk);
    const void *const *pools = heap ? heap : local;
    int removed = 0;
    for (uint32_t i = 0; i < g_ua_wr.cap;) {
        ua_entry *e = g_ua_wr.vals[i];
        if (!e) { i++; continue; }
        int hit = 0; for (uint32_t j = 0; j < n && !hit; j++) hit = e->pool == pools[j];
        if (hit) { const void *k = e->mem; free(nvn_hm_del(&g_ua_wr, &k)); removed = 1; }
        else i++;
    }
    if (removed) {
        for (int i = 0; i < 64; i++) atomic_store_explicit(&g_ua_bits[i], 0, memory_order_relaxed);
        g_nua_bdirty = 0;
        for (uint32_t i = 0; i < g_ua_wr.cap; i++) {
            ua_entry *e = g_ua_wr.vals[i]; if (!e) continue;
            ua_bit_set(e->mem);
            if (e->bdirty) {
                if (g_nua_bdirty == g_cua_bdirty) { g_cua_bdirty = g_cua_bdirty ? g_cua_bdirty * 2 : 32; g_ua_bdirty = realloc_or_die(g_ua_bdirty, g_cua_bdirty * sizeof *g_ua_bdirty, "uncompressed alias bindless list"); }
                g_ua_bdirty[g_nua_bdirty++] = e->mem;
            }
        }
        g_ua_reg_seen = ~0ull;
    }
    free(heap);
}
static void ua_upgrade(id<MTLTexture> old_base, id<MTLTexture> new_base) {
    if (!old_base || !new_base || old_base == new_base) return;
    NvUaStamp *st = objc_getAssociatedObject(old_base, &g_ua_stamp_key);
    if (st) {
        NvUaStamp *ns = [NvUaStamp new]; ns->mem = st->mem; ns->gen = st->gen;
        objc_setAssociatedObject(new_base, &g_ua_stamp_key, ns, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    if (!atomic_load(&g_sub_thread_set) || !on_sub_thread()) return;
    void *ob = (__bridge void *)old_base, *nb = (__bridge void *)new_base;
    for (uint32_t i = 0; i < g_ua_wr.cap; i++) {
        ua_entry *e = g_ua_wr.vals[i];
        if (e && e->root == ob) e->root = nb;
    }
}
static void ua_stamp_set(id<MTLTexture> rm, const void *mem, uint64_t gen) {
    NvUaStamp *st = objc_getAssociatedObject(rm, &g_ua_stamp_key);
    if (!st) { st = [NvUaStamp new]; objc_setAssociatedObject(rm, &g_ua_stamp_key, st, OBJC_ASSOCIATION_RETAIN_NONATOMIC); }
    st->mem = mem; st->gen = gen;
}
enum { UA_PEND = 64 };
typedef struct { tex_t t; uint64_t bar; uint8_t from_rt, cleared, zero_clear; } ua_pend_ent;
static ua_pend_ent g_ua_pend[UA_PEND];
static void ua_sync_tex(const tex_t *r, id<MTLTexture> rm0, const ua_entry *w0, int reason) {
    if (!bcp_on() || !rm0 || !w0 || !g_cb) return;
    // Snapshot *w0 before any rp_end() / ua_drain_drops(), which can free or mutate g_ua_wr entries.
    ua_entry w = *w0;
    id<MTLTexture> rm = rm0; while (rm.parentTexture) rm = rm.parentTexture;
    if ((__bridge void *)rm == w.root) return;
    NvUaStamp *st = objc_getAssociatedObject(rm, &g_ua_stamp_key);
    if (st && st->mem == w.mem && st->gen == w.gen) return;
    // If a render pass is open and this sync will blit (or the pass has pending writes at w.mem),
    // end the pass before choosing what to copy so ua_flush(1) / ua_drain_drops() publish the
    // pass's final writer at w.mem first. Also refresh from g_ua_wr in case an earlier sync in
    // the same batch already ended the pass and updated g_ua_wr[w.mem].
    if (g_enc) {
        int pend_hit = 0;
        for (int i = 0; i < g_nua_pend && !pend_hit; i++) pend_hit = g_ua_pend[i].t.mem == w.mem;
        id<MTLTexture> wm0 = w.zero_clear ? nil : bcp_have(&w.t);
        int will_blit = w.zero_clear ? (mtl_pf_bytes(rm.pixelFormat) != 0) : (wm0 && wm0 != rm && fam_is_valid(wm0));
        if (!will_blit && !pend_hit) return;
        g_blit_splits++;
        rp_end();
    }
    ua_drain_drops();
    const ua_entry *now = nvn_hm_get(&g_ua_wr, &w.mem);
    if (!now) return;
    w = *now;
    if ((__bridge void *)rm == w.root) return;
    if (reason == UA_RSN_CLEAR && !w.is_clear) return;
    if (r && !ua_compat_desc(&w.t.d, w.bpp, &r->d, ua_kind_desc(&r->d))) return;
    st = objc_getAssociatedObject(rm, &g_ua_stamp_key);
    if (st && st->mem == w.mem && st->gen == w.gen) return;
    if (w.zero_clear) {
        size_t bpp = mtl_pf_bytes(rm.pixelFormat);
        size_t row = (size_t)rm.width * bpp;
        id<MTLBuffer> zb = bpp ? zero_buf(row) : nil;
        if (!zb) return;
        q2_haz_note_write(rm);
        NSUInteger step = MAX((NSUInteger)1, MIN(rm.height, (NSUInteger)(zb.length / row)));
        for (NSUInteger y = 0; y < rm.height; y += step) {
            NSUInteger n = MIN(step, rm.height - y);
            enc_b_copy_buffer_texture(blit(), zb, 0, row, row * n, MTLSizeMake(rm.width, n, 1), rm, 0, 0, MTLOriginMake(0, y, 0));
        }
        atomic_fetch_add_explicit(&g_ua_zero_fills, 1, memory_order_relaxed);
    } else {
        id<MTLTexture> wm = bcp_have(&w.t);
        if (!wm || wm == rm || !fam_is_valid(wm)) return;
        if (!bcp_blocks(wm, 0, 0, 0, 0, BCP_WHOLE, BCP_WHOLE, rm, 0, 0, 0, 0)) return;
    }
    ua_stamp_set(rm, w.mem, w.gen);
    fam_mark_valid(rm);
    if (r) gsb_store(r, rm, 0, 0, 1, &(NVNcopyRegion){0, 0, 0, (int)rm.width, (int)rm.height, 1});
    atomic_fetch_add_explicit(&g_ua_copies, 1, memory_order_relaxed);
    if (reason >= 0 && reason < UA_RSN_N) atomic_fetch_add_explicit(&g_ua_copies_by[reason], 1, memory_order_relaxed);
    static int nl;
    if (nl++ < 8) {
        static const char *const rn[UA_RSN_N] = {"read", "clear-before-write", "bindless"};
        MLOG("uncompressed alias (%s%s): ser=%llu (%ux%u format %#x) → ser=%llu (%ux%u format %#x)", rn[reason >= 0 && reason < UA_RSN_N ? reason : 0],
             w.zero_clear ? ", zero-fill" : "", (unsigned long long)w.t.serial, w.t.d.width, w.t.d.height, w.t.d.format,
             r ? (unsigned long long)r->serial : 0ull, r ? r->d.width : (unsigned)rm.width, r ? r->d.height : (unsigned)rm.height, r ? r->d.format : 0u);
    }
    PD("t uncompressed alias (%d%s): ser=%llu → ser=%llu %lux%lu", reason, w.zero_clear ? ",z" : "", (unsigned long long)w.t.serial, r ? (unsigned long long)r->serial : 0ull, (unsigned long)rm.width, (unsigned long)rm.height);
}
static void ua_before_read(const tex_t *t, id<MTLTexture> mt) {
    if (!bcp_on() || !t || !t->mem) return;
    ua_drain_drops();
    if (!g_ua_wr.n || !ua_bit_test(t->mem)) return;
    int bpp = ua_kind(t); if (!bpp) return;
    const ua_entry *w = nvn_hm_get(&g_ua_wr, &t->mem);
    if (!w || !ua_compat_desc(&w->t.d, w->bpp, &t->d, bpp)) return;
    const ua_entry ws = *w;
    id<MTLTexture> rm = mt ? mt : tex_mtl_replay(t);
    ua_sync_tex(t, rm, &ws, UA_RSN_DIRECT);
}
static void ua_before_write_only(const tex_t *t, id<MTLTexture> mt) {
    if (!bcp_on() || !t || !t->mem) return;
    ua_drain_drops();
    if (!g_ua_wr.n || !ua_bit_test(t->mem)) return;
    int bpp = ua_kind(t); if (!bpp) return;
    const ua_entry *w = nvn_hm_get(&g_ua_wr, &t->mem);
    if (!w || !w->is_clear || !ua_compat_desc(&w->t.d, w->bpp, &t->d, bpp)) return;
    const ua_entry ws = *w;
    id<MTLTexture> rm = mt ? mt : tex_mtl_replay(t);
    ua_sync_tex(t, rm, &ws, UA_RSN_CLEAR);
}
static void ua_note_write_ex(const tex_t *t, id<MTLTexture> mt0, int is_clear, int zero_clear, uint64_t bar) {
    if (bar != ~0ull) tex_wf_note_id(mt0);
    if (!bcp_on() || !t || !t->mem || !mt0) return;
    if (!atomic_load(&g_sub_thread_set) || !on_sub_thread()) return;
    ua_drain_drops();
    int bpp = ua_kind(t); if (!bpp) return;
    id<MTLTexture> mt = mt0; while (mt.parentTexture) mt = mt.parentTexture;
    ua_entry *e = nvn_hm_get(&g_ua_wr, &t->mem);
    int is_new = (e == NULL);
    int same_desc = !is_new && e->t.d.format == t->d.format && e->t.d.width == t->d.width && e->t.d.height == t->d.height
        && ((e->t.d.flags ^ t->d.flags) & NVN_TEXTURE_FLAGS_COMPRESSIBLE) == 0 && e->bpp == bpp;
    if (is_new) {
        e = calloc(1, sizeof *e);
        if (!e) MDIE("uncompressed alias writer entry");
        e->mem = t->mem;
        e->hot_gen = ~0ull;
        nvn_hm_put(&g_ua_wr, &e->mem, e);
        ua_bit_set(e->mem);
    }
    e->pool = t->pool; e->t = *t; e->root = (__bridge void *)mt; e->bpp = bpp; e->gen = ++g_ua_gen;
    e->bar = bar; e->sub = g_sub_serial;
    e->is_clear = (uint8_t)(is_clear != 0); e->zero_clear = (uint8_t)(is_clear && zero_clear); e->bsynced = 0;
    NvUaStamp *st = objc_getAssociatedObject(mt, &g_ua_stamp_key);
    if (st) { st->mem = e->mem; st->gen = e->gen; }
    uint64_t rgen = atomic_load_explicit(&g_ua_reg_gen, memory_order_acquire);
    if (same_desc && rgen == g_ua_reg_seen && e->hot_gen == rgen) {
        if (e->has_alias) ua_bdirty_push(e);
        return;
    }
    os_unfair_lock_lock(&g_ua_reg_lk);
    if (g_nua_reg_ev || g_ua_reg_ev_over || g_ua_reg_seen == ~0ull) ua_hot_catch_up_locked();
    int has_alias = ua_hot_add_locked(e);
    e->has_alias = (uint8_t)has_alias;
    e->hot_gen = g_ua_reg_seen;
    os_unfair_lock_unlock(&g_ua_reg_lk);
    if (has_alias) ua_bdirty_push(e);
}
static void ua_note_write(const tex_t *t, id<MTLTexture> mt0, int is_clear, int zero_clear) { ua_note_write_ex(t, mt0, is_clear, zero_clear, g_fb_bar); }
static void ua_note_cpu_write(const tex_t *t, id<MTLTexture> mt0) { ua_note_write_ex(t, mt0, 0, 0, ~0ull); }
static void ua_pend_add(const tex_t *t, id<MTLTexture> mt, int from_rt, int cleared, int zero_clear, uint64_t bar) {
    if (!bcp_on() || !t || !t->mem || !mt || !ua_kind(t)) return;
    for (int i = 0; i < g_nua_pend; i++) {
        if (g_ua_pend[i].t.serial == t->serial && g_ua_pend[i].t.mem == t->mem && g_ua_pend[i].from_rt == from_rt) {
            g_ua_pend[i].cleared |= (uint8_t)(cleared != 0);
            g_ua_pend[i].zero_clear &= (uint8_t)(zero_clear != 0);
            g_ua_pend[i].bar = bar;
            return;
        }
    }
    if (g_nua_pend == UA_PEND) { RED_ONCE(203, "uncompressed alias: more than %d targets written in one pass; ser=%llu is not tracked", UA_PEND, (unsigned long long)t->serial); return; }
    g_ua_pend[g_nua_pend++] = (ua_pend_ent){.t = *t, .bar = bar, .from_rt = (uint8_t)(from_rt != 0), .cleared = (uint8_t)(cleared != 0), .zero_clear = (uint8_t)(cleared && zero_clear)};
}
static void ua_flush(int from_pass) {
    int n = g_nua_pend; g_nua_pend = 0;
    int clear_only = from_pass && g_stat_draw == g_ua_rp_draws;
    for (int i = 0; i < n; i++) {
        const ua_pend_ent *p = &g_ua_pend[i];
        if (p->from_rt && !p->cleared && clear_only) continue;   // loaded render attachment with zero draws wrote nothing
        id<MTLTexture> m = bcp_have(&p->t);
        if (!m) continue;
        int ic = p->from_rt && p->cleared && clear_only;
        uint64_t bar = p->from_rt ? (clear_only ? p->bar : g_ua_rp_bar) : p->bar;
        ua_note_write_ex(&p->t, m, ic, ic && p->zero_clear, bar);
    }
}
static int ua_active_rt_mem(const void *mem) {
    if (!mem || !R.has_rt || (g_active_queue && g_gfx_owner != g_active_queue)) return 0;
    for (int i = 0; i < R.rt.n && i < 8; i++) {
        if (!R.rt.color[i] || R.rt.color[i]->mem != mem) continue;
        if (R.rt.has_cview[i] && R.rt.cview[i].set_levels && R.rt.cview[i].base_level) continue;
        return 1;
    }
    return 0;
}
static void ua_prepare_bindless(uint8_t bmask, int in_draw) {
    if (!bcp_on() || !bmask || !g_nua_bdirty) return;
    ua_drain_drops();
    uint32_t nb = g_nua_bdirty;
    const void *local[32]; const void **list = nb <= 32 ? local : malloc(nb * sizeof *list);
    if (!list) return;
    memcpy(list, g_ua_bdirty, nb * sizeof *list);
    g_nua_bdirty = 0;
    struct { tex_t t; ua_entry w; } bh[32]; int nbh = 0;
    os_unfair_lock_lock(&g_rmu);
    if (g_seen_buf) { int pw = g_pool_walk; g_pool_walk = 1; pool_seen_scan(); g_pool_walk = pw; }
    for (uint32_t i = 0; i < nb; i++) {
        ua_entry *w = nvn_hm_get(&g_ua_wr, &list[i]);
        if (!w) continue;
        // Do not sync a texture's storage to bindless aliases while it is an active level-0 colour attachment of the current draw:
        // ua_sync_tex's blit() would end the open pass, ua_flush(1) would immediately re-mark the same attachment dirty with a newer gen,
        // and every subsequent bindless draw in the pass would repeat the blit and collapse the pass into one-draw passes.
        // Leave it dirty so the first draw or dispatch after rendering to this target finishes syncs it once.
        if (in_draw && ua_active_rt_mem(w->mem)) {
            g_ua_bdirty[g_nua_bdirty++] = w->mem;
            continue;
        }
        // A GPU write in the current submission is not visible through bindless pools until a
        // cache-invalidating barrier (g_fb_bar) or a new submission (g_sub_serial).
        if (w->bar == g_fb_bar && w->sub == g_sub_serial) {
            g_ua_bdirty[g_nua_bdirty++] = w->mem;
            continue;
        }
        if (!(bmask & (uint8_t)~w->bsynced)) {
            g_ua_bdirty[g_nua_bdirty++] = w->mem;
            continue;
        }
        os_unfair_lock_lock(&g_ua_reg_lk);
        ua_reg_cell *c = nvn_hm_get(&g_ua_reg, &w->mem);
        int cids[32]; int ncids = 0;
        for (uint32_t k = 0; c && k < c->n && ncids < 32; k++) {
            if (ua_compat_desc(&w->t.d, w->bpp, &c->e[k].d, c->e[k].bpp)) cids[ncids++] = c->e[k].id;
        }
        os_unfair_lock_unlock(&g_ua_reg_lk);
        int keep = 0;
        for (int k = 0; k < ncids; k++) {
            int tid = cids[k];
            if (tid < S.tex_base || tid >= g_ntreg || !g_treg[tid].ok || g_treg[tid].gone || g_treg[tid].retired) continue;
            const treg_t *rr = &g_treg[tid];
            const tex_t *rt = &rr->t;
            int bb = ua_kind_desc(&rt->d);
            if (!ua_compat_desc(&w->t.d, w->bpp, &rt->d, bb)) continue;
            int fmt = rr->has_v && rr->v.set_format ? rr->v.format : rt->d.format;
            uint32_t mpf = 0; nvn_fmt_to_mtl(fmt, &mpf, NULL);
            int dpf = mtl_pf_dpf((MTLPixelFormat)mpf) & 3;
            // For NVN_RB_TEXP, only sync texture IDs the GPU has actually sampled through a 2D bindless pool table
            // (pool_seen_t, the same GPU-observed read mask pool_gpu uses). When g_seen_buf has not been allocated yet
            // (unit tests or before any bindless table ran), fall back to syncing every live compatible pool entry.
            int tex_seen = !g_seen_buf || pool_seen_t(tid, (int)MTLTextureType2D);
            int hit_tex = (bmask & (1u << dpf)) != 0 && tex_seen;
            int hit_img = (bmask & (1u << (4 + dpf))) != 0 && (rt->d.flags & NVN_TEXTURE_FLAGS_IMAGE) != 0;
            if (!hit_tex && !hit_img) {
                if (tex_seen || (rt->d.flags & NVN_TEXTURE_FLAGS_IMAGE)) keep = 1;
                continue;
            }
            if (rr->view) {
                id<MTLTexture> v = (__bridge id<MTLTexture>)rr->view;
                while (v.parentTexture) v = v.parentTexture;
                if ((__bridge void *)v == w->root) continue;
                NvUaStamp *st = objc_getAssociatedObject(v, &g_ua_stamp_key);
                if (st && st->mem == w->mem && st->gen == w->gen) continue;
            }
            int dup = 0;
            for (int j = 0; j < nbh && !dup; j++) dup = bh[j].t.serial == rt->serial && bh[j].t.mem == rt->mem;
            if (!dup && nbh < 32) bh[nbh++] = (__typeof__(bh[0])){*rt, *w};
        }
        w->bsynced |= bmask;
        if (keep) g_ua_bdirty[g_nua_bdirty++] = w->mem;
        else w->bdirty = 0;
    }
    os_unfair_lock_unlock(&g_rmu);
    for (int j = 0; j < nbh; j++) {
        id<MTLTexture> rm = tex_mtl_replay(&bh[j].t);
        ua_sync_tex(&bh[j].t, rm, &bh[j].w, UA_RSN_BINDLESS);
    }
    if (list != local) free(list);
}
static inline void ua_collect_tid(int tid, tex_t *hits, int *nh, int max_hits) {   // caller holds g_rmu
    if (tid < 0 || tid >= g_ntreg || !g_treg[tid].ok || g_treg[tid].gone) return;
    const tex_t *t = &g_treg[tid].t;
    if (!t->mem || !ua_bit_test(t->mem)) return;
    const ua_entry *w = nvn_hm_get(&g_ua_wr, &t->mem);
    if (!w || w->t.d.format == t->d.format) return;
    int bb = ua_kind_desc(&t->d);
    if (!ua_compat_desc(&w->t.d, w->bpp, &t->d, bb)) return;
    if (g_treg[tid].view) {
        id<MTLTexture> v = (__bridge id<MTLTexture>)g_treg[tid].view;
        while (v.parentTexture) v = v.parentTexture;
        if ((__bridge void *)v == w->root) return;
        NvUaStamp *st = objc_getAssociatedObject(v, &g_ua_stamp_key);
        if (st && st->mem == w->mem && st->gen == w->gen) return;
    }
    for (int i = 0; i < *nh; i++) if (hits[i].serial == t->serial && hits[i].mem == t->mem) return;
    if (*nh < max_hits) hits[(*nh)++] = *t;
}
static void ua_flush_tids(const int *tids, int ntids, tex_t *hits, int *nh, int max_hits) {
    if (!ntids) return;
    os_unfair_lock_lock(&g_rmu);
    for (int i = 0; i < ntids; i++) ua_collect_tid(tids[i], hits, nh, max_hits);
    os_unfair_lock_unlock(&g_rmu);
}
static inline void ua_push_tid(int tid, int *tids, int *ntids, int cap, tex_t *hits, int *nh, int max_hits) {
    if (__builtin_expect(!ua_hot_test(tid), 1)) return;
    tids[(*ntids)++] = tid;
    if (*ntids == cap) { ua_flush_tids(tids, *ntids, hits, nh, max_hits); *ntids = 0; }
}
static void ua_prepare_stage(NvShader *sh, int st, int *tids, int *ntids, int cap, tex_t *hits, int *nh, int max_hits, uint8_t *bindless) {
    const uint8_t *tl; int nt = sh_tex_list(sh, &tl);
    for (int i = 0; i < nt; i++) {
        const nvn_rbind *b = &sh->rf.b[tl[i]];
        switch (b->kind) {
            case NVN_RB_TEX:
                if (b->dtt == MTLTextureType2D) ua_push_tid(bound_tex_id(bound_tex(st, b->reg)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_TEXU:
                if (b->dtt != MTLTextureType2D) break;
                if (!b->n) ua_push_tid(ubo_tex_id(ubo_bind_handle(st, b)), tids, ntids, cap, hits, nh, max_hits);
                else for (int k = 0; k < b->n; k++) ua_push_tid(ubo_tex_id(ubo_handle(st, b->reg, b->off + 8 * k)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_TEXD:
                if (b->dtt != MTLTextureType2D) break;
                for (int k = 0; k < b->n; k++) {
                    uint64_t hk = k < 128 ? (S.tex[st][k] ? S.tex[st][k] : S.tex[st][NVN_SEPTEX_SLOT0 + k]) : 0;
                    ua_push_tid(bound_tex_id(bound_handle(hk)), tids, ntids, cap, hits, nh, max_hits);
                }
                break;
            case NVN_RB_TEXA:
                if (b->dtt != MTLTextureType2D) break;
                for (int k = 0; k < b->n; k++) ua_push_tid(bound_tex_id(c2_handle(st, b->off + 8u * k)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_IMG:
                if (!b->rw && !b->atom && b->reg < 32 && b->dtt == MTLTextureType2D) ua_push_tid(bound_tex_id(bound_img(st, b->reg)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_IMGU:
                if (!b->rw && !b->atom && b->dtt == MTLTextureType2D) ua_push_tid(ubo_tex_id(ubo_handle(st, b->reg, b->off)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_IMGQ:
                if (!b->rw && !b->atom && b->dtt == MTLTextureType2D) ua_push_tid(ubo_tex_id(push_handle(st, b->off)), tids, ntids, cap, hits, nh, max_hits);
                break;
            case NVN_RB_TEXH: {
                if (b->dtt != MTLTextureType2D || b->reg >= 16) break;
                const p_bind_buf *u = &S.ubo[st][b->reg];
                uint32_t bytes = u->addr && u->size > b->off ? (uint32_t)MIN(u->size - b->off, 65536u) & ~7u : 0;
                static uint8_t hbuf[65536];
                for (uint32_t off = 0; off < bytes; off += 4096) ubo_read(st, b->reg, b->off + off, MIN(bytes - off, 4096u), hbuf + off);
                const uint32_t *hw = (const uint32_t *)hbuf;
                for (uint32_t k = 0; k < bytes / 8; k++) if (hw[k * 2]) ua_push_tid(ubo_tex_id(hw[k * 2]), tids, ntids, cap, hits, nh, max_hits);
                break;
            }
            case NVN_RB_TEXP:
                if (b->dtt == MTLTextureType2D) *bindless |= (uint8_t)(1u << (b->dpf & 3));
                break;
            case NVN_RB_IMGP:
                if (b->dtt == MTLTextureType2D) *bindless |= (uint8_t)(1u << (4 + (b->dpf & 3)));
                break;
            default: break;
        }
    }
}
static void ua_prepare_prog(NvProg *pr, unsigned stages) {
    if (!bcp_on() || !pr) return;
    ua_drain_drops();
    if (!g_ua_wr.n) return;
    ua_hot_refresh();
    if (!g_ua_hot_n) return;
    int tids[64]; int ntids = 0;
    tex_t hits[32]; int nh = 0; uint8_t bindless = 0;
    for (int st = 0; st < 6; st++) {
        if (!(stages & (1u << st))) continue;
        __unsafe_unretained NvShader *sh = pr->sh[st]; if (!sh) continue;
        ua_prepare_stage(sh, st, tids, &ntids, 64, hits, &nh, 32, &bindless);
    }
    ua_flush_tids(tids, ntids, hits, &nh, 32);
    for (int i = 0; i < nh; i++) ua_before_read(&hits[i], nil);
    if (bindless && g_nua_bdirty) ua_prepare_bindless(bindless, 1);
}
static void ua_prepare_shader(NvShader *sh, int st) {
    if (!bcp_on() || !sh) return;
    ua_drain_drops();
    if (!g_ua_wr.n) return;
    ua_hot_refresh();
    if (!g_ua_hot_n) return;
    int tids[64]; int ntids = 0;
    tex_t hits[32]; int nh = 0; uint8_t bindless = 0;
    ua_prepare_stage(sh, st, tids, &ntids, 64, hits, &nh, 32, &bindless);
    ua_flush_tids(tids, ntids, hits, &nh, 32);
    for (int i = 0; i < nh; i++) ua_before_read(&hits[i], nil);
    if (bindless && g_nua_bdirty) ua_prepare_bindless(bindless, 0);
}
