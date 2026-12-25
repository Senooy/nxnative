#!/usr/bin/env python3
"""Cross-layer RAM & performance snapshot harness for nxnative (OoT Switch 2 & Switch titles).

Runs dmhost locally (M5 Pro) or remotely on macbook-m4 (under /tmp/nxnative_m4_bench.lock
and pgrep -x dmhost guard), captures footprint, vmmap --summary, DM_CTL restop / [RAM_CENSUS],
memstat.tsv, frames.tsv and screenshots, and produces snapshot.json + snapshot.md with exact
deltas against Phase 0 baseline measurements.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PHASE0_BASELINE = {
    'm5': {
        'label': 'Phase 0 M5 Pro 24 GB (Hyrule Field)',
        'phys_footprint_mb': 12902.4,
        'peak_footprint_mb': 14233.6,
        'untagged_mb': 5684.0,
        'owned_gfx_mb': 4455.0,
        'ioaccel_mb': 1472.0,
        'malloc_mb': 1539.0,
        'gpu_alloc_mb': 7133.0,
        'residency_mb': 9663.0,
        'c1_alloc_mb': 1144.0,
        'lib_slice_mb': 3456.6,
        'gmem_only_mb': 906.5,
        'gmem_only_mc_mb': 906.5,
        'nvpkg_excl_mb': 606.1,
        'nvpkg_excl_mc_mb': 2.7,
        'rh_mb': 508.7,
        'gpu_only_cna_mtl_mb': 2522.4,
        'fin_still_dead_mb': 93.3,
        'fps': 55.1,
        'gpu_p50_ms': 9.98,
        'frame_p95_ms': 17.69,
        'frame_max_ms': 38.07,
        'sub_cpu_p50_ms': 6.77,
        'red_lines': 1,
    },
    'm4': {
        'label': 'Phase 0 Base M4 16 GB (Castle Town Market)',
        'phys_footprint_mb': 12595.2,
        'peak_footprint_mb': 13926.4,
        'untagged_mb': 5920.0,
        'owned_gfx_mb': 4115.0,
        'ioaccel_mb': 1540.0,
        'malloc_mb': 1579.0,
        'gpu_alloc_mb': 7082.0,
        'residency_mb': 9219.0,
        'system_wired_mb': 9241.0,
        'system_compressed_mb': 3878.0,
        'c1_alloc_mb': 1204.0,
        'lib_slice_mb': 3767.7,
        'gmem_only_mb': 1009.0,
        'gmem_only_mc_mb': 1009.0,
        'nvpkg_excl_mb': 679.1,
        'nvpkg_excl_mc_mb': 0.4,
        'rh_mb': 255.5,
        'gpu_only_cna_mtl_mb': 2442.4,
        'fin_still_dead_mb': 268.1,
        'fps': 32.5,
        'gpu_p50_ms': 17.22,
        'frame_p95_ms': 34.05,
        'frame_max_ms': 56.10,
        'sub_cpu_p50_ms': 7.70,
        'red_lines': 0,
    },
}


def to_mb(val_str: str, unit_str: str) -> float:
    val = float(val_str.replace(',', ''))
    u = unit_str.upper()
    if u in ('B', 'BYTES'):
        return val / (1024.0 * 1024.0)
    if u in ('K', 'KB', 'KIB'):
        return val / 1024.0
    if u in ('M', 'MB', 'MIB'):
        return val
    if u in ('G', 'GB', 'GIB'):
        return val * 1024.0
    return val


def pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))]


def parse_footprint(path: Path) -> dict:
    out: dict = {'categories_dirty_mb': {}}
    if not path.is_file():
        return out
    txt = path.read_text(errors='replace')
    m = re.search(r'phys_footprint:\s+([\d.]+)\s*([KMGB]+)', txt)
    if m:
        out['aux_phys_footprint_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
    m = re.search(r'phys_footprint_peak:\s+([\d.]+)\s*([KMGB]+)', txt)
    if m:
        out['aux_peak_footprint_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
    m = re.search(r'^\s*([\d.]+)\s*([KMGB]+)\s+([\d.]+)\s*([KMGB]+)\s+([\d.]+)\s*([KMGB]+)\s+\d+\s+TOTAL\b', txt, re.M)
    if m:
        out['total_dirty_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
        out['total_clean_mb'] = round(to_mb(m.group(3), m.group(4)), 1)
        out['total_reclaimable_mb'] = round(to_mb(m.group(5), m.group(6)), 1)
    row_re = re.compile(
        r'^\s*([\d.]+)\s*([KMGB]+)\s+[\d.]+\s*[KMGB]+\s+[\d.]+\s*[KMGB]+\s+\d+\s+(.+?)\s*$',
        re.M,
    )
    for rm in row_re.finditer(txt):
        cat = rm.group(3).strip()
        if cat == 'TOTAL':
            continue
        out['categories_dirty_mb'][cat] = round(to_mb(rm.group(1), rm.group(2)), 2)
    cats = out['categories_dirty_mb']
    out['untagged_mb'] = cats.get('Untagged', 0.0)
    out['owned_gfx_mb'] = cats.get('Owned physical footprint (unmapped) (graphics)', 0.0)
    out['owned_other_mb'] = cats.get('Owned physical footprint (unmapped)', 0.0)
    out['ioaccel_mb'] = round(cats.get('IOAccelerator (graphics)', 0.0) + cats.get('IOAccelerator', 0.0), 2)
    out['iosurface_mb'] = cats.get('IOSurface', 0.0)
    out['malloc_mb'] = round(sum(v for k, v in cats.items() if k.startswith('Malloc ')), 2)
    return out


def parse_vmmap(path: Path) -> dict:
    out: dict = {}
    if not path.is_file():
        return out
    txt = path.read_text(errors='replace')
    m = re.search(r'^Physical footprint:\s+([\d.]+)([KMGB])', txt, re.M)
    if m:
        out['phys_footprint_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
    m = re.search(r'^Physical footprint \(peak\):\s+([\d.]+)([KMGB])', txt, re.M)
    if m:
        out['peak_footprint_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
    m = re.search(r'^DefaultMallocZone_\S+\s+([\d.]+)([KMGB])\s+([\d.]+)([KMGB])\s+([\d.]+)([KMGB])\s+([\d.]+)([KMGB])\s+(\d+)\s+([\d.]+)([KMGB])', txt, re.M)
    if m:
        out['default_malloc_dirty_swap_mb'] = round(to_mb(m.group(5), m.group(6)) + to_mb(m.group(7), m.group(8)), 1)
        out['default_malloc_alloc_count'] = int(m.group(9))
        out['default_malloc_allocated_mb'] = round(to_mb(m.group(10), m.group(11)), 1)
    m = re.search(r'^mapped file\s+([\d.]+)([KMGB])\s+([\d.]+)([KMGB])\s+([\d.]+)([KMGB])', txt, re.M)
    if m:
        out['mapped_file_virt_mb'] = round(to_mb(m.group(1), m.group(2)), 1)
        out['mapped_file_res_mb'] = round(to_mb(m.group(3), m.group(4)), 1)
        out['mapped_file_dirty_mb'] = round(to_mb(m.group(5), m.group(6)), 1)
    return out


def parse_log(path: Path) -> dict:
    out: dict = {'ram_census': {}, 'red_lines': 0, 'red_samples': []}
    if not path.is_file():
        return out
    lines = path.read_text(errors='replace').splitlines()
    seen_red: set[str] = set()
    for ln in lines:
        if '[RED]' in ln:
            out['red_lines'] += 1
            if ln not in seen_red and len(out['red_samples']) < 10:
                seen_red.add(ln)
                out['red_samples'].append(ln)

        # Structured [RAM_CENSUS] lines emitted by DM_NVN_RAM_CENSUS=1
        if '[RAM_CENSUS] ' in ln:
            body = ln.split('[RAM_CENSUS] ', 1)[1]
            rc = out['ram_census']
            if body.startswith('summary '):
                for k, v in re.findall(r'(\w+)=([-\d.]+)', body):
                    rc[f'vm_{k}_mb'] = float(v)
            elif body.startswith('shaders '):
                m = re.search(r'c1_cnt=(\d+) c1_alloc=([\d.]+) c1_data=([\d.]+) shcache=(\d+) nvshader=(\d+) fnoff=(\d+) lib(?:_cum)?=(\d+)\(([\d.]+)MB\) slice(?:_cum)?=(\d+)\(([\d.]+)MB\) map=(\d+)\(([\d.]+)MB\)', body)
                if m:
                    rc.update({
                        'c1_cnt': int(m.group(1)), 'c1_alloc_mb': float(m.group(2)), 'c1_data_mb': float(m.group(3)),
                        'shcache_n': int(m.group(4)), 'nvshader_n': int(m.group(5)), 'fnoff_n': int(m.group(6)),
                        'lib_n': int(m.group(7)), 'lib_mb': float(m.group(8)),
                        'lib_slice_n': int(m.group(9)), 'lib_slice_mb': float(m.group(10)),
                        'lib_map_n': int(m.group(11)), 'lib_map_mb': float(m.group(12)),
                    })
                m2 = re.search(r'lru_live=(\d+)\(([\d.]+)MB/cap=([\d.]+)MB\) lru_tot=(\d+) evict=(\d+) rehyd=(\d+)', body)
                if m2:
                    rc.update({
                        'sh_lru_live_n': int(m2.group(1)), 'sh_lru_live_mb': float(m2.group(2)),
                        'sh_lru_cap_mb': float(m2.group(3)), 'sh_lru_total_n': int(m2.group(4)),
                        'sh_lru_evictions': int(m2.group(5)), 'sh_lru_rehydrations': int(m2.group(6)),
                    })
            elif body.startswith('pools '):
                m = re.search(r'gmem_only=(\d+)\(([\d.]+)MB, mc=([\d.]+)MB\) vbuf=([\d.]+) vtouch_gm=([\d.]+) part_vtex=([\d.]+) no_vtex=([\d.]+) \| vtouch=(\d+)\(([\d.]+)MB\) \| none_res=(\d+)\(([\d.]+)MB\) none_nr=(\d+)\(([\d.]+)MB\)', body)
                if m:
                    rc.update({
                        'gmem_only_n': int(m.group(1)), 'gmem_only_mb': float(m.group(2)), 'gmem_only_mc_mb': float(m.group(3)),
                        'gmem_vbuf_mb': float(m.group(4)), 'gmem_vtouch_mb': float(m.group(5)),
                        'gmem_part_vtex_mb': float(m.group(6)), 'gmem_no_vtex_mb': float(m.group(7)),
                        'vtouch_n': int(m.group(8)), 'vtouch_mb': float(m.group(9)),
                        'none_res_n': int(m.group(10)), 'none_res_mb': float(m.group(11)),
                        'none_nr_n': int(m.group(12)), 'none_nr_mb': float(m.group(13)),
                    })
            elif body.startswith('nvpkg '):
                m = re.search(r'total=(\d+)\(guest=([\d.]+)MB, mtl=([\d.]+)MB\) el=(\d+) int=([\d.]+) excl=([\d.]+)\(mc=([\d.]+)MB\) vis=([\d.]+)\(mc=([\d.]+)MB\) cna=([\d.]+)\(mc=([\d.]+)MB\) punched=(\d+)\(([\d.]+)MB\) volatile=(\d+)\(([\d.]+)MB\)', body)
                if m:
                    rc.update({
                        'nvpkg_n': int(m.group(1)), 'nvpkg_guest_mb': float(m.group(2)), 'nvpkg_mtl_mb': float(m.group(3)),
                        'nvpkg_el_n': int(m.group(4)), 'nvpkg_int_mb': float(m.group(5)),
                        'nvpkg_excl_mb': float(m.group(6)), 'nvpkg_excl_mc_mb': float(m.group(7)),
                        'nvpkg_vis_excl_mb': float(m.group(8)), 'nvpkg_vis_mc_mb': float(m.group(9)),
                        'nvpkg_cna_excl_mb': float(m.group(10)), 'nvpkg_cna_mc_mb': float(m.group(11)),
                        'nvpkg_punched_n': int(m.group(12)), 'nvpkg_punched_mb': float(m.group(13)),
                        'nvpkg_volatile_n': int(m.group(14)), 'nvpkg_volatile_mb': float(m.group(15)),
                    })
            elif body.startswith('rt_rh '):
                m = re.search(r'rh=(\d+)\(([\d.]+)MB, volatile=([\d.]+)MB\) \| go_cna=(\d+)\(mtl=([\d.]+)MB, guest=([\d.]+)MB, wired=([\d.]+)MB\)', body)
                if m:
                    rc.update({
                        'rh_n': int(m.group(1)), 'rh_mb': float(m.group(2)), 'rh_volatile_mb': float(m.group(3)),
                        'gpu_only_cna_n': int(m.group(4)), 'gpu_only_cna_mtl_mb': float(m.group(5)),
                        'gpu_only_cna_guest_mb': float(m.group(6)), 'gpu_only_cna_wired_mb': float(m.group(7)),
                    })
            elif body.startswith('finalize '):
                m = re.search(r'calls=(\d+) excl=([\d.]+) still_dead=([\d.]+)\(mc=([\d.]+)MB\)', body)
                if m:
                    rc.update({
                        'fin_calls': int(m.group(1)), 'fin_excl_mb': float(m.group(2)),
                        'fin_still_dead_mb': float(m.group(3)), 'fin_still_dead_mc_mb': float(m.group(4)),
                    })
            elif body.startswith('vm_files '):
                for tag, v, r, d in re.findall(r'(\w+)\(V=([\d.]+) R=([\d.]+) D=([\d.]+)\)', body):
                    rc[f'vmf_{tag}_v_mb'] = float(v)
                    rc[f'vmf_{tag}_r_mb'] = float(r)
                    rc[f'vmf_{tag}_d_mb'] = float(d)
            elif body.startswith('vm_tags '):
                for tag, v, r, d in re.findall(r'(\w+)\(V=([\d.]+) R=([\d.]+) D=([\d.]+)\)', body):
                    rc[f'vmt_{tag}_v_mb'] = float(v)
                    rc[f'vmt_{tag}_r_mb'] = float(r)
                    rc[f'vmt_{tag}_d_mb'] = float(d)

        # Fallback/standard host lines (also present when DM_NVN_RAM_CENSUS=0)
        if 'the residency set holds ' in ln and 'GPU allocated' in ln:
            m = re.search(r'the residency set holds (\d+) objects, (\d+) MB.*GPU allocated (\d+) MB', ln)
            if m:
                out['residency_objs'] = int(m.group(1))
                out['residency_mb'] = float(m.group(2))
                out['gpu_alloc_mb'] = float(m.group(3))
        if 'system memory at frame ' in ln:
            m = re.search(r'free (\d+) MB, wired (\d+) MB, compressed (\d+) MB, file-backed (\d+) MB, purgeable (\d+) MB', ln)
            if m:
                out['system_free_mb'] = float(m.group(1))
                out['system_wired_mb'] = float(m.group(2))
                out['system_compressed_mb'] = float(m.group(3))
                out['system_file_mb'] = float(m.group(4))
                out['system_purgeable_mb'] = float(m.group(5))
        if 'census: gmem_map-only pools:' in ln:
            m = re.search(r'vtouch (\d+) \((\d+) MB\)', ln)
            if m and 'gmem_vtouch_mb' not in out['ram_census']:
                out['ram_census']['gmem_vtouch_mb'] = float(m.group(2))
        if 'census: single-stored textures: GPU-only CPU_NO_ACCESS' in ln and 'gpu_only_cna_mtl_mb' not in out['ram_census']:
            m = re.search(r'GPU-only CPU_NO_ACCESS (\d+) \(Metal ([\d.]+) MB, guest ([\d.]+) MB, wired ([\d.]+) MB\)', ln)
            if m:
                out['ram_census']['gpu_only_cna_n'] = int(m.group(1))
                out['ram_census']['gpu_only_cna_mtl_mb'] = float(m.group(2))
        if 'census: host extras: waiting recycled heaps' in ln and 'rh_mb' not in out['ram_census']:
            m = re.search(r'waiting recycled heaps (\d+) \(([\d.]+) MB\).*shader library data (\d+) \(([\d.]+) MB\)', ln)
            if m:
                out['ram_census']['rh_n'] = int(m.group(1))
                out['ram_census']['rh_mb'] = float(m.group(2))
                out['ram_census']['lib_n'] = int(m.group(3))
                out['ram_census']['lib_mb'] = float(m.group(4))
        if 'memory up to frame ' in ln:
            m = re.search(r'resident (\d+) MB, GPU allocated (\d+) MB', ln)
            if m:
                out['last_resident_mb'] = float(m.group(1))
                out['last_gpu_alloc_mb'] = float(m.group(2))
    return out


def parse_frames(path: Path, t0: float, t1: float) -> dict:
    out: dict = {}
    if not path.is_file():
        return out
    rows: dict[int, dict[str, float]] = {}
    with open(path, errors='replace') as fh:
        for ln in fh:
            c = ln.rstrip('\n').split('\t')
            if len(c) != 3 or not c[1].startswith('@'):
                continue
            try:
                rows.setdefault(int(c[0]), {})[c[1]] = float(c[2])
            except ValueError:
                continue
    sel = [r for _, r in sorted(rows.items()) if '@t_s' in r and t0 <= r['@t_s'] < t1]
    if not sel:
        return out
    secs = max(0.001, t1 - t0)
    ft = [r['@frame_ms'] for r in sel if r.get('@frame_ms', 0) > 0]
    gpu = [r['@gpu_ms'] for r in sel if r.get('@gpu_ms', -1) >= 0]
    sub_cpu = [r['@sub_cpu_ms'] for r in sel if r.get('@sub_cpu_ms', -1) >= 0]
    dropped = sum(1 for r in sel if r.get('@presented_ms') == -1)
    fp50 = pct(ft, 50)
    out = {
        'window': [t0, t1],
        'frames': len(sel),
        'fps': round(len(sel) / secs, 1),
        'dropped': dropped,
        'frame_p50_ms': round(fp50, 2) if fp50 is not None else None,
        'frame_p95_ms': round(pct(ft, 95), 2) if ft else None,
        'frame_max_ms': round(max(ft), 2) if ft else None,
        'gpu_p50_ms': round(pct(gpu, 50), 2) if gpu else None,
        'gpu_p95_ms': round(pct(gpu, 95), 2) if gpu else None,
        'sub_cpu_p50_ms': round(pct(sub_cpu, 50), 2) if sub_cpu else None,
        'hitches_gt_25ms': sum(1 for x in ft if x > 25.0),
    }
    return out


def parse_memstat(path: Path) -> dict:
    out: dict = {}
    if not path.is_file():
        return out
    lines = [ln for ln in path.read_text(errors='replace').splitlines() if ln.strip()]
    if len(lines) < 2:
        return out
    hdr = lines[0].split('\t')
    last = lines[-1].split('\t')
    row = dict(zip(hdr, last))
    for k in ('t_s', 'footprint_mb', 'metal_mb', 'guest_res_mb', 'guest_chg_mb', 'malloc_chg_mb', 'gpu_chg_mb'):
        if k in row:
            try:
                out[k] = float(row[k])
            except ValueError:
                pass
    return out


def build_snapshot(out_dir: Path, target: str, label: str, window: tuple[float, float]) -> dict:
    fp = parse_footprint(out_dir / 'footprint.txt')
    vm = parse_vmmap(out_dir / 'vmmap_summary.txt')
    lg = parse_log(out_dir / 'log.txt')
    fr = parse_frames(out_dir / 'frames.tsv', window[0], window[1])
    ms = parse_memstat(out_dir / 'memstat.tsv')

    rc = lg.get('ram_census', {})
    phys_fp = vm.get('phys_footprint_mb') or rc.get('vm_phys_footprint_mb') or fp.get('aux_phys_footprint_mb')
    peak_fp = vm.get('peak_footprint_mb') or rc.get('vm_peak_mb') or fp.get('aux_peak_footprint_mb')

    summary = {
        'label': label,
        'target': target,
        'out_dir': str(out_dir),
        'phys_footprint_mb': phys_fp,
        'peak_footprint_mb': peak_fp,
        'untagged_mb': fp.get('untagged_mb'),
        'owned_gfx_mb': fp.get('owned_gfx_mb'),
        'ioaccel_mb': fp.get('ioaccel_mb'),
        'malloc_mb': fp.get('malloc_mb') or vm.get('default_malloc_dirty_swap_mb'),
        'gpu_alloc_mb': lg.get('gpu_alloc_mb') or lg.get('last_gpu_alloc_mb'),
        'residency_mb': lg.get('residency_mb'),
        'system_wired_mb': lg.get('system_wired_mb'),
        'system_compressed_mb': lg.get('system_compressed_mb'),
        'c1_alloc_mb': rc.get('c1_alloc_mb'),
        'lib_slice_mb': rc.get('lib_slice_mb') or rc.get('lib_mb'),
        'gmem_only_mb': rc.get('gmem_only_mb'),
        'gmem_only_mc_mb': rc.get('gmem_only_mc_mb'),
        'nvpkg_excl_mb': rc.get('nvpkg_excl_mb'),
        'nvpkg_excl_mc_mb': rc.get('nvpkg_excl_mc_mb'),
        'nvpkg_punched_mb': rc.get('nvpkg_punched_mb'),
        'nvpkg_volatile_mb': rc.get('nvpkg_volatile_mb'),
        'sh_lru_live_mb': rc.get('sh_lru_live_mb'),
        'sh_lru_evictions': rc.get('sh_lru_evictions'),
        'sh_lru_rehydrations': rc.get('sh_lru_rehydrations'),
        'rh_mb': rc.get('rh_mb'),
        'rh_volatile_mb': rc.get('rh_volatile_mb'),
        'gpu_only_cna_mtl_mb': rc.get('gpu_only_cna_mtl_mb'),
        'fin_still_dead_mb': rc.get('fin_still_dead_mb'),
        'fps': fr.get('fps'),
        'gpu_p50_ms': fr.get('gpu_p50_ms'),
        'frame_p95_ms': fr.get('frame_p95_ms'),
        'frame_max_ms': fr.get('frame_max_ms'),
        'sub_cpu_p50_ms': fr.get('sub_cpu_p50_ms'),
        'dropped': fr.get('dropped'),
        'red_lines': lg.get('red_lines', 0),
    }
    return {
        'summary': summary,
        'footprint': fp,
        'vmmap': vm,
        'log': lg,
        'frames': fr,
        'memstat': ms,
    }


def render_markdown(snap: dict) -> str:
    s = snap['summary']
    base = PHASE0_BASELINE.get(s['target'], PHASE0_BASELINE['m5'])
    rows = [
        ('phys_footprint (MB)', 'phys_footprint_mb', 1),
        ('peak_footprint (MB)', 'peak_footprint_mb', 1),
        ('Untagged / guest anon (MB)', 'untagged_mb', 1),
        ('Owned unmapped graphics (MB)', 'owned_gfx_mb', 1),
        ('IOAccelerator (MB)', 'ioaccel_mb', 1),
        ('Malloc zones (MB)', 'malloc_mb', 1),
        ('GPU allocated (MB)', 'gpu_alloc_mb', 1),
        ('Residency set (MB)', 'residency_mb', 1),
        ('System wired (MB)', 'system_wired_mb', 1),
        ('System compressed (MB)', 'system_compressed_mb', 1),
        ('c1_alloc (MB)', 'c1_alloc_mb', 1),
        ('Shader LRU live hydrated (MB)', 'sh_lru_live_mb', 1),
        ('Shader library slices cum (MB)', 'lib_slice_mb', 1),
        ('gmem_map-only pools (MB)', 'gmem_only_mb', 1),
        ('NvPkg excl interior (MB)', 'nvpkg_excl_mb', 1),
        ('NvPkg punched (MB)', 'nvpkg_punched_mb', 1),
        ('NvPkg volatile (MB)', 'nvpkg_volatile_mb', 1),
        ('Recycled heaps g_rh (MB)', 'rh_mb', 1),
        ('GPU-only CPU_NO_ACCESS RT (MB)', 'gpu_only_cna_mtl_mb', 1),
        ('FPS', 'fps', 1),
        ('gpu_p50 (ms)', 'gpu_p50_ms', 2),
        ('frame_p95 (ms)', 'frame_p95_ms', 2),
        ('frame_max (ms)', 'frame_max_ms', 2),
        ('sub_cpu_p50 (ms)', 'sub_cpu_p50_ms', 2),
        ('dropped frames', 'dropped', 0),
        ('[RED] lines', 'red_lines', 0),
    ]
    lines = [
        f"# RAM Snapshot: {s['label']} (`{s['target']}`)",
        f"- Output: `{s['out_dir']}`",
        f"- Baseline: {base['label']}",
        '',
        '| Metric | Current | Phase 0 Baseline | Delta |',
        '|---|---:|---:|---:|',
    ]
    for title, key, dec in rows:
        cur = s.get(key)
        ref = base.get(key)
        fmt = f'.{dec}f'
        cur_s = format(cur, fmt) if cur is not None else '—'
        ref_s = format(ref, fmt) if ref is not None else '—'
        if cur is not None and ref is not None:
            d = cur - ref
            d_s = f'{d:+.{dec}f}'
        else:
            d_s = '—'
        lines.append(f'| {title} | {cur_s} | {ref_s} | {d_s} |')
    if snap['log'].get('red_samples'):
        lines += ['', '## Sample `[RED]` lines'] + [f'- `{r}`' for r in snap['log']['red_samples']]
    return '\n'.join(lines) + '\n'


def resolve_local_paths(args) -> dict:
    build = Path(args.build_dir).expanduser().resolve()
    if not build.is_dir():
        sys.exit(f'error: build directory not found: {build}')

    if args.host:
        host = Path(args.host).expanduser().resolve()
    else:
        cand = REPO / 'dm/host/gen/0400486024DEC000/dmhost'
        host = cand if cand.is_file() else (build / 'tools/dmhost')
    if not host.is_file():
        sys.exit(f'error: dmhost binary not found: {host}')

    if args.patched:
        patched = Path(args.patched).expanduser().resolve()
    else:
        p = build / 'patched_v131072'
        if not p.is_dir():
            cands = sorted(build.glob('patched*'))
            p = cands[-1] if cands else p
        patched = p

    if args.romfs:
        romfs = Path(args.romfs).expanduser().resolve()
    else:
        r = build / 'extract/v131072/RomFS.img'
        if not r.is_file():
            cands = sorted(build.glob('extract/*/RomFS.img'))
            r = cands[-1] if cands else r
        romfs = r

    if args.msl_dir:
        msl_dir = Path(args.msl_dir).expanduser().resolve()
    else:
        msl_dir = build / 'shader/partial' if (build / 'shader/partial').is_dir() else (build / 'shader')

    font_dir = Path(args.font_dir).expanduser().resolve() if args.font_dir else (build / 'font')
    shmap = Path(args.shmap).expanduser().resolve() if args.shmap else (build / 'profile/0400486024DEC000/shader_map.tsv')
    if args.pso_archive:
        pso_src = Path(args.pso_archive).expanduser().resolve()
    elif (build / 'run/pso_archive_partial').is_dir():
        pso_src = build / 'run/pso_archive_partial'
    else:
        pso_src = Path.home() / 'Library/Application Support/nxnative/0400486024DEC000/pso_archive'

    save_src = Path(args.save).expanduser().resolve() if args.save else Path('/tmp/oot_ram_save')
    if not save_src.is_dir():
        real_save = Path.home() / 'Library/Application Support/nxnative/0400486024DEC000/save'
        if real_save.is_dir():
            shutil.copytree(real_save, save_src)
        else:
            sys.exit(f'error: save directory not found: {save_src}')

    return {
        'build': build, 'host': host, 'patched': patched, 'romfs': romfs,
        'msl_dir': msl_dir, 'font_dir': font_dir, 'shmap': shmap,
        'pso_src': pso_src, 'save_src': save_src,
    }


def run_local(args, out_dir: Path) -> None:
    paths = resolve_local_paths(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    save = out_dir / 'save'
    temp = out_dir / 'temp'
    shutil.rmtree(save, ignore_errors=True)
    shutil.rmtree(temp, ignore_errors=True)
    shutil.copytree(paths['save_src'], save)
    temp.mkdir(parents=True, exist_ok=True)

    pso_link = out_dir / 'pso_archive'
    if pso_link.is_symlink() or pso_link.is_file():
        pso_link.unlink()
    elif pso_link.is_dir():
        shutil.rmtree(pso_link)
    if paths['pso_src'].is_dir():
        pso_link.symlink_to(paths['pso_src'])

    ctl = out_dir / 'ctl'
    ctl.write_text('')

    env = dict(os.environ)
    env.update(
        DM_ROOT=str(paths['build']),
        DM_ROMFS=str(paths['romfs']),
        DM_SAVE=str(save),
        DM_TEMP=str(temp),
        DM_MSL_DIR=str(paths['msl_dir']),
        DM_FONT_DIR=str(paths['font_dir']),
        DM_NVN_SHMAP=str(paths['shmap']),
        DM_PSO_BUNDLE='off',
        DM_PSO_ARCHIVE=str(pso_link),
        DM_WINDOW='1',
        DM_AUDIO='0',
        DM_METAL_HUD='0',
        DM_FPS_TARGET='60',
        DM_RENDER_SCALE='1.0',
        DM_OPMODE='1',
        DM_DYNAMIC_RESOLUTION='0',
        DM_UPSCALER='metalfx',
        DM_PRESENT_UPSCALE='metalfx',
        DM_PRESENT_SNAP='1',
        DM_PSO_MTL4='1',
        DM_NVN_ENC_THREAD='1',
        DM_SAVE_SYNC='0',
        DM_NVN_RAM_CENSUS='1',
        DM_KEYS=args.keys,
        DM_NVN_TSV=str(out_dir / 'frames.tsv'),
        DM_NVN_TSV_CALLS='0',
        DM_MEMSTAT=str(out_dir / 'memstat.tsv'),
        DM_MEMSTAT_WALK='10',
        DM_CTL=str(ctl),
    )
    for kv in args.env:
        if '=' not in kv:
            sys.exit(f'error: --env must be KEY=VAL, got {kv!r}')
        k, v = kv.split('=', 1)
        env[k] = v

    shot_times = sorted(float(x) for x in args.shots.split(',') if x.strip()) if args.shots else []
    shots_done: set[float] = set()
    did_prof = False

    print(f'[ram_snapshot] launching local dmhost ({paths["host"]}) -> {out_dir}', flush=True)
    with open(out_dir / 'log.txt', 'w') as log:
        p = subprocess.Popen([str(paths['host']), str(paths['patched'])], cwd=out_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        pid = p.pid
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < args.duration and p.poll() is None:
                el = time.monotonic() - t0
                for st in shot_times:
                    if st not in shots_done and el >= st:
                        shots_done.add(st)
                        with open(ctl, 'a') as f:
                            f.write(f'shot {out_dir}/shot_{int(st)}s.png\n')
                if not did_prof and el >= args.sample_at:
                    did_prof = True
                    with open(ctl, 'a') as f:
                        f.write('restop\n')
                    fp = subprocess.run(['footprint', '-p', str(pid)], capture_output=True, text=True)
                    (out_dir / 'footprint.txt').write_text(fp.stdout + '\n' + fp.stderr)
                    vm = subprocess.run(['vmmap', '--summary', str(pid)], capture_output=True, text=True)
                    (out_dir / 'vmmap_summary.txt').write_text(vm.stdout + '\n' + vm.stderr)
                    hp = subprocess.run(['heap', '-s', str(pid)], capture_output=True, text=True)
                    (out_dir / 'heap_summary.txt').write_text(hp.stdout + '\n' + hp.stderr)
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    print(f'[ram_snapshot] dmhost exited rc={p.returncode}', flush=True)


def run_m4(args, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ssh_host = args.m4_host
    tag = out_dir.name
    remote_root = Path('/tmp/m4_ram_prof')
    remote_out = remote_root / tag

    if args.sync_host or args.host:
        host_bin = Path(args.host).expanduser().resolve() if args.host else (REPO / 'dm/host/gen/0400486024DEC000/dmhost')
        if not host_bin.is_file():
            sys.exit(f'error: dmhost binary not found for M4 sync: {host_bin}')
        subprocess.run(['ssh', ssh_host, f'mkdir -p {shlex.quote(str(remote_root))}'], check=True)
        subprocess.run(['scp', '-q', str(host_bin), f'{ssh_host}:{remote_root}/dmhost_bin'], check=True)
        subprocess.run(['ssh', ssh_host, f'chmod +x {shlex.quote(str(remote_root))}/dmhost_bin'], check=True)
        remote_host = str(remote_root / 'dmhost_bin')
    else:
        remote_host = ''

    extra_env = dict(kv.split('=', 1) for kv in args.env)
    shot_times = sorted(float(x) for x in args.shots.split(',') if x.strip()) if args.shots else []

    remote_py = f"""
import fcntl, os, shutil, subprocess, sys, time
from pathlib import Path

LOCK_PATH = '/tmp/nxnative_m4_bench.lock'
os.makedirs('/tmp/m4_ram_prof', exist_ok=True)
lock_fh = open(LOCK_PATH, 'a+')
print('[m4] acquiring', LOCK_PATH, flush=True)
fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
try:
    while subprocess.run(['pgrep', '-x', 'dmhost'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        print('[m4] waiting for existing dmhost process to finish...', flush=True)
        time.sleep(5)

    app = Path({args.m4_app!r}).expanduser()
    res = app / 'Contents/Resources'
    dm = res / 'dm'
    out = Path({str(remote_out)!r})
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    real_save = Path.home() / 'Library/Application Support/nxnative/0400486024DEC000/save'
    save = out / 'save'
    shutil.copytree(real_save, save)
    temp = out / 'temp'
    temp.mkdir(parents=True, exist_ok=True)

    pso_src = Path.home() / 'Library/Application Support/nxnative/0400486024DEC000/pso_archive'
    pso_link = out / 'pso_archive'
    if pso_src.is_dir():
        pso_link.symlink_to(pso_src)

    ctl = out / 'ctl'
    ctl.write_text('')

    host = {remote_host!r} or str(res / 'dmhost')
    env = dict(os.environ)
    env.update(
        DM_ROOT=str(dm),
        DM_ROMFS=str(app / 'Contents/PlugIns/GameData.bundle/Contents/Resources/romfs.img'),
        DM_SAVE=str(save),
        DM_TEMP=str(temp),
        DM_MSL_DIR=str(app / 'Contents/PlugIns/ShaderLibraries.bundle/Contents/Resources/msl'),
        DM_FONT_DIR=str(dm / 'font'),
        DM_NVN_SHMAP=str(dm / 'shader_map.tsv'),
        DM_PSO_BUNDLE=str(app / 'Contents/PlugIns/PipelineArchive.bundle/Contents/Resources/pso'),
        DM_PSO_ARCHIVE=str(pso_link),
        DM_WINDOW='1',
        DM_AUDIO='0',
        DM_METAL_HUD='0',
        DM_FPS_TARGET='60',
        DM_RENDER_SCALE='1.0',
        DM_OPMODE='1',
        DM_DYNAMIC_RESOLUTION='0',
        DM_UPSCALER='metalfx',
        DM_PRESENT_UPSCALE='metalfx',
        DM_PRESENT_SNAP='1',
        DM_PSO_MTL4='1',
        DM_NVN_ENC_THREAD='1',
        DM_SAVE_SYNC='0',
        DM_NVN_RAM_CENSUS='1',
        DM_KEYS={args.keys!r},
        DM_NVN_TSV=str(out / 'frames.tsv'),
        DM_NVN_TSV_CALLS='0',
        DM_MEMSTAT=str(out / 'memstat.tsv'),
        DM_MEMSTAT_WALK='10',
        DM_CTL=str(ctl),
    )
    env.update({extra_env!r})

    shot_times = {shot_times!r}
    shots_done = set()
    did_prof = False
    print('[m4] launching', host, '->', out, flush=True)
    with open(out / 'log.txt', 'w') as log:
        p = subprocess.Popen([host, str(dm)], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        pid = p.pid
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < {args.duration!r} and p.poll() is None:
                el = time.monotonic() - t0
                for st in shot_times:
                    if st not in shots_done and el >= st:
                        shots_done.add(st)
                        with open(ctl, 'a') as f: f.write(f'shot {{out}}/shot_{{int(st)}}s.png\\n')
                if not did_prof and el >= {args.sample_at!r}:
                    did_prof = True
                    with open(ctl, 'a') as f: f.write('restop\\n')
                    fp = subprocess.run(['footprint', '-p', str(pid)], capture_output=True, text=True)
                    (out / 'footprint.txt').write_text(fp.stdout + '\\n' + fp.stderr)
                    vm = subprocess.run(['vmmap', '--summary', str(pid)], capture_output=True, text=True)
                    (out / 'vmmap_summary.txt').write_text(vm.stdout + '\\n' + vm.stderr)
                    hp = subprocess.run(['heap', '-s', str(pid)], capture_output=True, text=True)
                    (out / 'heap_summary.txt').write_text(hp.stdout + '\\n' + hp.stderr)
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                p.terminate()
                try: p.wait(timeout=8)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
    print('[m4] done rc=', p.returncode, flush=True)
finally:
    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    lock_fh.close()
"""
    print(f'[ram_snapshot] running remote M4 snapshot on {ssh_host} -> {remote_out}', flush=True)
    subprocess.run(['ssh', ssh_host, 'python3', '-u', '-'], input=remote_py, text=True, check=True)
    for fn in ('log.txt', 'footprint.txt', 'vmmap_summary.txt', 'heap_summary.txt', 'memstat.tsv', 'frames.tsv'):
        subprocess.run(['scp', '-q', f'{ssh_host}:{remote_out}/{fn}', str(out_dir / fn)], check=False)
    subprocess.run(['scp', '-q', f'{ssh_host}:{remote_out}/shot_*.png', str(out_dir) + '/'], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description='Automated cross-layer RAM & frame snapshot harness for nxnative')
    ap.add_argument('--label', default='', help='Run label')
    ap.add_argument('--out', default='', help='Output directory for artifacts + snapshot.json/md')
    ap.add_argument('--parse-only', default='', help='Parse an existing output directory instead of running dmhost')
    ap.add_argument('--target', choices=('m5', 'm4'), default='', help='Baseline target for comparison (auto-inferred from --m4)')
    ap.add_argument('--m4', action='store_true', help='Run remotely on macbook-m4 with /tmp/nxnative_m4_bench.lock')
    ap.add_argument('--m4-host', default='macbook-m4')
    ap.add_argument('--m4-app', default='~/Jeux/The Legend of Zelda - Ocarina of Time.app')
    ap.add_argument('--sync-host', action='store_true', help='With --m4, copy local --host binary to macbook-m4 before running')
    ap.add_argument('--build-dir', default='~/Jeux/Ocarina of Time/0400486024DEC000_build')
    ap.add_argument('--host', default='')
    ap.add_argument('--patched', default='')
    ap.add_argument('--romfs', default='')
    ap.add_argument('--msl-dir', default='')
    ap.add_argument('--font-dir', default='')
    ap.add_argument('--shmap', default='')
    ap.add_argument('--pso-archive', default='')
    ap.add_argument('--save', default='/tmp/oot_ram_save')
    ap.add_argument('--keys', default='35:A~0.2,40:A~0.2,43:A~0.2,48:A~0.2,53:A~0.2,90:RRight~2,94:LUp~2')
    ap.add_argument('--duration', type=float, default=108.0)
    ap.add_argument('--sample-at', type=float, default=95.0)
    ap.add_argument('--shots', default='75,103')
    ap.add_argument('--window', default='68,94')
    ap.add_argument('--env', action='append', default=[], help='Extra env VAR=VAL passed to dmhost')
    args = ap.parse_args()

    w0, w1 = (float(x) for x in args.window.split(','))
    target = args.target or ('m4' if args.m4 else 'm5')

    if args.parse_only:
        out_dir = Path(args.parse_only).expanduser().resolve()
        label = args.label or out_dir.name
    else:
        ts = time.strftime('%Y%m%d_%H%M%S')
        tag = args.label or f'{target}_{ts}'
        out_dir = Path(args.out).expanduser().resolve() if args.out else Path(f'/tmp/ram_snap_{tag}')
        label = args.label or tag
        if args.m4:
            run_m4(args, out_dir)
        else:
            run_local(args, out_dir)

    snap = build_snapshot(out_dir, target, label, (w0, w1))
    md = render_markdown(snap)
    (out_dir / 'snapshot.json').write_text(json.dumps(snap, indent=2) + '\n')
    (out_dir / 'snapshot.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
