#!/usr/bin/env python3
"""Fast pre-build inspector and validator for Switch / Switch 2 game inputs.

Inspects a .nup file, extracted dump / KaiDump folder, or Switch 1 NSP/XCI/NSZ/XCZ
file(s) + optional updates/DLCs in < 3 s and prints a single JSON report to stdout.
Catches broken/mismatched repacks (e.g. Switch 2 Edition AocUpgradeVersion mismatch
causing error 2162-0102, missing Program 0, corrupt/unsupported inputs, missing
prod.keys, low disk space, high iOS memory requirements) before compiling shaders.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import zlib

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / 'dm/tools'))

import nacp as dm_nacp  # noqa: E402
import pack_dump  # noqa: E402
import pack_nup  # noqa: E402

SWITCH1_EXTS = {'.nsp', '.xci', '.nsz', '.xcz'}
COMPRESSED_S1_EXTS = {'.nsz', '.xcz'}
MAX_TEXT_READ = 64 * 1024


def parse_nacp_title_and_version(nacp: bytes | None) -> tuple[str | None, str | None]:
    """Read English (or first non-empty) title (including Switch 2 raw-deflate titles) and display version."""
    if not nacp or len(nacp) < 0x3070:
        return None, None
    t = nacp[:0x3000]
    if len(nacp) >= 2:
        try:
            d = zlib.decompressobj(-15)
            z = d.decompress(nacp[2:2 + struct.unpack_from('<H', nacp)[0]], 0x6000 + 1)
            if d.eof and len(z) == 0x6000:
                t = z
        except zlib.error:
            pass
    title = None
    for idx in range(len(t) // 0x300):
        raw = t[idx * 0x300:idx * 0x300 + 0x200].split(b'\x00', 1)[0]
        if not raw:
            continue
        try:
            s = raw.decode('utf-8').strip()
        except UnicodeDecodeError:
            continue
        if s and s.isprintable():
            title = s
            break
    disp = dm_nacp.display_version_data(nacp) or None
    return title, disp


def load_game_profile(title_id: str | None) -> dict | None:
    if not title_id:
        return None
    tsv = REPO_ROOT / 'dm/games' / title_id.upper() / 'game.tsv'
    if not tsv.is_file():
        return None
    info: dict = {
        'id': title_id.upper(),
        'path': str(tsv),
        'name': None,
        'gfx': None,
        'mem_reserve': None,
        'app_pool': None,
        'program_of': None,
        'builds': [],
    }
    for raw in tsv.read_text(encoding='utf-8', errors='replace').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split('\t')
        if len(parts) < 2:
            parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        k, v = parts[0].strip(), parts[1].strip()
        if k == 'name':
            info['name'] = v
        elif k == 'gfx':
            info['gfx'] = v
        elif k == 'program_of':
            try:
                info['program_of'] = int(v, 16)
            except ValueError:
                pass
        elif k in ('mem_reserve', 'app_pool'):
            try:
                info[k] = int(v, 0)
            except ValueError:
                pass
        elif k == 'build':
            bparts = [p.strip() for p in parts[1:] if p.strip()]
            tokens = []
            for p in bparts:
                tokens.extend(p.split())
            info['builds'].append(tokens)
    return info


def nup_find_file_index(n: pack_nup.Nup, root_dir: int, rel_path: str) -> int | None:
    """Walk only the requested path components using n.children() instead of a full-tree BFS."""
    if root_dir == pack_nup.NO_DIR:
        return None
    parts = [p.encode('utf-8') for p in rel_path.split('/') if p]
    if not parts:
        return None
    cur_dir = root_dir
    for comp in parts[:-1]:
        next_dir = None
        for nm, is_dir, idx in n.children(cur_dir):
            if is_dir and nm == comp:
                next_dir = idx
                break
        if next_dir is None:
            return None
        cur_dir = next_dir
    return n.child(cur_dir, parts[-1])


def nup_find_file(n: pack_nup.Nup, root_dir: int, rel_path: str, max_bytes: int = MAX_TEXT_READ) -> bytes | None:
    fi = nup_find_file_index(n, root_dir, rel_path)
    if fi is None:
        return None
    return n.head(fi, max_bytes)


def nup_has_path(n: pack_nup.Nup, root_dir: int, rel_path: str) -> bool:
    if root_dir == pack_nup.NO_DIR:
        return False
    parts = [p.encode('utf-8') for p in rel_path.split('/') if p]
    if not parts:
        return False
    cur_dir = root_dir
    for idx_i, comp in enumerate(parts):
        found = None
        for nm, is_dir, idx in n.children(cur_dir):
            if nm == comp:
                found = (is_dir, idx)
                break
        if found is None:
            return False
        if idx_i < len(parts) - 1:
            if not found[0]:
                return False
            cur_dir = found[1]
    return True


def romfs_img_read_file(img_path: Path, rel_path: str, max_bytes: int = MAX_TEXT_READ) -> bytes | None:
    """Read a small file from a DMROMFS1 .img file without extracting it."""
    parts = [p.encode('utf-8') for p in rel_path.split('/') if p]
    if not parts or not img_path.is_file():
        return None
    try:
        with img_path.open('rb') as f:
            hdr = f.read(32)
            if len(hdr) < 32 or hdr[:8] != b'DMROMFS1':
                return None
            idx_off, idx_size, count = struct.unpack_from('<QQQ', hdr, 8)
            if count == 0 or idx_size > 128 * 1024 * 1024:
                return None
            f.seek(idx_off)
            idx_buf = f.read(idx_size)
            if len(idx_buf) < count * 24:
                return None
            names_base = count * 24

            def entry(i: int):
                a, b, noff, nlen, etype, _ = struct.unpack_from('<QQIHBB', idx_buf, i * 24)
                nm = idx_buf[names_base + noff:names_base + noff + nlen]
                return a, b, nm, etype

            cur = 0
            for idx_i, comp in enumerate(parts):
                a, b, _, etype = entry(cur)
                if etype != 0:
                    return None
                want_type = 0 if idx_i < len(parts) - 1 else 1
                found = None
                for child_i in range(a, min(a + b, count)):
                    _, _, nm, ctype = entry(child_i)
                    if nm == comp and ctype == want_type:
                        found = child_i
                        break
                if found is None:
                    return None
                cur = found
            data_off, data_len, _, etype = entry(cur)
            if etype != 1:
                return None
            f.seek(data_off)
            return f.read(min(data_len, max_bytes))
    except OSError:
        return None


def parse_region_lang_mask(raw: bytes | None) -> tuple[str | None, str | None]:
    """Return (version_code, build_id_hex) from Nintendo EPD System/RegionLangMask.txt."""
    if not raw:
        return None, None
    lines = [ln.strip() for ln in raw.decode('utf-8', errors='replace').splitlines() if ln.strip()]
    ver = lines[2] if len(lines) >= 3 else None
    bid = lines[3].lower() if len(lines) >= 4 else None
    return ver, bid


def parse_int_text(raw: bytes | None) -> int | None:
    if not raw:
        return None
    text = raw.decode('utf-8', errors='replace').strip()
    try:
        return int(text, 10)
    except ValueError:
        return None


def main_build_id_from_nso(header: bytes | None) -> str | None:
    if not header or len(header) < 0x100 or header[:4] != b'NSO0':
        return None
    return header[0x40:0x50].hex().lower()


def add_issue(
    issues: list[dict],
    severity: str,
    code: str,
    title: str,
    detail: str,
    item: str | None = None,
) -> None:
    entry = {
        'severity': severity,
        'code': code,
        'title': title,
        'detail': detail,
    }
    if item:
        entry['item'] = item
    issues.append(entry)


def _check_upgrade_addon(
    issues: list[dict],
    *,
    label: str,
    item_id: str,
    title_id: str,
    disp_ver: str | None,
    main_bid: str | None,
    sel_rlm_ver: str | None,
    dlc_rlm_ver: str | None,
    dlc_rlm_bid: str | None,
    dlc_aoc_upg: int | None,
) -> None:
    mismatch_bid = bool(main_bid and dlc_rlm_bid and not dlc_rlm_bid.startswith(main_bid[:16]))
    mismatch_rlm = bool(sel_rlm_ver and dlc_rlm_ver and sel_rlm_ver != dlc_rlm_ver)
    wonder_old_aoc = (
        title_id == '040015100B514001'
        and dlc_aoc_upg is not None
        and dlc_aoc_upg < 3
        and ((main_bid or '').startswith('ec47e6f8') or disp_ver == '1.2.1')
    )
    if wonder_old_aoc or mismatch_bid:
        ver_desc = f'AocUpgradeVersion={dlc_aoc_upg}' if dlc_aoc_upg is not None else 'older upgrade data'
        rlm_desc = f' (DLC data {dlc_rlm_ver} vs game {sel_rlm_ver})' if (sel_rlm_ver and dlc_rlm_ver) else ''
        add_issue(
            issues,
            'error',
            'aoc_upgrade_mismatch',
            'Upgrade add-on mismatch (will fail with error 2162-0102)',
            (
                f'{label} has {ver_desc}{rlm_desc}, which is older than game {disp_ver or "?"} requires. '
                f'Repack with the add-on matching version {disp_ver or "this build"}.'
            ),
            item=item_id,
        )
    elif mismatch_rlm:
        add_issue(
            issues,
            'warning',
            'aoc_region_mask_diff',
            'Add-on metadata differs from main RomFS',
            (
                f'{label} reports RegionLangMask version {dlc_rlm_ver} while main RomFS reports {sel_rlm_ver}. '
                f'Verify that the add-on matches game version {disp_ver or "?"}.'
            ),
            item=item_id,
        )


def _inspect_external_dlc_sources(
    extra_dlcs: list[Path],
    issues: list[dict],
    *,
    title_id: str,
    disp_ver: str | None,
    main_bid: str | None,
    sel_rlm_ver: str | None,
) -> int:
    """Inspect external DLC folders or DMROMFS1 .img files; return count of valid DLC items."""
    count = 0
    for src in extra_dlcs:
        if not src.exists():
            add_issue(
                issues,
                'error',
                'missing_dlc_input',
                'DLC path not found',
                str(src),
                item=str(src),
            )
            continue
        if src.is_dir():
            imgs = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() == '.img')
            if imgs:
                for img in imgs:
                    count += 1
                    rlm_v, rlm_b = parse_region_lang_mask(romfs_img_read_file(img, 'System/RegionLangMask.txt'))
                    upg = parse_int_text(
                        romfs_img_read_file(img, 'System/AocUpgradeVersion.txt')
                        or romfs_img_read_file(img, 'System/AoCUpgradeVersion.txt')
                    )
                    _check_upgrade_addon(
                        issues,
                        label=f'External DLC image {img.name}',
                        item_id=img.name,
                        title_id=title_id,
                        disp_ver=disp_ver,
                        main_bid=main_bid,
                        sel_rlm_ver=sel_rlm_ver,
                        dlc_rlm_ver=rlm_v,
                        dlc_rlm_bid=rlm_b,
                        dlc_aoc_upg=upg,
                    )
            else:
                # Loose extracted DLC folder
                count += 1
                rlm_p = src / 'System/RegionLangMask.txt'
                upg_p = src / 'System/AocUpgradeVersion.txt'
                if not upg_p.is_file():
                    upg_p = src / 'System/AoCUpgradeVersion.txt'
                rlm_v, rlm_b = parse_region_lang_mask(rlm_p.read_bytes()[:MAX_TEXT_READ] if rlm_p.is_file() else None)
                upg = parse_int_text(upg_p.read_bytes()[:MAX_TEXT_READ] if upg_p.is_file() else None)
                _check_upgrade_addon(
                    issues,
                    label=f'External DLC folder {src.name}',
                    item_id=src.name,
                    title_id=title_id,
                    disp_ver=disp_ver,
                    main_bid=main_bid,
                    sel_rlm_ver=sel_rlm_ver,
                    dlc_rlm_ver=rlm_v,
                    dlc_rlm_bid=rlm_b,
                    dlc_aoc_upg=upg,
                )
        elif src.is_file() and src.suffix.lower() == '.img':
            count += 1
            rlm_v, rlm_b = parse_region_lang_mask(romfs_img_read_file(src, 'System/RegionLangMask.txt'))
            upg = parse_int_text(
                romfs_img_read_file(src, 'System/AocUpgradeVersion.txt')
                or romfs_img_read_file(src, 'System/AoCUpgradeVersion.txt')
            )
            _check_upgrade_addon(
                issues,
                label=f'External DLC image {src.name}',
                item_id=src.name,
                title_id=title_id,
                disp_ver=disp_ver,
                main_bid=main_bid,
                sel_rlm_ver=sel_rlm_ver,
                dlc_rlm_ver=rlm_v,
                dlc_rlm_bid=rlm_b,
                dlc_aoc_upg=upg,
            )
        else:
            add_issue(
                issues,
                'error',
                'unsupported_dlc_format',
                'Unsupported DLC file for Switch 2 package',
                f'{src.name} is not a DLC folder or .img archive (--aoc-dir expects .img files).',
                item=src.name,
            )
    return count


def inspect_nup(
    nup_path: Path,
    package_opt: str | None,
    extra_updates: list[Path],
    extra_dlcs: list[Path],
    icon_out: Path | None,
) -> dict:
    issues: list[dict] = []
    if extra_updates:
        add_issue(
            issues,
            'error',
            'unsupported_external_updates',
            'External updates cannot be combined with a .nup file',
            'A .nup container already bundles its updates. Remove the extra update files or import Switch 1 NSP/XCI files instead.',
        )

    with pack_nup.Nup(nup_path) as n:
        app, base, vers, dlc = pack_nup.scan(n)
        title_id = f'{app:016X}'
        is_switch2 = title_id.startswith('04')

        available_versions = []
        valid_ids: set[str] = set()
        if base is not None and base.exefs != pack_nup.NO_DIR:
            disp = pack_nup.display_label(base)
            available_versions.append({
                'id': 'v0',
                'label': disp or 'Base (v0)',
                'version': 0,
            })
            valid_ids.add('v0')
        for v in sorted(vers):
            disp = pack_nup.display_label(vers[v])
            vid = f'v{v}'
            available_versions.append({
                'id': vid,
                'label': disp or vid,
                'version': v,
            })
            valid_ids.add(vid)

        selected_pkg = None
        selected_id = None
        if package_opt:
            want = package_opt.strip().lower()
            if want == 'v0' and base is not None and base.exefs != pack_nup.NO_DIR:
                selected_pkg, selected_id = base, 'v0'
            elif want.startswith('v') and want[1:].isdigit() and int(want[1:]) in vers:
                vnum = int(want[1:])
                selected_pkg, selected_id = vers[vnum], f'v{vnum}'
            else:
                avail_str = ', '.join(v['id'] for v in available_versions) or 'none'
                add_issue(
                    issues,
                    'error',
                    'invalid_package_version',
                    f'Version {package_opt} is not in this .nup',
                    f'Requested version "{package_opt}" was not found. Available versions: {avail_str}.',
                )
        if selected_pkg is None:
            if vers:
                vmax = max(vers)
                selected_pkg, selected_id = vers[vmax], f'v{vmax}'
            elif base is not None and base.exefs != pack_nup.NO_DIR:
                selected_pkg, selected_id = base, 'v0'

        if selected_pkg is None:
            raise pack_nup.Error('No selectable game package found in NUP')

        if dlc and extra_dlcs:
            add_issue(
                issues,
                'error',
                'conflicting_external_dlc',
                'External DLC conflicts with DLC already inside this .nup',
                'This .nup already includes bundled DLC; remove the separate DLC entries (--aoc-dir cannot be combined with embedded NUP DLC).',
            )

        fallback = pack_nup.app_package(n)
        meta = fallback.meta(say=lambda *_: None) if fallback is not None and fallback is not selected_pkg else {}
        meta.update(selected_pkg.meta(say=lambda *_: None))
        nacp_bytes = meta.get(pack_nup.T_NACP)
        nacp_title, nacp_disp = parse_nacp_title_and_version(nacp_bytes)
        # Match build_ipa_from_nsp.py precedence: NACP display version first, then NUP label, then version ID
        disp_ver = nacp_disp or pack_nup.display_label(selected_pkg) or selected_id

        saved_icon = None
        if icon_out is not None:
            icon_bytes = pack_nup.icon_of(meta) or (
                pack_nup.icon_of(base.meta(say=lambda *_: None))
                if base is not None and base is not selected_pkg else None
            )
            if icon_bytes:
                icon_out.parent.mkdir(parents=True, exist_ok=True)
                icon_out.write_bytes(icon_bytes)
                saved_icon = str(icon_out)

        # Validate main NSO header without decompressing the entire executable (M5)
        main_bid = None
        if selected_pkg.exefs == pack_nup.NO_DIR:
            add_issue(
                issues,
                'error',
                'missing_executable',
                'Missing ExeFS code directory',
                f'Package {selected_id} has no ExeFS directory.',
            )
        else:
            mi = n.child(selected_pkg.exefs, b'main')
            if mi is None:
                add_issue(
                    issues,
                    'error',
                    'missing_executable',
                    'Missing main executable in ExeFS',
                    f'Package {selected_id} does not contain ExeFS/main.',
                )
            else:
                hdr = n.head(mi, 0x100)
                main_bid = main_build_id_from_nso(hdr)
                if main_bid is None:
                    add_issue(
                        issues,
                        'error',
                        'corrupt_executable',
                        'Corrupt or truncated main executable',
                        f'ExeFS/main in package {selected_id} is not a valid NSO0 executable (header {len(hdr or b"")} bytes).',
                    )

        romfs_dir = pack_nup.romfs_of(selected_pkg, base)
        romfs_bytes = n.tree_bytes(romfs_dir) if romfs_dir != pack_nup.NO_DIR else 0
        sibs = pack_nup.sibling_romfs(n, selected_pkg)
        has_prog0 = 0 in sibs
        for sd in sibs.values():
            romfs_bytes += n.tree_bytes(sd)
        dlc_bytes = sum(n.tree_bytes(dk.romfs) for dk in dlc.values() if dk.romfs != pack_nup.NO_DIR)
        total_romfs = romfs_bytes + dlc_bytes

        # --- Switch 2 Edition consistency checks ---
        sel_rlm_ver, sel_rlm_bid = parse_region_lang_mask(
            nup_find_file(n, romfs_dir, 'System/RegionLangMask.txt')
        )
        sel_aoc_upg = parse_int_text(
            nup_find_file(n, romfs_dir, 'System/AocUpgradeVersion.txt')
            or nup_find_file(n, romfs_dir, 'System/AoCUpgradeVersion.txt')
        )
        has_merged_upgrade = (
            nup_has_path(n, romfs_dir, 'System/AddressTable')
            and sel_aoc_upg is not None
            and sel_aoc_upg >= 3
        )

        # Check 1: Switch 2 secondary program update with stub RomFS and no sibling Program 0
        if (app & 0xFFF) != 0 and selected_pkg.romfs != pack_nup.NO_DIR:
            own_romfs_bytes = n.tree_bytes(selected_pkg.romfs)
            if own_romfs_bytes < 1024 * 1024 and not has_prog0:
                add_issue(
                    issues,
                    'error',
                    'missing_program0',
                    'Missing Switch 1 base data (Program 0)',
                    (
                        f'Package {selected_id} ({disp_ver}) only contains a {own_romfs_bytes}-byte stub RomFS '
                        f'and no Switch 1 Program 0 sibling in this NUP. Base assets and shaders are missing.'
                    ),
                )

        # Check 2: Main executable vs its own merged RomFS mismatch
        if main_bid and sel_rlm_bid and not sel_rlm_bid.startswith(main_bid[:16]):
            add_issue(
                issues,
                'error',
                'exefs_romfs_mismatch',
                'Executable and RomFS version mismatch',
                (
                    f'Executable main (build {main_bid[:16]}) does not match RomFS RegionLangMask '
                    f'(version {sel_rlm_ver or "?"}, build {sel_rlm_bid[:16]}). '
                    f'This NUP combines code and data from different game versions.'
                ),
            )

        # Check 3: Upgrade add-on version mismatch (skip if RomFS already carries merged >=3 upgrade table!)
        if not has_merged_upgrade:
            for dtid, dk in dlc.items():
                dlc_rlm_ver, dlc_rlm_bid = parse_region_lang_mask(
                    nup_find_file(n, dk.romfs, 'System/RegionLangMask.txt')
                )
                dlc_aoc_upg = parse_int_text(
                    nup_find_file(n, dk.romfs, 'System/AocUpgradeVersion.txt')
                    or nup_find_file(n, dk.romfs, 'System/AoCUpgradeVersion.txt')
                )
                _check_upgrade_addon(
                    issues,
                    label=f'Bundled add-on {dtid:016X}',
                    item_id=f'{dtid:016X}',
                    title_id=title_id,
                    disp_ver=disp_ver,
                    main_bid=main_bid,
                    sel_rlm_ver=sel_rlm_ver,
                    dlc_rlm_ver=dlc_rlm_ver,
                    dlc_rlm_bid=dlc_rlm_bid,
                    dlc_aoc_upg=dlc_aoc_upg,
                )

        ext_dlc_count = 0
        if extra_dlcs and not has_merged_upgrade:
            ext_dlc_count = _inspect_external_dlc_sources(
                extra_dlcs,
                issues,
                title_id=title_id,
                disp_ver=disp_ver,
                main_bid=main_bid,
                sel_rlm_ver=sel_rlm_ver,
            )
        elif extra_dlcs:
            ext_dlc_count = len(extra_dlcs)

        if (app & 0xFFF) != 0 and not dlc and not extra_dlcs and sel_aoc_upg is None:
            add_issue(
                issues,
                'warning',
                'missing_upgrade_dlc',
                'No Switch 2 Upgrade add-on detected',
                'This Switch 2 Edition usually requires its upgrade pack add-on (either embedded in the NUP or supplied via DLC).',
            )

        return {
            'format': 'nup',
            'title_id': title_id,
            'title_id_authoritative': True,
            'name': nacp_title or nup_path.stem,
            'is_switch2': is_switch2,
            'requires_keys': False,
            'selected_version': selected_id,
            'selected_display_version': disp_ver,
            'available_versions': available_versions,
            'main_build_id': main_bid,
            'dlc_count': len(dlc) + ext_dlc_count,
            'has_sibling_program0': has_prog0,
            'estimated_romfs_bytes': total_romfs,
            'input_size_bytes': nup_path.stat().st_size,
            'icon_path': saved_icon,
            'issues': issues,
        }


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                if not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def inspect_dump(
    dump_path: Path,
    package_opt: str | None,
    extra_updates: list[Path],
    extra_dlcs: list[Path],
    icon_out: Path | None,
) -> dict:
    issues: list[dict] = []
    if extra_updates:
        add_issue(
            issues,
            'error',
            'unsupported_external_updates',
            'External updates cannot be combined with a dump folder',
            'Dump folders read updates from their own updates/<version>/ subfolder.',
        )

    app, vers, dlc = pack_dump.scan(dump_path)
    progs = pack_dump.programs(dump_path)
    has_prog0 = False

    if progs:
        sel = max(progs)
        pid = pack_dump.program_id(progs[sel] / 'exefs/main.npdm')
        prof = load_game_profile(f'{pid:016X}')
        if prof and prof.get('program_of') is not None:
            first = prof['program_of']
            match = next((i for i, p in sorted(progs.items()) if pack_dump.program_id(p / 'exefs/main.npdm') == first), None)
            if match is not None:
                sel, pid = match, first
        available = [{'id': 'v0', 'label': 'Base (v0)', 'version': 0}]
        if package_opt and package_opt.strip().lower() != 'v0':
            add_issue(
                issues,
                'error',
                'invalid_package_version',
                f'Version {package_opt} is not in this dump',
                'This KaiDump folder only holds v0.',
            )
        selected_id = 'v0'
        sel_dir = progs[sel]
        has_prog0 = 0 in progs and sel != 0
        size_dirs = [sel_dir / 'exefs', sel_dir / 'romfs']
        if has_prog0:
            size_dirs.append(progs[0] / 'romfs')
    else:
        base = pack_dump.base_of(dump_path)
        versions: dict[str, tuple[int, Path]] = {}
        if base is not None and (base / 'romfs').is_dir():
            versions['v0'] = (0, base)
        for v, src in sorted(vers.items()):
            versions[f'v{v}'] = (v, src)
        if not versions and base is not None:
            versions['v0'] = (0, base)

        available = [
            {'id': vid, 'label': 'Base (v0)' if vnum == 0 else vid, 'version': vnum}
            for vid, (vnum, _) in sorted(versions.items(), key=lambda kv: kv[1][0])
        ]
        if package_opt:
            want = package_opt.strip().lower()
            if want in versions:
                selected_id = want
            else:
                avail_str = ', '.join(v['id'] for v in available) or 'none'
                add_issue(
                    issues,
                    'error',
                    'invalid_package_version',
                    f'Version {package_opt} is not in this dump',
                    f'Requested version "{package_opt}" was not found. Available versions: {avail_str}.',
                )
                selected_id = max(versions, key=lambda k: versions[k][0])
        else:
            selected_id = max(versions, key=lambda k: versions[k][0])

        sel_dir = versions[selected_id][1]
        pid = pack_dump.version_program_id(sel_dir, app)
        size_dirs = [sel_dir / 'exefs', sel_dir / 'romfs']

    title_id = f'{pid:016X}'
    is_switch2 = title_id.startswith('04')

    if dlc and extra_dlcs:
        add_issue(
            issues,
            'error',
            'conflicting_external_dlc',
            'External DLC conflicts with DLC already inside this dump',
            'This dump already contains dlc/ content; remove the separate DLC entries.',
        )

    main_bid = None
    main_file = sel_dir / 'exefs/main'
    if not main_file.is_file():
        add_issue(issues, 'error', 'missing_executable', 'Missing exefs/main', f'Expected {main_file}.')
    else:
        with main_file.open('rb') as f:
            main_bid = main_build_id_from_nso(f.read(0x100))
        if main_bid is None:
            add_issue(issues, 'error', 'corrupt_executable', 'Corrupt exefs/main', f'{main_file} is not a valid NSO0 executable.')

    ctrl = pack_dump.control_sources(sel_dir, app=pid)
    nacp_title, nacp_disp = None, None
    if ctrl.get('control.nacp') is not None:
        nacp_title, nacp_disp = parse_nacp_title_and_version(ctrl['control.nacp'].read_bytes())

    saved_icon = None
    if icon_out is not None and ctrl.get('icon.jpg') is not None:
        icon_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ctrl['icon.jpg'], icon_out)
        saved_icon = str(icon_out)

    # Check RomFS vs DLC upgrade consistency on dumps too
    sel_romfs = sel_dir / 'romfs'
    rlm_file = sel_romfs / 'System/RegionLangMask.txt'
    sel_rlm_ver, sel_rlm_bid = parse_region_lang_mask(rlm_file.read_bytes()[:MAX_TEXT_READ] if rlm_file.is_file() else None)
    if main_bid and sel_rlm_bid and not sel_rlm_bid.startswith(main_bid[:16]):
        add_issue(
            issues,
            'error',
            'exefs_romfs_mismatch',
            'Executable and RomFS version mismatch',
            f'main (build {main_bid[:16]}) does not match RomFS RegionLangMask ({sel_rlm_bid[:16]}).',
        )

    ext_dlc_count = 0
    if extra_dlcs:
        ext_dlc_count = _inspect_external_dlc_sources(
            extra_dlcs,
            issues,
            title_id=title_id,
            disp_ver=nacp_disp or selected_id,
            main_bid=main_bid,
            sel_rlm_ver=sel_rlm_ver,
        )

    # Sum only the selected version's tree + DLC folders (never unrelated previous _build folders!)
    romfs_size = sum(dir_size_bytes(d) for d in size_dirs)
    for drom in dlc.values():
        romfs_size += dir_size_bytes(drom)

    return {
        'format': 'dump',
        'title_id': title_id,
        'title_id_authoritative': True,
        'name': nacp_title or dump_path.name,
        'is_switch2': is_switch2,
        'requires_keys': False,
        'selected_version': selected_id,
        'selected_display_version': nacp_disp or selected_id,
        'available_versions': available,
        'main_build_id': main_bid,
        'dlc_count': len(dlc) + ext_dlc_count,
        'has_sibling_program0': has_prog0,
        'estimated_romfs_bytes': romfs_size,
        'input_size_bytes': romfs_size,
        'icon_path': saved_icon,
        'issues': issues,
    }


def _normalize_switch1_base_id(tid_hex: str) -> str:
    """Normalize a Switch 1 base/update/DLC Title ID to its base application ID."""
    tid_int = int(tid_hex, 16)
    low = tid_int & 0xFFF
    if low == 0x800:
        tid_int &= ~0xFFF
    elif low >= 0x001 and low != 0x800:
        # Switch 1 AOC/DLC IDs live at base + 0x1000 + index (e.g. 010015100B515001 -> 010015100B514000)
        if tid_int >= 0x1000:
            tid_int = (tid_int - 0x1000) & ~0xFFF
    return f'{tid_int:016X}'


def _inspect_pfs0_title_id(path: Path) -> tuple[bool, str | None]:
    """Validate PFS0 magic (.nsp/.nsz) and extract authoritative Title ID from .tik/.cert/.cnmt.xml entries."""
    try:
        with path.open('rb') as f:
            hdr = f.read(16)
            if len(hdr) < 16 or hdr[:4] != b'PFS0':
                return False, None
            file_count, str_size, _ = struct.unpack_from('<III', hdr, 4)
            if file_count == 0 or file_count > 4096 or str_size > 2 * 1024 * 1024:
                return True, None
            table_bytes = f.read(file_count * 24)
            str_table = f.read(str_size)
            if len(table_bytes) < file_count * 24:
                return False, None
            names: list[str] = []
            for i in range(file_count):
                _, _, noff, _ = struct.unpack_from('<QQII', table_bytes, i * 24)
                if noff < len(str_table):
                    raw = str_table[noff:].split(b'\x00', 1)[0]
                    names.append(raw.decode('utf-8', errors='ignore'))
            # Prefer ticket/cert names (first 16 hex chars = Rights ID's exact Title ID)
            for nm in names:
                low = nm.lower()
                if low.endswith('.tik') or low.endswith('.cert'):
                    m = re.match(r'^([0-9a-f]{16})', low)
                    if m and m.group(1).startswith(('0100', '0400')):
                        return True, _normalize_switch1_base_id(m.group(1))
            return True, None
    except OSError:
        return False, None


def _validate_xci_magic(path: Path) -> bool:
    try:
        with path.open('rb') as f:
            hdr = f.read(0x104)
            return len(hdr) >= 0x104 and hdr[0x100:0x104] == b'HEAD'
    except OSError:
        return False


def inspect_switch1(
    input_path: Path,
    extra_updates: list[Path],
    extra_dlcs: list[Path],
    keys_path: Path | None,
) -> dict:
    issues: list[dict] = []
    all_files: list[Path] = []
    bad_files: list[str] = []

    if input_path.is_file():
        ext = input_path.suffix.lower()
        if ext not in SWITCH1_EXTS:
            add_issue(
                issues,
                'error',
                'unsupported_file_format',
                f'Unsupported file type ({ext or "no extension"})',
                f'Expected a Switch 2 .nup, Switch 1 .nsp/.xci/.nsz/.xcz, or an extracted dump folder — got {input_path.name}.',
            )
            fmt = 'unknown'
        else:
            all_files.append(input_path)
            fmt = 'xci_file' if ext in ('.xci', '.xcz') else 'nsp_file'
    else:
        fmt = 'nsp_folder'
        for child in sorted(input_path.iterdir()):
            if child.is_file() and child.suffix.lower() in SWITCH1_EXTS:
                all_files.append(child)

    for extra in extra_updates + extra_dlcs:
        if not extra.exists():
            add_issue(issues, 'error', 'missing_extra_file', 'Selected update/DLC file not found', str(extra), item=str(extra))
        elif extra.is_file():
            if extra.suffix.lower() in SWITCH1_EXTS:
                all_files.append(extra)
            else:
                add_issue(
                    issues,
                    'error',
                    'unsupported_extra_file',
                    f'Unsupported Switch 1 add-on file: {extra.name}',
                    'Switch 1 updates and DLCs must be .nsp, .nsz, .xci, or .xcz files.',
                    item=extra.name,
                )
        elif extra.is_dir():
            found = [c for c in sorted(extra.iterdir()) if c.is_file() and c.suffix.lower() in SWITCH1_EXTS]
            if not found:
                add_issue(
                    issues,
                    'warning',
                    'empty_extra_folder',
                    f'No .nsp/.nsz files in {extra.name}',
                    'The selected folder contains no Switch 1 package files.',
                    item=extra.name,
                )
            all_files.extend(found)

    if not all_files and fmt != 'unknown':
        add_issue(
            issues,
            'error',
            'no_game_files',
            'No Switch game files found',
            f'Expected .nup, .nsp, .xci, .nsz, .xcz, or an extracted dump folder at {input_path}.',
        )

    # Validate container magic + extract authoritative Title ID from PFS0 ticket headers when present
    auth_tid: str | None = None
    has_compressed = False
    for f in all_files:
        ext = f.suffix.lower()
        if ext in COMPRESSED_S1_EXTS:
            has_compressed = True
        if ext in ('.nsp', '.nsz'):
            ok_magic, pfs_tid = _inspect_pfs0_title_id(f)
            if not ok_magic:
                bad_files.append(f.name)
            elif pfs_tid and auth_tid is None:
                auth_tid = pfs_tid
        elif ext in ('.xci', '.xcz'):
            if not _validate_xci_magic(f):
                bad_files.append(f.name)

    for bf in bad_files:
        add_issue(
            issues,
            'error',
            'corrupt_package_magic',
            f'Invalid or corrupted Switch package: {bf}',
            f'{bf} does not have a valid Switch NSP (PFS0) or XCI (HEAD) header.',
            item=bf,
        )

    if has_compressed:
        has_nsz = shutil.which('nsz') is not None or importlib.util.find_spec('nsz') is not None
        if not has_nsz:
            add_issue(
                issues,
                'error',
                'missing_nsz_decompressor',
                'NSZ/XCZ decompressor (nsz) not installed',
                'Compressed .nsz/.xcz files require the Python `nsz` package (pip install nsz) or decompressing to .nsp first.',
            )

    if not keys_path or not keys_path.is_file():
        add_issue(
            issues,
            'error',
            'missing_prod_keys',
            'prod.keys required for Switch 1 games',
            'Select your prod.keys file once in Settings (or on this screen) to unpack Switch 1 NSP/XCI files.',
        )

    # Fallback: filename [0100...] convention (non-authoritative)
    title_id = auth_tid
    authoritative = auth_tid is not None
    if title_id is None:
        for f in all_files:
            m = re.search(r'(0100[0-9A-Fa-f]{12})', f.name)
            if m:
                title_id = _normalize_switch1_base_id(m.group(1))
                break

    total_bytes = sum(f.stat().st_size for f in all_files if f.is_file())
    return {
        'format': fmt,
        'title_id': title_id,
        'title_id_authoritative': authoritative,
        'name': input_path.stem if input_path.is_file() else input_path.name,
        'is_switch2': False,
        'requires_keys': True,
        'selected_version': None,
        'selected_display_version': None,
        'available_versions': [],
        'main_build_id': None,
        'dlc_count': len(extra_dlcs),
        'has_sibling_program0': False,
        'estimated_romfs_bytes': total_bytes,
        'input_size_bytes': total_bytes,
        'icon_path': None,
        'issues': issues,
    }


def enrich_with_profile_and_system(
    report: dict,
    target_dir: Path | None,
    device_ram_gb: float | None,
) -> dict:
    issues: list[dict] = report['issues']
    title_id = report.get('title_id')
    profile = load_game_profile(title_id)
    report['has_profile'] = profile is not None
    if profile:
        report['profile_name'] = profile['name']
        report['profile_gfx'] = profile['gfx'] or 'nvn'
        report['profile_mem_reserve_bytes'] = profile['mem_reserve']
        report['profile_app_pool_bytes'] = profile['app_pool']
        if not report.get('name') or report['name'] == title_id:
            report['name'] = profile['name'] or report['name']
        main_bid = (report.get('main_build_id') or '').lower()
        if main_bid and profile['builds']:
            def tok_matches(tok: str) -> bool:
                t = tok.lower()
                if '=' in t:
                    k_mod, t = t.split('=', 1)
                    if k_mod != 'main':
                        return False
                return bool(t) and (t.startswith(main_bid[:16]) or main_bid.startswith(t))

            known = any(
                any(tok_matches(tok) for tok in row[2:])
                for row in profile['builds'] if len(row) >= 3
            )
            if not known:
                add_issue(
                    issues,
                    'info',
                    'unregistered_build',
                    'Game build differs from tested profile version',
                    (
                        f'Main build {main_bid[:16]} is not in the profile\'s tested builds; '
                        f'nxnative will pack it using a derived profile.'
                    ),
                )
        if device_ram_gb and device_ram_gb > 0:
            pool = profile['app_pool'] or profile['mem_reserve'] or 0
            pool_gb = pool / (1024 ** 3)
            if pool_gb > device_ram_gb * 0.65:
                add_issue(
                    issues,
                    'warning',
                    'ios_high_memory',
                    f'High memory requirement for iOS ({pool_gb:.1f} GB pool)',
                    (
                        f'This game profile reserves up to {pool_gb:.1f} GB, while the target device '
                        f'has ~{device_ram_gb:.0f} GB physical RAM. It may hit iOS memory limits (Jetsam).'
                    ),
                )
    elif title_id:
        add_issue(
            issues,
            'info',
            'provisional_profile',
            'No built-in game profile (provisional build)',
            f'Title {title_id} is not in dm/games yet; nxnative will generate a provisional profile automatically.',
        )

    romfs_b = report.get('estimated_romfs_bytes') or report.get('input_size_bytes') or 0
    needed = int(romfs_b * 2.4) + 2 * (1024 ** 3)
    report['estimated_disk_needed_bytes'] = needed
    if target_dir:
        probe = target_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
            report['volume_free_bytes'] = free
            if free < needed:
                add_issue(
                    issues,
                    'error',
                    'insufficient_disk_space',
                    'Not enough free disk space',
                    (
                        f'Estimated space needed: {needed / (1024**3):.1f} GB, '
                        f'available on {probe}: {free / (1024**3):.1f} GB. '
                        f'Free up space or choose an external drive in Storage & Settings.'
                    ),
                )
            elif free < needed + 5 * (1024 ** 3):
                add_issue(
                    issues,
                    'warning',
                    'low_disk_space',
                    'Disk space will be tight',
                    (
                        f'Estimated space needed: {needed / (1024**3):.1f} GB, '
                        f'available on {probe}: {free / (1024**3):.1f} GB.'
                    ),
                )
        except OSError:
            report['volume_free_bytes'] = None
    else:
        report['volume_free_bytes'] = None

    has_error = any(i['severity'] == 'error' for i in issues)
    report['ok'] = not has_error
    return report


def inspect(
    input_path: Path,
    updates: list[Path],
    dlcs: list[Path],
    keys_path: Path | None,
    package_opt: str | None,
    target_dir: Path | None,
    device_ram_gb: float | None,
    icon_out: Path | None,
) -> dict:
    try:
        if not input_path.exists():
            return {
                'ok': False,
                'format': 'unknown',
                'issues': [{
                    'severity': 'error',
                    'code': 'missing_input',
                    'title': 'File or folder not found',
                    'detail': str(input_path),
                }],
            }

        target = input_path
        if input_path.is_dir():
            children = sorted(input_path.iterdir())
            nups = [p for p in children if p.is_file() and p.suffix.lower() == '.nup']
            s1 = [p for p in children if p.is_file() and p.suffix.lower() in SWITCH1_EXTS]
            if len(nups) == 1 and not s1:
                target = nups[0]

        if target.is_file() and target.suffix.lower() == '.nup':
            if not pack_nup.is_nup(target):
                return {
                    'ok': False,
                    'format': 'unknown',
                    'name': target.name,
                    'issues': [{
                        'severity': 'error',
                        'code': 'corrupt_package_magic',
                        'title': 'Invalid .nup file',
                        'detail': f'{target.name} does not start with a valid NUP header.',
                    }],
                }
            report = inspect_nup(target, package_opt, updates, dlcs, icon_out)
        elif target.is_file() and pack_nup.is_nup(target):
            report = inspect_nup(target, package_opt, updates, dlcs, icon_out)
        elif target.is_dir() and pack_dump.is_dump(target):
            report = inspect_dump(target, package_opt, updates, dlcs, icon_out)
        else:
            report = inspect_switch1(target, updates, dlcs, keys_path)

        return enrich_with_profile_and_system(report, target_dir, device_ram_gb)
    except Exception as exc:
        return {
            'ok': False,
            'format': 'unknown',
            'name': input_path.name,
            'issues': [{
                'severity': 'error',
                'code': 'inspect_failed',
                'title': 'Unable to read game package',
                'detail': str(exc),
            }],
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Pre-validate a Switch / Switch 2 game input and print JSON.')
    ap.add_argument('input', type=Path, help='Primary game file (.nup/.nsp/.xci) or folder')
    ap.add_argument('--update', action='append', type=Path, default=[], help='Additional update file(s)')
    ap.add_argument('--dlc', action='append', type=Path, default=[], help='Additional DLC file(s) or --aoc-dir folder')
    ap.add_argument('-k', '--keys', type=Path, default=None, help='Path to prod.keys')
    ap.add_argument('-p', '--package', default=None, help='Selected package version (e.g. v0, v327680)')
    ap.add_argument('--target-dir', type=Path, default=None, help='Target volume path for free-space check')
    ap.add_argument('--device-ram-gb', type=float, default=None, help='Target iOS device RAM in GB')
    ap.add_argument('--icon-out', type=Path, default=None, help='Write extracted game icon preview to this path')
    args = ap.parse_args(argv)

    result = inspect(
        input_path=args.input,
        updates=args.update,
        dlcs=args.dlc,
        keys_path=args.keys,
        package_opt=args.package,
        target_dir=args.target_dir,
        device_ram_gb=args.device_ram_gb,
        icon_out=args.icon_out,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
