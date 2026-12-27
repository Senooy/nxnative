#!/usr/bin/env python3
"""Unit tests for scripts/inspect_game.py (standard library only)."""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts'))
import inspect_game  # noqa: E402


def make_pfs0(entries: list[tuple[str, bytes]]) -> bytes:
    """Build a minimal valid PFS0 container (NSP layout) with the given filenames & payloads."""
    str_table = bytearray()
    table = bytearray()
    payload = bytearray()
    for name, data in entries:
        noff = len(str_table)
        str_table.extend(name.encode('utf-8') + b'\x00')
        table.extend(struct.pack('<QQII', len(payload), len(data), noff, 0))
        payload.extend(data)
    hdr = struct.pack('<4sIII', b'PFS0', len(entries), len(str_table), 0)
    return hdr + bytes(table) + bytes(str_table) + bytes(payload)


class InspectGameTests(unittest.TestCase):
    def test_parse_uncompressed_and_deflated_nacp(self):
        buf = bytearray(0x4000)
        title = b'Test Adventure'
        buf[0:len(title)] = title
        buf[0x3060:0x3065] = b'1.0.2'
        name, ver = inspect_game.parse_nacp_title_and_version(bytes(buf))
        self.assertEqual(name, 'Test Adventure')
        self.assertEqual(ver, '1.0.2')

        raw_titles = bytearray(0x6000)
        raw_titles[0:12] = b'Wonder Sw2!!'
        comp = zlib.compressobj(level=6, wbits=-15)
        zbytes = comp.compress(bytes(raw_titles)) + comp.flush()
        buf2 = bytearray(0x4000)
        struct.pack_into('<H', buf2, 0, len(zbytes))
        buf2[2:2 + len(zbytes)] = zbytes
        buf2[0x3060:0x3065] = b'1.2.1'
        name2, ver2 = inspect_game.parse_nacp_title_and_version(bytes(buf2))
        self.assertEqual(name2, 'Wonder Sw2!!')
        self.assertEqual(ver2, '1.2.1')

    def test_switch1_pfs0_extracts_authoritative_title_id_even_without_filename_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = root / 'prod.keys'
            keys.write_text('header_key = 00\n')
            # Untagged filename, valid PFS0 containing .tik for update 010015100B514800 -> normalizes to 010015100B514000
            nsp = root / 'Game A.nsp'
            nsp.write_bytes(make_pfs0([('010015100b5148000000000000000001.tik', b'\x00' * 16)]))
            report = inspect_game.inspect(
                input_path=nsp,
                updates=[],
                dlcs=[],
                keys_path=keys,
                package_opt=None,
                target_dir=root,
                device_ram_gb=8.0,
                icon_out=None,
            )
            self.assertEqual(report['title_id'], '010015100B514000')
            self.assertTrue(report['title_id_authoritative'])
            self.assertTrue(report['requires_keys'])
            codes = {i['code'] for i in report['issues']}
            self.assertNotIn('corrupt_package_magic', codes)

    def test_rejects_arbitrary_non_game_file_and_corrupt_nup_magic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = root / 'prod.keys'
            keys.write_text('k = 1\n')
            license_file = root / 'LICENSE'
            license_file.write_text('MIT License\n')
            rep1 = inspect_game.inspect(license_file, [], [], keys, None, root, None, None)
            self.assertFalse(rep1['ok'])
            self.assertIn('unsupported_file_format', {i['code'] for i in rep1['issues']})

            bad_nup = root / 'fake.nup'
            bad_nup.write_bytes(b'NOT_A_NUP_HEADER' + b'\x00' * 64)
            rep2 = inspect_game.inspect(bad_nup, [], [], None, None, root, None, None)
            self.assertFalse(rep2['ok'])
            self.assertIn('corrupt_package_magic', {i['code'] for i in rep2['issues']})

            bad_nsp = root / 'corrupt.nsp'
            bad_nsp.write_bytes(b'JUNK' + b'\x00' * 64)
            rep3 = inspect_game.inspect(bad_nsp, [], [], keys, None, root, None, None)
            self.assertFalse(rep3['ok'])
            self.assertIn('corrupt_package_magic', {i['code'] for i in rep3['issues']})

    def test_switch1_dlc_id_normalization(self):
        self.assertEqual(inspect_game._normalize_switch1_base_id('010015100B514800'), '010015100B514000')
        self.assertEqual(inspect_game._normalize_switch1_base_id('010015100B515001'), '010015100B514000')
        self.assertEqual(inspect_game._normalize_switch1_base_id('010015100B514000'), '010015100B514000')

    def test_main_build_id_rejects_truncated_nso(self):
        self.assertIsNone(inspect_game.main_build_id_from_nso(b'NSO0' + b'\x00' * 0x50))
        valid_hdr = bytearray(0x100)
        valid_hdr[0:4] = b'NSO0'
        valid_hdr[0x40:0x50] = bytes.fromhex('ec47e6f8846d2a7b6892e2682845c725')
        self.assertEqual(inspect_game.main_build_id_from_nso(bytes(valid_hdr)), 'ec47e6f8846d2a7b6892e2682845c725')

    def test_profile_memory_warning_for_ios(self):
        report = {
            'format': 'nup',
            'title_id': '040015100B514001',
            'name': 'Wonder',
            'is_switch2': True,
            'requires_keys': False,
            'main_build_id': 'ec47e6f8846d2a7b6892e2682845c725',
            'estimated_romfs_bytes': 1024,
            'input_size_bytes': 1024,
            'issues': [],
        }
        enriched = inspect_game.enrich_with_profile_and_system(report, target_dir=None, device_ram_gb=8.0)
        self.assertTrue(enriched['has_profile'])
        codes = {i['code'] for i in enriched['issues']}
        self.assertIn('ios_high_memory', codes)
        self.assertNotIn('unregistered_build', codes)


if __name__ == '__main__':
    unittest.main()
