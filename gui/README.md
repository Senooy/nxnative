# nxnative macOS Launcher

Native SwiftUI macOS launcher for `Senooy/nxnative` — one app to prepare, validate, build, play on Mac, manage shaders and disk usage, and install/re-sign games on iPhone & iPad without touching the Terminal or Xcode.

## Views & Features

- **Library (Cartridge Shelf)**: Physical Switch 1 (matte graphite) and Switch 2 (crimson) cartridge shelf unifying Mac `.app` bundles and iPhone/iPad installed cartridges, with a featured hero showcase, Switch 1 / Switch 2 / iPhone & iPad / Updates filters, shader freshness LEDs, Play / Stop (`DM_LAUNCHER=0` + `DM_EVENTS`), per-game `dm/launcher.json` settings, cheats, saves, custom art, and 1-click jump to iPhone/iPad flashing.
- **Cartridge Press (Game + Update + DLC Workbench)**: Live physical cartridge preview that transforms as you drop a base game (`.nup`, `.nsp`, `.xci`, `.nsz`, dump), with snap-in Update and DLC expansion chips (`GameInputStaging`), global `prod.keys`, instant [`scripts/inspect_game.py`](../scripts/inspect_game.py) pre-validation (< 3 s, catches `2162-0102`, missing Program 0, keys, disk space, iOS RAM), plain-language step timeline (`BuildStagePresenter`), live timers, macOS anti-sleep, and clean `SIGTERM` cancellation.
- **iPhone & iPad (Handheld Dock)**: Visual device bays via `xcrun devicectl`, Apple signing team resolution, auto `--gpu` pipeline archives (`g18p`, `g17p`, `g16p`), live `%` / ETA transfer meter, 1-click Retry Install (no recompile), 7-day / 365-day signature fuel gauges with fast < 20 s re-signing, and `Documents/log.txt`, `Documents/env.txt`, and `Documents/save` sync.
- **Storage (Cartridge Vault)**: Luminous segmented drive bars, per-cartridge breakdown (`.app`, shaders, builds, Xcode cache, protected saves), 1-click cleanup, and optional automatic post-build cleanup.
- **Settings & Environment**: 1-click health check & repair (Xcode, Metal toolchain, Homebrew tools, Python venv packages), bundled `nxnative` payload, custom Apps/Builds folders, global `prod.keys`, iOS signing defaults, and automatic `.dmg` updates from `Senooy/nxnative` GitHub Releases.

## Quick Start

```sh
./gui/build_app.sh --dmg
open gui/dist/NxNative.app
```

## Tests

```sh
swift test --package-path gui
python3 -m unittest dm/tools/tests/test_gui_app.py dm/tools/tests/test_inspect_game.py
```
