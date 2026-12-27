import AppKit
import NxNativeCore
import SwiftUI

struct StorageView: View {
    @Bindable var state: AppState
    @State private var confirmCleanAll = false

    private func buildIconMap() -> [String: String] {
        var map: [String: String] = [:]
        for g in state.games {
            if let path = g.iconURL?.path {
                map[g.titleID.uppercased()] = path
            }
        }
        for ios in state.iosInstalledApps {
            let tid = ios.titleID.uppercased()
            if map[tid] == nil, let path = ios.iconPath {
                map[tid] = path
            }
        }
        return map
    }

    var body: some View {
        let iconMap = buildIconMap()

        ZStack {
            StudioCanvasBackground(accent: StudioPalette.violetGlow)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    topSummaryCard
                    volumesSection
                    perGameSection(iconMap: iconMap)
                }
                .padding(22)
            }
        }
        .alert("Clean All Temporary Build Files?", isPresented: $confirmCleanAll) {
            Button("Clean \(formatBytes(state.storageSummary.totalReclaimableBytes))", role: .destructive) {
                state.cleanAllReclaimableStorage()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Removes authorized temporary build folders and Xcode caches while preserving all built Mac .app bundles, prepared Xcode projects, and saves.")
        }
    }

    private var topSummaryCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                HStack(spacing: 24) {
                    metric("Cartridges", value: formatBytes(state.storageSummary.totalAppBytes), color: StudioPalette.cyanGlow)
                    metric("Shaders & Builds", value: formatBytes(state.storageSummary.totalBuildBytes), color: StudioPalette.violetGlow)
                    metric("Reclaimable", value: formatBytes(state.storageSummary.totalReclaimableBytes), color: StudioPalette.amberGlow)
                    metric("Saves (Protected)", value: formatBytes(state.storageSummary.totalSaveBytes), color: StudioPalette.emeraldGlow)
                }
                Spacer()
                Button {
                    state.refreshStorage()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .disabled(state.isScanningStorage)
                .help("Rescan disk usage")

                Button {
                    confirmCleanAll = true
                } label: {
                    Label("Clean Reclaimable", systemImage: "trash")
                        .foregroundStyle(
                            state.storageSummary.totalReclaimableBytes > 0 && !state.isBuildBusy
                                ? StudioPalette.inkOnBright
                                : .secondary
                        )
                }
                .buttonStyle(.borderedProminent)
                .tint(StudioPalette.amberGlow)
                .disabled(state.storageSummary.totalReclaimableBytes == 0 || state.isBuildBusy)
            }

            Divider().overlay(StudioPalette.border)

            HStack {
                Toggle("Automatically clean temporary build folder after a Mac build succeeds", isOn: $state.autoCleanAfterBuild)
                    .font(.callout)
                Spacer()
                if state.isScanningStorage {
                    ProgressView().controlSize(.small)
                } else {
                    Text("APFS sizes are estimates")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                }
            }
        }
        .padding(16)
        .studioCard()
    }

    private var volumesSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Drives")
                .font(.headline)

            ForEach(state.storageSummary.volumes) { vol in
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        Label(vol.name, systemImage: vol.volumeURL.path == "/" ? "internaldrive.fill" : "externaldrive.fill")
                            .font(.subheadline.weight(.semibold))
                        Spacer()
                        Text("\(formatBytes(vol.availableBytes)) free of \(formatBytes(vol.totalBytes))")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }

                    GeometryReader { geo in
                        let w = max(geo.size.width, 1)
                        let usedW = w * vol.usedFraction
                        let nxW = min(usedW, w * vol.nxnativeFraction)
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.08))
                            Capsule()
                                .fill(Color.white.opacity(0.24))
                                .frame(width: usedW)
                            Capsule()
                                .fill(
                                    LinearGradient(
                                        colors: [StudioPalette.cyanGlow, StudioPalette.violetGlow],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )
                                .frame(width: nxW)
                        }
                    }
                    .frame(height: 9)

                    HStack(spacing: 16) {
                        legendDot("nxnative: ~\(formatBytes(vol.nxnativeBytes))", color: StudioPalette.cyanGlow)
                        legendDot("Other: \(formatBytes(max(0, vol.usedBytes - vol.nxnativeBytes)))", color: Color.white.opacity(0.32))
                        legendDot("Free: \(formatBytes(vol.availableBytes))", color: Color.white.opacity(0.12))
                    }
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }
                .padding(14)
                .studioCard()
            }
        }
    }

    private func perGameSection(iconMap: [String: String]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("By Cartridge")
                .font(.headline)

            if state.storageSummary.games.isEmpty {
                Text("No cartridges or build caches found yet.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .studioCard()
            } else {
                LazyVStack(spacing: 10) {
                    ForEach(state.storageSummary.games) { item in
                        gameStorageRow(item, artworkPath: iconMap[item.titleID.uppercased()])
                    }
                }
            }
        }
    }

    private func gameStorageRow(_ item: GameStorageBreakdown, artworkPath: String?) -> some View {
        HStack(spacing: 14) {
            GameCartridgeView(
                title: item.name,
                isSwitch2: item.titleID.uppercased().hasPrefix("04"),
                artworkPath: artworkPath,
                statusLED: item.reclaimableBytes > 0 ? .updateAvailable : .ready,
                hasMac: item.appSizeBytes > 0,
                hasIOS: item.hasXcodeProject,
                size: .mini
            )

            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                    Text(item.name)
                        .font(.subheadline.weight(.semibold))
                        .lineLimit(1)
                    Text(item.titleID)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                    if item.workspaces.count > 1 {
                        sizePill("\(item.workspaces.count) workspaces", color: .secondary)
                    }
                }

                // Compact wrapped pill layout safe at 940pt widths
                HStack(spacing: 6) {
                    if item.appSizeBytes > 0 {
                        sizePill("App \(formatBytes(item.appSizeBytes))", color: StudioPalette.cyanGlow)
                    }
                    if item.shaderCacheBytes > 0 {
                        sizePill("Shaders \(formatBytes(item.shaderCacheBytes))", color: StudioPalette.violetGlow)
                    }
                    if item.extractBytes + item.otherBuildBytes > 0 {
                        sizePill("Build \(formatBytes(item.extractBytes + item.otherBuildBytes))", color: StudioPalette.amberGlow)
                    }
                    if item.xcodeDerivedDataBytes > 0 {
                        sizePill("Xcode \(formatBytes(item.xcodeDerivedDataBytes))", color: StudioPalette.amberGlow)
                    }
                    if item.saveDataBytes > 0 {
                        sizePill("Saves \(formatBytes(item.saveDataBytes))", color: StudioPalette.emeraldGlow)
                    }
                }
                .lineLimit(1)
            }

            Spacer()

            Text(formatBytes(item.totalBytes))
                .font(.callout.weight(.semibold).monospacedDigit())

            if item.reclaimableBytes > 0 {
                Button {
                    state.cleanStorageForGame(item)
                } label: {
                    Label("Clean \(formatBytes(item.reclaimableBytes))", systemImage: "trash")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(state.isBuildBusy)
            }

            if let reveal = item.appURL ?? item.buildFolderURL {
                Button {
                    NSWorkspace.shared.activateFileViewerSelecting([reveal])
                } label: {
                    Image(systemName: "folder")
                }
                .buttonStyle(.borderless)
                .help("Show in Finder")
            }
        }
        .padding(12)
        .studioCard()
    }

    private func metric(_ label: String, value: String, color: Color) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.title3.weight(.bold).monospacedDigit())
                .foregroundStyle(color)
        }
    }

    private func legendDot(_ text: String, color: Color) -> some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(text)
        }
    }

    private func sizePill(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.medium))
            .foregroundStyle(color)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(color.opacity(0.15), in: Capsule())
    }

    private func formatBytes(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}
