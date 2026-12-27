import AppKit
import NxNativeCore
import SwiftUI
import UniformTypeIdentifiers

/// Redesigned 4-view macOS launcher for nxnative: Library, Import (Game/Update/DLC + pre-validation),
/// iPhone & iPad (1-click deploy & 7-day re-sign), and Storage.
struct ContentView: View {
    @Bindable var state: AppState
    @State private var isDropTargeted = false

    var body: some View {
        NavigationSplitView {
            sidebar
        } detail: {
            VStack(spacing: 0) {
                if state.environmentIssueCount > 0 || state.isRepairing {
                    environmentWarningBar
                    Divider()
                }
                detailContent
            }
            .navigationTitle(state.selectedTab.rawValue)
            .toolbar {
                if state.updateStatus.availableRelease != nil {
                    ToolbarItem(placement: .automatic) {
                        Button {
                            state.showingUpdateSheet = true
                        } label: {
                            Label("Update Available", systemImage: "arrow.down.circle.fill")
                        }
                        .tint(.blue)
                    }
                }

                ToolbarItem(placement: .automatic) {
                    Button {
                        switch state.selectedTab {
                        case .library: state.refreshLibrary()
                        case .importGame: state.inspectImportInputs()
                        case .devices: state.refreshIOSDevicesAndTeams()
                        case .storage: state.refreshStorage()
                        }
                    } label: {
                        Label("Refresh", systemImage: "arrow.clockwise")
                    }
                }

                ToolbarItem(placement: .automatic) {
                    Button {
                        state.showingSettingsSheet = true
                    } label: {
                        Label("Settings", systemImage: "gearshape")
                    }
                    .help("Environment, folders, prod.keys, and signing settings")
                }
            }
        }
        .navigationSplitViewStyle(.balanced)
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleGlobalDrop(providers)
        }
        .overlay {
            if isDropTargeted {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8]))
                    .background(Color.accentColor.opacity(0.08))
                    .padding(12)
                    .allowsHitTesting(false)
            }
        }
        .sheet(item: $state.selectedGameForSheet) { game in
            GameDetailView(state: state, game: game) {
                state.selectedGameForSheet = nil
            }
            .frame(minWidth: 740, idealWidth: 840, minHeight: 560, idealHeight: 680)
        }
        .sheet(isPresented: $state.showingSettingsSheet) {
            AppSettingsView(state: state) {
                state.showingSettingsSheet = false
            }
            .frame(minWidth: 620, idealWidth: 680, minHeight: 520, idealHeight: 620)
        }
        .sheet(isPresented: $state.showingUpdateSheet) {
            AppUpdateSheetView(state: state) {
                state.showingUpdateSheet = false
            }
            .frame(minWidth: 460, idealWidth: 500, minHeight: 230, idealHeight: 260)
        }
        .alert("Unable to Launch Game", isPresented: Binding(
            get: { state.launchErrorMessage != nil },
            set: { if !$0 { state.launchErrorMessage = nil } }
        )) {
            Button("OK") { state.launchErrorMessage = nil }
        } message: {
            Text(state.launchErrorMessage ?? "")
        }
        .alert("Clean Build Folder", isPresented: Binding(
            get: { state.cleanMessage != nil },
            set: { if !$0 { state.cleanMessage = nil } }
        )) {
            Button("OK") { state.cleanMessage = nil }
        } message: {
            Text(state.cleanMessage ?? "")
        }
        .alert("Could Not Move App to Trash", isPresented: Binding(
            get: { state.trashError != nil },
            set: { if !$0 { state.trashError = nil } }
        )) {
            Button("OK") { state.trashError = nil }
        } message: {
            Text(state.trashError?.message ?? "")
        }
        .alert("Could Not Change Icon", isPresented: Binding(
            get: { state.iconChangeError != nil },
            set: { if !$0 { state.iconChangeError = nil } }
        )) {
            Button("OK") { state.iconChangeError = nil }
        } message: {
            Text(state.iconChangeError?.message ?? "")
        }
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        VStack(spacing: 0) {
            // Compact studio brand header
            HStack(spacing: 9) {
                CartridgeShellShape()
                    .fill(
                        LinearGradient(
                            colors: [StudioPalette.switch2Top, StudioPalette.switch2Bottom],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 18, height: 24)
                    .overlay(
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Color.black.opacity(0.45))
                            .padding(.horizontal, 3.5)
                            .padding(.top, 5)
                            .padding(.bottom, 6)
                    )
                    .overlay(
                        CartridgeShellShape()
                            .strokeBorder(Color.white.opacity(0.28), lineWidth: 0.7)
                    )
                Text("nxnative")
                    .font(.system(.headline, design: .rounded).weight(.bold))
                Spacer()
            }
            .padding(.horizontal, 16)
            .padding(.top, 10)
            .padding(.bottom, 6)

            List(SidebarTab.allCases, selection: $state.selectedTab) { tab in
                HStack {
                    Label(tab.rawValue, systemImage: tab.symbolName)
                    Spacer()
                    sidebarBadge(for: tab)
                }
                .tag(tab)
            }
            .listStyle(.sidebar)

            if state.isBuilding || state.isDeployingIOS {
                Divider()
                sidebarBuildMiniCard
            }

            Divider()

            HStack(spacing: 8) {
                Button {
                    state.showingSettingsSheet = true
                    state.runHealthCheck()
                } label: {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(state.environmentIssueCount == 0 ? StudioPalette.emeraldGlow : StudioPalette.amberGlow)
                            .frame(width: 7, height: 7)
                            .shadow(color: (state.environmentIssueCount == 0 ? StudioPalette.emeraldGlow : StudioPalette.amberGlow).opacity(0.8), radius: 3)
                        Text(state.environmentIssueCount == 0 ? "Studio Ready" : "\(state.environmentIssueCount) Setup Issue\(state.environmentIssueCount == 1 ? "" : "s")")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .buttonStyle(.plain)

                Spacer()

                Text("v\(state.currentAppVersion)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
        .navigationSplitViewColumnWidth(min: 196, ideal: 214, max: 244)
    }

    @ViewBuilder
    private func sidebarBadge(for tab: SidebarTab) -> some View {
        switch tab {
        case .library:
            let macIDs = Set(state.games.map { $0.titleID.uppercased() })
            let iosOnlyTitles = Set(state.iosInstalledApps.map { $0.titleID.uppercased() }).subtracting(macIDs)
            let total = state.games.count + iosOnlyTitles.count
            if total > 0 {
                pillBadge("\(total)", color: .secondary, foreground: .secondary)
            }
        case .importGame:
            let pending = (state.isBuilding ? 1 : 0) + state.buildQueue.pending.count
            if pending > 0 {
                pillBadge("\(pending)", color: StudioPalette.cyanGlow, foreground: StudioPalette.inkOnBright)
            }
        case .devices:
            if state.expiringOrExpiredIOSAppCount > 0 {
                pillBadge("\(state.expiringOrExpiredIOSAppCount)", color: StudioPalette.amberGlow, foreground: StudioPalette.inkOnBright)
            } else if state.connectedIOSDeviceCount > 0 {
                pillBadge("\(state.connectedIOSDeviceCount)", color: StudioPalette.emeraldGlow, foreground: StudioPalette.inkOnBright)
            }
        case .storage:
            if state.storageSummary.totalReclaimableBytes >= 1_000_000_000 {
                pillBadge(
                    ByteCountFormatter.string(fromByteCount: state.storageSummary.totalReclaimableBytes, countStyle: .file),
                    color: StudioPalette.amberGlow,
                    foreground: StudioPalette.inkOnBright
                )
            }
        }
    }

    private func pillBadge(_ text: String, color: Color, foreground: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.bold).monospacedDigit())
            .foregroundStyle(foreground)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(color == .secondary ? Color.secondary.opacity(0.18) : color, in: Capsule())
    }

    private var sidebarBuildMiniCard: some View {
        let title: String = {
            if state.isDeployingIOS {
                let dev = state.iosDeployDeviceName.isEmpty ? "device" : state.iosDeployDeviceName
                return BuildStagePresenter.describe(
                    deployPhase: state.iosDeployPhase ?? .preparing,
                    deviceName: dev
                ).title
            }
            return BuildStagePresenter.describe(
                stageName: state.buildStageName,
                stepName: state.buildStepName
            ).title
        }()
        let activeFraction: Double? = state.isDeployingIOS ? state.iosDeployFraction : state.buildFraction

        return Button {
            state.selectedTab = state.isDeployingIOS ? .devices : .importGame
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text(title)
                        .font(.caption.weight(.medium))
                        .lineLimit(1)
                    Spacer(minLength: 2)
                    if let frac = activeFraction {
                        Text("\(Int((min(max(frac, 0), 1) * 100).rounded()))%")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
                if let frac = activeFraction {
                    ProgressView(value: min(max(frac, 0), 1))
                        .tint(state.isDeployingIOS ? StudioPalette.emeraldGlow : StudioPalette.cyanGlow)
                        .controlSize(.small)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                (state.isDeployingIOS ? StudioPalette.emeraldGlow : StudioPalette.cyanGlow).opacity(0.08),
                in: RoundedRectangle(cornerRadius: 8)
            )
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
        }
        .buttonStyle(.plain)
    }

    // MARK: - Detail Content

    @ViewBuilder
    private var detailContent: some View {
        switch state.selectedTab {
        case .library:
            LibraryView(state: state)
        case .importGame:
            ImportGameView(state: state)
        case .devices:
            IOSDevicesView(state: state)
        case .storage:
            StorageView(state: state)
        }
    }

    private var environmentWarningBar: some View {
        HStack(spacing: 10) {
            if state.isRepairing {
                ProgressView().controlSize(.small)
                Text("Installing missing tools…")
                    .font(.callout)
                Spacer()
                Button("Cancel", role: .destructive) { state.cancelRepair() }
                    .controlSize(.small)
            } else {
                Image(systemName: "wrench.and.screwdriver.fill")
                    .foregroundStyle(.orange)
                Text("\(state.environmentIssueCount) setup item\(state.environmentIssueCount == 1 ? "" : "s") need attention before building.")
                    .font(.callout)
                Spacer()
                if !state.automatedRepairActions.isEmpty {
                    Button("Fix Automatically") {
                        state.repairAll()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                Button("Details…") {
                    state.showingSettingsSheet = true
                }
                .controlSize(.small)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
        .background(Color.orange.opacity(0.1))
    }

    // MARK: - Global Drag & Drop (deterministic order, keys/app/game routing)

    private func handleGlobalDrop(_ providers: [NSItemProvider]) -> Bool {
        DropURLCollector.collect(from: providers) { urls in
            guard !urls.isEmpty else { return }
            let apps = urls.filter { $0.pathExtension.lowercased() == "app" }
            let keysFiles = urls.filter { $0.pathExtension.lowercased() == "keys" || $0.lastPathComponent.lowercased() == "prod.keys" }
            let others = urls.filter { !apps.contains($0) && !keysFiles.contains($0) }

            if let keys = keysFiles.first {
                state.defaultKeysPath = keys.path
                if !state.importBasePath.isEmpty {
                    state.inspectImportInputs()
                }
            }
            if !apps.isEmpty {
                let added = state.addAppBundles(at: apps)
                if added > 0 && others.isEmpty {
                    state.selectedTab = .library
                    return
                }
            }
            if let first = others.first {
                state.setImportBase(first)
                if others.count > 1 && state.importAcceptsExternalUpdates {
                    state.addImportUpdates(Array(others.dropFirst()))
                }
                state.selectedTab = .importGame
            }
        }
        return true
    }
}

/// Collects dropped file URLs preserving the exact provider index order (fixes UI #16 non-deterministic order).
final class DropURLCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var slots: [URL?]

    init(count: Int) {
        self.slots = Array(repeating: nil, count: count)
    }

    func set(_ url: URL, at index: Int) {
        lock.withLock {
            if index >= 0 && index < slots.count {
                slots[index] = url
            }
        }
    }

    func snapshot() -> [URL] {
        lock.withLock { slots.compactMap { $0 } }
    }

    static func collect(from providers: [NSItemProvider], completion: @escaping @MainActor ([URL]) -> Void) {
        let group = DispatchGroup()
        let box = DropURLCollector(count: providers.count)
        for (idx, provider) in providers.enumerated() {
            group.enter()
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                defer { group.leave() }
                if let data = item as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) {
                    box.set(url, at: idx)
                } else if let url = item as? URL {
                    box.set(url, at: idx)
                }
            }
        }
        group.notify(queue: .main) {
            let result = box.snapshot()
            MainActor.assumeIsolated {
                completion(result)
            }
        }
    }
}
