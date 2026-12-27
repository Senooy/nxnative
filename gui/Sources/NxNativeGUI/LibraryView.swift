import AppKit
import NxNativeCore
import SwiftUI
import UniformTypeIdentifiers

enum LibraryFilter: String, CaseIterable, Identifiable {
    case all = "All"
    case switch2 = "Switch 2"
    case switch1 = "Switch 1"
    case ios = "iPhone & iPad"
    case updates = "Updates"

    var id: String { rawValue }
}

/// Unified cartridge representation combining Mac `.app` bundles and all iPhone/iPad installed instances
/// so the collector shelf displays every prepared game accurately without hiding secondary devices.
private struct LibraryCartridgeItem: Identifiable {
    let id: String
    let titleID: String
    let name: String
    let version: String
    let isSwitch2: Bool
    let macGame: GameBundle?
    let iosApps: [IOSInstalledApp]
    let artworkPath: String?

    var hasMac: Bool { macGame != nil }
    var hasIOS: Bool { !iosApps.isEmpty }

    func preferredIOSApp(selectedDeviceID: String, devicesByID: [String: IOSDevice]) -> IOSInstalledApp? {
        if let exact = iosApps.first(where: { $0.deviceUDID == selectedDeviceID }) {
            return exact
        }
        if let online = iosApps.first(where: { devicesByID[$0.deviceUDID]?.isAvailable == true }) {
            return online
        }
        return iosApps.first
    }
}

struct LibraryView: View {
    @Bindable var state: AppState
    @State private var searchText = ""
    @State private var filter: LibraryFilter = .all
    @State private var focusedCartridgeID: String?
    @State private var cleanConfirmation: (game: GameBundle, target: CleanableBuildTarget)?
    @State private var gameToTrash: GameBundle?
    @State private var missingSourceGame: (game: GameBundle, path: String)?
    @State private var rebuildBatchReport: RebuildBatchReport?

    private func buildCartridges() -> [LibraryCartridgeItem] {
        let iosGrouped = Dictionary(grouping: state.iosInstalledApps, by: { $0.titleID.uppercased() })
        var items: [LibraryCartridgeItem] = []
        var seenTitles = Set<String>()

        for game in state.games {
            let tid = game.titleID.uppercased()
            seenTitles.insert(tid)
            let apps = iosGrouped[tid] ?? []
            items.append(LibraryCartridgeItem(
                id: game.id,
                titleID: tid,
                name: game.name,
                version: game.version,
                isSwitch2: game.isSwitch2,
                macGame: game,
                iosApps: apps,
                artworkPath: game.iconURL?.path ?? apps.first?.iconPath
            ))
        }

        // Preserve insertion order for iOS-only titles
        for ios in state.iosInstalledApps {
            let tid = ios.titleID.uppercased()
            guard seenTitles.insert(tid).inserted else { continue }
            let apps = iosGrouped[tid] ?? [ios]
            items.append(LibraryCartridgeItem(
                id: "ios::\(tid)",
                titleID: tid,
                name: ios.name,
                version: ios.version,
                isSwitch2: tid.hasPrefix("04"),
                macGame: nil,
                iosApps: apps,
                artworkPath: apps.compactMap(\.iconPath).first
            ))
        }

        return items
    }

    var body: some View {
        // Precompute once per render pass (UI #23)
        let allItems = buildCartridges()
        let filtered = allItems.filter { item in
            switch filter {
            case .all:
                break
            case .switch2:
                if !item.isSwitch2 { return false }
            case .switch1:
                if item.isSwitch2 { return false }
            case .ios:
                if !item.hasIOS { return false }
            case .updates:
                guard let mac = item.macGame, state.freshness[mac.id]?.isOutdated == true else { return false }
            }
            if searchText.isEmpty { return true }
            return item.name.localizedCaseInsensitiveContains(searchText)
                || item.titleID.localizedCaseInsensitiveContains(searchText)
        }
        let focused: LibraryCartridgeItem? = {
            if let id = focusedCartridgeID, let match = filtered.first(where: { $0.id == id }) {
                return match
            }
            return filtered.first
        }()
        let storageMap = Dictionary(uniqueKeysWithValues: state.storageSummary.games.map { ($0.titleID, $0) })
        let devicesByID = Dictionary(uniqueKeysWithValues: state.iosDevices.map { ($0.id, $0) })

        ZStack {
            StudioCanvasBackground(
                accent: focused?.isSwitch2 == true ? StudioPalette.switch2Top : StudioPalette.cyanGlow
            )

            VStack(spacing: 0) {
                headerBar
                Divider().overlay(StudioPalette.border)

                if allItems.isEmpty && !state.isScanningLibrary {
                    emptyShelfState
                } else if filtered.isEmpty {
                    ContentUnavailableView(
                        "No matching cartridges",
                        systemImage: "magnifyingglass",
                        description: Text("Try another filter or search term.")
                    )
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 26) {
                            if let hero = focused {
                                heroShowcase(hero, storage: storageMap[hero.titleID], devicesByID: devicesByID)
                            }

                            VStack(alignment: .leading, spacing: 14) {
                                HStack {
                                    Text("Cartridge Shelf")
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.secondary)
                                    Text("\(filtered.count)")
                                        .font(.caption.monospacedDigit().weight(.semibold))
                                        .foregroundStyle(.secondary)
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 2)
                                        .background(Color.white.opacity(0.08), in: Capsule())
                                    Spacer()
                                }

                                LazyVGrid(
                                    columns: [GridItem(.adaptive(minimum: 184, maximum: 204), spacing: 22)],
                                    spacing: 28
                                ) {
                                    ForEach(filtered) { item in
                                        let prefIOS = item.preferredIOSApp(selectedDeviceID: state.selectedDeviceID, devicesByID: devicesByID)
                                        let iosOnline = prefIOS.flatMap { devicesByID[$0.deviceUDID]?.isAvailable } ?? false
                                        CartridgeShelfTile(
                                            item: item,
                                            preferredIOSApp: prefIOS,
                                            iosDeviceOnline: iosOnline,
                                            preferIOSLaunch: filter == .ios && prefIOS != nil,
                                            state: state,
                                            storage: storageMap[item.titleID],
                                            isSelected: focused?.id == item.id,
                                            onSelect: { focusedCartridgeID = item.id },
                                            onInspect: {
                                                if let mac = item.macGame {
                                                    state.selectedGameForSheet = mac
                                                } else {
                                                    state.selectedTab = .devices
                                                }
                                            },
                                            onPrimaryAction: {
                                                primaryAction(for: item, preferredIOS: prefIOS, iosOnline: iosOnline, preferIOS: filter == .ios)
                                            },
                                            onRebuild: { if let mac = item.macGame { triggerRebuild(for: mac) } },
                                            onPickIcon: { if let mac = item.macGame { pickIcon(for: mac) } },
                                            onClean: { game, target in cleanConfirmation = (game, target) },
                                            onTrash: { game in gameToTrash = game }
                                        )
                                    }
                                }
                            }
                        }
                        .padding(22)
                    }
                }
            }
        }
        .alert("Clean Build Folder?", isPresented: Binding(
            get: { cleanConfirmation != nil },
            set: { if !$0 { cleanConfirmation = nil } }
        )) {
            Button("Clean", role: .destructive) {
                if let item = cleanConfirmation {
                    state.cleanBuildFolder(titleID: item.game.titleID, name: item.game.name, expectedTarget: item.target)
                }
                cleanConfirmation = nil
            }
            Button("Cancel", role: .cancel) { cleanConfirmation = nil }
        } message: {
            if let item = cleanConfirmation {
                Text("Delete \(item.target.folder.path)? The app and saves are untouched; the next rebuild will re-extract from your source file.")
            }
        }
        .alert("Move App to Trash?", isPresented: Binding(
            get: { gameToTrash != nil },
            set: { if !$0 { gameToTrash = nil } }
        )) {
            Button("Move to Trash", role: .destructive) {
                if let game = gameToTrash { state.trashGame(game) }
                gameToTrash = nil
            }
            Button("Cancel", role: .cancel) { gameToTrash = nil }
        } message: {
            if let game = gameToTrash {
                Text("Move \(game.appURL.lastPathComponent) to the Trash? Saves, cheats, and settings are preserved.")
            }
        }
        .alert("Game Source Not Found", isPresented: Binding(
            get: { missingSourceGame != nil },
            set: { if !$0 { missingSourceGame = nil } }
        )) {
            Button("Choose Source…") {
                if let item = missingSourceGame { pickSourceForRebuild(item.game) }
                missingSourceGame = nil
            }
            Button("Cancel", role: .cancel) { missingSourceGame = nil }
        } message: {
            if let item = missingSourceGame {
                Text("Previous source for \(item.game.name) was not found at:\n\(item.path)")
            }
        }
        .alert(rebuildBatchReport?.alertTitle ?? "Rebuild", isPresented: Binding(
            get: { rebuildBatchReport != nil },
            set: { if !$0 { rebuildBatchReport = nil } }
        )) {
            Button("OK") { rebuildBatchReport = nil }
        } message: {
            Text(rebuildBatchReport?.alertMessage ?? "")
        }
    }

    // MARK: - Responsive Header Bar (clean at 940×640 and wide screens; restores Rebuild All)

    private var headerBar: some View {
        HStack(spacing: 10) {
            ViewThatFits(in: .horizontal) {
                Picker("Filter", selection: $filter) {
                    ForEach(LibraryFilter.allCases) { f in
                        Text(filterLabel(f)).tag(f)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(maxWidth: 380)

                Picker("Filter", selection: $filter) {
                    ForEach(LibraryFilter.allCases) { f in
                        Text(filterLabel(f)).tag(f)
                    }
                }
                .labelsHidden()
                .frame(width: 150)
            }

            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(.secondary)
                TextField("Search cartridges", text: $searchText)
                    .textFieldStyle(.plain)
                if !searchText.isEmpty {
                    Button { searchText = "" } label: {
                        Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(StudioPalette.border))
            .frame(minWidth: 140, maxWidth: 210)

            Spacer(minLength: 8)

            if !state.outdatedGames.isEmpty {
                Button {
                    let report = state.rebuildAll(outdatedOnly: true)
                    if report.needsUserNotice { rebuildBatchReport = report } else { state.selectedTab = .importGame }
                } label: {
                    Label("Update \(state.outdatedGames.count)", systemImage: "arrow.triangle.2.circlepath")
                }
                .buttonStyle(.bordered)
            }

            Menu {
                Button("Add Existing .app…", action: addExistingApp)
                Divider()
                Button("Rebuild Outdated Mac Apps") {
                    let report = state.rebuildAll(outdatedOnly: true)
                    if report.needsUserNotice { rebuildBatchReport = report } else { state.selectedTab = .importGame }
                }
                .disabled(state.outdatedGames.isEmpty)
                Button("Rebuild All Mac Apps") {
                    let report = state.rebuildAll(outdatedOnly: false)
                    if report.needsUserNotice { rebuildBatchReport = report } else { state.selectedTab = .importGame }
                }
                .disabled(state.games.isEmpty)
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuStyle(.borderlessButton)
            .frame(width: 26)
            .help("Library Actions (Add .app, Rebuild All)")

            Button {
                state.selectedTab = .importGame
            } label: {
                Label("Press Cartridge", systemImage: "plus")
            }
            .buttonStyle(.borderedProminent)
            .tint(StudioPalette.switch2Top)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(StudioPalette.canvasTop.opacity(0.75))
    }

    private func filterLabel(_ f: LibraryFilter) -> String {
        if f == .updates && !state.outdatedGames.isEmpty {
            return "\(f.rawValue) (\(state.outdatedGames.count))"
        }
        return f.rawValue
    }

    // MARK: - Hero Featured Cartridge Showcase (artwork in .background so it never inflates card height!)

    private func heroShowcase(
        _ item: LibraryCartridgeItem,
        storage: GameStorageBreakdown?,
        devicesByID: [String: IOSDevice]
    ) -> some View {
        let macGame = item.macGame
        let prefIOS = item.preferredIOSApp(selectedDeviceID: state.selectedDeviceID, devicesByID: devicesByID)
        let isRunning = macGame.map { state.runningGameIDs.contains($0.id) } ?? false
        let isStopping = macGame.map { state.stoppingGameIDs.contains($0.id) } ?? false
        let isRebuilding = macGame.map { state.isRebuilding($0) } ?? false
        let shaderStatus = macGame.flatMap { state.shaderStatuses[$0.id] }
        let iosOnline = prefIOS.flatMap { devicesByID[$0.deviceUDID]?.isAvailable } ?? false
        let revision = macGame.map { state.iconRevisions[$0.id] ?? 0 } ?? 0

        return HStack(spacing: 24) {
            GameCartridgeView(
                title: item.name,
                versionText: "v\(item.version)",
                isSwitch2: item.isSwitch2,
                artworkPath: item.artworkPath,
                artworkRevision: revision,
                statusLED: ledState(for: item, preferredIOS: prefIOS),
                hasMac: item.hasMac,
                hasIOS: item.hasIOS,
                size: .hero,
                isHovered: true
            )
            .padding(.vertical, 4)

            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 8) {
                    heroTag(
                        item.isSwitch2 ? "Switch 2" : "Switch",
                        color: item.isSwitch2 ? StudioPalette.switch2Top : Color.white.opacity(0.22),
                        foreground: .white
                    )
                    if item.hasMac {
                        heroTag("Mac", icon: "laptopcomputer", color: Color.white.opacity(0.16), foreground: .white)
                    }
                    if let prefIOS {
                        let suffix = item.iosApps.count > 1 ? " (+\(item.iosApps.count - 1))" : ""
                        heroTag("\(prefIOS.deviceName)\(suffix)", icon: "iphone", color: StudioPalette.cyanGlow.opacity(0.22), foreground: StudioPalette.cyanGlow)
                    }
                    if let shaderStatus {
                        let col: Color = {
                            switch shaderStatus.state {
                            case .upToDate: return StudioPalette.emeraldGlow
                            case .shadersOutdated: return StudioPalette.amberGlow
                            case .hostUpdateAvailable: return StudioPalette.cyanGlow
                            case .otherBranch, .unknown: return .secondary
                            }
                        }()
                        heroTag(shaderStatus.shortBadgeText, dotColor: col, color: col.opacity(0.16), foreground: col)
                    }
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text(item.name)
                        .font(.system(size: 24, weight: .bold, design: .rounded))
                        .lineLimit(2)

                    HStack(spacing: 8) {
                        Text("v\(item.version)")
                        Text("·")
                        Text(item.titleID).font(.caption.monospaced())
                        if let bytes = storage?.appSizeBytes, bytes > 0 {
                            Text("·")
                            Text(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))
                        }
                        if let prefIOS {
                            Text("·")
                            let days = prefIOS.daysRemaining()
                            let prefix = prefIOS.isExpiryEstimated ? "~" : ""
                            Text(prefIOS.isExpired() ? "iOS signature expired" : "iOS signed (\(prefix)\(days)d left)")
                                .foregroundStyle(prefIOS.isExpired() ? .red : (prefIOS.isExpiringSoon() ? StudioPalette.amberGlow : StudioPalette.emeraldGlow))
                        }
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                }

                // Multi-device switcher when installed on more than one iPhone/iPad
                if item.iosApps.count > 1 {
                    HStack(spacing: 8) {
                        Text("iOS Device:")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        ForEach(item.iosApps) { app in
                            let selected = app.deviceUDID == state.selectedDeviceID
                            Button(app.deviceName) {
                                state.selectedDeviceID = app.deviceUDID
                            }
                            .controlSize(.mini)
                            .buttonStyle(.bordered)
                            .tint(selected ? StudioPalette.cyanGlow : .secondary)
                        }
                    }
                }

                // Primary Actions
                HStack(spacing: 10) {
                    if let macGame {
                        if isRunning {
                            Button {
                                state.stopGame(macGame)
                            } label: {
                                Label(isStopping ? "Force Stop" : "Stop Game", systemImage: "stop.fill")
                                    .padding(.horizontal, 10)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.red)
                            .controlSize(.large)
                        } else {
                            Button {
                                state.launchGame(macGame)
                            } label: {
                                Label("Play on Mac", systemImage: "play.fill")
                                    .padding(.horizontal, 12)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(item.isSwitch2 ? StudioPalette.switch2Top : Color.accentColor)
                            .controlSize(.large)
                            .disabled(isRebuilding || state.trashingGameIDs.contains(macGame.id))
                        }

                        if let prefIOS {
                            Button {
                                state.launchIOSApp(prefIOS)
                            } label: {
                                Label("Launch on \(prefIOS.deviceName)", systemImage: "iphone")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.large)
                            .disabled(!iosOnline || prefIOS.isExpired())
                        } else {
                            Button {
                                state.prepareInstallToIOS(from: macGame)
                            } label: {
                                Label("Send to iPhone", systemImage: "iphone.and.arrow.forward")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.large)
                        }

                        Button {
                            state.selectedGameForSheet = macGame
                        } label: {
                            Label("Settings", systemImage: "slider.horizontal.3")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)

                        Menu {
                            Button("Rebuild Mac App") { triggerRebuild(for: macGame) }
                                .disabled(isRunning || isRebuilding || state.isRebuildQueued(macGame))
                            Button("Change Cartridge Art…") { pickIcon(for: macGame) }
                                .disabled(!state.canChangeIcon(macGame))
                            if let target = state.cleanableBuildTarget(for: macGame) {
                                Button("Clean Build Folder…") { cleanConfirmation = (macGame, target) }
                            }
                            Divider()
                            Button("Show in Finder") {
                                NSWorkspace.shared.activateFileViewerSelecting([macGame.appURL])
                            }
                            if state.canRemoveFromLibrary(macGame) {
                                Button("Remove from Shelf") { state.removePinnedApp(macGame) }
                            }
                            Button("Move .app to Trash…", role: .destructive) { gameToTrash = macGame }
                                .disabled(!state.canTrash(macGame))
                        } label: {
                            Image(systemName: "ellipsis.circle")
                                .font(.title3)
                        }
                        .menuStyle(.borderlessButton)
                        .frame(width: 28)
                    } else if let prefIOS {
                        Button {
                            state.launchIOSApp(prefIOS)
                        } label: {
                            Label("Launch on \(prefIOS.deviceName)", systemImage: "play.fill")
                                .foregroundStyle(StudioPalette.inkOnBright)
                                .padding(.horizontal, 10)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioPalette.cyanGlow)
                        .controlSize(.large)
                        .disabled(!iosOnline || prefIOS.isExpired())

                        Button {
                            state.resignIOSApp(prefIOS)
                            state.selectedTab = .devices
                        } label: {
                            Label("Re-sign", systemImage: "arrow.triangle.2.circlepath")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                        .disabled(state.isBuildBusy || !prefIOS.canFastResign || !iosOnline)

                        Button {
                            state.selectedTab = .devices
                        } label: {
                            Label("Logs & Saves", systemImage: "iphone")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(24)
        .frame(maxWidth: .infinity)
        .background {
            HeroArtworkBackdrop(path: item.artworkPath, revision: revision)
        }
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(
                    LinearGradient(
                        colors: [Color.white.opacity(0.18), Color.white.opacity(0.05)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 1
                )
        )
        .shadow(color: .black.opacity(0.42), radius: 18, y: 10)
    }

    // MARK: - Empty Shelf State

    private var emptyShelfState: some View {
        VStack(spacing: 20) {
            GameCartridgeView(
                title: "Blank",
                isBlank: true,
                statusLED: .blank,
                size: .hero
            )

            VStack(spacing: 6) {
                Text("Your Cartridge Shelf is Empty")
                    .font(.title2.weight(.bold))
                Text("Drop a .nup, .nsp, .xci or existing .app anywhere to press your first cartridge.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 12) {
                Button {
                    state.selectedTab = .importGame
                } label: {
                    Label("Press First Cartridge", systemImage: "plus.app.fill")
                        .padding(.horizontal, 8)
                }
                .buttonStyle(.borderedProminent)
                .tint(StudioPalette.switch2Top)
                .controlSize(.large)

                Button {
                    addExistingApp()
                } label: {
                    Label("Add Existing .app…", systemImage: "folder")
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(32)
    }

    // MARK: - Helpers

    private func ledState(for item: LibraryCartridgeItem, preferredIOS: IOSInstalledApp?) -> CartridgeLED {
        if let mac = item.macGame {
            if state.runningGameIDs.contains(mac.id) { return .running }
            if state.isRebuilding(mac) { return .building }
            if state.freshness[mac.id]?.isOutdated == true { return .updateAvailable }
            return .ready
        }
        if let ios = preferredIOS {
            if ios.isExpired() { return .error }
            if ios.isExpiringSoon() { return .updateAvailable }
            return .ready
        }
        return .ready
    }

    private func primaryAction(for item: LibraryCartridgeItem, preferredIOS: IOSInstalledApp?, iosOnline: Bool, preferIOS: Bool) {
        if preferIOS, let ios = preferredIOS, iosOnline, !ios.isExpired() {
            state.launchIOSApp(ios)
            return
        }
        if let mac = item.macGame {
            if state.runningGameIDs.contains(mac.id) {
                state.stopGame(mac)
            } else {
                state.launchGame(mac)
            }
        } else if let ios = preferredIOS, iosOnline, !ios.isExpired() {
            state.launchIOSApp(ios)
        } else {
            state.selectedTab = .devices
        }
    }

    private func heroTag(_ text: String, icon: String? = nil, dotColor: Color? = nil, color: Color, foreground: Color) -> some View {
        HStack(spacing: 5) {
            if let dotColor {
                Circle().fill(dotColor).frame(width: 6, height: 6)
            }
            if let icon {
                Image(systemName: icon).font(.caption2)
            }
            Text(text).font(.caption.weight(.semibold))
        }
        .foregroundStyle(foreground)
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .background(color, in: Capsule())
    }

    private func triggerRebuild(for game: GameBundle) {
        switch state.rebuild(game) {
        case .queued:
            state.selectedTab = .importGame
        case .noSavedBuild:
            pickSourceForRebuild(game)
        case .missingInput(let path):
            missingSourceGame = (game, path)
        case .running:
            break
        }
    }

    private func pickSourceForRebuild(_ game: GameBundle) {
        let panel = NSOpenPanel()
        panel.title = "Select source folder or .nup for \(game.name)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            if state.rebuild(game, withInputPath: url.path) {
                state.selectedTab = .importGame
            }
        }
    }

    private func pickIcon(for game: GameBundle) {
        let panel = NSOpenPanel()
        panel.title = "Choose Cartridge Art for \(game.name)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.png, .jpeg, .webP, .heic, .tiff, .icns]
        if panel.runModal() == .OK, let url = panel.url {
            state.changeIcon(of: game, to: url)
        }
    }

    private func addExistingApp() {
        let panel = NSOpenPanel()
        panel.title = "Select built nxnative .app"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [.applicationBundle]
        if panel.runModal() == .OK {
            _ = state.addAppBundles(at: panel.urls)
        }
    }
}

// MARK: - Bounded Async Blurred Hero Backdrop (fixes UI #18 & #14)

private struct HeroArtworkBackdrop: View {
    let path: String?
    let revision: Int
    @State private var image: NSImage?

    var body: some View {
        GeometryReader { geo in
            ZStack {
                if let img = image {
                    Image(nsImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: geo.size.width, height: geo.size.height)
                        .blur(radius: 36)
                        .opacity(0.26)
                        .clipped()
                }
                LinearGradient(
                    colors: [
                        StudioPalette.surface.opacity(0.75),
                        StudioPalette.canvasBottom.opacity(0.92)
                    ],
                    startPoint: .leading,
                    endPoint: .trailing
                )
            }
        }
        .task(id: "\(path ?? "")#\(revision)") {
            guard let path, !path.isEmpty else {
                image = nil
                return
            }
            image = await CartridgeArtworkCache.shared.load(path: path, revision: revision, maxPixelSize: 220)
        }
    }
}

// MARK: - Shelf Cartridge Tile

private struct CartridgeShelfTile: View {
    let item: LibraryCartridgeItem
    let preferredIOSApp: IOSInstalledApp?
    let iosDeviceOnline: Bool
    let preferIOSLaunch: Bool
    @Bindable var state: AppState
    let storage: GameStorageBreakdown?
    let isSelected: Bool
    let onSelect: () -> Void
    let onInspect: () -> Void
    let onPrimaryAction: () -> Void
    let onRebuild: () -> Void
    let onPickIcon: () -> Void
    let onClean: (GameBundle, CleanableBuildTarget) -> Void
    let onTrash: (GameBundle) -> Void

    @State private var isHovered = false

    private var isRunning: Bool {
        item.macGame.map { state.runningGameIDs.contains($0.id) } ?? false
    }

    private var isStopping: Bool {
        item.macGame.map { state.stoppingGameIDs.contains($0.id) } ?? false
    }

    private var isRebuilding: Bool {
        item.macGame.map { state.isRebuilding($0) } ?? false
    }

    private var canRunPrimary: Bool {
        if preferIOSLaunch || !item.hasMac {
            return iosDeviceOnline && preferredIOSApp?.isExpired() == false
        }
        return !isRebuilding
    }

    private var led: CartridgeLED {
        if isRunning { return .running }
        if isRebuilding { return .building }
        if let mac = item.macGame, state.freshness[mac.id]?.isOutdated == true { return .updateAvailable }
        if let ios = preferredIOSApp, ios.isExpired() { return .error }
        if let ios = preferredIOSApp, ios.isExpiringSoon() { return .updateAvailable }
        return .ready
    }

    var body: some View {
        let rev = item.macGame.map { state.iconRevisions[$0.id] ?? 0 } ?? 0
        let useBrightFill = !isRunning && !item.isSwitch2
        let pillFill: Color = isRunning ? .red : (item.isSwitch2 ? StudioPalette.switch2Top : StudioPalette.cyanGlow)
        let pillInk: Color = useBrightFill ? StudioPalette.inkOnBright : .white
        let actionLabel: String = {
            if isRunning { return isStopping ? "Force Stop" : "Stop" }
            if preferIOSLaunch || !item.hasMac { return "Launch" }
            return "Play"
        }()

        VStack(spacing: 10) {
            ZStack(alignment: .bottom) {
                GameCartridgeView(
                    title: item.name,
                    versionText: "v\(item.version)",
                    isSwitch2: item.isSwitch2,
                    artworkPath: item.artworkPath,
                    artworkRevision: rev,
                    statusLED: led,
                    hasMac: item.hasMac,
                    hasIOS: item.hasIOS,
                    size: .shelf,
                    isHovered: isHovered,
                    isSelected: isSelected,
                    isPressing: isRebuilding
                )

                if (isHovered || isRunning) && canRunPrimary {
                    Button(action: onPrimaryAction) {
                        Label(actionLabel, systemImage: isRunning ? "stop.fill" : "play.fill")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(pillInk)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 6)
                            .background(pillFill, in: Capsule())
                            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
                    }
                    .buttonStyle(.plain)
                    .padding(.bottom, 40)
                    .transition(.opacity.combined(with: .scale(scale: 0.92)))
                }
            }

            CartridgeShelfLedge()

            HStack(spacing: 4) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.name)
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                        .truncationMode(.tail)

                    HStack(spacing: 5) {
                        if isRunning {
                            Text(isStopping ? "Stopping…" : "Running")
                                .foregroundStyle(StudioPalette.emeraldGlow)
                        } else if isRebuilding {
                            Text("Pressing…")
                                .foregroundStyle(StudioPalette.cyanGlow)
                        } else if let bytes = storage?.appSizeBytes, bytes > 0 {
                            Text(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))
                        } else if let ios = preferredIOSApp {
                            Text(ios.deviceName)
                                .foregroundStyle(StudioPalette.cyanGlow)
                        } else {
                            Text("v\(item.version)")
                        }
                    }
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                }

                Spacer(minLength: 2)

                Button(action: onInspect) {
                    Image(systemName: "slider.horizontal.3")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(item.hasMac ? "Settings, Cheats, Saves & Logs" : "Manage on iPhone & iPad")
            }
            .frame(maxWidth: 176)
        }
        .padding(4)
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { onInspect() }
        .onTapGesture { onSelect() }
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.16)) {
                isHovered = hovering
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(item.name), \(item.isSwitch2 ? "Switch 2" : "Switch") cartridge")
        .accessibilityAction(named: Text(actionLabel)) {
            if canRunPrimary { onPrimaryAction() }
        }
        .accessibilityAction(named: Text("Details & Settings")) {
            onInspect()
        }
        .contextMenu {
            Button(actionLabel) { onPrimaryAction() }
                .disabled(!canRunPrimary)
            Button("Details & Settings…") { onInspect() }
            if let mac = item.macGame {
                Button("Install on iPhone / iPad…") { state.prepareInstallToIOS(from: mac) }
                Divider()
                Button("Rebuild Mac App") { onRebuild() }
                Button("Change Cartridge Art…") { onPickIcon() }
                if let target = state.cleanableBuildTarget(for: mac) {
                    Button("Clean Build Folder…") { onClean(mac, target) }
                }
                Divider()
                Button("Show in Finder") {
                    NSWorkspace.shared.activateFileViewerSelecting([mac.appURL])
                }
                Button("Move .app to Trash…", role: .destructive) { onTrash(mac) }
            }
        }
    }
}
