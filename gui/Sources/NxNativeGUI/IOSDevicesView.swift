import AppKit
import NxNativeCore
import SwiftUI

struct IOSDevicesView: View {
    @Bindable var state: AppState
    @State private var logSheetApp: IOSInstalledApp?
    @State private var logSheetRequestID = UUID()
    @State private var logSheetContent = ""
    @State private var logSheetLoading = false

    @State private var envSheetApp: IOSInstalledApp?
    @State private var envSheetRequestID = UUID()
    @State private var envSheetContent = ""
    @State private var envSheetBusy = false
    @State private var envSheetReady = false
    @State private var envSheetLoadError: String?
    @State private var envSheetFileMissing = false

    @State private var confirmPushSaveApp: IOSInstalledApp?
    @State private var showDeployLogs = false
    @State private var transferMessage: String?

    var body: some View {
        ZStack {
            StudioCanvasBackground(accent: StudioPalette.cyanGlow)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    signingHeaderCard
                    devicesSection

                    if let storeErr = state.iosStoreError {
                        HStack(spacing: 10) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(StudioPalette.amberGlow)
                            Text(storeErr)
                                .font(.caption)
                                .foregroundStyle(StudioPalette.amberGlow)
                            Spacer()
                            Button("Dismiss") { state.iosStoreError = nil }
                                .controlSize(.small)
                        }
                        .padding(12)
                        .studioCard(borderColor: StudioPalette.amberGlow.opacity(0.4))
                    }

                    if state.isDeployingIOS || state.iosDeployError != nil || state.iosDeployNotice != nil || state.iosLaunchWarning != nil {
                        deployStatusCard
                    }

                    installedAppsSection
                }
                .padding(22)
            }
        }
        .sheet(item: $logSheetApp) { app in
            iosLogSheet(app: app)
        }
        .sheet(item: $envSheetApp) { app in
            iosEnvSheet(app: app)
        }
        .alert("Overwrite Saves on \(confirmPushSaveApp?.deviceName ?? "Device")?", isPresented: Binding(
            get: { confirmPushSaveApp != nil },
            set: { if !$0 { confirmPushSaveApp = nil } }
        )) {
            Button("Backup iPhone & Push Mac Save", role: .destructive) {
                if let app = confirmPushSaveApp {
                    confirmPushSaveApp = nil
                    executePushMacSaveToDevice(app)
                }
            }
            Button("Cancel", role: .cancel) { confirmPushSaveApp = nil }
        } message: {
            if let app = confirmPushSaveApp {
                Text("This replaces all save slots for \(app.name) on \(app.deviceName) with your Mac saves. Make sure the game is closed on \(app.deviceName). A local backup of the device's current save will be taken automatically first.")
            }
        }
        .alert("Device Transfer", isPresented: Binding(
            get: { transferMessage != nil },
            set: { if !$0 { transferMessage = nil } }
        )) {
            Button("OK") { transferMessage = nil }
        } message: {
            Text(transferMessage ?? "")
        }
    }

    // MARK: - 1. Apple Signing Header

    private var signingHeaderCard: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Apple Signing Team")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                if state.signingTeams.isEmpty {
                    Label("No Apple account found — sign in via Xcode › Settings › Accounts", systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(StudioPalette.amberGlow)
                } else {
                    Picker("Team", selection: $state.selectedTeamID) {
                        ForEach(state.signingTeams) { team in
                            Text(team.label).tag(team.teamID)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 340)
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Bundle ID Prefix")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                TextField("com.name.nxnative", text: $state.bundleIDPrefix)
                    .textFieldStyle(.roundedBorder)
                    .font(.callout.monospaced())
                    .frame(width: 210)
            }

            Spacer()

            Button {
                state.refreshIOSDevicesAndTeams()
            } label: {
                Label("Refresh", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.bordered)
            .disabled(state.isRefreshingDevices)
        }
        .padding(16)
        .studioCard()
    }

    // MARK: - 2. Hardware Device Bays

    private var devicesSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Handheld Docks")
                    .font(.headline)
                if state.isRefreshingDevices {
                    ProgressView().controlSize(.small)
                }
                Spacer()
                Button {
                    state.importTarget = .iosDevice
                    state.selectedTab = .importGame
                } label: {
                    Label("Install a Game…", systemImage: "plus")
                        .foregroundStyle(StudioPalette.inkOnBright)
                }
                .buttonStyle(.borderedProminent)
                .tint(StudioPalette.cyanGlow)
                .controlSize(.small)
                .disabled(state.iosDevices.isEmpty)
            }

            if state.iosDevices.isEmpty {
                HStack(spacing: 14) {
                    HandheldSilhouetteView(isIPad: false, isOnline: false, size: 48)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("No iPhone or iPad detected")
                            .font(.subheadline.weight(.semibold))
                        Text("Connect your device via USB or keep it unlocked on the same Wi-Fi with Developer Mode enabled.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(16)
                .studioCard()
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 14) {
                        ForEach(state.iosDevices) { dev in
                            deviceCard(dev)
                        }
                    }
                }
            }
        }
    }

    private func deviceCard(_ dev: IOSDevice) -> some View {
        let selected = state.selectedIOSDevice?.id == dev.id
        return Button {
            state.selectedDeviceID = dev.id
        } label: {
            HStack(spacing: 14) {
                HandheldSilhouetteView(isIPad: dev.isIPad, isOnline: dev.isAvailable, size: 54)

                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 7) {
                        Circle()
                            .fill(dev.isAvailable ? StudioPalette.emeraldGlow : Color.white.opacity(0.25))
                            .frame(width: 7, height: 7)
                            .shadow(color: dev.isAvailable ? StudioPalette.emeraldGlow : .clear, radius: 4)
                        Text(dev.name)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.primary)
                    }
                    Text("\(dev.marketingName) · iOS \(dev.osVersion)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        miniTag(dev.availabilityLabel, color: dev.isAvailable ? StudioPalette.emeraldGlow : .secondary)
                        if let gpu = dev.suggestedGPUArch {
                            miniTag("GPU \(gpu)", color: StudioPalette.cyanGlow)
                        }
                        if !dev.developerModeEnabled {
                            miniTag("Dev Mode Off", color: StudioPalette.amberGlow)
                        }
                    }
                }
            }
            .padding(14)
            .background(
                selected ? StudioPalette.cyanGlow.opacity(0.12) : StudioPalette.surface,
                in: RoundedRectangle(cornerRadius: 14, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(selected ? StudioPalette.cyanGlow.opacity(0.7) : StudioPalette.border, lineWidth: selected ? 1.5 : 1)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - 3. Live Flashing / Deployment Card

    private var deployStatusCard: some View {
        let deviceName = state.iosDeployDeviceName.isEmpty ? "device" : state.iosDeployDeviceName
        let bundleSizeText = state.iosDeployBundleSizeBytes.map {
            ByteCountFormatter.string(fromByteCount: $0, countStyle: .file)
        }
        let borderCol: Color = state.iosDeployError != nil
            ? Color.red.opacity(0.45)
            : (state.iosLaunchWarning != nil ? StudioPalette.amberGlow.opacity(0.45) : StudioPalette.emeraldGlow.opacity(0.4))

        return VStack(alignment: .leading, spacing: 10) {
            if state.isDeployingIOS {
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    let human = BuildStagePresenter.describe(
                        deployPhase: state.iosDeployPhase ?? .preparing,
                        deviceName: deviceName,
                        bundleSizeText: bundleSizeText
                    )
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            Image(systemName: human.symbolName)
                                .foregroundStyle(StudioPalette.emeraldGlow)
                            Text("\(state.iosDeployTargetName) — \(human.title)")
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            if let frac = state.iosDeployFraction {
                                Text("\(Int((min(max(frac, 0), 1) * 100).rounded()))%")
                                    .font(.subheadline.weight(.bold).monospacedDigit())
                                    .foregroundStyle(StudioPalette.emeraldGlow)
                            }
                            Button("Cancel", role: .destructive) { state.cancelIOSDeploy() }
                                .controlSize(.small)
                        }

                        Text(human.explanation)
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        if let frac = state.iosDeployFraction {
                            ProgressView(value: min(max(frac, 0), 1))
                                .tint(StudioPalette.emeraldGlow)
                        } else {
                            ProgressView()
                                .progressViewStyle(.linear)
                                .tint(StudioPalette.emeraldGlow)
                        }

                        HStack {
                            if !state.iosDeployProgressText.isEmpty {
                                Text(state.iosDeployProgressText)
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            if let started = state.iosDeployStartedAt {
                                Text("Elapsed \(BuildStagePresenter.formatDuration(context.date.timeIntervalSince(started)))")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }

                        Label("Mac stays awake automatically during transfer", systemImage: "bolt.shield")
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                    }
                }
            } else if let err = state.iosDeployError {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: "xmark.octagon.fill")
                        .foregroundStyle(.red)
                        .padding(.top, 2)
                    Text(err)
                        .font(.callout)
                        .foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    if state.lastFailedIOSDeployRequest != nil {
                        Button {
                            state.retryLastIOSDeploy()
                        } label: {
                            Label(
                                state.canRetryLastIOSDeployWithoutRecompile ? "Retry Install (No Recompile)" : "Retry Install",
                                systemImage: "arrow.clockwise"
                            )
                            .foregroundStyle(StudioPalette.inkOnBright)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioPalette.cyanGlow)
                        .controlSize(.small)
                    }
                    Button("Dismiss") { state.dismissIOSDeployError() }
                        .controlSize(.small)
                }
            } else if let notice = state.iosDeployNotice {
                HStack {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(StudioPalette.emeraldGlow)
                    Text(notice)
                        .font(.callout)
                    Spacer()
                    Button("Dismiss") { state.iosDeployNotice = nil }
                        .controlSize(.small)
                }
            }

            if let warn = state.iosLaunchWarning {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(StudioPalette.amberGlow)
                    Text(warn)
                        .font(.caption)
                        .foregroundStyle(StudioPalette.amberGlow)
                    Spacer()
                    Button("Dismiss") { state.iosLaunchWarning = nil }
                        .controlSize(.small)
                }
            }

            if !state.iosDeployLogs.isEmpty {
                DisclosureGroup("Technical Log", isExpanded: $showDeployLogs) {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            ForEach(Array(state.iosDeployLogs.enumerated()), id: \.offset) { _, line in
                                Text(line)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(line.localizedCaseInsensitiveContains("error:") ? .red : .secondary)
                                    .textSelection(.enabled)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(height: 150)
                    .padding(8)
                    .background(StudioPalette.slotWell, in: RoundedRectangle(cornerRadius: 8))
                }
                .font(.caption)
            }
        }
        .padding(16)
        .studioCard(borderColor: borderCol)
    }

    // MARK: - 4. Installed Cartridges & Certificate Gauge (periodic expiry refresh)

    private var installedAppsSection: some View {
        let devicesByID = Dictionary(uniqueKeysWithValues: state.iosDevices.map { ($0.id, $0) })

        return VStack(alignment: .leading, spacing: 12) {
            Text("Installed Cartridges")
                .font(.headline)

            if state.iosInstalledApps.isEmpty {
                VStack(spacing: 10) {
                    Text("No cartridges installed on an iPhone or iPad yet.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    Button {
                        state.importTarget = .iosDevice
                        state.selectedTab = .importGame
                    } label: {
                        Text("Install a Game")
                            .foregroundStyle(StudioPalette.inkOnBright)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(StudioPalette.cyanGlow)
                }
                .frame(maxWidth: .infinity)
                .padding(28)
                .studioCard()
            } else {
                TimelineView(.periodic(from: .now, by: 60)) { context in
                    LazyVStack(spacing: 10) {
                        ForEach(state.iosInstalledApps) { app in
                            installedAppRow(
                                app,
                                now: context.date,
                                deviceOnline: devicesByID[app.deviceUDID]?.isAvailable ?? false
                            )
                        }
                    }
                }
            }
        }
    }

    private func installedAppRow(_ app: IOSInstalledApp, now: Date, deviceOnline: Bool) -> some View {
        let expired = app.isExpired(now: now)
        let expiringSoon = app.isExpiringSoon(now: now)
        let daysLeft = app.daysRemaining(now: now)
        let validityTotal = max(1, app.validityDays)
        let fuelFraction = min(max(Double(daysLeft) / Double(validityTotal), 0), 1)
        let prefix = app.isExpiryEstimated ? "~" : ""
        let expiryText = expired ? "Expired" : (daysLeft == 1 ? "\(prefix)1 day left" : "\(prefix)\(daysLeft) days left")
        let expiryColor: Color = expired ? .red : (expiringSoon ? StudioPalette.amberGlow : StudioPalette.emeraldGlow)
        let resignTint: Color = (expired || expiringSoon) ? StudioPalette.amberGlow : StudioPalette.cyanGlow

        return HStack(spacing: 14) {
            GameCartridgeView(
                title: app.name,
                isSwitch2: app.titleID.uppercased().hasPrefix("04"),
                artworkPath: app.iconPath,
                statusLED: expired ? .error : (expiringSoon ? .updateAvailable : .ready),
                hasIOS: true,
                size: .mini
            )

            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 8) {
                    Text(app.name)
                        .font(.subheadline.weight(.semibold))
                    miniTag("v\(app.version)", color: .secondary)
                    if let gpu = app.gpuArch, !gpu.isEmpty {
                        miniTag(gpu, color: StudioPalette.cyanGlow)
                    }
                }
                Text("\(app.deviceName) · \(app.bundleID)")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)

                HStack(spacing: 8) {
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.08))
                            Capsule()
                                .fill(expiryColor)
                                .frame(width: max(4, geo.size.width * fuelFraction))
                        }
                    }
                    .frame(width: 96, height: 5)

                    Text(expiryText)
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(expiryColor)
                        .help(app.isExpiryEstimated ? "Estimated from install date and team type" : "Exact expiration date from signing profile")
                }
            }

            Spacer()

            Button {
                state.resignIOSApp(app)
            } label: {
                Label("Re-sign", systemImage: "arrow.triangle.2.circlepath")
                    .foregroundStyle(StudioPalette.inkOnBright)
            }
            .buttonStyle(.borderedProminent)
            .tint(resignTint)
            .controlSize(.small)
            .disabled(state.isBuildBusy || !app.canFastResign || !deviceOnline)
            .help(
                !app.canFastResign
                    ? "Prepared Xcode project was deleted; rebuild from Cartridge Press."
                    : (!deviceOnline ? "Connect \(app.deviceName) to re-sign." : "Re-sign & reinstall without rebuilding shaders (keeps saves)")
            )

            Button {
                state.launchIOSApp(app)
            } label: {
                Image(systemName: "play.fill")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!deviceOnline || expired)
            .help("Launch on \(app.deviceName)")

            Menu {
                Button("View Device log.txt…") { openDeviceLog(for: app) }
                    .disabled(!deviceOnline)
                Button("Edit Device env.txt…") { openDeviceEnv(for: app) }
                    .disabled(!deviceOnline)
                Divider()
                Button("Backup All Saves to Mac…") { backupSaveFromDevice(app) }
                    .disabled(!deviceOnline)
                Button("Sync Saves: iPhone → Mac Library") { copySaveToMacLibrary(app) }
                    .disabled(!deviceOnline)
                Button("Push Saves: Mac Library → iPhone…") { confirmPushSaveApp = app }
                    .disabled(!deviceOnline)
                Divider()
                Button("Forget from List", role: .destructive) {
                    state.forgetIOSApp(app)
                }
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuStyle(.borderlessButton)
            .frame(width: 24)
        }
        .padding(14)
        .studioCard()
    }

    // MARK: - Device Data Sheets (request-ID guarded against cross-game races!)

    private func iosLogSheet(app: IOSInstalledApp) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text("\(app.name) — Device log.txt")
                    .font(.headline)
                Spacer()
                Button("Refresh") { openDeviceLog(for: app) }
                    .disabled(logSheetLoading)
                Button("Done") { logSheetApp = nil }
                    .keyboardShortcut(.cancelAction)
            }
            .padding(16)
            Divider()
            if logSheetLoading {
                ProgressView("Pulling Documents/log.txt from \(app.deviceName)…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    Text(logSheetContent.isEmpty ? "No log output." : logSheetContent)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(12)
                }
            }
        }
        .frame(minWidth: 680, minHeight: 460)
    }

    private func iosEnvSheet(app: IOSInstalledApp) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text("\(app.name) — Device env.txt")
                    .font(.headline)
                Spacer()
                Button("Cancel") { envSheetApp = nil }
                    .keyboardShortcut(.cancelAction)
                Button("Push to \(app.deviceName)") {
                    saveDeviceEnv(for: app)
                }
                .buttonStyle(.borderedProminent)
                .disabled(envSheetBusy || !envSheetReady)
            }
            .padding(16)
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                if envSheetBusy && !envSheetReady {
                    ProgressView("Loading Documents/env.txt from \(app.deviceName)…")
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else if let loadErr = envSheetLoadError {
                    VStack(spacing: 12) {
                        Image(systemName: envSheetFileMissing ? "doc.badge.plus" : "exclamationmark.triangle.fill")
                            .font(.title2)
                            .foregroundStyle(envSheetFileMissing ? StudioPalette.cyanGlow : .red)
                        Text(loadErr)
                            .font(.callout)
                            .multilineTextAlignment(.center)
                            .foregroundStyle(.secondary)
                        HStack(spacing: 10) {
                            Button("Retry Load") { openDeviceEnv(for: app) }
                                .buttonStyle(.bordered)
                            if envSheetFileMissing {
                                Button("Create New env.txt") {
                                    envSheetLoadError = nil
                                    envSheetContent = ""
                                    envSheetReady = true
                                }
                                .buttonStyle(.borderedProminent)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    Text("One KEY=VALUE per line (e.g. DM_SHOW_FPS=1, DM_FPS_TARGET=60, DM_HDR=0).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextEditor(text: $envSheetContent)
                        .font(.body.monospaced())
                        .border(Color.primary.opacity(0.15))
                        .disabled(envSheetBusy)
                }
            }
            .padding(16)
        }
        .frame(minWidth: 520, minHeight: 360)
    }

    private func openDeviceLog(for app: IOSInstalledApp) {
        let reqID = UUID()
        logSheetApp = app
        logSheetRequestID = reqID
        logSheetLoading = true
        logSheetContent = ""
        Task.detached(priority: .userInitiated) {
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("nxnative-ios-log-\(UUID().uuidString).txt")
            defer { try? FileManager.default.removeItem(at: tmp) }
            let text: String
            do {
                try IOSDeviceManager.pullFile(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    remoteRelativePath: "Documents/log.txt",
                    destinationURL: tmp
                )
                text = (try? String(contentsOf: tmp, encoding: .utf8)) ?? "(Unable to decode log.txt)"
            } catch {
                text = "Could not pull Documents/log.txt:\n\(error.localizedDescription)"
            }
            await MainActor.run {
                guard logSheetRequestID == reqID, logSheetApp?.id == app.id else { return }
                logSheetContent = text
                logSheetLoading = false
            }
        }
    }

    private func openDeviceEnv(for app: IOSInstalledApp) {
        let reqID = UUID()
        envSheetApp = app
        envSheetRequestID = reqID
        envSheetBusy = true
        envSheetReady = false
        envSheetLoadError = nil
        envSheetFileMissing = false
        envSheetContent = ""
        Task.detached(priority: .userInitiated) {
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("nxnative-ios-env-\(UUID().uuidString).txt")
            defer { try? FileManager.default.removeItem(at: tmp) }
            do {
                try IOSDeviceManager.pullFile(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    remoteRelativePath: "Documents/env.txt",
                    destinationURL: tmp
                )
                let content = (try? String(contentsOf: tmp, encoding: .utf8)) ?? ""
                await MainActor.run {
                    guard envSheetRequestID == reqID, envSheetApp?.id == app.id else { return }
                    envSheetContent = content
                    envSheetReady = true
                    envSheetBusy = false
                }
            } catch {
                let msg = error.localizedDescription
                let low = msg.lowercased()
                let isMissing = low.contains("no such file") || low.contains("not found") || low.contains("does not exist")
                await MainActor.run {
                    guard envSheetRequestID == reqID, envSheetApp?.id == app.id else { return }
                    envSheetFileMissing = isMissing
                    envSheetLoadError = isMissing
                        ? "Documents/env.txt does not exist yet on \(app.deviceName)."
                        : "Could not read Documents/env.txt from \(app.deviceName): \(msg)"
                    envSheetReady = false
                    envSheetBusy = false
                }
            }
        }
    }

    private func saveDeviceEnv(for app: IOSInstalledApp) {
        guard envSheetReady else { return }
        let reqID = envSheetRequestID
        envSheetBusy = true
        let content = envSheetContent
        Task.detached(priority: .userInitiated) {
            let tmp = FileManager.default.temporaryDirectory
                .appendingPathComponent("nxnative-ios-env-push-\(UUID().uuidString).txt")
            defer { try? FileManager.default.removeItem(at: tmp) }
            do {
                try content.write(to: tmp, atomically: true, encoding: .utf8)
                try IOSDeviceManager.pushFile(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    localSourceURL: tmp,
                    remoteRelativePath: "Documents/env.txt"
                )
                await MainActor.run {
                    guard envSheetRequestID == reqID else { return }
                    envSheetBusy = false
                    envSheetApp = nil
                    transferMessage = "Updated Documents/env.txt on \(app.deviceName)."
                }
            } catch {
                await MainActor.run {
                    guard envSheetRequestID == reqID else { return }
                    envSheetBusy = false
                    transferMessage = "Failed to push env.txt: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Safe Full-Set Save Transfers (all players + device saves + metadata + atomic rollback!)

    private func backupSaveFromDevice(_ app: IOSInstalledApp) {
        let panel = NSOpenPanel()
        panel.title = "Choose Backup Folder for \(app.name)"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let destRoot = panel.url else { return }

        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let dest = destRoot.appendingPathComponent("\(app.titleID)-iOS-\(stamp)", isDirectory: true)
        Task.detached(priority: .userInitiated) {
            do {
                let entries = try IOSDeviceManager.pullSaveSet(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    destinationRoot: dest
                )
                await MainActor.run {
                    transferMessage = "Backed up \(entries.count) save item(s) from \(app.deviceName) to:\n\(dest.path)"
                }
            } catch {
                try? FileManager.default.removeItem(at: dest)
                await MainActor.run {
                    transferMessage = "Backup failed: \(error.localizedDescription)"
                }
            }
        }
    }

    private func copySaveToMacLibrary(_ app: IOSInstalledApp) {
        let appSupport = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/nxnative/\(app.titleID)", isDirectory: true)
        // Guard against running Mac copy of the same title
        if state.games.contains(where: { $0.titleID.uppercased() == app.titleID.uppercased() && state.runningGameIDs.contains($0.id) }) {
            transferMessage = "Close \(app.name) on this Mac before syncing saves."
            return
        }
        Task.detached(priority: .userInitiated) {
            do {
                let res = try IOSDeviceManager.syncSaveFromDeviceToMac(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    macAppSupportDir: appSupport
                )
                let backupNote = res.backupURL.map { "\nPrevious Mac save backed up at:\n\($0.path)" } ?? ""
                await MainActor.run {
                    transferMessage = "Synced \(res.pulledEntries.count) save item(s) from \(app.deviceName) to Mac.\(backupNote)"
                }
            } catch {
                await MainActor.run {
                    transferMessage = "Save sync failed (your existing Mac save is untouched):\n\(error.localizedDescription)"
                }
            }
        }
    }

    private func executePushMacSaveToDevice(_ app: IOSInstalledApp) {
        let appSupport = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/nxnative/\(app.titleID)", isDirectory: true)
        if state.games.contains(where: { $0.titleID.uppercased() == app.titleID.uppercased() && state.runningGameIDs.contains($0.id) }) {
            transferMessage = "Close \(app.name) on this Mac before pushing saves."
            return
        }
        Task.detached(priority: .userInitiated) {
            do {
                let res = try IOSDeviceManager.pushSaveFromMacToDevice(
                    deviceUDID: app.deviceUDID,
                    bundleID: app.bundleID,
                    macAppSupportDir: appSupport
                )
                let backupNote = res.deviceBackupURL.map { "\nPrevious \(app.deviceName) save backed up to:\n\($0.path)" } ?? ""
                await MainActor.run {
                    transferMessage = "Pushed \(res.pushedEntries.count) save item(s) to \(app.deviceName).\(backupNote)"
                }
            } catch {
                await MainActor.run {
                    transferMessage = "Push failed: \(error.localizedDescription)"
                }
            }
        }
    }

    private func miniTag(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.16), in: Capsule())
    }
}
