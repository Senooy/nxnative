import AppKit
import NxNativeCore
import SwiftUI
import UniformTypeIdentifiers

struct ImportGameView: View {
    @Bindable var state: AppState
    @State private var showMoreOptions = false
    @State private var showBuildLogs = false
    @State private var isBaseTargeted = false
    @State private var isUpdateTargeted = false
    @State private var isDLCTargeted = false

    private var hasBlockingInspectionErrors: Bool {
        !(state.inspectionReport?.errors.isEmpty ?? true)
    }

    private var previewIsSwitch2: Bool {
        if let sw2 = state.inspectionReport?.isSwitch2 { return sw2 }
        if let tid = state.inspectionReport?.titleID { return tid.uppercased().hasPrefix("04") }
        return state.importBasePath.lowercased().hasSuffix(".nup")
    }

    private var previewLED: CartridgeLED {
        if state.importBasePath.isEmpty { return .blank }
        if state.isInspecting { return .building }
        if hasBlockingInspectionErrors { return .error }
        if !(state.inspectionReport?.warnings.isEmpty ?? true) { return .updateAvailable }
        return .ready
    }

    var body: some View {
        ZStack {
            StudioCanvasBackground(
                accent: state.importBasePath.isEmpty
                    ? StudioPalette.cyanGlow
                    : (previewIsSwitch2 ? StudioPalette.switch2Top : StudioPalette.cyanGlow)
            )

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    if state.isBuilding || state.isDeployingIOS || !state.buildQueue.pending.isEmpty
                        || state.buildExitStatus != nil || state.iosDeployError != nil
                        || state.iosDeployNotice != nil || state.iosLaunchWarning != nil {
                        activePressMachineSection
                    }

                    cartridgeWorkbenchSection

                    if !state.finishedBuilds.isEmpty {
                        recentBuildsSection
                    }
                }
                .padding(22)
            }
        }
        .onChange(of: state.importTarget) { _, _ in
            if !state.importBasePath.isEmpty {
                state.inspectImportInputs()
            }
        }
        .onChange(of: state.importSelectedVersion) { _, _ in
            if state.suppressNextVersionInspect {
                state.suppressNextVersionInspect = false
                return
            }
            if !state.importBasePath.isEmpty {
                state.inspectImportInputs()
            }
        }
        .onChange(of: state.selectedDeviceID) { _, _ in
            if !state.importBasePath.isEmpty && state.importTarget != .macApp {
                state.inspectImportInputs()
            }
        }
    }

    // MARK: - 1. Responsive Cartridge Workbench (side-by-side when wide, stacked cleanly at 940pt!)

    private var cartridgeWorkbenchSection: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 22) {
                cartridgePreviewColumn
                    .frame(width: 256)
                workbenchControlsColumn
                    .frame(minWidth: 500, maxWidth: .infinity, alignment: .leading)
            }

            VStack(alignment: .leading, spacing: 18) {
                cartridgePreviewColumn
                    .frame(maxWidth: .infinity)
                workbenchControlsColumn
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var cartridgePreviewColumn: some View {
        VStack(spacing: 14) {
            Button(action: pickBaseGame) {
                GameCartridgeView(
                    title: state.inspectionReport?.displayTitle
                        ?? (state.importBasePath.isEmpty ? "Blank" : URL(fileURLWithPath: state.importBasePath).deletingPathExtension().lastPathComponent),
                    versionText: state.inspectionReport?.selectedDisplayVersion.map { "v\($0)" } ?? "",
                    isSwitch2: previewIsSwitch2,
                    isBlank: state.importBasePath.isEmpty,
                    artwork: state.inspectionIcon,
                    statusLED: previewLED,
                    hasMac: state.importTarget == .macApp,
                    hasIOS: state.importTarget != .macApp,
                    size: .workbench,
                    isHovered: isBaseTargeted,
                    isSelected: isBaseTargeted,
                    isPressing: state.isInspecting
                )
            }
            .buttonStyle(.plain)
            .onDrop(of: [.fileURL], isTargeted: $isBaseTargeted) { providers in
                DropURLCollector.collect(from: providers) { urls in
                    guard let first = urls.first else { return }
                    state.setImportBase(first)
                    if urls.count > 1 && state.importAcceptsExternalUpdates {
                        state.addImportUpdates(Array(urls.dropFirst()))
                    }
                }
                return true
            }

            CartridgeShelfLedge()
                .frame(width: 214)

            VStack(spacing: 8) {
                if state.importBasePath.isEmpty {
                    Button("Choose Base Game…", action: pickBaseGame)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                } else {
                    Text(URL(fileURLWithPath: state.importBasePath).lastPathComponent)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 224)
                        .help(state.importBasePath)

                    HStack(spacing: 8) {
                        Button("Swap…", action: pickBaseGame)
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        Button("Eject") { state.clearImportInputs() }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                    }
                }

                if let versions = state.inspectionReport?.availableVersions, versions.count > 1 {
                    Picker("Version", selection: $state.importSelectedVersion) {
                        ForEach(versions) { v in
                            Text("\(v.label) (\(v.id))").tag(v.id)
                        }
                    }
                    .controlSize(.small)
                    .frame(maxWidth: 214)
                }
            }
        }
        .padding(18)
        .studioCard(borderColor: isBaseTargeted ? StudioPalette.cyanGlow : StudioPalette.border, cornerRadius: 16)
    }

    private var workbenchControlsColumn: some View {
        VStack(alignment: .leading, spacing: 16) {
            if state.isInspecting || state.inspectionReport != nil {
                inspectionBanner
            }

            if state.inspectionReport?.requiresKeys == true && !FileManager.default.isReadableFile(atPath: state.effectiveKeysPath) {
                HStack(spacing: 10) {
                    Image(systemName: "key.fill").foregroundStyle(StudioPalette.amberGlow)
                    Text("Switch 1 cartridges need prod.keys (saved once for all games).")
                        .font(.callout)
                    Spacer()
                    Button(action: pickProdKeys) {
                        Text("Choose prod.keys…")
                            .foregroundStyle(StudioPalette.inkOnBright)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(StudioPalette.amberGlow)
                    .controlSize(.small)
                }
                .padding(12)
                .background(StudioPalette.amberGlow.opacity(0.14), in: RoundedRectangle(cornerRadius: 10))
            }

            VStack(alignment: .leading, spacing: 8) {
                Text("Expansion Chips")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)

                HStack(alignment: .top, spacing: 12) {
                    ExpansionChipSlotView(
                        title: "Update Patch",
                        subtitle: ".nsp / .nsz",
                        accentColor: StudioPalette.cyanGlow,
                        symbol: "arrow.up.doc.fill",
                        isDisabled: !state.importAcceptsExternalUpdates,
                        disabledReason: "Updates are already bundled inside .nup / dump folders.",
                        isTargeted: $isUpdateTargeted,
                        values: state.importUpdatePaths,
                        onBrowse: pickUpdates,
                        onRemove: { state.removeImportUpdate($0) },
                        onDropURLs: { state.addImportUpdates($0) }
                    )

                    ExpansionChipSlotView(
                        title: "DLC Module",
                        subtitle: state.importAcceptsExternalUpdates ? ".nsp / .nsz" : ".img / aoc folder",
                        accentColor: StudioPalette.violetGlow,
                        symbol: "puzzlepiece.extension.fill",
                        isTargeted: $isDLCTargeted,
                        values: state.importDLCPaths,
                        onBrowse: pickDLCs,
                        onRemove: { state.removeImportDLC($0) },
                        onDropURLs: { state.addImportDLCs($0) }
                    )
                }
            }

            targetHardwareSection
        }
    }

    // MARK: - 2. Instant Pre-Check Status Strip

    @ViewBuilder
    private var inspectionBanner: some View {
        VStack(alignment: .leading, spacing: 10) {
            if state.isInspecting {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Reading cartridge header & verifying files…")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            } else if let report = state.inspectionReport {
                HStack(spacing: 8) {
                    Circle()
                        .fill(hasBlockingInspectionErrors ? Color.red : StudioPalette.emeraldGlow)
                        .frame(width: 9, height: 9)
                        .shadow(color: (hasBlockingInspectionErrors ? Color.red : StudioPalette.emeraldGlow).opacity(0.8), radius: 4)

                    Text(report.displayTitle)
                        .font(.headline)
                        .lineLimit(1)

                    if let isSw2 = report.isSwitch2 {
                        pill(isSw2 ? "Switch 2" : "Switch 1", color: isSw2 ? StudioPalette.switch2Top : StudioPalette.cyanGlow)
                    }
                    if let hasProfile = report.hasProfile {
                        pill(hasProfile ? "Supported" : "Provisional", color: hasProfile ? StudioPalette.emeraldGlow : StudioPalette.amberGlow)
                    }

                    Spacer()

                    if let needed = report.estimatedDiskNeededBytes {
                        Text("Needs ~\(ByteCountFormatter.string(fromByteCount: needed, countStyle: .file))")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    if let free = report.volumeFreeBytes {
                        Text("· \(ByteCountFormatter.string(fromByteCount: free, countStyle: .file)) free")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }

                if report.issues.isEmpty {
                    let msg = report.titleIDAuthoritative == true
                        ? "Cartridge header & add-ons verified — ready to press."
                        : "Switch 1 package files checked — ready to press."
                    Text(msg)
                        .font(.caption)
                        .foregroundStyle(StudioPalette.emeraldGlow)
                } else {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(report.issues) { issue in
                            issueRow(issue)
                        }
                    }
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .studioCard(borderColor: hasBlockingInspectionErrors ? Color.red.opacity(0.55) : StudioPalette.border)
    }

    private func issueRow(_ issue: GameInspectionIssue) -> some View {
        let (icon, color): (String, Color) = {
            switch issue.severity {
            case .error: return ("xmark.octagon.fill", .red)
            case .warning: return ("exclamationmark.triangle.fill", StudioPalette.amberGlow)
            case .info: return ("info.circle.fill", StudioPalette.cyanGlow)
            }
        }()
        return HStack(alignment: .top, spacing: 9) {
            Image(systemName: icon)
                .foregroundStyle(color)
                .padding(.top, 1)
            VStack(alignment: .leading, spacing: 2) {
                Text(issue.title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(issue.severity == .error ? .red : .primary)
                Text(issue.detail)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(color.opacity(0.1), in: RoundedRectangle(cornerRadius: 8))
    }

    // MARK: - 3. Target Hardware Dock & Press CTA

    private var targetHardwareSection: some View {
        let buttonTint: Color = state.importTarget == .iosDevice ? StudioPalette.cyanGlow : StudioPalette.switch2Top
        let buttonInk: Color = state.importTarget == .iosDevice ? StudioPalette.inkOnBright : .white

        return VStack(alignment: .leading, spacing: 14) {
            Text("Target Hardware")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            HStack(spacing: 10) {
                ForEach(ImportBuildTarget.allCases) { target in
                    let selected = state.importTarget == target
                    let tint = target == .iosDevice ? StudioPalette.cyanGlow : (target == .macApp ? StudioPalette.switch2Top : StudioPalette.violetGlow)

                    Button {
                        state.importTarget = target
                    } label: {
                        VStack(alignment: .leading, spacing: 7) {
                            HStack {
                                Image(systemName: target.symbolName)
                                    .font(.title3)
                                    .foregroundStyle(selected ? tint : .secondary)
                                Spacer()
                                Circle()
                                    .fill(selected ? tint : Color.white.opacity(0.12))
                                    .frame(width: 8, height: 8)
                                    .shadow(color: selected ? tint.opacity(0.9) : .clear, radius: 4)
                            }
                            Text(target.rawValue)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.primary)
                            Text(target.subtitle)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                        .padding(11)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(
                            selected ? tint.opacity(0.14) : StudioPalette.slotWell.opacity(0.75),
                            in: RoundedRectangle(cornerRadius: 11, style: .continuous)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 11, style: .continuous)
                                .strokeBorder(selected ? tint.opacity(0.75) : StudioPalette.border, lineWidth: selected ? 1.5 : 1)
                        )
                    }
                    .buttonStyle(.plain)
                }
            }

            if state.importTarget == .iosDevice {
                iosDockSelector
            }

            DisclosureGroup("Advanced Build Options", isExpanded: $showMoreOptions) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 10) {
                        TextField("Language (e.g. fr, en-US)", text: $state.buildConfig.language)
                            .textFieldStyle(.roundedBorder)
                        TextField("Custom App Name", text: $state.buildConfig.appName)
                            .textFieldStyle(.roundedBorder)
                    }
                    HStack(spacing: 8) {
                        TextField("Custom Output (.app / folder)", text: $state.buildConfig.outputPath)
                            .textFieldStyle(.roundedBorder)
                        Button("Browse…") { pickFolder { state.buildConfig.outputPath = $0.path } }
                            .controlSize(.small)
                    }
                    HStack(spacing: 8) {
                        TextField("Custom Work Dir (optional)", text: $state.buildConfig.workDir)
                            .textFieldStyle(.roundedBorder)
                        Button("Browse…") { pickFolder { state.buildConfig.workDir = $0.path } }
                            .controlSize(.small)
                    }
                    HStack(spacing: 8) {
                        TextField("RomFS Mod Overlay folder (optional)", text: $state.buildConfig.romfsOverlayDir)
                            .textFieldStyle(.roundedBorder)
                        Button("Browse…") { pickFolder { state.buildConfig.romfsOverlayDir = $0.path } }
                            .controlSize(.small)
                    }
                    HStack(spacing: 14) {
                        Toggle("Auto-clean temp after Mac build", isOn: $state.autoCleanAfterBuild)
                        Toggle("Prebake pipelines", isOn: $state.buildConfig.prebakePipelines)
                        Toggle("Motion controls", isOn: $state.buildConfig.enableMotion)
                    }
                    .font(.caption)
                    HStack(spacing: 14) {
                        Toggle("Individual shader files", isOn: $state.buildConfig.shaderFiles)
                        Toggle("Allow damaged", isOn: $state.buildConfig.allowDamaged)
                        Toggle("Allow other Metal", isOn: $state.buildConfig.allowOtherMetal)
                    }
                    .font(.caption)
                }
                .padding(.top, 8)
            }
            .font(.caption.weight(.medium))

            if let err = state.importStagingError {
                Text(err)
                    .font(.callout)
                    .foregroundStyle(.red)
            }

            HStack(spacing: 12) {
                if let reason = state.importBlockingReason, !state.importBasePath.isEmpty {
                    Text(reason)
                        .font(.caption)
                        .foregroundStyle(hasBlockingInspectionErrors ? .red : .secondary)
                        .lineLimit(2)
                }
                Spacer()
                Button {
                    state.startImportBuild()
                } label: {
                    Label(primaryPressButtonTitle, systemImage: primaryPressButtonIcon)
                        .foregroundStyle(state.canStartImportBuild ? buttonInk : .secondary)
                        .padding(.horizontal, 10)
                }
                .buttonStyle(.borderedProminent)
                .tint(buttonTint)
                .controlSize(.large)
                .disabled(!state.canStartImportBuild)
            }
        }
        .padding(16)
        .studioCard()
    }

    private var iosDockSelector: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                if let dev = state.selectedIOSDevice {
                    HandheldSilhouetteView(isIPad: dev.isIPad, isOnline: dev.isAvailable, size: 40)
                }

                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        if state.iosDevices.isEmpty {
                            Label("No iPhone or iPad detected", systemImage: "iphone.slash")
                                .font(.callout)
                                .foregroundStyle(StudioPalette.amberGlow)
                        } else {
                            Picker("Device", selection: $state.selectedDeviceID) {
                                ForEach(state.iosDevices) { dev in
                                    let dot = dev.isAvailable ? "●" : "○"
                                    Text("\(dot) \(dev.name) (\(dev.marketingName))").tag(dev.id)
                                }
                            }
                            .frame(maxWidth: .infinity)
                        }

                        Button {
                            state.refreshIOSDevicesAndTeams()
                        } label: {
                            Image(systemName: "arrow.clockwise")
                        }
                        .controlSize(.small)
                        .disabled(state.isRefreshingDevices)
                        .help("Refresh devices")
                    }

                    if state.signingTeams.isEmpty {
                        Label("Sign into Xcode › Settings › Accounts first", systemImage: "person.crop.circle.badge.exclamationmark")
                            .font(.caption)
                            .foregroundStyle(StudioPalette.amberGlow)
                    } else {
                        Picker("Apple Team", selection: $state.selectedTeamID) {
                            ForEach(state.signingTeams) { team in
                                Text(team.label).tag(team.teamID)
                            }
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            }

            HStack(spacing: 14) {
                if let gpu = state.selectedIOSDevice?.suggestedGPUArch {
                    Toggle("Prebuild GPU cache (--gpu \(gpu))", isOn: $state.importUseGPUArchive)
                        .font(.caption)
                }
                Toggle("Launch after install", isOn: $state.importLaunchAfterInstall)
                    .font(.caption)
                Spacer()
                if let tid = state.inspectionReport?.titleID {
                    Text(IOSDeviceManager.makeBundleID(prefix: state.effectiveBundleIDPrefix, titleID: tid))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
        }
        .padding(12)
        .background(StudioPalette.slotWell, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.cyanGlow.opacity(0.22)))
    }

    private var primaryPressButtonTitle: String {
        if state.isBuildBusy { return "Add to Queue" }
        switch state.importTarget {
        case .macApp:
            return "Build Mac App (.app)"
        case .iosDevice:
            if let dev = state.selectedIOSDevice {
                return "Install on \(dev.name)"
            }
            return "Install on iPhone / iPad"
        case .iosIPA:
            return "Export Unsigned .ipa"
        }
    }

    private var primaryPressButtonIcon: String {
        if state.isBuildBusy { return "text.badge.plus" }
        switch state.importTarget {
        case .macApp: return "cpu.fill"
        case .iosDevice: return "iphone.and.arrow.forward"
        case .iosIPA: return "shippingbox.fill"
        }
    }

    // MARK: - 4. Illuminated Cartridge Press Machine (Active Build & iOS Flash)

    private var activePressMachineSection: some View {
        let pendingIOS = state.currentBuildPendingIOSDeployment
        let deviceName = state.iosDeployDeviceName.isEmpty
            ? (pendingIOS?.device.name ?? "device")
            : state.iosDeployDeviceName
        let bundleSizeText = state.iosDeployBundleSizeBytes.map {
            ByteCountFormatter.string(fromByteCount: $0, countStyle: .file)
        }
        let activeSwitch2 = state.buildDetectedGame?.titleID.uppercased().hasPrefix("04") ?? previewIsSwitch2
        let activeName = state.isDeployingIOS
            ? state.iosDeployTargetName
            : (state.buildDetectedGame?.name ?? state.currentBuild?.title ?? "Cartridge Press")
        let isActive = state.isBuilding || state.isDeployingIOS
        let buildFailed = !isActive && (state.iosDeployError != nil || state.buildExitStatus?.isSuccess == false)
        let accent: Color = {
            if buildFailed { return .red }
            if state.isDeployingIOS { return StudioPalette.emeraldGlow }
            if state.isBuilding { return StudioPalette.cyanGlow }
            return StudioPalette.emeraldGlow
        }()
        let activeHasMac = !state.isDeployingIOS && pendingIOS == nil && state.lastBuildTargetPlatform == .macApp
        let activeHasIOS = state.isDeployingIOS || pendingIOS != nil || state.lastBuildTargetPlatform == .ios

        return VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 20) {
                VStack(spacing: 0) {
                    GameCartridgeView(
                        title: activeName,
                        versionText: (state.buildDetectedGame?.version).flatMap { $0.isEmpty ? nil : "v\($0)" } ?? "",
                        isSwitch2: activeSwitch2,
                        artwork: state.buildDetectedIcon ?? state.inspectionIcon,
                        statusLED: buildFailed ? .error : (isActive ? .building : .ready),
                        hasMac: activeHasMac,
                        hasIOS: activeHasIOS,
                        size: .shelf,
                        isPressing: isActive
                    )

                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .fill(StudioPalette.slotWell)
                        .frame(width: 192, height: 14)
                        .overlay(
                            Capsule()
                                .fill(accent)
                                .frame(width: 110, height: 3)
                                .shadow(color: accent.opacity(0.95), radius: 6)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(accent.opacity(0.4), lineWidth: 1)
                        )
                        .offset(y: -4)
                }

                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(activeName)
                                .font(.title3.weight(.bold))
                                .lineLimit(1)

                            if state.isDeployingIOS {
                                Text("Installing on \(deviceName)")
                                    .font(.caption)
                                    .foregroundStyle(StudioPalette.emeraldGlow)
                            } else if state.isBuilding {
                                let stepLabel = state.buildStageTotal > 0
                                    ? "Step \(max(1, state.buildStageIndex)) of \(state.buildStageTotal)"
                                    : "Pressing cartridge"
                                Text(pendingIOS != nil ? "\(stepLabel) · Then signs & installs on \(deviceName)" : stepLabel)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            } else if let err = state.iosDeployError {
                                Text(err)
                                    .font(.caption)
                                    .foregroundStyle(.red)
                            } else if let notice = state.iosDeployNotice {
                                Text(notice)
                                    .font(.caption)
                                    .foregroundStyle(StudioPalette.emeraldGlow)
                            } else if let status = state.buildExitStatus {
                                Text(status.summary)
                                    .font(.caption)
                                    .foregroundStyle(status.isSuccess ? StudioPalette.emeraldGlow : .red)
                            }
                        }

                        Spacer()

                        if state.isBuilding {
                            Button("Cancel Build", role: .destructive) { state.cancelBuild() }
                                .controlSize(.small)
                        } else if state.isDeployingIOS {
                            Button("Cancel Install", role: .destructive) { state.cancelIOSDeploy() }
                                .controlSize(.small)
                        } else if state.lastFailedIOSDeployRequest != nil {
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
                        } else if let outURL = state.lastBuildOutputURL, state.buildExitStatus?.isSuccess == true {
                            Button {
                                NSWorkspace.shared.activateFileViewerSelecting([outURL])
                            } label: {
                                Label("Show in Finder", systemImage: "folder")
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }

                    if let warn = state.iosLaunchWarning {
                        HStack(spacing: 8) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(StudioPalette.amberGlow)
                            Text(warn)
                                .font(.caption)
                                .foregroundStyle(StudioPalette.amberGlow)
                            Spacer()
                            Button("Dismiss") { state.iosLaunchWarning = nil }
                                .controlSize(.mini)
                        }
                        .padding(8)
                        .background(StudioPalette.amberGlow.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                    }

                    if isActive {
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            liveProgressBody(
                                now: context.date,
                                deviceName: deviceName,
                                bundleSizeText: bundleSizeText,
                                accent: accent
                            )
                        }
                    }

                    if isActive || !state.buildStages.isEmpty {
                        buildTimelineChecklist(pendingIOS: pendingIOS, deviceName: deviceName)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            if !state.buildQueue.pending.isEmpty {
                Divider().overlay(StudioPalette.border)
                HStack {
                    Text("Up Next in Queue (\(state.buildQueue.pending.count))")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Clear Queue") { state.clearQueue() }
                        .buttonStyle(.borderless)
                        .font(.caption)
                }
                ForEach(state.buildQueue.pending) { job in
                    HStack {
                        Image(systemName: "square.stack.3d.up")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text(job.title).font(.callout)
                        Spacer()
                        Button { state.removeQueued(job.id) } label: {
                            Image(systemName: "xmark")
                        }
                        .buttonStyle(.borderless)
                    }
                }
            }

            if !state.buildLogs.isEmpty || !state.iosDeployLogs.isEmpty {
                DisclosureGroup("Technical Log", isExpanded: $showBuildLogs) {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            ForEach(state.buildLogs) { line in
                                Text(line.text)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(line.isError ? .red : .secondary)
                                    .textSelection(.enabled)
                            }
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
        .padding(18)
        .studioCard(borderColor: accent.opacity(0.4), cornerRadius: 16)
    }

    @ViewBuilder
    private func liveProgressBody(now: Date, deviceName: String, bundleSizeText: String?, accent: Color) -> some View {
        let human: HumanBuildStage = state.isDeployingIOS
            ? BuildStagePresenter.describe(
                deployPhase: state.iosDeployPhase ?? .preparing,
                deviceName: deviceName,
                bundleSizeText: bundleSizeText
            )
            : BuildStagePresenter.describe(
                stageName: state.buildStageName,
                stepName: state.buildStepName
            )
        let activeFraction: Double? = state.isDeployingIOS ? state.iosDeployFraction : state.buildFraction

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: human.symbolName)
                    .foregroundStyle(accent)
                Text(human.title)
                    .font(.subheadline.weight(.semibold))
                Spacer()
                if let frac = activeFraction {
                    Text("\(Int((min(max(frac, 0), 1) * 100).rounded()))%")
                        .font(.subheadline.weight(.bold).monospacedDigit())
                        .foregroundStyle(accent)
                }
            }

            Text(human.explanation)
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if let frac = activeFraction {
                ProgressView(value: min(max(frac, 0), 1))
                    .tint(accent)
            } else {
                ProgressView()
                    .progressViewStyle(.linear)
                    .tint(accent)
            }

            HStack(spacing: 10) {
                if state.isDeployingIOS {
                    if !state.iosDeployProgressText.isEmpty {
                        Text(state.iosDeployProgressText)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                } else {
                    if state.buildTotal > 0 {
                        Text("\(Int(state.buildDone)) / \(Int(state.buildTotal)) \(state.buildUnit)")
                            .font(.caption.monospacedDigit())
                    }
                    if !state.buildNote.isEmpty {
                        Text(state.buildNote)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }

                Spacer()

                if !state.isDeployingIOS, let eta = state.buildETASeconds, eta > 0 {
                    Text("~\(BuildStagePresenter.formatDuration(eta)) left")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }

                if state.isDeployingIOS, let start = state.iosDeployStartedAt {
                    Text("Elapsed \(BuildStagePresenter.formatDuration(now.timeIntervalSince(start)))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                } else if let totalStart = state.buildStartedAt {
                    let totalElapsed = now.timeIntervalSince(totalStart)
                    let stepElapsed = state.buildStageStartedAt.map { now.timeIntervalSince($0) } ?? 0
                    Text(
                        stepElapsed >= 2 && stepElapsed < totalElapsed - 1
                            ? "Step \(BuildStagePresenter.formatDuration(stepElapsed)) · Total \(BuildStagePresenter.formatDuration(totalElapsed))"
                            : "Elapsed \(BuildStagePresenter.formatDuration(totalElapsed))"
                    )
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                }
            }

            if activeFraction == nil, let hint = human.indeterminateHint {
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "info.circle")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .padding(.top, 1)
                    Text(hint)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack(spacing: 12) {
                Label("Mac stays awake automatically", systemImage: "bolt.shield")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                if let stale = state.buildShadersStaleNotice {
                    Label(stale, systemImage: "sparkles")
                        .font(.caption2)
                        .foregroundStyle(StudioPalette.amberGlow)
                        .lineLimit(1)
                }
            }
        }
        .padding(12)
        .background(StudioPalette.slotWell.opacity(0.85), in: RoundedRectangle(cornerRadius: 10))
    }

    @ViewBuilder
    private func buildTimelineChecklist(pendingIOS: PendingIOSDeployment?, deviceName: String) -> some View {
        let upcoming: [String] = {
            if state.isBuilding {
                let platform = state.currentBuild?.config.platform ?? .macApp
                return BuildStagePresenter.upcomingSteps(
                    afterStage: state.buildStageName,
                    completedStageNames: state.buildStages.map(\.name),
                    targetPlatform: platform,
                    willDeployToIOSDevice: pendingIOS != nil,
                    deviceName: pendingIOS?.device.name
                )
            }
            return []
        }()

        VStack(alignment: .leading, spacing: 5) {
            ForEach(state.buildStages) { stage in
                let label = BuildStagePresenter.describe(stageName: stage.name).title
                HStack(spacing: 8) {
                    Image(systemName: stage.ok ? (stage.warn ? "exclamationmark.triangle.fill" : "checkmark.circle.fill") : "xmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(stage.ok ? (stage.warn ? StudioPalette.amberGlow : StudioPalette.emeraldGlow) : .red)
                    Text(label)
                        .font(.caption)
                    if !stage.summary.isEmpty {
                        Text("— \(stage.summary)")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    Text(BuildStagePresenter.formatDuration(stage.elapsedSeconds))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
            }

            if state.isBuilding {
                let currentTitle = BuildStagePresenter.describe(
                    stageName: state.buildStageName,
                    stepName: state.buildStepName
                ).title
                HStack(spacing: 8) {
                    ProgressView().controlSize(.mini)
                    Text(currentTitle)
                        .font(.caption.weight(.semibold))
                    Spacer()
                    Text("Working")
                        .font(.caption2)
                        .foregroundStyle(StudioPalette.cyanGlow)
                }
            }

            if state.isDeployingIOS {
                let phase = state.iosDeployPhase ?? .preparing
                let signingDone = phase == .installing || phase == .launching || phase == .completed
                let installDone = phase == .launching || phase == .completed
                deployStepRow(
                    title: "Sign app with your Apple Account",
                    state: signingDone ? .done : (phase == .buildingAndSigning || phase == .preparing ? .active : .pending)
                )
                deployStepRow(
                    title: "Copy & install on \(deviceName)",
                    state: installDone ? .done : (phase == .installing ? .active : .pending)
                )
            } else {
                ForEach(upcoming, id: \.self) { step in
                    HStack(spacing: 8) {
                        Image(systemName: "circle")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                        Text(step)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                    }
                }
            }
        }
        .padding(.horizontal, 4)
    }

    private enum StepRowState { case pending, active, done }

    private func deployStepRow(title: String, state rowState: StepRowState) -> some View {
        HStack(spacing: 8) {
            switch rowState {
            case .done:
                Image(systemName: "checkmark.circle.fill")
                    .font(.caption)
                    .foregroundStyle(StudioPalette.emeraldGlow)
            case .active:
                ProgressView().controlSize(.mini)
            case .pending:
                Image(systemName: "circle")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
            Text(title)
                .font(rowState == .active ? .caption.weight(.semibold) : .caption)
                .foregroundStyle(rowState == .pending ? .secondary : .primary)
            Spacer()
        }
    }

    private var recentBuildsSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Recent Presses")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Clear") { state.clearFinishedBuilds() }
                    .buttonStyle(.borderless)
                    .font(.caption)
            }
            ForEach(state.finishedBuilds.prefix(5)) { item in
                HStack(spacing: 8) {
                    Image(systemName: item.succeeded ? "checkmark.circle.fill" : "xmark.circle.fill")
                        .foregroundStyle(item.succeeded ? StudioPalette.emeraldGlow : .red)
                    Text(item.title).font(.callout.weight(.medium))
                    Text(item.summary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Spacer()
                }
            }
        }
        .padding(14)
        .studioCard()
    }

    // MARK: - Helpers

    private func pill(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(color.opacity(0.16), in: Capsule())
    }

    private func pickFolder(_ apply: (URL) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url {
            apply(url)
        }
    }

    private func pickBaseGame() {
        let panel = NSOpenPanel()
        panel.title = "Choose Base Game (.nup, .nsp, .xci or dump folder)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            state.setImportBase(url)
        }
    }

    private func pickUpdates() {
        let panel = NSOpenPanel()
        panel.title = "Choose Update File(s)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK {
            state.addImportUpdates(panel.urls)
        }
    }

    private func pickDLCs() {
        let panel = NSOpenPanel()
        panel.title = "Choose DLC File(s) or Add-on Folder"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK {
            state.addImportDLCs(panel.urls)
        }
    }

    private func pickProdKeys() {
        let panel = NSOpenPanel()
        panel.title = "Select prod.keys"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url {
            state.defaultKeysPath = url.path
            state.inspectImportInputs()
        }
    }
}
