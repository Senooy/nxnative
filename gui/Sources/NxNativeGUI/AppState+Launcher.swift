import AppKit
import Foundation
import NxNativeCore

extension AppState {
    // MARK: - Computed Helpers

    public var selectedIOSDevice: IOSDevice? {
        if let match = iosDevices.first(where: { $0.id == selectedDeviceID }) {
            return match
        }
        return iosDevices.first(where: \.isAvailable) ?? iosDevices.first
    }

    public var selectedSigningTeam: AppleSigningTeam? {
        if let match = signingTeams.first(where: { $0.teamID == selectedTeamID }) {
            return match
        }
        return signingTeams.first
    }

    public var connectedIOSDeviceCount: Int {
        iosDevices.filter(\.isAvailable).count
    }

    public var expiringOrExpiredIOSAppCount: Int {
        iosInstalledApps.filter { $0.isExpired() || $0.isExpiringSoon() }.count
    }

    public var effectiveBundleIDPrefix: String {
        let trimmed = bundleIDPrefix.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { return trimmed }
        return IOSDeviceManager.defaultBundleIDPrefix(for: selectedSigningTeam)
    }

    /// True when the selected base input supports separate Switch 1 update files (`.nsp`/`.nsz`/`.xci`/`.xcz`).
    public var importAcceptsExternalUpdates: Bool {
        let base = importBasePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !base.isEmpty else { return true }
        if let fmt = inspectionReport?.format {
            return fmt != "nup" && fmt != "dump"
        }
        let url = URL(fileURLWithPath: base)
        return url.pathExtension.lowercased() != "nup" && !GameInputStaging.isDumpDirectory(url)
    }

    /// Centralized eligibility check shared by the Import CTA button and `startImportBuild()` (UI #9).
    public var importBlockingReason: String? {
        let base = importBasePath.trimmingCharacters(in: .whitespacesAndNewlines)
        if base.isEmpty {
            return "Drop or choose a base game file first."
        }
        if repoRootURL == nil {
            return isPreparingBundledRepo
                ? "Preparing bundled nxnative tools…"
                : "Select a valid nxnative repository folder in Settings."
        }
        if isInspecting {
            return "Validating game package…"
        }
        guard let report = inspectionReport else {
            return "Waiting for package pre-validation."
        }
        if let firstErr = report.errors.first {
            return firstErr.title
        }
        if importTarget == .iosDevice {
            guard let dev = selectedIOSDevice else {
                return "Connect a paired iPhone or iPad first, or switch to Unsigned IPA."
            }
            if !dev.isPaired {
                return "\(dev.name) is not paired with this Mac."
            }
            if !dev.isAvailable {
                return "\(dev.name) is currently offline."
            }
            if !dev.developerModeEnabled {
                return "Enable Developer Mode on \(dev.name) in Settings › Privacy & Security."
            }
            if selectedSigningTeam == nil {
                return "Sign in to an Apple account in Xcode › Settings › Accounts first."
            }
            guard let tid = report.titleID, tid.count == 16 else {
                return "Could not identify a 16-character Title ID for iPhone installation (rename file with [TitleID] or use a standard NSP with ticket)."
            }
        }
        return nil
    }

    public var canStartImportBuild: Bool {
        importBlockingReason == nil
    }

    // MARK: - Import & Pre-Validation

    public func setImportBase(_ url: URL) {
        cancelPendingInspection()
        importBasePath = url.path
        // Reset per-game draft fields when swapping base game (UI #10)
        importUpdatePaths = []
        importDLCPaths = []
        importSelectedVersion = ""
        buildConfig.appName = ""
        buildConfig.romfsOverlayDir = ""
        buildConfig.outputPath = ""
        buildConfig.workDir = ""
        buildConfig.iconPath = ""
        inspectionReport = nil
        inspectionIcon = nil
        importStagingError = nil
        inspectImportInputs()
    }

    public func addImportUpdates(_ urls: [URL]) {
        guard importAcceptsExternalUpdates else {
            importStagingError = "External update files are only for Switch 1 NSP/XCI files; NUP and dump folders already include their updates."
            return
        }
        importStagingError = nil
        var existing = Set(importUpdatePaths)
        for url in urls where existing.insert(url.path).inserted {
            importUpdatePaths.append(url.path)
        }
        inspectImportInputs()
    }

    public func removeImportUpdate(_ path: String) {
        importUpdatePaths.removeAll { $0 == path }
        inspectImportInputs()
    }

    public func addImportDLCs(_ urls: [URL]) {
        importStagingError = nil
        var existing = Set(importDLCPaths)
        for url in urls where existing.insert(url.path).inserted {
            importDLCPaths.append(url.path)
        }
        inspectImportInputs()
    }

    public func removeImportDLC(_ path: String) {
        importDLCPaths.removeAll { $0 == path }
        inspectImportInputs()
    }

    public func clearImportInputs() {
        cancelPendingInspection()
        importBasePath = ""
        importUpdatePaths = []
        importDLCPaths = []
        importSelectedVersion = ""
        buildConfig.appName = ""
        buildConfig.romfsOverlayDir = ""
        buildConfig.outputPath = ""
        buildConfig.workDir = ""
        buildConfig.iconPath = ""
        inspectionReport = nil
        inspectionIcon = nil
        importStagingError = nil
        isInspecting = false
    }

    private func cancelPendingInspection() {
        inspectionGeneration &+= 1
        inspectionTask?.cancel()
        inspectionTask = nil
        inspectionCancelToken?.cancel()
        inspectionCancelToken = nil
    }

    /// Runs `scripts/inspect_game.py` off the main thread with cancellation, debouncing, and temp-file cleanup.
    public func inspectImportInputs() {
        cancelPendingInspection()
        let base = importBasePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !base.isEmpty, let repo = repoRootURL else {
            inspectionReport = nil
            inspectionIcon = nil
            isInspecting = false
            return
        }

        let gen = inspectionGeneration
        let cancelToken = GameInspectionCancelToken()
        inspectionCancelToken = cancelToken
        isInspecting = true

        let py = pythonPath
        let updates = importUpdatePaths
        let dlcs = importDLCPaths
        let keys = effectiveKeysPath
        let pkg = importSelectedVersion.isEmpty ? nil : importSelectedVersion
        let targetDir: String? = {
            let b = buildsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
            if !b.isEmpty { return b }
            let a = appsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
            if !a.isEmpty { return a }
            return URL(fileURLWithPath: base).deletingLastPathComponent().path
        }()
        let ramGB: Double? = (importTarget == .iosDevice || importTarget == .iosIPA)
            ? (selectedIOSDevice?.estimatedRAMGB ?? 8.0)
            : nil
        let iconOut = FileManager.default.temporaryDirectory
            .appendingPathComponent("nxnative-preview-\(UUID().uuidString).jpg")

        inspectionTask = Task.detached(priority: .userInitiated) { [weak self] in
            // Short debounce so rapid drag/toggle edits coalesce without spawning overlapping Python processes
            try? await Task.sleep(nanoseconds: 120_000_000)
            guard !Task.isCancelled && !cancelToken.isCancelled else { return }

            let report = GameInspector.inspect(
                repoRoot: repo,
                pythonExecutable: py,
                inputPath: base,
                updatePaths: updates,
                dlcPaths: dlcs,
                keysPath: keys.isEmpty ? nil : keys,
                packageVersion: pkg,
                targetDir: targetDir,
                deviceRAMGB: ramGB,
                iconOutURL: iconOut,
                cancelToken: cancelToken
            )
            // Decode preview into memory and remove the temporary JPEG immediately (UI #22)
            let image: NSImage? = report.iconPath.flatMap { NSImage(contentsOfFile: $0) }
            try? FileManager.default.removeItem(at: iconOut)

            guard !Task.isCancelled && !cancelToken.isCancelled else { return }
            await MainActor.run {
                guard let self, self.inspectionGeneration == gen else { return }
                self.inspectionReport = report
                self.inspectionIcon = image
                if self.importSelectedVersion.isEmpty, let sel = report.selectedVersion, !sel.isEmpty {
                    self.suppressNextVersionInspect = true
                    self.importSelectedVersion = sel
                }
                self.isInspecting = false
            }
        }
    }

    /// Starts (or queues) a build from the Cartridge Press screen, validating eligibility first,
    /// isolating outputs outside staging (C1), and chaining into 1-click iOS deployment when targeting a device.
    public func startImportBuild() {
        importStagingError = nil
        if let blocked = importBlockingReason {
            importStagingError = blocked
            return
        }

        let staged: StagedGameInput
        do {
            staged = try GameInputStaging.prepare(
                basePath: importBasePath,
                updatePaths: importUpdatePaths,
                dlcPaths: importDLCPaths
            )
        } catch {
            importStagingError = error.localizedDescription
            return
        }

        let sourceParent = URL(fileURLWithPath: staged.originalBasePath).deletingLastPathComponent()
        var config = buildConfig
        config.inputPath = staged.inputPath
        if let aoc = staged.aocDir {
            config.aocDir = aoc
        }
        config.keysPath = effectiveKeysPath
        config.packageVersion = importSelectedVersion

        let report = inspectionReport
        let tid = report?.titleID
        let displayName = report?.displayTitle
            ?? URL(fileURLWithPath: importBasePath).deletingPathExtension().lastPathComponent
        let displayVer = report?.selectedDisplayVersion ?? "1.0"

        // C1 FIX: When staging created a temp directory under Application Support, NEVER allow
        // `build_ipa_from_nsp.py` to write outputs or build folders inside `input-staging/`!
        // Always derive explicit output/build directories from Settings or the original source folder.
        if staged.isStaged {
            if config.outputPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let appsTrim = appsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
                config.outputPath = appsTrim.isEmpty ? sourceParent.path + "/" : appsTrim + "/"
            }
            if config.workDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let buildsTrim = buildsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
                if buildsTrim.isEmpty, let tid, tid.count == 16 {
                    config.workDir = sourceParent.appendingPathComponent("\(tid)_build", isDirectory: true).path
                }
            }
        }

        // Preserve original base input in `remember` for future Mac Rebuilds (only when unmerged single source)
        var rememberConfig = config
        if staged.isStaged && importUpdatePaths.isEmpty && importDLCPaths.isEmpty {
            rememberConfig.inputPath = staged.originalBasePath
        }

        switch importTarget {
        case .macApp:
            config.platform = .macApp
            config.prepareXcode = false
            config.xcodeWorkspace = ""
            config.gpuArch = ""
            config.cleanAfterBuild = autoCleanAfterBuild
            let job = QueuedBuild(
                title: displayName,
                config: config,
                remember: rememberConfig,
                expectedTitleID: (report?.titleIDAuthoritative == true) ? tid : nil
            )
            ownedStagingByJobID[job.id] = staged
            if !enqueue(job) {
                importStagingError = "\(displayName) is already building or queued."
            }

        case .iosIPA:
            config.platform = .ios
            config.prepareXcode = false
            config.xcodeWorkspace = ""
            if importUseGPUArchive, let gpu = selectedIOSDevice?.suggestedGPUArch {
                config.gpuArch = gpu
            } else {
                config.gpuArch = ""
            }
            let job = QueuedBuild(
                title: "\(displayName) (IPA)",
                config: config,
                expectedTitleID: (report?.titleIDAuthoritative == true) ? tid : nil
            )
            ownedStagingByJobID[job.id] = staged
            if !enqueue(job) {
                importStagingError = "\(displayName) (IPA) is already building or queued."
            }

        case .iosDevice:
            guard let device = selectedIOSDevice, let team = selectedSigningTeam, let tid, tid.count == 16 else {
                staged.cleanup()
                importStagingError = importBlockingReason ?? "Missing device, Apple Team, or Title ID."
                return
            }
            let workRoot = iosWorkRootURL(forTitleID: tid, fallbackBase: staged.originalBasePath)
            let workspaceURL = iosWorkspaceURL()
            let bundleID = IOSDeviceManager.makeBundleID(prefix: effectiveBundleIDPrefix, titleID: tid)
            let gpuArch = importUseGPUArchive ? (device.suggestedGPUArch ?? "") : ""

            config.platform = .ios
            config.prepareXcode = true
            config.workDir = workRoot.path
            config.xcodeWorkspace = workspaceURL.path
            config.bundleID = bundleID
            config.gpuArch = gpuArch
            config.cleanAfterBuild = false

            let deployKey = "\(device.id)::\(team.teamID)::\(bundleID)"
            let job = QueuedBuild(
                title: "\(displayName) → \(device.name)",
                config: config,
                expectedTitleID: tid,
                deploymentKey: deployKey
            )
            let pending = PendingIOSDeployment(
                jobID: job.id,
                workDir: workRoot,
                workspaceURL: workspaceURL,
                device: device,
                team: team,
                bundleID: bundleID,
                gpuArch: gpuArch.isEmpty ? nil : gpuArch,
                fallbackTitle: displayName,
                fallbackTitleID: tid,
                fallbackVersion: displayVer,
                iconPath: nil,
                launchAfterInstall: importLaunchAfterInstall
            )
            pendingIOSDeployments[job.id] = pending
            ownedStagingByJobID[job.id] = staged
            if !enqueue(job) {
                importStagingError = "\(displayName) → \(device.name) is already building or queued."
            }
        }
    }

    /// Shortcut from a Mac game card: pre-fills Cartridge Press targeting the connected iPhone/iPad,
    /// or clears prior draft if no saved source recipe exists (UI #10).
    public func prepareInstallToIOS(from game: GameBundle) {
        clearImportInputs()
        importTarget = .iosDevice
        selectedTab = .importGame
        if let saved = savedBuild(for: game),
           !saved.inputPath.isEmpty,
           FileManager.default.fileExists(atPath: saved.inputPath) {
            importBasePath = saved.inputPath
            importDLCPaths = saved.aocDir.isEmpty ? [] : [saved.aocDir]
            importSelectedVersion = saved.packageVersion
            inspectImportInputs()
        } else {
            importStagingError = "Select the source file (.nup / .nsp / dump) for \(game.name) to press it for iPhone/iPad."
        }
    }

    private func iosWorkRootURL(forTitleID titleID: String, fallbackBase: String) -> URL {
        let trimmedBuilds = buildsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedBuilds.isEmpty {
            return URL(fileURLWithPath: trimmedBuilds, isDirectory: true)
                .appendingPathComponent("\(titleID)_ios_build", isDirectory: true)
        }
        let trimmedApps = appsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedApps.isEmpty {
            return URL(fileURLWithPath: trimmedApps, isDirectory: true)
                .appendingPathComponent("\(titleID)_ios_build", isDirectory: true)
        }
        return URL(fileURLWithPath: fallbackBase)
            .deletingLastPathComponent()
            .appendingPathComponent("\(titleID)_ios_build", isDirectory: true)
    }

    private func iosWorkspaceURL() -> URL {
        let trimmedBuilds = buildsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedBuilds.isEmpty {
            return URL(fileURLWithPath: trimmedBuilds, isDirectory: true)
                .appendingPathComponent("NxNative.xcworkspace")
        }
        let trimmedApps = appsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedApps.isEmpty {
            return URL(fileURLWithPath: trimmedApps, isDirectory: true)
                .appendingPathComponent("NxNative.xcworkspace")
        }
        let appSupport = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/nxnative", isDirectory: true)
        return appSupport.appendingPathComponent("NxNative.xcworkspace")
    }

    // MARK: - iOS Devices, Signing & 1-Click Deployment

    public func refreshIOSDevicesAndTeams() {
        guard !isRefreshingDevices else { return }
        isRefreshingDevices = true
        Task.detached(priority: .userInitiated) { [weak self] in
            let devices = IOSDeviceManager.listDevices()
            let teams = IOSDeviceManager.discoverSigningTeams()
            await MainActor.run {
                guard let self else { return }
                self.iosDevices = devices
                self.signingTeams = teams
                if self.selectedDeviceID.isEmpty || !devices.contains(where: { $0.id == self.selectedDeviceID }) {
                    self.selectedDeviceID = devices.first(where: \.isAvailable)?.id ?? devices.first?.id ?? ""
                }
                if self.selectedTeamID.isEmpty || !teams.contains(where: { $0.teamID == self.selectedTeamID }) {
                    self.selectedTeamID = teams.first?.teamID ?? ""
                }
                if self.bundleIDPrefix.isEmpty, let firstTeam = teams.first {
                    self.bundleIDPrefix = IOSDeviceManager.defaultBundleIDPrefix(for: firstTeam)
                }
                switch self.iosSigningStore.loadAllResult() {
                case .success(let items):
                    self.iosInstalledApps = items
                    self.iosStoreError = nil
                case .failure(let err):
                    self.iosStoreError = err.localizedDescription
                }
                self.isRefreshingDevices = false
            }
        }
    }

    public var currentBuildPendingIOSDeployment: PendingIOSDeployment? {
        guard let id = currentBuild?.id else { return nil }
        return pendingIOSDeployments[id]
    }

    public var canRetryLastIOSDeployWithoutRecompile: Bool {
        guard let req = lastFailedIOSDeployRequest, let art = retryableIOSArtifact else { return false }
        return IOSDeployer.validateRetryArtifact(art, for: req)
    }

    public func dismissIOSDeployError() {
        iosDeployError = nil
        lastFailedIOSDeployRequest = nil
        retryableIOSArtifact = nil
    }

    public func deployPreparedIOS(_ request: IOSDeployRequest) {
        guard !isDeployingIOS else { return }
        isDeployingIOS = true
        iosDeployPhase = .preparing
        iosDeployTargetName = "\(request.gameName) → \(request.device.name)"
        iosDeployDeviceName = request.device.name
        iosDeployFraction = nil
        iosDeployProgressText = ""
        iosDeployBundleSizeBytes = nil
        iosDeployStartedAt = Date()
        iosDeployLogs = []
        iosDeployError = nil
        iosDeployNotice = nil
        iosLaunchWarning = nil
        lastFailedIOSDeployRequest = nil
        retryableIOSArtifact = nil

        iosDeployer.deploy(
            request: request,
            onPhase: { [weak self] phase in
                Task { @MainActor in
                    guard let self else { return }
                    self.iosDeployPhase = phase
                    if phase != .installing && phase != .completed {
                        self.iosDeployFraction = nil
                    }
                }
            },
            onProgress: { [weak self] progress in
                Task { @MainActor in
                    guard let self else { return }
                    if let frac = progress.fraction {
                        self.iosDeployFraction = frac
                    }
                    if !progress.detail.isEmpty {
                        self.iosDeployProgressText = progress.detail
                    }
                    if let bytes = progress.bundleSizeBytes {
                        self.iosDeployBundleSizeBytes = bytes
                    }
                }
            },
            onLog: { [weak self] line in
                Task { @MainActor in
                    guard let self else { return }
                    self.iosDeployLogs.append(line)
                    if self.iosDeployLogs.count > 1000 {
                        self.iosDeployLogs.removeFirst(100)
                    }
                }
            },
            onComplete: { [weak self] outcome in
                Task { @MainActor in
                    guard let self else { return }
                    self.isDeployingIOS = false
                    switch outcome {
                    case .succeeded(let record, let launchWarning):
                        self.iosDeployFraction = 1.0
                        self.lastFailedIOSDeployRequest = nil
                        self.retryableIOSArtifact = nil
                        switch self.iosSigningStore.record(record) {
                        case .success:
                            self.iosStoreError = nil
                            self.iosInstalledApps = self.iosSigningStore.loadAll()
                        case .failure(let err):
                            self.iosStoreError = err.localizedDescription
                        }
                        let days = record.daysRemaining()
                        let validityLabel = record.isExpiryEstimated ? "~\(days) days" : "\(days) days"
                        self.iosDeployNotice = "\(record.name) installed on \(record.deviceName) (valid \(validityLabel))."
                        self.iosLaunchWarning = launchWarning
                        self.finishedBuilds.insert(
                            FinishedBuild(title: "\(record.name) → \(record.deviceName)", succeeded: true, summary: "Installed on \(record.deviceName)"),
                            at: 0
                        )
                        self.refreshStorage()
                    case .cancelled:
                        self.iosDeployNotice = "iOS deployment cancelled."
                        self.finishedBuilds.insert(
                            FinishedBuild(title: self.iosDeployTargetName, succeeded: false, summary: "Cancelled"),
                            at: 0
                        )
                    case .failed(let msg, let retryable):
                        self.iosDeployError = msg
                        self.lastFailedIOSDeployRequest = request
                        self.retryableIOSArtifact = retryable
                        self.finishedBuilds.insert(
                            FinishedBuild(title: self.iosDeployTargetName, succeeded: false, summary: msg),
                            at: 0
                        )
                    }
                    // Advance build queue ONLY after deployment ends (H5 / UI #6)
                    self.startNextBuild()
                }
            }
        )
    }

    /// Retries a failed iOS installation, skipping `xcodebuild` ONLY when the verified signed artifact
    /// from the failed transfer is still valid on disk (H3 / UI #7).
    public func retryLastIOSDeploy() {
        guard !isBuildBusy, let prev = lastFailedIOSDeployRequest else { return }
        let refreshedDevice = iosDevices.first(where: { $0.id == prev.device.id }) ?? prev.device
        let retryReq = IOSDeployRequest(
            titleID: prev.titleID,
            gameName: prev.gameName,
            version: prev.version,
            workDir: prev.workDir,
            workspaceURL: prev.workspaceURL,
            device: refreshedDevice,
            team: prev.team,
            bundleID: prev.bundleID,
            gpuArch: prev.gpuArch,
            iconPath: prev.iconPath,
            launchAfterInstall: prev.launchAfterInstall,
            verifiedRetryArtifact: retryableIOSArtifact
        )
        deployPreparedIOS(retryReq)
    }

    /// 1-click re-sign: re-runs only `xcodebuild` + `devicectl install` (0 shader rebuild, 0 save loss).
    public func resignIOSApp(_ installed: IOSInstalledApp, launch: Bool = false) {
        guard !isBuildBusy else { return }
        guard let device = iosDevices.first(where: { $0.id == installed.deviceUDID }) ?? selectedIOSDevice else {
            iosDeployError = "Device \(installed.deviceName) is not detected. Connect it via USB or Wi-Fi and click Refresh."
            return
        }
        guard device.isAvailable else {
            iosDeployError = "\(device.name) is currently offline. Connect it via USB or keep it unlocked on the same Wi-Fi."
            return
        }
        let team = signingTeams.first(where: { $0.teamID == installed.teamID })
            ?? selectedSigningTeam
            ?? AppleSigningTeam(teamID: installed.teamID, displayName: installed.teamID, isFreeTeam: installed.validityDays <= 7)

        let request = IOSDeployRequest(
            titleID: installed.titleID,
            gameName: installed.name,
            version: installed.version,
            workDir: URL(fileURLWithPath: installed.workDirPath, isDirectory: true),
            workspaceURL: URL(fileURLWithPath: installed.workspacePath),
            device: device,
            team: team,
            bundleID: installed.bundleID,
            gpuArch: installed.gpuArch,
            iconPath: installed.iconPath,
            launchAfterInstall: launch
        )
        deployPreparedIOS(request)
    }

    public func cancelIOSDeploy() {
        iosDeployer.cancel()
    }

    public func forgetIOSApp(_ app: IOSInstalledApp) {
        switch iosSigningStore.remove(id: app.id) {
        case .success:
            iosStoreError = nil
            iosInstalledApps = iosSigningStore.loadAll()
        case .failure(let err):
            iosStoreError = err.localizedDescription
        }
    }

    public func launchIOSApp(_ app: IOSInstalledApp) {
        iosLaunchWarning = nil
        iosDeployNotice = nil
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                try IOSDeviceManager.launchApp(deviceUDID: app.deviceUDID, bundleID: app.bundleID)
                await MainActor.run {
                    self?.iosDeployNotice = "Launched \(app.name) on \(app.deviceName)."
                }
            } catch {
                await MainActor.run {
                    // Separate launch failure from deployment failure so Retry Install is never falsely offered (UI #7)
                    self?.iosLaunchWarning = "Could not launch \(app.name) on \(app.deviceName): \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Storage Management

    public func refreshStorage() {
        storageScanTask?.cancel()
        let snapshotGames = games
        let history = buildHistory
        let extraRoots: [URL] = [buildsFolder, appsFolder]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
        let iosApps = iosInstalledApps
        let cleanTargets = cleanableBuildTargets

        isScanningStorage = true
        storageScanTask = Task.detached(priority: .utility) { [weak self] in
            var workspacesByTID: [String: [URL]] = [:]
            var savedConfigs: [String: BuildJobConfig] = [:]
            for g in snapshotGames {
                let tid = g.titleID.uppercased()
                if let f = history.recordedBuildFolder(titleID: tid) {
                    workspacesByTID[tid, default: []].append(f)
                }
                if let cfg = history.load(titleID: tid) {
                    savedConfigs[tid] = cfg
                }
            }
            for iosApp in iosApps {
                let tid = iosApp.titleID.uppercased()
                let url = URL(fileURLWithPath: iosApp.workDirPath, isDirectory: true)
                if FileManager.default.fileExists(atPath: url.path) {
                    workspacesByTID[tid, default: []].append(url)
                }
            }
            let authorizedCleanPaths = Set(cleanTargets.values.map {
                $0.folder.resolvingSymlinksInPath().standardizedFileURL.path
            })
            let summary = StorageManager.scanMulti(
                games: snapshotGames,
                authorizedWorkspacesByTitleID: workspacesByTID,
                extraBuildRoots: extraRoots,
                savedConfigsByTitleID: savedConfigs,
                authorizedCleanableFolders: authorizedCleanPaths,
                isCancelled: { Task.isCancelled }
            )
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard let self, !Task.isCancelled else { return }
                self.storageSummary = summary
                self.isScanningStorage = false
            }
        }
    }

    public func cleanStorageForGame(_ breakdown: GameStorageBreakdown) {
        guard !isBuildBusy else { return }
        if breakdown.canCleanBuildFolder, let target = cleanableBuildTargets[breakdown.titleID] {
            cleanBuildFolder(titleID: breakdown.titleID, name: breakdown.name, expectedTarget: target)
            return
        }
        let derivedWorkspaces = breakdown.workspaces.filter { $0.isAuthorized && $0.derivedDataIdentity != nil && $0.xcodeDerivedDataBytes > 0 }
        guard !derivedWorkspaces.isEmpty else {
            cleanMessage = "\(breakdown.name): no authorized temporary files eligible to clear."
            return
        }
        isCleaningBuildFolder = true
        lastFailedIOSDeployRequest = nil
        retryableIOSArtifact = nil
        Task.detached(priority: .utility) { [weak self] in
            var totalFreed: Int64 = 0
            var failures: [String] = []
            for ws in derivedWorkspaces {
                do {
                    totalFreed += try StorageManager.cleanXcodeDerivedData(
                        in: ws.folderURL,
                        expectedBuildIdentity: ws.folderIdentity,
                        expectedDerivedIdentity: ws.derivedDataIdentity
                    )
                } catch {
                    failures.append(error.localizedDescription)
                }
            }
            let fmt = ByteCountFormatter.string(fromByteCount: totalFreed, countStyle: .file)
            await MainActor.run {
                guard let self else { return }
                if failures.isEmpty {
                    self.cleanMessage = "\(breakdown.name): cleared Xcode cache (\(fmt)). Fast re-signing preserved."
                } else {
                    self.cleanMessage = "\(breakdown.name): cleared \(fmt); warnings: \(failures.joined(separator: "; "))"
                }
                self.isCleaningBuildFolder = false
                self.refreshStorage()
                self.startNextBuild()
            }
        }
    }

    public func cleanAllReclaimableStorage() {
        guard !isBuildBusy else { return }
        let items = storageSummary.games.filter { $0.reclaimableBytes > 0 }
        guard !items.isEmpty else { return }
        let targets = cleanableBuildTargets
        let history = buildHistory
        isCleaningBuildFolder = true
        lastFailedIOSDeployRequest = nil
        retryableIOSArtifact = nil

        Task.detached(priority: .utility) { [weak self] in
            var totalFreed: Int64 = 0
            var failures: [String] = []
            for item in items {
                if item.canCleanBuildFolder, let target = targets[item.titleID] {
                    do {
                        switch try history.cleanConfirmedBuildFolder(
                            titleID: item.titleID,
                            expectedFolder: target.folder,
                            expectedIdentity: target.identity
                        ) {
                        case .deleted:
                            totalFreed += item.totalBuildFolderBytes
                        case .cancelled(let reason):
                            failures.append("\(item.name): \(reason)")
                        }
                    } catch {
                        failures.append("\(item.name): \(error.localizedDescription)")
                    }
                    continue
                }
                for ws in item.workspaces where ws.isAuthorized && ws.derivedDataIdentity != nil && ws.xcodeDerivedDataBytes > 0 {
                    do {
                        totalFreed += try StorageManager.cleanXcodeDerivedData(
                            in: ws.folderURL,
                            expectedBuildIdentity: ws.folderIdentity,
                            expectedDerivedIdentity: ws.derivedDataIdentity
                        )
                    } catch {
                        failures.append("\(item.name): \(error.localizedDescription)")
                    }
                }
            }
            let fmt = ByteCountFormatter.string(fromByteCount: totalFreed, countStyle: .file)
            await MainActor.run {
                guard let self else { return }
                if failures.isEmpty {
                    self.cleanMessage = totalFreed > 0
                        ? "Freed \(fmt) of temporary build files. Games and saves untouched."
                        : "No temporary files were eligible to clear."
                } else {
                    self.cleanMessage = "Freed \(fmt). Skipped/errors:\n\(failures.joined(separator: "\n"))"
                }
                self.isCleaningBuildFolder = false
                self.refreshCleanableBuildFolders()
                self.refreshStorage()
                self.startNextBuild()
            }
        }
    }
}
