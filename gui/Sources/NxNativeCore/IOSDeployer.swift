import Foundation

/// Verified signed `DmIOS.app` artifact captured after `xcodebuild` succeeded so a subsequent
/// Retry Install after a dropped USB/Wi-Fi transfer can skip recompiling ONLY when the exact
/// artifact still matches on disk.
public struct IOSPreparedArtifact: Sendable, Equatable {
    public let workDirPath: String
    public let titleID: String
    public let version: String
    public let bundleID: String
    public let teamID: String
    public let deviceUDID: String
    public let appModificationDate: Date
    public let provisioningExpiresAt: Date?

    public init(
        workDirPath: String,
        titleID: String,
        version: String,
        bundleID: String,
        teamID: String,
        deviceUDID: String,
        appModificationDate: Date,
        provisioningExpiresAt: Date? = nil
    ) {
        self.workDirPath = workDirPath
        self.titleID = titleID
        self.version = version
        self.bundleID = bundleID
        self.teamID = teamID
        self.deviceUDID = deviceUDID
        self.appModificationDate = appModificationDate
        self.provisioningExpiresAt = provisioningExpiresAt
    }
}

public struct IOSDeployRequest: Sendable, Equatable {
    public let titleID: String
    public let gameName: String
    public let version: String
    public let workDir: URL
    public let workspaceURL: URL
    public let device: IOSDevice
    public let team: AppleSigningTeam
    public let bundleID: String
    public let gpuArch: String?
    public let iconPath: String?
    public let launchAfterInstall: Bool
    /// Optional verified signed artifact from a failed transfer; `xcodebuild` is skipped ONLY when
    /// this artifact matches the current request AND passes live `Info.plist` + `_CodeSignature` checks.
    public let verifiedRetryArtifact: IOSPreparedArtifact?

    public init(
        titleID: String,
        gameName: String,
        version: String,
        workDir: URL,
        workspaceURL: URL,
        device: IOSDevice,
        team: AppleSigningTeam,
        bundleID: String,
        gpuArch: String? = nil,
        iconPath: String? = nil,
        launchAfterInstall: Bool = false,
        verifiedRetryArtifact: IOSPreparedArtifact? = nil
    ) {
        self.titleID = titleID
        self.gameName = gameName
        self.version = version
        self.workDir = workDir
        self.workspaceURL = workspaceURL
        self.device = device
        self.team = team
        self.bundleID = bundleID
        self.gpuArch = gpuArch
        self.iconPath = iconPath
        self.launchAfterInstall = launchAfterInstall
        self.verifiedRetryArtifact = verifiedRetryArtifact
    }
}

public enum IOSDeployPhase: String, Sendable, Equatable {
    case preparing = "Preparing iOS installation"
    case buildingAndSigning = "Signing app with your Apple Account"
    case installing = "Copying game to device"
    case launching = "Opening game on device"
    case completed = "Installed"
}

public struct IOSDeployProgress: Sendable, Equatable {
    public let fraction: Double?
    public let detail: String
    public let bundleSizeBytes: Int64?

    public init(fraction: Double?, detail: String, bundleSizeBytes: Int64? = nil) {
        self.fraction = fraction
        self.detail = detail
        self.bundleSizeBytes = bundleSizeBytes
    }
}

public enum IOSDeployOutcome: Sendable, Equatable {
    /// Installation succeeded; `launchWarning` is non-nil only when the optional post-install launch failed/cancelled.
    case succeeded(IOSInstalledApp, launchWarning: String? = nil)
    case cancelled
    /// Deployment failed; `retryableArtifact` is non-nil ONLY when signing succeeded and the failure occurred during transfer.
    case failed(String, retryableArtifact: IOSPreparedArtifact? = nil)
}

/// Runs `xcodebuild` (with automatic provisioning) + `xcrun devicectl device install app`
/// to sign and deploy a prepared game directly to an iPhone or iPad, keeps the Mac awake
/// during long USB/Wi-Fi transfers, enforces single-flight + per-run cancellation, and streams live progress.
public final class IOSDeployer: @unchecked Sendable {
    private final class RunCancellation: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false
        private var process: Process?

        var isCancelled: Bool { lock.withLock { cancelled } }

        /// Atomically checks cancellation and starts `proc`, registering it before releasing the lock.
        func launch(_ proc: Process) throws -> Bool {
            try lock.withLock {
                if cancelled { return false }
                try proc.run()
                process = proc
                return true
            }
        }

        func clearProcess() {
            lock.withLock { process = nil }
        }

        func cancel() {
            let proc: Process? = lock.withLock {
                cancelled = true
                return process
            }
            if let proc, proc.isRunning {
                proc.terminate()
            }
        }
    }

    private let lock = NSLock()
    private var activeRun: RunCancellation?

    public init() {}

    /// Discovers the shared scheme name generated inside `<workDir>/xcode/DmIOS.xcodeproj`.
    public static func detectSchemeName(in workDir: URL) -> String? {
        let schemesDir = workDir
            .appendingPathComponent("xcode/DmIOS.xcodeproj/xcshareddata/xcschemes", isDirectory: true)
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: schemesDir.path) else {
            return nil
        }
        guard let first = files.sorted().first(where: { $0.hasSuffix(".xcscheme") }) else {
            return nil
        }
        return String(first.dropLast(".xcscheme".count))
    }

    public static func preparedAppURL(in workDir: URL) -> URL {
        workDir.appendingPathComponent(
            "xcode-derived-data/Build/Products/Release-iphoneos/DmIOS.app",
            isDirectory: true
        )
    }

    /// Reads `<key>ExpirationDate</key>` from the signed app's `embedded.mobileprovision`, if present.
    public static func readProvisioningProfileExpiration(in appURL: URL) -> Date? {
        let profileURL = appURL.appendingPathComponent("embedded.mobileprovision")
        guard let raw = try? Data(contentsOf: profileURL) else { return nil }
        let startMarker = Data("<?xml".utf8)
        let endMarker = Data("</plist>".utf8)
        guard let startRange = raw.range(of: startMarker),
              let endRange = raw.range(of: endMarker, in: startRange.lowerBound..<raw.endIndex) else {
            return nil
        }
        let xmlData = raw[startRange.lowerBound..<endRange.upperBound]
        guard let plist = try? PropertyListSerialization.propertyList(from: xmlData, format: nil) as? [String: Any],
              let exp = plist["ExpirationDate"] as? Date else {
            return nil
        }
        return exp
    }

    /// Validates that `artifact` still matches `request` and the signed `DmIOS.app` currently on disk.
    public static func validateRetryArtifact(_ artifact: IOSPreparedArtifact, for request: IOSDeployRequest) -> Bool {
        guard artifact.workDirPath == request.workDir.standardizedFileURL.path,
              artifact.titleID.uppercased() == request.titleID.uppercased(),
              artifact.version == request.version,
              artifact.bundleID == request.bundleID,
              artifact.teamID == request.team.teamID,
              artifact.deviceUDID == request.device.id else {
            return false
        }
        let appURL = preparedAppURL(in: request.workDir)
        let fm = FileManager.default
        guard fm.fileExists(atPath: appURL.appendingPathComponent("_CodeSignature").path) else {
            return false
        }
        // Check Info.plist bundle identifier matches request
        let infoURL = appURL.appendingPathComponent("Info.plist")
        guard let infoData = try? Data(contentsOf: infoURL),
              let plist = try? PropertyListSerialization.propertyList(from: infoData, format: nil) as? [String: Any],
              (plist["CFBundleIdentifier"] as? String) == request.bundleID else {
            return false
        }
        // Check modification date hasn't been invalidated by another build
        guard let attrs = try? fm.attributesOfItem(atPath: appURL.path),
              let mod = attrs[.modificationDate] as? Date,
              abs(mod.timeIntervalSince(artifact.appModificationDate)) < 2.0 else {
            return false
        }
        // Reject expired provisioning profiles
        if let exp = readProvisioningProfileExpiration(in: appURL), exp <= Date() {
            return false
        }
        return true
    }

    public func cancel() {
        let run = lock.withLock { activeRun }
        run?.cancel()
    }

    public func deploy(
        request: IOSDeployRequest,
        onPhase: @escaping @Sendable (IOSDeployPhase) -> Void,
        onProgress: @escaping @Sendable (IOSDeployProgress) -> Void = { _ in },
        onLog: @escaping @Sendable (String) -> Void,
        onComplete: @escaping @Sendable (IOSDeployOutcome) -> Void
    ) {
        let run = RunCancellation()
        let acquired: Bool = lock.withLock {
            if activeRun != nil { return false }
            activeRun = run
            return true
        }
        guard acquired else {
            onComplete(.failed("Another iOS deployment is already in progress."))
            return
        }

        DispatchQueue.global(qos: .userInitiated).async {
            let sleepToken = ProcessInfo.processInfo.beginActivity(
                options: [.idleSystemSleepDisabled, .userInitiated],
                reason: "Signing and installing \(request.gameName) to \(request.device.name)"
            )
            defer {
                ProcessInfo.processInfo.endActivity(sleepToken)
                self.lock.withLock {
                    if self.activeRun === run { self.activeRun = nil }
                }
            }

            let outcome = self.runSync(
                request: request,
                cancel: run,
                onPhase: onPhase,
                onProgress: onProgress,
                onLog: onLog
            )
            onComplete(outcome)
        }
    }

    private func runSync(
        request: IOSDeployRequest,
        cancel: RunCancellation,
        onPhase: @Sendable (IOSDeployPhase) -> Void,
        onProgress: @Sendable (IOSDeployProgress) -> Void,
        onLog: @Sendable (String) -> Void
    ) -> IOSDeployOutcome {
        if cancel.isCancelled { return .cancelled }
        onPhase(.preparing)
        let projectURL = request.workDir.appendingPathComponent("xcode/DmIOS.xcodeproj", isDirectory: true)
        let builtApp = Self.preparedAppURL(in: request.workDir)
        let scheme = Self.detectSchemeName(in: request.workDir) ?? "DmIOS"
        let derivedData = request.workDir.appendingPathComponent("xcode-derived-data", isDirectory: true)

        let canSkipBuild = request.verifiedRetryArtifact.map { Self.validateRetryArtifact($0, for: request) } ?? false

        // Step 1: xcodebuild build + sign (skipped ONLY when verified artifact matches on disk)
        if !canSkipBuild {
            guard FileManager.default.fileExists(atPath: projectURL.path) else {
                return .failed("Prepared Xcode project not found at \(projectURL.path). Build the game for iOS first.")
            }
            if cancel.isCancelled { return .cancelled }

            onPhase(.buildingAndSigning)
            onProgress(IOSDeployProgress(fraction: nil, detail: "Compiling iOS host & signing with Team \(request.team.teamID)…"))

            var xcodeArgs: [String] = []
            if FileManager.default.fileExists(atPath: request.workspaceURL.path) {
                xcodeArgs.append(contentsOf: ["-workspace", request.workspaceURL.path])
            } else {
                xcodeArgs.append(contentsOf: ["-project", projectURL.path])
            }
            xcodeArgs.append(contentsOf: [
                "-scheme", scheme,
                "-configuration", "Release",
                "-destination", "id=\(request.device.id)",
                "-derivedDataPath", derivedData.path,
                "DEVELOPMENT_TEAM=\(request.team.teamID)",
                "PRODUCT_BUNDLE_IDENTIFIER=\(request.bundleID)",
                "CODE_SIGN_STYLE=Automatic",
                "-allowProvisioningUpdates",
                "build"
            ])

            onLog("Signing with Team \(request.team.teamID) (\(request.bundleID)) for \(request.device.name)…")
            let buildRes = runStreaming("/usr/bin/xcodebuild", args: xcodeArgs, cancel: cancel) { line in
                onLog(line)
                if line.hasPrefix("CompileC ") || line.hasPrefix("CompileSwift ") {
                    onProgress(IOSDeployProgress(fraction: nil, detail: "Compiling iOS runtime…"))
                } else if line.hasPrefix("Ld ") {
                    onProgress(IOSDeployProgress(fraction: nil, detail: "Linking executable…"))
                } else if line.hasPrefix("CodeSign ") {
                    onProgress(IOSDeployProgress(fraction: 0.9, detail: "Applying Apple signing certificate…"))
                } else if line.contains("Copy game resources") {
                    onProgress(IOSDeployProgress(fraction: 0.7, detail: "Copying game data & shaders into bundle…"))
                }
            }
            if cancel.isCancelled { return .cancelled }
            guard buildRes.status == 0 else {
                return .failed(Self.friendlyError(from: buildRes.tail, fallback: "xcodebuild failed (exit \(buildRes.status))."))
            }
        } else {
            onLog("Verified signed bundle at \(builtApp.path) — skipping recompile.")
        }

        if cancel.isCancelled { return .cancelled }
        guard FileManager.default.fileExists(atPath: builtApp.path) else {
            return .failed("Built iOS app not found at \(builtApp.path).")
        }

        // Capture verified artifact identity right after successful signing (for safe Retry Install if transfer fails)
        let modDate = (try? FileManager.default.attributesOfItem(atPath: builtApp.path)[.modificationDate] as? Date) ?? Date()
        let provExpiry = Self.readProvisioningProfileExpiration(in: builtApp)
        let signedArtifact = IOSPreparedArtifact(
            workDirPath: request.workDir.standardizedFileURL.path,
            titleID: request.titleID,
            version: request.version,
            bundleID: request.bundleID,
            teamID: request.team.teamID,
            deviceUDID: request.device.id,
            appModificationDate: modDate,
            provisioningExpiresAt: provExpiry
        )

        // Measure exact bundle size (cancellable!) before starting install
        let bundleSize = StorageManager.allocatedSize(of: builtApp, isCancelled: { cancel.isCancelled })
        if cancel.isCancelled { return .cancelled }
        let sizeText = bundleSize > 0
            ? ByteCountFormatter.string(fromByteCount: bundleSize, countStyle: .file)
            : nil

        // Step 2: install via xcrun devicectl
        onPhase(.installing)
        onProgress(IOSDeployProgress(
            fraction: 0.0,
            detail: sizeText.map { "Transferring \($0) to \(request.device.name)…" } ?? "Transferring to \(request.device.name)…",
            bundleSizeBytes: bundleSize > 0 ? bundleSize : nil
        ))
        onLog("Installing \(request.gameName)\(sizeText.map { " (\($0))" } ?? "") on \(request.device.name)…")

        let installStart = Date()
        let installRes = runStreaming("/usr/bin/xcrun", args: [
            "devicectl", "device", "install", "app",
            "--device", request.device.id,
            builtApp.path
        ], cancel: cancel) { line in
            onLog(line)
            if let frac = BuildStagePresenter.parseDevicectlProgress(from: line) {
                let pct = Int((frac * 100).rounded())
                let elapsed = Date().timeIntervalSince(installStart)
                var detail = sizeText.map { "Transferring \($0) · \(pct)%" } ?? "Installing · \(pct)%"
                if frac >= 0.03 && frac < 0.99 && elapsed >= 3 {
                    let eta = elapsed * (1.0 - frac) / frac
                    detail += " · ~\(BuildStagePresenter.formatDuration(eta)) left"
                }
                onProgress(IOSDeployProgress(
                    fraction: frac,
                    detail: detail,
                    bundleSizeBytes: bundleSize > 0 ? bundleSize : nil
                ))
            }
        }
        if cancel.isCancelled { return .cancelled }
        guard installRes.status == 0 else {
            return .failed(
                Self.friendlyError(from: installRes.tail, fallback: "Device installation failed (exit \(installRes.status))."),
                retryableArtifact: signedArtifact
            )
        }

        // Installation has succeeded — build the persistent record before attempting optional launch (M10)
        let record = IOSInstalledApp(
            titleID: request.titleID,
            name: request.gameName,
            version: request.version,
            bundleID: request.bundleID,
            deviceUDID: request.device.id,
            deviceName: request.device.name,
            teamID: request.team.teamID,
            validityDays: request.team.validityDays,
            workspacePath: request.workspaceURL.path,
            schemeName: scheme,
            workDirPath: request.workDir.path,
            gpuArch: request.gpuArch,
            iconPath: request.iconPath,
            installedAt: Date(),
            provisioningExpiresAt: provExpiry
        )

        // Step 3: optional launch (reported as warning on failure so installation success is never lost!)
        var launchWarning: String? = nil
        if request.launchAfterInstall && !cancel.isCancelled {
            onPhase(.launching)
            onProgress(IOSDeployProgress(fraction: 1.0, detail: "Opening \(request.gameName) on \(request.device.name)…"))
            onLog("Launching \(request.bundleID) on \(request.device.name)…")
            let launchRes = runStreaming("/usr/bin/xcrun", args: [
                "devicectl", "device", "process", "launch",
                "--device", request.device.id,
                request.bundleID
            ], cancel: cancel, onLog: onLog)
            if cancel.isCancelled {
                launchWarning = "Installed successfully, but auto-launch was cancelled."
            } else if launchRes.status != 0 {
                launchWarning = "Installed on \(request.device.name), but auto-launch failed: \(Self.friendlyError(from: launchRes.tail, fallback: "unlock device and tap the app icon."))"
            }
        }

        onPhase(.completed)
        onProgress(IOSDeployProgress(fraction: 1.0, detail: "Installed on \(request.device.name)."))
        return .succeeded(record, launchWarning: launchWarning)
    }

    /// Streams stdout/stderr splitting on both `\n` and `\r` so tools like `devicectl` that rewrite
    /// progress lines in place with `\r` deliver real-time percentage updates.
    private func runStreaming(
        _ executable: String,
        args: [String],
        cancel: RunCancellation,
        onLog: @Sendable (String) -> Void
    ) -> (status: Int32, tail: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        proc.standardInput = FileHandle.nullDevice

        do {
            let started = try cancel.launch(proc)
            if !started {
                return (1, "Cancelled")
            }
        } catch {
            return (1, error.localizedDescription)
        }
        defer { cancel.clearProcess() }

        var tailLines: [String] = []
        var buffer = Data()
        let reader = pipe.fileHandleForReading
        while true {
            let chunk = reader.availableData
            if chunk.isEmpty { break }
            buffer.append(chunk)
            while let sepIdx = buffer.firstIndex(where: { $0 == 0x0A || $0 == 0x0D }) {
                let line = String(decoding: buffer[..<sepIdx], as: UTF8.self)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\r\n"))
                buffer.removeSubrange(...sepIdx)
                if !line.isEmpty {
                    onLog(line)
                    tailLines.append(line)
                    if tailLines.count > 40 { tailLines.removeFirst() }
                }
            }
        }
        if !buffer.isEmpty {
            let line = String(decoding: buffer, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            if !line.isEmpty {
                onLog(line)
                tailLines.append(line)
            }
        }
        proc.waitUntilExit()
        return (proc.terminationStatus, tailLines.joined(separator: "\n"))
    }

    public static func friendlyError(from output: String, fallback: String) -> String {
        let low = output.lowercased()
        let rawErrLine = output.split(separator: "\n").reversed()
            .first(where: { $0.localizedCaseInsensitiveContains("error:") })
            .map { String($0).trimmingCharacters(in: .whitespaces) }

        if low.contains("developer mode is disabled") || low.contains("enable developer mode") {
            return "Developer Mode is disabled on your device. Enable it in Settings › Privacy & Security › Developer Mode, restart, and try again."
        }
        if low.contains("device is locked") || low.contains("unlock your") || low.contains("locked with a passcode") {
            return "Unlock your iPhone/iPad and keep the screen awake during installation."
        }
        if low.contains("maximum number of apps for free development profiles") {
            return "Free Apple Account 3-app limit reached on this device. Remove one sideloaded app on your iPhone/iPad and try again."
        }
        if low.contains("no accounts with app store connect")
            || low.contains("no profiles for")
            || low.contains("cannot be registered to your development team") {
            let detail = rawErrLine.map { " (\($0))" } ?? ""
            return "Bundle ID or Apple Account signing issue: open Xcode › Settings › Accounts to sign in, or change your Bundle ID prefix in Settings.\(detail)"
        }
        if low.contains("not enough space") || low.contains("insufficient storage") {
            return "Not enough free storage on the iPhone/iPad to install this game."
        }
        if low.contains("connection") && (low.contains("lost") || low.contains("reset") || low.contains("closed") || low.contains("timed out")) {
            return "Connection to the iPhone/iPad dropped during transfer. Keep the Mac awake and click Retry Install (nothing needs to be recompiled)."
        }
        return rawErrLine ?? fallback
    }
}
