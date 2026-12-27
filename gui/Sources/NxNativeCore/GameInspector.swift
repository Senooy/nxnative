import Foundation

public struct GameInspectionIssue: Identifiable, Codable, Equatable, Sendable {
    public enum Severity: String, Codable, Sendable {
        case error
        case warning
        case info
    }

    public let severity: Severity
    public let code: String
    public let title: String
    public let detail: String
    public let item: String?

    public var id: String {
        if let item, !item.isEmpty {
            return "\(severity.rawValue):\(code):\(item)"
        }
        return "\(severity.rawValue):\(code):\(title):\(detail)"
    }

    public init(severity: Severity, code: String, title: String, detail: String, item: String? = nil) {
        self.severity = severity
        self.code = code
        self.title = title
        self.detail = detail
        self.item = item
    }
}

public struct GameVersionOption: Identifiable, Codable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let version: Int

    public init(id: String, label: String, version: Int) {
        self.id = id
        self.label = label
        self.version = version
    }
}

public struct GameInspectionReport: Codable, Equatable, Sendable {
    public let ok: Bool
    public let format: String
    public let titleID: String?
    public let titleIDAuthoritative: Bool?
    public let name: String?
    public let isSwitch2: Bool?
    public let requiresKeys: Bool?
    public let hasProfile: Bool?
    public let profileName: String?
    public let profileGfx: String?
    public let profileMemReserveBytes: Int64?
    public let profileAppPoolBytes: Int64?
    public let selectedVersion: String?
    public let selectedDisplayVersion: String?
    public let availableVersions: [GameVersionOption]?
    public let mainBuildID: String?
    public let dlcCount: Int?
    public let hasSiblingProgram0: Bool?
    public let estimatedRomfsBytes: Int64?
    public let inputSizeBytes: Int64?
    public let estimatedDiskNeededBytes: Int64?
    public let volumeFreeBytes: Int64?
    public let iconPath: String?
    public let issues: [GameInspectionIssue]

    enum CodingKeys: String, CodingKey {
        case ok
        case format
        case titleID = "title_id"
        case titleIDAuthoritative = "title_id_authoritative"
        case name
        case isSwitch2 = "is_switch2"
        case requiresKeys = "requires_keys"
        case hasProfile = "has_profile"
        case profileName = "profile_name"
        case profileGfx = "profile_gfx"
        case profileMemReserveBytes = "profile_mem_reserve_bytes"
        case profileAppPoolBytes = "profile_app_pool_bytes"
        case selectedVersion = "selected_version"
        case selectedDisplayVersion = "selected_display_version"
        case availableVersions = "available_versions"
        case mainBuildID = "main_build_id"
        case dlcCount = "dlc_count"
        case hasSiblingProgram0 = "has_sibling_program0"
        case estimatedRomfsBytes = "estimated_romfs_bytes"
        case inputSizeBytes = "input_size_bytes"
        case estimatedDiskNeededBytes = "estimated_disk_needed_bytes"
        case volumeFreeBytes = "volume_free_bytes"
        case iconPath = "icon_path"
        case issues
    }

    public var errors: [GameInspectionIssue] {
        issues.filter { $0.severity == .error }
    }

    public var warnings: [GameInspectionIssue] {
        issues.filter { $0.severity == .warning }
    }

    public var infos: [GameInspectionIssue] {
        issues.filter { $0.severity == .info }
    }

    public var displayTitle: String {
        if let profileName, !profileName.isEmpty { return profileName }
        if let name, !name.isEmpty { return name }
        if let titleID, !titleID.isEmpty { return titleID }
        return "Unknown Game"
    }
}

/// Cancellation handle allowing callers to terminate an in-flight `GameInspector.inspect(...)` subprocess.
public final class GameInspectionCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var activeProcess: Process?

    public init() {}

    public var isCancelled: Bool {
        lock.withLock { cancelled }
    }

    fileprivate func attach(_ process: Process) -> Bool {
        lock.withLock {
            if cancelled { return false }
            activeProcess = process
            return true
        }
    }

    fileprivate func detach() {
        lock.withLock { activeProcess = nil }
    }

    public func cancel() {
        let proc: Process? = lock.withLock {
            cancelled = true
            return activeProcess
        }
        if let proc, proc.isRunning {
            proc.terminate()
        }
    }
}

/// Runs `scripts/inspect_game.py` to pre-validate game inputs (`.nup`, dump, `.nsp`/`.xci`, updates, DLCs)
/// before kicking off a multi-minute build, draining stdout and stderr concurrently with timeout & cancellation.
public enum GameInspector {
    public static func inspect(
        repoRoot: URL,
        pythonExecutable: String,
        inputPath: String,
        updatePaths: [String] = [],
        dlcPaths: [String] = [],
        keysPath: String? = nil,
        packageVersion: String? = nil,
        targetDir: String? = nil,
        deviceRAMGB: Double? = nil,
        iconOutURL: URL? = nil,
        timeoutSeconds: TimeInterval = 20,
        cancelToken: GameInspectionCancelToken? = nil
    ) -> GameInspectionReport {
        if cancelToken?.isCancelled == true {
            return failureReport(inputPath: inputPath, code: "cancelled", message: "Inspection cancelled.")
        }

        let script = repoRoot.appendingPathComponent("scripts/inspect_game.py")
        guard FileManager.default.isReadableFile(atPath: script.path) else {
            return failureReport(
                inputPath: inputPath,
                code: "inspector_missing",
                message: "Pre-validator script unavailable at \(script.path)."
            )
        }

        let resolvedPy: String? = {
            let trimmed = pythonExecutable.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, FileManager.default.isExecutableFile(atPath: trimmed) {
                return trimmed
            }
            let auto = RepoLocator.autoDetectPython(savedPath: nil, repoRoot: repoRoot)
            if FileManager.default.isExecutableFile(atPath: auto), auto != "/usr/bin/python3" {
                return auto
            }
            return nil
        }()

        guard let py = resolvedPy else {
            return failureReport(
                inputPath: inputPath,
                code: "python_missing",
                message: "Python 3.12+ interpreter not configured. Run Fix Automatically or set Python in Settings."
            )
        }

        var args = [script.path, inputPath]
        for upd in updatePaths where !upd.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            args.append(contentsOf: ["--update", upd])
        }
        for dlc in dlcPaths where !dlc.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            args.append(contentsOf: ["--dlc", dlc])
        }
        if let keysPath, !keysPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            args.append(contentsOf: ["-k", keysPath])
        }
        if let packageVersion, !packageVersion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            args.append(contentsOf: ["-p", packageVersion])
        }
        if let targetDir, !targetDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            args.append(contentsOf: ["--target-dir", targetDir])
        }
        if let deviceRAMGB, deviceRAMGB > 0 {
            args.append(contentsOf: ["--device-ram-gb", String(format: "%.1f", deviceRAMGB)])
        }
        if let iconOutURL {
            args.append(contentsOf: ["--icon-out", iconOutURL.path])
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: py)
        proc.arguments = args
        proc.currentDirectoryURL = repoRoot
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        proc.standardInput = FileHandle.nullDevice

        if let cancelToken, !cancelToken.attach(proc) {
            return failureReport(inputPath: inputPath, code: "cancelled", message: "Inspection cancelled.")
        }
        defer { cancelToken?.detach() }

        do {
            try proc.run()
        } catch {
            return failureReport(inputPath: inputPath, code: "inspect_error", message: "Could not start inspector: \(error.localizedDescription)")
        }

        // Bounded timeout so an unresponsive external drive never hangs inspection forever
        let timedOutFlag = TimeoutFlag()
        let timeoutWork = DispatchWorkItem { [weak proc] in
            guard let proc, proc.isRunning else { return }
            timedOutFlag.mark()
            proc.terminate()
        }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + timeoutSeconds, execute: timeoutWork)

        // Drain stdout and stderr concurrently to prevent pipe buffer deadlock (H7)
        let group = DispatchGroup()
        let outBox = LockedDataBox()
        let errBox = LockedDataBox()

        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            outBox.set(outPipe.fileHandleForReading.readDataToEndOfFile())
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            errBox.set(errPipe.fileHandleForReading.readDataToEndOfFile())
            group.leave()
        }

        proc.waitUntilExit()
        timeoutWork.cancel()
        group.wait()

        if cancelToken?.isCancelled == true {
            return failureReport(inputPath: inputPath, code: "cancelled", message: "Inspection cancelled.")
        }
        if timedOutFlag.isSet {
            return failureReport(inputPath: inputPath, code: "inspect_timeout", message: "Inspection timed out after \(Int(timeoutSeconds))s.")
        }

        let outData = outBox.get()
        let errData = errBox.get()

        guard proc.terminationStatus == 0,
              let decoded = try? JSONDecoder().decode(GameInspectionReport.self, from: outData) else {
            let errText = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            return failureReport(
                inputPath: inputPath,
                code: "inspect_error",
                message: errText.isEmpty ? "Inspector exited with status \(proc.terminationStatus)." : errText
            )
        }
        return decoded
    }

    private static func failureReport(inputPath: String, code: String, message: String) -> GameInspectionReport {
        GameInspectionReport(
            ok: false,
            format: "unknown",
            titleID: nil,
            titleIDAuthoritative: false,
            name: URL(fileURLWithPath: inputPath).lastPathComponent,
            isSwitch2: nil,
            requiresKeys: nil,
            hasProfile: nil,
            profileName: nil,
            profileGfx: nil,
            profileMemReserveBytes: nil,
            profileAppPoolBytes: nil,
            selectedVersion: nil,
            selectedDisplayVersion: nil,
            availableVersions: nil,
            mainBuildID: nil,
            dlcCount: nil,
            hasSiblingProgram0: nil,
            estimatedRomfsBytes: nil,
            inputSizeBytes: nil,
            estimatedDiskNeededBytes: nil,
            volumeFreeBytes: nil,
            iconPath: nil,
            issues: [
                GameInspectionIssue(
                    severity: .error,
                    code: code,
                    title: "Inspection failed",
                    detail: message
                )
            ]
        )
    }
}

private final class LockedDataBox: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()
    func set(_ d: Data) { lock.withLock { data = d } }
    func get() -> Data { lock.withLock { data } }
}

private final class TimeoutFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var triggered = false
    func mark() { lock.withLock { triggered = true } }
    var isSet: Bool { lock.withLock { triggered } }
}
