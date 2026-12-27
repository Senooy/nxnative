import Foundation

/// Zero-copy staging helper that turns separate Game + Update(s) + DLC(s) selections into the
/// exact input layout `scripts/build_ipa_from_nsp.py` expects, without ever clobbering prior
/// build folders or finished `.app` bundles.
public struct StagedGameInput: Equatable, Sendable {
    /// Path passed as the primary positional argument to `scripts/build_ipa_from_nsp.py`.
    public let inputPath: String
    /// Original user-selected base path (used to derive persistent workDir / outputDir outside staging).
    public let originalBasePath: String
    /// Optional `--aoc-dir` folder when external Switch 2 DLC `.img` files were supplied separately.
    public let aocDir: String?
    /// Unique job-owned temporary staging directories created by `prepare()` (caller cleans up on completion).
    public let ownedStagingDirs: [URL]

    public var isStaged: Bool { !ownedStagingDirs.isEmpty }

    public init(
        inputPath: String,
        originalBasePath: String? = nil,
        aocDir: String? = nil,
        ownedStagingDirs: [URL] = []
    ) {
        self.inputPath = inputPath
        self.originalBasePath = originalBasePath ?? inputPath
        self.aocDir = aocDir
        self.ownedStagingDirs = ownedStagingDirs
    }

    /// Removes only the unique temporary staging directories created by this staging call.
    public func cleanup() {
        let fm = FileManager.default
        for dir in ownedStagingDirs {
            // Safety guard: never remove anything unless it is a real directory under a staging root
            // whose basename begins with `stage-` or `aoc-`.
            let name = dir.lastPathComponent
            guard name.hasPrefix("stage-") || name.hasPrefix("aoc-"),
                  BuildFolderIdentity.capture(at: dir) != nil else { continue }
            try? fm.removeItem(at: dir)
        }
    }
}

public enum GameInputStagingError: LocalizedError, Sendable {
    case missingBaseInput
    case fileNotFound(String)
    case unsupportedExternalUpdates(String)
    case unsupportedDLCFormat(String)
    case duplicateDLCImage(String)
    case noSwitch1FilesFound(String)

    public var errorDescription: String? {
        switch self {
        case .missingBaseInput:
            return "Select a base game file (.nup, .nsp, .xci) or folder first."
        case .fileNotFound(let path):
            return "Selected file does not exist: \(path)"
        case .unsupportedExternalUpdates(let baseName):
            return "External update files cannot be combined with \(baseName) (NUP and dump folders already include their updates)."
        case .unsupportedDLCFormat(let name):
            return "Unsupported Switch 2 DLC input '\(name)': expected a folder or .img archive."
        case .duplicateDLCImage(let name):
            return "Duplicate DLC image '\(name)' selected across multiple DLC inputs."
        case .noSwitch1FilesFound(let path):
            return "No Switch 1 package files (.nsp, .xci, .nsz, .xcz) found at \(path)."
        }
    }
}

public enum GameInputStaging {
    private static let switch1Extensions: Set<String> = ["nsp", "xci", "nsz", "xcz"]

    public static func defaultStagingRoot() -> URL {
        let fm = FileManager.default
        let base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return base.appendingPathComponent("nxnative/input-staging", isDirectory: true)
    }

    /// Detects whether `url` is an extracted console dump directory (matching `pack_dump.is_dump`:
    /// `base/exefs/main.npdm`, `game_switch1`+`game_switch2` KaiDump, direct `exefs/main.npdm`+`romfs/`,
    /// or update-only `updates/<version>/exefs/main.npdm`+`romfs/`).
    public static func isDumpDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else { return false }

        func hasCode(_ dir: URL) -> Bool {
            fm.fileExists(atPath: dir.appendingPathComponent("exefs/main.npdm").path)
        }
        func hasRomfs(_ dir: URL) -> Bool {
            var d: ObjCBool = false
            return fm.fileExists(atPath: dir.appendingPathComponent("romfs").path, isDirectory: &d) && d.boolValue
        }
        func isVersion(_ dir: URL) -> Bool { hasCode(dir) && hasRomfs(dir) }

        if isVersion(url.appendingPathComponent("game_switch1")) && isVersion(url.appendingPathComponent("game_switch2")) {
            return true
        }
        let updatesDir = url.appendingPathComponent("updates", isDirectory: true)
        let updateDirs: [URL] = ((try? fm.contentsOfDirectory(at: updatesDir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? [])
            .filter { $0.lastPathComponent.allSatisfy(\.isNumber) && !$0.lastPathComponent.isEmpty }

        if hasCode(url.appendingPathComponent("base")) {
            return hasRomfs(url.appendingPathComponent("base")) || updateDirs.contains(where: hasRomfs)
        }
        if isVersion(url) {
            return true
        }
        return updateDirs.contains(where: isVersion)
    }

    /// Assembles separate game / update / DLC paths into immutable, unique per-job staging directories
    /// without copying gigabytes of data and without ever deleting prior builds or finished `.app`s.
    public static func prepare(
        basePath: String,
        updatePaths: [String] = [],
        dlcPaths: [String] = [],
        stagingRoot: URL? = nil
    ) throws -> StagedGameInput {
        let fm = FileManager.default
        let trimmedBase = basePath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedBase.isEmpty else { throw GameInputStagingError.missingBaseInput }
        let baseURL = URL(fileURLWithPath: (trimmedBase as NSString).expandingTildeInPath).standardizedFileURL
        guard fm.fileExists(atPath: baseURL.path) else {
            throw GameInputStagingError.fileNotFound(baseURL.path)
        }

        let updates = updatePaths
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath).standardizedFileURL }
        let dlcs = dlcPaths
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath).standardizedFileURL }

        for url in updates + dlcs where !fm.fileExists(atPath: url.path) {
            throw GameInputStagingError.fileNotFound(url.path)
        }

        var isBaseDir: ObjCBool = false
        fm.fileExists(atPath: baseURL.path, isDirectory: &isBaseDir)

        // If a folder contains a single .nup and no Switch 1 files, unwrap to that .nup (matches inspect_game.py).
        var effectiveBase = baseURL
        var effectiveIsDir = isBaseDir.boolValue
        if isBaseDir.boolValue && !isDumpDirectory(baseURL) {
            let children = (try? fm.contentsOfDirectory(at: baseURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
            let nups = children.filter { $0.pathExtension.lowercased() == "nup" }
            let s1 = children.filter { switch1Extensions.contains($0.pathExtension.lowercased()) }
            if nups.count == 1 && s1.isEmpty {
                effectiveBase = nups[0]
                effectiveIsDir = false
            }
        }

        let baseExt = effectiveBase.pathExtension.lowercased()
        let isNupOrDump = baseExt == "nup" || isDumpDirectory(effectiveBase)

        // Case 1: Switch 2 .nup file or extracted dump directory
        if isNupOrDump {
            if !updates.isEmpty {
                throw GameInputStagingError.unsupportedExternalUpdates(effectiveBase.lastPathComponent)
            }
            let (aocDir, owned) = try resolveAocDir(dlcs: dlcs, stagingRoot: stagingRoot)
            return StagedGameInput(
                inputPath: effectiveBase.path,
                originalBasePath: baseURL.path,
                aocDir: aocDir,
                ownedStagingDirs: owned
            )
        }

        // Case 2: Already a folder containing Switch 1 files with no extra files to merge
        if effectiveIsDir && updates.isEmpty && dlcs.isEmpty {
            return StagedGameInput(
                inputPath: effectiveBase.path,
                originalBasePath: baseURL.path,
                aocDir: nil,
                ownedStagingDirs: []
            )
        }

        // Case 3: Switch 1 single file or Base + Update(s) + DLC(s) -> unique immutable per-job staging folder
        var filesToLink: [URL] = []
        if effectiveIsDir {
            if let children = try? fm.contentsOfDirectory(at: effectiveBase, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
                filesToLink.append(contentsOf: children.filter { switch1Extensions.contains($0.pathExtension.lowercased()) })
            }
        } else {
            filesToLink.append(effectiveBase)
        }
        for url in updates + dlcs {
            var isDir: ObjCBool = false
            fm.fileExists(atPath: url.path, isDirectory: &isDir)
            if isDir.boolValue {
                if let children = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
                    filesToLink.append(contentsOf: children.filter { switch1Extensions.contains($0.pathExtension.lowercased()) })
                }
            } else {
                filesToLink.append(url)
            }
        }

        // Deduplicate by resolved path preserving order
        var seen = Set<String>()
        var uniqueFiles: [URL] = []
        for url in filesToLink {
            let key = url.resolvingSymlinksInPath().path
            if seen.insert(key).inserted {
                uniqueFiles.append(url)
            }
        }
        guard !uniqueFiles.isEmpty else {
            throw GameInputStagingError.noSwitch1FilesFound(effectiveBase.path)
        }

        let root = stagingRoot ?? defaultStagingRoot()
        let stageDir = root.appendingPathComponent("stage-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)

        do {
            var usedNames = Set<String>()
            for fileURL in uniqueFiles {
                let linkName = allocateUniqueName(for: fileURL, usedLowercased: &usedNames)
                try fm.createSymbolicLink(at: stageDir.appendingPathComponent(linkName), withDestinationURL: fileURL)
            }
        } catch {
            try? fm.removeItem(at: stageDir)
            throw error
        }

        return StagedGameInput(
            inputPath: stageDir.path,
            originalBasePath: baseURL.path,
            aocDir: nil,
            ownedStagingDirs: [stageDir]
        )
    }

    private static func allocateUniqueName(for url: URL, usedLowercased: inout Set<String>) -> String {
        let baseName = url.lastPathComponent
        if usedLowercased.insert(baseName.lowercased()).inserted {
            return baseName
        }
        let stem = url.deletingPathExtension().lastPathComponent
        let ext = url.pathExtension
        var suffix = 2
        while true {
            let candidate = ext.isEmpty ? "\(stem)_\(suffix)" : "\(stem)_\(suffix).\(ext)"
            if usedLowercased.insert(candidate.lowercased()).inserted {
                return candidate
            }
            suffix += 1
        }
    }

    /// Resolves external Switch 2 DLC inputs into a single `--aoc-dir` containing top-level `.img` files.
    private static func resolveAocDir(dlcs: [URL], stagingRoot: URL?) throws -> (path: String?, owned: [URL]) {
        guard !dlcs.isEmpty else { return (nil, []) }
        let fm = FileManager.default
        if dlcs.count == 1 {
            var isDir: ObjCBool = false
            fm.fileExists(atPath: dlcs[0].path, isDirectory: &isDir)
            if isDir.boolValue {
                return (dlcs[0].path, [])
            }
        }

        // Flatten directories + individual .img files into top-level validated .img symlinks
        var imgFiles: [URL] = []
        for url in dlcs {
            var isDir: ObjCBool = false
            fm.fileExists(atPath: url.path, isDirectory: &isDir)
            if isDir.boolValue {
                let children = (try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
                let imgs = children.filter { $0.pathExtension.lowercased() == "img" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
                guard !imgs.isEmpty else {
                    throw GameInputStagingError.unsupportedDLCFormat(url.lastPathComponent)
                }
                imgFiles.append(contentsOf: imgs)
            } else if url.pathExtension.lowercased() == "img" {
                imgFiles.append(url)
            } else {
                throw GameInputStagingError.unsupportedDLCFormat(url.lastPathComponent)
            }
        }

        let root = stagingRoot ?? defaultStagingRoot()
        let aocStage = root.appendingPathComponent("aoc-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: aocStage, withIntermediateDirectories: true)

        do {
            var seenNames = Set<String>()
            for img in imgFiles {
                let lower = img.lastPathComponent.lowercased()
                guard seenNames.insert(lower).inserted else {
                    throw GameInputStagingError.duplicateDLCImage(img.lastPathComponent)
                }
                try fm.createSymbolicLink(at: aocStage.appendingPathComponent(img.lastPathComponent), withDestinationURL: img)
            }
        } catch {
            try? fm.removeItem(at: aocStage)
            throw error
        }

        return (aocStage.path, [aocStage])
    }
}
