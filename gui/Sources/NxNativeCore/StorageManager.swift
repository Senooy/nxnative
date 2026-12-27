import Foundation

public struct VolumeStorageInfo: Identifiable, Equatable, Sendable {
    public let id: String
    public let volumeURL: URL
    public let name: String
    public let totalBytes: Int64
    public let availableBytes: Int64
    public let nxnativeBytes: Int64

    public var usedBytes: Int64 { max(0, totalBytes - availableBytes) }
    public var usedFraction: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(usedBytes) / Double(totalBytes)))
    }
    public var nxnativeFraction: Double {
        guard totalBytes > 0 else { return 0 }
        return min(1.0, max(0.0, Double(nxnativeBytes) / Double(totalBytes)))
    }
}

public struct GameBuildWorkspaceStorage: Identifiable, Equatable, Sendable {
    public let id: String          // canonical path
    public let folderURL: URL
    public let folderIdentity: BuildFolderIdentity
    public let derivedDataIdentity: BuildFolderIdentity?
    public let shaderCacheBytes: Int64
    public let extractBytes: Int64
    public let xcodeDerivedDataBytes: Int64
    public let otherBuildBytes: Int64
    public let hasXcodeProject: Bool
    public let isAuthorized: Bool
    public let canCleanBuildFolder: Bool

    public var totalBytes: Int64 {
        shaderCacheBytes + extractBytes + xcodeDerivedDataBytes + otherBuildBytes
    }

    public var reclaimableBytes: Int64 {
        guard isAuthorized else { return 0 }
        if canCleanBuildFolder { return totalBytes }
        return derivedDataIdentity != nil ? xcodeDerivedDataBytes : 0
    }
}

public struct GameStorageBreakdown: Identifiable, Equatable, Sendable {
    public let id: String          // titleID uppercase
    public let titleID: String
    public let name: String
    public let appURL: URL?
    public let appURLs: [URL]
    public let buildFolderURL: URL?
    public let workspaces: [GameBuildWorkspaceStorage]
    public let appSizeBytes: Int64
    public let shaderCacheBytes: Int64
    public let extractBytes: Int64
    public let xcodeDerivedDataBytes: Int64
    public let otherBuildBytes: Int64
    public let saveDataBytes: Int64
    public let canCleanBuildFolder: Bool
    public let hasXcodeProject: Bool
    public let reclaimableBytes: Int64

    public var totalBuildFolderBytes: Int64 {
        shaderCacheBytes + extractBytes + xcodeDerivedDataBytes + otherBuildBytes
    }

    public var totalBytes: Int64 {
        appSizeBytes + totalBuildFolderBytes + saveDataBytes
    }
}

public struct StorageSummary: Equatable, Sendable {
    public let volumes: [VolumeStorageInfo]
    public let games: [GameStorageBreakdown]
    public let scannedAt: Date

    public var totalAppBytes: Int64 { games.reduce(0) { $0 + $1.appSizeBytes } }
    public var totalBuildBytes: Int64 { games.reduce(0) { $0 + $1.totalBuildFolderBytes } }
    public var totalShaderCacheBytes: Int64 { games.reduce(0) { $0 + $1.shaderCacheBytes } }
    public var totalSaveBytes: Int64 { games.reduce(0) { $0 + $1.saveDataBytes } }
    public var totalReclaimableBytes: Int64 { games.reduce(0) { $0 + $1.reclaimableBytes } }
    public var grandTotalBytes: Int64 { totalAppBytes + totalBuildBytes + totalSaveBytes }

    public init(volumes: [VolumeStorageInfo] = [], games: [GameStorageBreakdown] = [], scannedAt: Date = Date()) {
        self.volumes = volumes
        self.games = games
        self.scannedAt = scannedAt
    }
}

public enum StorageCleanupError: LocalizedError, Sendable {
    case symlinkRejected(String)
    case identityChanged(String)
    case unauthorizedPath(String)

    public var errorDescription: String? {
        switch self {
        case .symlinkRejected(let path):
            return "Refused to delete through a symbolic link: \(path)"
        case .identityChanged(let path):
            return "Directory at \(path) changed before cleanup; aborted safely."
        case .unauthorizedPath(let path):
            return "Build folder \(path) is not an authorized nxnative workspace."
        }
    }
}

/// Scans disk usage across built games, build/shader folders, Xcode derived data, and protected save directories.
public enum StorageManager {
    public static func isBuildOrIOSBuildFolderName(_ name: String) -> Bool {
        if BuildFolderCleaner.isBuildFolderName(name) { return true }
        // `<16-hex>_ios_build`
        guard name.count == 26, name.hasSuffix("_ios_build") else { return false }
        let hex = name.prefix(16)
        return hex.unicodeScalars.allSatisfy {
            ("0"..."9").contains($0) || ("a"..."f").contains($0) || ("A"..."F").contains($0)
        }
    }

    public static func scan(
        games: [GameBundle],
        buildFoldersByTitleID: [String: URL],
        extraBuildRoots: [URL] = [],
        savedConfigsByTitleID: [String: BuildJobConfig] = [:],
        authorizedCleanableFolders: Set<String> = [],
        isCancelled: @Sendable () -> Bool = { false }
    ) -> StorageSummary {
        let multi = buildFoldersByTitleID.mapValues { [$0] }
        return scanMulti(
            games: games,
            authorizedWorkspacesByTitleID: multi,
            extraBuildRoots: extraBuildRoots,
            savedConfigsByTitleID: savedConfigsByTitleID,
            authorizedCleanableFolders: authorizedCleanableFolders,
            isCancelled: isCancelled
        )
    }

    public static func scanMulti(
        games: [GameBundle],
        authorizedWorkspacesByTitleID: [String: [URL]],
        extraBuildRoots: [URL] = [],
        savedConfigsByTitleID: [String: BuildJobConfig] = [:],
        authorizedCleanableFolders: Set<String> = [],
        isCancelled: @Sendable () -> Bool = { false }
    ) -> StorageSummary {
        let fm = FileManager.default

        // Track authorized vs discovered build folders per title, keyed by real directory identity (rejecting symlinks).
        var workspaceEntriesByTID: [String: [(url: URL, identity: BuildFolderIdentity, authorized: Bool)]] = [:]
        var seenIdentitiesByTID: [String: Set<BuildFolderIdentity>] = [:]

        func registerWorkspace(_ rawURL: URL, titleID: String, authorized: Bool) {
            let tid = titleID.uppercased()
            // BuildFolderIdentity.capture rejects symlinks and non-directories via lstat.
            guard let id = BuildFolderIdentity.capture(at: rawURL) else { return }
            if seenIdentitiesByTID[tid, default: []].insert(id).inserted {
                workspaceEntriesByTID[tid, default: []].append((rawURL.standardizedFileURL, id, authorized))
            } else if authorized {
                // Upgrade existing entry to authorized if matched by an authoritative record
                if let idx = workspaceEntriesByTID[tid]?.firstIndex(where: { $0.identity == id }) {
                    workspaceEntriesByTID[tid]?[idx].authorized = true
                }
            }
        }

        for (tid, urls) in authorizedWorkspacesByTitleID {
            for url in urls {
                registerWorkspace(url, titleID: tid, authorized: true)
            }
        }

        // Discover any real (non-symlink) `<16-hex>_build` or `<16-hex>_ios_build` folders under configured build roots
        for root in extraBuildRoots {
            if isCancelled() { return StorageSummary() }
            guard let children = try? fm.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for child in children where isBuildOrIOSBuildFolderName(child.lastPathComponent) {
                let vals = try? child.resourceValues(forKeys: [.isSymbolicLinkKey])
                if vals?.isSymbolicLink == true { continue }
                let tid = String(child.lastPathComponent.prefix(16)).uppercased()
                registerWorkspace(child, titleID: tid, authorized: false)
            }
        }

        // Group all distinct Mac app copies per title ID
        var gamesByTID: [String: [GameBundle]] = [:]
        for g in games {
            let tid = g.titleID.uppercased()
            gamesByTID[tid, default: []].append(g)
        }

        let allTIDs = Set(gamesByTID.keys).union(workspaceEntriesByTID.keys)
        var breakdowns: [GameStorageBreakdown] = []
        var nxBytesByVolume: [URL: Int64] = [:]

        for tid in allTIDs {
            if isCancelled() { return StorageSummary() }
            let titleGames = gamesByTID[tid] ?? []
            let primaryGame = titleGames.first
            var appBytes: Int64 = 0
            for g in titleGames {
                let sz = allocatedSize(of: g.appURL, isCancelled: isCancelled)
                appBytes += sz
                if let vol = volumeRoot(for: g.appURL) {
                    nxBytesByVolume[vol, default: 0] += sz
                }
            }

            var workspaces: [GameBuildWorkspaceStorage] = []
            for entry in workspaceEntriesByTID[tid] ?? [] {
                if isCancelled() { return StorageSummary() }
                let buildURL = entry.url
                let hasXcode = fm.fileExists(atPath: buildURL.appendingPathComponent("xcode/DmIOS.xcodeproj").path)
                let canon = buildURL.resolvingSymlinksInPath().standardizedFileURL.path
                let isCleanTarget = authorizedCleanableFolders.isEmpty
                    ? (entry.authorized && BuildFolderCleaner.isCleanable(buildURL, savedConfig: savedConfigsByTitleID[tid]))
                    : (authorizedCleanableFolders.contains(canon) && BuildFolderCleaner.isCleanable(buildURL, savedConfig: savedConfigsByTitleID[tid]))

                var shaderBytes: Int64 = 0
                var extractBytes: Int64 = 0
                var derivedBytes: Int64 = 0
                var otherBuildBytes: Int64 = 0
                var derivedIdentity: BuildFolderIdentity?

                if let children = try? fm.contentsOfDirectory(at: buildURL, includingPropertiesForKeys: [.isSymbolicLinkKey]) {
                    for child in children {
                        if isCancelled() { return StorageSummary() }
                        let cVals = try? child.resourceValues(forKeys: [.isSymbolicLinkKey])
                        if cVals?.isSymbolicLink == true { continue }
                        let name = child.lastPathComponent
                        let sz = allocatedSize(of: child, isCancelled: isCancelled)
                        switch name {
                        case "shader":
                            shaderBytes += sz
                        case "extract":
                            extractBytes += sz
                        case "xcode-derived-data":
                            derivedBytes += sz
                            derivedIdentity = BuildFolderIdentity.capture(at: child)
                        default:
                            otherBuildBytes += sz
                        }
                    }
                }

                let ws = GameBuildWorkspaceStorage(
                    id: canon,
                    folderURL: buildURL,
                    folderIdentity: entry.identity,
                    derivedDataIdentity: derivedIdentity,
                    shaderCacheBytes: shaderBytes,
                    extractBytes: extractBytes,
                    xcodeDerivedDataBytes: derivedBytes,
                    otherBuildBytes: otherBuildBytes,
                    hasXcodeProject: hasXcode,
                    isAuthorized: entry.authorized,
                    canCleanBuildFolder: isCleanTarget
                )
                workspaces.append(ws)

                if let vol = volumeRoot(for: buildURL) {
                    nxBytesByVolume[vol, default: 0] += ws.totalBytes
                }
            }

            let appSupport = fm.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/nxnative/\(tid)", isDirectory: true)
            let saveBytes = saveSize(in: appSupport, isCancelled: isCancelled)
            if saveBytes > 0, let vol = volumeRoot(for: appSupport) {
                nxBytesByVolume[vol, default: 0] += saveBytes
            }

            let displayName = primaryGame?.name
                ?? savedConfigsByTitleID[tid]?.appName.nilIfEmpty
                ?? tid

            let shaderSum = workspaces.reduce(0) { $0 + $1.shaderCacheBytes }
            let extractSum = workspaces.reduce(0) { $0 + $1.extractBytes }
            let derivedSum = workspaces.reduce(0) { $0 + $1.xcodeDerivedDataBytes }
            let otherSum = workspaces.reduce(0) { $0 + $1.otherBuildBytes }
            let reclaimSum = workspaces.reduce(0) { $0 + $1.reclaimableBytes }

            breakdowns.append(GameStorageBreakdown(
                id: tid,
                titleID: tid,
                name: displayName,
                appURL: primaryGame?.appURL,
                appURLs: titleGames.map(\.appURL),
                buildFolderURL: workspaces.first?.folderURL,
                workspaces: workspaces,
                appSizeBytes: appBytes,
                shaderCacheBytes: shaderSum,
                extractBytes: extractSum,
                xcodeDerivedDataBytes: derivedSum,
                otherBuildBytes: otherSum,
                saveDataBytes: saveBytes,
                canCleanBuildFolder: workspaces.contains(where: \.canCleanBuildFolder),
                hasXcodeProject: workspaces.contains(where: \.hasXcodeProject),
                reclaimableBytes: reclaimSum
            ))
        }

        let homeVol = volumeRoot(for: fm.homeDirectoryForCurrentUser) ?? URL(fileURLWithPath: "/")
        if nxBytesByVolume[homeVol] == nil {
            nxBytesByVolume[homeVol] = 0
        }
        for root in extraBuildRoots {
            if let vol = volumeRoot(for: root), nxBytesByVolume[vol] == nil {
                nxBytesByVolume[vol] = 0
            }
        }

        let volumes: [VolumeStorageInfo] = nxBytesByVolume.keys.sorted { $0.path < $1.path }.compactMap { vol in
            guard let vals = try? vol.resourceValues(forKeys: [
                .volumeNameKey,
                .volumeTotalCapacityKey,
                .volumeAvailableCapacityForImportantUsageKey,
                .volumeAvailableCapacityKey
            ]) else { return nil }
            let name = vals.volumeName ?? vol.lastPathComponent
            let total = Int64(vals.volumeTotalCapacity ?? 0)
            let avail = vals.volumeAvailableCapacityForImportantUsage ?? Int64(vals.volumeAvailableCapacity ?? 0)
            return VolumeStorageInfo(
                id: vol.path,
                volumeURL: vol,
                name: name.isEmpty ? "Macintosh HD" : name,
                totalBytes: total,
                availableBytes: avail,
                nxnativeBytes: nxBytesByVolume[vol] ?? 0
            )
        }

        breakdowns.sort { $0.totalBytes > $1.totalBytes }
        return StorageSummary(volumes: volumes, games: breakdowns, scannedAt: Date())
    }

    /// Safely deletes only a real (non-symlink) `xcode-derived-data/` inside a verified real (non-symlink)
    /// build folder, revalidating both filesystem identities before removal.
    @discardableResult
    public static func cleanXcodeDerivedData(
        in buildFolder: URL,
        expectedBuildIdentity: BuildFolderIdentity? = nil,
        expectedDerivedIdentity: BuildFolderIdentity? = nil
    ) throws -> Int64 {
        guard let liveBuildIdentity = BuildFolderIdentity.capture(at: buildFolder) else {
            throw StorageCleanupError.symlinkRejected(buildFolder.path)
        }
        if let expectedBuildIdentity, liveBuildIdentity != expectedBuildIdentity {
            throw StorageCleanupError.identityChanged(buildFolder.path)
        }
        guard isBuildOrIOSBuildFolderName(buildFolder.lastPathComponent) else {
            throw StorageCleanupError.unauthorizedPath(buildFolder.path)
        }
        let derived = buildFolder.appendingPathComponent("xcode-derived-data", isDirectory: true)
        var lstatCheck = stat()
        guard lstat(derived.path, &lstatCheck) == 0 else { return 0 }
        guard let liveDerivedIdentity = BuildFolderIdentity.capture(at: derived) else {
            throw StorageCleanupError.symlinkRejected(derived.path)
        }
        if let expectedDerivedIdentity, liveDerivedIdentity != expectedDerivedIdentity {
            throw StorageCleanupError.identityChanged(derived.path)
        }
        let freed = allocatedSize(of: derived)
        try FileManager.default.removeItem(at: derived)
        return freed
    }

    /// Computes estimated allocated disk size on APFS, skipping symlinks and stopping promptly when cancelled.
    public static func allocatedSize(of url: URL, isCancelled: @Sendable () -> Bool = { false }) -> Int64 {
        if isCancelled() { return 0 }
        let fm = FileManager.default
        var st = stat()
        guard lstat(url.path, &st) == 0 else { return 0 }
        if (st.st_mode & S_IFMT) == S_IFLNK { return 0 }
        if (st.st_mode & S_IFMT) != S_IFDIR {
            let vals = try? url.resourceValues(forKeys: [.totalFileAllocatedSizeKey, .fileAllocatedSizeKey, .fileSizeKey])
            return Int64(vals?.totalFileAllocatedSize ?? vals?.fileAllocatedSize ?? vals?.fileSize ?? 0)
        }
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey, .totalFileAllocatedSizeKey, .fileSizeKey],
            options: []
        ) else { return 0 }

        var total: Int64 = 0
        var seenInodes = Set<UInt64>()
        for case let fileURL as URL in enumerator {
            if isCancelled() { return 0 }
            guard let vals = try? fileURL.resourceValues(forKeys: [
                .isRegularFileKey,
                .isSymbolicLinkKey,
                .totalFileAllocatedSizeKey,
                .fileSizeKey,
                .fileResourceIdentifierKey
            ]) else { continue }
            if vals.isSymbolicLink == true { continue }
            if vals.isRegularFile == true {
                var fst = stat()
                if lstat(fileURL.path, &fst) == 0 {
                    if fst.st_nlink > 1 && !seenInodes.insert(fst.st_ino).inserted {
                        continue
                    }
                }
                total += Int64(vals.totalFileAllocatedSize ?? vals.fileSize ?? 0)
            }
        }
        return total
    }

    private static func saveSize(in appSupport: URL, isCancelled: @Sendable () -> Bool) -> Int64 {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: appSupport, includingPropertiesForKeys: nil) else { return 0 }
        var total: Int64 = 0
        for entry in entries {
            if isCancelled() { return 0 }
            let name = entry.lastPathComponent
            if name == "save"
                || name.hasPrefix("save_")
                || name.hasPrefix("save.")
                || name == "save-backups"
                || name.hasPrefix("save-backup-") {
                total += allocatedSize(of: entry, isCancelled: isCancelled)
            }
        }
        return total
    }

    private static func volumeRoot(for url: URL) -> URL? {
        var cursor = url
        let fm = FileManager.default
        while !fm.fileExists(atPath: cursor.path) && cursor.path != "/" {
            cursor = cursor.deletingLastPathComponent()
        }
        return (try? cursor.resourceValues(forKeys: [.volumeURLKey]))?.volume
    }
}

private extension String {
    var nilIfEmpty: String? {
        let t = trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : t
    }
}
