import Foundation

/// Detailed shader & pipeline cache state for a built game, combining bundle metadata,
/// checkout `DMSH_CHAIN`, optional build-folder caches, and prewarm manifests.
public struct GameShaderStatus: Equatable, Sendable {
    public enum State: Equatable, Sendable {
        case upToDate
        case shadersOutdated(appChain: String, currentChain: String)
        case hostUpdateAvailable(commitsBehind: Int?)
        case otherBranch(commit: String)
        case unknown
    }

    public let titleID: String
    public let state: State
    public let graphicsAPI: String
    /// Actual compiled shader library count read from the app bundle (`b-<chain>.img` or folder), or `nil` if unknown.
    public let bundledShaderCount: Int?
    public let cachedMacShaderCount: Int?
    public let cachedIOSShaderCount: Int?
    public let bundleChain: String?
    public let checkoutChain: String?
    public let hasBundledPipelineArchive: Bool
    public let hasPrewarmManifest: Bool
    public let pipelineArchiveArchitectures: [String]

    public var isNVN: Bool { graphicsAPI == "NVN" }

    public var shortBadgeText: String {
        switch state {
        case .upToDate:
            if let count = bundledShaderCount, count > 0 {
                return "\(Self.formatCount(count)) shaders OK"
            }
            return "Up to date"
        case .shadersOutdated:
            return "Shaders outdated"
        case .hostUpdateAvailable(let n):
            if let n, n > 0 { return "Host update (+\(n))" }
            return "Host update"
        case .otherBranch:
            return "Custom branch"
        case .unknown:
            if let count = bundledShaderCount, count > 0 {
                return "\(Self.formatCount(count)) shaders"
            }
            return "Unknown"
        }
    }

    public static func formatCount(_ count: Int) -> String {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        return formatter.string(from: NSNumber(value: count)) ?? "\(count)"
    }
}

public enum ShaderStatusInspector {
    /// Inspects a built Mac `.app` bundle (and its optional `<titleID>_build` folder) using the
    /// actual `pack_app.py` / `shader_lib.py` layouts (`b-<chain>.img` DMROMFS1 images,
    /// `PlugIns/ShaderLibraries.bundle/Contents/Resources/msl`, `PlugIns/PipelineArchive.bundle/Contents/Resources/pso`,
    /// `msl/vk`, `msl/gl`, and `shader/cache`).
    public static func inspect(
        game: GameBundle,
        freshness: AppFreshness,
        checkout: CheckoutState,
        buildFolder: URL? = nil
    ) -> GameShaderStatus {
        let fm = FileManager.default
        let contents = game.appURL.appendingPathComponent("Contents", isDirectory: true)
        let resources = contents.appendingPathComponent("Resources", isDirectory: true)
        let dmDir = resources.appendingPathComponent("dm", isDirectory: true)

        let mslCandidates = [
            contents.appendingPathComponent("PlugIns/ShaderLibraries.bundle/Contents/Resources/msl", isDirectory: true),
            resources.appendingPathComponent("msl", isDirectory: true)
        ]

        // Detect graphics API accurately across NVN, Vulkan (msl/vk), and OpenGL (msl/gl)
        let hasVK = mslCandidates.contains { fm.fileExists(atPath: $0.appendingPathComponent("vk").path) }
            || fm.fileExists(atPath: resources.appendingPathComponent("vk").path)
        let hasGL = mslCandidates.contains { fm.fileExists(atPath: $0.appendingPathComponent("gl").path) }
            || fm.fileExists(atPath: resources.appendingPathComponent("gl").path)
        let graphicsAPI: String
        if game.supportsPrewarmManifest
            || fm.fileExists(atPath: dmDir.appendingPathComponent("shader_map.tsv").path)
            || fm.fileExists(atPath: dmDir.appendingPathComponent("c1_full.tsv").path) {
            graphicsAPI = "NVN"
        } else if hasVK {
            graphicsAPI = "Vulkan"
        } else if hasGL {
            graphicsAPI = "OpenGL"
        } else {
            graphicsAPI = game.chain != nil ? "NVN" : "Other"
        }

        // Count actual compiled shader entries (never fabricate from shader_map.tsv)
        var bundledCount: Int? = nil
        for mslRoot in mslCandidates {
            if let count = countShaderLibraries(under: mslRoot, preferChain: game.chain) {
                bundledCount = count
                break
            }
        }

        // Inspect cached shader outputs in the build folder (`shader/cache`, `shader/mac`, `shader/ios`)
        var cachedMac: Int? = nil
        var cachedIOS: Int? = nil
        if let buildFolder {
            let shaderRoot = buildFolder.appendingPathComponent("shader", isDirectory: true)
            let pref = checkout.chain ?? game.chain
            cachedMac = countShaderLibraries(under: shaderRoot.appendingPathComponent("mac", isDirectory: true), preferChain: pref)
                ?? countShaderLibraries(under: shaderRoot.appendingPathComponent("cache", isDirectory: true), preferChain: pref)
            cachedIOS = countShaderLibraries(under: shaderRoot.appendingPathComponent("ios", isDirectory: true), preferChain: pref)
        }

        // Pipeline archives inside both PipelineArchive.bundle and Resources/pso
        let psoDirs = [
            contents.appendingPathComponent("PlugIns/PipelineArchive.bundle/Contents/Resources/pso", isDirectory: true),
            resources.appendingPathComponent("pso", isDirectory: true)
        ]
        var psoArchSet = Set<String>()
        for psoDir in psoDirs {
            if let items = try? fm.contentsOfDirectory(atPath: psoDir.path) {
                for item in items where item.hasSuffix(".mtl4a") || item.hasSuffix(".metallib") {
                    psoArchSet.insert((item as NSString).deletingPathExtension)
                }
            }
        }
        let psoArchs = psoArchSet.sorted()

        let hasPrewarm = fm.fileExists(atPath: game.prewarmManifestURL.path)
            || fm.fileExists(atPath: dmDir.appendingPathComponent("pso_manifest.tsv.gz").path)

        let state: GameShaderStatus.State
        switch freshness {
        case .current:
            state = .upToDate
        case .shadersStale(let appChain, let currentChain):
            state = .shadersOutdated(appChain: appChain, currentChain: currentChain)
        case .behind(let commits):
            state = .hostUpdateAvailable(commitsBehind: commits)
        case .differentCommit:
            state = .hostUpdateAvailable(commitsBehind: nil)
        case .notInHistory(let commit):
            state = .otherBranch(commit: commit)
        case .unknown:
            state = .unknown
        }

        return GameShaderStatus(
            titleID: game.titleID,
            state: state,
            graphicsAPI: graphicsAPI,
            bundledShaderCount: bundledCount,
            cachedMacShaderCount: cachedMac,
            cachedIOSShaderCount: cachedIOS,
            bundleChain: game.chain,
            checkoutChain: checkout.chain,
            hasBundledPipelineArchive: !psoArchs.isEmpty,
            hasPrewarmManifest: hasPrewarm,
            pipelineArchiveArchitectures: psoArchs
        )
    }

    private static func countShaderLibraries(under root: URL, preferChain: String?) -> Int? {
        let fm = FileManager.default
        guard fm.fileExists(atPath: root.path) else { return nil }

        // 1. Prefer matching `b-<chain>` folder (when stamped) or `b-<chain>.img`
        if let preferChain, !preferChain.isEmpty {
            let folder = root.appendingPathComponent("b-\(preferChain)", isDirectory: true)
            let img = root.appendingPathComponent("b-\(preferChain).img")
            if fm.fileExists(atPath: folder.appendingPathComponent("inputs.tsv").path),
               let n = countMetallibs(in: folder) {
                return n
            }
            if fm.fileExists(atPath: img.path), let n = countMetallibsInDMROMFSImage(at: img) {
                return n
            }
            if fm.fileExists(atPath: folder.path), let n = countMetallibs(in: folder) {
                return n
            }
        }

        guard let children = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) else {
            return nil
        }

        // 2. Any `b-*.img` DMROMFS1 shader image
        let chainImages = children.filter { $0.lastPathComponent.hasPrefix("b-") && $0.pathExtension == "img" }
        if let bestImg = chainImages.max(by: { $0.lastPathComponent < $1.lastPathComponent }),
           let n = countMetallibsInDMROMFSImage(at: bestImg) {
            return n
        }

        // 3. Any `b-*` directory
        let chainDirs = children.filter { $0.lastPathComponent.hasPrefix("b-") && $0.pathExtension != "img" }
        if let bestDir = chainDirs.max(by: { $0.lastPathComponent < $1.lastPathComponent }),
           let n = countMetallibs(in: bestDir) {
            return n
        }

        // 4. Vulkan / OpenGL subdirectories (`msl/vk`, `msl/gl`) or flat directory
        for sub in ["vk", "gl"] {
            let subURL = root.appendingPathComponent(sub, isDirectory: true)
            if fm.fileExists(atPath: subURL.path), let n = countMetallibs(in: subURL) {
                return n
            }
        }
        return countMetallibs(in: root)
    }

    /// Reads the DMROMFS1 index table at the end of a `b-<chain>.img` file (<2 ms even for multi-GB images)
    /// and counts distinct compiled `.metallib` entries.
    public static func countMetallibsInDMROMFSImage(at imgURL: URL) -> Int? {
        guard let fh = try? FileHandle(forReadingFrom: imgURL) else { return nil }
        defer { try? fh.close() }
        guard let hdr = try? fh.read(upToCount: 32), hdr.count == 32 else { return nil }
        guard hdr.prefix(8) == Data("DMROMFS1".utf8) else { return nil }

        func readU64LE(_ data: Data, at offset: Int) -> UInt64 {
            var val: UInt64 = 0
            _ = withUnsafeMutableBytes(of: &val) { dst in
                data.copyBytes(to: dst, from: offset..<(offset + 8))
            }
            return UInt64(littleEndian: val)
        }
        func readU32LE(_ data: Data, at offset: Int) -> UInt32 {
            var val: UInt32 = 0
            _ = withUnsafeMutableBytes(of: &val) { dst in
                data.copyBytes(to: dst, from: offset..<(offset + 4))
            }
            return UInt32(littleEndian: val)
        }
        func readU16LE(_ data: Data, at offset: Int) -> UInt16 {
            var val: UInt16 = 0
            _ = withUnsafeMutableBytes(of: &val) { dst in
                data.copyBytes(to: dst, from: offset..<(offset + 2))
            }
            return UInt16(littleEndian: val)
        }

        let indexOffset = readU64LE(hdr, at: 8)
        let indexSize = readU64LE(hdr, at: 16)
        let entryCount = readU64LE(hdr, at: 24)
        guard entryCount > 0, indexSize <= 128 * 1024 * 1024, entryCount <= 2_000_000 else { return nil }

        do {
            try fh.seek(toOffset: indexOffset)
        } catch {
            return nil
        }
        guard let idxData = try? fh.read(upToCount: Int(indexSize)),
              idxData.count >= Int(entryCount) * 24 else {
            return nil
        }

        let namesBase = Int(entryCount) * 24
        let suffix = Data(".metallib".utf8)
        var count = 0
        for i in 0..<Int(entryCount) {
            let off = i * 24
            let etype = idxData[off + 22]
            guard etype == 1 else { continue } // regular file
            let nameOff = Int(readU32LE(idxData, at: off + 16))
            let nameLen = Int(readU16LE(idxData, at: off + 20))
            let start = namesBase + nameOff
            let end = start + nameLen
            guard start >= namesBase, end <= idxData.count, nameLen >= suffix.count else { continue }
            if idxData[(end - suffix.count)..<end] == suffix {
                count += 1
            }
        }
        return count
    }

    private static func countMetallibs(in dir: URL) -> Int? {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: dir.path) else { return nil }
        var count = 0
        for name in entries where name.hasSuffix(".metallib") {
            count += 1
        }
        if count > 0 { return count }
        for name in entries where name.count == 2 {
            let sub = dir.appendingPathComponent(name, isDirectory: true)
            if let subEntries = try? fm.contentsOfDirectory(atPath: sub.path) {
                count += subEntries.filter { $0.hasSuffix(".metallib") }.count
            }
        }
        return count > 0 ? count : nil
    }
}
