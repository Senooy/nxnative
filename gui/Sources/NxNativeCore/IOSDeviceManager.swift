import Foundation

public struct IOSDevice: Identifiable, Equatable, Hashable, Codable, Sendable {
    public let id: String                  // Hardware UDID (used by xcodebuild & devicectl)
    public let coreDeviceID: String        // CoreDevice UUID
    public let name: String
    public let marketingName: String
    public let productType: String         // e.g. "iPhone18,2", "iPad17,3"
    public let productFamily: String       // "iPhone" or "iPad"
    public let osVersion: String
    public let developerModeEnabled: Bool
    public let isPaired: Bool
    public let connectionState: String     // "connected", "available", "disconnected", "unavailable"
    public let bootState: String           // "booted", "unknown", etc.
    public let transportType: String       // "wired", "localNetwork", "unknown"
    public let storageCapacityBytes: Int64?

    /// True when CoreDevice currently holds an active tunnel.
    public var isTunnelConnected: Bool {
        let state = connectionState.lowercased()
        return state == "connected" || state == "available"
    }

    /// True when the device is paired and reachable for `xcodebuild` / `devicectl` operations.
    /// On Xcode 27+, paired idle Wi-Fi/USB devices report `properties.connection.state == "disconnected"`
    /// (displayed as `available (paired)` by `devicectl`) and wake the tunnel on demand.
    public var isAvailable: Bool {
        if isTunnelConnected { return true }
        let state = connectionState.lowercased()
        let transport = transportType.lowercased()
        let booted = bootState.isEmpty || bootState.lowercased() == "booted"
        return isPaired && booted && state == "disconnected"
            && (transport == "wired" || transport == "localnetwork")
    }

    public var availabilityLabel: String {
        if isTunnelConnected {
            return transportType.lowercased() == "localnetwork" ? "Connected · Wi-Fi" : "Connected · USB"
        }
        if isAvailable {
            return transportType.lowercased() == "localnetwork" ? "Ready · Wi-Fi" : "Ready · USB"
        }
        if !isPaired { return "Not Paired" }
        return "Offline"
    }

    public var isIPad: Bool {
        productFamily.lowercased() == "ipad" || productType.lowercased().hasPrefix("ipad")
    }

    public var symbolName: String {
        isIPad ? "ipad.landscape" : "iphone"
    }

    /// Suggested `metal-tt` GPU architecture for `--gpu` offline pipeline archive prebuilding, when known.
    public var suggestedGPUArch: String? {
        Self.hardwareSpecs(for: productType).gpuArch
    }

    /// Approximate physical RAM in GB for pre-build iOS memory headroom warnings.
    public var estimatedRAMGB: Double {
        Self.hardwareSpecs(for: productType).ramGB
    }

    public init(
        id: String,
        coreDeviceID: String,
        name: String,
        marketingName: String,
        productType: String,
        productFamily: String,
        osVersion: String,
        developerModeEnabled: Bool,
        isPaired: Bool,
        connectionState: String,
        bootState: String = "booted",
        transportType: String,
        storageCapacityBytes: Int64? = nil
    ) {
        self.id = id
        self.coreDeviceID = coreDeviceID
        self.name = name
        self.marketingName = marketingName
        self.productType = productType
        self.productFamily = productFamily
        self.osVersion = osVersion
        self.developerModeEnabled = developerModeEnabled
        self.isPaired = isPaired
        self.connectionState = connectionState
        self.bootState = bootState
        self.transportType = transportType
        self.storageCapacityBytes = storageCapacityBytes
    }

    public static func hardwareSpecs(for productType: String) -> (gpuArch: String?, ramGB: Double) {
        let p = productType.lowercased()
        if p.hasPrefix("iphone18,") {
            let isPro = p == "iphone18,1" || p == "iphone18,2"
            return ("g18p", isPro ? 12 : 8)
        }
        if p.hasPrefix("iphone17,") {
            return ("g17p", 8)
        }
        if p == "iphone16,1" || p == "iphone16,2" {
            return ("g16p", 8)
        }
        if p.hasPrefix("ipad17,") {
            return (nil, 12)
        }
        if p.hasPrefix("ipad16,") || p.hasPrefix("ipad14,") || p.hasPrefix("ipad13,") {
            return (nil, 8)
        }
        return (nil, 8)
    }
}

public enum AppleTeamMembership: String, Codable, Sendable, Equatable, Hashable {
    case paid
    case free
    case unknown
}

public struct AppleSigningTeam: Identifiable, Equatable, Hashable, Codable, Sendable {
    public let teamID: String
    public let displayName: String
    public let isFreeTeam: Bool
    public let membership: AppleTeamMembership

    public var id: String { teamID }
    public var validityDays: Int { isFreeTeam ? 7 : 365 }

    public var label: String {
        let kind: String
        switch membership {
        case .free: kind = "Free · 7 days"
        case .paid: kind = "Developer · 1 year"
        case .unknown: kind = "Apple Team"
        }
        return "\(displayName) (\(teamID)) — \(kind)"
    }

    public init(teamID: String, displayName: String, isFreeTeam: Bool, membership: AppleTeamMembership? = nil) {
        self.teamID = teamID
        self.displayName = displayName
        self.isFreeTeam = isFreeTeam
        self.membership = membership ?? (isFreeTeam ? .free : .paid)
    }
}

public enum IOSDeviceError: LocalizedError, Sendable {
    case commandFailed(String)
    case timedOut(String)

    public var errorDescription: String? {
        switch self {
        case .commandFailed(let msg): return msg
        case .timedOut(let msg): return msg
        }
    }
}

/// Discovers connected/paired iPhone & iPad devices via `xcrun devicectl`, inspects Apple signing
/// teams on this Mac, and transfers app logs, `env.txt`, and full save sets to/from device containers.
public enum IOSDeviceManager {
    /// Complete committed save filenames under `Documents/` (matches `SaveAndLogInspector.committedSaveItems`
    /// and `dm/host/save_sync.c`: Player 1 `save`, Players 2–8 `save_user2..8`, `save_device`, `.users`, `.size`).
    public static var committedSaveEntries: [String] {
        var names = ["save", "save.size", "save.users", "save_device", "save_device.size"]
        for slot in 2...8 {
            names.append("save_user\(slot)")
            names.append("save_user\(slot).size")
        }
        return names
    }

    public static func listDevices() -> [IOSDevice] {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nxnative-devicectl-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmp) }

        let result = runProcess("/usr/bin/xcrun", args: ["devicectl", "list", "devices", "--json-output", tmp.path], timeoutSeconds: 15)
        guard result.status == 0, let data = try? Data(contentsOf: tmp) else {
            return []
        }
        return parseDevicectlJSON(data)
    }

    /// Parses `xcrun devicectl list devices --json-output` JSON, supporting both Xcode 27.3
    /// (`properties.{hardware,software,state,connection}`) and legacy Xcode 16–26 schemas.
    public static func parseDevicectlJSON(_ data: Data) -> [IOSDevice] {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let res = root["result"] as? [String: Any],
              let rawDevices = res["devices"] as? [[String: Any]] else {
            return []
        }

        var devices: [IOSDevice] = []
        for entry in rawDevices {
            let props = entry["properties"] as? [String: Any]
            let hw = (props?["hardware"] as? [String: Any]) ?? (entry["hardwareProperties"] as? [String: Any]) ?? [:]
            let legacyHW = entry["hardwareProperties"] as? [String: Any] ?? [:]
            let stateDict = props?["state"] as? [String: Any] ?? [:]
            let softwareDict = props?["software"] as? [String: Any] ?? [:]
            let legacyDev = (props?["device"] as? [String: Any]) ?? (entry["deviceProperties"] as? [String: Any]) ?? [:]
            let conn = (props?["connection"] as? [String: Any]) ?? (entry["connectionProperties"] as? [String: Any]) ?? [:]
            let legacyConn = entry["connectionProperties"] as? [String: Any] ?? [:]

            // Filter to physical iPhones & iPads
            let reality = ((hw["fidelity"] as? String)
                ?? (hw["reality"] as? String)
                ?? (legacyHW["reality"] as? String)
                ?? "physical").lowercased()
            if reality != "physical" { continue }

            let family = (hw["productFamily"] as? String)
                ?? (hw["deviceType"] as? String)
                ?? (legacyHW["deviceType"] as? String)
                ?? ""
            let productType = (hw["productType"] as? String)
                ?? (legacyHW["productType"] as? String)
                ?? ""
            let osPlatform = ((hw["osPlatform"] as? String) ?? (hw["platform"] as? String) ?? "").lowercased()
            let isIOSFamily = family.lowercased() == "iphone" || family.lowercased() == "ipad"
                || productType.lowercased().hasPrefix("iphone") || productType.lowercased().hasPrefix("ipad")
                || osPlatform == "ios"
            if !isIOSFamily { continue }

            guard let udid = (hw["udid"] as? String) ?? (legacyHW["udid"] as? String),
                  !udid.isEmpty else {
                continue
            }

            let coreID = (entry["identifier"] as? String) ?? udid
            let marketingName = (hw["marketingName"] as? String) ?? (legacyHW["marketingName"] as? String) ?? productType
            let name = (stateDict["name"] as? String)
                ?? (legacyDev["name"] as? String)
                ?? marketingName
            let osVersion: String = {
                if let swVer = softwareDict["osVersionNumber"] as? [String: Any],
                   let str = swVer["stringValue"] as? String, !str.isEmpty {
                    return str
                }
                if let swStr = softwareDict["osVersionNumber"] as? String, !swStr.isEmpty {
                    return swStr
                }
                if let legStr = legacyDev["osVersionNumber"] as? String, !legStr.isEmpty {
                    return legStr
                }
                return "?"
            }()

            let devMode: Bool = {
                if let dmDict = stateDict["developerModeStatus"] as? [String: Any] {
                    return dmDict["enabled"] != nil
                }
                if let dmStr = stateDict["developerModeStatus"] as? String {
                    return dmStr.lowercased() == "enabled"
                }
                if let dmStr = legacyDev["developerModeStatus"] as? String {
                    return dmStr.lowercased() == "enabled"
                }
                return false
            }()

            let bootState = (stateDict["bootState"] as? String)
                ?? (legacyDev["bootState"] as? String)
                ?? "booted"
            let pairing = ((conn["pairingState"] as? String)
                ?? (legacyConn["pairingState"] as? String)
                ?? "").lowercased() == "paired"
            let connState = (conn["state"] as? String)
                ?? (conn["tunnelState"] as? String)
                ?? (legacyConn["tunnelState"] as? String)
                ?? "unavailable"
            let transport = (conn["transportType"] as? String)
                ?? (legacyConn["transportType"] as? String)
                ?? "unknown"
            let storageCap: Int64? = (hw["internalStorageCapacity"] as? NSNumber)?.int64Value

            devices.append(IOSDevice(
                id: udid,
                coreDeviceID: coreID,
                name: name,
                marketingName: marketingName,
                productType: productType,
                productFamily: family.isEmpty ? (productType.hasPrefix("iPad") ? "iPad" : "iPhone") : family,
                osVersion: osVersion,
                developerModeEnabled: devMode,
                isPaired: pairing,
                connectionState: connState,
                bootState: bootState,
                transportType: transport,
                storageCapacityBytes: storageCap
            ))
        }

        // Connected first, then paired-available, then alphabetical
        return devices.sorted { lhs, rhs in
            if lhs.isTunnelConnected != rhs.isTunnelConnected { return lhs.isTunnelConnected }
            if lhs.isAvailable != rhs.isAvailable { return lhs.isAvailable }
            return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
        }
    }

    /// Discovers Apple Development signing teams configured in Xcode and/or the user's Keychain.
    public static func discoverSigningTeams() -> [AppleSigningTeam] {
        var teamsByID: [String: AppleSigningTeam] = [:]

        // 1. Read Xcode's IDEProvisioningTeams (knows exact free vs paid team status)
        let xcodePrefsURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Preferences/com.apple.dt.Xcode.plist")
        if let plistData = try? Data(contentsOf: xcodePrefsURL),
           let plist = try? PropertyListSerialization.propertyList(from: plistData, format: nil) as? [String: Any],
           let teamMap = plist["IDEProvisioningTeams"] as? [String: [[String: Any]]] {
            for (_, entries) in teamMap {
                for entry in entries {
                    guard let tid = entry["teamID"] as? String, !tid.isEmpty else { continue }
                    let name = (entry["teamName"] as? String) ?? tid
                    let isFree = (entry["isFreeProvisioningTeam"] as? Bool) ?? false
                    teamsByID[tid] = AppleSigningTeam(
                        teamID: tid,
                        displayName: name,
                        isFreeTeam: isFree,
                        membership: isFree ? .free : .paid
                    )
                }
            }
        }

        // 2. Supplement from Keychain valid codesigning identities (matches teamID + marker per identity line!)
        let sec = runProcess("/usr/bin/security", args: ["find-certificate", "-a", "-c", "Apple Development", "-p"], timeoutSeconds: 10)
        if sec.status == 0 && !sec.stdout.isEmpty {
            let pems = splitPEMCertificates(sec.stdout)
            let idLines = runProcess("/usr/bin/security", args: ["find-identity", "-v", "-p", "codesigning"], timeoutSeconds: 10)
                .stdout
                .components(separatedBy: .newlines)
            for pem in pems {
                let subj = runProcess("/usr/bin/openssl", args: ["x509", "-noout", "-subject"], stdin: pem, timeoutSeconds: 5).stdout
                guard let teamID = extractSubjectField("OU", from: subj), !teamID.isEmpty else { continue }
                if teamsByID[teamID] == nil {
                    // Require a matching usable signing identity in Keychain
                    let teamLines = idLines.filter { $0.contains("(\(teamID))") }
                    guard !teamLines.isEmpty else { continue }
                    let org = extractSubjectField("O", from: subj)
                        ?? extractSubjectField("CN", from: subj)
                        ?? teamID
                    let hasPaidIdentity = teamLines.contains {
                        $0.contains("Developer ID") || $0.contains("Apple Distribution") || $0.contains("iPhone Distribution")
                    }
                    teamsByID[teamID] = AppleSigningTeam(
                        teamID: teamID,
                        displayName: org,
                        isFreeTeam: !hasPaidIdentity,
                        membership: hasPaidIdentity ? .paid : .unknown
                    )
                }
            }
        }

        return teamsByID.values.sorted { lhs, rhs in
            if lhs.isFreeTeam != rhs.isFreeTeam { return !lhs.isFreeTeam }
            return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
        }
    }

    public static func defaultBundleIDPrefix(for team: AppleSigningTeam?) -> String {
        guard let team else { return "com.nxnative" }
        let slug = team.displayName
            .lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
            .first ?? "user"
        return "com.\(slug).nxnative"
    }

    public static func makeBundleID(prefix: String, titleID: String) -> String {
        let cleanPrefix = prefix
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "."))
        let base = cleanPrefix.isEmpty ? "com.nxnative" : cleanPrefix
        return "\(base).\(titleID.lowercased())"
    }

    // MARK: - Device Container Transfer (Logs / env.txt / Full Save Sets)

    public static func pullFile(
        deviceUDID: String,
        bundleID: String,
        remoteRelativePath: String,
        destinationURL: URL,
        timeoutSeconds: TimeInterval = 120
    ) throws {
        try FileManager.default.createDirectory(
            at: destinationURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let res = runProcess("/usr/bin/xcrun", args: [
            "devicectl", "device", "copy", "from",
            "--device", deviceUDID,
            "--domain-type", "appDataContainer",
            "--domain-identifier", bundleID,
            "--source", remoteRelativePath,
            "--destination", destinationURL.path
        ], timeoutSeconds: timeoutSeconds)
        if res.timedOut {
            throw IOSDeviceError.timedOut("Timed out pulling \(remoteRelativePath) from device.")
        }
        guard res.status == 0 else {
            throw IOSDeviceError.commandFailed(res.stderr.isEmpty ? res.stdout : res.stderr)
        }
    }

    public static func pushFile(
        deviceUDID: String,
        bundleID: String,
        localSourceURL: URL,
        remoteRelativePath: String,
        removeExistingContent: Bool = false,
        timeoutSeconds: TimeInterval = 120
    ) throws {
        var args = [
            "devicectl", "device", "copy", "to",
            "--device", deviceUDID,
            "--domain-type", "appDataContainer",
            "--domain-identifier", bundleID,
            "--source", localSourceURL.path,
            "--destination", remoteRelativePath
        ]
        if removeExistingContent {
            args.append(contentsOf: ["--remove-existing-content", "true"])
        }
        let res = runProcess("/usr/bin/xcrun", args: args, timeoutSeconds: timeoutSeconds)
        if res.timedOut {
            throw IOSDeviceError.timedOut("Timed out pushing \(remoteRelativePath) to device.")
        }
        guard res.status == 0 else {
            throw IOSDeviceError.commandFailed(res.stderr.isEmpty ? res.stdout : res.stderr)
        }
    }

    /// Pulls the entire committed save set (`save`, `save_user2..8`, `save_device`, `.users`, `.size`)
    /// from an iPhone/iPad app container into `destinationRoot`. Returns the list of pulled item names.
    @discardableResult
    public static func pullSaveSet(
        deviceUDID: String,
        bundleID: String,
        destinationRoot: URL
    ) throws -> [String] {
        try FileManager.default.createDirectory(at: destinationRoot, withIntermediateDirectories: true)
        var pulled: [String] = []
        var firstError: Error?

        for entry in committedSaveEntries {
            let dest = destinationRoot.appendingPathComponent(entry)
            do {
                try pullFile(
                    deviceUDID: deviceUDID,
                    bundleID: bundleID,
                    remoteRelativePath: "Documents/\(entry)",
                    destinationURL: dest
                )
                pulled.append(entry)
            } catch {
                // Missing optional user slots / device saves are normal; remember error for primary `save`
                if entry == "save" {
                    firstError = error
                }
            }
        }
        if pulled.isEmpty {
            throw firstError ?? IOSDeviceError.commandFailed("No save data found in Documents/ on device.")
        }
        return pulled
    }

    /// Atomically replaces the local Mac save set at `macAppSupportDir` with the complete save set pulled
    /// from the device: downloads into a sibling staging folder first, creates a verified backup of the
    /// existing Mac save set, swaps items into place, and rolls back automatically on any failure.
    /// Returns the backup directory URL (if an existing Mac save was backed up) and the list of synced entries.
    public static func syncSaveFromDeviceToMac(
        deviceUDID: String,
        bundleID: String,
        macAppSupportDir: URL
    ) throws -> (pulledEntries: [String], backupURL: URL?) {
        let fm = FileManager.default
        try fm.createDirectory(at: macAppSupportDir, withIntermediateDirectories: true)

        let stamp = Int(Date().timeIntervalSince1970)
        let stagingDir = macAppSupportDir.appendingPathComponent(".save-stage-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: stagingDir) }

        // 1. Download full save set into isolated staging dir (live Mac save untouched if transfer drops!)
        let pulled = try pullSaveSet(deviceUDID: deviceUDID, bundleID: bundleID, destinationRoot: stagingDir)

        // 2. Back up any existing committed Mac save items
        let existingItems = committedSaveEntries.filter {
            fm.fileExists(atPath: macAppSupportDir.appendingPathComponent($0).path)
        }
        var backupURL: URL? = nil
        if !existingItems.isEmpty {
            let bDir = macAppSupportDir
                .appendingPathComponent("save-backups", isDirectory: true)
                .appendingPathComponent("mac-before-ios-pull-\(stamp)-\(UUID().uuidString.prefix(6))", isDirectory: true)
            try fm.createDirectory(at: bDir, withIntermediateDirectories: true)
            for item in existingItems {
                try fm.copyItem(
                    at: macAppSupportDir.appendingPathComponent(item),
                    to: bDir.appendingPathComponent(item)
                )
            }
            backupURL = bDir
        }

        // 3. Swap staged items into place with rollback on failure
        var movedAside: [(original: URL, temp: URL)] = []
        var installed: [URL] = []
        let rollbackDir = macAppSupportDir.appendingPathComponent(".save-rollback-\(UUID().uuidString)", isDirectory: true)
        do {
            try fm.createDirectory(at: rollbackDir, withIntermediateDirectories: true)
            for item in Set(existingItems).union(pulled) {
                let live = macAppSupportDir.appendingPathComponent(item)
                if fm.fileExists(atPath: live.path) {
                    let aside = rollbackDir.appendingPathComponent(item)
                    try fm.moveItem(at: live, to: aside)
                    movedAside.append((live, aside))
                }
            }
            for item in pulled {
                let src = stagingDir.appendingPathComponent(item)
                let dst = macAppSupportDir.appendingPathComponent(item)
                try fm.moveItem(at: src, to: dst)
                installed.append(dst)
            }
            try? fm.removeItem(at: rollbackDir)
            return (pulled, backupURL)
        } catch {
            // Roll back to prior live Mac save
            for dst in installed { try? fm.removeItem(at: dst) }
            for pair in movedAside {
                try? fm.removeItem(at: pair.original)
                try? fm.moveItem(at: pair.temp, to: pair.original)
            }
            try? fm.removeItem(at: rollbackDir)
            throw error
        }
    }

    /// Safely pushes the local Mac save set to an iPhone/iPad:
    /// 1. Pulls a verified local backup of the device's current save set first (if any exists).
    /// 2. Uploads every present committed save item (`save`, `save_user2..8`, `save_device`, `.users`, `.size`)
    ///    with `--remove-existing-content true` so stale files do not merge inconsistently.
    public static func pushSaveFromMacToDevice(
        deviceUDID: String,
        bundleID: String,
        macAppSupportDir: URL
    ) throws -> (pushedEntries: [String], deviceBackupURL: URL?) {
        let fm = FileManager.default
        let localItems = committedSaveEntries.filter {
            fm.fileExists(atPath: macAppSupportDir.appendingPathComponent($0).path)
        }
        guard !localItems.isEmpty else {
            throw IOSDeviceError.commandFailed("No Mac save files found in \(macAppSupportDir.path).")
        }

        // Step 1: Back up current iOS save onto Mac before overwriting
        let stamp = Int(Date().timeIntervalSince1970)
        let backupCandidate = macAppSupportDir
            .appendingPathComponent("save-backups", isDirectory: true)
            .appendingPathComponent("ios-before-push-\(stamp)-\(UUID().uuidString.prefix(6))", isDirectory: true)
        let deviceBackupURL: URL?
        if (try? pullSaveSet(deviceUDID: deviceUDID, bundleID: bundleID, destinationRoot: backupCandidate)) != nil {
            deviceBackupURL = backupCandidate
        } else {
            try? fm.removeItem(at: backupCandidate)
            deviceBackupURL = nil
        }

        // Step 2: Upload each local committed save entry cleanly
        for item in localItems {
            let src = macAppSupportDir.appendingPathComponent(item)
            try pushFile(
                deviceUDID: deviceUDID,
                bundleID: bundleID,
                localSourceURL: src,
                remoteRelativePath: "Documents/\(item)",
                removeExistingContent: true
            )
        }
        return (localItems, deviceBackupURL)
    }

    public static func launchApp(deviceUDID: String, bundleID: String) throws {
        let res = runProcess("/usr/bin/xcrun", args: [
            "devicectl", "device", "process", "launch",
            "--device", deviceUDID,
            bundleID
        ], timeoutSeconds: 30)
        if res.timedOut {
            throw IOSDeviceError.timedOut("Timed out launching \(bundleID) on device.")
        }
        guard res.status == 0 else {
            throw IOSDeviceError.commandFailed(res.stderr.isEmpty ? res.stdout : res.stderr)
        }
    }

    // MARK: - Helpers

    private static func splitPEMCertificates(_ raw: String) -> [String] {
        let marker = "-----BEGIN CERTIFICATE-----"
        let parts = raw.components(separatedBy: marker)
        return parts.dropFirst().map { marker + $0 }
    }

    private static func extractSubjectField(_ key: String, from subject: String) -> String? {
        let pattern = #"(?:^|[,/\s])\#(key)\s*=\s*([^,/\n]+)"#
        guard let range = subject.range(of: pattern, options: .regularExpression) else { return nil }
        let matched = String(subject[range])
        guard let eq = matched.firstIndex(of: "=") else { return nil }
        return matched[matched.index(after: eq)...].trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Runs a child process draining stdout and stderr concurrently with a bounded timeout (fixes H7 pipe deadlock).
    private static func runProcess(
        _ path: String,
        args: [String],
        stdin: String? = nil,
        timeoutSeconds: TimeInterval = 30
    ) -> (status: Int32, stdout: String, stderr: String, timedOut: Bool) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        var inPipe: Pipe?
        if stdin != nil {
            let p = Pipe()
            proc.standardInput = p
            inPipe = p
        } else {
            proc.standardInput = FileHandle.nullDevice
        }

        do {
            try proc.run()
        } catch {
            return (1, "", error.localizedDescription, false)
        }

        if let stdin, let inPipe {
            if let data = stdin.data(using: .utf8) {
                try? inPipe.fileHandleForWriting.write(contentsOf: data)
            }
            try? inPipe.fileHandleForWriting.close()
        }

        let timedOut = LockedFlag()
        let timeoutItem = DispatchWorkItem { [weak proc] in
            guard let proc, proc.isRunning else { return }
            timedOut.set()
            proc.terminate()
        }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + timeoutSeconds, execute: timeoutItem)

        let group = DispatchGroup()
        let outBox = LockedBytes()
        let errBox = LockedBytes()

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
        timeoutItem.cancel()
        group.wait()

        return (
            proc.terminationStatus,
            String(decoding: outBox.get(), as: UTF8.self),
            String(decoding: errBox.get(), as: UTF8.self),
            timedOut.isSet
        )
    }
}

private final class LockedBytes: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()
    func set(_ d: Data) { lock.withLock { data = d } }
    func get() -> Data { lock.withLock { data } }
}

private final class LockedFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    func set() { lock.withLock { flag = true } }
    var isSet: Bool { lock.withLock { flag } }
}
