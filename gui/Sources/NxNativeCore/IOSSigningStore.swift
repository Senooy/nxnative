import Foundation

/// Tracks games deployed onto an iPhone or iPad via Xcode signing so the launcher can show
/// real provisioning profile expiration countdowns and trigger 1-click re-signing without rebuilding shaders.
public struct IOSInstalledApp: Identifiable, Codable, Equatable, Sendable {
    public let id: String               // "\(deviceUDID)::\(bundleID)"
    public let titleID: String
    public let name: String
    public let version: String
    public let bundleID: String
    public let deviceUDID: String
    public let deviceName: String
    public let teamID: String
    public let validityDays: Int
    public let workspacePath: String
    public let schemeName: String
    public let workDirPath: String
    public let gpuArch: String?
    public let iconPath: String?
    public let installedAt: Date
    /// Actual expiration date parsed from `embedded.mobileprovision`, when available.
    public let provisioningExpiresAt: Date?

    public var isExpiryEstimated: Bool { provisioningExpiresAt == nil }

    public func expiresAt(calendar: Calendar = .current) -> Date {
        if let provisioningExpiresAt { return provisioningExpiresAt }
        return calendar.date(byAdding: .day, value: validityDays, to: installedAt)
            ?? installedAt.addingTimeInterval(Double(validityDays) * 86_400)
    }

    public var expiresAt: Date { expiresAt(calendar: .current) }

    public func daysRemaining(now: Date = Date(), calendar: Calendar = .current) -> Int {
        let seconds = expiresAt(calendar: calendar).timeIntervalSince(now)
        if seconds <= 0 { return 0 }
        return Int(ceil(seconds / 86_400))
    }

    public func isExpired(now: Date = Date(), calendar: Calendar = .current) -> Bool {
        expiresAt(calendar: calendar) <= now
    }

    public func isExpiringSoon(now: Date = Date(), calendar: Calendar = .current) -> Bool {
        !isExpired(now: now, calendar: calendar) && daysRemaining(now: now, calendar: calendar) <= 2
    }

    /// True when the prepared Xcode project & shaders are still on disk for fast re-signing.
    public var canFastResign: Bool {
        let proj = URL(fileURLWithPath: workDirPath).appendingPathComponent("xcode/DmIOS.xcodeproj").path
        return FileManager.default.fileExists(atPath: proj)
    }

    public init(
        titleID: String,
        name: String,
        version: String,
        bundleID: String,
        deviceUDID: String,
        deviceName: String,
        teamID: String,
        validityDays: Int,
        workspacePath: String,
        schemeName: String,
        workDirPath: String,
        gpuArch: String? = nil,
        iconPath: String? = nil,
        installedAt: Date = Date(),
        provisioningExpiresAt: Date? = nil
    ) {
        self.id = "\(deviceUDID)::\(bundleID)"
        self.titleID = titleID.uppercased()
        self.name = name
        self.version = version
        self.bundleID = bundleID
        self.deviceUDID = deviceUDID
        self.deviceName = deviceName
        self.teamID = teamID
        self.validityDays = validityDays
        self.workspacePath = workspacePath
        self.schemeName = schemeName
        self.workDirPath = workDirPath
        self.gpuArch = gpuArch
        self.iconPath = iconPath
        self.installedAt = installedAt
        self.provisioningExpiresAt = provisioningExpiresAt
    }
}

public enum IOSSigningStoreError: LocalizedError, Sendable {
    case corruptedStore(path: String, detail: String)
    case writeFailed(path: String, detail: String)

    public var errorDescription: String? {
        switch self {
        case .corruptedStore(let path, let detail):
            return "Could not read iOS installation history at \(path) (\(detail)). Preserved without overwriting."
        case .writeFailed(let path, let detail):
            return "Could not save iOS installation history to \(path): \(detail)"
        }
    }
}

public final class IOSSigningStore: @unchecked Sendable {
    private let fileURL: URL
    private let lock = NSLock()
    private var lastErrorMessage: String?

    public init(fileURL: URL? = nil) {
        if let fileURL {
            self.fileURL = fileURL
        } else {
            let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
            self.fileURL = base.appendingPathComponent("nxnative/ios_deployments.json")
        }
    }

    public var lastError: String? {
        lock.withLock { lastErrorMessage }
    }

    public func loadAllResult() -> Result<[IOSInstalledApp], IOSSigningStoreError> {
        lock.withLock {
            switch loadUnlocked() {
            case .success(let items):
                lastErrorMessage = nil
                return .success(items.sorted { $0.installedAt > $1.installedAt })
            case .failure(let err):
                lastErrorMessage = err.localizedDescription
                return .failure(err)
            }
        }
    }

    public func loadAll() -> [IOSInstalledApp] {
        switch loadAllResult() {
        case .success(let items): return items
        case .failure: return []
        }
    }

    @discardableResult
    public func record(_ app: IOSInstalledApp) -> Result<Void, IOSSigningStoreError> {
        lock.withLock {
            switch loadUnlocked() {
            case .failure(let err):
                // Never overwrite a damaged history file with a single entry (M11)
                lastErrorMessage = err.localizedDescription
                return .failure(err)
            case .success(var items):
                items.removeAll { $0.id == app.id }
                items.insert(app, at: 0)
                let res = saveUnlocked(items)
                if case .failure(let err) = res { lastErrorMessage = err.localizedDescription }
                else { lastErrorMessage = nil }
                return res
            }
        }
    }

    @discardableResult
    public func remove(id: String) -> Result<Void, IOSSigningStoreError> {
        lock.withLock {
            switch loadUnlocked() {
            case .failure(let err):
                lastErrorMessage = err.localizedDescription
                return .failure(err)
            case .success(var items):
                items.removeAll { $0.id == id }
                let res = saveUnlocked(items)
                if case .failure(let err) = res { lastErrorMessage = err.localizedDescription }
                else { lastErrorMessage = nil }
                return res
            }
        }
    }

    private func loadUnlocked() -> Result<[IOSInstalledApp], IOSSigningStoreError> {
        let fm = FileManager.default
        guard fm.fileExists(atPath: fileURL.path) else {
            return .success([])
        }
        do {
            let data = try Data(contentsOf: fileURL)
            let items = try JSONDecoder().decode([IOSInstalledApp].self, from: data)
            return .success(items)
        } catch {
            return .failure(.corruptedStore(path: fileURL.path, detail: error.localizedDescription))
        }
    }

    private func saveUnlocked(_ items: [IOSInstalledApp]) -> Result<Void, IOSSigningStoreError> {
        do {
            try FileManager.default.createDirectory(
                at: fileURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(items)
            try data.write(to: fileURL, options: .atomic)
            return .success(())
        } catch {
            return .failure(.writeFailed(path: fileURL.path, detail: error.localizedDescription))
        }
    }
}
