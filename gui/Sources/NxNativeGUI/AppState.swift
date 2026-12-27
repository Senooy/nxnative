import AppKit
import Foundation
import NxNativeCore
import Observation

public struct BuildStageRecord: Identifiable, Equatable {
    public let id = UUID()
    public let k: Int
    public let name: String
    public let ok: Bool
    public let warn: Bool
    public let summary: String
    public let elapsedSeconds: Double
}

public struct BuildLogLine: Identifiable, Equatable {
    public let id = UUID()
    public let timestamp: Date
    public let text: String
    public let isError: Bool
    public let isStderr: Bool
}

public enum SidebarTab: String, CaseIterable, Identifiable, Sendable {
    case library = "Library"
    case importGame = "Cartridge Press"
    case devices = "iPhone & iPad"
    case storage = "Storage"

    public var id: String { rawValue }

    public var symbolName: String {
        switch self {
        case .library: return "square.grid.2x2.fill"
        case .importGame: return "square.stack.3d.up.fill"
        case .devices: return "iphone"
        case .storage: return "internaldrive.fill"
        }
    }
}

public enum ImportBuildTarget: String, CaseIterable, Identifiable, Sendable {
    case macApp = "Mac Console"
    case iosDevice = "iPhone / iPad"
    case iosIPA = "Unsigned IPA"

    public var id: String { rawValue }

    public var symbolName: String {
        switch self {
        case .macApp: return "laptopcomputer"
        case .iosDevice: return "iphone"
        case .iosIPA: return "shippingbox"
        }
    }

    public var subtitle: String {
        switch self {
        case .macApp: return "Play directly on this Mac (.app)"
        case .iosDevice: return "Press, sign & flash in 1 click"
        case .iosIPA: return "Export for AltStore / SideStore"
        }
    }
}

public struct PendingIOSDeployment: Sendable {
    public let jobID: UUID
    public let workDir: URL
    public let workspaceURL: URL
    public let device: IOSDevice
    public let team: AppleSigningTeam
    public let bundleID: String
    public let gpuArch: String?
    public let fallbackTitle: String
    public let fallbackTitleID: String
    public let fallbackVersion: String
    public let iconPath: String?
    public let launchAfterInstall: Bool
}

@MainActor
@Observable
public final class AppState {
    // Navigation & active sheets / panels
    public var selectedTab: SidebarTab = .library
    public var selectedGameForSheet: GameBundle?
    public var showingSettingsSheet = false
    public var showingUpdateSheet = false
    public var showEnvironmentPanel = false

    // Import & Pre-validation (Game + Update + DLC)
    public var importBasePath = ""
    public var importUpdatePaths: [String] = []
    public var importDLCPaths: [String] = []
    public var importTarget: ImportBuildTarget = .macApp
    public var importSelectedVersion = ""
    public var importUseGPUArchive = true
    public var importLaunchAfterInstall = true
    public var inspectionReport: GameInspectionReport?
    public var inspectionIcon: NSImage?
    public var isInspecting = false
    public var importStagingError: String?
    internal var inspectionTask: Task<Void, Never>?
    internal var inspectionCancelToken: GameInspectionCancelToken?
    internal var inspectionGeneration: UInt64 = 0
    internal var suppressNextVersionInspect = false
    internal var ownedStagingByJobID: [UUID: StagedGameInput] = [:]

    // Shader details per game (`game.id`) & live build shader tracking
    public var shaderStatuses: [String: GameShaderStatus] = [:]
    public var buildShadersStaleNotice: String?

    // Storage
    public var storageSummary = StorageSummary()
    public var isScanningStorage = false
    public var autoCleanAfterBuild: Bool {
        didSet { defaults.set(autoCleanAfterBuild, forKey: Keys.autoCleanAfterBuild) }
    }
    internal var storageScanTask: Task<Void, Never>?

    // iPhone & iPad Devices, Signing & 1-Click Deployment
    public var iosDevices: [IOSDevice] = []
    public var isRefreshingDevices = false
    public var signingTeams: [AppleSigningTeam] = []
    public var selectedDeviceID: String {
        didSet { defaults.set(selectedDeviceID, forKey: Keys.selectedDeviceID) }
    }
    public var selectedTeamID: String {
        didSet { defaults.set(selectedTeamID, forKey: Keys.selectedTeamID) }
    }
    public var bundleIDPrefix: String {
        didSet { defaults.set(bundleIDPrefix, forKey: Keys.bundleIDPrefix) }
    }
    public var iosInstalledApps: [IOSInstalledApp] = []
    public var isDeployingIOS = false
    public var iosDeployPhase: IOSDeployPhase?
    public var iosDeployTargetName = ""
    public var iosDeployDeviceName = ""
    public var iosDeployFraction: Double?
    public var iosDeployProgressText = ""
    public var iosDeployBundleSizeBytes: Int64?
    public var iosDeployStartedAt: Date?
    public var iosDeployLogs: [String] = []
    public var iosDeployError: String?
    public var iosDeployNotice: String?
    public var iosLaunchWarning: String?
    public var iosStoreError: String?
    public var lastFailedIOSDeployRequest: IOSDeployRequest?
    public var retryableIOSArtifact: IOSPreparedArtifact?
    internal var pendingIOSDeployments: [UUID: PendingIOSDeployment] = [:]
    internal let iosSigningStore = IOSSigningStore()
    internal let iosDeployer = IOSDeployer()

    // App Updater
    public let currentAppVersion: String
    public let currentAppBuildNumber: UInt64?
    public var updateStatus: AppUpdateStatus = .idle
    private var updateTask: Task<Void, Never>?

    // Configuration (persisted in UserDefaults)
    public var repoRootPath: String {
        didSet {
            let trimmed = repoRootPath.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                defaults.removeObject(forKey: Keys.repoRoot)
            } else {
                defaults.set(trimmed, forKey: Keys.repoRoot)
            }
            refreshFreshness()
        }
    }
    public let hasBundledRepo: Bool
    public private(set) var bundledRepoURL: URL?
    public private(set) var isPreparingBundledRepo = false
    public private(set) var bundledRepoError: String?
    public var pythonPath: String {
        didSet { defaults.set(pythonPath, forKey: Keys.pythonPath) }
    }
    public var defaultKeysPath: String {
        didSet {
            defaults.set(defaultKeysPath, forKey: Keys.defaultKeys)
            buildConfig.keysPath = defaultKeysPath
        }
    }
    public var libraryFolders: [String] {
        didSet { defaults.set(libraryFolders, forKey: Keys.libraryFolders) }
    }
    public var pinnedAppPaths: [String] {
        didSet { defaults.set(pinnedAppPaths, forKey: Keys.pinnedApps) }
    }
    public var globalCloudSavesFolder: String {
        didSet { defaults.set(globalCloudSavesFolder, forKey: Keys.globalCloudFolder) }
    }
    /// Where finished apps go when a build leaves Output empty (`-o <folder>/`).
    public var appsFolder: String {
        didSet { defaults.set(appsFolder, forKey: Keys.appsFolder) }
    }
    /// Where build folders go when a build leaves Work Dir empty (`--build-root`).
    public var buildsFolder: String {
        didSet { defaults.set(buildsFolder, forKey: Keys.buildsFolder) }
    }

    // Library & Running Sessions
    public var games: [GameBundle] = []
    public private(set) var isScanningLibrary = false
    private var libraryScanTask: Task<Void, Never>?
    private var libraryScanGeneration: UInt64 = 0
    private var lastActivationRefreshAt: Date = .distantPast
    public var runningGameIDs: Set<String> = []
    public var stoppingGameIDs: Set<String> = []
    public var trashingGameIDs: Set<String> = []
    public var changingIconGameIDs: Set<String> = []
    public var iconRevisions: [String: Int] = [:]
    public var lastSessionResults: [String: GameSessionResult] = [:]
    public var launchErrorMessage: String?
    public var trashError: (game: GameBundle, message: String)?
    public var iconChangeError: (game: GameBundle, message: String)?

    // Builder State
    public var buildConfig = BuildJobConfig()
    /// The builds waiting behind the running one, the running one, and those finished this session (newest first).
    public private(set) var buildQueue = BuildQueue()
    public private(set) var currentBuild: QueuedBuild?
    public internal(set) var finishedBuilds: [FinishedBuild] = []
    /// True while a build, iOS deployment, or build-folder deletion is running, so incoming work serializes cleanly.
    public var isBuildBusy: Bool {
        isBuilding || isDeployingIOS || currentBuild != nil || isCleaningBuildFolder
    }
    public var lastBuildTargetPlatform: BuildPlatform = .macApp
    public var lastBuildOutputURL: URL?
    /// True while a build-folder deletion (manual or post-build) is running so builds queue until it finishes.
    public internal(set) var isCleaningBuildFolder = false
    internal let buildHistory = BuildHistory()
    public var isBuilding = false
    public var buildStageIndex = 0
    public var buildStageTotal = 0
    public var buildStageName = ""
    public var buildStepName = ""
    public var buildFraction: Double?
    public var buildDone: Double = 0
    public var buildTotal: Double = 0
    public var buildUnit = ""
    public var buildNote = ""
    public var buildETASeconds: Double?
    public var buildElapsedSeconds: Double = 0
    public var buildStartedAt: Date?
    public var buildStageStartedAt: Date?
    public var buildLatestStatusLine = ""
    public var buildDetectedGame: BuildEvent.GameInfo?
    public var buildDetectedIcon: NSImage?
    public var buildStages: [BuildStageRecord] = []
    public var buildLogs: [BuildLogLine] = []
    public var buildExitStatus: BuildExitStatus?
    private var buildSleepToken: NSObjectProtocol?

    // Environment Check & Repair
    public var healthChecks: [ToolCheckItem] = []
    public var isCheckingHealth = false
    public var isRepairing = false
    public var repairLogs: [String] = []
    public var repairSummary: String?
    public var repairSucceeded: Bool?

    private let defaults = UserDefaults.standard
    private let gameLauncher = GameLauncher()
    private let buildRunner = BuildRunner()
    private let repairRunner = EnvironmentRepairRunner()

    private enum Keys {
        static let repoRoot = "gui.repoRoot"
        static let pythonPath = "gui.pythonPath"
        static let defaultKeys = "gui.defaultKeys"
        static let libraryFolders = "gui.libraryFolders"
        static let pinnedApps = "gui.pinnedApps"
        static let globalCloudFolder = "gui.globalCloudFolder"
        static let appsFolder = "gui.appsFolder"
        static let buildsFolder = "gui.buildsFolder"
        static let autoCleanAfterBuild = "gui.autoCleanAfterBuild"
        static let selectedDeviceID = "gui.selectedDeviceID"
        static let selectedTeamID = "gui.selectedTeamID"
        static let bundleIDPrefix = "gui.bundleIDPrefix"
    }

    public init() {
        let appVer = AppUpdater.currentAppVersion()
        self.currentAppVersion = appVer.shortVersion
        self.currentAppBuildNumber = appVer.buildNumber

        let bundledRes = RepoLocator.bundledResources()
        self.hasBundledRepo = bundledRes != nil
        let bundledDest = RepoLocator.defaultBundledRepoDestination()
        let readyBundledURL: URL? = if let bundledRes,
            RepoLocator.isBundledRepoCurrent(at: bundledDest, expectedStamp: bundledRes.stamp) {
            bundledDest
        } else {
            nil
        }
        self.bundledRepoURL = readyBundledURL

        let savedRepo = UserDefaults.standard.string(forKey: Keys.repoRoot)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveInitialRepo: URL?
        if let savedRepo, !savedRepo.isEmpty, savedRepo != bundledDest.path,
           RepoLocator.isValidRepoRoot(URL(fileURLWithPath: savedRepo)) {
            self.repoRootPath = savedRepo
            effectiveInitialRepo = URL(fileURLWithPath: savedRepo).standardizedFileURL
        } else if let envRepo = ProcessInfo.processInfo.environment["NXNATIVE_REPO"], !envRepo.isEmpty,
                  RepoLocator.isValidRepoRoot(URL(fileURLWithPath: envRepo)) {
            self.repoRootPath = envRepo
            effectiveInitialRepo = URL(fileURLWithPath: envRepo).standardizedFileURL
        } else if bundledRes != nil {
            // Empty repoRootPath selects the built-in bundled repository.
            self.repoRootPath = ""
            effectiveInitialRepo = readyBundledURL
        } else {
            let detectedRepo = RepoLocator.autoDetectRepoRoot(savedPath: savedRepo)
            self.repoRootPath = detectedRepo?.path ?? savedRepo ?? ""
            effectiveInitialRepo = detectedRepo
        }

        let savedPy = UserDefaults.standard.string(forKey: Keys.pythonPath)
        self.pythonPath = RepoLocator.autoDetectPython(savedPath: savedPy, repoRoot: effectiveInitialRepo)

        let savedKeys = UserDefaults.standard.string(forKey: Keys.defaultKeys) ?? ""
        let resolvedKeys = RepoLocator.autoDetectProdKeys(savedPath: savedKeys.isEmpty ? nil : savedKeys) ?? savedKeys
        self.defaultKeysPath = resolvedKeys

        let defaultFolders = [
            FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications").path,
            "/Applications"
        ]
        self.libraryFolders = UserDefaults.standard.stringArray(forKey: Keys.libraryFolders) ?? defaultFolders
        self.pinnedAppPaths = UserDefaults.standard.stringArray(forKey: Keys.pinnedApps) ?? []
        self.globalCloudSavesFolder = UserDefaults.standard.string(forKey: Keys.globalCloudFolder) ?? ""
        self.appsFolder = UserDefaults.standard.string(forKey: Keys.appsFolder) ?? ""
        self.buildsFolder = UserDefaults.standard.string(forKey: Keys.buildsFolder) ?? ""
        self.autoCleanAfterBuild = UserDefaults.standard.bool(forKey: Keys.autoCleanAfterBuild)
        self.selectedDeviceID = UserDefaults.standard.string(forKey: Keys.selectedDeviceID) ?? ""
        self.selectedTeamID = UserDefaults.standard.string(forKey: Keys.selectedTeamID) ?? ""
        self.bundleIDPrefix = UserDefaults.standard.string(forKey: Keys.bundleIDPrefix) ?? ""
        self.iosInstalledApps = iosSigningStore.loadAll()

        self.buildConfig.keysPath = resolvedKeys
        if !resolvedKeys.isEmpty && resolvedKeys != savedKeys {
            UserDefaults.standard.set(resolvedKeys, forKey: Keys.defaultKeys)
        }
        refreshLibrary()
        refreshIOSDevicesAndTeams()
        if let bundledRes, readyBundledURL == nil {
            prepareBundledRepoInBackground(archiveURL: bundledRes.archive, stamp: bundledRes.stamp, hadSavedPython: !(savedPy ?? "").isEmpty)
        } else {
            runHealthCheck()
        }
        checkForUpdates(userInitiated: false)
    }

    public var repoRootURL: URL? {
        let trimmed = repoRootPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            let url = URL(fileURLWithPath: trimmed)
            return RepoLocator.isValidRepoRoot(url) ? url : nil
        }
        if let bundledRepoURL, RepoLocator.isValidRepoRoot(bundledRepoURL) {
            return bundledRepoURL
        }
        return nil
    }

    public var isUsingBundledRepo: Bool {
        repoRootPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && bundledRepoURL != nil
            && repoRootURL == bundledRepoURL
    }

    public var bundledCommit: String? {
        bundledRepoURL.flatMap { RepoLocator.bundledCommit(at: $0) }
    }

    public func useBundledRepo() {
        repoRootPath = ""
        if bundledRepoURL == nil, let res = RepoLocator.bundledResources() {
            prepareBundledRepoInBackground(archiveURL: res.archive, stamp: res.stamp, hadSavedPython: true)
        } else {
            runHealthCheck()
        }
    }

    private func prepareBundledRepoInBackground(archiveURL: URL, stamp: String, hadSavedPython: Bool) {
        guard !isPreparingBundledRepo else { return }
        isPreparingBundledRepo = true
        bundledRepoError = nil
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let prepared = try RepoLocator.prepareBundledRepo(archiveURL: archiveURL, stamp: stamp)
                await MainActor.run {
                    guard let self else { return }
                    self.bundledRepoURL = prepared
                    self.isPreparingBundledRepo = false
                    if !hadSavedPython {
                        self.pythonPath = RepoLocator.autoDetectPython(savedPath: nil, repoRoot: self.repoRootURL)
                    }
                    self.refreshFreshness()
                    self.runHealthCheck()
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.bundledRepoError = error.localizedDescription
                    self.isPreparingBundledRepo = false
                    self.runHealthCheck()
                }
            }
        }
    }

    public var environmentIssueCount: Int {
        healthChecks.filter { !$0.isOK }.count
    }

    public var automatedRepairActions: [RepairAction] {
        healthChecks.compactMap { item in
            guard !item.isOK, let action = item.repairAction, action.isAutomated else { return nil }
            return action
        }
    }

    // MARK: - Library Management

    public var libraryScanRootURLs: [URL] {
        let extraApps = appsFolder.trimmingCharacters(in: .whitespacesAndNewlines)
        return (libraryFolders + (extraApps.isEmpty ? [] : [extraApps]))
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: $0) }
    }

    /// Debounced activation refresh to avoid redundant multi-GB library & storage walks on rapid app switching.
    public func refreshOnAppActivate() {
        let now = Date()
        guard now.timeIntervalSince(lastActivationRefreshAt) >= 5.0 else { return }
        lastActivationRefreshAt = now
        refreshLibrary(showProgress: false)
    }

    public func refreshLibrary(showProgress: Bool = true) {
        libraryScanTask?.cancel()
        libraryScanGeneration &+= 1
        let generation = libraryScanGeneration
        let urls = libraryScanRootURLs + pinnedAppPaths
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: $0) }
        if showProgress {
            isScanningLibrary = true
        }
        libraryScanTask = Task.detached(priority: .userInitiated) { [weak self] in
            let discovered = GameBundle.discover(in: urls, isCancelled: { Task.isCancelled })
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard let self, !Task.isCancelled, self.libraryScanGeneration == generation else { return }
                self.games = discovered
                if let sheetGame = self.selectedGameForSheet,
                   !discovered.contains(where: { $0.id == sheetGame.id }) {
                    self.selectedGameForSheet = nil
                }
                self.isScanningLibrary = false
                self.refreshFreshness()
                self.refreshCleanableBuildFolders()
                self.refreshStorage()
            }
        }
    }

    /// Each app compared with the checkout (by `game.id`), worked out off the main thread: git is run per app.
    public var freshness: [String: AppFreshness] = [:]
    private var freshnessTask: Task<Void, Never>?

    /// Cached cleanable `<title ID>_build` target per uppercase title ID, refreshed off the main thread.
    public var cleanableBuildTargets: [String: CleanableBuildTarget] = [:]
    public var cleanableBuildFolders: [String: URL] {
        cleanableBuildTargets.mapValues(\.folder)
    }
    private var cleanableFoldersTask: Task<Void, Never>?

    public func refreshFreshness() {
        freshnessTask?.cancel()
        guard let repo = repoRootURL else { freshness = [:]; shaderStatuses = [:]; return }
        let snapshotGames = games
        let history = buildHistory
        freshnessTask = Task.detached(priority: .utility) { [weak self] in
            let git = CheckoutState.systemGit(repoRoot: repo)
            let checkout = CheckoutState.read(repoRoot: repo, git: git)
            var result: [String: AppFreshness] = [:]
            var shaderResult: [String: GameShaderStatus] = [:]
            var cache: [String: AppFreshness] = [:]
            for game in snapshotGames {
                if Task.isCancelled { return }
                let key = "\(game.chain ?? "")\0\(game.commit ?? "")"
                let value = cache[key] ?? checkout.freshness(appChain: game.chain, appCommit: game.commit, git: git)
                cache[key] = value
                result[game.id] = value
                let buildDir = history.recordedBuildFolder(titleID: game.titleID)
                shaderResult[game.id] = ShaderStatusInspector.inspect(
                    game: game,
                    freshness: value,
                    checkout: checkout,
                    buildFolder: buildDir
                )
            }
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard !Task.isCancelled else { return }
                self?.freshness = result
                self?.shaderStatuses = shaderResult
            }
        }
    }

    public func refreshCleanableBuildFolders() {
        cleanableFoldersTask?.cancel()
        let titleIDs = Array(Set(games.map { $0.titleID.uppercased() }))
        let history = buildHistory
        cleanableFoldersTask = Task.detached(priority: .utility) { [weak self] in
            var found: [String: CleanableBuildTarget] = [:]
            for tid in titleIDs {
                if Task.isCancelled { return }
                if let target = history.cleanableBuildTarget(titleID: tid) {
                    found[tid] = target
                }
            }
            guard !Task.isCancelled else { return }
            await MainActor.run {
                guard !Task.isCancelled else { return }
                self?.cleanableBuildTargets = found
            }
        }
    }

    @discardableResult
    public func addAppBundle(at url: URL) -> Bool {
        addAppBundles(at: [url]) > 0
    }

    @discardableResult
    public func addAppBundles(at urls: [URL]) -> Int {
        var newPaths: [String] = []
        var existing = Set(pinnedAppPaths)
        var accepted = 0
        for url in urls {
            guard let bundle = GameBundle.inspect(appURL: url) else { continue }
            accepted += 1
            if existing.insert(bundle.id).inserted {
                newPaths.append(bundle.id)
            }
        }
        if !newPaths.isEmpty {
            pinnedAppPaths.append(contentsOf: newPaths)
        }
        if accepted > 0 {
            refreshLibrary()
        }
        return accepted
    }

    public func addLibraryFolder(_ url: URL) {
        let path = url.standardizedFileURL.path
        if !libraryFolders.contains(path) {
            libraryFolders.append(path)
            refreshLibrary()
        }
    }

    public func removeLibraryFolder(_ path: String) {
        libraryFolders.removeAll { $0 == path }
        refreshLibrary()
    }

    /// True when `game` was pinned individually and is not covered by any scanned library folder,
    /// so unpinning will actually remove it from Your Games.
    public func canRemoveFromLibrary(_ game: GameBundle) -> Bool {
        pinnedAppPaths.contains { URL(fileURLWithPath: $0).standardizedFileURL.path == game.id }
            && !GameBundle.isApp(game.appURL, coveredBy: libraryScanRootURLs)
    }

    public func canTrash(_ game: GameBundle) -> Bool {
        !runningGameIDs.contains(game.id)
            && !isRebuilding(game)
            && !isRebuildQueued(game)
            && !trashingGameIDs.contains(game.id)
            && !changingIconGameIDs.contains(game.id)
    }

    public func canChangeIcon(_ game: GameBundle) -> Bool {
        !runningGameIDs.contains(game.id)
            && !isRebuilding(game)
            && !isRebuildQueued(game)
            && !trashingGameIDs.contains(game.id)
            && !changingIconGameIDs.contains(game.id)
    }

    /// Replaces `game`'s `.app` bundle icon off the main thread, re-signing the top-level bundle
    /// and persisting a PNG copy in Application Support so future Rebuilds keep the custom icon.
    public func changeIcon(of game: GameBundle, to imageURL: URL) {
        guard canChangeIcon(game) else { return }
        iconChangeError = nil
        changingIconGameIDs.insert(game.id)
        let appURL = game.appURL
        let titleID = game.titleID
        let persistedPNG = game.customIconURL
        let history = buildHistory
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let result = try AppIconUpdater.replaceIcon(
                    of: appURL,
                    with: imageURL,
                    persistPNGTo: persistedPNG
                )
                if let writtenPNG = result.persistedPNGURL {
                    history.updateSavedIconPath(writtenPNG.path, titleID: titleID)
                }
                let refreshed = GameBundle.inspect(appURL: appURL)
                await MainActor.run {
                    guard let self else { return }
                    self.changingIconGameIDs.remove(game.id)
                    self.iconRevisions[game.id, default: 0] &+= 1
                    if let refreshed {
                        if let idx = self.games.firstIndex(where: { $0.id == game.id }) {
                            self.games[idx] = refreshed
                        }
                        if self.selectedGameForSheet?.id == game.id {
                            self.selectedGameForSheet = refreshed
                        }
                    }
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.changingIconGameIDs.remove(game.id)
                    self.iconChangeError = (game: game, message: error.localizedDescription)
                }
            }
        }
    }

    public func removePinnedApp(_ game: GameBundle) {
        pinnedAppPaths.removeAll { URL(fileURLWithPath: $0).standardizedFileURL.path == game.id }
        if selectedGameForSheet?.id == game.id {
            selectedGameForSheet = nil
        }
        refreshLibrary(showProgress: false)
    }

    /// Moves `game`'s `.app` bundle to the macOS Trash off the main thread, leaving saves, cheats, and settings intact.
    public func trashGame(_ game: GameBundle) {
        guard canTrash(game) else { return }
        trashError = nil
        trashingGameIDs.insert(game.id)
        let appURL = game.appURL
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                _ = try GameBundle.trashBundle(at: appURL)
                await MainActor.run {
                    guard let self else { return }
                    self.trashingGameIDs.remove(game.id)
                    self.pinnedAppPaths.removeAll { URL(fileURLWithPath: $0).standardizedFileURL.path == game.id }
                    self.games.removeAll { $0.id == game.id }
                    if self.selectedGameForSheet?.id == game.id {
                        self.selectedGameForSheet = nil
                    }
                    self.refreshLibrary(showProgress: false)
                }
            } catch {
                await MainActor.run {
                    guard let self else { return }
                    self.trashingGameIDs.remove(game.id)
                    self.trashError = (game: game, message: error.localizedDescription)
                }
            }
        }
    }

    // MARK: - Launching Games

    public func launchGame(_ game: GameBundle, showNativeLauncher: Bool = false) {
        guard !runningGameIDs.contains(game.id),
              !isRebuilding(game),
              !trashingGameIDs.contains(game.id),
              !changingIconGameIDs.contains(game.id) else { return }
        launchErrorMessage = nil
        let options = LaunchOptions(skipNativeLauncher: !showNativeLauncher)
        do {
            try gameLauncher.launch(game: game, options: options) { [weak self] result in
                Task { @MainActor in
                    self?.runningGameIDs.remove(result.gameID)
                    self?.stoppingGameIDs.remove(result.gameID)
                    self?.lastSessionResults[result.gameID] = result
                }
            }
            runningGameIDs.insert(game.id)
            stoppingGameIDs.remove(game.id)
        } catch {
            launchErrorMessage = error.localizedDescription
        }
    }

    public func stopGame(_ game: GameBundle) {
        if gameLauncher.stop(gameID: game.id) == .requestedGracefulQuit {
            stoppingGameIDs.insert(game.id)
        }
    }

    // MARK: - Building Games

    /// Starts `job` when nothing is busy, else queues it behind the others. False when the same work is already
    /// running or waiting (the same app rebuilt, the same input built to the same place).
    @discardableResult
    public func enqueue(_ job: QueuedBuild) -> Bool {
        if isBuildBusy {
            let accepted = buildQueue.enqueue(job, running: currentBuild)
            if !accepted {
                pendingIOSDeployments.removeValue(forKey: job.id)
                ownedStagingByJobID.removeValue(forKey: job.id)?.cleanup()
            }
            return accepted
        }
        start(job)
        return true
    }

    public func removeQueued(_ id: UUID) {
        buildQueue.remove(id: id)
        pendingIOSDeployments.removeValue(forKey: id)
        ownedStagingByJobID.removeValue(forKey: id)?.cleanup()
    }

    public func clearQueue() {
        for job in buildQueue.pending {
            pendingIOSDeployments.removeValue(forKey: job.id)
            ownedStagingByJobID.removeValue(forKey: job.id)?.cleanup()
        }
        buildQueue.clear()
    }

    public func clearFinishedBuilds() { finishedBuilds.removeAll() }

    /// Standardized bundle paths of currently running apps (GUI-tracked games plus externally launched bundles).
    private var allRunningAppPaths: Set<String> {
        var paths = runningGameIDs
        for app in NSWorkspace.shared.runningApplications {
            if let path = app.bundleURL?.standardizedFileURL.path {
                paths.insert(path)
            }
        }
        return paths
    }

    /// Whether `game` is the app currently rebuilding (including a builder job targeting this app bundle).
    public func isRebuilding(_ game: GameBundle) -> Bool {
        if currentBuild?.targetAppPath == game.id {
            return true
        }
        if isBuilding, let outPath = buildDetectedGame?.outPath {
            return QueuedBuild.normalizedAppBundlePath(outPath) == game.id
        }
        return false
    }

    /// Whether a Rebuild of `game` is waiting in the queue.
    public func isRebuildQueued(_ game: GameBundle) -> Bool {
        buildQueue.hasRebuild(of: game.appURL.path)
    }

    /// Whether the builder form's current settings match a build already running or waiting.
    public var isBuilderConfigQueued: Bool {
        guard isBuildBusy else { return false }
        return buildQueue.containsSameWork(as: .fromBuilder(buildConfig), running: currentBuild)
    }

    internal func startNextBuild() {
        guard !isBuildBusy, let next = buildQueue.popNext() else { return }
        start(next)
    }

    /// Records how `job` ended without running it, cleans up its staging/deployment metadata, and goes on with the queue.
    private func skip(_ job: QueuedBuild, _ reason: String) {
        pendingIOSDeployments.removeValue(forKey: job.id)
        ownedStagingByJobID.removeValue(forKey: job.id)?.cleanup()
        finishedBuilds.insert(FinishedBuild(title: job.title, succeeded: false, summary: reason), at: 0)
        currentBuild = nil
        startNextBuild()
    }

    private func start(_ job: QueuedBuild) {
        guard !isBuildBusy else { return }
        currentBuild = job
        guard let repoURL = repoRootURL else {
            buildExitStatus = .failed(code: 1, lastError: "Select a valid nxnative repository folder in Settings first.")
            skip(job, "Select a valid nxnative repository folder in Settings first.")
            return
        }
        // Never overwrite an app bundle while that game is running (both Rebuild and Builder jobs).
        if job.targetsRunningApp(runningPaths: allRunningAppPaths) != nil {
            skip(job, "Skipped: the game was running.")
            return
        }

        let config = job.config
        let errors = config.validationErrors(repoRoot: repoURL, pythonExecutable: pythonPath)
        if !errors.isEmpty {
            buildExitStatus = .invalidArguments(code: 2)
            buildLogs = errors.map { BuildLogLine(timestamp: Date(), text: $0, isError: true, isStderr: true) }
            skip(job, errors.joined(separator: " "))
            return
        }

        if !config.keysPath.isEmpty && defaultKeysPath.isEmpty {
            defaultKeysPath = config.keysPath
        }

        isBuilding = true
        lastBuildTargetPlatform = config.platform
        lastBuildOutputURL = nil
        iosDeployError = nil
        iosDeployNotice = nil
        iosLaunchWarning = nil
        lastFailedIOSDeployRequest = nil
        retryableIOSArtifact = nil
        buildStageIndex = 0
        buildStageTotal = 0
        buildStageName = "Starting build…"
        buildStepName = ""
        buildFraction = nil
        buildDone = 0
        buildTotal = 0
        buildUnit = ""
        buildNote = ""
        buildETASeconds = nil
        buildElapsedSeconds = 0
        buildStartedAt = Date()
        buildStageStartedAt = Date()
        buildLatestStatusLine = ""
        buildDetectedGame = nil
        buildDetectedIcon = nil
        buildShadersStaleNotice = nil
        buildStages = []
        buildLogs = []
        buildExitStatus = nil
        beginBuildSleepAssertion(reason: "Building \(job.title)")

        let jobID = job.id
        // BuildRunner delivers callbacks serially; DispatchQueue.main.async preserves strict FIFO ordering onto @MainActor
        // so final events and logs are always applied before handleBuildCompletion clears currentBuild.
        let callbacks = BuildRunner.Callbacks(
            onEvent: { [weak self] event in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.currentBuild?.id == jobID else { return }
                        self.handleBuildEvent(event)
                    }
                }
            },
            onStderrLine: { [weak self] line in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.currentBuild?.id == jobID else { return }
                        self.appendBuildLog(line, isError: line.contains("[RED]") || line.lowercased().contains("error"), isStderr: true)
                    }
                }
            },
            onRawStdoutLine: { [weak self] line in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.currentBuild?.id == jobID else { return }
                        self.appendBuildLog(line, isError: line.hasPrefix("[RED] "), isStderr: false)
                    }
                }
            },
            onComplete: { [weak self] status in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.currentBuild?.id == jobID else { return }
                        self.handleBuildCompletion(status)
                    }
                }
            }
        )

        do {
            try buildRunner.start(
                pythonExecutable: pythonPath,
                repoRoot: repoURL,
                config: config.applyingDefaultFolders(appsFolder: appsFolder, buildsFolder: buildsFolder),
                expectedTitleID: job.expectedTitleID,
                callbacks: callbacks
            )
        } catch {
            isBuilding = false
            endBuildSleepAssertion()
            buildExitStatus = .failed(code: 1, lastError: error.localizedDescription)
            appendBuildLog(error.localizedDescription, isError: true, isStderr: true)
            skip(job, error.localizedDescription)
        }
    }

    private func beginBuildSleepAssertion(reason: String) {
        endBuildSleepAssertion()
        buildSleepToken = ProcessInfo.processInfo.beginActivity(
            options: [.idleSystemSleepDisabled, .userInitiated],
            reason: reason
        )
    }

    private func endBuildSleepAssertion() {
        if let token = buildSleepToken {
            ProcessInfo.processInfo.endActivity(token)
            buildSleepToken = nil
        }
    }

    /// Games whose freshness is behind the checkout (stale shaders or older commit).
    public var outdatedGames: [GameBundle] {
        games.filter { freshness[$0.id]?.isOutdated == true }
    }

    internal var effectiveKeysPath: String {
        let preferred = defaultKeysPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let candidate = preferred.isEmpty ? buildConfig.keysPath.trimmingCharacters(in: .whitespacesAndNewlines) : preferred
        if let resolved = RepoLocator.autoDetectProdKeys(savedPath: candidate.isEmpty ? nil : candidate) {
            return resolved
        }
        return candidate
    }

    public func startBuild() {
        enqueue(.fromBuilder(buildConfig))
    }

    /// Rebuilds `game` with its saved build settings (from `last_build.json` or GUI history), over the app in place:
    /// now, or after the builds already queued.
    @discardableResult
    public func rebuild(_ game: GameBundle) -> RebuildAttempt {
        guard !runningGameIDs.contains(game.id),
              !trashingGameIDs.contains(game.id),
              !changingIconGameIDs.contains(game.id) else { return .running }
        guard let saved = buildHistory.load(titleID: game.titleID) else {
            return .noSavedBuild
        }
        let input = saved.inputPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard FileManager.default.fileExists(atPath: input) else {
            return .missingInput(input)
        }
        let config = BuildHistory.rebuildConfig(
            from: saved,
            appURL: game.appURL,
            fallbackKeysPath: effectiveKeysPath,
            managedCustomIconURL: game.customIconURL
        )
        enqueue(QueuedBuild(
            title: game.name,
            config: config,
            remember: saved,
            appPath: game.appURL.path,
            expectedTitleID: game.titleID
        ))
        return .queued
    }

    /// Rebuilds `game` over its app in place using a newly chosen source folder or `.nup` file, remembering it on success.
    @discardableResult
    public func rebuild(_ game: GameBundle, withInputPath inputPath: String) -> Bool {
        guard !runningGameIDs.contains(game.id),
              !trashingGameIDs.contains(game.id),
              !changingIconGameIDs.contains(game.id) else { return false }
        let trimmed = inputPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let existingSaved = buildHistory.load(titleID: game.titleID)
        var remember = existingSaved ?? BuildJobConfig()
        if existingSaved == nil, FileManager.default.isReadableFile(atPath: game.customIconURL.path) {
            remember.iconPath = game.customIconURL.path
        }
        remember.inputPath = trimmed
        remember.platform = .macApp
        remember.outputPath = ""
        let config = BuildHistory.rebuildConfig(
            from: remember,
            appURL: game.appURL,
            fallbackKeysPath: effectiveKeysPath,
            managedCustomIconURL: game.customIconURL
        )
        remember.keysPath = config.keysPath
        remember.iconPath = config.iconPath
        enqueue(QueuedBuild(
            title: game.name,
            config: config,
            remember: remember,
            appPath: game.appURL.path,
            expectedTitleID: game.titleID
        ))
        return true
    }

    /// Queues rebuilds for all eligible games (or only outdated ones), skipping running, already-queued, or unconfigured games.
    public func rebuildAll(outdatedOnly: Bool) -> RebuildBatchReport {
        let targets = outdatedOnly ? outdatedGames : games
        var queued: [String] = []
        var skippedNoSettings: [String] = []
        var skippedMissingInput: [String] = []
        var skippedRunning: [String] = []
        var skippedAlreadyQueued: [String] = []

        for game in targets {
            if runningGameIDs.contains(game.id) {
                skippedRunning.append(game.name)
                continue
            }
            if isRebuilding(game) || isRebuildQueued(game) {
                skippedAlreadyQueued.append(game.name)
                continue
            }
            switch rebuild(game) {
            case .queued:
                queued.append(game.name)
            case .running:
                skippedRunning.append(game.name)
            case .noSavedBuild:
                skippedNoSettings.append(game.name)
            case .missingInput:
                skippedMissingInput.append(game.name)
            }
        }
        return RebuildBatchReport(
            outdatedOnly: outdatedOnly,
            queued: queued,
            skippedNoSettings: skippedNoSettings,
            skippedMissingInput: skippedMissingInput,
            skippedRunning: skippedRunning,
            skippedAlreadyQueued: skippedAlreadyQueued
        )
    }

    public func savedBuild(for game: GameBundle) -> BuildJobConfig? {
        buildHistory.load(titleID: game.titleID)
    }

    /// The game's cached cleanable build target, when one is currently eligible to delete.
    public func cleanableBuildTarget(for game: GameBundle) -> CleanableBuildTarget? {
        cleanableBuildTargets[game.titleID.uppercased()]
    }

    /// The game's build folder, when the GUI or CLI built it and it is eligible to delete.
    public func cleanableBuildFolder(for game: GameBundle) -> URL? {
        cleanableBuildTarget(for: game)?.folder
    }

    /// What the last Clean Build Folder did, for an alert.
    public var cleanMessage: String?

    /// Revalidates `expectedTarget` against current build history immediately before deletion off the main thread,
    /// holding `isCleaningBuildFolder` so incoming builds queue until deletion completes, cancels, or fails,
    /// then starts the next queued build if any.
    public func cleanBuildFolder(
        titleID: String,
        name: String,
        expectedTarget: CleanableBuildTarget,
        then: (@MainActor @Sendable () -> Void)? = nil
    ) {
        guard !isBuildBusy else {
            then?()
            return
        }
        let tid = titleID.uppercased()
        let history = buildHistory
        let expectedFolder = expectedTarget.folder
        let expectedIdentity = expectedTarget.identity
        isCleaningBuildFolder = true
        Task.detached(priority: .utility) { [weak self] in
            let message: String
            let deleted: Bool
            do {
                switch try history.cleanConfirmedBuildFolder(
                    titleID: tid,
                    expectedFolder: expectedFolder,
                    expectedIdentity: expectedIdentity
                ) {
                case .deleted:
                    message = "\(name): build folder cleared."
                    deleted = true
                case .cancelled(let reason):
                    message = "\(name): cleanup cancelled — \(reason)"
                    deleted = false
                }
            } catch {
                message = "Could not delete \(expectedFolder.path): \(error.localizedDescription)"
                deleted = false
            }
            await MainActor.run {
                guard let self else { then?(); return }
                if deleted { self.cleanableBuildTargets.removeValue(forKey: tid) }
                self.refreshCleanableBuildFolders()
                self.refreshStorage()
                self.cleanMessage = message
                self.isCleaningBuildFolder = false
                then?()
                self.startNextBuild()
            }
        }
    }

    /// Stops the running build; the queue goes on with the next.
    public func cancelBuild() {
        guard isBuilding else { return }
        appendBuildLog("Cancelling build (sending SIGTERM)…", isError: false, isStderr: false)
        buildRunner.cancel()
    }

    private func handleBuildEvent(_ event: BuildEvent) {
        switch event {
        case .stage(let info):
            buildStageIndex = info.k
            buildStageTotal = info.n
            buildStageName = info.name
            buildStepName = info.step
            buildStageStartedAt = Date()
            buildFraction = nil
            buildDone = 0
            buildTotal = 0
            buildNote = ""
            buildETASeconds = nil
        case .step(let info):
            buildStageIndex = info.k
            buildStageName = info.name
            buildStepName = info.step
            buildStageStartedAt = Date()
            buildFraction = nil
            buildDone = 0
            buildTotal = 0
            buildNote = ""
            buildETASeconds = nil
        case .progress(let info):
            buildStageIndex = info.k
            buildStageName = info.name
            buildStepName = info.step
            buildDone = info.done
            buildTotal = info.total
            buildUnit = info.unit
            buildNote = info.note
            buildFraction = info.fraction
            buildETASeconds = info.etaSeconds
            buildElapsedSeconds = info.elapsedSeconds
        case .stageEnd(let info):
            buildStages.append(BuildStageRecord(
                k: info.k,
                name: info.name,
                ok: info.ok,
                warn: info.warn,
                summary: info.summary,
                elapsedSeconds: info.elapsedSeconds
            ))
        case .shadersStale(let info):
            let msg = "Rebuilding \(info.count) shader libraries (\(info.reason): \(info.oldValue) → \(info.newValue))"
            buildShadersStaleNotice = msg
            appendBuildLog(msg, isError: false, isStderr: false)
        case .game(let info):
            buildDetectedGame = info
            if let iconPath = info.iconPath, let image = NSImage(contentsOfFile: iconPath) {
                buildDetectedIcon = image
            }
            if isBuilding,
               let job = currentBuild,
               let runningPath = job.targetsRunningApp(runningPaths: allRunningAppPaths, detectedOutPath: info.outPath) {
                let appName = URL(fileURLWithPath: runningPath).lastPathComponent
                appendBuildLog("[RED] Build cancelled: \(appName) is currently running. Close it before replacing the app.", isError: true, isStderr: false)
                buildRunner.cancel()
            }
        case .say(let info):
            let trimmed = info.message.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                buildLatestStatusLine = trimmed
            }
            appendBuildLog(info.message, isError: info.isError, isStderr: false)
        case .unknown:
            break
        }
    }

    private func handleBuildCompletion(_ status: BuildExitStatus) {
        isBuilding = false
        endBuildSleepAssertion()
        buildExitStatus = status
        let finished = currentBuild
        let detected = buildDetectedGame
        let pendingDeploy = finished.flatMap { pendingIOSDeployments.removeValue(forKey: $0.id) }
        if let finished {
            ownedStagingByJobID.removeValue(forKey: finished.id)?.cleanup()
        }
        if let outPath = detected?.outPath, !outPath.isEmpty {
            lastBuildOutputURL = URL(fileURLWithPath: outPath)
        }
        if let finished, pendingDeploy == nil || !status.isSuccess {
            finishedBuilds.insert(FinishedBuild(title: detected?.name ?? finished.title, succeeded: status.isSuccess,
                                                summary: status.summary), at: 0)
        }
        currentBuild = nil

        var cleanAfter: (tid: String, name: String, target: CleanableBuildTarget)?
        var startedIOSDeploy = false
        if status.isSuccess {
            buildFraction = 1.0
            if let tid = detected?.titleID, let finished {
                let remember = finished.remember ?? finished.config
                buildHistory.recordCompletedBuild(remember, buildFolder: detected?.buildPath, titleID: tid)
                if finished.config.cleanAfterBuild,
                   let buildPath = detected?.buildPath?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !buildPath.isEmpty {
                    let url = URL(fileURLWithPath: buildPath)
                    cleanAfter = (
                        tid,
                        detected?.name ?? tid,
                        CleanableBuildTarget(folder: url, config: remember, identity: BuildFolderIdentity.capture(at: url))
                    )
                }
            }
            if let outPath = detected?.outPath {
                let outURL = URL(fileURLWithPath: outPath)
                if outURL.pathExtension.lowercased() == "app" {
                    _ = addAppBundle(at: outURL)
                }
            }
            refreshCleanableBuildFolders()
            refreshStorage()
            if let pending = pendingDeploy {
                let finalTitleID = detected?.titleID ?? pending.fallbackTitleID
                let finalName = detected?.name ?? pending.fallbackTitle
                let finalVersion = detected?.version ?? pending.fallbackVersion
                let finalIcon = Self.persistCartridgeArtwork(from: detected?.iconPath ?? pending.iconPath, titleID: finalTitleID)
                let req = IOSDeployRequest(
                    titleID: finalTitleID,
                    gameName: finalName,
                    version: finalVersion,
                    workDir: pending.workDir,
                    workspaceURL: pending.workspaceURL,
                    device: pending.device,
                    team: pending.team,
                    bundleID: pending.bundleID,
                    gpuArch: pending.gpuArch,
                    iconPath: finalIcon,
                    launchAfterInstall: pending.launchAfterInstall
                )
                startedIOSDeploy = true
                deployPreparedIOS(req)
            }
        }

        if let clean = cleanAfter {
            cleanBuildFolder(titleID: clean.tid, name: clean.name, expectedTarget: clean.target)
        }
        if !startedIOSDeploy {
            startNextBuild()
        }
    }

    private static func persistCartridgeArtwork(from sourcePath: String?, titleID: String) -> String? {
        guard let sourcePath, !sourcePath.isEmpty, FileManager.default.isReadableFile(atPath: sourcePath) else {
            return nil
        }
        let fm = FileManager.default
        let cacheDir = fm.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/nxnative/icon-cache", isDirectory: true)
        try? fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let ext = URL(fileURLWithPath: sourcePath).pathExtension
        let dst = cacheDir.appendingPathComponent("\(titleID.uppercased()).\(ext.isEmpty ? "jpg" : ext)")
        if URL(fileURLWithPath: sourcePath).standardizedFileURL == dst.standardizedFileURL {
            return dst.path
        }
        try? fm.removeItem(at: dst)
        if (try? fm.copyItem(at: URL(fileURLWithPath: sourcePath), to: dst)) != nil {
            return dst.path
        }
        return sourcePath
    }

    private func appendBuildLog(_ text: String, isError: Bool, isStderr: Bool) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        buildLogs.append(BuildLogLine(timestamp: Date(), text: trimmed, isError: isError, isStderr: isStderr))
        if buildLogs.count > 2000 {
            buildLogs.removeFirst(buildLogs.count - 2000)
        }
    }

    // MARK: - Environment Check & Repair

    public func runHealthCheck() {
        guard !isCheckingHealth else { return }
        if isPreparingBundledRepo && repoRootURL == nil { return }
        isCheckingHealth = true
        let repo = repoRootURL
        let isBundled = isUsingBundledRepo
        let py = pythonPath
        Task.detached(priority: .userInitiated) {
            let results = RepoLocator.runHealthCheck(repoRoot: repo, pythonExecutable: py, isBundledRepo: isBundled)
            await MainActor.run {
                self.healthChecks = results
                self.isCheckingHealth = false
                if results.contains(where: { !$0.isOK }) {
                    self.showEnvironmentPanel = true
                }
            }
        }
    }

    public func performRepair(_ actions: [RepairAction]) {
        guard !isRepairing else { return }
        let automated = actions.filter(\.isAutomated)
        if automated.isEmpty {
            if case .openURL(let url, _)? = actions.first {
                NSWorkspace.shared.open(url)
            }
            return
        }

        isRepairing = true
        showEnvironmentPanel = true
        repairLogs = []
        repairSummary = nil
        repairSucceeded = nil

        repairRunner.run(
            actions: automated,
            onLine: { [weak self] line in
                Task { @MainActor in
                    self?.repairLogs.append(line)
                    if (self?.repairLogs.count ?? 0) > 1000 {
                        self?.repairLogs.removeFirst(100)
                    }
                }
            },
            onComplete: { [weak self] ok, summary in
                Task { @MainActor in
                    self?.isRepairing = false
                    self?.repairSucceeded = ok
                    self?.repairSummary = summary
                    self?.runHealthCheck()
                }
            }
        )
    }

    public func repairAll() {
        performRepair(automatedRepairActions)
    }

    public func cancelRepair() {
        guard isRepairing else { return }
        repairLogs.append("Cancelling repair…")
        repairRunner.cancel()
    }

    public func applyGlobalCloudSavesToAllGames() {
        for game in games {
            game.preferences.cloudSavesFolder = globalCloudSavesFolder
        }
    }

    // MARK: - App Self-Update

    public func checkForUpdates(userInitiated: Bool) {
        guard !updateStatus.isBusy else {
            if userInitiated { showingUpdateSheet = true }
            return
        }
        updateTask?.cancel()
        if userInitiated {
            updateStatus = .checking
            showingUpdateSheet = true
        }
        let buildNumber = currentAppBuildNumber
        let versionLabel = currentAppVersion
        updateTask = Task { [weak self] in
            do {
                let (latest, isNewer) = try await AppUpdater.checkLatestRelease(currentBuildNumber: buildNumber)
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self else { return }
                    if isNewer, let latest {
                        self.updateStatus = .available(latest)
                        if userInitiated { self.showingUpdateSheet = true }
                    } else {
                        self.updateStatus = .upToDate(currentVersion: versionLabel)
                    }
                }
            } catch {
                guard !Task.isCancelled else { return }
                await MainActor.run {
                    guard let self else { return }
                    if userInitiated {
                        self.updateStatus = .failed(error.localizedDescription)
                    } else if case .checking = self.updateStatus {
                        self.updateStatus = .idle
                    }
                }
            }
        }
    }

    public func installUpdate(_ release: AppReleaseInfo) {
        guard !updateStatus.isBusy else { return }
        if isBuildBusy || !runningGameIDs.isEmpty {
            updateStatus = .failed("Finish or stop running builds and games before installing the update.")
            showingUpdateSheet = true
            return
        }

        updateTask?.cancel()
        updateStatus = .downloading(release: release, fraction: nil, bytesReceived: 0, totalBytes: release.sizeBytes ?? 0)
        showingUpdateSheet = true

        let appURL = Bundle.main.bundleURL
        let replaceCheck = AppUpdater.canReplaceInPlace(appURL: appURL)
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("nxnative-update-\(release.buildNumber)", isDirectory: true)

        updateTask = Task { [weak self] in
            do {
                let dmgURL = try await AppUpdater.downloadAndVerifyDMG(
                    release: release,
                    destinationDirectory: tempDir
                ) { [weak self] fraction, received, total in
                    Task { @MainActor in
                        guard let self, case .downloading = self.updateStatus else { return }
                        self.updateStatus = .downloading(
                            release: release,
                            fraction: fraction,
                            bytesReceived: received,
                            totalBytes: total
                        )
                    }
                }
                guard !Task.isCancelled else {
                    try? FileManager.default.removeItem(at: dmgURL)
                    return
                }

                if !replaceCheck.ok {
                    let finalDMG = Self.moveDMGToDownloadsIfPossible(dmgURL)
                    await MainActor.run {
                        guard let self else { return }
                        self.updateStatus = .readyToOpenDMG(
                            release: release,
                            dmgURL: finalDMG,
                            reason: replaceCheck.reason ?? "Open the downloaded DMG and drag NxNative.app into Applications."
                        )
                        NSWorkspace.shared.open(finalDMG)
                    }
                    return
                }

                await MainActor.run {
                    self?.updateStatus = .installing(release: release, stage: "Verifying and staging NxNative.app…")
                }

                let stagedURL = try await Task.detached(priority: .userInitiated) {
                    try AppUpdater.stageAppFromDMG(
                        dmgURL: dmgURL,
                        targetAppURL: appURL,
                        expectedBuildNumber: release.buildNumber
                    )
                }.value
                try? FileManager.default.removeItem(at: dmgURL)

                guard !Task.isCancelled else {
                    try? FileManager.default.removeItem(at: stagedURL)
                    return
                }

                await MainActor.run {
                    guard let self else {
                        try? FileManager.default.removeItem(at: stagedURL)
                        return
                    }
                    if self.isBuildBusy || !self.runningGameIDs.isEmpty {
                        try? FileManager.default.removeItem(at: stagedURL)
                        self.updateStatus = .failed("A build or game started while downloading. Stop it and try updating again.")
                        return
                    }
                    self.updateStatus = .installing(release: release, stage: "Relaunching NxNative.app…")
                    do {
                        try AppUpdater.launchSwapAndRelaunchHelper(targetAppURL: appURL, stagedAppURL: stagedURL)
                        self.terminateForRelaunch()
                    } catch {
                        try? FileManager.default.removeItem(at: stagedURL)
                        self.updateStatus = .failed("Could not start update helper: \(error.localizedDescription)")
                    }
                }
            } catch is CancellationError {
                await MainActor.run {
                    self?.updateStatus = .available(release)
                }
            } catch {
                await MainActor.run {
                    self?.updateStatus = .failed(error.localizedDescription)
                }
            }
        }
    }

    public func cancelUpdate() {
        let release = updateStatus.availableRelease
        updateTask?.cancel()
        updateTask = nil
        if let release {
            updateStatus = .available(release)
        } else {
            updateStatus = .idle
        }
    }

    private func terminateForRelaunch() {
        showingUpdateSheet = false
        // AppKit's NSApp.terminate(_:) declines termination while any window has an attached modal sheet
        // (including SwiftUI's .sheet presentation window), leaving the swap helper waiting until timeout.
        for window in NSApp.windows {
            if let parent = window.sheetParent {
                parent.endSheet(window)
            } else if let sheet = window.attachedSheet {
                window.endSheet(sheet)
            }
            window.orderOut(nil)
        }
        DispatchQueue.main.async {
            NSApp.terminate(nil)
        }
    }

    private nonisolated static func moveDMGToDownloadsIfPossible(_ dmgURL: URL) -> URL {
        let fm = FileManager.default
        guard let downloads = fm.urls(for: .downloadsDirectory, in: .userDomainMask).first else {
            return dmgURL
        }
        let target = downloads.appendingPathComponent(dmgURL.lastPathComponent)
        do {
            try? fm.removeItem(at: target)
            try fm.moveItem(at: dmgURL, to: target)
            return target
        } catch {
            return dmgURL
        }
    }
}
