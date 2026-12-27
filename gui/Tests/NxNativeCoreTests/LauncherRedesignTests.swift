import Foundation
import XCTest
@testable import NxNativeCore

final class LauncherRedesignTests: XCTestCase {
    func testBuildJobConfigIncludesGPUAndXcodeWorkspaceForIOS() {
        var cfg = BuildJobConfig()
        cfg.inputPath = "/tmp/game.nup"
        cfg.platform = .ios
        cfg.prepareXcode = true
        cfg.xcodeWorkspace = "/tmp/NxNative.xcworkspace"
        cfg.gpuArch = "g18p"

        let args = cfg.buildArguments(scriptPath: "/repo/scripts/build_ipa_from_nsp.py")
        XCTAssertTrue(args.contains("--prepare-xcode"))
        XCTAssertTrue(args.contains("--xcode-workspace"))
        XCTAssertTrue(args.contains("/tmp/NxNative.xcworkspace"))
        XCTAssertTrue(args.contains("--gpu"))
        XCTAssertTrue(args.contains("g18p"))
    }

    func testGameInputStagingCreatesIsolatedJobDirsAndHandlesCollisionsWithoutClobbering() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-stage-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let d1 = tmp.appendingPathComponent("dir1", isDirectory: true)
        let d2 = tmp.appendingPathComponent("dir2", isDirectory: true)
        try FileManager.default.createDirectory(at: d1, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: d2, withIntermediateDirectories: true)

        // Intentionally provoke Game.nsp, Game_2.nsp, Game.nsp collision (M6)
        let f1 = d1.appendingPathComponent("Game.nsp")
        let f2 = d1.appendingPathComponent("Game_2.nsp")
        let f3 = d2.appendingPathComponent("Game.nsp")
        for f in [f1, f2, f3] { try Data("PFS0".utf8).write(to: f) }

        let stagingRoot = tmp.appendingPathComponent("staging", isDirectory: true)
        let s1 = try GameInputStaging.prepare(
            basePath: f1.path,
            updatePaths: [f2.path],
            dlcPaths: [f3.path],
            stagingRoot: stagingRoot
        )
        XCTAssertTrue(s1.isStaged)
        let names1 = try FileManager.default.contentsOfDirectory(atPath: s1.inputPath).sorted()
        XCTAssertEqual(names1, ["Game.nsp", "Game_2.nsp", "Game_3.nsp"])

        // C1 regression: second prepare with identical inputs MUST NOT delete s1!
        let sentinel = URL(fileURLWithPath: s1.inputPath).appendingPathComponent("prior-output.app")
        try Data("keep".utf8).write(to: sentinel)
        let s2 = try GameInputStaging.prepare(
            basePath: f1.path,
            updatePaths: [f2.path],
            dlcPaths: [f3.path],
            stagingRoot: stagingRoot
        )
        XCTAssertNotEqual(s1.inputPath, s2.inputPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: sentinel.path))

        s2.cleanup()
        XCTAssertFalse(FileManager.default.fileExists(atPath: s2.inputPath))
        XCTAssertTrue(FileManager.default.fileExists(atPath: s1.inputPath))
        s1.cleanup()
        XCTAssertFalse(FileManager.default.fileExists(atPath: s1.inputPath))
    }

    func testGameInputStagingRejectsExternalUpdatesOnNupAndAcceptsAocFolder() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-stage-nup-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let aocDir = tmp.appendingPathComponent("aoc", isDirectory: true)
        try FileManager.default.createDirectory(at: aocDir, withIntermediateDirectories: true)
        let nup = tmp.appendingPathComponent("Wonder.nup")
        let upd = tmp.appendingPathComponent("Update.nsp")
        try Data("NUP".utf8).write(to: nup)
        try Data("PFS0".utf8).write(to: upd)

        XCTAssertThrowsError(
            try GameInputStaging.prepare(basePath: nup.path, updatePaths: [upd.path], stagingRoot: tmp)
        )

        let staged = try GameInputStaging.prepare(
            basePath: nup.path,
            dlcPaths: [aocDir.path],
            stagingRoot: tmp.appendingPathComponent("staging", isDirectory: true)
        )
        XCTAssertEqual(staged.inputPath, nup.path)
        XCTAssertEqual(staged.aocDir, aocDir.path)
        XCTAssertFalse(staged.isStaged)
    }

    func testParseDevicectlJSONSupportsRealXcode273SchemaWithoutDeprecatedFieldsAndPairedIdleWiFi() throws {
        // Real Xcode 27.3 schema WITHOUT legacy deviceProperties/connectionProperties/hardwareProperties (H6)
        let payload: [String: Any] = [
            "result": [
                "devices": [
                    [
                        "identifier": "37BAE87E-3CF2-5400-A6EA-B4FC1B0390A4",
                        "properties": [
                            "connection": [
                                "pairingState": "paired",
                                "state": "disconnected",
                                "transportType": "localNetwork"
                            ],
                            "state": [
                                "bootState": "booted",
                                "developerModeStatus": ["enabled": ["mode": 1]],
                                "name": "iPhone de Younes"
                            ],
                            "software": [
                                "osVersionNumber": ["stringValue": "27.2", "components": [27, 2, 0]]
                            ],
                            "hardware": [
                                "fidelity": "physical",
                                "productFamily": "iPhone",
                                "productType": "iPhone18,2",
                                "marketingName": "iPhone 17 Pro Max",
                                "udid": "00008150-0011052E0152401C",
                                "internalStorageCapacity": 256_000_000_000
                            ]
                        ]
                    ],
                    [
                        "identifier": "UUID-OFFLINE",
                        "connectionProperties": ["pairingState": "paired", "tunnelState": "unavailable"],
                        "deviceProperties": ["name": "iPad Offline", "osVersionNumber": "26.1", "developerModeStatus": "enabled"],
                        "hardwareProperties": [
                            "reality": "physical",
                            "deviceType": "iPad",
                            "productType": "iPad16,5",
                            "marketingName": "iPad Pro M4",
                            "udid": "00008142-LEGACY"
                        ]
                    ],
                    [
                        "identifier": "UUID-SIM",
                        "properties": [
                            "hardware": ["fidelity": "simulated", "productFamily": "iPhone", "udid": "SIM-1"]
                        ]
                    ]
                ]
            ]
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        let devices = IOSDeviceManager.parseDevicectlJSON(data)
        XCTAssertEqual(devices.count, 2)
        XCTAssertEqual(devices[0].id, "00008150-0011052E0152401C")
        XCTAssertEqual(devices[0].name, "iPhone de Younes")
        XCTAssertEqual(devices[0].osVersion, "27.2")
        XCTAssertTrue(devices[0].developerModeEnabled)
        XCTAssertTrue(devices[0].isAvailable)
        XCTAssertFalse(devices[0].isTunnelConnected)
        XCTAssertEqual(devices[0].suggestedGPUArch, "g18p")
        XCTAssertEqual(devices[0].estimatedRAMGB, 12)
        XCTAssertEqual(devices[1].id, "00008142-LEGACY")
        XCTAssertFalse(devices[1].isAvailable)
        XCTAssertTrue(devices[1].isIPad)
    }

    func testIOSSigningStorePreservesCorruptedJSONAndHandlesDeterministicExpiry() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-ios-store-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmp) }

        var utc = Calendar(identifier: .gregorian)
        utc.timeZone = TimeZone(secondsFromGMT: 0)!
        let baseDate = Date(timeIntervalSince1970: 1_760_000_000)
        let sixDaysLater = baseDate.addingTimeInterval(6 * 86_400)
        let exactExpiry = baseDate.addingTimeInterval(365 * 86_400)

        let store = IOSSigningStore(fileURL: tmp)
        let app = IOSInstalledApp(
            titleID: "040015100B514001",
            name: "Mario Wonder",
            version: "1.2.1",
            bundleID: "com.younes.nxnative.040015100b514001",
            deviceUDID: "UDID-1",
            deviceName: "iPhone 17 Pro Max",
            teamID: "66S9WHU9WZ",
            validityDays: 7,
            workspacePath: "/tmp/NxNative.xcworkspace",
            schemeName: "Mario Wonder",
            workDirPath: "/tmp/nonexistent",
            gpuArch: "g18p",
            installedAt: baseDate
        )
        XCTAssertTrue(app.isExpiryEstimated)
        XCTAssertEqual(app.daysRemaining(now: sixDaysLater, calendar: utc), 1)
        XCTAssertTrue(app.isExpiringSoon(now: sixDaysLater, calendar: utc))
        XCTAssertFalse(app.isExpired(now: sixDaysLater, calendar: utc))

        let exactApp = IOSInstalledApp(
            titleID: "0100755017EE0000",
            name: "FANTASY LIFE i",
            version: "2.2.0",
            bundleID: "com.younes.nxnative.0100755017ee0000",
            deviceUDID: "UDID-1",
            deviceName: "iPhone 17 Pro Max",
            teamID: "66S9WHU9WZ",
            validityDays: 7,
            workspacePath: "/tmp/NxNative.xcworkspace",
            schemeName: "FL",
            workDirPath: "/tmp/nonexistent",
            installedAt: baseDate,
            provisioningExpiresAt: exactExpiry
        )
        XCTAssertFalse(exactApp.isExpiryEstimated)
        XCTAssertEqual(exactApp.daysRemaining(now: baseDate, calendar: utc), 365)

        _ = store.record(app)
        XCTAssertEqual(store.loadAll().count, 1)

        // M11 regression: corrupt JSON must NOT be silently overwritten on record()
        try Data("{corrupt json".utf8).write(to: tmp)
        if case .success = store.record(exactApp) {
            XCTFail("Expected record() to fail when store file is corrupted")
        }
        XCTAssertEqual(try String(contentsOf: tmp, encoding: .utf8), "{corrupt json")
    }

    func testIOSDeployerRetryArtifactValidationAndFriendlyErrors() throws {
        // L2: "Developer Mode is enabled" must NOT trigger disabled-mode message
        XCTAssertFalse(
            IOSDeployer.friendlyError(from: "Developer Mode is enabled; error: actual failure", fallback: "fail")
                .contains("disabled")
        )
        XCTAssertTrue(
            IOSDeployer.friendlyError(from: "Developer Mode is disabled on device", fallback: "fail")
                .contains("Developer Mode is disabled")
        )
        XCTAssertTrue(
            IOSDeployer.friendlyError(from: "Connection to device lost during transfer", fallback: "fail")
                .contains("Retry Install")
        )

        // H3: Retry artifact validation rejects mismatched bundleID/version/missing _CodeSignature
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-retry-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let workDir = tmp.appendingPathComponent("0100755017EE0000_ios_build", isDirectory: true)
        let appURL = IOSDeployer.preparedAppURL(in: workDir)
        try FileManager.default.createDirectory(at: appURL.appendingPathComponent("_CodeSignature"), withIntermediateDirectories: true)
        let infoPlist: [String: Any] = ["CFBundleIdentifier": "com.younes.nxnative.0100755017ee0000"]
        let plistData = try PropertyListSerialization.data(fromPropertyList: infoPlist, format: .xml, options: 0)
        try plistData.write(to: appURL.appendingPathComponent("Info.plist"))

        let modDate = (try FileManager.default.attributesOfItem(atPath: appURL.path)[.modificationDate] as? Date) ?? Date()
        let dev = IOSDevice(id: "UDID1", coreDeviceID: "C1", name: "iPhone", marketingName: "iPhone", productType: "iPhone18,2", productFamily: "iPhone", osVersion: "27.2", developerModeEnabled: true, isPaired: true, connectionState: "connected", transportType: "wired")
        let team = AppleSigningTeam(teamID: "TEAM1", displayName: "Dev", isFreeTeam: false)
        let reqV1 = IOSDeployRequest(titleID: "0100755017EE0000", gameName: "FL", version: "2.2.0", workDir: workDir, workspaceURL: tmp, device: dev, team: team, bundleID: "com.younes.nxnative.0100755017ee0000")
        let reqV2 = IOSDeployRequest(titleID: "0100755017EE0000", gameName: "FL", version: "2.3.0", workDir: workDir, workspaceURL: tmp, device: dev, team: team, bundleID: "com.younes.nxnative.0100755017ee0000")

        let art = IOSPreparedArtifact(
            workDirPath: workDir.standardizedFileURL.path,
            titleID: "0100755017EE0000",
            version: "2.2.0",
            bundleID: "com.younes.nxnative.0100755017ee0000",
            teamID: "TEAM1",
            deviceUDID: "UDID1",
            appModificationDate: modDate
        )
        XCTAssertTrue(IOSDeployer.validateRetryArtifact(art, for: reqV1))
        XCTAssertFalse(IOSDeployer.validateRetryArtifact(art, for: reqV2))
    }

    func testStorageManagerRejectsSymlinkDerivedDataAndCleansRealDirectory() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-storage-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let buildDir = tmp.appendingPathComponent("040015100B514001_build", isDirectory: true)
        let shaderDir = buildDir.appendingPathComponent("shader", isDirectory: true)
        let derivedDir = buildDir.appendingPathComponent("xcode-derived-data", isDirectory: true)
        let xcodeProj = buildDir.appendingPathComponent("xcode/DmIOS.xcodeproj", isDirectory: true)
        for d in [shaderDir, derivedDir, xcodeProj] {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        }
        try Data(repeating: 1, count: 8192).write(to: shaderDir.appendingPathComponent("a.metallib"))
        try Data(repeating: 2, count: 16384).write(to: derivedDir.appendingPathComponent("cache.bin"))

        // H1 regression: symlinked build folder MUST be rejected by cleanXcodeDerivedData
        let symlinkBuild = tmp.appendingPathComponent("040015100B514002_build")
        try FileManager.default.createSymbolicLink(at: symlinkBuild, withDestinationURL: buildDir)
        XCTAssertThrowsError(try StorageManager.cleanXcodeDerivedData(in: symlinkBuild))
        XCTAssertTrue(FileManager.default.fileExists(atPath: derivedDir.path))

        let summary = StorageManager.scan(
            games: [],
            buildFoldersByTitleID: ["040015100B514001": buildDir]
        )
        XCTAssertEqual(summary.games.count, 1)
        let item = summary.games[0]
        XCTAssertTrue(item.hasXcodeProject)
        XCTAssertFalse(item.canCleanBuildFolder)
        XCTAssertGreaterThan(item.reclaimableBytes, 0)

        let freed = try StorageManager.cleanXcodeDerivedData(
            in: buildDir,
            expectedBuildIdentity: item.workspaces.first?.folderIdentity,
            expectedDerivedIdentity: item.workspaces.first?.derivedDataIdentity
        )
        XCTAssertGreaterThan(freed, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: derivedDir.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: xcodeProj.path))
    }

    func testShaderStatusInspectorCountsDMROMFSImageEntries() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("nx-img-\(UUID().uuidString).img")
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Minimal DMROMFS1 with 3 entries: root dir (0), "abc_b.metallib" (file), "inputs.tsv" (file)
        let names = Data("abc_b.metallibinputs.tsv".utf8)
        let indexOffset: UInt64 = 32
        let entryCount: UInt64 = 3
        let indexSize: UInt64 = entryCount * 24 + UInt64(names.count)
        var data = Data("DMROMFS1".utf8)
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        appendLE(indexOffset); appendLE(indexSize); appendLE(entryCount)
        // Entry 0: root dir (a=1, b=2, noff=0, nlen=0, type=0, flags=0)
        appendLE(UInt64(1)); appendLE(UInt64(2)); appendLE(UInt32(0)); appendLE(UInt16(0)); data.append(contentsOf: [0, 0])
        // Entry 1: "abc_b.metallib" (len 14, off 0, type 1)
        appendLE(UInt64(0)); appendLE(UInt64(0)); appendLE(UInt32(0)); appendLE(UInt16(14)); data.append(contentsOf: [1, 0])
        // Entry 2: "inputs.tsv" (len 10, off 14, type 1)
        appendLE(UInt64(0)); appendLE(UInt64(0)); appendLE(UInt32(14)); appendLE(UInt16(10)); data.append(contentsOf: [1, 0])
        data.append(names)
        try data.write(to: tmp)

        XCTAssertEqual(ShaderStatusInspector.countMetallibsInDMROMFSImage(at: tmp), 1)
    }

    func testBuildStagePresenterProgressBoundariesAndUpcomingOrder() throws {
        XCTAssertEqual(try XCTUnwrap(BuildStagePresenter.parseDevicectlProgress(from: "42% complete")), 0.42, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(BuildStagePresenter.parseDevicectlProgress(from: "Copying... 65.5%")), 0.655, accuracy: 0.001)
        XCTAssertNil(BuildStagePresenter.parseDevicectlProgress(from: "1000% bogus"))
        XCTAssertNil(BuildStagePresenter.parseDevicectlProgress(from: "Installing application..."))

        // L1: Mac host must still show upcoming Mac app step
        let afterHost = BuildStagePresenter.upcomingSteps(
            afterStage: "Mac host",
            completedStageNames: ["extract", "rewrite", "Mac shaders"],
            targetPlatform: .macApp,
            willDeployToIOSDevice: false
        )
        XCTAssertTrue(afterHost.contains("Package playable Mac .app"))
        XCTAssertFalse(afterHost.contains("Extract game files"))

        // L3: Distinct IDs for duplicate-code issues on different DLC items
        let i1 = GameInspectionIssue(severity: .error, code: "aoc_upgrade_mismatch", title: "Mismatch", detail: "d1", item: "DLC1")
        let i2 = GameInspectionIssue(severity: .error, code: "aoc_upgrade_mismatch", title: "Mismatch", detail: "d2", item: "DLC2")
        XCTAssertNotEqual(i1.id, i2.id)

        // L5: Updater fallback points to Senooy/nxnative
        XCTAssertTrue(AppUpdater.defaultReleasesURL.absoluteString.contains("Senooy/nxnative"))
    }
}
