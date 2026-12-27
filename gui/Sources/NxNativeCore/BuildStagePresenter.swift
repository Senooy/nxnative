import Foundation

/// Translates low-level `scripts/build_ipa_from_nsp.py` stage/step names and iOS deployment phases
/// into clear, plain-language titles and explanations for everyday users.
public struct HumanBuildStage: Equatable, Sendable {
    public let title: String
    public let explanation: String
    public let indeterminateHint: String?
    public let symbolName: String

    public init(title: String, explanation: String, indeterminateHint: String? = nil, symbolName: String) {
        self.title = title
        self.explanation = explanation
        self.indeterminateHint = indeterminateHint
        self.symbolName = symbolName
    }
}

public enum BuildStagePresenter {
    public static func describe(stageName: String, stepName: String = "") -> HumanBuildStage {
        let raw = stageName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let step = stepName.trimmingCharacters(in: .whitespacesAndNewlines)

        if raw.contains("decompress") || raw.contains("nsz") {
            return HumanBuildStage(
                title: "Decompressing game files",
                explanation: "Expanding compressed NSZ archives before extraction.",
                indeterminateHint: "Decompressing large archives — usually takes 1–2 minutes.",
                symbolName: "arrow.up.left.and.arrow.down.right"
            )
        }
        if raw.contains("build id") {
            return HumanBuildStage(
                title: "Identifying game version",
                explanation: "Reading executable IDs to match known game settings.",
                symbolName: "tag"
            )
        }
        if raw.contains("survey") {
            return HumanBuildStage(
                title: "Inspecting game structure",
                explanation: "Analyzing code modules, SDK version, and graphics API.",
                symbolName: "doc.text.magnifyingglass"
            )
        }
        if raw.contains("check ") && raw.contains("files") {
            return HumanBuildStage(
                title: "Verifying game files",
                explanation: "Checking extracted files for integrity before processing.",
                symbolName: "checkmark.shield"
            )
        }
        if raw.contains("stage") && raw.contains("dlc") {
            return HumanBuildStage(
                title: "Preparing DLC files",
                explanation: "Grouping add-on content with the base game.",
                symbolName: "puzzlepiece.extension"
            )
        }
        if raw.contains("extract") || raw.contains("unpack") || raw.contains("romfs") {
            let isDLC = raw.contains("dlc")
            return HumanBuildStage(
                title: isDLC ? "Extracting DLC content" : "Extracting game files",
                explanation: step.isEmpty
                    ? (isDLC ? "Unpacking add-on content onto disk." : "Unpacking the game archive, updates, and DLC onto disk.")
                    : "Unpacking \(step) onto disk.",
                indeterminateHint: "Large games (15–30 GB) can take 1–2 minutes to extract.",
                symbolName: "archivebox"
            )
        }
        if raw.contains("rewrite") {
            let modNote = step.isEmpty ? "the game executable" : "module \(step)"
            return HumanBuildStage(
                title: "Adapting game code for Apple Silicon",
                explanation: "Converting \(modNote) so it runs natively on Mac & iPhone without emulation.",
                indeterminateHint: "Working normally — large Unreal Engine games (80–120 MB binaries) can take 3–6 minutes on this step without moving the bar.",
                symbolName: "cpu"
            )
        }
        if raw.contains("ue shader") {
            return HumanBuildStage(
                title: "Decoding Unreal Engine shaders",
                explanation: "Extracting graphics shaders from Unreal Engine shader libraries.",
                indeterminateHint: "Scanning Unreal Engine shader tables — usually 30–90 seconds.",
                symbolName: "sparkles"
            )
        }
        if raw.contains("capture") {
            return HumanBuildStage(
                title: "Capturing runtime shaders & code",
                explanation: "Briefly running the game engine to discover dynamic shaders or modules.",
                indeterminateHint: "Automated discovery step — completes automatically.",
                symbolName: "waveform.path.ecg"
            )
        }
        if raw.contains("address") || raw.contains("heap") || raw.contains("memory") {
            return HumanBuildStage(
                title: "Checking memory layout",
                explanation: "Measuring how the game allocates RAM so it stays stable on macOS and iOS.",
                indeterminateHint: "Quick automated check — usually finishes in under 30 seconds.",
                symbolName: "memorychip"
            )
        }
        if raw.contains("shader split") || raw.contains("split") {
            return HumanBuildStage(
                title: "Scanning graphics shaders",
                explanation: "Finding every graphics shader inside the game archives.",
                indeterminateHint: "Reading game archives — usually under 1 minute.",
                symbolName: "magnifyingglass"
            )
        }
        if raw.contains("shader") {
            let platform = raw.contains("ios") ? "iPhone & iPad" : (raw.contains("mac") ? "Mac" : "Apple Metal")
            return HumanBuildStage(
                title: "Compiling graphics shaders for \(platform)",
                explanation: step.isEmpty
                    ? "Translating Switch shaders into Apple Metal. Previously compiled shaders are reused automatically."
                    : "Translating Switch shaders into Apple Metal (\(step)).",
                indeterminateHint: "Compiling shaders in parallel across all CPU cores.",
                symbolName: "sparkles"
            )
        }
        if raw.contains("pipeline") || raw.contains("pso") || raw.contains("prewarm") || raw.contains("prebake") {
            return HumanBuildStage(
                title: "Prebuilding GPU graphics cache",
                explanation: "Precompiling GPU pipelines for your device so gameplay runs smoothly without first-time stutters.",
                indeterminateHint: "Heavy step that runs once per game — future builds reuse this cache.",
                symbolName: "bolt.fill"
            )
        }
        if raw.contains("60 fps") {
            return HumanBuildStage(
                title: "Applying 60 fps patch",
                explanation: "Preparing frame-rate patch data for this game.",
                symbolName: "gauge.with.needle"
            )
        }
        if raw.contains("xcode") {
            return HumanBuildStage(
                title: "Preparing iPhone app package",
                explanation: "Assembling the game data, Metal shaders, and GPU cache into an iOS project.",
                indeterminateHint: "Assembling resources and copying game files into the iOS project.",
                symbolName: "hammer"
            )
        }
        if raw == "mac host" {
            return HumanBuildStage(
                title: "Compiling Mac runtime",
                explanation: "Building the native macOS host engine for this game.",
                indeterminateHint: "Usually takes 10–30 seconds.",
                symbolName: "wrench.and.screwdriver"
            )
        }
        if raw.contains("ipa") || raw.contains("mac app") || raw.contains("app build") {
            let label = raw.contains("ipa") ? "Packaging unsigned .ipa" : "Packaging final app"
            return HumanBuildStage(
                title: label,
                explanation: "Bundling the native engine, shaders, and game data into your playable app.",
                indeterminateHint: "Almost finished — assembling the final bundle.",
                symbolName: "shippingbox"
            )
        }
        if raw.hasPrefix("pack ") {
            let isDLC = raw.contains("dlc")
            return HumanBuildStage(
                title: isDLC ? "Packing DLC archive" : "Packing game archive",
                explanation: "Consolidating extracted game files for fast loading.",
                indeterminateHint: "Writing consolidated game data to disk.",
                symbolName: "shippingbox"
            )
        }
        if raw.isEmpty || raw.contains("starting") {
            return HumanBuildStage(
                title: "Starting build",
                explanation: "Validating paths and initializing the build pipeline.",
                symbolName: "play.circle"
            )
        }
        return HumanBuildStage(
            title: stageName,
            explanation: step.isEmpty ? "Processing game data." : step,
            symbolName: "gearshape.2"
        )
    }

    public static func describe(deployPhase: IOSDeployPhase, deviceName: String, bundleSizeText: String? = nil) -> HumanBuildStage {
        switch deployPhase {
        case .preparing:
            return HumanBuildStage(
                title: "Preparing iOS installation",
                explanation: "Locating the prepared Xcode project and Apple signing settings.",
                symbolName: "checklist"
            )
        case .buildingAndSigning:
            return HumanBuildStage(
                title: "Signing app with your Apple Account",
                explanation: "Compiling the iOS app wrapper and signing it for \(deviceName).",
                indeterminateHint: "Usually takes 15–45 seconds.",
                symbolName: "signature"
            )
        case .installing:
            let sizePart = bundleSizeText.map { " (\($0))" } ?? ""
            return HumanBuildStage(
                title: "Copying game to \(deviceName)",
                explanation: "Transferring the signed app\(sizePart) to your device. Your Mac stays awake automatically.",
                indeterminateHint: "Transfer speed depends on USB cable (USB 3 is ~10x faster than USB 2) or Wi-Fi.",
                symbolName: "iphone.and.arrow.forward"
            )
        case .launching:
            return HumanBuildStage(
                title: "Opening game on \(deviceName)",
                explanation: "Launching the newly installed game on your device.",
                symbolName: "play.fill"
            )
        case .completed:
            return HumanBuildStage(
                title: "Installed on \(deviceName)",
                explanation: "Ready to play directly from your home screen.",
                symbolName: "checkmark.circle.fill"
            )
        }
    }

    /// Canonical pipeline rank shared between stage descriptions and upcoming-milestone filtering (L1).
    private static func stageRank(for rawStageName: String) -> Int {
        let raw = rawStageName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw.isEmpty || raw.contains("starting") || raw.contains("build id") || raw.contains("decompress") || raw.contains("survey") {
            return 0
        }
        if raw.contains("extract") || raw.contains("unpack") || raw.contains("stage") || raw.contains("check ") || raw.hasPrefix("pack ") {
            return 1
        }
        if raw.contains("rewrite") || raw.contains("address") || raw.contains("heap") || raw.contains("nro capture") {
            return 2
        }
        if raw.contains("shader split") || raw.contains("ue shader") || raw.contains("glslc") || raw.contains("shader capture") {
            return 3
        }
        if raw.contains("shader") {
            return 4
        }
        if raw.contains("jit capture") || raw == "mac host" || raw.contains("60 fps") {
            return 5
        }
        if raw.contains("pipeline") || raw.contains("pso") || raw.contains("prewarm") || raw.contains("prebake") {
            return 6
        }
        if raw.contains("xcode") || raw.contains("mac app") || raw.contains("ipa") || raw.contains("app build") {
            return 7
        }
        return 2
    }

    /// Returns the remaining high-level milestones after `currentStageName`, excluding any milestone whose
    /// rank was already completed (L1).
    public static func upcomingSteps(
        afterStage currentStageName: String,
        completedStageNames: [String] = [],
        targetPlatform: BuildPlatform,
        willDeployToIOSDevice: Bool,
        deviceName: String? = nil
    ) -> [String] {
        let currentRank = stageRank(for: currentStageName)
        let completedRanks = Set(completedStageNames.map(stageRank(for:)))

        let devLabel = deviceName ?? "iPhone / iPad"
        var milestones: [(rank: Int, label: String)] = [
            (1, "Extract game files"),
            (2, "Adapt game code for Apple Silicon"),
            (3, "Scan graphics shaders"),
            (4, targetPlatform == .ios ? "Compile Metal shaders for iPhone & iPad" : "Compile Metal shaders for Mac"),
        ]
        if targetPlatform == .ios {
            milestones.append((6, "Prebuild GPU cache (if enabled)"))
            milestones.append((7, willDeployToIOSDevice ? "Prepare iPhone app package" : "Package unsigned .ipa"))
            if willDeployToIOSDevice {
                milestones.append((8, "Sign app with your Apple Account"))
                milestones.append((9, "Copy & install on \(devLabel)"))
            }
        } else {
            milestones.append((5, "Compile Mac runtime"))
            milestones.append((6, "Prebuild GPU cache (if enabled)"))
            milestones.append((7, "Package playable Mac .app"))
        }

        return milestones
            .filter { $0.rank > currentRank && !completedRanks.contains($0.rank) }
            .map(\.label)
    }

    /// Extracts a `0.0...1.0` progress fraction from a `devicectl device install app` output line
    /// (e.g. `42% complete`, `Copying... 65%`, `Installing (80%)`), rejecting bogus values like `1000%` (L2).
    public static func parseDevicectlProgress(from line: String) -> Double? {
        guard let range = line.range(of: #"(?<![0-9.])(\d{1,3}(?:\.\d+)?)\s*%"#, options: .regularExpression) else {
            return nil
        }
        let numText = line[range]
            .replacingOccurrences(of: "%", with: "")
            .trimmingCharacters(in: .whitespaces)
        guard let pct = Double(numText), pct >= 0, pct <= 100 else { return nil }
        return pct / 100.0
    }

    /// Formats a duration in seconds into a readable short label (`12s`, `3m 45s`, `1h 05m`).
    public static func formatDuration(_ seconds: TimeInterval) -> String {
        let total = max(0, Int(seconds.rounded()))
        let hours = total / 3600
        let mins = (total % 3600) / 60
        let secs = total % 60
        if hours > 0 {
            return String(format: "%dh %02dm", hours, mins)
        }
        if mins > 0 {
            return String(format: "%dm %02ds", mins, secs)
        }
        return "\(secs)s"
    }
}
