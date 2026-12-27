import AppKit
import ImageIO
import NxNativeCore
import SwiftUI

// MARK: - Studio Palette

enum StudioPalette {
    static let canvasTop = Color(red: 0.068, green: 0.075, blue: 0.098)
    static let canvasBottom = Color(red: 0.042, green: 0.046, blue: 0.060)
    static let surface = Color(red: 0.106, green: 0.116, blue: 0.145)
    static let surfaceElevated = Color(red: 0.138, green: 0.150, blue: 0.186)
    static let slotWell = Color(red: 0.060, green: 0.066, blue: 0.084)
    static let border = Color.white.opacity(0.09)
    static let borderBright = Color.white.opacity(0.18)

    static let switch2Top = Color(red: 0.88, green: 0.15, blue: 0.23)
    static let switch2Mid = Color(red: 0.74, green: 0.10, blue: 0.18)
    static let switch2Bottom = Color(red: 0.52, green: 0.06, blue: 0.12)

    static let switch1Top = Color(red: 0.25, green: 0.27, blue: 0.32)
    static let switch1Mid = Color(red: 0.18, green: 0.20, blue: 0.24)
    static let switch1Bottom = Color(red: 0.11, green: 0.12, blue: 0.15)

    static let copperPin = Color(red: 0.85, green: 0.67, blue: 0.34)
    static let cyanGlow = Color(red: 0.22, green: 0.78, blue: 0.98)
    static let emeraldGlow = Color(red: 0.20, green: 0.85, blue: 0.56)
    static let amberGlow = Color(red: 0.98, green: 0.68, blue: 0.22)
    static let violetGlow = Color(red: 0.66, green: 0.45, blue: 0.98)

    /// High-contrast dark ink (> 9:1 WCAG AAA) paired with bright luminous accents (`cyanGlow`, `emeraldGlow`, `amberGlow`).
    static let inkOnBright = Color(red: 0.04, green: 0.05, blue: 0.08)
}

// MARK: - Asynchronous Downsampled Artwork Cache (eliminates synchronous disk I/O in SwiftUI body)

@MainActor
final class CartridgeArtworkCache {
    static let shared = CartridgeArtworkCache()

    private let cache: NSCache<NSString, NSImage> = {
        let c = NSCache<NSString, NSImage>()
        c.countLimit = 120
        c.totalCostLimit = 64 * 1024 * 1024
        return c
    }()

    private init() {}

    func cached(path: String, revision: Int, maxPixelSize: Int) -> NSImage? {
        let key = Self.cacheKey(path: path, revision: revision, maxPixelSize: maxPixelSize)
        return cache.object(forKey: key as NSString)
    }

    func load(path: String, revision: Int, maxPixelSize: Int) async -> NSImage? {
        let key = Self.cacheKey(path: path, revision: revision, maxPixelSize: maxPixelSize)
        if let hit = cache.object(forKey: key as NSString) {
            return hit
        }
        let decoded: NSImage? = await Task.detached(priority: .utility) {
            Self.decodeDownsampled(path: path, maxPixelSize: maxPixelSize)
        }.value
        if let decoded {
            let cost = Int(decoded.size.width * decoded.size.height * 4)
            cache.setObject(decoded, forKey: key as NSString, cost: max(cost, 4096))
        }
        return decoded
    }

    private static func cacheKey(path: String, revision: Int, maxPixelSize: Int) -> String {
        let mtime = (try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date)?
            .timeIntervalSince1970 ?? 0
        return "\(path)#\(revision)#\(Int(mtime))#\(maxPixelSize)"
    }

    private nonisolated static func decodeDownsampled(path: String, maxPixelSize: Int) -> NSImage? {
        let url = URL(fileURLWithPath: path)
        if let src = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) {
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceThumbnailMaxPixelSize: max(64, maxPixelSize)
            ]
            if let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
                return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
            }
        }
        return NSImage(contentsOfFile: path)
    }
}

// MARK: - Studio Canvas Background

struct StudioCanvasBackground: View {
    var accent: Color = StudioPalette.switch2Top

    var body: some View {
        ZStack {
            LinearGradient(
                colors: [StudioPalette.canvasTop, StudioPalette.canvasBottom],
                startPoint: .top,
                endPoint: .bottom
            )
            RadialGradient(
                colors: [accent.opacity(0.12), .clear],
                center: .topLeading,
                startRadius: 20,
                endRadius: 560
            )
            RadialGradient(
                colors: [StudioPalette.cyanGlow.opacity(0.06), .clear],
                center: .bottomTrailing,
                startRadius: 10,
                endRadius: 480
            )
        }
        .ignoresSafeArea()
    }
}

// MARK: - Authentic Nintendo Switch / Switch 2 Cartridge Silhouette

struct CartridgeShellShape: InsettableShape {
    var insetAmount: CGFloat = 0

    func inset(by amount: CGFloat) -> CartridgeShellShape {
        var copy = self
        copy.insetAmount += amount
        return copy
    }

    func path(in rect: CGRect) -> Path {
        let r = rect.insetBy(dx: insetAmount, dy: insetAmount)
        guard r.width > 4, r.height > 4 else { return Path() }

        let topRadius = min(r.width * 0.085, 16)
        let botLeftRadius = min(r.width * 0.06, 11)
        let chamfer = min(r.width * 0.125, 22)
        let notchTopY = r.minY + r.height * 0.135
        let notchBotY = r.minY + r.height * 0.215
        let notchDepth = min(r.width * 0.022, 3.5)

        var p = Path()
        p.move(to: CGPoint(x: r.minX + topRadius, y: r.minY))
        p.addLine(to: CGPoint(x: r.maxX - topRadius, y: r.minY))
        p.addQuadCurve(to: CGPoint(x: r.maxX, y: r.minY + topRadius), control: CGPoint(x: r.maxX, y: r.minY))
        p.addLine(to: CGPoint(x: r.maxX, y: notchTopY))
        p.addLine(to: CGPoint(x: r.maxX - notchDepth, y: notchTopY + notchDepth))
        p.addLine(to: CGPoint(x: r.maxX - notchDepth, y: notchBotY - notchDepth))
        p.addLine(to: CGPoint(x: r.maxX, y: notchBotY))
        p.addLine(to: CGPoint(x: r.maxX, y: r.maxY - chamfer))
        p.addLine(to: CGPoint(x: r.maxX - chamfer, y: r.maxY))
        p.addLine(to: CGPoint(x: r.minX + botLeftRadius, y: r.maxY))
        p.addQuadCurve(to: CGPoint(x: r.minX, y: r.maxY - botLeftRadius), control: CGPoint(x: r.minX, y: r.maxY))
        p.addLine(to: CGPoint(x: r.minX, y: notchBotY))
        p.addLine(to: CGPoint(x: r.minX + notchDepth, y: notchBotY - notchDepth))
        p.addLine(to: CGPoint(x: r.minX + notchDepth, y: notchTopY + notchDepth))
        p.addLine(to: CGPoint(x: r.minX, y: notchTopY))
        p.addLine(to: CGPoint(x: r.minX, y: r.minY + topRadius))
        p.addQuadCurve(to: CGPoint(x: r.minX + topRadius, y: r.minY), control: CGPoint(x: r.minX, y: r.minY))
        p.closeSubpath()
        return p
    }
}

// MARK: - Physical Game Cartridge View

enum CartridgeSize {
    case mini
    case shelf
    case hero
    case workbench

    var dimensions: CGSize {
        switch self {
        case .mini: return CGSize(width: 56, height: 76)
        case .shelf: return CGSize(width: 176, height: 236)
        case .hero: return CGSize(width: 186, height: 252)
        case .workbench: return CGSize(width: 214, height: 288)
        }
    }

    var pixelTarget: Int {
        switch self {
        case .mini: return 140
        case .shelf: return 380
        case .hero: return 420
        case .workbench: return 460
        }
    }

    var isCompact: Bool { self == .mini }
}

enum CartridgeLED: Equatable {
    case ready
    case running
    case building
    case updateAvailable
    case error
    case blank

    var color: Color {
        switch self {
        case .ready: return StudioPalette.emeraldGlow
        case .running: return Color.green
        case .building: return StudioPalette.cyanGlow
        case .updateAvailable: return StudioPalette.amberGlow
        case .error: return Color.red
        case .blank: return Color.white.opacity(0.22)
        }
    }
}

struct GameCartridgeView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let title: String
    var versionText: String = ""
    var isSwitch2: Bool = false
    var isBlank: Bool = false
    /// Optional already-decoded artwork (e.g. from `inspectionIcon` or `buildDetectedIcon`).
    var artwork: NSImage? = nil
    /// Optional artwork file path loaded asynchronously through `CartridgeArtworkCache`.
    var artworkPath: String? = nil
    var artworkRevision: Int = 0
    var statusLED: CartridgeLED = .ready
    var hasMac: Bool = false
    var hasIOS: Bool = false
    var size: CartridgeSize = .shelf
    var isHovered: Bool = false
    var isSelected: Bool = false
    var isPressing: Bool = false

    @State private var loadedArtwork: NSImage?

    private var dims: CGSize { size.dimensions }

    private var effectiveArtwork: NSImage? {
        if let artwork { return artwork }
        if let loadedArtwork { return loadedArtwork }
        if let artworkPath {
            return CartridgeArtworkCache.shared.cached(
                path: artworkPath,
                revision: artworkRevision,
                maxPixelSize: size.pixelTarget
            )
        }
        return nil
    }

    private var loadTaskID: String {
        "\(artworkPath ?? "")#\(artworkRevision)#\(size.pixelTarget)"
    }

    private var shellGradient: LinearGradient {
        if isBlank {
            return LinearGradient(
                colors: [Color.white.opacity(0.11), Color.white.opacity(0.045)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        if isSwitch2 {
            return LinearGradient(
                colors: [StudioPalette.switch2Top, StudioPalette.switch2Mid, StudioPalette.switch2Bottom],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        return LinearGradient(
            colors: [StudioPalette.switch1Top, StudioPalette.switch1Mid, StudioPalette.switch1Bottom],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    var body: some View {
        let shape = CartridgeShellShape()
        let padX: CGFloat = size.isCompact ? 5 : 13
        let topGripH: CGFloat = size.isCompact ? 9 : 22
        let bottomLipH: CGFloat = size.isCompact ? 11 : 30

        ZStack {
            shape.fill(shellGradient)

            shape.fill(
                LinearGradient(
                    colors: [Color.white.opacity(isBlank ? 0.06 : 0.14), .clear, Color.black.opacity(0.22)],
                    startPoint: .leading,
                    endPoint: .trailing
                )
            )

            VStack(spacing: 0) {
                topGripRidges
                    .frame(height: topGripH)

                recessedStickerWell
                    .padding(.horizontal, padX)

                bottomEmbossedLip
                    .frame(height: bottomLipH)
                    .padding(.horizontal, padX)
            }

            if !size.isCompact {
                VStack {
                    Spacer()
                    contactPinsBar
                        .padding(.bottom, 2)
                        .padding(.trailing, 14)
                }
            }

            if isPressing && !reduceMotion {
                PressingScanOverlay()
                    .clipShape(shape)
                    .allowsHitTesting(false)
            }

            shape.strokeBorder(
                LinearGradient(
                    colors: [
                        isSelected ? StudioPalette.cyanGlow.opacity(0.95) : Color.white.opacity(isHovered ? 0.42 : 0.24),
                        Color.white.opacity(0.06),
                        Color.black.opacity(0.45)
                    ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                ),
                lineWidth: isSelected ? 2 : 1
            )
        }
        .frame(width: dims.width, height: dims.height)
        .shadow(
            color: (isSelected ? StudioPalette.cyanGlow : (isSwitch2 && !isBlank ? StudioPalette.switch2Top : Color.black))
                .opacity(isSelected ? 0.35 : (isHovered ? 0.42 : 0.32)),
            radius: isHovered || isSelected ? 16 : 10,
            x: 0,
            y: isHovered ? 10 : 6
        )
        .scaleEffect(isHovered && !reduceMotion ? 1.03 : 1.0)
        .rotation3DEffect(
            .degrees(isHovered && !reduceMotion ? -3.5 : 0),
            axis: (x: 1, y: -0.6, z: 0),
            perspective: 0.65
        )
        .animation(reduceMotion ? nil : .spring(response: 0.28, dampingFraction: 0.78), value: isHovered)
        .animation(reduceMotion ? nil : .spring(response: 0.28, dampingFraction: 0.8), value: isSelected)
        .task(id: loadTaskID) {
            guard artwork == nil, let path = artworkPath, !path.isEmpty else {
                loadedArtwork = nil
                return
            }
            loadedArtwork = await CartridgeArtworkCache.shared.load(
                path: path,
                revision: artworkRevision,
                maxPixelSize: size.pixelTarget
            )
        }
    }

    private var topGripRidges: some View {
        let count = size.isCompact ? 2 : 3
        let ridgeW = dims.width * 0.44
        return VStack(spacing: size.isCompact ? 1.5 : 2.5) {
            ForEach(0..<count, id: \.self) { _ in
                Capsule()
                    .fill(Color.black.opacity(isBlank ? 0.2 : 0.38))
                    .frame(width: ridgeW, height: size.isCompact ? 1.2 : 2)
                    .overlay(
                        Capsule()
                            .stroke(Color.white.opacity(0.14), lineWidth: 0.5)
                            .offset(y: 0.5)
                    )
            }
        }
    }

    private var recessedStickerWell: some View {
        let corner: CGFloat = size.isCompact ? 4 : 9
        return ZStack {
            RoundedRectangle(cornerRadius: corner, style: .continuous)
                .fill(StudioPalette.slotWell)

            if isBlank {
                VStack(spacing: 8) {
                    Image(systemName: "plus.circle.dashed")
                        .font(.system(size: size.isCompact ? 16 : 34, weight: .light))
                        .foregroundStyle(Color.white.opacity(0.45))
                    if !size.isCompact {
                        Text("Drop Game File")
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(.white.opacity(0.82))
                        Text(".nup · .nsp · .xci · dump")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.white.opacity(0.45))
                    }
                }
                .padding(8)
            } else if let img = effectiveArtwork {
                Image(nsImage: img)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
            } else {
                ZStack {
                    LinearGradient(
                        colors: [
                            isSwitch2 ? StudioPalette.switch2Top.opacity(0.55) : StudioPalette.cyanGlow.opacity(0.32),
                            StudioPalette.slotWell
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                    VStack(spacing: 6) {
                        Image(systemName: "gamecontroller.fill")
                            .font(.system(size: size.isCompact ? 16 : 30))
                            .foregroundStyle(.white.opacity(0.75))
                        if !size.isCompact {
                            Text(title)
                                .font(.caption.weight(.bold))
                                .foregroundStyle(.white.opacity(0.9))
                                .multilineTextAlignment(.center)
                                .lineLimit(3)
                                .padding(.horizontal, 8)
                        }
                    }
                }
            }

            if !isBlank && !size.isCompact {
                VStack {
                    HStack(spacing: 4) {
                        Text(isSwitch2 ? "SWITCH 2" : "SWITCH")
                            .font(.system(size: 8.5, weight: .heavy, design: .rounded))
                            .tracking(0.6)
                            .foregroundStyle(.white)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2.5)
                            .background(
                                isSwitch2 ? StudioPalette.switch2Top.opacity(0.94) : Color.black.opacity(0.76),
                                in: RoundedRectangle(cornerRadius: 4, style: .continuous)
                            )
                        Spacer()
                        if !versionText.isEmpty {
                            Text(versionText)
                                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.94))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 2)
                                .background(Color.black.opacity(0.70), in: RoundedRectangle(cornerRadius: 4))
                        }
                    }
                    .padding(6)
                    Spacer()
                }
            }

            if !isBlank {
                LinearGradient(
                    colors: [
                        Color.white.opacity(isHovered ? 0.22 : 0.11),
                        Color.white.opacity(0.03),
                        .clear,
                        Color.black.opacity(0.15)
                    ],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
                .allowsHitTesting(false)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: corner, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: corner, style: .continuous)
                .strokeBorder(Color.black.opacity(0.55), lineWidth: size.isCompact ? 0.8 : 1.5)
        )
        .shadow(color: Color.black.opacity(0.35), radius: 2, x: 0, y: 1)
    }

    private var bottomEmbossedLip: some View {
        HStack(spacing: 5) {
            if size.isCompact {
                Circle()
                    .fill(statusLED.color)
                    .frame(width: 5, height: 5)
                    .shadow(color: statusLED.color.opacity(0.8), radius: 3)
                Spacer()
                Text(isSwitch2 ? "S2" : "S1")
                    .font(.system(size: 7.5, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.55))
            } else {
                Text(isBlank ? "BLANK" : (isSwitch2 ? "NX-S2" : "NX-S1"))
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(Color.white.opacity(0.52))

                Image(systemName: "arrowtriangle.down.fill")
                    .font(.system(size: 6.5))
                    .foregroundStyle(Color.white.opacity(0.35))

                Spacer()

                if hasMac {
                    Image(systemName: "laptopcomputer")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.76))
                }
                if hasIOS {
                    Image(systemName: "iphone")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(StudioPalette.cyanGlow)
                }

                Circle()
                    .fill(statusLED.color)
                    .frame(width: 7, height: 7)
                    .shadow(color: statusLED.color.opacity(0.85), radius: 4)
                    .padding(.trailing, 8)
            }
        }
    }

    private var contactPinsBar: some View {
        HStack(spacing: 3) {
            ForEach(0..<8, id: \.self) { _ in
                RoundedRectangle(cornerRadius: 0.8)
                    .fill(StudioPalette.copperPin.opacity(isBlank ? 0.25 : 0.72))
                    .frame(width: 7, height: 2.5)
            }
        }
    }
}

// MARK: - Time-Driven Pressing Scan Overlay (never stalls on reappearance; respects Reduce Motion)

private struct PressingScanOverlay: View {
    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
            let cycle = 1.8
            let t = context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: cycle) / cycle
            let pos = -0.35 + t * 1.35
            GeometryReader { geo in
                LinearGradient(
                    colors: [.clear, StudioPalette.cyanGlow.opacity(0.32), Color.white.opacity(0.28), .clear],
                    startPoint: .top,
                    endPoint: .bottom
                )
                .frame(height: geo.size.height * 0.35)
                .offset(y: pos * geo.size.height)
            }
        }
    }
}

// MARK: - Machined Shelf Ledge

struct CartridgeShelfLedge: View {
    var body: some View {
        VStack(spacing: 0) {
            Rectangle()
                .fill(
                    LinearGradient(
                        colors: [Color.white.opacity(0.16), Color.white.opacity(0.04)],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                )
                .frame(height: 1)
            Rectangle()
                .fill(
                    LinearGradient(
                        colors: [Color.black.opacity(0.45), .clear],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .frame(height: 8)
        }
    }
}

// MARK: - Snap-in Expansion Chip (Update / DLC Module)

struct ExpansionChipSlotView: View {
    let title: String
    let subtitle: String
    let accentColor: Color
    let symbol: String
    var isDisabled: Bool = false
    var disabledReason: String? = nil
    @Binding var isTargeted: Bool
    let values: [String]
    let onBrowse: () -> Void
    let onRemove: (String) -> Void
    let onDropURLs: @MainActor ([URL]) -> Void

    private var isPopulated: Bool { !values.isEmpty }

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 3) {
                ForEach(0..<5, id: \.self) { _ in
                    RoundedRectangle(cornerRadius: 1)
                        .fill(isPopulated && !isDisabled ? StudioPalette.copperPin : Color.white.opacity(0.14))
                        .frame(width: 4, height: 6)
                }
            }
            .padding(.horizontal, 6)
            .frame(maxHeight: .infinity)
            .background(Color.black.opacity(0.35))

            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 7) {
                    Circle()
                        .fill(isPopulated && !isDisabled ? accentColor : Color.white.opacity(0.2))
                        .frame(width: 7, height: 7)
                        .shadow(color: isPopulated && !isDisabled ? accentColor.opacity(0.85) : .clear, radius: 4)
                    Label(title, systemImage: symbol)
                        .font(.caption.weight(.semibold))
                    Spacer()
                    if !isDisabled {
                        Button(isPopulated ? "Add…" : "Browse…", action: onBrowse)
                            .controlSize(.mini)
                            .buttonStyle(.bordered)
                    }
                }

                if isDisabled {
                    Text(disabledReason ?? "Not used for this format")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .padding(.vertical, 4)
                } else if values.isEmpty {
                    Button(action: onBrowse) {
                        HStack {
                            Text("Drop \(subtitle) here")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                        }
                        .padding(.vertical, 6)
                    }
                    .buttonStyle(.plain)
                } else {
                    VStack(alignment: .leading, spacing: 5) {
                        ForEach(values, id: \.self) { path in
                            HStack(spacing: 6) {
                                Image(systemName: "memorychip.fill")
                                    .font(.caption2)
                                    .foregroundStyle(accentColor)
                                Text(URL(fileURLWithPath: path).lastPathComponent)
                                    .font(.caption.monospaced())
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .help(path)
                                Spacer()
                                Button {
                                    onRemove(path)
                                } label: {
                                    Image(systemName: "xmark.circle.fill")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(accentColor.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                        }
                    }
                }
            }
            .padding(10)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .opacity(isDisabled ? 0.6 : 1.0)
        .background(
            isTargeted && !isDisabled ? accentColor.opacity(0.18) : StudioPalette.surface,
            in: RoundedRectangle(cornerRadius: 11, style: .continuous)
        )
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(
                    isTargeted && !isDisabled ? accentColor : (isPopulated && !isDisabled ? accentColor.opacity(0.45) : StudioPalette.border),
                    style: StrokeStyle(lineWidth: isTargeted && !isDisabled ? 2 : 1, dash: isPopulated || isDisabled ? [] : [5])
                )
        )
        .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
            guard !isDisabled else { return false }
            DropURLCollector.collect(from: providers, completion: onDropURLs)
            return true
        }
    }
}

// MARK: - Device Hardware Silhouette Badge

struct HandheldSilhouetteView: View {
    let isIPad: Bool
    let isOnline: Bool
    var size: CGFloat = 46

    var body: some View {
        let w = isIPad ? size * 0.82 : size * 0.56
        let h = size
        let corner = isIPad ? 7.0 : 9.0

        ZStack {
            RoundedRectangle(cornerRadius: corner, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [Color(white: 0.24), Color(white: 0.12)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: corner, style: .continuous)
                        .strokeBorder(Color.white.opacity(0.28), lineWidth: 1)
                )

            RoundedRectangle(cornerRadius: corner - 2, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: isOnline
                            ? [StudioPalette.cyanGlow.opacity(0.35), StudioPalette.violetGlow.opacity(0.22), Color.black.opacity(0.8)]
                            : [Color.white.opacity(0.06), Color.black.opacity(0.85)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .padding(2.5)

            VStack {
                Capsule()
                    .fill(Color.black)
                    .frame(width: isIPad ? 4 : w * 0.36, height: isIPad ? 4 : 3.5)
                    .padding(.top, 5)
                Spacer()
                if isOnline {
                    Circle()
                        .fill(StudioPalette.emeraldGlow)
                        .frame(width: 5, height: 5)
                        .shadow(color: StudioPalette.emeraldGlow, radius: 3)
                        .padding(.bottom, 5)
                }
            }
        }
        .frame(width: w, height: h)
        .shadow(color: isOnline ? StudioPalette.cyanGlow.opacity(0.22) : .black.opacity(0.35), radius: 8, y: 4)
    }
}

// MARK: - Studio Surface Modifier

extension View {
    func studioCard(
        borderColor: Color = StudioPalette.border,
        cornerRadius: CGFloat = 14
    ) -> some View {
        self
            .background(StudioPalette.surface.opacity(0.92), in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(borderColor, lineWidth: 1)
            )
    }
}
