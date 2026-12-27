import AppKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor
func pickGameIconImage(for gameName: String) -> URL? {
    let panel = NSOpenPanel()
    panel.title = "Choose Icon for \(gameName)"
    panel.message = "Select a PNG, JPEG, WebP, HEIC, TIFF, or ICNS image. Non-square images are cropped to their center square."
    panel.prompt = "Set Icon"
    panel.canChooseFiles = true
    panel.canChooseDirectories = false
    panel.allowsMultipleSelection = false
    panel.allowedContentTypes = [.image, .icns]
    return panel.runModal() == .OK ? panel.url : nil
}

struct GameArtworkView: View {
    let iconURL: URL?
    var iconModificationDate: Date? = nil
    var revision: Int = 0
    let size: CGFloat

    @State private var loadedImage: NSImage?

    private var taskKey: String {
        "\(iconURL?.path ?? "")#\(iconModificationDate?.timeIntervalSince1970 ?? 0)#\(revision)#\(Int(size * 2))"
    }

    var body: some View {
        let img = loadedImage ?? iconURL.flatMap {
            CartridgeArtworkCache.shared.cached(path: $0.path, revision: revision, maxPixelSize: Int(size * 2))
        }
        Group {
            if let img {
                Image(nsImage: img)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fit)
            } else {
                ZStack {
                    RoundedRectangle(cornerRadius: size * 0.18, style: .continuous)
                        .fill(LinearGradient(
                            colors: [.accentColor.opacity(0.25), .secondary.opacity(0.15)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ))
                    Image(systemName: "gamecontroller.fill")
                        .font(.system(size: size * 0.38))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: size * 0.18, style: .continuous))
        .shadow(color: .black.opacity(0.14), radius: 4, y: 2)
        .task(id: taskKey) {
            guard let iconURL else {
                loadedImage = nil
                return
            }
            loadedImage = await CartridgeArtworkCache.shared.load(
                path: iconURL.path,
                revision: revision,
                maxPixelSize: Int(size * 2)
            )
        }
    }
}
