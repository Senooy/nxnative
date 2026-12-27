import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct NxNativeApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @State private var state = AppState()

    var body: some Scene {
        WindowGroup("nxnative") {
            ContentView(state: state)
                .preferredColorScheme(.dark)
                .frame(minWidth: 940, minHeight: 640)
                // a pull, branch switch, or Finder delete happens in another app: debounced refresh on coming back
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                    state.refreshOnAppActivate()
                }
        }
        .defaultSize(width: 1140, height: 780)
        .commands {
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…") {
                    state.checkForUpdates(userInitiated: true)
                }
                .disabled(state.updateStatus.isBusy)
            }

            CommandGroup(replacing: .newItem) {
                Button("Import Game") {
                    state.selectedTab = .importGame
                }
                .keyboardShortcut("n", modifiers: .command)

                Button("Rescan Games") {
                    state.refreshLibrary()
                }
                .keyboardShortcut("r", modifiers: .command)

                Button("Check Environment") {
                    state.showingSettingsSheet = true
                    state.runHealthCheck()
                }
                .keyboardShortcut("e", modifiers: [.command, .shift])

                Divider()

                Button("Library") { state.selectedTab = .library }
                    .keyboardShortcut("1", modifiers: .command)
                Button("Import") { state.selectedTab = .importGame }
                    .keyboardShortcut("2", modifiers: .command)
                Button("iPhone & iPad") { state.selectedTab = .devices }
                    .keyboardShortcut("3", modifiers: .command)
                Button("Storage") { state.selectedTab = .storage }
                    .keyboardShortcut("4", modifiers: .command)
            }
        }
    }
}
