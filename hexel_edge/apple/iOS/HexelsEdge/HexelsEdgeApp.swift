import SwiftUI

@main
struct HexelsEdgeApp: App {
    init() {
        Task.detached(priority: .utility) { _ = MemoryArchive.exportDirectory }
    }

    var body: some Scene {
        WindowGroup { ContentView() }
    }
}
