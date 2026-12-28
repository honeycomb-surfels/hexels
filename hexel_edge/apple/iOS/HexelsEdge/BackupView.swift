import SwiftUI
import UniformTypeIdentifiers

extension UTType {
    static let hexelMemory = UTType(exportedAs: "io.hexels.memory", conformingTo: .data)
}

enum BackupRequest: Identifiable {
    case save(MemoryItem)
    case restore(URL)

    var id: String {
        switch self {
        case .save(let memory): memory.id
        case .restore(let url): url.absoluteString
        }
    }
    var name: String {
        switch self {
        case .save(let memory): memory.title
        case .restore(let url): url.lastPathComponent
        }
    }
    var restoring: Bool {
        if case .restore = self { return true }
        return false
    }
}

/// Keep the original memory and its private working copy separate from Files.
struct BackupView: View {
    let request: BackupRequest
    let library: MemoryLibrary
    let open: (MemoryItem) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var job: Task<Void, Never>?
    @State private var progress = 0.0
    @State private var file: URL?
    @State private var showFiles = false
    @State private var restored: MemoryItem?
    @State private var saved: URL?
    private var insideApp: Bool {
        guard let saved else { return false }
        let folder = URL.documentsDirectory.resolvingSymlinksInPath().standardizedFileURL
        return saved.resolvingSymlinksInPath().standardizedFileURL.path.hasPrefix(folder.path + "/")
    }
    @State private var error: String?

    private var done: Bool { saved != nil || restored != nil }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    Image(systemName: insideApp ? "exclamationmark.triangle" : (done ? "checkmark.circle.fill" : "externaldrive"))
                        .font(.largeTitle).foregroundStyle(insideApp ? Color.orange : MemoryStyle.mint)
                    Text(restored?.title ?? request.name).font(.title2.bold())
                    if done {
                        if let saved {
                            Text("Backup saved as \(saved.lastPathComponent).")
                            if insideApp {
                                Text("This copy is in Hexel’s own folder. Move it elsewhere in Files before deleting the app.")
                                    .foregroundStyle(.orange)
                            }
                            Text("Choose Import → Restore backup to keep editing on another device.")
                        }
                        if let restored {
                            Text("Restored as a separate copy in Memories.")
                            Button("Open memory") { open(restored); dismiss() }
                                .buttonStyle(MemoryButton(primary: true))
                        }
                    } else if job != nil {
                        ProgressView(value: progress) {
                            Text(request.restoring ? "Checking and restoring…" : "Preparing your backup…")
                        } currentValueLabel: {
                            Text(progress, format: .percent.precision(.fractionLength(0)))
                        }
                        Text("Keep Hexel open until this finishes.").foregroundStyle(.secondary)
                    } else {
                        if request.restoring {
                            Text("Add this memory to your library. Existing memories stay in place.")
                            Label("Only restore backups from people you trust.", systemImage: "hand.raised")
                        } else {
                            Text("Save the prepared photos, camera data and current fit so you can continue on another device. Movies and earlier fits stay here.")
                            Label("The backup is unencrypted. Photos may contain location and other metadata. Choose a private folder outside Hexel Edge so your copy survives deleting the app.", systemImage: "lock.open")
                        }
                        if let error { Text(error).foregroundStyle(.orange) }
                        Button(request.restoring ? "Restore a copy" : "Save to Files", action: start)
                            .buttonStyle(MemoryButton(primary: true))
                    }
                }
                .padding(24).frame(maxWidth: 540, alignment: .leading).frame(maxWidth: .infinity)
            }
            .background(MemoryStyle.ink)
            .navigationTitle(request.restoring ? "Restore backup" : "Back up memory")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(done ? "Done" : "Cancel") {
                        if let job { job.cancel() } else { dismiss() }
                    }
                    .disabled(job?.isCancelled == true)
                }
            }
        }
        .tint(MemoryStyle.mint).preferredColorScheme(.dark)
        .interactiveDismissDisabled(job != nil || showFiles)
        .fileMover(isPresented: $showFiles, file: file) { result in
            switch result {
            case .success(let destination): saved = destination
            case .failure(let failure): error = failure.localizedDescription
            }
            discardCopy()
        } onCancellation: { discardCopy() }
        .onDisappear {
            job?.cancel()
            if !showFiles { discardCopy() }
        }
    }

    private func discardCopy() {
        if let file { MemoryArchive.discard(file) }
        file = nil
    }

    private func start() {
        guard job == nil else { return }
        progress = 0
        error = nil
        let report: @Sendable (Double) -> Void = { fraction in
            Task { @MainActor in progress = max(progress, min(1, fraction)) }
        }
        job = Task {
            defer { job = nil }
            do {
                switch request {
                case .save(let item):
                    let url = try await library.exportArchive(item.id, progress: report)
                    if Task.isCancelled { MemoryArchive.discard(url); dismiss(); return }
                    file = url
                    showFiles = true
                case .restore(let source):
                    restored = try await library.restoreArchive(from: source, progress: report)
                }
            } catch where Task.isCancelled || error is CancellationError {
                dismiss()
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
