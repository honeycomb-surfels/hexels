import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

enum MemoryStyle {
    static let ink = Color(red: 0.048, green: 0.065, blue: 0.066)
    static let card = Color(red: 0.107, green: 0.132, blue: 0.133)
    static let mint = Color(red: 0.716, green: 0.941, blue: 0.82)
}

struct MemoryButton: ButtonStyle {
    var primary = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label.font(.headline)
            .frame(maxWidth: .infinity, minHeight: 54)
            .foregroundStyle(primary ? MemoryStyle.ink : .white)
            .background(primary ? MemoryStyle.mint : Color.white.opacity(0.1), in: Capsule())
            .contentShape(Capsule())
            .opacity(configuration.isPressed ? 0.65 : 1)
    }
}

enum MemorySource {
    case saved(MemoryItem), capture(URL), files([URL]), photos([PhotosPickerItem]), video(PhotosPickerItem)
    case studio
}

/// Each visit owns its trainer. Returning to the gallery releases the Metal
/// buffers before another scene can open or any local project can be deleted.
private struct Visit: Identifiable {
    let id = UUID()
    let source: MemorySource
}

struct ContentView: View {
    private let command = ProcessInfo.processInfo.arguments.contains {
        $0 == "--benchmark-folder" || $0 == "--registration-folder"
    }

    var body: some View {
        if command { StudioLaunch() } else { MemoryRoll() }
    }
}

private struct StudioLaunch: View {
    @StateObject private var model = EdgeModel()
    var command = true

    var body: some View {
        AdvancedStudio(model: model, launchedFromCommand: command)
    }
}

private struct MemoryRoll: View {
    @State private var library = MemoryLibrary()
    @State private var items: [MemoryItem] = []
    @State private var loaded = false
    @State private var favorites = false
    @State private var visit: Visit?
    @State private var capturing = false
    @State private var pendingCapture: URL?
    @State private var pickingPhotos = false
    @State private var pickingVideo = false
    @State private var importing = false
    @State private var restoring = false
    @State private var backup: BackupRequest?
    @State private var openAfterRestore: MemoryItem?
    @State private var searching = false
    @State private var query = ""
    @State private var unfinished = false
    @State private var photos: [PhotosPickerItem] = []
    @State private var clip: PhotosPickerItem?
    @State private var guide = false
    @State private var error: String?
    @State private var editing: MemoryItem?
    @State private var deleting: MemoryItem?
    @State private var title = ""
    @State private var space: Int64?
    @Environment(\.dynamicTypeSize) private var type
    @Environment(\.horizontalSizeClass) private var size

    private var shown: [MemoryItem] {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return items.filter {
            (!favorites || $0.isFavorite) && (!unfinished || $0.step == 0 || $0.step < ($0.memoryGoal ?? 0)) &&
            (search.isEmpty || $0.title.localizedStandardContains(search))
        }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                heading
                if !loaded {
                    ProgressView().frame(maxWidth: .infinity)
                } else if items.isEmpty {
                    introduction
                } else if shown.isEmpty {
                    if unfinished || !query.isEmpty {
                        ContentUnavailableView {
                            Label("No matching memories", systemImage: "magnifyingglass")
                        } actions: {
                            Button("Show all") { resetFilters() }
                        }
                    } else {
                        ContentUnavailableView("No favorites yet", systemImage: "heart",
                            description: Text("Tap the heart on a memory to keep it here."))
                    }
                } else {
                    collection
                }
            }
            .frame(maxWidth: 1080, alignment: .leading)
            .padding(.horizontal, size == .compact ? 20 : 36)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity)
        }
        .safeAreaInset(edge: .bottom) { actions }
        .background(MemoryStyle.ink.ignoresSafeArea())
        .preferredColorScheme(.dark)
        .tint(MemoryStyle.mint)
        .task { await reload() }
        .sheet(item: $backup, onDismiss: {
            Task {
                await reload()
                if let item = openAfterRestore {
                    resetFilters()
                    openAfterRestore = nil
                    visit = Visit(source: .saved(item))
                }
            }
        }) { request in
            BackupView(request: request, library: library) { openAfterRestore = $0 }
        }
        .sheet(isPresented: $guide) { CaptureGuideView() }
        .fullScreenCover(item: $visit, onDismiss: { Task { await reload() } }) { entry in
            switch entry.source {
            case .studio: StudioLaunch(command: false)
            default: MemoryDetail(source: entry.source)
            }
        }
        .fullScreenCover(isPresented: $capturing, onDismiss: {
            if let url = pendingCapture {
                pendingCapture = nil
                visit = Visit(source: .capture(url))
            }
        }) {
            let caps = PlatformDeviceState.capabilities()
            CaptureView(maximumLongEdge: caps.maxImageLongEdge, maximumSeeds: caps.maxPrimitiveCount) { url in
                pendingCapture = url
                capturing = false
            }
        }
        .photosPicker(isPresented: $pickingPhotos, selection: $photos, maxSelectionCount: 256,
                      selectionBehavior: .ordered, matching: .images, preferredItemEncoding: .current)
        .onChange(of: photos) { _, selected in
            guard !selected.isEmpty else { return }
            photos = []
            guard selected.count >= 8 else {
                error = "Choose at least 8 overlapping photographs in the order you took them. You can also import a short video."
                return
            }
            visit = Visit(source: .photos(selected))
        }
        .photosPicker(isPresented: $pickingVideo, selection: $clip, matching: .videos, preferredItemEncoding: .current)
        .onChange(of: clip) { _, item in
            guard let item else { return }
            clip = nil
            visit = Visit(source: .video(item))
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: restoring ? [.hexelMemory] : [.image, .movie, .json],
                      allowsMultipleSelection: !restoring) { result in
            switch result {
            case .success(let urls):
                if restoring, let file = urls.first {
                    backup = .restore(file)
                } else if !urls.isEmpty {
                    visit = Visit(source: .files(urls))
                }
            case .failure(let failure): error = failure.localizedDescription
            }
        }
        .alert("Rename memory", isPresented: Binding(get: { editing != nil }, set: { if !$0 { editing = nil } }),
               presenting: editing) { item in
            TextField("Name", text: $title)
            Button("Save") {
                let value = title
                change { _ = try await library.rename(item.id, to: value) }
            }
            Button("Cancel", role: .cancel) {}
        }
        .alert("Delete this memory?", isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
               presenting: deleting) { item in
            Button("Delete", role: .destructive) {
                change {
                    try await library.remove(item.id)
                    if UserDefaults.standard.string(forKey: "lastLocalScene") == item.id {
                        UserDefaults.standard.removeObject(forKey: "lastLocalScene")
                    }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { item in
            let amount = space.map { " (\(ByteCountFormatter.string(fromByteCount: $0, countStyle: .file)))" } ?? ""
            Text("“\(item.title)”\(amount) and its local files will be permanently deleted. Your originals in Photos and Files will stay there.")
        }
        .alert("Couldn’t complete that", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("OK") {}
        } message: { Text(error ?? "") }
    }

    private var heading: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack {
                Image(systemName: "cube.transparent.fill").font(.title2)
                Text("HEXEL").tracking(3).font(.footnote.weight(.bold))
                Spacer()
                Button { guide = true } label: { Label("Capture guide", systemImage: "questionmark.circle") }
                Menu {
                    Button { guide = true } label: { Label("Capture guide", systemImage: "book") }
                    Button { visit = Visit(source: .studio) } label: { Label("Advanced studio", systemImage: "slider.horizontal.3") }
                } label: { Label("More options", systemImage: "ellipsis.circle").frame(width: 44, height: 44) }
            }
            .font(.title3).labelStyle(.iconOnly).foregroundStyle(MemoryStyle.mint)
            HStack(alignment: .firstTextBaseline) {
                Text("Memories").font(.largeTitle.bold()).tracking(-1)
                Spacer(minLength: 4)
                if !items.isEmpty {
                    Button {
                        searching.toggle()
                        if !searching { query = ""; unfinished = false }
                    } label: {
                        Image(systemName: searching ? "xmark.circle.fill" : "magnifyingglass")
                            .frame(width: 44, height: 44)
                    }
                    .accessibilityLabel(searching ? "Close search" : "Search memories")
                    Button { favorites.toggle() } label: {
                        Label(favorites ? "Show all" : "Favorites", systemImage: favorites ? "heart.fill" : "heart")
                            .font(.subheadline.bold())
                    }
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .accessibilityValue(favorites ? "Showing favorites" : "Showing all")
                }
            }
            if searching {
                HStack {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("Search by name", text: $query).submitLabel(.search).autocorrectionDisabled()
                    if !query.isEmpty {
                        Button { query = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .accessibilityLabel("Clear search")
                    }
                }
                .padding(14).background(MemoryStyle.card, in: RoundedRectangle(cornerRadius: 14))
                Toggle("Only unfinished builds", isOn: $unfinished)
            }
        }
    }

    private func resetFilters() {
        searching = false
        query = ""
        favorites = false
        unfinished = false
    }

    private var introduction: some View {
        VStack(alignment: .leading, spacing: 20) {
            Button { guide = true } label: {
                ZStack(alignment: .bottomLeading) {
                    AlpineCover()
                    LinearGradient(colors: [.clear, .black.opacity(0.8)], startPoint: .center, endPoint: .bottom)
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Keep a place in 3D").font(.title2.bold())
                        Label("How to capture it", systemImage: "book.closed.fill").font(.callout.weight(.medium))
                            .foregroundStyle(MemoryStyle.mint)
                    }
                    .padding(22)
                }
                .frame(height: size == .regular ? 370 : 285)
                .clipShape(RoundedRectangle(cornerRadius: 28))
                .contentShape(RoundedRectangle(cornerRadius: 28))
            }
            .buttonStyle(.plain)
            Text("Walk slowly around a still subject, or import overlapping photos or a video from your camera roll.")
                .font(.body).lineSpacing(3).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Label("Built and saved on this device", systemImage: "lock.fill")
                .font(.footnote.weight(.medium)).foregroundStyle(MemoryStyle.mint)
        }
        .frame(maxWidth: 800, alignment: .leading)
        .frame(maxWidth: .infinity)
    }

    private func startImport(camera: Bool = false, action: () -> Void) {
        if let issue = DevicePolicy.buildIssue(PlatformDeviceState.capabilities(), registeringImages: !camera) {
            error = issue
        } else {
            action()
        }
    }

    private var actions: some View {
        let layout = type.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: 10)) : AnyLayout(HStackLayout(spacing: 12))
        return layout {
            Button { startImport(camera: true) { capturing = true } } label: { Label("Capture", systemImage: "camera.fill") }
                .buttonStyle(MemoryButton(primary: true))
            Menu {
                Button { startImport { pickingPhotos = true } } label: {
                    Label("Photos · 8–256 in order", systemImage: "photo.stack")
                }
                Button { startImport { pickingVideo = true } } label: { Label("Video · up to 5 min", systemImage: "film") }
                Button { startImport { restoring = false; importing = true } } label: { Label("From Files", systemImage: "folder") }
                Divider()
                Button { restoring = true; importing = true } label: { Label("Restore backup", systemImage: "externaldrive") }
            } label: {
                Label("Import", systemImage: "plus").font(.headline)
                    .frame(maxWidth: .infinity, minHeight: 54)
                    .background(.white.opacity(0.1), in: Capsule()).foregroundStyle(.white)
            }
        }
        .frame(maxWidth: 560).padding(.horizontal, 20).padding(.vertical, 12)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial)
    }

    private var collection: some View {
        let width: CGFloat = type.isAccessibilitySize ? 300 : (size == .compact ? 150 : 250)
        return LazyVGrid(columns: [GridItem(.adaptive(minimum: width), spacing: 14)], spacing: 22) {
            ForEach(shown) { item in
                if item.isIncomplete {
                    VStack(alignment: .leading, spacing: 12) {
                        Label(item.title, systemImage: "photo.badge.exclamationmark").font(.headline)
                        if item.isCapture {
                            if (8...256).contains(item.imageCount) {
                                Text("Start a new build from \(item.imageCount) saved photos. This scan stays here until you delete it.")
                                    .font(.caption)
                                Button("Recover as photos") {
                                    Task {
                                        do {
                                            let urls = try await library.recoveryPhotos(item.id)
                                            visit = Visit(source: .files(urls))
                                        } catch { self.error = error.localizedDescription }
                                    }
                                }
                            } else {
                                Text("The scan ended before enough photos were saved. Try a new capture.")
                                    .font(.caption)
                            }
                        } else {
                            Text("The saved files are incomplete. Import the originals again.").font(.caption)
                        }
                        Button("Delete files", role: .destructive) {
                            Task {
                                space = try? await library.storageBytes(item.id)
                                deleting = item
                            }
                        }
                    }
                    .padding().background(MemoryStyle.card, in: RoundedRectangle(cornerRadius: 20))
                } else {
                    memoryCard(item)
                }
            }
        }
    }

    private func memoryCard(_ item: MemoryItem) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Button { visit = Visit(source: .saved(item)) } label: {
                MemoryCover(library: library, item: item)
                    .contentShape(RoundedRectangle(cornerRadius: 20))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Open \(item.title), \(item.imageCount) views")
            .overlay(alignment: .topTrailing) {
                Button {
                    change { _ = try await library.setFavorite(item.id, !item.isFavorite) }
                } label: {
                    Image(systemName: item.isFavorite ? "heart.fill" : "heart")
                        .foregroundStyle(item.isFavorite ? MemoryStyle.mint : .white)
                        .frame(width: 34, height: 34).background(.black.opacity(0.52), in: Circle())
                        .frame(width: 48, height: 48)
                }
                .accessibilityLabel(item.isFavorite ? "Unfavorite \(item.title)" : "Favorite \(item.title)")
            }
            HStack(spacing: 0) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(item.title).font(.subheadline.weight(.semibold)).lineLimit(1)
                    Text("\(item.imageCount) views").font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Menu {
                    Button {
                        title = item.title
                        editing = item
                    } label: { Label("Rename", systemImage: "pencil") }
                    if !item.isPreparing {
                        Button { backup = .save(item) } label: { Label("Back up memory", systemImage: "externaldrive") }
                    }
                    Button(role: .destructive) {
                        Task {
                            space = try? await library.storageBytes(item.id)
                            deleting = item
                        }
                    } label: { Label("Delete", systemImage: "trash") }
                } label: {
                    Image(systemName: "ellipsis").frame(width: 44, height: 44).contentShape(Rectangle())
                }
                .accessibilityLabel("Manage \(item.title)")
            }
        }
    }

    private func reload() async {
        defer { loaded = true }
        do {
            items = try await library.list()
            if items.isEmpty { resetFilters() }
        } catch is CancellationError {} catch { self.error = error.localizedDescription }
    }

    private func change(_ body: @escaping @MainActor () async throws -> Void) {
        Task {
            do { try await body(); await reload() }
            catch { self.error = error.localizedDescription }
        }
    }
}

private struct MemoryCover: View {
    let library: MemoryLibrary
    let item: MemoryItem
    @State private var cover: CGImage?

    var body: some View {
        MemoryStyle.card.aspectRatio(0.94, contentMode: .fit)
            .overlay {
                if let cover {
                    Image(decorative: cover, scale: 1).resizable().scaledToFill()
                } else {
                    Image(systemName: "cube.transparent").font(.title)
                }
            }
            .overlay(alignment: .bottomLeading) {
                if item.step == 0 || item.step < (item.memoryGoal ?? 0) {
                    Label(item.isPreparing || item.step > 0 ? "Resume" : "Build", systemImage: "play.fill")
                        .font(.caption.bold()).padding(.vertical, 6).padding(.horizontal, 10)
                        .background(.black.opacity(0.67), in: Capsule()).padding(10)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 20))
            .task(id: item.id) { cover = try? await library.thumbnail(item.id) }
    }
}
