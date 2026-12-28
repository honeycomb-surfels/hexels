import SwiftUI

struct MemoryDetail: View {
    let source: MemorySource
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @StateObject private var model = EdgeModel()
    @State private var started = false
    @State private var movie = false
    @State private var explorer = false
    @State private var studio = false
    @State private var studioProject: URL?
    @State private var mesh: SurfacePreviewItem?
    @State private var preview: TrainingWorker.RenderedView?
    @State private var previewStep = -1
    @State private var draft = 4.0
    @State private var opened = false
    @State private var webOptions = false
    @State private var confirmRebuild = false
    @State private var originalProject: URL?

    private var title: String {
        if let originalProject, model.project != originalProject { return "Rebuilt memory" }
        if case .saved(let item) = source { return item.title }
        return "New memory"
    }

    private var canExplore: Bool { model.step > 0 && model.selectedTrainingViewCount >= 2 }
    private var live: Bool { model.isTraining && canExplore && !explorer && !studio && phase == .active }
    private var showingPreview: Bool { preview != nil && (previewStep == model.step || live) }
    private var rendering: Bool { !model.isBusy && !movie && !explorer && !studio && mesh == nil && phase == .active }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    if model.isPreparing && !model.draftViews.isEmpty {
                        draftPreview
                    } else if model.isTraining && !showingPreview && model.selectedTrainingViewCount >= 2 {
                        ProgressView("Building the first 3D view…")
                            .frame(maxWidth: .infinity, minHeight: 160)
                    } else if let image = model.image {
                        VStack(spacing: 9) {
                            Button { explorer = true } label: {
                                Group {
                                    if let preview, showingPreview {
                                        Image(decorative: preview.image, scale: 1).resizable()
                                    } else { Image(uiImage: image).resizable() }
                                }
                                .scaledToFit()
                                .frame(maxWidth: .infinity, maxHeight: 520)
                                .clipShape(RoundedRectangle(cornerRadius: 22))
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Explore in 3D")
                            .disabled(!canExplore || (model.isBusy && !live))
                            Text(showingPreview && preview?.guided == true ? "Photo texture" :
                                 model.isShowingReference ? "Source photo" : "Hexels")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    if model.isBusy {
                        progress
                    } else if model.image != nil {
                        controls
                    } else if started {
                        recovery
                    }
                }
                .frame(maxWidth: 680, alignment: .leading)
                .padding(20).frame(maxWidth: .infinity)
            }
            .background(MemoryStyle.ink)
            .navigationTitle(title).navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { dismiss() }.disabled(model.isBusy)
                }
                if model.image != nil {
                    ToolbarItem(placement: .primaryAction) {
                        Button { studioProject = model.project; studio = true } label: { Label("Advanced studio", systemImage: "slider.horizontal.3") }
                            .disabled(model.isBusy)
                    }
                }
            }
        }
        .tint(MemoryStyle.mint)
        .preferredColorScheme(.dark)
        .task {
            guard !started else { return }
            started = true
            switch source {
            case .saved(let item): model.openMemory(item)
            case .capture(let url): model.buildCapture(url)
            case .files(let urls): model.registerMedia(urls, automatic: true)
            case .photos(let photos): model.registerPhotos(photos, automatic: true)
            case .video(let clip): model.registerVideo(clip)
            case .studio: break
            }
        }
        .task(id: live) {
            guard live else { return }
            do {
                let start = try await model.worker.inspectionStart()
                while !Task.isCancelled {
                    let step = model.step
                    if preview == nil && step < 200 {
                        let coverage = try await model.worker.previewCoverage(at: start)
                        if coverage < 0.85 {
                            try await Task.sleep(for: .milliseconds(350))
                            continue
                        }
                    }
                    if step != previewStep {
                        let result = try await model.worker.inspect(.init(position: start), live: true)
                        try Task.checkCancellation()
                        preview = result
                        previewStep = step
                    }
                    try await Task.sleep(for: .seconds(1.5))
                }
            } catch { /* A missed preview must not interrupt the fit. */ }
        }
        .task(id: rendering && canExplore ? model.step : -1) {
            guard rendering, canExplore else { return }
            if case .saved = source, !opened && model.remaining == 0 {
                opened = true
                explorer = true
                return
            }
            opened = true
            // Refresh at full resolution after the final live preview.
            do {
                let start = try await model.worker.openingView()
                if preview == nil {
                    let quick = try await model.worker.inspect(start, pass: .motion(longEdge: 512))
                    try Task.checkCancellation()
                    preview = quick
                    previewStep = model.step
                }
                let view = try await model.worker.inspect(start, pass: .settled)
                try Task.checkCancellation()
                preview = view
                previewStep = model.step
                await model.worker.releaseImages()
            } catch { /* The standalone rendering remains available. */ }
        }
        .fullScreenCover(isPresented: $explorer) { SceneExplorer(model: model) }
        .fullScreenCover(isPresented: $studio, onDismiss: {
            if model.project != studioProject { dismiss(); return }
            preview = nil; previewStep = -1
        }) { AdvancedStudio(model: model) }
        .sheet(isPresented: $movie) { MovieStudio(model: model, start: nil) }
        .sheet(item: $mesh) { SurfacePreviewView(item: $0) }
        .onChange(of: phase) { _, next in
            if next != .active && model.isBusy && !studio { model.stop() }
        }
        .alert("Couldn’t finish", isPresented: Binding(get: { model.error != nil && model.image != nil && !studio },
                                                      set: { if !$0 { model.error = nil } })) {
            Button("OK") {}
        } message: { Text(model.error ?? "") }
    }

    private var draftPreview: some View {
        let count = model.draftViews.count
        return VStack(spacing: 12) {
            if count > 0 {
                Image(decorative: model.draftViews[min(count - 1, Int(draft.rounded()))], scale: 1)
                    .resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 20))
                if count > 1 {
                    Slider(value: $draft, in: 0...Double(count - 1))
                        .accessibilityLabel("Move around the first photo")
                }
                Text("First photo · estimated depth").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var progress: some View {
        VStack(alignment: .leading, spacing: 18) {
            if let progress = model.viewColorProgress {
                Text("Fitting colors across views").font(.title2.bold())
                ProgressView(value: progress)
                Text("Your 3D scene is saved. You can stop here and fit colors later.")
                    .font(.subheadline).foregroundStyle(.secondary)
                Button("Stop fitting colors", action: model.stop).buttonStyle(MemoryButton())
            } else if model.isEvaluating {
                ProgressView("Checking held-out photos at source resolution…")
                Button("Stop checking", action: model.stop).buttonStyle(MemoryButton())
            } else if model.isTraining {
                let goal = max(1, model.trainingGoalStep ?? 1)
                let fraction = min(1, Double(model.step) / Double(goal))
                HStack {
                    Text("Building your memory").font(.title2.bold())
                    Spacer()
                    Text(fraction, format: .percent.precision(.fractionLength(0))).monospacedDigit()
                }
                ProgressView(value: fraction).accessibilityLabel("Building your memory")
                if let seconds = model.estimatedRemainingSeconds, seconds.isFinite {
                    Text("About \(Duration.seconds(max(1, seconds.rounded())).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated))) left")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
                if canExplore && showingPreview {
                    Button { explorer = true } label: { Label("Explore while building", systemImage: "cube") }
                        .buttonStyle(MemoryButton(primary: true))
                }
                let schedule = model.settings.schedule(views: model.selectedTrainingViewCount)
                Group {
                    if model.step > 2_000 && model.nativeTileActive, let edge = model.detailEdge {
                        Text("Refining patches from \(edge.formatted()) px photos")
                    } else if let limit = model.detailEdge {
                        Text("Refining detail at up to \(limit.formatted()) px")
                    } else {
                        Text(model.step < schedule.coarse ? "Fitting the scene at half resolution" :
                             model.step < schedule.sampled ? "Refining the scene" : "Finishing fine details")
                    }
                }.font(.subheadline).foregroundStyle(.secondary)
                Text("Keep Hexel open. You can pause and pick up here later.")
                Button("Pause and save", action: model.stop).buttonStyle(MemoryButton())
            } else {
                HStack(spacing: 14) {
                    ProgressView()
                    Text(model.status).font(.headline)
                }
                if let fraction = model.photoProgress {
                    ProgressView(value: fraction).accessibilityLabel("Reading photos")
                }
                if model.isPreparing {
                    Text(model.preparationSaved ? "Your photos are saved. You can pause and resume from Memories." :
                         "Keep the app open while it prepares your photos.")
                        .foregroundStyle(.secondary)
                }
                Button(model.preparationSaved ? "Pause and save" : "Cancel", action: model.stop).buttonStyle(MemoryButton())
            }
        }
        .padding(20).background(MemoryStyle.card, in: RoundedRectangle(cornerRadius: 22))
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 16) {
            if model.remaining > 0 {
                Text(model.step == 0 ? "Ready to build" : "Saved progress").font(.title2.bold())
                if model.status.hasPrefix("Paused") {
                    Text(model.status).foregroundStyle(.secondary)
                }
                ProgressView(value: Double(model.step) / Double(model.step + model.remaining))
                    .accessibilityLabel("Saved progress")
                Button(model.step == 0 ? "Build memory" : "Resume building", action: model.buildMemory)
                    .buttonStyle(MemoryButton(primary: true))
            }
            if model.hasViewColors {
                Label("View colors fitted", systemImage: "checkmark.circle").font(.subheadline)
            }
            if model.step > 0 && model.hasHeldOutViews && model.selectedTrainingViewCount >= 4 {
                if let result = model.photoQuality {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("\(result.mean, specifier: "%.2f") dB · Photo texture").font(.headline.monospacedDigit())
                        Text("Mean PSNR across \(result.count) held-out views at \(result.resolution). Lowest \(result.worst, specifier: "%.2f") dB.")
                        Text("This checks how new views look. It doesn’t measure surface accuracy.")
                    }.font(.footnote).foregroundStyle(.secondary)
                } else {
                    Button("Check held-out photos") { model.scoreSourceResolution(photoView: true) }
                }
            }
            if canExplore {
                Button { explorer = true } label: { Label("Explore in 3D", systemImage: "cube") }
                    .buttonStyle(MemoryButton(primary: model.remaining == 0))
                Button { movie = true } label: { Label("Make a movie", systemImage: "film") }
                    .buttonStyle(MemoryButton())
            }
            if model.step > 0 {
                Divider()
                Text("Portable 3D").font(.headline)
                Text("A web page opens in a WebGL browser. The smaller .hexview file opens in the Android viewer and contains no photos.")
                    .font(.subheadline).foregroundStyle(.secondary)
                if let page = model.pageURL {
                    let label = page.lastPathComponent == "Memory.html" ? "Share page without photos" : "Share page with photos"
                    ShareLink(item: page) { Label(label, systemImage: "square.and.arrow.up") }
                }
                Button { webOptions = true } label: {
                    Label(model.pageURL == nil ? "Prepare offline web page" : "Change web page options", systemImage: "safari")
                }
                .confirmationDialog("Choose what to include", isPresented: $webOptions, titleVisibility: .visible) {
                    Button("Hexels only") { model.exportPage(includePhotos: false) }
                    if model.selectedTrainingViewCount >= 4 {
                        Button("Include photo texture") { model.exportPage(includePhotos: true) }
                    }
                } message: {
                    Text("Photo texture includes up to 24 resized photos. Anyone with the page can extract them. Choose Hexels only to leave all photos out.")
                }
                if let url = model.viewerURL {
                    ShareLink(item: url) { Label("Share .hexview", systemImage: "square.and.arrow.up") }
                } else {
                    Button(action: model.exportViewer) { Label("Prepare 3D file", systemImage: "cube.transparent") }
                }
                if let url = model.fusedSurfaceURL {
                    Button {
                        var item = model.surfacePreview(url)
                        if showingPreview, let preview { item.camera = preview.camera }
                        mesh = item
                    } label: { Label("View surface", systemImage: "square.3.layers.3d") }
                    let colored = url.deletingPathExtension().appendingPathExtension("ply")
                    ShareLink(item: colored) { Label("Share colored mesh", systemImage: "square.and.arrow.up") }
                } else {
                    Button(action: model.fuseTrainedSurface) { Label("Create surface", systemImage: "square.3.layers.3d") }
                }
                if model.remaining == 0 {
                    Divider()
                    Button(action: model.buildMemory) { Label("Refine further", systemImage: "wand.and.stars") }
                    if model.step >= 2_000 && model.selectedTrainingViewCount >= 4 && !model.hasViewColors {
                        Button(action: model.improveViewColors) {
                            Label("Fit view colors", systemImage: "paintpalette")
                        }
                    }
                    if model.step < 30_000 {
                        Menu {
                            if model.step < 10_000 {
                                Button("Refine to 10,000 steps") { model.refineMemory(to: 10_000) }
                            }
                            Button("Refine to 30,000 steps") { model.refineMemory(to: 30_000) }
                        } label: {
                            Label("Long refinement", systemImage: "clock.arrow.circlepath")
                        }
                        Text("Longer fits can take several sessions. Progress saves every 100 steps and pauses when you leave the app.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                    if model.hasTrainingDepth || model.canRefitSeeds {
                        Button { confirmRebuild = true } label: {
                            Label(model.hasTrainingDepth ? "Rebuild with photos and depth" : "Rebuild with Hexels V1",
                                  systemImage: "square.on.square")
                        }
                        .confirmationDialog("Build a separate memory?", isPresented: $confirmRebuild, titleVisibility: .visible) {
                            Button("Build a copy") {
                                originalProject = model.project
                                preview = nil; previewStep = -1
                                model.rebuildCapture()
                            }
                        } message: {
                            Text(model.hasTrainingDepth
                                ? "This starts a new fit using the saved photos and depth maps. It takes extra storage. Your original capture and progress stay in Memories."
                                : "Train a new copy from your photos and initial geometry with the V1 image loss. The copy uses extra storage. Your original stays in Memories.")
                        }
                    }
                }
            }
            if let total = model.importedPhotoCount, total > model.availableTrainingViewCount {
                Label("Aligned \(model.availableTrainingViewCount) of \(total) views. If an area is missing, retake it with more overlap between shots.",
                      systemImage: "viewfinder")
                    .font(.subheadline).foregroundStyle(.secondary)
            }
            if model.availableTrainingViewCount > model.selectedTrainingViewCount {
                Text("This build uses \(model.selectedTrainingViewCount) of \(model.availableTrainingViewCount) available training views.")
                    .font(.subheadline).foregroundStyle(.secondary)
            }
            Text("\(model.selectedTrainingViewCount) views · \(model.primitiveCount.formatted()) Hexels")
                .font(.footnote).foregroundStyle(.secondary)
        }
    }

    private var recovery: some View {
        VStack(alignment: .leading, spacing: 20) {
            Text(model.error == nil ? "Build stopped" : "Couldn’t build this memory").font(.title2.bold())
            Text(model.error ?? model.status).foregroundStyle(.secondary)
            if model.preparationSaved && model.error != nil {
                Text("Your inputs are saved. You can retry from Memories or delete this import.")
            }
            if model.error != nil {
                switch source {
                case .photos, .files, .video:
                    Text("For a new capture, move sideways in an arc. Keep the subject still and visible from one view to the next.")
                default: EmptyView()
                }
            }
            Button("Return to memories") { dismiss() }.buttonStyle(MemoryButton(primary: true))
        }
    }
}
