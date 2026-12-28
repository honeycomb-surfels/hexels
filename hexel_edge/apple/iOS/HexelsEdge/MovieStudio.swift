import AVKit
import SwiftUI
import UIKit

private extension TrainingWorker.Inspection {
    func shot(in movie: MemoryMovie, frame: Int, views: Int, preview: Bool) -> Self {
        let center = MemoryMovie.Pose(position: position, yaw: yaw, pitch: pitch, zoom: zoom)
        let pose = movie.pose(at: frame, around: center, views: views)
        var shot = self
        shot.position = pose.position
        if var offset = shot.offset {
            try? offset.orbit(yaw: pose.yaw - yaw, pitch: pose.pitch - pitch)
            try? offset.setZoom(min(5, max(0.5, offset.zoom * pose.zoom / zoom)))
            shot.offset = offset
        } else {
            shot.yaw = pose.yaw
            shot.pitch = pose.pitch
            shot.zoom = pose.zoom
        }
        shot.moving = preview
        return shot
    }
}

/// A movie uses the same renderer, appearance and training-only path as Explore.
struct MovieStudio: View {
    @ObservedObject var model: EdgeModel
    let start: TrainingWorker.Inspection?

    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @State private var camera: TrainingWorker.Inspection?
    @State private var movie = MemoryMovie()
    @State private var sample = 0.0
    @State private var image: CGImage?
    @State private var movieURL: URL?
    @State private var player: AVPlayer?
    @State private var completed = 0
    @State private var job: Task<Void, Never>?
    @State private var error: String?
    @State private var paused = false

    private let mint = Color(red: 0.718, green: 0.941, blue: 0.820)
    private let background = Color(red: 0.069, green: 0.076, blue: 0.078)
    private var views: Int { model.selectedTrainingViewCount }
    private var busy: Bool { job != nil }

    private var preview: TrainingWorker.Inspection? {
        guard !busy, !paused, !model.isBusy, phase == .active, player == nil else { return nil }
        return camera?.shot(in: movie, frame: Int((sample * Double(movie.frameCount - 1)).rounded()),
                            views: views, preview: true)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    if let player, let movieURL {
                        VideoPlayer(player: player)
                            .frame(height: 380)
                            .clipShape(RoundedRectangle(cornerRadius: 16))
                        ShareLink(item: movieURL) {
                            Label("Share movie", systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent).controlSize(.large).foregroundStyle(.black)
                        Button("Back to editor") { player.pause(); self.player = nil }
                    } else {
                        canvas
                        if busy {
                            ProgressView(value: Double(completed), total: Double(movie.frameCount)) {
                                Text(completed == movie.frameCount ? "Finishing movie…" : "Rendering on this device…")
                            } currentValueLabel: {
                                Text((Double(completed) / Double(movie.frameCount)).formatted(.percent.precision(.fractionLength(0))))
                            }
                            Text("Keep Hexel Edge open until the movie is ready.")
                                .font(.footnote).foregroundStyle(.secondary)
                            Button("Cancel export", role: .cancel) { job?.cancel() }
                                .buttonStyle(.bordered).controlSize(.large)
                        } else {
                            editor
                        }
                    }
                    if let error {
                        Text(error).font(.callout).foregroundStyle(.orange)
                    }
                    if paused, !busy, player == nil {
                        Button("Retry preview") {
                            error = nil
                            paused = false
                            if camera == nil { Task { await prepare() } }
                        }
                    }
                }
                .frame(maxWidth: 620)
                .padding(20)
                .frame(maxWidth: .infinity)
            }
            .background(background.ignoresSafeArea())
            .navigationTitle(player == nil ? "Create a movie" : "Your movie")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }.disabled(busy)
                }
            }
        }
        .preferredColorScheme(.dark)
        .tint(mint)
        .interactiveDismissDisabled(busy)
        .task { await prepare() }
        .task(id: preview) { await showPreview() }
        .onChange(of: phase) { _, value in
            if value != .active { player?.pause() }
            if value == .background { interrupt("Export stopped when the app went into the background.") }
        }
        .onChange(of: model.isBusy) { _, value in
            if value { interrupt("Wait for the scene to finish updating.") }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            job?.cancel()
            error = "Memory is running low. Close other apps before trying again."
            image = nil
            paused = true
        }
        .onDisappear {
            job?.cancel()
            player?.pause()
            Task { await model.worker.releaseImages() }
        }
    }

    private var canvas: some View {
        Color.black
            .aspectRatio(movie.format.ratio, contentMode: .fit)
            .overlay {
                if let image {
                    Image(decorative: image, scale: 1).resizable().scaledToFill()
                } else if !paused && error == nil {
                    ProgressView("Rendering preview…")
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .frame(maxWidth: .infinity, maxHeight: 350)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(movie.format.rawValue) movie preview")
    }

    private var editor: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Slider(value: $sample, in: 0...1)
                    .accessibilityLabel("Preview movie")
                    .accessibilityValue("\(Int(sample * Double(movie.seconds))) seconds")
                Text("\(movie.seconds)s").font(.subheadline.monospacedDigit())
            }
            Picker("Camera motion", selection: $movie.motion) {
                ForEach(MemoryMovie.Motion.allCases, id: \.self) { motion in Text(motion.rawValue).tag(motion) }
            }
            .pickerStyle(.segmented)
            .onChange(of: movie.motion) { _, _ in sample = 0 }
            Text(movie.motion == .orbit ? "A gentle loop around this angle." : "Glide between two nearby views with a slow zoom.")
                .font(.footnote).foregroundStyle(.secondary)
            Picker("Movie shape", selection: $movie.format) {
                ForEach(MemoryMovie.Format.allCases, id: \.self) { format in Text(format.rawValue).tag(format) }
            }
            .pickerStyle(.segmented)
            if views >= 4 {
                Toggle("Photo texture", isOn: Binding(get: { camera?.photos ?? true }, set: { camera?.photos = $0 }))
                    .disabled(camera == nil)
            }
            Text("\(movie.format.width.formatted(.number.grouping(.never))) × \(movie.format.height.formatted(.number.grouping(.never)))  ·  24 fps  ·  Silent MP4")
                .font(.footnote.monospacedDigit()).foregroundStyle(.secondary)
            Button(action: create) {
                Label(movieURL == nil ? "Create movie" : "Replace movie", systemImage: "film")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).controlSize(.large).foregroundStyle(.black)
            .disabled(camera == nil || image == nil || paused || model.isBusy)
            if let movieURL {
                Button { play(movieURL) } label: {
                    Label("View saved movie", systemImage: "play.circle").frame(maxWidth: .infinity)
                }
                .controlSize(.large).buttonStyle(.bordered)
                Text("Save a copy before replacing the movie. Each scene keeps its latest version here.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
    }

    private func prepare() async {
        if let checkpoint = model.checkpoint {
            let file = checkpoint.deletingLastPathComponent().appendingPathComponent("Hexel.mp4")
            if (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true { movieURL = file }
        }
        do {
            var pose = start ?? TrainingWorker.Inspection()
            if start == nil { pose = try await model.worker.openingView() }
            try Task.checkCancellation()
            if views < 4 { pose.photos = false }
            camera = pose
        } catch is CancellationError {
        } catch {
            self.error = error.localizedDescription
            paused = true
        }
    }

    private func showPreview() async {
        guard let request = preview, !model.isBusy else { return }
        do {
            try await Task.sleep(for: .milliseconds(35))
            let result = try await model.worker.inspect(request)
            try Task.checkCancellation()
            image = result.image
            if !result.guided && request.photos { camera?.photos = false }
        } catch is CancellationError {
        } catch {
            self.error = error.localizedDescription
            paused = true
        }
    }

    private func play(_ url: URL) {
        let video = AVPlayer(url: url)
        player = video
        video.play()
    }

    private func interrupt(_ reason: String) {
        if busy { job?.cancel(); error = reason }
    }

    private func create() {
        guard let camera, !busy, !model.isBusy, views >= 2 else { return }
        let worker = model.worker, count = views, plan = movie
        completed = 0
        error = nil
        job = Task {
            let old = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                UIApplication.shared.isIdleTimerDisabled = old
                job = nil
            }
            do {
                let source: URL
                if let checkpoint = model.checkpoint { source = checkpoint }
                else { source = try await worker.saveCheckpoint() }
                let output = source.deletingLastPathComponent().appendingPathComponent("Hexel.mp4")
                try await plan.write(to: output) { i in
                    let request = camera.shot(in: plan, frame: i, views: count, preview: false)
                    let frame = try await worker.inspect(request)
                    guard !camera.photos || frame.guided else { throw MemoryMovie.Problem.lowMemory }
                    return frame.image
                } progress: { done, frame in
                    completed = done
                    image = frame
                }
                movieURL = output
                if !Task.isCancelled && phase == .active { play(output) }
            } catch is CancellationError {
            } catch { self.error = error.localizedDescription }
            await worker.releaseImages()
        }
    }
}
