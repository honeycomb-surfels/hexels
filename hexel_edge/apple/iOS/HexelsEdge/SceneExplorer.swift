import HexelsMetal
import SwiftUI
import UIKit

/// Keep the saved path as a reference while the eye moves independently.
struct SceneExplorer: View {
    @ObservedObject var model: EdgeModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @Environment(\.verticalSizeClass) private var heightClass
    @State private var request = TrainingWorker.Inspection()
    @State private var frame: TrainingWorker.RenderedView?
    @State private var mode = Mode.orbit
    @State private var touching = false
    @State private var scrubbing = false
    @State private var playing = false
    @State private var immersive = false
    @State private var distance: Float = 1
    @State private var marker: SIMD2<Float>?
    @State private var motionEdge = 576
    @State private var preview: Task<Void, Never>?
    @State private var detail: Task<Void, Never>?
    @State private var picking: Task<Void, Never>?
    @State private var refreshed = Date.distantPast
    @State private var error: String?
    @State private var mesh: SurfacePreviewItem?
    @State private var ready = false
    @State private var movie = false
    @State private var review = false
    @State private var pin: TrainingWorker.Inspection?
    @State private var memoryPaused = false

    private enum Mode: String, CaseIterable {
        case orbit = "Orbit", look = "Look", walk = "Walk"

        var hint: String {
            switch self {
            case .orbit: "Tap a surface to orbit it. Drag to turn."
            case .look: "Drag to look around from here."
            case .walk: "Drag up to walk forward or sideways to step across."
            }
        }
    }

    private var end: Float { Float(max(1, model.selectedTrainingViewCount - 1)) }
    private var moving: Bool { playing || scrubbing || touching }
    private var visible: Bool { ready && !movie && !review && !memoryPaused && phase == .active && mesh == nil }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                scene
                if !immersive { controls }
            }
            .background(.black)
            .navigationTitle("Explore")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar(immersive ? .hidden : .visible, for: .navigationBar)
            .toolbar {
                ToolbarItemGroup(placement: .topBarLeading) {
                    Menu { options } label: { Label("Scene options", systemImage: "ellipsis.circle") }
                    if model.selectedTrainingViewCount >= 4 {
                        Button { request.photos.toggle() } label: {
                            Label(request.photos ? "Show Hexels" : "Show photo texture",
                                  systemImage: request.photos ? "photo.fill" : "hexagon")
                        }
                    }
                }
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
            .sheet(isPresented: $movie, onDismiss: { update() }) {
                MovieStudio(model: model, start: request)
            }
            .sheet(isPresented: $review, onDismiss: { update() }) {
                SceneReview(worker: model.worker, count: model.selectedTrainingViewCount) { position in
                    request = TrainingWorker.Inspection(position: position, photos: request.photos)
                }
            }
            .sheet(item: $mesh) { SurfacePreviewView(item: $0) }
        }
        .preferredColorScheme(.dark)
        .tint(.white)
        .task {
            do {
                if model.isTraining { await model.worker.releaseImages() }
                pin = await model.worker.pinnedView()
                let start = try await model.worker.openingView()
                try Task.checkCancellation()
                request = start
                ready = true
                update()
            } catch is CancellationError {
                return
            } catch {
                self.error = error.localizedDescription
            }
        }
        .onAppear { model.liveInspection = true }
        .onChange(of: model.step) {
            if model.isTraining && !moving && Date().timeIntervalSince(refreshed) >= 4 { sharpen() }
        }
        .onChange(of: model.isTraining) {
            detail?.cancel()
            detail = nil
            sharpen()
        }
        .onChange(of: request) { update() }
        .onChange(of: moving) {
            if moving {
                picking?.cancel()
                marker = nil
            }
            model.movingCamera = moving
            update()
        }
        .onChange(of: phase) { _, state in
            if state == .active { update() } else {
                if model.isTraining { model.stop() }
                stop()
            }
        }
        .onChange(of: mesh?.id) { _, id in
            if id == nil { update() } else { stop() }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            memoryPaused = true
            immersive = false
            stop()
            frame = nil
        }
        .onDisappear { model.liveInspection = false; stop() }
    }

    private var scene: some View {
        ZStack {
            Color.black
            if let frame {
                Image(decorative: frame.image, scale: 1).resizable().scaledToFit()
                    .overlay {
                        CameraGestures(active: $touching, drag: drag, zoom: zoom, tap: pick, reset: reset)
                        if let marker {
                            GeometryReader { size in
                                Circle().stroke(MemoryStyle.mint, lineWidth: 2).frame(width: 32, height: 32)
                                    .shadow(radius: 2)
                                    .position(x: CGFloat(marker.x) * size.size.width, y: CGFloat(marker.y) * size.size.height)
                            }.allowsHitTesting(false)
                        }
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("3D scene")
                    .accessibilityHint(mode.hint)
                    .accessibilityAction(named: "Move left") { drag([-0.06, 0], false) }
                    .accessibilityAction(named: "Move right") { drag([0.06, 0], false) }
                    .accessibilityAction(named: "Move up") { drag([0, -0.06], false) }
                    .accessibilityAction(named: "Move down") { drag([0, 0.06], false) }
                    .accessibilityAction(named: "Zoom in") { zoom(1.25) }
                    .accessibilityAction(named: "Zoom out") { zoom(0.8) }
            } else if !memoryPaused && error == nil {
                ProgressView("Rendering scene…")
            }
        }
        .overlay(alignment: .topTrailing) {
            Button { immersive.toggle() } label: {
                Label(immersive ? "Show controls" : "Full screen",
                      systemImage: immersive ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                    .labelStyle(.iconOnly).frame(width: 44, height: 44)
                    .background(.black.opacity(0.55), in: Circle())
            }.padding(8)
        }
        .overlay(alignment: .bottom) {
            if memoryPaused {
                Button("Paused for low memory. Resume in 3D") {
                    memoryPaused = false
                    update()
                }
            } else if let error {
                Text(error).font(.caption).foregroundStyle(.orange).padding(8).background(.black.opacity(0.75))
            } else if !immersive, let frame {
                HStack(spacing: 6) {
                    Text(frame.guided ? "Photo texture" : "Hexels")
                    Text("\(frame.image.width, format: .number.grouping(.never)) × \(frame.image.height, format: .number.grouping(.never))")
                        .monospacedDigit()
                    if detail != nil { ProgressView().controlSize(.mini).accessibilityLabel("Sharpening view") }
                }.font(.caption).padding(8).background(.black.opacity(0.65), in: Capsule()).padding(6)
                    .allowsHitTesting(false)
            }
        }
    }

    private var controls: some View {
        VStack(spacing: 8) {
            if model.isTraining {
                let goal = max(1, model.step, model.trainingGoalStep ?? 1)
                HStack {
                    Text(model.step >= 2_000 ? "Refining" : "Building")
                    ProgressView(value: Double(model.step), total: Double(goal)).tint(MemoryStyle.mint)
                    Button("Pause and save", action: model.stop)
                }.font(.caption)
            }
            Picker("Camera movement", selection: $mode) {
                ForEach(Mode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }.pickerStyle(.segmented)
            if heightClass != .compact {
                Text(mode.hint + " Two fingers pan. Pinch to zoom.")
                    .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            HStack(spacing: 10) {
                Button {
                    if request.position >= end { request.position = 0 }
                    playing.toggle()
                } label: {
                    Label(playing ? "Pause" : "Play", systemImage: playing ? "pause.fill" : "play.fill")
                        .frame(width: 44, height: 44)
                }
                Slider(value: $request.position, in: 0...end) { editing in
                    if editing { playing = false }
                    scrubbing = editing
                }
                .accessibilityLabel("Camera path")
                .accessibilityValue("View \(Int(request.position) + 1) of \(model.selectedTrainingViewCount)")
                Button(action: reset) { Label("Reset camera", systemImage: "arrow.counterclockwise").frame(width: 44, height: 44) }
            }
            .labelStyle(.iconOnly).font(.title3)
        }.padding(.horizontal).padding(.vertical, 6).frame(maxWidth: 580)
            .disabled(!ready || memoryPaused)
    }

    @ViewBuilder private var options: some View {
        if !model.isBusy {
            Button { model.buildMemory() } label: {
                Label(model.remaining > 0 ? "Resume building" : "Refine further", systemImage: "wand.and.stars")
            }
            Button {
                stop()
                review = true
            } label: { Label("Find angles", systemImage: "square.grid.2x2") }
            Button {
                stop()
                movie = true
            } label: { Label("Make a movie", systemImage: "film") }
            if let url = model.fusedSurfaceURL {
                Button("View mesh") {
                    var item = model.surfacePreview(url)
                    if let camera = frame?.camera { item.camera = camera }
                    mesh = item
                }
            }
            Divider()
            Button(pin == nil ? "Set as opening view" : "Replace opening view") { savePin(request) }
                .disabled(frame == nil || moving || preview != nil || error != nil)
            if let pin {
                Button("Go to opening view") { playing = false; mode = .orbit; request = pin }
                Button("Clear opening view", role: .destructive) { savePin(nil) }
            }
        } else {
            Button("Pause and save", action: model.stop)
        }
    }

    private func savePin(_ pose: TrainingWorker.Inspection?) {
        Task {
            do {
                try await model.worker.pin(pose)
                pin = await model.worker.pinnedView()
            } catch { self.error = error.localizedDescription }
        }
    }

    private func reset() {
        playing = false
        mode = .orbit
        request = .init(position: request.position, photos: request.photos)
        update()
    }

    private func drag(_ delta: SIMD2<Float>, _ pan: Bool) {
        guard let camera = frame?.camera else { return }
        playing = false
        var offset = request.offset ?? CaptureCameraOffset()
        let dx = delta.x * Float(camera.width) / camera.intrinsics[0]
        let dy = delta.y * Float(camera.height) / camera.intrinsics[1]
        do {
            if pan {
                let depth = offset.hasFocus ? offset.focusDepth : distance
                try offset.pan(right: -dx * depth, down: -dy * depth)
            } else {
                switch mode {
                case .orbit: try offset.orbit(yaw: -dx * 0.6, pitch: dy * 0.6)
                case .look: try offset.look(yaw: -dx, pitch: dy)
                case .walk:
                    try offset.pan(right: delta.x * distance * 0.65, down: 0)
                    try offset.dolly(forward: -delta.y * distance * 0.85)
                }
            }
            request.offset = offset
        } catch { self.error = error.localizedDescription }
    }

    private func zoom(_ factor: Float) {
        playing = false
        var offset = request.offset ?? CaptureCameraOffset()
        try? offset.setZoom(min(5, max(0.5, offset.zoom * factor)))
        request.offset = offset
    }

    private func pick(_ point: SIMD2<Float>) {
        playing = false
        picking?.cancel()
        marker = nil
        detail?.cancel()
        detail = nil
        let pose = request
        picking = Task {
            do {
                let offset = try await model.worker.focus(pose, at: point)
                guard !Task.isCancelled, request == pose else { return }
                mode = .orbit
                request.offset = offset
                distance = offset.focusDepth
                marker = point
                error = nil
                try await Task.sleep(for: .milliseconds(650))
            } catch is CancellationError {
                return
            } catch {
                if !Task.isCancelled && request == pose { self.error = error.localizedDescription }
            }
            marker = nil
        }
    }

    private func stop() {
        playing = false
        touching = false
        scrubbing = false
        model.movingCamera = false
        picking?.cancel()
        marker = nil
        preview?.cancel()
        preview = nil
        detail?.cancel()
        detail = nil
        Task { await model.worker.releaseImages() }
    }

    /// Coalesce gestures into a single pending pose. A slow frame cannot
    /// build up a backlog. Only the latest stationary pose gets the HD pass.
    private func update() {
        guard visible else { return }
        detail?.cancel()
        detail = nil
        guard preview == nil else { return }
        preview = Task {
            defer {
                if !Task.isCancelled {
                    preview = nil
                    if error == nil { sharpen() }
                }
            }
            do {
                repeat {
                    try Task.checkCancellation()
                    if request.offset == nil && !moving {
                        let base = request
                        let picked = try? await model.worker.focus(base, at: [0.5, 0.5], automatic: true)
                        try Task.checkCancellation()
                        if request == base && !moving { request.offset = picked ?? CaptureCameraOffset() }
                    }
                    if let offset = request.offset, offset.hasFocus && !moving { distance = offset.focusDepth }
                    let pose = request
                    let start = CACurrentMediaTime()
                    let result = try await model.worker.inspect(pose, live: model.isTraining, pass: .motion(longEdge: motionEdge))
                    try Task.checkCancellation()
                    frame = result
                    error = nil
                    let elapsed = CACurrentMediaTime() - start
                    if elapsed > 0.055 { motionEdge = max(384, motionEdge - 64) }
                    if elapsed < 0.026 { motionEdge = min(768, motionEdge + 64) }
                    if playing && request == pose {
                        if request.position >= end { playing = false }
                        else {
                            if elapsed < 1.0 / 30 { try await Task.sleep(for: .seconds(1.0 / 30 - elapsed)) }
                            if playing && request == pose {
                                let step = min(0.25, Float(CACurrentMediaTime() - start) * 3)
                                request.position = min(end, pose.position + step)
                            }
                        }
                    }
                    if pose == request { break }
                } while !Task.isCancelled
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                playing = false
                self.error = error.localizedDescription
            }
        }
    }

    private func sharpen() {
        guard visible, !moving, preview == nil, detail == nil else { return }
        let pose = request
        detail = Task {
            defer { if !Task.isCancelled { detail = nil; refreshed = Date() } }
            do {
                try await Task.sleep(for: .milliseconds(160))
                let result = try await model.worker.inspect(pose, live: model.isTraining, pass: .settled)
                guard !Task.isCancelled, request == pose, !moving else { return }
                frame = result
                error = nil
            } catch is CancellationError {
                return
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }
}

/// This view is exactly the fitted image, so taps exclude the letterbox bars.
/// Incremental motion keeps a two-finger pan and pinch independent.
private struct CameraGestures: UIViewRepresentable {
    @Binding var active: Bool
    let drag: (SIMD2<Float>, Bool) -> Void
    let zoom: (Float) -> Void
    let tap: (SIMD2<Float>) -> Void
    let reset: () -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeUIView(context: Context) -> UIView {
        let view = UIView()
        view.isMultipleTouchEnabled = true
        let target = context.coordinator
        let pan = UIPanGestureRecognizer(target: target, action: #selector(Coordinator.pan))
        pan.maximumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: target, action: #selector(Coordinator.pinch))
        pan.delegate = target
        pinch.delegate = target
        let single = UITapGestureRecognizer(target: target, action: #selector(Coordinator.tap))
        let double = UITapGestureRecognizer(target: target, action: #selector(Coordinator.reset))
        double.numberOfTapsRequired = 2
        single.require(toFail: double)
        for gesture in [pan, pinch, single, double] { view.addGestureRecognizer(gesture) }
        return view
    }

    func updateUIView(_ view: UIView, context: Context) { context.coordinator.input = self }

    @MainActor final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var input: CameraGestures
        init(_ input: CameraGestures) { self.input = input }

        func gestureRecognizer(_ first: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith second: UIGestureRecognizer) -> Bool {
            first.view === second.view && (first is UIPinchGestureRecognizer || second is UIPinchGestureRecognizer)
        }

        private func track(_ gesture: UIGestureRecognizer) -> Bool {
            input.active = gesture.view?.gestureRecognizers?.contains { $0.state == .began || $0.state == .changed } == true
            return gesture.state == .began || gesture.state == .changed
        }

        @objc func pan(_ pan: UIPanGestureRecognizer) {
            guard track(pan), let view = pan.view, !view.bounds.isEmpty else { return }
            let d = pan.translation(in: view)
            pan.setTranslation(.zero, in: view)
            input.drag([Float(d.x / view.bounds.width), Float(d.y / view.bounds.height)], pan.numberOfTouches == 2)
        }

        @objc func pinch(_ pinch: UIPinchGestureRecognizer) {
            guard track(pinch) else { return }
            input.zoom(Float(pinch.scale))
            pinch.scale = 1
        }

        @objc func tap(_ tap: UITapGestureRecognizer) {
            guard let view = tap.view, !view.bounds.isEmpty else { return }
            let point = tap.location(in: view)
            input.tap([Float(point.x / view.bounds.width), Float(point.y / view.bounds.height)])
        }

        @objc func reset() { input.reset() }
    }
}
