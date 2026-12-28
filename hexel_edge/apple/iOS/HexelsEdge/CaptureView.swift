import ARKit
import AVFoundation
import SceneKit
import SwiftUI
import UIKit
import simd

private enum CaptureStyle {
    static let mint = Color(red: 183 / 255, green: 240 / 255, blue: 209 / 255)
    static let ink = Color(red: 0.048, green: 0.065, blue: 0.066)
    static let paper = Color(red: 0.99, green: 0.98, blue: 0.95)
}

/// Camera, framing guide and the controls for one private scan.
struct CaptureView: View {
    let maximumLongEdge: Int
    let maximumSeeds: Int
    let onComplete: (URL) -> Void
    @StateObject private var controller = CaptureController()
    @State private var targetFrames = 48
    @State private var longEdge: Int
    @State private var completed = false
    @State private var isFinishing = false
    @State private var showDetails = false
    @State private var confirmDiscard = false
    @State private var operation: Task<Void, Never>?
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.openURL) private var openURL
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    init(maximumLongEdge: Int, maximumSeeds: Int, onComplete: @escaping (URL) -> Void) {
        self.maximumLongEdge = maximumLongEdge
        self.maximumSeeds = maximumSeeds
        self.onComplete = onComplete
        let supportsHD = maximumLongEdge >= 1280 && CaptureController.hdFormat != nil
        _longEdge = State(initialValue: supportsHD ? 1920 : min(maximumLongEdge, 1280))
    }

    private var permissionDenied: Bool {
        let authorization = AVCaptureDevice.authorizationStatus(for: .video)
        return authorization == .denied || authorization == .restricted
    }

    private var isWalkthrough: Bool { longEdge == CaptureSettings.walkthroughLongEdge }
    private var isLive: Bool { controller.isCapturing }
    private var ready: Bool { controller.canFinish }
    private var atLimit: Bool { controller.frameCount == controller.maxFrames }

    var body: some View {
        ZStack {
            CaptureStyle.ink.ignoresSafeArea()
            CaptureCameraView(session: controller.session, onRotate: controller.updateRotation)
                .ignoresSafeArea()
            LinearGradient(colors: [.black.opacity(0.48), .clear, .clear, .black.opacity(0.5)],
                           startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea().allowsHitTesting(false)
            if controller.isProcessing || isFinishing {
                saving
            } else {
                VStack(spacing: 12) {
                    topBar
                    GeometryReader { proxy in
                        let wide = proxy.size.height < 420 && proxy.size.width > 520
                        let layout = wide ? AnyLayout(HStackLayout(spacing: 14)) : AnyLayout(VStackLayout(spacing: 14))
                        layout {
                            framing
                            ViewThatFits(in: .vertical) {
                                panel.fixedSize(horizontal: false, vertical: true)
                                ScrollView { panel }.scrollBounceBehavior(.basedOnSize)
                            }
                            .frame(maxWidth: wide ? min(390, proxy.size.width * 0.5) : 510)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
                .padding(.horizontal, 16).padding(.vertical, 10)
            }
        }
        .preferredColorScheme(.dark)
        .foregroundStyle(CaptureStyle.paper)
        .tint(CaptureStyle.mint)
        .interactiveDismissDisabled(isLive || isFinishing)
        .alert("Discard this scan?", isPresented: $confirmDiscard) {
            Button("Keep scan", role: .cancel) {}
            Button("Discard", role: .destructive, action: cancel)
        } message: {
            Text("This removes the views saved during this scan.")
        }
        .onChange(of: confirmDiscard) { _, presented in controller.confirmDiscard(presented) }
        .alert("Scan needs attention", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } })) {
                Button("OK") { errorMessage = nil }
            } message: { Text(errorMessage ?? "") }
        .onChange(of: controller.error) { _, message in
            if !permissionDenied { errorMessage = message }
        }
        .task { if scenePhase == .active { await controller.preview() } }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active && !completed { Task { await controller.preview() } }
        }
        .onChange(of: controller.frameCount) { _, _ in
            if atLimit && ready && !confirmDiscard { finish() }
        }
        .sensoryFeedback(.success, trigger: ready) { _, available in available }
        .onDisappear {
            operation?.cancel()
            if completed { controller.session.pause() }
            else { controller.cancel() }
        }
    }

    private var topBar: some View {
        HStack(spacing: 10) {
            Button {
                if isLive && controller.frameCount > 0 { confirmDiscard = true }
                else { cancel() }
            } label: { icon("xmark") }
            .accessibilityLabel("Close camera")
            Spacer(minLength: 0)
            HStack(spacing: 7) {
                if isLive {
                    Circle().fill(controller.tracking == "Normal" ? CaptureStyle.mint : .orange)
                        .frame(width: 8, height: 8)
                    Text(controller.tracking == "Normal" ? "Tracking" : controller.tracking)
                } else {
                    Label("On device", systemImage: "lock.fill")
                }
            }
            .font(.subheadline.weight(.medium)).multilineTextAlignment(.center)
            .padding(.horizontal, 14).padding(.vertical, 10)
            .background(CaptureStyle.ink.opacity(0.86), in: Capsule())
            Spacer(minLength: 0)
            if isLive {
                Button { showDetails.toggle() } label: { icon(showDetails ? "info.circle.fill" : "info.circle") }
                    .accessibilityLabel(showDetails ? "Hide scan details" : "Show scan details")
            } else {
                Menu { captureSettings } label: { icon("slider.horizontal.3") }
                    .accessibilityLabel("Capture settings")
            }
        }
        .buttonStyle(.plain)
    }

    private func icon(_ name: String) -> some View {
        Image(systemName: name).font(.body.weight(.semibold))
            .foregroundStyle(CaptureStyle.paper)
            .frame(width: 46, height: 46)
            .background(CaptureStyle.ink.opacity(0.86), in: Circle())
    }

    private var framing: some View {
        GeometryReader { area in
            let edge = max(0, min(area.size.width, area.size.height, 480) - 32)
            if edge >= 80 && !controller.isPaused && (controller.isPreviewing || isLive) {
                Canvas { context, size in
                    let line = min(edge / 6, 26)
                    var corners = Path()
                    for x in [CGFloat.zero, size.width] {
                        for y in [CGFloat.zero, size.height] {
                            corners.move(to: CGPoint(x: x + (x == 0 ? line : -line), y: y))
                            corners.addLine(to: CGPoint(x: x, y: y))
                            corners.addLine(to: CGPoint(x: x, y: y + (y == 0 ? line : -line)))
                        }
                    }
                    context.stroke(corners, with: .color(ready ? CaptureStyle.mint : CaptureStyle.paper),
                                   style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
                }
                .frame(width: edge, height: edge)
                .shadow(color: .black.opacity(0.6), radius: 2)
                .position(x: area.size.width / 2, y: area.size.height / 2)
            }
        }
        .allowsHitTesting(false).accessibilityHidden(true)
    }

    private var panel: some View {
        VStack(alignment: .leading, spacing: 12) {
            if isLive { liveControls } else { startControls }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(CaptureStyle.ink.opacity(0.94), in: RoundedRectangle(cornerRadius: 26))
        .overlay(RoundedRectangle(cornerRadius: 26).strokeBorder(.white.opacity(0.12)))
    }

    private var liveControls: some View {
        let layout = dynamicTypeSize.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout())
        return Group {
            layout {
                Text("\(controller.frameCount) / \(controller.maxFrames) views")
                    .font(.headline.monospacedDigit()).foregroundStyle(CaptureStyle.mint)
                if let overlap = controller.overlap {
                    Spacer(minLength: 0)
                    Text("≈ \(Int((overlap * 100).rounded()))% overlap")
                        .font(.subheadline.monospacedDigit())
                        .accessibilityLabel("Estimated overlap \(Int((overlap * 100).rounded())) percent")
                }
            }
            ProgressView(value: Double(controller.frameCount), total: Double(controller.maxFrames))
                .accessibilityLabel("Saved views")
            layout {
                VStack(alignment: .leading, spacing: 5) {
                    Text(controller.guidance).font(.subheadline.weight(.medium))
                        .fixedSize(horizontal: false, vertical: true)
                    if showDetails {
                        Text("\(controller.guide.distinctPositions) positions · \(Int((controller.translationSpan * 100).rounded())) cm span")
                        Text("\(controller.pointCount.formatted()) points · \(controller.supportsDepth ? "Depth" : "Tracked features")")
                    }
                }
                .font(.caption.monospacedDigit()).frame(maxWidth: .infinity, alignment: .leading)
                if !controller.guide.points.isEmpty {
                    CaptureCloud(guide: controller.guide)
                        .frame(width: showDetails ? 112 : 78, height: showDetails ? 90 : 60)
                        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
                        .accessibilityHint("Drag to rotate")
                }
            }
            if ready {
                primaryButton("Build scene", symbol: "cube", action: finish)
            } else if atLimit {
                primaryButton("Close scan", symbol: "xmark") { confirmDiscard = true }
            } else {
                Label(remaining, systemImage: "viewfinder")
                    .font(.subheadline.weight(.medium)).foregroundStyle(CaptureStyle.mint)
            }
        }
    }

    private var remaining: String {
        if controller.frameCount < 12 { return "Build available from 12 views" }
        if controller.translationSpan < 0.12 { return "Move 12 cm from where you started" }
        return "Find more detail · \(controller.pointCount) of 64 points"
    }

    @ViewBuilder private var startControls: some View {
        if permissionDenied {
            Text("Allow camera access").font(.title3.bold())
            Text("Use the camera to capture a scene. The images stay on this device.").font(.subheadline)
            if let url = URL(string: UIApplication.openSettingsURLString) {
                primaryButton("Open Settings", symbol: "gearshape") { openURL(url) }
            }
        } else {
            Text(isWalkthrough ? "Start in a doorway" : "Frame a still subject")
                .font(.title3.weight(.semibold))
            Text(isWalkthrough ? "Walk slowly, keeping both sides of each doorway in view. Return to where you started." :
                 "Find good light. Move slowly around your subject and keep it centered. The camera saves each new angle.")
                .font(.subheadline).fixedSize(horizontal: false, vertical: true)
            if controller.isPreviewing {
                primaryButton("Start scan", symbol: "camera.fill", action: start)
                Text("Up to \(targetFrames) views · \(isWalkthrough ? "4K" : "\(longEdge) px") · Saved on device")
                    .font(.caption).foregroundStyle(.secondary).frame(maxWidth: .infinity)
            } else if controller.error != nil {
                primaryButton("Try again", symbol: "arrow.clockwise") {
                    operation = Task { await controller.preview() }
                }
            } else {
                ProgressView("Opening camera…").frame(maxWidth: .infinity)
            }
        }
    }

    private func primaryButton(_ title: String, symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: symbol)
                .font(.headline).multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 52)
                .foregroundStyle(CaptureStyle.ink)
                .background(CaptureStyle.mint, in: Capsule())
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder private var captureSettings: some View {
        Picker("View limit", selection: $targetFrames) {
            Text("24 · Quick").tag(24)
            Text("48 · Balanced").tag(48)
            Text("64 · More coverage").tag(64)
            if isWalkthrough { Text("96 · Walkthrough").tag(96) }
            else {
                Text("128 · Extended").tag(128)
                Text("256 · Extended").tag(256)
            }
        }
        Picker("Image detail", selection: Binding(get: { longEdge }, set: { value in
            if isWalkthrough != (value == CaptureSettings.walkthroughLongEdge) {
                targetFrames = value == CaptureSettings.walkthroughLongEdge ? 96 : 48
            }
            longEdge = value
        })) {
            Text("640 px").tag(640)
            if maximumLongEdge >= 960 { Text("960 px").tag(960) }
            if maximumLongEdge >= 1280 { Text("1280 px").tag(1280) }
            if maximumLongEdge >= 1280 && CaptureController.hdFormat != nil {
                Text("Full HD · 1920 px").tag(1920)
            }
            if CaptureController.walkthroughFormat != nil {
                Text("4K · Walkthrough").tag(CaptureSettings.walkthroughLongEdge)
            }
        }
    }

    private var saving: some View {
        ZStack {
            CaptureStyle.ink.opacity(0.92).ignoresSafeArea()
            VStack(spacing: 18) {
                ProgressView().controlSize(.large)
                Text("Preparing your scene").font(.title2.weight(.semibold))
                Text(controller.status).font(.subheadline).multilineTextAlignment(.center).frame(maxWidth: 360)
                Button("Cancel", role: .cancel) { confirmDiscard = true }.buttonStyle(.bordered)
            }
            .padding(24)
        }
    }

    private func start() {
        showDetails = false
        let capacity = min(100_000, max(64, maximumSeeds))
        let settings = CaptureSettings(maxFrames: targetFrames, longEdge: longEdge,
            maxSeeds: capacity, voxelSize: isWalkthrough || capacity <= 25_000 ? 0.020 : 0.012)
        controller.start(settings: settings)
    }

    private func finish() {
        guard !isFinishing else { return }
        isFinishing = true
        operation = Task {
            defer { isFinishing = false }
            do {
                let url = try await controller.finish()
                try Task.checkCancellation()
                // finish pauses ARSession before returning. Training import
                // begins only after the camera no longer owns its resources.
                completed = true
                onComplete(url)
            } catch is CancellationError {
                // Cancellation closes capture without presenting a second alert.
            } catch { errorMessage = error.localizedDescription }
        }
    }

    private func cancel() {
        operation?.cancel()
        controller.cancel()
        dismiss()
    }
}

/// Orthographic inspection of the recorded samples, with the camera route
/// drawn in mint. Redraw only for a new observation or a drag.
private struct CaptureCloud: View {
    let guide: CaptureGuide
    @State private var angles = SIMD2<Float>(0.3, 0.42)
    @GestureState private var drag = CGSize.zero

    private func rotation(_ movement: CGSize) -> SIMD2<Float> {
        SIMD2(angles.x + Float(movement.width) * 0.018,
              max(-1.5, min(1.5, angles.y + Float(movement.height) * 0.018)))
    }

    var body: some View {
        let angle = rotation(drag)
        Canvas(rendersAsynchronously: true) { context, size in
            guard !guide.points.isEmpty else { return }
            let right = SIMD3(cos(angle.x), 0, -sin(angle.x))
            let toward = SIMD3(sin(angle.x) * cos(angle.y), sin(angle.y), cos(angle.x) * cos(angle.y))
            let down = simd_cross(right, toward)
            func project(_ p: SIMD3<Float>) -> SIMD3<Float> {
                SIMD3(simd_dot(p, right), simd_dot(p, down), simd_dot(p, toward))
            }
            let points = guide.points.map { (p: project($0.position), color: $0.color) }.sorted { $0.p.z < $1.p.z }
            let route = guide.route.map(project)
            var low = points[0].p, high = low
            for dot in points { low = simd_min(low, dot.p); high = simd_max(high, dot.p) }
            for p in route { low = simd_min(low, p); high = simd_max(high, p) }
            let center = (low + high) * 0.5
            let scale = min((size.width - 10) / CGFloat(max(0.10, high.x - low.x)),
                            (size.height - 10) / CGFloat(max(0.10, high.y - low.y)))
            func screen(_ p: SIMD3<Float>) -> CGPoint {
                CGPoint(x: size.width / 2 + CGFloat(p.x - center.x) * scale,
                        y: size.height / 2 + CGFloat(p.y - center.y) * scale)
            }
            for dot in points {
                let p = screen(dot.p), rgb = dot.color
                let color = Color(.sRGB, red: Double(rgb.x), green: Double(rgb.y), blue: Double(rgb.z))
                context.fill(Path(CGRect(x: p.x - 1, y: p.y - 1, width: 2, height: 2)), with: .color(color))
            }
            var path = Path()
            path.addLines(route.map(screen))
            context.stroke(path, with: .color(CaptureStyle.mint), lineWidth: 1.5)
            if let last = route.last {
                let p = screen(last)
                context.fill(Path(ellipseIn: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)), with: .color(CaptureStyle.mint))
            }
        }
        .contentShape(Rectangle())
        .gesture(DragGesture().updating($drag) { value, offset, _ in offset = value.translation }
            .onEnded { angles = rotation($0.translation) })
        .accessibilityLabel("3D preview of measured points and camera path")
        .accessibilityValue("\(guide.points.count) sampled points, \(guide.distinctPositions) camera positions")
    }
}

private struct CaptureCameraView: UIViewRepresentable {
    let session: ARSession
    let onRotate: (CaptureRotation) -> Void

    /// Use the scene hosting this camera, including in iPad multiwindow.
    final class Preview: ARSCNView {
        var onRotate: ((CaptureRotation) -> Void)?

        override func layoutSubviews() {
            super.layoutSubviews()
            guard let scene = window?.windowScene else { return }
            let orientation: UIInterfaceOrientation
            if #available(iOS 26.0, *) { orientation = scene.effectiveGeometry.interfaceOrientation }
            else { orientation = scene.interfaceOrientation }
            switch orientation {
            case .portrait: onRotate?(.clockwise)
            case .portraitUpsideDown: onRotate?(.counterclockwise)
            case .landscapeLeft: onRotate?(.halfTurn)
            case .landscapeRight: onRotate?(.native)
            default: break
            }
        }
    }

    func makeUIView(context: Context) -> ARSCNView {
        let view = Preview(frame: .zero)
        view.onRotate = onRotate
        view.backgroundColor = .black
        view.session = session
        view.scene = SCNScene()
        view.preferredFramesPerSecond = 30
        view.automaticallyUpdatesLighting = true
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}

    static func dismantleUIView(_ uiView: ARSCNView, coordinator: ()) {
        uiView.session.pause()
        uiView.isPlaying = false
    }
}
