import HexelsMetal
import SwiftUI
import UIKit

/// Show the actual interpolated views. The diagnostic only helps locate gaps.
struct SceneReview: View {
    let worker: TrainingWorker
    let count: Int
    let select: (Float) -> Void
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @State private var angles: [Angle] = []
    @State private var error: String?
    @State private var paused = false

    private struct Angle: Identifiable {
        let id: Int
        let image: CGImage
        let support: ViewSupport
    }

    private var pairs: [Int] {
        DevicePolicy.selectTrainingIndices(Array(0..<max(0, count - 1)), limit: 8)
    }

    private var strongest: Angle? {
        angles.max { $0.support.agreement < $1.support.agreement }
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Text("Tap an angle to explore it. Each preview is halfway between two photos.")
                    if let error {
                        Text(error).foregroundStyle(.orange)
                    } else if paused {
                        Text("Closed previews to free memory. Try again when other apps are closed.")
                    } else if angles.count < pairs.count {
                        ProgressView(value: Double(angles.count), total: Double(max(1, pairs.count))) {
                            Text("Checking \(angles.count + 1) of \(pairs.count)")
                        }
                    } else if let strongest {
                        if strongest.support.agreement >= 0.6 {
                            Button { select(Float(strongest.id) + 0.5); dismiss() } label: {
                                Label("Open strongest match", systemImage: "viewfinder")
                            }
                            .buttonStyle(MemoryButton(primary: true))
                        }
                        if angles.contains(where: { $0.support.coverage < 0.8 || $0.support.agreement < 0.5 }) {
                            Label("Some angles have gaps or conflicting details. For another scan, move in smaller steps and keep more of the subject in view.", systemImage: "camera.viewfinder")
                                .font(.subheadline).foregroundStyle(.secondary)
                        }
                    }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 145, maximum: 320), spacing: 12)], spacing: 18) {
                        ForEach(angles) { angle in
                            Button {
                                select(Float(angle.id) + 0.5)
                                dismiss()
                            } label: {
                                VStack(alignment: .leading, spacing: 5) {
                                    Image(decorative: angle.image, scale: 1).resizable().scaledToFit()
                                        .clipShape(RoundedRectangle(cornerRadius: 12))
                                    Text("Views \(angle.id + 1)–\(angle.id + 2)").font(.subheadline.bold())
                                    Text("\(angle.support.coverage, format: .percent.precision(.fractionLength(0))) depth")
                                    Text("\(angle.support.agreement, format: .percent.precision(.fractionLength(0))) photo match")
                                        .foregroundStyle(MemoryStyle.mint)
                                }
                                .font(.caption).monospacedDigit()
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            .buttonStyle(.plain).accessibilityElement(children: .combine)
                        }
                    }
                    Text("Depth is the area covered by the model. Photo match is the area where both photos show similar color at that depth. Lighting and movement can affect the match. Inspect the details before sharing.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                .padding(20).frame(maxWidth: 700)
            }
            .background(MemoryStyle.ink)
            .navigationTitle("Find angles").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .preferredColorScheme(.dark).tint(MemoryStyle.mint)
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            paused = true
            angles = []
        }
        .task(id: phase == .active && !paused) {
            guard phase == .active && !paused else { return }
            do {
                for pair in pairs.dropFirst(angles.count) {
                    try Task.checkCancellation()
                    let support = try await worker.checkAngle(pair: pair)
                    let view = try await worker.inspect(.init(position: Float(pair) + 0.5), live: true)
                    try Task.checkCancellation()
                    angles.append(Angle(id: pair, image: view.image, support: support))
                }
            } catch where Task.isCancelled { return }
            catch { self.error = error.localizedDescription }
        }
        .onDisappear { Task { await worker.releaseImages() } }
    }
}
