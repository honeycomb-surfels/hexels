import HexelsMetal
import SceneKit
import SwiftUI

struct SurfacePreviewItem: Identifiable, Sendable {
    let url: URL
    let title: String
    var coloredPLY: URL?
    var camera: HexelCamera?
    let worker: TrainingWorker
    var id: String { url.absoluteString }
}

/// Inspect an existing capture or fused surface without running fusion again.
struct SurfacePreviewView: View {
    let item: SurfacePreviewItem
    @State private var preview: (scene: SCNScene, url: URL)?
    @State private var photoTexture = true
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Group {
                if let preview {
                    SceneView(scene: preview.scene, options: [.allowsCameraControl, .autoenablesDefaultLighting],
                              preferredFramesPerSecond: 30)
                        .background(Color.black)
                        .safeAreaInset(edge: .bottom) {
                            let root = preview.scene.rootNode
                            let base = preview.url.pathExtension == "ply" ? "Vertex color" : "Geometry"
                            if let photos = root.childNode(withName: "photos", recursively: false),
                               let plain = root.childNode(withName: "plain", recursively: false) {
                                Picker("Surface appearance", selection: $photoTexture) {
                                    Text("Photo texture").tag(true)
                                    Text(base).tag(false)
                                }
                                .pickerStyle(.segmented).frame(maxWidth: 360)
                                .padding(8).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
                                .padding(.bottom)
                                .onChange(of: photoTexture) { _, enabled in
                                    photos.isHidden = !enabled
                                    plain.isHidden = enabled
                                }
                            } else {
                                Text(base).font(.caption).padding(8).background(.regularMaterial, in: Capsule()).padding(.bottom)
                            }
                        }
                        .accessibilityLabel("\(item.title). Drag to rotate and pinch to zoom.")
                } else if let errorMessage {
                    ContentUnavailableView("Preview unavailable", systemImage: "cube.transparent",
                                           description: Text(errorMessage))
                } else { ProgressView("Opening surface…") }
            }
            .navigationTitle(item.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
                ToolbarItem(placement: .topBarLeading) {
                    if let preview {
                        ShareLink(item: preview.url) { Label("Export \(preview.url.pathExtension.uppercased())", systemImage: "square.and.arrow.up") }
                    }
                }
            }
            .task {
                do {
                    let loaded = try await Self.loadScene(item)
                    try Task.checkCancellation()
                    preview = loaded
                } catch is CancellationError { return }
                catch { errorMessage = error.localizedDescription }
            }
        }
    }

    /// Exercise the same camera, materials and default mode as the interactive inspector.
    static func renderPhotoPreview(_ item: SurfacePreviewItem) async throws -> Data {
        let preview = try await loadScene(item)
        guard let camera = item.camera, let photos = preview.scene.rootNode.childNode(withName: "photos", recursively: false),
              !photos.isHidden else { throw HexelsError.unavailable("Photo texture unavailable for this surface") }
        let renderer = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        renderer.scene = preview.scene
        renderer.pointOfView = preview.scene.rootNode.childNodes.first { $0.camera != nil }
        let size = CGSize(width: camera.width, height: camera.height)
        guard let png = renderer.snapshot(atTime: 0, with: size, antialiasingMode: .multisampling4X).pngData() else {
            throw HexelsError.unavailable("Could not render the surface preview")
        }
        return png
    }

    nonisolated private static func loadScene(_ item: SurfacePreviewItem) async throws
        -> sending (scene: SCNScene, url: URL) {
        let scene: SCNScene
        let url: URL
        let mesh = item.coloredPLY.flatMap { try? SurfaceExport.readFusedPLY(from: $0) }
            ?? (item.coloredPLY == nil ? try? SurfaceExport.readCapturedOBJ(from: item.url) : nil)
        if let mesh {
            let texture = try? await item.worker.surfaceTexture(mesh, for: item.url, view: item.camera)
            try Task.checkCancellation()
            scene = SCNScene()
            url = item.coloredPLY ?? item.url
            let base = geometry(mesh)
            let plain = SCNNode(geometry: base)
            plain.name = "plain"
            scene.rootNode.addChildNode(plain)
            if let texture, !texture.indices.isEmpty, let textured = photoGeometry(mesh, texture: texture) {
                let photos = SCNNode(geometry: textured)
                photos.name = "photos"
                if !texture.uncovered.isEmpty {
                    let faces = SCNGeometryElement(indices: texture.uncovered, primitiveType: .triangles)
                    let remainder = SCNGeometry(sources: base.sources, elements: [faces])
                    remainder.materials = base.materials
                    photos.addChildNode(SCNNode(geometry: remainder))
                }
                plain.isHidden = true
                scene.rootNode.addChildNode(photos)
            }
        } else {
            // Keep support for older surfaces with a different file layout.
            try Task.checkCancellation()
            scene = try SCNScene(url: item.url, options: [.checkConsistency: true, .createNormalsIfAbsent: true])
            url = item.url
        }
        let bounds = scene.rootNode.boundingBox
        let center = SCNVector3((bounds.min.x + bounds.max.x) / 2,
                                (bounds.min.y + bounds.max.y) / 2,
                                (bounds.min.z + bounds.max.z) / 2)
        let radius = max(0.05, max(bounds.max.x - bounds.min.x,
                                  max(bounds.max.y - bounds.min.y, bounds.max.z - bounds.min.z)) / 2)
        let camera = SCNNode()
        camera.camera = SCNCamera()
        camera.camera?.zNear = max(0.001, Double(radius) / 1000)
        camera.camera?.zFar = max(100, Double(radius) * 100)
        if let view = item.camera {
            // Open at the selected viewpoint. Faraway fragments can dominate the mesh bounds.
            // Convert right/down/forward camera axes to SceneKit's right/up/back.
            let m = view.cameraToWorld
            camera.simdTransform = simd_float4x4(columns: (
                SIMD4(m[0], m[4], m[8], 0), SIMD4(-m[1], -m[5], -m[9], 0),
                SIMD4(-m[2], -m[6], -m[10], 0), SIMD4(m[3], m[7], m[11], 1)))
            camera.camera?.projectionDirection = .horizontal
            camera.camera?.fieldOfView = CGFloat(2 * atan(Float(view.width) / (2 * view.intrinsics[0])) * 180 / .pi)
            camera.camera?.zNear = Double(view.near)
        } else {
            camera.position = SCNVector3(center.x + radius * 1.8,
                                         center.y + radius * 1.0, center.z + radius * 2.8)
            camera.look(at: center)
        }
        scene.rootNode.addChildNode(camera)
        return (scene, url)
    }

    nonisolated private static func source<V>(_ values: [V], _ semantic: SCNGeometrySource.Semantic,
                                              components: Int) -> SCNGeometrySource {
        SCNGeometrySource(data: values.withUnsafeBytes { Data($0) }, semantic: semantic,
            vectorCount: values.count, usesFloatComponents: true, componentsPerVector: components,
            bytesPerComponent: 4, dataOffset: 0, dataStride: MemoryLayout<V>.stride)
    }

    nonisolated private static func photoGeometry(_ mesh: TriangleSurface, texture: SurfaceTexture) -> SCNGeometry? {
        guard let provider = CGDataProvider(data: texture.rgba as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(width: texture.width, height: texture.height, bitsPerComponent: 8,
                  bitsPerPixel: 32, bytesPerRow: texture.width * 4, space: space,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else { return nil }
        let positions = texture.sourceVertices.map { mesh.vertices[Int($0)] }
        let geometry = SCNGeometry(sources: [source(positions, .vertex, components: 3),
                                             source(texture.uv, .texcoord, components: 2)],
                                   elements: [SCNGeometryElement(indices: texture.indices, primitiveType: .triangles)])
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = image
        material.diffuse.mipFilter = .none
        material.isDoubleSided = true
        geometry.materials = [material]
        return geometry
    }

    nonisolated private static func geometry(_ mesh: TriangleSurface) -> SCNGeometry {
        var sources = [source(mesh.vertices, .vertex, components: 3)]
        if let colors = mesh.colors {
            // SceneKit shades in linear space. The PLY stores encoded sRGB.
            func linear(_ s: Float) -> Float {
                s <= 0.04045 ? s / 12.92 : pow((s + 0.055) / 1.055, 2.4)
            }
            let rgba = colors.map { SIMD4(linear($0.x), linear($0.y), linear($0.z), 1) }
            sources.append(source(rgba, .color, components: 4))
        } else {
            var normals = [SIMD3<Float>](repeating: .zero, count: mesh.vertices.count)
            for face in mesh.triangles {
                let i = Int(face.x), j = Int(face.y), k = Int(face.z)
                let n = simd_cross(mesh.vertices[j] - mesh.vertices[i], mesh.vertices[k] - mesh.vertices[i])
                normals[i] += n; normals[j] += n; normals[k] += n
            }
            sources.append(source(normals.map { simd_length_squared($0) > 0 ? simd_normalize($0) : SIMD3(0, 0, 1) },
                                  .normal, components: 3))
        }
        var indices = [UInt32]()
        indices.reserveCapacity(mesh.triangles.count * 3)
        for face in mesh.triangles {
            indices.append(face.x)
            indices.append(face.y)
            indices.append(face.z)
        }
        let triangles = SCNGeometryElement(indices: indices, primitiveType: .triangles)
        let geometry = SCNGeometry(sources: sources, elements: [triangles])
        let material = SCNMaterial()
        material.lightingModel = mesh.colors == nil ? .lambert : .constant
        material.diffuse.contents = UIColor.white
        material.isDoubleSided = true
        geometry.materials = [material]
        return geometry
    }
}
