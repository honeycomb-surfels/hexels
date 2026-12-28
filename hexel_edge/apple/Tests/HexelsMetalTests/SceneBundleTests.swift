import CoreGraphics
import Foundation
import ImageIO
import HexelsMetal
import Metal

final class SceneBundleTests {
    private var directories: [URL] = []

    deinit {
        for directory in directories { try? FileManager.default.removeItem(at: directory) }
    }
    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        directories.append(url)
        return url
    }

    @discardableResult
    private func writeBundle(at root: URL, grayCard: Bool = false,
                             change: (inout [String: Any]) -> Void = { _ in }) throws -> URL {
        let images = root.appendingPathComponent("images", isDirectory: true)
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        // Four distinct corners detect accidental image flips/transposes in decoding.
        let side = grayCard ? 16 : 2
        let center = Double(side-1) / 2
        let rgba: [UInt8] = grayCard
            ? Array(repeating: [UInt8(128),128,128,255], count: side * side).flatMap { $0 }
            : [255,0,0,255, 0,255,0,255, 0,0,255,255, 255,255,0,255]
        let provider = try requireValue(CGDataProvider(data: Data(rgba) as CFData))
        let colorSpace = try requireValue(CGColorSpace(name: CGColorSpace.sRGB))
        let image = try requireValue(CGImage(width: side, height: side, bitsPerComponent: 8,
            bitsPerPixel: 32, bytesPerRow: side * 4, space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try requireValue(CGImageDestinationCreateWithURL(
            images.appendingPathComponent("00000.png") as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try expect(CGImageDestinationFinalize(destination))
        var parameters = Data()
        for number in IndependentReference.fixture().map(Float.init) {
            var value = number.bitPattern.littleEndian
            withUnsafeBytes(of: &value) { parameters.append(contentsOf: $0) }
        }
        try parameters.write(to: root.appendingPathComponent("parameters.f32"))
        try Data([0, 0, 0, 0]).write(to: root.appendingPathComponent("view_order.u32"))
        var manifest: [String: Any] = [
            "schema_version": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
            "primitive_count": 1, "parameters_file": "parameters.f32",
            "view_order_file": "view_order.u32", "background": [0.0, 0.0, 0.0],
            "frames": [["name": "00000.png", "image": "images/00000.png", "width": side, "height": side,
                        "intrinsics": [Double(side), Double(side), center, center],
                        "camera_to_world": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                        "split": "train"]]
        ]
        change(&manifest)
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
        return root
    }

    func testBundleRoundTripAndCalibratedImageOrientation() throws {
        let root = try writeBundle(at: temporaryDirectory())
        let bundle = try SceneBundle(url: root)
        try expectEqual(bundle.initialParameters, IndependentReference.fixture().map(Float.init))
        try expectEqual(bundle.viewOrder, [0])
        try expectEqual(bundle.frames.count, 1)
        let pixels = try bundle.image(for: bundle.frames[0])
        try expectEqual(pixels, [SIMD4<Float>(1, 0, 0, 1), SIMD4<Float>(0, 1, 0, 1),
                                SIMD4<Float>(0, 0, 1, 1), SIMD4<Float>(1, 1, 0, 1)])
    }

    func testSurfaceTextureVisibilityAndCalibration() throws {
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            let frame = (manifest["frames"] as! [[String: Any]])[0]
            var heldOut = frame
            heldOut["name"] = "test"
            heldOut["split"] = "test"
            manifest["frames"] = [frame, heldOut]
        }
        let bundle = try SceneBundle(url: root)
        let front: [SIMD3<Float>] = [SIMD3(-0.5, -0.5, 2), SIMD3(-0.5, 0.5, 2), SIMD3(0.5, -0.5, 2)]
        let surface = try TriangleSurface(vertices: front + front.map { $0 * 2 } + [SIMD3(2, 0, 2)],
                                          triangles: [SIMD3(0, 1, 2), SIMD3(3, 4, 5), SIMD3(0, 1, 6)])
        let result = try SurfaceTexture.build(surface: surface, bundle: bundle, training: [0])
        try expectEqual(result.sourceVertices, [0, 1, 2])
        try expectEqual(result.indices, [0, 1, 2])
        try expectEqual(result.uncovered, [3, 4, 5, 0, 1, 6])
        try expectEqual(result.uv, [SIMD2(0.25, 0.25), SIMD2(0.25, 0.75), SIMD2(0.75, 0.25)])
        try expectEqual(Array(result.rgba.prefix(12)), [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255])
        for invalid in [[0, 0], [1], [2], []] {
            try expectThrows(try SurfaceTexture.build(surface: surface, bundle: bundle, training: invalid))
        }

        // A magnified view of a patch can disagree at depth edges. When
        // opening from the first camera, its matching rays should win.
        let pair = try writeBundle(at: temporaryDirectory()) { manifest in
            let frame = (manifest["frames"] as! [[String: Any]])[0]
            var detail = frame
            detail["name"] = "close"
            detail["camera_to_world"] = [1.0,0,0,0, 0,1,0,0, 0,0,1,1.4, 0,0,0,1]
            manifest["frames"] = [frame, detail]
        }
        let two = try SceneBundle(url: pair)
        let patch = try TriangleSurface(vertices: front.map { SIMD3($0.x * 0.2, $0.y * 0.2, $0.z) },
                                        triangles: [SIMD3(0,1,2)])
        let anchored = try SurfaceTexture.build(surface: patch, bundle: two, training: [0,1], view: two.frames[0].camera)
        let free = try SurfaceTexture.build(surface: patch, bundle: two, training: [0,1])
        try expect(anchored.uv.count == 3 && anchored.uv.allSatisfy { $0.x < 0.5 })
        try expect(free.uv.count == 3 && free.uv.allSatisfy { $0.x > 0.5 })
    }

    private func checkStandaloneExposure(_ bundle: SceneBundle, _ engine: MetalHexelTrainer,
                                         near: HexelCamera, far: HexelCamera) throws {
        let target = Array(repeating: SIMD4<Float>(0.25, 0.25, 0.25, 1), count: 384 * 192)
        var pixels = Array(repeating: SIMD4<Float>(0.5, 0.5, 0.5, 1), count: target.count)
        for i in 0..<(pixels.count / 4) { pixels[i] = SIMD4(0.1, 0.1, 0.1, 1) }
        func fit(_ values: [SIMD4<Float>]) -> Float? {
            values.withUnsafeBufferPointer {
                TrainingExposure.fittedGain(prediction: $0, target: target, width: 384, height: 192)
            }
        }
        let learned = try requireValue(fit(pixels))
        try expectEqual(learned, 2, accuracy: 1e-5)
        try expectEqual(fit([]), nil)
        try expectEqual(fit(Array(repeating: SIMD4(0.5, 0.5, 0.5, 0), count: target.count)), nil)

        let training = [0, 1, 2, 3]
        func gain(_ camera: HexelCamera, _ gains: [Int: Float]) throws -> Float {
            try TrainingExposure.outputGain(camera: camera, bundle: bundle, training: training, gains: gains)
        }
        let selected = try gain(near, [1: learned])
        try expectEqual(selected, 0.5, accuracy: 0.003)
        try expectEqual(try gain(near, [1: learned, 4: 0.3]), selected)
        try expectEqual(try gain(near, [:]), 1)
        try expectEqual(try gain(near, [1: 1.01]), 1)
        try expectEqual(try gain(far, [1: learned]), 1)
        try expectThrows(try gain(near, [1: .nan]))
        for invalid in [[0, 1, 4], [0, 1, 1], [-1], []] {
            try expectThrows(try TrainingExposure.outputGain(camera: near, bundle: bundle, training: invalid, gains: [:]))
        }
        let raw = try engine.render(camera: near, background: bundle.background)
        let adjusted = try engine.render(camera: near, background: bundle.background, exposure: selected)
        let tiled = try engine.renderTiled(camera: near, background: bundle.background, tileEdge: 64, exposure: selected)
        for (i, pixel) in adjusted.enumerated() {
            try expectEqual(pixel.w, raw[i].w)
            for channel in 0..<3 {
                try expectEqual(pixel[channel], raw[i][channel] * selected, accuracy: 1e-5)
                try expectEqual(Float(tiled.image.rgba[4 * i + channel]) / 255,
                                min(1, max(0, pixel[channel])), accuracy: 1.1 / 255)
            }
        }
        try expectThrows(try engine.renderTiled(camera: near, background: bundle.background, photos: (bundle, training),
                                               exposure: selected))
    }

    private func checkLocalPhotoExposure() throws {
        let root = try writeBundle(at: temporaryDirectory(), grayCard: true) { manifest in
            let original = (manifest["frames"] as! [[String: Any]])[0]
            manifest["frames"] = (0...4).map { index -> [String: Any] in
                var frame = original
                frame["name"] = "view-\(index)"
                let x = index == 4 ? 0.1 : Double(index - 1)
                frame["camera_to_world"] = [1.0,0,0,x, 0,1,0,0, 0,0,1,0, 0,0,0,1]
                if index == 4 { frame["split"] = "test"; frame["image"] = "reserved.png" }
                return frame
            }
        }
        let reserved = root.appendingPathComponent("reserved.png")
        try FileManager.default.copyItem(at: root.appendingPathComponent("images/00000.png"), to: reserved)
        let bundle = try SceneBundle(url: root)
        var model = bundle.initialParameters
        model[3] = log(8); model[4] = log(8); model[18] = 6
        let engine = try MetalHexelTrainer(parameters: model)
        let training = [0, 1, 2, 3]
        let near = try bundle.frames[4].camera.resized(width: 91, height: 83)
        var pose = near.cameraToWorld
        pose[11] = -1
        let far = HexelCamera(width: near.width, height: near.height, intrinsics: near.intrinsics, cameraToWorld: pose)
        let before = try engine.renderPhotoView(camera: near, bundle: bundle, training: training)
        let distant = try engine.renderPhotoView(camera: far, bundle: bundle, training: training)
        let stream = try TrainingStream(bundle: bundle, order: [1])
        let sample = try stream.sample(step: 0, prefetch: false)
        let gain = try engine.exposureGain(for: sample, background: bundle.background)
        try expectLessThan(gain, 0.9)
        let after = try engine.renderPhotoView(camera: near, bundle: bundle, training: training)
        try expectGreaterThan(after[after.count / 2].x, before[before.count / 2].x)
        try expectEqual(try engine.renderPhotoView(camera: far, bundle: bundle, training: training), distant)
        try FileManager.default.removeItem(at: reserved)
        engine.releasePhotoTextures()
        try checkStandaloneExposure(bundle, engine, near: near, far: far)
        try expectEqual(try engine.renderPhotoView(camera: near, bundle: bundle, training: training), after)
        let tiled = try engine.renderTiled(camera: near, background: bundle.background, tileEdge: 64,
                                           photos: (bundle, training))
        for (i, pixel) in after.enumerated() {
            for c in 0..<3 {
                try expectEqual(Float(tiled.image.rgba[4 * i + c]) / 255, pixel[c], accuracy: 1.1 / 255)
            }
        }
        // Display gains follow the checkpoint, but they must not change the
        // training target, the original gain, or optimizer state.
        let reference = try MetalHexelTrainer(parameters: model)
        let adjusted = TrainingExposure.apply(sample.pixels, gain: gain)
        try expectThrows(try engine.step(camera: far, target: adjusted, background: bundle.background, original: sample))
        try expectEqual(engine.stepCount, 0)
        let prediction = try engine.render(camera: sample.camera, background: bundle.background)
        let expectedGain = try requireValue(prediction.withUnsafeBufferPointer {
            TrainingExposure.fittedGain(prediction: $0, target: sample.pixels,
                                        width: sample.camera.width, height: sample.camera.height)
        })
        try engine.step(camera: sample.camera, target: adjusted, background: bundle.background, original: sample)
        try reference.step(camera: sample.camera, target: adjusted, background: bundle.background)
        for (a, b) in zip(engine.parameters, reference.parameters) {
            try expectEqual(a, b, accuracy: 1e-5)
        }
        let checkpoint = root.appendingPathComponent("display.hexstate")
        try engine.saveCheckpoint(to: checkpoint)
        let reloaded = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try expectEqual(try requireValue(reloaded.displayGains[1]), expectedGain, accuracy: 0.0001)
        try expectEqual(reloaded.displayGains, engine.displayGains)
        try expectEqual(reloaded.exposureGains, [1: gain])

        // The reserved image has already been removed. The color pass
        // uses training pixels only and publishes once all cameras finish.
        try expectThrows(try ViewColorFit(trainer: engine, bundle: bundle, training: [0, 1, 2, 4]))
        try expectThrows(try ViewColorFit(trainer: engine, bundle: bundle, training: [0, 1, 2, 2]))
        let pass = try ViewColorFit(trainer: engine, bundle: bundle, training: training)
        let raw = try engine.render(camera: near, background: .zero)
        for _ in 0..<pass.count {
            try expect(!engine.hasViewColors)
            try pass.advance()
        }
        try expect(engine.hasViewColors)
        try expectThrows(try pass.advance())
        try expectEqual(try engine.render(camera: near, background: .zero), raw)
        let directional = try engine.render(camera: near, background: .zero, viewDependent: true)
        try expect(directional != raw)
        try engine.saveCheckpoint(to: checkpoint)
        let restored = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try expect(restored.hasViewColors)
        try expectEqual(try restored.render(camera: near, background: .zero, viewDependent: true), directional)
        var corrupt = try Data(contentsOf: checkpoint)
        corrupt[corrupt.count - 1] = 0x7e
        try corrupt.write(to: checkpoint)
        try expectThrows(try MetalHexelTrainer.loadCheckpoint(from: checkpoint))
        try restored.step(camera: sample.camera, target: adjusted, background: bundle.background)
        try expect(!restored.hasViewColors)
        try reloaded.step(camera: sample.camera, target: adjusted, background: bundle.background)
        for (a, b) in zip(reloaded.parameters, restored.parameters) { try expectEqual(a, b, accuracy: 1e-5) }
    }

    func testPhotoRenderingUsesOnlyTrainingViews() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw VerificationSkip("Requires Metal") }
        try checkLocalPhotoExposure()
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            let frame = (manifest["frames"] as! [[String: Any]])[0]
            manifest["frames"] = (0..<11).map { i -> [String: Any] in
                var copy = frame
                copy["name"] = "camera-\(i)"
                if i >= 9 {
                    copy["camera_to_world"] = [-1,0,0,0, 0,-1,0,0, 0,0,1,0, 0,0,0,1]
                } else if i > 4 {
                    let offset = 0.05 * Double(i - 6)
                    copy["camera_to_world"] = [1.0,0,0,offset, 0,1,0,0, 0,0,1,0, 0,0,0,1]
                }
                if i == 4 { copy["split"] = "test"; copy["image"] = "reference.png" }
                if i == 3 { copy["image"] = "images/third.png" }
                return copy
            }
        }
        let reserved = root.appendingPathComponent("reference.png")
        let third = root.appendingPathComponent("images/third.png")
        try FileManager.default.copyItem(at: root.appendingPathComponent("images/00000.png"), to: reserved)
        try FileManager.default.copyItem(at: reserved, to: third)
        let bundle = try SceneBundle(url: root)
        try FileManager.default.removeItem(at: reserved)
        var model = bundle.initialParameters
        model[3] = log(4); model[4] = log(4)
        let engine = try MetalHexelTrainer(parameters: model)
        let camera = bundle.frames[4].camera
        let stream = try TrainingStream(bundle: bundle, order: [1])
        let sample = try stream.sample(step: 0, prefetch: false)
        let gain = try engine.exposureGain(for: sample, background: bundle.background)
        let checkpoint = root.appendingPathComponent("exposure.hexstate")
        try engine.saveCheckpoint(to: checkpoint)
        let restored = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try expectEqual(restored.exposureGains, [1: gain])
        restored.resetPeakGPUAllocation()
        try expectEqual(restored.peakAllocatedGPUBytes, restored.allocatedGPUBytes)
        try expectThrows(try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,2,4]))
        try expectThrows(try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,2,4], moving: true))
        try expectThrows(try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,1,3]))
        // An error in any parallel decoder must reach the caller. Retrying
        // with the missing source restored must reproduce a cold render.
        try FileManager.default.removeItem(at: third)
        try expectThrows(try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,2,3]))
        try FileManager.default.copyItem(at: root.appendingPathComponent("images/00000.png"), to: third)
        let pixels = try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,2,3])
        engine.releasePhotoTextures()
        try expectEqual(try engine.renderPhotoView(camera: camera, bundle: bundle, training: [0,1,2,3]), pixels)
        let dense = try engine.render(camera: camera, background: bundle.background)
        try expectEqual(pixels.count, 4)
        for i in 0..<3 { try expectGreaterThan(pixels[i][i], dense[i][i]) }

        // With a subpixel shift, a point sample would be mostly red. A
        // single output pixel covering the source averages all four colors.
        let tiny = HexelCamera(width: 1, height: 1, intrinsics: [1, 1, 0.18, 0.18],
                               cameraToWorld: camera.cameraToWorld)
        let reduced = try engine.renderPhotoView(camera: tiny, bundle: bundle, training: [0,1,2,3])[0]
        for (channel, expected) in [Float(0.5), 0.5, 0.25].enumerated() {
            try expectEqual(reduced[channel], expected, accuracy: 0.02)
        }

        // Back away from the source cameras. Rolling two by 180° changes
        // their top-right sample from green to blue. Both have zero red,
        // so the red correction isolates the effect of disagreement.
        var pose = camera.cameraToWorld
        pose[11] = -1
        let distant = HexelCamera(width: 2, height: 2, intrinsics: camera.intrinsics, cameraToWorld: pose)
        let prior = try engine.render(camera: distant, background: bundle.background)[1].x
        let agreed = try engine.renderPhotoView(camera: distant, bundle: bundle, training: [0,1,2,3])[1].x
        let conflicting = try engine.renderPhotoView(camera: distant, bundle: bundle, training: [0,1,9,10])[1].x
        try expectLessThan(abs(conflicting - prior), 0.5 * abs(agreed - prior))

        // Each crop must use the original camera rays, including the two edge tiles.
        let large = try camera.resized(width: 137, height: 93)
        let sources = [0,1,2,3,5,6,7,8]
        // Returning to a pose must not depend on whether a gesture or a
        // still first populated the photo and source-depth caches.
        engine.releasePhotoTextures()
        let moving = try engine.renderPhotoView(camera: large, bundle: bundle, training: sources, moving: true)
        let full = try engine.renderPhotoView(camera: large, bundle: bundle, training: sources)
        try expectEqual(try engine.renderPhotoView(camera: large, bundle: bundle, training: sources, moving: true), moving)
        engine.releasePhotoTextures()
        try expectEqual(try engine.renderPhotoView(camera: large, bundle: bundle, training: sources), full)
        let tiled = try engine.renderTiled(camera: large, background: bundle.background, tileEdge: 64,
                                          photos: (bundle, sources))
        for (i, pixel) in full.enumerated() {
            for channel in 0..<3 {
                let expected = min(1, max(0, pixel[channel]))
                try expectEqual(Float(tiled.image.rgba[i * 4 + channel]) / 255, expected, accuracy: 1.1 / 255)
            }
        }
        try expectThrows(try engine.renderTiled(camera: large, background: bundle.background, tileEdge: 64,
                                               photos: (bundle, [0,1,2,4])))
        // A camera path should keep the textures, without retaining an
        // additional RGBA output for every frame in the caller's pool.
        let preview = try camera.resized(width: 320, height: 192)
        try autoreleasepool {
            _ = try engine.renderPhotoView(camera: preview, bundle: bundle, training: sources)
            let warm = engine.allocatedGPUBytes
            for _ in 0..<8 {
                _ = try engine.renderPhotoView(camera: preview, bundle: bundle, training: sources)
            }
            try expectLessThan(engine.allocatedGPUBytes - warm, 4 * 1_048_576)
        }
        try expectEqual(engine.stepCount, 0)
        try expectEqual(engine.parameters, model)
    }

    func testLargeSceneStreamingAndViewer() throws {
        let root = try writeBundle(at: temporaryDirectory(), grayCard: true) { manifest in
            let frame = (manifest["frames"] as! [[String: Any]])[0]
            manifest["frames"] = (0...512).map { i -> [String: Any] in
                var copy = frame
                copy["name"] = "private-\(i)"
                if i == 512 { copy["split"] = "test" }
                return copy
            }
        }
        try expectThrows(try SceneBundle(url: root, maximumPrimitives: 0))
        let bundle = try SceneBundle(url: root)
        try expectThrows(try TrainingStream(bundle: bundle, order: [512]))
        try expectThrows(try TrainingStream(bundle: bundle, order: [-1]))
        try expectThrows(try TrainingStream(bundle: bundle, order: []))
        let stream = try TrainingStream(bundle: bundle, order: Array(0..<512))
        for step in 0..<512 {
            let sample = try stream.sample(step: step)
            try expectEqual(sample.frameIndex, step)
            try expectEqual(sample.pixels.count, 16 * 16)
        }
        try expectEqual(try stream.sample(step: 1_059).frameIndex, 35)
        stream.discardPending()
        try expectEqual(try stream.sample(step: 512, prefetch: false).frameIndex, 0)
        let destination = root.appendingPathComponent("asset.hexview")
        try expectThrows(try bundle.writeViewer(parameters: [], to: destination))
        var model = bundle.initialParameters
        model[9] = 0.75
        try bundle.writeViewer(parameters: model, to: destination)
        let data = try Data(contentsOf: destination)
        try expectEqual(String(decoding: data.prefix(8), as: UTF8.self), "HEXVIEW1")
        let length = data.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self))) }
        try expectEqual(length % 4, 0)
        try expectEqual(data.count, 12 + length + 80)
        let header = data.subdata(in: 12..<(12 + length))
        let manifest = try requireValue(try JSONSerialization.jsonObject(with: header) as? [String: Any])
        try expectEqual((manifest["frames"] as? [[String: Any]])?.count, 513)
        try expect(!String(decoding: header, as: UTF8.self).contains("private-"))
        try expect(!String(decoding: header, as: UTF8.self).contains(".png"))
        try expectEqual(data.suffix(80), model.withUnsafeBytes { Data($0) })
        let patches = root.appendingPathComponent("patches.ply")
        try expectThrows(try SurfaceExport.writeHexelPatches(parameters: model, to: patches, check: { throw CancellationError() }))
        try expect(!FileManager.default.fileExists(atPath: patches.path))
        try SurfaceExport.writeHexelPatches(parameters: Array(repeating: model, count: 4097).flatMap { $0 }, to: patches)
        let ply = try String(contentsOf: patches, encoding: .utf8)
        try expect(ply.contains("element vertex 28679\n"))
        try expect(ply.hasSuffix("3 28672 28678 28673\n"))

        let budget = 1536
        let cached = try TrainingStream(bundle: bundle, order: [0, 1])
        let first = try cached.sample(step: 0, cacheBudgetBytes: budget)
        _ = try cached.sample(step: 1, prefetch: false, cacheBudgetBytes: budget)
        let region = ImageRegion(x: 0, y: 0, width: 8, height: 8)
        try expectThrows(try cached.sample(step: 2, crop: .init(frameIndex: 512, region: region), cacheBudgetBytes: budget))
        _ = try stream.sample(step: 0, cacheBudgetBytes: budget)
        stream.discardPending()
        try FileManager.default.removeItem(at: root.appendingPathComponent(bundle.frames[0].image))
        try expectThrows(try stream.sample(step: 0, cacheBudgetBytes: budget))
        try expectThrows(try cached.sample(step: 3, prefetch: false, cacheBudgetBytes: budget))
        try expectThrows(try cached.exposureSample(frameIndex: 0))
        try expectThrows(try cached.sample(step: 2, crop: .init(frameIndex: 0, region: region), cacheBudgetBytes: budget))
        let hit = try cached.sample(step: 2, prefetch: false, cacheBudgetBytes: budget)
        try expectEqual(hit.pixels, first.pixels)
        try expectThrows(try cached.sample(step: 2, cacheBudgetBytes: 1023))
        try expectThrows(try cached.sample(step: 2, cacheBudgetBytes: budget))
    }

    func testUHDJPEGPreviewAndNativeCropPreserveCalibratedRows() throws {
        let width = 3840, height = 2160
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            var frames = manifest["frames"] as! [[String: Any]]
            frames[0]["image"] = "images/native.jpg"
            frames[0]["width"] = width; frames[0]["height"] = height
            frames[0]["intrinsics"] = [2400.0, 2400.0, 1919.5, 1079.5]
            manifest["frames"] = frames
        }
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for index in 0..<(width * height) {
            rgba[index * 4] = index / width < height / 2 ? 220 : 24
            rgba[index * 4 + 1] = 68
            rgba[index * 4 + 2] = 110
        }
        let color = try CaptureColorImage(width: width, height: height, rgba: rgba)
        try color.write(to: root.appendingPathComponent("images/native.jpg"), jpegQuality: 0.90)
        let bundle = try SceneBundle(url: root)
        let frame = bundle.frames[0]
        let stream = try TrainingStream(bundle: bundle, order: [0], longEdge: 640)
        let budget = 4 << 20
        let coarse = try stream.sample(step: 0, coarseSteps: 1, cacheBudgetBytes: budget)
        try expectEqual(coarse.camera.width, 320)
        try expectEqual(coarse.camera.intrinsics, [200, 200, 159.5, 89.5])
        let fine = try stream.sample(step: 1, coarseSteps: 1, cacheBudgetBytes: budget)
        try expectEqual(fine.camera.width, 640)
        try expectEqual(fine.pixels.count, 640 * 360)
        // A schedule change must invalidate the prefetched grid for the same frame.
        let refined = try stream.sample(step: 2, detailLongEdge: 1280, cacheBudgetBytes: budget)
        try expectEqual(refined.frameIndex, fine.frameIndex)
        try expectEqual(refined.camera.width, min(1280, width))
        try expectEqual(refined.camera.intrinsics, [800, 800, 639.5, 359.5])
        try expectEqual(refined.pixels.count, 1280 * 720)
        let restored = try stream.sample(step: 3, prefetch: false, cacheBudgetBytes: budget)
        try expectEqual(restored.frameIndex, fine.frameIndex)
        try expectEqual(restored.camera.width, 640)
        try expectEqual(restored.camera.intrinsics, fine.camera.intrinsics)
        try expectEqual(restored.pixels.count, fine.pixels.count)
        try expectThrows(try stream.sample(step: 4, detailLongEdge: -1))
        try expectThrows(try bundle.image(for: frame))
        try expectThrows(try bundle.detailImage(for: frame, maxDecodedBytes: 1))
        let preview = try bundle.previewImage(for: frame, width: 640, height: 360)
        try expectEqual(restored.pixels, preview)
        try expectEqual(try stream.sample(step: 4, prefetch: false, cacheBudgetBytes: budget).pixels, preview)
        try expectEqual(preview.count, 640 * 360)
        try expectGreaterThan(preview[320].x, 0.8)
        try expectLessThan(preview[preview.count - 320].x, 0.15)
        let detail = try bundle.detailImage(for: frame)
        let region = ImageRegion(x: width - 64, y: height - 64, width: 64, height: 64)
        let crop = try detail.trainingPixels(in: region, background: .zero)
        try expectEqual(crop.count, 64 * 64)
        try expectLessThan(crop[0].x, 0.15)
        let camera = try frame.camera.cropped(to: region)
        try expectEqual(camera.intrinsics, [2400, 2400, 1919.5 - Float(region.x), 1079.5 - Float(region.y)])
    }

    func testUnsupportedSchemaAndTruncatedParametersAreRejected() throws {
        let root = try writeBundle(at: temporaryDirectory()) { $0["schema_version"] = 2 }
        try expectThrows(try SceneBundle(url: root))
        try writeBundle(at: root)
        try Data([0, 0, 0, 0]).write(to: root.appendingPathComponent("parameters.f32"))
        try expectThrows(try SceneBundle(url: root))
    }

    func testEscapingAssetPathsAndSymlinksAreRejected() throws {
        let root = try writeBundle(at: temporaryDirectory()) { $0["parameters_file"] = "../outside.f32" }
        try expectThrows(try SceneBundle(url: root))
        try writeBundle(at: root) { $0["parameters_file"] = "/tmp/outside.f32" }
        try expectThrows(try SceneBundle(url: root))
        try writeBundle(at: root)
        let outside = try temporaryDirectory().appendingPathComponent("outside.f32")
        try FileManager.default.copyItem(at: root.appendingPathComponent("parameters.f32"), to: outside)
        try FileManager.default.removeItem(at: root.appendingPathComponent("parameters.f32"))
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("parameters.f32"),
                                                  withDestinationURL: outside)
        try expectThrows(try SceneBundle(url: root))
    }

    func testHeldOutAndAbsentViewOrderEntriesAreRejected() throws {
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            var frames = manifest["frames"] as! [[String: Any]]
            frames[0]["split"] = "test"
            manifest["frames"] = frames
        }
        try expectThrows(try SceneBundle(url: root))
        try writeBundle(at: root)
        try Data([1, 0, 0, 0]).write(to: root.appendingPathComponent("view_order.u32"))
        try expectThrows(try SceneBundle(url: root))
    }

    func testImageSizeMismatchIsRejectedBeforeTraining() throws {
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            var frames = manifest["frames"] as! [[String: Any]]
            frames[0]["width"] = 3
            manifest["frames"] = frames
        }
        let bundle = try SceneBundle(url: root)
        try expectThrows(try bundle.image(for: bundle.frames[0]))
    }

    func testNonRigidAndInvalidCalibrationAreRejected() throws {
        let root = try writeBundle(at: temporaryDirectory()) { manifest in
            var frames = manifest["frames"] as! [[String: Any]]
            frames[0]["camera_to_world"] = [2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            manifest["frames"] = frames
        }
        try expectThrows(try SceneBundle(url: root))
        try writeBundle(at: root) { manifest in
            var frames = manifest["frames"] as! [[String: Any]]
            frames[0]["intrinsics"] = [0, 2, 0.5, 0.5]
            manifest["frames"] = frames
        }
        try expectThrows(try SceneBundle(url: root))
    }

    func testRecipeHintsAreValidatedAndBoundToTheBundle() throws {
        let root = try writeBundle(at: temporaryDirectory())
        let legacy = try SceneBundle(url: root)
        try expectEqual(legacy.recipeHint, "standard")
        try expectEqual(legacy.gradientStride, 1)
        try writeBundle(at: root) { $0["gradient_stride"] = 2 }
        let sampled = try SceneBundle(url: root)
        try expectEqual(sampled.gradientStride, 2)
        try expect(!legacy.usesSampledGradients(step: 0))
        try expect(sampled.usesSampledGradients(step: 2999))
        try expect(!sampled.usesSampledGradients(step: 3000))
        try expect(sampled.fingerprint != legacy.fingerprint)
        try writeBundle(at: root) { $0["gradient_stride"] = 3 }
        try expectThrows(try SceneBundle(url: root))
        try expectEqual(legacy.visibility, .conservative)
        try writeBundle(at: root) { $0["recipe_hint"] = "detail" }
        let detailed = try SceneBundle(url: root)
        try expectEqual(detailed.recipeHint, "detail")
        try expectEqual(detailed.initialParameters, legacy.initialParameters)
        try expect(detailed.fingerprint != legacy.fingerprint, "Recipe changes must alter checkpoint identity")
        for invalid: Any in ["unsupported", 42] {
            try writeBundle(at: root) { $0["recipe_hint"] = invalid }
            try expectThrows(try SceneBundle(url: root))
        }
        try writeBundle(at: root) { $0["render_visibility"] = "published_v1" }
        let reference = try SceneBundle(url: root)
        try expectEqual(reference.visibility, .publishedV1)
        try expect(reference.fingerprint != legacy.fingerprint, "Renderer changes must alter checkpoint identity")
        try writeBundle(at: root) { $0["render_visibility"] = "unsupported" }
        try expectThrows(try SceneBundle(url: root))
    }
}
