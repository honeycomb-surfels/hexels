import CoreVideo
import Darwin
import Foundation
import HexelsMetal
import ImageIO
import simd

private enum CheckError: Error { case failed(String) }
@MainActor @main struct CapturePipelineChecks {
    private static var checks = 0
    private static func expect(_ value: @autoclosure () -> Bool, _ message: String) throws {
        guard value() else { throw CheckError.failed(message) }; checks += 1
    }
    private static func rejects(_ operation: () throws -> Void, _ message: String) throws {
        do { try operation() } catch { checks += 1; return }
        throw CheckError.failed(message)
    }
    private static func pixelBuffer(width: Int,height: Int,format: OSType) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault,width,height,format,
            [kCVPixelBufferIOSurfacePropertiesKey:[:]] as CFDictionary,&buffer)
        guard status == kCVReturnSuccess, let buffer else { throw CheckError.failed("CVPixelBufferCreate failed") }
        return buffer
    }
    private static func nv12(width: Int = 4,height: Int = 4,full: Bool = true,
                             y: (Int,Int)->UInt8,uv: (Int,Int)->(UInt8,UInt8) = { _,_ in (128,128) }) throws -> CVPixelBuffer {
        let buffer = try pixelBuffer(width:width,height:height,format:full ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
        CVPixelBufferLockBaseAddress(buffer,[]); defer { CVPixelBufferUnlockBaseAddress(buffer,[]) }
        for plane in 0..<2 {
            let rows = CVPixelBufferGetHeightOfPlane(buffer,plane), stride = CVPixelBufferGetBytesPerRowOfPlane(buffer,plane)
            guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer,plane) else { throw CheckError.failed("Missing NV12 plane") }
            memset(base,231,rows*stride) // Padding must never become image data.
            for row in 0..<rows { for column in 0..<CVPixelBufferGetWidthOfPlane(buffer,plane) {
                if plane == 0 { base.storeBytes(of:y(column,row),toByteOffset:row*stride+column,as:UInt8.self) }
                else {
                    let pair = uv(column,row)
                    base.storeBytes(of:pair.0,toByteOffset:row*stride+column*2,as:UInt8.self)
                    base.storeBytes(of:pair.1,toByteOffset:row*stride+column*2+1,as:UInt8.self)
                }
            } }
        }
        return buffer
    }
    private static func depthBuffers(width: Int = 32,height: Int = 24) throws -> (CVPixelBuffer,CVPixelBuffer) {
        let depth = try pixelBuffer(width:width,height:height,format:kCVPixelFormatType_DepthFloat32)
        let confidence = try pixelBuffer(width:width,height:height,format:kCVPixelFormatType_OneComponent8)
        CVPixelBufferLockBaseAddress(depth,[]); CVPixelBufferLockBaseAddress(confidence,[])
        defer { CVPixelBufferUnlockBaseAddress(depth,[]); CVPixelBufferUnlockBaseAddress(confidence,[]) }
        guard let d = CVPixelBufferGetBaseAddress(depth), let c = CVPixelBufferGetBaseAddress(confidence) else { throw CheckError.failed("Missing depth plane") }
        for y in 0..<height { for x in 0..<width {
            d.storeBytes(of:Float(2),toByteOffset:y*CVPixelBufferGetBytesPerRow(depth)+x*4,as:Float.self)
            c.storeBytes(of:UInt8(2),toByteOffset:y*CVPixelBufferGetBytesPerRow(confidence)+x,as:UInt8.self)
        } }
        return (depth,confidence)
    }
    private static func guidanceChecks() throws {
        let settings = CaptureSettings()
        let sample = CaptureSample(position: SIMD3(0, 0, 2), normal: SIMD3(0, 0, -1),
                                   color: SIMD3(1, 0, 0), radius: 0.02)
        var guide = CaptureGuide()
        func record(x: Float = 0, z: Float = 0, samples: [CaptureSample]?) {
            var pose = matrix_identity_float4x4
            pose.columns.3 = SIMD4(x, 0, z, 1)
            guide.record(pose: pose, intrinsics: SIMD4(100, 100, 49.5, 49.5), size: SIMD2(100, 100),
                         samples: samples, walkthrough: false)
        }
        record(samples: [])
        try expect(guide.points.isEmpty && guide.estimatedOverlap == nil, "No fabricated overlap for an empty view")
        let batch = Array(repeating: sample, count: CaptureGuide.pointLimit)
        record(samples: batch)
        try expect(guide.advice(settings: settings, canFinish: false, remainingStep: 0.04).contains("4 cm"),
                   "The motion cue reports the missing baseline")
        var reverse = matrix_identity_float4x4
        reverse.columns.2.z = -1
        reverse.columns.0.x = -1
        try expect(guide.overlap(pose: reverse, intrinsics: SIMD4(100, 100, 49.5, 49.5), size: SIMD2(100, 100)) == 0,
                   "Turning away excludes observations behind the camera")
        record(z: 0.15, samples: batch)
        record(z: 0.30, samples: batch)
        var fresh = matrix_identity_float4x4
        fresh.columns.3.x = 0.14
        try expect(guide.motionAdvice(pose: fresh, settings: settings) == nil, "A new translated position is eligible")
        try expect(guide.motionAdvice(pose: matrix_identity_float4x4, settings: settings)?.contains("covered") == true,
                   "A nonconsecutive duplicate is rejected")
        try expect(guide.motionAdvice(pose: reverse, settings: settings)?.contains("Turn back") == true,
                   "A sudden turn requires reframing")
        try expect(guide.motionAdvice(pose: matrix_identity_float4x4, settings: CaptureSettings(longEdge: 3840)) == nil,
                   "A walkthrough may return to its starting doorway")
        try expect(guide.lateralSpan == 0 && guide.estimatedOverlap == 1,
                   "Forward travel preserves central framing without a lateral baseline")
        try expect(guide.advice(settings: settings, canFinish: false).contains("sideways"), "Suggest lateral parallax")
        record(x: 2.5, samples: nil)
        try expect(guide.estimatedOverlap == 0 && guide.lateralSpan == 2.5, "Translation can lose overlap even without rotation")
        try expect(guide.advice(settings: settings, canFinish: false).contains("overlap"), "Recover lost framing")
        let count = guide.distinctPositions
        let later = CaptureSample(position: SIMD3(0.1, 0, 2), normal: sample.normal, color: SIMD3(0, 1, 0), radius: 0.02)
        record(samples: Array(repeating: later, count: CaptureGuide.pointLimit))
        try expect(guide.distinctPositions == count && guide.estimatedOverlap == 1, "Revisits preserve the position count")
        try expect(guide.points.count == CaptureGuide.pointLimit && guide.points.contains { $0.color == later.color }
                   && guide.points.contains { $0.color == sample.color }, "Bounded cloud samples both early and late views")
    }

    private static func frameQualityChecks() throws {
        let dark = try nv12(width: 160, height: 120, full: false, y: { _, _ in 16 })
        let bright = try nv12(width: 160, height: 120, y: { _, _ in 250 })
        let blurred = try nv12(width: 160, height: 120, y: { x, _ in UInt8(min(220, max(20, (x - 70) * 10))) })
        let sharp = try nv12(width: 160, height: 120, y: { x, _ in x < 80 ? 20 : 220 })
        try expect(CapturePixels.issue(dark) == .dark, "Video-range black receives a light cue")
        try expect(CapturePixels.issue(bright) == .bright, "Overexposure receives a glare cue")
        try expect(CapturePixels.issue(blurred) == .detail, "A smeared edge is rejected")
        try expect(CapturePixels.issue(sharp) == nil, "A crisp edge with identical contrast is admitted")
    }

    private static func motionBlurChecks() throws {
        let scene = (0..<16).map { SIMD3<Float>(Float($0 % 4) * 0.1, Float($0 / 4) * 0.1, 2) }
        var moved = matrix_identity_float4x4
        moved.columns.3.x = 0.02
        func blurred(_ pose: simd_float4x4, exposure: Double = 1.0 / 120, interval: Double = 1.0 / 60,
                     edge: Int = 1280, points: [SIMD3<Float>] = scene) -> Bool {
            CapturePixels.likelyMotionBlur(previous: matrix_identity_float4x4, current: pose,
                interval: interval, exposure: exposure, intrinsics: SIMD4(1200, 1200, 960, 540),
                size: SIMD2(1920, 1080), longEdge: edge, points: points)
        }
        try expect(blurred(moved), "Reject a fast pan across the scene")
        try expect(!blurred(moved, exposure: 1.0 / 480), "Short exposures freeze the same motion")
        try expect(!blurred(moved, edge: 640), "Small saved images tolerate more sensor movement")
        try expect(!blurred(matrix_identity_float4x4, exposure: 1.0 / 30), "A steady dim view remains eligible")
        try expect(!blurred(moved, interval: 0.45) && !blurred(moved, exposure: .nan),
                   "Stale poses and missing exposure data defer to image checks")
        let behind = scene.map { SIMD3($0.x, $0.y, -2) }
        try expect(!blurred(moved, points: behind + scene.prefix(7)), "Only visible features support a rejection")
        let turn = simd_float4x4(simd_quatf(angle: -0.01, axis: SIMD3(0, 1, 0)))
        try expect(blurred(turn), "Rotation alone can smear the scene")
        var orbit = turn
        orbit.columns.3 = moved.columns.3
        let near = scene.prefix(4).map { SIMD3($0.x, $0.y, 0.5) }
        try expect(!blurred(orbit, points: scene + near), "A tracked subject stays sharp despite foreground parallax")
    }

    private static func rotationChecks(_ scratch: URL) throws {
        let color = try nv12(width: 8, height: 6, y: { x, y in UInt8(10 + y * 30 + x * 2) })
        let (depth, confidence) = try depthBuffers(width: 96, height: 72)
        CVPixelBufferLockBaseAddress(depth, [])
        CVPixelBufferGetBaseAddress(depth)!.storeBytes(of: Float(1.75), as: Float.self)
        CVPixelBufferUnlockBaseAddress(depth, [])
        CVPixelBufferLockBaseAddress(confidence, [])
        CVPixelBufferGetBaseAddress(confidence)!.storeBytes(of: UInt8(1), as: UInt8.self)
        CVPixelBufferUnlockBaseAddress(confidence, [])
        let k = SIMD4<Float>(8, 7, 3.25, 2.75)
        let ray = SIMD4<Float>(-k.z / k.x, -k.w / k.y, 1, 0)
        for rotation in CaptureRotation.allCases {
            let image = try CapturePixels.color(color, longEdge: 8, rotation: rotation)
            let map = try CapturePixels.depth(depth, confidence: confidence, rotation: rotation)
            let corner = [0, 5, 47, 42][rotation.rawValue]
            let d = [0, 71, 6911, 6840][rotation.rawValue]
            try expect(image.rgba[corner * 4] == 10 && map.meters[d] == 1.75 && map.confidence?[d] == 1,
                       "The source top-left RGB, depth and confidence land on the same corner")
            let f = rotation.intrinsics(k, width: 8, height: 6)
            let u = Float(corner % image.width), v = Float(corner / image.width)
            let p = rotation.cameraToWorld(matrix_identity_float4x4) * SIMD4((u - f.z) / f.x, (v - f.w) / f.y, 1, 0)
            try expect(simd_distance(p, ray) < 1e-6, "A rotated pixel keeps its off-center world ray")
        }

        let recorder = try CaptureBundleRecorder(settings: CaptureSettings(maxFrames: 24, maxSeeds: 1024, rotation: .clockwise),
                                                  storageRoot: scratch)
        let camera = simd_float3x3(columns: (SIMD3(k.x, 0, 0), SIMD3(0, k.y, 0), SIMD3(k.z, k.w, 1)))
        for i in 0..<12 {
            var pose = matrix_identity_float4x4
            pose.columns.3.x = Float(i) * 4
            try recorder.ingest(CapturePayload(color: color, depth: depth, confidence: confidence, intrinsics: camera,
                arCameraToWorld: pose, timestamp: Double(i), featurePoints: [], landscapePoseError: 0))
        }
        let saved = try recorder.finish(meshes: [], droppedMeshes: 0)
        let scene = try SceneBundle(url: saved.bundle)
        try expect(scene.frames.allSatisfy { $0.width == 6 && $0.height == 8 }, "Portrait frame dimensions survive publication")
        let params = scene.initialParameters
        try expect(stride(from: 0, to: params.count, by: 20).contains { params[$0] > 42 },
                   "A late view contributes geometry even when early views could fill the voxel budget")
        try expect(params.count / 20 == 1024, "A short scan fills available cells from other measured samples")
    }

    /// Parallel cameras see the same textured plane at two meters. A five
    /// centimeter step at focal length 160 moves the texture by four pixels.
    private static func stereoChecks(_ scratch: URL) throws {
        let points = (0..<100).map { SIMD3<Float>(Float($0 % 10) * 0.06 - 0.27, Float($0 / 10) * 0.06 - 0.27, -2) }
        let k = simd_float3x3(columns: (SIMD3(160, 0, 0), SIMD3(0, 160, 0), SIMD3(79.5, 59.5, 1)))
        func scan(heldOut: UInt8, allowStereo: Bool) throws -> [Float] {
            let settings = CaptureSettings(maxFrames: 24, maxSeeds: 2000, rotation: .clockwise)
            let recorder = try CaptureBundleRecorder(settings: settings, storageRoot: scratch)
            for i in 0..<12 {
                var pose = matrix_identity_float4x4
                pose.columns.3.x = Float(i) * 0.05
                let color = try nv12(width: 160, height: 120, y: { x, y in
                    if i.isMultiple(of: 8) { return heldOut }
                    let seed = (UInt32(x + i * 4) &* 73_856_093) ^ (UInt32(y) &* 19_349_663)
                    return UInt8(truncatingIfNeeded: ((seed ^ (seed >> 16)) &* 0x45d9f3b) >> 8)
                })
                try recorder.ingest(CapturePayload(color: color, depth: nil, confidence: nil, intrinsics: k,
                    arCameraToWorld: pose, timestamp: Double(i), featurePoints: points, landscapePoseError: 0))
            }
            let saved = try recorder.finish(meshes: [], droppedMeshes: 0, canMeasureStereo: { allowStereo })
            let scene = try SceneBundle(url: saved.bundle)
            return scene.initialParameters
        }
        let features = try scan(heldOut: 0, allowStereo: false)
        try expect(features.count / 20 == points.count, "Resource guard keeps sparse features without attempting stereo")
        let geometry = try scan(heldOut: 0, allowStereo: true)
        let same = try scan(heldOut: 255, allowStereo: true)
        try expect(geometry == same, "Held-out pixels have no effect on sparse or stereo initialization")
        let depths = stride(from: 2, to: geometry.count, by: 20).map { geometry[$0] }
        try expect(depths.count > 800 && depths.count <= 2000, "Training pairs add bounded geometry to a feature-only scan")
        try expect(depths.filter { abs($0 + 2) < 0.08 }.count * 10 > depths.count * 9,
                   "At least 90% of the recovered plane lies within eight centimeters")
    }

    /// A stationary plane is observed from laterally translated cameras. Only
    /// the training views agree in the two runs, including their depth maps.
    private static func fusionChecks(_ scratch: URL) throws {
        let k = simd_float3x3(columns: (SIMD3(320, 0, 0), SIMD3(0, 320, 0), SIMD3(159.5, 119.5, 1)))
        let (depth, confidence) = try depthBuffers(width: 160, height: 120)
        func scan(changeTest: Bool, allow: Bool) throws -> SceneBundle {
            let settings = CaptureSettings(maxFrames: 24, maxSeeds: 50_000, voxelSize: 0.012)
            let recorder = try CaptureBundleRecorder(settings: settings, storageRoot: scratch)
            for i in 0..<16 {
                let replace = changeTest && i.isMultiple(of: 8)
                var pose = matrix_identity_float4x4
                pose.columns.3.x = Float(i) * 0.05
                let color = try nv12(width: 320, height: 240, y: { x, y in
                    if replace { return 255 }
                    let seed = (UInt32(x + i * 8) &* 73_856_093) ^ (UInt32(y) &* 19_349_663)
                    return UInt8(truncatingIfNeeded: ((seed ^ (seed >> 16)) &* 0x45d9f3b) >> 8)
                })
                try recorder.ingest(CapturePayload(color: color, depth: replace ? nil : depth,
                    confidence: replace ? nil : confidence, intrinsics: k, arCameraToWorld: pose,
                    timestamp: Double(i), featurePoints: [], landscapePoseError: 0))
            }
            let saved = try recorder.finish(meshes: [], droppedMeshes: 0, canMeasureStereo: { allow })
            return try SceneBundle(url: saved.bundle)
        }
        let preview = try scan(changeTest: false, allow: false)
        let fused = try scan(changeTest: false, allow: true)
        let alternate = try scan(changeTest: true, allow: true)
        try expect(preview.initialParameters.count / 20 <= 20_000, "Low headroom retains the bounded live cloud")
        try expect(fused.initialParameters == alternate.initialParameters, "Test color and depth never affect fusion")
        try expect(fused.frames.filter { $0.split == "test" }.map(\.camera.cameraToWorld) ==
                   preview.frames.filter { $0.split == "test" }.map(\.camera.cameraToWorld), "Reserved cameras cannot move")
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: fused.url.appendingPathComponent("manifest.json"))) as! [String: Any]
        let measured = manifest["provenance"] as! [String: Any]
        try expect(measured["stereo_pairs_with_samples"] as! Int > 0 && measured["additional_stereo_cells"] as! Int > 0,
                   "A depth-equipped scan must also measure calibrated stereo")
        let points = stride(from: 2, to: fused.initialParameters.count, by: 20).map { fused.initialParameters[$0] }
        try expect(points.count > preview.initialParameters.count / 20 && points.count <= 50_000,
                   "Fusion grows the validated model within the device budget")
        try expect(points.allSatisfy { abs($0 + 2) < 0.075 }, "Depth-inconsistent matches must not create a second surface")
        let rows = manifest["frames"] as! [[String: Any]]
        try rejects({ _ = try CaptureReconstruction.depth(for: rows[0], in: fused.url) }, "Refuse a reserved depth map")
        var row = rows[1]
        row["depth_file"] = "depth/00000.f32"
        try rejects({ _ = try CaptureReconstruction.depth(for: row, in: fused.url) }, "A test map cannot replace a training map")
        let train = fused.frames.filter { $0.split == "train" }
        let unreliable = try CaptureDepthMap(width: 32, height: 24, meters: Array(repeating: 2, count: 768),
                                             confidence: Array(repeating: 0, count: 768))
        let unsupported = try CaptureReconstruction.build(cameras: train.map(\.camera),
            images: train.map { fused.url.appendingPathComponent($0.image) }, maxSeeds: 2_000, voxelSize: 0.012) { i in
            i == 0 ? try CaptureReconstruction.depth(for: rows[1], in: fused.url) : unreliable
        }
        try expect(unsupported == nil, "A single reliable view is insufficient support to replace the live cloud")
        try rejects({
            _ = try CaptureReconstruction.build(cameras: train.map(\.camera), images: train.map { fused.url.appendingPathComponent($0.image) },
                maxSeeds: 50_000, voxelSize: 0.012, isCancelled: { true }) { _ in nil }
        }, "Cancelled fusion must stop before decoding photos")
    }

    static func main() throws {
        try guidanceChecks()
        try frameQualityChecks()
        try motionBlurChecks()
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("hexels-capture-checks-\(UUID().uuidString)",isDirectory:true)
        try FileManager.default.createDirectory(at:scratch,withIntermediateDirectories:true)
        defer { try? FileManager.default.removeItem(at:scratch) }
        try rotationChecks(scratch)
        try stereoChecks(scratch)
        try fusionChecks(scratch)
        let asymmetric = try nv12(y:{ x,y in UInt8(10+y*60+x*10) })
        let native = try CapturePixels.color(asymmetric,longEdge:640)
        try expect(native.width == 4 && native.height == 4,"No upsampling")
        try expect(native.rgba[0] == 10 && native.rgba[(3*4+3)*4] == 220,"Raw top-left/bottom-right rows and padding")
        let reduced = try CapturePixels.color(asymmetric,longEdge:2)
        try expect(reduced.width == 2 && reduced.height == 2 && reduced.rgba[0] == 45,"Half-pixel bilinear resize")
        let fullRed = try nv12(y:{ _,_ in 76 },uv:{ _,_ in (85,255) })
        let red601 = try CapturePixels.color(fullRed,longEdge:4)
        try expect(red601.rgba[0] >= 250 && red601.rgba[1] <= 2 && red601.rgba[2] <= 2,"Full-range601 red conversion")
        CVBufferSetAttachment(fullRed,kCVImageBufferYCbCrMatrixKey,kCVImageBufferYCbCrMatrix_ITU_R_709_2,.shouldPropagate)
        let red709 = try CapturePixels.color(fullRed,longEdge:4)
        try expect(red709.rgba[1] >= 20 && red709.rgba[1] <= 28,"709 matrix attachment affects conversion")
        let video = try nv12(full:false,y:{ _,row in row < 2 ? 16 : 235 })
        let videoRGB = try CapturePixels.color(video,longEdge:4)
        try expect(videoRGB.rgba[0] == 0 && videoRGB.rgba[3*4*4] == 255,"Video-range black/white endpoints")
        let gradient = try nv12(y:{ _,_ in 100 },uv:{ x,_ in (128,x == 0 ? 128 : 240) })
        let centered = try CapturePixels.color(gradient,longEdge:4)
        CVBufferSetAttachment(gradient,kCVImageBufferChromaLocationTopFieldKey,kCVImageBufferChromaLocation_Left,.shouldPropagate)
        let left = try CapturePixels.color(gradient,longEdge:4)
        try expect(Int(left.rgba[4])-Int(centered.rgba[4]) >= 30,"Left chroma registration differs from centered")
        let encoded = try nv12(y:{ _,_ in 64 })
        CVBufferSetAttachment(encoded,kCVImageBufferTransferFunctionKey,kCVImageBufferTransferFunction_ITU_R_709_2,.shouldPropagate)
        let srgb = try CapturePixels.color(encoded,longEdge:4)
        try expect((76...84).contains(Int(srgb.rgba[0])),"709 transfer explicitly converted to sRGB")
        let ramp = try nv12(width: 256, height: 4, y: { x, _ in UInt8(x) })
        CVBufferSetAttachment(ramp, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        let transferred = try CapturePixels.color(ramp, longEdge: 256)
        let matches = (0..<256).allSatisfy { index in
            let input = Double(index) / 255
            let linear = input < 0.081 ? input / 4.5 : pow((input + 0.099) / 1.099, 1 / 0.45)
            let output = linear <= 0.0031308 ? 12.92 * linear : 1.055 * pow(linear, 1 / 2.4) - 0.055
            return abs(Int(transferred.rgba[index * 4]) - Int((255 * output).rounded())) <= 1
        }
        try expect(matches, "709 lookup matches direct transfer across the full grayscale ramp")
        CVBufferSetAttachment(encoded,kCVImageBufferColorPrimariesKey,kCVImageBufferColorPrimaries_P3_D65,.shouldPropagate)
        try rejects({ _ = try CapturePixels.color(encoded,longEdge:4) },"Unsupported wide-gamut primaries must reject")
        CVBufferSetAttachment(fullRed,kCVImageBufferYCbCrMatrixKey,kCVImageBufferYCbCrMatrix_ITU_R_2020,.shouldPropagate)
        try rejects({ _ = try CapturePixels.color(fullRed,longEdge:4) },"Unsupported2020 matrix must reject")
        let (depth,confidence) = try depthBuffers()
        let copied = try CapturePixels.depth(depth,confidence:confidence)
        try expect(copied.width == 32 && copied.height == 24 && copied.meters.allSatisfy { $0 == 2 },"Depth copied using real padded stride")
        try expect(copied.confidence?.allSatisfy { $0 == 2 } == true,"Confidence dimensions/stride preserved")
        CVPixelBufferLockBaseAddress(confidence,[])
        CVPixelBufferGetBaseAddress(confidence)!.storeBytes(of:UInt8(3),as:UInt8.self)
        CVPixelBufferUnlockBaseAddress(confidence,[])
        try rejects({ _ = try CapturePixels.depth(depth,confidence:confidence) },"Invalid confidence code must reject")
        CVPixelBufferLockBaseAddress(confidence,[])
        CVPixelBufferGetBaseAddress(confidence)!.storeBytes(of:UInt8(2),as:UInt8.self)
        CVPixelBufferUnlockBaseAddress(confidence,[])
        var completed: URL!
        do {
            let recorder = try CaptureBundleRecorder(settings:CaptureSettings(maxFrames:24,longEdge:640,maxSeeds:2_000,voxelSize:0.02),storageRoot:scratch)
            let marker = recorder.root.appendingPathComponent(".recording")
            let identifier = try Data(contentsOf: marker)
            try expect(identifier == Data("hexel-scan-1:png".utf8), "Identify an interrupted compact scan")
            let observer = try FileHandle(forReadingFrom: marker)
            try expect(flock(observer.fileDescriptor, LOCK_EX | LOCK_NB) != 0, "Another window cannot recover a live scan")
            try observer.close()
            let color = try nv12(width:8,height:6,y:{ x,y in UInt8(10+y*30+x*5) })
            for index in 0..<12 {
                var pose = matrix_identity_float4x4; pose.columns.3.x = Float(index)*0.04
                let k = simd_float3x3(columns:(SIMD3(8,0,0),SIMD3(0,8,0),SIMD3(3.5,2.5,1)))
                try recorder.ingest(CapturePayload(color:color,depth:depth,confidence:confidence,intrinsics:k,
                    arCameraToWorld:pose,timestamp:Double(index)*0.5,featurePoints:[],landscapePoseError:0))
                if index == 0 {
                    try expect(recorder.guide.points.isEmpty, "The first held-out image contributes no preview samples")
                } else if index == 1 {
                    try expect(!recorder.guide.points.isEmpty && recorder.guide.points.allSatisfy { $0.position.z == -2 },
                               "Preview uses measured world positions from the first training depth map")
                } else if index == 8 {
                    try expect(recorder.guide.points.count == 7 * 8 * 6, "Later held-out depth is excluded from the preview")
                }
            }
            try expect(recorder.canFinish && recorder.pointCount >= 64,"Translated depth capture admits finishing")
            let result = try recorder.finish(meshes:[],droppedMeshes:0)
            completed = result.bundle
            try expect(result.mesh == nil,"No invented captured mesh when anchors are absent")
            let scene = try SceneBundle(url:result.bundle)
            try expect(scene.frames.count == 12 && scene.frames.filter { $0.split == "train" }.count == 10,"Deterministic training/heldout split")
            try expect(scene.photometricLoss == .publishedV1 && scene.visibility == .publishedV1 &&
                       scene.initialParameters.count/20 == recorder.pointCount, "Captured scenes must use the V1 objective and visibility")
            try expect(scene.viewOrder.allSatisfy { scene.frames[Int($0)].split == "train" },"Heldout frames excluded from optimizer schedule")
            let decoded = try scene.image(for:scene.frames[0])
            let expected = try CapturePixels.color(color,longEdge:640)
            try expect(decoded.enumerated().allSatisfy { index,pixel in (0..<3).allSatisfy { abs(pixel[$0]-Float(expected.rgba[index*4+$0])/255) < 1e-6 } },"PNG/source/SceneBundle round-trip preserves all asymmetric RGB rows")
            let record = try JSONSerialization.jsonObject(with:Data(contentsOf:result.bundle.appendingPathComponent("capture_summary.json"))) as! [String:Any]
            try expect(record["frame_count"] as? Int == 12 && record["held_out_frames"] as? Int == 2,"Numeric summary agrees with published bundle")
            try expect(!FileManager.default.fileExists(atPath:recorder.root.appendingPathComponent(".staging").path),"Atomic publication removes staging name")
            try expect(!FileManager.default.fileExists(atPath:marker.path), "Published scans must not keep their recovery marker")
        }
        try expect(FileManager.default.fileExists(atPath:completed.appendingPathComponent("manifest.json").path),"Finalized bundle survives successful recorder handoff")
        let sparse = try CaptureBundleRecorder(settings:CaptureSettings(maxFrames:24,longEdge:640,maxSeeds:2_000,voxelSize:0.02),storageRoot:scratch)
        let worldPoints = (0..<100).map { SIMD3<Float>(Float($0%10)*0.08-0.36,Float($0/10)*0.08-0.36,-2) }
        let cameraK = simd_float3x3(columns:(SIMD3<Float>(4,0,0),SIMD3<Float>(0,4,0),SIMD3<Float>(1.5,1.5,1)))
        for index in 0..<12 {
            var pose = matrix_identity_float4x4; pose.columns.3.x = Float(index)*0.04
            try sparse.ingest(CapturePayload(color:asymmetric,depth:nil,confidence:nil,intrinsics:cameraK,
                arCameraToWorld:pose,timestamp:Double(index)*0.5,featurePoints:worldPoints,landscapePoseError:0))
        }
        try expect(sparse.canFinish,"Tracked-feature fallback makes valid bounded seeds without fabricated depth")
        try expect(!sparse.guide.points.isEmpty && sparse.guide.points.allSatisfy { worldPoints.contains($0.position) },
                   "Feature-only preview includes only tracked points")
        let vertexValues: [Float] = [0,0,0,1,0,0,0,1,0]
        let indexValues: [UInt16] = [0,1,2]
        let vertices = vertexValues.withUnsafeBytes { Data($0) }, indices = indexValues.withUnsafeBytes { Data($0) }
        var meshTransform = matrix_identity_float4x4; meshTransform.columns.3.x = 5
        let mesh = CapturedMeshBuffers(vertices:vertices,vertexCount:3,vertexStride:12,vertexOffset:0,
            indices:indices,triangleCount:1,indexBytes:2,transform:meshTransform)
        let surfaced = try sparse.finish(meshes:[mesh],droppedMeshes:0)
        let obj = try String(contentsOf:surfaced.mesh!,encoding:.utf8)
        let firstVertex = obj.split(separator:"\n").first { $0.hasPrefix("v ") }!.split(separator:" ").dropFirst().compactMap { Float($0) }
        try expect(firstVertex == [5,0,0],"Captured OBJ publisher applies anchor world transform")
        let surfacedManifest = try JSONSerialization.jsonObject(with:Data(contentsOf:surfaced.bundle.appendingPathComponent("manifest.json"))) as! [String:Any]
        try expect(surfacedManifest["captured_surface_file"] as? String == "captured_surface.obj","Captured surface path explicitly bound in manifest")
        let sparseRecord = try JSONSerialization.jsonObject(with:Data(contentsOf:surfaced.bundle.appendingPathComponent("capture_summary.json"))) as! [String:Any]
        try expect(sparseRecord["depth_frames"] as? Int == 0 && sparseRecord["sparse_training_frames"] as? Int == 10,"Feature fallback truthfully records absent depth")
        try expect(sparseRecord["mesh_vertices"] as? Int == 3 && sparseRecord["mesh_triangles"] as? Int == 1,"Captured mesh counts match exported OBJ")
        let cancelled = try CaptureBundleRecorder(settings:CaptureSettings(),storageRoot:scratch)
        let cancelledRoot = cancelled.root
        try cancelled.ingest(CapturePayload(color:asymmetric,depth:nil,confidence:nil,intrinsics:cameraK,
            arCameraToWorld:matrix_identity_float4x4,timestamp:0,featurePoints:worldPoints,landscapePoseError:0))
        try expect(FileManager.default.fileExists(atPath:cancelledRoot.appendingPathComponent(".staging/images/00000.png").path),"Cancellation fixture contains an actual private camera-image file")
        try cancelled.ingest(CapturePayload(color:asymmetric,depth:nil,confidence:nil,intrinsics:cameraK,
            arCameraToWorld:matrix_identity_float4x4,timestamp:1,featurePoints:worldPoints,landscapePoseError:0))
        try expect(!cancelled.guide.points.isEmpty, "Cancel fixture contains measured points")
        cancelled.cancel()
        try expect(cancelled.guide.points.isEmpty && cancelled.guide.route.isEmpty, "Cancel clears in-memory preview and route")
        try expect(!FileManager.default.fileExists(atPath:cancelledRoot.path),"Cancel removes incomplete private capture root")

        let standard = try CaptureSettings(longEdge: 960).validated()
        try expect(standard.initialQuota * 42 <= standard.maxSeeds, "Compact scans reserve room for the full route")
        let extended = try CaptureSettings(maxFrames: 256, longEdge: 1280).validated()
        try expect(extended.samplesPerTrainingFrame * 224 <= extended.maxSeeds, "Extended capture needs seed capacity for later views")
        let hd = try CaptureSettings(maxFrames: 48, longEdge: 1920, rotation: .clockwise).validated()
        let portrait = try CaptureBundleRecorder(settings: hd, storageRoot: scratch)
        let hdColor = try nv12(width: 1920, height: 1080, y: { _, y in y < 540 ? 190 : 50 })
        let hdK = simd_float3x3(columns: (SIMD3(1200,0,0), SIMD3(0,1200,0), SIMD3(959.5,539.5,1)))
        try portrait.ingest(CapturePayload(color: hdColor, depth: depth, confidence: confidence, intrinsics: hdK,
            arCameraToWorld: matrix_identity_float4x4, timestamp: 0, featurePoints: [], landscapePoseError: 0))
        let hdURL = portrait.root.appendingPathComponent(".staging/images/00000.jpg")
        guard let hdSource = CGImageSourceCreateWithURL(hdURL as CFURL, nil),
              let hdImage = CGImageSourceCreateImageAtIndex(hdSource, 0, nil) else {
            throw CheckError.failed("Could not decode the Full HD capture")
        }
        try expect(hdImage.width == 1080 && hdImage.height == 1920, "Preserve Full HD capture after rotation")
        portrait.cancel()
        let walkthrough = try CaptureSettings(maxFrames: 96, longEdge: 3840, maxSeeds: 20_000, voxelSize: 0.035).validated()
        try expect(walkthrough.samplesPerTrainingFrame * 84 <= walkthrough.maxSeeds, "Later parts of the walkthrough retain a seed budget")
        let recorder = try CaptureBundleRecorder(settings: walkthrough, storageRoot: scratch)
        let marker = try Data(contentsOf: recorder.root.appendingPathComponent(".recording"))
        try expect(marker == Data("hexel-scan-1:jpg".utf8), "Identify an interrupted JPEG scan")
        let uhColor = try nv12(width: 3840, height: 2160, y: { _, row in row < 1080 ? 218 : 32 })
        CVBufferSetAttachment(uhColor, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(uhColor, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        let k = simd_float3x3(columns: (SIMD3(2400, 0, 0), SIMD3(0, 2400, 0), SIMD3(1919.5, 1079.5, 1)))
        for index in 0..<12 {
            var pose = matrix_identity_float4x4
            pose.columns.3.x = Float(index) * 0.20
            let payload = CapturePayload(color: uhColor, depth: depth, confidence: confidence, intrinsics: k,
                arCameraToWorld: pose, timestamp: Double(index), featurePoints: [], landscapePoseError: 0)
            try autoreleasepool { try recorder.ingest(payload) }
        }
        try expect(recorder.canFinish, "UHD fixture can publish with admitted cloud seeds")
        let result = try recorder.finish(meshes: [], droppedMeshes: 0)
        let scene = try SceneBundle(url: result.bundle)
        try expect(scene.frames.count == 12 && scene.frames.allSatisfy { $0.width == 3840 && $0.height == 2160 && $0.image.hasSuffix(".jpg") },
                   "The walked route keeps calibrated 4K JPEGs")
        try expect(scene.viewOrder.count == 128 * 10 && Set(scene.viewOrder.prefix(10)).count == 10 &&
                   scene.viewOrder.allSatisfy { scene.frames[Int($0)].split == "train" },
                   "Walkthrough keeps the two held-out frames out of training")
        let preview = try scene.previewImage(for: scene.frames[0], width: 640, height: 360)
        try expect(preview[0].x > 0.8 && preview[preview.count - 1].x < 0.25, "4K capture, JPEG, and compact decode preserve sensor row order")
        print("Passed \(checks) capture checks")
    }
}
