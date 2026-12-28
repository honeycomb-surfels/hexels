import Foundation
import Metal
import simd

public enum HexelVisibility: String, Codable, Sendable {
    case conservative
    case publishedV1 = "published_v1"
}

public enum HexelPhotometricLoss: String, Codable, Sendable {
    case meanSquaredError = "mean_squared_error"
    case publishedV1 = "published_v1"
}

public struct TrainingConfiguration: Sendable {
    public static let defaultRates: [Float] = [
        0.0001,0.0001,0.0001, 0.001,0.001, 0.0005,0.0005,0.0005,0.0005,
        0.0025,0.0025,0.0025, 0.001,0.001,0.001,0.001,0.001,0.001, 0.01,0.001,
    ]
    /// Appearance-focused candidate for geometrically checked initial seeds.
    /// Explicit opt-in; default rates and old checkpoint behavior are unchanged.
    public static let detailRates: [Float] = [
        0.000025,0.000025,0.000025, 0.001,0.001, 0.0001,0.0001,0.0001,0.0001,
        0.01,0.01,0.01, 0.002,0.002,0.002,0.002,0.002,0.002, 0.02,0.0005,
    ]
    public static let publishedV1Rates: [Float] = [
        0.00016,0.00016,0.00016, 0.005,0.005, 0.001,0.001,0.001,0.001,
        0.01,0.01,0.01, 0.005,0.005,0.005,0.005,0.005,0.005, 0.1,0.01,
    ]
    public static func rates(recipe: String, loss: HexelPhotometricLoss) -> [Float] {
        if loss == .publishedV1 { return publishedV1Rates }
        return recipe == "detail" ? detailRates : defaultRates
    }
    /// Admission estimate for one training frame, before tile lists and external caches.
    /// Each scalar needs 16 bytes for training state, 4 for prepared GPU geometry,
    /// and 4 for host sorting/staging. The pixel budget includes host-side staging.
    public static func estimatedBaseBytes(parameterCount: Int, pixelCount: Int, loss: HexelPhotometricLoss) -> Int {
        let pixelStride = 80 + (loss == .publishedV1 ? MetalPhotometricLoss.workspaceBytesPerPixel : 0)
        guard parameterCount >= 0, parameterCount <= Int.max / 24,
              pixelCount >= 0, pixelCount <= (Int.max - parameterCount * 24) / pixelStride else { return .max }
        return parameterCount * 24 + pixelCount * pixelStride
    }
    public var learningRates: [Float]
    public var maxIntersections: Int
    public var maxWorkingSetBytes: Int
    public var visibility: HexelVisibility
    public var photometricLoss: HexelPhotometricLoss
    public init(learningRates: [Float] = Self.defaultRates, maxIntersections: Int = 2_000_000,
                maxWorkingSetBytes: Int = 512 * 1024 * 1024, visibility: HexelVisibility = .conservative,
                photometricLoss: HexelPhotometricLoss = .meanSquaredError) {
        self.learningRates = learningRates; self.maxIntersections = maxIntersections
        self.maxWorkingSetBytes = maxWorkingSetBytes
        self.visibility = visibility
        self.photometricLoss = photometricLoss
    }
}

private struct SceneUniforms {
    var origin, right, down, forward, intrinsics, backgroundNear: SIMD4<Float>
    var dimensions: SIMD4<UInt32>
}

private struct AdamUniforms {
    var parameterCount, step: UInt32
    var beta1, beta2, epsilon, beta1Power, beta2Power, rateMultiplier: Float
}

private struct CheckpointHeader: Codable {
    var schemaVersion: Int
    var parameterCount: Int
    var step: Int
    var learningRates: [Float]
    var context: String?
    var visibility: HexelVisibility?
    var photometricLoss: HexelPhotometricLoss?
    var exposureGains: [Int: Float]?
    // Ten-thousandths, zero for unseen views. Keep even a 2,048-view header bounded.
    var displayGainTicks: [UInt16]?
    var lockedExposure: Bool?
}

/// Serialized compute engine; callers must not render/update it concurrently.
/// All geometry/appearance gradients are analytic GPU kernels. Binning/sorting
/// are conservatively bounded on the CPU in this first portable implementation.
public final class MetalHexelTrainer {
    public let deviceName: String
    public private(set) var stepCount = 0
    /// Number of low-opacity cells moved by the most recent optimizer step.
    public private(set) var lastDensifiedCount = 0
    /// Subset of recycled rows used to split a visible parent.
    public private(set) var lastSplitCount = 0
    public private(set) var lastIntersectionCount = 0
    public private(set) var peakAllocatedGPUBytes = 0
    public private(set) var lastForwardGPUSeconds: Double = 0
    public private(set) var lastBackwardGPUSeconds: Double = 0
    public var checkpointContext: String?
    /// Gains belong to this scene's frame indices and must follow the optimizer on resume.
    public private(set) var exposureGains = [Int: Float]()
    private var displayGainTicks = [UInt16]()
    private var lockedExposure: Bool?
    /// Estimate exposure from full training views as the geometry converges.
    public var displayGains: [Int: Float] {
        var estimates = exposureGains
        for (index, value) in displayGainTicks.enumerated() where value != 0 {
            estimates[index] = Float(value) / 10_000
        }
        return estimates
    }

    /// Freeze full-view estimates for a detail pass if many cameras
    /// exceed the initial calibration range. Never estimate from a crop.
    public func prepareRefinement() -> Bool {
        if let lockedExposure { return lockedExposure }
        let lock = TrainingExposure.needsCalibration(displayGains)
        lockedExposure = lock
        return lock
    }

    public func exposureGain(for sample: TrainingStream.Sample, background: SIMD3<Float>) throws -> Float {
        if let cached = exposureGains[sample.frameIndex] { return cached }
        let gain = try TrainingExposure.gain(sample.pixels, sample.camera, self, background)
        exposureGains[sample.frameIndex] = gain
        return gain
    }

    public func resetPeakGPUAllocation() { peakAllocatedGPUBytes = allocatedGPUBytes }
    public var learningRates: [Float] { configuration.learningRates }
    public var supportsFullPhotoDetail: Bool { configuration.maxWorkingSetBytes >= 384 * 1_048_576 }
    public var visibility: HexelVisibility { configuration.visibility }
    public var photometricLoss: HexelPhotometricLoss { configuration.photometricLoss }
    public var allocatedGPUBytes: Int { device.currentAllocatedSize }
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let preparePipeline, renderPipeline, medianDepthPipeline, backwardPipeline, adamPipeline: MTLComputePipelineState
    private let photoViewPipeline: MTLComputePipelineState
    private let splitPipeline, colorPipeline: MTLComputePipelineState
    private var viewColors: MTLBuffer?
    public var hasViewColors: Bool { viewColors != nil }
    private var photoScene: String?
    private var photoTextures: [Int: MTLTexture] = [:]
    private var photoDepths: [Int: MTLTexture] = [:]
    private let parameterBuffer, gradientBuffer, momentBuffer, varianceBuffer, rateBuffer, geometryBuffer: MTLBuffer
    // Initialization and every successful Adam update validate the full model.
    // Only a failed update can leave the private buffer in an unknown state.
    private var parametersValidated = true
    private let configuration: TrainingConfiguration
    private let imageLoss: MetalPhotometricLoss?
    private struct TrainingWorkspace {
        let pixelCount: Int
        let image, target, gradient: MTLBuffer
        let moments: [MTLBuffer]
    }
    private var trainingWorkspace: TrainingWorkspace?

    /// Release transient images on pause or when a batch ends.
    public func releaseTrainingWorkspace() { trainingWorkspace = nil }

    public let parameterCount: Int
    public var parameters: [Float] { floats(parameterBuffer, count: parameterCount) }

    private var parameterValues: UnsafeBufferPointer<Float> { values(parameterBuffer, count: parameterCount) }

    public init(parameters: [Float], configuration: TrainingConfiguration = TrainingConfiguration()) throws {
        try SceneBundle.validateParameters(parameters)
        guard configuration.learningRates.count == 20,
              configuration.learningRates.allSatisfy({ $0.isFinite && $0 >= 0 }),
              configuration.maxIntersections > 0, configuration.maxIntersections <= 100_000_000,
              configuration.maxWorkingSetBytes > 0, parameters.count <= 20_000_000 else {
            throw HexelsError.invalid("Invalid learning rates or resource ceilings")
        }
        guard parameters.count * 20 < configuration.maxWorkingSetBytes else {
            throw HexelsError.resourceLimit("Parameters, prepared geometry, gradients and Adam state exceed the memory ceiling")
        }
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple7),
              let queue = device.makeCommandQueue() else {
            throw HexelsError.unavailable("An Apple7-or-later Metal GPU is required; physical GPU access may require leaving the sandbox")
        }
        self.device = device; self.queue = queue; self.deviceName = device.name
        self.configuration = configuration; parameterCount = parameters.count
        guard let sourceURL = Bundle.module.url(forResource: "Hexels", withExtension: "metal") else {
            throw HexelsError.unavailable("Missing bundled Metal source")
        }
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        let options = MTLCompileOptions()
        options.languageVersion = .version3_0
        if #available(macOS 15, iOS 18, *) {
            options.mathMode = .safe
            options.mathFloatingPointFunctions = .precise
        } else {
            options.fastMathEnabled = false
        }
        let library = try device.makeLibrary(source: source, options: options)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw HexelsError.gpu("Missing kernel \(name)") }
            return try device.makeComputePipelineState(function: function)
        }
        preparePipeline = try pipeline("prepareHexels")
        renderPipeline = try pipeline("renderHexels")
        photoViewPipeline = try pipeline("renderPhotoView")
        medianDepthPipeline = try pipeline("renderHexelsMedianDepth")
        splitPipeline = try pipeline("splitContributors")
        colorPipeline = try pipeline("collectViewColor")
        backwardPipeline = try pipeline("backwardHexels")
        adamPipeline = try pipeline("adamUpdate")
        imageLoss = configuration.photometricLoss == .publishedV1 ? try MetalPhotometricLoss(makePipeline: pipeline) : nil
        func buffer(_ values: [Float]) throws -> MTLBuffer {
            guard let result = device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared) else {
                throw HexelsError.resourceLimit("Metal parameter allocation failed")
            }
            return result
        }
        parameterBuffer = try buffer(parameters)
        // PreparedHexel has a stride of 80 bytes, matching a 20-float V1 row.
        guard let geometry = device.makeBuffer(length: parameters.count * 4, options: .storageModePrivate) else {
            throw HexelsError.resourceLimit("Metal geometry allocation failed")
        }
        geometryBuffer = geometry
        let zero = [Float](repeating: 0, count: parameters.count)
        gradientBuffer = try buffer(zero); momentBuffer = try buffer(zero); varianceBuffer = try buffer(zero)
        rateBuffer = try buffer(configuration.learningRates)
    }

    private func floats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(values(buffer, count: count))
    }

    private func values(_ buffer: MTLBuffer, count: Int) -> UnsafeBufferPointer<Float> {
        UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count)
    }

    private func gradientsAreFinite() -> Bool {
        // Each row holds five aligned vectors. Ignore the sign and compare
        // as integers so neither NaNs nor infinities can disappear in a max.
        let bits = gradientBuffer.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        var peak = SIMD4<UInt32>.zero
        for i in 0..<(parameterCount / 4) {
            peak = simd_max(peak, bits[i] & SIMD4(repeating: 0x7fff_ffff))
        }
        return peak.max() < Float.infinity.bitPattern
    }

    private func makeBuffer<T>(_ values: [T]) throws -> MTLBuffer {
        let result = values.withUnsafeBytes { raw in
            raw.baseAddress.flatMap { device.makeBuffer(bytes:$0,length:raw.count,options:.storageModeShared) }
        }
        guard !values.isEmpty, let result else {
            throw HexelsError.resourceLimit("Metal staging allocation failed")
        }
        return result
    }

    @discardableResult private func run(_ encoderBody: (MTLComputeCommandEncoder) -> Void) throws -> Double {
        let command = try encodeCommand(encoderBody)
        command.commit()
        command.waitUntilCompleted()
        return try completedGPUSeconds(command)
    }

    private func encodeCommand(_ encoderBody: (MTLComputeCommandEncoder) -> Void) throws -> MTLCommandBuffer {
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            throw HexelsError.gpu("Cannot create a compute command")
        }
        encoderBody(encoder)
        encoder.endEncoding()
        return command
    }

    private func completedGPUSeconds(_ command: MTLCommandBuffer) throws -> Double {
        if let error = command.error { throw HexelsError.gpu(error.localizedDescription) }
        return max(0, command.gpuEndTime-command.gpuStartTime)
    }

    /// Stable depth order for finite Float32 centers. Starting in primitive
    /// order preserves the reference's ID tiebreak, including signed zero.
    private static func sortByDepth(_ keys: inout [UInt64]) {
        guard keys.count > 256 else { keys.sort(); return }
        var next = [Int](repeating: 0, count: 4 * 256)
        for key in keys {
            next[Int((key >> 32) & 255)] += 1
            next[256 + Int((key >> 40) & 255)] += 1
            next[512 + Int((key >> 48) & 255)] += 1
            next[768 + Int(key >> 56)] += 1
        }
        var scratch = [UInt64](repeating: 0, count: keys.count)
        for pass in 0..<4 {
            let base = pass * 256, shift = 32 + pass * 8
            var start = 0
            for index in base..<(base + 256) {
                let count = next[index]
                if count == keys.count { break }
                next[index] = start
                start += count
            }
            if start == 0 { continue }
            for key in keys {
                let digit = base + Int((key >> shift) & 255)
                scratch[next[digit]] = key
                next[digit] += 1
            }
            swap(&keys, &scratch)
        }
    }

    private typealias Projection = (key: UInt64, rect: SIMD4<UInt16>)

    /// Each range reads immutable model state and writes to its own result.
    private func project(camera: HexelCamera, range: Range<Int>, tilesX: Int, tilesY: Int) throws -> [Projection] {
        let p = parameterValues
        let tileSize = 16
        let origin = camera.origin, forward = camera.forward
        var result: [Projection] = []
        result.reserveCapacity(range.count)
        for id in range {
            let j = id * 20, opacity: Float
            let position = SIMD3(p[j], p[j+1], p[j+2])
            let depth = simd_dot(position - origin, forward)
            guard depth.isFinite else { throw HexelsError.invalid("Nonfinite projected center depth") }
            if configuration.visibility == .publishedV1 && depth <= camera.near { continue }
            if p[j+18] >= 0 { opacity = 1 / (1 + exp(-p[j+18])) }
            else { let e = exp(p[j+18]); opacity = e / (1+e) }
            // Include equality and a roundoff margin: GPU sigmoid can round a
            // sharp interior boundary to 1. Never cull alpha-cutoff pixels due
            // to CPU/GPU exponential rounding differences.
            let upperOpacity = min(1,opacity * (1 + 8 * Float.ulpOfOne))
            guard upperOpacity >= 1/255 else { continue }
            let softness = max(exp(p[j+19]), 0.0001)
            let q = simd_normalize(SIMD4(p[j+5],p[j+6],p[j+7],p[j+8]))
            let w=q.x, x=q.y, y=q.z, z=q.w
            let u = SIMD3(1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)) * exp(p[j+3])
            let v = SIMD3(2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)) * exp(p[j+4])
            let xTiles: Range<Int>, yTiles: Range<Int>
            if configuration.visibility == .publishedV1 {
                let cameraU = SIMD3(simd_dot(u, camera.right), simd_dot(u, camera.down), simd_dot(u, camera.forward))
                let cameraV = SIMD3(simd_dot(v, camera.right), simd_dot(v, camera.down), simd_dot(v, camera.forward))
                guard let bounds = PublishedV1Visibility.tiles(camera: camera, center: camera.cameraPoint(position),
                    axisU: cameraU, axisV: cameraV, opacity: opacity, softness: softness, tilesX: tilesX, tilesY: tilesY) else { continue }
                (xTiles, yTiles) = bounds
            } else {
                let argument = 255 * upperOpacity - 1
                let rawBound = argument > 0 ? 1 + log(argument) / softness : 0
                let bound = rawBound + 4e-5 * max(1,abs(rawBound))
                guard bound.isFinite, bound > 0 else { continue }
                let a = bound / sqrt(Float(3))
                let vertices: [SIMD2<Float>] = [SIMD2(2*a,0),SIMD2(a,bound),SIMD2(-a,bound),
                    SIMD2(-2*a,0),SIMD2(-a,-bound),SIMD2(a,-bound)]
                var minX = Float.infinity, minY = Float.infinity, maxX = -Float.infinity, maxY = -Float.infinity
                var minZ = Float.infinity, maxZ = -Float.infinity
                for vertex in vertices {
                    let cp = camera.cameraPoint(position + vertex.x*u + vertex.y*v)
                    minZ = min(minZ, cp.z); maxZ = max(maxZ, cp.z)
                    if cp.z >= camera.near {
                        let px = camera.intrinsics[0]*cp.x/cp.z + camera.intrinsics[2]
                        let py = camera.intrinsics[1]*cp.y/cp.z + camera.intrinsics[3]
                        minX = min(minX,px); maxX = max(maxX,px); minY = min(minY,py); maxY = max(maxY,py)
                    }
                }
                guard maxZ >= camera.near else { continue }
                if minZ <= camera.near {
                    minX=0; minY=0; maxX=Float(camera.width-1); maxY=Float(camera.height-1)
                }
                guard minX.isFinite, minY.isFinite, maxX.isFinite, maxY.isFinite else {
                    throw HexelsError.invalid("Nonfinite projected support")
                }
                guard maxX >= -1, maxY >= -1, minX <= Float(camera.width), minY <= Float(camera.height) else { continue }
                let x0 = Int(max(0,min(Float(camera.width-1),floor(minX-1)))) / tileSize
                let y0 = Int(max(0,min(Float(camera.height-1),floor(minY-1)))) / tileSize
                let x1 = Int(max(0,min(Float(camera.width-1),ceil(maxX+1)))) / tileSize
                let y1 = Int(max(0,min(Float(camera.height-1),ceil(maxY+1)))) / tileSize
                xTiles = x0..<(x1 + 1)
                yTiles = y0..<(y1 + 1)
            }
            // Map IEEE signed magnitudes to monotone unsigned keys.
            let bits = depth == 0 ? 0 : depth.bitPattern
            let ordered = depth < 0 ? ~bits : bits ^ 0x8000_0000
            let rect = SIMD4(UInt16(xTiles.lowerBound), UInt16(xTiles.upperBound),
                             UInt16(yTiles.lowerBound), UInt16(yTiles.upperBound))
            result.append(((UInt64(ordered) << 32) | UInt64(id), rect))
        }
        return result
    }

    /// Count, prefix-sum, then scatter into a single exact-size tile buffer.
    private func bins(camera: HexelCamera, maxEntries: Int) throws -> (MTLBuffer, MTLBuffer) {
        let tilesX = (camera.width + 15) / 16, tilesY = (camera.height + 15) / 16
        let count = parameterCount / 20
        // A fixed upper bound avoids contending with image decoding on phones.
        let chunks = min(4, 1 + count / 8192)
        let lock = NSLock()
        var projected = [Result<[Projection], Error>](repeating: .success([]), count: chunks)
        DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
            let range = (count * chunk / chunks)..<(count * (chunk + 1) / chunks)
            let result = Result { try project(camera: camera, range: range, tilesX: tilesX, tilesY: tilesY) }
            lock.withLock { projected[chunk] = result }
        }
        var offsets = [UInt32](repeating: 0, count: tilesX * tilesY + 1)
        var bounds = [SIMD4<UInt16>](repeating: .zero, count: count)
        var keys: [UInt64] = []
        keys.reserveCapacity(count)
        var intersections = 0
        // Merge in ID order, regardless of worker completion order.
        for batch in projected {
            for (key, rect) in try batch.get() {
                let added = Int(rect.y - rect.x) * Int(rect.w - rect.z)
                guard intersections <= maxEntries - added else {
                    throw HexelsError.resourceLimit("Primitive/tile intersections exceed admitted ceiling \(maxEntries); reduce the workload, no contributions were truncated")
                }
                intersections += added
                keys.append(key)
                bounds[Int(UInt32(truncatingIfNeeded: key))] = rect
                for y in Int(rect.z)..<Int(rect.w) {
                    let row = y * tilesX
                    for tile in (row + Int(rect.x))..<(row + Int(rect.y)) { offsets[tile + 1] += 1 }
                }
            }
        }
        Self.sortByDepth(&keys)
        for index in 1..<offsets.count { offsets[index] += offsets[index - 1] }
        let starts = try makeBuffer(offsets)
        // Empty tiles have equal offsets. Metal still needs a nonzero allocation.
        guard let ids = device.makeBuffer(length: max(1, intersections) * 4, options: .storageModeShared) else {
            throw HexelsError.resourceLimit("Cannot allocate admitted Metal tile list")
        }
        let output = ids.contents().bindMemory(to: UInt32.self, capacity: max(1, intersections))
        for key in keys {
            let id = UInt32(truncatingIfNeeded: key)
            let rect = bounds[Int(id)]
            for y in Int(rect.z)..<Int(rect.w) {
                let row = y * tilesX
                for tile in (row + Int(rect.x))..<(row + Int(rect.y)) {
                    output[Int(offsets[tile])] = id
                    offsets[tile] += 1
                }
            }
        }
        lastIntersectionCount = intersections
        return (ids, starts)
    }

    private func inputs(camera: HexelCamera, background: SIMD3<Float>, reserved: Int = 0,
                        loss: HexelPhotometricLoss = .meanSquaredError) throws -> (MTLBuffer, MTLBuffer, SceneUniforms) {
        if reserved == 0 && photoScene != nil { releasePhotoTextures() }
        try camera.validate()
        // Never retain the preceding view's storage against a different
        // admission budget. All passes overwrite their entire output.
        if loss != .publishedV1 || trainingWorkspace?.pixelCount != camera.width * camera.height {
            releaseTrainingWorkspace()
        }
        guard background.x.isFinite, background.y.isFinite, background.z.isFinite else { throw HexelsError.invalid("Nonfinite background") }
        if !parametersValidated {
            try SceneBundle.validateParameters(parameterValues)
            parametersValidated = true
        }
        // Account for host staging + output/target/gradient image arrays and sort
        // staging as well as persistent GPU state; this is a conservative budget,
        // not a replacement for whole-process resident-memory measurements.
        let baseBytes = TrainingConfiguration.estimatedBaseBytes(parameterCount: parameterCount,
            pixelCount: camera.width * camera.height, loss: loss)
        guard baseBytes < configuration.maxWorkingSetBytes else { throw HexelsError.resourceLimit("Image and model working set exceeds configured ceiling") }
        // Admit two offset tables and one UInt32 per intersection, including
        // a dummy element for empty views, before allocating the output.
        let tileCount = ((camera.width+15)/16)*((camera.height+15)/16)
        let available = configuration.maxWorkingSetBytes - baseBytes - reserved
            - (tileCount + 1) * 8 - (viewColors?.length ?? 0)
        guard available > 4 else { throw HexelsError.resourceLimit("No memory headroom for tile lists") }
        let effectiveCap = min(configuration.maxIntersections, (available - 1) / 4)
        let (ids, offsets) = try bins(camera:camera,maxEntries:effectiveCap)
        return (ids, offsets, uniforms(camera, background: background))
    }

    private func uniforms(_ camera: HexelCamera, background: SIMD3<Float>, baseline: Float = 0) -> SceneUniforms {
        let r=camera.right, d=camera.down, f=camera.forward, o=camera.origin, k=camera.intrinsics
        return SceneUniforms(origin:SIMD4(o.x,o.y,o.z,baseline),right:SIMD4(r.x,r.y,r.z,0),
            down:SIMD4(d.x,d.y,d.z,0),forward:SIMD4(f.x,f.y,f.z,0),intrinsics:SIMD4(k[0],k[1],k[2],k[3]),
            backgroundNear:SIMD4(background.x,background.y,background.z,camera.near),
            dimensions:SIMD4(UInt32(camera.width),UInt32(camera.height),UInt32((camera.width+15)/16),16))
    }

    private func encode(_ encoder: MTLComputeCommandEncoder, pipeline: MTLComputePipelineState,
                        ids: MTLBuffer, offsets: MTLBuffer, uniforms: inout SceneUniforms, output: MTLBuffer,
                        target: MTLBuffer? = nil, imageGradientProvided: Bool = false, samplePhase: Int? = nil,
                        viewDependent: Bool = false) {
        encoder.setBuffer(parameterBuffer,offset:0,index:0); encoder.setBuffer(ids,offset:0,index:1)
        encoder.setBuffer(offsets,offset:0,index:2)
        encoder.setBytes(&uniforms,length:MemoryLayout<SceneUniforms>.stride,index:3)
        encoder.setBuffer(geometryBuffer, offset: 0, index: 8)
        // Backward replays this same view before any optimizer update.
        if target == nil {
            var apply: UInt32 = viewDependent && hasViewColors ? 1 : 0
            encoder.setBuffer(viewColors ?? parameterBuffer, offset: 0, index: 10)
            encoder.setBytes(&apply, length: MemoryLayout<UInt32>.size, index: 11)
            encoder.setComputePipelineState(preparePipeline)
            encoder.dispatchThreads(MTLSize(width: parameterCount / 20, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, preparePipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
            encoder.memoryBarrier(scope: .buffers)
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(output,offset:0,index:4)
        if let target {
            encoder.setBuffer(target,offset:0,index:5); encoder.setBuffer(gradientBuffer,offset:0,index:6)
            var options = SIMD2<UInt32>(imageGradientProvided ? 1 : 0, UInt32((samplePhase ?? -1) + 1))
            encoder.setBytes(&options, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 7)
        } else if let samplePhase {
            var phase = UInt32(samplePhase)
            encoder.setBytes(&phase, length: MemoryLayout<UInt32>.stride, index: 7)
        }
        let stride = samplePhase == nil ? 1 : 2
        let tile = 16 / stride
        encoder.dispatchThreads(MTLSize(width:(Int(uniforms.dimensions.x)+stride-1)/stride,
            height:(Int(uniforms.dimensions.y)+stride-1)/stride,depth:1),
            threadsPerThreadgroup:MTLSize(width:tile,height:min(tile,pipeline.maxTotalThreadsPerThreadgroup/tile),depth:1))
    }

    private func output(camera: HexelCamera) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length:camera.width*camera.height*16,options:.storageModeShared) else {
            throw HexelsError.resourceLimit("Cannot allocate output image")
        }
        return buffer
    }

    /// The default preserves the exact V1 color for optimization and raw
    /// scoring. A viewer may request a learned camera exposure in RGB space.
    public func render(camera: HexelCamera, background: SIMD3<Float>, exposure: Float = 1,
                       viewDependent: Bool = false) throws -> [SIMD4<Float>] {
        guard (0.25...4).contains(exposure) else { throw HexelsError.invalid("Invalid display exposure") }
        return try autoreleasepool {
        let (ids, offsets, initial) = try inputs(camera:camera,background:background)
        var uniforms = initial
        uniforms.right.w = exposure
        let image = try output(camera:camera)
        lastForwardGPUSeconds = try run {
            encode($0, pipeline: renderPipeline, ids: ids, offsets: offsets, uniforms: &uniforms, output: image,
                   viewDependent: viewDependent)
        }
        peakAllocatedGPUBytes = max(peakAllocatedGPUBytes,device.currentAllocatedSize)
        return Array(UnsafeBufferPointer(start:image.contents().assumingMemoryBound(to:SIMD4<Float>.self),count:camera.width*camera.height))
        }
    }

    /// Replay the fixed model at one training camera. The gradient buffer
    /// serves as temporary storage and is cleared before every Adam step.
    func observeColors(camera: HexelCamera, target: [SIMD4<Float>], background: SIMD3<Float>, reserved: Int,
                       consume: (UnsafeBufferPointer<Float>, UnsafeBufferPointer<SIMD4<Float>>) -> Void) throws {
        try autoreleasepool {
            releasePhotoTextures()
            let (ids, offsets, initial) = try inputs(camera: camera, background: background, reserved: reserved)
            guard target.count == camera.width * camera.height else { throw HexelsError.invalid("Invalid color target") }
            var uniforms = initial
            let image = try output(camera: camera)
            let source = try output(camera: camera)
            target.withUnsafeBytes { source.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let count = parameterCount / 20
            memset(gradientBuffer.contents(), 0, count * MemoryLayout<SIMD4<Float>>.stride)
            try run { encoder in
                encode(encoder, pipeline: renderPipeline, ids: ids, offsets: offsets, uniforms: &uniforms, output: image)
                encoder.memoryBarrier(scope: .buffers)
                encode(encoder, pipeline: colorPipeline, ids: ids, offsets: offsets, uniforms: &uniforms,
                       output: image, target: source)
            }
            consume(parameterValues, UnsafeBufferPointer(
                start: gradientBuffer.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: count))
        }
    }

    func installViewColors(_ values: [SIMD4<Float16>]) throws {
        guard values.count == 3 * (parameterCount / 20),
              values.allSatisfy({ simd_reduce_max(abs(SIMD4<Float>($0))) <= 32 &&
                  $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite }) else {
            throw HexelsError.invalid("Invalid directional color coefficients")
        }
        guard let buffer = device.makeBuffer(bytes: values, length: values.count * MemoryLayout<SIMD4<Float16>>.stride,
                                              options: .storageModeShared) else {
            throw HexelsError.resourceLimit("Cannot allocate view colors")
        }
        viewColors = buffer
    }

    public func releasePhotoTextures() {
        photoScene = nil
        photoTextures.removeAll()
        photoDepths.removeAll()
    }

    /// Score each photo independently so a swap at the edge of the selected
    /// set cannot change every other score. Use a training field of view so
    /// each crop of the same camera selects the same four photos.
    private func photoSources(_ candidates: [(Int, Float)], bundle: SceneBundle,
                              camera: HexelCamera, radius: Float, reference: HexelCamera) -> [(Int, Float)] {
        guard candidates.count > 4 else { return candidates.map { ($0.0, 1) } }
        let depth = max(camera.near, 2 * radius)
        var points: [SIMD3<Float>] = []
        for y in 0..<5 {
            for x in 0..<7 {
                let u = ((Float(x) + 0.5) / 7 - 0.5) * Float(reference.width) / reference.intrinsics[0]
                let v = ((Float(y) + 0.5) / 5 - 0.5) * Float(reference.height) / reference.intrinsics[1]
                points.append(camera.origin + depth * (camera.forward + u * camera.right + v * camera.down))
            }
        }
        let scores = candidates.map { index, cost -> (Int, Float) in
            let source = bundle.frames[index].camera, k = source.intrinsics
            var coverage: Float = 0
            for point in points {
                let p = source.cameraPoint(point)
                guard p.z >= source.near else { continue }
                let u = (k[0] * p.x / p.z + k[2] + 0.5) / Float(source.width)
                let v = (k[1] * p.y / p.z + k[3] + 0.5) / Float(source.height)
                coverage += min(1, max(0, 10 * min(u, 1-u, v, 1-v)))
            }
            return (index, cost + 0.1 * (1 - coverage / Float(points.count)))
        }.sorted { $0.1 < $1.1 }
        // Fade photos near the fifth candidate's score. Keep some evidence
        // when the view sees a surface that none of the closer photos see.
        let cutoff = scores[4].1
        let width = 0.3 * (cutoff - scores[0].1)
        return scores.prefix(4).map { index, cost in
            let t = width > 0 ? min(1, (cutoff - cost) / width) : 1
            return (index, 0.2 + 0.8 * t * t * (3 - 2 * t))
        }
    }

    private static let photoDepthEdge = 224

    /// Render training-camera depth and coverage from the current Hexels.
    /// The photo cache is flushed by inputs before each training update.
    private func photoDepth(_ source: HexelCamera, reserved: Int) throws -> MTLTexture {
        try autoreleasepool {
            let scale = min(1, Double(Self.photoDepthEdge) / Double(max(source.width, source.height)))
            let w = max(1, Int((Double(source.width) * scale).rounded()))
            let h = max(1, Int((Double(source.height) * scale).rounded()))
            let camera = try source.resized(width: w, height: h)
            let (ids, offsets, initial) = try inputs(camera: camera, background: .zero, reserved: reserved)
            var view = initial
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg32Float,
                width: w, height: h, mipmapped: false)
            descriptor.storageMode = .shared
            let row = w * MemoryLayout<SIMD2<Float>>.stride
            guard let texture = device.makeTexture(descriptor: descriptor),
                  let depth = device.makeBuffer(length: h * row, options: .storageModeShared) else {
                throw HexelsError.resourceLimit("Cannot allocate photo visibility map")
            }
            try run {
                encode($0, pipeline: medianDepthPipeline, ids: ids, offsets: offsets, uniforms: &view, output: depth)
            }
            texture.replace(region: MTLRegionMake2D(0,0,w,h), mipmapLevel: 0,
                            withBytes: depth.contents(), bytesPerRow: row)
            return texture
        }
    }

    // Include half and quarter resolution for depth uncertainty and minification.
    private static let photoLevels = 3

    private func photoTexture(bundle: SceneBundle, index: Int, camera: HexelCamera) throws -> MTLTexture {
        try autoreleasepool {
            let frame = bundle.frames[index]
            let w = camera.width, h = camera.height
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm,
                width: w, height: h, mipmapped: true)
            descriptor.mipmapLevelCount = min(Self.photoLevels, descriptor.mipmapLevelCount)
            descriptor.storageMode = .shared
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw HexelsError.resourceLimit("Cannot allocate local photo textures")
            }
            let pixels = try bundle.decodeRGBA(frame: frame, width: w, height: h,
                                               thumbnail: w < frame.width || h < frame.height)
            pixels.withUnsafeBytes { texture.replace(region: MTLRegionMake2D(0,0,w,h), mipmapLevel: 0,
                                                      withBytes: $0.baseAddress!, bytesPerRow: w * 4) }
            return texture
        }
    }

    /// Local NVS uses four nearby training photos. The portable viewer and
    /// training loss always use the standalone Hexel renderer.
    /// Use fewer depth samples during gestures. Stills and tiles use the full search.
    public func renderPhotoView(camera: HexelCamera, bundle: SceneBundle, training: [Int],
                                moving: Bool = false) throws -> [SIMD4<Float>] {
        // A long camera path can run in one caller autorelease pool. Drain
        // each completed command's output and tile buffers before the next view.
        try autoreleasepool {
            try renderGuidedFrame(camera: camera, bundle: bundle, training: training, moving: moving)
        }
    }

    private func renderGuidedFrame(camera: HexelCamera, bundle: SceneBundle, training: [Int],
                                   moving: Bool) throws -> [SIMD4<Float>] {
        try camera.validate()
        guard training.count >= 4, training.count <= bundle.frames.count,
              Set(training).count == training.count,
              training.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Photo rendering requires at least four distinct training views")
        }
        let centers = training.map { bundle.frames[$0].camera.origin }
        let center = centers.reduce(SIMD3<Float>.zero, +) / Float(centers.count)
        let radius = max(0.01, centers.map { simd_distance($0, center) }.sorted()[centers.count / 2])
        let candidates = training.map { index -> (Int, Float) in
            let source = bundle.frames[index].camera
            let distance = simd_distance(source.origin, camera.origin) / radius
            // A nearby camera facing away contributes few usable pixels.
            // Penalize large direction changes more than small rotations.
            return (index, distance + simd_distance_squared(source.forward, camera.forward))
        }.sorted { $0.1 < $1.1 }.prefix(16)
        let matches = photoSources(Array(candidates), bundle: bundle, camera: camera, radius: radius,
                                   reference: bundle.frames[training[0]].camera)
        let ranked = matches.map { $0.0 }
        let confidenceByIndex = Dictionary(uniqueKeysWithValues: matches)
        // Use the requested focal scale rather than output dimensions so all
        // tiles of a high-resolution view select identical source textures.
        let fullDetail = supportsFullPhotoDetail
        let sourcesToLoad = try ranked.map { index -> (Int, HexelCamera) in
            let frame = bundle.frames[index]
            let edge = Double(max(frame.width, frame.height))
            let ratio = Double(max(camera.intrinsics[0] / frame.intrinsics[0],
                                   camera.intrinsics[1] / frame.intrinsics[1]))
            // Resolve mid-size captures at their native scale in stills.
            // Keep the gesture cache at the existing two resolution tiers.
            let requested = ratio * edge
            let limit: Double
            if fullDetail && requested > 1536 {
                limit = 2048
            } else if fullDetail && !moving && requested > 1024 {
                limit = 1536
            } else {
                limit = 1024
            }
            let scale = min(1, limit / edge)
            let w = max(1, Int((Double(frame.width) * scale).rounded()))
            let h = max(1, Int((Double(frame.height) * scale).rounded()))
            return (index, try frame.camera.resized(width: w, height: h))
        }
        let sourcePixels = ranked.map { bundle.frames[$0].width * bundle.frames[$0].height }.max() ?? 1
        let textureBytes = sourcesToLoad.reduce(0) { total, source in
            var bytes = total
            for level in 0..<Self.photoLevels {
                bytes += max(1, source.1.width >> level) * max(1, source.1.height >> level) * 4
            }
            return bytes
        }
        let decodeBytes = sourcePixels * 8
        let depthBytes = ranked.count * Self.photoDepthEdge * Self.photoDepthEdge * MemoryLayout<SIMD2<Float>>.stride
        let reserved = 8 * 1_048_576 + max(16 * 1_048_576, textureBytes) + decodeBytes + depthBytes
        // Reuse only overlapping sources as the virtual camera moves.
        if photoScene != bundle.fingerprint { releasePhotoTextures(); photoScene = bundle.fingerprint }
        photoTextures = photoTextures.filter { index, texture in
            sourcesToLoad.contains { $0.0 == index && $0.1.width == texture.width && $0.1.height == texture.height }
        }
        photoDepths = photoDepths.filter { ranked.contains($0.key) }
        if !moving {
            for index in ranked where photoDepths[index] == nil {
                try Task.checkCancellation()
                photoDepths[index] = try photoDepth(bundle.frames[index].camera, reserved: reserved)
            }
        }
        let (ids, offsets, initial) = try inputs(camera: camera, background: bundle.background, reserved: reserved)
        // The reservation covers one decode. Use only the remaining headroom
        // for parallel decoders, retaining serial operation on a tight budget.
        let missing = sourcesToLoad.filter { photoTextures[$0.0] == nil }
        let base = TrainingConfiguration.estimatedBaseBytes(parameterCount: parameterCount,
            pixelCount: camera.width * camera.height, loss: .meanSquaredError)
        let spare = configuration.maxWorkingSetBytes - base - reserved - ids.length - 2 * offsets.length
        let batch = min(4, 1 + max(0, spare) / decodeBytes)
        var prepared = [Int: MTLTexture]()
        for start in stride(from: 0, to: missing.count, by: batch) {
            try Task.checkCancellation()
            let requests = missing[start..<min(missing.count, start + batch)]
            let lock = NSLock()
            var loaded = [Int: Result<MTLTexture, Error>]()
            DispatchQueue.concurrentPerform(iterations: requests.count) { slot in
                let (index, source) = requests[start + slot]
                let result = Result { try photoTexture(bundle: bundle, index: index, camera: source) }
                lock.withLock { loaded[index] = result }
            }
            for (index, _) in requests { prepared[index] = try loaded[index]?.get() }
        }
        try Task.checkCancellation()
        // Publish only complete pyramids. Cached photos need no additional GPU work.
        if !prepared.isEmpty {
            guard let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
                throw HexelsError.gpu("Cannot prepare photo levels")
            }
            for texture in prepared.values where texture.mipmapLevelCount > 1 {
                blit.generateMipmaps(for: texture)
            }
            blit.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            _ = try completedGPUSeconds(command)
            photoTextures.merge(prepared) { _, new in new }
        }
        // The model and its source photos must agree on the exposure of
        // the requested view, even when only a tile is being rendered.
        let gains = displayGains
        let outputGain = try TrainingExposure.outputGain(camera: camera, bundle: bundle,
                                                         training: training, gains: gains)
        var nearest = Float.infinity, bestAngle = Float.infinity
        var sources = sourcesToLoad.map { index, source -> SceneUniforms in
            let baseline = simd_distance(source.origin, camera.origin)
            let distance = baseline / radius
            let angle = simd_distance_squared(source.forward, camera.forward)
            let rawGain = gains[index] ?? 1
            let logGain = abs(rawGain - 1) > 0.025 ? log(rawGain) : 0
            nearest = min(nearest, distance)
            bestAngle = min(bestAngle, angle)
            var sourceView = uniforms(source, background: bundle.background, baseline: baseline)
            sourceView.right.w = logGain
            sourceView.down.w = confidenceByIndex[index] ?? 1
            return sourceView
        }
        // Distant captures give little information about local auto-exposure.
        // Fade to neutral from 10% to 35% of the capture radius.
        let fade = max(0, min(1, (nearest - 0.1) / 0.25))
        let confidence = 1 - fade * fade * (3 - 2 * fade)
        for i in sources.indices {
            sources[i].right.w = exp(confidence * (sources[i].right.w + log(outputGain)))
        }
        let textures = try ranked.map { index -> MTLTexture in
            guard let texture = photoTextures[index] else { throw HexelsError.gpu("Missing training photo") }
            return texture
        }
        var view = initial
        view.right.w = outputGain
        view.down.w = bestAngle
        view.forward.w = moving ? 1 : 0
        // At native detail a small depth error can span many source pixels.
        // Ease the depth prior and suppress seams as high-resolution photos enter.
        let longest = sourcesToLoad.map { max($0.1.width, $0.1.height) }.max() ?? 0
        view.origin.w = min(1, max(0, Float(longest - 1024) / 768))
        let image = try output(camera: camera)
        lastForwardGPUSeconds = try run { encoder in
            for (i, texture) in textures.enumerated() {
                encoder.setTexture(texture, index: i)
                // Keep every slot bound when the motion shader skips depth reads.
                encoder.setTexture(photoDepths[ranked[i]] ?? texture, index: i + 4)
            }
            sources.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 9) }
            encode(encoder, pipeline: photoViewPipeline, ids: ids, offsets: offsets, uniforms: &view, output: image,
                   viewDependent: true)
        }
        peakAllocatedGPUBytes = max(peakAllocatedGPUBytes, device.currentAllocatedSize)
        return Array(UnsafeBufferPointer(start: image.contents().assumingMemoryBound(to: SIMD4<Float>.self),
                                         count: camera.width * camera.height))
    }

    /// Returns camera-z median depth in .x and accumulated alpha in .y.
    /// Depth is zero when there are no accepted hits. Use alpha to mask uncertain rays before fusion.
    public func renderMedianDepth(camera: HexelCamera) throws -> [SIMD2<Float>] {
        try autoreleasepool {
            let (ids, offsets, initial) = try inputs(camera: camera, background: .zero)
            var uniforms = initial
            let count = camera.width * camera.height
            guard let depth = device.makeBuffer(length: count * MemoryLayout<SIMD2<Float>>.stride,
                                                options: .storageModeShared) else {
                throw HexelsError.resourceLimit("Cannot allocate median-depth image")
            }
            lastForwardGPUSeconds = try run {
                encode($0, pipeline: medianDepthPipeline, ids: ids, offsets: offsets, uniforms: &uniforms, output: depth)
            }
            peakAllocatedGPUBytes = max(peakAllocatedGPUBytes, device.currentAllocatedSize)
            return Array(UnsafeBufferPointer(start: depth.contents().assumingMemoryBound(to: SIMD2<Float>.self), count: count))
        }
    }

    /// Loss always uses the entire image. Averaging phases 0...3 recovers
    /// the dense gradient, including along partial tiles and odd image edges.
    public func lossAndGradients(camera: HexelCamera, target: [SIMD4<Float>], background: SIMD3<Float>,
                                 samplePhase: Int? = nil, smoothLoss: Bool = false) throws -> (loss:Float,gradients:[Float]) {
        let update = try computeGradients(camera:camera,target:target,background:background,
                                          samplePhase:samplePhase,smoothLoss:smoothLoss)
        return (update.loss, floats(gradientBuffer,count:parameterCount))
    }

    private static let densificationInterval = 11
    private static let splitInterval = 17

    private struct Replacement {
        let offset: Int
        let row: [Float]
    }

    // RGB sums weighted by the actual compositing contribution. The fourth
    // channel holds the support weight, including partially occluded pixels.
    private struct SplitEvidence {
        var total = SIMD4<Float>.zero
        var positiveU = SIMD4<Float>.zero
        var positiveV = SIMD4<Float>.zero

        func contrast(axis: Int) -> (gain: Float, difference: SIMD4<Float>) {
            let a = axis == 0 ? positiveU : positiveV
            let b = total - a
            guard min(a.w, b.w) >= 1 else { return (0, .zero) }
            let delta = a / a.w - b / b.w
            // Reduction in weighted squared residual from fitting each side
            // independently. Ignore differences below 6% RMS in RGB.
            let error = simd_length_squared(delta)
            return (error > 3 * 0.06 * 0.06 ? error * a.w * b.w / total.w : 0, delta)
        }
    }

    /// Reuse the spent training target as a sparse visibility map. Never
    /// remove a cell merely because it was occluded in the current view.
    private func detailSplits(camera: HexelCamera, target: [SIMD4<Float>], image: MTLBuffer,
                              scratch: MTLBuffer, ids: MTLBuffer, offsets: MTLBuffer,
                              uniforms: inout SceneUniforms, phase: Int) throws -> [Replacement] {
        let p = parameterValues
        let count = parameterCount / 20
        // Below 3% peak opacity. Prune the faintest first, never the parent.
        let donors = Array((0..<count).filter { p[20 * $0 + 18] < -3.5 }
            .sorted { p[20 * $0 + 18] < p[20 * $1 + 18] }
            .prefix(max(1, count / 2400)))
        guard !donors.isEmpty else { return [] }
        try run { encoder in
            encode(encoder, pipeline: splitPipeline, ids: ids, offsets: offsets, uniforms: &uniforms,
                   output: scratch, samplePhase: phase)
        }
        let owners = scratch.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rgb = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var votes = [SplitEvidence](repeating: SplitEvidence(), count: count)
        for y in stride(from: phase >> 1, to: camera.height, by: 2) {
            for x in stride(from: phase & 1, to: camera.width, by: 2) {
                let i = y * camera.width + x, hit = owners[i]
                guard hit.w >= 0.16, rgb[i].w > 0.5 else { continue }
                let id = Int(hit.x)
                var residual = (target[i] - rgb[i]) * hit.w
                residual.w = hit.w
                votes[id].total += residual
                if hit.y >= 0 { votes[id].positiveU += residual }
                if hit.z >= 0 { votes[id].positiveV += residual }
            }
        }
        // Votes use 48 bytes per cell. A 16-byte candidate plus sort scratch
        // still fits the host staging budget released after tile binning.
        var candidates = [(id: Int, gain: Float, useU: Bool)]()
        candidates.reserveCapacity(min(count, ((camera.width + 1) / 2) * ((camera.height + 1) / 2) / 4))
        for id in votes.indices where votes[id].total.w >= 2 {
            let u = votes[id].contrast(axis: 0).gain, v = votes[id].contrast(axis: 1).gain
            let gain = max(u, v)
            if gain > 0 && gain.isFinite { candidates.append((id, gain, u >= v)) }
        }
        candidates.sort { $0.gain > $1.gain }
        var rows = [Replacement]()
        for (donor, candidate) in zip(donors, candidates) {
            let j = candidate.id * 20, axis = candidate.useU ? 0 : 1
            guard p[j + 3 + axis] > -39 else { continue }
            let q = simd_quatf(ix: p[j+6], iy: p[j+7], iz: p[j+8], r: p[j+5]).normalized
            let direction = q.act(candidate.useU ? SIMD3<Float>(1,0,0) : SIMD3<Float>(0,1,0))
            let difference = votes[candidate.id].contrast(axis: axis).difference
            let correction = simd_clamp(0.3 * difference, SIMD4(repeating: -0.12), SIMD4(repeating: 0.12))
            // Shift along the learned plane and preserve the parent's affine
            // color field in both child coordinate systems before correction.
            let shrink: Float = 0.73
            let shift: Float = 1 - shrink
            // In the overlap, (1 - childAlpha)^2 = 1 - parentAlpha.
            let logit = p[j + 18]
            let childLogit = logit > 32 ? logit / 2 : logit - log(1 + sqrt(1 + exp(logit)))
            let displacement = direction * (shift * exp(p[j + 3 + axis]))
            for (offset, sign) in [(j, Float(-1)), (20 * donor, Float(1))] {
                var row = Array(p[j..<(j+20)])
                row[3 + axis] += log(shrink)
                row[18] = childLogit
                for channel in 0..<3 {
                    let slope = 12 + axis * 3 + channel
                    row[channel] += sign * displacement[channel]
                    row[9 + channel] += sign * (row[slope] * shift + correction[channel])
                    row[slope] *= shrink
                }
                rows.append(Replacement(offset: offset, row: row))
            }
        }
        return rows
    }

    /// Probe a sparse grid to spread new cells over coherent residuals. A
    /// depth discontinuity or isolated silhouette hit cannot seed a surface.
    private func replacements(camera: HexelCamera, target: [SIMD4<Float>],
                              image: MTLBuffer, scratch: MTLBuffer, ids: MTLBuffer,
                              offsets: MTLBuffer, uniforms: inout SceneUniforms) throws -> [Replacement] {
        // Keep population and checkpoint shape fixed. Recycle the faintest
        // cells below 1.8% opacity first, at most one per 1,500 per pass.
        let values = parameterValues
        var unused = [Int]()
        for i in stride(from: 0, to: parameterCount, by: 20) where values[i + 18] < -4.0 {
            unused.append(i)
        }
        guard !unused.isEmpty else { return [] }
        unused.sort { values[$0 + 18] < values[$1 + 18] }
        let count = min(unused.count, max(1, parameterCount / (20 * 1500)))
        // Backward has completed. Reuse its RGBA target buffer and tile list.
        try run { encoder in
            encode(encoder, pipeline: medianDepthPipeline, ids: ids, offsets: offsets, uniforms: &uniforms, output: scratch)
        }
        let depth = scratch.contents().assumingMemoryBound(to: SIMD2<Float>.self)
        let rgb = image.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let w = camera.width, h = camera.height
        // Shift the sparse grid on each pass. Bound its size independently
        // of the image resolution, including large training images.
        let pass = stepCount / Self.densificationInterval
        let spacing = max(5, max(w, h) / 192)
        let neighbors = [0, -2, 2, -2 * w, 2 * w]
        var sites = [(index: Int, score: Float)]()
        for y in stride(from: 2 + pass % spacing, to: h - 2, by: spacing) {
            for x in stride(from: 2 + (pass / spacing) % spacing, to: w - 2, by: spacing) {
                let p = y * w + x, z = depth[p].x
                guard z.isFinite, z > camera.near * 1.01, depth[p].y > 0.5 else { continue }
                var support = 0
                var delta = SIMD4<Float>.zero
                for offset in neighbors {
                    let hit = depth[p + offset]
                    if hit.y > 0.5 && abs(hit.x - z) <= 0.04 * z { support += 1 }
                    delta += target[p + offset] - rgb[p + offset]
                }
                // Require a coherent mean RGB residual above 0.1 RMS.
                let score = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z
                if support >= 4 && score > 0.75 { sites.append((p, score)) }
            }
        }
        sites.sort { $0.score > $1.score }
        let basis = simd_quatf(simd_float3x3(columns: (camera.right, camera.down, camera.forward))).normalized
        let k = camera.intrinsics
        var result = [Replacement]()
        for (offset, site) in zip(unused.prefix(count), sites) {
            let p = site.index, z = depth[p].x
            let u = (Float(p % w) - k[2]) / k[0], v = (Float(p / w) - k[3]) / k[1]
            let ray = camera.forward + u * camera.right + v * camera.down
            var q = basis, distance = z * 0.995
            var footprint = SIMD2<Float>(2.5 * distance / k[0], 2.5 * distance / k[1])
            func slope(_ stride: Int, _ focal: Float) -> Float? {
                let a = depth[p - stride], b = depth[p + stride]
                guard min(a.y, b.y) > 0.5, max(abs(a.x - z), abs(b.x - z)) <= 0.04 * z else { return nil }
                let left = z / a.x, right = z / b.x
                guard abs(left + right - 2) * focal < 0.5 else { return nil }
                return (right - left) * focal / 4
            }
            if let dx = slope(2, k[0]), let dy = slope(2 * w, k[1]) {
                let normal = simd_normalize(SIMD3(dx, dy, 1 - dx * u - dy * v))
                if normal.z > 0.5 && simd_dot(normal, simd_normalize(SIMD3(u, v, 1))) > 0.5 {
                    q = basis * simd_quatf(from: SIMD3(0, 0, 1), to: normal)
                    distance = z
                    footprint.x = 2.5 * z / k[0] * min(2, simd_length(camera.right - dx * ray))
                    footprint.y = 2.5 * z / k[1] * min(2, simd_length(camera.down - dy * ray))
                }
            }
            let center = camera.origin + distance * ray
            let scaleU = log(footprint.x), scaleV = log(footprint.y)
            guard abs(scaleU) < 39, abs(scaleV) < 39,
                  center.x.isFinite, center.y.isFinite, center.z.isFinite else { continue }
            let color = simd_clamp(target[p], SIMD4<Float>.zero, SIMD4<Float>(repeating: 1))
            let row: [Float] = [center.x, center.y, center.z, scaleU, scaleV,
                                q.real, q.imag.x, q.imag.y, q.imag.z, color.x, color.y, color.z,
                                0, 0, 0, 0, 0, 0, 0, log(6)]
            result.append(Replacement(offset: offset, row: row))
        }
        return result
    }

    private func computeGradients(camera: HexelCamera, target: [SIMD4<Float>], background: SIMD3<Float>,
                                  samplePhase: Int?, densify: Bool = false, splitDetails: Bool = false,
                                  original: TrainingStream.Sample? = nil, smoothLoss: Bool = false)
        throws -> (loss: Float, replacements: [Replacement], splits: Int, displayGain: Float?) {
        try autoreleasepool {
        if let samplePhase, !(0..<4).contains(samplePhase) { throw HexelsError.invalid("Invalid gradient phase") }
        let (ids, offsets, initial) = try inputs(camera:camera,background:background,loss:photometricLoss)
        guard target.count == camera.width*camera.height,
              target.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw HexelsError.invalid("Target must contain one finite RGBA float per pixel")
        }
        var uniforms = initial
        let image = try trainingWorkspace?.image ?? output(camera: camera)
        let targetBuffer = try trainingWorkspace?.target ?? output(camera: camera)
        let forward = try encodeCommand { encode($0,pipeline:renderPipeline,ids:ids,offsets:offsets,uniforms:&uniforms,output:image) }
        let pixelGradient: MTLBuffer
        if let imageLoss {
            pixelGradient = try trainingWorkspace?.gradient ?? output(camera: camera)
            let workspace = try trainingWorkspace?.moments ?? imageLoss.workspace(device: device, pixelCount: target.count)
            trainingWorkspace = TrainingWorkspace(pixelCount: target.count, image: image, target: targetBuffer,
                                                  gradient: pixelGradient, moments: workspace)
            peakAllocatedGPUBytes = max(peakAllocatedGPUBytes,device.currentAllocatedSize)
        } else {
            pixelGradient = targetBuffer
        }
        let backward = try encodeCommand { encoder in
            if let imageLoss, let trainingWorkspace {
                imageLoss.encode(encoder: encoder, prediction: image, target: targetBuffer, width: camera.width,
                                 height: camera.height, workspace: trainingWorkspace.moments,
                                 gradient: pixelGradient, smoothLoss: smoothLoss)
                encoder.memoryBarrier(scope: .buffers)
            }
            encode(encoder,pipeline:backwardPipeline,ids:ids,offsets:offsets,uniforms:&uniforms,output:image,
                   target:pixelGradient,imageGradientProvided:imageLoss != nil,samplePhase:samplePhase)
        }
        // These commands share tracked buffers on one queue. Submit them in order
        // and wait once before examining the gradients on the host.
        forward.commit()
        // Neither buffer is read by the render pass. Stage these writes while
        // it runs, before submitting the first command that depends on them.
        target.withUnsafeBytes { bytes in
            targetBuffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        memset(gradientBuffer.contents(),0,gradientBuffer.length)
        backward.commit()
        backward.waitUntilCompleted()
        lastForwardGPUSeconds = try completedGPUSeconds(forward)
        lastBackwardGPUSeconds = try completedGPUSeconds(backward)
        peakAllocatedGPUBytes = max(peakAllocatedGPUBytes,device.currentAllocatedSize)
        var sum: Double = 0
        if imageLoss != nil {
            let values = pixelGradient.contents().assumingMemoryBound(to:SIMD4<Float>.self)
            for i in target.indices { sum += Double(values[i].w) }
        } else {
            let values = image.contents().assumingMemoryBound(to:SIMD4<Float>.self)
            for i in target.indices {
                let delta = values[i] - target[i]
                sum += Double(delta.x*delta.x + delta.y*delta.y + delta.z*delta.z)
            }
        }
        let loss = Float(sum/Double(target.count*3))
        guard loss.isFinite, gradientsAreFinite() else {
            throw HexelsError.gpu("Nonfinite render loss or gradients; update was not applied")
        }
        // Estimate brightness from the full-frame training render already
        // available on the CPU. Patches cannot stand in for the whole camera.
        let displayGain = original.flatMap { sample in
            TrainingExposure.fittedGain(prediction: UnsafeBufferPointer(
                start: image.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: target.count),
                target: sample.pixels, width: camera.width, height: camera.height)
        }
        var additions = [Replacement]()
        // Allow an initial fit and respect frozen parameters. A scheduled
        // split takes priority over ordinary depth-based recycling.
        let refinement = stepCount - 2_000
        if splitDetails, refinement >= 0, refinement % Self.splitInterval == 0, learningRates.allSatisfy({ $0 > 0 }) {
            additions = try detailSplits(camera: camera, target: target, image: image, scratch: targetBuffer,
                                         ids: ids, offsets: offsets, uniforms: &uniforms,
                                         phase: (refinement / Self.splitInterval) % 4)
            return (loss, additions, additions.count / 2, displayGain)
        } else if densify, (220..<15_000).contains(stepCount), stepCount % Self.densificationInterval == 0,
                  learningRates.allSatisfy({ $0 > 0 }) {
            additions = try replacements(camera: camera, target: target, image: image, scratch: targetBuffer,
                                         ids: ids, offsets: offsets, uniforms: &uniforms)
        }
        return (loss, additions, 0, displayGain)
        }
    }

    /// Adaptive replacement is opt-in and uses only this step's training image.
    /// Its schedule is tied to the absolute optimizer step across checkpoint restores.
    /// Detail splits start at step 2,000. Pass the same rate scale on resume
    /// to continue refinement without changing the checkpoint's base rates.
    @discardableResult public func step(camera: HexelCamera, target: [SIMD4<Float>], background: SIMD3<Float>,
                                        sampledBackward: Bool = false, densify: Bool = false,
                                        splitDetails: Bool = false, rateScale: Float = 1,
                                        original: TrainingStream.Sample? = nil, smoothLoss: Bool = false) throws -> Float {
        try autoreleasepool {
        if let original {
            guard (0..<2048).contains(original.frameIndex), original.camera.width == camera.width,
                  original.camera.height == camera.height, original.camera.cameraToWorld == camera.cameraToWorld,
                  original.camera.intrinsics == camera.intrinsics, original.pixels.count == target.count else {
                throw HexelsError.invalid("Mismatched exposure sample")
            }
        }
        guard rateScale > 0, rateScale <= 1 else { throw HexelsError.invalid("Invalid refinement rate scale") }
        let update = try computeGradients(camera: camera, target: target, background: background,
                                          samplePhase: sampledBackward ? stepCount % 4 : nil, densify: densify,
                                          splitDetails: splitDetails, original: lockedExposure == true ? nil : original,
                                          smoothLoss: smoothLoss)
        guard stepCount < Int(UInt32.max)-1 else { throw HexelsError.invalid("Optimizer step overflow") }
        let next = stepCount+1
        let decays = photometricLoss == .publishedV1 ? [15_000, 20_000, 25_000].filter { next >= $0 }.count : 0
        var uniforms = AdamUniforms(parameterCount:UInt32(parameterCount),step:UInt32(next),beta1:0.9,beta2:0.999,
            epsilon:1e-8,beta1Power:pow(0.9,Float(next)),beta2Power:pow(0.999,Float(next)),rateMultiplier:rateScale / Float(1 << decays))
        parametersValidated = false
        try run { encoder in
            encoder.setComputePipelineState(adamPipeline)
            for (index,buffer) in [parameterBuffer,gradientBuffer,momentBuffer,varianceBuffer].enumerated() { encoder.setBuffer(buffer,offset:0,index:index) }
            encoder.setBytes(&uniforms,length:MemoryLayout<AdamUniforms>.stride,index:4)
            encoder.setBuffer(rateBuffer,offset:0,index:5)
            encoder.dispatchThreads(MTLSize(width:parameterCount,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:min(256,adamPipeline.maxTotalThreadsPerThreadgroup),height:1,depth:1))
        }
        // Install the new row only after Adam consumes the old row's gradient.
        for replacement in update.replacements {
            let offset = replacement.offset * MemoryLayout<Float>.stride
            replacement.row.withUnsafeBytes { row in
                parameterBuffer.contents().advanced(by: offset).copyMemory(from: row.baseAddress!, byteCount: row.count)
                memset(momentBuffer.contents().advanced(by: offset), 0, row.count)
                memset(varianceBuffer.contents().advanced(by: offset), 0, row.count)
            }
        }
        if let index = original?.frameIndex, let gain = update.displayGain, (0.25...4).contains(gain) {
            if index >= displayGainTicks.count {
                displayGainTicks.append(contentsOf: repeatElement(0, count: index + 1 - displayGainTicks.count))
            }
            displayGainTicks[index] = UInt16((10_000 * gain).rounded())
        }
        lastSplitCount = update.splits
        lastDensifiedCount = update.replacements.count - update.splits
        viewColors = nil
        stepCount = next
        try SceneBundle.validateParameters(parameterValues)
        parametersValidated = true
        return update.loss
        }
    }

    /// Atomic binary checkpoint: optimizer moments and update count resume exactly.
    public func saveCheckpoint(to url: URL) throws {
        // Make room for the contiguous copy of parameter and moment buffers.
        releaseTrainingWorkspace()
        guard (checkpointContext?.utf8.count ?? 0) <= 1024 else { throw HexelsError.invalid("Checkpoint context is too large") }
        // Version 2 appends three half4 rows per Hexel after the three
        // unchanged V1 parameter and Adam arrays. Older fits stay version 1.
        let header = CheckpointHeader(schemaVersion: hasViewColors ? 2 : 1, parameterCount: parameterCount, step: stepCount,
            learningRates:configuration.learningRates,context:checkpointContext,
            visibility:configuration.visibility == .conservative ? nil : configuration.visibility,
            photometricLoss:photometricLoss == .meanSquaredError ? nil : photometricLoss,
            exposureGains:exposureGains.isEmpty ? nil : exposureGains,
            displayGainTicks: displayGainTicks.isEmpty ? nil : displayGainTicks, lockedExposure: lockedExposure)
        let metadata = try JSONEncoder().encode(header)
        guard metadata.count <= 65536 else { throw HexelsError.invalid("Checkpoint header is too large") }
        // A long fit can write dozens of checkpoints in one task. Drain the
        // Foundation write objects here, before admitting the next frame.
        try autoreleasepool {
            var length = UInt32(metadata.count).littleEndian
            let bytes = parameterCount * MemoryLayout<Float>.stride
            var data = Data(capacity: 4 + metadata.count + 3 * bytes + (viewColors?.length ?? 0))
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(metadata)
            for buffer in [parameterBuffer, momentBuffer, varianceBuffer] {
                data.append(buffer.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
            }
            if let viewColors {
                data.append(viewColors.contents().assumingMemoryBound(to: UInt8.self), count: viewColors.length)
            }
            try data.write(to: url, options: .atomic)
        }
    }

    public static func loadCheckpoint(from url: URL, configuration: TrainingConfiguration = TrainingConfiguration()) throws -> MetalHexelTrainer {
        try SceneBundle.checkFileSize(url,maximum:configuration.maxWorkingSetBytes)
        let data = try Data(contentsOf:url,options:.mappedIfSafe)
        guard data.count >= 4, data.count <= configuration.maxWorkingSetBytes else { throw HexelsError.invalid("Invalid checkpoint size") }
        let headerLength = data.withUnsafeBytes { Int(UInt32(littleEndian:$0.loadUnaligned(as:UInt32.self))) }
        guard headerLength > 0, headerLength <= 65536, data.count >= 4+headerLength else { throw HexelsError.invalid("Invalid checkpoint header") }
        let header = try JSONDecoder().decode(CheckpointHeader.self,from:data.subdata(in:4..<4+headerLength))
        let display = header.displayGainTicks ?? []
        guard display.count <= 2048, display.allSatisfy({ $0 == 0 || (2500...40000).contains($0) }) else {
            throw HexelsError.invalid("Invalid display exposure in checkpoint")
        }
        let gains = header.exposureGains ?? [:]
        guard gains.allSatisfy({ (0..<2048).contains($0.key) && (0.76...1.3).contains($0.value) }) else {
            throw HexelsError.invalid("Invalid checkpoint exposure gains")
        }
        guard (1...2).contains(header.schemaVersion), (1...20_000_000).contains(header.parameterCount),
              header.parameterCount % 20 == 0, header.step >= 0, header.step < Int(UInt32.max)-1 else {
            throw HexelsError.invalid("Invalid checkpoint state")
        }
        let colorBytes = header.schemaVersion == 2 ? header.parameterCount / 20 * 24 : 0
        guard data.count == 4 + headerLength + header.parameterCount * 12 + colorBytes else {
            throw HexelsError.invalid("Incorrect checkpoint size")
        }
        guard header.parameterCount * 48 + 2 * colorBytes < configuration.maxWorkingSetBytes else {
            throw HexelsError.resourceLimit("Checkpoint restore staging exceeds memory admission limit")
        }
        let offset = 4+headerLength
        func array(_ index:Int) -> [Float] {
            (0..<header.parameterCount).map { j in
                data.withUnsafeBytes { Float(bitPattern:UInt32(littleEndian:$0.loadUnaligned(fromByteOffset:offset+(index*header.parameterCount+j)*4,as:UInt32.self))) }
            }
        }
        var resumed = configuration; resumed.learningRates = header.learningRates
        resumed.visibility = header.visibility ?? .conservative
        resumed.photometricLoss = header.photometricLoss ?? .meanSquaredError
        let result = try MetalHexelTrainer(parameters:array(0),configuration:resumed)
        let m = array(1), v = array(2)
        guard m.allSatisfy(\.isFinite), v.allSatisfy({ $0.isFinite && $0 >= 0 }) else { throw HexelsError.invalid("Invalid Adam checkpoint moments") }
        m.withUnsafeBytes { result.momentBuffer.contents().copyMemory(from:$0.baseAddress!,byteCount:$0.count) }
        v.withUnsafeBytes { result.varianceBuffer.contents().copyMemory(from:$0.baseAddress!,byteCount:$0.count) }
        result.stepCount = header.step
        result.checkpointContext = header.context
        result.exposureGains = gains
        result.displayGainTicks = display
        result.lockedExposure = header.lockedExposure
        if colorBytes > 0 {
            let rows = data.withUnsafeBytes { raw in
                stride(from: data.count - colorBytes, to: data.count, by: 8).map {
                    raw.loadUnaligned(fromByteOffset: $0, as: SIMD4<Float16>.self)
                }
            }
            try result.installViewColors(rows)
        }
        return result
    }
}
