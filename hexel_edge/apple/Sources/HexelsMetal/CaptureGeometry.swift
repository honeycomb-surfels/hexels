import Foundation
import simd

/// Unrotated, tightly packed, encoded-sRGB RGBA8 camera pixels.
public struct CaptureColorImage: Sendable {
    public let width: Int
    public let height: Int
    public let rgba: [UInt8]

    public init(width: Int, height: Int, rgba: [UInt8]) throws {
        guard width > 0, height > 0, width <= 4096, height <= 4096,
              rgba.count == width * height * 4 else {
            throw HexelsError.invalid("Capture RGB must be tightly packed RGBA8, at most 4096 pixels per side")
        }
        self.width = width; self.height = height; self.rgba = rgba
    }

    func color(at pixel: SIMD2<Float>) -> SIMD3<Float>? {
        guard pixel.x.isFinite, pixel.y.isFinite,
              pixel.x >= -0.5, pixel.y >= -0.5,
              pixel.x <= Float(width) - 0.5, pixel.y <= Float(height) - 0.5 else { return nil }
        let x = max(0, min(Float(width - 1), pixel.x)), y = max(0, min(Float(height - 1), pixel.y))
        let x0 = Int(floor(x)), y0 = Int(floor(y)), x1 = min(width - 1, x0 + 1), y1 = min(height - 1, y0 + 1)
        let tx = x - Float(x0), ty = y - Float(y0)
        func value(_ xx: Int, _ yy: Int) -> SIMD3<Float> {
            let j = (yy * width + xx) * 4
            return SIMD3(Float(rgba[j]), Float(rgba[j+1]), Float(rgba[j+2])) / 255
        }
        return (1 - ty) * ((1 - tx) * value(x0, y0) + tx * value(x1, y0))
            + ty * ((1 - tx) * value(x0, y1) + tx * value(x1, y1))
    }
}

/// Registered axial camera-Z depth in meters, with optional ARKit 0/1/2 confidence.
/// Zero, negative, or nonfinite depth pixels are missing observations, not geometry.
public struct CaptureDepthMap: Sendable {
    public let width: Int
    public let height: Int
    public let meters: [Float]
    public let confidence: [UInt8]?

    public init(width: Int, height: Int, meters: [Float], confidence: [UInt8]? = nil) throws {
        guard width > 0, height > 0, width <= 2048, height <= 2048,
              meters.count == width * height,
              confidence == nil || (confidence!.count == meters.count && confidence!.allSatisfy({ $0 <= 2 })) else {
            throw HexelsError.invalid("Capture depth/confidence dimensions or confidence codes differ")
        }
        self.width = width; self.height = height; self.meters = meters; self.confidence = confidence
    }

    /// Missing or low-confidence returns leave the decision to stereo. A
    /// measured foreground surface vetoes a match behind it, and vice versa.
    func contradicts(_ position: SIMD3<Float>, camera: HexelCamera) -> Bool {
        let p = camera.cameraPoint(position)
        guard p.z >= camera.near else { return true }
        let k = camera.intrinsics
        let x = (k[0] * p.x / p.z + k[2] + 0.5) * Float(width) / Float(camera.width)
        let y = (k[1] * p.y / p.z + k[3] + 0.5) * Float(height) / Float(camera.height)
        guard x >= 0, y >= 0, x < Float(width), y < Float(height) else { return true }
        let i = Int(y) * width + Int(x), z = meters[i]
        guard (0.2...8).contains(z), confidence?[i] != 0 else { return false }
        return abs(p.z - z) > max(0.035, 0.035 * z)
    }
}

public struct CaptureView: Sendable {
    public let camera: HexelCamera
    public let color: CaptureColorImage
    public init(camera: HexelCamera, color: CaptureColorImage) throws {
        try camera.validate()
        guard camera.width == color.width, camera.height == color.height else {
            throw HexelsError.invalid("Capture RGB and calibrated camera dimensions differ")
        }
        self.camera = camera; self.color = color
    }
}

/// A single observed world-space surface sample; RGB remains encoded sRGB.
public struct CaptureSample: Sendable {
    public let position: SIMD3<Float>
    public let normal: SIMD3<Float>
    public let color: SIMD3<Float>
    public let radius: Float
    public init(position: SIMD3<Float>, normal: SIMD3<Float>, color: SIMD3<Float>, radius: Float) {
        self.position = position; self.normal = normal; self.color = color; self.radius = radius
    }
}

/// A rigid pose relative to a calibrated path camera. Right, down and forward
/// are positive X, Y and Z. Keep the same offset when changing path position.
public struct CaptureCameraOffset: Codable, Sendable, Equatable {
    private var translation = SIMD3<Double>.zero
    private var rotation = SIMD4<Double>(0, 0, 0, 1)
    // Vector from the eye to the selected point, expressed in the current
    // viewing axes. Keeping this vector fixed during orbit also fixes its pixel.
    private var pivot: SIMD3<Double>?
    private var focusNear: Float = 0
    public private(set) var zoom: Float = 1

    public init() {}

    public var hasFocus: Bool { pivot != nil }
    public var focusDepth: Float { Float(pivot?.z ?? 0) }

    /// Check values decoded from a saved or imported view before applying it.
    public var isValid: Bool {
        func bounded(_ v: SIMD3<Double>) -> Bool {
            abs(v.x) <= 1_000_000 && abs(v.y) <= 1_000_000 && abs(v.z) <= 1_000_000
        }
        guard bounded(translation), abs(simd_length_squared(rotation) - 1) < 1e-8,
              (0.5...5).contains(zoom) else { return false }
        guard let pivot else { return focusNear == 0 }
        return bounded(pivot) && focusNear > 0 && pivot.z > Double(focusNear)
    }

    private var orientation: simd_quatd { simd_quatd(vector: rotation).normalized }
    private static var invalid: HexelsError { .invalid("Invalid camera movement or focus point.") }

    public func camera(from base: HexelCamera) throws -> HexelCamera {
        try base.validate()
        guard isValid else { throw Self.invalid }
        let basis = simd_double3x3(columns: (SIMD3(base.right), SIMD3(base.down), SIMD3(base.forward)))
        let axes = basis * simd_double3x3(orientation)
        let origin = SIMD3<Double>(base.origin) + basis * translation
        let pose = simd_float4x4(columns: (SIMD4(SIMD3<Float>(axes[0]), 0), SIMD4(SIMD3<Float>(axes[1]), 0),
                                          SIMD4(SIMD3<Float>(axes[2]), 0), SIMD4(SIMD3<Float>(origin), 1)))
        let k = base.intrinsics
        let result = HexelCamera(width: base.width, height: base.height,
                                 intrinsics: [k[0] * zoom, k[1] * zoom, k[2], k[3]],
                                 cameraToWorld: CaptureGeometry.rowMajor(pose), near: base.near)
        try result.validate()
        return result
    }

    /// UV spans the displayed image from top left to bottom right. Depth is
    /// camera Z in scene units. Pass the same unmodified base as camera(from:).
    public mutating func focus(at uv: SIMD2<Float>, depth: Float, from base: HexelCamera) throws {
        guard (0...1).contains(uv.x), (0...1).contains(uv.y), depth.isFinite, depth > base.near else {
            throw Self.invalid
        }
        let k = try camera(from: base).intrinsics
        let x = (Double(uv.x) * Double(base.width) - 0.5 - Double(k[2])) / Double(k[0])
        let y = (Double(uv.y) * Double(base.height) - 0.5 - Double(k[3])) / Double(k[1])
        var next = self
        next.pivot = SIMD3(x, y, 1) * Double(depth)
        next.focusNear = base.near
        try commit(next)
    }

    public mutating func setZoom(_ factor: Float) throws {
        guard (0.5...5).contains(factor) else { throw Self.invalid }
        zoom = factor
    }

    public mutating func pan(right: Float, down: Float) throws {
        try move(SIMD3(Double(right), Double(down), 0))
    }

    public mutating func dolly(forward: Float) throws {
        try move(SIMD3(0, 0, Double(forward)))
    }

    /// Angles are in radians. A positive yaw looks right and a positive pitch
    /// looks up. With no selected point the eye stays in place.
    public mutating func orbit(yaw: Float, pitch: Float) throws {
        try turn(yaw: yaw, pitch: pitch, roll: 0, orbit: true)
    }

    public mutating func look(yaw: Float, pitch: Float, roll: Float = 0) throws {
        try turn(yaw: yaw, pitch: pitch, roll: roll, orbit: false)
    }

    private mutating func move(_ delta: SIMD3<Double>) throws {
        guard isValid else { throw Self.invalid }
        var next = self
        next.translation += orientation.act(delta)
        if let pivot { next.pivot = pivot - delta }
        try commit(next)
    }

    private mutating func turn(yaw: Float, pitch: Float, roll: Float, orbit: Bool) throws {
        guard isValid, yaw.isFinite, pitch.isFinite, roll.isFinite else { throw Self.invalid }
        let delta = simd_quatd(angle: Double(yaw), axis: [0, 1, 0])
            * simd_quatd(angle: Double(pitch), axis: [1, 0, 0])
            * simd_quatd(angle: Double(roll), axis: [0, 0, 1])
        var next = self
        next.rotation = (orientation * delta).normalized.vector
        if let pivot {
            if orbit {
                next.translation += orientation.act(pivot) - next.orientation.act(pivot)
            } else {
                next.pivot = delta.inverse.act(pivot)
            }
        }
        try commit(next)
    }

    private mutating func commit(_ next: Self) throws {
        var candidate = next
        if let pivot = candidate.pivot, pivot.z <= Double(candidate.focusNear) {
            candidate.pivot = nil
            candidate.focusNear = 0
        }
        guard candidate.isValid else { throw Self.invalid }
        self = candidate
    }
}

public enum CaptureGeometry {
    /// A repeatable sequence of full epochs. Neighboring captures are often
    /// near duplicates, so vary their order without skipping rare viewpoints.
    public static func trainingOrder(_ indices: [Int]) throws -> [UInt32] {
        guard (1...2048).contains(indices.count), indices.allSatisfy({ (0..<2048).contains($0) }),
              Set(indices).count == indices.count else {
            throw HexelsError.invalid("Expected unique training frame indices")
        }
        let frames = indices.map(UInt32.init)
        var state: UInt64 = 4727
        var order: [UInt32] = []
        order.reserveCapacity(128 * frames.count)
        for _ in 0..<128 {
            var epoch = frames
            for j in stride(from: frames.count - 1, through: 1, by: -1) {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                epoch.swapAt(j, Int(state >> 32) % (j + 1))
            }
            order.append(contentsOf: epoch)
        }
        return order
    }

    /// ARKit camera axes are right/up/back; CV axes are right/down/forward.
    /// Postmultiply the raw ARCamera transform by diag(1,-1,-1,1).
    public static func cvCameraToWorld(arCameraToWorld m: simd_float4x4) -> simd_float4x4 {
        simd_float4x4(columns: (m.columns.0, -m.columns.1, -m.columns.2, m.columns.3))
    }

    public static func rowMajor(_ matrix: simd_float4x4) -> [Float] {
        (0..<4).flatMap { row in (0..<4).map { column in matrix[column][row] } }
    }

    /// Integer pixel centers with half-pixel resize alignment; use actual rounded sizes.
    public static func resizedIntrinsics(_ k: SIMD4<Float>, from old: SIMD2<Int>, to new: SIMD2<Int>) throws -> SIMD4<Float> {
        guard old.x > 0, old.y > 0, new.x > 0, new.y > 0,
              old.x <= 8192, old.y <= 8192, new.x <= 8192, new.y <= 8192,
              k.x > 0, k.y > 0, [k.x,k.y,k.z,k.w].allSatisfy(\.isFinite) else {
            throw HexelsError.invalid("Invalid capture intrinsic resize")
        }
        let sx = Float(new.x) / Float(old.x), sy = Float(new.y) / Float(old.y)
        return SIMD4(k.x * sx, k.y * sy, (k.z + 0.5) * sx - 0.5, (k.w + 0.5) * sy - 0.5)
    }

    /// A novel camera in the same world frame: linear translation/K/near and
    /// shortest-arc quaternion rotation. A generated camera has no ground-truth image.
    public static func interpolatedCamera(_ a: HexelCamera, _ b: HexelCamera,
                                          fraction t: Float = 0.5) throws -> HexelCamera {
        try a.validate(); try b.validate()
        guard a.width == b.width, a.height == b.height, t.isFinite, t >= 0, t <= 1 else {
            throw HexelsError.invalid("Camera interpolation requires equal image dimensions and a fraction in [0,1]")
        }
        if t == 0 { return a }
        if t == 1 { return b }
        let qa = simd_quatf(simd_float3x3(columns:(a.right,a.down,a.forward))).normalized
        var qb = simd_quatf(simd_float3x3(columns:(b.right,b.down,b.forward))).normalized
        if simd_dot(qa.vector,qb.vector) < 0 { qb = simd_quatf(vector:-qb.vector) }
        let rotation = simd_float3x3(simd_slerp(qa,qb,t).normalized)
        let origin = (1-t)*a.origin+t*b.origin
        let matrix = simd_float4x4(columns:(SIMD4(rotation.columns.0,0),SIMD4(rotation.columns.1,0),
            SIMD4(rotation.columns.2,0),SIMD4(origin,1)))
        let intrinsics = zip(a.intrinsics,b.intrinsics).map { (1-t)*$0.0+t*$0.1 }
        let result = HexelCamera(width:a.width,height:a.height,intrinsics:intrinsics,
            cameraToWorld:rowMajor(matrix),near:(1-t)*a.near+t*b.near)
        try result.validate()
        return result
    }

    /// Prefer a midpoint supported by many nearby, similarly directed training
    /// cameras. A long step or a sudden turn makes interpolation less reliable.
    public static func inspectionStart(_ cameras: [HexelCamera]) throws -> Float {
        guard (2...2048).contains(cameras.count) else {
            throw HexelsError.invalid("Inspection requires 2 to 2048 training cameras")
        }
        for camera in cameras { try camera.validate() }
        let center = cameras.reduce(SIMD3<Float>.zero) { $0 + $1.origin } / Float(cameras.count)
        let radius = max(0.01, cameras.map { simd_distance($0.origin, center) }.sorted()[cameras.count / 2])
        var best = -Float.infinity, position: Float = 0.5
        for i in 0..<(cameras.count - 1) {
            let left = cameras[i], right = cameras[i+1]
            let origin = 0.5 * (left.origin + right.origin)
            let axis = left.forward + right.forward
            guard simd_length_squared(axis) > 1e-6 else { continue }
            let direction = simd_normalize(axis)
            var support: Float = 0
            for camera in cameras {
                let distance = simd_distance(camera.origin, origin) / radius
                let angle = 1 - simd_dot(camera.forward, direction)
                support += exp(-2 * distance - 6 * angle)
            }
            let stride = simd_distance(left.origin, right.origin) / radius
            let score = support / (1 + stride + simd_distance(left.forward, right.forward))
            if score > best { best = score; position = Float(i) + 0.5 }
        }
        return position
    }

    /// Orbit around a point on the optical axis. Zoom changes the focal length
    /// while leaving the calibrated principal point and pose intact.
    public static func orbitCamera(_ camera: HexelCamera, yaw: Float, pitch: Float,
                                   distance: Float, zoom: Float) throws -> HexelCamera {
        try camera.validate()
        guard yaw.isFinite, pitch.isFinite, distance.isFinite, distance >= 0,
              (0.5...5).contains(zoom) else { throw HexelsError.invalid("Invalid inspection camera") }
        let heading = simd_quatf(angle: yaw, axis: camera.down)
        let right = heading.act(camera.right)
        let turn = simd_quatf(angle: pitch, axis: right) * heading
        let forward = turn.act(camera.forward)
        let origin = camera.origin + distance * (camera.forward - forward)
        let matrix = simd_float4x4(columns: (SIMD4(right, 0), SIMD4(turn.act(camera.down), 0),
                                            SIMD4(forward, 0), SIMD4(origin, 1)))
        let k = camera.intrinsics
        let view = HexelCamera(width: camera.width, height: camera.height,
                               intrinsics: [k[0] * zoom, k[1] * zoom, k[2], k[3]],
                               cameraToWorld: rowMajor(matrix), near: camera.near)
        try view.validate()
        return view
    }

    /// Axial depth unprojection. Image orientation must match the raw camera pose/K.
    /// Normals use adjacent valid depths, with a camera-facing prior at holes/edges.
    public static func depthSamples(depth: CaptureDepthMap, view: CaptureView, stride: Int = 4,
                                    minConfidence: UInt8 = 1, maxSamples: Int = 20_000,
                                    depthRange: ClosedRange<Float> = 0.2...8) throws -> [CaptureSample] {
        guard depthRange.lowerBound > 0, depthRange.upperBound <= 100,
              stride > 0, stride <= 2048, minConfidence <= 2, maxSamples > 0, maxSamples <= 50_000 else {
            throw HexelsError.invalid("Invalid capture depth sampling budget")
        }
        let k = try resizedIntrinsics(SIMD4(view.camera.intrinsics[0], view.camera.intrinsics[1], view.camera.intrinsics[2], view.camera.intrinsics[3]),
            from: SIMD2(view.camera.width, view.camera.height), to: SIMD2(depth.width, depth.height))
        var sampling = stride
        while ((depth.width + sampling - 1) / sampling) * ((depth.height + sampling - 1) / sampling) > maxSamples { sampling += 1 }
        func point(_ x: Int, _ y: Int) -> SIMD3<Float>? {
            let j = y * depth.width + x, z = depth.meters[j]
            guard z.isFinite, z >= view.camera.near, depthRange.contains(z),
                  depth.confidence == nil || depth.confidence![j] >= minConfidence else { return nil }
            return SIMD3((Float(x) - k.z) * z / k.x, (Float(y) - k.w) * z / k.y, z)
        }
        let camera = view.camera
        func world(_ local: SIMD3<Float>) -> SIMD3<Float> {
            camera.origin + local.x * camera.right + local.y * camera.down + local.z * camera.forward
        }
        var result: [CaptureSample] = []
        result.reserveCapacity(min(maxSamples, depth.meters.count))
        for y in Swift.stride(from: 0, to: depth.height, by: sampling) {
            for x in Swift.stride(from: 0, to: depth.width, by: sampling) {
                guard let p = point(x, y) else { continue }
                let position = world(p), direction = camera.origin-position
                guard [position.x,position.y,position.z].allSatisfy(\.isFinite),
                      simd_length_squared(direction).isFinite, simd_length_squared(direction) > 1e-8 else { continue }
                let towardCamera = simd_normalize(direction)
                var normal = towardCamera
                let x0 = max(0, x-1), x1 = min(depth.width-1, x+1)
                let y0 = max(0, y-1), y1 = min(depth.height-1, y+1)
                if x0 != x1, y0 != y1, let l = point(x0,y), let r = point(x1,y),
                   let t = point(x,y0), let b = point(x,y1),
                   [l.z,r.z,t.z,b.z].allSatisfy({ abs($0-p.z) <= max(0.03, p.z*0.03) }) {
                    let cross = simd_cross(world(r)-world(l), world(b)-world(t))
                    if simd_length_squared(cross) > 1e-14 {
                        normal = simd_normalize(cross)
                        if simd_dot(normal,towardCamera) < 0 { normal = -normal }
                    }
                }
                let pixel = SIMD2((Float(x)+0.5)*Float(camera.width)/Float(depth.width)-0.5,
                                  (Float(y)+0.5)*Float(camera.height)/Float(depth.height)-0.5)
                guard let rgb = view.color.color(at: pixel) else { continue }
                let radius = max(0.001, min(0.15, 0.65*p.z*Float(sampling)/min(k.x,k.y)))
                result.append(CaptureSample(position: position, normal: normal, color: rgb, radius: radius))
            }
        }
        return result
    }

    /// Observed AR feature points only; normals are camera-facing priors, not measured surfaces.
    public static func sparseSamples(worldPoints: [SIMD3<Float>], view: CaptureView,
                                     maxSamples: Int = 20_000) throws -> [CaptureSample] {
        guard maxSamples > 0, maxSamples <= 50_000, worldPoints.count <= 1_000_000 else {
            throw HexelsError.resourceLimit("Capture sparse point budget exceeded")
        }
        let camera = view.camera, k = camera.intrinsics
        var result: [CaptureSample] = []
        result.reserveCapacity(min(maxSamples, worldPoints.count))
        let step = max(1, (worldPoints.count + maxSamples - 1)/maxSamples)
        for index in Swift.stride(from: 0, to: worldPoints.count, by: step) {
            let position = worldPoints[index]
            guard [position.x,position.y,position.z].allSatisfy(\.isFinite) else { continue }
            let p = camera.cameraPoint(position)
            guard p.z >= max(0.2,camera.near), p.z <= 8 else { continue }
            let pixel = SIMD2(k[0]*p.x/p.z+k[2], k[1]*p.y/p.z+k[3])
            guard let rgb = view.color.color(at: pixel) else { continue }
            result.append(CaptureSample(position:position, normal:simd_normalize(camera.origin-position), color:rgb,
                radius:max(0.003,min(0.1,6*p.z/min(k[0],k[1])))))
        }
        return result
    }
}

/// Bounded deterministic voxel aggregation. Call add only with training observations.
/// Depth measurements and sparse camera-facing priors must be recorded separately in provenance.
public struct CaptureSeedAccumulator: Sendable {
    private struct Key: Hashable, Sendable { let x,y,z: Int32 }
    private struct Cell: Sendable {
        var position, normal, color: SIMD3<Float>
        var radius: Float
        var count: Int
    }
    public let voxelSize: Float
    public let maxCells: Int
    public private(set) var acceptedSamples = 0
    public private(set) var droppedSamples = 0
    public var cellCount: Int { cells.count }
    private var cells: [Cell] = []
    private var lookup: [Key:Int] = [:]

    public init(voxelSize: Float = 0.01, maxCells: Int = 20_000) throws {
        guard voxelSize.isFinite, voxelSize >= 0.001, voxelSize <= 0.5, maxCells > 0, maxCells <= 150_000 else {
            throw HexelsError.invalid("Capture voxel size/cell budget is invalid")
        }
        self.voxelSize = voxelSize; self.maxCells = maxCells
    }

    /// A running ceiling reserves capacity for later views, while repeated
    /// observations can still improve existing cells at the ceiling.
    public mutating func add(_ samples: [CaptureSample], fillingGapsOnly: Bool = false,
                             cellLimit: Int? = nil) throws {
        guard samples.count <= 50_000 else { throw HexelsError.resourceLimit("Capture sample batch exceeds 50K") }
        let limit = min(maxCells, cellLimit ?? maxCells)
        for sample in samples {
            let p = sample.position, n = sample.normal, c = sample.color
            guard [p.x,p.y,p.z,n.x,n.y,n.z,c.x,c.y,c.z,sample.radius].allSatisfy(\.isFinite),
                  simd_reduce_max(abs(p)) <= 10_000, simd_length(n).isFinite, simd_length(n) > 1e-6,
                  simd_reduce_min(c) >= 0, simd_reduce_max(c) <= 1,
                  sample.radius > 0, sample.radius <= 1 else {
                throw HexelsError.invalid("Capture sample contains invalid world geometry, color, or radius")
            }
            let key = Key(x:Int32(floor(p.x/voxelSize)), y:Int32(floor(p.y/voxelSize)), z:Int32(floor(p.z/voxelSize)))
            let unit = simd_normalize(n)
            if let index = lookup[key] {
                guard !fillingGapsOnly, cells[index].count < 4096 else { droppedSamples += 1; continue }
                cells[index].position += p; cells[index].color += c; cells[index].radius += sample.radius
                cells[index].normal += simd_dot(cells[index].normal,unit) < 0 ? -unit : unit
                cells[index].count += 1; acceptedSamples += 1
            } else if cells.count < limit {
                lookup[key] = cells.count
                cells.append(Cell(position:p,normal:unit,color:c,radius:sample.radius,count:1))
                acceptedSamples += 1
            } else { droppedSamples += 1 }
        }
    }

    /// Contiguous finite V1 Float32 rows: position/log-scales/WXYZ/RGB/gradU/gradV/logit-opacity/log-softness.
    public func parameters(wideSceneCenter: SIMD3<Float>? = nil) throws -> [Float] {
        guard !cells.isEmpty else { throw HexelsError.invalid("Capture has no valid observed training seeds") }
        var output: [Float] = []; output.reserveCapacity(cells.count*20)
        for cell in cells {
            let count = Float(cell.count), p = cell.position/count, n = simd_normalize(cell.normal)
            let reference = abs(n.z) < 0.9 ? SIMD3<Float>(0,0,1) : SIMD3<Float>(0,1,0)
            let u = simd_normalize(simd_cross(reference,n)), v = simd_cross(n,u)
            let q = simd_normalize(simd_quatf(simd_float3x3(columns:(u,v,n))))
            let c = cell.color/count
            // A fixed voxel footprint under-covers distant surfaces in open
            // scenes. Preserve their observed angular extent, within bounds.
            let distance = wideSceneCenter.map { simd_distance(p, $0) } ?? 0
            let maximum = max(voxelSize * 3, min(0.45, 0.015 * distance))
            let scale = max(voxelSize * 0.6, min(maximum, cell.radius / count))
            output += [p.x,p.y,p.z,log(scale),log(scale), q.real,q.imag.x,q.imag.y,q.imag.z,
                       c.x,c.y,c.z, 0,0,0, 0,0,0, 0,log(15)]
        }
        try SceneBundle.validateParameters(output)
        return output
    }
}
