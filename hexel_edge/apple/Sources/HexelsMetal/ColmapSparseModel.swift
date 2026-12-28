import Foundation
import simd

/// The calibrated PINHOLE subset emitted by the local COLMAP sparse mapper.
public struct ColmapSparseModel: Sendable {
    public struct View: Sendable {
        public let imageID: UInt32
        public let name: String
        public let camera: HexelCamera
        public let observations: Int
        fileprivate let featureCount: Int
    }

    public struct Point: Sendable {
        public let position: SIMD3<Float>
        public let color: SIMD3<Float>
        public let reprojectionError: Float
        public let trackLength: Int
        fileprivate let observer: UInt32
    }

    public let views: [View]
    public let points: [Point]

    /// True only if the cameras and their triangulated points were replaced together.
    public let refinedSelfCalibration: Bool

    /// Enable lens refinement only for photos without known calibration. Larger
    /// models and insufficiently constrained adjustments retain the original fit.
    public init(directory: URL, refineSelfCalibration: Bool = false,
                checkResources: () throws -> Void = {}) throws {
        guard directory.isFileURL else { throw HexelsError.invalid("COLMAP model must be a local directory") }
        let intrinsics = try Self.read(directory, file: "cameras.bin", maximumBytes: 128 * 1024) { reader in
            try Self.readCameras(&reader)
        }
        let store = refineSelfCalibration && intrinsics.count == 1 ? TrackStore() : nil
        let views = try Self.read(directory, file: "images.bin", maximumBytes: 96 * 1024 * 1024) { reader in
            try Self.readViews(&reader, intrinsics: intrinsics, store: store)
        }
        let features = Dictionary(uniqueKeysWithValues: views.map { ($0.imageID, $0.featureCount) })
        let points = try Self.read(directory, file: "points3D.bin", maximumBytes: 128 * 1024 * 1024) { reader in
            try Self.readPoints(&reader, featuresByImage: features, store: store)
        }
        guard !points.isEmpty else { throw HexelsError.invalid("COLMAP model contains no finite multi-view points") }
        if let store, store.remaining >= 0,
           let result = try Self.refined(views, points: points, tracks: store.tracks, checkResources: checkResources) {
            self.views = result.views
            self.points = result.points
            refinedSelfCalibration = true
        } else {
            self.views = views
            self.points = points
            refinedSelfCalibration = false
        }
    }

    /// Scratch storage used only while refining a small, single-lens import.
    private final class TrackStore {
        var remaining = 800_000
        var coordinates = [UInt32: [SIMD2<Float>]]()
        var tracks = [[Observation]]()
    }

    private struct Observation {
        let image: UInt32
        let pixel: SIMD2<Float>
    }

    /// A lens correction invalidates the old 3D tracks. Re-intersect their
    /// measured rays with robust reprojection weights in the corrected frame.
    private static func refined(
        _ views: [View], points: [Point], tracks: [[Observation]],
        checkResources: () throws -> Void
    ) throws -> (views: [View], points: [Point])? {
        guard (8...96).contains(views.count), tracks.count == points.count else { return nil }
        let indices = Dictionary(uniqueKeysWithValues: views.enumerated().map { ($0.element.imageID, $0.offset) })
        let input = views.map(\.camera)
        // A track may span the whole scene. Use nearby views to avoid a
        // quadratic number of distant pairs dominating the adjustment.
        let neighbors = input.indices.map { i in
            Set(input.indices.filter { $0 != i }.sorted {
                simd_distance_squared(input[i].origin, input[$0].origin)
                    < simd_distance_squared(input[i].origin, input[$1].origin)
            }.prefix(8))
        }
        var pairs = [PhotoAdjustment.TrackMatch]()
        for (slot, track) in tracks.enumerated() where (2...96).contains(track.count) {
            if slot.isMultiple(of: 1024) {
                try Task.checkCancellation()
                try checkResources()
            }
            for a in track {
                guard let i = indices[a.image] else { return nil }
                for b in track {
                    guard let j = indices[b.image], j > i, neighbors[i].contains(j) else { continue }
                    guard pairs.count < 120_000 else { return nil }
                    pairs.append(.init(i: i, j: j, a: SIMD2(a.pixel), b: SIMD2(b.pixel)))
                }
            }
        }
        guard let cameras = try PhotoAdjustment.refineSharedLens(cameras: input, pairs: pairs,
            checkResources: checkResources) else { return nil }
        let mapped = zip(views, cameras).map { view, camera in
            View(imageID: view.imageID, name: view.name, camera: camera,
                 observations: view.observations, featureCount: view.featureCount)
        }
        typealias V = SIMD3<Double>
        typealias M = simd_double3x3
        let rotations = cameras.map { M(columns: (V($0.right), V($0.down), V($0.forward))) }
        let centers = cameras.map { V($0.origin) }
        let k = cameras[0].intrinsics.map(Double.init)
        let focal = SIMD2(k[0], k[1]), principal = SIMD2(k[2], k[3])
        var output = [Point]()
        for (slot, track) in tracks.enumerated() where (2...96).contains(track.count) {
            if slot.isMultiple(of: 1024) {
                try Task.checkCancellation()
                try checkResources()
            }
            let samples = track.compactMap { observation -> (view: Int, projection: M, pixel: SIMD2<Double>)? in
                guard let i = indices[observation.image] else { return nil }
                let p = SIMD2<Double>(observation.pixel)
                let r = simd_normalize(rotations[i] * V((p - principal) / focal, 1))
                let projection = matrix_identity_double3x3 - M(columns: (r * r.x, r * r.y, r * r.z))
                return (i, projection, p)
            }
            guard samples.count == track.count else { continue }
            var errors = [Double](repeating: 0, count: track.count)
            var point = V.zero
            for _ in 0..<4 {
                var h = M(diagonal: V(repeating: 1e-12)), b = V.zero
                for (index, sample) in samples.enumerated() {
                    let w = 1 / (1 + 0.25 * errors[index] * errors[index])
                    let weighted = sample.projection * w
                    h += weighted
                    b += weighted * centers[sample.view]
                }
                point = h.inverse * b
                for (index, sample) in samples.enumerated() {
                    let v = rotations[sample.view].transpose * (point - centers[sample.view])
                    let uv = SIMD2(v.x, v.y) * focal / v.z + principal
                    errors[index] = v.z > Double(cameras[sample.view].near) ? simd_distance(uv, sample.pixel) : 1e5
                }
            }
            let error = errors.reduce(0, +) / Double(errors.count)
            guard error.isFinite, error <= 2, simd_reduce_max(abs(point)) <= 10_000 else { continue }
            let old = points[slot]
            output.append(Point(position: SIMD3(point), color: old.color, reprojectionError: Float(error),
                                trackLength: old.trackLength, observer: old.observer))
        }
        guard 4 * output.count >= 3 * points.count else { return nil }
        return (mapped, output)
    }

    /// Sparse priors use COLMAP's measured color and a camera from the actual
    /// track. Their normals face that camera and are not stereo measurements.
    public func cameraFacingPriors(maxSamples: Int) throws -> [CaptureSample] {
        guard (1...50_000).contains(maxSamples) else { throw HexelsError.resourceLimit("Invalid SfM prior budget") }
        let cameras = Dictionary(uniqueKeysWithValues: views.map { ($0.imageID, $0.camera) })
        let count = min(maxSamples, points.count)
        var result: [CaptureSample] = []
        result.reserveCapacity(count)
        for slot in 0..<count {
            let point = points[slot * points.count / count]
            guard point.reprojectionError <= 2, simd_reduce_max(abs(point.position)) <= 10_000,
                  let camera = cameras[point.observer] else { continue }
            let z = camera.cameraPoint(point.position).z
            guard z.isFinite, z >= camera.near else { continue }
            let radius = max(0.003, min(0.45, 6 * z / min(camera.intrinsics[0], camera.intrinsics[1])))
            result.append(CaptureSample(position: point.position, normal: simd_normalize(camera.origin - point.position),
                                        color: point.color, radius: radius))
        }
        return result
    }

    private struct Intrinsics {
        let width, height: Int
        let coefficients: [Float]
    }

    private struct Reader {
        let bytes: UnsafeRawBufferPointer
        var cursor = 0

        mutating func take(_ count: Int) throws -> Int {
            guard count >= 0, count <= bytes.count - cursor else { throw HexelsError.invalid("Truncated COLMAP binary model") }
            defer { cursor += count }
            return cursor
        }

        mutating func integer<T: FixedWidthInteger>(_ type: T.Type) throws -> T {
            let offset = try take(MemoryLayout<T>.size)
            return T(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: type))
        }

        mutating func double() throws -> Double { Double(bitPattern: try integer(UInt64.self)) }

        mutating func count(maximum: Int) throws -> Int {
            let value = try integer(UInt64.self)
            guard value <= UInt64(maximum) else { throw HexelsError.resourceLimit("COLMAP count exceeds its import budget") }
            return Int(value)
        }

        mutating func filename() throws -> String {
            let start = cursor
            for length in 0..<256 {
                let index = try take(1)
                if bytes[index] == 0 {
                    guard length > 0, let name = String(bytes: bytes[start..<index], encoding: .utf8),
                          name != ".", name != "..", !name.contains("/"), !name.contains("\\") else {
                        throw HexelsError.invalid("COLMAP image name is not a local filename")
                    }
                    return name
                }
            }
            throw HexelsError.invalid("COLMAP image filename exceeds 255 bytes")
        }
    }

    private static func read<T>(_ directory: URL, file: String, maximumBytes: Int,
                                _ body: (inout Reader) throws -> T) throws -> T {
        let parent = directory.standardizedFileURL.resolvingSymlinksInPath()
        let source = parent.appendingPathComponent(file).resolvingSymlinksInPath()
        guard source.path.hasPrefix(parent.path + "/"),
              let size = try source.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              (8...maximumBytes).contains(size) else {
            throw HexelsError.resourceLimit("Invalid COLMAP model file size or location")
        }
        let data = try Data(contentsOf: source, options: .mappedIfSafe)
        guard data.count == size else { throw HexelsError.invalid("COLMAP model changed during import") }
        return try data.withUnsafeBytes { bytes in
            var reader = Reader(bytes: bytes)
            let result = try body(&reader)
            guard reader.cursor == bytes.count else { throw HexelsError.invalid("Unexpected bytes after COLMAP model records") }
            return result
        }
    }

    private static func readCameras(_ reader: inout Reader) throws -> [UInt32: Intrinsics] {
        let count = try reader.count(maximum: 256)
        var cameras: [UInt32: Intrinsics] = [:]
        for _ in 0..<count {
            let id = try reader.integer(UInt32.self), type = try reader.integer(Int32.self)
            let width = try reader.count(maximum: 8192), height = try reader.count(maximum: 8192)
            guard type == 0 || type == 1 else { throw HexelsError.invalid("COLMAP model needs undistorted PINHOLE cameras") }
            let x = try reader.double(), y = type == 0 ? x : try reader.double()
            let cx = try reader.double(), cy = try reader.double()
            // COLMAP's first pixel center is (0.5, 0.5). Hexel Edge uses (0, 0).
            let values = [x, y, cx - 0.5, cy - 0.5].map(Float.init)
            guard id > 0, cameras[id] == nil, width > 0, height > 0,
                  values.allSatisfy(\.isFinite), values[0] > 0, values[1] > 0 else {
                throw HexelsError.invalid("Invalid COLMAP intrinsics")
            }
            cameras[id] = Intrinsics(width: width, height: height, coefficients: values)
        }
        return cameras
    }

    private static func readViews(_ reader: inout Reader, intrinsics: [UInt32: Intrinsics], store: TrackStore?) throws -> [View] {
        var views: [View] = [], ids = Set<UInt32>(), names = Set<String>()
        let count = try reader.count(maximum: 256)
        for _ in 0..<count {
            let id = try reader.integer(UInt32.self)
            let w = try reader.double(), x = try reader.double(), y = try reader.double(), z = try reader.double()
            let t = try SIMD3(reader.double(), reader.double(), reader.double())
            let cameraID = try reader.integer(UInt32.self), name = try reader.filename()
            guard id > 0, ids.insert(id).inserted, names.insert(name).inserted,
                  let lens = intrinsics[cameraID], [w, x, y, z, t.x, t.y, t.z].allSatisfy(\.isFinite) else {
                throw HexelsError.invalid("Invalid COLMAP camera pose or duplicate view")
            }
            let norm = simd_length(SIMD4(x, y, z, w))
            guard norm.isFinite, abs(norm - 1) < 0.01 else { throw HexelsError.invalid("Invalid COLMAP camera quaternion") }
            let q = simd_quatd(ix: x / norm, iy: y / norm, iz: z / norm, r: w / norm)
            let rotation = simd_double3x3(q).transpose, origin = -(rotation * t)
            let transform = [rotation[0].x, rotation[1].x, rotation[2].x, origin.x,
                             rotation[0].y, rotation[1].y, rotation[2].y, origin.y,
                             rotation[0].z, rotation[1].z, rotation[2].z, origin.z, 0, 0, 0, 1].map(Float.init)
            let camera = HexelCamera(width: lens.width, height: lens.height, intrinsics: lens.coefficients, cameraToWorld: transform)
            try camera.validate()
            let features = try reader.count(maximum: 100_000)
            var observations = 0
            store?.remaining -= features
            if let store, (8...96).contains(count), store.remaining >= 0 {
                var pixels = [SIMD2<Float>]()
                pixels.reserveCapacity(features)
                for _ in 0..<features {
                    let x = try reader.double() - 0.5, y = try reader.double() - 0.5
                    if try reader.integer(Int64.self) >= 0 { observations += 1 }
                    guard abs(x) <= 16_384, abs(y) <= 16_384 else {
                        throw HexelsError.invalid("Invalid sparse keypoint")
                    }
                    pixels.append(SIMD2(Float(x), Float(y)))
                }
                store.coordinates[id] = pixels
            } else {
                store?.remaining = -1
                for _ in 0..<features {
                    _ = try reader.take(16)
                    if try reader.integer(Int64.self) >= 0 { observations += 1 }
                }
            }
            views.append(View(imageID: id, name: name, camera: camera, observations: observations, featureCount: features))
        }
        return views.sorted { $0.name < $1.name }
    }

    private static func readPoints(_ reader: inout Reader, featuresByImage: [UInt32: Int], store: TrackStore?) throws -> [Point] {
        let count = try reader.count(maximum: 500_000)
        if count > 120_000 { store?.remaining = -1 }
        var result: [Point] = []
        result.reserveCapacity(count)
        var remainingFeatures = featuresByImage.values.reduce(0, +)
        for _ in 0..<count {
            _ = try reader.take(8)
            let position = try SIMD3(Float(reader.double()), Float(reader.double()), Float(reader.double()))
            let color = try SIMD3(Float(reader.integer(UInt8.self)), Float(reader.integer(UInt8.self)), Float(reader.integer(UInt8.self))) / 255
            let error = Float(try reader.double())
            // COLMAP can merge distinct keypoints from one image into the same track.
            let length = try reader.count(maximum: remainingFeatures)
            remainingFeatures -= length
            var track = [Observation]()
            var firstImage: UInt32?
            var spansMultipleImages = false
            for _ in 0..<length {
                let id = try reader.integer(UInt32.self)
                let index = try reader.integer(UInt32.self)
                guard let featureCount = featuresByImage[id], Int(index) < featureCount else {
                    throw HexelsError.invalid("COLMAP track refers to an absent image observation")
                }
                if let store, store.remaining >= 0, length <= 96, let pixels = store.coordinates[id] {
                    track.append(Observation(image: id, pixel: pixels[Int(index)]))
                }
                if let firstImage { spansMultipleImages = spansMultipleImages || id != firstImage }
                else { firstImage = id }
            }
            // A failed triangulation or an unset error (-1) only invalidates this
            // estimate. Always consume and validate its entire track first.
            guard position.x.isFinite, position.y.isFinite, position.z.isFinite,
                  simd_reduce_max(abs(position)) <= 1e6, error.isFinite, error >= 0 else { continue }
            if spansMultipleImages, let firstImage {
                if let store, store.remaining >= 0 { store.tracks.append(track) }
                result.append(Point(position: position, color: color, reprojectionError: error,
                                    trackLength: length, observer: firstImage))
            }
        }
        return result
    }
}
