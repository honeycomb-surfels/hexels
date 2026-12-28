import Foundation
import simd

public struct CaptureStereoOptions: Sendable {
    public let proxyLongEdge: Int
    public let maxDisparities: Int
    public let minimumDepth: Float
    public let maximumDepth: Float

    public init(proxyLongEdge: Int = 320, maxDisparities: Int = 80,
                minimumDepth: Float = 0.25, maximumDepth: Float = 8) {
        self.proxyLongEdge = proxyLongEdge
        self.maxDisparities = maxDisparities
        self.minimumDepth = minimumDepth
        self.maximumDepth = maximumDepth
    }

    fileprivate func validate() throws {
        guard (96...448).contains(proxyLongEdge), (16...96).contains(maxDisparities),
              minimumDepth.isFinite, maximumDepth.isFinite,
              minimumDepth >= 0.05, maximumDepth > minimumDepth, maximumDepth <= 100 else {
            throw HexelsError.invalid("Invalid RGB stereo proxy, disparity, or depth bounds")
        }
    }
}

public struct CaptureStereoPair: Sendable {
    public let first: Int
    public let second: Int
}

public struct CaptureStereoResult: Sendable {
    public let samples: [CaptureSample]
    public let proxyWidth: Int
    public let proxyHeight: Int
    public let testedDisparities: Int
    public let overlappingPixels: Int
    public let consistentPixels: Int
    public let reliablePixels: Int
    /// Estimated peak matcher storage. The two caller-owned RGB frames are additional.
    public let estimatedScratchBytes: Int
}

/// Calibrated wide-baseline stereo on the CPU, with bounded pair-at-a-time memory.
public enum CaptureStereo {
    private static let invalidPixel: UInt16 = 256
    private static let invalidDescriptor: UInt32 = 1 << 31

    private struct Rectification {
        let origin: SIMD3<Float>
        let basis: simd_float3x3
        let width: Int
        let height: Int
        let focal: Float
        var cx: Float { Float(width - 1) * 0.5 }
        var cy: Float { Float(height - 1) * 0.5 }

        func worldPoint(x: Int, y: Int, z: Float) -> SIMD3<Float> {
            origin + basis * SIMD3((Float(x) - cx) * z / focal, (Float(y) - cy) * z / focal, z)
        }

        func normal(x: Int, y: Int, depth: [Float], disparity: [Float]) -> SIMD3<Float> {
            let i = y * width + x, d = disparity[i]
            var slope = SIMD2(disparity[i + 1] - disparity[i - 1],
                              disparity[i + width] - disparity[i - width]) * 0.5
            var bias: Float = 0
            let limit = max(1, 0.065 * d)
            for pass in 0..<2 {
                var sum = SIMD4<Float>.zero
                var square = SIMD3<Float>.zero
                var cross = SIMD2<Float>.zero
                for dy in stride(from: -6, through: 6, by: 2) where y + dy >= 0 && y + dy < height {
                    for dx in stride(from: -6, through: 6, by: 2) where x + dx >= 0 && x + dx < width {
                        let j = i + dy * width + dx
                        let delta = disparity[j] - d
                        guard depth[j] > 0, abs(delta) <= limit else { continue }
                        let p = SIMD2(Float(dx), Float(dy))
                        let residual = delta - simd_dot(slope, p) - bias
                        let w: Float = pass == 0 ? 1 : 1 / (1 + 4 * residual * residual)
                        sum += w * SIMD4(p.x, p.y, delta, 1)
                        square += w * SIMD3(p.x * p.x, p.x * p.y, p.y * p.y)
                        cross += (w * delta) * p
                    }
                }
                guard sum.w >= 8 else { break }
                let mean = SIMD2(sum.x, sum.y) / sum.w
                square -= SIMD3(mean.x * sum.x, mean.x * sum.y, mean.y * sum.y)
                cross -= mean * sum.z
                let det = square.x * square.z - square.y * square.y
                guard det > sum.w * (square.x + square.z) else { break }
                slope = SIMD2(square.z * cross.x - square.y * cross.y,
                              square.x * cross.y - square.y * cross.x) / det
                bias = sum.z / sum.w - simd_dot(slope, mean)
            }
            let offset = SIMD2(Float(x) - cx, Float(y) - cy)
            let n = SIMD3(focal * slope, d + bias - simd_dot(slope, offset))
            return simd_normalize(basis * -n)
        }
    }

    /// Supports arbitrary input order. Supply training cameras only.
    public static func pairs(cameras: [HexelCamera], maxPairs: Int,
                             options: CaptureStereoOptions = .init()) throws -> [CaptureStereoPair] {
        try options.validate()
        guard cameras.count <= 2_048, (1...128).contains(maxPairs) else {
            throw HexelsError.resourceLimit("RGB stereo pair selection exceeds the camera or pair budget")
        }
        for camera in cameras { try camera.validate() }
        guard cameras.count >= 2 else { return [] }

        // Start with coverage across the sequence. Only score more anchors
        // after an overlap or baseline rejection. Never store an N x N graph.
        let targetCount = min(cameras.count, maxPairs)
        let spaced = (0..<targetCount).map { $0 * cameras.count / targetCount }
        let spacedSet = Set(spaced)
        let order = spaced + cameras.indices.filter { !spacedSet.contains($0) }
        var choices = [[Int]](repeating: [], count: cameras.count)
        var accepted = Set<Int>()
        var result: [CaptureStereoPair] = []
        for pass in 0..<min(3, cameras.count - 1) {
            for first in order {
                if pass == 0 {
                    try Task.checkCancellation()
                    var best: [(other: Int, score: Float)] = []
                    for second in cameras.indices where first != second {
                        guard let score = pairScore(cameras[first], cameras[second], options: options) else { continue }
                        // Equal scores retain the lower camera index.
                        let rank = best.firstIndex { $0.score < score } ?? best.count
                        if rank < 3 {
                            best.insert((second, score), at: rank)
                            if best.count > 3 { best.removeLast() }
                        }
                    }
                    choices[first] = best.map(\.other)
                }
                guard pass < choices[first].count else { continue }
                let second = choices[first][pass]
                let a = min(first, second), b = max(first, second)
                if accepted.insert(a * cameras.count + b).inserted {
                    result.append(CaptureStereoPair(first: first, second: second))
                    if result.count == maxPairs { return result }
                }
            }
        }
        return result
    }

    private static func pairScore(_ a: HexelCamera, _ b: HexelCamera, options: CaptureStereoOptions) -> Float? {
        let baseline = b.origin - a.origin
        let distance = simd_length(baseline)
        let typicalDepth = sqrt(options.minimumDepth * options.maximumDepth)
        let alignment = simd_dot(a.forward, b.forward)
        guard distance.isFinite, distance >= max(0.02, 0.04 * typicalDepth),
              distance <= 0.9 * typicalDepth, alignment > 0.85 else { return nil }
        let direction = simd_normalize(a.forward + b.forward)
        let axialFraction = simd_dot(baseline, direction) / distance
        let lateral = sqrt(max(0, 1 - axialFraction * axialFraction))
        guard lateral >= 0.65 else { return nil }
        let logRelativeBaseline = log(distance / (0.19 * typicalDepth))
        return pow(alignment, 10) * pow(lateral, 4) * exp(-0.7 * logRelativeBaseline * logRelativeBaseline)
    }

    /// Estimates axial depth with disparity in both directions, then returns bounded world observations.
    public static func measure(first: CaptureView, second: CaptureView, maxSamples: Int,
                               options: CaptureStereoOptions = .init(),
                               firstDepth: CaptureDepthMap? = nil, secondDepth: CaptureDepthMap? = nil) throws -> CaptureStereoResult {
        try options.validate()
        guard (1...50_000).contains(maxSamples) else {
            throw HexelsError.resourceLimit("RGB stereo sample budget must be 1–50,000")
        }
        let a = first.camera, b = second.camera
        let reduction = min(1, Float(options.proxyLongEdge) / Float(max(a.width, a.height)))
        let width = max(1, Int((Float(a.width) * reduction).rounded()))
        let height = max(1, Int((Float(a.height) * reduction).rounded()))
        func result(_ samples: [CaptureSample] = [], disparityCount: Int = 0, overlap: Int = 0,
                    consistent: Int = 0, reliable: Int = 0, scratch: Int = 0) -> CaptureStereoResult {
            CaptureStereoResult(samples: samples, proxyWidth: width, proxyHeight: height,
                testedDisparities: disparityCount, overlappingPixels: overlap, consistentPixels: consistent,
                reliablePixels: reliable, estimatedScratchBytes: scratch)
        }
        guard width >= 16, height >= 16, pairScore(a, b, options: options) != nil else { return result() }

        let baseline = b.origin - a.origin
        let distance = simd_length(baseline)
        let right = baseline / distance
        let combined = a.forward + b.forward
        let forward = simd_normalize(combined - simd_dot(combined, right) * right)
        let down = simd_cross(forward, right)
        let reductionB = min(Float(width) / Float(b.width), Float(height) / Float(b.height))
        let focal = min(a.intrinsics[0] * reduction, a.intrinsics[1] * reduction,
                        b.intrinsics[0] * reductionB, b.intrinsics[1] * reductionB)
        let projection = Rectification(origin: a.origin, basis: simd_float3x3(columns: (right, down, forward)),
                                       width: width, height: height, focal: focal)
        let farDisparity = focal * distance / options.maximumDepth
        let nearDisparity = focal * distance / options.minimumDepth
        guard farDisparity.isFinite, nearDisparity.isFinite, farDisparity < Float(width - 4) else { return result() }
        let minimumDisparity = max(1, Int(farDisparity.rounded(.down)))
        let upper = min(Float(width - 4), nearDisparity.rounded(.up))
        let count = min(options.maxDisparities, Int(upper) - minimumDisparity + 1)
        guard count >= 3 else { return result() }

        let left = try rectify(first, projection: projection)
        let rightImage = try rectify(second, projection: projection)
        let pixels = width * height
        let overlap = zip(left, rightImage).reduce(0) {
            $0 + ($1.0 != invalidPixel && $1.1 != invalidPixel ? 1 : 0)
        }
        guard overlap >= pixels / 6 else { return result(overlap: overlap, scratch: pixels * 4) }
        let leftDescriptors = descriptors(left, width: width, height: height)
        let rightDescriptors = descriptors(rightImage, width: width, height: height)
        let leftMatch = try match(leftDescriptors, rightDescriptors, width: width, height: height,
                                  minimum: minimumDisparity, count: count, direction: -1)
        let rightMatch = try match(rightDescriptors, leftDescriptors, width: width, height: height,
                                   minimum: minimumDisparity, count: count, direction: 1)
        var depth = [Float](repeating: 0, count: pixels)
        var consistent = 0
        for index in depth.indices where leftMatch[index] >= 1.5 {
            let disparity = leftMatch[index]
            let partnerX = Int((Float(index % width) - disparity).rounded())
            guard partnerX >= 0, partnerX < width else { continue }
            let partner = rightMatch[index / width * width + partnerX]
            let z = focal * distance / disparity
            if partner > 0, abs(partner - disparity) <= 1.0,
               z >= options.minimumDepth, z <= options.maximumDepth {
                depth[index] = z
                consistent += 1
            }
        }
        var reliable: [Int] = []
        reliable.reserveCapacity(consistent)
        for y in 2..<(height - 2) {
            if y % 32 == 0 { try Task.checkCancellation() }
            for x in 2..<(width - 2) {
                let index = y * width + x, z = depth[index]
                if z <= 0 { continue }
                let tolerance = max(0.02, z * 0.055)
                let left = depth[index - 1], right = depth[index + 1]
                let top = depth[index - width], bottom = depth[index + width]
                let low = min(left, right, top, bottom), high = max(left, right, top, bottom)
                if low > 0, low >= z - tolerance, high <= z + tolerance { reliable.append(index) }
            }
        }
        let sampleCount = min(maxSamples, reliable.count)
        var observations: [CaptureSample] = []
        observations.reserveCapacity(sampleCount)
        let spacing = sqrt(Float(reliable.count) / Float(max(sampleCount, 1)))
        for slot in 0..<sampleCount {
            if slot.isMultiple(of: 1024) { try Task.checkCancellation() }
            // Sample across reliable pixels instead of spending the fixed quota on holes.
            let index = reliable[(slot * reliable.count + reliable.count / 2) / sampleCount]
            let x = index % width, y = index / width, z = depth[index]
            let point = projection.worldPoint(x: x, y: y, z: z)
            if firstDepth?.contradicts(point, camera: a) == true ||
                secondDepth?.contradicts(point, camera: b) == true { continue }
            let normal = projection.normal(x: x, y: y, depth: depth, disparity: leftMatch)
            guard simd_length_squared(normal).isFinite,
                  simd_reduce_max(abs(point)) <= 10_000 else { continue }
            let local = a.cameraPoint(point)
            guard local.z >= a.near else { continue }
            let uv = SIMD2(a.intrinsics[0] * local.x / local.z + a.intrinsics[2],
                           a.intrinsics[1] * local.y / local.z + a.intrinsics[3])
            guard let color = first.color.color(at: uv) else { continue }
            let radius = max(0.003, min(0.45, 0.8 * z * spacing / focal))
            observations.append(CaptureSample(position: point, normal: normal, color: color, radius: radius))
        }
        // Include SIMD lane padding. The 40 bytes per pixel cover the
        // rectified inputs, descriptors, padded target and disparity maps.
        let paddedDisparities = (count + 15) / 16 * 16
        let scratch = pixels * (paddedDisparities + 40) + maxSamples * MemoryLayout<CaptureSample>.stride
        return result(observations, disparityCount: count, overlap: overlap, consistent: consistent,
                      reliable: reliable.count, scratch: scratch)
    }

    private static func rectify(_ view: CaptureView, projection: Rectification) throws -> [UInt16] {
        let camera = view.camera
        var pixels = [UInt16](repeating: invalidPixel, count: projection.width * projection.height)
        let inverseFocal = 1 / projection.focal
        let map = simd_float3x3(columns: (camera.right, camera.down, camera.forward)).transpose * projection.basis
        for row in 0..<projection.height {
            if row % 32 == 0 { try Task.checkCancellation() }
            let fixed = map * SIMD3(-projection.cx * inverseFocal, (Float(row) - projection.cy) * inverseFocal, 1)
            let advance = map.columns.0 * inverseFocal
            for col in 0..<projection.width {
                let ray = fixed + Float(col) * advance
                guard ray.z > 0 else { continue }
                let source = SIMD2(camera.intrinsics[0] * ray.x / ray.z + camera.intrinsics[2],
                                   camera.intrinsics[1] * ray.y / ray.z + camera.intrinsics[3])
                if let rgb = view.color.color(at: source) {
                    let luminance = simd_dot(rgb, SIMD3<Float>(0.299, 0.587, 0.114))
                    pixels[row * projection.width + col] = UInt16(max(0, min(255, (255 * luminance).rounded())))
                }
            }
        }
        return pixels
    }

    private static func descriptors(_ pixels: [UInt16], width: Int, height: Int) -> [UInt32] {
        var result = [UInt32](repeating: invalidDescriptor, count: pixels.count)
        for y in 2..<(height - 2) {
            for x in 2..<(width - 2) {
                let center = pixels[y * width + x]
                guard center != invalidPixel else { continue }
                var low = center, high = center
                var bits: UInt32 = 0
                for dy in -2...2 {
                    for dx in -2...2 {
                        let sample = pixels[(y + dy) * width + x + dx]
                        high = max(high, sample)
                        low = min(low, sample)
                        bits = (bits << 1) | (sample < center ? 1 : 0)
                    }
                }
                if high != invalidPixel, high - low >= 8 { result[y * width + x] = bits }
            }
        }
        return result
    }

    private static func matchingCost(_ descriptor: UInt32, _ target: [UInt32], row: Int, x: Int, width: Int) -> Int {
        guard descriptor != invalidDescriptor, x >= 0, x < width else { return 50 }
        let other = target[row + x]
        return other == invalidDescriptor ? 50 : (descriptor ^ other).nonzeroBitCount
    }

    /// Sweep sixteen disparities at once. The extra vector at each end is a
    /// sentinel, so d-1 / d+1 loads can cross vector boundaries without branches.
    private static func match(_ source: [UInt32], _ target: [UInt32], width: Int, height: Int,
                              minimum: Int, count: Int, direction: Int) throws -> [Float] {
        typealias Block = SIMD16<UInt8>
        let blocks = (count + 15) / 16
        var smoothness = [Block](repeating: .zero, count: width * height * blocks)
        // Mirror one rectified target for negative disparities. Each source
        // pixel then reads contiguous candidates even across the image edge.
        let rowStride = width + blocks * 16
        var padded = [UInt32](repeating: invalidDescriptor, count: height * rowStride)
        for y in 0..<height {
            for x in 0..<(width - minimum) {
                let column = direction > 0 ? x + minimum : width - 1 - x - minimum
                padded[y * rowStride + x] = target[y * width + column]
            }
        }
        // A path value is bounded by local cost (<=50) + transition (<=16).
        // 128 cannot win an argmin, including when all candidates are invalid.
        let sentinel = Block(repeating: 128)
        var initial = [Block](repeating: .zero, count: blocks + 2)
        initial[0] = sentinel
        initial[blocks + 1] = sentinel
        for d in count..<(blocks * 16) { initial[blocks][d % 16] = 128 }
        var previous = initial, next = initial
        try padded.withUnsafeBytes { descriptors in
            for (stepX, stepY) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let lineCount = stepX == 0 ? width : height
                let lineLength = stepX == 0 ? height : width
                for line in 0..<lineCount {
                    if line % 32 == 0 { try Task.checkCancellation() }
                    for i in 1...blocks { previous[i] = initial[i] }
                    var previousMinimum: UInt8 = 0
                    var x = stepX == 0 ? line : (stepX > 0 ? 0 : width - 1)
                    var y = stepY == 0 ? line : (stepY > 0 ? 0 : height - 1)
                    for _ in 0..<lineLength {
                        let index = y * width + x
                        let first = source[index]
                        let start = y * rowStride + (direction > 0 ? x : width - 1 - x)
                        var best = sentinel
                        previous.withUnsafeBytes { paths in
                            for block in 0..<blocks {
                                let offset = (block + 1) * 16
                                let left = paths.loadUnaligned(fromByteOffset: offset - 1, as: Block.self)
                                let right = paths.loadUnaligned(fromByteOffset: offset + 1, as: Block.self)
                                let adjacent = pointwiseMin(left, right) &+ 3
                                let transition = pointwiseMin(previous[block + 1], adjacent) &- previousMinimum
                                let penalty = pointwiseMin(transition, Block(repeating: 16))
                                var cost = Block(repeating: 50)
                                if first != invalidDescriptor {
                                    let other = descriptors.loadUnaligned(fromByteOffset: (start + 16 * block) * 4, as: SIMD16<UInt32>.self)
                                    let bits = (other ^ first).nonzeroBitCount
                                    cost = Block(truncatingIfNeeded: bits.replacing(with: 50, where: other .== invalidDescriptor))
                                }
                                let value = (cost &+ penalty) | initial[block + 1]
                                next[block + 1] = value
                                best = pointwiseMin(best, value)
                                smoothness[index * blocks + block] &+= penalty
                            }
                        }
                        swap(&previous, &next)
                        previousMinimum = best.min()
                        x += stepX
                        y += stepY
                    }
                }
            }
        }
        var output = [Float](repeating: 0, count: source.count)
        var costs = [Int](repeating: 0, count: count)
        for index in source.indices where source[index] != invalidDescriptor {
            let base = index * blocks
            let row = index / width * width
            let partner = index % width + direction * minimum
            // Each path uses the same local cost and contributes a penalty in 0...16.
            // Restore the exact aggregate, including costs used for subpixel interpolation.
            for d in 0..<count {
                let cost = matchingCost(source[index], target, row: row, x: partner + direction * d, width: width)
                costs[d] = 4 * cost + Int(smoothness[base + d / 16][d % 16])
            }
            var best = 0
            for d in 1..<count where costs[d] < costs[best] { best = d }
            let bestCost = costs[best]
            let x = partner + direction * best
            guard x >= 0, x < width, bestCost <= 92 else { continue }
            let other = target[index / width * width + x]
            guard other != invalidDescriptor, (source[index] ^ other).nonzeroBitCount <= 10 else { continue }
            var competing = Int.max
            for d in 0..<count where abs(d - best) > 1 { competing = min(competing, costs[d]) }
            guard competing - bestCost >= 6 else { continue }
            var disparity = Float(minimum + best)
            if best > 0, best + 1 < count {
                let lower = costs[best - 1], upper = costs[best + 1]
                let curvature = lower + upper - 2 * bestCost
                if curvature > 0 {
                    disparity += max(-0.5, min(0.5, 0.5 * Float(lower - upper) / Float(curvature)))
                }
            }
            output[index] = disparity
        }
        return output
    }
}
