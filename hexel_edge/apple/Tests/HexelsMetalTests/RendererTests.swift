import Foundation
import Metal
import HexelsMetal

final class RendererTests {
    private func requireMetal() throws {
        if MTLCreateSystemDefaultDevice() == nil {
            throw VerificationSkip("A physical Metal device is required for GPU verification")
        }
    }

    private func camera(_ reference: ReferenceCamera) -> HexelCamera {
        HexelCamera(width: reference.width, height: reference.height,
                    intrinsics: reference.intrinsics, cameraToWorld: reference.cameraToWorld,
                    near: Float(reference.near))
    }

    private let background = SIMD3<Float>(0.07, 0.11, 0.17)

    func testSampledBackwardPhasesRecoverDenseGradient() throws {
        try requireMetal()
        let seeds = (IndependentReference.fixture(z: 3.1) + IndependentReference.fixture()).map(Float.init)
        let view = try camera(ReferenceCamera()).resized(width: 35, height: 19)
        let target = Array(repeating: SIMD4<Float>(0.31, 0.77, 0.14, 1), count: view.width * view.height)
        for loss in [HexelPhotometricLoss.publishedV1, .meanSquaredError] {
            let trainer = try MetalHexelTrainer(parameters: seeds, configuration: .init(photometricLoss: loss))
            let full = try trainer.lossAndGradients(camera: view, target: target, background: background)
            var sum = Array(repeating: Float(0), count: seeds.count)
            for phase in 0..<4 {
                let partial = try trainer.lossAndGradients(camera: view, target: target, background: background, samplePhase: phase)
                try expectEqual(partial.loss, full.loss, accuracy: 1e-6)
                for i in sum.indices { sum[i] += partial.gradients[i] / 4 }
            }
            for i in sum.indices { try expectEqual(sum[i], full.gradients[i], accuracy: 1e-5) }
            try expectThrows(try trainer.lossAndGradients(camera: view, target: target, background: background, samplePhase: 4))
        }
    }

    func testTiledUHDMatchesFullRenderAndCropCanRefine() throws {
        try requireMetal()
        let seeds = (IndependentReference.fixture(z: 3.1) + IndependentReference.fixture()).map(Float.init)
        let full = try camera(ReferenceCamera()).resized(width: 3840, height: 2160)
        let engine = try MetalHexelTrainer(parameters: seeds)
        let referenceEngine = try MetalHexelTrainer(parameters: seeds,
            configuration: TrainingConfiguration(maxWorkingSetBytes: 1024 * 1024 * 1024))
        try expectThrows(try engine.render(camera: full, background: background))
        let reference = try referenceEngine.render(camera: full, background: background)
        let tiles = try ImageRegion.tiles(width: full.width, height: full.height)
        try expectEqual(tiles.count, 40)
        try expectEqual(tiles.reduce(0) { $0 + $1.width * $1.height }, full.width * full.height)
        try expectThrows(try full.cropped(to: ImageRegion(x: 3839, y: 0, width: 2, height: 1)))

        let tiled = try engine.renderTiled(camera: full, background: background)
        var maximumError = 0
        for (index, pixel) in reference.enumerated() {
            for channel in 0..<3 {
                let expected = Int((min(1, max(0, pixel[channel])) * 255).rounded())
                maximumError = max(maximumError, abs(Int(tiled.image.rgba[index * 4 + channel]) - expected))
            }
        }
        try expect(maximumError <= 1, "Tiled UHD output should differ by at most one encoding level")
        let scored = try engine.renderTiled(camera: full, background: background, target: tiled.image)
        try expectLessThan(try requireValue(scored.rgbMSE), 0.00002)

        let region = ImageRegion(x: 1664, y: 824, width: 512, height: 512)
        var initial = seeds
        initial[9] += 0.2; initial[29] -= 0.15
        let refiner = try MetalHexelTrainer(parameters: initial)
        let crop = try full.cropped(to: region)
        let target = try tiled.image.trainingPixels(in: region, background: background)
        let before = try refiner.lossAndGradients(camera: crop, target: target, background: background).loss
        for _ in 0..<40 { try refiner.step(camera: crop, target: target, background: background) }
        let after = try refiner.lossAndGradients(camera: crop, target: target, background: background).loss
        try expectLessThan(after, before)
        try expectEqual(refiner.stepCount, 40)
    }

    func testIndependentReferenceAtFrontFacingCenter() throws {
        var p = IndependentReference.fixture()
        p[0] = 0; p[1] = 0; p[5] = 1; p[6] = 0; p[7] = 0; p[8] = 0
        var c = ReferenceCamera()
        c.origin = .zero
        let center = IndependentReference.render(parameters: p, camera: c)[c.height / 2 * c.width + c.width / 2]
        let alpha = IndependentReference.sigmoid(p[18]) * IndependentReference.sigmoid(exp(p[19]))
        try expectEqual(center.w, alpha, accuracy: 1e-12)
        try expectEqual(center.x, alpha * p[9] + (1 - alpha) * 0.07, accuracy: 1e-12)
        try expectEqual(center.y, alpha * p[10] + (1 - alpha) * 0.11, accuracy: 1e-12)
        try expectEqual(center.z, alpha * p[11] + (1 - alpha) * 0.17, accuracy: 1e-12)
    }

    func testMetalMatchesIndependentSpatialColorAndOcclusionReference() throws {
        try requireMetal()
        let c = ReferenceCamera()
        var back = IndependentReference.fixture(z: 3.1)
        back[0] = -0.13; back[9] = 0.17; back[10] = 0.6; back[11] = 0.8
        // Deliberately reverse input order: visibility is determined by center depth.
        let p = back + IndependentReference.fixture()
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.render(camera: camera(c), background: background)
        let expected = IndependentReference.render(parameters: p, camera: c)
        try expectEqual(actual.count, c.width * c.height)
        for (pixel, values) in zip(actual, expected).enumerated() {
            for channel in 0..<4 {
                try expectEqual(Double(values.0[channel]), values.1[channel], accuracy: 3e-5,
                               "pixel \(pixel), channel \(channel)")
            }
        }
        var rotated = c
        let angle = 0.17
        rotated.right = SIMD3(cos(angle), 0, -sin(angle))
        rotated.forward = SIMD3(sin(angle), 0, cos(angle))
        let rotatedActual = try engine.render(camera: camera(rotated), background: background)
        let rotatedExpected = IndependentReference.render(parameters: p, camera: rotated)
        for (pixel, values) in zip(rotatedActual, rotatedExpected).enumerated() {
            for channel in 0..<4 {
                try expectEqual(Double(values.0[channel]), values.1[channel], accuracy: 3e-5,
                                "rotated camera pixel \(pixel), channel \(channel)")
            }
        }
    }

    func testAllTwentyAnalyticGradientsMatchIndependentFiniteDifferences() throws {
        try requireMetal()
        let c = ReferenceCamera()
        let p = IndependentReference.fixture()
        let target = IndependentReference.target(camera: c)
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.lossAndGradients(
            camera: camera(c), target: target.map { SIMD4<Float>($0) }, background: background)
        let expectedLoss = IndependentReference.loss(
            IndependentReference.render(parameters: p, camera: c), target: target)
        try expectEqual(Double(actual.loss), expectedLoss, accuracy: 2e-6)
        try expectEqual(actual.gradients.count, 20)
        for index in 0..<20 {
            let numerical = IndependentReference.finiteDifference(
                parameters: p, parameter: index, camera: c, target: target)
            try expect(numerical.isFinite)
            try expectGreaterThan(abs(numerical), 1e-8, "Fixture must exercise parameter \(index)")
            try expectEqual(Double(actual.gradients[index]), numerical,
                           accuracy: max(2e-5, abs(numerical) * 0.025), "parameter \(index)")
        }
    }

    func testOccludedPlaneGradientsMatchIndependentFiniteDifferences() throws {
        try requireMetal()
        let c = ReferenceCamera()
        var back = IndependentReference.fixture(z: 3.1)
        back[0] = -0.13; back[9] = 0.17; back[10] = 0.6; back[11] = 0.8
        let p = back + IndependentReference.fixture()
        let target = IndependentReference.target(camera: c)
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.lossAndGradients(
            camera: camera(c), target: target.map { SIMD4<Float>($0) }, background: background)
        try expectEqual(actual.gradients.count, 40)
        for index in 0..<40 {
            let numerical = IndependentReference.finiteDifference(
                parameters: p, parameter: index, camera: c, target: target)
            try expectEqual(Double(actual.gradients[index]), numerical,
                            accuracy: max(3e-5, abs(numerical) * 0.03), "occluded parameter \(index)")
        }
    }

    func testPartialEdgeTilesMatchReferenceAndAllOccludedGradients() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 33; c.height = 19
        c.fx = 27; c.fy = 25; c.cx = 15.7; c.cy = 8.6
        var front = IndependentReference.fixture()
        front[3] = log(1.1); front[4] = log(0.7)
        var edge = IndependentReference.fixture(z: 2.9)
        edge[0] = 1.6; edge[1] = 0.86
        edge[3] = log(0.65); edge[4] = log(0.55)
        edge[9] = 0.17; edge[10] = 0.6; edge[11] = 0.8
        // The right/bottom primitive reaches the 1-column and 3-row partial
        // threadgroups. Its left edge overlaps the larger foreground patch.
        let p = edge + front
        let expected = IndependentReference.render(parameters: p, camera: c)
        try expectGreaterThan(expected[(c.height - 1) * c.width + c.width - 1].w, 0.01,
                              "The partial bottom-right group must contain visible work")
        try expect(expected.contains(where: { $0.w == 0 }), "Fixture must also exercise padded/background lanes")
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.render(camera: camera(c), background: background)
        for (pixel, values) in zip(actual, expected).enumerated() {
            for channel in 0..<4 {
                try expectEqual(Double(values.0[channel]), values.1[channel], accuracy: 4e-5,
                                "partial-tile pixel \(pixel), channel \(channel)")
            }
        }
        let target = IndependentReference.target(camera: c)
        let result = try engine.lossAndGradients(
            camera: camera(c), target: target.map { SIMD4<Float>($0) }, background: background)
        try expectEqual(result.gradients.count, 40)
        for index in 0..<40 {
            let numerical = IndependentReference.finiteDifference(
                parameters: p, parameter: index, camera: c, target: target)
            try expectEqual(Double(result.gradients[index]), numerical,
                            accuracy: max(1.5e-5, abs(numerical) * 0.03), "partial-tile parameter \(index)")
        }
    }

    func testRawSpatialColorRemainsUnclamped() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 1; c.height = 1; c.cx = 0; c.cy = 0; c.origin = .zero
        var p = IndependentReference.fixture()
        p[0] = 0; p[1] = 0; p[5] = 1; p[6] = 0; p[7] = 0; p[8] = 0
        p[9] = 1.8; p[10] = -0.4
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let pixel = try engine.render(camera: camera(c), background: background)[0]
        try expectGreaterThan(pixel.x, 1, "Display clamping must not change the training renderer")
        try expectLessThan(pixel.y, 0)
    }

    func testBackgroundAndNearClipping() throws {
        try requireMetal()
        let c = ReferenceCamera()
        var p = IndependentReference.fixture(z: 0.1)
        p[5] = 1; p[6] = 0; p[7] = 0; p[8] = 0
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.render(camera: camera(c), background: background)
        for pixel in actual {
            try expectEqual(pixel.x, background.x, accuracy: 1e-7)
            try expectEqual(pixel.y, background.y, accuracy: 1e-7)
            try expectEqual(pixel.z, background.z, accuracy: 1e-7)
            try expectEqual(pixel.w, 0, accuracy: 1e-7)
        }
    }

    func testPublishedV1VisibilityCullsNearCentersAndSurvivesRestore() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 64; c.height = 48; c.fx = 55; c.fy = 55; c.cx = 31.5; c.cy = 23.5; c.origin = .zero
        var p = IndependentReference.fixture(z: 0.1)
        p[0] = 0; p[1] = 0; p[3] = log(0.4); p[4] = log(0.4)
        p[5] = sqrt(0.75); p[6] = 0; p[7] = 0.5; p[8] = 0
        let conservative = try MetalHexelTrainer(parameters: p.map(Float.init))
        let published = try MetalHexelTrainer(parameters: p.map(Float.init),
            configuration: TrainingConfiguration(visibility: .publishedV1))
        let ordinary = try conservative.render(camera: camera(c), background: background)
        try expect(ordinary.contains { $0.w > 0.2 }, "The tilted support crosses the near plane")
        let reproduction = try published.render(camera: camera(c), background: background)
        try expect(reproduction.allSatisfy { $0 == SIMD4(background.x, background.y, background.z, 0) })
        try expectEqual(published.lastIntersectionCount, 0)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appendingPathComponent("checkpoint.hexstate")
        try published.saveCheckpoint(to: checkpoint)
        let restored = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try expectEqual(restored.visibility, .publishedV1)
        try expectEqual(try restored.render(camera: camera(c), background: background), reproduction)
    }

    func testEarlyTerminationSkipsThresholdCrossingPrimitive() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 1; c.height = 1; c.cx = 0; c.cy = 0; c.origin = .zero
        var p: [Double] = []
        for index in 0..<3 {
            var plane = IndependentReference.fixture(z: 2 + Double(index) * 0.5)
            plane[0] = 0; plane[1] = 0
            plane[5] = 1; plane[6] = 0; plane[7] = 0; plane[8] = 0
            plane[9] = Double(index + 1) * 0.2
            plane[18] = log(0.985 / 0.015); plane[19] = log(30)
            p += plane
        }
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        let actual = try engine.render(camera: camera(c), background: background)[0]
        let expected = IndependentReference.render(parameters: p, camera: c)[0]
        for channel in 0..<4 { try expectEqual(Double(actual[channel]), expected[channel], accuracy: 3e-6) }
        try expectEqual(Double(actual.w), 1 - 0.015 * 0.015, accuracy: 3e-6)
    }

    func testDepthOrderingWithTiesAndSparseEdgeTiles() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 35; c.height = 7; c.cx = 16; c.cy = 3
        // More than 256 visible planes, repeated depths with different colors,
        // overlapping tile ranges and early alpha termination.
        var rows: [Double] = []
        for i in 0..<320 {
            var row = IndependentReference.fixture(z: 2 + Double((i * 29) % 32) / 32)
            row[0] = Double((i * 13) % 17 - 8) / 3
            row[9] = Double(i % 7) / 7
            rows += row
        }
        // Split the visible rows across two projection workers. The invisible
        // rows have zero opacity and must leave the oracle render unchanged.
        var padded = rows
        var transparent = IndependentReference.fixture()
        transparent[18] = -1000
        padded.insert(contentsOf: Array(repeating: transparent, count: 8192).joined(), at: 160 * 20)
        let engine = try MetalHexelTrainer(parameters: padded.map(Float.init))
        let actual = try engine.render(camera: camera(c), background: background)
        let expected = IndependentReference.render(parameters: rows, camera: c)
        try expectGreaterThan(engine.lastIntersectionCount, 320)
        for (a, b) in zip(actual, expected) {
            for channel in 0..<4 {
                try expectEqual(Double(a[channel]), b[channel], accuracy: 4e-5)
            }
        }
    }

    func testAlphaSaturationAndSoftnessFloorStopTheirGradients() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 1; c.height = 1; c.cx = 0; c.cy = 0; c.origin = .zero
        var p = IndependentReference.fixture()
        p[0] = 0; p[1] = 0; p[5] = 1; p[6] = 0; p[7] = 0; p[8] = 0
        p[18] = 20; p[19] = log(30)
        let saturated = try MetalHexelTrainer(parameters: p.map(Float.init))
        let capped = try saturated.lossAndGradients(camera: camera(c), target: [.zero], background: background)
        try expectEqual(try saturated.render(camera: camera(c), background: background)[0].w, 0.99, accuracy: 1e-6)
        try expectEqual(capped.gradients[18], 0, accuracy: 1e-8)
        try expectEqual(capped.gradients[19], 0, accuracy: 1e-8)
        p[18] = 0; p[19] = -20
        let floored = try MetalHexelTrainer(parameters: p.map(Float.init))
        let gradient = try floored.lossAndGradients(camera: camera(c), target: [.zero], background: background)
        try expectEqual(gradient.gradients[19], 0, accuracy: 1e-8)
        try expectGreaterThan(abs(gradient.gradients[18]), 1e-6)
    }

    func testThresholdEqualityHasConservativeTileCoverage() throws {
        try requireMetal()
        var c = ReferenceCamera()
        c.width = 1; c.height = 1; c.cx = 0; c.cy = 0; c.origin = .zero
        var p = IndependentReference.fixture()
        p[0] = 0; p[1] = 0; p[5] = 1; p[6] = 0; p[7] = 0; p[8] = 0
        p[18] = -5.399971961975098
        p[19] = 0.6524151563644409
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        _ = try engine.render(camera: camera(c), background: background)
        try expectEqual(engine.lastIntersectionCount, 1,
                        "Conservative binning must retain cutoff-adjacent support despite CPU/GPU exp rounding")
        // This exact boundary can round below cutoff on Metal and at cutoff on
        // the CPU. Two Float ULPs above it must be visible, without redefining
        // the renderer's discontinuous alpha acceptance rule in the test.
        p[18] = Double(Float(p[18]).nextUp.nextUp)
        let visible = try MetalHexelTrainer(parameters: p.map(Float.init))
        let pixel = try visible.render(camera: camera(c), background: background)[0]
        try expectGreaterThan(pixel.w, 0, "An accepted near-cutoff sample must survive tile binning")
        try expectEqual(pixel.w, 1 / Float(255), accuracy: 2e-7)
    }

    func testRepeatedTrainingDoesNotRetainPerStepMetalAllocations() throws {
        try requireMetal()
        let c = ReferenceCamera()
        let p = IndependentReference.fixture()
        let target = IndependentReference.target(camera: c).map { SIMD4<Float>($0) }
        let engine = try MetalHexelTrainer(parameters: p.map(Float.init))
        for _ in 0..<10 { try engine.step(camera: camera(c), target: target, background: background) }
        let warmBytes = engine.allocatedGPUBytes
        for _ in 0..<100 {
            try engine.step(camera: camera(c), target: target, background: background)
            _ = try engine.render(camera: camera(c), background: background)
        }
        try expectLessThan(engine.allocatedGPUBytes - warmBytes, 4 * 1024 * 1024,
                           "Repeated steps/renders must release transient buffers after warmup")

        // Exercise reused SSIM buffers, a different row stride with the same
        // pixel count, and a smaller view. Compare against fresh allocations.
        let pooled = try MetalHexelTrainer(parameters: p.map(Float.init),
            configuration: .init(photometricLoss: .publishedV1))
        for (width, height, gray) in [(35, 19, 0.2), (35, 19, 0.8), (19, 35, 0.4), (11, 9, 0.6)] {
            let view = try camera(c).resized(width: width, height: height)
            let pixels = Array(repeating: SIMD4<Float>(repeating: Float(gray)), count: width * height)
            let reused = try pooled.lossAndGradients(camera: view, target: pixels, background: background)
            pooled.releaseTrainingWorkspace()
            let fresh = try pooled.lossAndGradients(camera: view, target: pixels, background: background)
            try expectEqual(reused.loss, fresh.loss, accuracy: 1e-6)
            for i in fresh.gradients.indices {
                try expectEqual(reused.gradients[i], fresh.gradients[i], accuracy: 1e-5)
            }
        }
    }

    func testOptimizerReducesLossAndCheckpointPreservesNextUpdate() throws {
        try requireMetal()
        let c = ReferenceCamera()
        let truth = IndependentReference.fixture()
        let target = IndependentReference.render(parameters: truth, camera: c).map { SIMD4<Float>($0) }
        var initial = truth
        initial[9] = 0.16; initial[10] = 0.55; initial[11] = 0.38
        var rates = Array(repeating: Float(0.0001), count: 20)
        for index in 9...11 { rates[index] = 0.025 }
        let configuration = TrainingConfiguration(learningRates: rates)
        let engine = try MetalHexelTrainer(parameters: initial.map(Float.init), configuration: configuration)
        let before = try engine.lossAndGradients(camera: camera(c), target: target, background: background).loss
        for _ in 0..<30 { try engine.step(camera: camera(c), target: target, background: background) }
        let after = try engine.lossAndGradients(camera: camera(c), target: target, background: background).loss
        try expectLessThan(after, before * 0.15)
        try expectEqual(engine.stepCount, 30)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appendingPathComponent("checkpoint.json")
        engine.checkpointContext = "independent-reference-fixture-v1"
        try engine.saveCheckpoint(to: checkpoint)
        let restored = try MetalHexelTrainer.loadCheckpoint(from: checkpoint, configuration: configuration)
        try expectEqual(restored.parameters, engine.parameters)
        try expectEqual(restored.stepCount, engine.stepCount)
        try expectEqual(restored.checkpointContext, engine.checkpointContext)
        let savedRender = try engine.render(camera: camera(c), background: background)
        let loadedRender = try restored.render(camera: camera(c), background: background)
        try expectEqual(savedRender, loadedRender)
        try engine.step(camera: camera(c), target: target, background: background)
        try restored.step(camera: camera(c), target: target, background: background)
        for (a, b) in zip(engine.parameters, restored.parameters) {
            try expectEqual(a, b, accuracy: 1e-7, "Adam moments/step must survive save and reload")
        }
    }

    func testAdaptiveReplacementResetsMoments() throws {
        try requireMetal()
        var plane = IndependentReference.fixture(z: 3).map(Float.init)
        plane[3] = log(3); plane[4] = log(3)
        plane[5] = 1; plane[6] = 0; plane[7] = 0; plane[8] = 0
        var weak = plane
        weak[2] = 2
        weak[18] = -4.8
        let view = try camera(ReferenceCamera()).resized(width: 26, height: 22)
        let target = Array(repeating: SIMD4<Float>(1, 0, 0, 1), count: view.width * view.height)
        let rates = [Float](repeating: 0.00001, count: 20)
        let trainer = try MetalHexelTrainer(parameters: plane + weak, configuration: .init(learningRates: rates))
        for _ in 0..<220 { try trainer.step(camera: view, target: target, background: background, densify: true) }
        try expectEqual(trainer.lastDensifiedCount, 0)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = directory.appendingPathComponent("adaptive.hexstate")
        try trainer.saveCheckpoint(to: checkpoint)
        let unsupported = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        var away = ReferenceCamera()
        away.origin.z = 10
        let empty = try camera(away).resized(width: view.width, height: view.height)
        try unsupported.step(camera: empty, target: target, background: background, densify: true)
        try expectEqual(unsupported.lastDensifiedCount, 0)
        let baseline = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try baseline.step(camera: view, target: target, background: background)
        try expectEqual(baseline.lastDensifiedCount, 0)
        try trainer.step(camera: view, target: target, background: background, densify: true)
        try expectEqual(trainer.lastDensifiedCount, 1)
        try expectEqual(trainer.parameterCount, 40)
        try expectEqual(trainer.parameters[22], 3, accuracy: 0.05)
        try expectEqual(Array(trainer.parameters[29...31]), [1, 0, 0])
        for i in 0..<20 { try expectEqual(trainer.parameters[i], baseline.parameters[i], accuracy: 1e-6) }
        var angled = ReferenceCamera()
        let angle = 0.24
        angled.fx = 22
        angled.fy = 22
        angled.right = SIMD3(cos(angle), 0, -sin(angle))
        angled.forward = SIMD3(sin(angle), 0, cos(angle))
        let oblique = try camera(angled).resized(width: view.width, height: view.height)
        let tilted = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
        try tilted.step(camera: oblique, target: target, background: background, densify: true)
        try expectEqual(tilted.lastDensifiedCount, 1)
        let row = tilted.parameters
        try expectEqual(row[22], 3, accuracy: 0.02)
        try expectEqual(row[26], 0, accuracy: 0.01)
        try expectEqual(row[27], 0, accuracy: 0.01)
        let originalLoss = try baseline.lossAndGradients(camera: view, target: target, background: background).loss
        let updatedLoss = try trainer.lossAndGradients(camera: view, target: target, background: background).loss
        try expectLessThan(updatedLoss, originalLoss)
        // Check both optimizer arrays in the checkpoint. The low-opacity
        // cell previously had a nonzero gradient and both moments were live.
        func moments(_ engine: MetalHexelTrainer) throws -> [Float] {
            try engine.saveCheckpoint(to: checkpoint)
            let data = try Data(contentsOf: checkpoint)
            return data.suffix(2 * 40 * 4).withUnsafeBytes { bytes in
                (0..<80).map { bytes.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
            }
        }
        let original = try moments(baseline), updated = try moments(trainer)
        for start in [0, 40] {
            for i in start..<(start + 20) { try expectEqual(original[i], updated[i], accuracy: 1e-6) }
            try expect(original[(start + 20)..<(start + 40)].contains { $0 != 0 })
            try expect(updated[(start + 20)..<(start + 40)].allSatisfy { $0 == 0 })
        }
    }

    func testInvalidParametersAndCameraAreRejected() throws {
        try requireMetal()
        try expectThrows(try MetalHexelTrainer(parameters: [0]))
        var p = IndependentReference.fixture().map(Float.init)
        p[0] = .nan
        try expectThrows(try MetalHexelTrainer(parameters: p))
        p = IndependentReference.fixture().map(Float.init)
        for index in 5...8 { p[index] = 0 }
        try expectThrows(try MetalHexelTrainer(parameters: p))
        let c = ReferenceCamera()
        let engine = try MetalHexelTrainer(parameters: IndependentReference.fixture().map(Float.init))
        let invalid = HexelCamera(width: 0, height: c.height, intrinsics: c.intrinsics,
                                  cameraToWorld: c.cameraToWorld)
        try expectThrows(try engine.render(camera: invalid, background: background))
        try expectThrows(try engine.lossAndGradients(camera: camera(c), target: [], background: background))
    }

    func testResourceBudgetsRejectBeforeUnboundedWorkspaceAllocation() throws {
        try requireMetal()
        let p = IndependentReference.fixture().map(Float.init)
        try expectThrows(try MetalHexelTrainer(
            parameters: p, configuration: TrainingConfiguration(maxWorkingSetBytes: 1)))
        try expectThrows(try MetalHexelTrainer(
            parameters: p, configuration: TrainingConfiguration(maxIntersections: 0)))
        let c = ReferenceCamera()
        let engine = try MetalHexelTrainer(parameters: p + p,
                                          configuration: TrainingConfiguration(maxIntersections: 1))
        try expectThrows(try engine.render(camera: camera(c), background: background))
    }
}
