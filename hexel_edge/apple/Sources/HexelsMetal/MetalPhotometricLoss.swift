import Metal

/// Separable, zero-padded Gaussian SSIM with its image-space adjoint.
struct MetalPhotometricLoss {
    // 80-byte moments, 48-byte derivatives and 16-byte image gradient.
    static let workspaceBytesPerPixel = 144
    private let stages: [MTLComputePipelineState]

    init(makePipeline: (String) throws -> MTLComputePipelineState) throws {
        stages = try ["photoMoments", "photoDerivatives", "photoHorizontalAdjoint", "photoImageGradient"].map(makePipeline)
    }

    func encode(encoder: MTLComputeCommandEncoder, prediction: MTLBuffer, target: MTLBuffer,
                width: Int, height: Int, workspace: [MTLBuffer], gradient: MTLBuffer, smoothLoss: Bool = false) {
        encoder.setBuffer(prediction, offset: 0, index: 0)
        encoder.setBuffer(target, offset: 0, index: 1)
        encoder.setBuffer(workspace[0], offset: 0, index: 2)
        encoder.setBuffer(workspace[1], offset: 0, index: 3)
        // After the derivative barrier, horizontal moments are dead. The
        // adjoint uses only 48 bytes/pixel and can reuse their larger storage.
        encoder.setBuffer(workspace[0], offset: 0, index: 4)
        encoder.setBuffer(gradient, offset: 0, index: 5)
        var size = SIMD2(UInt32(width), UInt32(height))
        encoder.setBytes(&size, length: MemoryLayout.size(ofValue: size), index: 6)
        var smooth: UInt32 = smoothLoss ? 1 : 0
        encoder.setBytes(&smooth, length: MemoryLayout<UInt32>.size, index: 7)
        for (index, pipeline) in stages.enumerated() {
            if index > 0 { encoder.memoryBarrier(scope: .buffers) }
            encoder.setComputePipelineState(pipeline)
            encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 16, height: min(8, pipeline.maxTotalThreadsPerThreadgroup / 16), depth: 1))
        }
    }

    func workspace(device: MTLDevice, pixelCount: Int) throws -> [MTLBuffer] {
        try [80, 48].map { stride in
            guard let buffer = device.makeBuffer(length: stride * pixelCount, options: .storageModePrivate) else {
                throw HexelsError.resourceLimit("Cannot allocate photometric loss workspace")
            }
            return buffer
        }
    }
}
