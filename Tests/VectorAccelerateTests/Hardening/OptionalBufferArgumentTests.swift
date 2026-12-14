//
//  OptionalBufferArgumentTests.swift
//  VectorAccelerateTests
//
//  Every kernel method that takes an optional buffer, called with nil.
//
//  What these tests are for. Metal API validation (`MTL_DEBUG_LAYER=1`) aborts the process on a dispatch
//  whose shader declares a buffer that nothing has bound. The host must therefore bind something when the
//  caller passes nil (`docs/stability/METAL-VALIDATION-CONTRACT.md`). Each test here passes nil and holds
//  the result to a reference, on every library the build ships.
//
//  Where they bite. Without a validation layer most of these calls return the right answer whether or not
//  the buffer is bound, because the shader never touches it. The claim "a buffer is bound" is made by
//  running this class under `MTL_DEBUG_LAYER=1`, where an unbound buffer kills the run:
//  `ValidationRelaunchTests` does that from the default suite, and `Scripts/run_validation_gate.sh` does it
//  for the whole suite.
//
//  `covered` is the table `BufferBindingScanTests.testEveryOptionalBufferParameterIsExercised` holds this
//  class to: every optional buffer parameter in `Sources/` has an entry, and the test it names really
//  holds the call.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

final class OptionalBufferArgumentTests: XCTestCase {

    enum Reach {
        /// The test calls the method itself with `label: nil`.
        case passesNil
        /// The method is private; the test reaches it through the named public entry.
        case through(String)
    }

    /// Scan key ("File.swift: method(label)") to the test of this class that exercises it, and how.
    static let covered: [String: (test: String, reach: Reach)] = [
        "FusedL2TopKKernel.swift: encode(outputDistances)": ("testFusedTopKWithoutDistances", .passesNil),
        "BatchMatrixKernel.swift: encodeFused(bias)": ("testBatchMatrixWithoutBias", .passesNil),
        "UMAPGradientKernel.swift: executeEpoch(randomTargets)": ("testUMAPEpochWithoutRandomTargets", .passesNil),
        "KMeansPipeline.swift: fit(initialCentroids)": ("testKMeansFitWithoutInitialCentroids", .passesNil),
        "ElementwiseKernel.swift: execute(inputB)": ("testElementwiseWithoutASecondOperand", .passesNil),
        "ElementwiseKernel.swift: encode(inputB)": ("testElementwiseWithoutASecondOperand", .passesNil),
        "ElementwiseKernel.swift: encodeInPlace(operand)": ("testElementwiseWithoutASecondOperand", .passesNil),
        "ScalarQuantizationKernel.swift: encodeQuantize(scales)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .passesNil),
        "ScalarQuantizationKernel.swift: encodeQuantize(zeroPoints)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .passesNil),
        "ScalarQuantizationKernel.swift: encodeDequantize(scales)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .passesNil),
        "ScalarQuantizationKernel.swift: encodeDequantize(zeroPoints)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .passesNil),
        "L2NormalizationKernel.swift: encode(norms)": ("testL2NormalizationWithoutNorms", .passesNil),
        "L2NormalizationKernel.swift: encodeInPlace(norms)": ("testL2NormalizationWithoutNorms", .passesNil),
        "L2NormalizationKernel.swift: normsBinding(for)":
            ("testL2NormalizationWithoutNorms", .through("encode(into:input:output:norms:parameters:)")),
        "ParallelReductionKernel.swift: encodeReductionPass(inputIndices)":
            ("testParallelReductionWithoutIndexBuffers", .through("reduce(_:operation:)")),
        "ParallelReductionKernel.swift: encodeReductionPass(outputIndices)":
            ("testParallelReductionWithoutIndexBuffers", .through("reduce(_:operation:)")),
        "ParallelReductionKernel.swift: blitToShared(indexBuffer)":
            ("testParallelReductionWithoutIndexBuffers", .through("reduce(_:operation:)")),
        "WarpOptimizedSelectionKernel.swift: encodeWarp(outputValues)": ("testSelectionWithoutValues", .passesNil),
        "WarpOptimizedSelectionKernel.swift: encodeBatch(outputValues)": ("testSelectionWithoutValues", .passesNil),
        "WarpOptimizedSelectionKernel.swift: encode(outputValues)": ("testSelectionWithoutValues", .passesNil),
        "WarpOptimizedSelectionKernel.swift: valuesBinding(outputValues)":
            ("testSelectionWithoutValues", .through("encodeWarp(into:distances:outputIndices:outputValues:queryCount:candidateCount:k:mode:)")),
        "ScalarQuantizationKernel.swift: channelBindings(scales)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .through("encodeQuantize(into:input:output:scales:zeroPoints:parameters:)")),
        "ScalarQuantizationKernel.swift: channelBindings(zeroPoints)":
            ("testScalarQuantizationWithoutPerChannelBuffers", .through("encodeDequantize(into:input:output:scales:zeroPoints:parameters:)")),
    ]

    // MARK: - Helpers

    /// A shared buffer holding the bytes of `values`, which must be plain data (floats, integers, `UMAPEdge`).
    private func buffer<T>(_ values: [T], _ device: any MTLDevice) throws -> any MTLBuffer {
        try XCTUnwrap(values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) })
    }

    private func floats(_ buffer: any MTLBuffer, _ count: Int) -> [Float] {
        KNNBuffers.read(buffer, as: Float.self, count: count)
    }

    // MARK: - Kernels that bound a buffer for nil before this class existed

    /// `FusedL2TopKKernel.encode(outputDistances: nil)` binds a scratch buffer of the full size.
    func testFusedTopKWithoutDistances() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 29),
                device: device)
            let queries = exact.queries, dataset = exact.dataset

            let slots = 5 * 8
            let indices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: slots + 2, device: device)
            let parameters = try exact.parameters(k: 8)
            try await context.executeAndWait { _, encoder in
                try kernel.encode(
                    into: encoder, queries: queries, dataset: dataset,
                    outputIndices: indices, outputDistances: nil, parameters: parameters)
            }

            KNNAssert.same(KNNBuffers.read(indices, as: UInt32.self, count: slots),
                           KNNReference.flatTopK(exact.sortedRows, k: 8).indices, k: 8, "\(library): indices")
            XCTAssertEqual(Array(KNNBuffers.read(indices, as: UInt32.self, count: slots + 2).suffix(2)),
                           [0xDEAD_BEEF, 0xDEAD_BEEF], "\(library): index canaries")
        }
    }

    /// `BatchMatrixKernel.encodeFused(bias: nil)` binds its persistent zero buffer and passes mode 0.
    func testBatchMatrixWithoutBias() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await BatchMatrixKernel(context: context)
            let device = context.device.rawDevice
            // Two products of a 2 x 2 by a 2 x 3 matrix, row-major, small integers: exact in Float32.
            let a = try self.buffer([Float(1), 2, 3, 4, /* second */ 0, 1, 1, 0], device)
            let b = try self.buffer([Float(1), 2, 3, 4, 5, 6, /* second */ 7, 8, 9, 1, 2, 3], device)
            let output = try self.buffer([Float](repeating: -12345, count: 12 + 2), device)
            let parameters = BatchFusedParameters(batchSize: 2, M: 2, K: 2, N: 3)

            try await context.executeAndWait { _, encoder in
                try kernel.encodeFused(
                    into: encoder, batchA: a, batchB: b, output: output, bias: nil, parameters: parameters)
            }

            XCTAssertEqual(self.floats(output, 14),
                           [9, 12, 15, 19, 26, 33, /* second */ 1, 2, 3, 7, 8, 9, /* canaries */ -12345, -12345],
                           "\(library)")
        }
    }

    /// `UMAPGradientKernel.executeEpoch(randomTargets: nil)` skips negative sampling, so only attraction
    /// moves the points. Two points one unit apart, one edge, a = b = 1, learning rate 0.1: each moves 0.1
    /// towards the other, the first half of what `UMAPNegativeSamplingTests
    /// .testEpochFreezesTargetsAfterAttractiveUpdates` derives for the same shape with targets.
    func testUMAPEpochWithoutRandomTargets() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await UMAPGradientKernel(context: context)
            let device = context.device.rawDevice
            let embedding = try self.buffer([Float(0), 0, 1, 0], device)
            let params = UMAPParameters(a: 1, b: 1, learningRate: 0.1, negativeSampleRate: 2, epsilon: 1)

            try await kernel.executeEpoch(
                embedding: embedding,
                edges: try self.buffer([UMAPEdge(source: 0, target: 1, weight: 1)], device),
                segmentStarts: try self.buffer([UInt32(0), 1], device),
                segmentCounts: try self.buffer([UInt32(1), 0], device),
                randomTargets: nil, n: 2, d: 2, edgeCount: 1, params: params)

            let result = self.floats(embedding, 4)
            XCTAssertEqual(result[0], 0.1, accuracy: 2e-6, "\(library): x of point 0")
            XCTAssertEqual(result[2], 0.9, accuracy: 2e-6, "\(library): x of point 1")
            XCTAssertEqual(result[1], 0, "\(library): y of point 0")
            XCTAssertEqual(result[3], 0, "\(library): y of point 1")
        }
    }

    /// `KMeansPipeline.fit(initialCentroids: nil)` chooses its own starting centroids. Two groups of four
    /// points a hundred units apart: whatever the start, the two groups are the two clusters, and each
    /// centroid is its group's mean.
    func testKMeansFitWithoutInitialCentroids() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let device = context.device.rawDevice
            let points: [Float] = [0, 0, 0, 1, 1, 0, 1, 1, /* far group */ 100, 100, 100, 101, 101, 100, 101, 101]
            let vectors = try self.buffer(points, device)
            let pipeline = try await KMeansPipeline(
                context: context,
                configuration: KMeansConfiguration(numClusters: 2, dimension: 2, maxIterations: 20, convergenceThreshold: 1e-4))

            let result = try await pipeline.fit(vectors: vectors, numVectors: 8, initialCentroids: nil)

            let assignments = result.extractAssignments()
            XCTAssertEqual(assignments.count, 8, library)
            guard assignments.count == 8 else { return }
            XCTAssertEqual(Set(assignments[0..<4]).count, 1, "\(library): the near group is one cluster, got \(assignments)")
            XCTAssertEqual(Set(assignments[4..<8]).count, 1, "\(library): the far group is one cluster, got \(assignments)")
            XCTAssertNotEqual(assignments[0], assignments[4], "\(library): the two groups are different clusters")

            let centroids = self.floats(result.centroids, 4)
            let near = Int(assignments[0]) * 2, far = Int(assignments[4]) * 2
            XCTAssertEqual(centroids[near], 0.5, accuracy: 1e-5, library)
            XCTAssertEqual(centroids[near + 1], 0.5, accuracy: 1e-5, library)
            XCTAssertEqual(centroids[far], 100.5, accuracy: 1e-4, library)
            XCTAssertEqual(centroids[far + 1], 100.5, accuracy: 1e-4, library)
        }
    }

    // MARK: - Elementwise

    /// `ElementwiseKernel` with no second operand: `execute`, `encode` and `encodeInPlace` bind the kernel's
    /// own zero buffer and tell the shader to take the scalar. With a buffer they use the buffer.
    ///
    /// Besides the abort under `MTL_DEBUG_LAYER=1`, this test fails in any run if the "absent" flag and the
    /// binding ever disagree: with the flag clear and the four-byte stand-in bound, `addScalar(1000)` would
    /// add whatever lies behind the stand-in, not 1000.
    func testElementwiseWithoutASecondOperand() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await ElementwiseKernel(context: context)
            let device = context.device.rawDevice
            let aValues: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]
            let bValues: [Float] = [10, 20, 30, 40, 50, 60, 70, 80]
            let sums: [Float] = [11, 22, 33, 44, 55, 66, 77, 88]
            let a = try self.buffer(aValues, device)
            let b = try self.buffer(bValues, device)
            func parameters(_ operation: Metal4ElementwiseOperation) -> ElementwiseParameters {
                ElementwiseParameters(numElements: 8, operation: operation)
            }

            // execute, without and with a buffer
            let scalar = try await kernel.execute(inputA: a, inputB: nil, parameters: parameters(.addScalar(1000)))
            XCTAssertEqual(scalar.asArray(), aValues.map { $0 + 1000 }, "\(library): execute, addScalar")
            let unary = try await kernel.execute(inputA: a, inputB: nil, parameters: parameters(.square))
            XCTAssertEqual(unary.asArray(), aValues.map { $0 * $0 }, "\(library): execute, square")
            // What the kernel did before this test existed, kept: a binary operation that is given no buffer
            // takes the scalar in its place, and the scalar of `.add` is 0.
            let binaryWithout = try await kernel.execute(inputA: a, inputB: nil, parameters: parameters(.add))
            XCTAssertEqual(binaryWithout.asArray(), aValues, "\(library): execute, add with no buffer adds the scalar 0")
            let binaryWith = try await kernel.execute(inputA: a, inputB: b, parameters: parameters(.add))
            XCTAssertEqual(binaryWith.asArray(), sums, "\(library): execute, add with a buffer uses the buffer")

            // encode, on a caller's encoder
            let encoded = try self.buffer([Float](repeating: -12345, count: 10), device)
            let double = parameters(.multiplyScalar(2))
            try await context.executeAndWait { _, encoder in
                kernel.encode(into: encoder, inputA: a, inputB: nil, output: encoded, parameters: double)
            }
            XCTAssertEqual(self.floats(encoded, 10), aValues.map { $0 * 2 } + [-12345, -12345], "\(library): encode")

            // encodeInPlace, without and with a buffer
            let inPlace = try self.buffer(aValues, device)
            try await context.executeAndWait { _, encoder in
                kernel.encodeInPlace(into: encoder, data: inPlace, operand: nil, parameters: double)
            }
            XCTAssertEqual(self.floats(inPlace, 8), aValues.map { $0 * 2 }, "\(library): encodeInPlace, no operand")
            let inPlaceWith = try self.buffer(aValues, device)
            let add = parameters(.add)
            try await context.executeAndWait { _, encoder in
                kernel.encodeInPlace(into: encoder, data: inPlaceWith, operand: b, parameters: add)
            }
            XCTAssertEqual(self.floats(inPlaceWith, 8), sums, "\(library): encodeInPlace, with an operand")

            // A direct dispatch with the parameter bytes as a caller wrote them before the flag had a name:
            // zeros where the padding was, and a buffer bound. Zero means "present", so the buffer is used.
            var raw = [UInt8](repeating: 0, count: 32)
            raw.withUnsafeMutableBytes { bytes in
                bytes.storeBytes(of: UInt32(8), toByteOffset: 0, as: UInt32.self)    // num_elements
                bytes.storeBytes(of: UInt32(1), toByteOffset: 4, as: UInt32.self)    // stride_a
                bytes.storeBytes(of: UInt32(1), toByteOffset: 8, as: UInt32.self)    // stride_b
                bytes.storeBytes(of: UInt32(1), toByteOffset: 12, as: UInt32.self)   // stride_output
                // scalar_value, scalar_value2, scalar_value3, operation (0 is add), use_fast_math, padding: zero
            }
            let rawParameters = raw
            let rawOutput = try self.buffer([Float](repeating: -12345, count: 8), device)
            let shaders = try await context.shaderCompiler.getDefaultLibrary()
            let function = try XCTUnwrap(shaders.makeFunction(name: "elementwise_operation_kernel"))
            let pipeline = try await device.makeComputePipelineStateViaDescriptor(function: function)
            try await context.executeAndWait { _, encoder in
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(a, offset: 0, index: 0)
                encoder.setBuffer(b, offset: 0, index: 1)
                encoder.setBuffer(rawOutput, offset: 0, index: 2)
                rawParameters.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: 32, index: 3) }
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 8, height: 1, depth: 1))
            }
            XCTAssertEqual(self.floats(rawOutput, 8), sums, "\(library): direct dispatch with zero padding and a buffer")
        }
    }

    // MARK: - The stand-in

    /// What the kernels bind where a shader declares a buffer the caller did not supply and the shader has
    /// been told not to touch. Its content is chosen so that a shader which reads it by mistake cannot
    /// produce something that looks like a result: every 32-bit word is a NaN as a float, and every byte
    /// is nonzero. A kernel that binds it as an unused output can check afterwards that nothing wrote it.
    func testTheStandInForAnAbsentBufferIsPoison() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let standIn = try device.makeAbsentBufferStandIn(label: "OptionalBufferArgumentTests.standIn")

        XCTAssertEqual(standIn.length, AbsentBufferStandIn.byteCount)
        XCTAssertEqual(KNNBuffers.read(standIn, as: UInt32.self, count: AbsentBufferStandIn.byteCount / 4),
                       [UInt32](repeating: AbsentBufferStandIn.pattern, count: AbsentBufferStandIn.byteCount / 4))
        XCTAssertTrue(Float(bitPattern: AbsentBufferStandIn.pattern).isNaN, "a float read of the stand-in is a NaN")
        XCTAssertFalse(KNNBuffers.read(standIn, as: UInt8.self, count: AbsentBufferStandIn.byteCount).contains(0),
                       "no byte of the stand-in is zero")
        XCTAssertTrue(AbsentBufferStandIn.isIntact(standIn))

        standIn.contents().storeBytes(of: Float(4), toByteOffset: 0, as: Float.self)
        XCTAssertFalse(AbsentBufferStandIn.isIntact(standIn), "a write to the stand-in shows")
    }

    // MARK: - Scalar quantization

    /// `ScalarQuantizationKernel.encodeQuantize` and `encodeDequantize` with no per-channel buffers, with
    /// one of the two, and with both. Every expected code is exact: `q = rint(x / scale + zeroPoint)` on
    /// values that are whole multiples of the scale.
    ///
    /// Besides the abort under `MTL_DEBUG_LAYER=1`, this test fails in any run if either "absent" bit and
    /// its binding disagree: the stand-in reads as a NaN scale and as zero points of 127 and -1.
    func testScalarQuantizationWithoutPerChannelBuffers() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await ScalarQuantizationKernel(context: context)
            let device = context.device.rawDevice
            let values: [Float] = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5]
            let input = try self.buffer(values, device)

            // No per-channel buffer at all: the global scale, and no zero point for the symmetric type.
            let symmetric = ScalarQuantizationParameters(numElements: 8, globalScale: 0.5)
            let codes = try self.buffer([Int8](repeating: 99, count: 10), device)
            try await context.executeAndWait { _, encoder in
                kernel.encodeQuantize(
                    into: encoder, input: input, output: codes, scales: nil, zeroPoints: nil, parameters: symmetric)
            }
            XCTAssertEqual(KNNBuffers.read(codes, as: Int8.self, count: 10), [-4, -3, -2, -1, 0, 1, 2, 3, 99, 99],
                           "\(library): quantize, no per-channel buffers")
            let restored = try self.buffer([Float](repeating: -12345, count: 10), device)
            try await context.executeAndWait { _, encoder in
                kernel.encodeDequantize(
                    into: encoder, input: codes, output: restored, scales: nil, zeroPoints: nil, parameters: symmetric)
            }
            XCTAssertEqual(self.floats(restored, 10), values + [-12345, -12345], "\(library): dequantize, no per-channel buffers")

            /// Quantizes `input` and dequantizes the result with the same buffers and parameters.
            func roundTrip(
                _ parameters: ScalarQuantizationParameters, scales: (any MTLBuffer)?, zeroPoints: (any MTLBuffer)?
            ) async throws -> (codes: [Int8], restored: [Float]) {
                let codes = try self.buffer([Int8](repeating: 99, count: 8), device)
                try await context.executeAndWait { _, encoder in
                    kernel.encodeQuantize(into: encoder, input: input, output: codes,
                                          scales: scales, zeroPoints: zeroPoints, parameters: parameters)
                }
                let restored = try self.buffer([Float](repeating: -12345, count: 8), device)
                try await context.executeAndWait { _, encoder in
                    kernel.encodeDequantize(into: encoder, input: codes, output: restored,
                                            scales: scales, zeroPoints: zeroPoints, parameters: parameters)
                }
                return (KNNBuffers.read(codes, as: Int8.self, count: 8), self.floats(restored, 8))
            }

            // The same at 4 bits, two codes to a byte: only the round trip is compared.
            let nibbles = try await roundTrip(
                ScalarQuantizationParameters(numElements: 8, globalScale: 0.5, bitWidth: .int4), scales: nil, zeroPoints: nil)
            XCTAssertEqual(nibbles.restored, values, "\(library): int4 round trip, no per-channel buffers")

            // Two channels of four, with scales and without zero points; then with both.
            let perChannel = ScalarQuantizationParameters(
                numElements: 8, numChannels: 2, globalScale: 0.5, quantizationType: .perChannel)
            let scales = try self.buffer([Float(0.5), 0.25], device)
            let zeroPoints = try self.buffer([Int8(1), -1], device)
            let scalesOnly = try await roundTrip(perChannel, scales: scales, zeroPoints: nil)
            XCTAssertEqual(scalesOnly.codes, [-4, -3, -2, -1, 0, 2, 4, 6], "\(library): per-channel scales, no zero points")
            XCTAssertEqual(scalesOnly.restored, values, "\(library): per-channel scales, no zero points, round trip")
            let both = try await roundTrip(perChannel, scales: scales, zeroPoints: zeroPoints)
            XCTAssertEqual(both.codes, [-3, -2, -1, 0, -1, 1, 3, 5], "\(library): per-channel scales and zero points")
            XCTAssertEqual(both.restored, values, "\(library): per-channel scales and zero points, round trip")

            // A per-channel type with no scales buffer: the shader's fallback, kept, is the global pair.
            let fallback = try await roundTrip(
                ScalarQuantizationParameters(numElements: 8, numChannels: 2, globalScale: 0.5, globalZeroPoint: 3,
                                             quantizationType: .perChannel),
                scales: nil, zeroPoints: nil)
            XCTAssertEqual(fallback.codes, [-1, 0, 1, 2, 3, 4, 5, 6], "\(library): per-channel type, no scales: the global scale and zero point")
            XCTAssertEqual(fallback.restored, values, "\(library): per-channel type, no scales, round trip")

            // A direct dispatch with the parameter bytes as a caller wrote them before the flags had a name:
            // zero where the padding was, and both buffers bound. Zero means "present", so both are used.
            var raw = [UInt8](repeating: 0, count: 20)
            raw.withUnsafeMutableBytes { bytes in
                bytes.storeBytes(of: UInt32(8), toByteOffset: 0, as: UInt32.self)    // num_elements
                bytes.storeBytes(of: UInt32(2), toByteOffset: 4, as: UInt32.self)    // num_channels
                bytes.storeBytes(of: UInt32(4), toByteOffset: 8, as: UInt32.self)    // elements_per_channel
                bytes.storeBytes(of: Float(0.5), toByteOffset: 12, as: Float.self)   // global_scale
                bytes.storeBytes(of: Int8(0), toByteOffset: 16, as: Int8.self)       // global_zero_point
                bytes.storeBytes(of: UInt8(2), toByteOffset: 17, as: UInt8.self)     // quantization_type: per channel
                bytes.storeBytes(of: UInt8(8), toByteOffset: 18, as: UInt8.self)     // bit_width
                // byte 19 was padding: zero
            }
            let rawParameters = raw
            let rawCodes = try self.buffer([Int8](repeating: 99, count: 8), device)
            let shaders = try await context.shaderCompiler.getDefaultLibrary()
            let function = try XCTUnwrap(shaders.makeFunction(name: "quantize_int8_kernel"))
            let pipeline = try await device.makeComputePipelineStateViaDescriptor(function: function)
            try await context.executeAndWait { _, encoder in
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(input, offset: 0, index: 0)
                encoder.setBuffer(rawCodes, offset: 0, index: 1)
                encoder.setBuffer(scales, offset: 0, index: 2)
                encoder.setBuffer(zeroPoints, offset: 0, index: 3)
                rawParameters.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: 20, index: 4) }
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 8, height: 1, depth: 1))
            }
            XCTAssertEqual(KNNBuffers.read(rawCodes, as: Int8.self, count: 8), [-3, -2, -1, 0, -1, 1, 3, 5],
                           "\(library): direct dispatch with zero padding and both buffers")
        }
    }

    // MARK: - L2 normalization

    /// `L2NormalizationKernel` with no norms buffer: `normalize(storeNorms: false)`, `encode(norms: nil)` and
    /// `encodeInPlace(norms: nil)` bind the kernel's stand-in and clear the shader's `store_norms`, whatever
    /// the caller's parameters say, so the stand-in is never written.
    ///
    /// The rows have one nonzero entry each, so every summation order gives the same norm and the outputs
    /// of the specialised kernels (512, 768, 1536), the general kernel (100) and the in-place kernel can be
    /// compared bit for bit with a run that does store norms.
    ///
    /// Besides the abort under `MTL_DEBUG_LAYER=1`, this test fails in any run if `store_norms` reaches the
    /// shader set while the stand-in is bound: the stand-in then holds the norms and is no longer intact.
    func testL2NormalizationWithoutNorms() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await L2NormalizationKernel(context: context)
            let device = context.device.rawDevice

            for dimension in [100, 512, 768, 1536] {
                let label = "\(library), dimension \(dimension)"
                var rows = [[Float]](repeating: [Float](repeating: 0, count: dimension), count: 3)
                rows[0][0] = 4
                rows[1][1] = -8
                let flat = rows.flatMap { $0 }
                var expected = rows
                expected[0][0] = 1
                expected[1][1] = -1

                // 1. With norms: the reference for the runs without.
                let withNorms = try await kernel.normalize(rows, storeNorms: true)
                let reference = withNorms.asArrays().flatMap { $0 }
                XCTAssertEqual(reference.count, flat.count, label)
                for (index, value) in reference.enumerated() where abs(value - expected.flatMap { $0 }[index]) > 1e-6 {
                    XCTFail("\(label): element \(index) is \(value), expected \(expected.flatMap { $0 }[index])")
                    break
                }
                let norms = try XCTUnwrap(withNorms.normsAsArray(), "\(label): norms were asked for")
                XCTAssertEqual(norms.count, 3, label)
                if norms.count == 3 {
                    XCTAssertEqual(norms[0], 4, accuracy: 4e-6, "\(label): norm of row 0")
                    XCTAssertEqual(norms[1], 8, accuracy: 8e-6, "\(label): norm of row 1")
                    XCTAssertEqual(norms[2], 0, "\(label): norm of the zero row")
                }
                let referenceBits = reference.map(\.bitPattern)

                // 2. The array entry without norms.
                let without = try await kernel.normalize(rows, storeNorms: false)
                XCTAssertNil(without.norms, "\(label): no norms were asked for")
                XCTAssertEqual(without.asArrays().flatMap { $0 }.map(\.bitPattern), referenceBits,
                               "\(label): normalize without norms")

                // 3. encode with no norms buffer, although the parameters ask for norms.
                let input = try self.buffer(flat, device)
                let output = try self.buffer([Float](repeating: -12345, count: flat.count), device)
                let asking = L2NormalizationParameters(numVectors: 3, dimension: dimension, storeNorms: true)
                try await context.executeAndWait { _, encoder in
                    kernel.encode(into: encoder, input: input, output: output, norms: nil, parameters: asking)
                }
                XCTAssertEqual(self.floats(output, flat.count).map(\.bitPattern), referenceBits,
                               "\(label): encode with no norms buffer")

                // 4. encodeInPlace, without and with a norms buffer.
                let inPlace = try self.buffer(flat, device)
                try await context.executeAndWait { _, encoder in
                    kernel.encodeInPlace(into: encoder, vectors: inPlace, norms: nil, parameters: asking)
                }
                XCTAssertEqual(self.floats(inPlace, flat.count).map(\.bitPattern), referenceBits,
                               "\(label): encodeInPlace with no norms buffer")
                let inPlaceWith = try self.buffer(flat, device)
                let inPlaceNorms = try self.buffer([Float](repeating: -12345, count: 4), device)
                try await context.executeAndWait { _, encoder in
                    kernel.encodeInPlace(into: encoder, vectors: inPlaceWith, norms: inPlaceNorms, parameters: asking)
                }
                XCTAssertEqual(self.floats(inPlaceWith, flat.count).map(\.bitPattern), referenceBits,
                               "\(label): encodeInPlace with a norms buffer")
                XCTAssertEqual(self.floats(inPlaceNorms, 4).map(\.bitPattern), (norms + [-12345]).map(\.bitPattern),
                               "\(label): encodeInPlace writes the same norms, and nothing past them")

                XCTAssertTrue(AbsentBufferStandIn.isIntact(kernel.absentNormsBuffer),
                              "\(label): something wrote the stand-in bound in place of a norms buffer")
            }
        }
    }

    // MARK: - Parallel reduction

    /// `ParallelReductionKernel` on passes that have no index buffer to read or to write: the first pass of
    /// every reduction has no input indices, and a reduction that returns no index has no output indices.
    /// The kernel binds its stand-in for both and tells the shader, so the stand-in is neither read nor
    /// written.
    ///
    /// Besides the abort under `MTL_DEBUG_LAYER=1`, this test fails in any run if the shader reads indices
    /// from the stand-in (the planted positions come back as garbage) or writes indices into it (the
    /// stand-in is no longer intact).
    func testParallelReductionWithoutIndexBuffers() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await ParallelReductionKernel(context: context)
            for operation in [Metal4ReductionOperation.argMin, .argMax] {
                let result = try await kernel.reduce([Float(7)], operation: operation)
                XCTAssertEqual(result.index, 0, library)
                XCTAssertEqual(result.value.bitPattern, Float(7).bitPattern, library)
            }
        }
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await ParallelReductionKernel(context: context)
            let device = context.device.rawDevice

            // (element count, where the one minimum is planted, where the two equal maxima are planted)
            for (count, minimumAt, maximaAt) in [(70_000, 61_234, [3, 40_000]), (300, 123, [3, 250])] {
                let label = "\(library), \(count) elements"
                var values = (0..<count).map { Float(($0 * 7919) % 100) }
                values[minimumAt] = -5
                for index in maximaAt { values[index] = 2000 }
                // Every value is an integer and the total is far below 2^24, so every partial sum is exact
                // in Float32 and the order of addition cannot change the result.
                let exactSum = values.reduce(0) { $0 + Int($1) }
                XCTAssertLessThan(values.reduce(0) { $0 + abs(Int($1)) }, 1 << 24, label)

                let sum = try await kernel.reduce(values, operation: .sum)
                XCTAssertEqual(sum.value, Float(exactSum), "\(label): sum")
                XCTAssertNil(sum.index, "\(label): sum has no index")
                if count == 70_000 {
                    XCTAssertGreaterThanOrEqual(sum.passes, 2, "\(label): this size is meant to take a pass with input indices")
                }
                let minimum = try await kernel.reduce(values, operation: .minimum)
                XCTAssertEqual(minimum.value, -5, "\(label): minimum")
                let maximum = try await kernel.reduce(values, operation: .maximum)
                XCTAssertEqual(maximum.value, 2000, "\(label): maximum")

                let argMin = try await kernel.reduce(values, operation: .argMin)
                XCTAssertEqual(argMin.value, -5, "\(label): argMin value")
                XCTAssertEqual(argMin.index, minimumAt, "\(label): argMin index")
                let argMax = try await kernel.reduce(values, operation: .argMax)
                XCTAssertEqual(argMax.value, 2000, "\(label): argMax value")
                XCTAssertEqual(argMax.index, maximaAt.min(), "\(label): argMax index, the smaller of the tie")
            }

            // One element: no pass runs and the value is read back as it is.
            let single = try await kernel.reduce([Float(7)], operation: .argMin)
            XCTAssertEqual(single.value, 7, "\(library): one element")
            XCTAssertEqual(single.passes, 0, "\(library): one element takes no pass")

            XCTAssertTrue(AbsentBufferStandIn.isIntact(kernel.absentIndicesBuffer),
                          "\(library): something wrote the stand-in bound in place of an index buffer")

            // A direct dispatch of a later pass with the parameter bytes as a caller wrote them before the
            // flag had a name: zeros where the padding was, and both index buffers bound. Zero means
            // "present", so the bound indices are used: the two smallest values tie at indices 30 and 20,
            // and 20 wins. Positions would have given 1.
            var raw = [UInt8](repeating: 0, count: 16)
            raw.withUnsafeMutableBytes { bytes in
                bytes.storeBytes(of: UInt32(4), toByteOffset: 0, as: UInt32.self)          // num_elements
                bytes.storeBytes(of: UInt32(1), toByteOffset: 4, as: UInt32.self)          // stride
                bytes.storeBytes(of: UInt8(4), toByteOffset: 8, as: UInt8.self)            // operation: argMin
                bytes.storeBytes(of: UInt8(1), toByteOffset: 9, as: UInt8.self)            // return_index
                // bytes 10 and 11 were padding: zero
                bytes.storeBytes(of: Float.infinity, toByteOffset: 12, as: Float.self)     // initial_value
            }
            let rawParameters = raw
            let rawValues = try self.buffer([Float(5), 1, 1, 7], device)
            let rawIndices = try self.buffer([UInt32(40), 30, 20, 10], device)
            let rawOutValue = try self.buffer([Float(-12345)], device)
            let rawOutIndex = try self.buffer([UInt32(0xDEAD_BEEF)], device)
            let shaders = try await context.shaderCompiler.getDefaultLibrary()
            let function = try XCTUnwrap(shaders.makeFunction(name: "parallel_reduce_kernel"))
            let pipeline = try await device.makeComputePipelineStateViaDescriptor(function: function)
            try await context.executeAndWait { _, encoder in
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(rawValues, offset: 0, index: 0)
                encoder.setBuffer(rawIndices, offset: 0, index: 1)
                encoder.setBuffer(rawOutValue, offset: 0, index: 2)
                encoder.setBuffer(rawOutIndex, offset: 0, index: 3)
                rawParameters.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: 16, index: 4) }
                encoder.setThreadgroupMemoryLength(32 * 8, index: 0)
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            XCTAssertEqual(self.floats(rawOutValue, 1), [1], "\(library): direct dispatch, value")
            XCTAssertEqual(KNNBuffers.read(rawOutIndex, as: UInt32.self, count: 1), [20],
                           "\(library): direct dispatch with zero padding and both index buffers")
        }
    }

    // MARK: - Warp and batch selection

    /// `WarpOptimizedSelectionKernel` with no values buffer: `execute` and `executeBatch` with
    /// `includeValues: false`, and the three raw entries with `outputValues: nil`. Each allocates a scratch
    /// buffer of the full output size and binds it, so the shaders write values somewhere and need no flag.
    ///
    /// The input is the exact distance matrix of an integer fixture with ties and duplicates, so the
    /// selected indices can be compared with the reference bit for bit.
    func testSelectionScratchIncludesEveryBatch() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await WarpOptimizedSelectionKernel(context: context)
            for k in [33, 128] {
                let scratch = try kernel.valuesBinding(nil, batchSize: 2, queryCount: 5, k: k, label: "scratch size check")
                XCTAssertEqual(scratch.length, 2 * 5 * k * MemoryLayout<Float>.stride, library)
            }
        }
    }

    func testSelectionWithoutValues() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await WarpOptimizedSelectionKernel(context: context)
            let device = context.device.rawDevice
            let queryCount = 5, candidateCount = 150
            let rows = KNNReference.exactSortedRows(.exactIntegers(
                queryCount: queryCount, datasetCount: candidateCount, dimension: 64, selfJoin: false, seed: 31))
            // The matrix the reference rows were sorted from, [query][candidate].
            var matrix = [[Float]](repeating: [Float](repeating: 0, count: candidateCount), count: queryCount)
            for (query, row) in rows.enumerated() {
                for entry in row { matrix[query][Int(entry.index)] = entry.distance }
            }
            let distances = try KNNBuffers.make(matrix, device: device)
            func expected(_ k: Int) -> [UInt32] { KNNReference.flatTopK(rows, k: k).indices }
            let indicesOnly = Metal4WarpSelectionConfig(mode: .ascending, includeValues: false)

            // Two distinct batches make omitting the batch factor from scratch size observable.
            let secondMatrix = matrix.map { Array($0.reversed()) }
            let batchDistances = try KNNBuffers.make(matrix + secondMatrix, device: device)
            func expectedBatches(_ k: Int) -> [UInt32] {
                (matrix + secondMatrix).flatMap { row in
                    row.enumerated().sorted { ($0.element, $0.offset) < ($1.element, $1.offset) }
                        .prefix(k).map { UInt32($0.offset) }
                }
            }
            // execute and executeBatch, with no values wanted
            for k in [8, 32] {
                let result = try await kernel.execute(
                    distances: distances, queryCount: queryCount, candidateCount: candidateCount, k: k, config: indicesOnly)
                XCTAssertNil(result.values, "\(library), execute, k \(k): no values were asked for")
                KNNAssert.same(KNNBuffers.read(result.indices, as: UInt32.self, count: queryCount * k), expected(k),
                               k: k, "\(library), execute, k \(k)")
            }
            for k in [33, 128] {
                let result = try await kernel.executeBatch(
                    distances: batchDistances, batchSize: 2, queryCount: queryCount, candidateCount: candidateCount, k: k,
                    config: indicesOnly)
                XCTAssertNil(result.values, "\(library), executeBatch, k \(k): no values were asked for")
                KNNAssert.same(KNNBuffers.read(result.indices, as: UInt32.self, count: 2 * queryCount * k), expectedBatches(k),
                               k: k, "\(library), executeBatch, k \(k)")
            }

            // The three raw entries on a caller's encoder, with two canary rows after the indices.
            for (entry, k) in [("encodeWarp", 8), ("encodeBatch", 33), ("encode", 8), ("encode", 33)] {
                let slots = queryCount * k * (entry == "encodeBatch" ? 2 : 1)
                let indices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: slots + 2 * k, device: device)
                try await context.executeAndWait { _, encoder in
                    switch entry {
                    case "encodeWarp":
                        try kernel.encodeWarp(
                            into: encoder, distances: distances, outputIndices: indices, outputValues: nil,
                            queryCount: queryCount, candidateCount: candidateCount, k: k)
                    case "encodeBatch":
                        try kernel.encodeBatch(
                            into: encoder, distances: batchDistances, outputIndices: indices, outputValues: nil,
                            batchSize: 2, queryCount: queryCount, candidateCount: candidateCount, k: k)
                    default:
                        try kernel.encode(
                            into: encoder, distances: distances, outputIndices: indices, outputValues: nil,
                            queryCount: queryCount, candidateCount: candidateCount, k: k)
                    }
                }
                let read = KNNBuffers.read(indices, as: UInt32.self, count: slots + 2 * k)
                KNNAssert.same(Array(read.prefix(slots)), entry == "encodeBatch" ? expectedBatches(k) : expected(k), k: k, "\(library), \(entry), k \(k)")
                XCTAssertEqual(Array(read.suffix(2 * k)), [UInt32](repeating: 0xDEAD_BEEF, count: 2 * k),
                               "\(library), \(entry), k \(k): index canaries")
            }

            // Descending: the indices without a values buffer are the indices with one.
            let withValues = try await kernel.execute(
                distances: distances, queryCount: queryCount, candidateCount: candidateCount, k: 8,
                config: Metal4WarpSelectionConfig(mode: .descending, includeValues: true))
            let without = try await kernel.execute(
                distances: distances, queryCount: queryCount, candidateCount: candidateCount, k: 8,
                config: Metal4WarpSelectionConfig(mode: .descending, includeValues: false))
            XCTAssertNotNil(withValues.values, "\(library), descending: values were asked for")
            XCTAssertNil(without.values, "\(library), descending: no values were asked for")
            XCTAssertEqual(KNNBuffers.read(without.indices, as: UInt32.self, count: queryCount * 8),
                           KNNBuffers.read(withValues.indices, as: UInt32.self, count: queryCount * 8),
                           "\(library), descending: the same indices with and without a values buffer")

            // A shape with nothing to select is refused before the encoder is touched: there is no scratch
            // buffer of zero bytes, and a dispatch over zero queries does nothing a caller could want.
            for (queries, k) in [(0, 8), (queryCount, 0)] {
                let poisoned = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: 16, device: device)
                let refusal = try RefusedEncode.commit(on: context) { encoder in
                    try kernel.encodeWarp(
                        into: encoder, distances: distances, outputIndices: poisoned, outputValues: nil,
                        queryCount: queries, candidateCount: candidateCount, k: k)
                }
                if let error = refusal as? VectorError {
                    XCTAssertEqual(error.kind, .invalidData, "\(library), \(queries) queries, k \(k): \(error)")
                } else {
                    XCTFail("\(library), \(queries) queries, k \(k): encodeWarp must throw, got \(String(describing: refusal))")
                }
                XCTAssertEqual(KNNBuffers.read(poisoned, as: UInt32.self, count: 16),
                               [UInt32](repeating: 0xDEAD_BEEF, count: 16),
                               "\(library), \(queries) queries, k \(k): nothing was encoded")
            }
        }
    }
}
