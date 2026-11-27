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
}
