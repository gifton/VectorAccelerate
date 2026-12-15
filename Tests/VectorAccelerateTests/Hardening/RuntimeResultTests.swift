import Metal
import Synchronization
import XCTest
@testable import VectorAccelerate

private extension BufferPool {
    func holds(_ token: BufferToken) -> Bool {
        isBufferInUse(token.buffer)
    }
}

/// Device-only controls. Host completion and lease models live in CommandPublicationTests.
final class RuntimeResultTests: XCTestCase {
    private func makeContext() async throws -> Metal4Context {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        guard context.bufferFactory.hasUnifiedMemory, context.device.rawDevice.maxBufferLength >= 1024 else {
            throw XCTSkip("Requires shared buffers and the smallest pool bucket")
        }
        return context
    }

    private func checkFitPipelines(_ context: Metal4Context) async throws {
        let device = context.device.rawDevice
        let library = try await context.shaderCompiler.getDefaultLibrary()
        guard FusedL2TopKKernel.fusedRouteCanServe(dimension: 4, k: 1) else {
            throw XCTSkip("Assignment fallback shape unavailable")
        }
        let launches = [
            ("kmeans_assign_points", 32, 32 * 4 * MemoryLayout<Float>.stride),
            ("kmeans_update_accumulate", 128, 0),
            ("kmeans_update_normalize", 128, 0),
            ("fused_l2_topk", 256, 0)
        ]
        for (name, threads, dynamicBytes) in launches {
            let function = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try await device.makeComputePipelineStateViaDescriptor(function: function)
            guard pipeline.threadExecutionWidth == 32,
                  threads <= device.maxThreadsPerThreadgroup.width,
                  threads <= pipeline.maxTotalThreadsPerThreadgroup,
                  pipeline.staticThreadgroupMemoryLength + dynamicBytes <= device.maxThreadgroupMemoryLength else {
                throw XCTSkip("Unsupported launch for \(name)")
            }
        }
    }

    private func checkRows(_ actual: [[Float]], _ expected: [[Float]]) {
        XCTAssertEqual(actual.count, expected.count)
        for (row, reference) in zip(actual, expected) {
            XCTAssertEqual(row.count, reference.count)
            for (value, target) in zip(row, reference) {
                XCTAssertEqual(value, target, accuracy: 1e-6)
            }
        }
    }

    private func checkFit(
        _ result: KMeansResult, pool: BufferPool, excluding live: Set<ObjectIdentifier>,
        centers: [[Float]], labels: [Int]
    ) async throws -> Set<ObjectIdentifier> {
        defer { withExtendedLifetime(result) {} }
        let owners = try [
            XCTUnwrap(result.centroidsToken),
            XCTUnwrap(result.assignmentsToken, "This control requires tiled assignment"),
            XCTUnwrap(result.clusterCountsToken)
        ]
        let outputs = [result.centroids, result.assignments, result.clusterCounts]
        let identities = Set(outputs.map { ObjectIdentifier($0) })
        guard result.numVectors == 4, result.numClusters == 2, result.dimension == 4,
              identities.count == 3, identities.isDisjoint(with: live) else {
            throw InvalidResult.shapeOrAlias
        }
        _ = await pool.getStatistics() // Drain pending returns before checking live leases.
        for (index, bytes) in [32, 16, 8].enumerated() {
            let buffer = outputs[index]
            guard owners[index].buffer === buffer, buffer.storageMode == .shared, buffer.length >= bytes,
                  await pool.holds(owners[index]) else { throw InvalidResult.unownedOrUnreadable }
        }
        XCTAssertEqual(result.iterations, 2)
        XCTAssertTrue(result.converged)
        checkRows(result.extractCentroids(), centers)
        XCTAssertEqual(result.extractAssignments(), labels)
        XCTAssertEqual(result.extractClusterCounts(), [2, 2])
        return identities
    }

    private enum InvalidResult: Error {
        case shapeOrAlias
        case unownedOrUnreadable
    }

    func testFitKeepsBothResultsOwned() async throws {
        let context = try await makeContext()
        try await checkFitPipelines(context)
        let pipeline = try await KMeansPipeline(
            context: context, configuration: .init(numClusters: 2, dimension: 4, maxIterations: 2)
        )
        let rows: [[Float]] = [[0, 0, 0, 0], [2, 0, 0, 0], [10, 0, 0, 0], [12, 0, 0, 0]]
        let starts = [rows[0], rows[2]]
        let means: [[Float]] = [[1, 0, 0, 0], [11, 0, 0, 0]]
        let vectors = try await context.getBuffer(for: rows.flatMap { $0 })
        let initial = try await context.getBuffer(for: starts.flatMap { $0 })
        defer { withExtendedLifetime((vectors, initial)) {} }
        let inputs: Set = [ObjectIdentifier(vectors.buffer), ObjectIdentifier(initial.buffer)]
        let first = try await pipeline.fit(vectors: vectors.buffer, numVectors: 4, initialCentroids: initial.buffer)
        defer { withExtendedLifetime(first) {} }
        let original = try await checkFit(first, pool: context.bufferPool, excluding: inputs,
                                          centers: means, labels: [0, 0, 1, 1])

        let second = try await pipeline.fit(vectors: rows, initialCentroids: starts.reversed())
        defer { withExtendedLifetime(second) {} }
        let other = try await checkFit(second, pool: context.bufferPool, excluding: inputs.union(original),
                                       centers: means.reversed(), labels: [1, 1, 0, 0])
        let retained = try await checkFit(first, pool: context.bufferPool, excluding: inputs.union(other),
                                          centers: means, labels: [0, 0, 1, 1])
        XCTAssertEqual(retained, original)
    }

    func testSingleSeedAndIndependentRawCopy() async throws {
        let context = try await makeContext()
        let kernel = try await KMeansPlusPlusKernel(context: context)
        let row: [Float] = [3, -4, 5, 6]
        let input = try await context.getBuffer(for: row)
        defer { withExtendedLifetime(input) {} }
        let seed = try await kernel.seed(from: input.buffer, numVectors: 1, dimension: 4, k: 1)
        defer { withExtendedLifetime(seed) {} }
        XCTAssertEqual(seed.indices, [0])
        let raw = try await kernel.selectCentroidsBuffer(from: input.buffer, numVectors: 1, dimension: 4, k: 1)
        defer { withExtendedLifetime(raw) {} }
        let pooled = seed.centroids.buffer
        guard raw !== pooled, raw !== input.buffer, pooled !== input.buffer,
              raw.length == 16, raw.storageMode == .shared, pooled.length >= 16, pooled.storageMode == .shared,
              raw.length < MetalBufferFactory.selectBucketSize(for: 16),
              await context.bufferPool.holds(seed.centroids) else { throw InvalidResult.unownedOrUnreadable }
        for buffer in [pooled, raw] {
            let values = buffer.contents().bindMemory(to: Float.self, capacity: row.count)
            checkRows([Array(UnsafeBufferPointer(start: values, count: row.count))], [row])
        }
    }

    func testContextCancellationAndNextValue() async throws {
        let context = try await makeContext()
        for blit in [false, true] {
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    // Retain the command during encode. Only inspect its status after the wait returns.
                    let submitted = Mutex<UnsafeSendable<any MTLCommandBuffer>?>(nil)
                    let cancel: @Sendable (any MTLCommandBuffer) -> Void = { command in
                        submitted.withLock { $0 = command.uncheckedSendable }
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                    do {
                        if blit {
                            try await context.executeBlitAndWait { command, _ in cancel(command) }
                        } else {
                            try await context.executeAndWait { command, _ in cancel(command) }
                        }
                        XCTFail("Expected cancellation after submission")
                    } catch is CancellationError {
                        XCTAssertEqual(submitted.withLock { $0?.value.status }, .completed)
                    }
                }
                try await group.waitForAll()
            }
            let next = try await context.execute { _, _ in 37 }
            XCTAssertEqual(next, 37)
        }
    }

    func testBatchProjectionReadback() async throws {
        let context = try await makeContext()
        let device = context.device.rawDevice
        let limits = device.maxThreadsPerThreadgroup
        for (name, threads) in [("batch_projection_kernel", 4), ("batch_normalize_kernel", 2)] {
            let pipeline = try await context.getPipeline(functionName: name)
            guard limits.width >= 2, limits.height >= 2, pipeline.maxTotalThreadsPerThreadgroup >= threads,
                  pipeline.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                  MemoryLayout<LearnedDistanceKernel.ProjectionParameters>.size == 20 else {
                throw XCTSkip("Unsupported projection launch or arguments")
            }
        }
        let kernel = try await LearnedDistanceKernel(context: context)
        let projection = try await kernel.createProjection(from: [1, 0, 1, 0, 0, 1, 0, 1], inputDim: 4, outputDim: 2)
        defer { withExtendedLifetime(projection) {} }
        let vectors: [[Float]] = [[2, 2, 1, 2], [-5, 1, 1, 2]]
        let result = try await kernel.projectBatch(vectors: vectors, projection: projection)
        checkRows(result, [[3, 4], [-4, 3]])
        let unit = try await kernel.projectBatch(vectors: vectors, projection: projection, normalize: true)
        checkRows(unit, [[0.6, 0.8], [-0.8, 0.6]])
    }
}
