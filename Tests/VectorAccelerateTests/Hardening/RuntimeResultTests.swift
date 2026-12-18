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
    private func makeContext(poolLimit: Int? = nil) async throws -> Metal4Context {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context(configuration: .init(maxBufferPoolMemory: poolLimit))
        guard context.bufferFactory.hasUnifiedMemory, context.device.rawDevice.maxBufferLength >= 1024 else {
            throw XCTSkip("Requires shared buffers and the smallest pool bucket")
        }
        return context
    }

    private func checkFitPipelines(_ context: Metal4Context, dimension: Int = 4) async throws {
        let device = context.device.rawDevice
        let library = try await context.shaderCompiler.getDefaultLibrary()
        guard FusedL2TopKKernel.fusedRouteCanServe(dimension: dimension, k: 1) else {
            throw XCTSkip("Assignment fallback shape unavailable")
        }
        let rowBytes = dimension * MemoryLayout<Float>.stride
        let availableBytes = device.maxThreadgroupMemoryLength / 16 * 16
        let tileCapacity = max(1, min(32, availableBytes / rowBytes))
        let tileBytes = (tileCapacity * rowBytes + 15) / 16 * 16
        let launches = [
            ("kmeans_assign_points", 32, tileBytes),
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
        let dimension = try XCTUnwrap(centers.first?.count)
        guard result.numVectors == labels.count, result.numClusters == centers.count, result.dimension == dimension,
              identities.count == 3, identities.isDisjoint(with: live) else {
            throw InvalidResult.shapeOrAlias
        }
        _ = await pool.getStatistics() // Drain pending returns before checking live leases.
        let lengths = [centers.count * dimension * MemoryLayout<Float>.stride,
                       labels.count * MemoryLayout<UInt32>.stride, centers.count * MemoryLayout<UInt32>.stride]
        for (index, bytes) in lengths.enumerated() {
            let buffer = outputs[index]
            guard owners[index].buffer === buffer, buffer.storageMode == .shared, buffer.length >= bytes,
                  await pool.holds(owners[index]) else { throw InvalidResult.unownedOrUnreadable }
        }
        XCTAssertEqual(result.iterations, 2)
        XCTAssertTrue(result.converged)
        checkRows(result.extractCentroids(), centers)
        XCTAssertEqual(result.extractAssignments(), labels)
        let counts = labels.reduce(into: Array(repeating: 0, count: centers.count)) { $0[$1] += 1 }
        XCTAssertEqual(result.extractClusterCounts(), counts)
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

    func testFitReusesInitialCentroidBucket() async throws {
        // The 64 KiB vector bucket and three 16 KiB centroid buckets leave room for labels,
        // distances and counts. A fourth centroid bucket would fill the entire 128 KiB pool.
        let limit = 128 * 1024
        let context = try await makeContext(poolLimit: limit)
        guard context.device.rawDevice.maxBufferLength >= 64 * 1024 else { throw XCTSkip("Vector bucket too large") }
        let dimension = 64
        try await checkFitPipelines(context, dimension: dimension)
        let pipeline = try await KMeansPipeline(
            context: context, configuration: .init(numClusters: 17, dimension: dimension, maxIterations: 2)
        )
        func row(_ value: Int) -> [Float] { Array(repeating: Float(value), count: dimension) }
        let starts = (0..<17).map { row(16 * $0) }
        let rows = (0..<68).map { row(16 * ($0 / 4) + 2 * ($0 % 4)) }
        let result = try await pipeline.fit(vectors: rows, initialCentroids: starts)
        let stats = await context.bufferPool.getStatistics()
        XCTAssertEqual(stats.maxMemoryLimit, limit)
        _ = try await checkFit(result, pool: context.bufferPool, excluding: [],
                               centers: (0..<17).map { row(16 * $0 + 3) }, labels: (0..<68).map { $0 / 4 })
    }

    func testSeededBufferBoundedPool() async throws {
        let limit = 34 * 1024
        let context = try await makeContext(poolLimit: limit)
        guard context.device.rawDevice.maxBufferLength >= 16 * 1024 else { throw XCTSkip("Vector bucket too large") }
        let dimension = 320
        try await checkFitPipelines(context, dimension: dimension)
        let pipeline = try await KMeansPipeline(
            context: context, configuration: .init(numClusters: 1, dimension: dimension, maxIterations: 2)
        )
        // Every possible initial row differs from the mean, so the first update must move the centroid.
        let values: [Float] = [0, 2, 4, 6]
        let rows = values.flatMap { Array(repeating: $0, count: dimension) }
        let input = try await context.getBuffer(for: rows)
        defer { withExtendedLifetime(input) {} }
        let result = try await pipeline.fit(vectors: input.buffer, numVectors: values.count)
        let stats = await context.bufferPool.getStatistics()
        XCTAssertEqual(stats.maxMemoryLimit, limit)
        _ = try await checkFit(result, pool: context.bufferPool, excluding: [ObjectIdentifier(input.buffer)],
                               centers: [Array(repeating: 3, count: dimension)], labels: [0, 0, 0, 0])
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
