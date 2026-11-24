//
//  FusedL2TopKRouteMatrixTests.swift
//  VectorAccelerateTests
//
//  The test matrix of the consumer port's work order, item 3.1: every dimension and `k` the kernel now
//  serves, on every kernel route, on every library the build ships.
//
//  What changed. `FusedL2TopKParameters.init` rejected every dimension above 768, so nothing had ever run
//  the all-pairs distance kernel (`l2_distance_kernel`) or the three two-pass routes above 768 dimensions,
//  nor the two-pass selectors at a `k` of 8 and below, which the fused route always took. The limit now
//  belongs to the fused route alone. These tests are what stands where the guard stood.
//
//  The matrix:
//    dimension  767, 768, 769, 1,024, 1,536, 4,096
//    k          1, 8, 9, 32, 33, 128
//    shape      5 queries × 150 rows; a self-join of 40 rows; 3 queries × 5 rows (k above 5 pads)
//    guardrail  the default (no chunking); chunk-forcing with the GPU merge; chunk-forcing with the CPU merge
//    distances  asked for, and not
//  Chunk-forcing guardrails are sized per shape so the last chunk is a short tail: 740 bytes gives
//  chunks of 37 rows and a tail of 2; 2,080 gives 13 and a tail of 1; 24 gives 2 and a tail of 1.
//
//  Expected routes are written from the specification's literals (768, 8, 32), not from the library's
//  constants, and each result's reported route is also held equal to the public route query.
//
//  Two references, for two different claims (see Utilities/FusedL2TopKTestSupport.swift):
//    - integer fixtures, exact in Float32, compared bit for bit: this is the ordering test, with ties and
//      duplicate rows in the data;
//    - random fixtures, compared with a Double reference under the stated summation bound.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FusedL2TopKRouteMatrixTests: XCTestCase {

    // MARK: - The matrix

    static let dimensions = [767, 768, 769, 1024, 1536, 4096]
    static let ks = [1, 8, 9, 32, 33, 128]

    struct Shape {
        let name: String
        let queryCount: Int
        let datasetCount: Int
        let selfJoin: Bool
        /// A guardrail below this shape's distance matrix, chosen so the last chunk is a short tail.
        let chunkingBytes: Int
    }

    static let shapes = [
        Shape(name: "5x150", queryCount: 5, datasetCount: 150, selfJoin: false, chunkingBytes: 740),
        Shape(name: "self-join 40", queryCount: 40, datasetCount: 40, selfJoin: true, chunkingBytes: 2080),
        Shape(name: "3x5", queryCount: 3, datasetCount: 5, selfJoin: false, chunkingBytes: 24),
    ]

    enum Guardrail: String, CaseIterable {
        case unchunked = "default"
        case chunkedGPUMerge = "chunked, GPU merge"
        case chunkedCPUMerge = "chunked, CPU merge"

        func config(chunkingBytes: Int, includeDistances: Bool) -> Metal4FusedL2Config {
            switch self {
            case .unchunked:
                return Metal4FusedL2Config(includeDistances: includeDistances)
            case .chunkedGPUMerge:
                return Metal4FusedL2Config(
                    includeDistances: includeDistances, maxDistanceMatrixBytes: chunkingBytes,
                    preferGPUMergeInChunkedFallback: true)
            case .chunkedCPUMerge:
                return Metal4FusedL2Config(
                    includeDistances: includeDistances, maxDistanceMatrixBytes: chunkingBytes,
                    preferGPUMergeInChunkedFallback: false)
            }
        }
    }

    /// The route the specification gives a cell. The literals are the specification's, on purpose.
    static func expectedRoute(dimension: Int, k: Int, guardrail: Guardrail) -> FusedL2TopKRoute {
        if dimension <= 768 && k <= 8 { return .fused }
        switch guardrail {
        case .unchunked: return k <= 32 ? .twoPassWarpSelection : .twoPassStandardSelection
        case .chunkedGPUMerge: return .chunkedGPUMerge
        case .chunkedCPUMerge: return .chunkedCPUMerge
        }
    }

    /// Stops a matrix loop once a test has failed often enough to be understood.
    private var hasFailedEnough: Bool { (testRun?.failureCount ?? 0) >= 12 }

    private func exactCase(_ shape: Shape, dimension: Int, device: any MTLDevice) throws -> KNNExactCase {
        try KNNExactCase(
            fixture: .exactIntegers(
                queryCount: shape.queryCount, datasetCount: shape.datasetCount, dimension: dimension,
                selfJoin: shape.selfJoin, seed: UInt64(dimension)),
            device: device)
    }

    // MARK: - Exact fixtures: ordering, ties, duplicates, padding

    func testExactFixturesMatchTheCPUReferenceOnEveryRoute() async throws {
        var routesSeen = Set<FusedL2TopKRoute>()
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for dimension in Self.dimensions {
                for shape in Self.shapes {
                    let exact = try exactCase(shape, dimension: dimension, device: context.device.rawDevice)
                    for k in Self.ks {
                        for guardrail in Guardrail.allCases {
                            for includeDistances in [true, false] {
                                if hasFailedEnough { return }
                                let route = Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail)
                                routesSeen.insert(route)
                                try await exact.assertExecuteMatchesReference(
                                    kernel: kernel, k: k,
                                    config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: includeDistances),
                                    expectedRoute: route,
                                    "\(library), d \(dimension), k \(k), \(shape.name), \(guardrail.rawValue), distances \(includeDistances)")
                            }
                        }
                    }
                }
            }
        }
        XCTAssertEqual(routesSeen, Set(FusedL2TopKRoute.allCases), "the matrix did not reach every kernel route")
    }

    // MARK: - Random fixtures: a Double reference under the stated bound

    func testRandomInputsMatchADoubleReferenceWithinTheSummationBound() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for dimension in Self.dimensions {
                for shape in Self.shapes {
                    let random = try KNNRandomCase(
                        fixture: .randomUniform(
                            queryCount: shape.queryCount, datasetCount: shape.datasetCount, dimension: dimension,
                            selfJoin: shape.selfJoin, seed: UInt64(dimension) &* 31 &+ 7),
                        device: context.device.rawDevice)
                    for k in Self.ks {
                        for guardrail in Guardrail.allCases {
                            if hasFailedEnough { return }
                            let route = Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail)
                            let label = "\(library), d \(dimension), k \(k), \(shape.name), \(guardrail.rawValue)"

                            let withDistances = try await random.assertExecuteWithinBound(
                                kernel: kernel, k: k,
                                config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: true),
                                expectedRoute: route, label)
                            // Leaving the distances out must not change which rows come back.
                            let indicesOnly = try await random.assertExecuteWithinBound(
                                kernel: kernel, k: k,
                                config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: false),
                                expectedRoute: route, "\(label), indices only")
                            KNNAssert.same(indicesOnly, withDistances, k: k, "\(label): indices with and without distances")
                        }
                    }
                }
            }
        }
    }

    // MARK: - Ties

    /// 150 identical rows: every distance is equal, so the order is the index rule alone. In the chunked
    /// routes the ties also cross chunk boundaries, where the merge has to keep them in global index order.
    func testAllEqualDistancesAreOrderedByIndexOnEveryRoute() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for dimension in [768, 769] {
                let fixture = KNNFixture(
                    queries: [[Float]](repeating: [Float](repeating: 2, count: dimension), count: 5),
                    dataset: [[Float]](repeating: [Float](repeating: 1, count: dimension), count: 150))
                let exact = try KNNExactCase(fixture: fixture, device: context.device.rawDevice)
                // The reference agrees with the claim: row i of the answer is dataset row i, at distance d.
                XCTAssertEqual(exact.sortedRows[0].prefix(3).map(\.index), [0, 1, 2])
                XCTAssertEqual(exact.sortedRows[0][0].distance, Float(dimension))

                for k in Self.ks {
                    for guardrail in Guardrail.allCases {
                        if hasFailedEnough { return }
                        try await exact.assertExecuteMatchesReference(
                            kernel: kernel, k: k,
                            config: guardrail.config(chunkingBytes: 740, includeDistances: true),
                            expectedRoute: Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail),
                            "\(library), d \(dimension), k \(k), all rows equal, \(guardrail.rawValue)")
                    }
                }
            }
        }
    }

    // MARK: - The two-pass selectors at k of 8 and below

    /// Below 769 dimensions a `k` of 8 or less always took the fused route, so the two-pass selectors never
    /// saw one through this kernel. At 769 they see all of them. The chunked half sends the standard
    /// selector a `k` of 2: with `k` = 33 and chunks of 37 rows, the 2-row tail chunk selects min(33, 2).
    func testTwoPassSelectorsServeKOf8AndBelow() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let shape = Self.shapes[0]
            let exact = try exactCase(shape, dimension: 769, device: context.device.rawDevice)

            for k in 1...8 {
                try await exact.assertExecuteMatchesReference(
                    kernel: kernel, k: k, config: .default, expectedRoute: .twoPassWarpSelection,
                    "\(library), d 769, k \(k), warp selection")
            }
            for (k, selector) in [(9, "warp"), (33, "standard")] {
                for guardrail in [Guardrail.chunkedGPUMerge, .chunkedCPUMerge] {
                    try await exact.assertExecuteMatchesReference(
                        kernel: kernel, k: k,
                        config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: true),
                        expectedRoute: Self.expectedRoute(dimension: 769, k: k, guardrail: guardrail),
                        "\(library), d 769, k \(k), \(selector) selection at k 2 in the tail chunk, \(guardrail.rawValue)")
                }
            }
        }
    }

    // MARK: - Chunk offsets at large dimensions

    /// Each chunk binds the dataset at a byte offset of `chunkStart × dimension × 4`. Rows differ, so an
    /// offset that addressed the wrong rows would give the wrong neighbours.
    func testChunkedRouteOffsetsAtLargeDimensions() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let shape = Self.shapes[0]
            for dimension in [1536, 4096] {
                let exact = try exactCase(shape, dimension: dimension, device: context.device.rawDevice)
                // 150 rows in chunks of 37: the last chunk starts at row 148, byte 148 × dimension × 4.
                XCTAssertEqual(shape.chunkingBytes / (shape.queryCount * 4), 37)
                for k in [9, 33] {
                    for guardrail in [Guardrail.chunkedGPUMerge, .chunkedCPUMerge] {
                        try await exact.assertExecuteMatchesReference(
                            kernel: kernel, k: k,
                            config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: true),
                            expectedRoute: Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail),
                            "\(library), d \(dimension), k \(k), 5 chunks, \(guardrail.rawValue)")
                    }
                }
            }
        }
    }

    // MARK: - Self-joins at 1,024 dimensions

    /// The shape the consumer's own check uses: every point against every point, itself included, through
    /// `findNearestNeighbors(queries:dataset:k:)`. 500 points fit one distance matrix; 5,000 points need
    /// 100 MB against the default 64 MiB guardrail, so that call takes the chunked route with two chunks.
    func testSelfJoinShapesAt1024Dimensions() async throws {
        let dimension = 1024
        let small = KNNFixture.randomUniform(queryCount: 500, datasetCount: 500, dimension: dimension, selfJoin: true, seed: 53)
        let large = KNNFixture.randomUniform(queryCount: 5000, datasetCount: 5000, dimension: dimension, selfJoin: true, seed: 59)
        let bound = KNNReference.summationBound(dimension: dimension)

        // Every row of the small set; 32 rows spread over the large one.
        let smallRows = Array(0..<500)
        let largeRows = (0..<32).map { ($0 * 157) % 5000 }
        let smallReference = KNNReference.doubleDistances(small)
        let largeReference = KNNReference.doubleDistances(queries: largeRows.map { large.dataset[$0] }, dataset: large.dataset)

        func check(
            _ results: [[(index: Int, distance: Float)]], rows: [Int], reference: [[Double]], k: Int, _ label: String
        ) {
            var problems: [String] = []
            for (position, row) in rows.enumerated() {
                let truth = reference[position]
                let sorted = truth.sorted()
                let found = results[row]
                guard found.count == k else {
                    problems.append("row \(row): \(found.count) neighbours, expected \(k)")
                    continue
                }
                for rank in 0..<k {
                    let reported = Double(found[rank].distance)
                    func within(_ value: Double) -> Bool { value == 0 ? reported == 0 : abs(reported - value) <= bound * value }
                    if !within(sorted[rank]) {
                        problems.append("row \(row) rank \(rank): reported \(reported), the rank's true distance is \(sorted[rank])")
                    }
                    if !within(truth[found[rank].index]) {
                        problems.append("row \(row) rank \(rank): reported \(reported) for row \(found[rank].index) at \(truth[found[rank].index])")
                    }
                }
                // A point is its own nearest neighbour, at distance exactly 0.
                if found[0].index != row || found[0].distance != 0 {
                    problems.append("row \(row): nearest is \(found[0]), not itself at 0")
                }
            }
            if let first = problems.first { XCTFail("\(label): \(problems.count) problems; first: \(first)") }
        }

        // The routes these calls take, from the specification: 1,024 dimensions is past the fused route.
        for k in [5, 6, 16, 17] {
            XCTAssertEqual(
                FusedL2TopKKernel.route(for: try FusedL2TopKParameters(numQueries: 500, numDataset: 500, dimension: dimension, k: k)),
                .twoPassWarpSelection, "500 points, k \(k)")
        }
        for k in [16, 17] {
            XCTAssertEqual(
                FusedL2TopKKernel.route(for: try FusedL2TopKParameters(numQueries: 5000, numDataset: 5000, dimension: dimension, k: k)),
                .chunkedGPUMerge, "5,000 points, k \(k)")
        }

        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for k in [5, 6, 16, 17] {
                let results = try await kernel.findNearestNeighbors(queries: small.dataset, dataset: small.dataset, k: k)
                check(results, rows: smallRows, reference: smallReference, k: k, "\(library), 500 points, k \(k)")
            }
            for k in [16, 17] {
                let results = try await kernel.findNearestNeighbors(queries: large.dataset, dataset: large.dataset, k: k)
                XCTAssertEqual(results.count, 5000, "\(library), 5,000 points, k \(k)")
                check(results, rows: largeRows, reference: largeReference, k: k, "\(library), 5,000 points, k \(k)")
            }
        }
    }

    // MARK: - Review focus: inputs the work order does not list

    /// NaN and infinite rows above 768 dimensions reach the all-pairs distance kernel, which is compiled
    /// with fast math, where a `k` of 8 used to reach the fused kernel. The library's ordering must hold:
    /// finite distances ascending, then +infinity, then NaN, ties to the smaller index, padding last.
    /// The odd coordinate is placed first and then last in the row. At 769 dimensions the last coordinate
    /// is the scalar tail of the four-wide sum; at 4,096 it is the last lane of the last block. `k` of 8
    /// and 9 select with the warp kernel and 33 with the standard one.
    func testNonFiniteRowsKeepTheLibraryOrderingAbove768Dimensions() async throws {
        let firstCoordinates: [Float] = [.nan, 2, 1, .infinity, 1, .nan]
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            for dimension in [769, 4096] {
                for coordinate in [0, dimension - 1] {
                    let dataset: [[Float]] = firstCoordinates.map { value in
                        var row = [Float](repeating: 0, count: dimension)
                        row[coordinate] = value
                        return row
                    }
                    let queries = try KNNBuffers.make([[Float](repeating: 0, count: dimension)], device: device)
                    let rows = try KNNBuffers.make(dataset, device: device)

                    for k in [8, 9, 33] {
                        let parameters = try FusedL2TopKParameters(numQueries: 1, numDataset: 6, dimension: dimension, k: k)
                        // 12 bytes is 3 rows a chunk: two chunks, with a NaN in each.
                        for guardrail in Guardrail.allCases {
                            let result = try await kernel.execute(
                                queries: queries, dataset: rows, parameters: parameters,
                                config: guardrail.config(chunkingBytes: 12, includeDistances: true))
                            let label = "\(library), d \(dimension), coordinate \(coordinate), k \(k), \(guardrail.rawValue)"

                            XCTAssertEqual(result.route, Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail), label)
                            let padding = [UInt32](repeating: KNNReference.sentinelIndex, count: k - 6)
                            XCTAssertEqual(KNNBuffers.read(result.indices, as: UInt32.self, count: k), [2, 4, 1, 3, 0, 5] + padding, label)

                            let distances = KNNBuffers.read(try XCTUnwrap(result.distances), as: Float.self, count: k)
                            XCTAssertEqual(Array(distances.prefix(4)), [1, 1, 4, .infinity], label)
                            XCTAssertTrue(distances[4].isNaN && distances[5].isNaN, "\(label): \(distances)")
                            XCTAssertEqual(Array(distances.dropFirst(6)), [Float](repeating: .infinity, count: k - 6), label)
                        }
                    }
                }
            }
        }
    }

    /// One dataset row (every `k` above 1 pads) and one query (a one-wide dispatch), on every route.
    func testDegenerateShapesOnEveryRoute() async throws {
        let degenerate = [
            Shape(name: "5x1", queryCount: 5, datasetCount: 1, selfJoin: false, chunkingBytes: 4),
            Shape(name: "1x150", queryCount: 1, datasetCount: 150, selfJoin: false, chunkingBytes: 148),
        ]
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for dimension in [768, 769] {
                for shape in degenerate {
                    let exact = try exactCase(shape, dimension: dimension, device: context.device.rawDevice)
                    for k in Self.ks {
                        for guardrail in Guardrail.allCases {
                            if hasFailedEnough { return }
                            try await exact.assertExecuteMatchesReference(
                                kernel: kernel, k: k,
                                config: guardrail.config(chunkingBytes: shape.chunkingBytes, includeDistances: true),
                                expectedRoute: Self.expectedRoute(dimension: dimension, k: k, guardrail: guardrail),
                                "\(library), d \(dimension), k \(k), \(shape.name), \(guardrail.rawValue)")
                        }
                    }
                }
            }
        }
    }

    /// A guardrail of 0, 1 or a negative number of bytes cannot hold even one row of distances. The chunked
    /// route then works one dataset row at a time, 150 chunks here, and must still be exact. With chunking
    /// switched off the guardrail is ignored and the unchunked two-pass route serves the call.
    func testGuardrailExtremesStayExact() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let exact = try exactCase(Self.shapes[0], dimension: 769, device: context.device.rawDevice)

            for bytes in [0, 1, -1] {
                for (preferGPU, route) in [(true, FusedL2TopKRoute.chunkedGPUMerge), (false, .chunkedCPUMerge)] {
                    try await exact.assertExecuteMatchesReference(
                        kernel: kernel, k: 9,
                        config: Metal4FusedL2Config(maxDistanceMatrixBytes: bytes, preferGPUMergeInChunkedFallback: preferGPU),
                        expectedRoute: route, "\(library), guardrail \(bytes) bytes, GPU merge \(preferGPU)")
                }
            }
            try await exact.assertExecuteMatchesReference(
                kernel: kernel, k: 9,
                config: Metal4FusedL2Config(maxDistanceMatrixBytes: 1, enableChunkedFallback: false),
                expectedRoute: .twoPassWarpSelection, "\(library), guardrail 1 byte, chunking off")
        }
    }

    /// One kernel instance, sixteen calls at once across all five routes. The kernel is documented as safe
    /// for concurrent use; each call allocates its own buffers, including the distances buffer the fused
    /// route binds when the caller wants indices only, so calls must not disturb one another.
    func testConcurrentCallsOnMixedRoutesAgreeWithTheReference() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let shape = Self.shapes[0]
            let below = try self.exactCase(shape, dimension: 768, device: context.device.rawDevice)
            let above = try self.exactCase(shape, dimension: 769, device: context.device.rawDevice)

            struct Call: Sendable {
                let exact: KNNExactCase
                let k: Int
                let config: Metal4FusedL2Config
                let route: FusedL2TopKRoute
            }
            struct Outcome: Sendable {
                let call: Int
                let route: FusedL2TopKRoute
                let indices: [UInt32]
                let distanceBits: [UInt32]?
            }
            let chunked = shape.chunkingBytes
            let templates: [Call] = [
                Call(exact: below, k: 8, config: Metal4FusedL2Config(includeDistances: false), route: .fused),
                Call(exact: below, k: 8, config: .default, route: .fused),
                Call(exact: above, k: 8, config: .default, route: .twoPassWarpSelection),
                Call(exact: above, k: 33, config: Metal4FusedL2Config(includeDistances: false), route: .twoPassStandardSelection),
                Call(exact: above, k: 9, config: Metal4FusedL2Config(maxDistanceMatrixBytes: chunked), route: .chunkedGPUMerge),
                Call(exact: above, k: 33, config: Metal4FusedL2Config(maxDistanceMatrixBytes: chunked, preferGPUMergeInChunkedFallback: false), route: .chunkedCPUMerge),
                Call(exact: below, k: 9, config: .default, route: .twoPassWarpSelection),
                Call(exact: below, k: 1, config: Metal4FusedL2Config(includeDistances: false), route: .fused),
            ]
            let calls = templates + templates   // sixteen

            let outcomes = try await withThrowingTaskGroup(of: Outcome.self) { group in
                for (number, call) in calls.enumerated() {
                    group.addTask {
                        let result = try await kernel.execute(
                            queries: call.exact.queries, dataset: call.exact.dataset,
                            parameters: try call.exact.parameters(k: call.k), config: call.config)
                        let slots = call.exact.fixture.queries.count * call.k
                        return Outcome(
                            call: number, route: result.route,
                            indices: KNNBuffers.read(result.indices, as: UInt32.self, count: slots),
                            distanceBits: result.distances.map { KNNBuffers.read($0, as: Float.self, count: slots).map(\.bitPattern) })
                    }
                }
                var collected: [Outcome] = []
                for try await outcome in group { collected.append(outcome) }
                return collected
            }

            XCTAssertEqual(outcomes.count, calls.count, library)
            for outcome in outcomes {
                let call = calls[outcome.call]
                let label = "\(library), call \(outcome.call), k \(call.k), \(call.route.rawValue)"
                let expected = KNNReference.flatTopK(call.exact.sortedRows, k: call.k)
                XCTAssertEqual(outcome.route, call.route, label)
                KNNAssert.same(outcome.indices, expected.indices, k: call.k, "\(label): indices")
                if call.config.includeDistances {
                    KNNAssert.same(try XCTUnwrap(outcome.distanceBits, label), expected.distances.map(\.bitPattern),
                                   k: call.k, "\(label): distance bit patterns")
                } else {
                    XCTAssertNil(outcome.distanceBits, label)
                }
            }
        }
    }
}
