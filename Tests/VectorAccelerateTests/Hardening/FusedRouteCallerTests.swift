//
//  FusedRouteCallerTests.swift
//  VectorAccelerateTests
//
//  The callers of `FusedL2TopKKernel` that its old 768-dimension guard shielded (consumer port, work order
//  item 3.1, "what the guard has been shielding"). A routing change re-derives reachability for everything
//  the gate stood in front of, so each caller is checked here against a CPU reference, on every library the
//  build ships. The IVF tests also assert the kernel route coarse quantisation took, which the search result
//  reports; the other callers do not expose a route, and for them the route is the one
//  `FusedL2TopKRouteMatrixTests` pins for the same shape.
//
//  IVF. The search pipeline shares one encoder between coarse quantisation and list search when the fused
//  route can serve coarse quantisation, and otherwise runs coarse quantisation through `execute`. That
//  choice used to be made twice from two private copies of the constant 8 (`IVFSearchPipeline` and
//  `IVFCoarseQuantizerKernel.maxFusedNprobe`), on `nprobe` alone. Both now ask
//  `FusedL2TopKKernel.fusedRouteCanServe(dimension:k:)`.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

// MARK: - IVF fixture

/// An integer IVF structure with its exact reference.
///
/// Twelve centroids with entries in 0...2. List `c` holds `listSizes[c]` vectors, each its centroid with one
/// coordinate raised by 0, 1 or 2, so vectors of one list are close to their centroid and to each other, with
/// ties and duplicates. One list is empty on purpose. Query `q` is centroid `(q * 5 + 1) % 12` with one
/// coordinate raised by 1. Every squared distance is an integer far below 2^24, so the GPU result can be
/// compared bit for bit whatever order it sums in.
///
/// Planted vectors. Left like that, each query's nearest vectors all sit in the lists of its nearest one to
/// four centroids, so a search with `nprobe` 8 and one with `nprobe` 9 have the same answer, and a coarse
/// stage that got its fifth to ninth slot wrong would still pass. One query therefore has vectors planted
/// in the lists of its 5th to 9th nearest centroids (ranks 4...8), closer to it than anything in its own
/// list: two in the 9th nearest list, at squared distances 0 and 1, and one in each of the others, at 2, 3,
/// 4 and 5. Its answer then depends on every one of those coarse slots, and differs between `nprobe` 7, 8
/// and 9 (`FusedRouteCallerTests.testIVFFixtureAnswerDependsOnTheNinthCoarseSlot`). A rank that falls on
/// the empty list is skipped, so that list stays empty; ranks 7 and 8 never fall on it, by choice of query.
struct IVFExactFixture {
    static let listSizes = [0, 1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10]
    /// Coarse ranks (0-based) whose lists receive planted vectors, with the squared distances planted there.
    static let plantedSquaredDistances: [(rank: Int, squaredDistances: [Int])] = [
        (8, [0, 1]), (7, [2]), (6, [3]), (5, [4]), (4, [5]),
    ]

    let dimension: Int
    let centroids: [[Float]]
    let lists: [[[Float]]]
    let queries: [[Float]]
    /// The query whose 5th to 9th nearest lists hold the planted vectors.
    let plantedQuery: Int

    /// `planting: false` leaves the planted vectors out. It exists for the fixture's own test, which
    /// shows what they are for.
    init(dimension: Int, queryCount: Int = 3, seed: UInt64, planting: Bool = true) {
        var rng = TestRNG(seed: seed)
        self.dimension = dimension
        let centroids: [[Float]] = (0..<Self.listSizes.count).map { _ in
            (0..<dimension).map { _ in Float(rng.nextInt(in: 0...2)) }
        }
        self.centroids = centroids
        var lists: [[[Float]]] = Self.listSizes.enumerated().map { c, size in
            (0..<size).map { v in
                var row = centroids[c]
                row[(c * 13 + v * 7) % dimension] += Float(v % 3)
                return row
            }
        }
        let queries: [[Float]] = (0..<queryCount).map { q in
            var row = centroids[(q * 5 + 1) % centroids.count]
            row[(q * 11 + 3) % dimension] += 1
            return row
        }
        self.queries = queries

        // The first query whose 8th and 9th nearest centroids both have a list of their own.
        let rankings = queries.map { Self.coarseRanking(of: $0, centroids: centroids) }
        guard let planted = rankings.firstIndex(where: { Self.listSizes[$0[7]] > 0 && Self.listSizes[$0[8]] > 0 }) else {
            preconditionFailure("seed \(seed) at \(dimension) dimensions: every query has the empty list as its 8th or 9th nearest; use another seed")
        }
        self.plantedQuery = planted
        for (rank, squaredDistances) in Self.plantedSquaredDistances where planting {
            let list = rankings[planted][rank]
            guard Self.listSizes[list] > 0 else { continue }
            for squaredDistance in squaredDistances {
                // The query with `squaredDistance` distinct coordinates raised by 1.
                var row = queries[planted]
                for step in 0..<squaredDistance { row[(rank * 17 + step * 5 + 1) % dimension] += 1 }
                lists[list].append(row)
            }
        }
        self.lists = lists
    }

    private static func squaredDistance(_ a: [Float], _ b: [Float]) -> Int {
        var sum = 0
        for d in 0..<a.count {
            let diff = Int(Int32(exactly: a[d])!) - Int(Int32(exactly: b[d])!)
            sum += diff * diff
        }
        precondition(sum < 1 << 24, "squared distance \(sum) is not exact in Float32 sums")
        return sum
    }

    /// Centroid indices by (squared distance to `query`, centroid index): the library's ordering.
    static func coarseRanking(of query: [Float], centroids: [[Float]]) -> [Int] {
        centroids.indices
            .map { (index: $0, distance: squaredDistance(query, centroids[$0])) }
            .sorted { $0.distance != $1.distance ? $0.distance < $1.distance : $0.index < $1.index }
            .map(\.index)
    }

    /// The structure on buffers this fixture owns: CSR list offsets, vectors in list order, and each
    /// vector's flat position as its index, the layout `IVFSearchPipeline.prepareIndexStructure` produces.
    ///
    /// Built independently of `prepareIndexStructure` to isolate routing from preparation. Pool ownership
    /// is covered separately by `testPreparedIndexStructureSurvivesPoolTraffic`.
    func gpuStructure(device: any MTLDevice) throws -> IVFGPUIndexStructure {
        let flatVectors = lists.flatMap { $0 }
        var offsets: [UInt32] = [0]
        for list in lists { offsets.append(offsets[offsets.count - 1] + UInt32(list.count)) }
        let positions = (0..<flatVectors.count).map { UInt32($0) }
        return IVFGPUIndexStructure(
            centroids: try KNNBuffers.make(centroids, device: device),
            numCentroids: centroids.count,
            listVectors: try KNNBuffers.make(flatVectors, device: device),
            vectorIndices: try XCTUnwrap(device.makeBuffer(
                bytes: positions, length: positions.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)),
            listOffsets: try XCTUnwrap(device.makeBuffer(
                bytes: offsets, length: offsets.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)),
            totalVectors: flatVectors.count,
            dimension: dimension)
    }

    /// Flat `[queryCount × k]` indices and distances of an exact IVF search: the `nprobe` nearest centroids
    /// by (distance, centroid index), then the top `k` of the vectors in their lists by (distance, flat
    /// index), padded with (sentinel, +infinity). A flat index is the vector's position in list order.
    func expected(nprobe: Int, k: Int) -> (indices: [UInt32], distances: [Float]) {
        func ordered(_ a: KNNReference.Entry, _ b: KNNReference.Entry) -> Bool {
            a.distance != b.distance ? a.distance < b.distance : a.index < b.index
        }

        var listStart: [Int] = []
        var running = 0
        for list in lists { listStart.append(running); running += list.count }

        var indices: [UInt32] = []
        var distances: [Float] = []
        for query in queries {
            var candidates: [KNNReference.Entry] = []
            for c in Self.coarseRanking(of: query, centroids: centroids).prefix(nprobe) {
                for (v, vector) in lists[c].enumerated() {
                    candidates.append((index: UInt32(listStart[c] + v), distance: Float(Self.squaredDistance(query, vector))))
                }
            }
            let top = KNNReference.topK(candidates.sorted(by: ordered), k: k)
            indices.append(contentsOf: top.indices)
            distances.append(contentsOf: top.distances)
        }
        return (indices, distances)
    }
}

// MARK: - Tests

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FusedRouteCallerTests: XCTestCase {

    // MARK: - IVF

    /// Releasing a structure's leases at return lets later pool traffic overwrite its CSR buffers.
    func testPreparedIndexRejectsMalformedRows() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let pipeline = try await IVFSearchPipeline(context: context,
                configuration: .init(numCentroids: 1, nprobe: 1, dimension: 64))
            let row = [Float](repeating: 0, count: 64)
            let cases: [(String, [[Float]], [[[Float]]], Int)] = [
                ("short centroid", [[0]], [[row]], 64),
                ("long centroid", [row + [0]], [[row]], 64),
                ("short list row", [row], [[[0]]], 64),
                ("long list row", [row], [[row + [0]]], 64),
                ("zero dimension", [row], [[row]], 0),
                ("unsupported dimension", [row], [[row]], 4097),
            ]
            for (label, centroids, lists, dimension) in cases {
                do {
                    _ = try await pipeline.prepareIndexStructure(centroids: centroids, lists: lists, dimension: dimension)
                    XCTFail("\(library): accepted \(label)")
                } catch { XCTAssertTrue(error is IndexError, "\(label): \(error)") }
            }
            _ = try await pipeline.prepareIndexStructure(centroids: [row], lists: [[]], dimension: 64)
        }
    }

    func testPreparedIndexStructureSurvivesPoolTraffic() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            for (dimension, seed) in [(64, UInt64(23)), (769, UInt64(43))] {
                let fixture = IVFExactFixture(dimension: dimension, seed: seed)
                for nprobe in [8, 9] {
                    let pipeline = try await IVFSearchPipeline(context: context, configuration: .init(
                        numCentroids: fixture.centroids.count, nprobe: nprobe, dimension: dimension))
                    let structure = try await pipeline.prepareIndexStructure(
                        centroids: fixture.centroids, lists: fixture.lists, dimension: dimension)
                    let buffers = [structure.centroids, structure.listVectors, structure.vectorIndices, structure.listOffsets]
                    let traffic = try await Self.poisonPool(context: context, avoiding: buffers,
                                                          label: "\(library), dimension \(dimension), nprobe \(nprobe)")
                    defer { withExtendedLifetime(traffic) {} }
                    // Do not submit corrupt CSR offsets to the GPU in the failing state.
                    guard !traffic.contains(where: { token in buffers.contains { $0 === token.buffer } }) else { continue }
                    let result = try await pipeline.search(queries: fixture.queries, structure: structure, k: 5)
                    Self.assertIVFResult(result, fixture: fixture, nprobe: nprobe, label: library)
                }
            }
        }
    }

    /// Dropping a result's leases on return lets another operation overwrite a still-live result.
    func testSearchResultKeepsItsBuffersOutOfThePool() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            for (dimension, seed) in [(64, UInt64(23)), (769, UInt64(43))] {
                let fixture = IVFExactFixture(dimension: dimension, seed: seed)
                for nprobe in [8, 9] {
                    let pipeline = try await IVFSearchPipeline(context: context, configuration: .init(
                        numCentroids: fixture.centroids.count, nprobe: nprobe, dimension: dimension))
                    let structure = try fixture.gpuStructure(device: context.device.rawDevice)
                    let result = try await pipeline.search(queries: fixture.queries, structure: structure, k: 5)
                    Self.assertIVFResult(result, fixture: fixture, nprobe: nprobe, label: library)
                    let traffic = try await Self.poisonPool(context: context,
                        avoiding: [result.indices, result.distances], label: library)
                    defer { withExtendedLifetime(traffic) {} }
                    Self.assertIVFResult(result, fixture: fixture, nprobe: nprobe, label: library)
                }
            }
        }
    }

    private static func poisonPool(
        context: Metal4Context, avoiding buffers: [any MTLBuffer], label: String
    ) async throws -> [BufferToken] {
        var tokens: [BufferToken] = []
        for buffer in buffers {
            for _ in 0..<16 {
                let token = try await context.getBuffer(size: buffer.length)
                XCTAssertFalse(buffers.contains { $0 === token.buffer }, "\(label): pool recycled live storage")
                memset(token.buffer.contents(), 0xFF, token.buffer.length)
                tokens.append(token)
            }
        }
        return tokens
    }

    private static func assertIVFResult(
        _ result: IVFSearchResult, fixture: IVFExactFixture, nprobe: Int, label: String
    ) {
        let expected = fixture.expected(nprobe: nprobe, k: 5)
        let slots = fixture.queries.count * 5
        XCTAssertEqual(KNNBuffers.read(result.indices, as: UInt32.self, count: slots), expected.indices, label)
        XCTAssertEqual(KNNBuffers.read(result.distances, as: Float.self, count: slots).map(\.bitPattern),
                       expected.distances.map(\.bitPattern), label)
    }

    /// Runs one IVF search and holds it to the fixture's reference and to the expected coarse route.
    private func assertIVFSearch(
        context: Metal4Context, fixture: IVFExactFixture, nprobe: Int, k: Int,
        expectedCoarseRoute: FusedL2TopKRoute, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        let configuration = IVFSearchConfiguration(
            numCentroids: fixture.centroids.count, nprobe: nprobe, dimension: fixture.dimension)
        let pipeline = try await IVFSearchPipeline(context: context, configuration: configuration)
        let structure = try fixture.gpuStructure(device: context.device.rawDevice)

        let result = try await pipeline.search(queries: fixture.queries, structure: structure, k: k)

        XCTAssertEqual(result.coarseQuantizationRoute, expectedCoarseRoute, "\(label): coarse route", file: file, line: line)
        let slots = fixture.queries.count * k
        let expected = fixture.expected(nprobe: nprobe, k: k)
        KNNAssert.same(KNNBuffers.read(result.indices, as: UInt32.self, count: slots), expected.indices,
                       k: k, "\(label): indices", file: file, line: line)
        KNNAssert.same(KNNBuffers.read(result.distances, as: Float.self, count: slots).map(\.bitPattern),
                       expected.distances.map(\.bitPattern), k: k, "\(label): distance bit patterns", file: file, line: line)
    }

    /// Every (dimension, seed) the IVF tests below use. One list, so the fixture's own test covers them all.
    private static let ivfFixtureCases: [(dimension: Int, seed: UInt64)] = [
        (64, 23), (768, 23), (768, 43), (769, 43), (1024, 53), (2048, 53), (2049, 53), (4096, 53),
    ]

    /// The fixture's answer must depend on the coarse slots the tests are about. Without the planted
    /// vectors a search with `nprobe` 8 and one with 9 have the same expected rows, so an IVF test built on
    /// them could not tell a ninth coarse slot that was wrong, or never written, from a right one. With
    /// them, 7, 8 and 9 all differ.
    func testIVFFixtureAnswerDependsOnTheNinthCoarseSlot() {
        for (dimension, seed) in Self.ivfFixtureCases {
            let place = "dimension \(dimension), seed \(seed)"
            let fixture = IVFExactFixture(dimension: dimension, seed: seed)
            XCTAssertEqual(fixture.centroids.count, 12, place)
            XCTAssertTrue(fixture.lists.contains { $0.isEmpty }, "\(place): no list is empty any more")
            let ranking = IVFExactFixture.coarseRanking(
                of: fixture.queries[fixture.plantedQuery], centroids: fixture.centroids)
            let planted = IVFExactFixture.plantedSquaredDistances
                .filter { IVFExactFixture.listSizes[ranking[$0.rank]] > 0 }
                .map(\.squaredDistances.count).reduce(0, +)
            XCTAssertGreaterThanOrEqual(planted, 3, "\(place): ranks 7 and 8 always receive their vectors")
            XCTAssertEqual(fixture.lists.map(\.count).reduce(0, +), IVFExactFixture.listSizes.reduce(0, +) + planted, place)
            for k in [5, 8] {
                let seven = fixture.expected(nprobe: 7, k: k)
                let eight = fixture.expected(nprobe: 8, k: k)
                let nine = fixture.expected(nprobe: 9, k: k)
                XCTAssertNotEqual(seven.indices, eight.indices, "\(place), k \(k): nprobe 7 and 8 give the same rows")
                XCTAssertNotEqual(eight.indices, nine.indices, "\(place), k \(k): nprobe 8 and 9 give the same rows")
                XCTAssertNotEqual(eight.distances, nine.distances, "\(place), k \(k): nprobe 8 and 9 give the same distances")
                // The planted query's nearest under nprobe 9 is the vector planted at squared distance 0.
                XCTAssertEqual(nine.distances[fixture.plantedQuery * k], 0, "\(place), k \(k)")
            }
        }

        // What the planted vectors are for: without them these cases could not tell nprobe 8 from 9.
        for (dimension, seed) in [(64, UInt64(23)), (768, 23), (768, 43), (769, 43)] {
            let plain = IVFExactFixture(dimension: dimension, seed: seed, planting: false)
            for k in [5, 8] {
                XCTAssertEqual(plain.expected(nprobe: 8, k: k).indices, plain.expected(nprobe: 9, k: k).indices,
                               "dimension \(dimension), seed \(seed), k \(k): the unplanted fixture already tells them apart")
            }
        }
    }

    /// At 768 dimensions and below the choice is what it always was: `nprobe` of 8 shares the encoder
    /// (fused), `nprobe` of 9 goes through `execute` (two passes, warp selection). What is new is that the
    /// result says which, and that the pipeline asked the capability query to decide.
    func testIVFCoarsePathFollowsTheCapabilityQuery() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            for dimension in [64, 768] {
                let fixture = IVFExactFixture(dimension: dimension, seed: 23)
                for (nprobe, route) in [(8, FusedL2TopKRoute.fused), (9, FusedL2TopKRoute.twoPassWarpSelection)] {
                    XCTAssertEqual(FusedL2TopKKernel.fusedRouteCanServe(dimension: dimension, k: nprobe), route == .fused)
                    try await assertIVFSearch(
                        context: context, fixture: fixture, nprobe: nprobe, k: 5,
                        expectedCoarseRoute: route, "\(library), dimension \(dimension), nprobe \(nprobe)")
                }
            }
        }
    }

    /// Work order item 3.1: "IVF search at 768 and at 769 dimensions for nprobe of 8 and of 9."
    ///
    /// With the parameter type no longer rejecting 769 dimensions, a pipeline that still chose its path on
    /// `nprobe` alone would send (769, 8) to the fused-only `encode`, which would throw, while (769, 9)
    /// worked. All four are served, and only (768, 8) is the fused route.
    func testIVFSearchAt768And769DimensionsForNprobe8And9() async throws {
        let cases: [(dimension: Int, nprobe: Int, route: FusedL2TopKRoute)] = [
            (768, 8, .fused),
            (768, 9, .twoPassWarpSelection),
            (769, 8, .twoPassWarpSelection),
            (769, 9, .twoPassWarpSelection),
        ]
        try await ShippedKernelContexts.forEach { context, library in
            for testCase in cases {
                let fixture = IVFExactFixture(dimension: testCase.dimension, seed: 43)
                // k of 5 and of 8: the list search keeps 8 candidates per thread, so it is exact up to 8.
                for k in [5, 8] {
                    try await assertIVFSearch(
                        context: context, fixture: fixture, nprobe: testCase.nprobe, k: k,
                        expectedCoarseRoute: testCase.route,
                        "\(library), dimension \(testCase.dimension), nprobe \(testCase.nprobe), k \(k)")
                }
            }
        }
    }

    /// The list-search kernel copies the query into thread storage up to 2,048 dimensions and reads it from
    /// the device buffer above that. No search could reach either branch above 768 dimensions while coarse
    /// quantisation threw, so both are new ground: 1,024 and 2,048 on the cached side, 2,049 and 4,096 on
    /// the other. Exact rows and distance bits, on every shipped library.
    func testIVFListSearchOnBothSidesOfItsQueryCacheLimit() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            for dimension in [1024, 2048, 2049, 4096] {
                let fixture = IVFExactFixture(dimension: dimension, seed: 53)
                for (nprobe, k) in [(8, 5), (9, 8), (12, 8)] {
                    try await assertIVFSearch(
                        context: context, fixture: fixture, nprobe: nprobe, k: k,
                        expectedCoarseRoute: .twoPassWarpSelection,
                        "\(library), dimension \(dimension), nprobe \(nprobe), k \(k)")
                }
            }
        }
    }

    // MARK: - The limit that remains: 4,096 dimensions

    /// Above 4,096 dimensions nothing is served, and each index says so with an error naming 4,096. This is
    /// the rejection `IVFValidationTests.testCommonEmbeddingDimensions` used to assert at 1,024 and 1,536
    /// dimensions, moved to where the limit now is. An IVF index refuses at construction, where its search
    /// configuration is validated. A flat index constructs and accepts rows, and refuses at search, where
    /// its kernel parameters are built; that it constructs at all is recorded as a finding, not asserted as
    /// a contract.
    func testIndexesRefuseDimensionsAboveTheKernelLimit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()

        _ = try await AcceleratedVectorIndex(
            configuration: .ivf(dimension: 4096, nlist: 4, nprobe: 4, capacity: 64, routingThreshold: 0), context: context)
        do {
            _ = try await AcceleratedVectorIndex(
                configuration: .ivf(dimension: 4097, nlist: 4, nprobe: 4, capacity: 64, routingThreshold: 0), context: context)
            XCTFail("an IVF index at 4,097 dimensions must not construct")
        } catch let IndexError.invalidInput(message) {
            XCTAssertTrue(message.contains("4096") && message.contains("4097"), message)
        }

        // Flat at 4,096: served, exactly.
        let top = KNNFixture.exactIntegers(queryCount: 2, datasetCount: 20, dimension: 4096, selfJoin: false, seed: 67)
        let topRows = KNNReference.exactSortedRows(top)
        let served = try await AcceleratedVectorIndex(configuration: .flat(dimension: 4096, capacity: 32), context: context)
        var handles: [VectorHandle] = []
        for row in top.dataset { handles.append(try await served.insert(row)) }
        let found = try await served.search(queries: top.queries, k: 5)
        for (query, results) in found.enumerated() {
            XCTAssertEqual(results.results.map(\.id), topRows[query].prefix(5).map { handles[Int($0.index)] }, "query \(query)")
            XCTAssertEqual(results.results.map(\.distance.bitPattern), topRows[query].prefix(5).map(\.distance.bitPattern),
                           "query \(query)")
        }

        // Flat at 4,097: every search throws, single, filtered and batch.
        let refused = try await AcceleratedVectorIndex(configuration: .flat(dimension: 4097, capacity: 8), context: context)
        let row = [Float](repeating: 1, count: 4097)
        _ = try await refused.insert(row)
        func assertRefused(_ label: String, _ search: () async throws -> Void) async {
            do {
                try await search()
                XCTFail("\(label): a flat search at 4,097 dimensions must throw")
            } catch let IndexError.invalidInput(message) {
                XCTAssertTrue(message.contains("dimension 4097") && message.contains("4096"), "\(label): \(message)")
            } catch {
                XCTFail("\(label): threw \(error), not IndexError.invalidInput")
            }
        }
        await assertRefused("single") { _ = try await refused.search(query: row, k: 1) }
        await assertRefused("filtered") { _ = try await refused.search(query: row, k: 1) { _, _ in true } }
        await assertRefused("batch") { _ = try await refused.search(queries: [row], k: 1) }
    }

    // MARK: - HDBSCAN at 1,024 dimensions

    /// Total weight of a minimum spanning tree over `count` points by Prim's algorithm, in Double.
    private func primTotalWeight(count: Int, weight: (Int, Int) -> Double) -> Double {
        var inTree = [Bool](repeating: false, count: count)
        var best = [Double](repeating: .infinity, count: count)
        best[0] = 0
        var total = 0.0
        for _ in 0..<count {
            var next = -1
            for candidate in 0..<count where !inTree[candidate] && (next < 0 || best[candidate] < best[next]) {
                next = candidate
            }
            inTree[next] = true
            total += best[next]
            for other in 0..<count where !inTree[other] {
                best[other] = min(best[other], weight(next, other))
            }
        }
        return total
    }

    /// Work order item 3.1: "`HDBSCANDistanceModule` at 1,024 dimensions". The module's one public entry,
    /// `computeMST`, threw above 768 dimensions at its core-distance step, so both that step and the
    /// spanning tree behind it are reached at this dimension for the first time through the module.
    ///
    /// Core distances: the root of a squared distance that is within `(d + 2) × 2^-24` of the truth is
    /// within half of that, plus one rounding for the root, so it is within the same bound.
    ///
    /// Tree weight: every mutual-reachability weight is the largest of two core distances and one distance,
    /// each within that bound, so the weight is too. The weight of a minimum spanning tree is monotone in
    /// the edge weights and scales with them, so it moves by the same relative amount at most. Summing the
    /// n − 1 edge weights in Float32 adds at most n more roundings: `(d + 2 + n) × 2^-24` in all.
    func testHDBSCANModuleAt1024Dimensions() async throws {
        let dimension = 1024, count = 100
        let fixture = KNNFixture.randomUniform(
            queryCount: count, datasetCount: count, dimension: dimension, selfJoin: true, seed: 41)
        let squared = KNNReference.doubleDistances(fixture)
        let bound = KNNReference.summationBound(dimension: dimension)

        try await ShippedKernelContexts.forEach { context, library in
            let module = try await HDBSCANDistanceModule(context: context)
            for minSamples in [5, 16] {
                let label = "\(library), minSamples \(minSamples)"
                let result = try await module.computeMST(embeddings: fixture.dataset, minSamples: minSamples)

                // Entry 0 of a sorted row is the point itself, so entry minSamples is its k-th nearest other point.
                let cores = squared.map { $0.sorted()[minSamples].squareRoot() }
                XCTAssertEqual(result.coreDistances.count, count, label)
                let worstCore = zip(result.coreDistances, cores).map { abs(Double($0) - $1) / $1 }.max() ?? .infinity
                XCTAssertLessThanOrEqual(worstCore, bound, "\(label): core distances")

                XCTAssertEqual(result.mst.edges.count, count - 1, label)
                XCTAssertTrue(Metal4KernelTestHelpers.verifyConnected(edges: result.mst.edges, n: count), label)
                let reference = primTotalWeight(count: count) { a, b in
                    max(cores[a], cores[b], squared[a][b].squareRoot())
                }
                let treeBound = Double(dimension + 2 + count) * 0x1p-24
                XCTAssertLessThanOrEqual(
                    abs(Double(result.mst.totalWeight) - reference) / reference, treeBound,
                    "\(label): tree weight \(result.mst.totalWeight) against \(reference)")
            }
        }
    }

    /// Integer points in five tight groups that sit far apart.
    ///
    /// Every point is a shared base row (entries 0...2) with its group's three marker coordinates raised by
    /// 6 (one near the start, one in the middle, one in the last five coordinates) and one coordinate of its
    /// own raised by 1 or 2. Two points of one group are at squared distance 2, 5 or 8; two points of
    /// different groups are at about 6 × 36 = 216. Squared distances are exact integers.
    private struct GroupedPoints {
        static let groupSizes = [20, 21, 19, 22, 19]

        let points: [[Float]]
        let group: [Int]
        /// Exact squared distances, `[i][j]`.
        let squared: [[Int]]

        init(dimension: Int, seed: UInt64) {
            var rng = TestRNG(seed: seed)
            let base: [Float] = (0..<dimension).map { _ in Float(rng.nextInt(in: 0...2)) }
            var points: [[Float]] = []
            var group: [Int] = []
            for (g, size) in Self.groupSizes.enumerated() {
                for i in 0..<size {
                    var row = base
                    for marker in [g, dimension / 2 + g, dimension - 1 - g] { row[marker] += 6 }
                    row[10 + (i * 7 + g * 3) % (dimension - 40)] += Float(1 + i % 2)
                    points.append(row)
                    group.append(g)
                }
            }
            self.points = points
            self.group = group
            let integers = points.map { $0.map { Int(Int32(exactly: $0)!) } }
            self.squared = integers.map { a in
                integers.map { b in
                    var sum = 0
                    for d in 0..<dimension { sum += (a[d] - b[d]) * (a[d] - b[d]) }
                    return sum
                }
            }
        }
    }

    /// The spanning tree behind the core distances, on data where the tree kernel's own distances decide
    /// the result.
    ///
    /// `testHDBSCANModuleAt1024Dimensions` cannot show a wrong tree kernel. For uniform points in a
    /// thousand dimensions all distances are nearly equal, every mutual-reachability weight is one of the
    /// two core distances, and the total follows from the core distances alone: with the tree kernel's
    /// distance replaced by zero the total moves by less than that test's tolerance. Here the groups are
    /// tight, so core distances are small (at most √8), and far apart, so the four edges that join the
    /// groups weigh a distance of about √216. Each edge is held to the mutual reachability of its two
    /// endpoints, and the total to Prim's algorithm on the exact weights.
    ///
    /// 1,023 and 1,025 are there because 1,024 is a multiple of every block size; the point count, 101, is
    /// odd. The group markers include the last five coordinates, so a kernel that dropped the tail of a row
    /// would get the joining edges wrong.
    ///
    /// Tolerance: a core distance is the correctly rounded root of an exact integer, taken on the CPU by
    /// both sides, so it is compared bit for bit. An edge weight is the largest of two core distances and
    /// the GPU's root of an exact integer; four units in the last place are allowed for that root.
    func testHDBSCANTreeEdgesAreMutualReachabilityAbove768Dimensions() async throws {
        let edgeTolerance = 4 * 0x1p-23
        for dimension in [1023, 1024, 1025] {
            let fixture = GroupedPoints(dimension: dimension, seed: 71)
            let count = fixture.points.count
            XCTAssertEqual(count, 101)

            try await ShippedKernelContexts.forEach { context, library in
                let module = try await HDBSCANDistanceModule(context: context)
                for minSamples in [5, 16] {
                    let label = "\(library), dimension \(dimension), minSamples \(minSamples)"
                    let result = try await module.computeMST(embeddings: fixture.points, minSamples: minSamples)

                    // Entry 0 of a sorted row is the point itself, so entry minSamples is its k-th nearest other point.
                    let coreSquared = fixture.squared.map { $0.sorted()[minSamples] }
                    XCTAssertEqual(result.coreDistances.map(\.bitPattern),
                                   coreSquared.map { Float($0).squareRoot().bitPattern }, "\(label): core distances")
                    let cores = coreSquared.map { Double($0).squareRoot() }
                    let largestCore = cores.max() ?? 0
                    XCTAssertLessThanOrEqual(largestCore, 8.0.squareRoot(), "\(label): a core distance left its group")

                    func reachability(_ a: Int, _ b: Int) -> Double {
                        max(cores[a], cores[b], Double(fixture.squared[a][b]).squareRoot())
                    }

                    let edges = result.mst.edges
                    XCTAssertEqual(edges.count, count - 1, label)
                    XCTAssertTrue(Metal4KernelTestHelpers.verifyConnected(edges: edges, n: count), label)
                    var joining = 0
                    for edge in edges {
                        let expected = reachability(edge.source, edge.target)
                        XCTAssertEqual(Double(edge.weight), expected, accuracy: expected * edgeTolerance,
                                       "\(label): edge \(edge.source)–\(edge.target)")
                        if fixture.group[edge.source] != fixture.group[edge.target] {
                            joining += 1
                            XCTAssertGreaterThan(Double(edge.weight), 4 * largestCore, "\(label): a joining edge weighs a core distance")
                        }
                    }
                    // Five groups are joined by exactly four edges, and those weigh a distance, not a core distance.
                    XCTAssertEqual(joining, GroupedPoints.groupSizes.count - 1, label)

                    let reference = primTotalWeight(count: count, weight: reachability)
                    XCTAssertEqual(Double(result.mst.totalWeight), reference,
                                   accuracy: reference * (edgeTolerance + Double(count) * 0x1p-24), "\(label): tree weight")
                }
            }
        }
    }

    // MARK: - Flat index at 769 dimensions

    /// The three flat search paths of `AcceleratedVectorIndex` build `FusedL2TopKParameters` and call
    /// `execute`. At 769 dimensions each of them threw; each is now served by a two-pass route, and must
    /// return exactly the reference's rows and distances.
    func testFlatIndexSearchPathsAt769Dimensions() async throws {
        let fixture = KNNFixture.exactIntegers(queryCount: 3, datasetCount: 150, dimension: 769, selfJoin: false, seed: 47)
        let rows = KNNReference.exactSortedRows(fixture)

        try await ShippedKernelContexts.forEach { context, library in
            let index = try await AcceleratedVectorIndex(
                configuration: .flat(dimension: 769, capacity: 200), context: context)
            var handles: [VectorHandle] = []
            for row in fixture.dataset { handles.append(try await index.insert(row)) }

            func expect(
                _ found: SearchResults<VectorHandle>, _ expected: some Sequence<KNNReference.Entry>, _ label: String
            ) {
                let expected = Array(expected)
                XCTAssertEqual(found.results.map(\.id), expected.map { handles[Int($0.index)] }, "\(label): rows")
                XCTAssertEqual(found.results.map(\.distance.bitPattern), expected.map(\.distance.bitPattern), "\(label): distances")
            }

            // Unfiltered: asks the kernel for k = 5.
            expect(try await index.search(query: fixture.queries[0], k: 5), rows[0].prefix(5), "\(library), unfiltered")

            // Filtered: asks for 2k = 10 and doubles until five accepted rows have been seen. The filter
            // accepts the rows the reference ranks 1, 25, 41, 42 and 70 for this query and no others, so the
            // fifth is found only when 80 have been fetched: the search asks the kernel for 10, 20, 40 and
            // 80, which is warp selection twice and then standard selection twice, at 769 dimensions.
            let acceptedRanks = [1, 25, 41, 42, 70]
            let accepted = Set(acceptedRanks.map { handles[Int(rows[0][$0].index)] })
            let filtered = try await index.search(query: fixture.queries[0], k: 5) { handle, _ in accepted.contains(handle) }
            expect(filtered, acceptedRanks.map { rows[0][$0] }, "\(library), filtered")
            // The search stops reading at its fifth match, the 71st nearest row, which only the request
            // for 80 returns.
            XCTAssertEqual(filtered.candidatesSearched, 71, "\(library), filtered: the request did not double to 80")

            // Batch: one call for all three queries.
            let batch = try await index.search(queries: fixture.queries, k: 5)
            XCTAssertEqual(batch.count, 3, library)
            for (query, found) in batch.enumerated() {
                expect(found, rows[query].prefix(5), "\(library), batch query \(query)")
            }
        }
    }

    // MARK: - K-means fallback at 769 dimensions

    /// `KMeansAssignKernel` assigns through its tiled kernel whenever the library has it, and every shipped
    /// library does, so its `FusedL2TopKKernel` fallback is not reached in practice. It is still a caller
    /// the old guard shielded: with `k` = 1 it always took the fused route, and at 769 dimensions it threw.
    /// Driven directly, it must assign each vector to its nearest centroid, ties to the smaller index.
    func testKMeansFusedFallbackAt769Dimensions() async throws {
        // Seven vectors as the queries, twenty centroids as the dataset. Centroids 0 and 15 are the same row
        // (and so are 3 and 18), so some vectors have two nearest centroids at the same distance and the
        // smaller index has to win.
        let fixture = KNNFixture.exactIntegers(queryCount: 7, datasetCount: 20, dimension: 769, selfJoin: false, seed: 61)
        let rows = KNNReference.exactSortedRows(fixture)
        XCTAssertEqual(fixture.dataset[0], fixture.dataset[15])
        XCTAssertTrue(rows.contains { $0[0].distance == $0[1].distance }, "no vector has a tie for its nearest centroid")

        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await KMeansAssignKernel(context: context)
            let device = context.device.rawDevice
            let result = try await kernel.assignFusedL2TopK(
                vectors: try KNNBuffers.make(fixture.queries, device: device),
                centroids: try KNNBuffers.make(fixture.dataset, device: device),
                numVectors: 7, numCentroids: 20, dimension: 769, startTime: 0)

            XCTAssertEqual(KNNBuffers.read(result.assignments, as: UInt32.self, count: 7), rows.map { $0[0].index }, library)
            XCTAssertEqual(KNNBuffers.read(result.distances, as: Float.self, count: 7).map(\.bitPattern),
                           rows.map { $0[0].distance.bitPattern }, library)
        }
    }

    // MARK: - K-means assignment, as IVF training uses it

    /// An IVF index is trained with k-means, and k-means assigns with the tiled kernel
    /// (`kmeans_assign_points`), not with `FusedL2TopKKernel`. The old guard never stood in front of it,
    /// but a search above 768 dimensions is only as good as the training behind it, and the index-level
    /// IVF tests cannot see the centroids because they probe every list.
    ///
    /// The tiled kernel copies a tile of centroids into threadgroup memory whose length the host sets to
    /// `tileCapacity × dimension × 4` bytes. Metal requires a multiple of 16 there. A tile is 32 centroids
    /// when they fit in the device's threadgroup memory, and fewer when they do not: on a device with
    /// 32,768 bytes, from 257 dimensions up. At a dimension that is not a multiple of 4 the product then
    /// need not be a multiple of 16: 24,588 bytes at 2,049 dimensions. Without Metal API validation
    /// nothing notices. With it the process aborts ("length(24588) must be a multiple of 16 bytes"), so an
    /// IVF index could not be trained at such a dimension in a validated debug run. Found when the
    /// index-level IVF tests above 768 dimensions first ran under the validation legs; it is as old below
    /// 768 dimensions as above.
    ///
    /// Where this test bites: the abort only under `MTL_DEBUG_LAYER=1`; the exact assignments and distances
    /// in every leg. Twenty centroids are several tiles at each of these dimensions (seven tiles of three at
    /// 2,049, the last one partial), and centroids 0 and 15 are the same row, so a tie has to go to the
    /// smaller index.
    func testKMeansTiledAssignmentAtDimensionsThatAreNotMultiplesOfFour() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await KMeansAssignKernel(context: context)
            let device = context.device.rawDevice
            for dimension in [257, 513, 769, 770, 1023, 2049, 4095] {
                let fixture = KNNFixture.exactIntegers(
                    queryCount: 7, datasetCount: 20, dimension: dimension, selfJoin: false, seed: 89)
                let rows = KNNReference.exactSortedRows(fixture)
                XCTAssertTrue(rows.contains { $0[0].distance == $0[1].distance }, "no vector has a tie for its nearest centroid")

                let result = try await kernel.assign(
                    vectors: try KNNBuffers.make(fixture.queries, device: device),
                    centroids: try KNNBuffers.make(fixture.dataset, device: device),
                    numVectors: 7, numCentroids: 20, dimension: dimension)

                let label = "\(library), dimension \(dimension)"
                XCTAssertEqual(KNNBuffers.read(result.assignments, as: UInt32.self, count: 7), rows.map { $0[0].index }, label)
                XCTAssertEqual(KNNBuffers.read(result.distances, as: Float.self, count: 7).map(\.bitPattern),
                               rows.map { $0[0].distance.bitPattern }, label)
            }
        }
    }

    // MARK: - HDBSCAN core distances
    //
    // The core distance of a point is the distance to its k-th nearest *other* point, so `minSamples` can be
    // at most n − 1 (the bound VectorCore's `KNNGraph.bruteForce` uses). `HDBSCANDistanceModule` computed
    // `min(k + 1, n)` instead: a `minSamples` at or above the point count silently became "the distance to
    // the farthest point". It also left a core distance at 0 when a neighbour row came back short. Both are
    // errors now.

    private func assertInvalidInput(
        _ label: String, file: StaticString = #filePath, line: UInt = #line,
        _ operation: () async throws -> Void
    ) async {
        do {
            try await operation()
            XCTFail("\(label): expected an error", file: file, line: line)
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .invalidData, "\(label): \(error)", file: file, line: line)
        } catch {
            XCTFail("\(label): threw \(error), not VectorError.invalidInput", file: file, line: line)
        }
    }

    /// Twelve integer points in six dimensions, so squared distances are exact and the square root taken on
    /// the CPU from the same Float gives the same bits on both sides.
    func testCoreDistancesServeMinSamplesOfNMinus1AndThrowAtN() async throws {
        let fixture = KNNFixture.exactIntegers(queryCount: 12, datasetCount: 12, dimension: 6, selfJoin: true, seed: 37)
        let rows = KNNReference.exactSortedRows(fixture)   // row i: every point by (distance to i, index), i itself first

        try await ShippedKernelContexts.forEach { context, library in
            let module = try await HDBSCANDistanceModule(context: context)

            // Served: an ordinary minSamples, and the largest one there is, n − 1 = 11.
            for minSamples in [5, 11] {
                let result = try await module.computeMST(embeddings: fixture.dataset, minSamples: minSamples)
                let expected = rows.map { $0[minSamples].distance.squareRoot() }
                XCTAssertEqual(result.coreDistances.map(\.bitPattern), expected.map(\.bitPattern),
                               "\(library), minSamples \(minSamples)")
                XCTAssertEqual(result.mst.edges.count, 11, "\(library), minSamples \(minSamples)")
            }

            // Refused: the point count and above, and anything below 1.
            for minSamples in [12, 13, 0, -1] {
                await assertInvalidInput("\(library), minSamples \(minSamples) for 12 points") {
                    _ = try await module.computeMST(embeddings: fixture.dataset, minSamples: minSamples)
                }
            }

            // One point has no other point, so no minSamples is valid for it.
            await assertInvalidInput("\(library), one point") {
                _ = try await module.computeMST(embeddings: [fixture.dataset[0]], minSamples: 1)
            }

            // No points is not an error: there is nothing to compute.
            let empty = try await module.computeMST(embeddings: [], minSamples: 5)
            XCTAssertEqual(empty.pointCount, 0, library)
            XCTAssertTrue(empty.coreDistances.isEmpty, library)
        }
    }

    /// The other ceiling. The search asks the kernel for `minSamples + 1` neighbours, one of them the point
    /// itself, and the kernel serves at most 128, so `minSamples` stops at 127 however many points there
    /// are. 128 used to get past this module's own check and fail inside the kernel's parameter type, as an
    /// `IndexError` about "k 129", a number the caller never passed.
    func testCoreDistancesServeMinSamplesOf127AndThrowAbove() async throws {
        let fixture = KNNFixture.exactIntegers(queryCount: 130, datasetCount: 130, dimension: 6, selfJoin: true, seed: 73)
        let rows = KNNReference.exactSortedRows(fixture)

        try await ShippedKernelContexts.forEach { context, library in
            let module = try await HDBSCANDistanceModule(context: context)

            let result = try await module.computeMST(embeddings: fixture.dataset, minSamples: 127)
            XCTAssertEqual(result.coreDistances.map(\.bitPattern), rows.map { $0[127].distance.squareRoot().bitPattern },
                           "\(library), minSamples 127")
            XCTAssertEqual(result.mst.edges.count, 129, "\(library), minSamples 127")

            // 128 and 129 are below the point count, so only the kernel's limit refuses them.
            for minSamples in [128, 129] {
                do {
                    _ = try await module.computeMST(embeddings: fixture.dataset, minSamples: minSamples)
                    XCTFail("\(library), minSamples \(minSamples): expected an error")
                } catch let error as VectorError {
                    XCTAssertEqual(error.kind, .invalidData, "\(library), minSamples \(minSamples): \(error)")
                    XCTAssertTrue("\(error)".contains("127"), "\(library), minSamples \(minSamples): \(error)")
                } catch {
                    XCTFail("\(library), minSamples \(minSamples): threw \(error), not VectorError.invalidInput")
                }
            }
        }
    }

    /// The step from neighbour rows to core distances, on its own. A row shorter than k + 1 means the
    /// search did not return what was asked for; that used to become a core distance of 0.
    func testShortNeighbourRowThrows() throws {
        let full: [[(index: Int, distance: Float)]] = [
            [(index: 0, distance: 0), (index: 1, distance: 4), (index: 2, distance: 9)],
            [(index: 1, distance: 0), (index: 0, distance: 4), (index: 2, distance: 25)],
        ]
        XCTAssertEqual(try HDBSCANDistanceModule.coreDistances(fromNeighbourRows: full, k: 1), [2, 2])
        XCTAssertEqual(try HDBSCANDistanceModule.coreDistances(fromNeighbourRows: full, k: 2), [3, 5])

        let short: [[(index: Int, distance: Float)]] = [
            [(index: 0, distance: 0), (index: 1, distance: 4)],
            [(index: 1, distance: 0)],
        ]
        XCTAssertThrowsError(try HDBSCANDistanceModule.coreDistances(fromNeighbourRows: short, k: 1)) { error in
            XCTAssertEqual((error as? VectorError)?.kind, .invalidOperation, "\(error)")
            XCTAssertTrue("\(error)".contains("point 1"), "\(error)")
        }
    }

    // MARK: - IVF coarse encode

    /// Drives `IVFCoarseQuantizerKernel.encode` for (dimension, nprobe) on a real encoder, three queries
    /// against twelve centroids. Returns the message it refused with, or nil when it encoded.
    ///
    /// The command buffer is committed whether or not it threw (`RefusedEncode`), so a refusal that came
    /// after the dispatch had been encoded would overwrite the poison in the outputs.
    private func coarseEncodeRefusal(
        context: Metal4Context, kernel: IVFCoarseQuantizerKernel, dimension: Int, nprobe: Int
    ) throws -> String? {
        let device = context.device.rawDevice
        let queryCount = 3, centroidCount = 12
        let queries = try KNNBuffers.filled(Float(1), count: queryCount * dimension, device: device)
        let centroids = try KNNBuffers.filled(Float(2), count: centroidCount * dimension, device: device)
        let slots = queryCount * max(nprobe, 1)
        let indices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: slots, device: device)
        let distances = try KNNBuffers.filled(Float(12345), count: slots, device: device)
        let thrown = try RefusedEncode.commit(on: context) { encoder in
            try kernel.encode(
                into: encoder, queries: queries, centroids: centroids,
                outputIndices: indices, outputDistances: distances,
                numQueries: queryCount, numCentroids: centroidCount,
                dimension: dimension, nprobe: nprobe)
        }
        guard let thrown else { return nil }
        let place = "dimension \(dimension), nprobe \(nprobe)"
        XCTAssertEqual(KNNBuffers.read(indices, as: UInt32.self, count: slots),
                       [UInt32](repeating: 0xDEAD_BEEF, count: slots), "\(place): nothing may be written")
        XCTAssertEqual(KNNBuffers.read(distances, as: Float.self, count: slots),
                       [Float](repeating: 12345, count: slots), "\(place): nothing may be written")
        guard let error = thrown as? IndexError, case let .invalidInput(message) = error else {
            XCTFail("\(place): threw \(thrown), not IndexError.invalidInput")
            return "\(thrown)"
        }
        return message
    }

    /// The coarse quantiser's `encode` shares an encoder with other work, so it can only be the fused route.
    /// It must throw exactly when the fused route cannot serve the shape, and say so through the same query
    /// everything else uses.
    func testCoarseQuantizerEncodeThrowsExactlyWhenTheFusedRouteCannotServe() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await IVFCoarseQuantizerKernel(context: context)
            let cases: [(dimension: Int, nprobe: Int, throwsError: Bool)] = [
                (64, 8, false), (64, 9, true), (768, 8, false), (768, 9, true),
                // Past the fused route's dimension every nprobe is refused here, 8 included.
                (769, 8, true), (769, 9, true), (769, 1, true),
            ]
            for testCase in cases {
                let refusal = try coarseEncodeRefusal(
                    context: context, kernel: kernel, dimension: testCase.dimension, nprobe: testCase.nprobe)
                let label = "\(library), dimension \(testCase.dimension), nprobe \(testCase.nprobe)"
                XCTAssertEqual(refusal != nil, testCase.throwsError, label)
                XCTAssertEqual(
                    refusal != nil, !FusedL2TopKKernel.fusedRouteCanServe(dimension: testCase.dimension, k: testCase.nprobe),
                    "\(label): encode and the capability query disagree")
                if let refusal {
                    // The quantiser's own refusal, in its own terms. The fused kernel's `encode` behind it
                    // would refuse the same shapes with a message about `k`; this one has to come first.
                    XCTAssertTrue(refusal.contains("nprobe \(testCase.nprobe)") && refusal.contains("findNearestCentroids"),
                                  "\(label): \(refusal)")
                }
            }

            // A shape no kernel route serves is refused as that. Pointing its caller at
            // findNearestCentroids() would send them to an entry that refuses it too.
            let unservable: [(dimension: Int, nprobe: Int, says: String)] = [
                (64, 0, "must be positive"), (64, 129, "129 exceeds"), (4097, 8, "dimension 4097 exceeds"),
            ]
            for testCase in unservable {
                let refusal = try coarseEncodeRefusal(
                    context: context, kernel: kernel, dimension: testCase.dimension, nprobe: testCase.nprobe)
                let label = "\(library), dimension \(testCase.dimension), nprobe \(testCase.nprobe)"
                let message = try XCTUnwrap(refusal, "\(label): must be refused")
                XCTAssertTrue(message.contains(testCase.says), "\(label): \(message)")
                XCTAssertFalse(message.contains("findNearestCentroids"), "\(label): \(message)")
            }
        }
    }
}
