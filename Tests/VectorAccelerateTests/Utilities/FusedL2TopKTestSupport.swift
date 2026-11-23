//
//  FusedL2TopKTestSupport.swift
//  VectorAccelerateTests
//
//  Shared pieces of the fused L2 top-k route tests:
//
//    ShippedKernelContexts — runs a kernel-class test once per library the build ships, so the public
//                            kernel types (not only raw pipelines) are exercised on every library route.
//    KNNFixture            — nearest-neighbour inputs: integer rows that are exact in Float32, and random rows.
//    KNNReference          — CPU references: exact rows under the library's ordering, and Double distances
//                            with the stated summation bound.
//    KNNBuffers            — buffer upload and readback.
//
//  Why two fixtures. The fused kernel sums squared differences into one scalar and the two-pass distance
//  kernel into four lanes, both under fast math, so a random pair can get two different Float32 distances.
//  Ordering is therefore tested on integer rows: every difference, product and partial sum is an integer
//  below 2^24, so every association and either contraction choice gives the same bits, and the CPU
//  reference can be compared bit for bit (`exactSortedRows` traps if the precondition does not hold).
//  Random rows are compared with a Double reference under `summationBound`, which is stated from the
//  arithmetic and not tuned to the output.
//

import XCTest
import Accelerate
@preconcurrency import Metal
@testable import VectorAccelerate

// MARK: - One context per shipped library

enum ShippedKernelContexts {

    /// The libraries are compiled or loaded once per device and reused: the runtime-compiled one takes
    /// seconds to build and every test method would otherwise rebuild it.
    private final class LibraryCache: @unchecked Sendable {
        private let lock = NSLock()
        private var device: (any MTLDevice)?
        private var cached: [ShippedMetalLibraries.Entry] = []

        func entries(for device: any MTLDevice) throws -> [ShippedMetalLibraries.Entry] {
            lock.lock()
            defer { lock.unlock() }
            if let known = self.device, known === device { return cached }
            let fresh = try ShippedMetalLibraries.entries(device: device)
            self.device = device
            self.cached = fresh
            return fresh
        }
    }

    private static let cache = LibraryCache()

    /// Runs `body` once per library this build ships (`ShippedMetalLibraries.entries`), each time on a fresh
    /// `Metal4Context` whose shader compiler has that library set as its default, so every kernel class
    /// built on the context loads its functions from it. Skips when the host has no Metal device.
    ///
    /// The installation is checked here (`getDefaultLibrary()` returns the installed object) and end to end
    /// by `FusedL2TopKTestSupportTests.testEachContextServesItsOwnLibrary`.
    static func forEach(_ body: (Metal4Context, _ label: String) async throws -> Void) async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        var index = 0
        var count = 1
        while index < count {
            let context = try await Metal4Context()
            // Libraries belong to a device, so they are taken from this context's own device.
            let entries = try cache.entries(for: context.device.rawDevice)
            count = entries.count
            guard index < count else { break }
            let entry = entries[index]

            await context.shaderCompiler.setDefaultLibrary(entry.library)
            let installed = try await context.shaderCompiler.getDefaultLibrary()
            XCTAssertTrue(installed === entry.library, "the \(entry.label) library is not the context's default library")

            try await body(context, entry.label)
            index += 1
        }
    }
}

// MARK: - Fixtures

struct KNNFixture {
    let queries: [[Float]]
    let dataset: [[Float]]

    var dimension: Int { dataset[0].count }

    /// Integer rows with ties and duplicates by construction.
    ///
    /// Five prototype rows with entries in 0...2. Dataset row `j` is prototype `j % 5` with coordinate
    /// `(j * 7) % dimension` raised by `j % 3`, so every third row is an exact copy of its prototype and rows
    /// of one prototype sit at small integer distances from each other. Query row `q` is prototype
    /// `(q + 1) % 5` with coordinate `(q * 11 + 3) % dimension` raised by 1. With `selfJoin` the queries are
    /// the dataset and `queryCount` must equal `datasetCount`.
    ///
    /// Entries stay in 0...4, so a squared distance is at most 16 × dimension: 65,536 at 4,096 dimensions,
    /// far below 2^24.
    static func exactIntegers(
        queryCount: Int, datasetCount: Int, dimension: Int, selfJoin: Bool, seed: UInt64
    ) -> KNNFixture {
        precondition(!selfJoin || queryCount == datasetCount, "a self-join has as many queries as dataset rows")
        var rng = TestRNG(seed: seed)
        let prototypes: [[Float]] = (0..<5).map { _ in
            (0..<dimension).map { _ in Float(rng.nextInt(in: 0...2)) }
        }
        let dataset: [[Float]] = (0..<datasetCount).map { j in
            var row = prototypes[j % 5]
            row[(j * 7) % dimension] += Float(j % 3)
            return row
        }
        if selfJoin { return KNNFixture(queries: dataset, dataset: dataset) }
        let queries: [[Float]] = (0..<queryCount).map { q in
            var row = prototypes[(q + 1) % 5]
            row[(q * 11 + 3) % dimension] += 1
            return row
        }
        return KNNFixture(queries: queries, dataset: dataset)
    }

    /// Rows drawn uniformly from -1...1. With `selfJoin` the queries are the dataset.
    static func randomUniform(
        queryCount: Int, datasetCount: Int, dimension: Int, selfJoin: Bool, seed: UInt64
    ) -> KNNFixture {
        precondition(!selfJoin || queryCount == datasetCount, "a self-join has as many queries as dataset rows")
        var rng = TestRNG(seed: seed)
        func rows(_ count: Int) -> [[Float]] {
            (0..<count).map { _ in (0..<dimension).map { _ in rng.nextFloat(in: -1...1) } }
        }
        let dataset = rows(datasetCount)
        return KNNFixture(queries: selfJoin ? dataset : rows(queryCount), dataset: dataset)
    }
}

// MARK: - CPU references

enum KNNReference {
    static let sentinelIndex: UInt32 = 0xFFFF_FFFF

    typealias Entry = (index: UInt32, distance: Float)

    /// Squared L2 distances in integer arithmetic, each row sorted by the library's ordering for finite
    /// values: ascending distance, ties to the smaller index.
    ///
    /// Traps unless every coordinate is an integer and every squared distance is below 2^24, the two
    /// conditions under which the Float32 value is exact whatever order the GPU sums in.
    static func exactSortedRows(_ fixture: KNNFixture) -> [[Entry]] {
        let dimension = fixture.dimension
        func integers(_ rows: [[Float]]) -> [Int32] {
            var flat: [Int32] = []
            flat.reserveCapacity(rows.count * dimension)
            for row in rows {
                precondition(row.count == dimension, "ragged fixture")
                for value in row {
                    guard let exact = Int32(exactly: value) else { preconditionFailure("non-integer coordinate \(value)") }
                    flat.append(exact)
                }
            }
            return flat
        }
        let queries = integers(fixture.queries)
        let dataset = integers(fixture.dataset)
        let datasetCount = fixture.dataset.count

        return queries.withUnsafeBufferPointer { q in
            dataset.withUnsafeBufferPointer { v in
                (0..<fixture.queries.count).map { queryIndex in
                    var row: [Entry] = []
                    row.reserveCapacity(datasetCount)
                    let queryBase = queryIndex * dimension
                    for datasetIndex in 0..<datasetCount {
                        let datasetBase = datasetIndex * dimension
                        var sum = 0
                        for d in 0..<dimension {
                            let diff = Int(q[queryBase + d]) - Int(v[datasetBase + d])
                            sum += diff * diff
                        }
                        precondition(sum < 1 << 24, "squared distance \(sum) is not exact in Float32 sums")
                        row.append((index: UInt32(datasetIndex), distance: Float(sum)))
                    }
                    row.sort { $0.distance != $1.distance ? $0.distance < $1.distance : $0.index < $1.index }
                    return row
                }
            }
        }
    }

    /// First `k` of a sorted row, padded to `k` with (sentinelIndex, +infinity) the way every kernel route pads.
    static func topK(_ row: [Entry], k: Int) -> (indices: [UInt32], distances: [Float]) {
        var indices = row.prefix(k).map(\.index)
        var distances = row.prefix(k).map(\.distance)
        if indices.count < k {
            indices.append(contentsOf: [UInt32](repeating: sentinelIndex, count: k - indices.count))
            distances.append(contentsOf: [Float](repeating: .infinity, count: k - distances.count))
        }
        return (indices, distances)
    }

    /// `topK` of every row, concatenated in query order: the layout of a result buffer of `rows.count × k`.
    static func flatTopK(_ rows: [[Entry]], k: Int) -> (indices: [UInt32], distances: [Float]) {
        var indices: [UInt32] = []
        var distances: [Float] = []
        indices.reserveCapacity(rows.count * k)
        distances.reserveCapacity(rows.count * k)
        for row in rows {
            let top = topK(row, k: k)
            indices.append(contentsOf: top.indices)
            distances.append(contentsOf: top.distances)
        }
        return (indices, distances)
    }

    /// Squared L2 distances in Double, `[query][dataset]`.
    ///
    /// Summed by vDSP in an unspecified order. In Double that order moves the result by about
    /// `dimension × 2^-53` relative, a factor of 2^29 below `summationBound`, so it does not matter
    /// which order it is.
    static func doubleDistances(queries: [[Float]], dataset: [[Float]]) -> [[Double]] {
        let wideDataset = dataset.map { $0.map(Double.init) }
        return queries.map { query in
            let wideQuery = query.map(Double.init)
            return wideDataset.map { row in
                precondition(row.count == wideQuery.count, "ragged fixture")
                var result = 0.0
                vDSP_distancesqD(wideQuery, 1, row, 1, &result, vDSP_Length(row.count))
                return result
            }
        }
    }

    static func doubleDistances(_ fixture: KNNFixture) -> [[Double]] {
        doubleDistances(queries: fixture.queries, dataset: fixture.dataset)
    }

    /// `(d + 2) × 2^-24`: the relative bound on a Float32 sum of `d` non-negative squared differences, in
    /// any order, against the true value.
    ///
    /// Each term is formed with at most three roundings (the subtraction, the square, the addition; a fused
    /// multiply-add makes it two), and summing `d` non-negative terms in any order adds at most `d − 1` more,
    /// each of relative size 2^-24. It assumes round-to-nearest arithmetic and no overflow or underflow.
    /// Those are assumptions about the GPU; a comparison under this bound is what checks them.
    static func summationBound(dimension: Int) -> Double {
        Double(dimension + 2) * 0x1p-24
    }
}

// MARK: - Buffers

enum KNNBuffers {
    /// Row-major upload of equal-length rows.
    static func make(_ rows: [[Float]], device: any MTLDevice) throws -> any MTLBuffer {
        let flat = rows.flatMap { $0 }
        precondition(!flat.isEmpty, "Metal refuses a zero-length buffer")
        return try XCTUnwrap(device.makeBuffer(
            bytes: flat, length: flat.count * MemoryLayout<Float>.stride, options: .storageModeShared))
    }

    /// `count` elements filled with `value`, for outputs that must show which slots a kernel wrote.
    static func filled<T: BitwiseCopyable>(_ value: T, count: Int, device: any MTLDevice) throws -> any MTLBuffer {
        let values = [T](repeating: value, count: count)
        return try XCTUnwrap(device.makeBuffer(
            bytes: values, length: count * MemoryLayout<T>.stride, options: .storageModeShared))
    }

    static func read<T: BitwiseCopyable>(_ buffer: any MTLBuffer, as type: T.Type, count: Int) -> [T] {
        precondition(buffer.length >= count * MemoryLayout<T>.stride, "reading past the end of the buffer")
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: T.self), count: count))
    }
}

// MARK: - Exact comparison of one execute call

/// An integer fixture with its buffers and its reference rows, built once and reused across `k`,
/// configurations and routes.
struct KNNExactCase {
    let fixture: KNNFixture
    let sortedRows: [[KNNReference.Entry]]
    let queries: any MTLBuffer
    let dataset: any MTLBuffer

    init(fixture: KNNFixture, device: any MTLDevice) throws {
        self.fixture = fixture
        self.sortedRows = KNNReference.exactSortedRows(fixture)
        self.queries = try KNNBuffers.make(fixture.queries, device: device)
        self.dataset = try KNNBuffers.make(fixture.dataset, device: device)
    }

    func parameters(k: Int) throws -> FusedL2TopKParameters {
        try FusedL2TopKParameters(
            numQueries: fixture.queries.count, numDataset: fixture.dataset.count,
            dimension: fixture.dimension, k: k)
    }

    /// Runs `execute` and holds the whole result to the reference:
    ///  - the reported route equals `expectedRoute` and equals `FusedL2TopKKernel.route(for:config:)`;
    ///  - all `numQueries × k` indices equal the reference, sentinel padding included;
    ///  - with distances, their bit patterns equal the reference; without, `distances` is nil.
    @discardableResult
    func assertExecuteMatchesReference(
        kernel: FusedL2TopKKernel, k: Int, config: Metal4FusedL2Config,
        expectedRoute: FusedL2TopKRoute, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws -> Metal4FusedL2TopKResult {
        let parameters = try parameters(k: k)
        let result = try await kernel.execute(
            queries: queries, dataset: dataset, parameters: parameters, config: config)

        XCTAssertEqual(result.route, expectedRoute, "\(label): reported route", file: file, line: line)
        XCTAssertEqual(result.route, FusedL2TopKKernel.route(for: parameters, config: config),
                       "\(label): reported route differs from the route query", file: file, line: line)

        let slots = fixture.queries.count * k
        XCTAssertEqual(result.numQueries, fixture.queries.count, label, file: file, line: line)
        XCTAssertEqual(result.k, k, label, file: file, line: line)
        let expected = KNNReference.flatTopK(sortedRows, k: k)

        KNNAssert.same(KNNBuffers.read(result.indices, as: UInt32.self, count: slots), expected.indices,
                       k: k, "\(label): indices", file: file, line: line)
        if config.includeDistances {
            let distances = try XCTUnwrap(result.distances, "\(label): distances missing", file: file, line: line)
            KNNAssert.same(KNNBuffers.read(distances, as: Float.self, count: slots).map(\.bitPattern),
                           expected.distances.map(\.bitPattern),
                           k: k, "\(label): distance bit patterns", file: file, line: line)
        } else {
            XCTAssertNil(result.distances, "\(label): distances were not asked for", file: file, line: line)
        }
        return result
    }
}

enum KNNAssert {
    /// Array equality that reports the first differing slot as (query, rank) instead of printing both arrays.
    static func same<T: Equatable>(
        _ actual: [T], _ expected: [T], k: Int, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard actual != expected else { return }
        guard actual.count == expected.count else {
            XCTFail("\(label): \(actual.count) values, expected \(expected.count)", file: file, line: line)
            return
        }
        let slot = zip(actual, expected).enumerated().first { $0.element.0 != $0.element.1 }!.offset
        let differing = zip(actual, expected).filter { $0 != $1 }.count
        XCTFail("\(label): \(differing) of \(actual.count) slots differ; first at query \(slot / k) rank \(slot % k): "
                + "got \(actual[slot]), expected \(expected[slot])", file: file, line: line)
    }
}
