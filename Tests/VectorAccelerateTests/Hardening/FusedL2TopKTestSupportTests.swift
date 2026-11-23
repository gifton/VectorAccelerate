//
//  FusedL2TopKTestSupportTests.swift
//  VectorAccelerateTests
//
//  Checks of the shared fixtures in Utilities/FusedL2TopKTestSupport.swift. The route tests lean on two
//  properties of them that would otherwise be assumed: that a kernel class built on a
//  `ShippedKernelContexts` context really loads from that context's library, and that the integer fixture
//  really is exact in Float32 while still containing the ties and duplicates the ordering tests need.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FusedL2TopKTestSupportTests: XCTestCase {

    func testEachContextServesItsOwnLibrary() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let expected = try ShippedMetalLibraries.entries(device: device).map(\.label)

        var seen: [String] = []
        try await ShippedKernelContexts.forEach { context, label in
            let library = try await context.shaderCompiler.getDefaultLibrary()
            XCTAssertNotNil(library.makeFunction(name: "fused_l2_topk"), label)
            _ = try await FusedL2TopKKernel(context: context)
            seen.append(label)
        }

        XCTAssertEqual(seen, expected)
        XCTAssertFalse(seen.isEmpty)
    }

    func testExactFixtureIsExactInFloat32AndHasTiesAndDuplicates() {
        let fixture = KNNFixture.exactIntegers(
            queryCount: 5, datasetCount: 150, dimension: 4096, selfJoin: false, seed: 31)
        XCTAssertEqual(fixture.queries.count, 5)
        XCTAssertEqual(fixture.dataset.count, 150)
        XCTAssertEqual(fixture.dimension, 4096)

        // Traps if a coordinate is not an integer or a squared distance reaches 2^24.
        let rows = KNNReference.exactSortedRows(fixture)
        XCTAssertEqual(rows.count, 5)
        XCTAssertTrue(rows.allSatisfy { $0.count == 150 })

        // Sorted by (distance, index), and at least one row holds a tie for the index rule to break.
        for row in rows {
            for (a, b) in zip(row, row.dropFirst()) {
                XCTAssertTrue(a.distance < b.distance || (a.distance == b.distance && a.index < b.index))
            }
        }
        XCTAssertTrue(rows.contains { row in zip(row, row.dropFirst()).contains { $0.distance == $1.distance } },
                      "the fixture has no tied distances")
        XCTAssertGreaterThan(fixture.dataset.count, Set(fixture.dataset).count, "the fixture has no duplicate rows")

        let selfJoin = KNNFixture.exactIntegers(
            queryCount: 40, datasetCount: 40, dimension: 769, selfJoin: true, seed: 31)
        XCTAssertEqual(selfJoin.queries, selfJoin.dataset)
        XCTAssertTrue(KNNReference.exactSortedRows(selfJoin).allSatisfy { $0[0].distance == 0 })
    }

    func testReferenceHelpersPadAndBound() {
        let row: [KNNReference.Entry] = [(index: 3, distance: 1), (index: 0, distance: 4)]
        let padded = KNNReference.topK(row, k: 4)
        XCTAssertEqual(padded.indices, [3, 0, 0xFFFF_FFFF, 0xFFFF_FFFF])
        XCTAssertEqual(padded.distances, [1, 4, .infinity, .infinity])

        let truncated = KNNReference.topK(row, k: 1)
        XCTAssertEqual(truncated.indices, [3])
        XCTAssertEqual(truncated.distances, [1])

        let flat = KNNReference.flatTopK([row, row], k: 3)
        XCTAssertEqual(flat.indices, [3, 0, 0xFFFF_FFFF, 3, 0, 0xFFFF_FFFF])
        XCTAssertEqual(flat.distances, [1, 4, .infinity, 1, 4, .infinity])

        XCTAssertEqual(KNNReference.summationBound(dimension: 4096), 4098 * 0x1p-24)

        let wide = KNNReference.doubleDistances(queries: [[0, 0, 0]], dataset: [[1, 2, 2], [0, 0, 0]])
        XCTAssertEqual(wide, [[9, 0]])
    }
}
