//
//  FusedL2TopKTestSupportTests.swift
//  VectorAccelerateTests
//
//  Checks of the shared fixtures in Utilities/FusedL2TopKTestSupport.swift. The route tests lean on two
//  properties of them that would otherwise be assumed: that a kernel class built on a
//  `ShippedKernelContexts` context loads from that context's library, and that the integer fixture really
//  is exact in Float32 while still containing the ties and duplicates the ordering tests need.
//
//  What the first property rests on, since no test can ask a pipeline which library it came from:
//    - the context's default library is the installed one (`testEachContextServesItsOwnLibrary`);
//    - a kernel class reads that library when it is constructed: a default library without the merge kernel
//      fails `FusedL2TopKKernel.init` (`FusedL2TopKRoutePolicyTests.testInitThrowsWhenTheMergeKernelIsMissing`);
//    - none of the kernel sources the per-library tests construct goes through the context's pipeline
//      cache, which is keyed by function name alone and warmed from whichever library was the default at
//      context creation (`testKernelClassesBuiltPerLibraryDoNotUseTheContextPipelineCache`).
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

    /// The kernel sources constructed, directly or through an index or a module, by the tests that use
    /// `ShippedKernelContexts`. A file added to those tests belongs in this list.
    private static let perLibraryKernelSources = [
        "Kernels/Metal4/FusedL2TopKKernel.swift",
        "Kernels/Metal4/TopKSelectionKernel.swift",
        "Kernels/Metal4/WarpOptimizedSelectionKernel.swift",
        "Kernels/Metal4/TopKMergeKernel.swift",
        "Kernels/Metal4/BoruvkaMSTKernel.swift",
        "Modules/HDBSCANDistanceModule.swift",
        "Index/Kernels/IVF/IVFCoarseQuantizerKernel.swift",
        "Index/Kernels/IVF/IVFListSearchKernel.swift",
        "Index/Kernels/IVF/IVFSearchPipeline.swift",
        "Index/Kernels/Clustering/KMeansAssignKernel.swift",
        "Index/Kernels/Clustering/KMeansPipeline.swift",
        "Index/Kernels/Clustering/KMeansUpdateKernel.swift",
        "Index/Kernels/Clustering/KMeansPlusPlusKernel.swift",
        "Index/Kernels/Clustering/KMeansConvergenceKernel.swift",
        "Index/AcceleratedVectorIndex.swift",
        "Index/Internal/IVFStructure.swift",
    ]

    /// A kernel that asked `Metal4Context.getPipeline` (or the shader compiler's `getPipelineState`) for
    /// its pipeline would get it from a cache keyed by function name alone. That cache is warmed when the
    /// context is created, from the library that was the default then, before `ShippedKernelContexts`
    /// installs the library under test. Such a kernel would run the first library's code under every
    /// label, and every per-library test of it would pass on one library three times. Several kernels in
    /// the package do use that cache; none of the ones these tests construct may.
    func testKernelClassesBuiltPerLibraryDoNotUseTheContextPipelineCache() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // Hardening
            .deletingLastPathComponent()   // VectorAccelerateTests
            .deletingLastPathComponent()   // Tests
            .deletingLastPathComponent()   // repo root
            .appendingPathComponent("Sources/VectorAccelerate")
        guard FileManager.default.fileExists(atPath: sources.path) else {
            throw XCTSkip("repo sources not present at \(sources.path) (running outside the repo)")
        }

        var loadsFromTheDefaultLibrary = 0
        for relative in Self.perLibraryKernelSources {
            let url = sources.appendingPathComponent(relative)
            let code = String(LostStoreShapeGuardTests.mask(try String(contentsOf: url, encoding: .utf8)))
            for forbidden in ["getPipeline(", "getPipelineState(", "pipelineCache"] {
                XCTAssertFalse(code.contains(forbidden),
                               "\(relative) uses \(forbidden), a cache that is not keyed by library")
            }
            if code.contains("makeFunction(") {
                XCTAssertTrue(code.contains("shaderCompiler.getDefaultLibrary()"),
                              "\(relative) makes functions from a library other than the context's default")
                loadsFromTheDefaultLibrary += 1
            }
        }
        XCTAssertGreaterThanOrEqual(loadsFromTheDefaultLibrary, 8, "the scan found too few kernels that load functions")

        // The scan can see the thing it forbids: this kernel does use the cache.
        let counterexample = String(LostStoreShapeGuardTests.mask(
            try String(contentsOf: sources.appendingPathComponent("Kernels/Metal4/LearnedDistanceKernel.swift"), encoding: .utf8)))
        XCTAssertTrue(counterexample.contains("getPipeline("), "the counterexample no longer uses the pipeline cache")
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
