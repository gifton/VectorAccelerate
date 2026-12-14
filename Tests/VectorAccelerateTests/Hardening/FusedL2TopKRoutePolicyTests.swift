//
//  FusedL2TopKRoutePolicyTests.swift
//  VectorAccelerateTests
//
//  What `FusedL2TopKKernel` promises about its kernel routes, checked on the GPU against every library the
//  build ships (consumer port, work order item 3.1):
//
//    - a result names the kernel route that served it, and that route is the one the public route query
//      predicts for the same shape and configuration;
//    - with chunking off, a shape whose distance matrix overflows `Int` or exceeds the device's buffer
//      limit is refused with an error, not a trap. (With chunking on, the other allocations of such a
//      shape are not guarded yet; that is recorded for the next batch.)
//    - the fused-only entry `encode(into:)` throws outside the fused route's limits before it encodes
//      anything, and always binds the distances buffer its shader declares;
//    - a library without the merge kernel fails at construction;
//    - `Metal4FusedL2Config.threadgroupSize` is deprecated and not honoured.
//
//  The full dimension × k matrix lives in FusedL2TopKRouteMatrixTests. Apart from the one 769-dimension
//  refusal in the encode test, these tests stay at 768 dimensions and below, where every route was
//  already reachable before the 768-dimension guard moved.
//

import XCTest
@preconcurrency import Metal
import VectorCore
@testable import VectorAccelerate

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FusedL2TopKRoutePolicyTests: XCTestCase {

    // MARK: - Route reporting

    /// Q 5 × N 150 at 64 dimensions: a 3,000-byte distance matrix. A 740-byte guardrail gives five chunks of
    /// 37, 37, 37, 37 and 2 rows.
    func testResultReportsTheRouteThatServed() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 7),
                device: context.device.rawDevice)

            let chunkedGPUMerge = Metal4FusedL2Config(maxDistanceMatrixBytes: 740)
            let chunkedCPUMerge = Metal4FusedL2Config(maxDistanceMatrixBytes: 740, preferGPUMergeInChunkedFallback: false)

            let cases: [(k: Int, config: Metal4FusedL2Config, name: String, route: FusedL2TopKRoute)] = [
                (8, .default, "default", .fused),
                (9, .default, "default", .twoPassWarpSelection),
                (32, .default, "default", .twoPassWarpSelection),
                (33, .default, "default", .twoPassStandardSelection),
                (9, chunkedGPUMerge, "740 bytes, GPU merge", .chunkedGPUMerge),
                (33, chunkedGPUMerge, "740 bytes, GPU merge", .chunkedGPUMerge),
                (9, chunkedCPUMerge, "740 bytes, CPU merge", .chunkedCPUMerge),
                (33, chunkedCPUMerge, "740 bytes, CPU merge", .chunkedCPUMerge),
                // The fused route materialises no distance matrix, so the guardrail does not move it.
                (8, chunkedGPUMerge, "740 bytes, GPU merge", .fused),
                (8, chunkedCPUMerge, "740 bytes, CPU merge", .fused),
            ]
            for testCase in cases {
                try await exact.assertExecuteMatchesReference(
                    kernel: kernel, k: testCase.k, config: testCase.config, expectedRoute: testCase.route,
                    "\(library), k \(testCase.k), \(testCase.name)")
            }
        }
    }

    // MARK: - The fused-only entry

    /// `encode(into:)` dispatches the fused kernel and nothing else. Its only check on `k` used to be an
    /// `assert`, which release builds drop: a release caller passing `k` above 8 got an inexact result with
    /// no error. It now throws for a shape the fused route cannot serve, before touching the encoder.
    func testEncodeThrowsWhenTheFusedRouteCannotServe() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 11),
                device: device)
            let queries = exact.queries, dataset = exact.dataset

            // Each refusal is driven on a command buffer that is committed afterwards (`RefusedEncode`), so
            // the poison in the outputs would be overwritten if the kernel had encoded its dispatch before
            // throwing: the fused shader publishes sentinels for a shape past its limits.

            // k = 9 at 64 dimensions: one past the fused route's k.
            let refusedSlots = 5 * 9
            let refusedIndices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: refusedSlots, device: device)
            let refusedDistances = try KNNBuffers.filled(Float(12345), count: refusedSlots, device: device)
            let refused = try exact.parameters(k: 9)
            let refusal = try RefusedEncode.commit(on: context) { encoder in
                try kernel.encode(
                    into: encoder, queries: queries, dataset: dataset,
                    outputIndices: refusedIndices, outputDistances: refusedDistances, parameters: refused)
            }
            if let error = refusal as? IndexError, case let .invalidInput(message) = error {
                XCTAssertTrue(message.contains("k 9"), "\(library): \(message)")
            } else {
                XCTFail("\(library): encode must throw IndexError.invalidInput for k 9, got \(String(describing: refusal))")
            }
            XCTAssertEqual(KNNBuffers.read(refusedIndices, as: UInt32.self, count: refusedSlots),
                           [UInt32](repeating: 0xDEAD_BEEF, count: refusedSlots), "\(library): nothing may be written")
            XCTAssertEqual(KNNBuffers.read(refusedDistances, as: Float.self, count: refusedSlots),
                           [Float](repeating: 12345, count: refusedSlots), "\(library): nothing may be written")

            // k = 8 at 769 dimensions: one past the fused route's dimension. The parameters are valid for the
            // kernel now, so it is this entry that has to refuse them.
            let wide = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 769, selfJoin: false, seed: 11),
                device: device)
            let wideQueries = wide.queries, wideDataset = wide.dataset
            let wideIndices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: 5 * 8, device: device)
            let wideDistances = try KNNBuffers.filled(Float(12345), count: 5 * 8, device: device)
            let wideParameters = try wide.parameters(k: 8)
            let wideRefusal = try RefusedEncode.commit(on: context) { encoder in
                try kernel.encode(
                    into: encoder, queries: wideQueries, dataset: wideDataset,
                    outputIndices: wideIndices, outputDistances: wideDistances, parameters: wideParameters)
            }
            if let error = wideRefusal as? IndexError, case let .invalidInput(message) = error {
                XCTAssertTrue(message.contains("dimension 769"), "\(library): \(message)")
            } else {
                XCTFail("\(library): encode must throw IndexError.invalidInput for dimension 769, got \(String(describing: wideRefusal))")
            }
            XCTAssertEqual(KNNBuffers.read(wideIndices, as: UInt32.self, count: 5 * 8),
                           [UInt32](repeating: 0xDEAD_BEEF, count: 5 * 8), "\(library): nothing may be written")
            XCTAssertEqual(KNNBuffers.read(wideDistances, as: Float.self, count: 5 * 8),
                           [Float](repeating: 12345, count: 5 * 8), "\(library): nothing may be written")

            // Control: k = 8 is served, into the caller's buffers and no further.
            let slots = 5 * 8
            let indices = try KNNBuffers.filled(UInt32(0xDEAD_BEEF), count: slots + 2, device: device)
            let distances = try KNNBuffers.filled(Float(12345), count: slots + 2, device: device)
            let served = try exact.parameters(k: 8)
            try await context.executeAndWait { _, encoder in
                try kernel.encode(
                    into: encoder, queries: queries, dataset: dataset,
                    outputIndices: indices, outputDistances: distances, parameters: served)
            }
            let expected = KNNReference.flatTopK(exact.sortedRows, k: 8)
            KNNAssert.same(KNNBuffers.read(indices, as: UInt32.self, count: slots), expected.indices,
                           k: 8, "\(library): indices")
            KNNAssert.same(KNNBuffers.read(distances, as: Float.self, count: slots).map(\.bitPattern),
                           expected.distances.map(\.bitPattern), k: 8, "\(library): distance bit patterns")
            XCTAssertEqual(Array(KNNBuffers.read(indices, as: UInt32.self, count: slots + 2).suffix(2)),
                           [0xDEAD_BEEF, 0xDEAD_BEEF], "\(library): index canaries")
            XCTAssertEqual(Array(KNNBuffers.read(distances, as: Float.self, count: slots + 2).suffix(2)),
                           [12345, 12345], "\(library): distance canaries")
        }
    }

    // MARK: - Indices only (work order item 3.2, the fused site)
    //
    // `fused_l2_topk` declares `result_distances` at buffer index 3. A caller that wanted indices only left
    // it unbound and relied on the shader's null test, which Metal API validation does not accept: the
    // process aborts with "missing Buffer binding at index 3 for result_distances[0]". Validation is on by
    // default when an app runs from Xcode in a debug configuration.
    //
    // The two tests below pass with or without the fix when validation is off. Their claim, that a buffer
    // is bound, is exercised by running them under MTL_DEBUG_LAYER=1, where the unfixed code aborts.

    /// `encode(into:)` with `outputDistances: nil`.
    func testEncodeWithNilDistancesBindsScratch() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 13),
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

    /// `execute` on the fused route with `includeDistances: false`.
    func testFusedRouteWithoutDistancesBindsDistances() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 17),
                device: context.device.rawDevice)

            for k in [1, 8] {
                let result = try await exact.assertExecuteMatchesReference(
                    kernel: kernel, k: k, config: Metal4FusedL2Config(includeDistances: false),
                    expectedRoute: .fused, "\(library), k \(k), indices only")
                XCTAssertNil(result.distances, "\(library), k \(k)")
                XCTAssertEqual(result.results(for: 0).count, k, "\(library), k \(k)")
            }
        }
    }

    // MARK: - threadgroupSize

    /// `Metal4FusedL2Config.threadgroupSize` was accepted, clamped to 256 and never read: the fused dispatch
    /// is 256 threads per threadgroup whatever it says. The owner chose to deprecate it rather than honour
    /// it, because partial SIMD groups are not established anywhere in the library.
    ///
    /// A deprecation changes nothing at run time, so this test passes before and after it. It pins what
    /// "not honoured" means: the value is still reported back, the dispatch geometry ignores it, and the
    /// results are the same.
    @available(*, deprecated, message: "exercises the deprecated threadgroupSize on purpose")
    func testThreadgroupSizeIsNotHonoured() async throws {
        let narrow = Metal4FusedL2Config(threadgroupSize: 64)
        XCTAssertEqual(narrow.threadgroupSize, 64)
        XCTAssertEqual(Metal4FusedL2Config(threadgroupSize: 4096).threadgroupSize, 256)
        XCTAssertEqual(Metal4FusedL2Config().threadgroupSize, 256)
        XCTAssertEqual(Metal4FusedL2Config.default.threadgroupSize, 256)

        // The other fields are untouched by which initialiser built the value.
        let custom = Metal4FusedL2Config(
            includeDistances: false, threadgroupSize: 64, maxDistanceMatrixBytes: 740,
            enableChunkedFallback: false, preferGPUMergeInChunkedFallback: false)
        XCTAssertFalse(custom.includeDistances)
        XCTAssertEqual(custom.maxDistanceMatrixBytes, 740)
        XCTAssertFalse(custom.enableChunkedFallback)
        XCTAssertFalse(custom.preferGPUMergeInChunkedFallback)

        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            let exact = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 19),
                device: device)
            let queries = exact.queries, dataset = exact.dataset

            // The geometry the kernel dispatches.
            let indices = try KNNBuffers.filled(UInt32(0), count: 5 * 8, device: device)
            let parameters = try exact.parameters(k: 8)
            let geometry: Metal4EncodingResult = try await context.execute { _, encoder in
                try kernel.encode(
                    into: encoder, queries: queries, dataset: dataset,
                    outputIndices: indices, outputDistances: nil, parameters: parameters)
            }
            XCTAssertEqual(geometry.threadsPerThreadgroup.width, 256, library)
            XCTAssertEqual(geometry.threadsPerThreadgroup.width, FusedL2TopKKernel.fusedThreadsPerThreadgroup, library)
            XCTAssertEqual(geometry.threadgroups.width, 5, library)

            // A configuration asking for 64 gives the same exact results, on the fused route and beyond it.
            try await exact.assertExecuteMatchesReference(
                kernel: kernel, k: 8, config: narrow, expectedRoute: .fused, "\(library), threadgroupSize 64, k 8")
            try await exact.assertExecuteMatchesReference(
                kernel: kernel, k: 9, config: narrow, expectedRoute: .twoPassWarpSelection,
                "\(library), threadgroupSize 64, k 9")
        }
    }

    // MARK: - The merge kernel is required

    /// A library holding an empty kernel for every function `FusedL2TopKKernel` loads, with or without the
    /// top-k merge kernel. Nothing is dispatched through it; it only has to construct pipelines.
    ///
    /// It also holds a kernel for every key `Metal4Context.init` warms. That warm-up runs detached and
    /// resolves each key against whatever library is the default when it gets there, and a key that
    /// resolves to nothing is an `assertionFailure` in debug builds. A stub without those names, installed
    /// while the warm-up was still running, would crash the test process depending on timing. The merge
    /// kernel is not one of the warmed keys (asserted below), so leaving it out stays safe.
    private func stubLibrary(includingMerge: Bool, device: any MTLDevice) throws -> any MTLLibrary {
        let warmed = Set(PipelineCacheKey.commonKeys.map(\.functionName))
        XCTAssertFalse(warmed.contains("merge_topk_sorted_kernel"),
                       "the merge kernel is now warmed at context creation; this stub needs another way to leave it out")
        var names = warmed.union([
            "fused_l2_topk", "l2_distance_kernel", "topk_select_batch_kernel",
            "warp_select_small_k_ascending", "warp_select_small_k_descending",
            "batch_select_k_nearest_ascending", "batch_select_k_nearest_descending",
        ])
        if includingMerge { names.insert("merge_topk_sorted_kernel") }
        let kernels = names.sorted().map { name in
            "kernel void \(name)(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out[tid] = 0.0f; }"
        }
        let source = "#include <metal_stdlib>\nusing namespace metal;\n" + kernels.joined(separator: "\n")
        return try device.makeLibrary(source: source, options: nil)
    }

    /// Work order item 3.1, asked point 4. The merge kernel used to be loaded with `try?`, so a library
    /// without it (a stale packaged library) constructed fine and every chunked call quietly merged on the
    /// CPU. `ShaderLibraryCompletenessTests` requires the kernel in every shipped library, so its absence
    /// is a packaging fault and must fail at construction.
    func testInitThrowsWhenTheMergeKernelIsMissing() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let device = context.device.rawDevice

        // Control: the stub kernels are enough to construct, so a failure below is about the merge kernel.
        await context.shaderCompiler.setDefaultLibrary(try stubLibrary(includingMerge: true, device: device))
        _ = try await FusedL2TopKKernel(context: context)

        await context.shaderCompiler.setDefaultLibrary(try stubLibrary(includingMerge: false, device: device))
        do {
            _ = try await FusedL2TopKKernel(context: context)
            XCTFail("construction must fail when the library has no merge_topk_sorted_kernel")
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .resourceUnavailable, "\(error)")
            XCTAssertTrue(String(describing: error).localizedCaseInsensitiveContains("merge"), "\(error)")
        }
    }

    // MARK: - The other public entries
    //
    // `chunkedFindNearestNeighbors` and the VectorCore overload of `findNearestNeighbors` build
    // `FusedL2TopKParameters` and call `execute`, so the old guard shielded them above 768 dimensions like
    // every other caller. Neither had a test at any dimension.

    /// `chunkedFindNearestNeighbors` turns `chunkSize` rows into a distance-matrix guardrail of
    /// `queryCount × chunkSize × 4` bytes and lets the router decide. Q 5 × N 150 is a 3,000-byte matrix; a
    /// chunk of 37 rows is a 740-byte guardrail, which gives five chunks of 37, 37, 37, 37 and 2 rows.
    func testChunkedEntryFollowsTheRouterAndMatchesTheReference() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let device = context.device.rawDevice
            let wide = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 769, selfJoin: false, seed: 79),
                device: device)
            let narrow = try KNNExactCase(
                fixture: .exactIntegers(queryCount: 5, datasetCount: 150, dimension: 64, selfJoin: false, seed: 79),
                device: device)

            let cases: [(exact: KNNExactCase, k: Int, chunkSize: Int, route: FusedL2TopKRoute)] = [
                // 769 dimensions: nothing is fused, so every k is chunked when the chunk is smaller than the dataset.
                (wide, 8, 37, .chunkedGPUMerge),
                (wide, 9, 37, .chunkedGPUMerge),
                (wide, 33, 37, .chunkedGPUMerge),
                // A chunk that holds the whole dataset: the matrix is not larger than the guardrail.
                (wide, 9, 150, .twoPassWarpSelection),
                (wide, 33, 150, .twoPassStandardSelection),
                // A chunk larger than any dataset. `queryCount × chunkSize × 4` overflows `Int`; that used to
                // trap. It means "no guardrail".
                (wide, 9, .max, .twoPassWarpSelection),
                (wide, 33, .max / 2, .twoPassStandardSelection),
                // 64 dimensions, k 8: the fused route materialises no matrix, so the chunk size does not move it.
                (narrow, 8, 37, .fused),
                (narrow, 9, 37, .chunkedGPUMerge),
            ]
            for testCase in cases {
                let dimension = testCase.exact.fixture.dimension
                let label = "\(library), dimension \(dimension), k \(testCase.k), chunkSize \(testCase.chunkSize)"
                let result = try await kernel.chunkedFindNearestNeighbors(
                    queries: testCase.exact.queries, dataset: testCase.exact.dataset,
                    queryCount: 5, datasetCount: 150, dimension: dimension, k: testCase.k, chunkSize: testCase.chunkSize)
                XCTAssertEqual(result.route, testCase.route, "\(label): route")
                try testCase.exact.assertMatchesReference(result, k: testCase.k, withDistances: true, label)
            }

            // A chunk of no rows is not a chunk. It used to become a 1-byte guardrail: one command buffer
            // per dataset row, and no error.
            for chunkSize in [0, -1] {
                do {
                    _ = try await kernel.chunkedFindNearestNeighbors(
                        queries: wide.queries, dataset: wide.dataset,
                        queryCount: 5, datasetCount: 150, dimension: 769, k: 9, chunkSize: chunkSize)
                    XCTFail("\(library): chunkSize \(chunkSize) must throw")
                } catch let error as VectorError {
                    XCTAssertEqual(error.kind, .invalidData, "\(library), chunkSize \(chunkSize): \(error)")
                }
            }
        }
    }

    /// The overload taking VectorCore vectors, at 769 dimensions: default configuration, distances included.
    func testVectorCoreOverloadAt769Dimensions() async throws {
        let fixture = KNNFixture.exactIntegers(queryCount: 5, datasetCount: 150, dimension: 769, selfJoin: false, seed: 83)
        let rows = KNNReference.exactSortedRows(fixture)
        let queries = fixture.queries.map { DynamicVector($0) }
        let dataset = fixture.dataset.map { DynamicVector($0) }

        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            for k in [8, 33] {
                let found = try await kernel.findNearestNeighbors(queries: queries, dataset: dataset, k: k)
                XCTAssertEqual(found.count, 5, "\(library), k \(k)")
                for (query, row) in found.enumerated() {
                    XCTAssertEqual(row.map { UInt32($0.index) }, rows[query].prefix(k).map(\.index), "\(library), k \(k), query \(query)")
                    XCTAssertEqual(row.map(\.distance.bitPattern), rows[query].prefix(k).map(\.distance.bitPattern),
                                   "\(library), k \(k), query \(query)")
                }
            }
        }
    }

    // MARK: - Shapes that cannot be sized

    /// With chunking switched off, a 2^32 − 1 by 2^32 − 1 shape asks for a distance matrix of about 2^66
    /// bytes. `Q × N × 4` overflows `Int`; the kernel must throw before allocating or encoding anything.
    /// The two 4-byte buffers are never read: the call has to fail first.
    func testUnchunkedRouteThrowsWhenTheDistanceMatrixSizeOverflows() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let kernel = try await FusedL2TopKKernel(context: context)
        let placeholder = try KNNBuffers.filled(Float(0), count: 1, device: context.device.rawDevice)

        let huge = Int(UInt32.max)
        for k in [9, 33] {
            let parameters = try FusedL2TopKParameters(numQueries: huge, numDataset: huge, dimension: 1, k: k)
            do {
                _ = try await kernel.execute(
                    queries: placeholder, dataset: placeholder, parameters: parameters,
                    config: Metal4FusedL2Config(enableChunkedFallback: false))
                XCTFail("k \(k): a distance matrix of 2^66 bytes cannot be served")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .allocationFailed, "k \(k): \(error)")
            }
        }
    }

    /// The other half of the same guard: a distance matrix whose byte count fits in `Int` but not in any
    /// buffer of this device. One row more than the largest matrix the device can hold, with 65,536
    /// queries. Nothing that large is allocated: the call has to fail before it allocates.
    ///
    /// Where this test bites. With the guard removed the kernel asks Metal for the over-length buffer.
    /// Without Metal API validation Metal returns nil and the kernel throws this same error, so the test
    /// passes either way. Under `MTL_DEBUG_LAYER=1` Metal aborts the process instead ("newBufferWith*:length
    /// … must not exceed …"), and the test fails by killing its run. Both were observed with the guard
    /// taken out; the class is in the validation legs for this reason.
    func testUnchunkedRouteThrowsWhenTheDistanceMatrixExceedsTheDeviceBufferLimit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let kernel = try await FusedL2TopKKernel(context: context)
        let device = context.device.rawDevice
        let placeholder = try KNNBuffers.filled(Float(0), count: 1, device: device)

        let queryCount = 65_536
        let rowBytes = queryCount * MemoryLayout<Float>.size
        let largestRows = device.maxBufferLength / rowBytes
        try XCTSkipIf(largestRows + 1 > Int(UInt32.max), "this device's buffer limit is beyond a 32-bit row count")

        for k in [9, 33] {
            let parameters = try FusedL2TopKParameters(
                numQueries: queryCount, numDataset: largestRows + 1, dimension: 1, k: k)
            XCTAssertGreaterThan(queryCount * (largestRows + 1) * MemoryLayout<Float>.size, device.maxBufferLength)
            do {
                _ = try await kernel.execute(
                    queries: placeholder, dataset: placeholder, parameters: parameters,
                    config: Metal4FusedL2Config(enableChunkedFallback: false))
                XCTFail("k \(k): a distance matrix above the device's buffer limit cannot be served")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .allocationFailed, "k \(k): \(error)")
            }
        }
    }

    // MARK: - The kernel's other allocations against the device's buffer limit
    //
    // The three tests below ask for a result buffer one query past what the device can hold, on three
    // entries. Their buffers are one-float placeholders: each call has to refuse before it reads them, and
    // nothing of that size is allocated.
    //
    // Where they bite. Like the test above, they pass without Metal API validation whether or not the
    // length is checked: Metal returns nil for the over-length request and the kernel throws this same
    // error. Under MTL_DEBUG_LAYER=1 the unchecked request aborts the process ("... must not exceed ..."),
    // which is what these three did before `MTLDevice.makeBufferChecked` was put in.

    /// The smallest query count whose `count × k` four-byte slots no longer fit in one buffer of `device`.
    /// Skips where that count does not fit the kernel's 32-bit query count.
    private func queryCountPastTheBufferLimit(k: Int, device: any MTLDevice) throws -> Int {
        let count = device.maxBufferLength / (k * MemoryLayout<UInt32>.size) + 1
        try XCTSkipIf(count > Int(UInt32.max), "this device's buffer limit is beyond a 32-bit query count at k \(k)")
        XCTAssertGreaterThan(count * k * MemoryLayout<UInt32>.size, device.maxBufferLength)
        return count
    }

    /// `execute` on the fused route. Its index buffer is the first thing it allocates.
    func testFusedRouteThrowsWhenAResultBufferExceedsTheDeviceBufferLimit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let kernel = try await FusedL2TopKKernel(context: context)
        let device = context.device.rawDevice
        let placeholder = try KNNBuffers.filled(Float(0), count: 1, device: device)

        let queryCount = try queryCountPastTheBufferLimit(k: 8, device: device)
        let parameters = try FusedL2TopKParameters(numQueries: queryCount, numDataset: 8, dimension: 1, k: 8)
        XCTAssertEqual(FusedL2TopKKernel.route(for: parameters), .fused)
        do {
            _ = try await kernel.execute(queries: placeholder, dataset: placeholder, parameters: parameters)
            XCTFail("a result buffer above the device's buffer limit cannot be served")
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .allocationFailed, "\(error)")
        }
    }

    /// `encode(into:)` with no distances buffer. Its scratch buffer is what it allocates.
    ///
    /// The command buffer is never committed, whatever `encode` does: a dispatch of this shape over the
    /// placeholders would read and write far outside them. That `encode` refuses before it touches the
    /// encoder is shown, with shapes that can be dispatched safely, by the refusal tests at the top of
    /// this class.
    func testEncodeThrowsWhenItsScratchExceedsTheDeviceBufferLimit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let kernel = try await FusedL2TopKKernel(context: context)
        let device = context.device.rawDevice
        let placeholder = try KNNBuffers.filled(Float(0), count: 1, device: device)
        let indices = try KNNBuffers.filled(UInt32(0), count: 1, device: device)

        let queryCount = try queryCountPastTheBufferLimit(k: 8, device: device)
        let parameters = try FusedL2TopKParameters(numQueries: queryCount, numDataset: 8, dimension: 1, k: 8)
        let commandBuffer = try XCTUnwrap(context.makeCommandBufferUnsafe())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        defer { encoder.endEncoding() }
        do {
            try kernel.encode(
                into: encoder, queries: placeholder, dataset: placeholder,
                outputIndices: indices, outputDistances: nil, parameters: parameters)
            XCTFail("a scratch buffer above the device's buffer limit cannot be allocated")
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .allocationFailed, "\(error)")
        }
    }

    /// `execute` on the chunked route that merges on the GPU. Its running top-k buffers are the first
    /// things it allocates.
    func testChunkedGPURouteThrowsWhenARunningBufferExceedsTheDeviceBufferLimit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let kernel = try await FusedL2TopKKernel(context: context)
        let device = context.device.rawDevice
        let placeholder = try KNNBuffers.filled(Float(0), count: 1, device: device)

        for k in [9, 33] {
            let queryCount = try queryCountPastTheBufferLimit(k: k, device: device)
            let parameters = try FusedL2TopKParameters(numQueries: queryCount, numDataset: k, dimension: 1, k: k)
            XCTAssertEqual(FusedL2TopKKernel.route(for: parameters), .chunkedGPUMerge, "k \(k)")
            do {
                _ = try await kernel.execute(queries: placeholder, dataset: placeholder, parameters: parameters)
                XCTFail("k \(k): a running buffer above the device's buffer limit cannot be served")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .allocationFailed, "k \(k): \(error)")
            }
        }
    }
}
