//
//  FusedL2TopKRoutePolicyTests.swift
//  VectorAccelerateTests
//
//  What `FusedL2TopKKernel` promises about its kernel routes, checked on the GPU against every library the
//  build ships (consumer port, work order item 3.1):
//
//    - a result names the kernel route that served it, and that route is the one the public route query
//      predicts for the same shape and configuration;
//    - a shape whose distance matrix cannot be sized is refused with an error, not a trap.
//
//  The full dimension × k matrix lives in FusedL2TopKRouteMatrixTests. These tests stay at 768 dimensions and
//  below, where every route was already reachable before the 768-dimension guard moved.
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

    // MARK: - The merge kernel is required

    /// A library holding an empty kernel for every function `FusedL2TopKKernel` loads, with or without the
    /// top-k merge kernel. Nothing is dispatched through it; it only has to construct pipelines.
    private func stubLibrary(includingMerge: Bool, device: any MTLDevice) throws -> any MTLLibrary {
        var names = [
            "fused_l2_topk", "l2_distance_kernel", "topk_select_batch_kernel",
            "warp_select_small_k_ascending", "warp_select_small_k_descending",
            "batch_select_k_nearest_ascending", "batch_select_k_nearest_descending",
        ]
        if includingMerge { names.append("merge_topk_sorted_kernel") }
        let kernels = names.map { name in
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
}
