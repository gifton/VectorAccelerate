//
//  StreamingTopKBindingTests.swift
//  VectorAccelerateTests
//
//  `StreamingTopKKernel` through its Swift class, held to a reference.
//
//  `streaming_topk_init` and `streaming_topk_finalize` declare `K` at buffer index 2 and the query count at
//  index 3. The Swift class bound one eight-byte struct at index 2 and nothing at index 3, so both shaders
//  took their query count from an unbound buffer, and `streaming_topk_init` uses it to decide which slots to
//  initialise. Metal API validation aborts on that dispatch. `TopKNaNPolicyTests` dispatches the same
//  shaders directly with both arguments bound, and the tests of the class in `KernelTests.swift` assert
//  configuration and state only, so nothing held a result of the class to a reference before this file.
//
//  Where these tests bite. Under `MTL_DEBUG_LAYER=1` the unfixed class aborts in `initializeStreaming`.
//  What it returned without validation is recorded in `docs/stability/METAL-VALIDATION-CONTRACT.md`.
//
//  The kernel is deprecated; these tests say nothing about whether it should be used.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

@available(*, deprecated, message: "exercises the deprecated StreamingTopKKernel")
final class StreamingTopKBindingTests: XCTestCase {

    /// 128 is the cap and initialises. The tests of the refusals above it
    /// (`StreamingTopKKernelTests.testConfigPreservesRequestedKAndInitializeThrowsAboveCap`) could not also
    /// show this under validation, because this dispatch aborted.
    func testInitializeStreamingAtTheCap() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let config = Metal4StreamingConfig(queryCount: 3, k: Metal4StreamingConfig.maxK, chunkSize: 16, totalVectorCount: 16)
            let state = try await kernel.initializeStreaming(config: config)
            XCTAssertEqual(state.chunksProcessed, 0, library)
            XCTAssertFalse(state.isComplete, library)
        }
    }

    /// Three queries, k 4, twenty candidates in two chunks of ten. The distances are small integers with
    /// ties inside each chunk and across the chunk boundary, so every row has one right answer under the
    /// library's ordering: ascending distance, ties to the smaller index.
    func testStreamingMatchesTheReferenceAcrossChunks() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let device = context.device.rawDevice
            let queryCount = 3, k = 4, chunkSize = 10, total = 20

            // distances[query][candidate]
            let distances: [[Float]] = (0..<queryCount).map { query in
                (0..<total).map { candidate in Float((candidate * 7 + query * 3) % 11) }
            }
            let expected: [[(index: Int64, distance: Float)]] = distances.map { row in
                row.enumerated()
                    .sorted { ($0.element, $0.offset) < ($1.element, $1.offset) }
                    .prefix(k)
                    .map { (index: Int64($0.offset), distance: $0.element) }
            }
            // The fixture has what it is said to have: a tie that straddles the two chunks in every row.
            for row in distances {
                XCTAssertFalse(Set(row[0..<chunkSize]).isDisjoint(with: Set(row[chunkSize..<total])), library)
            }

            let config = Metal4StreamingConfig(
                queryCount: queryCount, k: k, chunkSize: chunkSize, totalVectorCount: Int64(total))
            XCTAssertEqual(config.numberOfChunks, 2, library)
            let state = try await kernel.initializeStreaming(config: config)
            for chunk in 0..<config.numberOfChunks {
                let rows = distances.map { Array($0[(chunk * chunkSize)..<((chunk + 1) * chunkSize)]) }
                let buffer = try KNNBuffers.make(rows, device: device)
                try await kernel.processChunk(distances: buffer, state: state, chunkBaseIndex: Int64(chunk * chunkSize))
            }
            let result = try await kernel.finalizeStreaming(state: state)

            XCTAssertEqual(result.queryCount, queryCount, library)
            XCTAssertEqual(result.k, k, library)
            for query in 0..<queryCount {
                let row = result.sortedResults(for: query)
                XCTAssertEqual(row.map(\.index), expected[query].map(\.index), "\(library), query \(query): indices")
                XCTAssertEqual(row.map(\.distance), expected[query].map(\.distance), "\(library), query \(query): distances")
            }
        }
    }
    func testPartialFinalChunkIgnoresPaddingForEveryQuery() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let state = try await kernel.initializeStreaming(config: .init(queryCount: 2, k: 1,
                chunkSize: 2, totalVectorCount: 3))
            let first = try KNNBuffers.make([[Float(10), 11], [20, 21]], device: context.device.rawDevice)
            let last = try KNNBuffers.make([[Float(12), -1], [2, -2]], device: context.device.rawDevice)
            try await kernel.processChunk(distances: first, state: state, chunkBaseIndex: 0)
            try await kernel.processChunk(distances: last, state: state, chunkBaseIndex: 2)
            let result = try await kernel.finalizeStreaming(state: state)
            XCTAssertEqual(result.sortedResults(for: 0).map(\.index), [0], library)
            XCTAssertEqual(result.sortedResults(for: 0).map(\.distance), [10], library)
            XCTAssertEqual(result.sortedResults(for: 1).map(\.index), [2], library)
            XCTAssertEqual(result.sortedResults(for: 1).map(\.distance), [2], library)
        }
    }

}
