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

    // MARK: - Refusals before encoding
    //
    // `processChunk` refuses a chunk base outside the dataset and a distances buffer shorter than
    // `queryCount × chunkSize` floats before it encodes anything. Each test asserts the exact reason of its own
    // refusal, so no other throw satisfies it, and that the state counted no chunk. Each also has a control at
    // the nearest valid input, so a guard drawn one value too wide fails it as well.

    private static let chunkBaseReason = "Chunk base must be inside the dataset"
    private static let chunkLengthReason = "Chunk buffer must contain queryCount rows at the configured chunk stride"

    private func assertInvalidInput(
        _ reason: String, _ label: String, file: StaticString = #filePath, line: UInt = #line,
        _ operation: () async throws -> Void
    ) async {
        do {
            try await operation()
            XCTFail("\(label): expected VectorError.invalidInput(\"\(reason)\")", file: file, line: line)
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .invalidData, "\(label): \(error)", file: file, line: line)
            XCTAssertEqual(error.context.additionalInfo["reason"], reason, "\(label): \(error)", file: file, line: line)
        } catch {
            XCTFail("\(label): threw \(error), not VectorError.invalidInput", file: file, line: line)
        }
    }

    func testProcessChunkRefusesANegativeChunkBase() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let state = try await kernel.initializeStreaming(config: .init(queryCount: 2, k: 1,
                chunkSize: 2, totalVectorCount: 4))
            let chunk = try KNNBuffers.make([[Float(1), 2], [3, 4]], device: context.device.rawDevice)

            await assertInvalidInput(Self.chunkBaseReason, "\(library), chunk base -1") {
                try await kernel.processChunk(distances: chunk, state: state, chunkBaseIndex: -1)
            }
            XCTAssertEqual(state.chunksProcessed, 0, "\(library): a refused chunk is not counted")

            // Control: 0 is the first valid base.
            try await kernel.processChunk(distances: chunk, state: state, chunkBaseIndex: 0)
            XCTAssertEqual(state.chunksProcessed, 1, library)
        }
    }

    func testProcessChunkRefusesAChunkBaseAtTheDatasetEnd() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let total: Int64 = 4
            let state = try await kernel.initializeStreaming(config: .init(queryCount: 2, k: 1,
                chunkSize: 2, totalVectorCount: total))
            let chunk = try KNNBuffers.make([[Float(1), 2], [3, 4]], device: context.device.rawDevice)

            await assertInvalidInput(Self.chunkBaseReason, "\(library), chunk base \(total) of \(total)") {
                try await kernel.processChunk(distances: chunk, state: state, chunkBaseIndex: total)
            }
            XCTAssertEqual(state.chunksProcessed, 0, "\(library): a refused chunk is not counted")

            // Control: `totalVectorCount - 1` is the last valid base, a final chunk of one row.
            try await kernel.processChunk(distances: chunk, state: state, chunkBaseIndex: total - 1)
            XCTAssertEqual(state.chunksProcessed, 1, library)
        }
    }

    func testProcessChunkRefusesABufferOneFloatShort() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await StreamingTopKKernel(context: context)
            let device = context.device.rawDevice
            let queryCount = 2, chunkSize = 3
            let state = try await kernel.initializeStreaming(config: .init(queryCount: queryCount, k: 1,
                chunkSize: chunkSize, totalVectorCount: Int64(chunkSize)))
            let floats = queryCount * chunkSize
            let short = try KNNBuffers.filled(Float(1), count: floats - 1, device: device)
            // The fixture is what it is said to be: Metal reports the length asked for, one float short.
            XCTAssertEqual(short.length, (floats - 1) * MemoryLayout<Float>.stride, library)

            await assertInvalidInput(Self.chunkLengthReason, "\(library), \(floats - 1) floats for \(floats)") {
                try await kernel.processChunk(distances: short, state: state, chunkBaseIndex: 0)
            }
            XCTAssertEqual(state.chunksProcessed, 0, "\(library): a refused chunk is not counted")

            // Control: exactly `queryCount × chunkSize` floats is enough.
            let exact = try KNNBuffers.filled(Float(1), count: floats, device: device)
            try await kernel.processChunk(distances: exact, state: state, chunkBaseIndex: 0)
            XCTAssertEqual(state.chunksProcessed, 1, library)
        }
    }

}
