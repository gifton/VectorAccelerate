import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

final class SelectionShapeValidationTests: XCTestCase {
    func testInvalidCountsThrowAcrossPublicSelectionEntries() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let entry = environment["VA_SELECTION_ENTRY"] else {
            for entry in ["encodeWarp", "encodeBatch", "encode", "execute", "executeBatch"] {
                guard let result = try ChildTestRun.run(selectors: ["SelectionShapeValidationTests/testInvalidCountsThrowAcrossPublicSelectionEntries"],
                    environment: ["VA_SELECTION_ENTRY": entry, "MTL_DEBUG_LAYER": "1"], timeout: 30) else {
                    throw XCTSkip("This runner cannot relaunch an XCTest child")
                }
                XCTAssertTrue(result.finished, "\(entry): \(result.output)")
                XCTAssertEqual(result.exitStatus, 0, "\(entry): \(result.output)")
            }
            return
        }
        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await WarpOptimizedSelectionKernel(context: context)
            let buffer = try KNNBuffers.filled(Float(1), count: 16, device: context.device.rawDevice)
            let wide = Int(UInt32.max) + 1
            let shapes = [(1, 1, -1, 1), (1, 0, 1, 1), (1, 1, 0, 1),
                          (1, 1, wide, 1), (1, wide, 1, 1), (1, 1, 1, 0),
                          (1, 1, 1, wide)] + (entry.hasSuffix("Batch") ? [(0, 1, 1, 1), (wide, 1, 1, 1)] : [])
            for (batch, queries, candidates, k) in shapes {
                for supplied in [false, true] {
                    do {
                        if entry == "execute" {
                            _ = try await kernel.execute(distances: buffer, queryCount: queries, candidateCount: candidates, k: k,
                                config: .init(mode: .ascending, includeValues: supplied))
                        } else if entry == "executeBatch" {
                            _ = try await kernel.executeBatch(distances: buffer, batchSize: batch, queryCount: queries,
                                candidateCount: candidates, k: k, config: .init(mode: .ascending, includeValues: supplied))
                        } else {
                            let command = try XCTUnwrap(context.makeCommandBufferUnsafe())
                            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
                            defer { encoder.endEncoding() } // Never submit unsafe invalid geometry if a guard regresses.
                            switch entry {
                            case "encodeWarp":
                                try kernel.encodeWarp(into: encoder, distances: buffer, outputIndices: buffer,
                                    outputValues: supplied ? buffer : nil, queryCount: queries, candidateCount: candidates, k: k)
                            case "encodeBatch":
                                try kernel.encodeBatch(into: encoder, distances: buffer, outputIndices: buffer,
                                    outputValues: supplied ? buffer : nil, batchSize: batch, queryCount: queries,
                                    candidateCount: candidates, k: k)
                            default:
                                try kernel.encode(into: encoder, distances: buffer, outputIndices: buffer,
                                    outputValues: supplied ? buffer : nil, queryCount: queries, candidateCount: candidates, k: k)
                            }
                        }
                        XCTFail("\(library), \(entry): accepted \((batch, queries, candidates, k))")
                    } catch let error as VectorError {
                        XCTAssertEqual(error.kind, .invalidData, "\(entry): \(error)")
                    }
                }
            }
        }
    }
}
