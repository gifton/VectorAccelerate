import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate
import VectorCore

final class IntegrationBoundaryTests: XCTestCase {
    func testVectorProviderAddPreservesLogicalLength() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let provider = try await AcceleratedVectorOperations(context: context)
            for n in [3, 257] {
                let a = (0..<n).map { Float($0 % 7) }
                let b = (0..<n).map { Float($0 % 5 - 2) }
                let result = try await provider.add(DynamicVector(a), DynamicVector(b))
                XCTAssertEqual(result.toArray(), zip(a, b).map(+), library)
            }
        }
    }

    func testVectorProviderMultiplyUsesRealKernel() async throws {
        try await ShippedKernelContexts.forEach { context, library in
            let provider = try await AcceleratedVectorOperations(context: context)
            let result = try await provider.multiply(DynamicVector([1, -2, 3]), DynamicVector([4, 5, -6]))
            XCTAssertEqual(result.toArray(), [4, -10, -18], library)
        }
    }

    func testIVFAccessorsRejectEveryOutOfRangeIndex() async throws {
        guard let accessor = ProcessInfo.processInfo.environment["VA_IVF_ACCESSOR"] else {
            for accessor in ["list", "search", "coarse"] {
                guard let result = try ChildTestRun.run(selectors: ["IntegrationBoundaryTests/testIVFAccessorsRejectEveryOutOfRangeIndex"],
                    environment: ["VA_IVF_ACCESSOR": accessor], timeout: 30) else {
                    throw XCTSkip("This runner cannot relaunch an XCTest child")
                }
                XCTAssertTrue(result.finished, result.output)
                XCTAssertEqual(result.exitStatus, 0, "\(accessor): \(result.output)")
            }
            return
        }
        try await ShippedKernelContexts.forEach { context, library in
            let indices = try await context.getBuffer(for: [UInt32(0), 1])
            let distances = try await context.getBuffer(for: [Float(7), 9])
            let offsets = try await context.getBuffer(for: [UInt32(0), 1, 2])
            let lists = IVFListStructure(vectors: distances.buffer, vectorIDs: indices.buffer,
                listOffsets: offsets.buffer, numLists: 2, totalVectors: 2, dimension: 1)
            let search = IVFSearchResult(indices: indices.buffer, distances: distances.buffer, numQueries: 2, k: 1,
                executionTime: 0, phaseTimings: nil, coarseQuantizationRoute: .fused,
                indicesLease: indices, distancesLease: distances)
            let coarse = IVFCoarseResult(listIndices: indices.buffer, listDistances: distances.buffer,
                numQueries: 2, nprobe: 1, route: .fused)
            for index in [Int.min, -1, 0, 1, 2, Int.max] {
                let valid = (0..<2).contains(index)
                switch accessor {
                case "list": XCTAssertEqual(lists.listCount(at: index), valid ? 1 : 0, library)
                case "search": XCTAssertEqual(search.results(for: index).map(\.index), valid ? [index] : [], library)
                default: XCTAssertEqual(coarse.selectedLists(for: index), valid ? [index] : [], library)
                }
            }
            withExtendedLifetime((indices, distances, offsets)) {}
        }
    }
}
