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

}
