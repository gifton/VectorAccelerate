import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

final class ValidationRelaunchTests: XCTestCase {
    /// Every optional-buffer test, plus streaming bindings and oversized device-allocation guards.
    /// The optional list follows the coverage table, so a newly covered parameter joins this run.
    static let validationOnlySelectors: [String] = Set(OptionalBufferArgumentTests.covered.values.map {
        "OptionalBufferArgumentTests/\($0.test)"
    }).sorted() + [
        "StreamingTopKBindingTests",
        "StreamingTopKKernelTests",
        "FusedL2TopKRoutePolicyTests/testUnchunkedRouteThrowsWhenTheDistanceMatrixExceedsTheDeviceBufferLimit",
        "FusedL2TopKRoutePolicyTests/testFusedRouteThrowsWhenAResultBufferExceedsTheDeviceBufferLimit",
        "FusedL2TopKRoutePolicyTests/testEncodeThrowsWhenItsScratchExceedsTheDeviceBufferLimit",
        "FusedL2TopKRoutePolicyTests/testChunkedGPURouteThrowsWhenARunningBufferExceedsTheDeviceBufferLimit",
    ]

    func testValidationOnlyTestsSurviveAPIValidationInAChildProcess() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["MTL_DEBUG_LAYER"] != "1", environment["MTL_SHADER_VALIDATION"] != "1",
              environment["VECTORACCELERATE_SKIP_VALIDATION_RELAUNCH"] == nil else {
            throw XCTSkip("Validation already enabled, or relaunch explicitly disabled")
        }
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        guard let result = try ChildTestRun.run(selectors: Self.validationOnlySelectors,
            environment: ["MTL_DEBUG_LAYER": "1"], timeout: 120) else {
            throw XCTSkip("This runner cannot relaunch an XCTest child")
        }
        let diagnosis = "\(result.lastStartedTest ?? "no test started")\n\(result.output)"
        XCTAssertTrue(result.finished, diagnosis)
        XCTAssertEqual(result.exitStatus, 0, diagnosis)
        XCTAssertNotNil(result.output.range(of: #"Executed [1-9][0-9]* tests?, with 0 failures"#,
                                            options: .regularExpression), diagnosis)
    }

    /// Resolve against XCTest's discovered names; async tests do not have zero-argument ObjC selectors.
    func testEverySelectorResolves() throws {
        for selector in Self.validationOnlySelectors {
            let parts = selector.split(separator: "/", maxSplits: 1)
            let type = try XCTUnwrap(NSClassFromString("VectorAccelerateTests.\(parts[0])") as? XCTestCase.Type, selector)
            if parts.count == 2 {
                let names = type.defaultTestSuite.tests.map(\.name)
                XCTAssertTrue(names.contains("-[\(parts[0]) \(parts[1])]"),
                              "\(selector) not discovered: \(names)")
            } else {
                XCTAssertGreaterThan(type.defaultTestSuite.testCaseCount, 0, selector)
            }
        }
    }
}
