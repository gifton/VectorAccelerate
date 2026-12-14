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
        XCTAssertTrue(Self.childPassedAllTests(result.output, expected: try Self.expectedTests()), diagnosis)
    }

    private static func caseName(_ line: String) -> String? {
        let regex = try! NSRegularExpression(pattern: #"-\[(?:\w+\.)?(\w+) (\w+)\]"#)
        guard let match = regex.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) else { return nil }
        let text = line as NSString
        return text.substring(with: match.range(at: 1)) + "/" + text.substring(with: match.range(at: 2))
    }

    private static func expectedTests() throws -> Set<String> {
        var expected: Set<String> = []
        for selector in validationOnlySelectors {
            let parts = selector.split(separator: "/", maxSplits: 1)
            let type = try XCTUnwrap(NSClassFromString("VectorAccelerateTests.\(parts[0])") as? XCTestCase.Type, selector)
            let names = Set(type.defaultTestSuite.tests.compactMap { caseName($0.name) })
            let selected = parts.count == 2 ? names.filter { $0 == selector } : names
            XCTAssertFalse(selected.isEmpty, "Selector discovered no methods: \(selector)")
            expected.formUnion(selected)
        }
        return expected
    }

    static func childPassedAllTests(_ output: String, expected: Set<String>) -> Bool {
        let passed = Set(output.components(separatedBy: .newlines).filter {
            $0.hasPrefix("Test Case ") && $0.contains("' passed (")
        }.compactMap(caseName))
        return !expected.isEmpty && passed == expected
    }

    func testChildSummaryRequiresEverySelectedTest() {
        let first = "Test Case '-[VectorAccelerateTests.Fixture testA]' passed (0.1 seconds).\n"
        let second = "Test Case '-[VectorAccelerateTests.Fixture testB]' passed (0.1 seconds).\n"
        let summary = "Executed 2 tests, with 0 failures"
        let expected: Set<String> = ["Fixture/testA", "Fixture/testB"]
        XCTAssertFalse(Self.childPassedAllTests(first + summary, expected: expected), "A successful subtotal is not complete coverage")
        XCTAssertFalse(Self.childPassedAllTests(first + first + summary, expected: expected), "Duplicates cannot stand in for another method")
        XCTAssertTrue(Self.childPassedAllTests(first + second + summary, expected: expected))
        XCTAssertFalse(Self.childPassedAllTests(summary, expected: expected))
    }

    /// Resolve against XCTest's discovered names; async tests do not have zero-argument ObjC selectors.
    func testEverySelectorResolves() throws {
        XCTAssertFalse(try Self.expectedTests().isEmpty)
    }
}
