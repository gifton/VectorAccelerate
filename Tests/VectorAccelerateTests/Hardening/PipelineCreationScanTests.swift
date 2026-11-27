//
//  PipelineCreationScanTests.swift
//  VectorAccelerateTests
//
//  Every compute pipeline in `Sources/` is built through `MTLDevice.makeComputePipelineStateViaDescriptor`.
//
//  Why. On macOS 27.0.1 (26A434) the awaited and the completion-handler forms of Metal's
//  `makeComputePipelineState(function:)` crash the process when `MTL_SHADER_VALIDATION=1` is set and
//  `MTL_DEBUG_LAYER=1` is not; the descriptor entry does not. A standalone program with no VectorAccelerate
//  code shows it (`Scripts/probes/shader-validation-pipeline-entry`, and the table in
//  `docs/stability/METAL-VALIDATION-CONTRACT.md`). The library used the crashing entry for every pipeline,
//  so under that one setting a process died as soon as it created a `Metal4Context`.
//
//  The guard is lexical: over `Sources/**/*.swift`, with comments and string literals blanked, no call is
//  spelled `makeComputePipelineState(function:`. In an `async` function that spelling resolves to the
//  asynchronous overload, and with a trailing closure to the completion-handler one. The declaration of
//  `MetalDevice.makeComputePipelineState(function:)`, a public wrapper that forwards to the helper, is not
//  a call and is not flagged.
//
//  What the scan cannot see: the entry reached through a function reference
//  (`let make = device.makeComputePipelineState(function:)`), or through a selector. Calls in `Tests/` are
//  not scanned: the tests that build pipelines for themselves do it from synchronous functions, where the
//  spelling resolves to the synchronous overload, which survives.
//
//  Where this test bites. `testNoPipelineIsBuiltThroughTheFunctionOnlyEntry` fails in every run. The crash
//  it stands for shows only in a process started with `MTL_SHADER_VALIDATION=1` and without
//  `MTL_DEBUG_LAYER=1`.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

final class PipelineCreationScanTests: XCTestCase {

    // MARK: - Scanner

    private static let functionOnlyEntry = try! NSRegularExpression(
        pattern: #"(\bfunc\s+)?\bmakeComputePipelineState\s*\(\s*function\s*:"#)

    /// The 1-based lines of every call spelled `makeComputePipelineState(function:` in Swift source whose
    /// comments and string literals are already blanked.
    static func functionOnlyCalls(inMasked text: String) -> [Int] {
        SourceScan.matches(of: functionOnlyEntry, in: text).compactMap { match in
            // Group 1 is the `func` of a declaration.
            match.range(at: 1).location == NSNotFound
                ? SourceScan.line(ofUTF16Offset: match.range.location, in: text)
                : nil
        }
    }

    // MARK: - Tests

    func testNoPipelineIsBuiltThroughTheFunctionOnlyEntry() throws {
        var hits: [String] = []
        for file in try SourceScan.files(under: "Sources", extension: "swift") {
            hits += Self.functionOnlyCalls(inMasked: file.masked).map { "\(file.path):\($0)" }
        }
        XCTAssertTrue(
            hits.isEmpty,
            """
            \(hits.count) calls build a pipeline through makeComputePipelineState(function:), which crashes \
            under MTL_SHADER_VALIDATION=1 alone. Use makeComputePipelineStateViaDescriptor(function:):
            \(hits.joined(separator: "\n"))
            """)
    }

    func testPipelineEntryScannerFixtures() {
        func lines(_ source: String) -> [Int] { Self.functionOnlyCalls(inMasked: SourceScan.mask(source)) }

        XCTAssertEqual(lines("let p = try await device.makeComputePipelineState(function: f)"), [1], "the awaited form")
        XCTAssertEqual(lines("let p = try device.makeComputePipelineState(function: f)"), [1],
                       "the same spelling without await: in an async function it is still the asynchronous overload")
        XCTAssertEqual(lines("""
            let p = try await device.makeComputePipelineState(
                function: f
            )
            """), [1], "a line break before the argument label")
        XCTAssertEqual(lines("""
            func build() {
                device.makeComputePipelineState(function: function) { state, error in
                    done(state, error)
                }
            }
            """), [2], "the completion-handler form")
        XCTAssertEqual(lines("let a = try await x.makeComputePipelineState(function: f)\nlet b = try await y.makeComputePipelineState (function: g)"),
                       [1, 2], "two calls, and a space before the parenthesis")

        XCTAssertEqual(lines("let p = try await device.makeComputePipelineState(descriptor: d, options: [])"), [],
                       "the descriptor entry")
        XCTAssertEqual(lines("let p = try await device.makeComputePipelineStateViaDescriptor(function: f)"), [],
                       "the helper")
        XCTAssertEqual(lines("public func makeComputePipelineState(function: any MTLFunction) async throws -> any MTLComputePipelineState {"), [],
                       "a declaration is not a call")
        XCTAssertEqual(lines("// let p = try await device.makeComputePipelineState(function: f)"), [], "a comment")
        XCTAssertEqual(lines(#"let hint = "use device.makeComputePipelineState(function: f)""#), [], "a string literal")
    }

    /// The claim behind the helper's doc comment: the descriptor entry builds the pipeline the function-only
    /// entry builds. Kernels size their dispatches from these three values, so a difference in any of them
    /// would change what runs.
    func testDescriptorEntryBuildsTheSamePipelineAsTheFunctionEntry() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }

        for entry in try ShippedMetalLibraries.entries(device: device) {
            var compared = 0
            for name in entry.library.functionNames.sorted() {
                guard let function = entry.library.makeFunction(name: name), function.functionType == .kernel else {
                    continue
                }
                let label = "\(entry.label)/\(name)"
                let viaFunction = try? Self.makeThroughTheFunctionEntry(device, function)
                let viaDescriptor = try? await device.makeComputePipelineStateViaDescriptor(function: function)
                guard let viaFunction, let viaDescriptor else {
                    XCTAssertTrue(viaFunction == nil && viaDescriptor == nil,
                                  "\(label): one entry built a pipeline and the other did not")
                    continue
                }
                XCTAssertEqual(viaDescriptor.maxTotalThreadsPerThreadgroup, viaFunction.maxTotalThreadsPerThreadgroup,
                               "\(label): maxTotalThreadsPerThreadgroup")
                XCTAssertEqual(viaDescriptor.threadExecutionWidth, viaFunction.threadExecutionWidth,
                               "\(label): threadExecutionWidth")
                XCTAssertEqual(viaDescriptor.staticThreadgroupMemoryLength, viaFunction.staticThreadgroupMemoryLength,
                               "\(label): staticThreadgroupMemoryLength")
                compared += 1
            }
            // 143 kernels are declared in Sources/**/*.metal when this was written; a library that yields
            // far fewer pipelines than that compared nothing worth the name.
            XCTAssertGreaterThanOrEqual(compared, 100, "\(entry.label): only \(compared) kernels were compared")
        }
    }

    /// The synchronous function-only entry. Called from a synchronous function on purpose: in an `async`
    /// function the same spelling would resolve to the asynchronous overload.
    private static func makeThroughTheFunctionEntry(
        _ device: any MTLDevice, _ function: any MTLFunction
    ) throws -> any MTLComputePipelineState {
        try device.makeComputePipelineState(function: function)
    }
}
