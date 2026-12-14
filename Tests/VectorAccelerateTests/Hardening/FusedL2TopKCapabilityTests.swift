//
//  FusedL2TopKCapabilityTests.swift
//  VectorAccelerateTests
//
//  The capability surface of `FusedL2TopKKernel`, with no GPU work: the named limits, the query "can the fused
//  route serve this dimension and k", and the pure function from a shape and a configuration to the kernel
//  route that serves it.
//
//  Background (consumer port, work order item 3.1). `FusedL2TopKParameters.init` used to reject every
//  dimension above 768, but only the fused kernel has that limit (it caches the query in
//  `threadgroup float query_cached[MAX_D]`). The limit therefore belongs to one kernel route, and callers
//  need one place to ask about it. The same limits also exist as shader constants; the last test here reads
//  the shader sources and holds the two sets equal, so neither copy can drift.
//
//  Expected routes are written from the specification's literals (768, 8, 32, 128, 4,096), never from the
//  library's own constants: a test that derived its expectations from the constants would agree with any
//  value they took.
//

import XCTest
@testable import VectorAccelerate

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FusedL2TopKCapabilityTests: XCTestCase {

    // MARK: - Helpers

    private func route(
        _ numQueries: Int, _ numDataset: Int, dimension: Int, k: Int,
        _ config: Metal4FusedL2Config = .default
    ) throws -> FusedL2TopKRoute {
        let parameters = try FusedL2TopKParameters(
            numQueries: numQueries, numDataset: numDataset, dimension: dimension, k: k)
        return FusedL2TopKKernel.route(for: parameters, config: config)
    }

    /// Repo `Metal/Shaders` directory, derived the way `ShaderLibraryCompletenessTests` derives it.
    private static let shadersDir = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Hardening/
        .deletingLastPathComponent()   // VectorAccelerateTests/
        .deletingLastPathComponent()   // Tests/
        .deletingLastPathComponent()   // repo root
        .appendingPathComponent("Sources/VectorAccelerate/Metal/Shaders", isDirectory: true)

    /// The value of `constexpr [constant] uint NAME = <integer>;` in a shader file.
    private func shaderConstant(_ name: String, in file: String) throws -> Int {
        let url = Self.shadersDir.appendingPathComponent(file)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("repo shader sources not present at \(url.path) (running outside the repo)")
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        let pattern = #"constexpr\s+(?:constant\s+)?uint\s+"# + NSRegularExpression.escapedPattern(for: name) + #"\s*=\s*([0-9]+)\s*;"#
        let regex = try NSRegularExpression(pattern: pattern)
        let matches = regex.matches(in: source, range: NSRange(source.startIndex..., in: source))
        XCTAssertEqual(matches.count, 1, "\(file) should define \(name) exactly once")
        let match = try XCTUnwrap(matches.first, "\(file) does not define \(name)")
        let digits = try XCTUnwrap(Range(match.range(at: 1), in: source))
        return try XCTUnwrap(Int(source[digits]))
    }

    // MARK: - Limits

    func testNamedLimits() {
        XCTAssertEqual(FusedL2TopKParameters.fusedRouteMaxDimension, 768)
        XCTAssertEqual(FusedL2TopKParameters.fusedRouteMaxK, 8)
        XCTAssertEqual(FusedL2TopKParameters.maxSupportedDimension, 4096)
        XCTAssertEqual(FusedL2TopKParameters.maxK, 128)
    }

    /// The owner's decision: the kernel serves up to 4,096 dimensions, the top of the test matrix, and
    /// throws above it so that no untested range is reachable. 769 used to be the first rejected dimension.
    func testParametersAcceptUpTo4096DimensionsAndThrowAt4097() throws {
        for dimension in [1, 768, 769, 1024, 1536, 4096] {
            let parameters = try FusedL2TopKParameters(numQueries: 2, numDataset: 100, dimension: dimension, k: 8)
            XCTAssertEqual(Int(parameters.dimension), dimension)
        }
        for dimension in [4097, 8192, Int(UInt32.max)] {
            XCTAssertThrowsError(
                try FusedL2TopKParameters(numQueries: 2, numDataset: 100, dimension: dimension, k: 8),
                "dimension \(dimension)"
            ) { error in
                guard case IndexError.invalidInput(let message) = error else {
                    return XCTFail("dimension \(dimension): expected IndexError.invalidInput, got \(error)")
                }
                XCTAssertTrue(message.contains("4096"), message)
                XCTAssertTrue(message.contains("\(dimension)"), message)
            }
        }
    }

    /// `maxK` stays 128 at every dimension.
    func testParametersThrowAboveK128() throws {
        for dimension in [768, 769, 4096] {
            XCTAssertEqual(try FusedL2TopKParameters(numQueries: 2, numDataset: 100, dimension: dimension, k: 128).k, 128)
            XCTAssertThrowsError(
                try FusedL2TopKParameters(numQueries: 2, numDataset: 100, dimension: dimension, k: 129),
                "dimension \(dimension)"
            ) { error in
                guard case IndexError.invalidInput(let message) = error else {
                    return XCTFail("dimension \(dimension): expected IndexError.invalidInput, got \(error)")
                }
                XCTAssertTrue(message.contains("128"), message)
            }
        }
    }

    /// The shaders index rows with 32-bit integers, and the parameter type stores the counts as `UInt32`.
    /// A larger count used to trap in that conversion; a public throwing initialiser has to throw.
    func testParametersThrowForCountsBeyond32Bits() {
        let largest = Int(UInt32.max)
        XCTAssertNoThrow(try FusedL2TopKParameters(numQueries: largest, numDataset: largest, dimension: 1, k: 1))

        for (numQueries, numDataset) in [(largest + 1, 1), (1, largest + 1), (Int.max, Int.max)] {
            XCTAssertThrowsError(
                try FusedL2TopKParameters(numQueries: numQueries, numDataset: numDataset, dimension: 1, k: 1),
                "numQueries \(numQueries), numDataset \(numDataset)"
            ) { error in
                guard case IndexError.invalidInput(let message) = error else {
                    return XCTFail("expected IndexError.invalidInput, got \(error)")
                }
                XCTAssertTrue(message.contains("32 bits"), message)
            }
        }
    }

    func testFusedRouteCanServeTruthTable() {
        let table: [(dimension: Int, k: Int, expected: Bool)] = [
            (1, 1, true), (767, 8, true), (768, 8, true), (768, 1, true),
            (768, 9, false), (769, 8, false), (769, 1, false), (4096, 1, false), (1, 128, false),
            (0, 1, false), (1, 0, false), (-1, 1, false), (1, -1, false),
        ]
        for row in table {
            XCTAssertEqual(
                FusedL2TopKKernel.fusedRouteCanServe(dimension: row.dimension, k: row.k), row.expected,
                "dimension \(row.dimension), k \(row.k)")
        }
    }

    // MARK: - Route query

    /// Q 2 × N 100 is an 800-byte distance matrix.
    func testRouteQueryAnchorsUpTo768Dimensions() throws {
        // Default configuration: the guardrail is far above 800 bytes.
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 8), .fused)
        XCTAssertEqual(try route(2, 100, dimension: 1, k: 1), .fused)
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 9), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 32), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 33), .twoPassStandardSelection)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 128), .twoPassStandardSelection)

        // The guardrail is exceeded only when the matrix is strictly larger.
        let at800 = Metal4FusedL2Config(maxDistanceMatrixBytes: 800)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 9, at800), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 33, at800), .twoPassStandardSelection)

        let at799 = Metal4FusedL2Config(maxDistanceMatrixBytes: 799)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 9, at799), .chunkedGPUMerge)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 33, at799), .chunkedGPUMerge)
        // The fused route materialises no distance matrix, so the guardrail does not apply to it.
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 8, at799), .fused)

        let cpuMergeAt799 = Metal4FusedL2Config(maxDistanceMatrixBytes: 799, preferGPUMergeInChunkedFallback: false)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 9, cpuMergeAt799), .chunkedCPUMerge)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 128, cpuMergeAt799), .chunkedCPUMerge)
        XCTAssertEqual(try route(2, 100, dimension: 768, k: 8, cpuMergeAt799), .fused)

        // Chunking switched off: the two-pass route is taken whatever the matrix size.
        let unchunkedAt799 = Metal4FusedL2Config(maxDistanceMatrixBytes: 799, enableChunkedFallback: false)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 9, unchunkedAt799), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 64, k: 33, unchunkedAt799), .twoPassStandardSelection)
    }

    /// Above 768 dimensions every `k`, including 8 and below, takes an exact two-pass route.
    func testRouteQueryAnchorsAbove768Dimensions() throws {
        // Where both limits meet: 769 dimensions with k of 8 and of 9.
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 8), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 9), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 1), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 4096, k: 1), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 1024, k: 32), .twoPassWarpSelection)
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 33), .twoPassStandardSelection)
        XCTAssertEqual(try route(2, 100, dimension: 4096, k: 128), .twoPassStandardSelection)

        // Above 768 the guardrail applies to every k, because no k is fused there.
        let at799 = Metal4FusedL2Config(maxDistanceMatrixBytes: 799)
        XCTAssertEqual(try route(2, 100, dimension: 1024, k: 16, at799), .chunkedGPUMerge)
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 1, at799), .chunkedGPUMerge)
        let cpuMergeAt799 = Metal4FusedL2Config(maxDistanceMatrixBytes: 799, preferGPUMergeInChunkedFallback: false)
        XCTAssertEqual(try route(2, 100, dimension: 1024, k: 16, cpuMergeAt799), .chunkedCPUMerge)
        XCTAssertEqual(try route(2, 100, dimension: 769, k: 8, cpuMergeAt799), .chunkedCPUMerge)
    }

    /// Work order item 3.1, asked point 4: once the merge kernel is loaded with `try`, the CPU merge runs
    /// only when the configuration asks for it.
    func testCPUMergeIsChosenOnlyWhenTheConfigurationAsksForIt() throws {
        var sawGPUMerge = false
        var sawCPUMerge = false
        for dimension in [1, 64, 768] {
            for k in [1, 9, 33, 128] {
                for bytes in [1, 799, 64 * 1024 * 1024] {
                    for chunking in [true, false] {
                        for preferGPU in [true, false] {
                            let config = Metal4FusedL2Config(
                                maxDistanceMatrixBytes: bytes,
                                enableChunkedFallback: chunking,
                                preferGPUMergeInChunkedFallback: preferGPU)
                            let chosen = try route(2, 100, dimension: dimension, k: k, config)
                            let label = "dimension \(dimension), k \(k), bytes \(bytes), chunking \(chunking), preferGPU \(preferGPU)"
                            if preferGPU { XCTAssertNotEqual(chosen, .chunkedCPUMerge, label) }
                            if !preferGPU { XCTAssertNotEqual(chosen, .chunkedGPUMerge, label) }
                            if !chunking {
                                XCTAssertNotEqual(chosen, .chunkedGPUMerge, label)
                                XCTAssertNotEqual(chosen, .chunkedCPUMerge, label)
                            }
                            sawGPUMerge = sawGPUMerge || chosen == .chunkedGPUMerge
                            sawCPUMerge = sawCPUMerge || chosen == .chunkedCPUMerge
                        }
                    }
                }
            }
        }
        XCTAssertTrue(sawGPUMerge && sawCPUMerge, "the grid never reached a chunked route, so the assertions above were vacuous")
    }

    /// Q × N × 4 overflows `Int` here (2^32 − 1 squared, times 4). The query must answer, not trap.
    func testRouteQueryDoesNotTrapOnHugeShapes() throws {
        let huge = Int(UInt32.max)
        XCTAssertEqual(try route(huge, huge, dimension: 1, k: 9), .chunkedGPUMerge)
        XCTAssertEqual(try route(huge, huge, dimension: 1, k: 33), .chunkedGPUMerge)
        XCTAssertEqual(
            try route(huge, huge, dimension: 1, k: 9, Metal4FusedL2Config(preferGPUMergeInChunkedFallback: false)),
            .chunkedCPUMerge)
        XCTAssertEqual(
            try route(huge, huge, dimension: 1, k: 9, Metal4FusedL2Config(enableChunkedFallback: false)),
            .twoPassWarpSelection)
        XCTAssertEqual(try route(huge, huge, dimension: 1, k: 8), .fused)
    }

    // MARK: - One source for the limits

    /// The limits exist as Swift constants and again as shader constants. Read the shader sources and hold
    /// the two equal. `testNamedLimits` pins the Swift side to the specification's literals, so the pair
    /// cannot drift together either.
    func testShaderLimitsMatchSwiftCapabilityConstants() throws {
        let topK = "AdvancedTopK.metal"
        XCTAssertEqual(try shaderConstant("K_PRIVATE", in: topK), FusedL2TopKParameters.fusedRouteMaxK)
        XCTAssertEqual(try shaderConstant("MAX_D", in: topK), FusedL2TopKParameters.fusedRouteMaxDimension)
        XCTAssertEqual(try shaderConstant("MAX_TGS", in: topK), FusedL2TopKKernel.fusedThreadsPerThreadgroup)
        XCTAssertEqual(try shaderConstant("K4_MAX_K", in: topK), Metal4WarpSelectionConfig.maxWarpK)
        XCTAssertEqual(try shaderConstant("MAX_K_PRIVATE", in: topK), Metal4WarpSelectionConfig.maxBatchK)

        // topk_select_batch_kernel declares its cap inside the kernel body.
        XCTAssertEqual(try shaderConstant("MAX_K", in: "SearchAndRetrieval.metal"), TopKParameters.maxK)

        // The fused kernel's public k limit is the standard selector's.
        XCTAssertEqual(FusedL2TopKParameters.maxK, TopKParameters.maxK)
        XCTAssertEqual(FusedL2TopKParameters.maxK, Metal4WarpSelectionConfig.maxBatchK)

    }

    /// `IVFCoarseQuantizerKernel.maxFusedNprobe` was a second copy of the fused route's k limit. It is
    /// deprecated and derived from the limit, so it cannot disagree with it.
    @available(*, deprecated, message: "reads the deprecated IVFCoarseQuantizerKernel.maxFusedNprobe on purpose")
    func testDeprecatedMaxFusedNprobeIsTheFusedRouteLimit() {
        XCTAssertEqual(IVFCoarseQuantizerKernel.maxFusedNprobe, FusedL2TopKParameters.fusedRouteMaxK)
        XCTAssertEqual(IVFCoarseQuantizerKernel.maxFusedNprobe, 8)
    }

    /// The owner's decision: `maxDimension` keeps its value, 768, and is deprecated in favour of the named
    /// fused-route limit. A client that still reads it must not see it move to 4,096.
    @available(*, deprecated, message: "reads the deprecated FusedL2TopKParameters.maxDimension on purpose")
    func testDeprecatedMaxDimensionStays768() {
        XCTAssertEqual(FusedL2TopKParameters.maxDimension, 768)
        XCTAssertEqual(FusedL2TopKParameters.maxDimension, FusedL2TopKParameters.fusedRouteMaxDimension)
    }
}
