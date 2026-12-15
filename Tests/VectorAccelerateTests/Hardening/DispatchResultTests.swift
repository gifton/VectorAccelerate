import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

/// Small numerical controls for the dispatch contracts. Output parity alone cannot
/// detect redundant writers, which the non-submitting DispatchContractTests cover.
final class DispatchResultTests: XCTestCase {
    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
    }

    private func check(
        _ actual: [Float], _ expected: [Float], _ label: String = "batch",
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, "\(label) element count", file: file, line: line)
        for (index, pair) in zip(actual, expected).enumerated() {
            XCTAssertEqual(pair.0, pair.1, accuracy: 1e-6, "\(label) element \(index)", file: file, line: line)
        }
    }

    func testBasicSIMDAndEngineReadTheSameRectangularMatrix() async throws {
        let context = try await Metal4Context()
        let kernel = try await MatrixVectorKernel(context: context)
        let matrix = Matrix(rows: 2, columns: 3, values: [1, -2, 0, 8, 1, -3])
        let vector: [Float] = [2, 3, -1]
        for useSIMD in [false, true] {
            let result = try await kernel.multiply(
                matrix: matrix, vector: vector, config: .init(useSIMDOptimization: useSIMD))
            check(result.asArray(), [-4, 22], useSIMD ? "SIMD" : "basic")
        }
        let engine = try await Metal4ComputeEngine(context: context)
        let result = try await engine.matrixVectorMultiply(matrix: [[1, -2, 0], [8, 1, -3]], vector: vector)
        check(result, [-4, 22], "engine")
    }

    func testFloatHammingAtThresholdAndPackedControls() async throws {
        let context = try await Metal4Context()
        let kernel = try await HammingDistanceKernel(context: context)
        let threshold: Float = 0.375
        let queries: [[Float]] = [[threshold, 0.5, 0.125, 1, -1], [1, 0, 0.5, 0.25, 0.75]]
        let dataset: [[Float]] = [[0, 1, -0.25, 0.75, 0.25], [0.75, 0.875, 0.25, 0.5, 0], [0.25, 0.25, 0.5, 1, -1]]
        let expected: [[Float]] = [[0, 1, 2], [5, 4, 3]]
        func checkRows(_ actual: [[Float]], _ label: String, divisor: Float = 1) {
            XCTAssertEqual(actual.count, expected.count, "\(label) row count")
            for (row, pair) in zip(actual, expected).enumerated() {
                check(pair.0, pair.1.map { $0 / divisor }, "\(label) row \(row)")
            }
        }

        let floats = try await kernel.distanceMatrix(queries: queries, dataset: dataset, threshold: threshold)
        checkRows(floats, "Float")

        let bits = queries.map { row in row.map { $0 > threshold } }
        let candidates = dataset.map { row in row.map { $0 > threshold } }
        let packed = try await kernel.distanceMatrix(queries: bits, dataset: candidates)
        checkRows(packed, "packed")
        let normalized = try await kernel.distanceMatrix(queries: bits, dataset: candidates, normalized: true)
        checkRows(normalized, "normalized", divisor: 5)
    }

    func testBothBatchMetricsReachTheLastCandidateAcrossAllEngineEntries() async throws {
        let context = try await Metal4Context()
        let engine = try await Metal4ComputeEngine(context: context)
        let query: [Float] = [3, 0, 0]
        var rows: [[Float]] = Array(repeating: [0, 4, 0], count: 257)
        rows[255] = [3, 4, 0]   // Nearest by L2.
        rows[256] = [9, 0, 0]   // Nearest by cosine.
        let l2 = Array(repeating: Float(5), count: 255) + [4, 6]
        let cosine = Array(repeating: Float(1), count: 255) + [0.4, 0]

        check(try await engine.batchEuclideanDistance(query: query, candidates: rows), l2)
        check(try await engine.batchCosineDistance(query: query, candidates: rows), cosine)
        let q = try await context.getBuffer(for: query)
        let database = try await context.getBuffer(for: rows.flatMap { $0 })
        let output = try await engine.allocateResultBuffer(count: rows.count)
        for metric in [Metal4DistanceMetric.euclidean, .cosine] {
            output.write(data: Array(repeating: Float(-1), count: rows.count))
            if metric == .euclidean {
                try await engine.batchEuclideanDistanceWithBuffers(
                    query: q, database: database, result: output, dimension: 3, candidateCount: rows.count)
            } else {
                try await engine.batchCosineDistanceWithBuffers(
                    query: q, database: database, result: output, dimension: 3, candidateCount: rows.count)
            }
            check(output.copyData(as: Float.self, count: rows.count), metric == .euclidean ? l2 : cosine)
            let nearest = try await engine.fusedDistanceTopK(query: query, database: rows, k: 1, metric: metric)
            XCTAssertEqual(nearest.map(\.index), [metric == .euclidean ? 255 : 256])
            XCTAssertEqual(try XCTUnwrap(nearest.first).distance, metric == .euclidean ? 4 : 0, accuracy: 1e-6)
        }
    }

    func testHigherMomentsIncludeTheLastTermBeyondOneGroup() async throws {
        let context = try await Metal4Context()
        let kernel = try await StatisticsKernel(context: context)
        let data: [Float] = [0] + Array(repeating: [-1, 1], count: 128).flatMap { $0 }
        // n=257, sample variance=1, M3=0 and M4=256. Omitting the last +1 gives M3=-1.
        let result = try await kernel.computeHigherMoments(data, mean: 0, variance: 1)
        XCTAssertEqual(result.skewness, 0, accuracy: 1e-6)
        // Sample excess kurtosis = (257*258 - 3*256²) / (255*254).
        XCTAssertEqual(result.excessKurtosis, -130302.0 / 64770.0, accuracy: 1e-5)
        XCTAssertEqual(result.kurtosis, 64008.0 / 64770.0, accuracy: 1e-5)
    }
}
