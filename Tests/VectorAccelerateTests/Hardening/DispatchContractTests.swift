import XCTest
import Metal
@testable import VectorAccelerate

/// Records the production parameter bindings and launch shapes without creating a Metal
/// command buffer. The lexical checks compare shader declarations and
/// host call sites. They cannot show which branch a caller took at runtime.
final class DispatchContractTests: XCTestCase {
    private struct Binding: Equatable {
        let index: Int
        let words: [UInt32]

        init(_ index: Int, _ words: UInt32...) {
            self.index = index
            self.words = words
        }
    }

    private final class Recorder {
        var bindings: [Binding] = []
        var launches: [(groups: MTLSize, threads: MTLSize)] = []

        func setBytes(_ bytes: UnsafeRawPointer, _ length: Int, _ index: Int) {
            switch length {
            case 4:
                bindings.append(Binding(index, bytes.loadUnaligned(as: UInt32.self)))
            case 8:
                let pair = bytes.loadUnaligned(as: SIMD2<UInt32>.self)
                bindings.append(Binding(index, pair.x, pair.y))
            default:
                XCTFail("Unexpected \(length)-byte argument at \(index)")
            }
        }

        func dispatch(_ groups: MTLSize, _ threads: MTLSize) {
            launches.append((groups, threads))
        }
    }

    func testMatrixBasicRequiresSeparateRowsAndColumns() {
        let recorder = Recorder()
        MatrixVectorKernel.bindDimensions(.init(rows: 2, columns: 3), useSIMD: false, setBytes: recorder.setBytes)
        XCTAssertEqual(recorder.bindings, [Binding(3, 2), Binding(4, 3)])
    }

    func testMatrixSIMDUsesOnePair() {
        let recorder = Recorder()
        MatrixVectorKernel.bindDimensions(.init(rows: 2, columns: 3), useSIMD: true, setBytes: recorder.setBytes)
        XCTAssertEqual(recorder.bindings, [Binding(3, 2, 3)])
    }

    // The engine binds the basic shader directly, independently of MatrixVectorKernel.
    func testEngineMatrixBindsTwoScalarDimensions() throws {
        let body = try method("matrixVectorMultiply", in: "Core/Metal4ComputeEngine")
        XCTAssertEqual(body.components(separatedBy: "encoder.setBytes(").count - 1, 2)
        for (dimension, slot) in [("rows", 3), ("cols", 4)] {
            let conversion = try NSRegularExpression(pattern: #"var(\w+)=UInt32\("# + dimension + #"\)"#)
            let match = try XCTUnwrap(SourceScan.matches(of: conversion, in: body).first, dimension)
            let variable = try XCTUnwrap(SourceScan.capture(1, of: match, in: body))
            XCTAssertTrue(body.contains("encoder.setBytes(&\(variable),length:MemoryLayout<UInt32>.size,index:\(slot))"),
                          "Expected \(dimension) as a separate UInt32 at slot \(slot)")
        }
    }

    func testFloatHammingNeedsFourIndependentScalars() {
        for (threshold, bits): (Float, UInt32) in [(0.375, 0x3ec00000), (-0.625, 0xbf200000)] {
            let recorder = Recorder()
            HammingDistanceKernel.bindParameters(
                queryCount: 2, datasetCount: 3, input: .float(dimension: 5, threshold: threshold),
                setBytes: recorder.setBytes)
            XCTAssertEqual(recorder.bindings, [Binding(3, 2), Binding(4, 3), Binding(5, 5), Binding(6, bits)])
        }
    }

    func testPackedHammingOnlyNormalizesWithBitCount() {
        for normalized in [false, true] {
            let recorder = Recorder()
            HammingDistanceKernel.bindParameters(
                queryCount: 2, datasetCount: 3, input: .packed(words: 4, bits: 97, normalized: normalized),
                setBytes: recorder.setBytes)
            var expected = [Binding(3, 2), Binding(4, 3), Binding(5, 4)]
            if normalized { expected.append(Binding(6, 97)) }
            XCTAssertEqual(recorder.bindings, expected)
        }
    }

    func testBatchDistanceHasOneWriterPerX() throws {
        for limit in [17, 256, 1024] {
            for n in [1, 15, 16, 17, 33, 255, 256, 257, 1025] {
                let recorder = Recorder()
                Metal4ComputeEngine.encodeBatchDistance(
                    dimension: 7, candidateCount: n, maxThreads: limit,
                    setBytes: recorder.setBytes, dispatch: recorder.dispatch)
                XCTAssertEqual(recorder.bindings, [Binding(3, 7), Binding(4, UInt32(n))])
                XCTAssertEqual(recorder.launches.count, 1)
                let (groups, threads) = try XCTUnwrap(recorder.launches.first)
                XCTAssertEqual([groups.height, groups.depth, threads.height, threads.depth], [1, 1, 1, 1])
                XCTAssertTrue((1...min(limit, 256)).contains(threads.width))
                let launched = groups.width * threads.width
                XCTAssertGreaterThanOrEqual(launched, n)
                XCTAssertLessThan(launched - n, threads.width)
                // Both shaders use only the global x coordinate, ignoring y and z.
                var writers = Array(repeating: 0, count: n)
                for x in 0..<launched where x < n {
                    writers[x] += groups.height * groups.depth * threads.height * threads.depth
                }
                XCTAssertEqual(writers, Array(repeating: 1, count: n), "n=\(n), limit=\(limit)")
            }
        }
    }

    func testEmptyBufferBatchDoesNotDispatch() {
        let recorder = Recorder()
        Metal4ComputeEngine.encodeBatchDistance(
            dimension: 7, candidateCount: 0, maxThreads: 256,
            setBytes: recorder.setBytes, dispatch: recorder.dispatch)
        XCTAssertTrue(recorder.launches.isEmpty)
    }

    func testMomentsUseOneGroupAndCoverEveryInput() {
        for limit in [17, 256, 1024] {
            for n in [1, 2, 15, 16, 17, 33, 255, 256, 257, 1025] {
                let config = StatisticsKernel.higherMomentsConfiguration(count: n, maxThreads: limit)
                let groups = config.threadgroups
                let threads = config.threadsPerThreadgroup
                XCTAssertEqual([groups.width, groups.height, groups.depth], [1, 1, 1])
                XCTAssertEqual([threads.height, threads.depth], [1, 1])
                let width = threads.width
                guard width > 0 && width <= limit && width <= 256 else {
                    return XCTFail("Invalid reduction width \(width) at limit \(limit)")
                }
                // Each local lane walks tid, tid + tgSize, ... within the only group.
                var visits = Array(repeating: 0, count: n)
                for lane in 0..<width {
                    for i in stride(from: lane, to: n, by: width) { visits[i] += 1 }
                }
                XCTAssertEqual(visits, Array(repeating: 1, count: n))
            }
        }
    }

    func testDeclaredConstantsMatchTheRecordedLayouts() throws {
        let slots = try NSRegularExpression(
            pattern: #"constant\s+(\w+)\s*&\s*(\w+)\s*\[\[\s*buffer\s*\(\s*(\d+)\s*\)"#)
        let batch = ["3:uint:dimension", "4:uint:numDatabase"]
        let packed = ["3:uint:Q", "4:uint:N", "5:uint:D_words"]
        for (file, name, expected) in [
            ("BasicOperations", "matrixVectorMultiply", ["3:uint:rows", "4:uint:cols"]),
            ("OptimizedMatrixOps", "simdgroupMatrixVector", ["3:uint2:dims"]),
            ("HammingDistance", "hamming_distance_float", ["3:uint:Q", "4:uint:N", "5:uint:D", "6:float:threshold"]),
            ("HammingDistance", "hamming_distance_batch", packed),
            ("HammingDistance", "hamming_distance_normalized", packed + ["6:uint:D_bits"]),
            ("BasicOperations", "batchEuclideanDistance", batch),
            ("BasicOperations", "batchCosineDistance", batch)
        ] {
            let url = SourceScan.repoRoot.appendingPathComponent("Sources/VectorAccelerate/Metal/Shaders/\(file).metal")
            let source = SourceScan.mask(try String(contentsOf: url, encoding: .utf8))
            let kernel = try XCTUnwrap(source.range(of: #"\bkernel\s+void\s+"# + name + #"\s*\("#, options: .regularExpression))
            let signature = String(source[kernel.upperBound...].prefix { $0 != "{" })
            let actual = SourceScan.matches(of: slots, in: signature).map { match in
                [3, 1, 2].compactMap { SourceScan.capture($0, of: match, in: signature) }.joined(separator: ":")
            }
            XCTAssertEqual(actual, expected, name)
        }
    }

    private func method(_ name: String, in path: String) throws -> String {
        let url = SourceScan.repoRoot.appendingPathComponent("Sources/VectorAccelerate/\(path).swift")
        let text = SourceScan.mask(try String(contentsOf: url, encoding: .utf8))
        let start = try XCTUnwrap(text.range(of: #"\bfunc\s+"# + name + #"\s*\("#, options: .regularExpression))
        let open = try XCTUnwrap(text[start.upperBound...].firstIndex(of: "{"))
        var depth = 0
        for index in text[open...].indices {
            if text[index] == "{" { depth += 1 }
            if text[index] == "}" {
                depth -= 1
                if depth == 0 { return text[open...index].filter { !$0.isWhitespace } }
            }
        }
        XCTFail("Unclosed body for \(name)")
        return ""
    }

    func testAllEngineBatchSitesUseTheCandidateCountAndSelectedPipeline() throws {
        for name in ["batchEuclideanDistance", "batchCosineDistance", "fusedDistanceTopK",
                     "batchEuclideanDistanceWithBuffers", "batchCosineDistanceWithBuffers"] {
            let pipeline = name == "fusedDistanceTopK" ? "distancePipeline" : "pipeline"
            let body = try method(name, in: "Core/Metal4ComputeEngine")
            let call = "encodeBatchDistance(dimension:dimension,candidateCount:candidateCount,"
                + "maxThreads:\(pipeline).maxTotalThreadsPerThreadgroup,"
                + "setBytes:encoder.setBytes,dispatch:encoder.dispatchThreadgroups"
            XCTAssertTrue(body.contains(call), name)
            XCTAssertEqual(body.components(separatedBy: "encoder.dispatchThreadgroups").count - 1, 1, name)
        }
    }

    func testKernelEncodersForwardTheSelectedArguments() throws {
        let matrix = try method("encode", in: "Kernels/Metal4/MatrixVectorKernel")
        XCTAssertTrue(matrix.contains("useSIMD?simdPipeline:basicPipeline"))
        XCTAssertTrue(matrix.contains("bindDimensions(parameters,useSIMD:useSIMD,setBytes:encoder.setBytes"))
        let hamming = "Kernels/Metal4/HammingDistanceKernel"
        let shape = "bindParameters(queryCount:queryCount,datasetCount:datasetCount,input:"
        let floats = try method("encodeFloat", in: hamming)
        XCTAssertTrue(floats.contains(shape + ".float(dimension:dimension,threshold:threshold)"))
        let packed = try method("encodeBitPacked", in: hamming)
        XCTAssertTrue(packed.contains(shape + ".packed(words:wordsPerVector,bits:bitsPerVector,normalized:normalized)"))
        let moments = try method("computeHigherMomentsInternal", in: "Kernels/Metal4/StatisticsKernel")
        XCTAssertTrue(moments.contains("higherMomentsConfiguration(count:n,maxThreads:momentsPipeline.maxTotalThreadsPerThreadgroup"))
        XCTAssertTrue(moments.contains("dispatchThreadgroups(config.threadgroups,threadsPerThreadgroup:config.threadsPerThreadgroup"))
    }
}

/// Pipeline creation and limit checks only. No command buffers are submitted.
final class DispatchPipelineTests: XCTestCase {
    func testSelectedFunctionsCanSupportTheLaunchShapes() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let context = try await Metal4Context()
        let device = context.device.rawDevice
        let library = try await context.shaderCompiler.getDefaultLibrary()
        XCTAssertGreaterThanOrEqual(device.maxThreadsPerThreadgroup.width, 256)
        XCTAssertGreaterThanOrEqual(device.maxThreadsPerThreadgroup.height, 16)
        let names = [
            "matrixVectorMultiply", "simdgroupMatrixVector",
            "hamming_distance_float", "hamming_distance_batch", "hamming_distance_normalized",
            "hamming_distance_single", "batchEuclideanDistance", "batchCosineDistance", "computeHigherMoments"
        ]
        for name in names {
            let function = try XCTUnwrap(library.makeFunction(name: name))
            let pipeline = try await device.makeComputePipelineStateViaDescriptor(function: function)
            let limit = pipeline.maxTotalThreadsPerThreadgroup
            XCTAssertLessThanOrEqual(pipeline.staticThreadgroupMemoryLength, device.maxThreadgroupMemoryLength, name)
            switch name {
            case "simdgroupMatrixVector":
                XCTAssertEqual(pipeline.threadExecutionWidth, 32)
                XCTAssertGreaterThanOrEqual(limit, 32)
            case "computeHigherMoments":
                let launch = StatisticsKernel.higherMomentsConfiguration(count: 257, maxThreads: limit)
                XCTAssertGreaterThan(launch.threadsPerThreadgroup.width, 0)
                XCTAssertLessThanOrEqual(launch.threadsPerThreadgroup.width, 1024)
                XCTAssertLessThanOrEqual(launch.threadsPerThreadgroup.width, limit)
            case "batchEuclideanDistance", "batchCosineDistance":
                XCTAssertGreaterThan(limit, 0, name)
            default:
                XCTAssertGreaterThanOrEqual(limit, 256, name)
            }
        }
    }
}
