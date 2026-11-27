//
//  BufferAllocationScanTests.swift
//  VectorAccelerateTests
//
//  A count, per file, of the device buffers `Sources/` still asks Metal for directly.
//
//  Why. `device.makeBuffer(length:)` with a length above `maxBufferLength` returns nil when Metal API
//  validation is off and aborts the process when it is on. A kernel that checks only for nil therefore
//  throws a recoverable error in release use and crashes under the debugger, for the same request.
//  `MTLDevice.makeBufferChecked` refuses such a length before Metal is asked. The consumer port found the
//  first unchecked site (the distance matrix of `FusedL2TopKKernel`'s unchunked route) and then twenty more
//  in the same file, which makes it a kind.
//
//  The guard is lexical: over `Sources/**/*.swift`, with comments and string literals blanked, the calls
//  spelled `.makeBuffer(`. `FusedL2TopKKernel.swift` has none. Every other file is listed below with the
//  number it had when this test was written, and a file's number may only go down: new code allocates
//  through `makeBufferChecked`, and a file that is cleaned up is lowered or removed here.
//
//  What the count does not say: that a listed call is wrong. Many of them sit behind a size check of their
//  own, or copy from an array that already fits in memory. It says only that nobody has looked.
//
//  What the scan cannot see: an allocation through a wrapper with another name (`BufferPool`,
//  `MetalBufferFactory` and `MetalDevice.makeBuffer` are wrappers with checks of their own, and calls of
//  `MetalDevice.makeBuffer` are counted like any other); `makeBuffer` called without a receiver.
//
//  Where this test bites. In every run. The crash it stands for shows only under `MTL_DEBUG_LAYER=1`.
//

import XCTest

final class BufferAllocationScanTests: XCTestCase {

    private static let directAllocation = try! NSRegularExpression(pattern: #"\.\s*makeBuffer\s*\("#)

    /// How many calls spelled `.makeBuffer(` Swift source holds, once its comments and strings are blanked.
    static func directAllocations(inMasked text: String) -> Int {
        SourceScan.matches(of: directAllocation, in: text).count
    }

    /// The helper itself.
    private static let exempt: Set<String> = ["Sources/VectorAccelerate/Core/CheckedBufferAllocation.swift"]

    /// Direct allocations left in `Sources/`, per file. Shrink-only.
    static let uncheckedAllocationsByFile: [String: Int] = [
        "Sources/VectorAccelerate/Core/KernelContext.swift": 4,
        "Sources/VectorAccelerate/Core/MetalBufferFactory.swift": 4,
        "Sources/VectorAccelerate/Core/MetalDevice.swift": 5,
        "Sources/VectorAccelerate/Core/TensorManager.swift": 2,
        "Sources/VectorAccelerate/Index/Internal/GPUVectorStorage.swift": 3,
        "Sources/VectorAccelerate/Index/Internal/IVFQuantizedStorage.swift": 3,
        "Sources/VectorAccelerate/Index/Internal/IVFStructure.swift": 5,
        "Sources/VectorAccelerate/Index/Kernels/IVF/IVFIndirectionDistanceKernel.swift": 2,
        "Sources/VectorAccelerate/Index/Kernels/IVF/IVFListSearchKernel.swift": 2,
        "Sources/VectorAccelerate/Integration/SoACandidateSet.swift": 1,
        "Sources/VectorAccelerate/Kernels/Metal4/AttentionSimilarityKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/BatchMatrixKernel.swift": 8,
        "Sources/VectorAccelerate/Kernels/Metal4/BinaryQuantizationKernel.swift": 5,
        "Sources/VectorAccelerate/Kernels/Metal4/BoruvkaMSTKernel.swift": 22,
        "Sources/VectorAccelerate/Kernels/Metal4/DotProductKernel.swift": 4,
        "Sources/VectorAccelerate/Kernels/Metal4/ElementwiseKernel.swift": 4,
        "Sources/VectorAccelerate/Kernels/Metal4/HammingDistanceKernel.swift": 10,
        "Sources/VectorAccelerate/Kernels/Metal4/HistogramKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/JaccardDistanceKernel.swift": 6,
        "Sources/VectorAccelerate/Kernels/Metal4/L2NormalizationKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/LearnedDistanceKernel.swift": 8,
        "Sources/VectorAccelerate/Kernels/Metal4/LogSumExpKernel.swift": 8,
        "Sources/VectorAccelerate/Kernels/Metal4/MatrixMultiplyKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/MatrixTransposeKernel.swift": 2,
        "Sources/VectorAccelerate/Kernels/Metal4/MatrixVectorKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/MinkowskiDistanceKernel.swift": 3,
        "Sources/VectorAccelerate/Kernels/Metal4/MutualReachabilityKernel.swift": 10,
        "Sources/VectorAccelerate/Kernels/Metal4/NeuralQuantizationKernel.swift": 2,
        "Sources/VectorAccelerate/Kernels/Metal4/ParallelReductionKernel.swift": 5,
        "Sources/VectorAccelerate/Kernels/Metal4/ProductQuantizationKernel.swift": 10,
        "Sources/VectorAccelerate/Kernels/Metal4/QuantizationStatisticsKernel.swift": 4,
        "Sources/VectorAccelerate/Kernels/Metal4/ScalarQuantizationKernel.swift": 4,
        "Sources/VectorAccelerate/Kernels/Metal4/SparseLogTFIDFKernel.swift": 12,
        "Sources/VectorAccelerate/Kernels/Metal4/StatisticsKernel.swift": 9,
        "Sources/VectorAccelerate/Kernels/Metal4/StreamingTopKKernel.swift": 4,
        "Sources/VectorAccelerate/Kernels/Metal4/TopKSelectionKernel.swift": 6,
        "Sources/VectorAccelerate/Kernels/Metal4/UMAPGradientKernel.swift": 18,
        "Sources/VectorAccelerate/Kernels/Metal4/WarpOptimizedSelectionKernel.swift": 7,
        "Sources/VectorAccelerateBenchmarks/KernelUsageExamples.swift": 4,
    ]

    func testNoNewUncheckedDeviceAllocation() throws {
        var found: [String: Int] = [:]
        for file in try SourceScan.files(under: "Sources", extension: "swift") where !Self.exempt.contains(file.path) {
            let count = Self.directAllocations(inMasked: file.masked)
            if count > 0 { found[file.path] = count }
        }
        for (path, count) in found.sorted(by: { $0.key < $1.key }) {
            let recorded = Self.uncheckedAllocationsByFile[path] ?? 0
            if count > recorded {
                XCTFail("""
                    \(path): \(count) direct makeBuffer calls, \(recorded) recorded. Allocate through \
                    makeBufferChecked(length:options:label:), which refuses a length the device cannot hold \
                    before Metal is asked.
                    """)
            } else if count < recorded {
                XCTFail("\(path): \(count) direct makeBuffer calls, \(recorded) recorded. Lower the number in uncheckedAllocationsByFile.")
            }
        }
        for (path, recorded) in Self.uncheckedAllocationsByFile.sorted(by: { $0.key < $1.key }) where found[path] == nil {
            XCTFail("\(path): \(recorded) direct makeBuffer calls recorded and none found. Take the file out of uncheckedAllocationsByFile.")
        }
    }

    func testAllocationScannerFixtures() {
        func count(_ source: String) -> Int { Self.directAllocations(inMasked: SourceScan.mask(source)) }

        XCTAssertEqual(count("let b = device.makeBuffer(length: n, options: .storageModeShared)"), 1)
        XCTAssertEqual(count("let b = device.makeBuffer(bytes: p, length: n, options: [])"), 1, "the copying form")
        XCTAssertEqual(count("guard let a = device.makeBuffer(length: n, options: []),\n      let b = context.device.rawDevice.makeBuffer(length: m, options: []) else { throw e }"),
                       2, "two in one guard")
        XCTAssertEqual(count("let b = device\n    .makeBuffer(length: n, options: [])"), 1, "the call on its own line")

        XCTAssertEqual(count("let b = try device.makeBufferChecked(length: n, options: [], label: l)"), 0, "the helper")
        XCTAssertEqual(count("public func makeBuffer(length: Int) -> (any MTLBuffer)? { nil }"), 0, "a declaration has no receiver")
        XCTAssertEqual(count("// device.makeBuffer(length: n, options: [])"), 0, "a comment")
        XCTAssertEqual(count(#"let hint = "device.makeBuffer(length: n)""#), 0, "a string literal")
        XCTAssertEqual(count("let p = try await device.makeBufferPool(size: n)"), 0, "another name that starts the same way")
    }
}
