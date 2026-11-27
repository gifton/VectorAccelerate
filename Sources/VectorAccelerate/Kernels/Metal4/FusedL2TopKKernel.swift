//
//  FusedL2TopKKernel.swift
//  VectorAccelerate
//
//  Metal 4 Fused L2 Distance + Top-K Selection kernel.
//
//  Phase 5: Kernel Migrations - Batch 2, Priority 2
//
//  Features:
//  - Single-pass L2 distance + top-k selection where the fused kernel can serve the shape
//    (dimension <= 768 and k <= 8), with no distance matrix
//  - Exact two-pass routes for every other shape up to 4,096 dimensions and k = 128
//  - Chunked routes when the distance matrix would exceed the configured guardrail
//  - One public capability query, and a result that names the kernel route that served it
//  - Thread-safe for concurrent encoding

import Foundation
@preconcurrency import Metal
import QuartzCore
import VectorCore

// MARK: - Kernel Routes

/// Which kernels serve a `FusedL2TopKKernel` call.
///
/// `FusedL2TopKKernel.route(for:config:)` says which route a shape will take, and
/// `Metal4FusedL2TopKResult.route` says which one did. The two are held equal by
/// `FusedL2TopKRoutePolicyTests.testResultReportsTheRouteThatServed`.
///
/// A later kernel route would be a new case here. That breaks a client `switch` that lists every case
/// and has no `default`, so write one.
public enum FusedL2TopKRoute: String, Sendable, CaseIterable {
    /// `fused_l2_topk`: distances and selection in one pass, with no distance matrix.
    case fused

    /// `l2_distance_kernel` into a full distance matrix, then `warp_select_small_k_ascending`.
    case twoPassWarpSelection

    /// `l2_distance_kernel` into a full distance matrix, then `topk_select_batch_kernel`.
    case twoPassStandardSelection

    /// The two-pass pair on one slice of the dataset at a time, each slice's top-k merged into a running
    /// top-k on the GPU by `merge_topk_sorted_kernel`.
    case chunkedGPUMerge

    /// The two-pass pair on one slice of the dataset at a time, each slice's top-k merged on the CPU.
    case chunkedCPUMerge
}

// MARK: - Parameters

/// Parameters for Fused L2 Top-K kernel.
///
/// Memory layout must match the Metal shader expectations.
public struct FusedL2TopKParameters: Sendable {
    /// Number of query vectors (Q)
    public let numQueries: UInt32

    /// Number of dataset vectors (N)
    public let numDataset: UInt32

    /// Vector dimension (D)
    public let dimension: UInt32

    /// Number of top elements to select (K)
    public let k: UInt32

    /// Largest `k` the kernel serves. Not every kernel route reaches it: the fused route stops at
    /// `fusedRouteMaxK` and warp selection at 32, and `FusedL2TopKKernel.route(for:config:)` picks a route
    /// that serves the `k` asked for.
    public static let maxK: Int = 128

    /// The fused route's dimension limit, under the name it had when it was the whole kernel's.
    ///
    /// Until the limit moved to the fused route, `init` rejected every dimension above this value. It no
    /// longer does: the kernel serves up to `maxSupportedDimension`.
    @available(*, deprecated, message: "768 is the fused route's limit, not the kernel's. Use fusedRouteMaxDimension for the fused route, maxSupportedDimension for the kernel, or FusedL2TopKKernel.fusedRouteCanServe(dimension:k:).")
    public static let maxDimension: Int = 768

    /// Largest dimension the fused single-pass route serves.
    ///
    /// The fused shader caches the query in threadgroup memory sized by its `MAX_D` constant.
    /// `FusedL2TopKCapabilityTests.testShaderLimitsMatchSwiftCapabilityConstants` holds this value equal to
    /// that constant.
    public static let fusedRouteMaxDimension: Int = 768

    /// Largest `k` the fused single-pass route serves exactly.
    ///
    /// Each of its threads retains `K_PRIVATE` candidates, so a larger `k` is not an exact global top-k.
    /// Held equal to the shader constant by the same test as `fusedRouteMaxDimension`.
    public static let fusedRouteMaxK: Int = 8

    /// Largest dimension the kernel serves, on its two-pass and chunked routes.
    ///
    /// The distance kernel behind those routes has no dimension limit of its own. This is the top of the
    /// range the routes are tested over (`FusedL2TopKRouteMatrixTests`), and `init` throws above it so that
    /// no untested dimension is reachable.
    public static let maxSupportedDimension: Int = 4096

    /// Create parameters for fused L2 + Top-K.
    ///
    /// A shape this accepts is one the kernel serves; which kernel route serves it is
    /// `FusedL2TopKKernel.route(for:config:)`.
    ///
    /// - Parameters:
    ///   - numQueries: Number of query vectors (must be > 0 and fit in 32 bits)
    ///   - numDataset: Number of dataset vectors (must be > 0 and fit in 32 bits)
    ///   - dimension: Vector dimension (must be > 0 and <= maxSupportedDimension)
    ///   - k: Number of nearest neighbors to find (must be > 0 and <= maxK)
    /// - Throws: `IndexError.invalidInput` if any parameter is invalid
    ///   (`FusedL2TopKCapabilityTests.testParametersAcceptUpTo4096DimensionsAndThrowAt4097`,
    ///   `.testParametersThrowAboveK128`, `.testParametersThrowForCountsBeyond32Bits`)
    public init(
        numQueries: Int,
        numDataset: Int,
        dimension: Int,
        k: Int
    ) throws {
        guard numQueries > 0 else {
            throw IndexError.invalidInput(message: "numQueries must be positive, got \(numQueries)")
        }
        guard numDataset > 0 else {
            throw IndexError.invalidInput(message: "numDataset must be positive, got \(numDataset)")
        }
        // The shaders index rows with 32-bit integers. A larger count used to trap in the conversions
        // at the end of this initialiser (FusedL2TopKCapabilityTests.testParametersThrowForCountsBeyond32Bits).
        guard numQueries <= Int(UInt32.max), numDataset <= Int(UInt32.max) else {
            throw IndexError.invalidInput(
                message: "numQueries (\(numQueries)) and numDataset (\(numDataset)) must each fit in 32 bits"
            )
        }
        guard dimension > 0 else {
            throw IndexError.invalidInput(message: "dimension must be positive, got \(dimension)")
        }
        guard dimension <= Self.maxSupportedDimension else {
            throw IndexError.invalidInput(
                message: "dimension \(dimension) exceeds maximum supported dimension \(Self.maxSupportedDimension)"
            )
        }
        guard k > 0 else {
            throw IndexError.invalidInput(message: "k must be positive, got \(k)")
        }
        guard k <= Self.maxK else {
            throw IndexError.invalidInput(
                message: "k \(k) exceeds maximum supported k \(Self.maxK)"
            )
        }

        self.numQueries = UInt32(numQueries)
        self.numDataset = UInt32(numDataset)
        self.dimension = UInt32(dimension)
        self.k = UInt32(k)
    }
}

// MARK: - Configuration

/// Configuration for fused operation.
public struct Metal4FusedL2Config: Sendable {
    /// Whether to include distance values in output
    public let includeDistances: Bool

    /// Not honoured, and never was. `FusedL2TopKKernel` dispatches its fused kernel with 256 threads per
    /// threadgroup whatever this holds (`FusedL2TopKRoutePolicyTests.testThreadgroupSizeIsNotHonoured`).
    /// It is deprecated rather than honoured because the shaders assume complete 32-lane SIMD groups, and
    /// partial groups are not established anywhere in the library.
    @available(*, deprecated, message: "Not honoured: FusedL2TopKKernel always dispatches 256 threads per threadgroup, and this value was never read.")
    public var threadgroupSize: Int { storedThreadgroupSize }

    /// Backing storage for the deprecated `threadgroupSize`, kept so the value still reads back as before.
    private let storedThreadgroupSize: Int

    /// Maximum number of bytes allowed for a materialized distance matrix.
    ///
    /// This limit applies to the two-pass routes (distance matrix, then selection). The fused route
    /// (dimension ≤ 768 and K ≤ 8) materializes no distance matrix and ignores it. A call whose matrix
    /// would be strictly larger than this takes a chunked route when `enableChunkedFallback` is set.
    public let maxDistanceMatrixBytes: Int

    /// Enable chunked processing when the full distance matrix would exceed
    /// `maxDistanceMatrixBytes`.
    public let enableChunkedFallback: Bool

    /// Prefer GPU-side merge for the chunked fallback path.
    ///
    /// When enabled (default), `FusedL2TopKKernel` will maintain a running top-k
    /// on the GPU during chunked processing and merge each chunk's top-k results
    /// with a dedicated merge kernel. This avoids repeated CPU readback and
    /// sorting work for large datasets.
    ///
    /// When disabled, each chunk's top-k is read back and merged on the CPU.
    ///
    /// The choice is this flag's alone. The merge kernel is required: a shader library without it
    /// fails `FusedL2TopKKernel.init` instead of merging on the CPU without a word
    /// (`FusedL2TopKRoutePolicyTests.testInitThrowsWhenTheMergeKernelIsMissing`).
    public let preferGPUMergeInChunkedFallback: Bool

    public init(
        includeDistances: Bool = true,
        maxDistanceMatrixBytes: Int = 64 * 1024 * 1024,
        enableChunkedFallback: Bool = true,
        preferGPUMergeInChunkedFallback: Bool = true
    ) {
        self.includeDistances = includeDistances
        self.storedThreadgroupSize = FusedL2TopKKernel.fusedThreadsPerThreadgroup
        self.maxDistanceMatrixBytes = maxDistanceMatrixBytes
        self.enableChunkedFallback = enableChunkedFallback
        self.preferGPUMergeInChunkedFallback = preferGPUMergeInChunkedFallback
    }

    /// The initialiser that takes `threadgroupSize`. The argument has no default here, so a call that
    /// omits it resolves to the initialiser above.
    @available(*, deprecated, message: "threadgroupSize is not honoured: FusedL2TopKKernel always dispatches 256 threads per threadgroup. Use the initializer without it.")
    public init(
        includeDistances: Bool = true,
        threadgroupSize: Int,
        maxDistanceMatrixBytes: Int = 64 * 1024 * 1024,
        enableChunkedFallback: Bool = true,
        preferGPUMergeInChunkedFallback: Bool = true
    ) {
        self.includeDistances = includeDistances
        self.storedThreadgroupSize = min(threadgroupSize, FusedL2TopKKernel.fusedThreadsPerThreadgroup)
        self.maxDistanceMatrixBytes = maxDistanceMatrixBytes
        self.enableChunkedFallback = enableChunkedFallback
        self.preferGPUMergeInChunkedFallback = preferGPUMergeInChunkedFallback
    }

    /// Default configuration with distances included
    public static let `default` = Metal4FusedL2Config()
}

// MARK: - Result Type

/// Result from fused L2 + Top-K operation.
public struct Metal4FusedL2TopKResult: Sendable {
    /// Buffer containing selected indices [numQueries × k]
    public let indices: any MTLBuffer

    /// Buffer containing selected distances [numQueries × k] (optional)
    public let distances: (any MTLBuffer)?

    /// Number of queries in batch
    public let numQueries: Int

    /// K value used
    public let k: Int

    /// The kernel route that produced this result.
    public let route: FusedL2TopKRoute

    /// Extract results for a specific query.
    public func results(for queryIndex: Int) -> [(index: Int, distance: Float)] {
        guard queryIndex < numQueries else { return [] }

        let offset = queryIndex * k
        let indexPtr = indices.contents().bindMemory(to: UInt32.self, capacity: numQueries * k)
        let distPtr = distances?.contents().bindMemory(to: Float.self, capacity: numQueries * k)

        var results: [(index: Int, distance: Float)] = []
        results.reserveCapacity(k)
        for i in 0..<k {
            let idx = indexPtr[offset + i]
            if idx != 0xFFFFFFFF {  // Skip sentinel values
                let dist = distPtr?[offset + i] ?? 0
                results.append((index: Int(idx), distance: dist))
            }
        }
        return results
    }

    /// Get all results as array of arrays.
    public func allResults() -> [[(index: Int, distance: Float)]] {
        (0..<numQueries).map { results(for: $0) }
    }
}

// MARK: - Kernel Implementation

/// Metal 4 Fused L2 Distance + Top-K Selection kernel.
///
/// Returns the exact `k` nearest dataset rows of every query by squared L2 distance, for 1 to 4,096
/// dimensions and `k` of 1 to 128.
///
/// ## Kernel Routes
///
/// One of five kernel routes serves a call (`FusedL2TopKRoute`). `route(for:config:)` says which one
/// will, and the result's `route` says which one did.
///
/// | Shape | Route |
/// |---|---|
/// | dimension ≤ 768 and K ≤ 8 | fused: one pass, no distance matrix |
/// | otherwise, K ≤ 32 | two passes, warp selection |
/// | otherwise | two passes, standard selection |
/// | not fused, and the distance matrix exceeds `maxDistanceMatrixBytes` | chunked, with the GPU or the CPU merge |
///
/// Only the fused route has the 768-dimension limit, because its shader caches the query in threadgroup
/// memory. Whether it can serve a shape is `fusedRouteCanServe(dimension:k:)`.
///
/// ## Performance Characteristics
///
/// - **Memory**: O(Q × K) on the fused route; O(Q × N) for the distance matrix of a two-pass route,
///   bounded by `maxDistanceMatrixBytes` on a chunked route
/// - **Algorithm**: Heap-based selection with O(N log K) complexity per query
/// - **Chunking**: Datasets whose distance matrix exceeds the guardrail are processed in slices
///
/// ## Usage
///
/// ```swift
/// let kernel = try await FusedL2TopKKernel(context: context)
///
/// // Nearest neighbor search; the kernel picks the route
/// let result = try await kernel.findNearestNeighbors(
///     queries: queryVectors,
///     dataset: datasetVectors,
///     k: 10
/// )
/// ```
public final class FusedL2TopKKernel: @unchecked Sendable, Metal4Kernel {

    // MARK: - Protocol Properties

    public let context: Metal4Context
    public let name: String = "FusedL2TopKKernel"

    // MARK: - Pipelines

    /// Main fused L2 + Top-K pipeline
    private let fusedPipeline: any MTLComputePipelineState

    // MARK: - Fallback Kernels

    /// Two-pass fallback (distance matrix materialization)
    private let topKSelectionKernel: TopKSelectionKernel
    private let warpSelectionKernel: WarpOptimizedSelectionKernel

    /// GPU merge kernel of the chunked route.
    ///
    /// Required. `ShaderLibraryCompletenessTests` holds every shipped library to the full kernel set, so a
    /// library without `merge_topk_sorted_kernel` is a packaging fault and `init` throws for it.
    private let topKMergeKernel: TopKMergeKernel

    /// Direct all-pairs L2 pipeline for fallback paths
    private let allPairsL2Pipeline: any MTLComputePipelineState

    // MARK: - Capability

    /// Threads per threadgroup of every fused dispatch: the shader's `MAX_TGS`, held equal to it by
    /// `FusedL2TopKCapabilityTests.testShaderLimitsMatchSwiftCapabilityConstants`.
    static let fusedThreadsPerThreadgroup: Int = 256

    /// Whether the single-pass fused route serves this dimension and `k`.
    ///
    /// This is the one place that knows the fused route's limits. The kernel's own router asks it, and so
    /// should any caller that must choose between the fused-only `encode(into:)` and `execute`.
    /// Truth table: `FusedL2TopKCapabilityTests.testFusedRouteCanServeTruthTable`.
    public static func fusedRouteCanServe(dimension: Int, k: Int) -> Bool {
        dimension >= 1 && dimension <= FusedL2TopKParameters.fusedRouteMaxDimension
            && k >= 1 && k <= FusedL2TopKParameters.fusedRouteMaxK
    }

    /// The kernel route `execute` takes for a shape under a configuration.
    ///
    /// A pure function of its arguments: it touches no device and never traps, including for shapes whose
    /// distance matrix size overflows `Int` (`FusedL2TopKCapabilityTests.testRouteQueryDoesNotTrapOnHugeShapes`).
    ///
    /// 1. The fused route, when `fusedRouteCanServe`. It materialises no distance matrix, so the guardrail
    ///    below does not apply to it.
    /// 2. Otherwise a chunked route, when `config.enableChunkedFallback` is set and the full distance matrix
    ///    (`numQueries × numDataset × 4` bytes) is strictly larger than `config.maxDistanceMatrixBytes`.
    ///    `config.preferGPUMergeInChunkedFallback` chooses between the GPU and the CPU merge.
    /// 3. Otherwise a two-pass route: warp selection up to `Metal4WarpSelectionConfig.maxWarpK`, standard
    ///    selection above it.
    public static func route(
        for parameters: FusedL2TopKParameters,
        config: Metal4FusedL2Config = .default
    ) -> FusedL2TopKRoute {
        let k = Int(parameters.k)
        if fusedRouteCanServe(dimension: Int(parameters.dimension), k: k) {
            return .fused
        }

        if config.enableChunkedFallback {
            // A size that does not fit in Int is larger than any guardrail.
            let matrixBytes = distanceMatrixBytes(
                numQueries: Int(parameters.numQueries), numDataset: Int(parameters.numDataset))
            if matrixBytes.map({ $0 > config.maxDistanceMatrixBytes }) ?? true {
                return config.preferGPUMergeInChunkedFallback ? .chunkedGPUMerge : .chunkedCPUMerge
            }
        }

        return k <= Metal4WarpSelectionConfig.maxWarpK ? .twoPassWarpSelection : .twoPassStandardSelection
    }

    /// `numQueries × numDataset × 4`, or nil when the product overflows `Int`.
    private static func distanceMatrixBytes(numQueries: Int, numDataset: Int) -> Int? {
        let (pairs, pairsOverflow) = numQueries.multipliedReportingOverflow(by: numDataset)
        let (bytes, bytesOverflow) = pairs.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        return (pairsOverflow || bytesOverflow) ? nil : bytes
    }

    /// Matches the Metal `L2DistanceParams` struct layout in L2Distance.metal.
    ///
    /// Used by `encodeAllPairsL2` to drive the legacy `l2_distance_kernel` shader
    /// directly, bypassing `L2DistanceKernel` (which now only supports 1:1 pairing).
    private struct AllPairsL2Params {
        var numQueries: UInt32
        var numDatabase: UInt32
        var dimension: UInt32
        var strideQuery: UInt32
        var strideDatabase: UInt32
        var strideOutput: UInt32
        var computeSqrt: UInt8
        var padding: (UInt8, UInt8, UInt8) = (0, 0, 0)
    }

    // MARK: - Initialization

    /// Create a Metal 4 Fused L2 Top-K kernel.
    public init(context: Metal4Context) async throws {
        self.context = context

        let library = try await context.shaderCompiler.getDefaultLibrary()

        guard let fusedFunc = library.makeFunction(name: "fused_l2_topk") else {
            throw VectorError.shaderNotFound(
                name: "Fused L2 Top-K kernel. Ensure AdvancedTopK.metal is compiled."
            )
        }

        let device = context.device.rawDevice
        self.fusedPipeline = try await device.makeComputePipelineStateViaDescriptor(function: fusedFunc)

        // All-pairs L2 distance pipeline (used by two-pass fallback paths)
        guard let allPairsL2Func = library.makeFunction(name: "l2_distance_kernel") else {
            throw VectorError.shaderNotFound(
                name: "All-pairs L2 distance kernel. Ensure L2Distance.metal is compiled."
            )
        }
        self.allPairsL2Pipeline = try await device.makeComputePipelineStateViaDescriptor(function: allPairsL2Func)

        // Selection kernels of the two-pass and chunked routes
        self.topKSelectionKernel = try await TopKSelectionKernel(context: context)
        self.warpSelectionKernel = try await WarpOptimizedSelectionKernel(context: context)

        // GPU merge kernel of the chunked route. Loaded with `try`: a library without it must fail here,
        // not run every chunked call through the CPU merge unannounced.
        self.topKMergeKernel = try await TopKMergeKernel(context: context)
    }

    // MARK: - Warm Up

    public func warmUp() async throws {
        // Pipelines created in init
    }

    // MARK: - Encode API

    /// Encode fused L2 + Top-K into an existing encoder.
    ///
    /// This entry dispatches the fused single-pass kernel and nothing else, so it serves only the shapes
    /// `fusedRouteCanServe(dimension:k:)` accepts. For any other shape use `execute`, which routes to an
    /// exact two-pass kernel route.
    ///
    /// - Parameters:
    ///   - encoder: The compute command encoder
    ///   - queries: Query vectors buffer [numQueries × dimension]
    ///   - dataset: Dataset vectors buffer [numDataset × dimension]
    ///   - outputIndices: Output buffer for selected indices [numQueries × k]
    ///   - outputDistances: Output buffer for distances [numQueries × k], or nil for indices only.
    ///     The shader declares this buffer, and Metal API validation aborts on a declared buffer that is
    ///     left unbound, whatever the shader's own null test says. With nil the kernel therefore binds a
    ///     scratch buffer of the same size, allocated for this call
    ///     (`FusedL2TopKRoutePolicyTests.testEncodeWithNilDistancesBindsScratch`, run under
    ///     `MTL_DEBUG_LAYER=1`).
    ///     Unverified contract: that scratch buffer outlives the GPU work because the encoder's command
    ///     buffer retains the resources it uses, which is what `makeCommandBuffer()` gives. A caller
    ///     encoding into a command buffer made with `makeCommandBufferWithUnretainedReferences()` must
    ///     pass a buffer here and keep it alive itself.
    ///   - parameters: Kernel parameters
    /// - Returns: Encoding result
    /// - Throws: `IndexError.invalidInput` when the fused route cannot serve `parameters`, before the
    ///   encoder is touched (`FusedL2TopKRoutePolicyTests.testEncodeThrowsWhenTheFusedRouteCannotServe`);
    ///   `VectorError` when the scratch buffer cannot be allocated.
    @discardableResult
    public func encode(
        into encoder: any MTLComputeCommandEncoder,
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        outputIndices: any MTLBuffer,
        outputDistances: (any MTLBuffer)?,
        parameters: FusedL2TopKParameters
    ) throws -> Metal4EncodingResult {
        let dimension = Int(parameters.dimension)
        let k = Int(parameters.k)
        // This used to be an `assert` on `k` alone, which release builds drop: a release caller with a
        // larger `k` got an inexact result and no error.
        guard Self.fusedRouteCanServe(dimension: dimension, k: k) else {
            throw IndexError.invalidInput(
                message: "the fused route serves dimension <= \(FusedL2TopKParameters.fusedRouteMaxDimension) and k <= \(FusedL2TopKParameters.fusedRouteMaxK); got dimension \(dimension), k \(k). Use execute(), which routes other shapes to an exact two-pass kernel route."
            )
        }

        // Everything that can fail happens before the encoder is touched.
        let distancesBinding: any MTLBuffer
        if let outputDistances {
            distancesBinding = outputDistances
        } else {
            // Never read back, so it need not be CPU-visible.
            let scratchBytes = Int(parameters.numQueries) * k * MemoryLayout<Float>.size
            guard let scratch = context.device.rawDevice.makeBuffer(length: scratchBytes, options: .storageModePrivate) else {
                throw VectorError.bufferAllocationFailed(size: scratchBytes)
            }
            scratch.label = "FusedL2TopK.distances.scratch"
            distancesBinding = scratch
        }

        encoder.setComputePipelineState(fusedPipeline)
        encoder.label = "FusedL2TopK (K=\(parameters.k))"

        // Bind buffers
        encoder.setBuffer(queries, offset: 0, index: 0)
        encoder.setBuffer(dataset, offset: 0, index: 1)
        encoder.setBuffer(outputIndices, offset: 0, index: 2)
        encoder.setBuffer(distancesBinding, offset: 0, index: 3)

        // Bind parameters individually (matching Metal shader signature)
        var paramQ = parameters.numQueries
        var paramN = parameters.numDataset
        var paramD = parameters.dimension
        var paramK = parameters.k
        encoder.setBytes(&paramQ, length: MemoryLayout<UInt32>.size, index: 4)
        encoder.setBytes(&paramN, length: MemoryLayout<UInt32>.size, index: 5)
        encoder.setBytes(&paramD, length: MemoryLayout<UInt32>.size, index: 6)
        encoder.setBytes(&paramK, length: MemoryLayout<UInt32>.size, index: 7)

        // Dispatch: one threadgroup per query
        let threadgroupSize = MTLSize(width: Self.fusedThreadsPerThreadgroup, height: 1, depth: 1)
        let threadgroups = MTLSize(width: Int(parameters.numQueries), height: 1, depth: 1)

        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadgroupSize)

        return Metal4EncodingResult(
            pipelineName: "fused_l2_topk",
            threadgroups: threadgroups,
            threadsPerThreadgroup: threadgroupSize
        )
    }

    // MARK: - Execute API

    /// Execute fused L2 + Top-K as standalone operation.
    ///
    /// The kernel route is the one `route(for:config:)` returns for the same arguments, and the result's
    /// `route` reports it. Every route returns the exact `k` nearest rows under the library's ordering
    /// (`FusedL2TopKRouteMatrixTests.testExactFixturesMatchTheCPUReferenceOnEveryRoute`):
    /// - dimension ≤ 768 and `k` ≤ 8: the fused single-pass kernel, with no distance matrix
    /// - otherwise, `k` ≤ 32: two passes with warp selection
    /// - otherwise: two passes with standard selection
    /// - for any shape the fused kernel does not serve, a chunked route instead when the distance matrix
    ///   would exceed `config.maxDistanceMatrixBytes`
    ///
    /// The fused kernel and the two-pass distance kernel sum the squared differences in different orders,
    /// so the same pair can get two Float32 distances that differ in their last bits depending on the
    /// route. Each is within `(dimension + 2) × 2^-24`, relative, of the true value as long as nothing
    /// overflows or underflows on the way
    /// (`FusedL2TopKRouteMatrixTests.testRandomInputsMatchADoubleReferenceWithinTheSummationBound`, with
    /// coordinates drawn from −1...1). That condition matters: two rows that differ by 1e-20 in one
    /// coordinate are at a true squared distance of 1e-40, which Float32 arithmetic on the GPU flushes
    /// to 0.
    ///
    /// - Parameters:
    ///   - queries: Query vectors buffer
    ///   - dataset: Dataset vectors buffer
    ///   - parameters: Kernel parameters
    ///   - config: Operation configuration
    /// - Returns: Fused result with indices and optional distances
    public func execute(
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        parameters: FusedL2TopKParameters,
        config: Metal4FusedL2Config = .default
    ) async throws -> Metal4FusedL2TopKResult {
        let numQueries = Int(parameters.numQueries)
        let numDataset = Int(parameters.numDataset)
        let dimension = Int(parameters.dimension)
        let k = Int(parameters.k)

        switch Self.route(for: parameters, config: config) {
        case .fused:
            return try await executeFusedDirect(
                queries: queries,
                dataset: dataset,
                parameters: parameters,
                config: config
            )

        case .chunkedGPUMerge, .chunkedCPUMerge:
            return try await executeChunkedTwoPass(
                queries: queries,
                dataset: dataset,
                numQueries: numQueries,
                numDataset: numDataset,
                dimension: dimension,
                k: k,
                maxDistanceMatrixBytes: config.maxDistanceMatrixBytes,
                config: config
            )

        case .twoPassWarpSelection:
            return try await executeTwoPass(
                queries: queries,
                dataset: dataset,
                numQueries: numQueries,
                numDataset: numDataset,
                dimension: dimension,
                k: k,
                selection: .warp,
                config: config
            )

        case .twoPassStandardSelection:
            return try await executeTwoPass(
                queries: queries,
                dataset: dataset,
                numQueries: numQueries,
                numDataset: numDataset,
                dimension: dimension,
                k: k,
                selection: .standard,
                config: config
            )
        }
    }

    // MARK: - High-Level API

    /// Find k nearest neighbors using fused L2 distance computation.
    ///
    /// - Parameters:
    ///   - queries: Query vectors as 2D Float array
    ///   - dataset: Dataset vectors as 2D Float array
    ///   - k: Number of nearest neighbors to find
    ///   - includeDistances: Whether to include distance values
    /// - Returns: Array of (index, distance) pairs for each query
    public func findNearestNeighbors(
        queries: [[Float]],
        dataset: [[Float]],
        k: Int,
        includeDistances: Bool = true
    ) async throws -> [[(index: Int, distance: Float)]] {
        guard !queries.isEmpty, !dataset.isEmpty else {
            throw VectorError.invalidInput("Empty input arrays")
        }

        let dimension = queries[0].count
        guard queries.allSatisfy({ $0.count == dimension }),
              dataset.allSatisfy({ $0.count == dimension }) else {
            throw VectorError.invalidInput("Dimension mismatch in input vectors")
        }

        let device = context.device.rawDevice
        let flatQueries = queries.flatMap { $0 }
        let flatDataset = dataset.flatMap { $0 }

        guard let queryBuffer = device.makeBuffer(
            bytes: flatQueries,
            length: flatQueries.count * MemoryLayout<Float>.size,
            options: .storageModeShared
        ) else {
            throw VectorError.bufferAllocationFailed(size: flatQueries.count * MemoryLayout<Float>.size)
        }
        queryBuffer.label = "FusedL2TopK.queries"

        guard let datasetBuffer = device.makeBuffer(
            bytes: flatDataset,
            length: flatDataset.count * MemoryLayout<Float>.size,
            options: .storageModeShared
        ) else {
            throw VectorError.bufferAllocationFailed(size: flatDataset.count * MemoryLayout<Float>.size)
        }
        datasetBuffer.label = "FusedL2TopK.dataset"

        let parameters = try FusedL2TopKParameters(
            numQueries: queries.count,
            numDataset: dataset.count,
            dimension: dimension,
            k: k
        )

        let result = try await execute(
            queries: queryBuffer,
            dataset: datasetBuffer,
            parameters: parameters,
            config: Metal4FusedL2Config(includeDistances: includeDistances)
        )

        return result.allResults()
    }

    /// Find nearest neighbors using VectorCore types.
    public func findNearestNeighbors<V: VectorProtocol>(
        queries: [V],
        dataset: [V],
        k: Int
    ) async throws -> [[(index: Int, distance: Float)]] where V.Scalar == Float {
        guard !queries.isEmpty, !dataset.isEmpty else {
            throw VectorError.invalidInput("Empty input vectors")
        }

        let dimension = queries[0].count
        guard queries.allSatisfy({ $0.count == dimension }),
              dataset.allSatisfy({ $0.count == dimension }) else {
            throw VectorError.invalidInput("Dimension mismatch in input vectors")
        }

        let device = context.device.rawDevice

        let queryBuffer = try createBuffer(from: queries, device: device, label: "FusedL2TopK.queries")
        let datasetBuffer = try createBuffer(from: dataset, device: device, label: "FusedL2TopK.dataset")

        let parameters = try FusedL2TopKParameters(
            numQueries: queries.count,
            numDataset: dataset.count,
            dimension: dimension,
            k: k
        )

        let result = try await execute(
            queries: queryBuffer,
            dataset: datasetBuffer,
            parameters: parameters
        )

        return result.allResults()
    }

    // MARK: - Chunked Processing

    /// Process large dataset in chunks for datasets exceeding GPU memory.
    ///
    /// `chunkSize` rows become a distance-matrix limit of `queryCount × chunkSize × 4` bytes, and the call
    /// goes through `execute` with that limit, so the route is still the router's: a shape the fused
    /// kernel serves stays fused, and anything else is chunked with the GPU merge when its distance matrix
    /// is larger than the limit. The result's `route` says which
    /// (`FusedL2TopKRoutePolicyTests.testChunkedEntryFollowsTheRouterAndMatchesTheReference`).
    ///
    /// - Parameters:
    ///   - queries: Query vectors buffer
    ///   - dataset: Dataset vectors buffer
    ///   - queryCount: Number of query vectors
    ///   - datasetCount: Total number of dataset vectors
    ///   - dimension: Vector dimension
    ///   - k: Number of nearest neighbors
    ///   - chunkSize: Vectors to process per chunk. A value so large that the byte limit overflows `Int`
    ///     means no limit.
    /// - Returns: Final top-k results
    /// - Throws: `VectorError.invalidInput` when `chunkSize` is below 1; `IndexError.invalidInput` for a
    ///   shape `FusedL2TopKParameters` refuses.
    public func chunkedFindNearestNeighbors(
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        queryCount: Int,
        datasetCount: Int,
        dimension: Int,
        k: Int,
        chunkSize: Int = 100_000
    ) async throws -> Metal4FusedL2TopKResult {
        // A chunk of no rows used to become a 1-byte limit: one command buffer per dataset row, no error.
        guard chunkSize >= 1 else {
            throw VectorError.invalidInput("chunkSize must be at least 1 row, got \(chunkSize)")
        }
        let params = try FusedL2TopKParameters(
            numQueries: queryCount,
            numDataset: datasetCount,
            dimension: dimension,
            k: k
        )

        // Convert chunkSize into a byte limit for the distance matrix:
        // distanceBytesPerChunk = Q * chunkSize * sizeof(Float). The product used to be unchecked and
        // trapped for a large chunkSize; one that overflows is no limit.
        let maxBytes = Self.distanceMatrixBytes(numQueries: queryCount, numDataset: chunkSize) ?? Int.max

        return try await execute(
            queries: queries,
            dataset: dataset,
            parameters: params,
            config: Metal4FusedL2Config(
                includeDistances: true,
                maxDistanceMatrixBytes: maxBytes,
                enableChunkedFallback: true
            )
        )
    }

    // MARK: - Strategy Implementations

    private func executeFusedDirect(
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        parameters: FusedL2TopKParameters,
        config: Metal4FusedL2Config
    ) async throws -> Metal4FusedL2TopKResult {
        let device = context.device.rawDevice
        let numQueries = Int(parameters.numQueries)
        let k = Int(parameters.k)

        // Allocate outputs
        let indicesSize = numQueries * k * MemoryLayout<UInt32>.size
        guard let indicesBuffer = device.makeBuffer(length: indicesSize, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: indicesSize)
        }
        indicesBuffer.label = "FusedL2TopK.indices"

        // The fused shader declares a distances buffer, so one is always bound, whether or not the
        // caller wants distances back: an unbound declared buffer aborts under Metal API validation
        // (FusedL2TopKRoutePolicyTests.testFusedRouteWithoutDistancesBindsDistances, run under
        // MTL_DEBUG_LAYER=1). It is full size, numQueries × k, so the shader cannot write past it, and
        // this function holds it until the GPU work has finished.
        let distancesSize = numQueries * k * MemoryLayout<Float>.size
        guard let distancesBuffer = device.makeBuffer(length: distancesSize, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: distancesSize)
        }
        distancesBuffer.label = "FusedL2TopK.distances"

        try await context.executeAndWait { [self] _, encoder in
            try self.encode(
                into: encoder,
                queries: queries,
                dataset: dataset,
                outputIndices: indicesBuffer,
                outputDistances: distancesBuffer,
                parameters: parameters
            )
        }

        return Metal4FusedL2TopKResult(
            indices: indicesBuffer,
            distances: config.includeDistances ? distancesBuffer : nil,
            numQueries: numQueries,
            k: k,
            route: .fused
        )
    }

    private enum TwoPassSelectionKind {
        case warp
        case standard
    }

    private func executeTwoPass(
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        numQueries: Int,
        numDataset: Int,
        dimension: Int,
        k: Int,
        selection: TwoPassSelectionKind,
        config: Metal4FusedL2Config
    ) async throws -> Metal4FusedL2TopKResult {
        let device = context.device.rawDevice
        // `k` is served as asked. `FusedL2TopKParameters.init` has already refused a `k` above `maxK`;
        // clamping it here would return fewer neighbours as if they were the answer
        // (CapabilitySourceScanTests.testNoRequestIsClampedToACapabilityConstant).

        // The full distance matrix is the one allocation here that grows with numQueries × numDataset.
        // Refuse a size that overflows Int, or that no buffer on this device can hold, before allocating
        // or encoding anything. The multiplication used to trap
        // (FusedL2TopKRoutePolicyTests.testUnchunkedRouteThrowsWhenTheDistanceMatrixSizeOverflows).
        // An over-length request is two different things. Without Metal API validation it returns nil,
        // which the allocation below already turned into this same error. With validation on it aborts
        // the process ("newBufferWith*:length … must not exceed …"), and it is the device-limit half of
        // this guard that prevents that
        // (FusedL2TopKRoutePolicyTests.testUnchunkedRouteThrowsWhenTheDistanceMatrixExceedsTheDeviceBufferLimit,
        // which for that reason can only fail under MTL_DEBUG_LAYER=1).
        // The other allocations in this file are not guarded this way yet: a shape or a guardrail large
        // enough to ask for an over-length result or chunk buffer still aborts under validation.
        guard let distancesSize = Self.distanceMatrixBytes(numQueries: numQueries, numDataset: numDataset),
              distancesSize <= device.maxBufferLength else {
            throw VectorError.bufferAllocationFailed(
                size: Self.distanceMatrixBytes(numQueries: numQueries, numDataset: numDataset) ?? Int.max)
        }
        guard let distanceMatrix = device.makeBuffer(length: distancesSize, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: distancesSize)
        }
        distanceMatrix.label = "FusedL2TopK.fallback.distances"

        // Allocate top-k outputs
        let outIndicesSize = numQueries * k * MemoryLayout<UInt32>.size
        let outValuesSize = numQueries * k * MemoryLayout<Float>.size
        guard let outIndices = device.makeBuffer(length: outIndicesSize, options: .storageModeShared),
              let outValues = device.makeBuffer(length: outValuesSize, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: outIndicesSize + outValuesSize)
        }
        outIndices.label = "FusedL2TopK.fallback.indices"
        outValues.label = "FusedL2TopK.fallback.values"

        try await context.executeAndWait { [self] _, encoder in
            // 1) Distance matrix
            self.encodeAllPairsL2(
                into: encoder,
                queries: queries,
                database: dataset,
                distances: distanceMatrix,
                numQueries: numQueries,
                numDatabase: numDataset,
                dimension: dimension
            )

            // 2) Barrier before selection
            encoder.memoryBarrier(scope: .buffers)

            // 3) Select top-k per query
            switch selection {
            case .warp:
                // `encodeWarp` by name, here and in the chunked route. The auto-routing `encode` would
                // pick batch_select_k_nearest_* for k above 32; this kernel sends those k to
                // TopKSelectionKernel instead, so none of its routes dispatches that pair
                // (CapabilitySourceScanTests.testFusedKernelSelectsThroughEncodeWarpOnly).
                self.warpSelectionKernel.encodeWarp(
                    into: encoder,
                    distances: distanceMatrix,
                    outputIndices: outIndices,
                    outputValues: outValues,
                    queryCount: numQueries,
                    candidateCount: numDataset,
                    k: k,
                    mode: .ascending
                )
            case .standard:
                let topKParams = TopKParameters(
                    batchSize: numQueries,
                    numElements: numDataset,
                    k: k,
                    mode: .minimum,
                    sorted: true
                )
                self.topKSelectionKernel.encode(
                    into: encoder,
                    input: distanceMatrix,
                    outputValues: outValues,
                    outputIndices: outIndices,
                    parameters: topKParams
                )
            }
        }

        return Metal4FusedL2TopKResult(
            indices: outIndices,
            distances: config.includeDistances ? outValues : nil,
            numQueries: numQueries,
            k: k,
            route: selection == .warp ? .twoPassWarpSelection : .twoPassStandardSelection
        )
    }

    private struct TopKPair {
        var index: UInt32
        var distance: Float
    }

    private func executeChunkedTwoPass(
        queries: any MTLBuffer,
        dataset: any MTLBuffer,
        numQueries: Int,
        numDataset: Int,
        dimension: Int,
        k: Int,
        maxDistanceMatrixBytes: Int,
        config: Metal4FusedL2Config
    ) async throws -> Metal4FusedL2TopKResult {
        let device = context.device.rawDevice

        // Compute chunk size from guardrail: Q * chunkSize * sizeof(Float) <= maxDistanceMatrixBytes
        let bytesPerCandidate = max(1, numQueries * MemoryLayout<Float>.size)
        let maxCandidatesPerChunk = max(1, maxDistanceMatrixBytes / bytesPerCandidate)
        let chunkSize = min(numDataset, maxCandidatesPerChunk)

        let selectionKind: TwoPassSelectionKind = (k <= Metal4WarpSelectionConfig.maxWarpK) ? .warp : .standard
        let sentinel: UInt32 = 0xFFFF_FFFF

        // =====================================================================
        // GPU Merge Path: Maintain running top-k on GPU, merge without CPU readback
        // =====================================================================
        if config.preferGPUMergeInChunkedFallback {
            let mergeKernel = self.topKMergeKernel
            let runningIdxBytes = numQueries * k * MemoryLayout<UInt32>.size
            let runningDistBytes = numQueries * k * MemoryLayout<Float>.size

            guard let indicesA = device.makeBuffer(length: runningIdxBytes, options: .storageModeShared),
                  let distancesA = device.makeBuffer(length: runningDistBytes, options: .storageModeShared),
                  let indicesB = device.makeBuffer(length: runningIdxBytes, options: .storageModeShared),
                  let distancesB = device.makeBuffer(length: runningDistBytes, options: .storageModeShared) else {
                throw VectorError.bufferAllocationFailed(size: runningIdxBytes + runningDistBytes)
            }
            indicesA.label = "FusedL2TopK.chunked.running.indices[A]"
            distancesA.label = "FusedL2TopK.chunked.running.distances[A]"
            indicesB.label = "FusedL2TopK.chunked.running.indices[B]"
            distancesB.label = "FusedL2TopK.chunked.running.distances[B]"

            // Initialize running buffers to sentinel/+infinity so the first merge works
            let initCount = numQueries * k
            let initIdxA = indicesA.contents().bindMemory(to: UInt32.self, capacity: initCount)
            let initDistA = distancesA.contents().bindMemory(to: Float.self, capacity: initCount)
            let initIdxB = indicesB.contents().bindMemory(to: UInt32.self, capacity: initCount)
            let initDistB = distancesB.contents().bindMemory(to: Float.self, capacity: initCount)
            for i in 0..<initCount {
                initIdxA[i] = sentinel
                initDistA[i] = .infinity
                initIdxB[i] = sentinel
                initDistB[i] = .infinity
            }

            var runningIndices: any MTLBuffer = indicesA
            var runningDistances: any MTLBuffer = distancesA
            var scratchIndices: any MTLBuffer = indicesB
            var scratchDistances: any MTLBuffer = distancesB

            var chunkStart = 0
            while chunkStart < numDataset {
                let thisChunkSize = min(chunkSize, numDataset - chunkStart)
                let chunkK = min(k, thisChunkSize)

                // Per-chunk distance matrix
                let distanceBytes = numQueries * thisChunkSize * MemoryLayout<Float>.size
                guard let distanceMatrix = device.makeBuffer(length: distanceBytes, options: .storageModeShared) else {
                    throw VectorError.bufferAllocationFailed(size: distanceBytes)
                }
                distanceMatrix.label = "FusedL2TopK.chunked.distances[\(chunkStart)..<\(chunkStart + thisChunkSize)]"

                // Per-chunk top-k outputs (chunk-local indices)
                let outIndicesBytes = numQueries * chunkK * MemoryLayout<UInt32>.size
                let outValuesBytes = numQueries * chunkK * MemoryLayout<Float>.size
                guard let chunkIndices = device.makeBuffer(length: outIndicesBytes, options: .storageModeShared),
                      let chunkValues = device.makeBuffer(length: outValuesBytes, options: .storageModeShared) else {
                    throw VectorError.bufferAllocationFailed(size: outIndicesBytes + outValuesBytes)
                }
                chunkIndices.label = "FusedL2TopK.chunked.chunkIndices"
                chunkValues.label = "FusedL2TopK.chunked.chunkValues"

                let databaseOffsetBytes = chunkStart * dimension * MemoryLayout<Float>.size
                let mergeParams = TopKMergeParameters(
                    numQueries: numQueries,
                    k: k,
                    chunkK: chunkK,
                    chunkBase: chunkStart
                )

                // Capture current buffer references for the closure (they'll be swapped after)
                let currentRunningIndices = runningIndices
                let currentRunningDistances = runningDistances
                let currentScratchIndices = scratchIndices
                let currentScratchDistances = scratchDistances

                try await context.executeAndWait { [self] _, encoder in
                    // 1) Distances for this chunk (database offset avoids copy)
                    self.encodeAllPairsL2(
                        into: encoder,
                        queries: queries,
                        database: dataset,
                        databaseOffset: databaseOffsetBytes,
                        distances: distanceMatrix,
                        numQueries: numQueries,
                        numDatabase: thisChunkSize,
                        dimension: dimension
                    )

                    encoder.memoryBarrier(scope: .buffers)

                    // 2) Top-k within this chunk
                    switch selectionKind {
                    case .warp:
                        self.warpSelectionKernel.encodeWarp(
                            into: encoder,
                            distances: distanceMatrix,
                            outputIndices: chunkIndices,
                            outputValues: chunkValues,
                            queryCount: numQueries,
                            candidateCount: thisChunkSize,
                            k: chunkK,
                            mode: .ascending
                        )
                    case .standard:
                        let topKParams = TopKParameters(
                            batchSize: numQueries,
                            numElements: thisChunkSize,
                            k: chunkK,
                            mode: .minimum,
                            sorted: true
                        )
                        self.topKSelectionKernel.encode(
                            into: encoder,
                            input: distanceMatrix,
                            outputValues: chunkValues,
                            outputIndices: chunkIndices,
                            parameters: topKParams
                        )
                    }

                    encoder.memoryBarrier(scope: .buffers)

                    // 3) Merge running top-k with this chunk's top-k (GPU)
                    mergeKernel.encode(
                        into: encoder,
                        runningIndices: currentRunningIndices,
                        runningDistances: currentRunningDistances,
                        chunkIndices: chunkIndices,
                        chunkDistances: chunkValues,
                        outputIndices: currentScratchIndices,
                        outputDistances: currentScratchDistances,
                        parameters: mergeParams
                    )
                }

                // Swap running and scratch for the next iteration
                swap(&runningIndices, &scratchIndices)
                swap(&runningDistances, &scratchDistances)

                chunkStart += thisChunkSize
            }

            return Metal4FusedL2TopKResult(
                indices: runningIndices,
                distances: config.includeDistances ? runningDistances : nil,
                numQueries: numQueries,
                k: k,
                route: .chunkedGPUMerge
            )
        }

        // =====================================================================
        // CPU Merge Path: taken only when the configuration switches the GPU merge off
        // =====================================================================

        // CPU-side running top-k per query (k ≤ 128)
        var best: [[TopKPair]] = Array(repeating: [], count: numQueries)
        for q in 0..<numQueries {
            best[q].reserveCapacity(k)
        }

        var chunkStart = 0
        while chunkStart < numDataset {
            let thisChunkSize = min(chunkSize, numDataset - chunkStart)
            let chunkK = min(k, thisChunkSize)

            // Per-chunk distance matrix
            let distanceBytes = numQueries * thisChunkSize * MemoryLayout<Float>.size
            guard let distanceMatrix = device.makeBuffer(length: distanceBytes, options: .storageModeShared) else {
                throw VectorError.bufferAllocationFailed(size: distanceBytes)
            }
            distanceMatrix.label = "FusedL2TopK.chunked.distances[\(chunkStart)..<\(chunkStart + thisChunkSize)]"

            // Per-chunk top-k outputs
            let outIndicesBytes = numQueries * chunkK * MemoryLayout<UInt32>.size
            let outValuesBytes = numQueries * chunkK * MemoryLayout<Float>.size
            guard let outIndices = device.makeBuffer(length: outIndicesBytes, options: .storageModeShared),
                  let outValues = device.makeBuffer(length: outValuesBytes, options: .storageModeShared) else {
                throw VectorError.bufferAllocationFailed(size: outIndicesBytes + outValuesBytes)
            }
            outIndices.label = "FusedL2TopK.chunked.indices"
            outValues.label = "FusedL2TopK.chunked.values"

            let databaseOffsetBytes = chunkStart * dimension * MemoryLayout<Float>.size

            try await context.executeAndWait { [self] _, encoder in
                // 1) Distance matrix for this chunk (database offset avoids copy)
                self.encodeAllPairsL2(
                    into: encoder,
                    queries: queries,
                    database: dataset,
                    databaseOffset: databaseOffsetBytes,
                    distances: distanceMatrix,
                    numQueries: numQueries,
                    numDatabase: thisChunkSize,
                    dimension: dimension
                )

                encoder.memoryBarrier(scope: .buffers)

                // 2) Top-k within this chunk
                switch selectionKind {
                case .warp:
                    self.warpSelectionKernel.encodeWarp(
                        into: encoder,
                        distances: distanceMatrix,
                        outputIndices: outIndices,
                        outputValues: outValues,
                        queryCount: numQueries,
                        candidateCount: thisChunkSize,
                        k: chunkK,
                        mode: .ascending
                    )
                case .standard:
                    let topKParams = TopKParameters(
                        batchSize: numQueries,
                        numElements: thisChunkSize,
                        k: chunkK,
                        mode: .minimum,
                        sorted: true
                    )
                    self.topKSelectionKernel.encode(
                        into: encoder,
                        input: distanceMatrix,
                        outputValues: outValues,
                        outputIndices: outIndices,
                        parameters: topKParams
                    )
                }
            }

            // CPU merge: best-so-far (≤ k) with chunk top-k (≤ k)
            let idxPtr = outIndices.contents().bindMemory(to: UInt32.self, capacity: numQueries * chunkK)
            let valPtr = outValues.contents().bindMemory(to: Float.self, capacity: numQueries * chunkK)
            let chunkBase = UInt32(chunkStart)

            for q in 0..<numQueries {
                var merged = best[q]
                merged.reserveCapacity(merged.count + chunkK)

                let rowOffset = q * chunkK
                for i in 0..<chunkK {
                    let localIdx = idxPtr[rowOffset + i]
                    if localIdx == sentinel { continue }
                    let globalIdx = localIdx &+ chunkBase
                    merged.append(TopKPair(index: globalIdx, distance: valPtr[rowOffset + i]))
                }

                // Sort and truncate to k
                // Match the GPU merge and VectorCore 0.3.3 contract; covered by
                // TopKNaNPolicyTests.testChunkedPublicAPIKeepsCPUAndGPUMergeInAgreement.
                merged.sort {
                    let aNaN = $0.distance.isNaN
                    let bNaN = $1.distance.isNaN
                    if aNaN != bNaN { return !aNaN }
                    if !aNaN && $0.distance != $1.distance { return $0.distance < $1.distance }
                    return $0.index < $1.index
                }
                if merged.count > k {
                    merged.removeLast(merged.count - k)
                }
                best[q] = merged
            }

            chunkStart += thisChunkSize
        }

        // Materialize final outputs
        let finalIndicesBytes = numQueries * k * MemoryLayout<UInt32>.size
        guard let finalIndices = device.makeBuffer(length: finalIndicesBytes, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: finalIndicesBytes)
        }
        finalIndices.label = "FusedL2TopK.chunked.final.indices"

        let finalDistances: (any MTLBuffer)?
        if config.includeDistances {
            let finalDistancesBytes = numQueries * k * MemoryLayout<Float>.size
            guard let buf = device.makeBuffer(length: finalDistancesBytes, options: .storageModeShared) else {
                throw VectorError.bufferAllocationFailed(size: finalDistancesBytes)
            }
            buf.label = "FusedL2TopK.chunked.final.distances"
            finalDistances = buf
        } else {
            finalDistances = nil
        }

        let outIdx = finalIndices.contents().bindMemory(to: UInt32.self, capacity: numQueries * k)
        let outDist = finalDistances?.contents().bindMemory(to: Float.self, capacity: numQueries * k)

        for q in 0..<numQueries {
            let rowBase = q * k
            let row = best[q]
            for i in 0..<k {
                if i < row.count {
                    outIdx[rowBase + i] = row[i].index
                    if let outDist {
                        outDist[rowBase + i] = row[i].distance
                    }
                } else {
                    outIdx[rowBase + i] = sentinel
                    if let outDist {
                        outDist[rowBase + i] = .infinity
                    }
                }
            }
        }

        return Metal4FusedL2TopKResult(
            indices: finalIndices,
            distances: finalDistances,
            numQueries: numQueries,
            k: k,
            route: .chunkedCPUMerge
        )
    }

    // MARK: - Private Helpers

    /// Encode all-pairs L2 distance computation using the legacy shader.
    ///
    /// This is used by the two-pass and chunked routes, which serve whatever the fused route cannot. The shader
    /// computes squared L2 distances for every (query, database) pair and writes
    /// a full `[numQueries x numDatabase]` distance matrix.
    ///
    /// - Parameters:
    ///   - encoder: Active compute command encoder.
    ///   - queries: Query vectors buffer `[numQueries x dimension]`.
    ///   - queryOffset: Byte offset into the queries buffer.
    ///   - database: Database vectors buffer `[numDatabase x dimension]`.
    ///   - databaseOffset: Byte offset into the database buffer.
    ///   - distances: Output distance matrix buffer.
    ///   - distancesOffset: Byte offset into the distances buffer.
    ///   - numQueries: Number of query vectors.
    ///   - numDatabase: Number of database vectors.
    ///   - dimension: Vector dimension.
    private func encodeAllPairsL2(
        into encoder: any MTLComputeCommandEncoder,
        queries: any MTLBuffer,
        queryOffset: Int = 0,
        database: any MTLBuffer,
        databaseOffset: Int = 0,
        distances: any MTLBuffer,
        distancesOffset: Int = 0,
        numQueries: Int,
        numDatabase: Int,
        dimension: Int
    ) {
        encoder.setComputePipelineState(allPairsL2Pipeline)
        encoder.setBuffer(queries, offset: queryOffset, index: 0)
        encoder.setBuffer(database, offset: databaseOffset, index: 1)
        encoder.setBuffer(distances, offset: distancesOffset, index: 2)

        var params = AllPairsL2Params(
            numQueries: UInt32(numQueries),
            numDatabase: UInt32(numDatabase),
            dimension: UInt32(dimension),
            strideQuery: UInt32(dimension),
            strideDatabase: UInt32(dimension),
            strideOutput: UInt32(numDatabase),
            computeSqrt: 0 // squared L2 for fused kernel consistency
        )
        encoder.setBytes(&params, length: MemoryLayout<AllPairsL2Params>.size, index: 3)

        // 2D dispatch: one thread per (query, database) pair.
        // The shader uses tid.x = queryIdx, tid.y = dbIdx with bounds checking.
        let w = allPairsL2Pipeline.threadExecutionWidth
        let maxThreads = allPairsL2Pipeline.maxTotalThreadsPerThreadgroup
        let threadsPerTG = MTLSizeMake(min(w, numQueries), min(maxThreads / w, numDatabase), 1)
        let threadgroups = MTLSizeMake(
            (numQueries + threadsPerTG.width - 1) / threadsPerTG.width,
            (numDatabase + threadsPerTG.height - 1) / threadsPerTG.height,
            1
        )
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerTG)
    }

    private func createBuffer<V: VectorProtocol>(
        from vectors: [V],
        device: any MTLDevice,
        label: String
    ) throws -> any MTLBuffer where V.Scalar == Float {
        let dimension = vectors[0].count
        let totalCount = vectors.count * dimension
        let byteSize = totalCount * MemoryLayout<Float>.size

        guard let buffer = device.makeBuffer(length: byteSize, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: byteSize)
        }
        buffer.label = label

        let destination = buffer.contents().bindMemory(to: Float.self, capacity: totalCount)
        for (i, vector) in vectors.enumerated() {
            let offset = i * dimension
            vector.withUnsafeBufferPointer { srcPtr in
                guard let srcBase = srcPtr.baseAddress else { return }
                destination.advanced(by: offset).update(from: srcBase, count: min(srcPtr.count, dimension))
            }
        }

        return buffer
    }
}
