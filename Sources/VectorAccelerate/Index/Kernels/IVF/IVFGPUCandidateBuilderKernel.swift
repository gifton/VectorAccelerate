//
//  IVFGPUCandidateBuilderKernel.swift
//  VectorAccelerate
//
//  Metal 4 kernel for GPU-native IVF candidate list construction.
//
//  This kernel eliminates the CPU bottleneck in IVF search by building
//  candidate lists entirely on GPU. It replaces the CPU loop that previously
//  gathered candidate indices from selected IVF lists.
//
//  The kernel supports two modes:
//  1. Three-pass: count → prefix sum → build (deterministic ordering)
//  2. Fused: bounded atomic segments, reordered to CSR before return
//

import Foundation
@preconcurrency import Metal
import VectorCore

// MARK: - Parameters

/// Parameters for IVF candidate counting kernel.
public struct IVFCandidateCountParameters: Sendable {
    public let numQueries: UInt32
    public let nprobe: UInt32
    public let numLists: UInt32
    private let padding: UInt32 = 0

    public init(numQueries: Int, nprobe: Int, numLists: Int) {
        self.numQueries = UInt32(numQueries)
        self.nprobe = UInt32(nprobe)
        self.numLists = UInt32(numLists)
    }
}

/// Parameters for IVF candidate build kernel.
public struct IVFCandidateBuildParameters: Sendable {
    public let numQueries: UInt32
    public let nprobe: UInt32
    public let numLists: UInt32
    public let totalCandidates: UInt32

    public init(numQueries: Int, nprobe: Int, numLists: Int, totalCandidates: Int) {
        self.numQueries = UInt32(numQueries)
        self.nprobe = UInt32(nprobe)
        self.numLists = UInt32(numLists)
        self.totalCandidates = UInt32(totalCandidates)
    }
}

/// Parameters for prefix sum kernel.
public struct PrefixSumParameters: Sendable {
    public let numElements: UInt32
    private let padding: (UInt32, UInt32, UInt32) = (0, 0, 0)

    public init(numElements: Int) {
        self.numElements = UInt32(numElements)
    }
}

// MARK: - Result

/// Result from GPU candidate builder.
public struct IVFGPUCandidateResult: Sendable {
    public let indicesToken: BufferToken?
    public let queryIdsToken: BufferToken?
    public let offsetsToken: BufferToken?
    
    /// IVF entry indices [totalCandidates]
    public var candidateIVFIndices: any MTLBuffer {
        if let token = indicesToken { return token.buffer }
        return rawIndices!
    }
    private let rawIndices: (any MTLBuffer)?

    /// Query ID for each candidate [totalCandidates]
    public var candidateQueryIds: any MTLBuffer {
        if let token = queryIdsToken { return token.buffer }
        return rawQueryIds!
    }
    private let rawQueryIds: (any MTLBuffer)?

    /// Per-query offsets [numQueries + 1] (CSR format)
    public var candidateOffsets: any MTLBuffer {
        if let token = offsetsToken { return token.buffer }
        return rawOffsets!
    }
    private let rawOffsets: (any MTLBuffer)?

    /// Total number of candidates
    public let totalCandidates: Int

    /// Number of queries
    public let numQueries: Int
    
    public init(indicesToken: BufferToken, queryIdsToken: BufferToken, offsetsToken: BufferToken, totalCandidates: Int, numQueries: Int) {
        self.indicesToken = indicesToken
        self.queryIdsToken = queryIdsToken
        self.offsetsToken = offsetsToken
        self.rawIndices = nil
        self.rawQueryIds = nil
        self.rawOffsets = nil
        self.totalCandidates = totalCandidates
        self.numQueries = numQueries
    }

    public init(candidateIVFIndices: any MTLBuffer, candidateQueryIds: any MTLBuffer, candidateOffsets: any MTLBuffer, totalCandidates: Int, numQueries: Int) {
        self.indicesToken = nil
        self.queryIdsToken = nil
        self.offsetsToken = nil
        self.rawIndices = candidateIVFIndices
        self.rawQueryIds = candidateQueryIds
        self.rawOffsets = candidateOffsets
        self.totalCandidates = totalCandidates
        self.numQueries = numQueries
    }

    /// Get offset range for a specific query.
    public func offsetRange(for queryIndex: Int) -> Range<Int> {
        guard queryIndex >= 0 && queryIndex < numQueries else {
            return 0..<0  // Return empty range for invalid query index
        }
        let ptr = candidateOffsets.contents().bindMemory(to: UInt32.self, capacity: numQueries + 1)
        let start = Int(ptr[queryIndex])
        let end = Int(ptr[queryIndex + 1])
        // Ensure valid range (end >= start)
        guard end >= start else {
            return start..<start  // Return empty range if data is corrupted
        }
        return start..<end
    }
}

// MARK: - Kernel

/// Metal 4 kernel for GPU-native IVF candidate list construction.
///
/// Builds candidate lists entirely on GPU, eliminating the CPU bottleneck
/// in IVF search. Takes coarse quantization results and IVF list structure
/// as input, produces flat candidate indices with per-query offsets.
///
/// ## Usage
/// ```swift
/// let kernel = try await IVFGPUCandidateBuilderKernel(context: context)
/// let result = try await kernel.buildCandidates(
///     nearestCentroids: coarseResult.listIndices,
///     listOffsets: structure.listOffsets,
///     numQueries: 100,
///     nprobe: 8,
///     numLists: 256
/// )
/// ```
public final class IVFGPUCandidateBuilderKernel: @unchecked Sendable, Metal4Kernel {

    // MARK: - Protocol Properties

    public let context: Metal4Context
    public let name: String = "IVFGPUCandidateBuilderKernel"

    // MARK: - Pipelines

    private let countPipeline: any MTLComputePipelineState
    private let buildPipeline: any MTLComputePipelineState
    private let prefixSumSequentialPipeline: any MTLComputePipelineState
    private let fusedPipeline: (any MTLComputePipelineState)?

    // MARK: - Configuration

    /// Maximum number of queries for fused kernel (uses atomics)
    private static let fusedMaxQueries: Int = 256

    /// Threshold to switch from sequential to parallel prefix sum
    private static let parallelPrefixSumThreshold: Int = 64

    // MARK: - Initialization

    public init(context: Metal4Context) async throws {
        self.context = context

        let library = try await context.shaderCompiler.getDefaultLibrary()

        guard let countFunc = library.makeFunction(name: "ivf_count_candidates") else {
            throw VectorError.shaderNotFound(
                name: "ivf_count_candidates. Ensure IVFCandidateBuilder.metal is compiled."
            )
        }

        guard let buildFunc = library.makeFunction(name: "ivf_build_candidates") else {
            throw VectorError.shaderNotFound(
                name: "ivf_build_candidates. Ensure IVFCandidateBuilder.metal is compiled."
            )
        }

        guard let prefixSumFunc = library.makeFunction(name: "ivf_prefix_sum_sequential") else {
            throw VectorError.shaderNotFound(
                name: "ivf_prefix_sum_sequential. Ensure IVFCandidateBuilder.metal is compiled."
            )
        }

        let device = context.device.rawDevice
        self.countPipeline = try await device.makeComputePipelineStateViaDescriptor(function: countFunc)
        self.buildPipeline = try await device.makeComputePipelineStateViaDescriptor(function: buildFunc)
        self.prefixSumSequentialPipeline = try await device.makeComputePipelineStateViaDescriptor(function: prefixSumFunc)

        // Fused kernel is optional (may not exist in all metallib versions)
        if let fusedFunc = library.makeFunction(name: "ivf_build_candidates_fused") {
            self.fusedPipeline = try? await device.makeComputePipelineStateViaDescriptor(function: fusedFunc)
        } else {
            self.fusedPipeline = nil
        }
    }

    public func warmUp() async throws {
        // Pipelines created in init
    }

    // The pool may select a bucket smaller than a large request. Exact outputs
    // and metadata must fail before any CPU/GPU write into that storage.
    private func candidateBuffer(size: Int) async throws -> BufferToken {
        guard size > 0, size <= context.device.rawDevice.maxBufferLength else {
            throw VectorError.bufferAllocationFailed(size: size)
        }
        let token = try await context.getBuffer(size: size)
        guard token.buffer.length >= size else {
            throw VectorError.bufferAllocationFailed(size: size)
        }
        return token
    }

    // MARK: - Build Candidates

    /// Build candidate lists from coarse quantization results.
    ///
    /// - Parameters:
    ///   - nearestCentroids: Buffer with nearest centroid indices [numQueries × nprobe]
    ///   - listOffsets: IVF list offsets in CSR format [numLists + 1]
    ///   - numQueries: Number of queries
    ///   - nprobe: Number of probes per query
    ///   - numLists: Total number of IVF lists (nlist)
    ///   - maxCandidatesPerQuery: Optional hint for pre-allocation
    /// - Returns: GPU candidate result with indices, query IDs, and offsets
    /// Probe-loop bound baked into all the builder kernels (`p < nprobe && p < 64`).
    public static let maxNprobe = 64

    public func buildCandidates(
        nearestCentroids: any MTLBuffer,
        listOffsets: any MTLBuffer,
        numQueries: Int,
        nprobe: Int,
        numLists: Int,
        maxCandidatesPerQuery: Int? = nil
    ) async throws -> IVFGPUCandidateResult {
        // VA3-011: every builder kernel bounds its probe loop with `p < nprobe && p < 64`
        // — probes >= 64 would be silently dropped and recall would silently degrade
        // (CapabilityCapPolicyTests.testIVFNprobeOverCapThrows).
        guard nprobe <= Self.maxNprobe else {
            throw VectorError.invalidInput(
                "nprobe \(nprobe) exceeds the IVF candidate builder kernel capability (max \(Self.maxNprobe)) — probes beyond the cap would be silently dropped")
        }

        guard numQueries >= 0, numQueries < Int(UInt32.max),
              nprobe >= 0, numLists >= 0, numLists < Int(UInt32.max),
              maxCandidatesPerQuery.map({ $0 >= 0 }) ?? true else {
            throw VectorError.invalidInput("IVF candidate counts and allocation hints must be nonnegative and representable")
        }
        guard nearestCentroids.length / 4 >= numQueries * nprobe,
              listOffsets.length / 4 >= numLists + 1 else {
            throw VectorError.invalidInput("IVF candidate input buffer is too small")
        }

        if numQueries == 0 || nprobe == 0 || numLists == 0 {
            let indices = try await candidateBuffer(size: 4)
            let ids = try await candidateBuffer(size: 4)
            let offsets = try await candidateBuffer(size: (numQueries + 1) * 4)
            offsets.buffer.contents().initializeMemory(as: UInt32.self, repeating: 0, count: numQueries + 1)
            return IVFGPUCandidateResult(indicesToken: indices, queryIdsToken: ids,
                offsetsToken: offsets, totalCandidates: 0, numQueries: numQueries)
        }

        // Small batches can use fused reservations followed by CSR ordering.
        if numQueries > 0, numQueries <= Self.fusedMaxQueries, let _ = fusedPipeline {
            return try await buildCandidatesFused(
                nearestCentroids: nearestCentroids,
                listOffsets: listOffsets,
                numQueries: numQueries,
                nprobe: nprobe,
                numLists: numLists,
                maxCandidatesPerQuery: maxCandidatesPerQuery
            )
        }

        // Use three-pass kernel for larger batches (deterministic ordering)
        return try await buildCandidatesThreePass(
            nearestCentroids: nearestCentroids,
            listOffsets: listOffsets,
            numQueries: numQueries,
            nprobe: nprobe,
            numLists: numLists
        )
    }

    // MARK: - Three-Pass Implementation

    private func buildCandidatesThreePass(
        nearestCentroids: any MTLBuffer,
        listOffsets: any MTLBuffer,
        numQueries: Int,
        nprobe: Int,
        numLists: Int
    ) async throws -> IVFGPUCandidateResult {
        // Step 1: Count candidates per query
        let countsBytes = max(numQueries, 1) * MemoryLayout<UInt32>.size
        let candidateCountsToken = try await candidateBuffer(size: countsBytes)
        let candidateCounts = candidateCountsToken.buffer
        candidateCounts.label = "IVFCandidateBuilder.counts"

        let countParams = IVFCandidateCountParameters(
            numQueries: numQueries,
            nprobe: nprobe,
            numLists: numLists
        )

        try await context.executeAndWait { [self] _, encoder in
            self.encodeCount(
                into: encoder,
                nearestCentroids: nearestCentroids,
                listOffsets: listOffsets,
                candidateCounts: candidateCounts,
                parameters: countParams
            )
        }

        // Step 2: Prefix sum to compute offsets
        let offsetsBytes = (numQueries + 1) * MemoryLayout<UInt32>.size
        let candidateOffsetsToken = try await candidateBuffer(size: offsetsBytes)
        let candidateOffsets = candidateOffsetsToken.buffer
        candidateOffsets.label = "IVFCandidateBuilder.offsets"

        let prefixParams = PrefixSumParameters(numElements: numQueries)

        try await context.executeAndWait { [self] _, encoder in
            self.encodePrefixSum(
                into: encoder,
                candidateCounts: candidateCounts,
                candidateOffsets: candidateOffsets,
                parameters: prefixParams
            )
        }

        // Read total candidates from offsets[numQueries]
        let offsetsPtr = candidateOffsets.contents().bindMemory(to: UInt32.self, capacity: numQueries + 1)
        let totalCandidates = Int(offsetsPtr[numQueries])
        guard totalCandidates < Int(UInt32.max),
              totalCandidates <= context.device.rawDevice.maxBufferLength / 4 else {
            throw VectorError.invalidInput("IVF candidate total exceeds the count or device buffer limit")
        }

        if totalCandidates == 0 {
            // No candidates - return empty result
            let emptyIndicesToken = try await candidateBuffer(size: 4)
            let emptyQueryIdsToken = try await candidateBuffer(size: 4)
            emptyIndicesToken.buffer.label = "IVFCandidateBuilder.indices.empty"
            emptyQueryIdsToken.buffer.label = "IVFCandidateBuilder.queryIds.empty"

            return IVFGPUCandidateResult(
                indicesToken: emptyIndicesToken,
                queryIdsToken: emptyQueryIdsToken,
                offsetsToken: candidateOffsetsToken,
                totalCandidates: 0,
                numQueries: numQueries
            )
        }

        // Step 3: Build candidate lists
        let indicesBytes = totalCandidates * MemoryLayout<UInt32>.size
        let queryIdsBytes = totalCandidates * MemoryLayout<UInt32>.size
        let candidateIVFIndicesToken = try await candidateBuffer(size: indicesBytes)
        let candidateQueryIdsToken = try await candidateBuffer(size: queryIdsBytes)
        let candidateIVFIndices = candidateIVFIndicesToken.buffer
        let candidateQueryIds = candidateQueryIdsToken.buffer
        candidateIVFIndices.label = "IVFCandidateBuilder.indices"
        candidateQueryIds.label = "IVFCandidateBuilder.queryIds"

        let buildParams = IVFCandidateBuildParameters(
            numQueries: numQueries,
            nprobe: nprobe,
            numLists: numLists,
            totalCandidates: totalCandidates
        )

        try await context.executeAndWait { [self] _, encoder in
            self.encodeBuild(
                into: encoder,
                nearestCentroids: nearestCentroids,
                listOffsets: listOffsets,
                candidateOffsets: candidateOffsets,
                candidateIVFIndices: candidateIVFIndices,
                candidateQueryIds: candidateQueryIds,
                parameters: buildParams
            )
        }

        return IVFGPUCandidateResult(
            indicesToken: candidateIVFIndicesToken,
            queryIdsToken: candidateQueryIdsToken,
            offsetsToken: candidateOffsetsToken,
            totalCandidates: totalCandidates,
            numQueries: numQueries
        )
    }

    // MARK: - Fused Implementation

    private func buildCandidatesFused(
        nearestCentroids: any MTLBuffer,
        listOffsets: any MTLBuffer,
        numQueries: Int,
        nprobe: Int,
        numLists: Int,
        maxCandidatesPerQuery: Int?
    ) async throws -> IVFGPUCandidateResult {
        guard let fusedPipeline = fusedPipeline else {
            return try await buildCandidatesThreePass(
                nearestCentroids: nearestCentroids,
                listOffsets: listOffsets,
                numQueries: numQueries,
                nprobe: nprobe,
                numLists: numLists
            )
        }

        // Estimate max candidates (conservative)
        // Read listOffsets to get average list size
        let offsetsPtr = listOffsets.contents().bindMemory(to: UInt32.self, capacity: numLists + 1)
        let totalIVFEntries = Int(offsetsPtr[numLists])
        let avgListSize = totalIVFEntries / max(1, numLists)
        let estimatedMax = maxCandidatesPerQuery ?? (nprobe * avgListSize * 2)
        let capacityLimit = min(Int(UInt32.max) - 1, context.device.rawDevice.maxBufferLength / 4)
        // A hint is not a truncation limit. Avoid overflowing its product or making
        // an impossible allocation; the exact path can still serve a small result.
        guard estimatedMax <= capacityLimit / numQueries else {
            return try await buildCandidatesThreePass(nearestCentroids: nearestCentroids,
                listOffsets: listOffsets, numQueries: numQueries, nprobe: nprobe, numLists: numLists)
        }
        let maxTotalCandidates = numQueries * estimatedMax

        // Allocate output buffers
        let indicesBytes = maxTotalCandidates * MemoryLayout<UInt32>.size
        let queryIdsBytes = maxTotalCandidates * MemoryLayout<UInt32>.size
        let offsetsBytes = numQueries * MemoryLayout<UInt32>.size
        let countsBytes = max(numQueries, 1) * MemoryLayout<UInt32>.size
        let atomicBytes = MemoryLayout<UInt32>.size

        let candidateIVFIndicesToken = try await context.getBuffer(size: max(indicesBytes, 4))
        let candidateQueryIdsToken = try await context.getBuffer(size: max(queryIdsBytes, 4))
        let perQueryOffsetsToken = try await candidateBuffer(size: offsetsBytes)
        let perQueryCountsToken = try await candidateBuffer(size: countsBytes)
        let totalCounterToken = try await candidateBuffer(size: atomicBytes)

        let candidateIVFIndices = candidateIVFIndicesToken.buffer
        let candidateQueryIds = candidateQueryIdsToken.buffer
        let perQueryOffsets = perQueryOffsetsToken.buffer
        let perQueryCounts = perQueryCountsToken.buffer
        let totalCounter = totalCounterToken.buffer

        candidateIVFIndices.label = "IVFCandidateBuilder.fused.indices"
        candidateQueryIds.label = "IVFCandidateBuilder.fused.queryIds"
        perQueryOffsets.label = "IVFCandidateBuilder.fused.offsets"
        perQueryCounts.label = "IVFCandidateBuilder.fused.counts"
        totalCounter.label = "IVFCandidateBuilder.fused.counter"

        let physicalCapacity = min(maxTotalCandidates,
            min(candidateIVFIndices.length, candidateQueryIds.length) / 4)
        // Raw buffers do not own their pool leases; keep descriptors/counter leased
        // through GPU completion and CSR conversion, including its allocations.
        defer { withExtendedLifetime((perQueryOffsetsToken, perQueryCountsToken, totalCounterToken)) {} }

        // Initialize atomic counter to 0
        let counterPtr = totalCounter.contents().bindMemory(to: UInt32.self, capacity: 1)
        counterPtr[0] = 0

        let countParams = IVFCandidateBuildParameters(
            numQueries: numQueries, nprobe: nprobe, numLists: numLists,
            totalCandidates: physicalCapacity
        )

        try await context.executeAndWait { _, encoder in
            encoder.setComputePipelineState(fusedPipeline)
            encoder.label = "IVFCandidateBuilder.fused"

            encoder.setBuffer(nearestCentroids, offset: 0, index: 0)
            encoder.setBuffer(listOffsets, offset: 0, index: 1)
            encoder.setBuffer(candidateIVFIndices, offset: 0, index: 2)
            encoder.setBuffer(candidateQueryIds, offset: 0, index: 3)
            encoder.setBuffer(totalCounter, offset: 0, index: 4)
            encoder.setBuffer(perQueryOffsets, offset: 0, index: 5)
            encoder.setBuffer(perQueryCounts, offset: 0, index: 6)

            var params = countParams
            encoder.setBytes(&params, length: MemoryLayout<IVFCandidateBuildParameters>.size, index: 7)

            let config = Metal4ThreadConfiguration.linear(count: numQueries, pipeline: fusedPipeline)
            encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)
        }

        // Overflow is detected before reading segment descriptors or candidates.
        let actualTotal = Int(counterPtr[0])
        guard actualTotal <= physicalCapacity else {
            return try await buildCandidatesThreePass(nearestCentroids: nearestCentroids,
                listOffsets: listOffsets, numQueries: numQueries, nprobe: nprobe, numLists: numLists)
        }
        return try await makeFusedCSR(indices: candidateIVFIndicesToken, queryIds: candidateQueryIdsToken,
            offsets: perQueryOffsets, counts: perQueryCounts, total: actualTotal, numQueries: numQueries)
    }

    /// Convert unordered, completed fused segments into the public query-ordered CSR
    /// contract. Keep the common already-ordered case zero-copy. GPU blits reorder
    /// disjoint segments when scheduling allocated them in a different order.
    func makeFusedCSR(indices: BufferToken, queryIds: BufferToken,
                      offsets: any MTLBuffer, counts: any MTLBuffer,
                      total: Int, numQueries: Int) async throws -> IVFGPUCandidateResult {
        let starts = offsets.contents().assumingMemoryBound(to: UInt32.self)
        let sizes = counts.contents().assumingMemoryBound(to: UInt32.self)
        let csrToken = try await candidateBuffer(size: (numQueries + 1) * 4)
        csrToken.buffer.label = "IVFCandidateBuilder.fused.csrOffsets"
        let csr = csrToken.buffer.contents().assumingMemoryBound(to: UInt32.self)
        var sum = 0
        var ordered = true
        var segments: [(source: Int, destination: Int, count: Int)] = []
        for q in 0..<numQueries {
            let start = Int(starts[q]), count = Int(sizes[q])
            guard start <= total, count <= total - start, count <= total - sum else {
                throw VectorError.computeFailed(reason: "Invalid fused IVF candidate segment")
            }
            csr[q] = UInt32(sum)
            if count > 0 {
                ordered = ordered && start == sum
                segments.append((start, sum, count))
            }
            sum += count
        }
        guard sum == total else {
            throw VectorError.computeFailed(reason: "Incomplete fused IVF candidate result")
        }
        // Segment bounds and sums alone do not exclude overlap or holes.
        var end = 0
        for segment in segments.sorted(by: { $0.source < $1.source }) {
            guard segment.source == end else {
                throw VectorError.computeFailed(reason: "Overlapping fused IVF candidate segments")
            }
            end += segment.count
        }
        csr[numQueries] = UInt32(total)
        if ordered {
            return IVFGPUCandidateResult(indicesToken: indices, queryIdsToken: queryIds,
                offsetsToken: csrToken, totalCandidates: total, numQueries: numQueries)
        }
        let orderedIndices = try await candidateBuffer(size: max(total * 4, 4))
        let orderedIds = try await candidateBuffer(size: max(total * 4, 4))
        orderedIndices.buffer.label = "IVFCandidateBuilder.fused.orderedIndices"
        orderedIds.buffer.label = "IVFCandidateBuilder.fused.orderedQueryIds"
        let copies = segments
        try await context.executeBlitAndWait { _, encoder in
            for segment in copies {
                encoder.copy(from: indices.buffer, sourceOffset: segment.source * 4,
                    to: orderedIndices.buffer, destinationOffset: segment.destination * 4, size: segment.count * 4)
                encoder.copy(from: queryIds.buffer, sourceOffset: segment.source * 4,
                    to: orderedIds.buffer, destinationOffset: segment.destination * 4, size: segment.count * 4)
            }
        }
        return IVFGPUCandidateResult(indicesToken: orderedIndices, queryIdsToken: orderedIds,
            offsetsToken: csrToken, totalCandidates: total, numQueries: numQueries)
    }

    // MARK: - Encode Methods

    @discardableResult
    private func encodeCount(
        into encoder: any MTLComputeCommandEncoder,
        nearestCentroids: any MTLBuffer,
        listOffsets: any MTLBuffer,
        candidateCounts: any MTLBuffer,
        parameters: IVFCandidateCountParameters
    ) -> Metal4EncodingResult {
        encoder.setComputePipelineState(countPipeline)
        encoder.label = "IVFCandidateBuilder.count"

        encoder.setBuffer(nearestCentroids, offset: 0, index: 0)
        encoder.setBuffer(listOffsets, offset: 0, index: 1)
        encoder.setBuffer(candidateCounts, offset: 0, index: 2)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<IVFCandidateCountParameters>.size, index: 3)

        let config = Metal4ThreadConfiguration.linear(
            count: Int(parameters.numQueries),
            pipeline: countPipeline
        )
        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "ivf_count_candidates",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }

    @discardableResult
    private func encodePrefixSum(
        into encoder: any MTLComputeCommandEncoder,
        candidateCounts: any MTLBuffer,
        candidateOffsets: any MTLBuffer,
        parameters: PrefixSumParameters
    ) -> Metal4EncodingResult {
        encoder.setComputePipelineState(prefixSumSequentialPipeline)
        encoder.label = "IVFCandidateBuilder.prefixSum"

        encoder.setBuffer(candidateCounts, offset: 0, index: 0)
        encoder.setBuffer(candidateOffsets, offset: 0, index: 1)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<PrefixSumParameters>.size, index: 2)

        // Sequential prefix sum uses single thread
        let threadgroups = MTLSize(width: 1, height: 1, depth: 1)
        let threadsPerThreadgroup = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "ivf_prefix_sum_sequential",
            threadgroups: threadgroups,
            threadsPerThreadgroup: threadsPerThreadgroup
        )
    }

    @discardableResult
    private func encodeBuild(
        into encoder: any MTLComputeCommandEncoder,
        nearestCentroids: any MTLBuffer,
        listOffsets: any MTLBuffer,
        candidateOffsets: any MTLBuffer,
        candidateIVFIndices: any MTLBuffer,
        candidateQueryIds: any MTLBuffer,
        parameters: IVFCandidateBuildParameters
    ) -> Metal4EncodingResult {
        encoder.setComputePipelineState(buildPipeline)
        encoder.label = "IVFCandidateBuilder.build"

        encoder.setBuffer(nearestCentroids, offset: 0, index: 0)
        encoder.setBuffer(listOffsets, offset: 0, index: 1)
        encoder.setBuffer(candidateOffsets, offset: 0, index: 2)
        encoder.setBuffer(candidateIVFIndices, offset: 0, index: 3)
        encoder.setBuffer(candidateQueryIds, offset: 0, index: 4)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<IVFCandidateBuildParameters>.size, index: 5)

        let config = Metal4ThreadConfiguration.linear(
            count: Int(parameters.numQueries),
            pipeline: buildPipeline
        )
        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "ivf_build_candidates",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }
}
