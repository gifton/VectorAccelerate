//
//  HDBSCANDistanceModule.swift
//  VectorAccelerate
//
//  High-level module for HDBSCAN distance computations.
//  Combines core distance computation with MST construction.
//
//  Phase 3: BoruvkaMSTKernel Integration
//

import Foundation
@preconcurrency import Metal
import VectorCore

// MARK: - Result Type

/// Result of HDBSCAN distance computation.
public struct HDBSCANDistanceResult: Sendable {
    /// Core distances for each point (k-th nearest neighbor distance)
    public let coreDistances: [Float]

    /// Minimum Spanning Tree over mutual reachability distances
    public let mst: MSTResult

    /// Number of points processed
    public let pointCount: Int

    /// k value used for core distance computation
    public let minSamples: Int

    public init(
        coreDistances: [Float],
        mst: MSTResult,
        pointCount: Int,
        minSamples: Int
    ) {
        self.coreDistances = coreDistances
        self.mst = mst
        self.pointCount = pointCount
        self.minSamples = minSamples
    }
}

// MARK: - Module Implementation

/// High-level module for HDBSCAN clustering distance computations.
///
/// This module provides a simplified API for computing the mutual reachability
/// MST required by HDBSCAN clustering. It combines:
/// 1. Core distance computation (k-th nearest neighbor distance)
/// 2. MST construction over mutual reachability distances
///
/// ## Usage
///
/// ```swift
/// let module = try await HDBSCANDistanceModule(context: context)
/// let result = try await module.computeMST(
///     embeddings: documentEmbeddings,
///     minSamples: 5
/// )
/// // result.mst contains the MST for cluster extraction
/// ```
///
/// ## Performance
///
/// | Corpus Size | Expected Time |
/// |-------------|---------------|
/// | 500 docs | ~50ms |
/// | 1,000 docs | ~150ms |
/// | 5,000 docs | ~2s |
///
@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
public final class HDBSCANDistanceModule: @unchecked Sendable {

    // MARK: - Properties

    public let context: Metal4Context

    private let topKKernel: FusedL2TopKKernel
    private let mstKernel: BoruvkaMSTKernel

    // MARK: - Initialization

    /// Create an HDBSCAN distance module.
    ///
    /// - Parameter context: Metal 4 context
    public init(context: Metal4Context) async throws {
        self.context = context
        self.topKKernel = try await FusedL2TopKKernel(context: context)
        self.mstKernel = try await BoruvkaMSTKernel(context: context)
    }

    // MARK: - Public API

    /// Compute MST over mutual reachability distances.
    ///
    /// This is the primary entry point for HDBSCAN distance computation.
    /// It computes core distances using k-NN search, then builds the MST.
    ///
    /// - Parameters:
    ///   - embeddings: N×D embedding matrix (row-major)
    ///   - minSamples: k value for core distance (default: 5). Must be between 1 and N − 1, because the
    ///     core distance is the distance to the k-th nearest other point, and at most 127, because the
    ///     neighbour search returns at most 128 rows and one of them is the point itself. It is not
    ///     clamped.
    /// - Returns: Core distances and MST result. An empty input returns an empty result.
    /// - Throws: `VectorError.invalidInput` when `minSamples` is below 1 or at or above the point count,
    ///   which includes every `minSamples` for a single point
    ///   (`FusedRouteCallerTests.testCoreDistancesServeMinSamplesOfNMinus1AndThrowAtN`), or above 127
    ///   (`FusedRouteCallerTests.testCoreDistancesServeMinSamplesOf127AndThrowAbove`).
    public func computeMST(
        embeddings: [[Float]],
        minSamples: Int = 5
    ) async throws -> HDBSCANDistanceResult {
        let n = embeddings.count
        guard n > 0 else {
            return HDBSCANDistanceResult(
                coreDistances: [],
                mst: MSTResult(edges: [], totalWeight: 0, iterations: 0, pointCount: 0),
                pointCount: 0,
                minSamples: minSamples
            )
        }

        // Step 1: Compute core distances (k-th nearest neighbor distance)
        let coreDistances = try await computeCoreDistances(
            embeddings: embeddings,
            k: minSamples
        )

        // Step 2: Compute MST over mutual reachability
        let mst = try await mstKernel.computeMST(
            embeddings: embeddings,
            coreDistances: coreDistances
        )

        return HDBSCANDistanceResult(
            coreDistances: coreDistances,
            mst: mst,
            pointCount: n,
            minSamples: minSamples
        )
    }

    /// Compute MST from VectorProtocol embeddings.
    public func computeMST<V: VectorProtocol>(
        embeddings: [V],
        minSamples: Int = 5
    ) async throws -> HDBSCANDistanceResult where V.Scalar == Float {
        // Convert to [[Float]] for now; optimize later with direct buffer API
        let floatEmbeddings = embeddings.map { vector -> [Float] in
            var result = [Float](repeating: 0, count: vector.count)
            vector.withUnsafeBufferPointer { ptr in
                for i in 0..<ptr.count {
                    result[i] = ptr[i]
                }
            }
            return result
        }
        return try await computeMST(embeddings: floatEmbeddings, minSamples: minSamples)
    }

    /// Compute MST with pre-computed core distances.
    ///
    /// Use this when core distances are already available (e.g., from a previous
    /// FusedL2TopKKernel call).
    ///
    /// - Parameters:
    ///   - embeddings: N×D embedding matrix
    ///   - coreDistances: Pre-computed core distances
    /// - Returns: MST result
    public func computeMSTWithCoreDistances(
        embeddings: [[Float]],
        coreDistances: [Float]
    ) async throws -> MSTResult {
        return try await mstKernel.computeMST(
            embeddings: embeddings,
            coreDistances: coreDistances
        )
    }

    // MARK: - Core Distances

    /// Compute core distances using k-NN search.
    ///
    /// The core distance of a point is the distance to its k-th nearest *other* point, so `k` can be at
    /// most `n − 1`, the bound VectorCore's `KNNGraph.bruteForce` uses. This used to ask for
    /// `min(k + 1, n)` neighbours, which turned a `k` at or above the point count into "the distance to
    /// the farthest point" with no error, and returned zeros for a `k` of 0. Both are refused now
    /// (`FusedRouteCallerTests.testCoreDistancesServeMinSamplesOfNMinus1AndThrowAtN`). A single point has
    /// no other point, so no `k` is valid for it.
    ///
    /// The search below asks for `k + 1` rows and the kernel serves at most `FusedL2TopKParameters.maxK`,
    /// so `k` also stops at `maxK − 1` = 127. A larger `k` used to pass the check above and fail inside the
    /// kernel's parameter type, as an `IndexError` naming `k + 1`
    /// (`FusedRouteCallerTests.testCoreDistancesServeMinSamplesOf127AndThrowAbove`).
    private func computeCoreDistances(
        embeddings: [[Float]],
        k: Int
    ) async throws -> [Float] {
        let n = embeddings.count
        guard k >= 1, k <= n - 1 else {
            throw VectorError.invalidInput(
                "minSamples must be between 1 and pointCount − 1 (\(n - 1) for \(n) points), got \(k)"
            )
        }
        guard k + 1 <= FusedL2TopKParameters.maxK else {
            throw VectorError.invalidInput(
                "minSamples must be at most \(FusedL2TopKParameters.maxK - 1): the neighbour search returns at most \(FusedL2TopKParameters.maxK) rows and one of them is the point itself; got \(k)"
            )
        }

        // k + 1 neighbours, because the nearest neighbour of a point is itself (distance 0).
        // Compute all-pairs k-NN (query = database = embeddings)
        let results = try await topKKernel.findNearestNeighbors(
            queries: embeddings,
            dataset: embeddings,
            k: k + 1,
            includeDistances: true
        )

        return try Self.coreDistances(fromNeighbourRows: results, k: k)
    }

    /// The distance to the k-th nearest other point, per row of a self-join that includes the point itself.
    ///
    /// For finite coordinates each row holds squared distances in ascending order with the point itself
    /// among the zeros, so entry `k` is the k-th nearest other point; the root is taken here. A point with
    /// a NaN or infinite coordinate is outside that: its distance to itself is NaN, which sorts last, so
    /// its entry `k` is one rank further out than it should be. Non-finite input is not checked for here.
    ///
    /// A row shorter than `k + 1` means the search did not return what was asked for. That used to leave
    /// the core distance at 0; it throws (`FusedRouteCallerTests.testShortNeighbourRowThrows`).
    ///
    /// Internal rather than private so that test can reach it: no valid input produces a short row.
    static func coreDistances(
        fromNeighbourRows rows: [[(index: Int, distance: Float)]],
        k: Int
    ) throws -> [Float] {
        try rows.enumerated().map { point, row in
            guard row.count > k else {
                throw VectorError.invalidOperation(
                    "nearest-neighbour search returned \(row.count) neighbours for point \(point), expected \(k + 1)"
                )
            }
            return row[k].distance.squareRoot()
        }
    }
}
