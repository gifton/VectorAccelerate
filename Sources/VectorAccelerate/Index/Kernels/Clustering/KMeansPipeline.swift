//
//  KMeansPipeline.swift
//  VectorAccelerate
//
//  Metal 4 pipeline for complete K-Means clustering operations.
//
//  Orchestrates the iterative K-Means algorithm:
//  1. Initialize centroids (K-means++ or random)
//  2. Assignment: Assign each vector to nearest centroid
//  3. Update: Compute new centroids as mean of assigned vectors
//  4. Convergence: Check if centroids have stabilized
//  5. Repeat until convergence or max iterations
//

import Foundation
@preconcurrency import Metal
import QuartzCore
import VectorCore

// MARK: - K-Means Pipeline

/// Metal 4 pipeline for GPU-accelerated K-Means clustering.
///
/// Implements the Lloyd's algorithm with GPU acceleration for the
/// assignment phase. Supports mini-batch updates for large datasets.
///
/// ## Usage
/// ```swift
/// let pipeline = try await KMeansPipeline(context: context, configuration: config)
///
/// // Train on data
/// let result = try await pipeline.fit(vectors: vectors)
///
/// // Extract centroids
/// let centroids = result.extractCentroids()
/// ```
///
/// ## Features
/// - GPU-accelerated point assignment
/// - K-means++ initialization (via VectorIndex)
/// - Empty cluster handling
/// - Convergence monitoring
/// - Optional per-iteration profiling
public final class KMeansPipeline: @unchecked Sendable {

    // MARK: - Properties

    /// The Metal 4 context
    public let context: Metal4Context

    /// The clustering configuration
    public let configuration: KMeansConfiguration

    // MARK: - Private Properties

    private let assignKernel: KMeansAssignKernel
    private let updateKernel: KMeansUpdateKernel
    private let convergenceKernel: KMeansConvergenceKernel
    private let kMeansPlusPlusKernel: KMeansPlusPlusKernel

    // MARK: - Initialization

    /// Create a K-Means pipeline.
    ///
    /// - Parameters:
    ///   - context: The Metal 4 context
    ///   - configuration: Clustering configuration
    public init(
        context: Metal4Context,
        configuration: KMeansConfiguration
    ) async throws {
        try configuration.validate()

        self.context = context
        self.configuration = configuration

        // Initialize component kernels
        self.assignKernel = try await KMeansAssignKernel(context: context)
        self.updateKernel = try await KMeansUpdateKernel(context: context)
        self.convergenceKernel = try await KMeansConvergenceKernel(context: context)
        self.kMeansPlusPlusKernel = try await KMeansPlusPlusKernel(context: context)
    }

    // MARK: - Warm Up

    /// Warm up all pipeline components.
    public func warmUp() async throws {
        try await assignKernel.warmUp()
        try await updateKernel.warmUp()
        try await convergenceKernel.warmUp()
        try await kMeansPlusPlusKernel.warmUp()
    }

    // MARK: - Fit

    /// Fit K-Means to the given vectors.
    ///
    /// - Parameters:
    ///   - vectors: Vector data as 2D Float array [numVectors × dimension]
    ///   - initialCentroids: Optional initial centroids (uses K-means++ if nil)
    /// - Returns: K-Means result with centroids and assignments
    public func fit(
        vectors: [[Float]],
        initialCentroids: [[Float]]? = nil
    ) async throws -> KMeansResult {
        guard !vectors.isEmpty else {
            throw IndexError.invalidInput(message: "Vectors cannot be empty")
        }

        let numVectors = vectors.count
        let dimension = vectors[0].count

        guard dimension == configuration.dimension else {
            throw IndexError.dimensionMismatch(expected: configuration.dimension, got: dimension)
        }
        guard vectors.allSatisfy({ $0.count == dimension }) else {
            throw IndexError.invalidInput(message: "All vectors must have same dimension")
        }

        let startTime = CACurrentMediaTime()

        // Create vector buffer
        let flatVectors = vectors.flatMap { $0 }
        let vectorToken = try await context.getBuffer(for: flatVectors)
        defer { withExtendedLifetime(vectorToken) {} }
        let vectorBuffer = vectorToken.buffer
        vectorBuffer.label = "KMeansPipeline.vectors"

        let initialToken: BufferToken
        if let initial = initialCentroids {
            guard initial.count == configuration.numClusters else {
                throw IndexError.invalidInput(
                    message: "Initial centroids count (\(initial.count)) must match numClusters (\(configuration.numClusters))"
                )
            }
            let currentCentroids = initial.flatMap { $0 }
            initialToken = try await context.getBuffer(for: currentCentroids)
        } else {
            initialToken = try await kMeansPlusPlusKernel.seed(
                from: vectorBuffer, numVectors: numVectors, dimension: dimension, k: configuration.numClusters
            ).centroids
        }
        let initialBuffer = initialToken.buffer
        initialBuffer.label = "KMeansPipeline.centroids"
        return try await iterate(
            vectorBuffer: vectorBuffer, numVectors: numVectors, startTime: startTime,
            initialCentroids: initialBuffer, initialToken: consume initialToken
        )
    }

    /// Fit K-Means to vectors in a buffer.
    ///
    /// - Parameters:
    ///   - vectors: Vector buffer [numVectors × dimension]
    ///   - numVectors: Number of vectors
    ///   - initialCentroids: Optional initial centroid buffer
    /// - Returns: K-Means result
    public func fit(
        vectors: any MTLBuffer,
        numVectors: Int,
        initialCentroids: (any MTLBuffer)? = nil
    ) async throws -> KMeansResult {
        let startTime = CACurrentMediaTime()
        let dimension = configuration.dimension
        let numClusters = configuration.numClusters

        if let initial = initialCentroids {
            return try await iterate(
                vectorBuffer: vectors, numVectors: numVectors, startTime: startTime,
                initialCentroids: initial, initialToken: nil
            )
        }
        let seed = try await kMeansPlusPlusKernel.seed(
            from: vectors, numVectors: numVectors, dimension: dimension, k: numClusters
        ).centroids
        let initialBuffer = seed.buffer
        initialBuffer.label = "KMeansPipeline.centroids"
        return try await iterate(
            vectorBuffer: vectors, numVectors: numVectors, startTime: startTime,
            initialCentroids: initialBuffer, initialToken: consume seed
        )
    }

    /// Both overloads transfer the current owners into the same result. A caller-supplied
    /// raw starting buffer has no pipeline-owned lease.
    private func iterate(
        vectorBuffer: any MTLBuffer,
        numVectors: Int,
        startTime: CFTimeInterval,
        initialCentroids: any MTLBuffer,
        initialToken: consuming BufferToken?
    ) async throws -> KMeansResult {
        let dimension = configuration.dimension
        var centroidBuffer = initialCentroids
        var centroidToken = consume initialToken

        // Iteration tracking
        var iterationTimings: [KMeansIterationTiming] = []
        var converged = false
        var iteration = 0
        var assignmentResult: KMeansAssignmentResult?
        var countsToken: BufferToken? = nil

        // Main iteration loop
        while iteration < configuration.maxIterations && !converged {
            // Replacing the current token must not shorten the old lease across
            // assignment, update or the convergence read of the previous centroids.
            let previousToken = centroidToken
            defer { withExtendedLifetime(previousToken) {} }

            // Step 1: Assignment
            let assignStart = CACurrentMediaTime()
            let assignment = try await assignKernel.assign(
                vectors: vectorBuffer,
                centroids: centroidBuffer,
                numVectors: numVectors,
                numCentroids: configuration.numClusters,
                dimension: dimension
            )
            assignmentResult = assignment
            defer { withExtendedLifetime(assignment) {} }
            let assignTime = CACurrentMediaTime() - assignStart

            // Step 2: Update centroids
            let updateStart = CACurrentMediaTime()
            let (newCentroidToken, newCountsToken, emptyClusters) = try await updateKernel.update(
                vectors: vectorBuffer,
                assignments: assignment.assignments,
                currentCentroids: centroidBuffer,
                numVectors: numVectors,
                numCentroids: configuration.numClusters,
                dimension: dimension
            )
            let updateTime = CACurrentMediaTime() - updateStart

            // Handle empty clusters
            if emptyClusters > 0 {
                _ = updateKernel.handleEmptyClusters(
                    centroids: newCentroidToken.buffer,
                    vectors: vectorBuffer,
                    assignments: assignment.assignments,
                    distances: assignment.distances,
                    counts: newCountsToken.buffer,
                    numVectors: numVectors,
                    numCentroids: configuration.numClusters,
                    dimension: dimension
                )
            }

            // Step 3: Check convergence
            let convStart = CACurrentMediaTime()
            let convResult = try await convergenceKernel.checkConvergence(
                oldCentroids: centroidBuffer,
                newCentroids: newCentroidToken.buffer,
                numCentroids: configuration.numClusters,
                dimension: dimension,
                threshold: configuration.convergenceThreshold
            )
            let convTime = CACurrentMediaTime() - convStart

            converged = convResult.converged

            // Record timing if profiling enabled
            if configuration.enableProfiling {
                iterationTimings.append(KMeansIterationTiming(
                    iteration: iteration,
                    assignmentTime: assignTime,
                    updateTime: updateTime,
                    convergenceTime: convTime,
                    centroidMovement: convResult.maxMovement
                ))
            }

            // Update for next iteration
            centroidToken = newCentroidToken
            centroidBuffer = newCentroidToken.buffer
            countsToken = newCountsToken
            iteration += 1
        }

        // Final assignment if needed
        if assignmentResult == nil {
            assignmentResult = try await assignKernel.assign(
                vectors: vectorBuffer,
                centroids: centroidBuffer,
                numVectors: numVectors,
                numCentroids: configuration.numClusters,
                dimension: dimension
            )
        }

        // Ensure we have counts
        if countsToken == nil {
            countsToken = try await assignKernel.computeClusterCounts(
                assignments: assignmentResult!.assignments,
                numVectors: numVectors,
                numCentroids: configuration.numClusters
            )
        }

        defer { withExtendedLifetime(assignmentResult) {} }
        let totalTime = CACurrentMediaTime() - startTime
        let inertia = convergenceKernel.computeInertia(
            distances: assignmentResult!.distances,
            numVectors: numVectors
        )

        return KMeansResult(
            centroidsToken: centroidToken,
            centroidsBuffer: centroidBuffer,
            assignmentsToken: assignmentResult!.assignmentsToken,
            assignmentsBuffer: assignmentResult!.assignments,
            clusterCountsToken: countsToken,
            clusterCountsBuffer: countsToken!.buffer,
            numClusters: configuration.numClusters,
            numVectors: numVectors,
            dimension: dimension,
            iterations: iteration,
            converged: converged,
            inertia: inertia,
            executionTime: totalTime,
            iterationTimings: configuration.enableProfiling ? iterationTimings : nil
        )
    }
}
