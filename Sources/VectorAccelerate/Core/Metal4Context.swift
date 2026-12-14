//
//  Metal4Context.swift
//  VectorAccelerate
//
//  Metal 4 context actor with explicit residency management and unified command encoding
//

import Foundation
@preconcurrency import Metal
import VectorCore

/// Configuration for Metal 4 compute context
public struct Metal4Configuration: Sendable {
    public let preferHighPerformanceDevice: Bool
    public let maxBufferPoolMemory: Int?
    public let maxBuffersPerSize: Int
    public let enableProfiling: Bool
    public let commandQueueLabel: String
    public let maxCommandBufferCount: Int
    public let residencySetCapacity: Int

    public init(
        preferHighPerformanceDevice: Bool = true,
        maxBufferPoolMemory: Int? = nil,
        maxBuffersPerSize: Int = 10,
        enableProfiling: Bool = false,
        commandQueueLabel: String = "VectorAccelerate.Metal4Context",
        maxCommandBufferCount: Int = 3,
        residencySetCapacity: Int = 256
    ) {
        self.preferHighPerformanceDevice = preferHighPerformanceDevice
        self.maxBufferPoolMemory = maxBufferPoolMemory
        self.maxBuffersPerSize = maxBuffersPerSize
        self.enableProfiling = enableProfiling
        self.commandQueueLabel = commandQueueLabel
        self.maxCommandBufferCount = maxCommandBufferCount
        self.residencySetCapacity = residencySetCapacity
    }

    public static let `default` = Metal4Configuration()
}

/// GPU timing information captured from `MTLCommandBuffer` after completion.
///
/// On Apple Silicon, `gpuStartTime` and `gpuEndTime` are Mach absolute time values
/// that represent when the GPU physically started and finished processing the command buffer.
/// This excludes Swift-side overhead (buffer allocation, actor hops, command encoding).
public struct GPUTimingInfo: Sendable {
    /// Mach absolute time when GPU began processing
    public let gpuStartTime: CFTimeInterval

    /// Mach absolute time when GPU finished processing
    public let gpuEndTime: CFTimeInterval

    /// GPU execution duration in seconds
    public var duration: TimeInterval {
        gpuEndTime - gpuStartTime
    }

    /// GPU execution duration in milliseconds
    public var durationMs: Double {
        duration * 1000
    }
}

/// Metal 4 compute context with explicit residency management
///
/// This actor provides the primary interface for Metal 4 GPU compute operations.
/// Key features:
/// - Explicit residency management via ResidencyManager
/// - Command buffers created from device (not queue)
/// - Event-based synchronization via MTLSharedEvent
/// - Unified command encoding
/// - Runtime shader compilation via Metal4ShaderCompiler (no .metallib required)
///
/// ## Metal 4 Only
/// This context requires Metal 4 (iOS 26.0+, macOS 26.0+, tvOS 26.0+, visionOS 3.0+).
/// There is no fallback to Metal 3 or earlier.
///
/// ## Concurrency Model
/// - One command buffer per `execute()` call
/// - Multiple overlapping operations are allowed
/// - Use `executeAndWait()` when ordering matters
///
/// ## AccelerationProvider Conformance
/// Implements VectorCore's `AccelerationProvider` protocol for unified acceleration API.
///
/// Example:
/// ```swift
/// let context = try await Metal4Context()
/// try await context.executeAndWait { commandBuffer, encoder in
///     encoder.setComputePipelineState(pipeline)
///     encoder.setArgumentTable(argTable, stages: .compute)
///     encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threads)
/// }
/// ```
public actor Metal4Context: AccelerationProvider {
    // MARK: - Core Components

    /// The Metal device wrapper
    /// Nonisolated because MetalDevice is itself an actor with its own isolation
    public nonisolated let device: MetalDevice

    /// Metal 4 capabilities for this device
    public let capabilities: Metal4Capabilities

    /// Buffer pool for efficient buffer management
    public let bufferPool: BufferPool

    /// Synchronous buffer factory
    public nonisolated let bufferFactory: MetalBufferFactory

    /// Residency manager for explicit resource tracking
    public let residencyManager: ResidencyManager

    /// Argument table pool for efficient resource binding
    public let argumentTablePool: ArgumentTablePool

    /// Metal 4 shader compiler with QoS support
    public let shaderCompiler: Metal4ShaderCompiler

    /// Pipeline cache for efficient pipeline reuse
    public let pipelineCache: PipelineCache

    // MARK: - Command Infrastructure

    /// Metal 4 command queue
    internal let commandQueue: any MTLCommandQueue

    /// Shared event for synchronization
    private let completionEvent: any MTLSharedEvent

    /// Event counter for ordering
    private var eventCounter: UInt64 = 0

    // MARK: - Configuration

    /// Active configuration
    public let configuration: Metal4Configuration

    // MARK: - Performance Tracking

    private var totalComputeTime: TimeInterval = 0
    private var computeOperationCount: Int = 0

    /// GPU timing from the most recent `executeAndWait` call.
    /// Updated after every GPU submission completes.
    private var _lastGPUTiming: GPUTimingInfo?

    /// GPU timing from the most recent `executeAndWait` call.
    ///
    /// Use this after any GPU operation to separate GPU compute time from
    /// Swift-side submission overhead. Valid immediately after an `executeAndWait`
    /// call returns.
    ///
    /// ```swift
    /// try await context.executeAndWait { cb, enc in ... }
    /// if let timing = await context.lastGPUTiming {
    ///     print("GPU compute: \(timing.durationMs)ms")
    /// }
    /// ```
    public var lastGPUTiming: GPUTimingInfo? { _lastGPUTiming }

    // MARK: - Shader Management

    private var defaultLibrary: (any MTLLibrary)?
    private var memoryPipelineCache: [String: any MTLComputePipelineState] = [:]

    /// Archive-aware pipeline cache (injected by MetalSubsystem when archive is configured)
    private var archivePipelineCache: ArchivePipelineCache?

    // MARK: - Initialization

    /// Create a Metal 4 context with default configuration
    nonisolated public init() async throws {
        try await self.init(configuration: .default)
    }

    /// Create a Metal 4 context with custom configuration
    ///
    /// This initializer is nonisolated to satisfy the AccelerationProvider protocol.
    /// During initialization, the actor is not yet "alive" so property assignment is safe.
    nonisolated public init(configuration: Metal4Configuration) async throws {
        self.configuration = configuration

        // Select device
        if configuration.preferHighPerformanceDevice {
            self.device = try await MetalDevice.selectBestDevice()
        } else {
            self.device = try MetalDevice()
        }

        // Initialize capabilities
        // Note: On iOS 26+ / macOS 26+, Metal 4 is guaranteed to be available.
        // We no longer check capabilities.supportsMetal4Core since we only
        // support Metal 4 devices (see Package.swift platform requirements).
        self.capabilities = Metal4Capabilities(device: device.rawDevice)

        // Create buffer factory
        self.bufferFactory = device.makeBufferFactory()

        // Create residency manager
        self.residencyManager = try ResidencyManager(
            device: device.rawDevice,
            initialCapacity: configuration.residencySetCapacity
        )

        // Create argument table pool
        self.argumentTablePool = ArgumentTablePool(
            device: device.rawDevice,
            maxTables: 32
        )

        // Create shader compiler
        self.shaderCompiler = try Metal4ShaderCompiler(
            device: device.rawDevice,
            configuration: .default
        )

        // Initialize shader compiler's default library eagerly
        // This triggers fallback to KernelContext.getSharedLibrary() for SPM/test environments
        // where device.makeDefaultLibrary() returns nil (no .metallib in bundle)
        _ = try? await shaderCompiler.getDefaultLibrary()

        // Create pipeline cache
        self.pipelineCache = PipelineCacheFactory.createMemoryOnly(
            compiler: shaderCompiler,
            maxSize: 100
        )

        // Create command queue
        // Note: In actual Metal 4, this would use MTL4CommandQueueDescriptor
        guard let queue = device.rawDevice.makeCommandQueue() else {
            throw VectorError.metal4CommandQueueCreationFailed()
        }
        queue.label = configuration.commandQueueLabel
        self.commandQueue = queue

        // Attach residency set to queue
        // Note: In actual Metal 4, queue.addResidencySet(residencyManager.underlyingResidencySet)

        // Create completion event
        guard let event = device.rawDevice.makeSharedEvent() else {
            throw VectorError.sharedEventCreationFailed()
        }
        self.completionEvent = event

        // Initialize buffer pool
        self.bufferPool = BufferPool(
            device: device,
            factory: bufferFactory,
            maxBuffersPerBucket: configuration.maxBuffersPerSize,
            maxTotalMemory: configuration.maxBufferPoolMemory
        )

        // Load default library if available
        do {
            self.defaultLibrary = try await device.getDefaultLibrary()
        } catch {
            self.defaultLibrary = nil
        }

        // Eagerly pre-compile and cache critical path pipelines
        // This ensures hot paths don't incur compilation latency.
        //
        // A key naming a missing kernel is LOUD in debug (AUDIT-2 VA2-006): before the audit, every
        // one of these keys could fail to resolve — four of them did, for months, via phantom
        // functionName derivations — and the `try?` swallow meant nothing ever noticed. A compile
        // error on a kernel that exists is logged instead, because it can be transient and this
        // task runs detached from whatever work it would abort. See `WarmUpFailurePolicyTests`.
        let cache = self.pipelineCache
        Task {
            let failures = await cache.warmUp(keys: PipelineCacheKey.commonKeys)
            if let message = Metal4Context.warmUpAssertionMessage(for: failures) {
                assertionFailure(message)
            }
            let compileFailures = failures.filter { !$0.isMissingKernel }
            if !compileFailures.isEmpty {
                await Logger.shared.warning(
                    "Warm-up could not compile \(compileFailures.count) pipeline(s); "
                        + "they compile on first use:\n\(Metal4Context.describe(compileFailures))"
                )
            }
        }
    }

    /// The assertion message for warm-up failures that name a missing kernel, or `nil` if none do.
    static func warmUpAssertionMessage(for failures: [PipelineWarmUpFailure]) -> String? {
        let missing = failures.filter(\.isMissingKernel)
        guard !missing.isEmpty else { return nil }
        return "Metal4Context warm-up found \(missing.count) key(s) naming a missing kernel:\n\(describe(missing))"
    }

    private static func describe(_ failures: [PipelineWarmUpFailure]) -> String {
        failures
            .map { "\($0.key.cacheString) → \($0.key.functionName): \($0.error)" }
            .sorted()
            .joined(separator: "\n")
    }

    // MARK: - Command Buffer Creation

    /// Create a command buffer from the context's queue.
    ///
    /// Caller contract: commit or release it before awaiting this context again. Otherwise callers can
    /// hold every queue slot while waiting for the actor that is blocked creating the next buffer.
    /// Prefer `execute` or `executeAndWait` for context-owned submission.
    public func makeCommandBuffer() -> (any MTLCommandBuffer)? {
        // In Metal 4: device.makeCommandBuffer() as? MTL4CommandBuffer
        commandQueue.makeCommandBuffer()
    }

    /// Create a command buffer without requiring actor isolation
    ///
    /// Use this when you need to create command buffers from non-actor code.
    /// Note: The commandQueue access is safe because it's immutable after init.
    /// Caller contract: commit or release the buffer before awaiting this context again; see
    /// `makeCommandBuffer()` and `docs/stability/COMMAND-BUFFER-SUBMISSION-CONTRACT.md`.
    public nonisolated func makeCommandBufferUnsafe() -> (any MTLCommandBuffer)? {
        let queue = self.commandQueue
        return queue.makeCommandBuffer()
    }

    // MARK: - Execution

    /// Audit trace (Phase-0 provenance): when the environment variable `VA_AUDIT_TRACE` is "1",
    /// every command-buffer submission prints one `[VA_AUDIT] gpu-submit` line so a test-suite run
    /// can be attributed per test case. Evaluated once; zero cost when disabled.
    static let auditTraceGPUSubmits: Bool = ProcessInfo.processInfo.environment["VA_AUDIT_TRACE"] == "1"

    /// Execute a compute operation
    ///
    /// Creates a command buffer, encodes synchronously, submits, and waits for GPU completion.
    /// The closure cannot suspend while holding an uncommitted queue slot. This is exercised by
    /// `ContextSubmissionTests.testAContextServesMoreOperationsThanItsQueueHolds`.
    /// The context owns the encoder's endEncoding and the command buffer's commit.
    ///
    /// - Parameter operation: Closure receiving command buffer and encoder
    /// - Returns: Result from the operation
    public func execute<T: Sendable>(
        _ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) throws -> T
    ) async throws -> T {
        // Check for cancellation
        try Task.checkCancellation()

        guard let commandBuffer = makeCommandBuffer() else {
            throw VectorError.deviceInitializationFailed("Failed to create command buffer")
        }

        // In Metal 4: commandBuffer.useResidencySet(residencyManager.underlyingResidencySet)

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VectorError.encoderCreationFailed()
        }

        let profilingStart = ContinuousClock.now

        // A throwing encode closure must NOT leak an open encoder: Metal API validation
        // aborts the process on dealloc ("Command encoder released without endEncoding"),
        // turning a recoverable host-side validation throw into a crash — the AUDIT-2
        // "throw-mid-encode" anchor, armed by the VA3-011 capability guards (red: signal-6
        // abort in CapabilityCapPolicyTests pre-fix; pinned by
        // testThrowingEncodeClosurePropagatesWithoutCrash). The command buffer is simply
        // never committed.
        let result: T
        do {
            result = try operation(commandBuffer, encoder)
        } catch {
            encoder.endEncoding()
            throw error
        }

        encoder.endEncoding()

        // Submit via queue (Metal 4 pattern)
        // In Metal 4: commandQueue.commit([commandBuffer])
        if Self.auditTraceGPUSubmits { print("[VA_AUDIT] gpu-submit") }
        await commandBuffer.commitAndWait()
        if let error = commandBuffer.error {
            throw VectorError.computeFailed(reason: error.localizedDescription)
        }

        if configuration.enableProfiling {
            let elapsed = ContinuousClock.now - profilingStart
            totalComputeTime += Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
            computeOperationCount += 1
        }

        return result
    }

    /// Execute and wait for GPU completion
    ///
    /// Creates a command buffer, executes the operation, commits, and waits
    /// for GPU completion using MTLSharedEvent.
    /// Encoding is synchronous on this actor: the closure cannot suspend before commit
    /// (`ContextSubmissionTests.testAContextServesMoreOperationsThanItsQueueHolds`).
    /// The context owns the encoder's endEncoding and the command buffer's commit.
    ///
    /// - Parameter operation: Closure receiving command buffer and encoder
    public func executeAndWait(
        _ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) throws -> Void
    ) async throws {
        // Check for cancellation
        try Task.checkCancellation()

        guard let commandBuffer = makeCommandBuffer() else {
            throw VectorError.deviceInitializationFailed("Failed to create command buffer")
        }

        // In Metal 4: commandBuffer.useResidencySet(residencyManager.underlyingResidencySet)

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VectorError.encoderCreationFailed()
        }

        let profilingStart = ContinuousClock.now

        // A throwing encode closure must NOT leak an open encoder: Metal API validation
        // aborts the process on dealloc ("Command encoder released without endEncoding"),
        // turning a recoverable host-side validation throw into a crash — the AUDIT-2
        // "throw-mid-encode" anchor, armed by the VA3-011 capability guards (red: signal-6
        // abort in CapabilityCapPolicyTests pre-fix; pinned by
        // testThrowingEncodeClosurePropagatesWithoutCrash). The command buffer is simply
        // never committed.
        do {
            try operation(commandBuffer, encoder)
        } catch {
            encoder.endEncoding()
            throw error
        }

        encoder.endEncoding()

        // Increment event counter
        eventCounter += 1
        let targetValue = eventCounter

        // Submit and signal
        // In Metal 4:
        // commandQueue.commit([commandBuffer])
        // commandQueue.signalEvent(completionEvent, value: targetValue)
        // Capture event outside closure to avoid actor isolation issues
        let event = completionEvent
        commandBuffer.addCompletedHandler { _ in
            event.signaledValue = targetValue
        }
        if Self.auditTraceGPUSubmits { print("[VA_AUDIT] gpu-submit") }
        commandBuffer.commit()

        // Once submitted, retain caller-owned resources until GPU completion even if cancelled.
        // ContextSubmissionTests.testCancellationAfterCommitWaitsForGPUCompletion gates that boundary.
        // Wait for completion using shared event
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            completionEvent.notify(MTLSharedEventListener(dispatchQueue: .global()), atValue: targetValue) { _, _ in
                continuation.resume()
            }
        }

        // Capture GPU timestamps (valid after command buffer completes).
        // gpuStartTime/gpuEndTime are CFTimeInterval (seconds since boot).
        // Values are 0 for failed command buffers.
        let gpuStart = commandBuffer.gpuStartTime
        let gpuEnd = commandBuffer.gpuEndTime
        if gpuStart > 0 && gpuEnd >= gpuStart {
            _lastGPUTiming = GPUTimingInfo(gpuStartTime: gpuStart, gpuEndTime: gpuEnd)
        } else {
            _lastGPUTiming = nil
        }

        if configuration.enableProfiling {
            let elapsed = ContinuousClock.now - profilingStart
            totalComputeTime += Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
            computeOperationCount += 1
        }

        // Check for errors
        if let error = commandBuffer.error {
            throw VectorError.computeFailed(reason: error.localizedDescription)
        }
        try Task.checkCancellation()
    }

    /// Execute a blit operation and wait for GPU completion
    ///
    /// Creates a command buffer with a blit encoder, executes the operation,
    /// commits, and waits for GPU completion.
    ///
    /// - Parameter operation: Closure receiving command buffer and blit encoder
    public func executeBlitAndWait(
        _ operation: @Sendable (any MTLCommandBuffer, any MTLBlitCommandEncoder) throws -> Void
    ) async throws {
        try Task.checkCancellation()

        guard let commandBuffer = makeCommandBuffer() else {
            throw VectorError.deviceInitializationFailed("Failed to create command buffer")
        }

        guard let blitEncoder = commandBuffer.makeBlitCommandEncoder() else {
            throw VectorError.encoderCreationFailed()
        }

        // A throwing encode closure must NOT leak an open encoder: Metal API validation
        // aborts the process on dealloc ("Command encoder released without endEncoding"),
        // turning a recoverable host-side validation throw into a crash — the AUDIT-2
        // "throw-mid-encode" anchor, armed by the VA3-011 capability guards (red: signal-6
        // abort in CapabilityCapPolicyTests pre-fix; pinned by
        // testThrowingEncodeClosurePropagatesWithoutCrash). The command buffer is simply
        // never committed.
        do {
            try operation(commandBuffer, blitEncoder)
        } catch {
            blitEncoder.endEncoding()
            throw error
        }

        blitEncoder.endEncoding()

        // Increment event counter
        eventCounter += 1
        let targetValue = eventCounter

        // Capture event outside closure to avoid actor isolation issues
        let event = completionEvent
        commandBuffer.addCompletedHandler { _ in
            event.signaledValue = targetValue
        }
        if Self.auditTraceGPUSubmits { print("[VA_AUDIT] gpu-submit") }
        commandBuffer.commit()

        // Cancellation must not release pooled caller resources before this submitted blit finishes.
        // ContextSubmissionTests.testCancellationAfterCommitWaitsForGPUCompletion covers both entries.
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            completionEvent.notify(MTLSharedEventListener(dispatchQueue: .global()), atValue: targetValue) { _, _ in
                continuation.resume()
            }
        }

        // Capture GPU timestamps (same pattern as executeAndWait)
        let gpuStart = commandBuffer.gpuStartTime
        let gpuEnd = commandBuffer.gpuEndTime
        if gpuStart > 0 && gpuEnd >= gpuStart {
            _lastGPUTiming = GPUTimingInfo(gpuStartTime: gpuStart, gpuEndTime: gpuEnd)
        } else {
            _lastGPUTiming = nil
        }

        if let error = commandBuffer.error {
            throw VectorError.computeFailed(reason: error.localizedDescription)
        }
        try Task.checkCancellation()
    }

    // MARK: - Buffer Management

    /// Get a buffer from the pool with automatic residency registration
    public func getBuffer(size: Int) async throws -> BufferToken {
        let token = try await bufferPool.getBuffer(size: size)

        // Register with residency manager
        try await residencyManager.registerBuffer(token.buffer, mode: .ephemeral)

        return token
    }

    /// Get a buffer for typed data with automatic residency
    public func getBuffer<T: Sendable>(for data: [T]) async throws -> BufferToken {
        let token = try await bufferPool.getBuffer(for: data)

        // Register with residency manager
        try await residencyManager.registerBuffer(token.buffer, mode: .ephemeral)

        return token
    }

    /// Commit any pending residency changes
    public func commitResidency() async throws {
        try await residencyManager.commit()
    }

    // MARK: - Shader Management

    /// Compile shader from source
    @preconcurrency
    public func compileShader(source: String, functionName: String) async throws -> any MTLComputePipelineState {
        let cacheKey = "\(functionName)_\(source.hashValue)"
        if let cached = memoryPipelineCache[cacheKey] {
            return cached
        }

        let library = try await device.makeLibrary(source: source)

        guard let function = library.makeFunction(name: functionName) else {
            throw VectorError.shaderNotFound(name: functionName)
        }

        let pipelineState = try await device.makeComputePipelineStateViaDescriptor(function: function)
        memoryPipelineCache[cacheKey] = pipelineState

        return pipelineState
    }

    /// Load shader from default library
    @preconcurrency
    public func loadShader(functionName: String) async throws -> any MTLComputePipelineState {
        if let cached = memoryPipelineCache[functionName] {
            return cached
        }

        if defaultLibrary == nil {
            defaultLibrary = try await device.getDefaultLibrary()
        }

        guard let library = defaultLibrary else {
            throw VectorError.shaderNotFound(name: "default library")
        }

        guard let function = library.makeFunction(name: functionName) else {
            throw VectorError.shaderNotFound(name: functionName)
        }

        let pipelineState = try await device.makeComputePipelineStateViaDescriptor(function: function)
        memoryPipelineCache[functionName] = pipelineState

        return pipelineState
    }

    /// Get pipeline using Metal 4 cache key system.
    ///
    /// When an archive-aware cache is configured, this method uses three-tier lookup:
    /// 1. Memory cache (fastest)
    /// 2. Binary archive (fast, ~1ms)
    /// 3. JIT compilation (slow, ~50-200ms)
    public func getPipeline(for key: PipelineCacheKey) async throws -> any MTLComputePipelineState {
        // Prefer archive cache when available
        if let archiveCache = archivePipelineCache {
            return try await archiveCache.getPipeline(for: key)
        }
        return try await pipelineCache.getPipeline(for: key)
    }

    /// Get pipeline by function name using new cache.
    public func getPipeline(functionName: String) async throws -> any MTLComputePipelineState {
        // Prefer archive cache when available
        if let archiveCache = archivePipelineCache {
            return try await archiveCache.getPipeline(functionName: functionName)
        }
        return try await pipelineCache.getPipeline(functionName: functionName)
    }

    /// Set the archive-aware pipeline cache.
    ///
    /// Called by MetalSubsystem when binary archive is configured.
    /// When set, pipeline lookups will use three-tier caching
    /// (memory → archive → JIT compilation).
    public func setArchivePipelineCache(_ cache: ArchivePipelineCache) {
        self.archivePipelineCache = cache
    }

    /// Whether archive pipeline caching is enabled.
    public var isArchiveCacheEnabled: Bool {
        archivePipelineCache != nil
    }

    /// Get archive pipeline cache statistics.
    ///
    /// Returns `nil` if archive caching is not enabled.
    /// Use this to track warmup source distribution (memory vs archive vs JIT).
    public func getArchiveCacheStatistics() async -> ArchivePipelineCacheStatistics? {
        await archivePipelineCache?.getStatistics()
    }

    /// Warm up pipeline cache with common pipelines
    public func warmUpPipelineCache() async {
        await pipelineCache.warmUpStandard()
    }

    /// Warm up pipeline cache for embedding workloads
    public func warmUpEmbeddingPipelines() async {
        await pipelineCache.warmUpEmbeddings()
    }

    // MARK: - Thread Configuration

    /// Calculate optimal thread group sizes
    public func calculateThreadGroups(
        for dataCount: Int,
        maxThreadsPerGroup: Int? = nil
    ) async -> (threadsPerThreadgroup: MTLSize, threadgroupsPerGrid: MTLSize) {
        let deviceCaps = device.capabilities
        let maxThreads = maxThreadsPerGroup ?? min(deviceCaps.maxThreadsPerThreadgroup, 1024)

        var threadsPerGroup = 1
        while threadsPerGroup * 2 <= maxThreads && threadsPerGroup * 2 <= dataCount {
            threadsPerGroup *= 2
        }

        let threadgroups = (dataCount + threadsPerGroup - 1) / threadsPerGroup

        return (
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            threadgroupsPerGrid: MTLSize(width: threadgroups, height: 1, depth: 1)
        )
    }

    // MARK: - Performance Metrics

    /// Performance statistics for Metal 4 context
    public struct PerformanceStats: Sendable {
        public let totalComputeTime: TimeInterval
        public let operationCount: Int
        public let averageOperationTime: TimeInterval

        public init(
            totalComputeTime: TimeInterval,
            operationCount: Int,
            averageOperationTime: TimeInterval
        ) {
            self.totalComputeTime = totalComputeTime
            self.operationCount = operationCount
            self.averageOperationTime = averageOperationTime
        }
    }

    /// Get performance statistics
    public func getPerformanceStats() -> PerformanceStats {
        let averageTime = computeOperationCount > 0
            ? totalComputeTime / Double(computeOperationCount)
            : 0

        return PerformanceStats(
            totalComputeTime: totalComputeTime,
            operationCount: computeOperationCount,
            averageOperationTime: averageTime
        )
    }

    /// Reset performance counters
    public func resetPerformanceStats() {
        totalComputeTime = 0
        computeOperationCount = 0
    }

    // MARK: - Cleanup

    /// Clean up resources
    public func cleanup() async {
        await bufferPool.reset()
        await residencyManager.clear()
        await pipelineCache.clear()
        memoryPipelineCache.removeAll()
    }

    // MARK: - Device Information

    public var deviceName: String {
        get async { await device.name }
    }

    public var hasUnifiedMemory: Bool {
        get async { device.capabilities.hasUnifiedMemory }
    }

    // MARK: - Static Methods

    /// Check if Metal 4 acceleration is available
    public static var isAvailable: Bool {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return false
        }
        let caps = Metal4Capabilities(device: device)
        return caps.supportsMetal4Core
    }

    /// Create default context if Metal 4 is available
    public static func createDefault() async -> Metal4Context? {
        do {
            return try await Metal4Context()
        } catch {
            print("Failed to create Metal 4 context: \(error)")
            return nil
        }
    }

    // MARK: - AccelerationProvider Protocol Conformance

    /// Configuration type for Metal 4 acceleration (VectorCore protocol requirement)
    public typealias Config = Metal4Configuration

    /// Check if a specific operation can be accelerated using Metal 4
    ///
    /// All operations are supported on Metal 4 devices. This method is provided
    /// for VectorCore protocol compliance and always returns true.
    ///
    /// - Parameter operation: The operation to check support for
    /// - Returns: true (all operations supported on Metal 4)
    public nonisolated func isSupported(for operation: AcceleratedOperation) -> Bool {
        // Metal 4 supports all operations via compute shaders
        switch operation {
        case .distanceComputation:
            // Distance calculations via L2DistanceKernel, CosineSimilarityKernel, etc.
            return true

        case .matrixMultiplication:
            // Matrix operations via MatrixMultiplyKernel, BatchMatrixKernel
            return true

        case .vectorNormalization:
            // Normalization via L2NormalizationKernel
            return true

        case .batchedOperations:
            // Batch processing via parallel Metal dispatch
            return true
        }
    }

    /// Perform hardware-accelerated computation using Metal 4
    ///
    /// This is a generic dispatch method for VectorCore protocol compliance.
    /// For optimal performance, prefer using the specialized kernel APIs directly:
    /// - `L2DistanceKernel` for distance operations
    /// - `MatrixMultiplyKernel` for matrix operations
    /// - `L2NormalizationKernel` for normalization
    ///
    /// - Parameters:
    ///   - operation: The operation to accelerate
    ///   - input: Operation-specific input data
    /// - Returns: Computed result of the same type as input
    public nonisolated func accelerate<T>(_ operation: AcceleratedOperation, input: T) async throws -> T {
        // This generic method serves as a VectorCore compatibility layer.
        // Actual computation should use strongly-typed kernel methods for
        // better type safety and performance.
        //
        // The input is returned unchanged here - callers should use the
        // appropriate kernel directly for actual acceleration.
        return input
    }
}

// MARK: - Context Factory

/// Factory for creating specialized Metal 4 contexts
public enum Metal4ContextFactory {

    /// Create context optimized for batch operations
    public static func createBatchOptimized() async throws -> Metal4Context {
        let config = Metal4Configuration(
            preferHighPerformanceDevice: true,
            maxBufferPoolMemory: 2 * 1024 * 1024 * 1024, // 2GB
            maxBuffersPerSize: 20,
            enableProfiling: false,
            maxCommandBufferCount: 5,
            residencySetCapacity: 1024
        )
        return try await Metal4Context(configuration: config)
    }

    /// Create context optimized for real-time operations
    public static func createRealTimeOptimized() async throws -> Metal4Context {
        let config = Metal4Configuration(
            preferHighPerformanceDevice: true,
            maxBufferPoolMemory: 512 * 1024 * 1024, // 512MB
            maxBuffersPerSize: 5,
            enableProfiling: false,
            maxCommandBufferCount: 2,
            residencySetCapacity: 256
        )
        return try await Metal4Context(configuration: config)
    }

    /// Create context for development/debugging
    public static func createDebug() async throws -> Metal4Context {
        let config = Metal4Configuration(
            preferHighPerformanceDevice: false,
            maxBufferPoolMemory: 256 * 1024 * 1024, // 256MB
            maxBuffersPerSize: 3,
            enableProfiling: true,
            maxCommandBufferCount: 2,
            residencySetCapacity: 128
        )
        return try await Metal4Context(configuration: config)
    }
}
