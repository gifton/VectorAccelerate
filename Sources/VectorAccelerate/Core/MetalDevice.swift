//
//  MetalDevice.swift
//  VectorAccelerate
//
//  Enhanced Metal device management with capability detection
//

import Foundation
@preconcurrency import Metal
import VectorCore

/// Metal device capabilities detection
/// Renamed to avoid conflict with VectorCore.DeviceCapabilities
public struct MetalDeviceCapabilities: Sendable {
    public let hasUnifiedMemory: Bool
    public let maxThreadsPerThreadgroup: Int
    public let maxThreadgroupMemoryLength: Int
    public let maxBufferLength: Int
    public let supportsFloat16: Bool
    public let supportsBFloat16: Bool
    public let supportsSimdgroupMatrix: Bool
    public let supportsRaytracing: Bool
    public let recommendedMaxWorkingSetSize: Int
    public let registryID: UInt64
    
    init(device: any MTLDevice) {
        // Basic capabilities
        self.hasUnifiedMemory = device.hasUnifiedMemory
        self.registryID = device.registryID
        
        // Memory limits
        self.maxThreadsPerThreadgroup = device.maxThreadsPerThreadgroup.width
        self.maxBufferLength = device.maxBufferLength
        self.recommendedMaxWorkingSetSize = Int(device.recommendedMaxWorkingSetSize)
        
        // Threadgroup memory
        #if os(iOS) || os(tvOS) || os(visionOS)
        self.maxThreadgroupMemoryLength = 32768 // 32KB typical for iOS devices
        #elseif os(macOS)
        self.maxThreadgroupMemoryLength = 65536 // 64KB for macOS
        #else
        self.maxThreadgroupMemoryLength = 16384 // Conservative default
        #endif
        
        // Feature detection
        // Note: iOS 26+ / macOS 26+ is required (see Package.swift platform requirements)
        // All availability checks below are always true on supported platforms
        #if os(macOS)
        // Float16 support
        self.supportsFloat16 = device.supports32BitFloatFiltering

        // BFloat16 (Apple Silicon with apple8+ family)
        self.supportsBFloat16 = device.supportsFamily(.apple8)

        // Simdgroup matrix (Apple Silicon)
        self.supportsSimdgroupMatrix = device.supportsFamily(.apple7) ||
                                      device.supportsFamily(.apple8) ||
                                      device.supportsFamily(.apple9)

        // Raytracing (M1+ and some AMD GPUs)
        self.supportsRaytracing = device.supportsRaytracing

        #else // iOS, tvOS, visionOS

        self.supportsFloat16 = device.supports32BitFloatFiltering
        self.supportsBFloat16 = false

        self.supportsSimdgroupMatrix = device.supportsFamily(.apple7) ||
                                      device.supportsFamily(.apple8) ||
                                      device.supportsFamily(.apple9)

        self.supportsRaytracing = false
        #endif
    }
}

/// Enhanced Metal device wrapper with comprehensive capability detection
public actor MetalDevice {
    /// The underlying MTLDevice - exposed for factory creation
    /// Thread-safe for buffer creation and most operations
    public nonisolated let rawDevice: any MTLDevice

    // Alias for internal use
    private var device: any MTLDevice { rawDevice }

    public let capabilities: MetalDeviceCapabilities
    private var commandQueues: [any MTLCommandQueue] = []
    private let queueLock = NSLock()
    
    // Performance monitoring
    private var deviceUtilization: Double = 0.0
    private var lastSampleTime: Date = Date()
    
    // MARK: - Initialization

    public init(device: (any MTLDevice)? = nil) throws {
        guard let mtlDevice = device ?? MTLCreateSystemDefaultDevice() else {
            throw VectorError.metalNotAvailable()
        }

        self.rawDevice = mtlDevice
        self.capabilities = MetalDeviceCapabilities(device: mtlDevice)

        // Create initial command queue
        guard let queue = mtlDevice.makeCommandQueue() else {
            throw VectorError.deviceInitializationFailed("Failed to create command queue")
        }
        self.commandQueues = [queue]
    }
    
    // MARK: - Static Properties
    
    /// Check if Metal is available on this system
    public static var isAvailable: Bool {
        MTLCreateSystemDefaultDevice() != nil
    }
    
    /// Get all available Metal devices
    public static func availableDevices() -> [any MTLDevice] {
        #if os(macOS)
        return MTLCopyAllDevices()
        #else
        if let device = MTLCreateSystemDefaultDevice() {
            return [device]
        }
        return []
        #endif
    }
    
    // MARK: - Device Information
    
    public var name: String {
        device.name
    }
    
    #if os(macOS)
    public var isLowPower: Bool {
        device.isLowPower
    }

    public var isRemovable: Bool {
        device.isRemovable
    }

    public var isHeadless: Bool {
        device.isHeadless
    }

    public var location: MTLDeviceLocation {
        device.location
    }

    public var locationNumber: UInt64 {
        UInt64(device.locationNumber)
    }
    #endif
    
    public var maxThreadgroupMemoryLength: Int {
        capabilities.maxThreadgroupMemoryLength
    }
    
    public var maxBufferLength: Int {
        capabilities.maxBufferLength
    }
    
    // MARK: - Command Queue Management
    
    /// Get or create a command queue
    @preconcurrency
    public func getCommandQueue() -> any MTLCommandQueue {
        queueLock.lock()
        defer { queueLock.unlock() }
        
        // Return existing queue if available
        if let queue = commandQueues.first {
            return queue
        }
        
        // Create new queue if needed
        guard let queue = device.makeCommandQueue() else {
            fatalError("Failed to create command queue")
        }
        commandQueues.append(queue)
        return queue
    }
    
    /// Create a new dedicated command queue
    @preconcurrency
    public func makeCommandQueue(label: String? = nil) throws -> any MTLCommandQueue {
        guard let queue = device.makeCommandQueue() else {
            throw VectorError.deviceInitializationFailed("Failed to create command queue")
        }
        
        if let label = label {
            queue.label = label
        }
        
        queueLock.lock()
        commandQueues.append(queue)
        queueLock.unlock()
        
        return queue
    }
    
    // MARK: - Buffer Creation
    
    /// Create a buffer with data
    public func makeBuffer<T>(data: [T], options: MTLResourceOptions = []) -> (any MTLBuffer)? {
        let actualOptions = options.isEmpty ? getDefaultResourceOptions() : options
        let size = data.count * MemoryLayout<T>.stride
        
        return data.withUnsafeBytes { bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: size, options: actualOptions)
        }
    }
    
    /// Create an empty buffer
    public func makeBuffer(length: Int, options: MTLResourceOptions = []) -> (any MTLBuffer)? {
        let actualOptions = options.isEmpty ? getDefaultResourceOptions() : options
        return device.makeBuffer(length: length, options: actualOptions)
    }

    // MARK: - Zero-Copy Bridging (groundwork for VectorCore page-aligned storage)

    /// Host memory page size — the base alignment and length granularity that
    /// ``makeNoCopyBuffer(bytes:length:options:deallocator:)`` requires.
    public static var pageSize: Int { Int(getpagesize()) }

    /// Round `byteLength` up to a whole number of pages (the length `makeNoCopyBuffer` requires).
    public static func pageAlignedLength(_ byteLength: Int) -> Int {
        let p = pageSize
        return (byteLength + p - 1) & ~(p - 1)
    }

    /// Wrap an externally-owned, **page-aligned** memory region as an `MTLBuffer` with **no copy**
    /// (Apple Silicon UMA zero-copy via `makeBuffer(bytesNoCopy:)`).
    ///
    /// Returns `nil` when `bytes`/`length` don't meet the requirement — base page-aligned and
    /// `length` a multiple of the page size; callers then fall back to a staged copy. This is the
    /// groundwork for bridging a dependency's page-aligned storage (e.g. VectorCore's aligned/SoA
    /// buffers, per its BE3 Phase-4 alignment work) straight into Metal, skipping the
    /// candidate-database copy across the memory bus on large-batch GPU search.
    ///
    /// - Important: `bytes` must remain valid for the buffer's lifetime. Pass a `deallocator` if
    ///   Metal should free it when the buffer is released; otherwise the caller retains ownership.
    public nonisolated func makeNoCopyBuffer(
        bytes: UnsafeMutableRawPointer,
        length: Int,
        options: MTLResourceOptions = .storageModeShared,
        deallocator: (@Sendable (UnsafeMutableRawPointer, Int) -> Void)? = nil
    ) -> (any MTLBuffer)? {
        let p = Self.pageSize
        guard length > 0,
              Int(bitPattern: bytes) % p == 0,
              length % p == 0
        else {
            return nil
        }
        return rawDevice.makeBuffer(bytesNoCopy: bytes, length: length, options: options, deallocator: deallocator)
    }

    /// Create an empty buffer wrapped as `MetalBuffer` for Sendable crossing
    /// - Note: Defaults to `.float32` element type; `count` is computed as `length / 4`.
    public func makeMetalBuffer(length: Int, options: MTLResourceOptions = []) -> MetalBuffer? {
        let actualOptions = options.isEmpty ? getDefaultResourceOptions() : options
        guard let raw = device.makeBuffer(length: length, options: actualOptions) else { return nil }
        // Default to float32 semantics for count; callers can reinterpret as needed
        return MetalBuffer(buffer: raw, count: length / MemoryLayout<Float>.stride)
    }

    /// Create a buffer from data wrapped as `MetalBuffer` for Sendable crossing
    public func makeMetalBuffer<T>(data: [T], options: MTLResourceOptions = []) -> MetalBuffer? {
        let actualOptions = options.isEmpty ? getDefaultResourceOptions() : options
        let count = data.count
        let size = count * MemoryLayout<T>.stride

        return data.withUnsafeBytes { bytes in
            guard let raw = device.makeBuffer(bytes: bytes.baseAddress!, length: size, options: actualOptions) else {
                return nil
            }
            // Best-effort element type inference for common cases; default to float32
            let elementType: MetalElementType
            switch T.self {
            case is Float.Type: elementType = .float32
            case is UInt8.Type: elementType = .uint8
            case is Int32.Type: elementType = .int32
            case is UInt32.Type: elementType = .uint32
            default: elementType = .float32
            }
            return MetalBuffer(buffer: raw, count: count, elementType: elementType)
        }
    }
    
    /// Get default resource options based on device capabilities
    private func getDefaultResourceOptions() -> MTLResourceOptions {
        if capabilities.hasUnifiedMemory {
            // Apple Silicon - use shared memory
            return .storageModeShared
        } else {
            // Intel/AMD - use managed memory for automatic syncing
            #if os(macOS)
            return .storageModeManaged
            #else
            return .storageModeShared
            #endif
        }
    }
    
    // MARK: - Library Management
    
    /// Create a Metal library from source
    @preconcurrency
    public func makeLibrary(source: String) async throws -> any MTLLibrary {
        let options = MTLCompileOptions()
        options.mathMode = .fast
        options.languageVersion = .version3_0
        
        do {
            return try await withCheckedThrowingContinuation { continuation in
                device.makeLibrary(source: source, options: options) { library, error in
                    if let library = library {
                        continuation.resume(returning: library)
                    } else {
                        let error = error ?? VectorError.shaderCompilationFailed("Unknown error")
                        continuation.resume(throwing: error)
                    }
                }
            }
        } catch {
            throw VectorError.shaderCompilationFailed(error.localizedDescription)
        }
    }
    
    /// Get the default Metal library
    @preconcurrency
    public func getDefaultLibrary() throws -> any MTLLibrary {
        guard let library = device.makeDefaultLibrary() else {
            throw VectorError.shaderCompilationFailed("Failed to load default library")
        }
        return library
    }
    
    // MARK: - Pipeline State Creation
    
    /// Create a compute pipeline state
    ///
    /// Built through the descriptor entry (`MTLDevice.makeComputePipelineStateViaDescriptor`), like every
    /// pipeline in this library: Metal's function-only entry crashes under `MTL_SHADER_VALIDATION=1` alone.
    ///
    /// - Throws: `VectorError.pipelineCreationFailed` with Metal's description of the failure.
    @preconcurrency
    public func makeComputePipelineState(function: any MTLFunction) async throws -> any MTLComputePipelineState {
        try await makeComputePipelineStateViaDescriptor(function: function)
    }

    /// The same under the name the raw device's helper has, so that no call in `Sources/` is spelled
    /// `makeComputePipelineState(function:` (`PipelineCreationScanTests`, which cannot tell this wrapper's
    /// callers from callers of Metal's own entry).
    ///
    /// - Throws: `VectorError.pipelineCreationFailed` with Metal's description of the failure.
    func makeComputePipelineStateViaDescriptor(
        function: any MTLFunction,
        label: String? = nil
    ) async throws -> any MTLComputePipelineState {
        do {
            return try await device.makeComputePipelineStateViaDescriptor(function: function, label: label)
        } catch {
            throw VectorError.pipelineCreationFailed(error.localizedDescription)
        }
    }
    
    // MARK: - Performance Monitoring
    
    /// Update device utilization metrics
    public func updateUtilization(_ utilization: Double) {
        self.deviceUtilization = utilization
        self.lastSampleTime = Date()
    }
    
    /// Get current device utilization
    public func getUtilization() -> (utilization: Double, lastUpdate: Date) {
        (deviceUtilization, lastSampleTime)
    }
    
    // MARK: - Device Selection
    
    /// Select best device for computation
    public static func selectBestDevice() async throws -> MetalDevice {
        let devices = availableDevices()
        
        guard !devices.isEmpty else {
            throw VectorError.metalNotAvailable()
        }
        
        // Prefer high-performance discrete GPUs on macOS
        #if os(macOS)
        // Look for discrete GPU first
        if let discreteGPU = devices.first(where: { !$0.isLowPower && !$0.isHeadless }) {
            return try MetalDevice(device: discreteGPU)
        }
        #endif
        
        // Fall back to default device
        return try MetalDevice()
    }
    
    // MARK: - Internal Access

    /// Get the underlying MTLDevice (for internal use)
    @available(*, deprecated, renamed: "rawDevice", message: "Use rawDevice property instead")
    public func getDevice() -> any MTLDevice {
        device
    }

    /// Get the underlying device wrapped for explicit cross-actor usage
    public func getDeviceHandle() -> UnsafeSendable<any MTLDevice> {
        device.uncheckedSendable
    }

    // MARK: - Factory Creation

    /// Create a MetalBufferFactory for synchronous buffer operations
    ///
    /// The factory provides non-actor buffer creation, enabling synchronous operations
    /// without async overhead. Use this when you need direct buffer control.
    ///
    /// - Returns: A MetalBufferFactory using this device
    ///
    /// Example:
    /// ```swift
    /// let factory = metalDevice.makeBufferFactory()
    /// let buffer = factory.createBuffer(length: 4096) // Synchronous!
    /// ```
    public nonisolated func makeBufferFactory() -> MetalBufferFactory {
        MetalBufferFactory(device: rawDevice)
    }

    // MARK: - VectorCore Integration

    /// Convert this Metal device to VectorCore's ComputeDevice abstraction
    /// - Returns: ComputeDevice.gpu(index: 0) representing this Metal device
    public nonisolated func asComputeDevice() -> ComputeDevice {
        // For now, we always return GPU with index 0
        // In the future, could support multi-GPU systems by tracking device index
        return .gpu(index: 0)
    }

    /// Get VectorCore-compatible device information
    /// - Returns: Tuple with key capabilities that map to VectorCore's abstraction
    ///
    /// Note: VectorCore 0.4.0 has no device-capability type (its `DeviceCapabilities` was removed,
    /// upgrade row CB-02); this tuple is VectorAccelerate's own description of the Metal device.
    public func getVectorCoreCompatibleInfo() -> (
        maxParallelism: Int,
        availableMemory: Int?,
        hasUnifiedMemory: Bool,
        supportsFloat16: Bool
    ) {
        return (
            maxParallelism: capabilities.maxThreadsPerThreadgroup,
            availableMemory: capabilities.maxBufferLength,
            hasUnifiedMemory: capabilities.hasUnifiedMemory,
            supportsFloat16: capabilities.supportsFloat16
        )
    }

    /// Whether a Metal GPU is present on this system.
    ///
    /// A runtime check: `MTLCreateSystemDefaultDevice()` returns a device. VectorCore 0.3.3's
    /// `ComputeDevice.gpu().isAvailable` was a compile-time constant (`true` wherever Metal could be
    /// imported outside the simulator) and VectorCore 0.4.0 removes it (downstream upgrade row
    /// CB-02), so this is the single availability check behind every VectorAccelerate guard (`GPUAvailabilityGuardTests`).
    /// - Returns: true if a Metal device can be created on this system
    public static nonisolated func isGPUAvailable() -> Bool {
        isAvailable
    }

    // MARK: - Metal 4 Support

    /// Check if this device supports Metal 4
    public var supportsMetal4: Bool {
        let caps = Metal4Capabilities(device: rawDevice)
        return caps.supportsMetal4Core
    }

    /// Get Metal 4 specific capabilities
    public var metal4Capabilities: Metal4Capabilities {
        Metal4Capabilities(device: rawDevice)
    }

    /// Check if a specific Metal 4 feature is supported
    public func supports(_ feature: Metal4Feature) -> Bool {
        metal4Capabilities.supports(feature)
    }

    // MARK: - Metal 4 Factory Methods

    /// Create a ResidencyManager for Metal 4 explicit residency
    public func makeResidencyManager(initialCapacity: Int = 256) throws -> ResidencyManager {
        try ResidencyManager(device: rawDevice, initialCapacity: initialCapacity)
    }

    /// Create a shared event for Metal 4 synchronization
    public func makeSharedEvent() -> (any MTLSharedEvent)? {
        rawDevice.makeSharedEvent()
    }
}
