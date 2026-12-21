//
//  ConcurrencyShims.swift
//  VectorAccelerate
//
//  Centralized shims for Swift 6 sendability with Metal/MPS/Accelerate.
//  - Applies @preconcurrency imports to tame strict checks for SDK modules
//  - Provides an UnsafeSendable wrapper for rare cross-actor handle passing
//  - Adds convenience properties to mark Metal handles as unchecked sendable
//

@preconcurrency import Metal
import Synchronization
import VectorCore
#if canImport(MetalKit)
import MetalKit
#endif
#if canImport(MetalPerformanceShaders)
import MetalPerformanceShaders
#endif
#if canImport(Accelerate)
@preconcurrency import Accelerate
#endif

// Generic wrapper to explicitly opt-in to cross-actor passing of non-Sendable values.
// Use sparingly and ensure no concurrent use from multiple tasks.
@frozen
public struct UnsafeSendable<T>: @unchecked Sendable {
    public let value: T
    public init(_ value: T) { self.value = value }
}

// Convenience properties for common Metal handles to opt-in when absolutely necessary.
// Prefer keeping Metal objects actor-confined instead of using these.
public extension MTLDevice {
    var uncheckedSendable: UnsafeSendable<any MTLDevice> { .init(self) }
}

public extension MTLCommandQueue {
    var uncheckedSendable: UnsafeSendable<any MTLCommandQueue> { .init(self) }
}

public extension MTLCommandBuffer {
    var uncheckedSendable: UnsafeSendable<any MTLCommandBuffer> { .init(self) }

    /// Commits the command buffer and waits for GPU completion.
    /// The completion handler is registered BEFORE commit to avoid race conditions.
    /// This wait alone does not report failure. Check the command error before using outputs.
    func commitAndWait() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            self.addCompletedHandler { _ in
                continuation.resume()
            }
            self.commit()
        }
    }
}

struct CommandCompletion: Sendable {
    let status: MTLCommandBufferStatus
    let error: (any Error)?

    typealias Handler = @Sendable (CommandCompletion) -> Void

    /// The event waits check cancellation after command failure. Value-returning waits
    /// preserve their original cancellation policy (CommandPublicationTests).
    func validate(checkCancellation: Bool) throws {
        if let error {
            throw VectorError.computeFailed(reason: error.localizedDescription)
        }
        guard status == .completed else {
            throw VectorError.computeFailed(reason: "Unexpected command buffer status \(status.rawValue)")
        }
        if checkCancellation { try Task.checkCancellation() }
    }

    /// Register and submit synchronously. Only completion can release the waiter, even
    /// after cancellation. Read back on the awaiting task, outside the callback and lock.
    static func submit<Value>(
        _ submit: (@escaping Handler) -> Void,
        readback: () -> Value
    ) async throws -> Value {
        let completion: CommandCompletion = await withCheckedContinuation { continuation in
            let pending = Mutex<CheckedContinuation<CommandCompletion, Never>?>(continuation)
            submit { outcome in
                let waiter = pending.withLock { current in
                    defer { current = nil }
                    return current
                }
                waiter?.resume(returning: outcome)
            }
        }
        try completion.validate(checkCancellation: false)
        return readback()
    }
}

extension MTLCommandBuffer {
    func commitAndWait<Value>(readback: () -> Value) async throws -> Value {
        try await CommandCompletion.submit({ notify in
            addCompletedHandler { buffer in
                notify(CommandCompletion(status: buffer.status, error: buffer.error))
            }
            commit()
        }, readback: readback)
    }
}

public extension MTLBuffer {
    var uncheckedSendable: UnsafeSendable<any MTLBuffer> { .init(self) }
}

public extension MTLTexture {
    var uncheckedSendable: UnsafeSendable<any MTLTexture> { .init(self) }
}

public extension MTLComputePipelineState {
    var uncheckedSendable: UnsafeSendable<any MTLComputePipelineState> { .init(self) }
}

