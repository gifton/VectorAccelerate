// Standalone probe, no VectorAccelerate code: why does an actor that submits Metal command buffers stop
// making progress once more than 64 operations are in flight?
//
// build:  swiftc -parse-as-library -Onone probe.swift -o probe-debug     (and -O for probe-release)
// usage:  probe <held | scoped | async-closure | sync-closure> [operations, default 200] [seconds before giving up, default 20] [loop iterations per kernel, default 0]
//
//   held    the operation keeps its command buffer alive across the completion wait and releases it only
//           when it is back on the actor (what Metal4Context.executeAndWait does at b3c19c1)
//   scoped  the operation's reference ends at commit; what it needs afterwards comes out of the completed
//           handler
import Foundation
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void probe_kernel(device float* out [[buffer(0)]], constant uint& spins [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    float acc = 0.0f;
    for (uint i = 0; i < spins; ++i) { acc += sin(float(i) * 0.001f + out[tid]); }
    out[tid] = 7.0f + acc;
}
"""

func makeLibrarySync(_ device: any MTLDevice) throws -> any MTLLibrary {
    try device.makeLibrary(source: source, options: nil)
}

func makePipelineSync(_ device: any MTLDevice, _ function: any MTLFunction) throws -> any MTLComputePipelineState {
    let descriptor = MTLComputePipelineDescriptor()
    descriptor.computeFunction = function
    return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
}

/// One value, delivered once, from a thread that is not the waiter's.
final class Ticket: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Double?
    private var waiter: CheckedContinuation<Double, Never>?

    func fulfil(_ newValue: Double) {
        lock.lock()
        if let waiter {
            self.waiter = nil
            lock.unlock()
            waiter.resume(returning: newValue)
        } else {
            value = newValue
            lock.unlock()
        }
    }

    func wait() async -> Double {
        await withCheckedContinuation { continuation in
            lock.lock()
            if let value {
                lock.unlock()
                continuation.resume(returning: value)
            } else {
                waiter = continuation
                lock.unlock()
            }
        }
    }
}

actor Submitter {
    let queue: any MTLCommandQueue
    let pipeline: any MTLComputePipelineState
    let event: any MTLSharedEvent
    var counter: UInt64 = 0
    var finished = 0
    var spins: UInt32 = 0
    func setSpins(_ value: UInt32) { spins = value }

    init(device: any MTLDevice, pipeline: any MTLComputePipelineState) {
        self.queue = device.makeCommandQueue()!
        self.pipeline = pipeline
        self.event = device.makeSharedEvent()!
    }

    private func encode(_ commandBuffer: any MTLCommandBuffer, _ out: any MTLBuffer) {
        let encoder = commandBuffer.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(out, offset: 0, index: 0)
        var spinCount = spins
        encoder.setBytes(&spinCount, length: 4, index: 1)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
    }

    func runHeld(_ out: any MTLBuffer) async {
        let commandBuffer = queue.makeCommandBuffer()!
        encode(commandBuffer, out)
        counter += 1
        let target = counter
        let event = self.event
        commandBuffer.addCompletedHandler { _ in event.signaledValue = target }
        commandBuffer.commit()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            self.event.notify(MTLSharedEventListener(dispatchQueue: .global()), atValue: target) { _, _ in
                continuation.resume()
            }
        }
        if commandBuffer.gpuEndTime >= 0 { finished += 1 }   // the reference is used after the wait
    }

    func runScoped(_ out: any MTLBuffer) async {
        let ticket = Ticket()
        do {
            let commandBuffer = queue.makeCommandBuffer()!
            encode(commandBuffer, out)
            commandBuffer.addCompletedHandler { completed in ticket.fulfil(completed.gpuEndTime) }
            commandBuffer.commit()
        }
        if await ticket.wait() >= 0 { finished += 1 }
    }

    /// What Metal4Context.executeAndWait does at b3c19c1: the encode closure is typed `async`, so awaiting it
    /// leaves the actor between creating the command buffer and committing it.
    func runAsyncClosure(_ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) async throws -> Void) async rethrows {
        let commandBuffer = queue.makeCommandBuffer()!
        let encoder = commandBuffer.makeComputeCommandEncoder()!
        try await operation(commandBuffer, encoder)
        encoder.endEncoding()
        counter += 1
        let target = counter
        let event = self.event
        commandBuffer.addCompletedHandler { _ in event.signaledValue = target }
        commandBuffer.commit()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            self.event.notify(MTLSharedEventListener(dispatchQueue: .global()), atValue: target) { _, _ in
                continuation.resume()
            }
        }
        if commandBuffer.gpuEndTime >= 0 { finished += 1 }
    }

    /// The same with a synchronous closure type: nothing can suspend between creation and commit.
    func runSyncClosure(_ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) throws -> Void) async rethrows {
        let commandBuffer = queue.makeCommandBuffer()!
        let encoder = commandBuffer.makeComputeCommandEncoder()!
        try operation(commandBuffer, encoder)
        encoder.endEncoding()
        counter += 1
        let target = counter
        let event = self.event
        commandBuffer.addCompletedHandler { _ in event.signaledValue = target }
        commandBuffer.commit()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            self.event.notify(MTLSharedEventListener(dispatchQueue: .global()), atValue: target) { _, _ in
                continuation.resume()
            }
        }
        if commandBuffer.gpuEndTime >= 0 { finished += 1 }
    }

    nonisolated func encodeInto(_ encoder: any MTLComputeCommandEncoder, _ out: any MTLBuffer, spins: UInt32) {
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(out, offset: 0, index: 0)
        var spinCount = spins
        encoder.setBytes(&spinCount, length: 4, index: 1)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }

    func finishedCount() -> Int { finished }
}

@main
struct Probe {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        let mode = arguments.first ?? "held"
        let operations = arguments.count > 1 ? Int(arguments[1]) ?? 200 : 200
        let patience = arguments.count > 2 ? Double(arguments[2]) ?? 20 : 20
        let spins = arguments.count > 3 ? UInt32(arguments[3]) ?? 0 : 0

        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
        let library = try makeLibrarySync(device)
        let pipeline = try makePipelineSync(device, library.makeFunction(name: "probe_kernel")!)
        let submitter = Submitter(device: device, pipeline: pipeline)
        await submitter.setSpins(spins)
        let outputs = (0..<operations).map { _ in device.makeBuffer(length: 4, options: .storageModeShared)! }
        for out in outputs { out.contents().storeBytes(of: Float(0), as: Float.self) }
        let began = Date()

        // A plain thread, so that the verdict does not depend on the pool the tasks run on.
        let watchdog = Thread {
            Thread.sleep(forTimeInterval: patience)
            print("\(mode) x\(operations) spins \(spins): NO PROGRESS after \(patience) s")
            exit(2)
        }
        watchdog.start()

        await withTaskGroup(of: Void.self) { group in
            for index in 0..<operations {
                let out = outputs[index]
                group.addTask {
                    switch mode {
                    case "held": await submitter.runHeld(out)
                    case "scoped": await submitter.runScoped(out)
                    case "async-closure":
                        await submitter.runAsyncClosure { _, encoder in submitter.encodeInto(encoder, out, spins: spins) }
                    case "sync-closure":
                        await submitter.runSyncClosure { _, encoder in submitter.encodeInto(encoder, out, spins: spins) }
                    default: fatalError("unknown mode \(mode)")
                    }
                }
            }
        }
        let wrong = outputs.filter { $0.contents().load(as: Float.self) == 0 }.count
        let seconds = String(format: "%.2f", Date().timeIntervalSince(began))
        print("\(mode) x\(operations) spins \(spins): finished \(await submitter.finishedCount()) in \(seconds) s, outputs not written \(wrong)")
        exit(wrong == 0 ? 0 : 1)
    }
}
