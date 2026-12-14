// Standalone probe, no VectorAccelerate code.
//
// Question: which of Metal's compute-pipeline entry points kill a process that runs with
// MTL_SHADER_VALIDATION=1 and without MTL_DEBUG_LAYER=1?
//
// Answer on macOS 27.0.1 (26A434), Apple M3 Max, three runs of three per mode:
//
//   mode                 what it calls                                              shader validation alone
//   async-function       try await makeComputePipelineState(function:)              crashes (signal 11)
//   handler-function     makeComputePipelineState(function:completionHandler:)      crashes (signal 11)
//   unused-descriptor    builds a descriptor, then awaits the function-only entry   crashes (signal 11)
//   sync-function        try makeComputePipelineState(function:)                    survives
//   sync-descriptor      try makeComputePipelineState(descriptor:options:reflection:) survives
//   async-descriptor     try await makeComputePipelineState(descriptor:options:)    survives
//   handler-descriptor   makeComputePipelineState(descriptor:options:completionHandler:) survives
//   async-library        try await makeLibrary(source:options:)                     survives
//   handler-library      makeLibrary(source:options:completionHandler:)             survives
//
// With MTL_DEBUG_LAYER=1 set as well, every mode survives. The crash is in objc_release while an
// autorelease pool drains on a Swift-concurrency thread, after the pipeline has been returned.
//
// This is why every pipeline in VectorAccelerate is built through
// MTLDevice.makeComputePipelineStateViaDescriptor (docs/stability/METAL-VALIDATION-CONTRACT.md).
// Run the probe again after an operating-system update before relying on the table.
//
// build:  swiftc -parse-as-library probe.swift -o probe
// run:    MTL_SHADER_VALIDATION=1 ./probe <mode> [count, default 32]
//         prints "<mode> x<count>: survived" and exits 0, or dies.
import Foundation
import Metal

let source = """
#include <metal_stdlib>
using namespace metal;
kernel void probe_kernel(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { out[tid] = 1.0f; }
"""

// Synchronous entry points, called from non-async functions so the compiler picks the sync overloads.
func makeSyncFromFunction(_ device: any MTLDevice, _ function: any MTLFunction) throws {
    _ = try device.makeComputePipelineState(function: function)
}

func makeSyncFromDescriptor(_ device: any MTLDevice, _ function: any MTLFunction) throws {
    let descriptor = MTLComputePipelineDescriptor()
    descriptor.computeFunction = function
    _ = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
}

func makeLibrarySync(_ device: any MTLDevice) throws -> any MTLLibrary {
    try device.makeLibrary(source: source, options: nil)
}

@main
struct Probe {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        let mode = arguments.first ?? "async-function"
        let count = arguments.count > 1 ? Int(arguments[1]) ?? 32 : 32
        guard let device = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
        let library = try makeLibrarySync(device)
        guard let function = library.makeFunction(name: "probe_kernel") else { fatalError("no function") }

        for _ in 0..<count {
            switch mode {
            case "sync-function":
                try makeSyncFromFunction(device, function)
            case "async-function":
                _ = try await device.makeComputePipelineState(function: function)
            case "sync-descriptor":
                try makeSyncFromDescriptor(device, function)
            case "async-descriptor":
                let descriptor = MTLComputePipelineDescriptor()
                descriptor.computeFunction = function
                _ = try await device.makeComputePipelineState(descriptor: descriptor, options: [])
            case "unused-descriptor":
                // What Metal4ShaderCompiler.compilePipeline(for:) does: builds a descriptor it never passes on,
                // then awaits the function-only entry.
                let descriptor = MTLComputePipelineDescriptor()
                descriptor.computeFunction = function
                descriptor.label = "probe"
                _ = try await device.makeComputePipelineState(function: function)
            case "handler-function":
                // The completion-handler form, as MetalDevice.makeComputePipelineState(function:) wraps it.
                _ = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<any MTLComputePipelineState, any Error>) in
                    device.makeComputePipelineState(function: function) { state, error in
                        if let state { continuation.resume(returning: state) } else { continuation.resume(throwing: error!) }
                    }
                }
            case "handler-descriptor":
                // The completion-handler form with a descriptor, as ArchivePipelineCache uses it.
                let descriptor = MTLComputePipelineDescriptor()
                descriptor.computeFunction = function
                _ = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<any MTLComputePipelineState, any Error>) in
                    device.makeComputePipelineState(descriptor: descriptor, options: []) { state, _, error in
                        if let state { continuation.resume(returning: state) } else { continuation.resume(throwing: error!) }
                    }
                }
            case "async-library":
                _ = try await device.makeLibrary(source: source, options: nil)
            case "handler-library":
                _ = try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<any MTLLibrary, any Error>) in
                    device.makeLibrary(source: source, options: nil) { library, error in
                        if let library { continuation.resume(returning: library) } else { continuation.resume(throwing: error!) }
                    }
                }
            default:
                fatalError("unknown mode \(mode)")
            }
        }

        // Give autorelease pools on the cooperative threads a chance to drain.
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<32 {
                group.addTask { try? await Task.sleep(nanoseconds: 2_000_000) }
            }
        }
        print("\(mode) x\(count): survived")
    }
}
