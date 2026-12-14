//
//  ComputePipelineFactory.swift
//  VectorAccelerate
//
//  The one way this library builds a compute pipeline.
//

import Metal

extension MTLDevice {

    /// Builds a compute pipeline for `function` through Metal's descriptor entry.
    ///
    /// Every pipeline in `Sources/` is built here and not through `makeComputePipelineState(function:)`.
    /// On macOS 27.0.1 (26A434) the awaited and the completion-handler forms of that entry crash the
    /// process when `MTL_SHADER_VALIDATION=1` is set and `MTL_DEBUG_LAYER=1` is not; the descriptor entry
    /// does not. `Scripts/probes/shader-validation-pipeline-entry/probe.swift` shows it without any code of
    /// this library, and `docs/stability/METAL-VALIDATION-CONTRACT.md` has the table.
    ///
    /// `PipelineCreationScanTests.testNoPipelineIsBuiltThroughTheFunctionOnlyEntry` keeps the other spelling
    /// out of `Sources/`. `PipelineCreationScanTests.testDescriptorEntryBuildsTheSamePipelineAsTheFunctionEntry`
    /// checks, for every kernel of every shipped library, that the two entries report the same
    /// `maxTotalThreadsPerThreadgroup`, `threadExecutionWidth` and `staticThreadgroupMemoryLength`.
    ///
    /// - Parameters:
    ///   - function: The kernel function.
    ///   - label: A label for the pipeline, shown by Metal's tools. None when nil.
    func makeComputePipelineStateViaDescriptor(
        function: any MTLFunction,
        label: String? = nil
    ) async throws -> any MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = function
        if let label { descriptor.label = label }
        let (pipeline, _) = try await makeComputePipelineState(descriptor: descriptor, options: [])
        return pipeline
    }
}
