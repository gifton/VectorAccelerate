//
//  NeuralQuantizationKernel.swift
//  VectorAccelerate
//
//  Metal 4 Neural Quantization kernel with learned encoder/decoder.
//
//  Phase 4: ML Integration - Neural Quantization (P3)
//
//  Features:
//  - Learned encoder for dimensionality reduction to latent space
//  - INT8 quantization in latent space (better fidelity than raw quantization)
//  - Learned decoder for reconstruction
//  - Supports multiple encoder architectures (linear, ReLU-activated)
//  - TensorManager integration for weight loading/management
//
//  Key Advantages over Scalar Quantization:
//  - Learns data-specific compression that preserves semantic structure
//  - Latent space optimized for quantization (trained end-to-end)
//  - Better reconstruction quality for complex data distributions

import Accelerate
import Foundation
@preconcurrency import Metal
import QuartzCore
import VectorCore

// MARK: - Configuration

/// Configuration for neural quantization.
public struct Metal4NeuralQuantizationConfig: Sendable {
    /// Input dimension of vectors
    public let inputDimension: Int
    /// Latent dimension (typically smaller than input)
    public let latentDimension: Int
    /// Whether to use ReLU activation after encoding
    public let useActivation: Bool
    /// Whether to normalize latent vectors before quantization
    public let normalizeLatent: Bool

    public init(
        inputDimension: Int,
        latentDimension: Int,
        useActivation: Bool = true,
        normalizeLatent: Bool = false
    ) {
        self.inputDimension = inputDimension
        self.latentDimension = latentDimension
        self.useActivation = useActivation
        self.normalizeLatent = normalizeLatent
    }

    /// Common configuration: 768 -> 64 (high compression)
    public static func highCompression(inputDim: Int = 768) -> Metal4NeuralQuantizationConfig {
        Metal4NeuralQuantizationConfig(
            inputDimension: inputDim,
            latentDimension: 64,
            useActivation: true,
            normalizeLatent: true
        )
    }

    /// Common configuration: 768 -> 128 (balanced)
    public static func balanced(inputDim: Int = 768) -> Metal4NeuralQuantizationConfig {
        Metal4NeuralQuantizationConfig(
            inputDimension: inputDim,
            latentDimension: 128,
            useActivation: true,
            normalizeLatent: false
        )
    }

    /// Common configuration: 384 -> 64 (for smaller models like MiniLM)
    public static func miniLM() -> Metal4NeuralQuantizationConfig {
        Metal4NeuralQuantizationConfig(
            inputDimension: 384,
            latentDimension: 64,
            useActivation: true,
            normalizeLatent: false
        )
    }

    /// Code-payload compression ratio, excluding per-vector scale metadata.
    public var compressionRatio: Float {
        Float(inputDimension * MemoryLayout<Float>.size) /
        Float(latentDimension * MemoryLayout<Int8>.size)
    }
}

// MARK: - Parameters

/// Parameters for neural quantization kernel (matches Metal struct).
public struct NeuralQuantizationParameters: Sendable {
    public var numVectors: UInt32
    public var inputDimension: UInt32
    public var latentDimension: UInt32
    public var stride: UInt32
    public var useActivation: UInt8
    public var normalizeLatent: UInt8
    private var padding: (UInt8, UInt8) = (0, 0)

    public init(
        numVectors: Int,
        config: Metal4NeuralQuantizationConfig
    ) {
        self.numVectors = UInt32(numVectors)
        self.inputDimension = UInt32(config.inputDimension)
        self.latentDimension = UInt32(config.latentDimension)
        self.stride = UInt32(config.inputDimension)
        self.useActivation = config.useActivation ? 1 : 0
        self.normalizeLatent = config.normalizeLatent ? 1 : 0
    }
}

// NOTE (VA3-021): `TiledEncodeParameters` was deleted with the phantom tiled V1/V2
// encode family below — its only consumers. The shipping tiled path is
// `encodeTiledV3` (neural_encode_pass1 / neural_quantize_pass2), which takes
// standard `NeuralQuantizationParameters`.

// MARK: - Result Types

/// Result from neural encoding.
public struct Metal4NeuralEncodingResult: Sendable {
    /// Encoded latent vectors as INT8
    public let latentCodes: Data
    /// Number of vectors encoded
    public let numVectors: Int
    /// Latent dimension per vector
    public let latentDimension: Int
    /// Quantization scale for each vector, in the same row order as `latentCodes`.
    public let scales: [Float]

    /// Average scale for diagnostics only. Reconstruction requires `scales`.
    @available(*, deprecated, message: "Use scales for reconstruction; scale is only their average.")
    public var scale: Float {
        guard !scales.isEmpty else { return 0 }
        return Float(scales.reduce(0.0) { $0 + Double($1) } / Double(scales.count))
    }
    /// Encoding time
    public let encodingTime: TimeInterval

    /// INT8 code bytes per vector, excluding the separate Float32 scale.
    public var bytesPerVector: Int { latentDimension }

    /// INT8 code payload size, excluding the separate scale array.
    public var compressedSize: Int { latentCodes.count }
}

/// Metrics for neural quantization quality.
public struct Metal4NeuralQuantizationMetrics: Sendable {
    /// Mean Squared Error in reconstruction
    public let mse: Float
    /// Maximum absolute error
    public let maxError: Float
    /// Cosine similarity between original and reconstructed
    public let cosineSimilarity: Float
    /// Compression ratio achieved
    public let compressionRatio: Float
    /// Encoding throughput (vectors/second)
    public let encodingThroughput: Double
    /// Decoding throughput (vectors/second)
    public let decodingThroughput: Double

    /// Signal-to-Noise Ratio in dB
    public var snr: Float {
        mse > 0 ? -10 * log10(mse) : Float.infinity
    }
}

// MARK: - Kernel Implementation

/// Metal 4 Neural Quantization kernel with learned encoder/decoder.
///
/// Neural quantization uses learned transformations to achieve better compression
/// quality than scalar or product quantization. The encoder projects vectors to a
/// lower-dimensional latent space optimized for quantization, while the decoder
/// reconstructs vectors from quantized latent codes.
///
/// ## Architecture
///
/// ```
/// Input (D) → Encoder (D→L) → [ReLU] → Quantize → Latent (L, INT8)
/// Latent (L, INT8) → Dequantize → Decoder (L→D) → Output (D)
/// ```
///
/// ## Weight Format
///
/// - Encoder weights: [latentDim, inputDim] row-major float32
/// - Decoder weights: [inputDim, latentDim] row-major float32
/// - Optional bias terms: [latentDim] and [inputDim]
///
/// ## Usage
///
/// ```swift
/// let kernel = try await NeuralQuantizationKernel(context: context)
///
/// // Load pre-trained weights
/// try await kernel.loadWeights(
///     encoderURL: encoderWeightsURL,
///     decoderURL: decoderWeightsURL,
///     config: .balanced(inputDim: 768)
/// )
///
/// // Encode vectors to compact latent representation
/// let encoded = try await kernel.encode(vectors)
///
/// // Decode back to full vectors
/// let reconstructed = try await kernel.decode(encoded)
/// ```
///
/// ## Training Weights
///
/// Encoder/decoder weights should be trained with a reconstruction objective,
/// optionally with quantization-aware training for best results.
public final class NeuralQuantizationKernel: @unchecked Sendable, Metal4Kernel {

    // MARK: - Protocol Properties

    public let context: Metal4Context
    public let name: String = "NeuralQuantizationKernel"

    // MARK: - Pipelines

    private let encodePipeline: any MTLComputePipelineState
    private let decodePipeline: any MTLComputePipelineState
    private let encodeQuantizePipeline: any MTLComputePipelineState
    private let dequantizeDecodePipeline: any MTLComputePipelineState

    /// Optimized 2D decode pipelines for different threadgroup sizes
    private var optimizedDecodePipeline32: (any MTLComputePipelineState)?
    private var optimizedDecodePipeline64: (any MTLComputePipelineState)?
    private var optimizedDecodePipeline128: (any MTLComputePipelineState)?
    private var optimizedDecodePipeline256: (any MTLComputePipelineState)?

    /// Vectorized transposed decode pipeline (float4 ops + coalesced memory)
    private var optimizedDecodeTransposedPipeline: (any MTLComputePipelineState)?

    /// Specialized transposed decode pipelines for common dimensions
    private var optimizedDecode768_128Pipeline: (any MTLComputePipelineState)?
    private var optimizedDecode768_64Pipeline: (any MTLComputePipelineState)?
    private var optimizedDecode384_64Pipeline: (any MTLComputePipelineState)?

    /// Phase 5: Tiled GEMM Pass 1 (Full-D Register Loop)
    private var tiledEncodePass1Pipeline: (any MTLComputePipelineState)?
    /// Phase 5: Quantization Pass 2 (Normalize & Quantize)
    private var tiledQuantizePass2Pipeline: (any MTLComputePipelineState)?

    /// Best threadgroup size determined during initialization
    private let bestThreadgroupSize: Int

    /// Whether any optimized 2D decode kernel is available
    private let useOptimizedDecode: Bool

    /// Whether transposed decode kernel is available
    private let hasTransposedDecode: Bool

    // MARK: - Weight Management

    private let tensorManager: TensorManager
    private var currentConfig: Metal4NeuralQuantizationConfig?
    private var encoderWeights: TensorBuffer?
    private var decoderWeights: TensorBuffer?
    private var decoderWeightsTransposed: TensorBuffer?
    private let zeroEncoderBias: any MTLBuffer
    private var encoderBias: TensorBuffer?
    private var zeroDecoderBias: (any MTLBuffer)?
    private var decoderBias: TensorBuffer?

    // MARK: - Initialization

    /// Create a Metal 4 Neural Quantization kernel.
    ///
    /// - Parameter context: Metal 4 context for execution
    /// - Throws: `VectorError` if shader compilation fails
    public init(context: Metal4Context) async throws {
        self.context = context
        self.tensorManager = TensorManager(device: context.device.rawDevice)

        let library = try await context.shaderCompiler.getDefaultLibrary()

        guard let encodeFunc = library.makeFunction(name: "neural_encode_kernel"),
              let decodeFunc = library.makeFunction(name: "neural_decode_kernel"),
              let encodeQuantizeFunc = library.makeFunction(name: "neural_encode_quantize_kernel"),
              let dequantizeDecodeFunc = library.makeFunction(name: "neural_dequantize_decode_kernel") else {
            throw VectorError.shaderNotFound(
                name: "Neural quantization kernels. Ensure NeuralQuantization.metal is compiled."
            )
        }

        let device = context.device.rawDevice
        // Metal validation requires a bound buffer even though the shader permits
        // a null bias pointer. A zero bias preserves the no-bias quantizing result.
        let zeroBias = [Float](repeating: 0, count: Self.maxLatentDimension)
        guard let zeroEncoderBias = device.makeBuffer(bytes: zeroBias,
            length: zeroBias.count * MemoryLayout<Float>.stride, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: zeroBias.count * MemoryLayout<Float>.stride)
        }
        zeroEncoderBias.label = "NeuralQuantize.zeroEncoderBias"
        self.zeroEncoderBias = zeroEncoderBias
        self.encodePipeline = try await device.makeComputePipelineStateViaDescriptor(function: encodeFunc)
        self.decodePipeline = try await device.makeComputePipelineStateViaDescriptor(function: decodeFunc)
        self.encodeQuantizePipeline = try await device.makeComputePipelineStateViaDescriptor(function: encodeQuantizeFunc)
        self.dequantizeDecodePipeline = try await device.makeComputePipelineStateViaDescriptor(function: dequantizeDecodeFunc)

        // Try to load optimized 2D decode kernel variants
        var loadedAny = false

        // Load 32-thread variant
        if let func32 = library.makeFunction(name: "neural_dequantize_decode_2d_tg_kernel") {
            do {
                self.optimizedDecodePipeline32 = try await device.makeComputePipelineStateViaDescriptor(function: func32)
                loadedAny = true
            } catch {
                VectorLogDebug("Failed to compile 32-thread decode kernel: \(error)", category: "NeuralQuantization")
            }
        }

        // Load 64-thread variant
        if let func64 = library.makeFunction(name: "neural_dequantize_decode_2d_tg64_kernel") {
            do {
                self.optimizedDecodePipeline64 = try await device.makeComputePipelineStateViaDescriptor(function: func64)
                loadedAny = true
            } catch {
                VectorLogDebug("Failed to compile 64-thread decode kernel: \(error)", category: "NeuralQuantization")
            }
        }

        // Load 128-thread variant (empirically best performer)
        if let func128 = library.makeFunction(name: "neural_dequantize_decode_2d_tg128_kernel") {
            do {
                self.optimizedDecodePipeline128 = try await device.makeComputePipelineStateViaDescriptor(function: func128)
                loadedAny = true
            } catch {
                VectorLogDebug("Failed to compile 128-thread decode kernel: \(error)", category: "NeuralQuantization")
            }
        }

        // Load 256-thread variant
        if let func256 = library.makeFunction(name: "neural_dequantize_decode_2d_tg256_kernel") {
            do {
                self.optimizedDecodePipeline256 = try await device.makeComputePipelineStateViaDescriptor(function: func256)
                loadedAny = true
            } catch {
                VectorLogDebug("Failed to compile 256-thread decode kernel: \(error)", category: "NeuralQuantization")
            }
        }

        // Load vectorized transposed decode kernel (float4 ops + coalesced memory)
        var hasTransposed = false
        if let funcTransposed = library.makeFunction(name: "neural_dequantize_decode_2d_transposed_v2_kernel") {
            do {
                self.optimizedDecodeTransposedPipeline = try await device.makeComputePipelineStateViaDescriptor(function: funcTransposed)
                hasTransposed = true
                VectorLogDebug("Loaded vectorized transposed decode kernel", category: "NeuralQuantization")
            } catch {
                VectorLogDebug("Failed to compile transposed decode kernel: \(error)", category: "NeuralQuantization")
            }
        }

        // Load specialized transposed variants
        if let f768_128 = library.makeFunction(name: "neural_dequantize_decode_768_128_transposed_kernel") {
            self.optimizedDecode768_128Pipeline = try? await device.makeComputePipelineStateViaDescriptor(function: f768_128)
        }
        if let f768_64 = library.makeFunction(name: "neural_dequantize_decode_768_64_transposed_kernel") {
            self.optimizedDecode768_64Pipeline = try? await device.makeComputePipelineStateViaDescriptor(function: f768_64)
        }
        if let f384_64 = library.makeFunction(name: "neural_dequantize_decode_384_64_transposed_kernel") {
            self.optimizedDecode384_64Pipeline = try? await device.makeComputePipelineStateViaDescriptor(function: f384_64)
        }

        self.hasTransposedDecode = hasTransposed

        // NOTE (VA3-021): the optional loads for `neural_encode_tiled_kernel`,
        // `neural_encode_quantize_tiled_kernel`, and
        // `neural_encode_quantize_tiled_v2_kernel` were deleted — those kernels never
        // existed in any .metal file, so the pipelines were permanently nil, the
        // public tiled V1/V2 APIs always threw, and their tests skipped forever.
        // `ShaderLibraryCompletenessTests.testSwiftMakeFunctionLiteralsResolveToRealKernels`
        // closes the class. The shipping tiled encoder is encodeTiledV3 (Phase 5).

        // Load Phase 5 specialized 2-pass kernels
        if let p1 = library.makeFunction(name: "neural_encode_pass1"),
           let p2 = library.makeFunction(name: "neural_quantize_pass2") {
            self.tiledEncodePass1Pipeline = try? await device.makeComputePipelineStateViaDescriptor(function: p1)
            self.tiledQuantizePass2Pipeline = try? await device.makeComputePipelineStateViaDescriptor(function: p2)
        }

        self.useOptimizedDecode = loadedAny

        // Select best threadgroup size based on benchmark results:
        // 128 threads provides best throughput (~2.57x vs 32)
        // Fall back to smaller sizes if 128 isn't available
        if optimizedDecodePipeline128 != nil {
            self.bestThreadgroupSize = 128
        } else if optimizedDecodePipeline64 != nil {
            self.bestThreadgroupSize = 64
        } else if optimizedDecodePipeline256 != nil {
            self.bestThreadgroupSize = 256
        } else if optimizedDecodePipeline32 != nil {
            self.bestThreadgroupSize = 32
        } else {
            self.bestThreadgroupSize = 0  // Will use fallback 1D kernel
        }

        if loadedAny {
            let transposedStatus = hasTransposed ? ", transposed: enabled" : ""
            VectorLogDebug("Loaded optimized 2D neural decode kernels (best: \(bestThreadgroupSize) threads\(transposedStatus))", category: "NeuralQuantization")
        }
    }

    // MARK: - Warm Up

    public func warmUp() async throws {
        // Pipelines created in init
    }

    // MARK: - Weight Loading

    /// Load encoder and decoder weights from files.
    ///
    /// Weight format: binary float32, row-major.
    /// - Encoder: [latentDim, inputDim]
    /// - Decoder: [inputDim, latentDim]
    ///
    /// - Parameters:
    ///   - encoderURL: URL to encoder weight file
    ///   - decoderURL: URL to decoder weight file
    ///   - config: Neural quantization configuration
    /// VA3-011: every kernel in this family reconstructs the latent vector in a
    /// `float[128]` stack buffer; a larger latent would be silently truncated AND (in the
    /// quantize kernels) the truncated value becomes the codes row stride, scrambling the
    /// output layout. Guarded at every config entry point
    /// (CapabilityCapPolicyTests.testNeuralLatentDimOverCapThrows).
    public static let maxLatentDimension = 128

    private static func validateCapability(_ config: Metal4NeuralQuantizationConfig) throws {
        guard config.latentDimension <= Self.maxLatentDimension else {
            throw VectorError.invalidInput(
                "latentDimension \(config.latentDimension) exceeds the neural quantization kernel capability (max \(Self.maxLatentDimension))")
        }
    }

    public func loadWeights(
        encoderURL: URL,
        decoderURL: URL,
        config: Metal4NeuralQuantizationConfig
    ) async throws {
        try Self.validateCapability(config)
        let encoderShape = TensorShape.projection(
            inputDim: config.inputDimension,
            outputDim: config.latentDimension
        )
        let decoderShape = TensorShape.projection(
            inputDim: config.latentDimension,
            outputDim: config.inputDimension
        )

        encoderWeights = try await tensorManager.loadWeights(
            from: encoderURL,
            name: "neural_encoder",
            shape: encoderShape,
            dataType: .float32
        )

        decoderWeights = try await tensorManager.loadWeights(
            from: decoderURL,
            name: "neural_decoder",
            shape: decoderShape,
            dataType: .float32
        )

        // Create transposed decoder weights for coalesced memory access
        try await prepareDecoderResources()

        currentConfig = config
    }

    /// Load weights from Data objects.
    public func loadWeights(
        encoderData: Data,
        decoderData: Data,
        config: Metal4NeuralQuantizationConfig
    ) async throws {
        try Self.validateCapability(config)
        let encoderShape = TensorShape.projection(
            inputDim: config.inputDimension,
            outputDim: config.latentDimension
        )
        let decoderShape = TensorShape.projection(
            inputDim: config.latentDimension,
            outputDim: config.inputDimension
        )

        encoderWeights = try await tensorManager.loadWeights(
            from: encoderData,
            name: "neural_encoder",
            shape: encoderShape,
            dataType: .float32
        )

        decoderWeights = try await tensorManager.loadWeights(
            from: decoderData,
            name: "neural_decoder",
            shape: decoderShape,
            dataType: .float32
        )

        // Create transposed decoder weights for coalesced memory access
        try await prepareDecoderResources()

        currentConfig = config
    }

    /// Load weights from Float arrays.
    ///
    /// - Parameters:
    ///   - encoderWeights: Encoder weights [latentDim * inputDim], row-major
    ///   - decoderWeights: Decoder weights [inputDim * latentDim], row-major
    ///   - config: Neural quantization configuration
    public func loadWeights(
        encoderWeights: [Float],
        decoderWeights: [Float],
        config: Metal4NeuralQuantizationConfig
    ) async throws {
        try Self.validateCapability(config)
        let encoderShape = TensorShape.projection(
            inputDim: config.inputDimension,
            outputDim: config.latentDimension
        )
        let decoderShape = TensorShape.projection(
            inputDim: config.latentDimension,
            outputDim: config.inputDimension
        )

        self.encoderWeights = try await tensorManager.createTensor(
            from: encoderWeights,
            name: "neural_encoder",
            shape: encoderShape
        )

        self.decoderWeights = try await tensorManager.createTensor(
            from: decoderWeights,
            name: "neural_decoder",
            shape: decoderShape
        )

        // Create transposed decoder weights for coalesced memory access
        try await prepareDecoderResources()

        currentConfig = config
    }

    /// Create random weights for testing/initialization.
    ///
    /// Uses Xavier/Glorot initialization for proper scaling.
    public func createRandomWeights(
        config: Metal4NeuralQuantizationConfig
    ) async throws {
        try Self.validateCapability(config)
        encoderWeights = try await tensorManager.createRandomProjection(
            inputDim: config.inputDimension,
            outputDim: config.latentDimension,
            name: "neural_encoder"
        )

        decoderWeights = try await tensorManager.createRandomProjection(
            inputDim: config.latentDimension,
            outputDim: config.inputDimension,
            name: "neural_decoder"
        )

        // Create transposed decoder weights for coalesced memory access
        try await prepareDecoderResources()

        currentConfig = config
    }

    /// Prepare zero-bias storage and transposed decoder weights.
    ///
    /// The transposed layout [latentDim, inputDim] enables adjacent threads
    /// to read adjacent memory locations during decode, improving memory bandwidth.
    private func prepareDecoderResources() async throws {
        guard let decoderWeights = decoderWeights else { return }
        let outputDim = decoderWeights.shape.dimensions[0]
        let device = context.device.rawDevice
        guard outputDim > 0, outputDim <= device.maxBufferLength / MemoryLayout<Float>.stride else {
            throw VectorError.invalidInput("Neural decoder bias dimensions exceed the device limit")
        }
        let bytes = outputDim * MemoryLayout<Float>.stride
        guard let zeroBias = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw VectorError.bufferAllocationFailed(size: bytes)
        }
        memset(zeroBias.contents(), 0, bytes)
        zeroBias.label = "NeuralDecode.zeroDecoderBias"
        zeroDecoderBias = zeroBias

        guard hasTransposedDecode else {
            VectorLogDebug("Transposed decode kernel not available, skipping transpose", category: "NeuralQuantization")
            return
        }

        do {
            decoderWeightsTransposed = try await tensorManager.createTransposedTensor(
                from: decoderWeights,
                name: "neural_decoder_transposed"
            )
            VectorLogDebug("Created transposed decoder weights [\(decoderWeightsTransposed!.shape)]", category: "NeuralQuantization")
        } catch {
            VectorLogDebug("Failed to create transposed decoder weights: \(error)", category: "NeuralQuantization")
        }
    }

    /// Check if weights are loaded.
    public var hasWeights: Bool {
        encoderWeights != nil && decoderWeights != nil
    }

    /// Unload weights to free memory.
    public func unloadWeights() async {
        await tensorManager.unload(name: "neural_encoder")
        await tensorManager.unload(name: "neural_decoder")
        await tensorManager.unload(name: "neural_decoder_transposed")
        await tensorManager.unload(name: "encoder_bias")
        await tensorManager.unload(name: "decoder_bias")
        encoderWeights = nil
        decoderWeights = nil
        decoderWeightsTransposed = nil
        encoderBias = nil
        decoderBias = nil
        zeroDecoderBias = nil
        currentConfig = nil
    }

    // MARK: - Encode API

    /// Encode vectors to latent codes (float, not quantized).
    ///
    /// Useful for inspecting latent space before quantization. Missing model bias uses
    /// persistent zero storage. Latent widths above 128 or insufficient bias storage
    /// throw before encoder mutation; other raw tensor layouts remain caller-owned.
    @discardableResult
    public func encodeEncode(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        output: any MTLBuffer,
        parameters: NeuralQuantizationParameters
    ) throws -> Metal4EncodingResult {
        guard let encoderWeights = encoderWeights else {
            throw VectorError.invalidOperation("Encoder weights not loaded")
        }

        // Raw parameters can differ from the loaded model config. Bound the finite
        // fallback before changing the encoder; other raw tensor layouts remain caller-owned.
        let latentDimension = Int(parameters.latentDimension)
        guard latentDimension <= Self.maxLatentDimension else {
            throw VectorError.invalidInput(
                "latentDimension \(latentDimension) exceeds the neural quantization kernel capability (max \(Self.maxLatentDimension))")
        }
        let bias = encoderBias?.buffer ?? zeroEncoderBias
        guard bias.length >= latentDimension * MemoryLayout<Float>.stride else {
            throw VectorError.invalidInput("Encoder bias buffer is shorter than the latent dimension")
        }

        encoder.setComputePipelineState(encodePipeline)
        encoder.label = "NeuralEncode"

        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(encoderWeights.buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBuffer(bias, offset: 0, index: 3)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 4)

        // 2D dispatch: (numVectors, latentDim)
        let config = Metal4ThreadConfiguration.forDistanceKernel(
            numQueries: Int(parameters.numVectors),
            numDatabase: Int(parameters.latentDimension),
            pipeline: encodePipeline
        )

        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "neural_encode_kernel",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }

    /// Encode vectors and quantize to INT8 in one pass.
    @discardableResult
    public func encodeEncodeQuantize(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        output: any MTLBuffer,
        scale: any MTLBuffer,
        parameters: NeuralQuantizationParameters
    ) throws -> Metal4EncodingResult {
        guard let encoderWeights = encoderWeights else {
            throw VectorError.invalidOperation("Encoder weights not loaded")
        }

        encoder.setComputePipelineState(encodeQuantizePipeline)
        encoder.label = "NeuralEncodeQuantize"

        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(encoderWeights.buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBuffer(scale, offset: 0, index: 3)
        encoder.setBuffer(encoderBias?.buffer ?? zeroEncoderBias, offset: 0, index: 4)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 5)

        let numVectors = Int(parameters.numVectors)
        let config = Metal4ThreadConfiguration.linear(count: numVectors, pipeline: encodeQuantizePipeline)
        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "neural_encode_quantize_kernel",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }

    // NOTE (VA3-021): `encodeTiledEncode`, `encodeTiledEncodeQuantize`,
    // `encodeTiledEncodeQuantizeV2` and their `isTiled*Available` accessors were
    // deleted — the kernels they loaded never existed (see init note). Use
    // `encodeTiledV3` for tiled encoding.



    /// Phase 5: Encode vectors and quantize to INT8 using high-throughput 2-pass orchestration.
    ///
    /// This is the most advanced encoder in the library, using a Full-D register loop
    /// to eliminate global atomics and shared memory padding to break bank conflicts.
    ///
    /// - Parameters:
    ///   - commandBuffer: Metal command buffer
    ///   - input: Input vectors buffer [N, D]
    ///   - output: Output latent codes buffer [N, L] (INT8)
    ///   - scale: Output scales buffer [N] (Float)
    ///   - parameters: Standard neural quantization parameters
    public func encodeTiledV3(
        commandBuffer: any MTLCommandBuffer,
        input: any MTLBuffer,
        output: any MTLBuffer,
        scale: any MTLBuffer,
        parameters: NeuralQuantizationParameters
    ) async throws {
        guard let encoderWeights = encoderWeights else {
            throw VectorError.invalidOperation("Encoder weights not loaded")
        }

        guard let p1 = tiledEncodePass1Pipeline, let p2 = tiledQuantizePass2Pipeline else {
            throw VectorError.invalidOperation("Phase 5 kernels not available")
        }

        let numVectors = Int(parameters.numVectors)
        let inputDim = Int(parameters.inputDimension)
        let latentDim = Int(parameters.latentDimension)

        // 1. Dynamic Allocation for Intermediate Floats
        let intermediateSize = numVectors * latentDim * MemoryLayout<Float>.stride
        let intermediateToken = try await context.getBuffer(size: intermediateSize)
        intermediateToken.buffer.label = "TiledEncode.Intermediates"

        var n = UInt32(numVectors)
        var d = UInt32(inputDim)
        var l = UInt32(latentDim)
        var hasBias: UInt32 = encoderBias != nil ? 1 : 0
        var useActivation = UInt32(parameters.useActivation)
        var normalizeLatent = UInt32(parameters.normalizeLatent)

        // 2. PASS 1: Tiled GEMM
        guard let encoder1 = commandBuffer.makeComputeCommandEncoder() else {
            throw VectorError.encoderCreationFailed()
        }
        encoder1.setComputePipelineState(p1)
        encoder1.label = "TiledEncode.Pass1"

        encoder1.setBuffer(input, offset: 0, index: 0)
        encoder1.setBuffer(encoderWeights.buffer, offset: 0, index: 1)
        encoder1.setBuffer(encoderBias?.buffer ?? input, offset: 0, index: 2)
        encoder1.setBuffer(intermediateToken.buffer, offset: 0, index: 3)
        encoder1.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 4)
        encoder1.setBytes(&d, length: MemoryLayout<UInt32>.size, index: 5)
        encoder1.setBytes(&l, length: MemoryLayout<UInt32>.size, index: 6)
        encoder1.setBytes(&hasBias, length: MemoryLayout<UInt32>.size, index: 7)
        encoder1.setBytes(&useActivation, length: MemoryLayout<UInt32>.size, index: 8)

        // Topology: Exactly 256 threads perfectly map to the 32x32 Blocked Logic
        let threads1 = MTLSizeMake(256, 1, 1)
        let grid1 = MTLSizeMake((numVectors + 31) / 32, (latentDim + 31) / 32, 1)
        encoder1.dispatchThreadgroups(grid1, threadsPerThreadgroup: threads1)
        encoder1.endEncoding()

        // 3. PASS 2: Normalize & Quantize
        guard let encoder2 = commandBuffer.makeComputeCommandEncoder() else {
            throw VectorError.encoderCreationFailed()
        }
        encoder2.setComputePipelineState(p2)
        encoder2.label = "TiledEncode.Pass2"

        encoder2.setBuffer(intermediateToken.buffer, offset: 0, index: 0)
        encoder2.setBuffer(output, offset: 0, index: 1)
        encoder2.setBuffer(scale, offset: 0, index: 2)
        encoder2.setBytes(&n, length: MemoryLayout<UInt32>.size, index: 3)
        encoder2.setBytes(&l, length: MemoryLayout<UInt32>.size, index: 4)
        encoder2.setBytes(&normalizeLatent, length: MemoryLayout<UInt32>.size, index: 5)

        let wQ = p2.threadExecutionWidth
        let qThreadsX = min(256, ((latentDim + wQ - 1) / wQ) * wQ)
        encoder2.dispatchThreadgroups(MTLSizeMake(numVectors, 1, 1), 
                                     threadsPerThreadgroup: MTLSizeMake(qThreadsX, 1, 1))
        encoder2.endEncoding()

        // 4. Lifecycles
        intermediateToken.keepAlive(until: commandBuffer)
    }

    // MARK: - Decode API

    /// Decode latent codes (float) back to full vectors.
    @discardableResult
    public func encodeDecode(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        output: any MTLBuffer,
        parameters: NeuralQuantizationParameters
    ) throws -> Metal4EncodingResult {
        guard let decoderWeights = decoderWeights else {
            throw VectorError.invalidOperation("Decoder weights not loaded")
        }

        encoder.setComputePipelineState(decodePipeline)
        encoder.label = "NeuralDecode"

        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(decoderWeights.buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBuffer(decoderBias?.buffer ?? zeroDecoderBias, offset: 0, index: 3)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 4)

        // 2D dispatch: (numVectors, inputDim)
        let config = Metal4ThreadConfiguration.forDistanceKernel(
            numQueries: Int(parameters.numVectors),
            numDatabase: Int(parameters.inputDimension),
            pipeline: decodePipeline
        )

        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "neural_decode_kernel",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }

    /// Dequantize and decode in one pass.
    ///
    /// Prefers transposed weight kernel when available (coalesced memory access).
    /// Falls back to optimized 2D dispatch with best threadgroup size.
    @discardableResult
    public func encodeDequantizeDecode(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        scale: any MTLBuffer,
        output: any MTLBuffer,
        parameters: NeuralQuantizationParameters
    ) throws -> Metal4EncodingResult {
        // Prefer transposed kernel for best performance (coalesced memory access)
        if let transposedWeights = decoderWeightsTransposed,
           let transposedPipeline = optimizedDecodeTransposedPipeline {
            return try encodeDequantizeDecodeTransposed(
                into: encoder,
                input: input,
                scale: scale,
                output: output,
                parameters: parameters,
                transposedWeights: transposedWeights,
                pipeline: transposedPipeline
            )
        }

        // Fall back to non-transposed with best threadgroup size
        return try encodeDequantizeDecodeWithThreadgroupSize(
            into: encoder,
            input: input,
            scale: scale,
            output: output,
            parameters: parameters,
            threadgroupSize: bestThreadgroupSize
        )
    }

    /// Dequantize and decode using transposed weights with vectorized kernel.
    ///
    /// Uses float4 vectorization + coalesced memory access for optimal performance.
    /// Each thread computes 4 adjacent outputs; 32 threads = 128 outputs per threadgroup.
    private func encodeDequantizeDecodeTransposed(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        scale: any MTLBuffer,
        output: any MTLBuffer,
        parameters: NeuralQuantizationParameters,
        transposedWeights: TensorBuffer,
        pipeline: any MTLComputePipelineState
    ) throws -> Metal4EncodingResult {
        let numVectors = Int(parameters.numVectors)
        let outputDim = Int(parameters.inputDimension)
        let latentDim = Int(parameters.latentDimension)

        // Select the most optimized pipeline available for this dimension
        var activePipeline = pipeline
        var kernelName = "neural_dequantize_decode_2d_transposed_v2_kernel"

        if outputDim == 768 && latentDim == 128, let p = optimizedDecode768_128Pipeline {
            activePipeline = p
            kernelName = "neural_dequantize_decode_768_128_transposed_kernel"
        } else if outputDim == 768 && latentDim == 64, let p = optimizedDecode768_64Pipeline {
            activePipeline = p
            kernelName = "neural_dequantize_decode_768_64_transposed_kernel"
        } else if outputDim == 384 && latentDim == 64, let p = optimizedDecode384_64Pipeline {
            activePipeline = p
            kernelName = "neural_dequantize_decode_384_64_transposed_kernel"
        }

        encoder.setComputePipelineState(activePipeline)
        encoder.label = "NeuralDequantizeDecodeTransposed"

        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(scale, offset: 0, index: 1)
        encoder.setBuffer(transposedWeights.buffer, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBuffer(decoderBias?.buffer ?? zeroDecoderBias, offset: 0, index: 4)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 5)

        // Dispatch: 32 threads × 4 outputs/thread = 128 outputs per threadgroup
        let threadsPerThreadgroup = MTLSize(width: 1, height: 32, depth: 1)
        let outputsPerThreadgroup = 128
        let threadgroups = MTLSize(
            width: numVectors,
            height: (outputDim + outputsPerThreadgroup - 1) / outputsPerThreadgroup,
            depth: 1
        )

        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: kernelName,
            threadgroups: threadgroups,
            threadsPerThreadgroup: threadsPerThreadgroup
        )
    }

    /// Dequantize and decode with explicit threadgroup size selection.
    ///
    /// - Parameters:
    ///   - threadgroupSize: Number of outputs per threadgroup (32, 64, 128, or 256)
    @discardableResult
    public func encodeDequantizeDecodeWithThreadgroupSize(
        into encoder: any MTLComputeCommandEncoder,
        input: any MTLBuffer,
        scale: any MTLBuffer,
        output: any MTLBuffer,
        parameters: NeuralQuantizationParameters,
        threadgroupSize: Int
    ) throws -> Metal4EncodingResult {
        guard let decoderWeights = decoderWeights else {
            throw VectorError.invalidOperation("Decoder weights not loaded")
        }

        let numVectors = Int(parameters.numVectors)
        let outputDim = Int(parameters.inputDimension)

        // Select the appropriate pipeline based on threadgroup size
        let pipeline: (any MTLComputePipelineState)?
        let kernelName: String

        switch threadgroupSize {
        case 256:
            pipeline = optimizedDecodePipeline256
            kernelName = "neural_dequantize_decode_2d_tg256_kernel"
        case 128:
            pipeline = optimizedDecodePipeline128
            kernelName = "neural_dequantize_decode_2d_tg128_kernel"
        case 64:
            pipeline = optimizedDecodePipeline64
            kernelName = "neural_dequantize_decode_2d_tg64_kernel"
        case 32:
            pipeline = optimizedDecodePipeline32
            kernelName = "neural_dequantize_decode_2d_tg_kernel"
        default:
            pipeline = nil
            kernelName = "neural_dequantize_decode_kernel"
        }

        // Non-transposed float4 kernels require complete four-element latent blocks.
        // The original scalar kernel handles ragged latent rows without truncation.
        if parameters.latentDimension.isMultiple(of: 4), let optimizedPipeline = pipeline {
            encoder.setComputePipelineState(optimizedPipeline)
            encoder.label = "NeuralDequantizeDecode2D_\(threadgroupSize)"

            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(scale, offset: 0, index: 1)
            encoder.setBuffer(decoderWeights.buffer, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            encoder.setBuffer(decoderBias?.buffer ?? zeroDecoderBias, offset: 0, index: 4)

            var params = parameters
            encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 5)

            // Optimized 2D dispatch:
            // - threadgroup x = 1 vector
            // - threadgroup y = threadgroupSize output dims
            let threadsPerThreadgroup = MTLSize(width: 1, height: threadgroupSize, depth: 1)
            let threadgroups = MTLSize(
                width: numVectors,
                height: (outputDim + threadgroupSize - 1) / threadgroupSize,
                depth: 1
            )

            encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)

            return Metal4EncodingResult(
                pipelineName: kernelName,
                threadgroups: threadgroups,
                threadsPerThreadgroup: threadsPerThreadgroup
            )
        }

        // Fallback: Original 1D dispatch (one thread per vector)
        encoder.setComputePipelineState(dequantizeDecodePipeline)
        encoder.label = "NeuralDequantizeDecode"

        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(scale, offset: 0, index: 1)
        encoder.setBuffer(decoderWeights.buffer, offset: 0, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBuffer(decoderBias?.buffer ?? zeroDecoderBias, offset: 0, index: 4)

        var params = parameters
        encoder.setBytes(&params, length: MemoryLayout<NeuralQuantizationParameters>.size, index: 5)

        let config = Metal4ThreadConfiguration.linear(count: numVectors, pipeline: dequantizeDecodePipeline)
        encoder.dispatchThreadgroups(config.threadgroups, threadsPerThreadgroup: config.threadsPerThreadgroup)

        return Metal4EncodingResult(
            pipelineName: "neural_dequantize_decode_kernel",
            threadgroups: config.threadgroups,
            threadsPerThreadgroup: config.threadsPerThreadgroup
        )
    }

    // MARK: - High-Level API

    /// Encode vectors to quantized latent codes.
    ///
    /// - Parameter vectors: Input vectors [N, inputDim]
    /// - Returns: Encoding result with INT8 latent codes
    public func encode(_ vectors: [[Float]]) async throws -> Metal4NeuralEncodingResult {
        guard let config = currentConfig else {
            throw VectorError.invalidOperation("Weights not loaded. Call loadWeights first.")
        }

        guard !vectors.isEmpty else {
            throw VectorError.invalidInput("Empty input vectors")
        }

        let inputDim = vectors[0].count
        guard inputDim == config.inputDimension else {
            throw VectorError.countMismatch(expected: config.inputDimension, actual: inputDim)
        }

        guard vectors.allSatisfy({ $0.count == inputDim }), inputDim > 0,
              config.latentDimension > 0, inputDim <= Int(UInt32.max), vectors.count <= Int(UInt32.max),
              vectors.count <= context.device.rawDevice.maxBufferLength / MemoryLayout<Float>.stride / inputDim else {
            throw VectorError.invalidInput("Neural encoding requires rectangular, supported input dimensions")
        }

        let numVectors = vectors.count
        let latentDim = config.latentDimension

        // Use pooled buffers for temporary allocations (RAII auto-return)
        let flatInput = vectors.flatMap { $0 }
        let inputToken = try await checkedEncodingBuffer(size: flatInput.count * MemoryLayout<Float>.stride)
        flatInput.withUnsafeBytes { bytes in
            inputToken.buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        inputToken.buffer.label = "NeuralQuantize.input"

        // Output buffer (INT8)
        let outputSize = numVectors * latentDim
        let outputToken = try await checkedEncodingBuffer(size: outputSize)
        outputToken.buffer.label = "NeuralQuantize.output"

        // Scale buffer (one scale per vector)
        let scaleToken = try await checkedEncodingBuffer(size: numVectors * MemoryLayout<Float>.size)
        scaleToken.buffer.label = "NeuralQuantize.scale"

        let parameters = NeuralQuantizationParameters(
            numVectors: numVectors,
            config: config
        )

        let startTime = CACurrentMediaTime()

        try await context.executeAndWait { [self] _, encoder in
            try self.encodeEncodeQuantize(
                into: encoder,
                input: inputToken.buffer,
                output: outputToken.buffer,
                scale: scaleToken.buffer,
                parameters: parameters
            )
        }

        let encodingTime = CACurrentMediaTime() - startTime

        // Extract results
        let latentCodes = Data(bytes: outputToken.buffer.contents(), count: outputSize)
        let scalePtr = scaleToken.buffer.contents().bindMemory(to: Float.self, capacity: numVectors)
        let scales = Array(UnsafeBufferPointer(start: scalePtr, count: numVectors))

        // Tokens auto-return to pool when scope exits
        return Metal4NeuralEncodingResult(
            latentCodes: latentCodes,
            numVectors: numVectors,
            latentDimension: latentDim,
            scales: scales,
            encodingTime: encodingTime
        )
    }

    /// Decode quantized latent codes back to full vectors.
    ///
    /// - Parameter encoded: Encoding result from `encode()`
    /// - Returns: Reconstructed vectors [N, inputDim]
    public func decode(_ encoded: Metal4NeuralEncodingResult) async throws -> [[Float]] {
        guard let config = currentConfig else {
            throw VectorError.invalidOperation("Weights not loaded. Call loadWeights first.")
        }

        try validateEncodedResult(encoded, config: config)

        let numVectors = encoded.numVectors
        let inputDim = config.inputDimension

        // Use pooled buffers for temporary allocations (RAII auto-return)
        let inputToken = try await checkedEncodingBuffer(size: encoded.latentCodes.count)
        encoded.latentCodes.withUnsafeBytes { bytes in
            inputToken.buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        inputToken.buffer.label = "NeuralDequantize.input"

        let scaleToken = try await checkedEncodingBuffer(size: numVectors * MemoryLayout<Float>.size)
        scaleToken.buffer.label = "NeuralDequantize.scale"

        encoded.scales.withUnsafeBytes { bytes in
            scaleToken.buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }

        let outputSize = numVectors * inputDim * MemoryLayout<Float>.size
        let outputToken = try await checkedEncodingBuffer(size: outputSize)
        outputToken.buffer.label = "NeuralDequantize.output"

        let parameters = NeuralQuantizationParameters(
            numVectors: numVectors,
            config: config
        )

        try await context.executeAndWait { [self] _, encoder in
            try self.encodeDequantizeDecode(
                into: encoder,
                input: inputToken.buffer,
                scale: scaleToken.buffer,
                output: outputToken.buffer,
                parameters: parameters
            )
        }

        // Extract results using bulk copy (optimized memcpy-based initialization)
        let outputPtr = outputToken.buffer.contents().bindMemory(to: Float.self, capacity: numVectors * inputDim)
        var results: [[Float]] = []
        results.reserveCapacity(numVectors)
        for i in 0..<numVectors {
            let rowStart = outputPtr.advanced(by: i * inputDim)
            let row = Array(UnsafeBufferPointer(start: rowStart, count: inputDim))
            results.append(row)
        }

        // Tokens auto-return to pool when scope exits
        return results
    }

    /// Decode quantized latent codes to a flat contiguous array.
    ///
    /// This is significantly faster than `decode()` when you don't need
    /// the nested array structure. The output is row-major:
    /// `[v0d0, v0d1, ..., v0dN, v1d0, v1d1, ..., v1dN, ...]`
    ///
    /// - Parameter encoded: Encoding result from `encode()`
    /// - Returns: Flat array of reconstructed values [N * inputDim]
    public func decodeFlat(_ encoded: Metal4NeuralEncodingResult) async throws -> [Float] {
        guard let config = currentConfig else {
            throw VectorError.invalidOperation("Weights not loaded. Call loadWeights first.")
        }

        try validateEncodedResult(encoded, config: config)

        let numVectors = encoded.numVectors
        let inputDim = config.inputDimension

        // Use pooled buffers for temporary allocations (RAII auto-return)
        let inputToken = try await checkedEncodingBuffer(size: encoded.latentCodes.count)
        encoded.latentCodes.withUnsafeBytes { bytes in
            inputToken.buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        inputToken.buffer.label = "NeuralDequantizeFlat.input"

        let scaleToken = try await checkedEncodingBuffer(size: numVectors * MemoryLayout<Float>.size)
        scaleToken.buffer.label = "NeuralDequantizeFlat.scale"

        encoded.scales.withUnsafeBytes { bytes in
            scaleToken.buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }

        let outputSize = numVectors * inputDim * MemoryLayout<Float>.size
        let outputToken = try await checkedEncodingBuffer(size: outputSize)
        outputToken.buffer.label = "NeuralDequantizeFlat.output"

        let parameters = NeuralQuantizationParameters(
            numVectors: numVectors,
            config: config
        )

        try await context.executeAndWait { [self] _, encoder in
            try self.encodeDequantizeDecode(
                into: encoder,
                input: inputToken.buffer,
                scale: scaleToken.buffer,
                output: outputToken.buffer,
                parameters: parameters
            )
        }

        // Single bulk copy for flat result (maximum performance)
        let outputPtr = outputToken.buffer.contents().bindMemory(to: Float.self, capacity: numVectors * inputDim)
        // Tokens auto-return to pool when scope exits
        return Array(UnsafeBufferPointer(start: outputPtr, count: numVectors * inputDim))
    }

    private func validateEncodedResult(_ encoded: Metal4NeuralEncodingResult,
                                       config: Metal4NeuralQuantizationConfig) throws {
        let n = encoded.numVectors, l = encoded.latentDimension, d = config.inputDimension
        let maxElements = context.device.rawDevice.maxBufferLength / MemoryLayout<Float>.stride
        guard n > 0, n <= Int(UInt32.max), l > 0, l == config.latentDimension,
              l <= Self.maxLatentDimension, d > 0, d <= Int(UInt32.max),
              n <= maxElements / d, n <= Int.max / l,
              encoded.scales.count == n, encoded.latentCodes.count == n * l else {
            throw VectorError.invalidInput("Neural result dimensions, codes, and per-vector scales must match the loaded model")
        }
    }

    /// Pool requests can exceed the largest bucket. Validate actual storage before
    /// any high-level encode/decode copy or dispatch, not just the requested size.
    private func checkedEncodingBuffer(size: Int) async throws -> BufferToken {
        guard size > 0, size <= context.device.rawDevice.maxBufferLength else {
            throw VectorError.invalidInput("Neural encoding buffer size exceeds the device limit")
        }
        let token = try await context.getBuffer(size: size)
        guard token.buffer.length >= size else {
            throw VectorError.bufferAllocationFailed(size: size)
        }
        return token
    }

    /// Encode and decode with quality metrics.
    ///
    /// - Parameter vectors: Input vectors to quantize
    /// - Returns: Tuple of reconstructed vectors and quality metrics
    public func encodeDecodeWithMetrics(
        _ vectors: [[Float]]
    ) async throws -> (reconstructed: [[Float]], metrics: Metal4NeuralQuantizationMetrics) {
        guard let config = currentConfig else {
            throw VectorError.invalidOperation("Weights not loaded. Call loadWeights first.")
        }

        let encodeStart = CACurrentMediaTime()
        let encoded = try await encode(vectors)
        let encodeTime = CACurrentMediaTime() - encodeStart

        let decodeStart = CACurrentMediaTime()
        let reconstructed = try await decode(encoded)
        let decodeTime = CACurrentMediaTime() - decodeStart

        // Compute metrics
        var mse: Float = 0
        var maxError: Float = 0
        var dotSum: Float = 0
        var normOrigSum: Float = 0
        var normReconSum: Float = 0

        for (orig, recon) in zip(vectors, reconstructed) {
            var dot: Float = 0
            var normOrig: Float = 0
            var normRecon: Float = 0

            for (o, r) in zip(orig, recon) {
                let error = abs(o - r)
                mse += error * error
                maxError = max(maxError, error)

                dot += o * r
                normOrig += o * o
                normRecon += r * r
            }

            dotSum += dot
            normOrigSum += normOrig
            normReconSum += normRecon
        }

        let totalElements = Float(vectors.count * vectors[0].count)
        mse /= totalElements

        let cosineSim = dotSum / (sqrt(normOrigSum) * sqrt(normReconSum) + 1e-8)

        let compressionRatio = config.compressionRatio

        let metrics = Metal4NeuralQuantizationMetrics(
            mse: mse,
            maxError: maxError,
            cosineSimilarity: cosineSim,
            compressionRatio: compressionRatio,
            encodingThroughput: Double(vectors.count) / encodeTime,
            decodingThroughput: Double(vectors.count) / decodeTime
        )

        return (reconstructed, metrics)
    }

    // MARK: - Statistics

    /// Get tensor manager statistics.
    public func getTensorStatistics() async -> TensorManagerStatistics {
        await tensorManager.getStatistics()
    }
}
