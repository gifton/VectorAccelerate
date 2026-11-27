//
//  AbsentBufferStandIn.swift
//  VectorAccelerate
//
//  What a kernel binds where its shader declares a buffer the caller did not supply.
//

import Metal

/// The content of a stand-in buffer.
///
/// A shader's buffer argument is always bound: Metal API validation aborts the process on a dispatch that
/// leaves a declared buffer unbound. When a caller passes nil for an optional buffer, and the shader has a
/// flag that tells it not to touch that buffer, the kernel binds one of these.
///
/// The shader never reads or writes it. The content is there for the case where it does so by mistake:
/// every 32-bit word is `pattern`, which is a NaN as a `Float32` and has no zero byte, so a wrong read
/// cannot produce something that looks like a result, and a wrong write is found by `isIntact`
/// (`OptionalBufferArgumentTests.testTheStandInForAnAbsentBufferIsPoison`).
enum AbsentBufferStandIn {

    /// A quiet NaN as a `Float32`; 127, 127, -1, 127 as bytes.
    static let pattern: UInt32 = 0x7FFF_7F7F

    /// Sixteen bytes: one `float4`, or four indices.
    static let byteCount: Int = 16

    /// Whether every word of `buffer` still holds `pattern`, that is, nothing has written it.
    /// `buffer` must be a stand-in from `MTLDevice.makeAbsentBufferStandIn`, whose storage is shared.
    static func isIntact(_ buffer: any MTLBuffer) -> Bool {
        let words = buffer.contents().bindMemory(to: UInt32.self, capacity: byteCount / MemoryLayout<UInt32>.size)
        return (0..<(byteCount / MemoryLayout<UInt32>.size)).allSatisfy { words[$0] == pattern }
    }
}

extension MTLDevice {

    /// A buffer to bind in place of one the caller did not supply. See `AbsentBufferStandIn`.
    func makeAbsentBufferStandIn(label: String) throws -> any MTLBuffer {
        let words = [UInt32](repeating: AbsentBufferStandIn.pattern,
                             count: AbsentBufferStandIn.byteCount / MemoryLayout<UInt32>.size)
        return try words.withUnsafeBytes { bytes in
            try makeBufferChecked(
                bytes: bytes.baseAddress!, length: AbsentBufferStandIn.byteCount,
                options: .storageModeShared, label: label)
        }
    }
}
