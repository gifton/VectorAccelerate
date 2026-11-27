//
//  CheckedBufferAllocation.swift
//  VectorAccelerate
//
//  Device buffers that are refused before Metal is asked for them.
//

import Metal

extension MTLDevice {

    /// A buffer of `length` bytes, or a thrown `VectorError.bufferAllocationFailed`.
    ///
    /// A length below 1 or above `maxBufferLength` is refused here, without a call into Metal. For such a
    /// request Metal returns nil when API validation is off and aborts the process when it is on
    /// (`MTL_DEBUG_LAYER=1`), so an unchecked request is a recoverable error in one setting and a crash in
    /// the other. The three device-limit tests of `FusedL2TopKRoutePolicyTests` request a buffer one row
    /// past the device's limit through this function; they can only fail under `MTL_DEBUG_LAYER=1`.
    ///
    /// `BufferAllocationScanTests` counts the direct `makeBuffer` calls that are left in `Sources/`, per
    /// file, and that count may only go down.
    func makeBufferChecked(length: Int, options: MTLResourceOptions, label: String) throws -> any MTLBuffer {
        guard length >= 1, length <= maxBufferLength,
              let buffer = makeBuffer(length: length, options: options) else {
            throw VectorError.bufferAllocationFailed(size: length)
        }
        buffer.label = label
        return buffer
    }

    /// A buffer holding a copy of `length` bytes at `bytes`, with the same checks.
    func makeBufferChecked(
        bytes: UnsafeRawPointer, length: Int, options: MTLResourceOptions, label: String
    ) throws -> any MTLBuffer {
        guard length >= 1, length <= maxBufferLength,
              let buffer = makeBuffer(bytes: bytes, length: length, options: options) else {
            throw VectorError.bufferAllocationFailed(size: length)
        }
        buffer.label = label
        return buffer
    }
}
