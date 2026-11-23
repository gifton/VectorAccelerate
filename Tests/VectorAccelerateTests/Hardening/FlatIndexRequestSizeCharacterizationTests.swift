//
//  FlatIndexRequestSizeCharacterizationTests.swift
//  VectorAccelerateTests
//
//  CHARACTERIZATION, NOT A CONTRACT. These tests pin a known defect so that a change next to it cannot
//  move it unnoticed.
//
//  The flat index asks the nearest-neighbour kernel for more than the caller's `k`:
//    - unfiltered and batch search request `min(k + deletedCount, allocatedSlots)`;
//    - filtered search starts at `min(2k, allocatedSlots)` and doubles.
//  The kernel serves at most 128 neighbours, so the request throws once it passes 128 — for `k = 1` after 128
//  deletions, and at once for a filtered `k` of 65. Deletion is lazy; nothing but an explicit `compact()`
//  lowers `deletedCount`.
//
//  The owner decided on 18 November 2026 that this is fixed by the commissioned nearest-neighbour redesign,
//  not before. Until then the routing work around the kernel must leave these searches exactly as they are.
//  When the redesign lands, its two acceptance cases (128 deleted slots searched with k = 1; a filtered
//  search with k = 65) are the throwing cases below, and these tests are inverted on purpose.
//

import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

@available(macOS 26.0, iOS 26.0, tvOS 26.0, visionOS 3.0, *)
final class FlatIndexRequestSizeCharacterizationTests: XCTestCase {

    /// A flat index of dimension 4 holding rows `[i, 0, 0, 0]` for `i` in `0..<130`, in insertion order.
    private func makeIndex() async throws -> (index: AcceleratedVectorIndex, handles: [VectorHandle]) {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let index = try await AcceleratedVectorIndex(configuration: .flat(dimension: 4, capacity: 200))
        var handles: [VectorHandle] = []
        for i in 0..<130 {
            handles.append(try await index.insert([Float(i), 0, 0, 0]))
        }
        return (index, handles)
    }

    private func assertThrowsInvalidInput(
        mentioning fragment: String,
        _ what: String,
        file: StaticString = #filePath, line: UInt = #line,
        _ operation: () async throws -> Void
    ) async {
        do {
            try await operation()
            XCTFail("\(what) did not throw", file: file, line: line)
        } catch let IndexError.invalidInput(message) {
            XCTAssertTrue(message.contains(fragment), "\(what): \(message)", file: file, line: line)
        } catch {
            XCTFail("\(what) threw \(error), not IndexError.invalidInput", file: file, line: line)
        }
    }

    func testUnfilteredSearchThrowsOnceKPlusDeletedCountPasses128() async throws {
        let (index, handles) = try await makeIndex()

        // 127 deleted: the request is min(1 + 127, 130) = 128 neighbours, which the kernel serves.
        for handle in handles[0..<127] { try await index.remove(handle) }
        let served = try await index.search(query: [129, 0, 0, 0], k: 1)
        XCTAssertEqual(served.count, 1)
        XCTAssertEqual(served.results.first?.id, handles[129])
        XCTAssertEqual(served.results.first?.distance, 0)

        // 128 deleted: the request is 129 neighbours.
        try await index.remove(handles[127])
        await assertThrowsInvalidInput(mentioning: "129", "search with k = 1 after 128 deletions") {
            _ = try await index.search(query: [129, 0, 0, 0], k: 1)
        }
    }

    func testBatchSearchThrowsOnceKPlusDeletedCountPasses128() async throws {
        let (index, handles) = try await makeIndex()
        let queries: [[Float]] = [[129, 0, 0, 0], [128, 0, 0, 0]]

        for handle in handles[0..<127] { try await index.remove(handle) }
        let served = try await index.search(queries: queries, k: 1)
        XCTAssertEqual(served.count, 2)
        XCTAssertEqual(served.map(\.count), [1, 1])
        XCTAssertEqual(served.map { $0.results.first?.id }, [handles[129], handles[128]])

        try await index.remove(handles[127])
        await assertThrowsInvalidInput(mentioning: "129", "batch search with k = 1 after 128 deletions") {
            _ = try await index.search(queries: queries, k: 1)
        }
    }

    func testFilteredSearchThrowsAtOnceForK65() async throws {
        let (index, handles) = try await makeIndex()

        // k = 64: the first request is min(128, 130) = 128 neighbours.
        let served = try await index.search(query: [0, 0, 0, 0], k: 64) { _, _ in true }
        XCTAssertEqual(served.count, 64)
        XCTAssertEqual(served.results.map(\.id), Array(handles[0..<64]))

        // k = 65: the first request is min(130, 130) = 130 neighbours.
        await assertThrowsInvalidInput(mentioning: "130", "filtered search with k = 65") {
            _ = try await index.search(query: [0, 0, 0, 0], k: 65) { _, _ in true }
        }
    }
}
