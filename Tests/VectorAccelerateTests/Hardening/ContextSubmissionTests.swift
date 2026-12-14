import XCTest
@preconcurrency import Metal
@testable import VectorAccelerate

final class ContextSubmissionTests: XCTestCase {
    private enum EncodeFailure: Error { case expected }

    func testChildRunnerExecutesSelectedTest() throws {
        guard let result = try ChildTestRun.run(
            selectors: ["FusedL2TopKTestSupportTests/testReferenceHelpersPadAndBound"],
            environment: [:], timeout: 30) else {
            throw XCTSkip("This runner cannot relaunch an XCTest child")
        }
        XCTAssertTrue(result.finished, result.output)
        XCTAssertEqual(result.exitStatus, 0, result.output)
        XCTAssertTrue(result.output.contains("Executed 1 test"), result.output)
        XCTAssertTrue(result.output.contains("testReferenceHelpersPadAndBound]' passed"), result.output)
    }

    /// A child timeout turns queue exhaustion into a failure instead of hanging the test suite.
    func testAContextServesMoreOperationsThanItsQueueHolds() async throws {
        guard ProcessInfo.processInfo.environment["VA_CHILD_ROLE"] == "context-load" else {
            guard let result = try ChildTestRun.run(
                selectors: ["ContextSubmissionTests/testAContextServesMoreOperationsThanItsQueueHolds"],
                environment: ["VA_CHILD_ROLE": "context-load"], timeout: 120) else {
                throw XCTSkip("This runner cannot relaunch an XCTest child")
            }
            XCTAssertTrue(result.finished, "Child timed out; \(result.lastStartedTest ?? "no test started")\n\(result.output)")
            XCTAssertEqual(result.exitStatus, 0, result.output)
            XCTAssertTrue(result.output.contains("Executed 1 test"), result.output)
            return
        }

        try await ShippedKernelContexts.forEach { context, library in
            let kernel = try await FusedL2TopKKernel(context: context)
            let fused = KNNFixture.exactIntegers(queryCount: 3, datasetCount: 32, dimension: 64, selfJoin: false, seed: 23)
            let twoPass = KNNFixture.exactIntegers(queryCount: 3, datasetCount: 32, dimension: 769, selfJoin: false, seed: 43)
            Self.stage("\(library): 256 neighbour searches")
            try await withThrowingTaskGroup(of: Void.self) { group in
                for i in 0..<256 {
                    group.addTask {
                        let fixture = i.isMultiple(of: 2) ? fused : twoPass
                        let k = i.isMultiple(of: 2) ? 8 : 9
                        let rows = KNNReference.exactSortedRows(fixture)
                        let result = try await kernel.findNearestNeighbors(queries: fixture.queries, dataset: fixture.dataset, k: k)
                        XCTAssertEqual(result.count, rows.count, library)
                        for q in rows.indices {
                            XCTAssertEqual(result[q].map(\.index), rows[q].prefix(k).map { Int($0.index) }, library)
                            XCTAssertEqual(result[q].map { $0.distance.bitPattern }, rows[q].prefix(k).map { $0.distance.bitPattern }, library)
                        }
                    }
                }
                try await group.waitForAll()
            }

            Self.stage("\(library): 256 reductions")
            let reduction = try await ParallelReductionKernel(context: context)
            try await withThrowingTaskGroup(of: Void.self) { group in
                for i in 0..<256 {
                    group.addTask {
                        var values = [Float](repeating: 2, count: 1025)
                        values[i] = -Float(i + 1)
                        let result = try await reduction.argMin(values)
                        XCTAssertEqual(result.index, i, library)
                        XCTAssertEqual(result.value.bitPattern, (-Float(i + 1)).bitPattern, library)
                    }
                }
                try await group.waitForAll()
            }

            Self.stage("\(library): 256 IVF searches")
            let fixture = IVFExactFixture(dimension: 64, seed: 23)
            let pipeline = try await IVFSearchPipeline(context: context, configuration: .init(numCentroids: 12, nprobe: 8, dimension: 64))
            let structure = try await pipeline.prepareIndexStructure(centroids: fixture.centroids, lists: fixture.lists, dimension: 64)
            let expected = fixture.expected(nprobe: 8, k: 5)
            try await withThrowingTaskGroup(of: Void.self) { group in
                for _ in 0..<256 {
                    group.addTask {
                        let result = try await pipeline.search(queries: fixture.queries, structure: structure, k: 5)
                        XCTAssertEqual(KNNBuffers.read(result.indices, as: UInt32.self, count: 15), expected.indices, library)
                        XCTAssertEqual(KNNBuffers.read(result.distances, as: Float.self, count: 15).map(\.bitPattern),
                                       expected.distances.map(\.bitPattern), library)
                    }
                }
                try await group.waitForAll()
            }

            // Exercise both public compute entry points; execute returns a value through its closure.
            for entry in ["executeAndWait", "execute"] {
                Self.stage("\(library): \(entry) throws and recovery")
                let failures = try await withThrowingTaskGroup(of: Int.self) { group in
                    for i in 0..<256 {
                        group.addTask {
                            do {
                                if entry == "execute" {
                                    let value = try await context.execute { _, _ in
                                        if i.isMultiple(of: 4) { throw EncodeFailure.expected }
                                        return i
                                    }
                                    XCTAssertEqual(value, i)
                                } else {
                                    try await context.executeAndWait { _, _ in
                                        if i.isMultiple(of: 4) { throw EncodeFailure.expected }
                                    }
                                }
                                return 0
                            } catch EncodeFailure.expected { return 1 }
                        }
                    }
                    var failures = 0
                    for try await failure in group { failures += failure }
                    return failures
                }
                XCTAssertEqual(failures, 64, library)
                try await Self.successfulSubmissions(context)
            }

            Self.stage("\(library): cancellation and recovery")
            await withTaskGroup(of: Void.self) { group in
                for _ in 0..<256 {
                    group.addTask {
                        do { try await context.executeAndWait { _, _ in } }
                        catch is CancellationError { }
                        catch { XCTFail("\(library): unexpected cancellation error \(error)") }
                    }
                }
                group.cancelAll()
            }
            try await Self.successfulSubmissions(context)
        }
    }

    /// A submitted operation must keep its caller alive until GPU completion, even after cancellation.
    func testCancellationAfterCommitWaitsForGPUCompletion() async throws {
        guard ProcessInfo.processInfo.environment["VA_CHILD_ROLE"] == "cancel-after-commit" else {
            guard let result = try ChildTestRun.run(
                selectors: ["ContextSubmissionTests/testCancellationAfterCommitWaitsForGPUCompletion"],
                environment: ["VA_CHILD_ROLE": "cancel-after-commit"], timeout: 30) else {
                throw XCTSkip("This runner cannot relaunch an XCTest child")
            }
            XCTAssertTrue(result.finished, result.output)
            XCTAssertEqual(result.exitStatus, 0, result.output)
            return
        }
        try await ShippedKernelContexts.forEach { context, library in
            for blit in [false, true] {
                let event = try XCTUnwrap(context.device.rawDevice.makeSharedEvent())
                defer { event.signaledValue = 1 }
                let blocker = try XCTUnwrap(context.makeCommandBufferUnsafe())
                blocker.encodeWaitForEvent(event, value: 1)
                blocker.commit()
                let finished = CompletionFlag()
                let (entered, signal) = AsyncStream<Void>.makeStream()
                let work = Task {
                    do {
                        if blit {
                            try await context.executeBlitAndWait { _, _ in
                                signal.yield(())
                                withUnsafeCurrentTask { $0?.cancel() }
                            }
                        } else {
                            try await context.executeAndWait { _, _ in
                                signal.yield(())
                                withUnsafeCurrentTask { $0?.cancel() }
                            }
                        }
                    } catch is CancellationError { }
                    catch { XCTFail("Unexpected error: \(error)") }
                    finished.set()
                }
                for await _ in entered { break }
                // The event prevents GPU completion, independent of the time the submission takes.
                try await Task.sleep(for: .milliseconds(50))
                XCTAssertFalse(finished.get(), "\(library), blit=\(blit): caller returned before GPU release")
                event.signaledValue = 1
                await work.value
                try await context.executeAndWait { _, _ in }
                XCTAssertTrue(finished.get())
            }
        }
    }

    private final class CompletionFlag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        func set() { lock.lock(); value = true; lock.unlock() }
        func get() -> Bool { lock.lock(); defer { lock.unlock() }; return value }
    }

    private static func successfulSubmissions(_ context: Metal4Context) async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            for _ in 0..<256 { group.addTask { try await context.executeAndWait { _, _ in } } }
            try await group.waitForAll()
        }
    }

    private static func stage(_ message: String) {
        FileHandle.standardOutput.write(Data("[context-load] \(message)\n".utf8))
    }

    /// Lexical guard for the public closure signatures and directly-created command buffers.
    /// commitAndWait is a submitting helper: its body commits without calling back into the context.
    /// Aliases and command-buffer ownership transferred to another function are outside this scan.
    static func suspensionLines(_ source: String, contextFile: Bool) -> [Int] {
        let text = SourceScan.mask(source)
        let ns = text as NSString
        var offsets: [Int] = []
        if contextFile {
            let declarations = try! NSRegularExpression(pattern: #"\bfunc\s+(execute|executeAndWait|executeBlitAndWait)(?:<[^>]*>)?\s*\("#)
            for match in SourceScan.matches(of: declarations, in: text) {
                var depth = 1
                var end = NSMaxRange(match.range)
                let start = end
                while end < ns.length && depth > 0 {
                    if ns.character(at: end) == 40 { depth += 1 }
                    if ns.character(at: end) == 41 { depth -= 1 }
                    end += 1
                }
                let signature = ns.substring(with: NSRange(location: start, length: end - start))
                if signature.range(of: #"\)\s*async\b"#, options: .regularExpression) != nil { offsets.append(match.range.location) }
            }
        } else {
            let creations = try! NSRegularExpression(pattern: #"\bmakeCommandBuffer(?:Unsafe)?\s*\(\s*\)"#)
            let binding = try! NSRegularExpression(pattern: #"\b(?:let|var)\s+(\w+)\s*(?::[^=\n]+)?=[^;{}\n]*$"#)
            for creation in SourceScan.matches(of: creations, in: text) {
                let prefix = ns.substring(to: creation.range.location)
                guard let declaration = SourceScan.matches(of: binding, in: prefix).last else { continue }
                let name = (prefix as NSString).substring(with: declaration.range(at: 1))
                let start = NSMaxRange(creation.range)
                var end = start, depth = 0
                while end < ns.length {
                    let character = ns.character(at: end)
                    if character == 123 { depth += 1 }
                    if character == 125 { depth -= 1; if depth < 0 { break } }
                    end += 1
                }
                let rest = ns.substring(with: NSRange(location: start, length: end - start))
                let commits = try! NSRegularExpression(pattern:
                    #"(?:await\s+)?\b"# + NSRegularExpression.escapedPattern(for: name) + #"\s*\.\s*commit(?:AndWait)?\s*\("#)
                let commit = SourceScan.matches(of: commits, in: rest).first
                let before = (rest as NSString).substring(to: commit?.range.location ?? (rest as NSString).length)
                if before.range(of: #"\bawait\b"#, options: .regularExpression) != nil { offsets.append(creation.range.location) }
            }
        }
        return offsets.map { SourceScan.line(ofUTF16Offset: $0, in: text) }
    }

    func testNothingSuspendsBetweenCreatingACommandBufferAndCommittingIt() throws {
        var hits: [String] = []
        for file in try SourceScan.files(under: "Sources", extension: "swift") {
            hits += Self.suspensionLines(file.source, contextFile: file.name == "Metal4Context.swift").map { "\(file.path):\($0)" }
        }
        XCTAssertTrue(hits.isEmpty, "Suspension before submission can exhaust the queue:\n\(hits.joined(separator: "\n"))")
    }

    func testSubmissionScannerFixtures() {
        XCTAssertEqual(Self.suspensionLines("let b = queue.makeCommandBuffer()!\na.commit()\nawait context.work()\nb.commit()", contextFile: false), [1])
        XCTAssertEqual(Self.suspensionLines("func execute<T: Sendable>(_ op: @Sendable (Buffer, Encoder) async throws -> T) async throws -> T {}", contextFile: true), [1])
        XCTAssertEqual(Self.suspensionLines("func executeAndWait(_ op: @Sendable (Buffer, Encoder) throws -> Void) async throws {}", contextFile: true), [])
        XCTAssertEqual(Self.suspensionLines("let cb = queue.makeCommandBuffer()!\nawait context.work()\ncb.commit()", contextFile: false), [1])
        XCTAssertEqual(Self.suspensionLines("let cb = context.makeCommandBufferUnsafe()!\nawait work()\nawait cb.commitAndWait()", contextFile: false), [1])
        XCTAssertEqual(Self.suspensionLines("let cb = await context.makeCommandBuffer()!\nawait cb.commitAndWait()", contextFile: false), [])
        XCTAssertEqual(Self.suspensionLines("let cb = queue.makeCommandBuffer()!\ncb.commit()\nawait work()", contextFile: false), [])
        XCTAssertEqual(Self.suspensionLines("let cb = queue.makeCommandBuffer()!\n// await work()\nlet s = \"await work()\"\ncb.commit()", contextFile: false), [])
    }
}
