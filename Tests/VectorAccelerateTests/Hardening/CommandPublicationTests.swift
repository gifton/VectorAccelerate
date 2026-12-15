import XCTest
import Metal
import Synchronization
import VectorCore
@testable import VectorAccelerate

/// Only host values cross the callback. No queue, encoder, BufferPool or Metal device is constructed.
final class CommandPublicationTests: XCTestCase {
    private static let success = CommandCompletion(status: .completed, error: nil)
    private static let failure = CommandCompletion(status: .error, error: NSError(
        domain: "CommandPublicationTests", code: 1, userInfo: [NSLocalizedDescriptionKey: "injected failure"]))

    func testFailedCompletionSkipsReadbackAndNextRequestSucceeds() async throws {
        var reads = 0
        for outcome in [Self.failure, CommandCompletion(status: .completed, error: Self.failure.error)] {
            do {
                try await CommandCompletion.submit({ notify in notify(outcome) }, readback: { reads += 1 })
                XCTFail("Published a failed command")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .operationFailed)
                XCTAssertEqual(error.context.additionalInfo["reason"], "injected failure")
            }
        }
        XCTAssertEqual(reads, 0)
        let result = try await CommandCompletion.submit({ notify in notify(Self.success) }, readback: {
            reads += 1
            return 37
        })
        XCTAssertEqual(result, 37)
        XCTAssertEqual(reads, 1)
    }

    func testStatusAloneCanRefuseReadback() async throws {
        for status in [MTLCommandBufferStatus.error, .notEnqueued, .enqueued, .committed, .scheduled] {
            do {
                try await CommandCompletion.submit({ notify in
                    notify(CommandCompletion(status: status, error: nil))
                }, readback: { XCTFail("Read from an unsuccessful command") })
                XCTFail("Accepted status \(status.rawValue)")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .operationFailed)
            }
        }
    }

    func testOnlyFirstNotificationDecidesPublication() async throws {
        var reads = 0
        do {
            try await CommandCompletion.submit({ notify in
                notify(Self.failure)
                notify(Self.success)
            }, readback: { reads += 1 })
            XCTFail("Lost the first error")
        } catch let error as VectorError {
            XCTAssertEqual(error.kind, .operationFailed)
        }
        XCTAssertEqual(reads, 0)

        try await CommandCompletion.submit({ notify in
            notify(Self.success)
            notify(Self.failure)
        }, readback: { reads += 1 })
        XCTAssertEqual(reads, 1)
    }

    func testEventWaitChecksFailureBeforeCancellation() async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                withUnsafeCurrentTask { $0?.cancel() }
                XCTAssertThrowsError(try Self.failure.validate(checkCancellation: true)) { error in
                    XCTAssertEqual((error as? VectorError)?.kind, .operationFailed)
                }
                XCTAssertThrowsError(try Self.success.validate(checkCancellation: true)) { error in
                    XCTAssertTrue(error is CancellationError)
                }
                try Self.success.validate(checkCancellation: false)
            }
            try await group.waitForAll()
        }
    }

    // A borrowed slot can reappear only after its last owner dies. Generations let the
    // tests distinguish a later borrow of that slot from continued use of the first lease.
    private final class Pool: Sendable {
        struct LeaseID: Equatable, Sendable {
            let slot: Int
            let generation: Int
        }

        final class Lease: Sendable {
            let id: LeaseID
            private let pool: Pool

            init(_ id: LeaseID, pool: Pool) {
                self.id = id
                self.pool = pool
            }

            deinit {
                pool.state.withLock {
                    $0.releases.append(id)
                    $0.available.append(id.slot)
                }
            }
        }

        struct State {
            var generation = 0
            var available: [Int] = []
            var releases: [LeaseID] = []
            var readbacks: [LeaseID] = []
        }

        let state = Mutex(State())
        var snapshot: State { state.withLock { $0 } }

        func borrow() -> Lease {
            let id = state.withLock {
                $0.generation += 1
                return LeaseID(slot: $0.available.popLast() ?? $0.generation, generation: $0.generation)
            }
            return Lease(id, pool: self)
        }
    }

    private static func request(
        _ pool: Pool, submit: (@escaping CommandCompletion.Handler) -> Void
    ) async throws -> Pool.Lease {
        let output = pool.borrow()
        let scratch = pool.borrow()
        return try await CommandCompletion.submit(submit, readback: {
            XCTAssertFalse(pool.snapshot.releases.contains(scratch.id))
            XCTAssertFalse(pool.snapshot.releases.contains(output.id))
            pool.state.withLock { $0.readbacks.append(output.id) }
            return output
        })
    }

    /// Pass the installed callback back to the parent. No sleeps or scheduler assumptions.
    private static func pendingRequest(
        _ pool: Pool, cancel: Bool, outcome: CommandCompletion
    ) async throws -> Pool.Lease {
        let (callbacks, registered) = AsyncStream<CommandCompletion.Handler>.makeStream()
        return try await withThrowingTaskGroup(of: Pool.Lease.self) { group in
            group.addTask {
                defer { registered.finish() }
                return try await request(pool) { registered.yield($0) }
            }
            var iterator = callbacks.makeAsyncIterator()
            let callback = await iterator.next()
            let notify = try XCTUnwrap(callback)
            if cancel { group.cancelAll() }
            XCTAssertTrue(pool.snapshot.releases.isEmpty)
            XCTAssertTrue(pool.snapshot.readbacks.isEmpty)
            notify(outcome)
            let result = try await group.next()
            return try XCTUnwrap(result)
        }
    }

    func testResultOwnerSurvivesAnotherRequestThenReturnsItsSlot() async throws {
        let pool = Pool()
        var first: Pool.Lease? = try await Self.pendingRequest(pool, cancel: false, outcome: Self.success)
        let id = try XCTUnwrap(first?.id)
        XCTAssertEqual(pool.snapshot.releases, [.init(slot: 2, generation: 2)])
        let second = try await Self.request(pool) { $0(Self.success) }
        defer { withExtendedLifetime(second) {} }
        XCTAssertNotEqual(second.id.slot, id.slot)
        XCTAssertEqual(pool.snapshot.readbacks, [id, second.id])
        XCTAssertFalse(pool.snapshot.releases.contains(id))
        first = nil
        XCTAssertEqual(pool.snapshot.releases.filter { $0 == id }.count, 1)
        let next = pool.borrow()
        XCTAssertEqual(next.id.slot, id.slot)
        XCTAssertGreaterThan(next.id.generation, id.generation)
    }

    func testFailedCompletionReleasesWithoutReadbackEvenWhenCancelled() async throws {
        for cancel in [false, true] {
            let pool = Pool()
            do {
                _ = try await Self.pendingRequest(pool, cancel: cancel, outcome: Self.failure)
                XCTFail("Published after command failure")
            } catch let error as VectorError {
                XCTAssertEqual(error.kind, .operationFailed)
                XCTAssertEqual(error.context.additionalInfo["reason"], "injected failure")
            }
            XCTAssertTrue(pool.snapshot.readbacks.isEmpty)
            XCTAssertEqual(pool.snapshot.releases.map(\.generation).sorted(), [1, 2])
            let next = try await Self.request(pool) { $0(Self.success) }
            XCTAssertEqual(next.id.generation, 3)
            XCTAssertTrue([1, 2].contains(next.id.slot))
            XCTAssertEqual(pool.snapshot.readbacks, [next.id])
        }
    }

    func testCancelledValueWaitKeepsOwnersUntilSuccessfulCompletion() async throws {
        let pool = Pool()
        let result = try await Self.pendingRequest(pool, cancel: true, outcome: Self.success)
        XCTAssertEqual(pool.snapshot.releases, [.init(slot: 2, generation: 2)])
        XCTAssertEqual(pool.snapshot.readbacks, [result.id])
        let next = try await Self.request(pool) { $0(Self.success) }
        XCTAssertNotEqual(next.id.slot, result.id.slot)
    }
}
