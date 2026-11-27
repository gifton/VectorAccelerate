import Foundation
import XCTest
#if os(macOS)
import Darwin
#endif

/// Runs potentially aborting or deadlocking regressions outside the parent XCTest process.
enum ChildTestRun {
    struct Outcome {
        let finished: Bool
        let exitStatus: Int32
        let output: String
        let lastStartedTest: String?
    }

    static func run(
        selectors: [String], environment: [String: String], timeout: TimeInterval
    ) throws -> Outcome? {
        #if os(macOS)
        let runner = URL(fileURLWithPath: CommandLine.arguments[0])
        guard runner.lastPathComponent == "xctest" else { return nil }
        let bundle = Bundle(for: ContextSubmissionTests.self).bundleURL
        let log = FileManager.default.temporaryDirectory.appendingPathComponent("va-child-\(UUID().uuidString).log")
        guard FileManager.default.createFile(atPath: log.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        defer { try? FileManager.default.removeItem(at: log) }
        let handle = try FileHandle(forWritingTo: log)
        defer { try? handle.close() }
        let process = Process()
        process.executableURL = runner
        process.arguments = ["-XCTest", selectors.map { "VectorAccelerateTests.\($0)" }.joined(separator: ","), bundle.path]
        process.environment = ProcessInfo.processInfo.environment.merging(environment) { _, value in value }
        process.standardOutput = handle
        process.standardError = handle
        let ended = DispatchSemaphore(value: 0)
        process.terminationHandler = { _ in ended.signal() }
        try process.run()
        let finished = ended.wait(timeout: .now() + timeout) == .success
        if !finished {
            kill(process.processIdentifier, SIGKILL)
            process.waitUntilExit()
        }
        let output = try String(contentsOf: log, encoding: .utf8)
        let lastStarted = output.components(separatedBy: .newlines).last {
            $0.hasPrefix("Test Case ") && $0.hasSuffix(" started.")
        }
        return Outcome(finished: finished, exitStatus: process.terminationStatus,
                       output: output, lastStartedTest: lastStarted)
        #else
        return nil
        #endif
    }
}
