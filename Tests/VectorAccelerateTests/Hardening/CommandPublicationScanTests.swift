import XCTest

/// These checks cover direct calls in masked Swift source. They cannot follow aliases or
/// establish the dynamic lifetime of a local. CommandPublicationTests drives the wait itself.
final class CommandPublicationScanTests: XCTestCase {
    private static func uncheckedWaits(_ source: String) throws -> [Int] {
        let pattern = try NSRegularExpression(pattern: #"\.\s*commitAndWait\s*\(\s*\)"#)
        return SourceScan.matches(of: pattern, in: source).map {
            SourceScan.line(ofUTF16Offset: $0.range.location, in: source)
        }
    }

    func testWaitScannerFixtures() throws {
        let masked = SourceScan.mask("""
        await other.commitAndWait()
        // await cb.commitAndWait()
        let message = "await cb.commitAndWait()"
        try await cb.commitAndWait(readback: { value })
        await command
            .commitAndWait ( )
        """)
        XCTAssertEqual(try Self.uncheckedWaits(masked), [1, 6])
    }

    func testDirectWaitersMustCheckCompletion() throws {
        var unchecked: [String] = []
        for file in try SourceScan.files(under: "Sources", extension: "swift") {
            let lines = try Self.uncheckedWaits(file.masked)
            if lines.isEmpty { continue }
            // The statistics kernel checks the error and supplies its own failure detail.
            if file.name == "QuantizationStatisticsKernel.swift", lines.count == 1,
               file.masked.range(of: #"\bcommandBuffer\.commitAndWait\(\)[^{}]*?if\s+let\s+error\s*=\s*commandBuffer\.error\s*\{\s*throw\b"#,
                                 options: .regularExpression) != nil { continue }
            unchecked += lines.map { "\(file.name):\($0)" }
        }
        XCTAssertEqual(unchecked, [], "The public Void wait does not check command success")
    }

    func testKMeansDoesNotDropOwnersAtReturn() throws {
        let files = try SourceScan.files(under: "Sources/VectorAccelerate/Index/Kernels/Clustering", extension: "swift")
        let pipeline = try XCTUnwrap(files.first { $0.name == "KMeansPipeline.swift" })
        for label in ["centroidsToken", "assignmentsToken", "clusterCountsToken"] {
            XCTAssertFalse(BufferBindingScanTests.passesNil(method: "KMeansResult", label: label, inMasked: pipeline.masked),
                           "Passing nil for \(label) loses the lease on pooled results")
        }

        let seeder = try XCTUnwrap(files.first { $0.name == "KMeansPlusPlusKernel.swift" })
        let rawReturn = try XCTUnwrap(BufferBindingScanTests.body(ofFunction: "selectCentroidsBuffer", inMasked: seeder.masked))
        XCTAssertNotNil(rawReturn.range(of: #"\.\s*makeBufferChecked\s*\(\s*bytes\s*:"#,
                                        options: .regularExpression), "The raw result needs its own storage")
    }

    /// Direct scratch borrows in the two pipelines must survive the async consumers and
    /// pointer reads. Returned tokens and tokens anchored to commands have separate owners.
    func testLocalScratchHasExplicitLifetime() throws {
        let borrow = try NSRegularExpression(pattern: #"\blet\s+(\w+)\s*=\s*try\s+await\s+context\.getBuffer\s*\("#)
        var missing: [String] = []
        var checked: Set<String> = []
        for file in try SourceScan.files(under: "Sources/VectorAccelerate/Index/Kernels", extension: "swift")
            where file.name.hasPrefix("KMeans") || file.name == "IVFSearchPipeline.swift" {
            for match in SourceScan.matches(of: borrow, in: file.masked) {
                checked.insert(file.name)
                let token = try XCTUnwrap(SourceScan.capture(1, of: match, in: file.masked))
                let tail = (file.masked as NSString).substring(from: NSMaxRange(match.range))
                var depth = 0
                let scope = String(tail.prefix { character in
                    if character == "{" { depth += 1 }
                    if character == "}" { depth -= 1 }
                    return depth >= 0
                })
                let uses = [
                    #"\b\#(token)\.keepAlive\s*\("#,
                    #"\breturn\s+\#(token)\b"#,
                    #"\b\w+Lease\s*:\s*\#(token)\b"#,
                    #"\bdefer\s*\{\s*withExtendedLifetime\s*\([^{}]*\b\#(token)\b"#
                ]
                if !uses.contains(where: { scope.range(of: $0, options: .regularExpression) != nil }) {
                    missing.append("\(file.name): \(token)")
                }
            }
        }
        XCTAssertTrue(checked.contains("IVFSearchPipeline.swift"))
        XCTAssertTrue(checked.contains("KMeansPlusPlusKernel.swift"))
        XCTAssertEqual(missing, [])
    }

    func testDirectReadbacksStayBehindCheckedWait() throws {
        let files = try SourceScan.files(under: "Sources/VectorAccelerate", extension: "swift")
        for (file, method, publication) in [
            ("KMeansAssignKernel.swift", "assignTiled", #"\bKMeansAssignmentResult\s*\("#),
            ("KMeansUpdateKernel.swift", "update", #"\.\s*contents\s*\("#),
            ("LearnedDistanceKernel.swift", "projectBatch", #"\.\s*contents\s*\("#)
        ] {
            let source = try XCTUnwrap(files.first { $0.name == file })
            let body = try XCTUnwrap(BufferBindingScanTests.body(ofFunction: method, inMasked: source.masked))
            let gate = try XCTUnwrap(body.range(
                of: #"\breturn\s+try\s+await\s+\w+\.commitAndWait\s*\(\s*readback\s*:\s*\{"#,
                options: .regularExpression), method)
            let firstRead = try XCTUnwrap(body.range(of: publication, options: .regularExpression), method)
            XCTAssertLessThan(gate.upperBound, firstRead.lowerBound, method)
        }
    }
}
