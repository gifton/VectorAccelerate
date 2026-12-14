//
//  CapabilitySourceScanTests.swift
//  VectorAccelerateTests
//
//  Lexical guards for capability limits, over `Sources/**/*.swift` with comments and string literals blanked
//  (the masking is `LostStoreShapeGuardTests.mask`).
//
//  Rule 1 — no request is clamped to a capability constant.
//    `min(k, X.maxK)` turns a request the kernel cannot serve into a smaller one and returns it as if it were
//    the answer. AUDIT-3 VA3-011 removed it from `TopKParameters.init`; the consumer port found four more
//    (two in `FusedL2TopKKernel`, one in `TopKSelectionKernel.fusedDistanceTopK`, one in
//    `Metal4StreamingConfig.init`). A second instance makes it a kind, so this closes the kind: the scan
//    flags every free-function `min(` call (also `Swift.min(`) in which an argument mentions an identifier
//    named like a capability limit, i.e. matching `^[A-Za-z]*[Mm]ax[A-Za-z]*(K|Nprobe|Dimension)$`
//    (`maxK`, `fusedRouteMaxK`, `maxWarpK`, `maxNprobe`, `maxSupportedDimension`, ...).
//    A capability limit is answered by a thrown error or by another exact kernel route, never by fewer results.
//
//    Not flagged, on purpose: `min(k, count)`, which limits a request to the entries that exist. That is
//    documented behaviour (`TopKSelectionKernel`: "Results contain min(k, row count) entries").
//
//    What the scan cannot see: a clamp written as a ternary or as `clamped(to:)`; a limit held under a
//    name that does not match the pattern, or copied into a local first; method-call `.min(...)`.
//
//  Rule 2 — `FusedL2TopKKernel` selects through `encodeWarp` only.
//    `WarpOptimizedSelectionKernel.encode` picks the warp kernel up to k = 32 and the batch-select pair
//    above it. The fused kernel's router sends k above 32 to `TopKSelectionKernel` instead, so it must call
//    `encodeWarp` by name: then no route of this kernel can reach `batch_select_k_nearest_*`, whatever k
//    it is handed. The check is that its source says so.
//
//  Rule 3 — a shader that refuses a size writes that into its output.
//    A kernel that compares a size with a cap and returns straight away leaves its output holding whatever
//    bytes were there, which the host reads back as a result. AUDIT-3 VA3-011 made `topk_select_batch_kernel`
//    and `fused_l2_topk` publish sentinels instead, and the consumer port did the same for the
//    `batch_select_k_nearest_*` pair. That made it a kind, so this closes it for the form a scan can judge:
//    over `Sources/**/*.metal`, an `if` whose condition has `>` or `>=` against an identifier containing
//    `MAX` (`MAX_K_PRIVATE`, `IVF_MAX_TGS`, ...; not `FLT_MAX` and the like) and whose whole body is
//    `return;`. Three such sites remain. The host cannot reach any of them, each is listed below with why,
//    and the list can only shrink.
//
//    What the scan cannot see: a block that writes something and then returns, which may or may not have
//    written every slot; a cap held under a name without `MAX`; a comparison written the other way round
//    (`MAX_K < k`).
//

import XCTest

final class CapabilitySourceScanTests: XCTestCase {

    // MARK: - Tree

    private static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Hardening
        .deletingLastPathComponent()   // VectorAccelerateTests
        .deletingLastPathComponent()   // Tests
        .deletingLastPathComponent()   // repo root

    private static func sourceFiles() throws -> [(path: String, source: String)] {
        var result: [(String, String)] = []
        let dir = repoRoot.appendingPathComponent("Sources")
        guard let enumerator = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil) else {
            throw XCTSkip("repo sources not present at \(dir.path) (running outside the repo)")
        }
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            let relative = url.path.replacingOccurrences(of: repoRoot.path + "/", with: "")
            result.append((relative, try String(contentsOf: url, encoding: .utf8)))
        }
        return result.sorted { $0.0 < $1.0 }
    }

    // MARK: - Scanner

    struct MinCall: Equatable {
        let line: Int
        let arguments: [String]
    }

    private static func isIdentifierCharacter(_ c: Character) -> Bool {
        c.isLetter || c.isNumber || c == "_"
    }

    /// Every free-function `min(...)` call in `source` (also `Swift.min(...)`), with its top-level arguments.
    /// Comments and string literals are blanked first. Method calls such as `values.min()` are skipped.
    static func minCalls(in source: String) -> [MinCall] {
        let text = LostStoreShapeGuardTests.mask(source)
        var calls: [MinCall] = []
        var line = 1
        var i = 0
        while i < text.count {
            defer { i += 1 }
            if text[i] == "\n" { line += 1; continue }
            guard i + 3 < text.count, text[i] == "m", text[i + 1] == "i", text[i + 2] == "n", text[i + 3] == "(" else { continue }

            // `min` must be a whole identifier: not `fmin(`, `simd_min(`.
            if i > 0, isIdentifierCharacter(text[i - 1]) { continue }
            // After a dot it is a method call, unless the receiver is the `Swift` module.
            if i > 0, text[i - 1] == "." {
                let receiverEnd = i - 1
                var receiverStart = receiverEnd
                while receiverStart > 0, isIdentifierCharacter(text[receiverStart - 1]) { receiverStart -= 1 }
                if String(text[receiverStart..<receiverEnd]) != "Swift" { continue }
            }

            var depth = 0
            var j = i + 3
            var current = ""
            var arguments: [String] = []
            while j < text.count {
                let c = text[j]
                if c == "(" || c == "[" || c == "{" {
                    depth += 1
                    if depth > 1 { current.append(c) }
                } else if c == ")" || c == "]" || c == "}" {
                    depth -= 1
                    if depth == 0 { arguments.append(current); break }
                    current.append(c)
                } else if c == ",", depth == 1 {
                    arguments.append(current)
                    current = ""
                } else {
                    current.append(c)
                }
                j += 1
            }
            calls.append(MinCall(
                line: line,
                arguments: arguments.map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ") }))
        }
        return calls
    }

    private static let capabilityName = try! NSRegularExpression(pattern: #"^[A-Za-z]*[Mm]ax[A-Za-z]*(K|Nprobe|Dimension)$"#)
    private static let identifier = try! NSRegularExpression(pattern: #"[A-Za-z_][A-Za-z0-9_]*"#)

    static func isCapabilityConstantName(_ name: String) -> Bool {
        capabilityName.firstMatch(in: name, range: NSRange(name.startIndex..., in: name)) != nil
    }

    /// One line per `min(` call that mentions a capability limit: `path: min(arguments)`.
    static func clampHits(path: String, source: String) -> [String] {
        minCalls(in: source).compactMap { call in
            guard call.arguments.count >= 2 else { return nil }
            let mentionsLimit = call.arguments.contains { argument in
                identifier.matches(in: argument, range: NSRange(argument.startIndex..., in: argument)).contains {
                    isCapabilityConstantName(String(argument[Range($0.range, in: argument)!]))
                }
            }
            return mentionsLimit ? "\(path): min(\(call.arguments.joined(separator: ", ")))" : nil
        }
    }

    // MARK: - Rule 1

    /// Reviewed `min(` calls that mention a limit and are not clamps of a request, each with its reason.
    /// Shrink-only: an entry the scan no longer finds fails the test.
    private static let allowedClampHits: [String: String] = [:]

    func testNoRequestIsClampedToACapabilityConstant() throws {
        let files = try Self.sourceFiles()
        XCTAssertGreaterThan(files.count, 50, "the scan found too few source files to mean anything")

        let hits = files.flatMap { Self.clampHits(path: $0.path, source: $0.source) }
        let unreviewed = hits.filter { Self.allowedClampHits[$0] == nil }
        XCTAssertEqual(unreviewed, [], """
            a request is clamped to a capability constant. Throw for a request above the limit, or route it to \
            a kernel that serves it; do not return fewer results as if they were the answer:
            \(unreviewed.joined(separator: "\n"))
            """)

        let stale = Self.allowedClampHits.keys.filter { !hits.contains($0) }.sorted()
        XCTAssertEqual(stale, [], "allow-list entries the scan no longer finds; remove them")
    }

    // MARK: - Rule 2

    func testFusedKernelSelectsThroughEncodeWarpOnly() throws {
        let url = Self.repoRoot.appendingPathComponent("Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("repo sources not present at \(url.path) (running outside the repo)")
        }
        let code = String(LostStoreShapeGuardTests.mask(try String(contentsOf: url, encoding: .utf8)))

        XCTAssertTrue(code.contains("warpSelectionKernel.encodeWarp("),
                      "the warp route no longer calls encodeWarp; this check needs re-deriving")
        XCTAssertFalse(code.contains("warpSelectionKernel.encode("),
                       "the auto-routing encode can dispatch batch_select_k_nearest_* for k above 32")
        XCTAssertFalse(code.contains("encodeBatch("),
                       "FusedL2TopKKernel must not dispatch batch_select_k_nearest_*")
    }

    // MARK: - Rule 3

    private static let capReturn = try! NSRegularExpression(
        pattern: #"\bif\s*\(([^{};]*)\)\s*(?:\{\s*)?return\s*;"#)
    private static let capComparison = try! NSRegularExpression(
        pattern: #">=?\s*([A-Za-z0-9_]*MAX[A-Za-z0-9_]*)"#)
    /// Limits of the number types, not capability caps.
    private static let numericLimits: Set<String> = ["FLT_MAX", "INT_MAX", "UINT_MAX", "LONG_MAX", "ULONG_MAX"]

    /// One line per `if (… > …MAX…) return;` in shader `source`: `file: if (condition) return`.
    static func capReturnHits(file: String, source: String) -> [String] {
        let text = String(LostStoreShapeGuardTests.mask(source))
        let whole = NSRange(text.startIndex..., in: text)
        return capReturn.matches(in: text, range: whole).compactMap { match in
            let condition = String(text[Range(match.range(at: 1), in: text)!])
            let comparesWithCap = capComparison.matches(in: condition, range: NSRange(condition.startIndex..., in: condition))
                .contains { !numericLimits.contains(String(condition[Range($0.range(at: 1), in: condition)!])) }
            guard comparesWithCap else { return nil }
            let normalised = condition.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            return "\(file): if (\(normalised)) return"
        }
    }

    /// The sites that still return without writing, each with the reason the host cannot reach it.
    /// Shrink-only: an entry the scan no longer finds fails the test.
    private static let allowedCapReturns: [String: String] = [
        "AdvancedTopK.metal: if (K == 0 || K > MAX_K_PRIVATE || CHUNK_SIZE == 0) return":
            "streaming_topk_process_chunk, of the deprecated StreamingTopKKernel. Its state can only come from initializeStreaming, which throws for k above the cap before any dispatch.",
        "AdvancedTopK.metal: if (K == 0 || K > MAX_K_PRIVATE) return":
            "streaming_topk_finalize, same kernel and same host guard.",
        "IVFListSearch.metal: if (tgs > IVF_MAX_TGS) return":
            "ivf_list_search. IVFListSearchKernel.encode dispatches 256 threads per threadgroup, which is IVF_MAX_TGS, and takes no width from its caller.",
    ]

    func testNoShaderReturnsAtACapWithoutWriting() throws {
        let dir = Self.repoRoot.appendingPathComponent("Sources/VectorAccelerate/Metal/Shaders")
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else {
            throw XCTSkip("repo sources not present at \(dir.path) (running outside the repo)")
        }
        let shaders = names.filter { $0.hasSuffix(".metal") }.sorted()
        XCTAssertGreaterThan(shaders.count, 20, "the scan found too few shader files to mean anything")

        var hits: [String] = []
        for name in shaders {
            hits += Self.capReturnHits(
                file: name, source: try String(contentsOf: dir.appendingPathComponent(name), encoding: .utf8))
        }
        let unreviewed = Array(Set(hits.filter { Self.allowedCapReturns[$0] == nil })).sorted()
        XCTAssertEqual(unreviewed, [], """
            a shader returns at a capability cap without writing. Publish sentinels for the refused size, as \
            topk_select_batch_kernel does, so the host cannot read stale bytes as a result:
            \(unreviewed.joined(separator: "\n"))
            """)

        let stale = Self.allowedCapReturns.keys.filter { !hits.contains($0) }.sorted()
        XCTAssertEqual(stale, [], "allow-list entries the scan no longer finds; remove them")
    }

    func testCapReturnScannerFixtures() {
        let flagged = [
            "if (k_param == 0 || k_param > MAX_K_PRIVATE) return;",
            "if (K > MAX_K) { return; }",
            "if (K >= K4_MAX_K) {\n    // nothing to do\n    return;\n}",
            "if (tgs > IVF_MAX_TGS) return;",
            "if (q >= Q || (D > MAX_D)) return;",
        ]
        for source in flagged {
            XCTAssertEqual(Self.capReturnHits(file: "f.metal", source: source).count, 1, source)
        }

        let accepted = [
            "if (q_idx >= config.Q) return;",                                  // a bounds test of the grid, not a cap
            "if (maxVal > FLT_MAX) return;",                                   // a limit of the number type
            "if (K > MAX_K) {\n    out[tid] = SENTINEL_INDEX;\n    return;\n}", // writes before it returns
            "if (K > MAX_K) { fill(out); return; }",                           // writes before it returns
            "// if (K > MAX_K) return;",                                       // comment
            "if (MAX_K > 4) return;",                                          // the cap is not what is refused
        ]
        for source in accepted {
            XCTAssertEqual(Self.capReturnHits(file: "f.metal", source: source), [], source)
        }

        XCTAssertEqual(
            Self.capReturnHits(file: "f.metal", source: "if (K   ==  0 ||\n    K > MAX_K_PRIVATE) return;"),
            ["f.metal: if (K == 0 || K > MAX_K_PRIVATE) return"])
    }

    // MARK: - Scanner fixtures

    func testClampScannerFixtures() {
        // The four shapes the consumer port found, and the two capability spellings beside them.
        let flagged = [
            "let actualK = min(k, FusedL2TopKParameters.maxK)",
            "let actualK = min(k, TopKParameters.maxK)",
            "self.k = min(k, Self.maxK)",
            "let n = Swift.min(nprobe, Self.maxFusedNprobe)",
            "let d = min(\n    dimension,\n    FusedL2TopKParameters.maxSupportedDimension\n)",
            "let k2 = min(k, count, Self.maxWarpK)",
            "let k3 = min(k, Int(fusedRouteMaxK))",
        ]
        for source in flagged {
            XCTAssertEqual(Self.clampHits(path: "f.swift", source: source).count, 1, source)
        }

        let accepted = [
            "let chunkK = min(actualK, thisChunkSize)",                       // entries that exist
            "let effectiveK = min(k, handleAllocator.occupiedCount)",         // entries that exist
            "let w = min(pipeline.maxTotalThreadsPerThreadgroup, 256)",       // not a request limit
            "let m = values.min()",                                           // method call
            "let f = fmin(a, maxK)",                                          // another function
            "// let actualK = min(k, Self.maxK)",                             // comment
            "let s = \"min(k, Self.maxK)\"",                                  // string literal
            "let nextFetchK = min(fetchK * 2, maxFetch)",                     // slots that exist
        ]
        for source in accepted {
            XCTAssertEqual(Self.clampHits(path: "f.swift", source: source), [], source)
        }

        XCTAssertEqual(
            Self.minCalls(in: "a\nlet x = min(f(a, b), [c, d].count, k)\n"),
            [MinCall(line: 2, arguments: ["f(a, b)", "[c, d].count", "k"])])
        XCTAssertTrue(Self.isCapabilityConstantName("maxK"))
        XCTAssertTrue(Self.isCapabilityConstantName("fusedRouteMaxDimension"))
        XCTAssertFalse(Self.isCapabilityConstantName("maxTotalThreadsPerThreadgroup"))
        XCTAssertFalse(Self.isCapabilityConstantName("FusedL2TopKParameters"))
    }
}
