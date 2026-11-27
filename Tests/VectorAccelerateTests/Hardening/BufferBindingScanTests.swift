//
//  BufferBindingScanTests.swift
//  VectorAccelerateTests
//
//  Two lexical guards for the rule "every buffer a shader declares is bound on every dispatch"
//  (`docs/stability/METAL-VALIDATION-CONTRACT.md`).
//
//  Guard 1 — no shader tests a buffer argument against null.
//    A shader that writes `if (norms != nullptr)` invites a host that binds nothing when the caller passes
//    nil, and Metal API validation aborts the process on a dispatch with an unbound declared buffer. Over
//    `Sources/**/*.metal`, with comments blanked:
//      rule 1  the token `nullptr` or `NULL`;
//      rule 2  a pointer parameter with a `device` or `constant` address space used as a truth value or
//              compared with 0: `if (p)`, `while (p)`, `!p`, `p ? a : b`, `p && x`, `x || p`, `p == 0`.
//    What it cannot see: a null test through a copy (`device float* q = p; if (q)`), or through a macro.
//
//  Guard 2 — every optional buffer parameter is exercised with nil.
//    Over `Sources/**/*.swift`: every `func` with a parameter of type `(any MTLBuffer)?` (also spelled
//    `MTLBuffer?` or `Optional<any MTLBuffer>`), keyed "File.swift: method(label)". The keys must be exactly
//    the keys of `OptionalBufferArgumentTests.covered`, so a new optional buffer parameter fails here until
//    a test passes nil for it under validation. For every key the named test must exist in
//    `OptionalBufferArgumentTests.swift`; for `.passesNil` its body must hold a call of that method with
//    `label: nil`, and for `.through` a call of the public entry that reaches the private helper.
//    What it cannot see: an optional buffer carried in a struct, held in an array, or returned by a
//    closure; and whether the call it finds is reached when the test runs.
//
//  Where these tests bite. The scans themselves fail in every run. What they stand for, an abort on an
//  unbound buffer, shows only under `MTL_DEBUG_LAYER=1`: the tests of `OptionalBufferArgumentTests` are
//  run under it by `ValidationRelaunchTests` and by `Scripts/run_validation_gate.sh`.
//

import XCTest

final class BufferBindingScanTests: XCTestCase {

    // MARK: - Guard 1: shaders

    private static let nullToken = try! NSRegularExpression(pattern: #"\b(nullptr|NULL)\b"#)
    private static let pointerParameter = try! NSRegularExpression(
        pattern: #"\b(?:device|constant)\b[^;,(){}=]*\*\s*(?:const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?=\[\[|,|\))"#)

    /// One line per null test found in shader source whose comments are already blanked: "line N: what".
    static func nullTests(inMasked text: String) -> [String] {
        var hits: [(line: Int, what: String)] = []
        for match in SourceScan.matches(of: nullToken, in: text) {
            hits.append((SourceScan.line(ofUTF16Offset: match.range.location, in: text),
                         "compares with \(SourceScan.capture(1, of: match, in: text) ?? "null")"))
        }
        var names: Set<String> = []
        for match in SourceScan.matches(of: pointerParameter, in: text) {
            if let name = SourceScan.capture(1, of: match, in: text) { names.insert(name) }
        }
        for name in names.sorted() {
            let n = NSRegularExpression.escapedPattern(for: name)
            let bare = #"(?<![A-Za-z0-9_\.>\]])"# + n + #"(?![A-Za-z0-9_\[\.\(]|\s*->)"#
            let patterns = [
                #"\b(?:if|while)\s*\(\s*"# + bare + #"\s*\)"#,
                #"!\s*"# + bare + #"(?!\s*=)"#,
                bare + #"\s*\?(?!\?)"#,
                bare + #"\s*(?:&&|\|\|)"#,
                #"(?:&&|\|\|)\s*"# + bare + #"\s*(?:\)|&&|\|\||\?)"#,
                bare + #"\s*(?:==|!=)\s*0\b"#,
                #"\b0\s*(?:==|!=)\s*"# + bare,
            ]
            var seen: Set<Int> = []
            for pattern in patterns {
                let expression = try! NSRegularExpression(pattern: pattern)
                for match in SourceScan.matches(of: expression, in: text) {
                    let line = SourceScan.line(ofUTF16Offset: match.range.location, in: text)
                    if seen.insert(line).inserted { hits.append((line, "uses pointer `\(name)` as a truth value")) }
                }
            }
        }
        return hits.sorted { ($0.line, $0.what) < ($1.line, $1.what) }.map { "line \($0.line): \($0.what)" }
    }

    /// Null tests that are still in the shaders, as a count per file. Shrink-only: the scan must find exactly
    /// this many in each file, so removing one fails this test until its number is lowered here.
    ///
    /// The numbers are what the scan found on the tree before any of them was removed: 21 comparisons with
    /// `nullptr`, which is what a search for that word finds, and 15 in `NeuralQuantization.metal` that use
    /// the pointer as a truth value (`if (encoderBias)`, `decoderBias ? decoderBias[i] : 0.0f`).
    static let nullTestsStillInShaders: [String: Int] = [
        "AdvancedTopK.metal": 10,
        "DataTransformations.metal": 4,
        "L2Normalization.metal": 3,
        "NeuralQuantization.metal": 15,
        "OptimizedMatrixOps.metal": 1,
        "ProductQuantization.metal": 1,
        "SearchAndRetrieval.metal": 2,
    ]

    func testNoShaderComparesABufferArgumentWithNull() throws {
        var found: [String: [String]] = [:]
        for file in try SourceScan.files(under: "Sources", extension: "metal") {
            let hits = Self.nullTests(inMasked: file.masked)
            if !hits.isEmpty { found[file.name] = hits }
        }
        for (name, hits) in found.sorted(by: { $0.key < $1.key }) {
            let allowed = Self.nullTestsStillInShaders[name] ?? 0
            XCTAssertEqual(
                hits.count, allowed,
                """
                \(name): \(hits.count) null tests on buffers, \(allowed) recorded. A buffer argument is always \
                bound; whether it is absent is a flag in the parameter block.
                \(hits.joined(separator: "\n"))
                """)
        }
        for (name, allowed) in Self.nullTestsStillInShaders where found[name] == nil {
            XCTFail("\(name): \(allowed) null tests recorded and none found. Take the file out of nullTestsStillInShaders.")
        }
    }

    func testNullTestScannerFixtures() {
        func hits(_ source: String) -> Int { Self.nullTests(inMasked: SourceScan.mask(source)).count }
        let head = "kernel void k(device const float* input [[buffer(0)]], device float* norms [[buffer(1)]], constant uint& count [[buffer(2)]], uint tid [[thread_position_in_grid]]) {\n"

        XCTAssertEqual(hits(head + "if (norms != nullptr) { norms[tid] = 1; }\n}"), 1, "!= nullptr")
        XCTAssertEqual(hits(head + "if (nullptr == norms) return;\n}"), 1, "nullptr on the left")
        XCTAssertEqual(hits(head + "if (norms == NULL) return;\n}"), 1, "NULL")
        XCTAssertEqual(hits(head + "if (norms) { norms[tid] = 1; }\n}"), 1, "bare truth value")
        XCTAssertEqual(hits(head + "if (!norms) return;\n}"), 1, "negated")
        XCTAssertEqual(hits(head + "float b = input ? input[tid] : 0.0f;\n}"), 1, "ternary on the pointer")
        XCTAssertEqual(hits(head + "if (count > 0 && norms) { norms[tid] = 1; }\n}"), 1, "second operand of &&")
        XCTAssertEqual(hits(head + "if (norms && count > 0) { norms[tid] = 1; }\n}"), 1, "first operand of &&")
        XCTAssertEqual(hits(head + "if (norms != 0) { norms[tid] = 1; }\n}"), 1, "compared with 0")
        XCTAssertEqual(hits(head + "if (norms != nullptr) { norms[tid] = 1; }\nif (input == nullptr) return;\n}"), 2, "two lines")
        XCTAssertEqual(hits("void helper(device const float* scales, device const int8_t* zero_points, uint tid) {\n  if (scales) { }\n  int z = zero_points ? zero_points[tid] : 0;\n}"),
                       2, "pointer parameters of a helper, which carry no [[buffer]] attribute")

        XCTAssertEqual(hits(head + "norms[tid] = input[tid];\n}"), 0, "indexing")
        XCTAssertEqual(hits(head + "device float* current = norms + tid;\ncurrent[0] = 1;\n}"), 0, "pointer arithmetic")
        XCTAssertEqual(hits(head + "if (count) { norms[tid] = 1; }\n}"), 0, "a reference argument is a value, not a pointer")
        XCTAssertEqual(hits(head + "if (!input[tid]) return;\n}"), 0, "negating an element")
        XCTAssertEqual(hits(head + "if (input[tid] != 0) return;\n}"), 0, "comparing an element with 0")
        XCTAssertEqual(hits(head + "// if (norms != nullptr) was here\nnorms[tid] = 1;\n}"), 0, "a comment")
        XCTAssertEqual(hits(head + "helper(norms, input, tid);\n}"), 0, "passing the pointer on")
    }

    // MARK: - Guard 2: optional buffer parameters

    private static let funcHead = try! NSRegularExpression(pattern: #"\bfunc\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>(){}]*>)?\s*\("#)
    private static let optionalBufferType = try! NSRegularExpression(
        pattern: #"^(?:\(\s*(?:any\s+)?MTLBuffer\s*\)|(?:any\s+)?MTLBuffer)\s*\?$|^Optional\s*<\s*(?:any\s+)?MTLBuffer\s*>$"#)

    /// The index just past the bracket that closes the one at `open`, or nil.
    private static func closing(of open: Int, in text: [Character]) -> Int? {
        let pairs: [Character: Character] = ["(": ")", "[": "]", "{": "}"]
        guard open < text.count, let close = pairs[text[open]] else { return nil }
        var depth = 0
        var index = open
        while index < text.count {
            if text[index] == text[open] { depth += 1 } else if text[index] == close {
                depth -= 1
                if depth == 0 { return index + 1 }
            }
            index += 1
        }
        return nil
    }

    /// Splits a parameter list at its top-level commas.
    private static func topLevelParts(_ list: Substring) -> [String] {
        var parts: [String] = []
        var depth = 0
        var angle = 0
        var current = ""
        for character in list {
            switch character {
            case "(", "[", "{": depth += 1
            case ")", "]", "}": depth -= 1
            case "<": angle += 1
            case ">": if angle > 0 && current.last != "-" { angle -= 1 }
            default: break
            }
            if character == "," && depth == 0 && angle == 0 {
                parts.append(current)
                current = ""
            } else {
                current.append(character)
            }
        }
        if !current.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { parts.append(current) }
        return parts
    }

    /// "method(label)" for every parameter of optional buffer type declared by a `func` in Swift source whose
    /// comments and string literals are already blanked. `label` is what a caller writes; for `_ name` it is
    /// the name.
    static func optionalBufferParameters(inMasked text: String) -> [String] {
        let characters = Array(text)
        var keys: [String] = []
        for match in SourceScan.matches(of: funcHead, in: text) {
            guard let method = SourceScan.capture(1, of: match, in: text),
                  let matchRange = Range(match.range, in: text) else { continue }
            let open = text.distance(from: text.startIndex, to: matchRange.upperBound) - 1
            guard let end = closing(of: open, in: characters) else { continue }
            let list = String(characters[(open + 1)..<(end - 1)])
            for part in topLevelParts(Substring(list)) {
                guard let colon = part.firstIndex(of: ":") else { continue }
                let names = part[..<colon].split(whereSeparator: { $0 == " " || $0 == "\n" || $0 == "\t" }).map(String.init)
                var type = String(part[part.index(after: colon)...])
                if let equals = topLevelEquals(in: type) { type = String(type[..<equals]) }
                type = type.replacingOccurrences(of: "inout ", with: "")
                    .replacingOccurrences(of: "borrowing ", with: "")
                    .replacingOccurrences(of: "consuming ", with: "")
                    .replacingOccurrences(of: "sending ", with: "")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard optionalBufferType.firstMatch(in: type, range: NSRange(type.startIndex..., in: type)) != nil,
                      let first = names.first else { continue }
                let label = first == "_" ? (names.dropFirst().first ?? "_") : first
                keys.append("\(method)(\(label))")
            }
        }
        return keys
    }

    /// The index of a default value's `=` in a parameter's type text, outside any bracket.
    private static func topLevelEquals(in type: String) -> String.Index? {
        var depth = 0
        var index = type.startIndex
        while index < type.endIndex {
            switch type[index] {
            case "(", "[", "{", "<": depth += 1
            case ")", "]", "}", ">": depth -= 1
            case "=" where depth <= 0: return index
            default: break
            }
            index = type.index(after: index)
        }
        return nil
    }

    /// Optional buffer parameters that no test passes nil for yet. Shrink-only.
    static let notYetExercised: Set<String> = [
        "ElementwiseKernel.swift: encode(inputB)",
        "ElementwiseKernel.swift: encodeInPlace(operand)",
        "ElementwiseKernel.swift: execute(inputB)",
        "L2NormalizationKernel.swift: encode(norms)",
        "L2NormalizationKernel.swift: encodeInPlace(norms)",
        "ParallelReductionKernel.swift: blitToShared(indexBuffer)",
        "ParallelReductionKernel.swift: encodeReductionPass(inputIndices)",
        "ParallelReductionKernel.swift: encodeReductionPass(outputIndices)",
        "ScalarQuantizationKernel.swift: encodeDequantize(scales)",
        "ScalarQuantizationKernel.swift: encodeDequantize(zeroPoints)",
        "ScalarQuantizationKernel.swift: encodeQuantize(scales)",
        "ScalarQuantizationKernel.swift: encodeQuantize(zeroPoints)",
        "WarpOptimizedSelectionKernel.swift: encode(outputValues)",
        "WarpOptimizedSelectionKernel.swift: encodeBatch(outputValues)",
        "WarpOptimizedSelectionKernel.swift: encodeWarp(outputValues)",
    ]

    /// The body of `func name(` in masked Swift source, braces included, or nil.
    static func body(ofFunction name: String, inMasked text: String) -> String? {
        let head = try! NSRegularExpression(pattern: #"\bfunc\s+"# + NSRegularExpression.escapedPattern(for: name) + #"\s*\("#)
        guard let match = SourceScan.matches(of: head, in: text).first, let range = Range(match.range, in: text) else {
            return nil
        }
        let characters = Array(text)
        var index = text.distance(from: text.startIndex, to: range.upperBound) - 1
        guard let afterParameters = closing(of: index, in: characters) else { return nil }
        index = afterParameters
        while index < characters.count, characters[index] != "{" {
            if characters[index] == "}" || characters[index] == ";" { return nil }
            index += 1
        }
        guard let end = closing(of: index, in: characters) else { return nil }
        return String(characters[index..<end])
    }

    /// Whether masked Swift `body` holds a call `method(...)` whose argument list holds `label: nil`.
    static func passesNil(method: String, label: String, inMasked body: String) -> Bool {
        let call = try! NSRegularExpression(pattern: #"\b"# + NSRegularExpression.escapedPattern(for: method) + #"\s*\("#)
        let argument = try! NSRegularExpression(pattern: #"\b"# + NSRegularExpression.escapedPattern(for: label) + #"\s*:\s*nil\b"#)
        let characters = Array(body)
        for match in SourceScan.matches(of: call, in: body) {
            guard let range = Range(match.range, in: body) else { continue }
            let open = body.distance(from: body.startIndex, to: range.upperBound) - 1
            guard let end = closing(of: open, in: characters) else { continue }
            let arguments = String(characters[open..<end])
            if argument.firstMatch(in: arguments, range: NSRange(arguments.startIndex..., in: arguments)) != nil { return true }
        }
        return false
    }

    func testEveryOptionalBufferParameterIsExercised() throws {
        var found: [String: Int] = [:]
        for file in try SourceScan.files(under: "Sources", extension: "swift") {
            for key in Self.optionalBufferParameters(inMasked: file.masked) {
                found["\(file.name): \(key)", default: 0] += 1
            }
        }
        for (key, count) in found.sorted(by: { $0.key < $1.key }) where count > 1 {
            XCTFail("\(key) is declared \(count) times in its file; the key has to tell them apart")
        }

        let covered = OptionalBufferArgumentTests.covered
        let scanned = Set(found.keys)
        let claimed = Set(covered.keys)
        XCTAssertTrue(claimed.isDisjoint(with: Self.notYetExercised),
                      "listed as covered and as not yet exercised: \(claimed.intersection(Self.notYetExercised).sorted())")
        let accounted = claimed.union(Self.notYetExercised)
        XCTAssertEqual(
            scanned.subtracting(accounted).sorted(), [],
            "optional buffer parameters with no test that passes nil. Add one to OptionalBufferArgumentTests and to its `covered`.")
        XCTAssertEqual(
            accounted.subtracting(scanned).sorted(), [],
            "listed, but Sources declares no such optional buffer parameter any more. Take it out of the list.")

        let testFile = try SourceScan.files(under: "Tests/VectorAccelerateTests/Hardening", extension: "swift")
            .first { $0.name == "OptionalBufferArgumentTests.swift" }
        let tests = try XCTUnwrap(testFile, "OptionalBufferArgumentTests.swift not found")
        for (key, entry) in covered.sorted(by: { $0.key < $1.key }) {
            guard let body = Self.body(ofFunction: entry.test, inMasked: tests.masked) else {
                XCTFail("\(key): OptionalBufferArgumentTests has no test named \(entry.test)")
                continue
            }
            // "File.swift: method(label)"
            let signature = key.split(separator: ":", maxSplits: 1).last.map { $0.trimmingCharacters(in: .whitespaces) } ?? ""
            let method = String(signature.prefix { $0 != "(" })
            let label = String(signature.drop { $0 != "(" }.dropFirst().dropLast())
            switch entry.reach {
            case .passesNil:
                XCTAssertTrue(Self.passesNil(method: method, label: label, inMasked: body),
                              "\(key): \(entry.test) holds no call of \(method)(...) with `\(label): nil`")
            case .through(let publicEntry):
                let name = String(publicEntry.prefix { $0 != "(" })
                let call = try! NSRegularExpression(pattern: #"\b"# + NSRegularExpression.escapedPattern(for: name) + #"\s*\("#)
                XCTAssertFalse(SourceScan.matches(of: call, in: body).isEmpty,
                               "\(key): \(entry.test) holds no call of \(name)(...), the public entry said to reach it")
            }
        }
    }

    func testOptionalParameterScannerFixtures() {
        func keys(_ source: String) -> [String] { Self.optionalBufferParameters(inMasked: SourceScan.mask(source)) }

        XCTAssertEqual(keys("public func encode(into encoder: any MTLComputeCommandEncoder, norms: (any MTLBuffer)?, count: Int) {}"),
                       ["encode(norms)"])
        XCTAssertEqual(keys("func execute(inputA: any MTLBuffer, inputB: (any MTLBuffer)? = nil) async throws -> any MTLBuffer {}"),
                       ["execute(inputB)"], "a default value")
        XCTAssertEqual(keys("""
            private func encodeReductionPass(
                inputValues: any MTLBuffer,
                inputIndices: (any MTLBuffer)?,
                outputValues: any MTLBuffer,
                outputIndices: (any MTLBuffer)?,
                count: Int
            ) async throws {}
            """), ["encodeReductionPass(inputIndices)", "encodeReductionPass(outputIndices)"], "two in one function, over several lines")
        XCTAssertEqual(keys("func bind(_ buffer: MTLBuffer?, at index: Int) {}"), ["bind(buffer)"], "no label, and the short spelling")
        XCTAssertEqual(keys("func bind(with buffer: Optional<any MTLBuffer>) {}"), ["bind(with)"], "the long spelling, and a label")
        XCTAssertEqual(keys("func fit<V: VectorProtocol>(vectors: [V], initialCentroids: (any MTLBuffer)? = nil) async throws {}"),
                       ["fit(initialCentroids)"], "a generic function")

        XCTAssertEqual(keys("func encode(norms: any MTLBuffer) {}"), [], "not optional")
        XCTAssertEqual(keys("func stream(provider: @escaping (Int) async throws -> (any MTLBuffer)?) {}"), [],
                       "a closure that returns an optional buffer is not a buffer parameter")
        XCTAssertEqual(keys("func bindAll(_ buffers: [(any MTLBuffer)?]) {}"), [], "an array of optionals")
        XCTAssertEqual(keys("func values() -> (any MTLBuffer)? { nil }"), [], "a return type")
        XCTAssertEqual(keys("// func encode(norms: (any MTLBuffer)?) {}"), [], "a comment")
        XCTAssertEqual(keys("func configure(texture: (any MTLTexture)?) {}"), [], "another resource type")

        let test = SourceScan.mask("""
            func testA() async throws {
                try await context.executeAndWait { _, encoder in
                    kernel.encode(into: encoder, input: a, norms: nil, parameters: p)
                }
                let r = try await kernel.reduce(values, operation: .sum)
            }
            func testB() { kernel.encode(into: encoder, input: a, norms: buffer, parameters: p) }
            """)
        let bodyA = Self.body(ofFunction: "testA", inMasked: test)
        let bodyB = Self.body(ofFunction: "testB", inMasked: test)
        XCTAssertNotNil(bodyA)
        XCTAssertNil(Self.body(ofFunction: "testC", inMasked: test))
        XCTAssertTrue(Self.passesNil(method: "encode", label: "norms", inMasked: bodyA ?? ""))
        XCTAssertFalse(Self.passesNil(method: "encode", label: "norms", inMasked: bodyB ?? ""), "a buffer, not nil")
        XCTAssertFalse(Self.passesNil(method: "encode", label: "operand", inMasked: bodyA ?? ""), "another label")
        XCTAssertFalse(Self.passesNil(method: "encodeInPlace", label: "norms", inMasked: bodyA ?? ""), "another method")
    }
}
