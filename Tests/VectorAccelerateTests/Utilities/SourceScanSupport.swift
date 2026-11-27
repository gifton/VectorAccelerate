//
//  SourceScanSupport.swift
//  VectorAccelerateTests
//
//  What the lexical guards share: where the repository is, which files they read, and the blanking of
//  comments and string literals (`LostStoreShapeGuardTests.mask`).
//
//  A lexical guard reads source text, not a syntax tree. Each guard says in its own header what it cannot see.
//

import XCTest

enum SourceScan {

    static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()   // Utilities
        .deletingLastPathComponent()   // VectorAccelerateTests
        .deletingLastPathComponent()   // Tests
        .deletingLastPathComponent()   // repo root

    struct File {
        /// Relative to the repository root.
        let path: String
        let source: String
        /// `source` with comments and string literals blanked. Characters and line breaks keep their places.
        let masked: String

        var name: String { (path as NSString).lastPathComponent }
    }

    /// Every file with the given extension under `root` (relative to the repository), sorted by path.
    /// Throws `XCTSkip` when the directory is not there, which is a test bundle run away from its sources.
    static func files(under root: String, extension pathExtension: String) throws -> [File] {
        let directory = repoRoot.appendingPathComponent(root)
        guard FileManager.default.fileExists(atPath: directory.path),
              let enumerator = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil) else {
            throw XCTSkip("\(root) is not present at \(directory.path) (running outside the repository)")
        }
        var result: [File] = []
        for case let url as URL in enumerator where url.pathExtension == pathExtension {
            let source = try String(contentsOf: url, encoding: .utf8)
            let relative = url.path.replacingOccurrences(of: repoRoot.path + "/", with: "")
            result.append(File(path: relative, source: source, masked: mask(source)))
        }
        return result.sorted { $0.path < $1.path }
    }

    /// `source` with comments and string literals blanked.
    static func mask(_ source: String) -> String {
        String(LostStoreShapeGuardTests.mask(source))
    }

    /// The 1-based line of a UTF-16 offset in `text`, which is how `NSRegularExpression` reports a match.
    static func line(ofUTF16Offset offset: Int, in text: String) -> Int {
        var line = 1
        var index = 0
        for unit in text.utf16 {
            if index >= offset { break }
            if unit == 0x0A { line += 1 }
            index += 1
        }
        return line
    }

    /// Every match of `pattern` in `text`.
    static func matches(of pattern: NSRegularExpression, in text: String) -> [NSTextCheckingResult] {
        pattern.matches(in: text, range: NSRange(text.startIndex..., in: text))
    }

    /// The text of capture group `group` of `match`, or nil when the group did not take part.
    static func capture(_ group: Int, of match: NSTextCheckingResult, in text: String) -> String? {
        guard match.range(at: group).location != NSNotFound, let range = Range(match.range(at: group), in: text) else {
            return nil
        }
        return String(text[range])
    }
}
