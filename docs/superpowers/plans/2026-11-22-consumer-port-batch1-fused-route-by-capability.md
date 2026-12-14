# Consumer-Port Batch 1: Fused L2 Top-K Routes by Capability — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `FusedL2TopKKernel` serves 1 to 4,096 dimensions for `k` of 1 to 128 by routing on capability instead of rejecting everything above 768 dimensions, reports the kernel route that served each call, and everything the old guard shielded is re-derived and pinned by a named test. The fused indices-only binding (one site of item 3.2) is fixed in the same batch.

**Architecture:** The 768-dimension limit moves out of `FusedL2TopKParameters.init` into one public, pure capability query on the kernel. The kernel's router, the IVF coarse quantiser and the IVF pipeline all call that query, and every result names the route that served it. Everything behind the guard is fixed and tested first; the guard itself is lifted in the last code task, so no commit on the branch exposes a path that has not been tested.

**Tech Stack:** Swift 6 with SwiftPM, Metal Shading Language 4.0, XCTest.

**Spec:** `vectoraccelerate-agents-brief.md`, revision 2 of 18 November 2026: item 3.1, and the fused indices-only site of item 3.2. Read with `vectoraccelerate-reply.md` (evidence, test recipes, the tolerance bound). Both are kept outside this repository on purpose and are not committed; the owner has them.

## Global Constraints

- Work on branch `gifton/consumer-port-findings`, cut from `dd598e5`, in worktree `.worktrees/consumer-port-findings`. `gifton/vectorcore-0.4.0-alpha1`, `gifton/harness-sp0`, the main checkout and every other worktree stay untouched.
- Limits, exactly: the fused route serves dimension ≤ 768 and `k` ≤ 8. Every route together serves dimension ≤ 4,096 (4,097 throws) and `k` ≤ 128 (129 throws). Warp selection serves `k` ≤ 32.
- Five kernel routes: fused; two-pass with warp selection; two-pass with standard selection; chunked with GPU merge; chunked with CPU merge.
- Decided, not reopened: `FusedL2TopKKernel.encode(into:)` becomes throwing (source break accepted). `maxDimension` stays 768 and is deprecated. `Metal4FusedL2Config.threadgroupSize` is deprecated, not honoured. `maxK` stays 128.
- Item 3.10 is not fixed here. Flat index searches at 768 dimensions and below behave exactly as before.
- No version number is written anywhere. Changelog entries go under `[Unreleased]`. Deprecation attributes carry no version.
- A correctness claim in a comment names the test that exercises it, follows in one step from adjacent code, or is written as an explicit unverified contract. A second instance of a defect gets the mechanical test that closes its kind.
- Tests run against every library the build ships, through `ShippedMetalLibraries`. See "Gate legs" for which build produces which library.
- Ordering fixtures use values exact in Float32: every partial sum is an integer below 2²⁴. Random inputs are compared with a Double reference under the stated bound `(d + 2) × 2⁻²⁴` relative, not a tuned tolerance.
- No timing is asserted or reported in this batch. Any timing assertion would sit inside `PerfGate.strict`.
- Test-first: each new test is seen to fail before the code that makes it pass. One commit per task, message in the repository's style, ending with the `Co-Authored-By` trailer.
- Not built: anything from `kernel-research/02-exact-knn-kernel.md`, `k` above 128, or one distance formula across kernel routes.
- The briefs and the batch report are never committed. No pull request, merge or tag.
- Subagents, if any, run on `fable`.

## Baseline at `dd598e5` (recorded 22 November 2026, before any change)

| Leg | Command | Library loaded | Libraries the tests iterate | Executed | Skipped | Failures |
|---|---|---|---|---:|---:|---:|
| SB-D | `swift test` | `debug.metallib` | plugin, spm | 1830 | 4 | 0 |
| SB-R | `swift test -c release` | `default.metallib` | spm | 1830 | 4 | 0 |
| N-D | `swift test --build-system native` | `debug.metallib` | plugin, runtime | 1830 | 2 | 0 |
| N-R | `swift test --build-system native -c release` | runtime compile | runtime | 1830 | 2 | 0 |

Both release legs print the two expected-failure lines of `CompilerLostStoreCanaryTests`. The SB legs match the gate recorded in `docs/migrations/VECTORCORE-0.4.0-ALPHA1.md`. The two extra skips under Swift Build are the `EpsilonCompileParityTests` pair, which need bundled sources. Load average during the runs was 4 to 8: another suite (VectorCore's UMAP tests) was running on the machine. Logs are kept outside the repository.

## Three facts found at the base that shape the gate

1. **Runtime compilation is reachable only under the native build system.** Swift Build bundles `debug.metallib` and `default.metallib` and no sources. So "both library routes" needs all four legs above, not only the two default commands.
2. **`MTL_SHADER_VALIDATION=1` on its own crashes every test that creates a `Metal4Context`**, at the untouched base (signal 11; a zombie run names `-[MTLComputePipelineDescriptorInternal release]` on a Swift-concurrency thread). With `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` together nothing crashes, which is the pair `FUSED-TOPK-INSTRUMENTATION-CONTRACT.md` already prescribes. This batch runs the shader-validation leg with both variables. The standalone crash is reported as a finding for batch 2, whose acceptance needs that variable alone. Cause not determined: framework or library.
3. **API validation at the base flags three bindings in the suites this batch touches**: the known `fused_l2_topk` index 3 (`result_distances`), fixed here; and `streaming_topk_init` and `streaming_topk_finalize` index 3 in the deprecated `StreamingTopKKernel`, which this batch does not dispatch and reports for batch 2.

## Gate legs

`$BATCH1` is this filter:

```text
FusedL2TopKTestSupportTests|FusedL2TopKCapabilityTests|FusedL2TopKRoutePolicyTests|FusedL2TopKRouteMatrixTests|FusedRouteCallerTests|CapabilitySourceScanTests|FlatIndexRequestSizeCharacterizationTests|FusedL2TopKKernelTests|CapabilityCapPolicyTests|HDBSCANDistanceModuleTests|StreamingTopKKernelTests/testConfigPreservesRequestedKAndInitializeThrowsAboveCap
```

| Leg | Command | Covers |
|---|---|---|
| SB-D, SB-R, N-D, N-R | the four baseline commands, whole suite | every library route, debug and release |
| V-API-SB | `MTL_DEBUG_LAYER=1 swift test --filter "$BATCH1"` | API validation: plugin, spm |
| V-API-N | `MTL_DEBUG_LAYER=1 swift test --build-system native --filter "$BATCH1"` | API validation: plugin, runtime |
| V-SHD-SB | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 swift test --filter "$BATCH1"` | shader validation: plugin, spm |
| V-SHD-N | `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 swift test --build-system native --filter "$BATCH1"` | shader validation: plugin, runtime |

Validation legs use the default error mode, where a violation aborts the process. `MTL_DEBUG_LAYER_ERROR_MODE=nslog` is for diagnosis only.

## Review Focus

Inputs the spec implies but does not list, most likely first. Each is pinned in Task 10 unless its line names another task.

1. **NaN and infinite rows above 768 dimensions.** They now reach `l2_distance_kernel`, compiled with fast math, where they used to reach the fused kernel or a throw. Expected: the library ordering (finite ascending, then +∞, then NaN by index). `testNonFiniteRowsKeepTheLibraryOrderingAbove768Dimensions`.
2. **Degenerate shapes on the newly reachable routes:** one dataset row, one query, `k` far above the row count. Expected: the real entries first, then sentinel padding. `testDegenerateShapesOnEveryRoute`.
3. **Guardrail extremes:** `maxDistanceMatrixBytes` of 0, 1 and a negative value, and `enableChunkedFallback: false` with a matrix over the guardrail. Expected: exact results, and the reported route equals the query. `testGuardrailExtremesStayExact`.
4. **Concurrent calls on mixed routes** through one kernel instance. Expected: every call equals its reference; the indices-only scratch is per call. `testConcurrentCallsOnMixedRoutesAgreeWithTheReference`.
5. **Shapes whose distance matrix size overflows `Int`.** Expected: the route query answers without trapping, and the unchunked route throws instead of trapping. `testRouteQueryDoesNotTrapOnHugeShapes` and `testUnchunkedRouteThrowsWhenTheDistanceMatrixSizeOverflows` (Task 2).

One input is left as a written contract, not a test: `encode(into:)` with `outputDistances: nil` on a command buffer created with unretained references. The kernel cannot see the command buffer. The doc comment says the caller must pass a buffer in that case (Task 6).

## Acceptance map

Every point of item 3.1, with the test that will carry it in the report.

| Point | Test |
|---|---|
| Asked 1: dimension limit belongs to the fused route; above 768 every `k` is exact two-pass | `FusedL2TopKRouteMatrixTests.testExactFixturesMatchTheCPUReferenceOnEveryRoute` |
| Asked 2: one public capability query, called by router, coarse quantiser and IVF pipeline | `FusedL2TopKCapabilityTests.testFusedRouteCanServeTruthTable`; `FusedRouteCallerTests.testIVFCoarsePathFollowsTheCapabilityQuery`; `…testCoarseQuantizerEncodeThrowsExactlyWhenTheFusedRouteCannotServe`; `FusedL2TopKCapabilityTests.testShaderLimitsMatchSwiftCapabilityConstants` |
| Asked 3: route query; result reports the route; the two are equal across the matrix | `FusedL2TopKCapabilityTests.testRouteQueryAnchors…`; asserted per case in both matrix tests; `FusedL2TopKRoutePolicyTests.testResultReportsTheRouteThatServed` |
| Asked 4: merge kernel loaded with `try`; CPU merge only when configured | `FusedL2TopKRoutePolicyTests.testInitThrowsWhenTheMergeKernelIsMissing`; `FusedL2TopKCapabilityTests.testCPUMergeIsChosenOnlyWhenTheConfigurationAsksForIt` |
| Decided: `encode(into:)` throws | `FusedL2TopKRoutePolicyTests.testEncodeThrowsWhenTheFusedRouteCannotServe` |
| Decided: 4,096 served, 4,097 throws, 129 throws, `maxDimension` deprecated | `FusedL2TopKCapabilityTests.testParametersAcceptUpTo4096DimensionsAndThrowAt4097`; `…testParametersThrowAboveK128`; `…testNamedLimits` |
| Shielded 1: all-pairs distance and three two-pass routes above 768 | both matrix tests, dimensions 769 to 4,096 |
| Shielded 2: two-pass selectors at `k` ≤ 8 | `FusedL2TopKRouteMatrixTests.testTwoPassSelectorsServeKOf8AndBelow` |
| Shielded 3: chunked offsets at large dimensions | `FusedL2TopKRouteMatrixTests.testChunkedRouteOffsetsAtLargeDimensions` |
| Shielded 4: clamps of `k` to a capability constant | `CapabilitySourceScanTests.testNoRequestIsClampedToACapabilityConstant`; `CapabilityCapPolicyTests.testFusedDistanceTopKThrowsAboveCapInsteadOfClamping`; `StreamingTopKKernelTests.testConfigPreservesRequestedKAndInitializeThrowsAboveCap` |
| Shielded 5: the fused-only `encode` | `testEncodeThrowsWhenTheFusedRouteCannotServe` |
| Shielded 6: the IVF pipeline's own gate | `FusedRouteCallerTests.testIVFSearchAt768And769DimensionsForNprobe8And9` |
| Shielded 7: two silent selectors | `CapabilityCapPolicyTests.testBatchSelectOverCapSentinelFills`; `CapabilitySourceScanTests.testFusedKernelSelectsThroughEncodeWarpOnly` |
| Shielded 8: HDBSCAN core distances | `FusedRouteCallerTests.testCoreDistancesServeMinSamplesOfNMinus1AndThrowAtN`; `…testShortNeighbourRowThrows`; `…testHDBSCANModuleAt1024Dimensions` |
| Shielded 9: flat index paths and the k-means fallback | `FusedRouteCallerTests.testFlatIndexSearchPathsAt769Dimensions`; `…testKMeansFusedFallbackAt769Dimensions`; `FlatIndexRequestSizeCharacterizationTests` (item 3.10 unchanged) |
| Shielded 10: `maxDimension` and the two tests that assert the throw | rewritten `FusedL2TopKKernelTests.testParametersValidationSuccess` and `…testParametersValidationDimensionAboveTwoPassLimitThrows` |
| Also: `threadgroupSize` | `FusedL2TopKRoutePolicyTests.testThreadgroupSizeIsNotHonoured` |
| Tests: dimensions, `k` values, 769 with 8 and 9, self-join and not, ties and duplicates, both merges, `includeDistances: false`, both references, route asserted | the two matrix tests and `testAllEqualDistancesAreOrderedByIndexOnEveryRoute` |
| Item 3.2, one site: fused indices-only | `FusedL2TopKRoutePolicyTests.testFusedRouteWithoutDistancesBindsDistances`; `…testEncodeWithNilDistancesBindsScratch` (their claim is exercised by the V-API legs) |

---

### Task 1: Test support, and characterization of what must not change

**Files:**
- Create: `Tests/VectorAccelerateTests/Utilities/FusedL2TopKTestSupport.swift`
- Create: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKTestSupportTests.swift`
- Create: `Tests/VectorAccelerateTests/Hardening/FlatIndexRequestSizeCharacterizationTests.swift`
- Commit with this task: this plan file

**Interfaces:**
- Produces, for every later task:

```swift
enum ShippedKernelContexts {
    /// Runs `body` once per library this build ships (`ShippedMetalLibraries.entries`), each time on a fresh
    /// `Metal4Context` whose shader compiler has that library set as its default, so every kernel class
    /// built on the context loads its functions from it.
    static func forEach(_ body: (Metal4Context, _ label: String) async throws -> Void) async throws
}

struct KNNFixture {
    let queries: [[Float]]
    let dataset: [[Float]]
    static func exactIntegers(queryCount: Int, datasetCount: Int, dimension: Int, selfJoin: Bool, seed: UInt64) -> KNNFixture
    static func randomUniform(queryCount: Int, datasetCount: Int, dimension: Int, selfJoin: Bool, seed: UInt64) -> KNNFixture
}

enum KNNReference {
    static let sentinelIndex: UInt32 = 0xFFFF_FFFF
    /// Squared distances in Int arithmetic; each row sorted by (distance, index). Traps unless every value < 1 << 24.
    static func exactSortedRows(_ fixture: KNNFixture) -> [[(index: UInt32, distance: Float)]]
    /// First `k` of a sorted row, padded to `k` with (sentinelIndex, +infinity).
    static func topK(_ row: [(index: UInt32, distance: Float)], k: Int) -> (indices: [UInt32], distances: [Float])
    static func doubleDistances(_ fixture: KNNFixture) -> [[Double]]   // [query][dataset]
    /// (d + 2) × 2⁻²⁴, the relative bound for a Float32 sum of d non-negative squared differences in any order.
    static func summationBound(dimension: Int) -> Double
}
```

`exactIntegers` is fixed as follows so the fixture has ties and duplicates by construction. Five prototype rows with entries in 0...2 from `TestRNG(seed:)`. Dataset row `j` is prototype `j % 5` with coordinate `(j * 7) % dimension` raised by `j % 3`. Query row `q` is prototype `(q + 1) % 5` with coordinate `(q * 11 + 3) % dimension` raised by 1. With `selfJoin`, the queries are the dataset. Entries stay in 0...4, so a squared distance is at most 16 × 4,096 = 65,536. `randomUniform` draws from `-1...1`.

- [ ] **Step 1: Write the support file and its self-tests**

```swift
final class FusedL2TopKTestSupportTests: XCTestCase {
    func testEachContextServesItsOwnLibrary() async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let expected = try ShippedMetalLibraries.entries(device: device).map(\.label)
        var seen: [String] = []
        try await ShippedKernelContexts.forEach { context, label in
            let library = try await context.shaderCompiler.getDefaultLibrary()
            XCTAssertNotNil(library.makeFunction(name: "fused_l2_topk"), label)
            _ = try await FusedL2TopKKernel(context: context)
            seen.append(label)
        }
        XCTAssertEqual(seen, expected)
    }

    func testExactFixtureIsExactInFloat32AndHasTiesAndDuplicates() {
        let fixture = KNNFixture.exactIntegers(queryCount: 5, datasetCount: 150, dimension: 4096, selfJoin: false, seed: 31)
        let rows = KNNReference.exactSortedRows(fixture)            // traps if any distance ≥ 1 << 24
        XCTAssertTrue(rows.contains { row in zip(row, row.dropFirst()).contains { $0.distance == $1.distance } })
        XCTAssertGreaterThan(fixture.dataset.count, Set(fixture.dataset).count)
        XCTAssertEqual(KNNReference.summationBound(dimension: 4096), 4098 * 0x1p-24)
        let padded = KNNReference.topK(Array(rows[0].prefix(2)), k: 4)
        XCTAssertEqual(padded.indices.suffix(2), [0xFFFF_FFFF, 0xFFFF_FFFF])
        XCTAssertEqual(padded.distances.suffix(2), [.infinity, .infinity])
    }
}
```

- [ ] **Step 2: Write the item 3.10 characterization tests**

All on a flat index of dimension 4, capacity 200, with 130 inserted rows. They describe today's behaviour, which the commissioned redesign will invert (its requirement 15); the class comment says so.

```swift
final class FlatIndexRequestSizeCharacterizationTests: XCTestCase {
    func testUnfilteredSearchThrowsOnceKPlusDeletedCountPasses128() async throws
    // remove 127 rows: search(query:k: 1) returns 1 result. Remove one more (128 deleted): it throws
    // IndexError.invalidInput whose message contains "129".
    func testBatchSearchThrowsOnceKPlusDeletedCountPasses128() async throws
    // same two states through search(queries:k: 1) with 2 queries.
    func testFilteredSearchThrowsAtOnceForK65() async throws
    // accept-all filter: k 64 returns 64 results; k 65 throws IndexError.invalidInput whose message contains "130".
}
```

- [ ] **Step 3: Run them at the untouched base**

Run: `swift test --filter 'FusedL2TopKTestSupportTests|FlatIndexRequestSizeCharacterizationTests'`
Expected: 5 tests, 0 failures. If a characterization test fails, the brief's reading of item 3.10 contradicts the tree: stop and tell the owner before going on.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans Tests/VectorAccelerateTests/Utilities/FusedL2TopKTestSupport.swift \
  Tests/VectorAccelerateTests/Hardening/FusedL2TopKTestSupportTests.swift \
  Tests/VectorAccelerateTests/Hardening/FlatIndexRequestSizeCharacterizationTests.swift
git commit -m "test: fixtures for fused top-k routes; pin flat index request sizes"
```

---

### Task 2: The capability query, the route type, and route reporting

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (parameters lines 25–86, result lines 141–178, router lines 367–427, the four result constructions)
- Create: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKCapabilityTests.swift` (no GPU)
- Create: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRoutePolicyTests.swift` (GPU)

**Interfaces:**
- Consumes: Task 1's support types.
- Produces:

```swift
public enum FusedL2TopKRoute: String, Sendable, CaseIterable {
    case fused, twoPassWarpSelection, twoPassStandardSelection, chunkedGPUMerge, chunkedCPUMerge
}

extension FusedL2TopKParameters {
    public static let fusedRouteMaxDimension: Int = 768    // shader MAX_D
    public static let fusedRouteMaxK: Int = 8              // shader K_PRIVATE
    public static let maxSupportedDimension: Int = 4096    // enforced by init from Task 10 on
}

extension FusedL2TopKKernel {
    /// True when the single-pass fused route serves this dimension and k.
    public static func fusedRouteCanServe(dimension: Int, k: Int) -> Bool
    /// The kernel route `execute` takes for this shape under this configuration. Pure; never traps.
    public static func route(for parameters: FusedL2TopKParameters, config: Metal4FusedL2Config = .default) -> FusedL2TopKRoute
    static let fusedThreadsPerThreadgroup: Int = 256       // replaces the literal at line 340; shader MAX_TGS
}

public struct Metal4FusedL2TopKResult { public let route: FusedL2TopKRoute /* new, set by every route */ }
```

`route(for:config:)`: `.fused` when `fusedRouteCanServe`; else chunked (GPU or CPU merge by `preferGPUMergeInChunkedFallback`) when `enableChunkedFallback` and `Q × N × 4` exceeds `maxDistanceMatrixBytes`, with the product formed by overflow-reporting multiplication and an overflow counted as exceeding; else warp for `k` ≤ `Metal4WarpSelectionConfig.maxWarpK`, standard above. `execute` switches on this function and nothing else. The private `fusedMaxK` and `warpOptimizedMaxK` copies go. The unchunked two-pass route throws `VectorError.bufferAllocationFailed` before any allocation or dispatch when `Q × N × 4` overflows `Int`; today that multiplication traps.

- [ ] **Step 1: Write the failing tests**

```swift
// FusedL2TopKCapabilityTests
func testNamedLimits() {
    XCTAssertEqual(FusedL2TopKParameters.fusedRouteMaxDimension, 768)
    XCTAssertEqual(FusedL2TopKParameters.fusedRouteMaxK, 8)
    XCTAssertEqual(FusedL2TopKParameters.maxSupportedDimension, 4096)
    XCTAssertEqual(FusedL2TopKParameters.maxK, 128)
}
func testFusedRouteCanServeTruthTable() {
    let table: [(Int, Int, Bool)] = [(1, 1, true), (767, 8, true), (768, 8, true), (768, 9, false), (769, 8, false),
                                     (769, 1, false), (4096, 1, false), (0, 1, false), (1, 0, false), (-1, 1, false)]
    for (d, k, expected) in table { XCTAssertEqual(FusedL2TopKKernel.fusedRouteCanServe(dimension: d, k: k), expected, "d=\(d) k=\(k)") }
}
func testRouteQueryAnchorsUpTo768Dimensions() throws
// Q 2, N 100 (800 matrix bytes). Default config: (768, 8) .fused; (768, 9) and (768, 32) .twoPassWarpSelection;
// (768, 33) and (64, 128) .twoPassStandardSelection. maxDistanceMatrixBytes 800: not chunked. 799: .chunkedGPUMerge,
// and .chunkedCPUMerge with preferGPUMergeInChunkedFallback false; (768, 8) stays .fused under 799.
// enableChunkedFallback false under 799: (64, 9) .twoPassWarpSelection.
func testCPUMergeIsChosenOnlyWhenTheConfigurationAsksForIt() throws
// over dimensions [1, 64, 768] × k [1, 9, 33, 128] × maxDistanceMatrixBytes [1, 799, 64 MiB]:
// the route is .chunkedCPUMerge only if preferGPUMergeInChunkedFallback is false.
func testRouteQueryDoesNotTrapOnHugeShapes() throws
// Q = N = Int(UInt32.max), dimension 1, k 9: .chunkedGPUMerge by default, .twoPassWarpSelection with chunking disabled.
func testShaderLimitsMatchSwiftCapabilityConstants() throws
// Parses `constexpr [constant] uint NAME = <int>;` from the shader sources (located as ShaderLibraryCompletenessTests does):
// AdvancedTopK.metal K_PRIVATE == fusedRouteMaxK, MAX_D == fusedRouteMaxDimension, MAX_TGS == fusedThreadsPerThreadgroup,
// K4_MAX_K == Metal4WarpSelectionConfig.maxWarpK, MAX_K_PRIVATE == Metal4WarpSelectionConfig.maxBatchK;
// SearchAndRetrieval.metal MAX_K == TopKParameters.maxK; and FusedL2TopKParameters.maxK == TopKParameters.maxK.

// FusedL2TopKRoutePolicyTests, once per shipped library, exact fixture Q 5, N 150, dimension 64
func testResultReportsTheRouteThatServed() async throws
// k 8 → .fused; 9 → .twoPassWarpSelection; 33 → .twoPassStandardSelection; maxDistanceMatrixBytes 740 with k 9 →
// .chunkedGPUMerge, and .chunkedCPUMerge with GPU merge off. Each case: result.route equals the literal and
// FusedL2TopKKernel.route(for:config:), and indices and distance bit patterns equal KNNReference.
func testUnchunkedRouteThrowsWhenTheDistanceMatrixSizeOverflows() async throws
// Parameters Q = N = Int(UInt32.max), dimension 1, k 9, two 4-byte buffers, enableChunkedFallback false:
// execute throws before encoding anything. (At the base this traps; that crash is the red.)
```

- [ ] **Step 2: Run to see them fail**

Run: `swift build --build-tests`
Expected: compile errors naming `FusedL2TopKRoute`, `fusedRouteCanServe` and `route`.

- [ ] **Step 3: Implement the interfaces above in `FusedL2TopKKernel.swift`**

The parameter initialiser still rejects dimensions above 768 in this task; it compares against `fusedRouteMaxDimension`.

- [ ] **Step 4: Run to see them pass**

Run: `swift test --filter 'FusedL2TopKCapabilityTests|FusedL2TopKRoutePolicyTests|FusedL2TopKKernelTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "feat: public capability query and route reporting for fused L2 top-k"
```

---

### Task 3: Load the merge kernel with `try`

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (lines 109–118, 223–226, 283–285, 789)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRoutePolicyTests.swift`

**Interfaces:**
- Produces: `topKMergeKernel` is non-optional. The chunked route's merge follows `preferGPUMergeInChunkedFallback` alone.

- [ ] **Step 1: Write the failing test**

```swift
func testInitThrowsWhenTheMergeKernelIsMissing() async throws {
    // Two libraries compiled from source in the test: empty kernels named fused_l2_topk, l2_distance_kernel,
    // topk_select_batch_kernel, warp_select_small_k_ascending/_descending, batch_select_k_nearest_ascending/_descending;
    // the control also has merge_topk_sorted_kernel.
    let withoutMerge = try stubLibrary(includingMerge: false), control = try stubLibrary(includingMerge: true)
    let context = try await Metal4Context()
    await context.shaderCompiler.setDefaultLibrary(control)
    _ = try await FusedL2TopKKernel(context: context)                      // the stubs are enough to construct
    await context.shaderCompiler.setDefaultLibrary(withoutMerge)
    do { _ = try await FusedL2TopKKernel(context: context); XCTFail("construction must fail without the merge kernel") }
    catch { XCTAssertTrue(String(describing: error).localizedCaseInsensitiveContains("merge"), "\(error)") }
}
```

- [ ] **Step 2: Run to see it fail**

Run: `swift test --filter 'FusedL2TopKRoutePolicyTests/testInitThrowsWhenTheMergeKernelIsMissing'`
Expected: FAIL with "construction must fail without the merge kernel" (today `try?` swallows the error).

- [ ] **Step 3: Implement**

`try await TopKMergeKernel(context:)`; drop the optional binding at line 789. Rewrite the comments at lines 116–117 and 223–226: the merge kernel is required, and a library without it fails at construction (`testInitThrowsWhenTheMergeKernelIsMissing`).

- [ ] **Step 4: Run to see it pass**

Run: `swift test --filter 'FusedL2TopKRoutePolicyTests|FusedL2TopKKernelTests|TopKNaNPolicyTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix: a library without the top-k merge kernel fails at construction"
```

---

### Task 4: Close the kind "`k` clamped to a capability constant"

**Files:**
- Create: `Tests/VectorAccelerateTests/Hardening/CapabilitySourceScanTests.swift`
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (lines 687, 776)
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/TopKSelectionKernel.swift` (lines 451–497)
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/StreamingTopKKernel.swift` (line 59)
- Modify: `Tests/VectorAccelerateTests/Hardening/CapabilityCapPolicyTests.swift`
- Modify: `Tests/VectorAccelerateTests/KernelTests.swift` (`testKClamping`, lines 1459–1468)

**Interfaces:**
- Produces: `TopKSelectionKernel.fusedDistanceTopK` throws `VectorError.invalidInput` for `k` outside 1...128. `Metal4StreamingConfig.init` stores the `k` it is given; `initializeStreaming` already throws above 128.

- [ ] **Step 1: Write the failing tests**

```swift
// CapabilitySourceScanTests — lexical, over Sources/**/*.swift with comments and strings blanked
// (LostStoreShapeGuardTests.mask). The header says what it does not see: a ternary or clamped(to:) form,
// and a capability constant whose name does not match.
func testNoRequestIsClampedToACapabilityConstant() throws
// Flags every `min(` call (also `Swift.min(`) where an argument's last identifier component matches
// ^[A-Za-z]*[Mm]ax[A-Za-z]*(K|Nprobe|Dimension)$. Allow-list: empty, shrink-only. `min(k, count)` does not match.

// CapabilityCapPolicyTests
func testFusedDistanceTopKThrowsAboveCapInsteadOfClamping() async throws
// DotProductKernel, 2 queries × 300 rows of dimension 4: k 129 and k 200 throw; k 128 returns result.k == 128.

// StreamingTopKKernelTests, replacing testKClamping
func testConfigPreservesRequestedKAndInitializeThrowsAboveCap() async throws
// Metal4StreamingConfig(queryCount: 10, k: 500, chunkSize: 1000, totalVectorCount: 10_000).k == 500;
// kernel.initializeStreaming(config:) throws for it; k 128 does not.
```

- [ ] **Step 2: Run to see them fail**

Run: `swift test --filter 'CapabilitySourceScanTests|CapabilityCapPolicyTests/testFusedDistanceTopK|StreamingTopKKernelTests/testConfigPreserves'`
Expected: the scan lists four sites (`FusedL2TopKKernel.swift` twice, `TopKSelectionKernel.swift`, `StreamingTopKKernel.swift`); the other two fail on `k` 128 where 200 or 500 was asked. If the scan lists a fifth site, treat it as a finding: fix it or allow-list it with its reason.

- [ ] **Step 3: Implement**

Delete the two `actualK` clamps in `FusedL2TopKKernel` and use `k`. Guard `k` at the top of `fusedDistanceTopK`. Store `k` unclamped in `Metal4StreamingConfig`, with a comment naming the test.

- [ ] **Step 4: Run to see them pass**

Run: `swift test --filter 'CapabilitySourceScanTests|CapabilityCapPolicyTests|StreamingTopKKernelTests|FusedL2TopKKernelTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix: no kernel entry clamps k to a capability constant"
```

---

### Task 5: The two selectors that do nothing above their cap

**Files:**
- Modify: `Sources/VectorAccelerate/Metal/Shaders/AdvancedTopK.metal` (lines 607–690 and 693–787)
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (the three `warpSelectionKernel.encode` calls)
- Modify: `Tests/VectorAccelerateTests/Hardening/CapabilityCapPolicyTests.swift`, `…/CapabilitySourceScanTests.swift`

**Interfaces:**
- Produces: `batch_select_k_nearest_ascending` and `_descending`, dispatched with `k_param` above 128, write `k_param` sentinel slots per query (index `0xFFFFFFFF`; value +∞ ascending, −∞ descending) from thread 0 and return. Argument lists are unchanged. The fused kernel's warp route calls `encodeWarp` by name.

- [ ] **Step 1: Write the failing tests**

```swift
func testBatchSelectOverCapSentinelFills() throws
// Once per shipped library and direction, by direct dispatch: 3 queries × 10 candidates, k_param 129 and 200,
// threadgroups (1, 3, 1) × 32 threads, outputs poisoned (0xDEADBEEF, 12345) with 2 canary slots past the end.
// Every one of the 3 × k_param slots is a sentinel; the canaries are untouched.
func testFusedKernelSelectsThroughEncodeWarpOnly() throws
// FusedL2TopKKernel.swift (masked) contains `warpSelectionKernel.encodeWarp(` and neither
// `warpSelectionKernel.encode(` nor `encodeBatch(`, so no route of this kernel can reach the batch-select pair.
```

- [ ] **Step 2: Run to see them fail**

Run: `swift test --filter 'CapabilityCapPolicyTests/testBatchSelectOverCap|CapabilitySourceScanTests/testFusedKernelSelects'`
Expected: poison bytes read back for every library; the scan finds `warpSelectionKernel.encode(`.

- [ ] **Step 3: Implement**

In each kernel, compute `output_offset` before the cap test, return for `k_param == 0`, and for `k_param > MAX_K_PRIVATE` fill from `tid == 0` and return, with a comment naming the test. The fill does not depend on the threadgroup width. Switch the three Swift call sites to `encodeWarp`.

- [ ] **Step 4: Run to see them pass**

Run: `swift test --filter 'CapabilityCapPolicyTests|CapabilitySourceScanTests|WarpSelectionPaddingTests|TopKNaNPolicyTests|FusedL2TopKKernelTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix: batch selection sentinel-fills above its cap instead of returning silently"
```

---

### Task 6: `encode(into:)` throws, and the fused route always binds distances

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (lines 296–350, 581–627)
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFCoarseQuantizerKernel.swift` (line 111: add `try`)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRoutePolicyTests.swift`

**Interfaces:**
- Produces:

```swift
@discardableResult
public func encode(
    into encoder: any MTLComputeCommandEncoder, queries: any MTLBuffer, dataset: any MTLBuffer,
    outputIndices: any MTLBuffer, outputDistances: (any MTLBuffer)?, parameters: FusedL2TopKParameters
) throws -> Metal4EncodingResult
```

It throws `IndexError.invalidInput` when `fusedRouteCanServe(dimension:k:)` is false, before touching the encoder. With `outputDistances` nil it allocates a scratch buffer of `numQueries × k` floats, binds it at index 3, and throws `VectorError.bufferAllocationFailed` if that fails. Its doc comment states the contract: the scratch lives through the command buffer's retained references, so a caller using unretained references must pass a buffer. `executeFusedDirect` always allocates the distances buffer itself and returns `distances: nil` when the caller asked for indices only. The shader's `nullptr` tests stay until batch 2's scan.

- [ ] **Step 1: Write the failing tests**

```swift
func testEncodeThrowsWhenTheFusedRouteCannotServe() async throws
// Once per shipped library. Parameters (dimension 64, k 9): encode inside executeAndWait throws IndexError.invalidInput,
// and the poisoned outputs are unchanged. Parameters (64, 8): no throw.
func testEncodeWithNilDistancesBindsScratch() async throws
// Exact fixture Q 5, N 150, dimension 64, k 8, caller's index buffer with 2 canary slots, outputDistances nil:
// indices equal the reference, canaries intact.
func testFusedRouteWithoutDistancesBindsDistances() async throws
// Same fixture through execute(config: Metal4FusedL2Config(includeDistances: false)):
// result.route == .fused, result.distances == nil, indices equal the reference.
```

- [ ] **Step 2: Run to see them fail**

Run: `swift test --filter 'FusedL2TopKRoutePolicyTests/testEncodeThrows'`
Expected: the process stops on the `assert` at line 315 in debug. That crash is the red.

Run: `MTL_DEBUG_LAYER=1 swift test --filter 'FusedL2TopKRoutePolicyTests/test(EncodeWithNil|FusedRouteWithoutDistances)'`
Expected: abort with `missing Buffer binding at index 3 for result_distances[0]`. Without the variable these two pass before and after; their doc comments say the claim is exercised by the V-API legs.

- [ ] **Step 3: Implement the interface above**

- [ ] **Step 4: Run to see them pass**

Run both commands of Step 2, then `swift test --filter 'FusedL2TopKRoutePolicyTests|FusedL2TopKKernelTests|IVFTests|IVFSearchPipelineTests'`
Expected: 0 failures, no abort.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix!: fused encode throws outside its limits and always binds distances"
```

---

### Task 7: Deprecate `Metal4FusedL2Config.threadgroupSize`

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (lines 91–136, 570–575)
- Modify: `Tests/VectorAccelerateTests/KernelTests.swift` (lines 1185–1190, 1278–1284, 1295–1301, 1384–1390: drop the argument)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRoutePolicyTests.swift`

**Interfaces:**
- Produces:

```swift
public init(includeDistances: Bool = true, maxDistanceMatrixBytes: Int = 64 * 1024 * 1024,
            enableChunkedFallback: Bool = true, preferGPUMergeInChunkedFallback: Bool = true)

@available(*, deprecated, message: "threadgroupSize is not honoured: the fused kernel always dispatches 256 threads per threadgroup.")
public init(includeDistances: Bool = true, threadgroupSize: Int, maxDistanceMatrixBytes: Int = 64 * 1024 * 1024,
            enableChunkedFallback: Bool = true, preferGPUMergeInChunkedFallback: Bool = true)

@available(*, deprecated, message: "Not honoured and never read by the kernel.")
public var threadgroupSize: Int { get }     // was a stored `let`; still min(value, 256), or 256 from the new init
```

The deprecated initialiser has no default for `threadgroupSize`, so a call that omits it resolves to the new one.

- [ ] **Step 1: Write the pin**

A deprecation has no red step: nothing changes at run time. The check is the compiler plus this pin, which passes before and after.

```swift
@available(*, deprecated)   // silences the one deliberate use
func testThreadgroupSizeIsNotHonoured() async throws
// Metal4FusedL2Config(threadgroupSize: 64).threadgroupSize == 64, yet encode reports
// threadsPerThreadgroup.width == 256 == FusedL2TopKKernel.fusedThreadsPerThreadgroup,
// and results under that config equal results under Metal4FusedL2Config().
```

- [ ] **Step 2: Implement, and update the five call sites that pass the argument**

- [ ] **Step 3: Verify**

Run: `swift build --build-tests 2>&1 | grep -c "threadgroupSize is not honoured"`
Expected: `0`.

Run: `swift test --filter 'FusedL2TopKRoutePolicyTests|FusedL2TopKKernelTests'`
Expected: 0 failures.

- [ ] **Step 4: Commit**

```bash
git add Sources Tests && git commit -m "deprecate: Metal4FusedL2Config.threadgroupSize was never honoured"
```

---

### Task 8: The IVF pipeline and coarse quantiser ask the capability query

**Files:**
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFCoarseQuantizerKernel.swift` (lines 81–119, 168–173)
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFSearchPipeline.swift` (lines 376–440, 560–567)
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFKernels.swift` (`IVFSearchResult`, `IVFCoarseResult`)
- Create: `Tests/VectorAccelerateTests/Hardening/FusedRouteCallerTests.swift`
- Modify: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKCapabilityTests.swift`

**Interfaces:**
- Produces: `IVFCoarseResult.route: FusedL2TopKRoute`; `IVFSearchResult.coarseQuantizationRoute: FusedL2TopKRoute` (`.fused` on the single-encoder path, otherwise the coarse result's route). `IVFCoarseQuantizerKernel.maxFusedNprobe` becomes a deprecated computed `static var` returning `FusedL2TopKParameters.fusedRouteMaxK`. The local `fusedMaxK` in the pipeline is gone. Both files decide with `FusedL2TopKKernel.fusedRouteCanServe(dimension:k:)`.

- [ ] **Step 1: Write the failing tests**

```swift
// FusedRouteCallerTests — once per shipped library. Exact integer structure: 12 centroids, lists of
// [0, 1, 3, 5, 7, 9, 11, 2, 4, 6, 8, 10] vectors, 3 queries, k 5. Reference: the nprobe nearest centroids by
// (distance, index), then the top 5 of their vectors by (distance, flat index), padded with sentinels.
func testIVFCoarsePathFollowsTheCapabilityQuery() async throws
// dimension 64 and 768: nprobe 8 → coarseQuantizationRoute == .fused; nprobe 9 → .twoPassWarpSelection.
// Indices and distance bit patterns equal the reference in all four cases.
func testCoarseQuantizerEncodeThrowsExactlyWhenTheFusedRouteCannotServe() async throws
// (dimension, nprobe) in [(64, 8), (64, 9), (768, 8), (768, 9)]: encode throws exactly when
// FusedL2TopKKernel.fusedRouteCanServe is false. Task 10 adds (769, 8) and (769, 9).

// FusedL2TopKCapabilityTests.testShaderLimitsMatchSwiftCapabilityConstants gains, inside a deprecated helper:
// IVFCoarseQuantizerKernel.maxFusedNprobe == FusedL2TopKParameters.fusedRouteMaxK
```

- [ ] **Step 2: Run to see them fail**

Run: `swift build --build-tests`
Expected: compile error naming `coarseQuantizationRoute`.

- [ ] **Step 3: Implement the interfaces above**

- [ ] **Step 4: Run to see them pass**

Run: `swift test --filter 'FusedRouteCallerTests|FusedL2TopKCapabilityTests|IVFTests|IVFSearchPipelineTests|IVFCoarseQuantizerKernelTests|IVFValidationTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix: IVF coarse path chooses its kernel route through the capability query"
```

---

### Task 9: HDBSCAN core distances stop clamping `minSamples`

**Files:**
- Modify: `Sources/VectorAccelerate/Modules/HDBSCANDistanceModule.swift` (lines 177–212)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedRouteCallerTests.swift`

**Interfaces:**
- Produces: `computeMST(embeddings:minSamples:)` throws `VectorError.invalidInput` unless `1 ≤ minSamples ≤ n − 1`. An empty input still returns the empty result. A single point throws for every `minSamples`. New internal seam:

```swift
/// The k-th nearest other point's distance per row. Throws `VectorError.invalidOperation` for a row shorter than k + 1.
static func coreDistances(fromNeighbourRows rows: [[(index: Int, distance: Float)]], k: Int) throws -> [Float]
```

Rejecting `minSamples` below 1 goes one step past the brief, which names only the upper edge. Today 0 returns all zeros with no error; that is the same silent kind.

- [ ] **Step 1: Write the failing tests**

```swift
func testCoreDistancesServeMinSamplesOfNMinus1AndThrowAtN() async throws
// Once per shipped library, exact fixture of 12 points in 6 dimensions. minSamples 11: every core distance equals
// sqrt of the reference row's entry 11, bit for bit. minSamples 12, 13 and 0 throw. One point with minSamples 1 throws.
func testShortNeighbourRowThrows() throws
// HDBSCANDistanceModule.coreDistances(fromNeighbourRows: [[(0, 0), (1, 4)], [(1, 0)]], k: 1) throws;
// with the second row [(1, 0), (0, 4)] it returns [2, 2].
```

- [ ] **Step 2: Run to see them fail**

Run: `swift build --build-tests`
Expected: compile error naming `coreDistances(fromNeighbourRows:k:)`. Stub it to `return []` and re-run the first test.
Expected: FAIL, because `minSamples` 12 returns a result today.

- [ ] **Step 3: Implement**

- [ ] **Step 4: Run to see them pass**

Run: `swift test --filter 'FusedRouteCallerTests|HDBSCANDistanceModuleTests|BoruvkaMSTKernelTests'`
Expected: 0 failures.

- [ ] **Step 5: Commit**

```bash
git add Sources Tests && git commit -m "fix: HDBSCAN core distances throw for minSamples at or above the point count"
```

---

### Task 10: Lift the guard

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (lines 38–79; doc comments of the type, `execute` and the helpers)
- Modify: `Sources/VectorAccelerate/Index/Kernels/Clustering/KMeansAssignKernel.swift` (line 195: `private` to internal)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/AdvancedTopK.metal` (comment at lines 191–194)
- Create: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRouteMatrixTests.swift`
- Modify: `…/FusedL2TopKCapabilityTests.swift`, `…/FusedL2TopKRoutePolicyTests.swift`, `…/FusedRouteCallerTests.swift`
- Modify: `Tests/VectorAccelerateTests/KernelTests.swift` (lines 939–971)

**Interfaces:**
- Consumes: everything from Tasks 1 to 9.
- Produces: `FusedL2TopKParameters.init` throws `IndexError.invalidInput` only for a non-positive count, dimension or `k`, for dimension above `maxSupportedDimension` (4,096) and for `k` above `maxK` (128). `maxDimension` carries `@available(*, deprecated, message:)` pointing at `fusedRouteMaxDimension`, `maxSupportedDimension` and the capability query, and nothing in `Sources` reads it. `KMeansAssignKernel.assignFusedL2TopK` is internal so its test can reach it; no shipped library takes that fallback.

The matrix, shared by the first two tests below:

| Axis | Values |
|---|---|
| Dimension | 767, 768, 769, 1,024, 1,536, 4,096 |
| `k` | 1, 8, 9, 32, 33, 128 |
| Shape | Q 5 × N 150; self-join Q = N = 40; Q 3 × N 5 (every `k` above 5 pads) |
| Guardrail | default; chunk-forcing with GPU merge; chunk-forcing with CPU merge. Bytes per shape: 740 (37 rows a chunk, tail of 2), 2,080 (13, tail of 1), 24 (2, tail of 1) |
| `includeDistances` | true, false |

Expected route, written in the test from the spec's literals and not from the library's constants: `.fused` when dimension ≤ 768 and `k` ≤ 8, whatever the guardrail; otherwise the chunked route of the guardrail; otherwise `.twoPassWarpSelection` for `k` ≤ 32 and `.twoPassStandardSelection` above.

- [ ] **Step 1: Write the failing kernel tests**

```swift
// FusedL2TopKRouteMatrixTests — once per shipped library; buffers built once per (dimension, shape)
func testExactFixturesMatchTheCPUReferenceOnEveryRoute() async throws
// Every cell: result.route == expected literal == FusedL2TopKKernel.route(for:config:); all Q × k indices equal
// KNNReference (padding included); distance bit patterns equal it, or result.distances == nil without distances.
func testRandomInputsMatchADoubleReferenceWithinTheSummationBound() async throws
// Every cell with distances: rank r's distance is within summationBound(d) × reference of the reference's rank r
// (exactly 0 where the reference is 0); each returned index's own Double distance is within the same bound of the
// reported value; indices are unique and in range; reported order is ascending with ties by index; routes as above.
// Without distances: indices equal those of the run with distances.
func testAllEqualDistancesAreOrderedByIndexOnEveryRoute() async throws
// 150 identical rows, 5 queries, dimensions 768 and 769, every k and guardrail: indices are 0..<k and distances 0.
func testTwoPassSelectorsServeKOf8AndBelow() async throws
// Dimension 769, k 1...8, default guardrail: .twoPassWarpSelection and exact. Dimension 769, k 33, Q 5 × N 150 under
// 740 bytes: the 2-row tail chunk runs the standard selector at k 2 under both merges, and results are exact.
func testChunkedRouteOffsetsAtLargeDimensions() async throws
// Dimensions 1,536 and 4,096, Q 5 × N 150, k 9 and 33, both merges, 5 chunks: exact, so every chunk's byte offset
// (chunkStart × dimension × 4) addressed the right rows.
func testSelfJoinShapesAt1024Dimensions() async throws
// findNearestNeighbors(queries:dataset:k:) with queries == dataset, random rows: 500 points with k 17 and k 6
// (.twoPassWarpSelection by the query), and 5,000 points with k 17 (.chunkedGPUMerge under the default 64 MiB).
// Every k-th distance of the 500-point sets, and of 32 sampled rows of the 5,000-point set, is within the bound
// of a Double reference.

// Review Focus
func testNonFiniteRowsKeepTheLibraryOrderingAbove768Dimensions() async throws
// Dimension 769, one query at the origin, dataset rows with first coordinate [.nan, 2, 1, .infinity, 1, .nan],
// k 8, default and both chunked guardrails (12 bytes): indices [2, 4, 1, 3, 0, 5, sentinel, sentinel];
// distances [1, 1, 4, +∞, NaN, NaN, +∞, +∞].
func testDegenerateShapesOnEveryRoute() async throws
// Dimensions 768 and 769: N 1 with Q 5, and Q 1 with N 150, every k and guardrail, against KNNReference.
func testGuardrailExtremesStayExact() async throws
// Dimension 769, Q 5 × N 150, k 9: maxDistanceMatrixBytes 0, 1 and -1 give a chunked route with exact results;
// enableChunkedFallback false under 1 byte gives .twoPassWarpSelection with exact results.
func testConcurrentCallsOnMixedRoutesAgreeWithTheReference() async throws
// One kernel, a task group of 16 execute calls cycling the five routes and includeDistances; each equals its reference.

// FusedL2TopKCapabilityTests
func testParametersAcceptUpTo4096DimensionsAndThrowAt4097() // 769, 1024, 4096 construct; 4097 throws, message contains "4096"
func testParametersThrowAboveK128()                          // 128 constructs; 129 throws, message contains "128"
func testRouteQueryAnchorsAbove768Dimensions() throws
// Q 2, N 100: (769, 8), (769, 9), (4096, 1) → .twoPassWarpSelection; (769, 33), (4096, 128) → .twoPassStandardSelection;
// (1024, 16) under 799 bytes → .chunkedGPUMerge, and .chunkedCPUMerge with GPU merge off.

// FusedL2TopKRoutePolicyTests: testEncodeThrowsWhenTheFusedRouteCannotServe gains (769, 8) → throws.
// KernelTests: testParametersValidationSuccess uses 768 and maxSupportedDimension; testParametersValidationDimensionTooLarge
// becomes testParametersValidationDimensionAboveTwoPassLimitThrows (maxSupportedDimension + 1). No test reads maxDimension.
```

- [ ] **Step 2: Write the failing caller tests**

```swift
// FusedRouteCallerTests — once per shipped library
func testIVFSearchAt768And769DimensionsForNprobe8And9() async throws
// Task 8's structure. (768, 8) → .fused; (768, 9), (769, 8), (769, 9) → .twoPassWarpSelection; all four equal the reference.
// testCoarseQuantizerEncodeThrowsExactlyWhenTheFusedRouteCannotServe gains (769, 8) and (769, 9).
func testHDBSCANModuleAt1024Dimensions() async throws
// 100 random points, minSamples 5 and 16. Core distances within summationBound(1024) of a Double reference.
// MST: 99 edges, connected, total weight within (1024 + 2 + 100) × 2⁻²⁴ of a Double Prim reference over mutual
// reachability. The comment derives the bound: each weight is a max of three terms within the summation bound,
// MST weight is monotone and homogeneous in the weights, and the Float total adds n roundings.
func testFlatIndexSearchPathsAt769Dimensions() async throws
// Flat index, dimension 769, 150 exact-fixture rows. search(query:k: 5), search(query:k: 5, filter: even rows) and
// search(queries: 3 rows, k: 5) return the reference's rows and distances.
func testKMeansFusedFallbackAt769Dimensions() async throws
// assignFusedL2TopK with 7 vectors and 5 centroids of dimension 769: assignments equal the reference argmin
// (ties to the smaller index) and distances are exact.
```

- [ ] **Step 3: Run to see them fail**

Run: `swift test --filter 'FusedL2TopKRouteMatrixTests|FusedRouteCallerTests|FusedL2TopKCapabilityTests|FusedL2TopKRoutePolicyTests'`
Expected: every case above 768 dimensions fails with `dimension … exceeds maximum supported dimension 768`; `testParametersAcceptUpTo4096…` fails; cases at 768 and below pass.

- [ ] **Step 4: Lift the guard**

Change the initialiser's dimension bound to `maxSupportedDimension`, deprecate `maxDimension`, make `assignFusedL2TopK` internal, and correct the shader comment and the kernel's doc comments (routing by dimension and `k`; which test pins each claim).

- [ ] **Step 5: Run to see them pass**

Run the command of Step 3, then `swift test --filter "$BATCH1"`.
Expected: 0 failures. A case that is still red is a defect the guard was hiding. Stop, apply superpowers:systematic-debugging, and report it; do not loosen the test.

Note the wall time of `testSelfJoinShapesAt1024Dimensions` under `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. If it exceeds 120 seconds, the 5,000-point shape stays in the four build legs and is left out of the validation legs by name, and the report says so.

- [ ] **Step 6: Commit**

```bash
git add Sources Tests && git commit -m "feat: fused L2 top-k serves up to 4,096 dimensions through the two-pass routes"
```

---

### Task 11: Records, then the whole gate

**Files:**
- Modify: `CHANGELOG.md` (`[Unreleased]`)
- Modify: `docs/stability/FUSED-TOPK-INSTRUMENTATION-CONTRACT.md` (lines 32–39 and 109–115)

**Interfaces:**
- Consumes: the finished code. Produces: the numbers for the report.

- [ ] **Step 1: Write the changelog entries under `[Unreleased]`**

Fixed: the 768-dimension rejection; the indices-only abort under API validation; batch selection silent above its cap; HDBSCAN `minSamples` at or above the point count. Changed: `encode(into:)` throws (source break); a library without the merge kernel fails at construction instead of merging on the CPU without a word; `fusedDistanceTopK` and `Metal4StreamingConfig` no longer clamp `k`; the three deprecations. Added: `FusedL2TopKRoute`, the two queries, the named limits, `Metal4FusedL2TopKResult.route`, `IVFSearchResult.coarseQuantizationRoute`. No version number.

- [ ] **Step 2: Correct the instrumentation contract**

Its routing sentence gains the dimension rule. Its "indices-only fused dispatch" paragraph becomes a closed item naming `testFusedRouteWithoutDistancesBindsDistances`, and the scoped command loses its `--skip`.

- [ ] **Step 3: Run the four build legs**

Run SB-D, SB-R, N-D, N-R. Record the load average and `pgrep -fl 'swift-build|swift-test|swiftpm-testing-helper|xctest|caffeinate'` before each.
Expected: 0 failures on each; skips equal to the baseline (4, 4, 2, 2); the two expected-failure lines in each release leg; executed count equal to 1830 plus the tests this plan adds, the same on all four.

- [ ] **Step 4: Run the four validation legs**

Run V-API-SB, V-API-N, V-SHD-SB, V-SHD-N.
Expected: 0 failures and no abort on each.

- [ ] **Step 5: Commit**

```bash
git add CHANGELOG.md docs/stability && git commit -m "docs: changelog and contract for fused top-k routing by capability"
```

---

### Task 12: Independent review, push, report

- [ ] **Step 1: Review with `/audit deep`** over `dd598e5..HEAD`, reviewers on `fable`. Verify each finding before acting on it (superpowers:receiving-code-review). A confirmed defect is fixed test-first in its own commit, and the legs it touches are re-run. A new masking pattern is appended to `docs/audits/REVIEW-PATTERNS.md`.

- [ ] **Step 2: Push**

```bash
git push -u origin gifton/consumer-port-findings
git ls-remote origin gifton/consumer-port-findings
```

Expected: the remote hash equals `git rev-parse HEAD`.

- [ ] **Step 3: Write the report as plain text for the owner to relay** (not committed, no home-directory paths)

It carries: the branch and pushed commit; the acceptance map with each test's result on each leg; the build system and configuration behind every number; anything declined, with the reason; whether flat index searches behave as before (item 3.10); and these notes for the author:

1. All nine warning positions of item 3.6 were read and are the same idiom.
2. The math-mode pragma probes were re-run with the same results.
3. The fused indices-only fix moved from batch 2 into batch 1.
4. `MTL_SHADER_VALIDATION=1` on its own crashes `Metal4Context` creation at `dd598e5`; this batch ran shader validation together with the API layer.
5. `StreamingTopKKernel` leaves buffer index 3 unbound in its init and finalize kernels.
6. Runtime compilation needs the native build system on this toolchain.

- [ ] **Step 4: Stop.** Batches 2 to 4 start when the owner says.

---

## After the audit (23 November 2026)

This section records what changed after Task 11's gate and Task 12's review. The text above is left as it was approved.

**The first whole-suite gate failed.** `IVFValidationTests.testCommonEmbeddingDimensions` asserted that an IVF search at 1,024 or 1,536 dimensions was refused with an error naming 768. It was a third test pinning the old guard; "Shielded 10" above counts two. The batch filter did not contain it, so the filter passed on every leg while all four full legs failed. `docs/audits/AUDIT-3-shaders.md` and `docs/audits/HARDENING-HANDOFF.md` both described that refusal. The test now holds 1,024 to 4,096 dimensions to the exact results, and the two audit records carry a note that they are superseded.

**Corrections to the acceptance map.**

| Point | Was | Is |
|---|---|---|
| Decided: `maxDimension` stays 768, deprecated | `testNamedLimits`, which never read it | `FusedL2TopKCapabilityTests.testDeprecatedMaxDimensionStays768` |
| Decided: `encode(into:)` throws, before it encodes | `testEncodeThrowsWhenTheFusedRouteCannotServe` through `executeAndWait`, which could not fail on the "before" | the same test through `RefusedEncode.commit` |
| Shielded 6: the IVF pipeline's own gate | a fixture whose answer was the same for `nprobe` 8 and 9 | the planted `IVFExactFixture`, `FusedRouteCallerTests.testIVFFixtureAnswerDependsOnTheNinthCoarseSlot`, and `…testIVFListSearchOnBothSidesOfItsQueryCacheLimit` |
| Shielded 8: HDBSCAN | tree weight on uniform points, which the tree kernel barely moves | adds `…testHDBSCANTreeEdgesAreMutualReachabilityAbove768Dimensions` and `…testCoreDistancesServeMinSamplesOf127AndThrowAbove` |
| Shielded 9: flat index | a filtered search that never doubled | the filter forces requests of 10, 20, 40 and 80 |
| Shielded 10 | two tests | three: also `IVFValidationTests.testCommonEmbeddingDimensions`, with `…testIndexIVFSearchAbove768DimensionsOnEveryShippedLibrary` and `FusedRouteCallerTests.testIndexesRefuseDimensionsAboveTheKernelLimit` |
| Not in the map | `chunkedFindNearestNeighbors` and the VectorCore overload of `findNearestNeighbors`, both shielded by the guard and untested | `FusedL2TopKRoutePolicyTests.testChunkedEntryFollowsTheRouterAndMatchesTheReference`; `…testVectorCoreOverloadAt769Dimensions` |

**The validation filter grew.** `$BATCH1` is now the filter above followed by

```text
|IVFValidationTests/testCommonEmbeddingDimensions|IVFValidationTests/testIndexIVFSearchAbove768DimensionsOnEveryShippedLibrary
```

**Not taken in this batch, and reported:** a guard in the default gate for the fused indices-only binding (the class closure of item 3.2); the pooled buffers that outlive their leases in `IVFSearchPipeline.prepareIndexStructure` and `IVFSearchResult` (now warned about in both doc comments); device-limit checks on the allocations of the chunked routes.
