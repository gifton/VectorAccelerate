# Consumer-Port Batch 2: Every Declared Buffer Bound Under Validation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every kernel entry point runs with each optional buffer argument nil under Metal API validation and under shader validation, in debug and in release, on every library route; two mechanical guards keep it so; one local job runs the whole suite under the validation layers; and a context keeps serving when more operations are in flight than its command queue holds.

**Architecture:** The host always binds every buffer a shader declares. An absent input gets a small persistent zero buffer. An absent output gets either a full-size scratch buffer, or a persistent dummy that is never written because the host clears the shader's write flag in the same place it binds the dummy. No shader compares a buffer argument with `nullptr`: "absent" is a flag in bytes the parameter structs already pad with, where 0 means "present", so a raw caller with the old zero padding and a bound buffer behaves as before. No shader argument list changes, so nothing that dispatches a shader directly has to move. Separately, a context's encode closure becomes synchronous, so that nothing can suspend between creating a command buffer and committing it.

**Tech Stack:** Swift 6.4 with SwiftPM, Metal Shading Language 4.0, XCTest; Python 3 and zsh for the job.

**Spec:** `vectoraccelerate-agents-brief.md`, revision 2 of 18 November 2026: item 3.2. Read with `vectoraccelerate-reply.md` (C7, N7). Both are kept outside this repository on purpose and are not committed; the owner has them. This batch also takes what batch 1's report assigned to it.

## Global Constraints

- Work on branch `gifton/consumer-port-findings` in worktree `.worktrees/consumer-port-findings`, on top of `b3c19c1`. `gifton/vectorcore-0.4.0-alpha1`, `gifton/harness-sp0`, the main checkout and every other worktree stay untouched.
- Public Swift signatures keep their optional buffer parameters. A signature changes only where this plan names it: three raw `encode` entries of `WarpOptimizedSelectionKernel` gain `throws` (decision B), and the closures of `Metal4Context.execute` and `executeAndWait` lose `async` (decision E).
- No shader's argument list or buffer indices change. A flag goes into bytes a parameter struct already pads with, and its zero value means "the buffer is present".
- A flag and the buffer it describes are derived from the same optional, in the function that binds the buffer, and nowhere else.
- Where an unused output is small, the remedy is a full-size scratch buffer with no flag, or a dummy with a flag the host sets. A dummy with a caller-supplied flag is not used anywhere.
- No version number is written anywhere. Changelog entries go under `[Unreleased]`.
- A correctness claim in a comment names the test that exercises it, follows in one step from adjacent code, or is written as an explicit unverified contract. A second instance of a defect gets the mechanical test that closes its kind.
- Tests run against every library the build ships, through `ShippedKernelContexts`. Runtime compilation is reachable only with `--build-system native`, so "both library routes" means all four build legs.
- "Under validation" in a step means the named filter run three times with `Scripts/run_validation_gate.sh` (Task 1), on the Swift Build and native debug builds: with `MTL_DEBUG_LAYER=1`, with `MTL_SHADER_VALIDATION=1` (from Task 2 on), and with both.
- A test whose claim only a validation layer can check says so in its comment and is listed in `ValidationRelaunchTests.validationOnlySelectors` (Task 14; `docs/audits/REVIEW-PATTERNS.md`, entry 31).
- No timing is asserted. Any timing assertion would sit inside `PerfGate.strict`. The one measurement of the batch (Task 13) is reported with its load average, as the gate is.
- Test-first: each new test is seen to fail, for the stated reason, before the code that makes it pass. One commit per task, ending with the `Co-Authored-By` trailer.
- The briefs and the batch report are never committed. The branch is pushed when the batch is done; no pull request, merge or tag.
- Executed inline in this session, as batch 1 was. Subagents, if any, run on `fable`. The batch is reviewed with `/audit deep` before it is pushed.

## Baseline at `b3c19c1` (the pushed head of batch 1)

Whole suite, from batch 1's gate on this commit (24 November 2026 UTC, one-minute load average 3.6 to 7.4):

| Leg | Command | Executed | Skipped | Failures |
|---|---|---:|---:|---:|
| SB-D | `swift test` | 1892 | 4 | 0 |
| SB-R | `swift test -c release` | 1892 | 4 | 0 |
| N-D | `swift test --build-system native` | 1892 | 2 | 0 |
| N-R | `swift test --build-system native -c release` | 1892 | 2 | 0 |

Both release legs print the two expected-failure lines of `CompilerLostStoreCanaryTests`.

### What the suite does under Metal API validation today

A validation failure aborts the process, so one run of the suite stops at the first one. The survey tool of Task 1 runs every test class in its own process and, when a class dies, records the test that was running and runs the rest again. On the native debug build at `b3c19c1`, with `MTL_DEBUG_LAYER=1`, 26 November 2026 (294 seconds):

1,892 tests: 1,850 passed, 2 skipped, **40 aborted**. Every abort is "missing Buffer binding".

| Kernel function | Unbound argument | Tests that abort |
|---|---|---:|
| `elementwise_operation_kernel` | `input_b`, index 1 | 11 |
| `parallel_reduce_kernel` | `input_indices`, index 1 | 9 |
| `quantize_int8_kernel`, `quantize_int4_kernel` | `scales`, index 2 | 10 |
| `l2_normalize_general_kernel`, `_512_`, `_768_`, `_1536_` | `norms`, index 2 | 6 |
| `l2_normalize_inplace_kernel` | `norms`, index 1 | 1 |
| `streaming_topk_init` | `num_queries`, index 3 | 3 |

Validation reports the first missing binding of a dispatch and stops there, so this table is a floor. Behind it, by reading: `zero_points` (index 3) of the four quantization kernels, `output_indices` (index 3) of the reduction, `operand` (index 1) of `elementwise_inplace_kernel`, `Q` (index 3) of `streaming_topk_finalize`, and `values` (index 2) of the four warp and batch selection kernels, which no existing test reaches with nil.

Every test that dispatches one of these shaders directly, without the kernel class, already binds every declared buffer (none of them is among the forty), so none has to change.

### What shader validation adds

The same survey with `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1` (360 seconds, load average 4.6 to 5.4 while it ran): 1,840 passed, 2 skipped, **50 aborted**. Forty are the ones above, with the same messages. The other ten are one kernel:

| Kernel function | Failure | Tests that abort |
|---|---|---:|
| `computeBasicStatistics` | "total used threadgroupMemoryLength(57344) must be <= 32768" | 10 |

`StatisticsShaders.metal` keeps `threadgroup StatsAggregate sharedStats[1024]` at 28 bytes each: 28,672 bytes of static threadgroup memory, which shader validation doubles past this device's 32,768. It is the kind the fused top-k and IVF list instrumentation contracts fixed for their kernels, and the check reply N7 expected this job to make. It is not an unbound buffer. See decision F.

### Shader validation on its own

`MTL_SHADER_VALIDATION=1` without `MTL_DEBUG_LAYER=1` kills any process that creates a `Metal4Context` (signal 11 in `objc_release` while an autorelease pool drains on a Swift-concurrency thread). A standalone program of about ninety lines, with no VectorAccelerate code, reproduces it on macOS 27.0.1 (26A434), three runs of three per row:

| Metal entry point | Shader validation alone | Both layers |
|---|---|---|
| `makeComputePipelineState(function:)`, async | crashes | passes |
| `makeComputePipelineState(function:completionHandler:)` | crashes | passes |
| `makeComputePipelineState(function:)`, synchronous | passes | passes |
| `makeComputePipelineState(descriptor:options:)`: async, handler and synchronous | passes | passes |
| `makeLibrary(source:options:)`: async and handler | passes | passes |

So it is a defect in Metal's asynchronous, function-only pipeline entry under that one setting, not in this library. The library calls that entry in 126 places: 125 awaited calls on a raw `MTLDevice` in 40 files, and the completion-handler call inside `MetalDevice.makeComputePipelineState(function:)`. An app developer reaches the setting by switching Shader Validation on and API Validation off in an Xcode scheme.

What the suite does under shader validation alone, once pipeline creation survives it, is not known yet: Task 2 takes that baseline.

### A context under load

Batch 1 reported that a `Metal4Context` stops making progress with more than about 64 operations in flight (48 simultaneous `findNearestNeighbors` calls returned, 80 hung). The mechanism, isolated on 26 November with a standalone program that uses no VectorAccelerate code:

| What the submitting actor does | 48 | 64 | 65 | 80 | 200 operations |
|---|---|---|---|---|---|
| Awaits an encode closure typed `async` between creating the command buffer and committing it (what `executeAndWait` does) | finish | finish | no progress | no progress | no progress |
| Calls an encode closure typed synchronous | finish | finish | finish | finish | finish |
| Encodes on the actor and keeps the command buffer alive across the completion wait | finish | finish | finish | finish | finish |

Debug and release builds give the same table. A Metal command queue allows 64 command buffers that are not yet complete, and `makeCommandBuffer()` blocks its thread when they are all taken. `executeAndWait` creates the command buffer on the actor and then awaits its encode closure, which is typed `async` and so runs off the actor. With 65 callers, 64 hold a command buffer they have not committed and wait to get back on the actor, while the 65th sits on the actor inside `makeCommandBuffer()`. Nothing can move. The third row shows that a committed command buffer gives its slot back when the GPU completes it, whoever still holds a reference.

In `Sources/`, 109 closures are passed to `executeAndWait` and 2 to `executeBlitAndWait` (whose closure is synchronous already). Two of them await: `Integration/VectorCoreIntegration.swift` lines 60 and 90, both `await context.calculateThreadGroups(for:)`. None of the 59 in `Tests/` awaits. The four kernels that create their own command buffers (`KMeansAssignKernel`, `KMeansUpdateKernel`, `LearnedDistanceKernel`, `QuantizationStatisticsKernel`) have no `await` between creation and commit. The consumer passes no closure to a context and creates no command buffer.

## Decisions for the owner

Each has a default this plan is written to. On 26 November the owner agreed to A, B, C, D and F as defaulted, and brought E into the batch.

- **A. Work around the Metal defect (Task 2).** Default: yes. Every pipeline is created through one helper that uses the descriptor entry, a scan forbids the other spelling, and the acceptance then runs under `MTL_SHADER_VALIDATION=1` alone, as item 3.2 words it. It touches 40 files, one line each. If no: shader validation is run only together with the API layer, the four shader-alone legs are dropped, and the report says why.
- **B. Three raw entries gain `throws` (Task 9).** `WarpOptimizedSelectionKernel.encode`, `encodeWarp` and `encodeBatch` allocate a scratch buffer when `outputValues` is nil, and an allocation can fail. Default: yes, as `FusedL2TopKKernel.encode` and `BatchMatrixKernel.encodeFused` already did. The consumer calls none of them. The four shaders take their counts as separate arguments and have no parameter struct, so the alternative is a new flag argument, which changes four argument lists and every test that dispatches them directly.
- **C. The IVF pooled-buffer fix is in this batch (Task 12).** Default: yes, as recommended on 26 November.
- **D. A test in the default suite that re-launches the validation-only tests under API validation (Task 14).** Default: yes. Without it a regression of any binding fixed here passes `swift test` and is caught only by the local job. It adds a child process to each leg; I will report the seconds.
- **E. The `Metal4Context` hang above 64 operations in flight is in this batch (Task 13), by the owner's word of 26 November.** What I chose: the encode closures of `execute` and `executeAndWait` lose `async`. A closure that does not await compiles unchanged, which is every caller in this repository but two, and the consumer. A closure that awaits stops compiling, and that is the closure that can stall the context. The alternative keeps the type and adds an admission queue in front of command-buffer creation; it needs waiter and cancellation bookkeeping, and it still stalls when closures that hold a slot await the context. Say so before Task 13 if you want the alternative.
- **F. The statistics kernel that does not fit under shader validation is not fixed in this batch.** Default: left out and reported. The likely remedy is to cap that kernel at 512 lanes (14,336 bytes, 28,672 when doubled). I have not scoped it: it would touch the shader constant, the host's choice of width and the tests that dispatch that kernel at chosen widths, and it needs a throughput comparison, because the kernel reduces its whole input in one threadgroup. It is a different kind of change from a binding and has its own numbers to look at. Until then its ten tests are a named, shrink-only list in the job, checked on every gate to still abort for this reason. Say so if you want it in this batch as an extra task.

## Gate legs

| Leg | Command | Covers |
|---|---|---|
| SB-D, SB-R, N-D, N-R | the four baseline commands, whole suite | every library route, debug and release |
| V-API × 4 | the same four with `MTL_DEBUG_LAYER=1`, whole suite | API validation |
| V-SHD × 4 | the same four with `MTL_SHADER_VALIDATION=1` alone, whole suite | shader validation, as item 3.2 words it (after Task 2) |
| V-BOTH × 4 | the same four with both variables, whole suite | the pair the existing contracts prescribe |

Sixteen legs, run by `Scripts/run_validation_gate.sh` (Task 1). A whole-suite survey took five to six minutes per leg at the baseline. The validation legs use the default error mode, where a violation aborts the process; `MTL_DEBUG_LAYER_ERROR_MODE=nslog` is for diagnosis only. When a validation leg aborts, the survey tool names every test that does.

A leg whose environment has entries in `Scripts/validation-known-aborts.txt` (decision F) skips those tests and then runs exactly those through the survey tool, which must report each as the file records it. A listed test that passes fails the gate, so the list cannot outlive its reason.

## Review Focus

Inputs item 3.2 implies but does not list, most likely first. Each has a test in the task named.

1. **A flag and a buffer that disagree.** `storeNorms: true` with `norms: nil`; a per-channel quantization type with `scales: nil`; an index-returning reduction on its first pass. Expected: what the shaders' own fallbacks do today (no norms written; the global scale and zero point; positions stand in for indices), with nothing written to a dummy. Tasks 6, 7, 8.
2. **A raw caller with the old zero padding and a bound buffer.** Expected: the buffer is used, exactly as before. The flags are "absent" flags for this reason. Tasks 5, 6, 8.
3. **Entries no existing test reaches with nil:** `elementwise_inplace_kernel` (`operand`), both dequantize kernels, warp and batch selection with `includeValues: false`. Tasks 5, 6, 9.
4. **Zero-length shapes on an entry that now allocates scratch.** Metal refuses a zero-length buffer. Expected: a `queryCount` or `k` of 0 throws invalid input and encodes nothing. Task 9.
5. **Shader validation roughly doubles a kernel's static threadgroup memory** (reply N7). Expected: every pipeline this batch touches still fits under `MTL_SHADER_VALIDATION=1`; the per-task runs under validation and the V-SHD and V-BOTH legs are the check, and the one kernel that does not fit today is decision F. Task 16.
6. **A closure that throws, or a task that is cancelled, while more than 64 operations are in flight.** Expected: its command buffer's slot comes back, and the operations after it complete. Task 13.

Left as written contracts, not tests: a caller that passes an optional output buffer shorter than the kernel writes (raw storage is the caller's responsibility, as the existing contracts say), and a command buffer made with unretained references into which an entry encodes its own scratch buffer (the entry's doc comment says the caller must pass a buffer then, as `FusedL2TopKKernel.encode` already says). And for the context: a caller of `makeCommandBuffer()` or `makeCommandBufferUnsafe()` who awaits the context before committing what it holds.

## Acceptance map

| Point of item 3.2 | Carried by |
|---|---|
| 1. Every kernel entry point passes with each optional argument nil, under each layer, debug and release | `OptionalBufferArgumentTests`, all nine tests, on the twelve validation legs; and the whole suite on those legs |
| 2a. Shader scan: fails when a shader tests a buffer argument against `nullptr` | `BufferBindingScanTests.testNoShaderComparesABufferArgumentWithNull` |
| 2b. Swift-side list: every kernel method with an optional buffer parameter, and the validation test exercises exactly that list | `BufferBindingScanTests.testEveryOptionalBufferParameterIsExercised` |
| 3. Remedy per site, flag and buffer from one optional | Tasks 5 to 9; each flag is set only in the function that binds its buffer |
| 4. Argument lists move together | none changes: Task 16 checks that the batch's diff of `*.metal` touches no line holding `[[buffer(`, and the tests that dispatch shaders directly pass unchanged on every leg |
| 5. A job that runs the kernel suites under both variables, locally first | `Scripts/run_validation_gate.sh`, `Scripts/validation_survey.py`, `Scripts/validation-known-aborts.txt`, `docs/stability/METAL-VALIDATION-CONTRACT.md` |
| From batch 1's report: shader validation on its own | Task 2; `PipelineCreationScanTests`; the V-SHD legs |
| From batch 1's report: `streaming_topk_init` and `_finalize` leave index 3 unbound | Task 11 |
| From batch 1's report: two more null tests in the batch-select kernels | Task 9 |
| From batch 1's report: device-limit checks on the fused kernel's other allocations | Task 4 |
| From batch 1's report: a guard in the default run for a binding only validation can see | Task 14 |
| Recommended on 26 November: IVF pooled buffers that outlive their leases | Task 12 |
| Added by the owner on 26 November: a context that stops with more than 64 operations in flight | Task 13; `ContextSubmissionTests` |

---

### Task 1: The validation job, the survey tool and the baseline

**Files:**
- Create: `Scripts/validation_survey.py`
- Create: `Scripts/run_validation_gate.sh`
- Create: `Scripts/validation-known-aborts.txt`
- Create: `docs/stability/METAL-VALIDATION-CONTRACT.md`
- Commit with this task: this plan file

**Interfaces:**
- Produces, for every later task:

```text
Scripts/validation_survey.py --bundle <.xctest> --tests <file from `swift test list`> --out <dir>
                             [--env KEY=VALUE ...] [--only <regex on class name>] [--timeout <seconds>]
  Runs each XCTest class in its own process and gives every test one outcome: passed, failed, skipped,
  ABORT (the process died in it), HANG, NOT-RUN. After an abort it runs the rest of the class again.
  Writes <out>/results.json, <out>/summary.txt (aborts grouped by message) and one log per class and attempt.
  Exit status 0 only when no test ended as failed, ABORT, HANG or NOT-RUN.

Scripts/run_validation_gate.sh <out-dir> [--builds sb-debug,sb-release,n-debug,n-release]
                               [--envs normal,api,shader,both] [--filter <regex>]
  One leg per build and environment (default: all sixteen), each a `swift test` of the whole suite or of the
  filter. `api` is MTL_DEBUG_LAYER=1, `shader` is MTL_SHADER_VALIDATION=1, `both` sets the two.
  <out-dir>/summary.txt records per leg: head commit, dirty paths, command, load average before and after,
  exit status, XCTest's totals, failed and skipped tests, and for a run that died the test it died in.
  Tests listed for the leg's environment in Scripts/validation-known-aborts.txt are skipped in that run and then
  run on their own through validation_survey.py; the leg passes only if each ends as the file records.

Scripts/validation-known-aborts.txt
  One line per test: environment, Class/test, outcome, a substring of the message. Shrink-only.
  Starts with the ten computeBasicStatistics tests under `both`. Task 2 adds what `shader` alone shows.
```

The scripts hold no machine paths: the worktree is the current directory, the runner comes from `xcrun --find xctest`, a bundle from `swift build --show-bin-path`, and output goes where the caller says.

- [ ] **Step 1: Write the two scripts** from the versions used to take the baseline above, and the list.

- [ ] **Step 2: Reproduce the baseline with the committed tool**

Run: `swift build --build-tests --build-system native`, `swift test list --build-system native > <scratch>/tests.txt`, then `python3 Scripts/validation_survey.py --bundle <bin-path>/VectorAcceleratePackageTests.xctest --tests <scratch>/tests.txt --out <scratch>/base-api --env MTL_DEBUG_LAYER=1`
Expected: `totals: ABORT 40, passed 1850, skipped 2`, with the six rows of the first table. With `--env MTL_SHADER_VALIDATION=1` added: `ABORT 50`, the ten more being the statistics kernel. This is the red state the batch starts from.

- [ ] **Step 3: Write the contract's first version**: what each layer catches; the three rules (every declared buffer bound; no null tests on buffer arguments; a flag and its buffer from one optional); how to run the job and read its summary; the two baseline tables; the Metal defect with its probe table.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans Scripts/validation_survey.py Scripts/run_validation_gate.sh Scripts/validation-known-aborts.txt docs/stability/METAL-VALIDATION-CONTRACT.md
git commit -m "test: a job that runs the suite under the Metal validation layers, and its baseline"
```

### Task 2: Pipelines are created through one entry that survives shader validation (decision A)

**Files:**
- Create: `Sources/VectorAccelerate/Core/ComputePipelineFactory.swift`
- Create: `Scripts/probes/shader-validation-pipeline-entry/probe.swift` (the standalone probe, with its build and run commands in a comment)
- Create: `Tests/VectorAccelerateTests/Hardening/PipelineCreationScanTests.swift`
- Modify: the 125 awaited `makeComputePipelineState(function:)` calls in `Sources/` (40 files); the completion-handler call inside `MetalDevice.makeComputePipelineState(function:)` (`Core/MetalDevice.swift:350`); the two awaited calls in `Tests/` (`Metal4ShaderCompilationTests.swift:673`, `Hardening/OptionalBiasValidationTests.swift:105`)

**Interfaces:**
- Produces:

```swift
extension MTLDevice {
    /// Builds a compute pipeline through the descriptor entry.
    func makeComputePipelineStateViaDescriptor(function: any MTLFunction, label: String? = nil) async throws -> any MTLComputePipelineState
}
```

Internal. It awaits `makeComputePipelineState(descriptor:options:)` with a descriptor that holds only the function and the label. `MetalDevice.makeComputePipelineState(function:)` stays public, calls it, and keeps mapping a failure to `VectorError.pipelineCreationFailed`. The synchronous calls in `Tests/` stay: the synchronous entry survives.

- [ ] **Step 1: Write the tests, and see the scan fail**

```swift
final class PipelineCreationScanTests: XCTestCase {
    /// Over Sources/**/*.swift with comments and strings masked: no call is spelled
    /// `makeComputePipelineState(function:`. (The declaration of MetalDevice's public method of that name is
    /// not a call.) In an async context that spelling resolves to the asynchronous entry, which dies under
    /// MTL_SHADER_VALIDATION=1 alone.
    func testNoPipelineIsBuiltThroughTheFunctionOnlyEntry() throws

    /// The scanner sees `try await device.makeComputePipelineState(function: f)`, a line break before the
    /// argument label, and the completion-handler form; it does not see `makeComputePipelineState(descriptor:`
    /// or the declaration.
    func testPipelineEntryScannerFixtures()

    /// For every function of every shipped library: the pipeline from the helper and the pipeline from the
    /// synchronous function-only entry report the same maxTotalThreadsPerThreadgroup, threadExecutionWidth and
    /// staticThreadgroupMemoryLength. This is the check behind "the descriptor entry builds the same pipeline".
    func testDescriptorEntryBuildsTheSamePipelineAsTheFunctionEntry() async throws
}
```

Run: `swift test --filter PipelineCreationScanTests`
Expected: does not compile until the helper exists; with an empty helper stub, the scan FAILS listing 126 calls.

If the third test adds more than 20 seconds to a debug leg, it runs over `PipelineCacheKey.commonKeys` and every function this batch touches, and the ledger says so.

- [ ] **Step 2: See the crash it is for**

Run: `MTL_SHADER_VALIDATION=1 swift test --filter FusedL2TopKTestSupportTests/testEachContextServesItsOwnLibrary`
Expected: the test process dies with signal 11.

- [ ] **Step 3: Add the helper and move every call to it.**

- [ ] **Step 4: All pass**

Run: `swift test --filter PipelineCreationScanTests` and the command of Step 2.
Expected: PASS, and the second no longer dies.

- [ ] **Step 5: Nothing else moved.** Run the four baseline legs.
Expected: 1,895 executed (three new tests), the same skips, 0 failures.

- [ ] **Step 6: Take the baseline under shader validation alone.** Survey the native debug build with `--env MTL_SHADER_VALIDATION=1`.
Expected: no process dies in pipeline creation. What else it shows is recorded as it is: add a `shader` line to `Scripts/validation-known-aborts.txt` for each statistics test that does not pass, and stop and report before Task 3 if anything other than the statistics kernel and the bindings of the first table fails.

- [ ] **Step 7: Commit** `fix: pipelines are built through the descriptor entry, which survives shader validation on its own`

### Task 3: The two guards, and the table they hold the batch to

**Files:**
- Create: `Tests/VectorAccelerateTests/Hardening/BufferBindingScanTests.swift`
- Create: `Tests/VectorAccelerateTests/Hardening/OptionalBufferArgumentTests.swift`

**Interfaces:**
- Produces:

```swift
final class BufferBindingScanTests: XCTestCase {
    /// Per shader file, how many null tests on buffers are still there. Shrink-only: the scan must find exactly
    /// this many, so a removed one fails until the number goes down. Empty, then deleted, at the end of the batch.
    static let nullTestsStillInShaders: [String: Int]
    /// Over Sources/**/*.metal with comments masked. Rule 1: the token `nullptr` or `NULL`. Rule 2: a name
    /// declared with `[[buffer(` in the same file used as a truth value (`if (name)`, `!name`, `name ?`,
    /// `name &&`, `name ||`).
    func testNoShaderComparesABufferArgumentWithNull() throws
    func testNullTestScannerFixtures()

    /// Every `func` in Sources with a parameter of type `(any MTLBuffer)?` or `MTLBuffer?`, keyed
    /// "File.swift: method(parameter)". The keys must equal OptionalBufferArgumentTests.covered's keys plus
    /// `notYetExercised`, in both directions; a key found twice fails. For each covered key the named test
    /// method exists in OptionalBufferArgumentTests.swift, and for `.passesNil` its body holds a call of that
    /// method with `parameter: nil`. Blind to an optional buffer carried in a struct or returned by a closure.
    static let notYetExercised: Set<String>     // shrink-only; empty, then deleted, at the end of the batch
    func testEveryOptionalBufferParameterIsExercised() throws
    func testOptionalParameterScannerFixtures()
}

final class OptionalBufferArgumentTests: XCTestCase {
    enum Reach {
        case passesNil          // the test calls the method itself with nil
        case through(String)    // a private helper, reached through the named public entry
    }
    /// Scan key -> the test of this class that exercises it, and how.
    static let covered: [String: (test: String, reach: Reach)]
}
```

The scan finds 19 keys today, from 16 functions:

```text
KMeansPipeline.swift: fit(initialCentroids)                    BatchMatrixKernel.swift: encodeFused(bias)
ElementwiseKernel.swift: encode(inputB)                        ElementwiseKernel.swift: encodeInPlace(operand)
ElementwiseKernel.swift: execute(inputB)                       FusedL2TopKKernel.swift: encode(outputDistances)
L2NormalizationKernel.swift: encode(norms)                     L2NormalizationKernel.swift: encodeInPlace(norms)
ParallelReductionKernel.swift: encodeReductionPass(inputIndices)     (private)
ParallelReductionKernel.swift: encodeReductionPass(outputIndices)    (private)
ParallelReductionKernel.swift: blitToShared(indexBuffer)             (private)
ScalarQuantizationKernel.swift: encodeQuantize(scales)         ScalarQuantizationKernel.swift: encodeQuantize(zeroPoints)
ScalarQuantizationKernel.swift: encodeDequantize(scales)       ScalarQuantizationKernel.swift: encodeDequantize(zeroPoints)
UMAPGradientKernel.swift: executeEpoch(randomTargets)
WarpOptimizedSelectionKernel.swift: encodeWarp(outputValues)   WarpOptimizedSelectionKernel.swift: encodeBatch(outputValues)
WarpOptimizedSelectionKernel.swift: encode(outputValues)
```

`StreamingTopKKernel.streamingTopK` takes a closure that returns an optional buffer; it is not a buffer parameter and not a key.

- [ ] **Step 1: Write both scans with their fixtures, and the four table tests whose kernels already bind**

```swift
/// Each runs on every shipped library and holds results to a CPU reference. Under MTL_DEBUG_LAYER=1 an
/// unbound buffer aborts the process, which is the claim these tests exist for (REVIEW-PATTERNS 31).
func testFusedTopKWithoutDistances() async throws          // encode(outputDistances: nil): indices equal KNNReference
func testBatchMatrixWithoutBias() async throws             // encodeFused(bias: nil): C = A × B on small integers, exact
func testUMAPEpochWithoutRandomTargets() async throws      // executeEpoch(randomTargets: nil): returns; the embedding stays finite
func testKMeansFitWithoutInitialCentroids() async throws   // fit(initialCentroids: nil): one centroid per cluster, all finite
```

- [ ] **Step 2: See the shader scan fail on the tree as it is**

Run it once with `nullTestsStillInShaders` empty.
Expected: FAIL with 21 hits: `AdvancedTopK.metal` 10, `DataTransformations.metal` 4, `L2Normalization.metal` 3, `SearchAndRetrieval.metal` 2, `OptimizedMatrixOps.metal` 1, `ProductQuantization.metal` 1. Then seed the list with those six numbers, and `notYetExercised` with the 15 keys the four tests above do not cover.

- [ ] **Step 3: Run**

Run: `swift test --filter 'BufferBindingScanTests|OptionalBufferArgumentTests'`, then the same under validation.
Expected: PASS every way. If one of the four aborts under validation, its kernel does not bind after all: it gets its own task, written like Tasks 5 to 8, before the next one starts.

- [ ] **Step 4: Commit** `test: guards for buffer bindings: no null tests in shaders, every optional buffer exercised`

### Task 4: The fused kernel asks Metal for no buffer the device cannot hold

**Files:**
- Create: `Sources/VectorAccelerate/Core/CheckedBufferAllocation.swift`
- Create: `Tests/VectorAccelerateTests/Hardening/BufferAllocationScanTests.swift`
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (its 21 `makeBuffer(` calls)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedL2TopKRoutePolicyTests.swift`

**Interfaces:**
- Produces, for Tasks 5 to 9 and 12:

```swift
extension MTLDevice {
    /// Throws VectorError.bufferAllocationFailed(size:) for a length below 1, a length above maxBufferLength,
    /// or a nil from Metal. An over-length request returns nil without API validation and aborts the process
    /// with it; a checked request never reaches Metal.
    func makeBufferChecked(length: Int, options: MTLResourceOptions, label: String) throws -> any MTLBuffer
    func makeBufferChecked(bytes: UnsafeRawPointer, length: Int, options: MTLResourceOptions, label: String) throws -> any MTLBuffer
}
```

- Each `execute` route checks the length of its result buffers (`numQueries × k × 4`) before it allocates anything, so a refusal comes before any other allocation.

```swift
final class BufferAllocationScanTests: XCTestCase {
    /// Per file in Sources, how many `.makeBuffer(` calls it still makes directly. Shrink-only. Seeded from the
    /// tree (245 calls in 41 files today); FusedL2TopKKernel.swift is not in it after this task.
    static let uncheckedAllocationsByFile: [String: Int]
    func testNoNewUncheckedDeviceAllocation() throws
    func testAllocationScannerFixtures()
}
```

- [ ] **Step 1: Write the tests**

```swift
// FusedL2TopKRoutePolicyTests. Buffers are one-float placeholders: each call has to refuse before it reads them.
// Each skips where the query count would pass UInt32.max. Like their unchunked neighbour, these pass without
// validation whether or not the check exists (Metal returns nil and the kernel throws the same error), and can
// fail only under MTL_DEBUG_LAYER=1, where the unchecked request aborts.
func testFusedRouteThrowsWhenAResultBufferExceedsTheDeviceBufferLimit() async throws
// execute: dimension 1, k 8, numDataset 8, numQueries = maxBufferLength / (8 × 4) + 1 -> kind .allocationFailed
func testEncodeThrowsWhenItsScratchExceedsTheDeviceBufferLimit() async throws
// encode(outputDistances: nil), the same shape, through RefusedEncode.commit -> .allocationFailed; the poisoned
// index buffer is untouched
func testChunkedGPURouteThrowsWhenARunningBufferExceedsTheDeviceBufferLimit() async throws
// execute: dimension 1, k 9 and 33, numDataset = k, numQueries = maxBufferLength / (k × 4) + 1, default config;
// the route is asserted to be .chunkedGPUMerge -> .allocationFailed
```

- [ ] **Step 2: See them fail.** The scan, with `FusedL2TopKKernel.swift` left out of the seeded list: FAIL naming 21 calls. The three tests with `MTL_DEBUG_LAYER=1`: the process dies with "must not exceed".

- [ ] **Step 3: Add the helper and route every allocation of the kernel through it**, with the result-length check at the head of each route.

The CPU-merge route gets the same check at its head and no test: before it reaches Metal it builds one Swift array per query, so its red run would allocate tens of gigabytes.

- [ ] **Step 4: Pass**, with and without validation; `FusedL2TopKRouteMatrixTests` and the rest of batch 1's filter stay exact.

- [ ] **Step 5: Commit** `fix: the fused kernel refuses any buffer the device cannot hold before asking Metal for it`

### Task 5: Elementwise operations without a second operand

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/ElementwiseKernel.swift` (`encode` binds at line 290, `encodeInPlace` at line 324)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/DataTransformations.metal` (the null tests at lines 92 and 114)
- Test: `OptionalBufferArgumentTests.testElementwiseWithoutASecondOperand`

**Interfaces:**
- `ElementwiseParams` (shader) and `ElementwiseParameters` (Swift): the first of the two padding bytes becomes `operand_absent` / `operandAbsent`. Size and offsets are unchanged. It is not a parameter of the public initializer; only `encode` and `encodeInPlace` set it.
- The kernel holds `absentOperandBuffer`, four zero bytes, made in `init` with `makeBufferChecked` (Task 4).

- [ ] **Step 1: Write the test**

```swift
func testElementwiseWithoutASecondOperand() async throws {
    // a = [1, 2, 3, 4, 5, 6, 7, 8], b = [10, 20, 30, 40, 50, 60, 70, 80]; every result is an exact integer.
    // execute(inputA: a, inputB: nil, .addScalar(1000))         -> [1001, 1002, ..., 1008]
    // execute(inputA: a, inputB: nil, .square)                  -> [1, 4, 9, 16, 25, 36, 49, 64]
    // execute(inputA: a, inputB: nil, .add)                     -> a    (today's behaviour, kept: with no buffer a
    //                                                                    binary operation takes the scalar, here 0)
    // execute(inputA: a, inputB: b, .add)                       -> [11, 22, ..., 88]   (the buffer, not the scalar)
    // encode(inputB: nil, .multiplyScalar(2)) on a caller's encoder   -> [2, 4, ..., 16]
    // encodeInPlace(data: a, operand: nil, .multiplyScalar(2))  -> [2, 4, ..., 16]
    // encodeInPlace(data: a, operand: b, .add)                  -> [11, 22, ..., 88]
    // Raw dispatch of elementwise_operation_kernel with b bound and zero padding bytes -> [11, 22, ..., 88]
}
```

- [ ] **Step 2: See it abort.** Run it with `MTL_DEBUG_LAYER=1`.
Expected: the process dies with "missing Buffer binding at index 1 for input_b[0]". Without the variable it passes.

- [ ] **Step 3: Bind and flag.** In `encode` and `encodeInPlace`: bind `inputB ?? absentOperandBuffer` (or `operand`) and set `operandAbsent` from the same optional. In both shaders: `if (params.operand_absent == 0)` in place of the null test.

- [ ] **Step 4: Pass**, with and without validation, together with `ElementwiseKernelTests` and `KernelConsumerTests` (11 of their tests abort today).

- [ ] **Step 5:** Lower `DataTransformations.metal` to 2 in `nullTestsStillInShaders`, move the three elementwise keys from `notYetExercised` to `covered`. Commit `fix: elementwise kernels bind a second operand when there is none`

### Task 6: Scalar quantization without per-channel buffers

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/ScalarQuantizationKernel.swift` (`encodeQuantize` binds at lines 243 and 244, `encodeDequantize` at 287 and 288)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/DataTransformations.metal` (`get_quant_params`: the null tests at lines 156 and 162)
- Test: `OptionalBufferArgumentTests.testScalarQuantizationWithoutPerChannelBuffers`

**Interfaces:**
- `QuantizationParams.padding` becomes `absent_buffers` (Swift `absentBuffers`): bit 0 "no scales buffer", bit 1 "no zero-points buffer". Not a parameter of the public initializer; only `encodeQuantize` and `encodeDequantize` set it.
- The kernel holds `absentChannelBuffer`, four zero bytes, made in `init` with `makeBufferChecked` and bound for either.

- [ ] **Step 1: Write the test**

```swift
func testScalarQuantizationWithoutPerChannelBuffers() async throws {
    // input = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5]; q = rint(x / scale + zeroPoint), and every case is exact.
    // symmetric, global scale 0.5, scales nil, zeroPoints nil, int8  -> [-4, -3, -2, -1, 0, 1, 2, 3]
    //   encodeDequantize with both nil                                -> input
    // the same at int4 (two values to a byte)                         -> dequantized -> input
    // perChannel, 2 channels of 4, scales [0.5, 0.25], zeroPoints nil -> [-4, -3, -2, -1, 0, 2, 4, 6]; dequantized -> input
    // perChannel, scales [0.5, 0.25], zeroPoints [1, -1]              -> [-3, -2, -1, 0, -1, 1, 3, 5]; dequantized -> input
    // perChannel type, scales nil, global scale 0.5, global zero point 3 -> [-1, 0, 1, 2, 3, 4, 5, 6]
    //   (Review Focus 1: with no scales buffer the global pair is used, as the shader's fallback does today)
    // Raw dispatch of quantize_int8_kernel with both buffers bound and a zero padding byte -> the [-3 ... 5] row
}
```

- [ ] **Step 2: See it abort** with `MTL_DEBUG_LAYER=1`: "missing Buffer binding at index 2 for scales[0]".

- [ ] **Step 3: Bind and flag** in the two encode functions; in `get_quant_params` read the two bits in place of the two null tests.

- [ ] **Step 4: Pass**, with and without validation, together with `ScalarQuantizationKernelTests` and `QuantizationStabilityTests` (10 abort today).

- [ ] **Step 5:** Remove `DataTransformations.metal` from `nullTestsStillInShaders`, move the four keys. Commit `fix: scalar quantization binds its per-channel buffers when there are none`

### Task 7: L2 normalization without a norms buffer

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/L2NormalizationKernel.swift` (`encode` binds at line 262, `encodeInPlace` at line 294)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/L2Normalization.metal` (the null tests at lines 249, 276 and 350, and the comment at line 248 that says Metal handles an unbound buffer)
- Test: `OptionalBufferArgumentTests.testL2NormalizationWithoutNorms`

**Interfaces:**
- `encode` and `encodeInPlace` keep their signatures. With `norms == nil` they bind `absentNormsBuffer` and bind the parameters with `store_norms` cleared; with a buffer they bind it and leave the caller's flag. The shaders test `params.store_norms` alone.
- `absentNormsBuffer`: internal, four bytes of shared storage holding the bit pattern `0x7FC0_FFEE`, made in `init` with `makeBufferChecked`. Nothing ever writes it; the test reads it back.

- [ ] **Step 1: Write the test**

```swift
func testL2NormalizationWithoutNorms() async throws {
    // Rows with one non-zero entry, [4, 0, 0, ...] and [0, -8, 0, ...], and a zero row, at dimensions 512, 768
    // and 1536 (the specialised kernels) and 100 (the general one).
    // 1. normalize(rows, storeNorms: true): rows within NormalizationParityTests' tolerance of [1, 0, ...],
    //    [0, -1, 0, ...] and zeros; norms within one ulp of [4, 8, 0].
    // 2. normalize(rows, storeNorms: false): the same output bits as 1; result.norms == nil.
    // 3. encode(norms: nil, parameters with storeNorms true): the same output bits as 1.        (Review Focus 1)
    // 4. encodeInPlace(norms: nil), and encodeInPlace(norms: a buffer): the same bits as 1; norms as in 1.
    // After each call kernel.absentNormsBuffer still holds 0x7FC0_FFEE (read through @testable import).
}
```

- [ ] **Step 2: See it abort** with `MTL_DEBUG_LAYER=1`: "missing Buffer binding at index 2 for norms[0]".

- [ ] **Step 3: Bind and clear the flag.** Remove the three null tests and the comment.

- [ ] **Step 4: Pass**, with and without validation, together with `L2NormalizationKernelTests` and `NormalizationParityTests` (7 abort today). Then check that the test can fail: with the line that clears `store_norms` taken out, case 3 must fail on the canary (the kernel writes norm 4 into it). Put the line back.

- [ ] **Step 5:** Remove `L2Normalization.metal` from `nullTestsStillInShaders`, move the two keys. Commit `fix: L2 normalization binds a norms buffer when the caller wants none`

### Task 8: Parallel reduction on its first pass and without an index

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/ParallelReductionKernel.swift` (`reduce`, `encodeReductionPass`)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/SearchAndRetrieval.metal` (the null tests at lines 272 and 303; `ReductionParams` at line 182)
- Test: `OptionalBufferArgumentTests.testParallelReductionWithoutIndexBuffers`

**Interfaces:**
- `ReductionParams.padding[0]` becomes `positions_are_indices` (Swift `Metal4ReductionParams.positionsAreIndices`).
- `encodeReductionPass` keeps both optional parameters and is the one place that decides. It binds `inputIndices ?? absentIndicesBuffer` at index 1 and sets `positionsAreIndices` from that optional; it binds `outputIndices ?? absentIndicesBuffer` at index 3 and sets `returnIndex` to `operation.returnsIndex && outputIndices != nil`.
- The shader reads input indices when `return_index && positions_are_indices == 0`, and writes output indices when `return_index`.
- `absentIndicesBuffer`: internal, four bytes of shared storage holding `0x7FC0_FFEE`, made in `init` with `makeBufferChecked`.
- In `reduce`, a failed allocation of a pass's index buffer throws `VectorError.bufferAllocationFailed`. Today it is dropped silently and the next pass reports positions as indices. No test: it needs an allocation to fail.

- [ ] **Step 1: Write the test**

```swift
func testParallelReductionWithoutIndexBuffers() async throws {
    // values[i] = Float((i * 7919) % 100), then values[61_234] = -5, values[3] = 2000 and values[40_000] = 2000.
    // 70_000 elements; the test requires result.passes >= 2, so a pass without input indices and a pass with
    // them both run.
    // sum     -> the exact integer sum (every partial sum is an integer below 2^24, so the order of addition
    //            cannot change it: asserted in the test before it is used)
    // minimum -> -5;  maximum -> 2000
    // argMin  -> (-5, 61_234);  argMax -> (2000, 3): the smaller index of the tie, as apply_op orders it
    // The same five on 300 elements (planted at 123, and at 3 and 250) and on 1 element (no pass runs).
    // kernel.absentIndicesBuffer still holds 0x7FC0_FFEE after all of them.
    // Raw dispatch, one threadgroup of 32, argMin over values [5, 1, 1, 7] with input indices [40, 30, 20, 10]
    // bound and zero padding -> (1, 20): the bound indices are used, not the positions (which would give 1).
}
```

- [ ] **Step 2: See it abort** with `MTL_DEBUG_LAYER=1`: "missing Buffer binding at index 1 for input_indices[0]".

- [ ] **Step 3: Bind and flag** as the interfaces say.

- [ ] **Step 4: Pass**, with and without validation, together with `ParallelReductionKernelTests` (9 abort today).

- [ ] **Step 5:** Remove `SearchAndRetrieval.metal` from `nullTestsStillInShaders`; move the three keys, all `.through("reduce(_:operation:)")`. Commit `fix: parallel reduction binds its index buffers on every pass`

### Task 9: Warp and batch selection without values, and the null tests of AdvancedTopK (decision B)

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/WarpOptimizedSelectionKernel.swift` (`encodeWarp` at line 333, `encodeBatch` at 390, `encode` at 447, and their callers `execute` and `executeBatch`)
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/FusedL2TopKKernel.swift` (`try` at its three `encodeWarp` calls, lines 920, 1073 and 1183)
- Modify: `Tests/VectorAccelerateTests/Hardening/WarpSelectionPaddingTests.swift` (`try` at lines 63 and 137)
- Modify: `Sources/VectorAccelerate/Metal/Shaders/AdvancedTopK.metal` (lines 199, 247, 529, 597, 635, 697, 702, 736, 809, 814)
- Test: `OptionalBufferArgumentTests.testSelectionWithoutValues`

**Interfaces:**
- Consumes: `makeBufferChecked` (Task 4).
- Produces:

```swift
public func encodeWarp(into:distances:outputIndices:outputValues:queryCount:candidateCount:k:mode:) throws -> Metal4EncodingResult
public func encodeBatch(into:distances:outputIndices:outputValues:batchSize:queryCount:candidateCount:k:mode:) throws -> Metal4EncodingResult
public func encode(into:distances:outputIndices:outputValues:queryCount:candidateCount:k:mode:) throws -> Metal4EncodingResult
```

Each throws `VectorError.invalidInput` for a `queryCount`, `batchSize` or `k` below 1, and with `outputValues == nil` allocates a private scratch buffer of the full output size (`queryCount × k` floats, times `batchSize` for the batch entry). Both happen before the encoder is touched. Their doc comments carry the sentence `FusedL2TopKKernel.encode` has about command buffers made with unretained references. The ten shader null tests go: the kernels write values and distances unconditionally, into a buffer every host now gives them.

- [ ] **Step 1: Write the test**

```swift
func testSelectionWithoutValues() async throws {
    // The 5 x 150 matrix of exact squared distances of KNNFixture.exactIntegers at 64 dimensions (ties and
    // duplicates), from a new test helper KNNReference.exactDistanceMatrix(_:) -> [[Float]].
    // execute(k: 8 and 32, includeValues: false), ascending   -> indices equal the reference rows; values == nil
    // executeBatch(one batch, k: 33 and 128, includeValues: false) -> the same rows
    // encodeWarp(outputValues: nil), encodeBatch(outputValues: nil) and encode(outputValues: nil) on a caller's
    //   encoder, the index buffer followed by two canary rows  -> the reference rows; canaries intact
    // descending, k 8, outputValues nil -> the same indices as descending with a values buffer bound
    // encodeWarp with queryCount 0, and with k 0 -> VectorError.invalidInput; through RefusedEncode.commit the
    //   poisoned index buffer is untouched                                              (Review Focus 4)
}
```

- [ ] **Step 2: See it abort** with `MTL_DEBUG_LAYER=1`: "missing Buffer binding at index 2 for values[0]".

- [ ] **Step 3: Allocate, bind, throw; drop the ten null tests.**

- [ ] **Step 4: Pass**, with and without validation, together with `WarpSelectionPaddingTests`, `TopKNaNPolicyTests`, `CapabilityCapPolicyTests`, `FusedTopKInstrumentationTests` and batch 1's `FusedL2TopK` classes (they dispatch these shaders directly, with every buffer bound).

- [ ] **Step 5:** Remove `AdvancedTopK.metal` from `nullTestsStillInShaders`; move the last three keys; `notYetExercised` is now empty: delete it and its branch of the test. Commit `fix!: warp and batch selection bind a values buffer when the caller wants none`

### Task 10: Two null tests no host needs

**Files:**
- Modify: `Sources/VectorAccelerate/Metal/Shaders/OptimizedMatrixOps.metal:241`, `Sources/VectorAccelerate/Metal/Shaders/ProductQuantization.metal:202`
- Modify: `Tests/VectorAccelerateTests/Hardening/BufferBindingScanTests.swift`

`BatchMatrixKernel.encodeFused` already binds a persistent buffer when there is no bias and passes mode 0, and `ProductQuantizationKernel` always binds its convergence buffer. The two null tests are what is left.

- [ ] **Step 1:** Delete `nullTestsStillInShaders` and its branch of the test. Run `BufferBindingScanTests`.
Expected: FAIL, naming the two lines.
- [ ] **Step 2:** Remove the two null tests (the `biasMode` test stays).
Expected: PASS, and `BatchMatrixKernelTests`, `OptionalBiasValidationTests` and the product quantization tests pass, with and without validation.
- [ ] **Step 3: Commit** `fix: no shader compares a buffer argument with nullptr`

### Task 11: The streaming kernel binds its query count

**Files:**
- Modify: `Sources/VectorAccelerate/Kernels/Metal4/StreamingTopKKernel.swift` (the init dispatch, lines 317 to 324, and the finalize dispatch, lines 452 to 459)
- Test: `Tests/VectorAccelerateTests/KernelTests.swift` (`StreamingTopKKernelTests`, line 1430)

`streaming_topk_init` and `streaming_topk_finalize` declare `K` at index 2 and the query count at index 3. The host binds one 8-byte struct at index 2 and nothing at index 3, so through `StreamingTopKKernel` both shaders take their query count from an unbound buffer, and `streaming_topk_init` uses it to decide which slots to initialise. `TopKNaNPolicyTests` dispatches the same shaders directly with both bound, and no test of the kernel class asserts a result.

- [ ] **Step 1: Write the tests**

```swift
/// 128 is the cap and initialises. Batch 1 could only test the refusals above it, because this dispatch
/// aborted under validation.
func testInitializeStreamingAtTheCap() async throws
// k 128, 3 queries: returns a state; no throw

func testStreamingMatchesTheReferenceAcrossChunks() async throws
// 3 queries, k 4, two chunks of 10 exact integer distances with ties across the chunk boundary, through
// initializeStreaming, processChunk twice and finalizeStreaming: every row equals the top 4 by (distance, index).
```

- [ ] **Step 2: See them fail.** With `MTL_DEBUG_LAYER=1`: the three existing tests and both new ones die with "missing Buffer binding at index 3 for num_queries[0]". Without it: record whether the second new test passes. If it fails, the public streaming entry returns wrong rows today, and the report says so.
- [ ] **Step 3: Bind `K` at index 2 and the query count at index 3**, four bytes each, in both dispatches.
- [ ] **Step 4: Pass**, with and without validation. The kernel stays deprecated.
- [ ] **Step 5: Commit** `fix: the streaming top-k kernels bind the query count their shaders declare`

### Task 12: IVF buffers live as long as what holds them (decision C)

**Files:**
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFSearchPipeline.swift` (`prepareIndexStructure`, lines 120 to 184; where `search` builds its result, line 575)
- Modify: `Sources/VectorAccelerate/Index/Kernels/IVF/IVFKernels.swift` (`IVFSearchResult`)
- Test: `Tests/VectorAccelerateTests/Hardening/FusedRouteCallerTests.swift`

**Interfaces:**
- Consumes: `makeBufferChecked` (Task 4).
- `prepareIndexStructure` allocates its four buffers from the device, outside the pool, as `IVFStructure.prepareGPUStructure` does. (By the buffer allocation contract the pool refuses a request above 64 MiB, so this entry should also stop refusing an index larger than that. Read from the contract, not tested here.)
- `IVFSearchResult` keeps the two pool leases (`BufferToken`, which is `Sendable`) of its buffers for as long as the result lives. Its public members do not change; `search` is its only constructor.

- [ ] **Step 1: Write the tests**

```swift
func testPreparedIndexStructureSurvivesPoolTraffic() async throws
// IVFExactFixture through pipeline.prepareIndexStructure, at 64 and 769 dimensions, nprobe 8 and 9, k 5, on
// every shipped library. Between prepare and search: acquire sixteen pool buffers of each of the structure's
// four sizes, fill them with 0xFF and keep them. None is identical (===) to a buffer of the structure, and the
// search returns the fixture's rows and distance bits.

func testSearchResultKeepsItsBuffersOutOfThePool() async throws
// After search returns, with the result still alive: acquire sixteen pool buffers of each of the result's two
// sizes, fill them with 0xFF and keep them. None is identical (===) to result.indices or result.distances, and
// the result still reads as the reference.
```

- [ ] **Step 2: See both fail** on the identity assertion (the pool hands a returned buffer out again on its next acquisition), the first with garbage rows as well. If the second finds no identical buffer in this arrangement, it is not a reproduction: say so in the ledger, keep it as a regression test, and let the fix rest on the first test and on the reading recorded in batch 1.
- [ ] **Step 3: Fix both sites**, and replace the two doc-comment warnings batch 1 added with what is now true.
- [ ] **Step 4: Pass**, on every library and under validation. If the fix changes what any IVF test at 1,024 or 1,536 dimensions does, record it against the open discrepancy of 23 November.
- [ ] **Step 5: Commit** `fix: IVF structures and search results keep their buffers out of the pool's reach`

### Task 13: A context serves more operations than its command queue holds (decision E)

**Files:**
- Modify: `Sources/VectorAccelerate/Core/Metal4Context.swift` (`execute`, line 336; `executeAndWait`, line 391; the doc comments of `makeCommandBuffer` and `makeCommandBufferUnsafe`)
- Modify: `Sources/VectorAccelerate/Integration/VectorCoreIntegration.swift` (the closures at lines 60 and 90)
- Create: `Tests/VectorAccelerateTests/Utilities/ChildTestRun.swift`
- Create: `Tests/VectorAccelerateTests/Hardening/ContextSubmissionTests.swift`
- Create: `Scripts/probes/command-queue-slots/probe.swift` (the standalone probe behind the table in the baseline)
- Create: `docs/stability/COMMAND-BUFFER-SUBMISSION-CONTRACT.md`

**Interfaces:**
- Produces:

```swift
// Metal4Context: the closures are no longer `async`. They run on the context's executor, between the creation
// of the command buffer and its commit, and cannot suspend there.
public func executeAndWait(
    _ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) throws -> Void
) async throws
public func execute<T: Sendable>(
    _ operation: @Sendable (any MTLCommandBuffer, any MTLComputeCommandEncoder) throws -> T
) async throws -> T

// Test support, for this task and Task 14.
enum ChildTestRun {
    struct Outcome {
        let finished: Bool              // false when the limit ran out and the child was killed
        let exitStatus: Int32
        let output: String
        let lastStartedTest: String?    // from the child's "Test Case ... started" lines
    }
    /// Runs the tests named by `selectors` ("Class/test" or "Class") from this test bundle in a child process
    /// of the runner this process was started as, with `environment` added to its own. Returns nil when that
    /// runner is not an xctest executable.
    static func run(selectors: [String], environment: [String: String], timeout: TimeInterval) throws -> Outcome?
}
```

- [ ] **Step 1: Check the launcher.** With `ChildTestRun` written, a scratch test that runs `FusedL2TopKTestSupportTests/testReferenceHelpersPadAndBound` in a child must report it passed, on `swift test` and on `swift test --build-system native`. If the runner cannot be re-launched on a build system, the two tests that need a child (this task's and Task 14's) fall back there to a ruling in the ledger, and the report says so.

- [ ] **Step 2: Write the tests**

```swift
final class ContextSubmissionTests: XCTestCase {
    /// Parent role: launches this same test in a child with VA_CHILD_ROLE=context-load and a limit of 120
    /// seconds, so that a context which stops making progress fails this test and does not hang the run.
    /// Child role, on every shipped library, one context each:
    ///  1. 256 concurrent FusedL2TopKKernel.findNearestNeighbors calls on KNNFixture.exactIntegers, half at 64
    ///     dimensions with k 8 (the fused route) and half at 769 with k 9 (a two-pass route): every result
    ///     equals the reference.
    ///  2. 256 concurrent ParallelReductionKernel.argMin calls, which use executeAndWait and executeBlitAndWait:
    ///     every result equals the planted minimum and its index.
    ///  3. 256 concurrent IVFSearchPipeline.search calls on IVFExactFixture: every row equals the reference.
    ///  4. 256 concurrent executeAndWait calls of which every fourth throws from its closure: 192 complete,
    ///     64 propagate the error, and 256 more then complete.                               (Review Focus 6)
    ///  5. 256 calls are started and their task group is cancelled at once; whatever each of them did, 256 more
    ///     then complete.                                                                     (Review Focus 6)
    func testAContextServesMoreOperationsThanItsQueueHolds() async throws

    /// Over Sources, comments and strings masked. Rule 1: the closure parameters of Metal4Context.execute,
    /// executeAndWait and executeBlitAndWait are not `async`. Rule 2: wherever a command buffer is created
    /// directly (`makeCommandBufferUnsafe()`, `commandQueue.makeCommandBuffer()`, or `makeCommandBuffer()`
    /// outside Metal4Context.swift), no `await` stands between the creation and the first commit after it.
    func testNothingSuspendsBetweenCreatingACommandBufferAndCommittingIt() throws
    func testSubmissionScannerFixtures()
}
```

- [ ] **Step 3: See them fail.** `swift test --filter ContextSubmissionTests`
Expected: the first FAILS after 120 seconds, saying the child did not finish and which step it had started; the second FAILS naming the `async` closures of `execute` and `executeAndWait`.

- [ ] **Step 4: Measure before the change.** Release build, the contract's reference shape (16 queries, 4,096 vectors, 768 dimensions, k 8): 2,000 `findNearestNeighbors` calls one after another, and 20 rounds of 48 at once. Five repetitions each after one warm-up; median and spread; load average before and after. A scratch test, not committed.

- [ ] **Step 5: Change the two signatures.** Move the two `await context.calculateThreadGroups(for:)` calls in `VectorCoreIntegration.swift` in front of their `executeAndWait`. Say in the doc comments what the closure may not do and why, and on `makeCommandBuffer()` and `makeCommandBufferUnsafe()` that the caller must commit or drop the buffer before it next awaits the context.

- [ ] **Step 6: Pass**, on the four build legs and under validation.

- [ ] **Step 7: Measure after the change**, the same way. The closures now run on the context's executor and no longer hop off it and back. Both sets of numbers go into the contract and the report; nothing is asserted.

- [ ] **Step 8: Write the contract**: the rule; the probe table and how to run the probe; what still waits (with 64 command buffers committed and not complete, the next submission waits inside `makeCommandBuffer()` until the GPU completes one, which needs nothing from the context); what is left to a caller who creates command buffers directly; and that `Metal4Configuration.maxCommandBufferCount` is stored and never applied to the queue (reported, not changed here).

- [ ] **Step 9: Commit** `fix!: a context keeps serving when more operations are in flight than its queue holds`

### Task 14: The default run notices what only validation can see (decision D)

**Files:**
- Create: `Tests/VectorAccelerateTests/Hardening/ValidationRelaunchTests.swift`

```swift
final class ValidationRelaunchTests: XCTestCase {
    /// The tests whose claim only API validation can check: OptionalBufferArgumentTests (all nine),
    /// StreamingTopKKernelTests, and the four device-limit tests of FusedL2TopKRoutePolicyTests.
    static let validationOnlySelectors: [String]

    /// Runs exactly that list through ChildTestRun (Task 13) with MTL_DEBUG_LAYER=1 and requires the child to
    /// finish with zero failures. Skips when it is itself running under a validation layer, when
    /// VECTORACCELERATE_SKIP_VALIDATION_RELAUNCH is set, or when ChildTestRun cannot launch.
    func testValidationOnlyTestsSurviveAPIValidationInAChildProcess() throws

    /// Every selector names a test that exists in Tests/.
    func testEverySelectorResolves() throws
}
```

- [ ] **Step 1: Write it. Check that it can fail:** with the binding of Task 5 taken out again, `swift test --filter ValidationRelaunchTests` must FAIL, naming the child's last started test and its "missing Buffer binding" line. Put the binding back.
- [ ] **Step 2: Pass, and not by skipping**, on all four build legs: the skip counts stay the baseline's 4 and 2. Record the seconds it adds to each.
- [ ] **Step 3: Commit** `test: the default run re-launches the validation-only tests under API validation`

### Task 15: Records

**Files:**
- Modify: `CHANGELOG.md` (`[Unreleased]`)
- Modify: `docs/stability/METAL-VALIDATION-CONTRACT.md` (final state)
- Modify: `docs/stability/FUSED-TOPK-INSTRUMENTATION-CONTRACT.md` (line 152 says the unary elementwise `input_b` binding remains open: add that it is closed, and by what)
- Modify: `docs/audits/HARDENING-HANDOFF.md` (the same debt, recorded at four places: one dated note that it is closed; the old text stays)
- Modify: `docs/audits/REVIEW-PATTERNS.md` (only if the batch found a new pattern)

- [ ] **Step 1:** Changelog. Fixed: each family, the streaming binding, the fused kernel's allocations, the IVF buffers, the context that stopped above 64 operations in flight. Changed: the closures of `Metal4Context.execute` and `executeAndWait` are no longer `async`; the three `throws`; and for raw callers of the shaders, that three parameter structs carry an "absent" flag in a former padding byte, with zero meaning present, and that a buffer argument must now always be bound. Added: the job.
- [ ] **Step 2:** `python3 <scratch>/check-claimed-tests.py . dd598e5`: every test named in Sources, the changelog and `docs/stability` exists.
- [ ] **Step 3: Commit** `docs: changelog and contract for buffers bound under validation`

### Task 16: Gate, review, push, report

- [ ] **Step 1: The gate.** `Scripts/run_validation_gate.sh <scratch>/gate-batch2`: sixteen legs. Expected: the four normal legs with 0 failures and the baseline's skips; the twelve validation legs complete with 0 failures and no abort, apart from the tests listed in `Scripts/validation-known-aborts.txt`, each of which the survey confirms still ends as recorded. `git diff b3c19c1 -- '*.metal'` touches no line holding `[[buffer(`. Record load average. Any IVF failure at 1,024 or 1,536 dimensions on a normal leg is evidence for the open discrepancy of 23 November and goes in the report.
- [ ] **Step 2: Review with `/audit deep`** over `b3c19c1..HEAD`, reviewers on `fable`. Verify each finding before acting on it; fix confirmed ones test-first, each in its own commit; re-run the legs they touch.
- [ ] **Step 3: Push** `git push origin gifton/consumer-port-findings`; the remote hash equals `git rev-parse HEAD`.
- [ ] **Step 4: Report** as plain text for the owner to relay (not committed, no home-directory paths): the branch and pushed commit; each acceptance point with its test and its result on each leg; the build system, configuration and environment behind every number; what was declined, with the reason; the Metal defect with its probe, for whoever reports it to Apple; the statistics kernel, with the remedy and what it would touch; the context fix, with its probe table, both sets of measurements and the unused `maxCommandBufferCount` setting.
- [ ] **Step 5: Stop.** Batches 3 and 4 start when the owner says.
