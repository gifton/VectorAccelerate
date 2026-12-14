# Command-buffer submission contract

Recorded 26 November 2026; measurements completed 27 November UTC.

## Encoding and ownership

`Metal4Context.execute` and `executeAndWait` accept synchronous, throwing, `@Sendable`
encode closures. Prepare anything requiring `await` before entering the closure. The
context ends the encoder and submits the command buffer; the closure must do neither.
Both entries wait for GPU completion before returning normally. `executeBlitAndWait`
already used a synchronous closure.

This is a source change for callers whose closures suspend. The affected addition caller
in `VectorCoreIntegration` calculates threadgroup geometry before encoding; multiplication
now delegates to the existing elementwise kernel after review found its former pipeline
name did not resolve.
The async signatures of the context methods themselves are unchanged.

The old async closure could yield after reserving a command-queue slot and before
committing it. When all slots were reserved, the next `makeCommandBuffer()` blocked the
context's executor, preventing the other calls from resuming there to commit. The
synchronous closure removes that cycle. `execute` awaits `commitAndWait`, whose helper
commits without calling back into the context; that executor hop does not depend on
acquiring the blocked actor.

If every slot contains a committed, unfinished command buffer, creation of another can
still wait. GPU completion releases a slot without requiring the context's executor.
Keeping a completed buffer alive is not what exhausted the slots in the probe below.

Caller contract for `makeCommandBuffer` and `makeCommandBufferUnsafe`: commit or release
the returned buffer before awaiting this context again. These raw APIs cannot enforce
that rule. `Metal4Configuration.maxCommandBufferCount` remains a stored setting that is
not applied when creating the queue; this batch does not implement it.

## Reproduction and regression coverage

`Scripts/probes/command-queue-slots/probe.swift` is standalone and imports no
VectorAccelerate code. Build with `swiftc -parse-as-library -Onone probe.swift -o
probe-debug`, and with `-O` for release. Run `probe-debug MODE COUNT 20` (20-second
deadline), where MODE is `async-closure`, `sync-closure`, `held`, or `scoped`.

The original 26 November scoping runs, in both debug and release:

| Submission mode | 48 | 64 | 65 | 80 | 200 operations |
|---|---|---|---|---|---|
| Async encode closure | Finish | Finish | No progress | No progress | No progress |
| Synchronous encode closure | Finish | Finish | Finish | Finish | Finish |
| Encode on actor, retain buffer across completion (`held`) | Finish | Finish | Finish | Finish | Finish |

The observed queue limit was 64 on this machine; it is not a portable capacity guarantee.
`ContextSubmissionTests.testAContextServesMoreOperationsThanItsQueueHolds` reproduced the
old deadlock with a bounded child-process timeout at 120 seconds. With the fix, on each
shipped library it checks 256 concurrent neighbour searches, reductions and IVF searches
against exact references, throwing closures through both compute entries, and successful
submissions after immediate cancellation. The child completed on Swift Build and native,
debug and release, with no validation, API validation, shader validation, and both layers.

`ContextSubmissionTests.testCancellationAfterCommitWaitsForGPUCompletion` holds the GPU
behind a shared event, cancels inside compute/blit encoding, and checks that the caller
cannot return before the event is released. Cancellation after submission is delivered
only after completion, so a caller cannot return a pooled buffer early. Generic `execute`
also checks the completed buffer's error before returning its result; that error branch
is source-reviewed, without deliberately injecting a GPU device failure.

`ContextSubmissionTests.testNothingSuspendsBetweenCreatingACommandBufferAndCommittingIt`
guards the closure signatures and scans direct command-buffer creation for intervening
awaits. It recognizes `commitAndWait` as a submitting helper. This is a lexical guard:
aliases and ownership transferred through other helpers are outside its coverage.
`testSubmissionScannerFixtures` exercises its positive and negative examples, and
`testChildRunnerExecutesSelectedTest` checks that the child really executes its selector.

## Release measurements

Apple M3 Max, 48 GiB, macOS 27.0.1 (26A434), Xcode 27.2; Swift Build Release, no
validation, reference shape 16 queries × 4,096 vectors × 768 dimensions, k=8. Each
repetition made 2,000 sequential calls and 20 rounds of 48 concurrent calls. Five
repetitions followed one warm-up. Times are seconds for each whole workload.

| Workload | Before median [min, max] | After median [min, max] |
|---|---|---|
| 2,000 sequential calls | 5.575822 [5.195281, 6.070928] | 5.556972 [5.214719, 5.795348] |
| 20 × 48 concurrent calls | 0.693213 [0.674244, 0.711575] | 0.708742 [0.685213, 0.741693] |

One-minute load averages across measured repetitions: before 6.34→5.08, after
9.22→6.61. Thermal state was nominal in every snapshot. The after run overlapped
validation/build activity, and these ranges overlap; this is not evidence of a speedup
or a statistically established regression. No timing is asserted by a test.

Malloc snapshots of live bytes after warm-up were approximately 24.04–24.17 MB before
and 23.28–23.29 MB after. Metal reported 737,280 allocated bytes in every snapshot.
These are live-allocation samples, not allocation counts or peaks; the allocator's peak
field returned zero and is not treated as a measurement. The uncommitted scratch test
and raw repetition logs are retained with the execution ledger for reproduction.

These measurements isolate the synchronous-closure change before the review follow-ups
to cancellation and completion-error handling; they are not a fresh benchmark of the
final reviewed commit.
