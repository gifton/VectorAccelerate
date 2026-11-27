# Metal validation contract

VectorAccelerate is meant to run with Metal's validation layers switched on: with API validation
(`MTL_DEBUG_LAYER=1`), with shader validation (`MTL_SHADER_VALIDATION=1`), and with both. These are
the settings an application developer gets from Xcode's scheme diagnostics, and a library that
aborts under them cannot be debugged from inside an application.

This document says what the layers check, the rules the library keeps so that they pass, the job
that runs the suite under them, and what is still known to fail.

## Status

The optional-buffer repairs, allocation checks and pipeline workaround are implemented. The
coverage table has 23 optional-buffer parameters, exercised by nine behavioural tests on every
shipped library. The old baseline below is retained as the reproduction record; final whole-suite
gate totals are recorded with the batch execution report.

The ten `computeBasicStatistics` tests still abort with both layers enabled because instrumented
static threadgroup storage exceeds the device limit. This is an explicit deferral, not a claim of
unconditional validation compatibility. Shader validation alone passes those tests on the tested
system. See Known aborts and the baseline below.

## What the layers do

API validation checks every call into Metal. A violation aborts the process: it does not throw and
it cannot be caught. Without the layer the same call usually does something quiet and wrong. The
violations this library has met:

- A dispatch whose shader declares a buffer that the encoder has not bound ("missing Buffer binding
  at index N"). Without the layer the shader reads or writes through whatever the argument holds.
- A request for a buffer longer than the device allows. Without the layer Metal returns nil.
- A threadgroup memory length that is not a multiple of 16 bytes.
- An encoder released without `endEncoding()`.

Shader validation instruments the shaders themselves. It roughly doubles the static threadgroup
memory a kernel declares, so a kernel that uses more than half of the device's limit stops fitting.

An environment variable must be set before the process starts. A test cannot switch a layer on for
itself.

## The rules

1. **Every buffer a shader declares is bound on every dispatch.** An optional Swift parameter does
   not make the shader's argument optional. When the caller passes nil the host binds something: a
   small persistent stand-in for an input, and for an output either a scratch buffer of the full size or a
   dummy that the shader is told not to write.
2. **No shader compares a buffer argument with `nullptr`.** Whether a buffer is absent is a flag in
   the kernel's parameter block, where zero means present.
3. **A flag that says a buffer is absent, and the buffer that is bound in its place, come from one
   optional in the function that binds.** Nothing else sets the flag.

`AbsentBufferStandIn` is 16 shared bytes of poison (each word `0x7FFF7F7F`), not zeros.
An incorrect read becomes visible in the numerical tests; an incorrect write changes the output
canary. The host clears the write flag when binding it as an unused output. Existing batch-matrix
bias bindings retain their own zero buffer. Three parameter structs reuse padding for absence
flags, with zero meaning present; shader argument lists and buffer indices are unchanged.

## Coverage and related repairs

The following names are methods of `OptionalBufferArgumentTests`. `BufferBindingScanTests`
checks that every optional-buffer parameter has a table entry and that shader arguments are not
tested for null (including pointer truth-value forms).

| Family | Nil route and regression |
|---|---|
| Fused Top-K | Full-size distances scratch; `testFusedTopKWithoutDistances` |
| Batch matrix | Bound bias with disabled mode; `testBatchMatrixWithoutBias` |
| UMAP | Supplied/generated targets; `testUMAPEpochWithoutRandomTargets` |
| K-means | Generated centroids; `testKMeansFitWithoutInitialCentroids` |
| Elementwise | Poison operand plus absence flag; `testElementwiseWithoutASecondOperand` |
| Scalar quantization | Poison scales/zero points plus absence bits; `testScalarQuantizationWithoutPerChannelBuffers` |
| L2 normalization | Guarded norms output; `testL2NormalizationWithoutNorms` |
| Parallel reduction | First-pass indices and unused output explicitly bound; `testParallelReductionWithoutIndexBuffers` |
| Warp/batch selection | Full-size values scratch; `testSelectionWithoutValues` |

`StreamingTopKBindingTests` checks K and query count as separate bindings on initialization and
finalization. Before the repair, its ordinary reference run returned indices `[0, 0, 0, 0]` and
distances `[0, 0, 0, 0]` for each query. The corrected binding exposed a second failure: finalization
ended the context's encoder itself. It now uses separate context-owned blit and compute passes.
The API remains deprecated.

Review additionally found that a padded final chunk could contribute candidates beyond
the dataset. The host now compacts only the valid tail columns before dispatch, preserving
the existing fixed row stride for callers and the shader argument layout.
`StreamingTopKBindingTests.testPartialFinalChunkIgnoresPaddingForEveryQuery` uses two
queries whose padding would otherwise win. Shorter-than-declared chunk storage is refused.

All allocations in `FusedL2TopKKernel` use checked helpers. The four device-limit refusals in
`FusedL2TopKRoutePolicyTests` run under API validation; `BufferAllocationScanTests` prevents the
unchecked-allocation list from growing. This is not a claim that all legacy allocations elsewhere
in the package have been migrated.

`FusedRouteCallerTests.testPreparedIndexStructureSurvivesPoolTraffic` and
`testSearchResultKeepsItsBuffersOutOfThePool` pin IVF ownership with competing allocations and
poison. A result retains its leases; a raw `MTLBuffer` reference alone does not retain the result's
lease, so callers must keep the result alive while using its buffers. Context queue exhaustion and
the synchronous encode-closure source change are covered in
[the submission contract](COMMAND-BUFFER-SUBMISSION-CONTRACT.md).

## The job

```sh
Scripts/run_validation_gate.sh <out-dir> [--builds sb-debug,sb-release,n-debug,n-release]
                                         [--envs normal,api,shader,both] [--filter <regex>]
```

One leg per build and environment; the default is all sixteen, each over the whole suite. The two
`sb` builds use the packaged metallibs; the two `n` builds (`--build-system native`) add runtime
compilation of the shader sources, which is the third library route. `<out-dir>/summary.txt` records
for every leg the commit and the number of uncommitted paths, the command, the load average before
and after, the exit status, XCTest's own totals, the failed and skipped tests, and a verdict. The
script's exit status is 0 only when every leg passed.

An ordinary test run also executes
`ValidationRelaunchTests.testValidationOnlyTestsSurviveAPIValidationInAChildProcess`: it launches
the nine coverage-table tests, both streaming classes and the four device-limit tests in a child
with API validation enabled. A 120-second deadline bounds hangs and the failure includes the last
started test and child diagnostics. `testEverySelectorResolves` checks XCTest's discovered names. The parent also compares
the child's passed-method set with the full expanded selector set, so a successful subtotal
cannot hide a missing test (`testChildSummaryRequiresEverySelectedTest`).
The relaunch skips when a layer is already enabled, when
`VECTORACCELERATE_SKIP_VALIDATION_RELAUNCH` is set, or on a runner that cannot launch an XCTest
child (currently supported on macOS). The local job is still required for shader validation and
all build/library combinations.

A leg that hits a violation stops there, and the summary says which test it died in. To find every
test that dies, run the survey tool on the built bundle. It runs each test class in its own process
and, when one dies, records the test and runs the rest of the class again:

```sh
swift build --build-tests --build-system native
swift test list --build-system native > tests.txt
python3 Scripts/validation_survey.py \
    --bundle "$(swift build --show-bin-path --build-system native)/VectorAcceleratePackageTests.xctest" \
    --tests tests.txt --out survey --env MTL_DEBUG_LAYER=1
```

### Known aborts

`Scripts/validation-known-aborts.txt` lists tests that are known not to survive a layer, with the
environment, the outcome and part of the message. A leg skips the tests listed for its environment,
then runs exactly those through the survey tool and requires each to end as recorded. A listed test
that passes fails the leg, so an entry cannot outlive its reason. The list only shrinks.

## Baseline

Measured on 26 November 2026 at commit `b3c19c1`, native debug build, Apple M3 Max, with the survey
tool. 1,892 tests.

With `MTL_DEBUG_LAYER=1`: 1,850 passed, 2 skipped, 40 aborted. Every abort is a missing buffer
binding.

| Kernel function | Unbound argument | Tests that abort |
|---|---|---:|
| `elementwise_operation_kernel` | `input_b`, index 1 | 11 |
| `parallel_reduce_kernel` | `input_indices`, index 1 | 9 |
| `quantize_int8_kernel`, `quantize_int4_kernel` | `scales`, index 2 | 10 |
| `l2_normalize_general_kernel`, `_512_`, `_768_`, `_1536_` | `norms`, index 2 | 6 |
| `l2_normalize_inplace_kernel` | `norms`, index 1 | 1 |
| `streaming_topk_init` | `num_queries`, index 3 | 3 |

Validation reports the first missing binding of a dispatch, so more arguments stand behind these.

With `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`: 1,840 passed, 2 skipped, 50 aborted. Forty are the
ones above. The other ten are one kernel:

| Kernel function | Failure | Tests that abort |
|---|---|---:|
| `computeBasicStatistics` | "total used threadgroupMemoryLength(57344) must be <= 32768" | 10 |

That kernel declares `threadgroup StatsAggregate sharedStats[1024]`, 28,672 bytes, which shader
validation doubles past the device's limit. It is not an unbound buffer and it is not fixed by this
work; its ten tests are the known-aborts list.

The proposed follow-up is a 512-lane cap (14,336 static bytes, 28,672 instrumented), coordinated
across shader storage, host geometry and raw-dispatch tests, with a throughput comparison. It is
not implemented or qualified here. Filtered gate runs skip the listed aborts without surveying
them; only whole-suite gate legs verify the known-abort outcomes.

## Shader validation on its own

On macOS 27.0.1 (26A434), `MTL_SHADER_VALIDATION=1` without `MTL_DEBUG_LAYER=1` kills a process
that builds a compute pipeline through Metal's asynchronous function-only entry: signal 11 in
`objc_release` while an autorelease pool drains on a Swift-concurrency thread. A standalone program
with no VectorAccelerate code shows which entries are affected (three runs of three per row):

| Metal entry point | Shader validation alone | Both layers |
|---|---|---|
| `makeComputePipelineState(function:)`, awaited | crashes | passes |
| `makeComputePipelineState(function:completionHandler:)` | crashes | passes |
| `makeComputePipelineState(function:)`, synchronous | passes | passes |
| `makeComputePipelineState(descriptor:options:)`: awaited, handler and synchronous | passes | passes |
| `makeLibrary(source:options:)`: awaited and handler | passes | passes |

This is a defect in Metal, not in this library. At `b3c19c1` the library used the crashing entry for
every pipeline it built, so under that one setting any process that created a `Metal4Context` died
before a kernel ran.

The library now builds every pipeline through the descriptor entry
(`MTLDevice.makeComputePipelineStateViaDescriptor`, in `Core/ComputePipelineFactory.swift`).
`PipelineCreationScanTests` keeps the function-only spelling out of `Sources/`, and checks for every
kernel of every shipped library that the two entries report the same `maxTotalThreadsPerThreadgroup`,
`threadExecutionWidth` and `staticThreadgroupMemoryLength`. The probe is
`Scripts/probes/shader-validation-pipeline-entry/probe.swift`; its header says how to build and run
it. Run it again after an operating-system update before relying on the table.

With the helper in place, the survey under `MTL_SHADER_VALIDATION=1` alone (native debug build,
26 November 2026): 1,893 of 1,895 tests passed and 2 were skipped, as without a layer. Nothing aborted
and the logs hold no shader-validation report. The ten `computeBasicStatistics` tests pass in this
environment; the check that stops them belongs to the API layer, so they abort only when both layers
are on, and the known-aborts list has entries for `both` only.

## Review follow-up guards

`SelectionShapeValidationTests` exercises all five public selection entry points with
invalid counts in bounded API-validation children. `testSelectionScratchIncludesEveryBatch`
checks the actual allocation length; numerical output and shader validation alone did not
catch a deliberately omitted batch factor on this device. The two-batch result fixture
separately checks both matrices. Indexed singleton reductions now return position zero,
and index readback uses checked allocation; the allocation scanner's allowance shrank.

`IntegrationBoundaryTests` checks logical vector result lengths, public multiplication
through a real kernel, and the negative/first/last/upper boundaries of all three IVF
accessors. The phantom-name scanner no longer has an exception for vectorMultiply.

`Scripts/tests/test_validation_gate.py` exercises unknown/empty leg labels, inherited
validation settings, zero executed tests, empty survey selection, survey environment
isolation, and interleaved non-UTF-8 transcripts. The gate and survey clear inherited
validation-layer settings (including the API layer's diagnostic-only error mode) before
applying their explicit settings. ANSI cleanup runs in the byte locale;
`test_log_cleanup_preserves_invalid_utf8_transcripts` checks that a split UTF-8 character
does not truncate the remaining log.
