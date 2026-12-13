# Fused Top-K shader instrumentation

Slice 34, 2026-09-14. Applies to `AdvancedTopK.metal`'s `fused_l2_topk`.

## Observed failure

On Apple M3 Max (32,768-byte threadgroup limit), Swift 6.3.3 and Metal toolchain
32023.883, the original pipeline reported 22,528 bytes of static threadgroup memory
without shader validation and 45,056 bytes with it. `MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1` caused a dispatch-time assertion before execution.

A standalone runtime-compiled reproduction removed IVF routing from the experiment.
Minimal single-array kernels also showed static footprints of 1,024→2,048,
4,096→8,192 and 16,384→32,768 bytes under instrumentation. Disabling only the
threadgroup-memory or global-memory validation check did not remove the original
fused pipeline's excess. These are measured compiler/instrumentation effects on this
toolchain, not proof of a particular proprietary implementation or an Apple defect.

## Remediation and preserved behavior

The shader no longer copies every thread's eight retained candidates into a 2,048-entry
shared array. Each thread keeps its sorted private heap and publishes its current head
through the existing minimum reduction. Thread zero emits the winner and publishes its
owner; only that owner advances its private cursor. The next global winner must be a
head of one of the sorted heaps, so the retained candidate multiset is preserved.

The reduction barrier publishes SIMD minima. The subsequent barrier publishes the winner
owner and completes all scratch reads. Every thread reads the owner before entering the
next reduction, whose barrier precedes the next owner write. Exhausted threads continue
participating, supplying sentinels; no private heap read occurs after exhaustion.

Existing ordering remains numeric distance, then original index, with NaNs after numeric
values and padding after every real entry. Real infinities and NaNs are consumed once.
Distance arithmetic, optional distance-output behavior, query caching, argument layout,
and public routing are unchanged. Public fused selection retains K≤8 and D≤768;
`execute()` retains its exact fallback for K>8. Raw larger-K dispatch still selects only
from eight retained candidates per thread and gains no exact-global-top-K guarantee.
The fixed public geometry remains 256 threads; tests additionally cover complete SIMD
widths 32, 64, 96 and 128. Partial-SIMD support is not established by this change.

**Update, 22 November 2026: routing.** The paragraph above describes the fused kernel, and
that part still holds: it serves K≤8 and D≤768 with 256 threads. What changed is who is sent
to it. The 768-dimension limit used to be applied to every kernel route by
`FusedL2TopKParameters.init`; it now belongs to the fused route alone. `execute()` serves any
shape the fused kernel cannot, a dimension above 768 as well as a K above 8, through an exact
two-pass route, up to 4,096 dimensions. `FusedL2TopKKernel.fusedRouteCanServe(dimension:k:)`
is the one place that states the fused limits, `FusedL2TopKCapabilityTests
.testShaderLimitsMatchSwiftCapabilityConstants` holds them equal to the shader's, and
`FusedL2TopKRouteMatrixTests` covers every route on every shipped library. The callers the
old limit shielded are covered by `FusedRouteCallerTests`, and IVF search through the index by
`IVFValidationTests.testCommonEmbeddingDimensions` and
`.testIndexIVFSearchAbove768DimensionsOnEveryShippedLibrary`. The first of those asserted,
until 23 November 2026, that 1,024 and 1,536 dimensions were refused "under the existing
fused coarse-path cap"; that refusal is gone, and the limit that remains is 4,096 dimensions
(`FusedRouteCallerTests.testIndexesRefuseDimensionsAboveTheKernelLimit`).

Measured static footprint is now **6,160 bytes normally and 12,308 bytes instrumented**,
for both plugin and runtime compilation in debug. Compiler alignment means reported
rounded values need not have an exact 2:1 ratio. These measurements are not a universal
future-toolchain guarantee; the regression test checks the actual pipeline/device budget.

## Verification

`Hardening/FusedTopKInstrumentationTests.swift` adds three tests: compiled memory budget;
retained-pool ordering with concentrated winners, ties, lane exhaustion and D=767/768;
and finite/infinity/NaN ordering with empty-input and exhausted-pool padding. Both output
buffers have suffix canaries. Widths 32/64/96/128/256 and K=1/4/8/33/129 are covered as
applicable. The old budget test failed on both compilation paths at 45,056 bytes; all
three new tests passed normally on the old implementation before remediation.

Scoped full API and shader validation runs use:

```sh
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 swift test \
  --filter 'FusedTopKInstrumentationTests|FusedL2TopKKernelTests|TopKNaNPolicyTests.testFusedSelectionConsumesWinnersIncludingInfinityAndNaN|CapabilityCapPolicyTests.testFusedL2TopKOverDimSentinelFills|IVFTests.testIVFBasicSearch' \
  --skip 'FusedL2TopKKernelTests.testWithoutDistances'
```

Repeat with `-c release` for runtime compilation. The skip expression excludes the two
without-distance methods from this diagnostic run; it does not change or disable tests
in the normal suite. Full normal debug/release gates include those methods. Exact final
counts and evidence are recorded in AUDIT-3 slice 34.

Since 22 November 2026 the `--skip` is no longer needed: see "Indices-only fused dispatch"
below. Runtime compilation is reached with
`--build-system native`; under the default build system the bundle carries no shader
sources. On 22 November 2026, at `dd598e5` on macOS 27.0.1, `MTL_SHADER_VALIDATION=1` on its
own crashed any process that created a `Metal4Context` before a kernel ran, so both variables had
to be set together. The cause was later found in Metal's asynchronous function-only pipeline
entry. Since 26 November every pipeline is built through the descriptor entry
(`PipelineCreationScanTests`), and shader validation on its own no longer needs the API layer;
see "Shader validation on its own" in [the validation contract](METAL-VALIDATION-CONTRACT.md).

## Performance boundary

A paired standalone benchmark compiled both old and new pipelines in one process with
MSL 4.0 and fast math, without validation. It alternated execution order, discarded 50
warm-up pairs, then measured 100 pairs per shape. Medians below are GPU command time in
microseconds, excluding compilation and CPU end-to-end overhead:

| Q | N | D | K | Original | Heap-head merge |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 128 | 4 | 65.13 | 49.90 |
| 32 | 4096 | 8 | 1 | 36.15 | 32.23 |
| 32 | 4096 | 128 | 8 | 117.75 | 109.71 |
| 16 | 4096 | 768 | 8 | 482.94 | 471.83 |
| 32 | 64 | 8 | 128 (raw) | 65.38 | 118.96 |

No regression was observed in these supported fused-range samples. One device,
synthetic repeated queries and medians without a variance estimate do not establish a
general speedup. Raw K=128 is approximately 82% slower: repeated reductions replace the
old large-K bitonic network. Public K>8 fallback code is unchanged.

## Remaining validation blockers

**Trained IVF list search exposed a further blocker, resolved in slice 35.** During slice
34, once fused coarse selection succeeded, the then-unchanged `ivf_list_search` pipeline
asserted at 55,296 bytes against the 32,768-byte limit. This was observed in
`IVFValidationTests.testAllVectorsAssignedToExactlyOneCluster`. Passing the basic IVF
test does not establish trained-list-kernel coverage; routing may use a flat path.

The separate IVF investigation needed to preserve public large-K performance: both IVF search
APIs accept K>8 without the fused wrapper's fallback, and filtering can triple K before
list search. Simply copying the new all-K reduction would put the measured large-K
tradeoff on ordinary public calls. The proposed investigation was to measure the IVF
footprint in both compilation modes and compare memory strategies and representative
workloads before choosing a replacement.

The subsequent [IVF list investigation](IVF-LIST-INSTRUMENTATION-INVESTIGATION.md)
reproduces the failure and compares three throwaway remedies. The
[bounded IVF fix](IVF-LIST-INSTRUMENTATION-CONTRACT.md) implements shared workspace
reuse with the existing small/large-K split, fitting at 32,768 instrumented bytes.
Additional headroom and broader performance evaluation remain deferred.

**Indices-only fused dispatch had a separate pre-existing binding failure. Closed on
22 November 2026.** `includeDistances: false` left buffer(3) unbound. API validation rejects
that despite the shader's null check: a standalone reproduction using the original shader,
with API validation alone, reported the missing `result_distances` binding and exited with
SIGABRT, and the existing `testWithoutDistances` public regression reached the same failure.

The host now always binds a distances buffer on the fused route. `execute()` allocates the
full `numQueries × k` buffer itself, holds it until the GPU work has finished, and returns
`distances: nil` when the caller asked for indices only. `encode(into:)` with a nil
`outputDistances` binds a scratch buffer of the same size; that one lives through the
command buffer's retained references, so a caller encoding into a command buffer with
unretained references must pass a buffer. The buffer is full size, so no flag is needed and
the shader cannot write past it. The shader's argument list and its null test are unchanged.
`FusedL2TopKRoutePolicyTests.testFusedRouteWithoutDistancesBindsDistances` and
`.testEncodeWithNilDistancesBindsScratch` ran under `MTL_DEBUG_LAYER=1` and under
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`, in debug, against both packaged libraries and
the runtime-compiled one. Without the fix they abort under `MTL_DEBUG_LAYER=1`; without
validation they pass either way. `FusedL2TopKKernelTests.testWithoutDistances`, which runs
on the library the build loads, no longer aborts under those variables either.

The previously recorded unary elementwise `input_b` binding failure remains open.

**Follow-up, 26 November 2026:** that unary binding debt is now closed by the guarded
stand-in in `ElementwiseKernel`. `OptionalBufferArgumentTests.testElementwiseWithoutASecondOperand`
checks nil and present operands, including raw zero-padding compatibility, on every shipped
library. `ValidationRelaunchTests` runs the binding regression under API validation from the
default suite. See [the validation contract](METAL-VALIDATION-CONTRACT.md); the statement above
records the earlier checkpoint.

Evidence: `/private/tmp/va-fused-instrumentation/2026-09-14/` contains baseline/fixed
probes, minimal-array matrix, red/green tests, paired benchmark, independent reviews,
scoped validation logs and normal final gates. Temporary evidence is local; this contract,
the audit record and permanent regression tests are retained in the repository.
