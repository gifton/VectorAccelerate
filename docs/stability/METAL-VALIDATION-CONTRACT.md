# Metal validation contract

VectorAccelerate is meant to run with Metal's validation layers switched on: with API validation
(`MTL_DEBUG_LAYER=1`), with shader validation (`MTL_SHADER_VALIDATION=1`), and with both. These are
the settings an application developer gets from Xcode's scheme diagnostics, and a library that
aborts under them cannot be debugged from inside an application.

This document says what the layers check, the rules the library keeps so that they pass, the job
that runs the suite under them, and what is still known to fail.

## Status

The job exists and the rules are **not yet met**: the baseline below is what the job reports for the
bindings. Each later commit of the same work updates this section.

Met so far: every pipeline is built through an entry that survives shader validation on its own, and
under `MTL_SHADER_VALIDATION=1` alone the whole suite passes (see the last section).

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
   small zero buffer for an input, and for an output either a scratch buffer of the full size or a
   dummy that the shader is told not to write.
2. **No shader compares a buffer argument with `nullptr`.** Whether a buffer is absent is a flag in
   the kernel's parameter block, where zero means present.
3. **A flag that says a buffer is absent, and the buffer that is bound in its place, come from one
   optional in the function that binds.** Nothing else sets the flag.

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
