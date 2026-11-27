# REVIEW-PATTERNS — VectorAccelerate

How this codebase gets fooled. Loaded by `/audit` as mandatory checklist items; reviews that
discover a new masking pattern append it here (name / mechanism / tell / incident). Seeded
2026-08-21 from the AUDIT-2/AUDIT-3 epics and their slice-4 meta-review.

## 1. Dispatch-geometry shielding
- **Mechanism:** a kernel is correct only under the host's exact dispatch shape (one
  threadgroup, `min(256, dim)` width, pow2 size); nothing enforces the shape.
- **Tell:** `tgSize/2`-style strides, `id % 256`, guards before barriers, shared arrays
  indexed by raw thread id; hosts computing "safe" geometries with comments.
- **Incident:** VA3-002/-013/-014 — six kernels wrong at every geometry the hosts happened
  never to use.

## 2. Dual-compile divergence
- **Mechanism:** debug builds load the per-file-compiled metallib; release compiles all
  shaders as ONE concatenated source behind `KernelContext`'s hand-mirrored preamble.
  Symbol visibility, macro shadowing, and header edits behave differently per path.
- **Tell:** new shader helpers/macros used cross-file; edits to `Metal4Common.h` alone
  (plugin does not track header deps — touch `*.metal` after, VA2-013); any `#define`
  matching a preamble constant (`EPSILON`).
- **Incident:** VA2-001 (release suite red 37/1540 at pristine HEAD), VA3-012 (EPSILON
  1e-7/1e-8 drift, still open).

## 3. Routing-gate masking (and gate-change arming)
- **Mechanism:** GPU legs invisible to tests because thresholds route small test inputs to
  CPU; conversely, a gate RELAXED for a good reason arms every dormant defect it shielded.
- **Tell:** `dimension > 16`-style fallbacks; decision-engine gates; tests whose inputs sit
  below routing thresholds; any diff touching `shouldUseGPU`/threshold logic.
- **Incident:** VA3-002 (engine dotProduct GPU leg untested — all tests dim ≤ 16);
  VA3-032 (VA2-003's k-gate exemption armed a phantom-kernel throw on a public API).

## 4. Phantom names / resolution hijack
- **Mechanism:** runtime-resolved identifiers that match no kernel — or are REWRITTEN by a
  derivation to the wrong real kernel (`"dotProduct"` → `dot_product_kernel`).
- **Tell:** `getPipeline(functionName:)` / `makeFunction(name:)` literals; operation-string
  derivations; any new rewriting case in `PipelineCacheKey.functionName`.
- **Incident:** five instances (batchCosineDistance, tiledTransposeInPlace, vectorMultiply,
  batchDotProduct, batchManhattanDistance) + the VA3-031 hijack. Mechanically closed by
  `ShaderLibraryCompletenessTests` name round-trip + Swift-literal closure (shrink-only
  allowlists) — new instances should be impossible; if one appears, the closure test has a
  hole.

## 5. Pool stale-bytes readback
- **Mechanism:** a kernel that exits without writing its output leaves pooled-buffer bytes
  to be read back as the answer — wrong values with no error.
- **Tell:** any early `return` before output writes; capability caps (`k > MAX`) that no-op;
  result buffers acquired from pools without poisoning in tests.
- **Incident:** VA3-031 (stale dot products), VA3-008/-034 (warp-select tails and over-cap k).

## 6. Pow2-only test data
- **Mechanism:** reduction/tree defects invisible because every tested size is a power of
  two (or a multiple of the block size); comments may claim non-pow2 robustness the guard
  does not provide.
- **Tell:** test dims all in {16, 32, …, 256, 512}; "robustness check" comments on
  `size/2`-halving loops; hosts forcing pow2 widths "for correctness".
- **Incident:** VA3-014 — orphaning trees under a literal "Robustness check for
  non-power-of-2 tgSize" comment; hosts knew and compensated.

## 7. Silent CPU fallback
- **Mechanism:** provider rescues convert GPU breakage into correct CPU results — tests
  green while kernels rot (or never existed).
- **Tell:** `fallbackToCPU` defaults, `catch` → CPU result, `try?` on dispatch paths;
  differential tests that only ever run through the provider.
- **Incident:** AUDIT-2 foundational finding — `batchCosineDistance` was requested at three
  engine sites and NEVER EXISTED; every cosine batch dispatch silently ran CPU. Counter:
  RoutingProvenanceTests telemetry assertions + kernel-direct legs.

## 8. Fast-math idiom fragility
- **Mechanism:** `-ffast-math` reassociates `sqrt(a)*sqrt(b)` into `sqrt(a·b)` (overflow),
  rewrites `(x/a)/b` into subnormal-reciprocal multiplies (flush to zero), folds
  `isinf`/`isfinite` per compile path.
- **Tell:** those exact shapes; `== INFINITY` compares; new normalization/denominator math
  not using the established idioms (two-stage `precise::divide`, `> FLT_MAX` compares,
  pre-scaled rescues in `Metal4Common.h`).
- **Incident:** VA2-008 (measured corruptions), VA3-015 (stragglers, open).

## 9. Cumulative shared-state assertions
- **Mechanism:** process-shared pools/counters make `>= N` assertions vacuously true in
  full-suite runs (and order-dependently false in isolation — flake or theater, depending
  on direction).
- **Tell:** assertions on statistics without a pre-call snapshot; anything asserting on a
  shared singleton's totals.
- **Incident:** Priority2 buffer-pool test — flaked on `allocationCount`, then the fix was
  vacuous on cumulative hits+misses; final form asserts the delta.

## 10. Value-policy divergence across legs of one API
- **Mechanism:** one public operation, multiple implementations (GPU / SIMD / scalar CPU,
  or size-tiered legs) with different NaN/overflow/clamp/tie policies — answers flip at
  routing boundaries.
- **Tell:** size-threshold routing (`>= 100`); inline math in one leg where siblings call a
  shared core; NaN-swallowing guards (`norm > 0`); input-validation guards that check only
  element [0] of a collection (everything past index 0 reaches the legs unvalidated).
- **Incident:** VA3-033 (cosine answers flipped at the batch-size-100 boundary), VA3-016
  (NaN/tie policy inconsistencies, open), VA3-035 (ragged candidate past index 0: one
  input, four policies — +Inf / NaN / zip-truncated value / debug-assert-or-release-OOB —
  closed by a shared pre-routing all-candidates guard, 2026-08-23).

## 11. Score sentinels confused with candidate validity
- **Mechanism:** using infinity alone to mark empty/consumed candidates works on ordinary
  finite inputs but drops real NaNs or repeatedly selects a real infinity. A NaN-aware
  comparator also needs invalid-index precedence; value ordering alone is insufficient.
- **Tell:** heap initialization to infinity, winner removal that overwrites only distance,
  or different comparisons at admission, heap maintenance, and output sorting.
- **Incident:** VA3-016 slice 12 — real NaNs lost to padding in warp/streaming/fused/IVF
  selection; fused infinity winners reselected because their indices remained valid.
  `TopKNaNPolicyTests` checks real count, uniqueness/order, and poisoned padding across
  both compilation paths. Numeric ordering uses FP32 integer keys because floating
  comparisons also collapsed subnormal scores into zero ties in both libraries.

## 12. Intermediate range mistaken for final-result range
- **Mechanism:** clamping a power or exponent changes the formula; alternatively, a root
  factor can overflow before a small scale makes the final result representable. Moving
  everything into log space can lose the scale's significand at a representability boundary.
- **Tell:** fixed exponent clamps, absolute small-base cutoffs, `scale * pow(sum, 1/p)`,
  and `exp2(log2(scale) + rootExponent)` asserted to be universally stable.
- **Incident:** VA3-022 slice 13 — stable fractional root-factor overflow and ratio
  underflow; the first logarithmic rescale then failed finite FLT_MAX fixtures at p=1/64
  and 1/128. `MinkowskiRangePolicyTests` distinguishes intentionally limited fast-mode
  intermediates from stable-mode rescue and checks exponent-split rescaling endpoints.

## 13. Wide pointers hide narrow address arithmetic
- **Mechanism:** `pointer + row * stride` evaluates a pair of `uint` operands in 32 bits.
  Casting the completed product or assigning it to `ulong` does not recover lost bits.
  A wide result can also narrow again at a local assignment or helper argument. In
  `wideBase + row * stride`, the independent multiplication remains narrow.
- **Tell:** device-buffer offsets declared `uint`, casts outside whole products, compound
  batched addresses, and helpers taking `uint` indices from wide callers. Ordinary small
  allocations and CPU/GPU differentials do not cross the overflow boundary.
- **Incident:** VA3-018 slice 15 — row/stride expressions across 21 shader files, including
  normalization's downstream bit-copy index. `IndexWidthTests` compiles expressions and
  declarations extracted from production sources into small GPU probes, then checks
  UInt64 references below/at/above 2^32. These establish arithmetic behavior; real kernel
  regressions and both library compilation paths separately check integration. They do
  not establish that large buffers can be allocated or that count/ID limits were widened.


- **Follow-up:** VA3-026 slice 18 — ADC's `M * K` table size could wrap to zero before
  a shared-memory load bound was checked. Validate K first, then compare M to the
  capacity divided by K before multiplying. The shader rejection must be uniform before
  the cooperative load/barrier. Tests include the 2^32 product and ragged threadgroups.

## 14. Correct values do not prove legal memory accesses
- **Mechanism:** hardware can tolerate a misaligned cast, and an optimizer can remove
  invalid loads in unused vector lanes. Value parity and clean validation output may
  therefore coexist with a source-level alignment or bounds violation.
- **Tell:** scalar storage reinterpreted as aligned vectors, four-component loads guarded
  only by the number of components eventually stored, or a warning-only check that
  ignores explicit C++ reinterpret casts.
- **Incident:** VA3-017 slice 16 — packed storage views remove alignment-increasing casts.
  Compiler diagnostics need equivalent C-style spellings in temporary test copies to
  check explicit reinterpret casts too; a bad-cast canary verifies the diagnostic. The
  generic transposed neural decoder still read four weights for a 1-3-output tail;
  test-only load-footprint instrumentation found 20 invalid requests even though value
  and shader-validation tests passed. Bounded scalar tail reads close that hole.
  The sweep also found three VA3-018 specialized vector-store offsets missed by the
  previous inventory: address scans must include expressions inside vector pointer casts.

- **Follow-up:** VA3-025 slice 17 — sparse c-TF-IDF's final vector group gathered unused
  term IDs and overwrote tail padding. Checked gathers and output canaries reproduce
  both failures. Keep API validity separate from shader footprints: vector-typed buffer
  arguments require at least 16 bound bytes even when scalar tail code accesses less.
  Exact-size fixtures below that minimum fail API validation before the shader runs.


## 15. A bounded write needs a bounded consumer count
- **Mechanism:** clamping `buffer[index]` writes alone leaves an atomic append counter
  free to exceed capacity or wrap. A later CPU/GPU consumer can still read beyond the
  buffer, or interpret the valid prefix as a complete result. An algorithmic capacity
  proof also fails when a fusion caller skips the state transition it assumes.
- **Incident:** VA3-028 slice 19 — Borůvka keeps the proven 2N allocation for completely
  merged rounds, but repeated unmerged rounds saturate a bounded reservation counter
  at capacity+1. Checked readback throws before consuming an incomplete round. Tests
  cover logical output guards, already-overflowed counters, UInt32.max saturation,
  repeated fusion calls, and the actual geometric bound with CPU merging.


## 16. Reservation order is not logical order; requested size is not storage
- **Mechanism:** an atomic allocator returns disjoint segments in execution order.
  Treating per-owner starts as CSR boundaries silently gives consumers another owner's
  records or reversed ranges. Separately, an allocator request is not proof of returned
  storage capacity when a pool clamps bucket sizes.
- **Incident:** VA3-019 slice 20 — fused IVF assumed both query-ordered allocation and
  sufficient estimated/pooled storage. Tests force an explicit permutation independent
  of scheduler behavior, exercise underestimated hints, and request outputs above the
  pool's largest bucket. Validate actual storage and completed segment coverage before
  publishing CSR; do not infer either property from allocation intent.


## 17. Unique writers do not imply race-free reads
- **Mechanism:** assigning each point one writer is insufficient when those writers read
  other points' mutable coordinates. Even apparently stable output can depend on GPU
  scheduling. A threadgroup barrier cannot order all threadgroups in a dispatch.
- **Incident:** VA3-019 slice 21 — UMAP negative sampling now reads frozen target
  coordinates and writes distinct output, preserving sequential updates of each source.
  Publication waits for the complete sampling dispatch. Analytic fixtures distinguish
  both the original race and an accidental change to frozen-source accumulation; tests
  also exercise preceding producers, subsequent consumers and scratch reuse in a
  concurrent encoder. Allocation convenience requires retained command-buffer references;
  unretained command buffers need caller-owned scratch retained through completion.


## 18. Optimized dispatch must preserve configuration semantics
- **Mechanism:** a specialized path can silently drop a flag supported by the general
  implementation. Defaults and tests that only inspect configuration objects hide it;
  quantization can also mask intermediate errors unless signed codes/scales are checked.
- **Incident:** VA3-027 slice 22 — tiled neural pass 1 always applied ReLU, while two
  learned L2 specializations skipped requested projection normalization. Tests switch
  flags on real raw/public GPU calls, use negative affine outputs and unequal-norm
  projections, and assert independent values plus guards. Check dispatch parameters,
  not just the configuration used to load weights. This review also exposed adjacent
  `normalizeLatent` omissions recorded for follow-up rather than declaring all flags fixed.


- **Follow-up, slice 23:** quantized codes alone can be unchanged by normalization,
  because the scale changes by the same factor. Assert both codes and per-row scales,
  including zero/tiny vectors where epsilon rules matter. Public tests with Metal
  validation also exposed an unbound optional bias that ordinary execution accepted;
  the generic quantizing wrapper now binds zeros. Trace output metadata through the
  consumer: the high-level result still collapses the scale array to its average,
  recorded as a separate reconstruction defect rather than hidden by buffer-level parity.


## 19. Correct kernel metadata must survive the result boundary
- **Mechanism:** correct per-row GPU metadata can be reduced to a single summary in a
  result object and then broadcast by every consumer. Buffer-level parity tests miss
  this; use unequal row magnitudes and trace codes plus scales through public decoding.
- **Incident:** slice 24 — neural results now own the full scale array; both decoders
  and direct benchmark consumers preserve it. Pool reuse/reload tests protect ownership,
  and exact INT8 coordinates distinguish metadata loss from quantization error.
- **Adjacent routing check:** forcing non-transposed fallback widths with L=3 exposed
  float4 kernels that discarded the latent tail. Host routing now enforces L % 4 == 0
  before selecting them. Exercise optimized eligibility boundaries explicitly, since
  the default transposed path hid the defect. API validation also exposed missing
  decoder-bias bindings; wrappers now supply persistent zero storage when bias is absent.


## 20. Runtime math flags do not override library compilation
- **Mechanism:** selecting ordinary versus `fast::` intrinsics within one shader does
  not change the options used to compile its library. A separate compiler configuration
  can also apply only to custom-source compilation, bypassed by default-library loading.
- **Incident:** VA3-023 slice 25 documents elementwise `useFastMath` as intrinsic
  selection only. Trace the wrapper's actual library acquisition and inspect compiler
  options in both debug and release before assigning precision semantics to a flag.
  Equal output on a finite fixture establishes neither distinct precision tiers nor
  strict floating-point behavior.


## 21. Destination capacity is not source payload length
- **Mechanism:** rounding a GPU allocation to a multiple of 16 does not enlarge the
  source array/vector. Passing the rounded size to `makeBuffer(bytes:length:)` reads
  outside the declared payload and may copy unrelated values into padding.
- **Incident:** slice 26 reproduced a three-Float upload copying a controlled fourth
  value, 12345, for both a bounded vector view and an array with a removed final element.
  The factory now allocates capacity separately, copies exact payload bytes and zeroes
  destination padding. Checked size arithmetic rejects overflow before allocation;
  ragged batches and declared/exposed count mismatches return nil.
- **Review extension:** direct CPU upload requires CPU-accessible storage. Preserve
  resource-option flags, notify managed writes where supported, and test GPU readback
  after source lifetime ends. Rounded length alone does not guarantee base alignment.


## 22. Optional arithmetic still needs a valid Metal binding
- **Mechanism:** a shader null check or disabled mode does not establish that Metal API
  validation accepts a missing buffer argument. Reproduce the wrapper under validation;
  use owned, initialized fallback storage sized for the reads the shader can perform.
- **Incident:** slice 27 reproduced missing neural float-encoder buffer(3) and batch
  fused bias buffer(4) bindings. The neural wrapper reuses its 128-Float fallback with a
  raw latent-width guard; disabled batch mode binds one persistent Float and reads none.
- **Review extension:** distinguish absent bias from failed allocation of requested bias.
  Validate active raw bias length/device with wide checked arithmetic before any encoder
  mutation. Exercise rejection without submitting an unsafe baseline dispatch; after the
  fix, catch rejection, encode a valid operation, and verify both its result and the
  untouched rejected output. Record allocation-failure or multi-device branches as
  source-reviewed when hardware/fault-injection coverage is unavailable.


## 23. Validate the original request before choosing a capped bucket
- **Mechanism:** a bucket lookup that clamps to its largest entry can defeat a later
  maximum-size check. The allocator then returns less storage than requested, and typed
  copies either hit a precondition or write past the physical allocation.
- **Incident:** slice 28 checks original pool/factory requests before bucket selection,
  rejects over-cap requests recoverably, and retains actual-capacity guards before lease
  registration. Capped lookup remains a documented lookup operation, not an allocation
  validation API. Existing tests expecting truncated success were replaced.
- **Review extension:** follow every route that derives a size: count times stride,
  alignment rounding, compatibility handles, initialized uploads and warm-up counts.
  Overflow tests use scalar sizes; prove direct rejection before testing bounded real
  over-cap uploads. Check budget rejection and reuse separately, and retain consumer
  physical-capacity guards even after repairing the shared allocator.


## 24. A reusable actor address is not a return destination's lifetime
- **Mechanism:** a global return queue keyed only by `ObjectIdentifier(pool)` outlives
  the pool, retains orphaned storage, and can route a stale entry to a newly allocated
  actor at the same address. A strong token-to-pool reference also cycles through a
  pool-owned compatibility-token registry.
- **Incident:** slice 29 gives each buffer pool its own queue and tokens weak queue
  references. Reset retires the queue as a generation boundary. Weak ownership tests
  reproduce retained storage/pools without waiting for allocator address reuse; ordered
  late-return tests establish reset semantics before adding concurrent schedules.
- **Review extension:** trace both explicit return and deinit, already-enqueued entries,
  provider-owned compatibility tokens and GPU completion ownership. Preserve raw pointer
  lifetime across reset while the provider lives, and distinguish current-generation
  accounting from all physically live storage. Internal returns must prove tracked
  membership before modifying cache/accounting. Audit analogous registries separately.


- **Follow-up, slice 30:** the same ownership correction applies to argument-table
  tokens, including tables retaining bound buffers. Search for direct queue users as
  well as token constructors: twelve engine defer sites used the old singleton directly
  and needed migration to token leases. Existing membership checks already protect raw
  releases; preserve them and the distinct clearAvailable semantics.


## 25. Dropping cached objects must restore their charged allocation budget
- **Mechanism:** removing available buffers without subtracting their charged bytes leaves
  an empty cache that can still reject fresh allocations for exceeding its memory budget.
  A deferred return queue can also repopulate the cache on the first statistics read after
  clearing, hiding which storage was actually cleared.
- **Incident:** slice 31 drains pending returns once before clearing, then subtracts only
  the available bucket bytes. Draining can independently discard excess returns, so those
  already-subtracted allocations must not be charged again in the clearing calculation.
- **Review extension:** test a full-budget cache followed by successful fresh allocation,
  queued explicit/deinit returns without an intervening read, multiple bucket sizes,
  repeated clearing, live handles/leases and their later reuse, and retired generations.
  Preserve cumulative counters and distinguish pool-accounted storage from Metal objects
  retained externally. State the concurrent enqueue boundary rather than promising a
  globally empty cache while returns continue.


## 26. Source-level shared-memory arithmetic does not prove instrumented capacity
- **Mechanism:** shader instrumentation can increase a pipeline's compiled static
  threadgroup footprint beyond the device limit even when normal dispatch succeeds.
  Disabling one validation check category need not remove that storage overhead.
- **Incident:** slice 34 measured fused selection at 22,528 bytes normally and 45,056
  instrumented against a 32,768-byte limit. Minimal-array probes reproduced the expansion.
  Keeping sorted heaps private and reducing their heads removes the large shared copy.
- **Review extension:** query actual compiled pipeline memory in both library paths and
  run instrumented dispatches. A normal-only budget test misses the mechanism. Follow
  routing beyond the first repaired blocker: unchanged IVF list selection subsequently
  exceeded the same limit. Preserve live large-K performance when choosing a replacement;
  the fused wrapper's fallback does not imply the IVF wrapper has one. Full normal gates
  and scoped instrumented gates establish different coverage; record exclusions explicitly.

- **Slice 35 extension:** IVF reuses one union workspace across scan/selection phases.
  Review the barrier separating the final read of the old view from the first write of
  the new view, including lanes with less work. Compact scratch by SIMD-group count,
  preserve the retained candidate pool, and keep large-K sorting when all-head reductions
  regress it. An exact-budget fit is valid but has no instrumentation headroom; test the
  actual compiled budget and keep the future-toolchain limitation explicit.


## 27. A test that pins a gate's refusal outlives the gate
- **Mechanism:** some test asserts that a gated shape is *refused*. When the gate moves,
  that test is in neither the diff nor the scoped `--filter` used to verify the change, so
  the scoped runs are green while the full suite is red. A substring check on the error
  text (`contains("dimension N")`, `contains("768")`) can even turn green again against a
  different refusal that happens to mention the same numbers.
- **Incident:** consumer port, work order item 3.1. The 768-dimension guard of
  `FusedL2TopKParameters` moved to the fused route. The work order listed two tests that
  asserted the old throw; `IVFValidationTests.testCommonEmbeddingDimensions` was a third,
  described in AUDIT-3 and in HARDENING-HANDOFF. The 84-test batch filter passed on every
  leg, including both validation layers, while all four full legs failed.
- **Review extension:** before lifting a gate, search Tests and `docs/audits/` for the
  limit's value and for the refusal's wording, not only for the names the brief gives. Run
  the full suite on the commit that lifts the gate, not a filter. When a refusal test is
  rewritten, assert the refusal at the limit's new position as well, and prefer matching
  the error by its source over matching numbers in its text.

## 28. A refusal asserted through a harness that discards the work
- **Mechanism:** "nothing was written" is asserted on poisoned outputs after an `encode`
  threw inside `Metal4Context.executeAndWait`. That function ends the encoder and never
  commits a command buffer whose closure threw, so the outputs stay poisoned even when the
  kernel had already encoded its dispatch. The assertion cannot fail, and a claim such as
  "throws before the encoder is touched" has no test.
- **Incident:** consumer port audit. With `FusedL2TopKKernel.encode` changed to refuse
  only after `dispatchThreadgroups`, `testEncodeThrowsWhenTheFusedRouteCannotServe` still
  passed. Driven through `RefusedEncode.commit` (a command buffer committed whether or not
  the closure threw) the same change overwrites the poison and the test fails.
- **Review extension:** for any poison or canary assertion that follows a `catch`, find
  out whether the command buffer was committed. A caller that catches the error on its own
  command buffer and commits it is the case the claim protects.

## 29. A fixture that gives the same answer on both sides of the boundary
- **Mechanism:** the expected output is identical for the two parameter values the test
  is meant to tell apart, so it passes whichever one the code implements. With pooled,
  unpoisoned output buffers the second case can also pass on the first case's bytes.
- **Incident:** consumer port audit. `IVFExactFixture` gave the same expected rows for
  `nprobe` 8 and 9 in every case the IVF tests used: each query's nearest vectors sat in
  the lists of its nearest one to four centroids. A coarse stage whose ninth slot was
  wrong, or never written, passed. Vectors planted in the lists of one query's 5th to 9th
  nearest centroids make the answer depend on each of those slots.
- **Review extension:** compute the reference on both sides of the boundary and assert in
  a test of the fixture that they differ. Consecutive cases on one context must not share
  expected bytes.

## 30. An aggregate oracle decided by another stage
- **Mechanism:** the asserted aggregate is fixed by an upstream stage's output, and the
  stage under test moves it by less than the tolerance. The test reads as coverage of the
  later stage and is not.
- **Incident:** consumer port audit. For uniform points in 1,024 dimensions every
  mutual-reachability weight is one of the two core distances, so the spanning-tree total
  follows from the core distances. With the tree kernel's own distance replaced by zero,
  `testHDBSCANModuleAt1024Dimensions` passed at `minSamples` 16 and failed at 5 by a
  quarter of its tolerance; with the kernel dropping its last four coordinates it passed
  both. Grouped points, where the edges joining groups weigh a real distance, and a check
  of every edge against its endpoints' mutual reachability fail under both changes.
- **Review extension:** replace the stage under test by a constant and see whether the
  assertion still holds. Prefer per-element checks to totals, and data on which the
  stage's own term decides the result.

## 31. A guard that only the validation layer can see
- **Mechanism:** without Metal API validation the unguarded code reaches the same
  observable outcome as the guarded code (Metal returns nil and the host throws the same
  error; or an unbound declared buffer is simply not written). Only under
  `MTL_DEBUG_LAYER=1` does the unguarded path abort. A test of such a guard passes with
  or without it in the default gate.
- **Incident:** consumer port. The fused route's nil-distances binding (work order item
  3.2) and the device-limit half of the unchunked distance-matrix guard: with the guard
  removed, its test passed in the default configuration and aborted under validation with
  "newBufferWith*:length … must not exceed …".
- **Review extension:** state in the test where it bites, keep its class in the
  validation legs, and do not count a default-gate pass as evidence for the guard. The
  class closes when the default gate itself runs these dispatches under validation.


## 32. A retained GPU object is not a retained pool lease

**Mechanism:** a result keeps an MTLBuffer alive but drops its BufferToken. The pool can
lend that same live object to another operation; reference counting prevents deallocation,
not reuse or overwrite.

**Tell:** a function extracts a buffer from a local token and returns only the buffer.
Audit every lifetime boundary, including prepared structures and returned search results.

**Incident:** consumer-port batch 2, IVFSearchPipeline.prepareIndexStructure and search.
Both regressions failed when competing allocations reused and poisoned live buffers.
FusedRouteCallerTests.testPreparedIndexStructureSurvivesPoolTraffic and
.testSearchResultKeepsItsBuffersOutOfThePool retain the owner, assert no identity reuse,
and verify exact results after pool traffic.

## 33. An async closure can hold a finite resource while yielding its owner

**Mechanism:** an actor creates an uncommitted Metal command buffer, awaits an encode
closure, and must regain the actor to submit. More callers than available queue slots
leave one blocking inside makeCommandBuffer while earlier callers need that actor to
commit. Work below the queue capacity masks the cycle.

**Tell:** resource acquisition on an actor followed by a suspension before the action that
allows independent progress. Retaining a completed object is a separate question from
reserving a not-yet-submitted slot.

**Incident:** consumer-port batch 2, Metal4Context.execute/executeAndWait. The standalone
command-queue-slots probe finished at 64 async operations but stalled at 65; synchronous
encoding finished through 200. ContextSubmissionTests uses a bounded child with 256
operations, exact results, throws, cancellation and recovery, plus a lexical suspension
scan. The scan does not follow aliases or ownership transferred to arbitrary helpers.
