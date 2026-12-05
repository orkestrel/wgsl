# `@orkestrel/wgsl` plan (`0.0.6` and `0.0.7`)

## Goal

Ship `@orkestrel/wgsl@0.0.6` (ordered multi-feature `variants` with `linear` 1D vs 2D/3D selection, caller-supplied `languages` with conditional `requires` emission, `override` pipeline-overridable constants, `WGSLPrepareOptions`, `WGSLRenderOptions`, `U0`-verified collective upgrades and runtime hot-path fixes, and consumer-backed Tier 1 mathematical and compute primitives), verify adoption and hotspot gains in `@orkestrel/infer` through local `swap.js --pin` tarballs with `0`-ULP sealed-digest invariance, and ship `@orkestrel/wgsl@0.0.7` completing the domain-neutral Tier 2 mathematical and compute canon — governed by strict `src/core/types.ts` Checkpoint A contract centralization and mandatory closed-loop evidence reassessment by the read-only deep-tier `analyst` role at every phase boundary (`post-U0`, `post-U2`, `post-U3`, `post-U4`).

## Exit criterion

The campaign closes when every condition in the following list holds:

- `U0` Phase P Dawn hardware micro-probes (`P-Link-1`, `P-Prim-1`, `P-Prim-2` covering `PM1`–`PM10`, `P-Math-1`) and the `post-U0` read-only deep-tier `analyst` reassessment are closed and recorded in `ledger.md` (closed `2026-12-05`).
- `@orkestrel/wgsl@0.0.6` passes Checkpoint A non-author ratification (`U1`), all `16` tree-wide gates (`service:dawn` `74/74` with `0` `subgroups`/`shader-f16` skips, solo `test:bench` `3/3` calibration `1.0003`: `1`-field `1.1146x`, `8`-field schema `0.9348x` / static `1.3846x` / `479.50 ns`, `test:src` `488/488`, `scaffold surface` `0` collisions), blind dual `orkestrel-falsify` plus `R1`–`R5` `5/5` `mutate.js` kills and independent closure `VERDICT: PASS`, and `post-U2` read-only deep-tier `analyst` reassessment (closed `2026-12-05`; awaiting user go-ahead for local commit on `main`, unpushed under `D4`).
- `@orkestrel/infer` adopts `@orkestrel/wgsl@0.0.6` through local `swap.js --pin` tarballs in two stages (`U3.1` `0`-ULP mechanical/exact migrations + digest gate, `U3.2` kernel-by-kernel hotspot collective upgrades + solo `perf-1c-bench`) with every sealed digest unmoved (`0` ULP), `GraphicsBackward` losses bit-equal, hotspot deltas recorded, and the `post-U3` read-only deep-tier `analyst` reassessment complete.
- `@orkestrel/wgsl@0.0.7` lands the domain-neutral Tier 2 mathematical and compute canon under binding invariants `I1`–`I6` and `0`-touch runtime protection (`S56`) through Checkpoint A, Dawn accuracy and known-answer proofs, one single final `Document` pass, a blind dual `orkestrel-falsify` approval, and the `post-U4` read-only deep-tier `analyst` reassessment.
- Local `swap.js --pin` tarball progression stays in force until the user requests an npm OTP release wave (`D4`), at which point archived design drafts under `research/` are retired and one bounded `orkestrel-debrief` round closes.

## Repositories

- **`@orkestrel/wgsl`:** `https://github.com/orkestrel/wgsl.git`
- **`@orkestrel/infer`:** `https://github.com/orkestrel/infer.git`
- **`@orkestrel/train`:** `https://github.com/orkestrel/train.git`
- **`@orkestrel/contract`:** `https://github.com/orkestrel/contract.git`
- **`@orkestrel/scaffold`:** `https://github.com/orkestrel/scaffold.git`

## Governing skills

- `orkestrel-scout` governs discovery before briefs.
- `orkestrel-harden` governs implementation units, enforcing strict attention to naming, wording, and `src/core/types.ts` contracts centralizing and constraining implementations from Checkpoint A (non-author ratification immediately after type edits) and one single final `Document` pass after implementation converges (zero wording findings during implementation audits).
- `orkestrel-matrix` governs explicit discriminated state unions and Markdown transition matrices (`tests/fixtures/matrices/session.md` and `tests/fixtures/matrices/trace.md`).
- `orkestrel-dispatch` and `orkestrel-parallel` govern launch briefs, `sweep.ts`, and serialized solo host lanes (`lane.js --solo`).
- `orkestrel-falsify` governs blind two-lane skeptical audits under the two-engine cap.
- `orkestrel-publish` governs release gates, `steps.ts`, local `swap.js --pin` tarball rehearsal, and OTP publication windows.
- `orkestrel-debrief` governs end-of-campaign retention and closure.
- **Standing closed-loop evidence gate (`2026-12-05` user directive):** at every phase boundary (`post-U0`, `post-U2`, `post-U3`, `post-U4`), record bottlenecks, roadblocks, gains, losses, and regressions in `ledger.md` and dispatch a read-only deep-tier `analyst` reassessment and realignment before starting the next phase, so no recorded probe, benchmark, or audit finding goes unread.

## Claims and release bar

- **Sealed digests and backward losses (`K5`):** every sealed digest in `@orkestrel/infer` (`strict` and `ImageEmbedding`) stays bit-identical (`0`-ULP invariance), and `GraphicsBackward` losses stay bit-equal on the same device and driver; `WGSL_SUM` and `WGSL_PEAK` keep `(invocation, value)` and Wave32 `subgroups` parity (`S44`).
- **Exact vs `reordered` variant truth and 2D safety (`K1`, `K2`):** every shipped fragment and factory variant's exact or `reordered` classification in TSDoc matches a hardware Dawn test (`0` `subgroups` and `shader-f16` skips using `--force_high_performance_gpu` with fallback in `tests/setupServices.ts`, `S54`); associative exact variants produce bit-identical results to their non-subgroup defaults (`S46`), and `WGSLVariant.linear` prevents 1D positional subgroup variants from activating on 2D/3D workgroups (`S54`).
- **Host hot path and zero steady allocations (`K3`, `K4`):** solo `test:bench` holds at most `1.15x` the static raw loop median on `1`-field structs, and on `8`-field structs holds at most `1.15x` the fair schema-driven raw loop median plus at most `1.40x` and `<= 500 ns`/dispatch against the hand-inlined static raw loop, all under `[0.95, 1.05]` interleaved calibration (`S55`); warm steady dispatches allocate `0` GPU buffers (`createBuffer`) and `0` bind groups (`createBindGroup`), and steady batches with at most `8` reads allocate `0` staging buffers (`S52`).
- **Contract and gate bar (`K6`):** `scaffold surface` reports `0` collisions across touched packages; `prepublishOnly` (including hardware `service:dawn` with `0` `subgroups`/`f16` skips), `test:guides`, `test:policy`, `test:config`, and `test:distribution` exit `0`.

## Sequence

Closed milestones `M0` through `M4`, versions `0.0.1` (`3200702`) through `0.0.5` (`58bfd6d`), `U0`/`post-U0`, `U1` (`VERDICT: RATIFY`), `U2` (`16/16` gates + `R1`–`R5` `5/5` `mutate.js` kills + closure `VERDICT: PASS`), and `post-U2` are recorded in `## State` and `ledger.md`. Open work proceeds in order after user go-ahead on the local `@orkestrel/wgsl@0.0.6` commit (`D4`), gated by the mandatory closed-loop evidence record and read-only deep-tier `analyst` reassessment at each remaining phase boundary:

| Unit | Holds | Hours | Checkpoint A | Phase-boundary gate | Riskiest part |
| --- | --- | --- | --- | --- | --- |
| `U3` | `@orkestrel/infer` two-stage adoption through `swap.js --pin` (`U3.1` `0`-ULP mechanical/exact migrations + digest gate; `U3.2` kernel-by-kernel hotspot collective upgrades + solo `perf-1c-bench`) | `4.0–6.0` | No | `post-U3` evidence record + read-only deep-tier `analyst` reassessment | `0`-ULP sealed-digest parity and measurable `routeFused`/`addNorm`/`attend` speedup |
| `U4` | `0.0.7` Tier 2 domain-neutral mathematical and compute canon under invariants `I1`–`I6` and `0`-touch runtime protection (Checkpoint A, implementation, Dawn ULP/known-answer proofs, single `Document` pass, blind dual `orkestrel-falsify`) | `5.0–7.0` | Yes | `post-U4` evidence record + read-only deep-tier `analyst` reassessment | Numerical accuracy (`<= 2–3` ULP on `WGSL_SPECIAL`, `WGSL_DOUBLE`, `WGSL_FP8`) and `I1`–`I6` compliance across Dawn runs |
| Total | | `9.0–13.0` | | | |

### `U3`: `@orkestrel/infer` two-stage adoption and hotspot verification

1. **Pre-flight and pinning (`D4`, `S56`):** after user go-ahead to commit `@orkestrel/wgsl@0.0.6` locally on `main` (unpushed), inspect `git status --porcelain` and the active branch in `@orkestrel/infer` (stop and ask the user if uncommitted work exists), then pin `@orkestrel/wgsl@0.0.6` locally through `swap.js --pin` and confirm `swap.js --status` exits `0` (keeping pins uncommitted).
2. **`U3.1` (`0`-ULP mechanical and exact migrations, then sealed-digest gate):** migrate all `14` `variant` declarations to `variants`, update `renderWGSLProgram` and `collectWGSLSections` call sites to `WGSLRenderOptions`, forward `wgslLanguageFeatures` into `createWGSLSession` from `@orkestrel/infer` `src/browser/` (keeping `@orkestrel/infer` `src/core/` host-global-free), delete the `9` `F32` fragment clones using `session.prepare(program, { extensions: { f16: false } })`, delete the `10` hand-rolled duplicates (`PASS_USAGE`, `computePassGroups`, `alignOffset`, `widenHalf`/`narrowHalf`, `bytes`, `readerBF16`, `treeSum` -> `createWGSLReduce({ reordered: false })`, `joinFlags` -> `WGSL_JOIN`, `computeTileIndex` -> `WGSL_TILE`, `route.tally`/`combined` `u32` scan -> `createWGSLScan`), replace `#scratchBuffer` multi-slice copy-readback packing with `batch.read(spans)`, and collapse `GraphicsBackward`'s `51` per-step batches into flushed `batch.write(destination, bytes)` / `batch.flush()` encoding (using shipped `0.0.6` names `WGSL_ORDER`, `WGSL_RANDOM`, and `WGSL_EFT` wherever referenced). Verify `strict` sealed digests, `ImageEmbedding` digest, and `GraphicsBackward` bit-equal losses immediately after `U3.1`.
3. **`U3.2` (hotspot collective upgrades, gated kernel-by-kernel against sealed digests, then solo `perf-1c-bench`):** adopt `createWGSLReduce({ workgroup: 256, width: 32, ... })` across the `5` `8×32` row-reduce sites (`reordered: true` on `fast` paths only), `createWGSLArgReduce` (`{Stem}Result { value, index }`) in `select.argmax1`/`argmax2`, `createWGSLPairSort` plus `createWGSLMonoidReduce({ monoid: 'exp' })` in `routeFused`, and `createWGSLMonoidReduce` in `attend` and `VISION_PROGRAMS.layernorm` — keeping any `strict` sealed-digest shader on `0`-ULP exact reductions (`WGSL_SUM`, `WGSL_PEAK`, `createWGSLReduce` `reordered: false`) whenever a 1-pass algebraic change would move a sealed digest (`tenets.md`). Run solo `perf-1c-bench` recording `routeFused`, `addNorm`, `attend`, and whole-token decode/prefill deltas against `0.0.5`.
4. **Mandatory `post-U3` reassessment gate:** record all measured gains, losses, regressions, bottlenecks, and roadblocks in `ledger.md` and run a read-only deep-tier `analyst` reassessment to validate `0.0.7` priorities before `U4`.

### `U4`: `0.0.7` Tier 2 mathematical and compute canon

**`0`-touch runtime protection (`S56`):** `U4` must touch `0` lines in `src/core/WGSLBatch.ts`, `src/core/WGSLSlab.ts`, `src/core/WGSLStatement.ts`, and `src/core/WGSLSession.ts` so `0.0.6` CPU benchmark headroom (`1`-field `1.1146x`, `8`-field `479.50 ns` / `1.3846x`) stays intact. All Tier 2 edits stay strictly in `src/core/{types,constants,validators,helpers,factories,index}.ts`, `guides/wgsl.md`, and `tests/`.

**Binding `U4` invariants (`I1`–`I6`, distilled from `R1`–`R5` and `P-Math-1`):**

- **`I1` (No `-ing` nouns):** sweep every `U4` Checkpoint A interface, option key, result field, and WGSL `struct` member against `names.md` before ratification; use bare nouns (`count`, `total`, `offset`, `bin`, `rank`, `head`, `kept`), never `-ing` nouns.
- **`I2` (Exact IEEE bounds, no `Math.fround`):** validate finite format cutoffs against exact IEEE binary constants (`3.4028234663852886e38` for `f32`, `65504` for `f16`, `448` for `E4M3`, `57344` for `E5M2`) and reject integer `-0` (`!Object.is(value, -0)`) in factories and TypeScript twins (`WGSL_FP8`, `WGSL_DOUBLE`, `WGSL_SPECIAL`, `WGSL_MATRIX`).
- **`I3` (Extension closure and `linear: true`):** every variant declaring `languages: ['subgroup_id']` or `subgroup` bounds must declare `extensions: ['subgroups']`; every positional subgroup variant (`subgroupBallot`, `subgroupExclusiveAdd`, `subgroupShuffle*`) must set `linear: true` and pair with a 2D-safe `subgroup_id`-remapped or shared-memory path proved on `[16, 16, 1]` (`createWGSLCompact`, `createWGSLPartition`, `createWGSLRadixRank`, `createWGSLSegmentedScan`, `createWGSLSegmentedReduce`, `createWGSLHistogram`).
- **`I4` (Runtime `±Infinity` neutral carry and `reordered` gate):** mid-workgroup segment resets in `f32` `max`/`min` collectives must seed runtime `bitcast<f32>(0xff800000u | (local & 0u))` / `bitcast<f32>(0x7f800000u | (local & 0u))` across Base, 1D, and 2D paths (proved on all-`±Infinity` segments on Dawn), and `f32` `sum`/`mul` subgroup variants stay gated behind `reordered: true` (`createWGSLSegmentedScan`, `createWGSLSegmentedReduce`).
- **`I5` (`activeSg = min(sgSize, W)` and ballot masking):** clamp every subgroup lane index, spine write (`sgLane == activeSg - 1u`), shuffle bound (`delta < activeSg`), and `subgroupBallot` popcount mask to `activeSg = min(dispatch.subgroup_size, ${workgroup}u)` so `subgroup_size = 128` on `workgroup = 64` never reads or counts inactive lanes (`createWGSLCompact`, `createWGSLPartition`, `createWGSLRadixRank`, `createWGSLSegmentedScan`, `createWGSLSegmentedReduce`).
- **`I6` (`no fma()` and Dawn ULP edge sweeps):** emit `0` `fma()` calls (`S50`); link `WGSL_EFT` and `WGSL_MATH` through `uses` rather than copying bodies; prove ULP bounds alongside `±0.0`, subnormals, `±Infinity`, and `NaN` on hardware Dawn, apply `{verb}{Noun}` conventions (`compute*`/`sample*`/`narrow*`/`widen*`), and document domain boundaries in the single final `Document` pass (`WGSL_DOUBLE`, `WGSL_SPECIAL`, `WGSL_COMPLEX`, `WGSL_QUATERNION`, `WGSL_DUAL`, `WGSL_MATRIX`, `WGSL_MORTON`, `WGSL_FP8`, `WGSL_QUASI`).

**Execution steps:**

1. Stop at **Checkpoint A** for Tier 2 contracts (`src/core/types.ts`, schema tuples in `src/core/constants.ts`, `scaffold surface` `0` collisions, `I1`–`I6` sweep, non-author ratification).
2. Implement Tier 2 domain-neutral compute factories (`createWGSLCompact`, `createWGSLPartition`, `createWGSLHistogram`, `createWGSLSegmentedScan`, `createWGSLSegmentedReduce`, `createWGSLRadixRank`, `createWGSLPermute`) and mathematical fragments (`WGSL_SPECIAL`, `WGSL_COMPLEX` with radix-2 butterfly, `WGSL_QUATERNION`, `WGSL_DUAL`, `WGSL_MATRIX` `invert2/3/4` and `cholesky3`, `WGSL_MORTON`, `WGSL_DOUBLE`, `WGSL_FP8`, `WGSL_QUASI`) using finalized `{verb}{Noun}` names, TypeScript twins, and Dawn ULP/known-answer proofs.
3. Run one single final `Document` pass, full `prepublishOnly` plus hardware Dawn (`0` `subgroups`/`f16` skips) and `test:bench` gates, and one blind dual `orkestrel-falsify` round; record all outcomes in `ledger.md` and complete the mandatory `post-U4` read-only deep-tier `analyst` reassessment.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | Any moved sealed digest or backward loss divergence in `U3` stops the unit (`tenets.md`) | None; the change is wrong |
| Names and types | `scaffold surface` reports a collision or Checkpoint A refuses the contract | A rename or contract adjustment ratified before implementation |
| Host speed | Solo `test:bench` exceeds `1.15x` on `1`-field (static raw loop), exceeds `1.15x` fair schema raw loop or `1.40x` / `500 ns` static raw loop on `8`-field, or calibration falls outside `[0.95, 1.05]` (`S55`) | Revert the added check and run one hot-path repair round before continuing |
| `U4` runtime protection | Any edit touches `WGSLBatch.ts`, `WGSLSlab.ts`, `WGSLStatement.ts`, or `WGSLSession.ts` during `U4` (`S56`) | A verified runtime defect ruling before reopening a runtime file |
| Hardware Dawn coverage | `service:dawn` skips `subgroups` or `shader-f16` on a hardware-capable host (`S54`) | Fix `tests/setupServices.ts` adapter selection before accepting the unit |
| Phase-boundary gate | Any phase (`U3`, `U4`) ends without recorded evidence and read-only deep-tier `analyst` reassessment | Record the evidence in `ledger.md` and complete the `analyst` reassessment before opening the next phase |

## Track B deferrals

No hours are committed. Each row reopens when its trigger reads true on a recorded run or a named consumer.

| Item | Trigger | Owner |
| --- | --- | --- |
| Vectors, fixed arrays, nested structs, and `storage`-space `WGSLStruct` layouts | A consumer program declares at least 1 non-scalar uniform member | `@orkestrel/wgsl` |
| Slab growth with a buffer epoch and deferred destroy | Slab flushes take at least `5%` of `batch.submit` wall time on a migrated step | `@orkestrel/wgsl` |
| Owned-device factory (adapter and device request) | Two fleet consumers carry the same device-request helper, and the user approves a host face | `@orkestrel/wgsl` |
| Third-axis `place` | A plan dispatches more than `65,535 * 65,535` workgroups | `@orkestrel/wgsl` |
| Programs without a uniform | At least 1 consumer program declares `0` uniform fields | `@orkestrel/wgsl` |
| Static workgroup-storage limit check across linked fragments | A Dawn workgroup-storage validation lacks a descriptive cause message | `@orkestrel/wgsl` |
| Ring suballocation across concurrent batches on one session | A consumer measures concurrent open batches on one session as a bottleneck | `@orkestrel/wgsl` |
| Indirect dispatch (`encode(binding, values, indirect: WGSLSlice)`) | `@orkestrel/infer` Track B `(3b)` GPU-resident speculative verify opens | `@orkestrel/infer` / `@orkestrel/wgsl` |
| `chromium-experimental-subgroup-matrix` | Unflagged W3C WebGPU support on Dawn D3D12 and Metal, and post-`8c` GEMM share exceeds `45%` | `@orkestrel/infer` / `@orkestrel/wgsl` |
| `WGSLEntry.subgroup` (`enable subgroup_size_control;` and `@subgroup_size(N)`) | An adapter with variable subgroup size (`subgroupMinSize < subgroupMaxSize`) needs pinning (`P-Link-1` confirmed Dawn support) | `@orkestrel/wgsl` |
| Pointer-taking CAS float atomics (`atomicAddF32`, `atomicAddF16x2`) | A consumer measures a scatter-add bottleneck and the user amends `guides/wgsl.md` value-only parameter convention (`D3`) | `@orkestrel/wgsl` |
| Subgroup `WHT_32` butterfly | `@orkestrel/infer` item `#35` opens | `@orkestrel/infer` / `@orkestrel/wgsl` |
| Shared-tile triangular solve (`TRSV`) | `wySolve` reaches at least `5%` of `GraphicsBackward` GPU time | `@orkestrel/infer` / `@orkestrel/wgsl` |
| `OnlineCov`, `Dot2`, Klein sum, `eigenSymmetricMat3`, safe `asinh`/`acosh` | A fleet consumer requests the routine, or a Dawn probe records driver overflow on `asinh`/`acosh` | `@orkestrel/wgsl` |
| Variant-level fragment `uses` | A fallback helper fails to compile without a variant's extension | `@orkestrel/wgsl` |

## State

- **2026-12-03 (`a3855da`..`9dc6439`):** Deep round reconciled (`research/`), `M0` (`2510e36`, `9dc6439`: `service:dawn` harness and 6 Dawn probes green), and `M1` (`67b48d2`: types, constants, linker, slab writer, guides, Node and distribution tests green) closed.
- **2026-12-04 (`95cde74`..`58bfd6d`):** Closed `M2` (`95cde74`), `@orkestrel/wgsl@0.0.1` live on npm (`3200702`), `M3` (`@orkestrel/infer` `5c6a0bc` and `70d57b7`), fleet `0.0.2` (`266d440`), `M4-probes` and `@orkestrel/wgsl@0.0.3` live on npm (`09f1206`), local `@orkestrel/wgsl@0.0.4` (`b886c46`, blind dual audit approved) with `@orkestrel/infer` Phase `0b` (`39823ba`), and local `@orkestrel/wgsl@0.0.5` (`58bfd6d`: `WGSLBatch.flush()`, overlapped `mapAsync`, `Dispatch.subgroup_size`, and 4-way subgroup folds).
- **2026-12-05 (`wgsl-canon-stage1`, `wgsl-canon-design`, user approval `D1`–`D4`):** Completed Stage 1 four-dossier absorption and audit plus Stage 2 blind two-lane deep design round over `58bfd6d`; user approved `D1`–`D4` and standing directives for Checkpoint A type centralization and mandatory phase-boundary closed-loop evidence reassessment.
- **2026-12-05 (`U0` and `post-U0` reassessment closed):** Completed all `U0` hardware Dawn micro-probes (`P-Link-1`, `P-Prim-1`, `P-Prim-2` `PM1`–`PM10`, `P-Math-1`) with negative controls and `[0.95, 1.05]` calibration, proving 2D quad-swizzling (`4,096/4,096`), `0`-ULP exact butterfly (`2.06x` / `4.10x` `8×32`), `8 B` `WGSL_JOIN` (`3.88x`) and `Broadcast` (`1.26x–1.34x`), `512/512` Dekker `4097.0` exactness across hardware and software Dawn (while `fma` collapsed `508/512` on software Dawn), and `0` steady `createBuffer` under `bestfit_keep8`; completed `post-U0` read-only deep-tier `analyst` reassessment locking `S54`, `S55`, and `5` disproved `U0` `KILL` entries.
- **2026-12-05 (`U1`, `U2`, `R1`–`R5` closure `VERDICT: PASS`, and `post-U2` reassessment closed):** `U1` Checkpoint A ratified (`VERDICT: RATIFY`, module-scope-only `isWGSLIdentifier` binding condition); `U2a`/`U2b` implementation and single final `Document` pass (`0.0.6`) completed; blind dual `orkestrel-falsify` surfaced `R1`–`R5`, which closed red-then-green with `5/5` independent `mutate.js` kills (byte-identical `git diff` SHA-256 `75664473...`) and all `16` tree-wide gates green (`format:check` `95`, `lint:check` `0/0`, `check` `0`, `build` `221.13 kB` ESM / `232.23 kB` CJS, `test:src` `488/488`, `test:policy` `200/200`, `test:config` `682/697`, `test:setup` `121/121`, `test:guides` `30/30`, `test:distribution -- --mode release` `13/13`, `census.js` `0`, `scaffold surface` `0` collisions, hardware `service:dawn` `74/74` `0` skips, solo `test:bench` `3/3` calibration `1.0003`: `1`-field `379.40 ns` `1.1146x`, `8`-field `479.50 ns` schema `0.9348x` / static `1.3846x`); independent closure check returned `VERDICT: PASS` (4-line `R3`/`R4` TSDoc/guide parity sync dispatched); `post-U2` read-only deep-tier `analyst` reassessment closed locking `I1`–`I6` invariants, `0`-touch runtime protection on `U4`, and two-stage `U3.1`/`U3.2` adoption (`S56`).
- **Next action:** Await user go-ahead to commit `@orkestrel/wgsl@0.0.6` locally on `main` (unpushed under `D4`) after the 4-line TSDoc/guide parity sync completes, then execute `U3` (`@orkestrel/infer` `U3.1` -> `U3.2` adoption and `post-U3` reassessment) and `U4` (`0.0.7` Tier 2 canon under `I1`–`I6` and `post-U4` reassessment).
