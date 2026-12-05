# `@orkestrel/wgsl` plan (`0.0.3` and `M4`)

## Goal

Ship `@orkestrel/wgsl@0.0.3` adding `WGSLBatch.copy`, `WGSLBatch.clear`, and `resolveOptions` adoption on `WGSLSession` under `@orkestrel/contract@^0.0.29` (plus any gap confirmed by the pre-`M4` counting probes), and complete `M4` by migrating `GraphicsForward` and `GraphicsBackward` in `@orkestrel/infer` onto `@orkestrel/wgsl@^0.0.3`, deleting legacy shader, uniform, bind-cache, and batch plumbing, and retiring `@orkestrel/infer` `ROADMAP.md` item 12.

## Exit criterion

The campaign closes when every condition in the following list holds:

- `@orkestrel/wgsl@0.0.3` is live on npm with `prepublishOnly` and `service:dawn` green.
- `@orkestrel/infer`'s `GraphicsForward` and `GraphicsBackward` run through `@orkestrel/wgsl@^0.0.3` with every sealed digest unmoved and backward losses bit-equal to `@orkestrel/infer@0.0.5`.
- `PassBindCache`, `BackwardPassBatch`, `compilePassShader`, `resolvePassShader`, `buildPassUniforms`, `createPassPipeline`, `encodePass`, uniform-packing `readFloatBits` call sites (keeping `readFloatBits` itself for non-uniform callers), and legacy WGSL template constants have `0` call sites in `@orkestrel/infer` `src/`.
- `@orkestrel/infer` `ROADMAP.md` item 12 is retired on the user's word, `research/fable-design.md` and `research/carbon-design.md` are retired, and one bounded `orkestrel-debrief` round closes.

## Repositories

- **`@orkestrel/wgsl`:** `https://github.com/orkestrel/wgsl.git`
- **`@orkestrel/infer`:** `https://github.com/orkestrel/infer.git`
- **`@orkestrel/train`:** `https://github.com/orkestrel/train.git`
- **`@orkestrel/contract`:** `https://github.com/orkestrel/contract.git`
- **`@orkestrel/scaffold`:** `https://github.com/orkestrel/scaffold.git`

## Governing skills

- `orkestrel-scout` governs discovery before briefs.
- `orkestrel-harden` governs implementation units, enforcing `Checkpoint A` non-author ratification immediately after `*/types.ts` edits and one single final `Document` pass after implementation converges (zero wording findings during implementation audits).
- `orkestrel-matrix` governs explicit discriminated state unions and Markdown transition matrices.
- `orkestrel-dispatch` and `orkestrel-parallel` govern launch briefs, `sweep.ts`, and serialized solo host lanes.
- `orkestrel-falsify` governs blind audits under the two-engine cap.
- `orkestrel-publish` governs release gates, `steps.ts`, and OTP publication windows.
- `orkestrel-debrief` governs end-of-campaign retention and closure.

## Claims and release bar

- Every sealed digest in `@orkestrel/infer@0.0.5` remains bit-identical (`0`-ULP invariance), and `GraphicsBackward` losses remain bit-equal on the same device and driver.
- Warm steady forward/backward dispatches allocate `0` GPU buffers (`createBuffer`) and `0` bind groups (`createBindGroup`).
- `test:bench` steady dispatch ratio in `@orkestrel/wgsl@0.0.3` holds at most `1.15x` the raw loop median; migrated `M4` step median in `@orkestrel/infer` holds at most `1.02x` the `0.0.5` solo baseline; uniform slab flushes take at most `5%` of `batch.submit` wall time on the migrated backward step.
- `scaffold surface` reports `0` collisions across touched packages, and `prepublishOnly` (`service:dawn` included) exits `0` before OTP publish.

## Sequence

Milestones `M0` through `M3` closed on `2026-12-03` and `2026-12-04` (`3200702` live `@orkestrel/wgsl@0.0.1` on npm; `@orkestrel/infer` `5c6a0bc` and `70d57b7` for `GraphicsEncoder` in `0.0.5`). Remaining work proceeds in order:

| Milestone | Holds | Hours | Checkpoint A | Riskiest part |
| --- | --- | --- | --- | --- |
| `M4-probes` | Three read-only pre-`M4` counting checks in `@orkestrel/infer` | `0.5–1.0` | No | Storage bind-group offset churn on KV/decode |
| `0.0.3` | `WGSLBatch.copy`, `WGSLBatch.clear`, `WGSLSession` `resolveOptions`, matrix update, Dawn suite, bench, publish | `3.5–5.0` | Yes | Mid-pass copy/clear barrier and pass coalescing parity |
| `M4` | `M4a`–`M4d` migration of `GraphicsForward` and `GraphicsBackward` plus legacy deletion | `11.0–15.0` | Yes | `GraphicsBackward` gradient parity (`5,730+` lines plus MoE) and multi-window readback overhead |
| Total | | `15.0–21.0` | | |

## `M4-probes`: counting checks before `0.0.3`

Tasks (read-only probes executed in `@orkestrel/infer` scratch with no `src/` edits):

1. Count storage `createBindGroup` allocations across decoded tokens and across one full training step to test whether dynamic storage offsets trigger Track B promotion into `0.0.3`.
2. Count total dispatches per `GraphicsBackward` training step against `WGSLSessionOptions.uniform.size` (`4 MiB` matching `BACKWARD_LIMITS.uniformCapacity * alignment`).
3. Render one ported multiply program family in Node with both `f16` and `subgroups` device features active on separate fragments to verify signature parity before touching `M4a`.

Exit gate: all 3 counts are recorded in `ledger.md` and confirm either `copy` + `clear` alone suffice for `0.0.3` or open the matching Track B row.

## `0.0.3`: batch copy, clear, `resolveOptions`, and `Dispatch` split

Tasks:

1. Draft `WGSLSlice` (`{ readonly buffer: GPUBuffer; readonly offset?: number }`), `WGSLBatchInterface.copy(source, destination, size)`, and `WGSLBatchInterface.clear(buffer, offset?, size?)` in `src/core/types.ts` (re-exported via `src/core/index.ts`), verify `WGSLSessionOptions` compatibility with `resolveOptions` and `optionFaultToError` (`@orkestrel/contract@^0.0.29`), confirm `scaffold surface` (`0` collisions) and `census.js`, and stop at **Checkpoint A** for non-author Opus ratification.
2. Implement `copy` and `clear` in `WGSLBatch` (`src/core/WGSLBatch.ts`)—closing any active compute pass cleanly before issuing `copyBufferToBuffer` or `clearBuffer` and coalescing consecutive compute dispatches afterward, with validation matching `WGSL_USAGE` (`source`/`destination`), distinct buffers on `copy` (`source.buffer !== destination.buffer`), and aligned bounds (`ARGUMENT`/`VALIDATION`/`DESTROYED`)—and adopt `resolveOptions` + `optionFaultToError` in `WGSLSession` (`src/core/WGSLSession.ts`).
3. Update `renderWGSLProgram` (`src/core/helpers.ts`) to emit separate `struct Dispatch` (`workgroup_id`, `num_workgroups`) alongside `struct Invocation` (`local_invocation_index`, plus `subgroup_*` under `enable subgroups;`) and `fn main(invocation: Invocation, dispatch: Dispatch)`, and rename the six bare WGSL identifiers in `src/core/constants.ts` to `readPlace(dispatch: Dispatch)`, `sumPartials`, `peakPartials`, `widenHalf`, `sumShared`, and `peakShared` (`S39`) while keeping every `WGSL_*` TypeScript export unchanged.
4. Update `tests/fixtures/matrices/session.md` and `tests/src/core/integration.test.ts` with legal and refused `copy` and `clear` transitions across `open`, `batched`, `failed`, and `destroyed` states (`orkestrel-matrix`).
5. Add unit and Dawn real-device cases in `tests/services/dawn/` (including `readPlace(dispatch)` inside uniform control flow before `workgroupBarrier()`, `ptr<workgroup, f32>` inside `main` without shadowing, and multi-slice `copy` into staging before `read`), verify `test:bench` calibration (`[0.95, 1.05]`) and ratio (`<= 1.15x`) inside `lane.ts --solo`, run one single final `Document` pass across `guides/wgsl.md` (adding `## Conventions`), `README.md`, and TSDoc, read live npm versions for `@orkestrel/*` dependencies and `devDependencies` (including `@orkestrel/scaffold` after `guides/wgsl.md` is vendored), run blind dual audit, and publish `@orkestrel/wgsl@0.0.3` with user OTP.

Exit gates:

- `prepublishOnly` (including `service:dawn`), `test:guides`, `test:policy`, `test:config`, `test:distribution`, and `scaffold surface` (`0` collisions) pass.
- Multi-slice copy into a staging readout buffer followed by one `batch.read()` and `readPlace(dispatch)` before `workgroupBarrier()` pass without validation errors in Chromium Dawn.

## `M4`: `GraphicsForward` and `GraphicsBackward`

Execute in four sub-units (`M4a` -> `M4b` -> `M4c` -> `M4d`), owning **one `WGSLSession` per class** (`GraphicsForward` and `GraphicsBackward` each hold their own session over the borrowed `GPUDevice` so concurrent forward and backward batches never collide on one session's open-batch slot):

- **`M4a` types (Checkpoint A):** declare `@orkestrel/infer` `WGSLFragment` / `WGSLProgram` / `WGSLStruct` contracts for all kernel families (`PASS_FRAGMENTS`, `PASS_READERS`, `MULTIPLY_PARTS`, `MULTIPLY_SOURCES`, `TRANSPOSE_PARTS`, `TRANSPOSE_SOURCES`, `EMBED_PART`, `EMBED_SOURCES`, `EXPERT_PARTS`, `EXPERT_SOURCES`, `PASS_SOURCES`, `BACKWARD_PASS_SOURCES`, plus `lossStrip`), rule whether any internal lifecycle state stays in `@orkestrel/infer` (if so, add a test-only state matrix under `tests/fixtures/matrices/`), list removed exports (`PassBindCache`, `BackwardPassBatch`), pass `scaffold surface` (`0` collisions) and `npm run check`, and obtain non-author ratification before editing forwards/backwards.
- **`M4b` `GraphicsForward`:** migrate `GraphicsForward` (`src/core/forwards/GraphicsForward.ts`) onto its `WGSLSession`, replace `resolvePassShader` dynamic entry selection with named `WGSLStatement` instances chosen at plan time, replace `#customPipeline` / `#dispatchCustom` in `score()` with two `lossStrip` statements, use `batch.copy` + `batch.clear` (and single-readout coalesced copy + one `batch.read()` if multi-slice readbacks add `mapAsync` overhead), keep `FORWARD_CHUNK = 320` TDR chunk boundaries, bump `GraphicsEncoder` vision shaders onto `@orkestrel/wgsl@^0.0.3` (`readPlace(dispatch)`, `sumPartials`, `peakPartials`), and verify every sealed digest (`0` ULP).
- **`M4c` `GraphicsBackward`:** migrate `GraphicsBackward` (`src/core/backwards/GraphicsBackward.ts`) onto its `WGSLSession` with `{ uniform: { size: BACKWARD_LIMITS.uniformCapacity * alignment } }`, replace `#copyEntryToWork`, `#copyWorkToEntry`, `#copyDResToWork`, `#copyWorkToDRes`, `#copyWorkToBounds`, `#copyBoundsToWork`, `#zeroWorkRange`, `#clearGrad`, token copies, and fault copies with `batch.copy` / `batch.clear`, measure slab flush share (`<= 5%`), and verify bit-equal losses and `<= 1.02x` solo step median.
- **`M4d` deletion and final `Document` pass:** delete `PassBindCache`, `BackwardPassBatch` (and their exports/factories/tests upon user confirmation), `compilePassShader`, `resolvePassShader`, `buildPassUniforms`, `createPassPipeline`, `encodePass`, legacy raw WGSL template constants, and uniform-packing `readFloatBits` call sites (keeping `readFloatBits` itself for non-uniform callers); update `guides/infer.md` and `ROADMAP.md` (retiring item 12); run one single final `Document` pass, blind falsify round, `@orkestrel/train` regression suite, and publish the next `@orkestrel/infer` release.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | Any moved sealed digest or backward loss divergence in `M4` stops the unit | None; the change is wrong |
| Counting probes | Probe reveals dynamic storage bind-group churn or multi-extension overlap | Rule Track B promotion into `0.0.3` before `M4a` |
| Names | `scaffold surface` reports a collision | A rename before landing |
| Speed | `0.0.3` bench exceeds `1.15x`, `M4` step median exceeds `1.02x`, or slab flushes exceed `5%` of `batch.submit` wall time | One repair round, then Track B slab growth or coalesced readout ruling |
| Public surface | Any consumer package outside `@orkestrel/infer` references `PassBindCache` or `BackwardPassBatch` | Keep deprecation re-export shim until consumer migrates |

## Track B deferrals

No hours are committed. Each row reopens when its trigger reads true on a recorded run or a named consumer.

| Item | Trigger | Owner |
| --- | --- | --- |
| Vectors, fixed arrays, nested structs, and `storage`-space structs | A consumer program declares at least 1 non-scalar uniform member | `@orkestrel/wgsl` |
| Slab growth with a buffer epoch and deferred destroy | Slab flushes take at least 5% of `batch.submit` wall time on the migrated `GraphicsBackward` step | `@orkestrel/wgsl` |
| Owned-device factory (adapter and device request) | Two fleet consumers carry the same device-request helper, and the user approves a host face | `@orkestrel/wgsl` |
| `packed` variant (`packed_4x8_integer_dot_product`) | `@orkestrel/infer` `#39` reads `Q8_0 >= 1.20x` or `Q4_K >= 1.35x`, and a borrowed device exposes WGSL language features without `navigator.gpu` | `@orkestrel/wgsl` / `@orkestrel/infer` |
| Timestamp profiling | A consumer's profile needs at least 1 per-pass GPU timing on a migrated class | `@orkestrel/wgsl` |
| Third-axis `place` | A plan dispatches more than `65,535 * 65,535` workgroups | `@orkestrel/wgsl` |
| `min` reduction and 128- or 256-invocation reductions | At least 1 consumer program requests a shared multi-size reduction primitive | `@orkestrel/wgsl` |
| `f16` and `bf16` pack fragments with TypeScript twins | At least 1 consumer fragment requires pack helpers across packages | `@orkestrel/wgsl` |
| Neutral byte reader over `array<u32>` | At least 2 consumer packages carry the same reader | `@orkestrel/wgsl` |
| Dynamic storage offsets | `M4-probes` or a steady step reads more than `0` storage bind-group creations | `@orkestrel/wgsl` |
| Programs without a uniform | At least 1 consumer program declares `0` uniform fields | `@orkestrel/wgsl` |
| Static workgroup-storage limit check | A Dawn workgroup-storage validation lacks a descriptive cause message | `@orkestrel/wgsl` |
| Fragments with two extension variants | At least 1 consumer fragment needs both an `f16` and a `subgroups` variant simultaneously | `@orkestrel/wgsl` |
| Ring suballocation across concurrent batches on one session | A consumer measures concurrent open batches on one session as a bottleneck | `@orkestrel/wgsl` |
| Indirect dispatch (`dispatchWorkgroupsIndirect`) | `@orkestrel/infer` Track B `(3b)` GPU-resident speculative verify opens | `@orkestrel/infer` / `@orkestrel/wgsl` |
| `chromium-experimental-subgroup-matrix` | Unflagged W3C WebGPU support on Dawn D3D12 and Metal, and post-`8c` GEMM share over 45% | `@orkestrel/infer` / `@orkestrel/wgsl` |

## Follow-on milestones (`0.0.4` and `0.0.5`)

Approved on `2026-12-04` (`wgsl-library-2026-12-04`) to follow `M4`. `@orkestrel/wgsl@0.0.3` (`09f1206`) is live on npm. Per the `2026-12-04` user local-tarball ruling, `0.0.4` consolidates Tier 1, B1 tracer, and B2 Tier 2 compute canon locally (consumed by `@orkestrel/infer` using `swap.ts --pin` tarballs without waiting on npm publication), and `0.0.5` carries the domain-neutral performance primitives from the `2026-12-04` realignment round:

- **`0.0.4` (`Tier 1 + B1 tracer + B2 Tier 2`, ready in tree):** Tier 1 domain-neutral library (`WGSL_BYTES`, `WGSL_BFLOAT`, `WGSL_FLOAT`, `WGSL_MATH`, `WGSL_JOIN`, `WGSL_ROW`, `workgroup` size guard, TypeScript twins), fragment extraction and error attribution (`renderWGSLFragment`, `collectWGSLSections`, `COMPILE` fragment attribution), borrowed-`GPUDevice` bottleneck tracer (`'off' | 'pass' | 'statement'` with GPU timestamps and flush/switch/copy/read telemetry), and Tier 2 general compute canon (`createWGSLReduce` `64`/`128`/`256`, `createWGSLArgReduce`, `createWGSLScan`, `createWGSLBroadcast`, `createWGSLBitonic`, `WGSL_WELFORD`, `WGSL_COMPENSATED`, `WGSL_HASH`, `WGSL_TILE`, `createWGSLTranspose`), pinned to `@orkestrel/scaffold@^0.0.156` (`guides/wgsl.md` vendored).
- **`0.0.5` (`3.5–5.0 h`, Checkpoint A):** Domain-neutral WebGPU submission and reduction primitives from the `2026-12-04` performance realignment: add `WGSLBatch.flush()` to submit intermediate TDR chunks inside one batch (single settlement), start `staging.mapAsync` in parallel with `#drain()` inside `WGSLBatch.#finish()`, move uniform `@builtin(subgroup_size)` from `Invocation` to `Dispatch` (per Tint `subgroup_uniformity` `P1`), and use 4-accumulator folds in `WGSL_SUM`, `WGSL_PEAK`, `WGSL_JOIN`, and `createWGSLReduce(..., { reordered: true })` (Dawn `P2` confirmed `requires packed_4x8_integer_dot_product` is unnecessary).

## State

- **2026-12-03 (`a3855da`..`9dc6439`):** Deep round reconciled (`research/`), `M0` (`2510e36`, `9dc6439`: `service:dawn` harness and 6 Dawn probes green) and `M1` (`67b48d2`: types, constants, linker, slab writer, guides, Node and distribution tests green) closed.
- **2026-12-04 (`95cde74`..`c18ada8`):** `M2` (`95cde74`), `@orkestrel/wgsl@0.0.1` (`3200702`), `M3` (`@orkestrel/infer` `5c6a0bc`/`70d57b7`), fleet `0.0.2` (`266d440`), and realigned records (`c18ada8`) closed.
- **2026-12-04 (`M4-probes` & `wgsl-library-2026-12-04`):** Probes 1–3 in `@orkestrel/infer` confirmed `buildRotatePass` as the sole steady decode storage bind-group churn (eliminated in `M4b` without dynamic storage offsets) and confirmed `45` copies + `33` clears + `643` dispatches (`164,608 B`) on backward. Probes 4/4b solved Tint's `struct Invocation` uniformity taint (`caseG_workgroupStruct` compiled cleanly).
- **2026-12-04 (`0.0.3` verification & dual audit -> `09f1206`):** Checkpoint A ratified, implementation and single final `Document` pass completed, solo `test:bench` read `351.10 ns`/dispatch (`1.1440x` ratio, `1.0064` calibration, `2/2` passed), blind dual audit approved (`0` blocking / `0` above-bar), and `@orkestrel/wgsl@0.0.3` published live on npm.
- **2026-12-04 (`0.0.4` Tier 1 + B1 tracer + B2 compute canon + `scaffold@^0.0.156` -> `b886c46`):** Closed `@orkestrel/wgsl@0.0.4` locally (`b886c46`, no push/publish) with dual `VERDICT: APPROVE` (`Opus 5.5` + `Neon`), and closed `@orkestrel/infer` Phase `0b` (`39823ba`: `M4`, `#21`, `#15`, `scaffold@^0.0.156`) consumed against local `0.0.4` tarballs (`swap.js --pin`).
- **2026-12-04 (`0.0.5` Perf Wave 1 foundation — local release candidate):** Added `WGSLBatch.flush()`, overlapped `staging.mapAsync` with `#drain()` in `WGSLBatch.#finish()`, moved uniform `subgroup_size` onto `Dispatch`, added 4-accumulator `subgroups` folds in `WGSL_SUM`/`WGSL_PEAK`/`WGSL_JOIN`/`createWGSLReduce`, and verified all unit, matrix (`55` rows), distribution, bench (`test:bench`), and real Chromium Dawn (`test:service:dawn`) gates locally without npm publish or git push.
- **Next action:** Complete `@orkestrel/wgsl@0.0.5` dual blind audit + local commit, pin `wgsl@0.0.5` tarball into `infer` (`swap.js --pin`), and execute `@orkestrel/infer` Phase `1c` Perf Wave 1 (`A1`–`A5` + `#41`).
