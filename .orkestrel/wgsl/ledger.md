# Ledger

## Entries

| Date | Unit | Role | Carrier |
| --- | --- | --- | --- |
| 2026-12-03 | `wgsl-fable`: blind subjective deep round, read-only; 9 brief-changing findings (`F1`–`F9`), 6 seam rulings, 5 user decisions | `planner` (Claude Fable 5.2) | `research/fable-design.md` |
| 2026-12-03 | `wgsl-carbon`: blind objective deep round, read-only; 4 build traps, WGSL layout edge cases, Dawn failure modes, 2 user decisions | `analyst` (Gemini 4 Carbon) | `research/carbon-design.md` |
| 2026-12-03 | User approved all 5 pre-`M0` decisions: Dawn `devDependencies` (`service:dawn`), retiring `@orkestrel/infer` `ROADMAP.md` item 12 to `@orkestrel/wgsl`, `(3e)` `KILL` clarification, `DESTROYED`/`ABORT` error codes, and `swap.ts --pin` rehearsal before `0.0.1` publish | `user` | `ledger.md` |
| 2026-12-03 | `wgsl-plan-author`: reconciled both lanes into `tenets.md`, this ledger, `plan.md`, and `research/architecture.md`, and archived both lane reports under `research/` | `opus` (Claude Opus 5.5) | `a3855da` |
| 2026-12-03 | `wgsl-m0-probes`: ran all 6 Dawn WebGPU probes `(a)`–`(f)` on Playwright headless Chromium (`service:dawn`, `12` passed / `1` skipped for `subgroups`, `adapter`: `intel gen-9`, `1.76 s`) | `opus` (Claude Opus 5.5) | `2510e36`, `9dc6439` |
| 2026-12-03 | `wgsl-m1`: declarations (`constants`, `types`, `errors`, `validators`, `helpers`, `factories`, `WGSLSlab`, `index`), `guides/wgsl.md`, Node and distribution suites (`format`/`lint:check`/`check`/`build`/`surface` green) | `opus` (Claude Opus 5.5) | `108cf7f`, `67b48d2` |
| 2026-12-03 | `wgsl-m1-audit`: audited `M1`; ruled `D3` adding `num_workgroups` to the entry input struct so `WGSL_PLACE` matches `readPlace`, and `D6` asserting `constants.ts` W3C bit values in `tests/src/core/index.test.ts` | `reviewer` (Claude Opus 5.5) | `67b48d2` |
| 2026-12-04 | `wgsl-m2`: `WGSLStatement`, `WGSLBatch`, `WGSLSession`, `createWGSLSession`, `WGSL_PLACE`/`WGSL_SUM`/`WGSL_PEAK`/`WGSL_HALF`, 43-row `session.md` matrix with `integration.test.ts`, `service:dawn` (26 passed / 3 `subgroups` skips), solo `test:bench` (`350.20 ns`/dispatch vs `307.20 ns` raw, `1.14x` ratio, `1.005` calibration, `2/2` passed) | `opus` (Claude Opus 5.5) | `95cde74` |
| 2026-12-04 | `wgsl-m2-audit`: blind audit on `M2` (`0` code defects, `MF1`/`MF2` closed) | `reviewer` (Claude Opus 5.5) | `95cde74` |
| 2026-12-04 | User approved `@orkestrel/wgsl@0.0.1` OTP publication; `prepublishOnly` green, online `scaffold audit` `0/76` drifted after `@orkestrel/test@^0.0.54` bump, published `served: true` on npm | `user` | `3200702` |
| 2026-12-04 | `wgsl-m3`: rehearsed `GraphicsEncoder` in `@orkestrel/infer` on tarball swap, restored `"@orkestrel/wgsl": "^0.0.1"`, merged onto `@orkestrel/infer` `main` (`5c6a0bc`), shipped in `@orkestrel/infer@0.0.5` (`70d57b7`) with `0` ULP `ImageEmbedding` invariance | `builder` (Claude Sonnet 5.5); `reviewer` (Claude Opus 5.5) | `@orkestrel/infer` `a55f47d`, `5c6a0bc`, `70d57b7` |
| 2026-12-04 | Fleet wave (`0.0.2`): pinned `@orkestrel/contract@^0.0.29` and `@orkestrel/scaffold@^0.0.155` via `scaffold overwrite` (`release-0.0.2` green) | `builder` (Claude Sonnet 5.5) | `4ee31e1..266d440` |
| 2026-12-04 | `realign-2026-12-04`: blind two-lane reassessment across `@orkestrel/wgsl`, `@orkestrel/infer`, `@orkestrel/train`, and `infer-pwa`; identified `WGSLBatch.copy` and `WGSLBatch.clear` as `0.0.3` blockers for `M4` (beside `WGSLSession` `resolveOptions` adoption), sequenced pre-`M4` probes and post-`M4` `8c-2` promotion, re-priced `M4` to `11.0–15.0 h`, and pruned closed `M0`–`M3` plan rows | `planner` (Claude Fable 5.2); `analyst` (Gemini 4 Carbon) | `plan.md`, `ledger.md`, `tenets.md`, `README.md` |
| 2026-12-04 | User approved `M4` `PassBindCache` and `BackwardPassBatch` removals, `wgsl` record commit/push after `0.0.2` (`266d440`) handoff, and `wgsl-library-2026-12-04` consultation covering general WGSL primitives, individual fragment extraction/testing/bottleneck tracing, and Orkestrel WGSL language conventions | `user` | `ledger.md` |

## Settled decisions

Each row names what each lane proposed and the ruling. "Both" marks agreement.

| # | Seam | Subjective lane | Objective lane | Ruling |
| --- | --- | --- | --- | --- |
| S1 | Package surface | `--src core` only | `--src core` only | Both. Sole runtime dependency `@orkestrel/contract` (`^0.0.28` at `M0` `2510e36`; bumped to `^0.0.29` at `0.0.2` `266d440`) |
| S2 | WebGPU types | `lib.webworker.d.ts`, no `@webgpu/types` | Same, verified in TypeScript 7.0.2 and TypeScript 6.0.3 (`api-extractor`) | Both. Zero `tsconfig.core.json` edits |
| S3 | Usage values | Frozen `WGSL_USAGE` | Frozen `WGSL_USAGE`, `WGSL_MAP`, `WGSL_STAGE` with multi-word members | Objective three constants with one-word members (`WGSL_USAGE`, `WGSL_MAP`, `WGSL_STAGE`), matching `@orkestrel/infer` `PASS_USAGE` |
| S4 | Device ownership | Always borrowed; `createWGSLSession(device, options?)` | `#owned` flag; factory probing `globalThis.navigator.gpu` | Subjective. Core reads no host global (`tenets.md`); owned-device factory moves to Track B (`plan.md` § Track B deferrals) |
| S5 | File layout | Flat kind files plus `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab` class files | Adds `compilers.ts` and `WGSLStruct`, `WGSLFragment`, `WGSLProgram` class files | Subjective. Structs, fragments, and programs are frozen factory records; only stateful entities are classes; linker lives in `helpers.ts` |
| S6 | Entity names | `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab` | `WGSLSession`, `WGSLStatement`, `WGSLBatch` | `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab` |
| S7 | Error shape | Message first, then `{ code, context, cause }` | Branded `Symbol.for('@orkestrel/wgsl.WGSLError')`, `isWGSLError` via `@orkestrel/contract` `INTRINSICS` and `holds` | Both combined: message-first constructor with cross-copy brand |
| S8 | Error codes | `ARGUMENT`, `COMPILE`, `VALIDATION`, `LIMIT`, `HOST`, `DESTROYED` | `COMPILE`, `VALIDATION`, `LIMIT`, `CLOSED`, `HOST`, `ARGUMENT`, `ABORT` | Approved (`2026-12-03`): `ARGUMENT`, `COMPILE`, `VALIDATION`, `LIMIT`, `HOST`, `DESTROYED`, `ABORT` |
| S9 | Struct scope in `M1` | Scalars `u32`, `i32`, `f32` only | Scalars, vectors, fixed arrays, nested structs, `uniform` and `storage` spaces | Subjective for `M1`; vectors, arrays, nested structs, and `storage` space sit in Track B |
| S10 | Layout terms | No `std140` or `std430` | Writes `std140`/`std430` headings alongside WGSL rules | WGSL address-space terms only: `uniform` and `storage` (`research/architecture.md`) |
| S11 | Struct field map | `{ rows: 'u32', epsilon: 'f32' }` in declaration order; no `type` key | Descriptor with `format`, `space`, `count` | Subjective for `M1`; `format` and `count` return with Track B |
| S12 | Fragment variants | One variant per fragment, same signature | `variants?: { subgroups?, f16?, packed? }` with 3-bit mask cache | Subjective: one `{ extension, source }` variant per fragment; two-variant fragments sit in Track B |
| S13 | Builtins across variants | Entry input struct; `subgroups` variant adds lane member | Not addressed | Amended (`wgsl-m1-audit` `D3`): struct carries `local_invocation_index`, `workgroup_id`, and `num_workgroups`, plus `subgroup_invocation_id` and `subgroup_size` under `enable subgroups;` |
| S14 | Programs and entries | One program, one entry point | `entries` map and declared `shared` workgroup bytes | Subjective. Dynamic entry selection becomes named statements chosen at plan time |
| S15 | `enable` directives | Derived from active linked fragments | Hoisted and deduplicated to line 1 | Both. Order follows `WGSL_EXTENSIONS`: `enable f16;` before `enable subgroups;` |
| S16 | DAG walk | Postorder identity dedup from `@orkestrel/contract` | Iterative stack, `WeakSet` dedup, unique-name check, cycle path error | Both combined: iterative postorder, identity dedup, `VALIDATION` refusal on duplicate fragment names or cycles |
| S17 | Uniform delivery | Dynamic uniform offset; one uniform bind group per statement | Flat per-layout bind-group array indexed by offset | Subjective: `hasDynamicOffset: true` on `@group(1) @binding(0)` via 5-argument `setBindGroup` (`M0` probe `(b)` verified `[0, 256]` and unrounded `4`-byte binding) |
| S18 | Slab capacity | Fixed capacity, flush on full | Doubling growth with deferred retired buffer destroy | Subjective for `M1`/`M2`; growth moves to Track B (`plan.md`); `M0` probe `(d)` verified FIFO submit ordering |
| S19 | Slab writer | `WGSLSlab` class; host bytes private | CSP-safe dual `Uint32Array`/`Float32Array` writer | Both combined in `WGSLSlab` |
| S20 | Pipeline table | Statement holds its pipeline | Dual `#ready` + `#pending` map on session | Both combined on `WGSLSession` with pending eviction on non-`COMPILE` faults |
| S21 | Error scopes | Never across an `await` | Synchronous push/create/pop; `await Promise.all([module.getCompilationInfo(), popped])` | Both (`M0` probe `(c)` verified error isolation under concurrent `prepare`) |
| S22 | Command ownership | `encode` and `read` on batch; `statement.execute` one-shot | `encode`, `execute`, `read`, `warmup` on statement | Subjective: `WGSLBatch` owns open pass, slab cursor, and staging reads |
| S23 | `submit` and `execute` | `submit` queues; `execute` awaits completion | Same verbs | Both |
| S24 | Batch cancellation | Not addressed | `batch.abort()` clears bound batch | Objective: `abort()` discards unsubmitted commands, rejects pending reads/execute with `ABORT`, releases slot; `execute(signal?)` maps abort to `ABORT` |
| S25 | Open batch | One open batch, a bound value | `#batch` published before any suspension | Both |
| S26 | Bind cache | `bind` keyed on buffer identity, offset, size | Not addressed | Subjective: per-statement `WeakMap<GPUBuffer, ...>` trie with zero hit allocations |
| S27 | Aliasing guard | Dawn test for aliased writable slots | `bind` refuses range overlap with `read_write` | Objective tightened by `M0` probe `(e)`: refuse any shared `GPUBuffer` across two slots whenever either slot is `read_write` |
| S28 | Binding checks | Not addressed | Slot count, alignment, `size >= 4`, `size % 4 === 0`, bounds, device limit | Objective: `ARGUMENT` for shape faults, `LIMIT` for device limits |
| S29 | Staging reads | `batch.read(buffer, offset, size)` | Lease-safe pool (`mapState === 'unmapped'`, trim to 2) | Both combined: pool-backed `batch.read` returns caller-owned `ArrayBuffer` copy |
| S30 | Pass coalescing | Implied by batch | Single compute pass across consecutive dispatches; skip redundant pipeline/group binds | Objective. Pass ends before copy, clear, or flush |
| S31 | Failure model | Terminal `failed` state on unawaited batch validation failure | Wraps compile faults into `COMPILE` | Both combined plus `device.lost` moving session to `failed` with code `HOST` |
| S32 | Primitives | `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, `WGSL_HALF` (64-invocation) | Generalized reductions and `bf16`/byte helpers | Subjective for `M2`; `WGSL_HALF` adds `exponent == 0x1fu` Inf/NaN guard; extras stay in Track B |
| S33 | Grid | `computeWGSLGrid(total, limit)`, two axes | Three axes | Subjective: two axes, `LIMIT` past `limit * limit` |
| S34 | Feature policy | `extensions` intersected with `device.features` | `readWGSLFeatures(device, strict, requested)` | Subjective; `@orkestrel/infer` retains `strict` policy (`{ f16: false }`) |
| S35 | Timestamps | Deferred | Two-buffer timestamp reads in `M2` | Subjective: Track B (`plan.md`), preserving pass coalescing |
| S36 | Bench bar | Relative to identical-sides calibration | `<= 500 ns` per dispatch | Both: calibration `[0.95, 1.05]` and ratio `<= 1.15x` gate; solo `M2` reading `350.20 ns` vs `307.20 ns` (`1.14x`, `1.005` cal) |
| S37 | Batch `copy` and `clear` | Not in `0.0.1` (`M4` audit uncovered mid-batch copy/clear) | Required by `GraphicsForward` and `GraphicsBackward` | Reconciled (`realign-2026-12-04`): ship `WGSLBatch.copy` (`copyBufferToBuffer`) and `WGSLBatch.clear` (`clearBuffer`) in `@orkestrel/wgsl@0.0.3` (beside `WGSLSession` `resolveOptions`) before `M4` (also enables coalesced multi-slice readback into one readout buffer before one `batch.read()`) |
| S38 | `M4` session ownership | One session per class (`GraphicsForward`, `GraphicsBackward`) | Shared or separate session | Reconciled (`realign-2026-12-04`): one `WGSLSession` per class over borrowed `GPUDevice` so concurrent forward and backward batches never collide on one open-batch slot |

## Permanent `KILL` ledger

Each entry is closed at `0` hours and must not reopen.

| Cut item | Reason |
| --- | --- |
| Abstract-syntax-tree or math-DSL transpiler from TypeScript or JavaScript to WGSL (the `tgpu.fn` style) | Hides IEEE-754 rounding and `fma` ordering, risks `0`-ULP digest drift, and repeats `@orkestrel/infer`'s `(3e)` cut |
| WGSL lexer, parser, or uniformity analyzer in TypeScript | A second parser; Tint and `getCompilationInfo()` decide |
| Runtime `.includes`, `.replace`, `.replaceAll`, or regular-expression source patching | The defect `compilePassShader` carries (`@orkestrel/infer` `src/core/helpers.ts`); fragment variants replace it |
| `new Function` or `eval` writer generation | `infer-pwa` content security policy and Chromium extensions refuse `unsafe-eval` |
| Vite plugin for `.wgsl` imports | Adds a build step outside Node and the browser |
| `@webgpu/types`, `typegpu`, or `webgpu` dependency | `lib.webworker.d.ts` declares every type the package uses |
| `navigator.gpu` or `globalThis.navigator` read in `src/core` | Outside permitted globals (`@orkestrel/scaffold` `.claude/rules/workspace.md`) |

**Clarification: declarations and a linker sit outside the `(3e)` cut.** `@orkestrel/infer`'s cut names an internal phantom-typed WGSL/WASM AST/DSL shader builder. `@orkestrel/wgsl` builds no syntax tree and emits no statement; it declares uniform structs, slots, and entry sizes in TypeScript, links author-written WGSL fragments in postorder, and passes concatenated text to Dawn.
