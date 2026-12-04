# Ledger

## Entries

| Date | Unit | Role | Carrier |
| --- | --- | --- | --- |
| 2026-12-03 | `wgsl-fable`: blind subjective deep round, read-only; 9 findings that change the brief (`F1`–`F9`), 6 seam rulings, 5 decisions owed; session `bcda2edd-8614-43e9-94b6-75af79bb4222`, 772,009 ms, USD 9.0610654 | `planner` (Claude Fable 5.2) | `research/fable-design.md` |
| 2026-12-03 | `wgsl-carbon`: blind objective deep round, read-only, zero files edited; 4 build traps, WGSL layout edge cases, Dawn failure modes, 2 decisions owed; reference `#538` | `reviewer` (Gemini 4 Carbon) | `research/carbon-design.md` |
| 2026-12-03 | `wgsl-plan-author`: reconciled both lanes into `tenets.md`, this ledger, `plan.md`, and `research/architecture.md`, and archived both reports under `research/` with only ignored-path substitutions; verified the infer line counts, the guide claims behind the `scaffold surface` audit, and the infer anchors this ledger cites | `opus` (Claude Opus 5.5) | `README.md`, `tenets.md`, `ledger.md`, `plan.md`, `research/architecture.md`, `research/fable-design.md`, `research/carbon-design.md` |
| 2026-12-03 | `wgsl-m0-probes`: ran all 6 Dawn WebGPU probes `(a)`–`(f)` on Playwright headless Chromium (`service:dawn`, `12` passed / `1` skipped for `subgroups`, `adapter`: `intel gen-9`, `1.76 s`) | `opus` (Claude Opus 5.5) | `tests/setupServices.ts`, `tests/setupServices.test.ts`, `tests/services/dawn/probes.test.ts`, `ledger.md` |
| 2026-12-03 | `wgsl-m1`: declarations (`constants`, `types`, `errors`, `validators`, `helpers`, `factories`, `WGSLSlab`, `index`), `guides/wgsl.md`, Node & distribution suites (`format`/`lint:check`/`check`/`build`/`surface` green) | `opus` (Claude Opus 5.5) | `src/core/*`, `guides/wgsl.md`, `tests/src/core/*` |
| 2026-12-04 | `wgsl-m2`: `WGSLStatement`, `WGSLBatch`, `WGSLSession`, `createWGSLSession`, `WGSL_PLACE`/`WGSL_SUM`/`WGSL_PEAK`/`WGSL_HALF`, 43-row `session.md` matrix + `integration.test.ts`, `service:dawn` (26 passed / 3 `subgroups` skips), blind `wgsl-m2-audit` (`0` code defects, `MF1`/`MF2` closed), quiet solo `test:bench` (`350.20 ns`/dispatch vs `307.20 ns` raw, `1.14x` ratio, `1.005` calibration, `2/2` passed) | `opus` (Claude Opus 5.5) | `src/core/*`, `tests/**`, `guides/wgsl.md`, `tmp/claude/wgsl-m2-audit-report.md` |

## Settled decisions

Each row names what each lane proposed and the ruling. "Both" marks agreement.

| # | Seam | Fable 5.2 | Carbon | Ruling |
| --- | --- | --- | --- | --- |
| S1 | Package surface | `--src core` only | `--src core` only | Both. Sole runtime dependency `@orkestrel/contract`, range fixed from `^0.0.0` (`wgsl/package.json:63`) to `^0.0.28` at `M0` |
| S2 | WebGPU types | `lib.webworker.d.ts`, no `@webgpu/types` | Same, verified in TypeScript 7.0.2 and the TypeScript 6.0.3 that `api-extractor` 7.60.2 bundles | Both. Zero `tsconfig.core.json` edits |
| S3 | Usage values | Frozen `WGSL_USAGE` | Frozen `WGSL_USAGE`, `WGSL_MAP`, `WGSL_STAGE` with multi-word members (`mapRead`, `copySource`) | Carbon's three constants with one-word members under `names.md`: `WGSL_USAGE` `{ read: 0x0001, write: 0x0002, source: 0x0004, destination: 0x0008, uniform: 0x0040, storage: 0x0080, indirect: 0x0100, query: 0x0200 }`, `WGSL_MAP` `{ read: 0x0001, write: 0x0002 }`, `WGSL_STAGE` `{ compute: 0x0004 }`. Infer's `PASS_USAGE` (`infer/src/browser/constants.ts:40`) already uses one-word members |
| S4 | Device ownership | Always borrowed; `createWGSLSession(device, options?)` | `#owned` flag; a factory that probes `globalThis.navigator.gpu` when no device arrives | Fable. Core reads no host global (`tenets.md`); the owned-device factory moves to Track B |
| S5 | File layout | Flat kind files plus `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab` class files | Adds `compilers.ts` and `WGSLStruct`, `WGSLFragment`, `WGSLProgram` class files | Fable. Structs, fragments, and programs are frozen data from factories; only stateful entities are classes; the linker lives in `helpers.ts` |
| S6 | Entity names | `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab` | `WGSLSession`, `WGSLStatement`, `WGSLBatch` | `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLSlab`. `WGSLBatch` keeps its name; infer names its own locals for the commands they hold |
| S7 | Error shape | Message first, then `{ code, context, cause }` | Branded `Symbol.for('@orkestrel/wgsl.WGSLError')`, `isWGSLError` through `@orkestrel/contract` `INTRINSICS` and `holds` | Both combined: message-first constructor (`patterns.md` § Options, as `InferError` does at `infer/src/core/errors.ts:32`) with the cross-copy brand |
| S8 | Error codes | `ARGUMENT`, `COMPILE`, `VALIDATION`, `LIMIT`, `HOST`, `DESTROYED` | `COMPILE`, `VALIDATION`, `LIMIT`, `CLOSED`, `HOST`, `ARGUMENT`, `ABORT` | **Approved (2026-12-03):** `ARGUMENT`, `COMPILE`, `VALIDATION`, `LIMIT`, `HOST`, `DESTROYED`, `ABORT`. `destroy` is the fixed lifecycle verb, and infer's `INFER_ERROR_CODES` already carries `ABORT` and `DESTROYED` (`infer/src/core/constants.ts:53-54`) |
| S9 | Struct scope in `M1` | Scalars `u32`, `i32`, `f32` only | Scalars, vectors, fixed arrays, nested structs, `uniform` and `storage` spaces | Fable for `M1`: every infer uniform block holds 32-bit words (`infer/src/core/constants.ts:431-440`). Carbon's layout cases become the Track B test fixtures |
| S10 | Layout terms | No `std140` or `std430` | Writes `std140`/`std430` in headings, then states WGSL rules | WGSL address-space terms only: `uniform` and `storage` with the WGSL alignment and size rules (`research/architecture.md` § WGSL address-space layout) |
| S11 | Struct field map | `{ rows: 'u32', epsilon: 'f32' }` in declaration order; no `type` key | Descriptor with `format`, `space`, `count` | Fable for `M1`; Carbon's `format` and `count` keys return with Track B vectors and arrays |
| S12 | Fragment variants | One variant per fragment, same signature | `variants?: { subgroups?, f16?, packed? }` with a 3-bit mask cache | Fable: one `{ extension, source }` variant per fragment. A session holds one extension set, so one render per program replaces the mask cache. Two-variant fragments move to Track B |
| S13 | Builtins across variants | One entry input struct; the `subgroups` variant adds the lane member | Not addressed | Fable, pending the `M0` Dawn probe (a). **Amended (2026-12-03, `wgsl-m1-audit` D3):** the struct carries `local_invocation_index`, `workgroup_id`, and `num_workgroups`, plus `subgroup_invocation_id` and `subgroup_size` under `enable subgroups;`. The generated entry takes only the struct, so without `num_workgroups` no program could read `places.x` as infer's `readPlace` does (`infer/src/core/constants.ts:233-234`), and `WGSL_PLACE` could not keep infer's statement (`research/architecture.md` § Primitives) |
| S14 | Programs and entries | One program, one entry point | `entries: Record<E, ...>` and declared `shared` workgroup bytes | Fable. The magic entry selection (`infer/src/core/helpers.ts:23744`) becomes a named statement chosen at plan time; Dawn reports workgroup storage as `VALIDATION` |
| S15 | `enable` directives | Derived from the linked fragments' active variants | Hoisted and deduplicated to line 1 | Both. Order follows `WGSL_EXTENSIONS`: `enable f16;` before `enable subgroups;`, matching `infer/src/core/helpers.ts:23690-23693` |
| S16 | DAG walk | Postorder identity dedup from `contract`'s `#discover` | Iterative `enter`/`exit` stack, `WeakSet` dedup, unique-name check, cycle path in the error | Both combined: iterative postorder, identity dedup, a `VALIDATION` refusal for two distinct fragments sharing one name, and a `VALIDATION` refusal naming the cycle path. Eager, frozen output; no lazy families or reentry state |
| S17 | Uniform delivery | Dynamic uniform offset; one uniform bind group per statement | Flat per-layout bind-group array indexed by `slotOffset / alignment` | Fable: `hasDynamicOffset: true` on `@group(1) @binding(0)` and the 5-argument `setBindGroup(index, group, dynamicOffsetsData, start, length)` overload (`lib.webworker.d.ts:5415`). One bind group per uniform size per session replaces the per-offset cache. **Verified by `M0` probe (b) (2026-12-03):** offsets `[0, 256]` read cleanly (`23 ms`), and Dawn accepts an unrounded `4`-byte `minBindingSize` (`DAWN (b) unrounded 4-byte uniform binding: accepted`, `21 ms`) |
| S18 | Slab capacity | Fixed capacity, flush on full, no `uniformEpoch` | Doubling growth, `uniformEpoch`, deferred destroy of the retired buffer | Fable. `s8c1` already flushes on a full slab (`GraphicsBackward.ts:1946-1949`). Carbon's deferred-destroy rule binds every buffer the session retires. Growth moves to Track B. **Verified by `M0` probe (d) (2026-12-03):** two submits rewriting the same range read distinct `[11]` and `[22]` (`23 ms`) while one shared submit reads `[22, 22]` |
| S19 | Slab writer | `WGSLSlab` class; host bytes never handed out | CSP-safe dual-view writer: `Uint32Array` and `Float32Array` over one `ArrayBuffer`, counted loop over frozen descriptors | Both combined: `WGSLSlab` owns the dual views and steps the struct's frozen `members` in a counted loop; callers never receive a view |
| S20 | Pipeline table | Statement holds its pipeline | Dual table: `#ready: Map<string, GPUComputePipeline>` beside `#pending: Map<string, Promise<GPUComputePipeline>>` | Both combined: the session keys the dual table on rendered text, evicts a pending entry on a non-`COMPILE` fault, and hands the ready pipeline to the statement, so a warm dispatch touches no promise |
| S21 | Error scopes | Never across an `await` | Synchronous push, create, pop; `await Promise.all([module.getCompilationInfo(), popped])` | Both. Applies to `prepare`, `submit`, and every flush. **Verified by `M0` probe (c) (2026-12-03):** synchronous brackets isolate errors under `Promise.all` (`15 ms`), whereas an `await` inside brackets misattributes them |
| S22 | Command ownership | `encode` and `read` on the batch; `statement.execute` as the one-shot path | `encode`, `execute`, `read`, `warmup` on the statement | Fable. The batch owns the open pass, the slab cursor, and the staging copies, which removes the call slots `typescript.md` § Call slots forbids (`s8c1 GraphicsBackward.ts:192-193`) |
| S23 | `submit` and `execute` | `submit` queues and returns; `execute` submits and resolves at completion | Same verbs | Both |
| S24 | Batch cancellation | Not addressed | `batch.abort()` clears the bound batch | Carbon: `abort()` discards unsubmitted commands, rejects pending reads and `execute` with `ABORT`, and releases the bound slot. `execute(signal?)` maps an aborted signal to `ABORT` |
| S25 | Open batch | One open batch, a bound value | `#batch` published before any suspension; a second `batch()` throws `VALIDATION` | Both |
| S26 | Bind cache | `bind` returns the same binding for the same buffers; keyed on buffer identity; no `bufferEpoch` | Not addressed | Fable. Lookup walks a per-statement `WeakMap<GPUBuffer, ...>` trie keyed on buffer, offset, and size, with no allocation on a hit |
| S27 | Aliasing guard | Dawn test for aliased writable slots | `bind` refuses half-open range overlap when either slot is `read_write` | Carbon, tightened by **`M0` probe (e) (2026-12-03):** Dawn refuses `read` at `0` beside `read_write` at `256` on one `GPUBuffer` with `Storage(read-write)|Storage(read-only) includes writable usage and another usage in the same synchronization scope` (`22 ms`). `bind` must refuse any shared `GPUBuffer` across two slots whenever either slot is `read_write`, even on disjoint byte ranges |
| S28 | Binding checks | Not addressed | Slot count, offset alignment, `size >= 4`, `size % 4 === 0`, `offset + size <= buffer.size`, binding size limit | Carbon, inside `bind`: `ARGUMENT` for shape faults, `LIMIT` for device-limit faults |
| S29 | Staging reads | `batch.read(buffer, offset, size)` | Lease-safe pool: `{ buffer, leased }` entries, acquire an unleased `mapState === 'unmapped'` buffer of enough size, grow on demand, trim to 2 when idle | Both combined: `batch.read` draws from Carbon's pool and returns a caller-owned `ArrayBuffer` copy. Fixes the two-slot fault at `s8c1 GraphicsForward.ts:2090` |
| S30 | Pass coalescing | Implied by the batch | One compute pass across consecutive dispatches; skip redundant `setPipeline` and `setBindGroup(0)` | Carbon. The pass ends only before a copy or a flush |
| S31 | Failure model | Terminal: an unawaited batch's validation failure moves the session to `failed`; later calls rethrow | Wraps compile faults into `COMPILE` | Both combined: a `COMPILE` fault rejects only its `prepare`; a `VALIDATION` or out-of-memory fault on a submitted batch moves the session to `failed`. Device loss is the reconciler's addition, outside both lanes: `device.lost` moves the session to `failed` with code `HOST` |
| S32 | Primitives | `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, `WGSL_HALF`, 64-invocation | `WGSL_FRAGMENTS` record with 3D place, byte readers, `bfloat16`, `createWGSLReduction` for `sum`/`max`/`min` at 64, 128, 256 | Fable for `M2`: the four fragments with infer's statements verbatim, except `WGSL_HALF` adds an explicit `exponent == 0x1fu` Inf/NaN guard (`constants.ts:322-324`) while preserving infer's `firstLeadingBit` subnormal reconstruction (note for `M3`/`M4` digest parity: differs only on `0x1f` half inputs). The rest moves to Track B or stays in infer |
| S33 | Grid | `computeWGSLGrid(total, limit)`, two axes | `computeWGSLGroups`, three axes | Fable: `computeWGSLGrid` over two axes, `LIMIT` past `limit * limit` |
| S34 | Feature policy | `extensions` option intersected with `device.features` | `readWGSLFeatures(device, strict, requested)` | Fable. Infer keeps its `strict` policy (`infer/src/browser/helpers.ts:164-174`) and passes `{ f16: false }` |
| S35 | Timestamps | Deferred | Two-buffer `QUERY_RESOLVE` and `MAP_READ` timestamps in `M2` | Fable: Track B. Timestamps are per compute pass, so per-statement timing undoes coalescing |
| S36 | Bench bar | Bar set after an identical-sides calibration | `<= 500 ns` per dispatch, 1,000 cached dispatches | Both: the relative bar gates (`plan.md` `M2`); solo recorded reading `350.20 ns` per dispatch (`307.20 ns` raw, `1.14x` ratio `<= 1.15x`, `1.005` calibration, `2/2` passed) |

## Track B deferrals

No hours are committed. Each row reopens when its trigger reads true on a recorded run or a named consumer.

| Item | Source lane | Reopen trigger |
| --- | --- | --- |
| Vectors, fixed arrays, nested structs, and `storage`-space structs | Fable; Carbon's layout | A consumer program declares at least 1 non-scalar uniform member |
| Slab growth with a buffer epoch and deferred destroy | Carbon | Slab flushes take at least 5% of `batch.submit` wall time on the migrated `GraphicsBackward` step |
| Owned-device factory (adapter and device request) | Carbon | 2 fleet consumers carry the same device-request helper, and the user approves a host face for it |
| `packed` variant (`packed_4x8_integer_dot_product`) | Both | Infer `#39` reads `Q8_0 >= 1.20x` or `Q4_K >= 1.35x`, and a borrowed device exposes WGSL language features without `navigator.gpu` |
| Timestamp profiling | Carbon | A consumer's profile needs at least 1 per-pass GPU timing on a migrated class |
| Third-axis `place` | Both | A plan dispatches more than `65,535 * 65,535` workgroups |
| `min` reduction and 128- or 256-invocation reductions (`createWGSLReduction`) | Carbon | At least 1 consumer program needs one |
| `f16` and `bf16` pack fragments with their TypeScript twins | Both | At least 1 consumer fragment needs one |
| Neutral byte reader over `array<u32>` | Both | At least 2 consumer packages carry the same reader |
| Dynamic storage offsets | Fable | A steady step reads more than 0 storage bind-group creations on a consumer plan |
| Programs without a uniform | Fable | At least 1 consumer program has 0 uniform fields |
| Static workgroup-storage limit check | Fable | At least 1 Dawn workgroup-storage `VALIDATION` lacks a message that names the cause |
| Fragments with two extension variants | Reconciled | At least 1 consumer fragment needs both an `f16` and a `subgroups` variant |
| Ring suballocation across concurrent batches on one session | Carbon | A consumer measures at least 2 concurrent open batches on one session as a bottleneck |
| Indirect dispatch (`dispatchWorkgroupsIndirect`) | Carbon | Infer Track B `(3b)` GPU-resident speculative `verify` opens |
| `chromium-experimental-subgroup-matrix` | Carbon | Unflagged W3C WebGPU support on Dawn D3D12 and Metal, and a post-`8c` GEMM share over 45% (infer's `(3g)` trigger) |

## Permanent `KILL` ledger

Each entry is closed at `0` hours and does not reopen.

| Cut item | Reason |
| --- | --- |
| Abstract-syntax-tree or math-DSL transpiler from TypeScript or JavaScript to WGSL (the `tgpu.fn` style) | Hides IEEE-754 rounding and `fma` ordering, risks `0`-ULP digest drift, and repeats infer's `(3e)` cut (`infer/.orkestrel/infer/plan.md:185`) |
| WGSL lexer, parser, or uniformity analyzer in TypeScript | A second parser; Tint and `getCompilationInfo()` decide |
| Runtime `.includes`, `.replace`, `.replaceAll`, or regular-expression source patching | The defect `compilePassShader` carries (`infer/src/core/helpers.ts:23617-23695`); fragment variants replace it |
| `new Function` or `eval` writer generation | The `infer-pwa` content security policy refuses `unsafe-eval` (`infer/.orkestrel/infer/plan.md:241`) |
| Vite plugin for `.wgsl` imports | A build step outside Node and the browser, and a second face |
| `@webgpu/types`, `typegpu`, or `webgpu` dependency | `lib.webworker.d.ts` declares every type the package uses |
| `navigator.gpu` or `globalThis.navigator` read in `src/core` | Outside the permitted globals (`scaffold/.claude/rules/workspace.md:311`) |

**Clarification: declarations and a linker sit outside the `(3e)` cut.** Infer's cut names an "internal phantom-typed WGSL/WASM AST/DSL shader builder" (`infer/.orkestrel/infer/plan.md:136`, `:185`). `@orkestrel/wgsl` builds no syntax tree and emits no statement. It declares a uniform struct, slots, and an entry size in TypeScript, then links author-written WGSL fragments in postorder and hands the concatenated text to Dawn. The generated text is limited to the four kinds `tenets.md` names. A later session that reads the package as a `(3e)` violation reads it wrongly; decision owed 3 amends infer's wording so the record states this.

## Decisions owed to the user

All 5 pre-`M0` decisions are **approved by the user (2026-12-03)**:

| # | Decision | Resolution (2026-12-03) | Blocks |
| --- | --- | --- | --- |
| 1 | **Dawn test project and development dependencies.** Node has no WebGPU, and the `src:core` project runs in Node (`wgsl/vite.config.ts:147-150`). Add `playwright` and `@vitest/browser-playwright` to `devDependencies` only, and run real-device tests in a `service:dawn` project (`tests/services/dawn/**/*.test.ts`, `test:service:dawn` in `prepublishOnly`) | **Approved:** add both development dependencies and `service:dawn`. Runtime `dependencies` stay `{ "@orkestrel/contract": "^0.0.28" }` | Cleared for `M0` |
| 2 | **Retire infer `ROADMAP.md` item 12.** The item reserves TypeGPU and the `webgpu` package for the user (`infer/ROADMAP.md:15-16`) | **Approved:** `@orkestrel/wgsl` replaces the TypeGPU evaluation (`infer/ROADMAP.md` `#12` updated) | Cleared for `M4` |
| 3 | **Amend infer's `KILL` wording** at `infer/.orkestrel/infer/plan.md:136` and `:185` | **Approved:** `(3e)` entry clarified to place `@orkestrel/wgsl` struct declarations, postorder fragment linker, and prepared execution outside the cut | Cleared for `M3` |
| 4 | **Error codes `DESTROYED` and `ABORT`** | **Approved:** `DESTROYED` in place of `CLOSED`, plus `ABORT`, matching infer's `INFER_ERROR_CODES` | Cleared for `M1` |
| 5 | **Publication order** | **Approved:** rehearse `M3` in an infer worktree on a `file:../wgsl` pin (`swap.ts --pin`), publish `@orkestrel/wgsl@0.0.1` to npm with OTP after `M2`, and land `M3` on infer `main` against `^0.0.1`. No published infer version carries a `file:` pin | Cleared (`M3` after `M2`) |
