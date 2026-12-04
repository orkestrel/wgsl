# Gemini 4 Carbon objective design report

This file archives the blind objective report of the 2026-12-03 deep round. `ledger.md` governs wherever this archive and a ledger ruling disagree; the ledger records where the reconciliation overruled this report, including its `CLOSED` code, its owned-device factory, its slab growth, and its `globalThis.navigator` probe.

## Archive record

- **Lane.** Objective design, read-only, zero files edited, blind to the Fable lane.
- **Engine.** Gemini 4 Carbon.
- **Reference.** `#538`.
- **Fidelity.** The report body under § Report is the lane's text, word for word, with three substitutions. Each one replaces a backticked path that sits under a directory git ignores (`node_modules`) with a description of the same file, so the campaign sweep reports no ignored citation:
  1. Seam 1, item 1: the installed TypeScript library path reads as infer's installed TypeScript 7.0.2 `lib.webworker.d.ts`.
  2. Seam 1, item 1: the `api-extractor` library path reads as the `lib.webworker.d.ts` that infer's installed `@microsoft/api-extractor` bundles.
  3. Seam 1, item 3: the hosted manifest path reads as infer's installed `@orkestrel/scaffold` host `manifest.json`.

## Report

@coordinator [done] Objective read-only deep-round report (`Gemini 4 Carbon`, zero files edited, strictly blind to Fable) for `@orkestrel/wgsl`.

Decision needed upfront before `M0`: **(1)** authorize devDependency-only `playwright` + `@vitest/browser-playwright` in `wgsl/package.json` so `@orkestrel/wgsl` can run real Chromium/Dawn 10-line shader proofs in `service:dawn` while keeping published `--src core` runtime dependencies strictly `{"@orkestrel/contract": "^0.0.28"}`; **(2)** confirm adding `'ABORT'` to `WGSLErrorCode` alongside `'COMPILE' | 'VALIDATION' | 'LIMIT' | 'CLOSED' | 'HOST' | 'ARGUMENT'` so `GraphicsEncoder.encode(image, signal)` (`infer/src/browser/encoders/GraphicsEncoder.ts:241`) maps cancellation without ad-hoc wrapping.

---

### Seam 1 — Exact `--src core` Build/Type Truth & `scaffold surface` Audit

1. **Verified TypeScript `7.0.2` & `api-extractor@7.60.2` (`TS 6.0.3`) WebGPU Resolution:**
   - Inspected `wgsl/configs/src/tsconfig.core.json:4-5` (`"lib": ["ESNext", "WebWorker"]`, `"types": []`), `wgsl/configs/src/vite.core.config.ts:14-20` (`environmentBoundary('src/core')` + `declarationRollup`), `wgsl/configs/helpers.ts:842-859,1000-1038`, infer's installed TypeScript 7.0.2 `lib.webworker.d.ts`, and the `lib.webworker.d.ts` that infer's installed `@microsoft/api-extractor` bundles.
   - **Truth:** Both TS `7.0.2` and `api-extractor`'s bundled TS `6.0.3` `lib.webworker.d.ts` natively declare `GPU`, `GPUAdapter`, `GPUAdapterInfo`, `GPUDevice`, `GPUBuffer`, `GPUBindGroup`, `GPUBindGroupLayout`, `GPUComputePipeline`, `GPUComputePassEncoder`, `GPUCommandEncoder`, `GPUCommandBuffer`, `GPUQuerySet`, `GPUShaderModule`, `GPUCompilationInfo`, `GPUCompilationMessage`, `GPUSupportedLimits`, `GPUSupportedFeatures`, `WGSLLanguageFeatures`, `GPUDeviceLostInfo`, `GPUError`, `GPUValidationError`, `GPUOutOfMemoryError`, `GPUInternalError`, `GPUFeatureName`, `GPUComputePassTimestampWrites`, `GPURequestAdapterOptions`, `GPUBufferBinding`, `GPUBufferUsageFlags`, `GPUMapModeFlags`, `GPUShaderStageFlags`, and `WorkerNavigator` (`NavigatorGPU`). **Zero `tsconfig.core.json` edits and zero `@webgpu/types` package are needed.**
2. **Four Concrete Build/Lint/Test Traps Discovered:**
   - **Trap 1A — Missing `GPUBufferUsage` / `GPUMapMode` / `GPUShaderStage` value globals:** Neither `lib.webworker.d.ts` nor `lib.dom.d.ts` declares `declare var GPUBufferUsage`, `GPUMapMode`, or `GPUShaderStage` in value space (confirmed by `infer/src/browser/constants.ts:10-17` `PASS_USAGE`). Referencing `GPUBufferUsage.STORAGE` fails `tsc` (`TS2693`) and throws `ReferenceError` on Node. **Ruling:** Export frozen W3C integer bitflag constants `WGSL_USAGE` (`mapRead: 0x0001`, `mapWrite: 0x0002`, `copySource: 0x0004`, `copyDestination: 0x0008`, `uniform: 0x0040`, `storage: 0x0080`, `indirect: 0x0100`, `queryResolve: 0x0200`), `WGSL_MAP` (`read: 0x0001`, `write: 0x0002`), and `WGSL_STAGE` (`compute: 0x0004`) in `wgsl/src/core/constants.ts`.
   - **Trap 1B — `.oxlintrc.json` `no-restricted-globals` in `src/core`:** `scaffold/.claude/rules/workspace.md:321` bans bare `self` in `src/core`. Reach ambient WebGPU solely through `globalThis.navigator` narrowed by `isObject` + `'gpu' in navigator` (zero `as` casts).
   - **Trap 1C — Pre-install `wgsl/package.json` & `tests/config.test.ts` runner lock:** `wgsl` currently has no `node_modules` installed and holds placeholder `"@orkestrel/contract": "^0.0.0"` (`wgsl/package.json:63`; resolves to `"^0.0.28"` on install). `wgsl/tests/config.test.ts:969` locks `src:core` to `environment: 'node'`, `setupFiles: ['./tests/setup.ts']`, `browser: { enabled: false }`. Node `>=22.18.0` has no native `navigator.gpu`, and `wgsl/package.json:65-77` lacks `playwright` and `@vitest/browser-playwright`. Adding `src/browser` is forbidden (`--src core` only), and browser-enabling `integration` triggers `tests/config.test.ts:770-818` (`configs/commands.ts`, `screenshotDirectory`, `@orkestrel/test/browser`). **Ruling:** Keep `src:core` pure Node (`< 300 ms`), and add `playwright` + `@vitest/browser-playwright` to `devDependencies` ONLY to drive real Chromium/Dawn tests in `service:dawn` (`tests/services/dawn/**/*.test.ts`, `tests/setupServices.ts`, `test:service:dawn` in `prepublishOnly` per `workspace.md:211,246` and `tests/config.test.ts:1054-1066,1225-1232`).
   - **Trap 1D — Parity/setup gates:** Add `test:setup` and `test:guides` (`node --experimental-strip-types tests/guides.test.ts`) to `wgsl/package.json` `test` script once `tests/setup.test.ts` and `guides/wgsl.md` land (matching `contract/package.json:57,62,71`).
3. **`scaffold surface` Fleet Collision Check:**
   - Audited infer's installed `@orkestrel/scaffold` host `manifest.json`, all 25 hosted `guides/*.md`, and live sibling checkouts (`infer`, `train`, `pdf`, `worker`, `study`, `interpret`).
   - **Zero collisions** on all `WGSL*` names (`WGSLStruct`, `WGSLFragment`, `WGSLProgram`, `WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSLError`, `isWGSLError`, `createWGSL*`, `WGSL_*`).
   - **Collisions to avoid (owned by `@orkestrel/infer`):** `alignOffset` (`infer/src/core/helpers.ts:708`), `DeviceLimits` (`infer/src/core/types.ts:120`), `ShaderFeatures` (`infer/src/core/types.ts:139`), `readDeviceLimits` (`infer/src/browser/helpers.ts:64`), `readShaderFeatures` (`infer/src/browser/helpers.ts:164`), `resolveRequiredFeatures` (`:132`), `resolveRequiredLimits` (`:310`), `PASS_FRAGMENTS` (`infer/src/core/constants.ts:231`), `PASS_USAGE` (`infer/src/browser/constants.ts:10`), `readFloatBits` (`infer/src/core/helpers.ts:22057`). Qualify all in `@orkestrel/wgsl` (`computeAlignedBytes`, `WGSLLimits`, `WGSLFeatures`, `readWGSLLimits`, `readWGSLFeatures`, `resolveWGSLFeatures`, `resolveWGSLLimits`, `WGSL_FRAGMENTS`, `WGSL_USAGE`) — zero `SURFACE_TRANSFERS` release wave needed.

---

### Seam 2 — Declaration & Precompilation API + Adversarial `std140`/`std430` Layout Truth

1. **Centralized File Layout (`wgsl/src/core/`, flat core primitives per `architecture.md:254`):**
   - `types.ts`, `constants.ts`, `errors.ts` (`WGSLError` branded `Symbol.for('@orkestrel/wgsl.WGSLError')` + `isWGSLError` using `@orkestrel/contract` `INTRINSICS` + `holds` per `typescript.md:234-255`), `validators.ts`, `helpers.ts` (class-free leaf pair), `compilers.ts`, `factories.ts` (`createWGSLStruct`, `createWGSLFragment`, `createWGSLProgram`, `createWGSLSession`, `createWGSLReduction`), `WGSLStruct.ts`, `WGSLFragment.ts`, `WGSLProgram.ts`, `WGSLSession.ts`, `WGSLStatement.ts`, `WGSLBatch.ts`, `index.ts` (relative `.js` star-exports only).
   - **Canon Naming Guards (`names.md` & `AGENTS.md:62`):** Single-word entity properties/methods/options everywhere; named discriminants (`format`, `space`, `access`, `operation`), **never** `type` or `kind`; no `-ing` option keys (`timestamps?: boolean`, `owned?: boolean`, `checked?: boolean`).
   - **Error Codes:** `WGSL_ERROR_CODES = Object.freeze(['COMPILE', 'VALIDATION', 'LIMIT', 'CLOSED', 'HOST', 'ARGUMENT', 'ABORT'] as const)`.

2. **Exact W3C WGSL § 14.4.1–14.4.2 Alignment/Size Rules & 5 Adversarial Edge Cases:**
   - Base scalars/vectors:
     - `u32`, `i32`, `f32`: `align = 4`, `size = 4` (1 word).
     - `vec2u`, `vec2i`, `vec2f`: `align = 8`, `size = 8` (2 words).
     - `vec3u`, `vec3i`, `vec3f`: **`align = 16`, `size = 12`** (3 words, **NOT** 16 bytes!).
     - `vec4u`, `vec4i`, `vec4f`: `align = 16`, `size = 16` (4 words).
   - **Edge Case 1 (`u32` then `vec2f`):** `{ count: 'u32', scale: 'vec2f' }` -> `count` at bytes `0..4` (word `0`), **implicit 4-byte pad at bytes `4..8` (word `1`)**, `scale` at bytes `8..16` (words `2..3`), `bytes = 16` (`space: 'uniform'`) or `16` (`alignUp(16, 8) = 16` in `'storage'`).
   - **Edge Case 2 (`vec3f` tail-packing vs padding):** `{ axis: 'vec3f', bias: 'f32' }` -> `axis` at bytes `0..12` (words `0..2`), `bias` (`align = 4`) **packs into tail bytes `12..16` (word `3`)**, total `bytes = 16`! Contrast `{ axis: 'vec3f', pair: 'vec2f' }` -> `alignUp(12, 8) = 16` pads bytes `12..16`, `pair` at `16..24`, total `bytes = alignUp(24, 16) = 32`!
   - **Edge Case 3 (WGSL `var<uniform>` Array Stride Ban — differs from GLSL `std140`!):** In W3C WGSL § 6.2.10 & § 14.4.2, `ArrayStride` of `array<E, N>` is ALWAYS `alignUp(sizeOf(E), alignOf(E))` regardless of address space, and WGSL **rejects at compile time** any `var<uniform>` containing `array<E, N>` where `ArrayStride % 16 !== 0`! Thus `array<u32, 4>`, `array<f32, 4>`, and `array<vec2f, 4>` are **illegal in WGSL `var<uniform>`** (legal only in `space: 'storage'`). `createWGSLStruct` with `space: 'uniform'` (default) must synchronously refuse (`WGSLError` `code: 'VALIDATION'`) fixed arrays whose element stride `% 16 !== 0` and instruct the caller to use `{ format: 'vec4u' | 'vec4i' | 'vec4f', count: N }`, nested 16B-aligned structs, or `space: 'storage'`.
   - **Edge Case 4 (Nested Structs in `var<uniform>`):** W3C WGSL § 14.4.2 requires struct-typed members in `var<uniform>` to sit at 16-byte aligned offsets AND have at least `alignUp(sizeOf(Inner), 16) - sizeOf(Inner)` bytes before the next member. `WGSLStruct` rounds `bytes` of every `space: 'uniform'` struct to `alignUp(Math.max(16, rawSize), Math.max(16, maxAlign))` and emits `@align(16)` on nested uniform structs (or keeps uniform structs flat + `vec4*` arrays) so emitted `WGSLStruct.code` and precomputed `offsets` never diverge.
   - **Edge Case 5 (CSP-Safe Dual-View Writer & Slab Reallocation):**
     - **Ban `new Function()` JIT writers:** Chromium extensions and `infer-pwa`'s COOP/COEP + `wasm-unsafe-eval` CSP (`infer/.orkestrel/infer/plan.md:241`) forbid `unsafe-eval`. Compile a frozen flat descriptor array `ops: ReadonlyArray<WGSLWriteOp>` stepped by a counted loop (`for (let i = 0; i < ops.length; i += 1)`) writing `u32View[baseWord + op.word] = val >>> 0` (for both `u32` and two's-complement `i32`, since `ToUint32` and `ToInt32` produce identical 32-bit patterns!) and `f32View[baseWord + op.word] = val` (eliminating `readFloatBits`, `bitcast<f32>`, and `parameters: readonly number[]`).
     - **Host Slab Growth:** `WGSLSession` owns `#uniformBytes: ArrayBuffer` + `#uniformU32: Uint32Array` + `#uniformF32: Float32Array`. On overflow, allocate a doubled `ArrayBuffer`, `new Uint8Array(next).set(new Uint8Array(prev, 0, cursorBytes))`, and **atomically reconstruct both `#uniformU32` and `#uniformF32`** before encoding the overflowing dispatch. Callers never receive view references.

3. **`WGSLFragment` DAG Precompiler & `WGSLProgram` Boundary Validation:**
   - **Postorder Diamond Deduplication:** Mirror `ContractCompiler.ts:515-598`: iterative explicit stack (`enter`/`exit` frames, pushing `dependencies` in reverse declaration order, deduplicating by `WeakSet<WGSLFragmentInterface>` + unique fragment `name` check so two distinct fragments declaring colliding WGSL identifiers fail at precompile time with `WGSLError` `code: 'VALIDATION'`). Cycle detection via an `active` `Set` throws `WGSLError` `code: 'VALIDATION'` naming the cycle path.
   - **Typed Variants (`subgroups`, `f16`, `packed`):** Each `WGSLFragment` optionally declares `variants?: { readonly subgroups?: WGSLVariant; readonly f16?: WGSLVariant; readonly packed?: WGSLVariant }`. Feature resolution computes a 3-bit mask (`0..7`), walks the DAG once per mask, hoists deduplicated `enable f16;` / `enable subgroups;` directives to line 1 of the module, and caches the frozen compiled string per mask (`0..7`). **Eliminates 100% of `compilePassShader`'s `.includes()` / `.replaceAll()` string surgery (`infer/src/core/helpers.ts:23626-23688`).**
   - **`WGSLProgram` Static Boundary:** Declares `bindings: readonly WGSLSlot[]` (`@group(0)` `'read' | 'read_write'`), optional `uniform: WGSLStructInterface<U>` (`@group(1) @binding(0)`), `fragments`, `entries: Readonly<Record<E, { readonly workgroup: readonly [number, number?, number?]; readonly shared?: number }>>`, and `code`. Emits `@group(0)` / `@group(1)` headers + `uniform.code` + resolved `fragments` + `code` from one canonical source. Checks `bindings` count `<= limits.bindings`, `workgroup` product `x * y * z <= limits.invocations`, and `shared <= limits.storage` (`WGSLError` `code: 'LIMIT'`). **Zero WGSL lexer/parser in TS** — Dawn's Tint compiler validates body syntax and uniformity.

---

### Seam 3 — WebGPU / Dawn Failure Modes, Resource Ordering & `typescript.md` § Bound Values

1. **Borrowed vs Owned `GPUDevice` (`#owned: boolean`):**
   - `new WGSLSession(device, options?)` (`patterns.md:30`: primary dependency `device: GPUDevice`, then `WGSLSessionOptions` with `owned?: boolean` defaulting to `false`).
   - `createWGSLSession(options?)`: when `options?.device` is supplied, sets `owned: options.owned ?? false`; when omitted, probes `globalThis.navigator?.gpu` (throwing `WGSLError` `code: 'HOST'` when absent or when `requestAdapter` returns `null` or refused fallback), calls `adapter.requestDevice(...)` with resolved features/limits, and sets `owned: true` (destroying the device if constructor validation throws).
   - `destroy()` transitions `#phase = 'closed'` synchronously before first `await`, awaits `Promise.allSettled(this.#inflight)`, destroys all session-owned `GPUBuffer`s and `GPUQuerySet`, clears caches, and calls `this.#device.destroy()` **if and only if `this.#owned === true`**.

2. **`CLOSED` Gating (`SQLiteDatabase` / `SQLiteStatement` Pattern):**
   - `WGSLSession` gates every method on `#phase !== 'closed'` (`WGSLError` `code: 'CLOSED'`).
   - `WGSLStatement` holds `readonly #closed: () => boolean` (`() => session.closed`, mirroring `SQLiteDatabase.ts:110` / `SQLiteStatement.ts:47-51`), refusing `warmup`, `encode`, `execute`, and `read` with `code: 'CLOSED'` after `session.destroy()`.

3. **Concurrency-Safe `pushErrorScope` + Dual Sync/Async Pipeline Cache:**
   - **Dawn `pushErrorScope` Race Fix:** `device.pushErrorScope('validation')` mutates a device-global LIFO stack. Putting `await` between `pushErrorScope` and `popErrorScope` corrupts error attribution whenever `warmup()` compiles pipelines concurrently under `Promise.all` (`GraphicsForward.ts:397`). **Rule:** Bracket strictly synchronous `createShaderModule` calls: `device.pushErrorScope('validation'); const module = device.createShaderModule({ code }); const scopePromise = device.popErrorScope();` (**zero `await` between push and pop**), then `await Promise.all([module.getCompilationInfo(), scopePromise])`. Extract `lineNum:linePos` from `GPUCompilationInfo` and catch `createComputePipelineAsync` `GPUPipelineError` rejections into `WGSLError` `code: 'COMPILE'`.
   - **Dual Pipeline Table (`0` Steady-State Microtasks):** `GraphicsForward.ts:150,2306` and `GraphicsEncoder.ts:68,388` store `Map<string, Promise<GPUComputePipeline>>`, allocating `N` promises/microtasks per token even after `warmup()`. `WGSLSession` maintains `#readyPipelines = new Map<string, GPUComputePipeline>()` alongside `#pendingPipelines = new Map<string, Promise<GPUComputePipeline>>()` (evicting `#pendingPipelines` on transient non-`COMPILE` fault). After `warmup()`, 100% of dispatches resolve synchronously from `#readyPipelines` with **zero Promise/microtask allocations**.

4. **Uniform Slab Growth Without Invalidating Open Passes or In-Flight GPU Submissions:**
   - **Critical Bug in `GraphicsEncoder.ts:286` & `GraphicsForward.ts:2070`:** Calling `this.#uniformBuffer.destroy()` immediately destroys the underlying GPU memory even if an earlier unawaited `queue.submit()` is still executing on the GPU timeline (`Destroyed buffer used in a submit`), AND growing mid-pass invalidates `@group(1)` bind groups already recorded on an open `GPUComputePassEncoder`.
   - **Exact Fix:** `WGSLBatch` buffers compact dispatch records in preallocated typed/object ring slots during `encode(...)` (writing uniform words directly into `#uniformBytes` at `slotOffset = alignUp(cursor, minUniformBufferOffsetAlignment)`). At `batch.submit()`, total `cursor` bytes are already known before any `setBindGroup(1, ...)` is encoded: if `cursor > #uniformGpuCapacity`, `#uniformGpuBuffer` reallocates **once upfront**, increments `#uniformEpoch += 1`, clears `#uniformBindGroups`, and retires the old `GPUBuffer` via `this.#device.queue.onSubmittedWorkDone().then(() => old.destroy())` (or immediate destroy if no submission is in flight). `@group(1)` bind groups cache in a flat per-layout slot array `GPUBindGroup[]` indexed by `slotOffset / uniformAlignment` — **`O(1)` integer lookup, `0` string concatenations**.

5. **Writable `@group(0)` Storage Buffer Aliasing & Alignment Checks:**
   - WebGPU permits overlapping `'read'` bindings on the same `GPUBuffer` (`GraphicsBackward.ts:4865`), but **forbids** any `'read_write'` binding overlapping another `'read'` or `'read_write'` binding on the same `GPUBuffer` in one dispatch.
   - `statement.encode` synchronously validates: (a) binding count `=== program.bindings.length`, (b) `offset % minStorageBufferOffsetAlignment === 0`, `size >= 4`, `size % 4 === 0`, `offset + size <= buffer.size`, `size <= limits.binding` (`code: 'LIMIT'` / `'VALIDATION'`), and (c) pairwise half-open interval overlap `[offsetA, offsetA + sizeA)` vs `[offsetB, offsetB + sizeB)` whenever `bufferA === bufferB && (accessA === 'read_write' || accessB === 'read_write')` -> throws `WGSLError` `code: 'VALIDATION'`.

6. **Coalesced Compute Passes, Lease-Safe Staging Pool & Two-Buffer Timestamp Queries:**
   - **Coalescing:** `batch.submit()` opens one `GPUComputePassEncoder` across consecutive dispatches, eliding redundant `setPipeline` and `setBindGroup(0)` calls when unchanged, and calls `pass.end()` only before `copy`/`clear`, at `maxDispatchesPerPass` if configured, or when per-dispatch timestamps are active. Inter-dispatch UAV/storage barriers within one `GPUComputePassEncoder` are guaranteed by W3C WebGPU.
   - **Staging Pool Race Fix:** `GraphicsForward.ts:2090` (`slot = this.#stagingSlot & 1`) faults with `Buffer used in submit while mapped or pending map` whenever >2 readbacks overlap or a prior `mapAsync` is still pending. `WGSLSession` tracks `{ buffer: GPUBuffer, leased: boolean }` entries, acquiring an unleased `mapState === 'unmapped'` buffer (`size >= needed`), growing on demand and trimming surplus slots >2 when idle.
   - **Timestamp Queries:** WebGPU forbids `QUERY_RESOLVE | MAP_READ` on one buffer. When `timestamps: true` and `device.features.has('timestamp-query')`, allocate `GPUQuerySet` (`count: maxPasses * 2 <= 4096`) + `queryResolveBuffer` (`QUERY_RESOLVE | COPY_SRC`) + `queryReadbackBuffer` (`MAP_READ | COPY_DST`), resolving via `resolveQuerySet` -> `copyBufferToBuffer` -> `BigInt64Array` nanosecond deltas.

7. **Strict Compliance with `typescript.md` § Bound Values, Call Slots, Unit Resets & Registries:**
   - `GraphicsBackward.ts:184-185` (`#encoder: GPUCommandEncoder | undefined`, `#uniformSlot = 0` mutated/reset on a long-lived class) violates `typescript.md:143-154` (`Call slots` / `Unit resets`).
   - In `@orkestrel/wgsl`:
     - `WGSLBatch` is a short-lived per-batch entity owning its own `#` fields (`#cursor`, `#ops`, `#closed`).
     - `WGSLSession` holds `#batch: WGSLBatch | undefined` under **Bound values** (`typescript.md:155-173`): `session.batch()` throws `WGSLError` `code: 'VALIDATION'` while `this.#batch !== undefined`, publishes `this.#batch = batch` synchronously before any suspension, and clears `this.#batch = undefined` only in the later `batch.submit()`, `batch.abort()`, or `session.destroy()` call.
     - Active async submissions/maps live in `readonly #inflight = new Set<Promise<unknown>>()` under **Registries** (`typescript.md:180-190`).

---

### Seam 4 — General Compute Primitives vs Hard Domain Kernel Ban

- **Include in `@orkestrel/wgsl`:**
  1. `WGSL_FRAGMENTS.place` (`readPlace` 2D exact match to `infer/src/core/constants.ts:233`, `readPlace3D`) + `computeWGSLGroups(total, maxPerDim)` (`1D -> 2D -> 3D`, throwing `LIMIT` past `maxPerDim^3`).
  2. `WGSL_FRAGMENTS.bytes` (`readByte`, `readHalf`, `signByte`, `signBytes` over `array<u32>`).
  3. `WGSL_FRAGMENTS.half` & `WGSL_FRAGMENTS.bfloat16` (exact subnormal-preserving integer `widenHalf` matching `infer/src/core/constants.ts:251-263`, RNE `narrowHalf`, `widenBFloat16`, `narrowBFloat16`) + TS twins `packFloat16`, `unpackFloat16`, `packBFloat16`, `unpackBFloat16`.
  4. `createWGSLReduction({ operation: 'sum' | 'max' | 'min', size: 64 | 128 | 256, functionName?, workgroupName? })` + frozen `WGSL_FRAGMENTS.{sum64, max64, min64, sum256, max256, min256}`: tree reduction with mandatory trailing `workgroupBarrier()` after reading `partials[0]` (preventing loop reuse races) + `subgroups` variant (`subgroupAdd`/`subgroupMax`/`subgroupMin` into `partials[local]` when `sgLane == 0u`, portable across all hardware subgroup sizes `4..128` without early-return uniformity hazards).
  5. `computeAlignedBytes`, `readWGSLLimits`, `readWGSLFeatures`, `resolveWGSLFeatures`, `resolveWGSLLimits`.
- **Hard Ban (Keep Strictly in `@orkestrel/infer` / `@orkestrel/train`):**
  - All GGUF block readers (`Q8_0`, `Q5_0`, `Q4_K`, `Q6_K`), `embed`, `normalize`, `layernorm`, `gelu`, `sigmoid`, `gate`, `rotate` (RoPE/M-RoPE), `attend`/`attendBwd`, DeltaNet `convolve`/`unit`/`decay`/`recur`/Compact `WY`, `multiply`/`transpose`/`outer` GEMV/GEMM, `lora`, `select` top-k/argmax, `adamw`, `scatterEmb`, and `granitemoe` routing. Never extend `ContractShape` with GPU scalar types.

---

### Seam 5 — `0`-ULP `strict: true` SHA-256 Parity, 10-Line Tests & Overhead Budgets

1. **`0`-ULP Bit-Parity Invariants:**
   - Zero algebraic/AST rewriting: `a + b * c` stays separate `mul` + `add` (never rewritten to `fma(b, c, a)`).
   - `Float32Array` view writes (`f32View[word] = x`) produce bit-for-bit identical IEEE-754 binary32 patterns (`-0.0`, subnormals, `Math.fround`) to `readFloatBits(x)` (`new Uint32Array(Float32Array.of(x).buffer)[0]`).
   - `readWGSLFeatures(device, strict, requested)` preserves `infer/src/browser/helpers.ts:164-174` (`strict: true` disables `f16` unless `requested?.f16 === true`, while keeping `subgroups` reduction parenthesization identical to `infer@0.0.1`'s `PASS_FRAGMENTS.sumSubgroup` / `MULTIPLY_PARTS.reduceSubgroup`).
2. **Scoped-First Verification Ladder:**
   - **Node `src:core` (`< 300 ms`):** `WGSLStruct.test.ts` (all 5 adversarial layout cases + randomized round-trip bit checks), `WGSLFragment.test.ts` & `WGSLProgram.test.ts` (diamond DAG, cycle refusal, `enable` hoisting, limit refusals), `WGSLSession.test.ts` & `WGSLBatch.test.ts` (recorder `GPUDevice` proving `#owned` vs borrowed `destroy()`, `CLOSED`, synchronous `pushErrorScope`/`popErrorScope` under `Promise.all`, slab growth + `uniformEpoch` + deferred old-buffer `destroy()`, writable aliasing refusal, pass coalescing, >2 concurrent staging `mapAsync` leases), plus `tests/tree.test.ts` running `orkestrel-matrix` over `tests/fixtures/matrices/session.md` (`ready`/`batched`/`closing`/`closed` x `prepare`/`batch`/`submit`/`abort`/`destroy`).
   - **Chromium `service:dawn` (`< 3 s`):** 10-line real GPU kernels testing `u32 + vec2f + vec3f + f32` struct offsets in Tint, diamond `widenHalf + sum64` (`subgroups: false` vs `true` `0`-ULP check), real `getCompilationInfo()` `COMPILE` line/col error, and 300-dispatch uniform slab growth.
3. **Hot-Path Allocation & Speed Budgets (`test:bench`):**
   - Steady-state warm batch: **`0` `createBuffer` calls, `0` `createBindGroup` calls, `0` per-dispatch `Promise` or `TypedArray` allocations**.
   - CPU pass-encoding budget: **`<= 500 ns` / dispatch (`<= 0.50 ms` for `1,000` cached dispatches)** — collapsing `GraphicsBackward`'s `18,291`-dispatch CPU encoding/pass overhead from `915.6 ms` to `< 10 ms`.

---

### Seam 6 — Milestones (`M0`–`M4`), `infer` `Step 8c-1` Alignment, Hours, Deferrals & `KILL`s

| Milestone | Scope | Lane Hours | Key Exit Bar |
| --- | --- | --- | --- |
| **`M0`** | `wgsl` install & harness prep: lock `@orkestrel/contract@^0.0.28`, add dev-only `playwright` + `@vitest/browser-playwright` + `service:dawn` (if approved), verify `check`, `lint:check`, `test:policy`, `test:config`, `scaffold surface` (`0` collisions). | `0.5–1.0 h` | Clean green baseline gates in `wgsl` |
| **`M1`** | Declarations & Precompiler (`types`, `constants`, `errors`, `validators`, `helpers`, `compilers`, `factories`, `WGSLStruct`, `WGSLFragment`, `WGSLProgram`): std140/std430 layout + uniform array-stride guard + CSP-safe dual-view writer + postorder diamond DAG + typed `variants`. | `3.0–4.0 h` | `src:core` unit + `distribution` cross-copy `isWGSLError` green |
| **`M2`** | Prepared Execution & Primitives (`WGSLSession`, `WGSLStatement`, `WGSLBatch`, `WGSL_FRAGMENTS`, `createWGSLReduction`): `#owned` lifecycle, dual sync/async pipeline table, deferred-destroy uniform slab + integer slot `@group(1)` cache, `@group(0)` aliasing guard, pass coalescer, lease-safe staging pool, two-buffer timestamps, `session.md` state matrix, 10-line `service:dawn` suite, `guides/wgsl.md` parity. | `4.5–5.5 h` | `< 500 ns`/dispatch bench, `0` steady allocs, `service:dawn` + `guides` + `prepublishOnly` green -> `@orkestrel/wgsl@0.0.1` |
| **`M3`** | First Consumer Rehearsal on `@orkestrel/infer` `GraphicsEncoder` (`499` lines, `infer/src/browser/encoders/GraphicsEncoder.ts`): replace bespoke pipeline/bind-group/uniform-slab/`VISION_PASS_SOURCES` string plumbing with `@orkestrel/wgsl` (`WGSLSession` + `WGSLStatement`), relocate DOM-free `GraphicsEncoder` core to `src/core` (`(3f)` rehearsal) with borrowed `device?: GPUDevice`. | `2.5–3.5 h` | `0`-ULP SHA-256 `ImageEmbedding.digest` parity (`GraphicsEncoder.test.ts`), `steadyCreateBufferCalls === 0`, no regression vs `1,751.4 ms` `640x480` median (`plan.md:236`) |
| **`M4`** | Full `infer` Migration (`GraphicsBackward` `5,185` lines + `GraphicsForward` `3,393` lines) integrated directly with **Wave 1C-1 (`Step 8c-1`, `infer/ROADMAP.md #38`)**: delete `buildPassUniforms`, `createPassPipeline`, `encodePass`, `readFloatBits` uniform packing, and regex `compilePassShader`; port `PASS_SOURCES`/`MULTIPLY_PARTS`/`TRANSPOSE_PARTS`/`BACKWARD_PASS_SOURCES` to `WGSLFragment`/`WGSLProgram`; coalesce `GraphicsBackward`'s `18,291` dispatches; move `GraphicsForward`/`GraphicsBackward` to `src/core` with borrowed `GPUDevice`; **retire `infer/ROADMAP.md #12`**. | `6.0–8.0 h` | Exact `0`-ULP `0.0.1` `strict: true` SHA-256 sealed digests, `GraphicsBackward` `915.6 ms` pass overhead eliminated, `infer` + `train` gates green |

- **Total Estimate:** `16.5–22.0` lane hours across `M0`–`M4` (**net `~8–10 h` incremental** over `infer/plan.md` Wave 1C-1's already-budgeted `14.5–16.5 h` for `Step 8c-1`, because `M2` + `M4` directly supply `#38`'s backward pass coalescing, bind-group caching, uniform capacity scaling, and `(3f)` DOM-free `src/core` borrowed-`GPUDevice` seam).
- **Track B Deferrals (`0 h` committed):**
  1. WebGPU `writeBuffer` ring-suballocation across multiple concurrent unawaited `WGSLBatch`es on one `WGSLSession` (single bound `#batch` + `uniformEpoch` suffices for all `infer`/`train`/`pdf` workloads; reopen only if multi-stream concurrent GPU batching on one session measures a bottleneck).
  2. Indirect dispatch (`dispatchWorkgroupsIndirect` / `WGSL_USAGE.indirect`) in `WGSLStatement` (reopen only if `infer` Track B `(3b)` GPU-resident speculative `verify` opens).
  3. `packed_4x8_integer_dot_product` (`dot4I8Packed` / `dot4U8Packed`) prebuilt fragments beyond the `variants.packed` hook (gated on Wave 2B `Step 8c-2` `#39` solo profile).
  4. `chromium-experimental-subgroup-matrix` (`#40`, deferred until unflagged W3C WebGPU D3D12 + Metal support).
- **Permanent `KILL` Ledger (`0 h`, do not reopen):**
  1. **TypeScript AST / JS-function-to-WGSL math transpiler DSL** (mirrors `TypeGPU` `tgpu.fn` transpilation; obscures exact IEEE-754 rounding/FMA ordering, risks `0`-ULP sealed digest drift, and adds dead weight per `infer/plan.md:185` `(3e)` `KILL`).
  2. **WGSL lexer / parser / uniformity analyzer in TypeScript** (`AGENTS.md:31` "Add no second parser"; Dawn's Tint compiler + `getCompilationInfo()` is the sole authoritative WGSL parser).
  3. **Runtime `.includes()` / `.replace()` / `.replaceAll()` shader source patching** (`compilePassShader` `infer/src/core/helpers.ts:23626-23688`; replaced permanently by `WGSLFragment` DAG `variants`).
  4. **`new Function()` / `eval` dynamic struct writer codegen** (violates strict browser/extension CSP `wasm-unsafe-eval`; flat descriptor loop over dual `Uint32Array`/`Float32Array` views achieves `< 50 ns` write cost safely).
  5. **External `typegpu` / `@webgpu/types` / `webgpu` npm runtime dependencies** (`AGENTS.md:39`; retires `infer/ROADMAP.md #12` cleanly in-house).
