# Architecture (reconciled design)

This file holds the design `@orkestrel/wgsl` builds to, reconciled on 2026-12-03 from two blind lanes: Claude Fable 5.2 on the subjective lane (`fable-design.md`) and Gemini 4 Carbon on the objective lane (`carbon-design.md`). Nothing in this file is built or measured. Every Dawn behavior it names is unverified until its `M0` probe records an outcome, and `ledger.md` governs where this file and a ledger row disagree.

Terms used throughout:

- **Dawn** is the WebGPU implementation inside Chromium; **Tint** is its WGSL compiler.
- A **fragment** is a named piece of author-written WGSL text with the fragments it uses.
- A **program** is one compute entry point with its slots, its uniform struct, and its linked fragments.
- A **statement** is a program prepared on one device: its pipeline, its layouts, and its uniform bind group.
- A **batch** is one command encoder's worth of dispatches, submitted together.
- The **slab** is one uniform buffer that holds the uniform values of every dispatch in a batch at aligned offsets.
- **`s8c1`** is infer Step 8c-1, the worktree that relocates `GraphicsForward` and `GraphicsBackward` to infer's `src/core`.

## Package shape

The package ships `--src core` only, with `@orkestrel/contract` as its sole runtime dependency.

- **No host global.** `src/core` reads no `navigator`, no `self`, and no `GPUBufferUsage` value. Every device capability arrives through the injected `GPUDevice`. The permitted-globals row for `src:core` (`scaffold/.claude/rules/workspace.md:311`) names no WebGPU global, so this is the only reading that stays inside it.
- **Types from the library.** TypeScript 7.0.2's `lib.webworker.d.ts` declares `GPUDevice`, `GPUBufferBinding`, `GPUComputePassEncoder`, `GPUCompilationInfo`, and every other WebGPU type the package names, under the existing `configs/src/tsconfig.core.json` (`"lib": ["ESNext", "WebWorker"]`, `"types": []`). Carbon read the same declarations in the TypeScript 6.0.3 that `api-extractor` 7.60.2 bundles, so the declaration rollup resolves them too.
- **Values mirrored as constants.** The library declares `GPUBufferUsage`, `GPUMapMode`, and `GPUShaderStage` only as types, so a value reference fails `tsc` with `TS2693` and throws `ReferenceError` on Node. The package exports frozen mirrors of the W3C bit values with one-word members, as infer's `PASS_USAGE` does (`infer/src/browser/constants.ts:40`).
- **Flat layout.** Kind files sit beside class files in `src/core`: `types.ts`, `constants.ts`, `errors.ts`, `validators.ts`, `helpers.ts`, `factories.ts`, `WGSLSlab.ts`, `WGSLStatement.ts`, `WGSLBatch.ts`, `WGSLSession.ts`, and `index.ts`. Structs, fragments, and programs are frozen data that factories return; only the stateful entities are classes.

The usage constants hold these values:

```ts
export const WGSL_USAGE = Object.freeze({
	read: 0x0001,
	write: 0x0002,
	source: 0x0004,
	destination: 0x0008,
	uniform: 0x0040,
	storage: 0x0080,
	indirect: 0x0100,
	query: 0x0200,
})
export const WGSL_MAP = Object.freeze({ read: 0x0001, write: 0x0002 })
export const WGSL_STAGE = Object.freeze({ compute: 0x0004 })
```

## Proposed `src/core/types.ts`

The following declarations are the contract `M1` and `M2` implement. Each member name is one word under `scaffold/.claude/rules/names.md`; discriminants take named keys (`access`, `extension`, `element`), never `type` or `kind`.

```ts
export type WGSLErrorCode = (typeof WGSL_ERROR_CODES)[number]
// 'ARGUMENT' | 'COMPILE' | 'VALIDATION' | 'LIMIT' | 'HOST' | 'DESTROYED' | 'ABORT'

export interface WGSLErrorOptions {
	readonly code: WGSLErrorCode
	readonly context?: Readonly<Record<string, unknown>>
	readonly cause?: unknown
}

export type WGSLScalar = (typeof WGSL_SCALARS)[number] // 'u32' | 'i32' | 'f32'
export type WGSLAccess = (typeof WGSL_ACCESSES)[number] // 'read' | 'read_write'
export type WGSLExtension = keyof typeof WGSL_EXTENSIONS // 'f16' | 'subgroups'
export type WGSLGrid = readonly [x: number, y: number, z: number]
export type WGSLFieldMap = Readonly<Record<string, WGSLScalar>>
export type WGSLValueMap<F extends WGSLFieldMap> = { readonly [K in keyof F]: number }

export interface WGSLMember {
	readonly name: string
	readonly element: WGSLScalar
	readonly word: number
}

export interface WGSLStruct<F extends WGSLFieldMap = WGSLFieldMap> {
	readonly name: string
	readonly fields: F
	readonly size: number
	readonly offsets: Readonly<Record<keyof F, number>>
	readonly members: readonly WGSLMember[]
	readonly source: string
}

export interface WGSLVariant {
	readonly extension: WGSLExtension
	readonly source: string
}

export interface WGSLFragment {
	readonly name: string
	readonly source: string
	readonly uses: readonly WGSLFragment[]
	readonly variant?: WGSLVariant
}

export interface WGSLFragmentInput {
	readonly name: string
	readonly source: string
	readonly uses?: readonly WGSLFragment[]
	readonly variant?: WGSLVariant
}

export interface WGSLSlot {
	readonly access: WGSLAccess
	readonly element: WGSLScalar
}
export type WGSLSlotMap = Readonly<Record<string, WGSLSlot>>

export interface WGSLEntry {
	readonly name: string
	readonly size: WGSLGrid
	readonly source: string
}

export interface WGSLProgram<
	S extends WGSLSlotMap = WGSLSlotMap,
	F extends WGSLFieldMap = WGSLFieldMap,
> {
	readonly name: string
	readonly entry: WGSLEntry
	readonly slots: S
	readonly uniform: { readonly name: string; readonly struct: WGSLStruct<F> }
	readonly fragments: readonly WGSLFragment[]
}

export interface WGSLProgramInput<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	readonly name: string
	readonly entry: WGSLEntry
	readonly slots: S
	readonly uniform: { readonly name: string; readonly struct: WGSLStruct<F> }
	readonly uses?: readonly WGSLFragment[]
}

export type WGSLSessionStatus = 'open' | 'failed' | 'destroyed'

export interface WGSLSessionOptions {
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
	readonly uniform?: { readonly size?: number }
}

export interface WGSLSessionInterface {
	readonly device: GPUDevice
	readonly extensions: Readonly<Record<WGSLExtension, boolean>>
	readonly status: WGSLSessionStatus
	prepare<S extends WGSLSlotMap, F extends WGSLFieldMap>(
		program: WGSLProgram<S, F>,
	): Promise<WGSLStatementInterface<S, F>>
	batch(): WGSLBatchInterface
	destroy(): Promise<void>
}

export interface WGSLBinding<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	readonly statement: WGSLStatementInterface<S, F>
	readonly group: GPUBindGroup
}

export interface WGSLStatementInterface<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	readonly program: WGSLProgram<S, F>
	readonly pipeline: GPUComputePipeline
	readonly uniform: GPUBindGroup
	bind(buffers: { readonly [K in keyof S]: GPUBufferBinding }): WGSLBinding<S, F>
	execute(
		binding: WGSLBinding<S, F>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
		signal?: AbortSignal,
	): Promise<void>
}

export interface WGSLBatchInterface {
	readonly submitted: boolean
	encode<S extends WGSLSlotMap, F extends WGSLFieldMap>(
		binding: WGSLBinding<S, F>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
	): void
	read(buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer>
	submit(): void
	execute(signal?: AbortSignal): Promise<void>
	abort(): void
}

export interface WGSLSlabInterface {
	readonly capacity: number
	readonly used: number
	write<F extends WGSLFieldMap>(struct: WGSLStruct<F>, values: WGSLValueMap<F>): number | undefined
	upload(): void
	clear(): void
}
```

The `members` array of a struct is the frozen descriptor list the slab steps; `word` is the member's offset in 32-bit words. `WGSLSlabInterface.write` returns the byte offset of the written values, or `undefined` when the slab lacks room, which the batch reads as the flush signal.

## Proposed functions and classes

The factories, helpers, and guard take these signatures:

```ts
// factories.ts
export function createWGSLStruct<F extends WGSLFieldMap>(name: string, fields: F): WGSLStruct<F>
export function createWGSLFragment(input: WGSLFragmentInput): WGSLFragment
export function createWGSLProgram<S extends WGSLSlotMap, F extends WGSLFieldMap>(
	input: WGSLProgramInput<S, F>,
): WGSLProgram<S, F>
export function createWGSLSession(
	device: GPUDevice,
	options?: WGSLSessionOptions,
): WGSLSessionInterface

// helpers.ts
export function collectWGSLFragments(roots: readonly WGSLFragment[]): readonly WGSLFragment[]
export function renderWGSLProgram(
	program: WGSLProgram,
	extensions: Readonly<Record<WGSLExtension, boolean>>,
): string
export function computeWGSLGrid(total: number, limit: number): WGSLGrid
export function computeWGSLOffset(offset: number, alignment: number): number

// errors.ts
export class WGSLError extends Error {
	constructor(message: string, options: WGSLErrorOptions)
}
export function isWGSLError(value: unknown): value is WGSLError
```

- **`WGSLError`** takes its message first and its options second, under `patterns.md` § Options, as `InferError` does (`infer/src/core/errors.ts:32`). It carries a `Symbol.for('@orkestrel/wgsl.WGSLError')` brand, and `isWGSLError` reads that brand through `@orkestrel/contract`, so a second installed copy of the package still passes the guard.
- **`computeWGSLOffset`** rounds an offset up to an alignment. It carries the `WGSL` qualifier because infer's guide claims `alignOffset` (`scaffold/guides/infer.md:2133`).
- **`computeWGSLGrid`** splits a workgroup total over two axes and throws `LIMIT` past `limit * limit`.

## WGSL address-space layout

WGSL defines alignment and size per address space; the package writes `uniform` and `storage`, never the GLSL terms `std140` or `std430`.

`M1` supports scalar members only, because every infer uniform block holds 32-bit words (`infer/src/core/constants.ts:431-440`). For `u32`, `i32`, and `f32`, each member aligns to 4 bytes and takes 4 bytes, members sit in declaration order, and the struct size is the member count times 4. The slab places each dispatch's values at the device's `minUniformBufferOffsetAlignment`, and `M0` probe (b) reads whether Dawn requires any further rounding of the bound size.

The following rules govern non-scalar members when Track B opens them. Carbon stated them from the WGSL specification; Fable recalled the same alignments and marked them unverified. Verify each against the specification before Track B lands.

| Member | Alignment | Size |
| --- | --- | --- |
| `u32`, `i32`, `f32` | 4 | 4 |
| `vec2u`, `vec2i`, `vec2f` | 8 | 8 |
| `vec3u`, `vec3i`, `vec3f` | 16 | 12 |
| `vec4u`, `vec4i`, `vec4f` | 16 | 16 |

Carbon's layout cases become the Track B fixtures:

1. **Padding before a wider member.** `{ count: 'u32', scale: 'vec2f' }` places `scale` at byte 8 after 4 pad bytes; the struct takes 16 bytes.
2. **Tail packing after `vec3`.** `{ axis: 'vec3f', bias: 'f32' }` packs `bias` into bytes 12 to 16; the struct takes 16 bytes. `{ axis: 'vec3f', pair: 'vec2f' }` pads to byte 16, places `pair` at 16 to 24, and the struct takes 32 bytes.
3. **Uniform array stride.** WGSL refuses a `var<uniform>` array whose element stride is not a multiple of 16, so `array<u32, 4>`, `array<f32, 4>`, and `array<vec2f, 4>` compile only in `storage`. `createWGSLStruct` refuses such a uniform array with `VALIDATION`, and the message names `vec4` elements as the remedy.
4. **Nested uniform structs.** A struct-typed member of a uniform struct sits at a 16-byte-aligned offset, with room up to a 16-byte boundary before the next member.
5. **Bit-exact writes.** A `Float32Array` view write produces the same binary32 pattern as `readFloatBits` (`infer/src/core/helpers.ts:22057`), including `-0` and subnormals. A `Uint32Array` view write of `value >>> 0` produces the two's-complement pattern for `i32`.

## Linking and rendering

TypeScript declares shapes and links fragments; every statement is WGSL text an author wrote. Dawn's Tint compiler is the only WGSL parser.

- **Generated text.** The renderer emits exactly four kinds of text: the uniform `struct` declaration, the `@group` and `@binding` lines, the `enable` directives, and the entry declaration (the `@compute @workgroup_size(...)` attribute with the entry input struct that carries the builtins).
- **Bindings.** Slots render as `@group(0) @binding(N)` in the slot map's declaration order. The uniform renders as `@group(1) @binding(0)`.
- **The walk.** `collectWGSLFragments` copies the postorder identity dedup of `@orkestrel/contract`'s `#discover` (`contract/src/core/ContractCompiler.ts:502-547`) as an iterative stack of enter and exit frames. A fragment reached twice renders 1 time. Two distinct fragments with one name throw `VALIDATION`, and a cycle throws `VALIDATION` naming the cycle path. The walk runs eagerly and returns frozen data; it carries none of contract's lazy families or reentry state.
- **Variants.** A fragment holds at most one variant, which names one extension and replaces the body, never the signature. The session holds one extension set, so one render per program replaces Carbon's per-mask cache.
- **Builtins.** The entry input struct carries `local_invocation_index`, `workgroup_id`, and `num_workgroups`, and under `subgroups` it adds `subgroup_invocation_id` and `subgroup_size`. `num_workgroups` lets a program read its two-axis workgroup index as `workgroup_id.x + workgroup_id.y * num_workgroups.x`, as infer's `readPlace` reads `places.x` (`infer/src/core/constants.ts:233-234`), so `WGSL_PLACE` keeps infer's statement (ledger `S13`). Fragments take the struct by value, so call sites stay identical across variants. `M0` probe (a) verifies that Dawn accepts the pattern.
- **`enable` order.** The renderer emits `enable NAME;` only when a linked fragment's active variant uses it, in `WGSL_EXTENSIONS` order (`f16` before `subgroups`), as `infer/src/core/helpers.ts:23690-23693` does.
- **One entry point per program.** Infer's magic entry selection (`infer/src/core/helpers.ts:23744`) becomes two programs chosen at plan time.

## Prepared execution

The session prepares statements and opens batches; the batch owns every piece of state a dispatch changes.

- **Session.** `createWGSLSession(device, options?)` borrows the device. Limits and extensions derive from `device.limits` and `device.features`; the `extensions` option can only switch an extension off.
- **Pipeline table.** The session keys a pipeline table on the rendered text: a ready map of `GPUComputePipeline` values beside a pending map of promises, so a warm `prepare` resolves without allocating a promise per dispatch. A pending entry that fails with anything other than `COMPILE` leaves the table, so a later `prepare` retries it.
- **Layouts.** The session builds bind-group layouts from the declared slots and struct, never from parsed WGSL. The uniform entry sets `hasDynamicOffset: true`.
- **Uniform delivery.** A dispatch binds the slab with the 5-argument `setBindGroup(index, group, dynamicOffsetsData, start, length)` overload (`lib.webworker.d.ts:5415`), reading its offset from one preallocated `Uint32Array`. One uniform bind group per struct size per session replaces the per-offset caches of infer's three classes.
- **Slab.** `WGSLSlab` owns one `ArrayBuffer` with a `Uint32Array` view and a `Float32Array` view over it, and steps a struct's frozen `members` in a counted loop. Callers never receive a view. The slab has fixed capacity: when `write` returns `undefined`, the batch ends its pass, uploads the slab, submits, clears the slab, and opens a fresh encoder. `s8c1`'s backward flushes on a full slab the same way (`GraphicsBackward.ts:1946-1949`). The package generates no writer code, so a content security policy without `unsafe-eval` admits it.
- **Bind cache.** `bind` returns the same `WGSLBinding` for the same buffers. Each statement keeps a `WeakMap` trie keyed on each slot's buffer, offset, and size, so a hit allocates nothing and a destroyed buffer's entries leave with the buffer.
- **Pass coalescing.** The batch keeps one compute pass open across consecutive `encode` calls and skips a `setPipeline` or `setBindGroup(0, ...)` that repeats the previous one. The pass ends only before a copy for `read` or a flush.
- **Staging reads.** `batch.read` draws a staging buffer from a session pool of leased entries: it takes an unleased buffer whose `mapState` is `unmapped` and whose size suffices, creates one when none fits, and trims the pool to 2 entries when no batch is open. It resolves to a caller-owned `ArrayBuffer` copy. The pool replaces the two-slot ring that faults under more than 2 overlapping reads (`s8c1 GraphicsForward.ts:2090`).
- **`submit` and `execute`.** `submit` hands the commands to the queue and returns. `execute` submits and resolves when the queue reports the work done. `statement.execute` is the one-shot path: one batch, one dispatch, then `execute`.

## Failure model and lifecycle

The session moves through three statuses: `open`, `failed`, and `destroyed`.

| Fault | Code | Effect |
| --- | --- | --- |
| A malformed argument: slot count, offset alignment, a size under 4 or not a multiple of 4, a range past the buffer's end | `ARGUMENT` | Throws from the call; the session stays `open` |
| A device limit exceeded: binding size, workgroup size, grid total | `LIMIT` | Throws from the call; the session stays `open` |
| A shader that Tint refuses | `COMPILE` | Rejects that `prepare` with the line and column from `getCompilationInfo()`; the session stays `open` |
| A writable slot overlapping another slot's range on one buffer, a second open batch, `encode` after `submit` | `VALIDATION` | Throws from the call; the session stays `open` |
| A validation or out-of-memory error on a submitted batch | `VALIDATION` | The session moves to `failed`; every later call rethrows that error |
| `device.lost` resolves | `HOST` | The session moves to `failed`; this row is the reconciler's addition and neither lane proposed it |
| A call after `destroy` | `DESTROYED` | Throws; the session stays `destroyed` |
| An aborted signal, or `batch.abort()` | `ABORT` | Rejects pending reads and `execute`; unsubmitted commands are discarded and the batch slot is released |

- **Error scopes.** The package pushes an error scope, issues its calls, and pops the scope in one synchronous block, then awaits the popped promise beside `getCompilationInfo()`. An `await` between push and pop interleaves scopes on a shared device, the defect `s8c1 GraphicsForward.ts:1077-1087` carries. `M0` probe (c) verifies the attribution.
- **Destroy.** `destroy` moves the session to `destroyed` before its first `await`, waits for in-flight submissions and maps to settle, destroys every buffer the session created, and never calls `device.destroy()`. A buffer the session retires while a submission may still read it is destroyed after `onSubmittedWorkDone`, never before.
- **Terminal failure.** A failed session stays failed, as `@orkestrel/contract`'s compiler does (`ContractCompiler.ts:394`). This avoids an event emitter dependency and leaves no unhandled rejection from an unawaited batch.

## Safety invariants

The following invariants bind every implementation unit:

- **One open batch per session.** The session holds the open batch as a bound value under `typescript.md` § Bound values: `batch()` publishes the batch before any suspension and throws `VALIDATION` while one is open, and `submit`, `abort`, or `destroy` releases it. The batch signals its end through a constructor callback, as `SQLiteStatement` takes its liveness check (`sqlite/src/server/SQLiteStatement.ts:45-49`).
- **No call slots.** No long-lived entity holds a command encoder or a compute pass in a field. The batch is short-lived and owns both, which removes the `#encoder` and `#computePass` fields that `typescript.md` § Call slots forbids (`s8c1 GraphicsBackward.ts:192-193`).
- **No writable alias.** `bind` refuses a half-open range overlap on one `GPUBuffer` when either slot is `read_write`. The check runs on a cache miss only, so the steady path pays nothing. `M0` probe (e) reads whether Dawn also refuses disjoint ranges of one buffer.
- **No source rewrite.** The package never rewrites fragment text: no `.includes`, `.replace`, `.replaceAll`, regular expression, `fma` fusion, reordering, or constant folding.

## Primitives

A shipped fragment references no binding and no uniform member; it reads only its arguments and its own workgroup storage. Each ships as a frozen `WGSLFragment` in `constants.ts`, with infer's statements verbatim and the signatures recast onto the entry input struct.

| Fragment | Source in infer | Milestone |
| --- | --- | --- |
| `WGSL_PLACE`, the two-axis invocation index, with `computeWGSLGrid` | `infer/src/core/constants.ts:232-236`, `infer/src/core/helpers.ts:22094-22107` | `M2` |
| `WGSL_SUM`, a 64-invocation workgroup sum with a `subgroups` variant | `infer/src/core/constants.ts:265-301` | `M2` |
| `WGSL_PEAK`, a 64-invocation workgroup maximum with a `subgroups` variant | `infer/src/core/helpers.ts:23630-23658` | `M2` |
| `WGSL_HALF`, `f16` bits widened to `f32` | `infer/src/core/constants.ts:250-264` | `M2` |

A Dawn test compiles each shipped fragment alone in a program with one scratch slot; a fragment that names a foreign binding fails it. GGUF block readers, GEMV and GEMM, RoPE, attention, LoRA, AdamW, DeltaNet, top-k, and routing stay in `@orkestrel/infer` or `@orkestrel/train`.

## Parity and measurement claims

Both claims are stated as what an instrument reads, because `writing.md` bars an unmeasured promise.

- **Allocation.** After a statement's first use, `encode` and `submit` read 0 `createBuffer`, 0 `createBindGroup`, 0 `createShaderModule`, and 0 pipeline creations on a counting device, as infer reads `steadyCreateBufferCalls 0` (`infer/.orkestrel/infer/plan.md:236`). No cheap instrument reads JavaScript heap allocation inside Chromium, so the claim names GPU objects only.
- **Parity.** Identical linked text gives an identical pipeline on the same Dawn build and driver. Any other text change is evidence only, and the sealed digest decides (`infer/.orkestrel/infer/plan.md:142`). The encoder's recorded reading against the CPU is cosine `0.999997` at infer `0.0.3`, not a bit-exact match (`infer/.orkestrel/infer/plan.md:236`), so `M3` compares the candidate with the commit before migration, interleaved on one device.
- **Speed.** The `M2` bench gates on a ratio against a hand-written raw loop, after an identical-sides calibration. Carbon's 500 ns per dispatch is a recorded budget, not a gate, until a run prices it.

## TypeGPU comparison

Infer's roadmap item 12 reserves for the user the adoption of TypeGPU and the `webgpu` package in place of WGSL written directly (`infer/ROADMAP.md:15-16`). This round read no TypeGPU source; the comparison rests on Carbon's report, which names `tgpu.fn` transpilation from JavaScript functions to WGSL.

| Concern | `@orkestrel/wgsl` | TypeGPU, as Carbon describes it |
| --- | --- | --- |
| Shader statements | Author-written WGSL text, unchanged | JavaScript functions transpiled to WGSL through `tgpu.fn` |
| Rounding and `fma` order | Fixed by the author's text | Set by the transpiler's output |
| Dependencies | `@orkestrel/contract` only | `typegpu` and the `webgpu` types |
| Infer's `(3e)` cut (`infer/.orkestrel/infer/plan.md:185`) | Outside it: no syntax tree, no generated statement | The transpiler is the kind of builder the cut names |

The recommendation is decision owed 2 in `ledger.md`: confirm that this package replaces the TypeGPU evaluation, and retire item 12 at `M4` close.

## `scaffold surface` collision audit

Every export carries the `WGSL` or `WGSL_` qualifier; `scaffold surface` reporting 0 collisions gates each milestone. Fable read the hosted guides, and Carbon read the hosted manifest, the guides, and the sibling checkouts; both found no guide that claims a `WGSL` name, and a sweep of `scaffold/guides` on 2026-12-03 found none either.

The following names are claimed elsewhere, and the package exports none of them:

| Claimed name | Owner and evidence | This package's name |
| --- | --- | --- |
| `alignOffset` | Infer (`scaffold/guides/infer.md:2133`) | `computeWGSLOffset` |
| `DeviceLimits` | Infer (`scaffold/guides/infer.md:1738`) | None; the session reads `device.limits` |
| `ShaderFeatures` | Infer (`scaffold/guides/infer.md:1710`) | `WGSLExtension` |
| `readDeviceLimits` | Infer (`scaffold/guides/infer.md:3470`) | None |
| `readFloatBits` | Infer (`scaffold/guides/infer.md:2544`) | None; the slab writes through a `Float32Array` view |
| `computePassGroups` | Infer (`scaffold/guides/infer.md:2545`) | `computeWGSLGrid` |
| `place` | `@orkestrel/test` (`scaffold/guides/test.md:1550`) | `WGSL_PLACE` |
| `PASS_USAGE` | Infer (`infer/src/browser/constants.ts:40`) | `WGSL_USAGE` |
| `PASS_FRAGMENTS` | Infer (`infer/src/core/constants.ts:231`) | None; each fragment is its own constant |
| `readShaderFeatures`, `resolveRequiredFeatures`, `resolveRequiredLimits` | Infer (`infer/src/browser/helpers.ts:163`, `:132`, `:310`) | None; feature policy stays in infer |

The WGSL function names inside fragment text, such as `place`, are WGSL identifiers and no TypeScript export, so the fleet rule does not read them.

## Open probes

`M0` records an outcome for each probe; an outcome that contradicts a ledger ruling returns that ruling to the ledger before `M1`.

| Probe | Question | Ruling it tests |
| --- | --- | --- |
| (a) | Does Dawn accept an entry input struct passed by value, with the `subgroups` members added under `enable subgroups;`? | `ledger.md` S13 |
| (b) | Does a dynamic uniform offset through the 5-argument `setBindGroup` overload work at offsets 0 and 256? | S17 |
| (c) | Does a synchronous push and pop attribute a validation error to the right one of 2 concurrent `prepare` calls? | S21 |
| (d) | Does a `writeBuffer` to a slab range after a submit leave the earlier dispatch's output intact? | S18 |
| (e) | Does Dawn refuse one buffer bound as `read` and `read_write` over disjoint ranges in one dispatch? | S27 |
| (f) | Which route runs a real device from the test tree: a Vitest browser-mode project or a Node test driving Chromium through `playwright`? | Decision owed 1 |
