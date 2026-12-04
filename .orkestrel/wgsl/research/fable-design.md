# `@orkestrel/wgsl` deep round: subjective design lane

This file archives the blind subjective report of the 2026-12-03 deep round. `ledger.md` governs wherever this archive and a ledger ruling disagree.

## Archive record

- **Lane.** Subjective design, read-only, blind to the Carbon lane.
- **Engine.** Claude Fable 5.2, reached as the Claude CLI.
- **Session.** `bcda2edd-8614-43e9-94b6-75af79bb4222`; 96 turns, 772,009 ms, USD 9.0610654, read from the session journal's result record.
- **Fidelity.** The report body that follows is the lane's text, word for word, with three substitutions. Each one replaces a backticked path that sits under a directory git ignores (`node_modules` or the infer worktree directory) with a description of the same file, so the campaign sweep reports no ignored citation:
  1. Finding F2: the installed TypeScript library path reads as infer's installed TypeScript 7.0.2 `lib.webworker.d.ts`, with the line numbers unchanged.
  2. Finding F4: the two worktree paths read as the `s8c1` worktree's `src/core/backwards/GraphicsBackward.ts` and `src/core/forwards/GraphicsForward.ts`.
  3. The report's top heading is this file's title.

**This report asks for five decisions (§ Decisions owed).** The design holds as a `--src core` package with `@orkestrel/contract` as its sole runtime dependency, after nine corrections to the brief's shapes. Nothing was run: this lane is read-only, so every Dawn behavior here is unverified and listed as an M0 probe.

Coverage limits:
- No Carbon output was read.
- `contract/src/core/ContractCompiler.ts` was read to line 1433 of 3312.
- `GraphicsForward.ts` and `GraphicsBackward.ts` were read by targeted ranges.
- Byte offsets were not measured; line numbers are verified.
- `wgsl` has no `node_modules`, so type resolution was verified in infer's installed TypeScript 7.0.2.

## Findings that change the brief

| # | Finding | Evidence |
| --- | --- | --- |
| F1 | The contract range admits only `0.0.0`; contract is at `0.0.28`. | `wgsl/package.json:63`, `contract/package.json:3`, `infer/package.json:92` |
| F2 | WebGPU types resolve from `lib.webworker.d.ts` with `types: []`. No `@webgpu/types` is needed. | infer's installed TypeScript 7.0.2 `lib.webworker.d.ts:5742` (`GPUDevice`), `:5715`, `:5424`, `:5390`, `:6032`, `:6284`, `:15113` (`"shader-f16"`, `"subgroups"`, `"timestamp-query"`) |
| F3 | The `src:core` test project runs in Node, which has no WebGPU. The Dawn tests of Seam 5 have no project. | `wgsl/vite.config.ts:146-152`, `scaffold/.claude/rules/workspace.md:168` |
| F4 | The brief's worktree path does not exist. The `s8c1` worktree holds the classes under `src/core`. | the `s8c1` worktree's `src/core/backwards/GraphicsBackward.ts` and `src/core/forwards/GraphicsForward.ts` |
| F5 | A permanent `KILL` covers an "internal phantom-typed WGSL/WASM AST/DSL shader builder", and item 12 is owned by the user. | `infer/.orkestrel/infer/plan.md:136`, `:185`; `infer/ROADMAP.md:15-16` |
| F6 | Infer's guide claims `alignOffset`, `DeviceLimits`, `ShaderFeatures`, `readDeviceLimits`, `readFloatBits`, and `computePassGroups`. `@orkestrel/test` claims `place`. No guide claims a `WGSL*` name. | `scaffold/guides/infer.md:2133`, `:1738`, `:1710`, `:3470`, `:2544`, `:2545`; `scaffold/guides/test.md:1550` |
| F7 | `navigator.gpu.wgslLanguageFeatures` is a host global, not a device member. The `packed` variant cannot be derived from an injected device. | `infer/src/browser/helpers.ts:115` |
| F8 | The encoder has no `0.0.1` digest; it landed in `0.0.3`. Its measured parity against the CPU is `cos 0.999997`, not bit-exact. | `infer/.orkestrel/infer/plan.md:236` |
| F9 | The canon list of host globals permitted in `src:core` does not name WebGPU. | `scaffold/.claude/rules/workspace.md:311` |

## Pain points verified in infer

- **Regex patching.** `compilePassShader` rewrites shader text with `.includes`, `.replace`, and `.replaceAll`, including call-site signature patches such as `'sumPartials(local, '` to `'sumPartials(local, sgLane, '` (`infer/src/core/helpers.ts:23617-23695`).
- **Positional uniforms.** `PassDispatch.parameters: readonly number[]` (`infer/src/core/types.ts:3825`) carries floats as bits through `readFloatBits` (`infer/src/core/helpers.ts:22057`), with 13 call sites in `GraphicsBackward.ts` alone.
- **Magic entry selection.** A uniform slot picks the entry point: `(parameters[0] ?? 0) === 0 ? 'project' : 'accumulate'` (`infer/src/core/helpers.ts:23744`, `:23753-23754`).
- **Hand-ordered linking.** Each source is a template-literal join repeated per format (`infer/src/core/constants.ts:969-974`).
- **A fragment that changes the layout.** The `Q8_0` reader declares its own `@group(0) @binding(2)` (`infer/src/core/constants.ts:334`).
- **Hot-path allocation.** Each pass builds a string key with `.map().join(',')` (`infer/src/browser/encoders/GraphicsEncoder.ts:309-311`, `:336`), and each run allocates a `Uint32Array` (`infer/src/browser/helpers.ts:349`).
- **Triplicated cache.** The storage and uniform bind-group caches appear in the encoder (`GraphicsEncoder.ts:69-70`), the `s8c1` forward (`GraphicsForward.ts:154-155`), and the `s8c1` backward (`GraphicsBackward.ts:152-153`).
- **Wholesale cache clear.** The `s8c1` backward clears its uniform bind groups at 32,768 entries (`GraphicsBackward.ts:2040-2042`).
- **Call slots.** The `s8c1` backward keeps `#encoder` and `#computePass` in fields of a long-lived entity (`GraphicsBackward.ts:192-193`), which `typescript.md` § Call slots forbids.
- **Double device reference.** Ownership is inferred from a second optional copy: `this.#ownsDevice = options.device === undefined` beside a positional `device` (`GraphicsBackward.ts:203`, `:219`).
- **Scopes held across awaits.** `pushErrorScope` stays open across `await onSubmittedWorkDone()` (`s8c1 GraphicsForward.ts:1077-1087`), which interleaves on a shared device.

## Seam 1: package surface and environment boundary

**Ruling: `--src core` only is confirmed for the published surface.** No Vite plugin, no browser or server face, and no dependency beyond `@orkestrel/contract`.

- **Core reads no host global.** Everything arrives through the injected `GPUDevice`. Types come from the lib; values such as `GPUBufferUsage` are mirrored in a frozen `WGSL_USAGE` constant, as `PASS_USAGE` does (`s8c1/src/core/constants.ts:8261`). This keeps the package inside the permitted-globals list of F9.
- **Fix F1 at M0.** Set the range to `^0.0.28` and install.
- **F3 needs a canon decision.** Infer's `s8c1` hit the same gap: its tests moved to `tests/src/core/forwards/GraphicsForward.test.ts`, where the canonical project is Node. Recommendation: scaffold adds a Chromium-run project for core tests that need a device. This needs `playwright` and `@vitest/browser-playwright` as development dependencies, which is the user's word.
- **Names.** Every export carries the `WGSL` or `WGSL_` qualifier. The package exports no bare `place`, `align`, `DeviceLimits`, or `alignOffset`. Run `scaffold surface` at M1 with no collision as the bar.
- **Layout.** Flat class files beside the kind files, as sqlite does (`sqlite/src/server/SQLiteDatabase.ts`, `SQLiteStatement.ts`): `types.ts`, `constants.ts`, `errors.ts`, `validators.ts`, `helpers.ts`, `factories.ts`, `WGSLSession.ts`, `WGSLStatement.ts`, `WGSLBatch.ts`, `WGSLSlab.ts`.
- **Owed scaffolding.** `guides/wgsl.md` is absent (`wgsl/guides/README.md:6-7`), the `test` chain has no `test:guides` (`wgsl/package.json:48`), and `tests/src/core/index.test.ts:6` asserts an empty barrel. The description is a placeholder (`wgsl/package.json:4`).

## Seam 2: declaration and precompilation

**Ruling: TypeScript emits declarations only; WGSL text supplies every statement.** That line keeps the package outside the `KILL` of F5. The generated text is the uniform struct, the binding lines, the `enable` directives, and the `@compute @workgroup_size` attribute.

**Borrow contract's walk, not its lifecycle.** The linker copies the postorder identity dedup of `#discover` (`contract/src/core/ContractCompiler.ts:502-547`, index at `:246`, reverse scheduling at `:549-551`). It does not copy the lazy families or the reentry state (`:228-232`, `:392-410`): program creation is cheap, so it runs eagerly and returns frozen data.

The following types are the proposed contract for `src/core/types.ts`.

```ts
export type WGSLErrorCode = (typeof WGSL_ERROR_CODES)[number]
// 'ARGUMENT' | 'COMPILE' | 'VALIDATION' | 'LIMIT' | 'HOST' | 'DESTROYED'

export interface WGSLErrorOptions {
	readonly code: WGSLErrorCode
	readonly context?: Readonly<Record<string, unknown>>
	readonly cause?: unknown
}

export type WGSLScalar = (typeof WGSL_SCALARS)[number] // 'u32' | 'i32' | 'f32'
export type WGSLExtension = keyof typeof WGSL_EXTENSIONS // 'f16' | 'subgroups'
export type WGSLGrid = readonly [x: number, y: number, z: number]
export type WGSLFieldMap = Readonly<Record<string, WGSLScalar>>
export type WGSLValueMap<F extends WGSLFieldMap> = { readonly [K in keyof F]: number }

export interface WGSLStruct<F extends WGSLFieldMap = WGSLFieldMap> {
	readonly name: string
	readonly fields: F
	readonly size: number
	readonly offsets: Readonly<Record<keyof F, number>>
	readonly source: string
}

export interface WGSLFragment {
	readonly name: string
	readonly source: string
	readonly uses: readonly WGSLFragment[]
	readonly variant?: { readonly extension: WGSLExtension; readonly source: string }
}

export interface WGSLSlot {
	readonly access: 'read' | 'read_write'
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
```

The following functions build and render them.

```ts
// factories.ts
export function createWGSLStruct<F extends WGSLFieldMap>(name: string, fields: F): WGSLStruct<F>
export function createWGSLFragment(input: WGSLFragmentInput): WGSLFragment
export function createWGSLProgram<S extends WGSLSlotMap, F extends WGSLFieldMap>(
	input: WGSLProgramInput<S, F>,
): WGSLProgram<S, F>

// helpers.ts
export function collectWGSLFragments(roots: readonly WGSLFragment[]): readonly WGSLFragment[]
export function renderWGSLProgram(
	program: WGSLProgram,
	extensions: Readonly<Record<WGSLExtension, boolean>>,
): string
export function computeWGSLGrid(total: number, limit: number): WGSLGrid

// errors.ts
export class WGSLError extends Error {
	constructor(message: string, options: WGSLErrorOptions)
}
export function isWGSLError(value: unknown): value is WGSLError
```

Decisions inside this seam:

1. **Error shape follows canon, not sqlite.** `SQLiteError` takes its code first (`sqlite/src/server/errors.ts:53`); `patterns.md` § Options requires the message first, as `InferError` does (`infer/src/core/errors.ts:32`).
2. **Rename `CLOSED` to `DESTROYED`.** The fixed lifecycle verb is `destroy`, and infer already throws `DESTROYED` (`infer/src/core/helpers.ts:13163`). One concept takes one term.
3. **Scalars only in M1.** Every infer uniform block holds 32-bit words (`infer/src/core/constants.ts:431-440`). Vectors, arrays, nested structs, and storage-space structs have no first consumer and move to Track B.
4. **Do not write `std140` or `std430`.** Those are GLSL terms. WGSL defines its own alignment and size rules per address space; recalled from the specification and unverified here, scalars align to 4, `vec2` to 8, `vec3` and `vec4` to 16, and a uniform array's stride must be a multiple of 16. Verify against the specification when Track B opens.
5. **The field map replaces a `type` key.** `names.md` forbids `type` and `kind` as members, so a struct is `{ rows: 'u32', epsilon: 'f32' }` in declaration order.
6. **One program is one entry point.** Shared fragments make sharing free, and the magic entry selection becomes a named statement chosen at plan time.
7. **One variant per fragment, same interface.** A variant replaces a fragment's body and never its signature. Builtins travel as one entry input struct whose `subgroups` variant adds the lane member, so call sites stay identical across variants. This needs an M0 Dawn probe.
8. **`enable` directives are derived.** The renderer emits `enable NAME;` only when a linked fragment's active variant uses it, in `WGSL_EXTENSIONS` order, matching `infer/src/core/helpers.ts:23690-23693`.
9. **No declared workgroup bytes.** A hand-declared figure drifts from the text with no parser to check it. `entry.size` is generated into the attribute and checked against the device at `prepare`; Dawn reports workgroup storage as `VALIDATION`.
10. **`packed` is deferred** because of F7.

## Seam 3: prepared execution and lifecycle

**Ruling: the session always borrows its device.** A core package that reads no `navigator` never creates a device, so `#ownsDevice` disappears and `destroy` never calls `device.destroy()`. The factory is `createWGSLSession(device, options?)`, not `createWGSLSession({ device, features, limits })`. Limits and extensions derive from `device.limits` and `device.features`, so a separate `limits` option would be a second source that drifts.

```ts
export interface WGSLSessionOptions {
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
	readonly uniform?: { readonly size?: number }
}

export interface WGSLSessionInterface {
	readonly device: GPUDevice
	readonly extensions: Readonly<Record<WGSLExtension, boolean>>
	readonly status: WGSLSessionStatus // 'open' | 'failed' | 'destroyed'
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
	execute(binding: WGSLBinding<S, F>, values: WGSLValueMap<F>, grid: WGSLGrid): Promise<void>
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
	execute(): Promise<void>
}
```

Decisions inside this seam:

1. **`encode` and `read` belong to the batch, not the statement.** The batch owns the state they change: the open pass, the uniform cursor, and the staging copies. This also removes the call slots. `statement.execute` stays as the one-shot path.
2. **`submit` and `execute` have distinct fixed meanings.** `submit` hands commands to the queue and returns. `execute` submits and resolves at completion, per the lifecycle vocabulary.
3. **Explicit layouts with a dynamic uniform offset.** The program declares its slots and struct, so the session builds the layout without parsing WGSL. One uniform bind group per statement replaces the per-offset cache. The zero-allocation overload exists: `setBindGroup(index, bindGroup, dynamicOffsetsData, start, length)` (`lib.webworker.d.ts:5415`, `hasDynamicOffset` at `:423`). This needs an M0 probe.
4. **Fixed-capacity slab with flush on full; no growth and no `uniformEpoch`.** The `s8c1` backward already flushes on a full slab (`GraphicsBackward.ts:1946-1949`). Dropping growth removes one mechanism and one adverse-ordering class. Reopen when a consumer measures the flush as a cost on a real plan.
5. **`WGSLSlab` is a class.** A helper that writes a passed-in typed array breaks the caller-owned input law, which infer's item 10 already reserves for the user (`infer/ROADMAP.md:12-14`).
6. **`bind` returns the same binding for the same buffers.** The cache keys on buffer identity, which removes `bufferEpoch` (`s8c1 GraphicsForward.ts:2044-2047`). Sqlite keeps its cache one layer up (`database/src/server/SQLiteConnection.ts:55-69`) because SQL text is unbounded; buffer identity is bounded by buffer lifetime, so the cache can sit in the primitive.
7. **`bind` uses `GPUBufferBinding` directly.** A same-shape `WGSLWindow` type would be a superfluous wrapper.
8. **Terminal failure, as contract does.** A validation failure in an unawaited batch moves the session to `failed`, and later calls rethrow that error (`ContractCompiler.ts:394`). This avoids an emitter dependency and unhandled rejections.
9. **Never hold an error scope across an await.** Push, issue the calls, and pop in one synchronous block.
10. **The open batch is a bound value.** One batch is open at a time. The batch signals its end through a constructor callback, as `SQLiteStatement` takes its liveness check (`sqlite/src/server/SQLiteStatement.ts:45-49`). The objective lane rules whether this meets the letter of § Bound values.
11. **Timestamp profiling is deferred.** Timestamps are per compute pass, so per-statement timing would undo coalescing.
12. **`WGSLBatch` keeps its name.** Infer already uses "batch" for sequence batching (`s8c1 GraphicsForward.ts:156-188`); name infer's locals for the commands they hold.

## Seam 4: primitives and the kernel ban

**Ruling: a shipped primitive references no binding and no uniform member.** It reads only its arguments and its own workgroup storage. Each ships as a frozen `WGSLFragment` literal in `constants.ts`, with infer's text verbatim.

| Primitive | Source in infer | Status |
| --- | --- | --- |
| `WGSL_PLACE` (two-axis index) with `computeWGSLGrid` | `constants.ts:232-236`, `helpers.ts:22094-22107` | M2 |
| `WGSL_SUM` with `subgroups` variant, for a 64-invocation workgroup | `constants.ts:265-301` | M2 |
| `WGSL_PEAK` (workgroup maximum) with `subgroups` variant | `helpers.ts:23630-23658` | M2 |
| `WGSL_HALF` (`f16` bits to `f32`) | `constants.ts:250-264` | M2 |
| Third-axis `place`, `min`, `bf16` and `f16` pack | no consumer found | Track B |
| `bytes` readers | read the `weights` binding (`constants.ts:237-249`) | stays in infer |
| `PASS_READERS`, GEMM, RoPE, LoRA, AdamW | GGUF and model kernels | stays in infer or train |

Enforce the boundary with one Dawn test that compiles each shipped primitive alone in a program with one scratch slot. A primitive that names a foreign binding fails to compile.

## Seam 5: performance and parity

**Ruling: restate both claims as what an instrument reads.** `writing.md` bars `guarantee`, and no cheap instrument reads JavaScript heap allocation inside Chromium.

- **Allocation claim.** After a statement's first use, `encode` and `submit` create no GPU object and no typed array. Read it with a creation counter over a real device, as infer's `steadyCreateBufferCalls 0` does (`plan.md:236`).
- **Parity claim.** The package never rewrites fragment text. Identical linked text gives an identical pipeline on the same Dawn and driver; any other change is evidence only, and the sealed digest decides (`plan.md:142`).
- **Encoder baseline.** Per F8, compare the candidate with the commit before migration, interleaved on one device.

Test ladder, cheapest first:

1. **Node.** Layout tables against a hand-written fixture, slab bytes against `buildPassUniforms` output, diamond dedup, cycle refusal, variant selection, and `enable` order.
2. **Dawn.** Ten-line programs; a destroyed session; aliased writable slots; `encode` after `submit`; a second open batch; `destroy` with reads in flight; a `writeBuffer` made while a batch is open.
3. **Bench.** `batch.encode` against a hand-written raw loop on the same statements, with the bar set after an identical-sides calibration run.

## Seam 6: milestones, migration, and cut ledger

No measurement exists for this package. The estimates derive from infer's commit-time pace (`plan.md:74-76`) and include each milestone's audit.

| Milestone | Holds | Lane hours |
| --- | --- | --- |
| M0 | F1 fix, install, test-project ruling, type probe, four Dawn probes (entry input struct, dynamic offset, synchronous error scope, slab reuse after submit), `scaffold surface` dry run | 2.0 |
| M1 | Types, error and guard, scalar struct, fragment, linker, program, Node tests, guide | 6.0 |
| M2 | Session, slab, statement, batch, staging reads, four primitives, Dawn tests, bench | 9.5 |
| M3 | `GraphicsEncoder` rehearsal (499 lines, confirmed) with the digest gate | 5.0 |
| M4 | `GraphicsBackward` and `GraphicsForward` migration, plumbing removal, item 12 retired | 14.0 |
| Total | | 36.5 |

**M4 waits for Step 8c-1 to fold.** The `s8c1` worktree is rewriting the same two files.

**Track B, no hours committed:** vectors, arrays, nested and storage-space structs; `packed`; timestamp profiling; third-axis `place`; `min`; pack fragments; a neutral byte reader; dynamic storage offsets; programs without a uniform; an owned-device factory; static workgroup-storage limits.

**Permanent `KILL`:**
- AST or math DSL transpiler.
- WGSL lexer or parser in TypeScript.
- Runtime regex source patching.
- `new Function` writer generation, which infer-pwa's content security policy refuses (`plan.md:241`).
- A Vite plugin for `.wgsl` imports.
- An `@webgpu/types` dependency.
- A `navigator.gpu` read in core.

## Decisions owed

1. **Test project for Dawn (F3).** Approve a scaffold canon change and the two Playwright development dependencies, or name another route.
2. **Retire item 12.** It is yours by `infer/ROADMAP.md:16`. Confirm that `@orkestrel/wgsl` replaces the TypeGPU evaluation.
3. **Amend the `KILL` ledger entry (F5)** to state that declarations and a linker are outside it, so a later session does not read the package as a violation.
4. **`DESTROYED` in place of `CLOSED`.**
5. **Publication order.** Infer needs `@orkestrel/wgsl` on npm, or a `file:../wgsl` pin, before M3.
