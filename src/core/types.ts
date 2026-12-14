import type {
	WGSL_ACCESSES,
	WGSL_ARG_REDUCE_OPERATIONS,
	WGSL_ERROR_CODES,
	WGSL_EXTENSIONS,
	WGSL_HISTOGRAM_SIZES,
	WGSL_LANGUAGES,
	WGSL_MONOIDS,
	WGSL_OVERRIDE_SCALARS,
	WGSL_POLAR_SIZES,
	WGSL_REDUCE_ELEMENTS,
	WGSL_REDUCE_OPERATIONS,
	WGSL_REDUCE_WIDTHS,
	WGSL_SCALARS,
	WGSL_SECTION_ROLES,
	WGSL_SORT_ORDERS,
	WGSL_STORAGE_ELEMENTS,
	WGSL_TILE_SIZES,
	WGSL_TRACE_CAUSES,
	WGSL_TRACE_MODES,
	WGSL_WORKGROUPS,
} from './constants.js'
import type { WGSLError } from './errors.js'

/**
 * Names the condition a `WGSLError` reports.
 *
 * @example
 * ```ts
 * const code: WGSLErrorCode = 'VALIDATION'
 * ```
 */
export type WGSLErrorCode = (typeof WGSL_ERROR_CODES)[number]

/**
 * Configures one WGSL failure's condition, optional context, and optional cause.
 *
 * @example
 * ```ts
 * const options: WGSLErrorOptions = { code: 'LIMIT', context: { total: 70000 } }
 * ```
 */
export interface WGSLErrorOptions {
	/** Names the failure's condition. */
	readonly code: WGSLErrorCode
	/** Holds the values that locate the failure. */
	readonly context?: Readonly<Record<string, unknown>>
	/** Holds the failure this one wraps, kept without coercion. */
	readonly cause?: unknown
}

/**
 * Names a scalar type a uniform struct member holds.
 *
 * @example
 * ```ts
 * const element: WGSLScalar = 'f32'
 * ```
 */
export type WGSLScalar = (typeof WGSL_SCALARS)[number]

/**
 * Names an element type a storage slot array can hold.
 *
 * @example
 * ```ts
 * const element: WGSLStorageElement = 'vec4f'
 * ```
 */
export type WGSLStorageElement = (typeof WGSL_STORAGE_ELEMENTS)[number]

/**
 * Names a scalar type a pipeline-overridable constant can declare.
 *
 * @example
 * ```ts
 * const scalar: WGSLOverrideScalar = 'bool'
 * ```
 */
export type WGSLOverrideScalar = (typeof WGSL_OVERRIDE_SCALARS)[number]

/**
 * Carries caller bytes uploaded to a GPU buffer.
 *
 * @example
 * ```ts
 * const bytes: WGSLByteSource = new Float32Array([1, 2, 3, 4])
 * ```
 */
export type WGSLByteSource = ArrayBuffer | ArrayBufferView

/**
 * Names the access mode of a storage slot.
 *
 * @example
 * ```ts
 * const access: WGSLAccess = 'read_write'
 * ```
 */
export type WGSLAccess = (typeof WGSL_ACCESSES)[number]

/**
 * Names a WGSL extension a fragment variant can enable.
 *
 * @example
 * ```ts
 * const extension: WGSLExtension = 'subgroups'
 * ```
 */
export type WGSLExtension = keyof typeof WGSL_EXTENSIONS

/**
 * Names a WGSL language extension a fragment variant can require.
 *
 * @example
 * ```ts
 * const language: WGSLLanguage = 'subgroup_id'
 * ```
 */
export type WGSLLanguage = (typeof WGSL_LANGUAGES)[number]

/**
 * Names the role of one rendered program section.
 *
 * @example
 * ```ts
 * const role: WGSLSectionRole = 'fragment'
 * ```
 */
export type WGSLSectionRole = (typeof WGSL_SECTION_ROLES)[number]

/**
 * Locates one section of a rendered program: its role, its producer, its text, and its line range.
 *
 * @remarks
 * `collectWGSLSections` returns the sections in render order. Joining their `source` values with
 * `\n\n` and ending the text with `\n` equals `renderWGSLProgram` for the same program and render
 * options, and `line` and `end` index that rendered text.
 *
 * @example
 * ```ts
 * const section: WGSLSection = { role: 'fragment', name: 'sumPartials', source: 'fn sumPartials() {}', line: 12, end: 12 }
 * ```
 */
export interface WGSLSection {
	/** Names which rendered section this record holds. */
	readonly role: WGSLSectionRole
	/**
	 * Names what produced the section, by role: `'requires'` for the language-extension directives,
	 * `'enable'` for the extension directives, `'override'` for the pipeline-overridable constant
	 * declarations, the struct's name for `struct`, `'Dispatch'` for `dispatch`, `'Invocation'` for
	 * `invocation`, `'bindings'` for `bindings`, the fragment's `name` for `fragment`, and the
	 * entry's `name` for `entry`.
	 */
	readonly name: string
	/** Holds the exact section WGSL text, without separator line feeds. */
	readonly source: string
	/** Holds the 1-based start line of this section in `renderWGSLProgram` output. */
	readonly line: number
	/** Holds the 1-based inclusive end line of this section in `renderWGSLProgram` output. */
	readonly end: number
}

/**
 * Holds a count on each of the x, y, and z axes: a workgroup size or a dispatch's workgroup counts.
 *
 * @example
 * ```ts
 * const grid: WGSLGrid = [64, 1, 1]
 * ```
 */
export type WGSLGrid = readonly [x: number, y: number, z: number]

/**
 * Holds a workgroup invocation count supported by collective fragment factories.
 *
 * @example
 * ```ts
 * const workgroup: WGSLWorkgroup = 64
 * ```
 */
export type WGSLWorkgroup = (typeof WGSL_WORKGROUPS)[number]

/**
 * Holds a square tile side length supported by `createWGSLTranspose`.
 *
 * @example
 * ```ts
 * const tile: WGSLTileSize = 16
 * ```
 */
export type WGSLTileSize = (typeof WGSL_TILE_SIZES)[number]

/**
 * Maps each uniform struct field name to its scalar type, in declaration order.
 *
 * @example
 * ```ts
 * const fields: WGSLFieldMap = { rows: 'u32', epsilon: 'f32' }
 * ```
 */
export type WGSLFieldMap = Readonly<Record<string, WGSLScalar>>

/**
 * Maps each field of a uniform struct to the number one dispatch writes for it.
 *
 * @example
 * ```ts
 * const values: WGSLValueMap<{ rows: 'u32'; epsilon: 'f32' }> = { rows: 64, epsilon: 1e-6 }
 * ```
 */
export type WGSLValueMap<F extends WGSLFieldMap> = { readonly [K in keyof F]: number }

/**
 * Describes one uniform struct member: its name, its scalar type, and its offset in 32-bit words.
 *
 * @example
 * ```ts
 * const member: WGSLMember = { name: 'epsilon', element: 'f32', word: 1 }
 * ```
 */
export interface WGSLMember {
	/** Names the member. */
	readonly name: string
	/** Names the member's scalar type. */
	readonly element: WGSLScalar
	/** Holds the member's offset from the struct's start, in 32-bit words. */
	readonly word: number
}

/**
 * Describes a uniform struct: its fields, its byte layout, and its rendered WGSL declaration.
 *
 * @remarks
 * `size` is the struct's byte size, `offsets` maps each field to its byte offset, `members` lists
 * the fields in declaration order with their word offsets, and `source` holds the rendered
 * `struct` declaration.
 *
 * @example
 * ```ts
 * const struct: WGSLStruct<{ rows: 'u32' }> = createWGSLStruct('Shape', { rows: 'u32' })
 * ```
 */
export interface WGSLStruct<F extends WGSLFieldMap = WGSLFieldMap> {
	/** Names the struct in WGSL. */
	readonly name: string
	/** Maps each field to its scalar type, in declaration order. */
	readonly fields: F
	/** Holds the struct's size in bytes. */
	readonly size: number
	/** Maps each field to its offset from the struct's start, in bytes. */
	readonly offsets: Readonly<Record<keyof F, number>>
	/** Lists the struct's members in declaration order. */
	readonly members: readonly WGSLMember[]
	/** Holds the rendered WGSL `struct` declaration. */
	readonly source: string
}

/**
 * Bounds a subgroup size interval supported by a device or required by a fragment variant.
 *
 * @remarks
 * Variant resolution tests interval containment: an adapter's `[minimum, maximum]` must lie inside
 * the variant's `[minimum ?? 4, maximum ?? 128]`.
 *
 * @example
 * ```ts
 * const subgroup: WGSLSubgroupRange = { minimum: 32, maximum: 32 }
 * ```
 */
export interface WGSLSubgroupRange {
	/** Holds the inclusive lower bound on subgroup size. */
	readonly minimum?: number
	/** Holds the inclusive upper bound on subgroup size. */
	readonly maximum?: number
}

/**
 * Describes a conditional fragment body that replaces the default body when its requirements hold.
 *
 * @remarks
 * `resolveWGSLVariant` checks `extensions`, `languages`, `subgroup`, and `linear` against the
 * session or render options and chooses the first matching variant in declaration order.
 * `createWGSLFragment` refuses a variant that declares none of `extensions`, `languages`,
 * `subgroup`, or `linear` with code `ARGUMENT`, because an unconstrained variant would always
 * shadow `source`.
 *
 * @example
 * ```ts
 * const variant: WGSLVariant = { extensions: ['subgroups'], linear: true, source: 'fn total(value: f32) -> f32 { return subgroupAdd(value); }' }
 * ```
 */
export interface WGSLVariant {
	/** Lists the WGSL extensions the variant enables. */
	readonly extensions?: readonly WGSLExtension[]
	/** Lists the WGSL language extensions the variant requires. */
	readonly languages?: readonly WGSLLanguage[]
	/** Bounds the subgroup size interval the variant needs. */
	readonly subgroup?: WGSLSubgroupRange
	/** Requires a one-dimensional workgroup (`y === 1` and `z === 1`) when `true`; admits any workgroup geometry when `false` or omitted. */
	readonly linear?: boolean
	/** Holds the variant's WGSL text, with the same signatures as the default body. */
	readonly source: string
}

/**
 * Describes a named piece of author-written WGSL text, its dependencies, and its conditional variants.
 *
 * @example
 * ```ts
 * const fragment: WGSLFragment = createWGSLFragment({ name: 'square', source: 'fn square(value: f32) -> f32 { return value * value; }' })
 * ```
 */
export interface WGSLFragment {
	/** Names the fragment; a linked program holds one fragment per name. */
	readonly name: string
	/** Holds the fragment's default WGSL text. */
	readonly source: string
	/** Lists the fragments this fragment's text calls. */
	readonly uses: readonly WGSLFragment[]
	/** Lists the conditional bodies evaluated in order before falling back to `source`. */
	readonly variants: readonly WGSLVariant[]
	/** Holds the exact workgroup invocation count (`x * y * z`) the fragment's shared memory requires, if any. */
	readonly workgroup?: number
}

/**
 * Carries the input `createWGSLFragment` builds a fragment from.
 *
 * @remarks
 * Each entry in `variants` must declare at least one of `extensions`, `languages`, `subgroup`, or
 * `linear`; `createWGSLFragment` refuses an unconstrained variant with code `ARGUMENT`.
 *
 * @example
 * ```ts
 * const input: WGSLFragmentInput = { name: 'square', source: 'fn square(value: f32) -> f32 { return value * value; }' }
 * ```
 */
export interface WGSLFragmentInput {
	/** Names the fragment. */
	readonly name: string
	/** Holds the fragment's default WGSL text. */
	readonly source: string
	/** Lists the fragments this fragment's text calls. Default: none. */
	readonly uses?: readonly WGSLFragment[]
	/** Lists the conditional bodies evaluated in order before falling back to `source`. Default: none. */
	readonly variants?: readonly WGSLVariant[]
	/** Holds the exact workgroup invocation count (`x * y * z`) the fragment's shared memory requires, if any. */
	readonly workgroup?: number
}

/**
 * Declares one storage slot of a program: its access mode and its array element type.
 *
 * @remarks
 * Atomic elements (`'atomic<u32>'` and `'atomic<i32>'`) require `'read_write'` access in WGSL and
 * are refused on `'read'` slots both at compile time and at runtime under code `ARGUMENT`.
 *
 * @example
 * ```ts
 * const slot: WGSLSlot = { access: 'read_write', element: 'f32' }
 * ```
 */
export type WGSLSlot =
	| {
			/** Names the read-only storage access mode, which refuses atomic elements. */
			readonly access: Extract<WGSLAccess, 'read'>
			/** Names the non-atomic element type of the slot's storage array. */
			readonly element: Exclude<WGSLStorageElement, `atomic<${string}>`>
	  }
	| {
			/** Names the read-write storage access mode. */
			readonly access: Extract<WGSLAccess, 'read_write'>
			/** Names the element type of the slot's storage array. */
			readonly element: WGSLStorageElement
	  }

/**
 * Maps each storage slot name of a program to its declaration, in binding order.
 *
 * @example
 * ```ts
 * const slots: WGSLSlotMap = { source: { access: 'read', element: 'f32' } }
 * ```
 */
export type WGSLSlotMap = Readonly<Record<string, WGSLSlot>>

/**
 * Declares one pipeline-overridable constant of a program: its scalar type, optional default value, and optional numeric id.
 *
 * @remarks
 * A `'bool'` override takes a `boolean` default; `'u32'`, `'i32'`, and `'f32'` overrides take a
 * `number` default. Omitting `value` requires callers to supply that constant at `prepare`.
 *
 * @example
 * ```ts
 * const constant: WGSLOverride = { element: 'f32', value: 1.0, id: 0 }
 * ```
 */
export type WGSLOverride =
	| {
			/** Names the boolean WGSL scalar type. */
			readonly element: Extract<WGSLOverrideScalar, 'bool'>
			/** Holds the default boolean value rendered in WGSL, or omitted when pipeline preparation must supply one. */
			readonly value?: boolean
			/** Holds the optional `@id(N)` numeric constant identifier (0 to 65535). */
			readonly id?: number
	  }
	| {
			/** Names a numeric WGSL scalar type. */
			readonly element: Exclude<WGSLOverrideScalar, 'bool'>
			/** Holds the default numeric value rendered in WGSL, or omitted when pipeline preparation must supply one. */
			readonly value?: number
			/** Holds the optional `@id(N)` numeric constant identifier (0 to 65535). */
			readonly id?: number
	  }

/**
 * Maps each pipeline-overridable constant name of a program to its declaration, in render order.
 *
 * @example
 * ```ts
 * const overrides: WGSLOverrideMap = { SCALE: { element: 'f32', value: 1.0 } }
 * ```
 */
export type WGSLOverrideMap = Readonly<Record<string, WGSLOverride>>

/**
 * Maps declared pipeline-overridable constant names of a program to element-matched specialization values.
 *
 * @remarks
 * Each `'bool'` override maps to `boolean` and each numeric override maps to `number`. Overrides
 * declared without a default `value` are required keys; overrides with a default `value` are
 * optional. A program with no overrides admits only `{}` and refuses undeclared keys.
 *
 * @example
 * ```ts
 * const constants: WGSLConstantMap<{ SCALE: { element: 'f32'; value: 1 }; COUNT: { element: 'u32' } }> = { COUNT: 64, SCALE: 0.5 }
 * ```
 */
export type WGSLConstantMap<O extends WGSLOverrideMap = WGSLOverrideMap> = [
	keyof O & string,
] extends [never]
	? Readonly<Record<string, never>>
	: {
			readonly [
				K in keyof O & string as 'value' extends keyof O[K] ? never : K
			]: O[K] extends infer D ? (D extends { readonly element: 'bool' } ? boolean : number) : never
		} & {
			readonly [
				K in keyof O & string as 'value' extends keyof O[K] ? K : never
			]?: O[K] extends infer D ? (D extends { readonly element: 'bool' } ? boolean : number) : never
		}

/**
 * Declares a program's compute entry point: its function name, its workgroup size, and its body.
 *
 * @example
 * ```ts
 * const entry: WGSLEntry = { name: 'main', size: [64, 1, 1], source: 'destination[invocation.local_invocation_index] = 0.0;' }
 * ```
 */
export interface WGSLEntry {
	/** Names the entry point function. */
	readonly name: string
	/** Holds the workgroup size on each axis. */
	readonly size: WGSLGrid
	/** Holds the entry point's WGSL body. */
	readonly source: string
}

/**
 * Declares a program's uniform: the variable name its text reads and the struct it holds.
 *
 * @example
 * ```ts
 * const uniform: WGSLUniform<{ rows: 'u32' }> = { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) }
 * ```
 */
export interface WGSLUniform<F extends WGSLFieldMap = WGSLFieldMap> {
	/** Names the uniform variable in WGSL. */
	readonly name: string
	/** Holds the uniform's struct. */
	readonly struct: WGSLStruct<F>
}

/**
 * Describes one compute program: its entry point, its slots, its uniform, its overrides, and its linked fragments.
 *
 * @remarks
 * `fragments` lists every fragment the program reaches, each once, in dependency order.
 *
 * @example
 * ```ts
 * const program: WGSLProgram = createWGSLProgram({ name: 'clear', entry, slots, uniform })
 * ```
 */
export interface WGSLProgram<
	S extends WGSLSlotMap = WGSLSlotMap,
	F extends WGSLFieldMap = WGSLFieldMap,
	O extends WGSLOverrideMap = WGSLOverrideMap,
> {
	/** Names the program. */
	readonly name: string
	/** Declares the program's entry point. */
	readonly entry: WGSLEntry
	/** Declares the program's storage slots. */
	readonly slots: S
	/** Declares the program's uniform. */
	readonly uniform: WGSLUniform<F>
	/** Declares the program's pipeline-overridable constants. */
	readonly overrides: O
	/** Lists the linked fragments, each once, in dependency order. */
	readonly fragments: readonly WGSLFragment[]
}

/**
 * Carries the input `createWGSLProgram` builds a program from.
 *
 * @example
 * ```ts
 * const input: WGSLProgramInput<typeof slots, { rows: 'u32' }> = { name: 'clear', entry, slots, uniform }
 * ```
 */
export interface WGSLProgramInput<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = Readonly<Record<never, WGSLOverride>>,
> {
	/** Names the program. */
	readonly name: string
	/** Declares the program's entry point. */
	readonly entry: WGSLEntry
	/** Declares the program's storage slots. */
	readonly slots: S
	/** Declares the program's uniform. */
	readonly uniform: WGSLUniform<F>
	/** Declares the program's pipeline-overridable constants. Default: none. */
	readonly overrides?: O
	/** Lists the fragments the entry body calls. Default: none. */
	readonly uses?: readonly WGSLFragment[]
}

/**
 * Configures active extensions, WGSL language extensions, subgroup bounds, and workgroup linearity during rendering.
 *
 * @remarks
 * Passed to `resolveWGSLVariant`, `collectWGSLSections`, `renderWGSLProgram`, and
 * `renderWGSLFragment`. Matches the shapes reported by `session.extensions`, `session.languages`,
 * and `session.subgroup` so a session's active capabilities forward directly. When omitted, no
 * extension or language extension is active, `subgroup` is `undefined`, and `linear` defaults to
 * `true`.
 *
 * @example
 * ```ts
 * const options: WGSLRenderOptions = { extensions: { subgroups: true }, languages: { subgroup_id: true }, subgroup: { minimum: 32, maximum: 32 } }
 * ```
 */
export interface WGSLRenderOptions {
	/** Reports whether each extension is active. */
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
	/** Reports whether each WGSL language extension is active. */
	readonly languages?: Partial<Readonly<Record<WGSLLanguage, boolean>>>
	/** Bounds the subgroup size interval supported by the host. */
	readonly subgroup?: Required<WGSLSubgroupRange>
	/** Permits one-dimensional workgroup variants on 1D entries when `true` or omitted; skips them when `false`. Default: `true`. */
	readonly linear?: boolean
}

/**
 * Configures per-pipeline extension overrides and pipeline-overridable constant values during `prepare`.
 *
 * @remarks
 * `extensions` switches a session-active extension off for one pipeline when `false` and keeps the
 * session's active state when `true` or omitted; it never switches an inactive extension on.
 * WebGPU converts `-0.0` to `+0.0` when passing `GPUProgrammableStage.constants` to the driver;
 * the session still keeps `-0` distinct from `0` in its pipeline cache key.
 *
 * @example
 * ```ts
 * const options: WGSLPrepareOptions<{ SCALE: { element: 'f32'; value: 1 } }> = { extensions: { f16: false }, constants: { SCALE: 0.5 } }
 * ```
 */
export interface WGSLPrepareOptions<O extends WGSLOverrideMap = WGSLOverrideMap> {
	/** Switches each named extension off for this pipeline when `false`; keeps the session state when `true` or omitted. */
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
	/** Supplies pipeline-overridable constant values specialized at pipeline creation. */
	readonly constants?: WGSLConstantMap<O>
}

/**
 * Names the lifecycle status of a session.
 *
 * @example
 * ```ts
 * const status: WGSLSessionStatus = 'open'
 * ```
 */
export type WGSLSessionStatus = 'open' | 'failed' | 'destroyed'

/**
 * Names the lifecycle status of a batch.
 *
 * @remarks
 * `open` records dispatches, writes, reads, copies, and clears, `submitted` has handed its
 * commands to the queue, and `aborted` discarded its unsubmitted commands. A `write`, `copy`, or
 * `clear` on a `submitted` or `aborted` batch throws with code `VALIDATION`.
 *
 * @example
 * ```ts
 * const status: WGSLBatchStatus = 'submitted'
 * ```
 */
export type WGSLBatchStatus = 'open' | 'submitted' | 'aborted'

/**
 * Configures a session's extensions, WGSL language extensions, uniform slab, and batch tracer.
 *
 * @remarks
 * `extensions` switches an extension the device supports off; it never switches one on.
 * `languages` supplies host-reported WGSL language features (such as
 * `navigator.gpu.wgslLanguageFeatures`), intersected with `WGSL_LANGUAGES` once at construction.
 * `uniform.size` sets the slab's byte capacity. Default: `WGSL_UNIFORM_SIZE`. `trace` enables
 * per-batch recording under `'pass'` or `'statement'` mode and sets pass capacity. The session
 * constructor reads these options through `resolveOptions` and throws with code `ARGUMENT` for an
 * unknown key at any level, an `extensions` value that is not a boolean, a `languages` value that
 * is neither a `Set` nor an array of strings, a `uniform.size` that is `null` or not a positive
 * safe multiple of 4, a `trace.mode` outside `WGSL_TRACE_MODES`, a `trace.capacity` outside
 * integers 1 to 2048, and an `options` value that is not a record.
 *
 * @example
 * ```ts
 * const options: WGSLSessionOptions = { extensions: { f16: false }, languages: ['subgroup_id'], uniform: { size: 16384 } }
 * ```
 */
export interface WGSLSessionOptions {
	/** Switches each named extension off when `false`. */
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
	/** Lists the WGSL language extensions available on the host. */
	readonly languages?: ReadonlySet<string> | readonly string[]
	/** Configures the uniform slab. */
	readonly uniform?: { readonly size?: number }
	/** Configures the session's tracer. */
	readonly trace?: WGSLTraceOptions
}

/**
 * Prepares programs on a borrowed device and opens batches of dispatches.
 *
 * @example
 * ```ts
 * const session: WGSLSessionInterface = createWGSLSession(device)
 * ```
 */
export interface WGSLSessionInterface {
	/** Holds the borrowed device. */
	readonly device: GPUDevice
	/** Reports whether each extension is active on this session. */
	readonly extensions: Readonly<Record<WGSLExtension, boolean>>
	/** Reports whether each WGSL language extension is active on this session. */
	readonly languages: Readonly<Record<WGSLLanguage, boolean>>
	/** Reports the device's subgroup size bounds when `'subgroups'` is active, or `undefined` otherwise. */
	readonly subgroup: Required<WGSLSubgroupRange> | undefined
	/** Reports the session's lifecycle status. */
	readonly status: WGSLSessionStatus
	/**
	 * Holds the trace of the last settled traced batch, or `undefined` when tracing is `'off'` or no
	 * traced batch has settled.
	 */
	readonly trace: WGSLTraceRecord | undefined
	/** Prepares a program as a statement on the session's device. */
	prepare<S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap>(
		program: WGSLProgram<S, F, O>,
		options?: WGSLPrepareOptions<O>,
	): Promise<WGSLStatementInterface<S, F, O>>
	/** Opens the session's one batch. */
	batch(): WGSLBatchInterface
	/** Releases every resource the session created, leaving the device open. */
	destroy(): Promise<void>
}

/**
 * Holds a statement's storage bind group for one set of slot buffers.
 *
 * @example
 * ```ts
 * const binding: WGSLBinding<typeof slots, { rows: 'u32' }> = statement.bind({ destination: { buffer } })
 * ```
 */
export interface WGSLBinding<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = WGSLOverrideMap,
> {
	/** Holds the statement the binding belongs to. */
	readonly statement: WGSLStatementInterface<S, F, O>
	/** Holds the storage bind group. */
	readonly group: GPUBindGroup
}

/**
 * Holds one level of a statement's bind cache: the next level for each slot's buffer, offset, and size, and the binding a complete path reaches.
 *
 * @remarks
 * Level `N` keys slot `N`'s range, so a path of one entry per slot ends at the node whose `binding`
 * is set; every inner node's `binding` is `undefined`. The outer `WeakMap` lets a buffer's entries
 * leave with the buffer.
 *
 * @example
 * ```ts
 * const node: WGSLBindingNode<typeof slots, { rows: 'u32' }> = { next: new WeakMap(), binding: undefined }
 * ```
 */
export interface WGSLBindingNode<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = WGSLOverrideMap,
> {
	/** Maps each slot buffer, then its byte offset, then its byte size, to the next level. */
	readonly next: WeakMap<GPUBuffer, Map<number, Map<number, WGSLBindingNode<S, F, O>>>>
	/** Holds the binding a complete path reaches, or `undefined` on an inner level. */
	readonly binding: WGSLBinding<S, F, O> | undefined
}

/**
 * Runs one prepared program on its session's device.
 *
 * @example
 * ```ts
 * const statement: WGSLStatementInterface<typeof slots, { rows: 'u32' }> = await session.prepare(program)
 * ```
 */
export interface WGSLStatementInterface<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = WGSLOverrideMap,
> {
	/** Holds the prepared program. */
	readonly program: WGSLProgram<S, F, O>
	/** Holds the compute pipeline. */
	readonly pipeline: GPUComputePipeline
	/** Holds the uniform bind group over the session's slab. */
	readonly uniform: GPUBindGroup
	/** Binds one buffer range to each slot. */
	bind(buffers: { readonly [K in keyof S]: GPUBufferBinding }): WGSLBinding<S, F, O>
	/** Dispatches the statement once and resolves when the device finishes it. */
	execute(
		binding: WGSLBinding<S, F, O>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
		signal?: AbortSignal,
	): Promise<void>
}

/**
 * Configures a statement: its program, its compute pipeline, its storage bind-group layout, its uniform bind group, and its session guard.
 *
 * @remarks
 * `layout` is the `@group(0)` storage layout the pipeline was created with, `uniform` is the
 * session's `@group(1)` bind group over the slab for the program's struct size, and `check` throws
 * when the owning session has failed or been destroyed.
 *
 * @example
 * ```ts
 * const options: WGSLStatementOptions<typeof slots, { rows: 'u32' }> = { program, pipeline, layout, uniform, check }
 * ```
 */
export interface WGSLStatementOptions<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = WGSLOverrideMap,
> {
	/** Holds the prepared program. */
	readonly program: WGSLProgram<S, F, O>
	/** Holds the compute pipeline. */
	readonly pipeline: GPUComputePipeline
	/** Holds the storage bind-group layout of the pipeline's `@group(0)`. */
	readonly layout: GPUBindGroupLayout
	/** Holds the uniform bind group of the pipeline's `@group(1)`. */
	readonly uniform: GPUBindGroup
	/** Throws when the session is failed or destroyed. */
	readonly check: () => void
}

/**
 * Locates a byte range's start inside a buffer.
 *
 * @remarks
 * `offset` defaults to `0` and must be a non-negative safe multiple of 4 bytes. A slice carries no
 * length; the operation that takes it supplies the byte count.
 *
 * @example
 * ```ts
 * const slice: WGSLSlice = { buffer, offset: 256 }
 * ```
 */
export interface WGSLSlice {
	/** Holds the buffer the range sits in. */
	readonly buffer: GPUBuffer
	/** Holds the range's byte offset from the buffer's start. Default: `0`. */
	readonly offset?: number
}

/**
 * Locates a bounded byte range inside a buffer for a coalesced batch read.
 *
 * @remarks
 * Extends `WGSLSlice` with `size`. `offset` defaults to `0` and must be a non-negative safe
 * multiple of 4 bytes, and `size` must be a safe multiple of 4 bytes and at least 4.
 *
 * @example
 * ```ts
 * const span: WGSLSpan = { buffer, offset: 0, size: 256 }
 * ```
 */
export interface WGSLSpan extends WGSLSlice {
	/** Holds the byte count to read. */
	readonly size: number
}

/**
 * Locates one copied span inside a coalesced staging buffer.
 *
 * @example
 * ```ts
 * const range: WGSLReadRange = { offset: 0, size: 256 }
 * ```
 */
export interface WGSLReadRange {
	/** Holds the span's byte offset inside the staging buffer. */
	readonly offset: number
	/** Holds the span's byte count. */
	readonly size: number
}

/**
 * Holds one pending read a batch recorded: its staging buffer, its mapped byte size, its copied ranges, and its promise callbacks.
 *
 * @example
 * ```ts
 * const read: WGSLRead = { buffer, size: 256, ranges: [{ offset: 0, size: 256 }], resolve, reject }
 * ```
 */
export interface WGSLRead {
	/** Holds the staging buffer the batch copies the read spans into. */
	readonly buffer: GPUBuffer
	/** Holds the mapped byte count across all ranges in this read. */
	readonly size: number
	/** Lists each copied span's offset and size inside `buffer`, in caller order. */
	readonly ranges: readonly WGSLReadRange[]
	/** Resolves the caller's read promise with one owned `ArrayBuffer` per range. */
	readonly resolve: (buffers: readonly ArrayBuffer[]) => void
	/** Rejects the caller's read promise with the failure that aborted or faulted the batch. */
	readonly reject: (reason: WGSLError) => void
}

/**
 * Records dispatches, writes, copies, clears, and reads into one or more submissions.
 *
 * @remarks
 * Each `write`, `copy`, `clear`, `read`, and `flush` ends the open compute pass, and the next
 * `encode` begins a fresh one, so the commands run in the order the batch recorded them.
 *
 * @example
 * ```ts
 * const batch: WGSLBatchInterface = session.batch()
 * ```
 */
export interface WGSLBatchInterface {
	/** Reports whether the batch has been submitted. */
	readonly submitted: boolean
	/**
	 * Holds the trace of the batch after it settles, or `undefined` before settlement, when aborted
	 * before submission, on fault, or when tracing is `'off'`.
	 */
	readonly trace: WGSLTraceRecord | undefined
	/** Records one dispatch of a bound statement. */
	encode<S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap>(
		binding: WGSLBinding<S, F, O>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
	): void
	/** Records a copy of a buffer range and resolves to its bytes after submission. */
	read(buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer>
	/** Records copies of one or more buffer spans into one coalesced staging buffer and resolves to their bytes after submission. */
	read(spans: readonly WGSLSpan[]): Promise<readonly ArrayBuffer[]>
	/**
	 * Uploads caller bytes into `destination`, ordered after earlier recorded commands on the batch.
	 *
	 * @remarks
	 * Flushes earlier recorded commands before invoking `GPUQueue.writeBuffer` so subsequent
	 * dispatches and copies observe the uploaded bytes in recording order. Issuing a `batch.write`
	 * call at segment start before dispatches, copies, or clears avoids flushing an empty command
	 * encoder. Callers that need a
	 * subrange slice their typed array with `subarray` or construct a `Uint8Array`/`DataView` view
	 * over the `ArrayBuffer` without copying. The destination buffer needs `WGSL_USAGE.destination`,
	 * `destination.offset` defaults to `0` and must be a non-negative safe multiple of 4, and
	 * `bytes.byteLength` must be a safe multiple of 4 and at least 4 and fit inside the buffer.
	 * Thrown with code `ARGUMENT` for a malformed slice, byte source, offset, or byte length; with
	 * code `VALIDATION` when the batch is `submitted` or `aborted`; with code `DESTROYED` when the
	 * session is destroyed; and with the failure's own code when the session has failed.
	 *
	 * @param destination - The buffer and byte offset to write into
	 * @param bytes - The caller bytes to upload
	 */
	write(destination: WGSLSlice, bytes: WGSLByteSource): void
	/**
	 * Records a buffer-to-buffer copy of `size` bytes from `source` to `destination` outside any compute pass.
	 *
	 * @remarks
	 * Mirrors `GPUCommandEncoder.copyBufferToBuffer`. The source buffer needs `WGSL_USAGE.source`, the
	 * destination buffer needs `WGSL_USAGE.destination`, and the two must be distinct buffers. Default:
	 * `0` for each slice's `offset`. Thrown when a slice is not an object, a buffer lacks its usage,
	 * both slices hold one buffer, an offset is not a non-negative safe multiple of 4, `size` is not a
	 * safe multiple of 4 and at least 4, or either range passes its buffer's end, with code `ARGUMENT`.
	 * Thrown when the batch is `submitted` or `aborted`, with code `VALIDATION`. Thrown when the
	 * session is destroyed, with code `DESTROYED`, and when the session has failed, with the failure's
	 * own code.
	 *
	 * @param source - The buffer and byte offset to copy from
	 * @param destination - The buffer and byte offset to copy to
	 * @param size - The byte count to copy
	 */
	copy(source: WGSLSlice, destination: WGSLSlice, size: number): void
	/**
	 * Records a zero fill of a range of `buffer` outside any compute pass.
	 *
	 * @remarks
	 * Mirrors `GPUCommandEncoder.clearBuffer`. The buffer needs `WGSL_USAGE.destination`. Default: `0`
	 * for `offset`, and `buffer.size - offset` for `size`, so `clear(buffer)` zeroes the whole buffer.
	 * Thrown when the buffer lacks its usage, `offset` is not a non-negative safe multiple of 4, the
	 * resolved size is not a safe multiple of 4 and at least 4, or the range passes the buffer's end,
	 * with code `ARGUMENT`; `clear(buffer, buffer.size)` resolves a size of `0` and throws with code
	 * `ARGUMENT`. Thrown when the batch is `submitted` or `aborted`, with code `VALIDATION`. Thrown
	 * when the session is destroyed, with code `DESTROYED`, and when the session has failed, with the
	 * failure's own code.
	 *
	 * @param buffer - The buffer to zero
	 * @param offset - The byte offset where the zero fill starts
	 * @param size - The byte count to zero
	 */
	clear(buffer: GPUBuffer, offset?: number, size?: number): void
	/**
	 * Submits the commands recorded after the batch opened or after the previous flush, outside any
	 * open compute pass, and continues on a fresh encoder.
	 *
	 * @remarks
	 * Uploads and clears the uniform slab beside the encoder submission so a long batch can flush at
	 * chunk boundaries while settling once at `execute`. When nothing was recorded after the batch
	 * opened or after the previous `flush`, it returns without submitting. Thrown when the batch is
	 * `submitted` or `aborted`, with code `VALIDATION`; when the session is destroyed, with code
	 * `DESTROYED`; and when the session has failed, with the failure's own code.
	 */
	flush(): void
	/** Hands the recorded commands to the device queue. */
	submit(): void
	/** Submits the batch and resolves when the device finishes it. */
	execute(signal?: AbortSignal): Promise<void>
	/** Discards the unsubmitted commands and rejects pending reads. */
	abort(): void
}

/**
 * Configures a batch: the session's slab and the session hooks the batch reports its lifecycle to.
 *
 * @remarks
 * `check` throws when the session can no longer run commands. `lease` hands out a staging buffer of
 * at least `size` bytes and `restore` takes it back. `release` frees the session's open-batch slot
 * when the batch is submitted or aborted. `fail` records a submitted batch's device failure as the
 * session's terminal failure. `track` registers a settling promise that `destroy` waits for; the
 * promise never rejects. `trace` sets the tracer's mode and pass capacity. `queries` and
 * `timestamps` are the session's timestamp query set and the buffer it resolves into, both
 * `undefined` when tracing is `'off'` or the device lacks `'timestamp-query'`. `record` receives a
 * traced batch's record when the batch settles.
 *
 * @example
 * ```ts
 * const batch = new WGSLBatch(device, {
 * 	slab,
 * 	check,
 * 	lease,
 * 	restore,
 * 	release,
 * 	fail,
 * 	track,
 * 	trace: { mode: 'off', capacity: 512 },
 * 	queries: undefined,
 * 	timestamps: undefined,
 * 	record,
 * })
 * ```
 */
export interface WGSLBatchOptions {
	/** Holds the session's uniform slab. */
	readonly slab: WGSLSlabInterface
	/** Throws when the session is failed or destroyed. */
	readonly check: () => void
	/** Hands out an idle staging buffer of at least `size` bytes. */
	readonly lease: (size: number) => GPUBuffer
	/** Takes back a staging buffer `lease` handed out. */
	readonly restore: (buffer: GPUBuffer) => void
	/** Frees the session's open-batch slot. */
	readonly release: (batch: WGSLBatchInterface) => void
	/** Records a submitted batch's device failure as the session's terminal failure. */
	readonly fail: (error: WGSLError) => void
	/** Registers a promise that settles when the batch's device work and reads finish. */
	readonly track: (work: Promise<unknown>) => void
	/** Holds the tracer's mode and the most passes one batch records. */
	readonly trace: Required<WGSLTraceOptions>
	/** Holds the session's timestamp query set, or `undefined` when the batch records no GPU time. */
	readonly queries: GPUQuerySet | undefined
	/** Holds the buffer the query set resolves into, or `undefined` when the batch records no GPU time. */
	readonly timestamps: GPUBuffer | undefined
	/** Receives a traced batch's record when the batch settles. */
	readonly record: (record: WGSLTraceRecord) => void
}

/**
 * Configures a uniform slab: the uniform buffer it uploads to and its byte capacity.
 *
 * @remarks
 * `buffer` must carry the `uniform` and `destination` usages, and `capacity` must not pass its
 * size.
 *
 * @example
 * ```ts
 * const options: WGSLSlabOptions = { buffer, capacity: 65536 }
 * ```
 */
export interface WGSLSlabOptions {
	/** Holds the uniform buffer the slab uploads to. */
	readonly buffer: GPUBuffer
	/** Holds the slab's byte capacity. */
	readonly capacity: number
}

/**
 * Packs each dispatch's uniform values at aligned offsets and uploads them in one write.
 *
 * @example
 * ```ts
 * const slab: WGSLSlabInterface = new WGSLSlab(device, { buffer, capacity: 65536 })
 * ```
 */
export interface WGSLSlabInterface {
	/** Holds the slab's byte capacity. */
	readonly capacity: number
	/** Reports the byte length the written values span. */
	readonly used: number
	/** Writes one dispatch's values and returns their byte offset, or `undefined` when full. */
	write<F extends WGSLFieldMap>(struct: WGSLStruct<F>, values: WGSLValueMap<F>): number | undefined
	/** Uploads the written values to the slab's buffer. */
	upload(): void
	/** Empties the slab for the next batch. */
	clear(): void
}

/**
 * Names how much a session's tracer records.
 *
 * @remarks
 * `'off'` records nothing and costs the default path nothing. `'pass'` records one record per compute
 * pass. `'statement'` records one compute pass per dispatch and totals them by program name.
 *
 * @example
 * ```ts
 * const mode: WGSLTraceMode = 'pass'
 * ```
 */
export type WGSLTraceMode = (typeof WGSL_TRACE_MODES)[number]

/**
 * Configures a session's tracer.
 *
 * @remarks
 * `mode` defaults to `'off'`. `capacity` defaults to `512` and is bounded by `2048` (each compute
 * pass uses two entries of WebGPU's 4096-entry timestamp query set); any pass past `capacity`
 * increments `WGSLTraceRecord.dropped`.
 *
 * @example
 * ```ts
 * const options: WGSLTraceOptions = { mode: 'pass', capacity: 256 }
 * ```
 */
export interface WGSLTraceOptions {
	/** Names how much the tracer records. Default: `'off'`. */
	readonly mode?: WGSLTraceMode
	/** Holds the most passes one submission records (1 to 2048). Default: `512`. */
	readonly capacity?: number
}

/**
 * Names what ended a compute pass.
 *
 * @example
 * ```ts
 * const cause: WGSLTraceCause = 'flush'
 * ```
 */
export type WGSLTraceCause = (typeof WGSL_TRACE_CAUSES)[number]

/**
 * Records one compute pass of a submission: its dispatches, its pipeline switches, what ended it, and its GPU time.
 *
 * @remarks
 * `index` counts the submission's passes from `0`. `duration` is in nanoseconds and is `undefined`
 * when the device lacks `'timestamp-query'` or when timestamp readback fails.
 *
 * @example
 * ```ts
 * const pass: WGSLTracePass = { index: 0, dispatches: 12, switches: 3, cause: 'read', duration: 48_000 }
 * ```
 */
export interface WGSLTracePass {
	/** Holds the pass's position in the submission, from `0`. */
	readonly index: number
	/** Counts the dispatches the pass holds. */
	readonly dispatches: number
	/** Counts the pipeline switches inside the pass. */
	readonly switches: number
	/** Names what ended the pass. */
	readonly cause: WGSLTraceCause
	/** Holds the pass's GPU time in nanoseconds, or `undefined` when the device lacks `'timestamp-query'` or readback fails. */
	readonly duration?: number
}

/**
 * Totals the dispatches of one program inside a submission.
 *
 * @remarks
 * `name` is the program's name. `duration` is in nanoseconds and is `undefined` when `mode` is
 * `'pass'`, when the device lacks `'timestamp-query'`, when timestamp readback fails, or when every
 * pass for that program exceeded `capacity`; when `dropped > 0`, it sums only the passes recorded
 * within `capacity`.
 *
 * @example
 * ```ts
 * const statement: WGSLTraceStatement = { name: 'sumPartials', dispatches: 40, switches: 0, duration: 910_000 }
 * ```
 */
export interface WGSLTraceStatement {
	/** Names the program. */
	readonly name: string
	/** Counts the program's dispatches. */
	readonly dispatches: number
	/** Counts the times the program's pipeline replaced another inside a pass. */
	readonly switches: number
	/** Holds the program's GPU time in nanoseconds for recorded `'statement'` passes, or `undefined` otherwise. */
	readonly duration?: number
}

/**
 * Holds the trace of one settled traced batch.
 *
 * @remarks
 * `passes` lists the recorded compute passes in recording order and `statements` totals the
 * dispatches by program name. `dropped` counts the passes past the tracer's `capacity`. `bytes`
 * counts the bytes the batch's copies, clears, writes, and reads moved.
 *
 * @example
 * ```ts
 * const record: WGSLTraceRecord = {
 * 	mode: 'pass',
 * 	flushes: 0,
 * 	dispatches: 12,
 * 	copies: 0,
 * 	clears: 0,
 * 	writes: 0,
 * 	bytes: 0,
 * 	switches: 3,
 * 	dropped: 0,
 * 	passes: [],
 * 	statements: [],
 * }
 * ```
 */
export interface WGSLTraceRecord {
	/** Names the mode the record was taken in. */
	readonly mode: Exclude<WGSLTraceMode, 'off'>
	/** Counts slab flushes and explicit `flush` calls that split the submission. */
	readonly flushes: number
	/** Counts the dispatches. */
	readonly dispatches: number
	/** Counts the buffer-to-buffer copies. */
	readonly copies: number
	/** Counts the buffer clears. */
	readonly clears: number
	/** Counts the ordered buffer writes. */
	readonly writes: number
	/** Counts the bytes copied, cleared, written, and read. */
	readonly bytes: number
	/** Counts the pipeline switches across all passes. */
	readonly switches: number
	/** Counts the passes past the tracer's capacity. */
	readonly dropped: number
	/** Lists the recorded compute passes in recording order. */
	readonly passes: readonly WGSLTracePass[]
	/** Totals the dispatches by program name. */
	readonly statements: readonly WGSLTraceStatement[]
}

/**
 * Names the combining operation of a reduction or scan.
 *
 * @example
 * ```ts
 * const operation: WGSLReduceOperation = 'sum'
 * ```
 */
export type WGSLReduceOperation = (typeof WGSL_REDUCE_OPERATIONS)[number]

/**
 * Names an element type a reduction fragment can reduce.
 *
 * @example
 * ```ts
 * const element: WGSLReduceElement = 'vec4f'
 * ```
 */
export type WGSLReduceElement = (typeof WGSL_REDUCE_ELEMENTS)[number]

/**
 * Holds a partition width supported by `createWGSLReduce`, `createWGSLButterfly`, `createWGSLMonoidReduce`, `createWGSLSort`, and `createWGSLPairSort`.
 *
 * @example
 * ```ts
 * const width: WGSLReduceWidth = 32
 * ```
 */
export type WGSLReduceWidth = (typeof WGSL_REDUCE_WIDTHS)[number]

/**
 * Carries the input `createWGSLReduce` builds a reduction fragment from.
 *
 * @remarks
 * `'and'`, `'or'`, and `'xor'` take `'u32'` or `'i32'` only; `createWGSLReduce` refuses
 * floating-point elements with them under code `ARGUMENT`. `width` defaults to `workgroup` and
 * must not exceed `workgroup`. When `reordered` is `false` (the default), the base tree keeps all
 * partition lanes active and the exact subgroup butterfly uses no synthetic identity; when
 * `reordered` is `true`, the subgroup collective variant seeds its cross-subgroup fold from lane 0
 * without synthetic identity constants, preserving `±Infinity` and `-0.0`.
 *
 * @example
 * ```ts
 * const input: WGSLReduceInput = { workgroup: 256, width: 32, operation: 'max', element: 'f32' }
 * ```
 */
export interface WGSLReduceInput {
	/** Names the fragment. Default: a name built from `operation`, `element`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the reduction needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width reduced independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Names the combining operation. */
	readonly operation: WGSLReduceOperation
	/** Names the element type reduced. */
	readonly element: WGSLReduceElement
	/** Permits subgroup reordering during reduction when `true`; keeps a fixed binary tree combine order when `false`. Default: `false`. */
	readonly reordered?: boolean
}

/**
 * Carries the input `createWGSLButterfly` builds an ascending XOR butterfly reduction fragment from.
 *
 * @remarks
 * `operation` is required (`'and'`, `'or'`, and `'xor'` take `'u32'` or `'i32'` only;
 * `createWGSLButterfly` refuses floating-point elements with them under code `ARGUMENT`). `width`
 * defaults to `workgroup` and must not exceed `workgroup`. Both the default shared-memory body and
 * the `subgroups` variant combine canonical `(lower, upper)` lane pairs at each ascending power-of-two
 * stride (`1..width / 2`) gated by `lanes >= stride * 2u`.
 *
 * @example
 * ```ts
 * const input: WGSLButterflyInput = { workgroup: 64, width: 16, operation: 'sum', element: 'f32' }
 * ```
 */
export interface WGSLButterflyInput {
	/** Names the fragment. Default: a name built from `operation`, `element`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the butterfly reduction needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the maximum power-of-two lane span reduced inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Names the combining operation. */
	readonly operation: WGSLReduceOperation
	/** Names the element type reduced. */
	readonly element: WGSLReduceElement
}

/**
 * Names the selecting operation of an arg-reduction.
 *
 * @example
 * ```ts
 * const operation: WGSLArgReduceOperation = 'max'
 * ```
 */
export type WGSLArgReduceOperation = (typeof WGSL_ARG_REDUCE_OPERATIONS)[number]

/**
 * Carries the input `createWGSLArgReduce` builds an index-of-extreme fragment from.
 *
 * @remarks
 * A tie resolves to the lowest index.
 *
 * @example
 * ```ts
 * const input: WGSLArgReduceInput = { workgroup: 128, operation: 'max', element: 'f32' }
 * ```
 */
export interface WGSLArgReduceInput {
	/** Names the fragment. Default: a name built from `operation`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the reduction needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names whether the largest or the smallest value wins. */
	readonly operation: WGSLArgReduceOperation
	/** Names the element type compared. */
	readonly element: WGSLScalar
}

/**
 * Carries the input `createWGSLScan` builds a workgroup scan fragment from.
 *
 * @remarks
 * `'and'`, `'or'`, and `'xor'` take `'u32'` or `'i32'` only; `createWGSLScan` refuses `'f32'` with
 * them under code `ARGUMENT`. For `'f32'` `'sum'` scans, subgroup reordering attaches only when
 * `reordered` is `true`.
 *
 * @example
 * ```ts
 * const input: WGSLScanInput = { workgroup: 256, element: 'u32', exclusive: true }
 * ```
 */
export interface WGSLScanInput {
	/** Names the fragment. Default: a name built from `reverse`, `exclusive`, `operation`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the scan needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the combining operation. Default: `'sum'`. */
	readonly operation?: WGSLReduceOperation
	/** Names the element type scanned. */
	readonly element: WGSLScalar
	/** Omits each lane's own input from its scan result when `true`; includes it when `false`. Default: `false`. */
	readonly exclusive?: boolean
	/** Scans from the last lane toward lane 0 when `true`; scans from lane 0 upward when `false`. Default: `false`. */
	readonly reverse?: boolean
	/** Permits subgroup reordering on floating-point scans when `true`; keeps Blelloch tree order when `false`. Default: `false`. */
	readonly reordered?: boolean
}

/**
 * Carries the input `createWGSLBroadcast` builds a workgroup-broadcast fragment from.
 *
 * @example
 * ```ts
 * const input: WGSLBroadcastInput = { workgroup: 64, element: 'f32' }
 * ```
 */
export interface WGSLBroadcastInput {
	/** Names the fragment. Default: a name built from `element` and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the broadcast needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the element type broadcast. */
	readonly element: WGSLScalar
}

/**
 * Names the sort direction of a workgroup sort or key-index pair sort.
 *
 * @example
 * ```ts
 * const order: WGSLSortOrder = 'ascending'
 * ```
 */
export type WGSLSortOrder = (typeof WGSL_SORT_ORDERS)[number]

/**
 * Carries the input `createWGSLSort` builds a workgroup sort fragment from.
 *
 * @remarks
 * `width` defaults to `workgroup` and must not exceed `workgroup`.
 *
 * @example
 * ```ts
 * const input: WGSLSortInput = { workgroup: 128, order: 'ascending', element: 'u32' }
 * ```
 */
export interface WGSLSortInput {
	/** Names the fragment. Default: a name built from `order`, `element`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the sort needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width sorted independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Names the sort direction. */
	readonly order: WGSLSortOrder
	/** Names the element type sorted. */
	readonly element: WGSLScalar
}

/**
 * Carries the input `createWGSLPairSort` builds a workgroup key-index pair sort fragment from.
 *
 * @remarks
 * Equal keys resolve ties by ascending `u32` index. `width` defaults to `workgroup` and must not
 * exceed `workgroup`.
 *
 * @example
 * ```ts
 * const input: WGSLPairSortInput = { workgroup: 128, order: 'descending', element: 'f32' }
 * ```
 */
export interface WGSLPairSortInput {
	/** Names the fragment. Default: a name built from `order`, `element`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the sort needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width sorted independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Names the sort direction for keys. */
	readonly order: WGSLSortOrder
	/** Names the key element type sorted beside each `u32` index. */
	readonly element: WGSLScalar
}

/**
 * Names the online monoid state a monoid reduction merges.
 *
 * @example
 * ```ts
 * const monoid: WGSLMonoid = 'exp'
 * ```
 */
export type WGSLMonoid = (typeof WGSL_MONOIDS)[number]

/**
 * Describes one online monoid state layout shared by `createWGSLMonoidReduce` and `createWGSLMonoidScan`.
 *
 * @remarks
 * Associates each `WGSLMonoid` key with its fragment title tag (`tag`), helper fragment
 * (`fragment`), WGSL state struct name (`state`), and ordered field names (`fields`).
 *
 * @example
 * ```ts
 * const layout: WGSLMonoidLayout = WGSL_MONOID_LAYOUTS.exp
 * ```
 */
export interface WGSLMonoidLayout {
	/** Holds the title-cased suffix used in generated fragment stems. */
	readonly tag: string
	/** Holds the fragment declaring the state struct, empty constructor, and merge helper. */
	readonly fragment: WGSLFragment
	/** Holds the WGSL struct identifier for this monoid state. */
	readonly state: string
	/** Lists the scalar struct field names in constructor order. */
	readonly fields: readonly string[]
}

/**
 * Carries the input `createWGSLMonoidReduce` builds an online monoid reduction fragment from.
 *
 * @remarks
 * `width` defaults to `workgroup` and must not exceed `workgroup`.
 *
 * @example
 * ```ts
 * const input: WGSLMonoidReduceInput = { workgroup: 64, monoid: 'exp' }
 * ```
 */
export interface WGSLMonoidReduceInput {
	/** Names the fragment. Default: a name built from `monoid`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the reduction needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width reduced independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Names the online monoid state reduced (`'exp'`, `'moments'`, `'compensated'`, `'affine'`, or `'decay'`). */
	readonly monoid: WGSLMonoid
}

/**
 * Carries the input `createWGSLTranspose` builds a tiled transpose fragment from.
 *
 * @remarks
 * The returned fragment's `workgroup` guard holds the invocation count its tile needs (256 for both `16` and `32` tiles).
 *
 * @example
 * ```ts
 * const input: WGSLTransposeInput = { tile: 16, element: 'f32' }
 * ```
 */
export interface WGSLTransposeInput {
	/** Names the fragment. Default: a name built from `element` and `tile`. */
	readonly name?: string
	/** Holds the tile's side length in elements. */
	readonly tile: WGSLTileSize
	/** Names the element type transposed. */
	readonly element: WGSLScalar
}

/**
 * Holds a bin count supported by `createWGSLHistogram`.
 *
 * @example
 * ```ts
 * const bins: WGSLHistogramSize = 64
 * ```
 */
export type WGSLHistogramSize = (typeof WGSL_HISTOGRAM_SIZES)[number]

/**
 * Carries the input `createWGSLCompact` builds a workgroup stream-compaction fragment from.
 *
 * @remarks
 * The emitted function returns each lane's `0`-based exclusive `offset` count of preceding kept
 * lanes and the workgroup-wide `total` count of kept lanes. Every lane receives the same `total`
 * value (the `sgCount` value when `num_subgroups == 1` on the 1D ballot path, or a
 * `workgroupUniformLoad` read otherwise). Because WGSL static uniformity analysis taints a
 * returned `struct` carrying a per-lane `offset` field, callers branching before a barrier must
 * reload the `total` count through a `workgroupUniformLoad` call, or pair with the `WGSL_JOIN`
 * fragment or the `createWGSLBroadcast` factory.
 *
 * @example
 * ```ts
 * const input: WGSLCompactInput = { workgroup: 256 }
 * ```
 */
export interface WGSLCompactInput {
	/** Names the fragment. Default: a name built from `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the compaction needs. */
	readonly workgroup: WGSLWorkgroup
}

/**
 * Carries the input `createWGSLPartition` builds a workgroup stable-partition fragment from.
 *
 * @remarks
 * The emitted function returns each lane's stable output `offset` index and the workgroup-wide
 * `pivot` count separating kept lanes (`0 .. pivot - 1`) from unkept lanes
 * (`pivot .. workgroup - 1`). Every lane receives the same `pivot` value (the `sgCount` value when
 * `num_subgroups == 1` on the 1D ballot path, or a `workgroupUniformLoad` read otherwise). Because
 * WGSL static uniformity analysis taints a returned `struct` carrying a per-lane `offset` field,
 * callers branching before a barrier must reload the `pivot` count through a
 * `workgroupUniformLoad` call, or pair with the `WGSL_JOIN` fragment or the `createWGSLBroadcast`
 * factory.
 *
 * @example
 * ```ts
 * const input: WGSLPartitionInput = { workgroup: 256 }
 * ```
 */
export interface WGSLPartitionInput {
	/** Names the fragment. Default: a name built from `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the partition needs. */
	readonly workgroup: WGSLWorkgroup
}

/**
 * Carries the input `createWGSLHistogram` builds a workgroup histogram fragment from.
 *
 * @remarks
 * Supports bin counts independent of `workgroup`, including `bins` greater than `workgroup`.
 *
 * @example
 * ```ts
 * const input: WGSLHistogramInput = { workgroup: 64, bins: 256 }
 * ```
 */
export interface WGSLHistogramInput {
	/** Names the fragment. Default: a name built from `bins` and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the histogram needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the number of histogram bins allocated in workgroup memory. */
	readonly bins: WGSLHistogramSize
}

/**
 * Carries the input `createWGSLSegmentedScan` builds a workgroup segmented-scan fragment from.
 *
 * @remarks
 * `'and'`, `'or'`, and `'xor'` take `'u32'` or `'i32'` only; `createWGSLSegmentedScan` refuses
 * `'f32'` with them under code `ARGUMENT`. Lane `0` always starts a segment; when `exclusive` is
 * `true`, each segment head receives the operation's identity from `WGSL_REDUCE_IDENTITIES`.
 *
 * @example
 * ```ts
 * const input: WGSLSegmentedScanInput = { workgroup: 256, element: 'f32', exclusive: true }
 * ```
 */
export interface WGSLSegmentedScanInput {
	/** Names the fragment. Default: a name built from `exclusive`, `operation`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the scan needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the combining operation. Default: `'sum'`. */
	readonly operation?: WGSLReduceOperation
	/** Names the element type scanned. */
	readonly element: WGSLScalar
	/** Omits each lane's own input from its segment scan result when `true`; includes it when `false`. Default: `false`. */
	readonly exclusive?: boolean
	/** Permits subgroup reordering on floating-point scans when `true`; keeps deterministic tree order when `false`. Default: `false`. */
	readonly reordered?: boolean
}

/**
 * Carries the input `createWGSLSegmentedReduce` builds a workgroup segmented-reduction fragment from.
 *
 * @remarks
 * `'and'`, `'or'`, and `'xor'` take `'u32'` or `'i32'` only; `createWGSLSegmentedReduce` refuses
 * floating-point elements with them under code `ARGUMENT`. The emitted function delivers each
 * segment's total with `valid: true` at its head lane (`local == 0` or `head == true`) and
 * `valid: false` elsewhere.
 *
 * @example
 * ```ts
 * const input: WGSLSegmentedReduceInput = { workgroup: 256, operation: 'sum', element: 'f32' }
 * ```
 */
export interface WGSLSegmentedReduceInput {
	/** Names the fragment. Default: a name built from `operation`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the reduction needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the combining operation. */
	readonly operation: WGSLReduceOperation
	/** Names the element type reduced. */
	readonly element: WGSLReduceElement
	/** Permits subgroup reordering on floating-point reductions when `true`; keeps deterministic tree order when `false`. Default: `false`. */
	readonly reordered?: boolean
}

/**
 * Carries the input `createWGSLRadixRank` builds a workgroup 4-bit radix-rank fragment from.
 *
 * @remarks
 * The emitted function masks each lane's `digit` to `0..15` and returns its stable sorted `offset`
 * across the workgroup, its `0`-based `rank` within that digit, and the workgroup's total count in
 * `count` for digit `local & 15`.
 *
 * @example
 * ```ts
 * const input: WGSLRadixRankInput = { workgroup: 256 }
 * ```
 */
export interface WGSLRadixRankInput {
	/** Names the fragment. Default: a name built from `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the radix rank needs. */
	readonly workgroup: WGSLWorkgroup
}

/**
 * Carries the input `createWGSLPermute` builds a workgroup lane-gather fragment from.
 *
 * @remarks
 * Each lane gathers the value contributed by lane `min(index, workgroup - 1)`.
 *
 * @example
 * ```ts
 * const input: WGSLPermuteInput = { workgroup: 128, element: 'f32' }
 * ```
 */
export interface WGSLPermuteInput {
	/** Names the fragment. Default: a name built from `element` and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the permute needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the element type gathered across lanes. */
	readonly element: WGSLReduceElement
}

/**
 * Holds a pair of `f32` numbers whose sum `head + tail` represents an extended-precision value.
 *
 * @remarks
 * Mirrors `struct FloatPair { head: f32, tail: f32 }` in `WGSL_EFT` for `WGSL_DOUBLE`,
 * `encodeWGSLDouble`, and `decodeWGSLDouble`. `head` holds the leading `f32` component and `tail`
 * holds the residual `f32` component.
 *
 * @example
 * ```ts
 * const pair: WGSLFloatPair = { head: 1, tail: 0 }
 * ```
 */
export interface WGSLFloatPair {
	/** Holds the leading `f32` component. */
	readonly head: number
	/** Holds the residual `f32` component. */
	readonly tail: number
}

/**
 * Holds a one-dimensional affine transformation `(scale, shift)` representing `x -> scale * x + shift`.
 *
 * @remarks
 * Mirrors `struct AffineState { scale: f32, shift: f32 }` in `WGSL_AFFINE` for
 * `computeWGSLAffine`. `scale` holds the multiplicative factor and `shift` holds the additive
 * offset.
 *
 * @example
 * ```ts
 * const pair: WGSLAffinePair = { scale: 1, shift: 0 }
 * ```
 */
export interface WGSLAffinePair {
	/** Holds the multiplicative factor. */
	readonly scale: number
	/** Holds the additive offset. */
	readonly shift: number
}

/**
 * Carries the input `createWGSLMonoidScan` builds a workgroup online monoid scan fragment from.
 *
 * @remarks
 * Supports all members of `WGSL_MONOIDS` (`'exp'`, `'moments'`, `'compensated'`, `'affine'`, and `'decay'`).
 * The default scan runs in deterministic Blelloch tree order; setting `reordered: true` attaches
 * `subgroups` variants using 3-phase `subgroupShuffleUp` composition with different
 * floating-point parenthesization.
 *
 * @example
 * ```ts
 * const input: WGSLMonoidScanInput = { workgroup: 64, monoid: 'affine' }
 * ```
 */
export interface WGSLMonoidScanInput {
	/** Names the fragment. Default: a name built from `reverse`, `exclusive`, `monoid`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the scan needs. */
	readonly workgroup: WGSLWorkgroup
	/** Names the online monoid state scanned (`'exp'`, `'moments'`, `'compensated'`, `'affine'`, or `'decay'`). */
	readonly monoid: WGSLMonoid
	/** Emits each lane's exclusive prefix when `true` and its inclusive prefix when `false`. Default: `false`. */
	readonly exclusive?: boolean
	/** Scans from the last lane toward lane 0 when `true`; scans from lane 0 upward when `false`. Default: `false`. */
	readonly reverse?: boolean
	/** Permits subgroup reordering when `true`; keeps deterministic Blelloch tree order when `false`. Default: `false`. */
	readonly reordered?: boolean
}

/**
 * Carries the input `createWGSLHadamard` builds a workgroup Fast Walsh-Hadamard Transform fragment from.
 *
 * @remarks
 * `width` defaults to `workgroup` and must not exceed `workgroup`; when `width < workgroup`, each
 * contiguous `width`-lane partition transforms independently using `lane = local & (width - 1)`.
 * Attaches a `linear: true` `subgroups` variant executing intra-subgroup butterfly stages in
 * registers through `subgroupShuffleXor` (`0` barriers when `subgroup_size >= width`).
 *
 * @example
 * ```ts
 * const input: WGSLHadamardInput = { workgroup: 64, width: 64 }
 * ```
 */
export interface WGSLHadamardInput {
	/** Names the fragment. Default: a name built from `normalized`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the transform needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width transformed independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Divides output elements by `sqrt(width)` for an orthonormal transform when `true`; leaves unscaled sums/differences when `false`. Default: `true`. */
	readonly normalized?: boolean
}

/**
 * Holds a contractive semi-log affine transition `(decay, shift)` representing `x -> exp(decay) * x + shift`.
 *
 * @remarks
 * Mirrors `struct DecayState { decay: f32, shift: f32 }` in `WGSL_AFFINE` for `computeWGSLDecay`
 * and `'decay'` monoid fragments. `decay` must satisfy `decay <= 0` (`-Infinity` is accepted as
 * a full reset, while `NaN` and positive values are refused), and `shift` holds the additive bias.
 *
 * @example
 * ```ts
 * const pair: WGSLDecayPair = { decay: -0.5, shift: 1 }
 * ```
 */
export interface WGSLDecayPair {
	/** Holds the contractive exponential log-gain (`decay <= 0`). */
	readonly decay: number
	/** Holds the additive bias after scaling. */
	readonly shift: number
}

/**
 * Carries the input `createWGSLFourier` builds a workgroup or partitioned radix-2 discrete Fourier transform fragment from.
 *
 * @remarks
 * `width` defaults to `workgroup` and must not exceed `workgroup`; when `width < workgroup`, each
 * contiguous `width`-lane partition transforms independently. `normalized` defaults to `true`
 * (unitary `1 / sqrt(width)` scaling on both forward and inverse transforms); setting
 * `normalized: false` leaves the forward transform unscaled and scales the inverse by `1 / width`.
 *
 * @example
 * ```ts
 * const input: WGSLFourierInput = { workgroup: 64, width: 64 }
 * ```
 */
export interface WGSLFourierInput {
	/** Names the fragment. Default: a name built from `inverse`, `normalized`, `workgroup`, and `width`. */
	readonly name?: string
	/** Holds the workgroup invocation count the transform needs. */
	readonly workgroup: WGSLWorkgroup
	/** Holds the partition width transformed independently inside each workgroup. Default: `workgroup`. */
	readonly width?: WGSLReduceWidth
	/** Computes the inverse DFT when `true` and the forward DFT when `false`. Default: `false`. */
	readonly inverse?: boolean
	/** Applies unitary `1 / sqrt(width)` scaling when `true`; leaves forward unscaled and scales inverse by `1 / width` when `false`. Default: `true`. */
	readonly normalized?: boolean
}

/**
 * Holds a square matrix side length supported by `createWGSLPolar`.
 *
 * @example
 * ```ts
 * const tile: WGSLPolarSize = 8
 * ```
 */
export type WGSLPolarSize = (typeof WGSL_POLAR_SIZES)[number]

/**
 * Carries the input `createWGSLPolar` builds a workgroup Polar Express matrix orthogonalization fragment from.
 *
 * @remarks
 * `tile` sets the square matrix side length (`8` for a 64-lane workgroup, `16` for a 256-lane
 * workgroup) with column-major lane mapping `column = local / tile` and `row = local % tile`.
 * `stages` sets the compile-time iteration count (`1..12`, default `7`) using
 * `WGSL_POLAR_COEFFICIENTS`.
 *
 * @example
 * ```ts
 * const input: WGSLPolarInput = { tile: 8, stages: 7 }
 * ```
 */
export interface WGSLPolarInput {
	/** Names the fragment. Default: `polar{tile}` when `stages` is `7`, or `polar{tile}Stages{stages}` otherwise. */
	readonly name?: string
	/** Holds the square matrix side length (`8` or `16`). */
	readonly tile: WGSLPolarSize
	/** Sets the quintic orthogonalization stage count (`1..12`). Default: `7`. */
	readonly stages?: number
}
