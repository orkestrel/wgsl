import type {
	WGSL_ACCESSES,
	WGSL_ARG_REDUCE_OPERATIONS,
	WGSL_BITONIC_ORDERS,
	WGSL_ERROR_CODES,
	WGSL_EXTENSIONS,
	WGSL_REDUCE_OPERATIONS,
	WGSL_SCALARS,
	WGSL_SECTION_ROLES,
	WGSL_TILE_SIZES,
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
 * `\n\n` and ending the text with `\n` equals `renderWGSLProgram` for the same program and
 * extensions, and `line` and `end` index that rendered text.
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
	 * Names what produced the section, by role: `'enable'` for the extension directives, the struct's
	 * name for `struct`, `'Dispatch'` for `dispatch`, `'Invocation'` for `invocation`, `'bindings'`
	 * for `bindings`, the fragment's `name` for `fragment`, and the entry's `name` for `entry`.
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
 * Describes a fragment body that replaces the default body when its extension is active.
 *
 * @example
 * ```ts
 * const variant: WGSLVariant = { extension: 'subgroups', source: 'fn total(value: f32) -> f32 { return subgroupAdd(value); }' }
 * ```
 */
export interface WGSLVariant {
	/** Names the extension the variant needs. */
	readonly extension: WGSLExtension
	/** Holds the variant's WGSL text, with the same signatures as the default body. */
	readonly source: string
}

/**
 * Describes a named piece of author-written WGSL text and the fragments it uses.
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
	/** Holds the body that replaces `source` when its extension is active. */
	readonly variant?: WGSLVariant
	/** Holds the exact workgroup invocation count (`x * y * z`) the fragment's shared memory requires, if any. */
	readonly workgroup?: number
}

/**
 * Carries the input `createWGSLFragment` builds a fragment from.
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
	/** Holds the body that replaces `source` when its extension is active. */
	readonly variant?: WGSLVariant
	/** Holds the exact workgroup invocation count (`x * y * z`) the fragment's shared memory requires, if any. */
	readonly workgroup?: number
}

/**
 * Declares one storage slot of a program: its access mode and its array element type.
 *
 * @example
 * ```ts
 * const slot: WGSLSlot = { access: 'read_write', element: 'f32' }
 * ```
 */
export interface WGSLSlot {
	/** Names the slot's access mode. */
	readonly access: WGSLAccess
	/** Names the scalar type of the slot's array elements. */
	readonly element: WGSLScalar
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
 * Describes one compute program: its entry point, its slots, its uniform, and its linked fragments.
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
> {
	/** Names the program. */
	readonly name: string
	/** Declares the program's entry point. */
	readonly entry: WGSLEntry
	/** Declares the program's storage slots. */
	readonly slots: S
	/** Declares the program's uniform. */
	readonly uniform: WGSLUniform<F>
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
export interface WGSLProgramInput<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	/** Names the program. */
	readonly name: string
	/** Declares the program's entry point. */
	readonly entry: WGSLEntry
	/** Declares the program's storage slots. */
	readonly slots: S
	/** Declares the program's uniform. */
	readonly uniform: WGSLUniform<F>
	/** Lists the fragments the entry body calls. Default: none. */
	readonly uses?: readonly WGSLFragment[]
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
 * `open` records dispatches, reads, copies, and clears, `submitted` has handed its commands to the
 * queue, and `aborted` discarded its unsubmitted commands. A `copy` or `clear` on a `submitted` or
 * `aborted` batch throws with code `VALIDATION`.
 *
 * @example
 * ```ts
 * const status: WGSLBatchStatus = 'submitted'
 * ```
 */
export type WGSLBatchStatus = 'open' | 'submitted' | 'aborted'

/**
 * Configures a session's extensions, uniform slab, and batch tracer.
 *
 * @remarks
 * `extensions` switches an extension the device supports off; it never switches one on.
 * `uniform.size` sets the slab's byte capacity. Default: `WGSL_UNIFORM_SIZE`. `trace` enables
 * per-batch recording under `'pass'` or `'statement'` mode and sets pass capacity. The session
 * constructor reads these options through `resolveOptions` and throws with code `ARGUMENT` for an
 * unknown key at any level, an `extensions` value that is not a boolean, a `uniform.size` that is
 * `null` or not a positive safe multiple of 4, a `trace.mode` outside `WGSL_TRACE_MODES`, a
 * `trace.capacity` outside integers 1 to 2048, and an `options` value that is not a record.
 *
 * @example
 * ```ts
 * const options: WGSLSessionOptions = { extensions: { f16: false }, uniform: { size: 16384 } }
 * ```
 */
export interface WGSLSessionOptions {
	/** Switches each named extension off when `false`. */
	readonly extensions?: Partial<Readonly<Record<WGSLExtension, boolean>>>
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
	/** Reports the session's lifecycle status. */
	readonly status: WGSLSessionStatus
	/**
	 * Holds the trace of the last settled traced batch, or `undefined` when tracing is `'off'` or no
	 * traced batch has settled.
	 */
	readonly trace: WGSLTraceRecord | undefined
	/** Prepares a program as a statement on the session's device. */
	prepare<S extends WGSLSlotMap, F extends WGSLFieldMap>(
		program: WGSLProgram<S, F>,
	): Promise<WGSLStatementInterface<S, F>>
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
export interface WGSLBinding<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	/** Holds the statement the binding belongs to. */
	readonly statement: WGSLStatementInterface<S, F>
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
export interface WGSLBindingNode<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	/** Maps each slot buffer, then its byte offset, then its byte size, to the next level. */
	readonly next: WeakMap<GPUBuffer, Map<number, Map<number, WGSLBindingNode<S, F>>>>
	/** Holds the binding a complete path reaches, or `undefined` on an inner level. */
	readonly binding: WGSLBinding<S, F> | undefined
}

/**
 * Runs one prepared program on its session's device.
 *
 * @example
 * ```ts
 * const statement: WGSLStatementInterface<typeof slots, { rows: 'u32' }> = await session.prepare(program)
 * ```
 */
export interface WGSLStatementInterface<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	/** Holds the prepared program. */
	readonly program: WGSLProgram<S, F>
	/** Holds the compute pipeline. */
	readonly pipeline: GPUComputePipeline
	/** Holds the uniform bind group over the session's slab. */
	readonly uniform: GPUBindGroup
	/** Binds one buffer range to each slot. */
	bind(buffers: { readonly [K in keyof S]: GPUBufferBinding }): WGSLBinding<S, F>
	/** Dispatches the statement once and resolves when the device finishes it. */
	execute(
		binding: WGSLBinding<S, F>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
		signal?: AbortSignal,
	): Promise<void>
}

/**
 * Configures a statement: its program, its compute pipeline, its storage bind-group layout, and its uniform bind group.
 *
 * @remarks
 * `layout` is the `@group(0)` storage layout the pipeline was created with, and `uniform` is the
 * session's `@group(1)` bind group over the slab for the program's struct size.
 *
 * @example
 * ```ts
 * const options: WGSLStatementOptions<typeof slots, { rows: 'u32' }> = { program, pipeline, layout, uniform }
 * ```
 */
export interface WGSLStatementOptions<S extends WGSLSlotMap, F extends WGSLFieldMap> {
	/** Holds the prepared program. */
	readonly program: WGSLProgram<S, F>
	/** Holds the compute pipeline. */
	readonly pipeline: GPUComputePipeline
	/** Holds the storage bind-group layout of the pipeline's `@group(0)`. */
	readonly layout: GPUBindGroupLayout
	/** Holds the uniform bind group of the pipeline's `@group(1)`. */
	readonly uniform: GPUBindGroup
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
 * Records dispatches, copies, clears, and reads into one or more submissions.
 *
 * @remarks
 * Each `copy`, `clear`, `read`, and `flush` ends the open compute pass, and the next `encode` begins
 * a new one, so the commands run in the order the batch recorded them.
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
	encode<S extends WGSLSlotMap, F extends WGSLFieldMap>(
		binding: WGSLBinding<S, F>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
	): void
	/** Records a copy of a buffer range and resolves to its bytes after submission. */
	read(buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer>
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
	 * Submits the commands recorded since the batch opened or since the previous flush, outside any
	 * open compute pass, and continues on a fresh encoder.
	 *
	 * @remarks
	 * Uploads and clears the uniform slab beside the encoder submission so a long batch can flush at
	 * chunk boundaries while settling once at `execute`. When nothing was recorded since the batch
	 * opened or since the previous `flush`, it returns without submitting. Thrown when the batch is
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
 * Holds one read a batch recorded: the staging buffer its copy lands in, its byte count, and the caller's promise.
 *
 * @example
 * ```ts
 * const read: WGSLRead = [staging, 256, Promise.withResolvers<ArrayBuffer>()]
 * ```
 */
export type WGSLRead = readonly [
	staging: GPUBuffer,
	size: number,
	result: PromiseWithResolvers<ArrayBuffer>,
]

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
export type WGSLTraceCause = 'copy' | 'clear' | 'read' | 'flush' | 'statement' | 'submit'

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
 * counts the bytes the batch's copies, clears, and reads moved.
 *
 * @example
 * ```ts
 * const record: WGSLTraceRecord = {
 * 	mode: 'pass',
 * 	flushes: 0,
 * 	dispatches: 12,
 * 	copies: 0,
 * 	clears: 0,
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
	/** Counts the bytes copied, cleared, and read. */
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
 * Names the combining operation of a reduction.
 *
 * @example
 * ```ts
 * const operation: WGSLReduceOperation = 'sum'
 * ```
 */
export type WGSLReduceOperation = (typeof WGSL_REDUCE_OPERATIONS)[number]

/**
 * Carries the input `createWGSLReduce` builds a reduction fragment from.
 *
 * @remarks
 * `'and'` and `'or'` take `'u32'` or `'i32'` only; `createWGSLReduce` refuses an `f32` with them
 * under code `ARGUMENT`. When `reordered` is `false` (the default), the reduction keeps a fixed
 * binary tree combine order across workgroup shared memory; when `true`, a `subgroups` variant is
 * attached that combines subgroup lanes before the workgroup fold. Inactive or neutral lanes use
 * `WGSL_REDUCE_IDENTITIES` (`±3.4028234663852886e38` for `f32` `max`/`min`).
 *
 * @example
 * ```ts
 * const input: WGSLReduceInput = { workgroup: 256, operation: 'max', element: 'f32' }
 * ```
 */
export interface WGSLReduceInput {
	/** Names the fragment. Default: a name built from `operation`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the reduction needs. */
	readonly workgroup: (typeof WGSL_WORKGROUPS)[number]
	/** Names the combining operation. */
	readonly operation: WGSLReduceOperation
	/** Names the element type reduced. */
	readonly element: WGSLScalar
	/** Permits tree or subgroup reordering during reduction. Default: `false`. */
	readonly reordered?: boolean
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
	readonly workgroup: (typeof WGSL_WORKGROUPS)[number]
	/** Names whether the largest or the smallest value wins. */
	readonly operation: WGSLArgReduceOperation
	/** Names the element type compared. */
	readonly element: WGSLScalar
}

/**
 * Carries the input `createWGSLScan` builds a prefix-sum fragment from.
 *
 * @example
 * ```ts
 * const input: WGSLScanInput = { workgroup: 256, element: 'u32', exclusive: true }
 * ```
 */
export interface WGSLScanInput {
	/** Names the fragment. Default: a name built from `exclusive`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count the scan needs. */
	readonly workgroup: (typeof WGSL_WORKGROUPS)[number]
	/** Names the element type scanned. */
	readonly element: WGSLScalar
	/** Omits each index's own input from its prefix sum. Default: `false`. */
	readonly exclusive?: boolean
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
	readonly workgroup: (typeof WGSL_WORKGROUPS)[number]
	/** Names the element type broadcast. */
	readonly element: WGSLScalar
}

/**
 * Names the sort direction of a bitonic sort.
 *
 * @example
 * ```ts
 * const order: WGSLBitonicOrder = 'ascending'
 * ```
 */
export type WGSLBitonicOrder = (typeof WGSL_BITONIC_ORDERS)[number]

/**
 * Carries the input `createWGSLBitonic` builds a workgroup sort fragment from.
 *
 * @example
 * ```ts
 * const input: WGSLBitonicInput = { workgroup: 128, order: 'ascending', element: 'u32' }
 * ```
 */
export interface WGSLBitonicInput {
	/** Names the fragment. Default: a name built from `order`, `element`, and `workgroup`. */
	readonly name?: string
	/** Holds the workgroup invocation count, which is also the sorted length. */
	readonly workgroup: (typeof WGSL_WORKGROUPS)[number]
	/** Names the sort direction. */
	readonly order: WGSLBitonicOrder
	/** Names the element type sorted. */
	readonly element: WGSLScalar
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
	readonly tile: (typeof WGSL_TILE_SIZES)[number]
	/** Names the element type transposed. */
	readonly element: WGSLScalar
}
