import type { WGSL_ACCESSES, WGSL_ERROR_CODES, WGSL_EXTENSIONS, WGSL_SCALARS } from './constants.js'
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
 * Configures a session's extensions and its uniform slab.
 *
 * @remarks
 * `extensions` switches an extension the device supports off; it never switches one on.
 * `uniform.size` sets the slab's byte capacity. Default: `WGSL_UNIFORM_SIZE`. The session
 * constructor reads these options through `resolveOptions` and throws with code `ARGUMENT` for an
 * unknown key at any level, an `extensions` value that is not a boolean, a `uniform.size` that is
 * `null` or not a positive safe multiple of 4, and an `options` value that is not a record.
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
 * Records dispatches, copies, clears, and reads into one submission.
 *
 * @remarks
 * Each `copy`, `clear`, and `read` ends the open compute pass, and the next `encode` begins a new
 * one, so the commands run in the order the batch recorded them.
 *
 * @example
 * ```ts
 * const batch: WGSLBatchInterface = session.batch()
 * ```
 */
export interface WGSLBatchInterface {
	/** Reports whether the batch has been submitted. */
	readonly submitted: boolean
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
 * promise never rejects.
 *
 * @example
 * ```ts
 * const batch = new WGSLBatch(device, { slab, check, lease, restore, release, fail, track })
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
