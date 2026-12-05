import type {
	WGSLBatchInterface,
	WGSLBatchOptions,
	WGSLBatchStatus,
	WGSLBinding,
	WGSLByteSource,
	WGSLFieldMap,
	WGSLGrid,
	WGSLOverrideMap,
	WGSLRead,
	WGSLReadRange,
	WGSLSlabInterface,
	WGSLSlice,
	WGSLSlotMap,
	WGSLSpan,
	WGSLStruct,
	WGSLTraceCause,
	WGSLTraceMode,
	WGSLTracePass,
	WGSLTraceRecord,
	WGSLTraceStatement,
	WGSLValueMap,
} from './types.js'
import {
	errorToMessage,
	isArray,
	isArrayBuffer,
	isArrayBufferView,
	isNonNegativeInteger,
	isObject,
	isSafeInteger,
	preview,
} from '@orkestrel/contract'
import { WGSL_MAP, WGSL_USAGE } from './constants.js'
import { WGSLError, isWGSLError } from './errors.js'

/**
 * Records one command encoder's worth of dispatches, writes, copies, clears, and reads, then submits them together.
 *
 * @remarks
 * The batch owns its command encoder and its compute pass, and keeps one pass open across
 * consecutive `encode` calls, skipping a `setPipeline` or a `setBindGroup(0, ...)` that repeats the
 * previous one. Each dispatch writes its uniform values to the session's slab and binds them through
 * the 5-argument `setBindGroup(1, group, offsets, 0, 1)` overload. When the slab is full, the batch
 * ends its pass, uploads the slab, submits, clears the slab, and opens a fresh encoder. The pass
 * ends before each `read`, `write`, `copy`, `clear`, and `flush`; `write` flushes earlier recorded
 * commands before invoking `queue.writeBuffer` so subsequent commands observe the uploaded bytes in
 * recording order. Every upload, write, and submit sits between a synchronous push and pop of a
 * `validation` and an `out-of-memory` error scope; a device error moves the session to `failed`
 * with code `VALIDATION`. `read` accepts either one `(buffer, offset, size)` range or an array of
 * `WGSLSpan` ranges copied into one coalesced staging buffer, maps its staging buffer alongside
 * submission settlement, and resolves after submission to caller-owned `ArrayBuffer` copies. Each
 * `read`, `write`, `copy`, and `clear` checks the session, the batch, its buffers' usages, and its
 * offsets, sizes, and ranges before it records anything, so a refused call leaves the open pass in
 * place. `abort` restores unsubmitted staging buffers synchronously and defers restoring flushed
 * staging buffers until earlier submissions finish draining.
 * Thrown with code `VALIDATION` when a call other than `abort` or `execute` arrives after `submit`
 * or `abort`; with code `ARGUMENT` for a malformed grid, a malformed `read`, `write`, `copy`, or
 * `clear` argument, a buffer without the usage the call needs, or a `copy` between one buffer and
 * itself; with code `DESTROYED` after the session's `destroy`; and with code `LIMIT` when a grid
 * axis passes `maxComputeWorkgroupsPerDimension` or a read total passes `maxBufferSize`. Open a
 * batch through `session.batch()`, which supplies the options.
 *
 * @example
 * ```ts
 * const batch = session.batch()
 * batch.encode(binding, { count: 64 }, [1, 1, 1])
 * const bytes = batch.read(buffer, 0, 256)
 * await batch.execute()
 * new Uint32Array(await bytes)[0] // the first word the dispatch wrote
 * ```
 */
export class WGSLBatch implements WGSLBatchInterface {
	readonly #device: GPUDevice
	readonly #limit: number
	readonly #options: WGSLBatchOptions
	readonly #checkSession: () => void
	readonly #slab: WGSLSlabInterface
	readonly #offsets = new Uint32Array(1)
	readonly #submissions: Array<Promise<WGSLError | undefined>> = []
	readonly #reads: WGSLRead[] = []
	readonly #result = Promise.withResolvers<WGSLError | undefined>()
	readonly #mode: WGSLTraceMode
	readonly #capacity: number
	readonly #passes: WGSLTracePass[] | undefined
	readonly #names: string[] | undefined
	readonly #counts: Map<string, number> | undefined
	readonly #swaps: Map<string, number> | undefined
	#encoder: GPUCommandEncoder
	#pass: GPUComputePassEncoder | undefined
	#pipeline: GPUComputePipeline | undefined
	#group: GPUBindGroup | undefined
	#binding: unknown
	#struct: WGSLStruct | undefined
	#uniform: GPUBindGroup | undefined
	#status: WGSLBatchStatus = 'open'
	#aborted = false
	#recorded = false
	#flushedReads = 0
	#index: number | undefined
	#dispatched = 0
	#switched = 0
	#flushes = 0
	#dispatches = 0
	#copies = 0
	#clears = 0
	#writes = 0
	#bytes = 0
	#switches = 0
	#dropped = 0
	#stamps: GPUBuffer | undefined
	#trace: WGSLTraceRecord | undefined

	/**
	 * Creates an open batch with a fresh command encoder.
	 *
	 * @param device - The device whose encoder records the commands and whose queue runs them
	 * @param options - The session's slab, the session hooks, and the session's tracer
	 */
	constructor(device: GPUDevice, options: WGSLBatchOptions) {
		this.#device = device
		this.#limit = device.limits.maxComputeWorkgroupsPerDimension
		this.#options = options
		this.#checkSession = options.check
		this.#slab = options.slab
		this.#mode = options.trace.mode
		this.#capacity = options.trace.capacity
		if (options.trace.mode !== 'off') {
			this.#passes = []
			this.#names = []
			this.#counts = new Map()
			this.#swaps = new Map()
		}
		this.#encoder = device.createCommandEncoder()
	}

	get submitted(): boolean {
		return this.#status === 'submitted'
	}

	get trace(): WGSLTraceRecord | undefined {
		return this.#trace
	}

	encode<S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap>(
		binding: WGSLBinding<S, F, O>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
	): void {
		this.#checkSession()
		if (this.#status !== 'open') this.#check()
		if (!Array.isArray(grid) || grid.length !== 3) this.#refuseGrid(grid)
		const x = grid[0]
		const y = grid[1]
		const z = grid[2]
		const limit = this.#limit
		if (
			(x | 0) !== x ||
			x < 1 ||
			x > limit ||
			(y | 0) !== y ||
			y < 1 ||
			y > limit ||
			(z | 0) !== z ||
			z < 1 ||
			z > limit
		) {
			this.#checkGrid(grid, x, y, z)
		}
		const cached = this.#binding === binding
		const struct =
			cached && this.#struct !== undefined ? this.#struct : binding.statement.program.uniform.struct
		const written = this.#slab.write(struct, values)
		if (written !== undefined && cached) {
			const pass = this.#pass
			const uniform = this.#uniform
			if (pass !== undefined && uniform !== undefined) {
				this.#offsets[0] = written
				pass.setBindGroup(1, uniform, this.#offsets, 0, 1)
				pass.dispatchWorkgroups(x, y, z)
				return
			}
		}
		const offset = written === undefined ? this.#flushWrite(struct, values) : written
		const { statement } = binding
		const pass = this.#pass ?? this.#open()
		const previous = this.#pipeline
		if (previous !== statement.pipeline) {
			pass.setPipeline(statement.pipeline)
			this.#pipeline = statement.pipeline
		}
		if (this.#group !== binding.group) {
			pass.setBindGroup(0, binding.group)
			this.#group = binding.group
		}
		this.#uniform = statement.uniform
		this.#offsets[0] = offset
		pass.setBindGroup(1, statement.uniform, this.#offsets, 0, 1)
		pass.dispatchWorkgroups(x, y, z)
		this.#recorded = true
		// A traced batch never caches the binding, so every traced dispatch reaches this count and the fast path above stays untouched.
		if (this.#mode === 'off') {
			this.#binding = binding
			this.#struct = struct
		} else {
			this.#note(statement.program.name, previous !== undefined && previous !== statement.pipeline)
		}
	}

	read(buffer: GPUBuffer, offset: number, size: number): Promise<ArrayBuffer>
	read(spans: readonly WGSLSpan[]): Promise<readonly ArrayBuffer[]>
	read(
		target: GPUBuffer | readonly WGSLSpan[],
		offset?: number,
		size?: number,
	): Promise<ArrayBuffer> | Promise<readonly ArrayBuffer[]> {
		this.#check()
		if (isArray(target)) return this.#readSpans(target)
		return this.#readSingle(target, offset, size)
	}

	write(destination: WGSLSlice, bytes: WGSLByteSource): void {
		this.#check()
		const [to, at] = this.#readSlice(destination, 'destination', 'write destination')
		if (!isArrayBuffer(bytes) && !isArrayBufferView(bytes)) {
			throw new WGSLError(
				`A write needs an ArrayBuffer or ArrayBufferView byte source; received ${preview(bytes)}.`,
				{ code: 'ARGUMENT', context: { bytes } },
			)
		}
		const length = this.#checkSize(bytes.byteLength, 'write')
		this.#checkRange(to, at, length, 'write destination')
		this.#close('write')
		if (this.#recorded) this.flush()
		if (this.#mode !== 'off') {
			this.#writes += 1
			this.#bytes += length
		}
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		device.queue.writeBuffer(to, at, bytes)
		const validation = device.popErrorScope()
		const memory = device.popErrorScope()
		this.#submissions.push(this.#scope(validation, memory))
	}

	copy(source: WGSLSlice, destination: WGSLSlice, size: number): void {
		this.#check()
		const [from, start] = this.#readSlice(source, 'source', 'copy source')
		const [to, at] = this.#readSlice(destination, 'destination', 'copy destination')
		if (from === to) {
			throw new WGSLError(
				'A copy reads and writes one buffer; copy between two distinct buffers, or stage the range through a second buffer.',
				{ code: 'ARGUMENT', context: { label: from.label } },
			)
		}
		const length = this.#checkSize(size, 'copy')
		this.#checkRange(from, start, length, 'copy source')
		this.#checkRange(to, at, length, 'copy destination')
		this.#close('copy')
		if (this.#mode !== 'off') {
			this.#copies += 1
			this.#bytes += length
		}
		this.#encoder.copyBufferToBuffer(from, start, to, at, length)
		this.#recorded = true
	}

	clear(buffer: GPUBuffer, offset?: number, size?: number): void {
		this.#check()
		this.#checkUsage(buffer, 'destination', 'clear')
		const start = this.#checkOffset(offset ?? 0, 'clear')
		const length = this.#checkSize(size ?? buffer.size - start, 'clear')
		this.#checkRange(buffer, start, length, 'clear')
		this.#close('clear')
		if (this.#mode !== 'off') {
			this.#clears += 1
			this.#bytes += length
		}
		this.#encoder.clearBuffer(buffer, start, length)
		this.#recorded = true
	}

	flush(): void {
		this.#check()
		if (!this.#recorded) return
		this.#close('flush')
		if (this.#mode !== 'off') this.#flushes += 1
		this.#commit()
		this.#flushedReads = this.#reads.length
		this.#recorded = false
		this.#encoder = this.#device.createCommandEncoder()
	}

	submit(): void {
		this.#check()
		this.#close('submit')
		this.#resolve()
		if (this.#submissions.length === 0 || this.#recorded || this.#stamps !== undefined) {
			this.#commit()
		}
		this.#recorded = false
		this.#status = 'submitted'
		this.#options.release(this)
		this.#result.resolve(this.#finish())
		this.#options.track(this.#result.promise)
	}

	async execute(signal?: AbortSignal): Promise<void> {
		if (signal?.aborted === true) {
			this.abort()
			throw new WGSLError('The signal aborted the batch before it finished.', {
				code: 'ABORT',
				cause: signal.reason,
			})
		}
		if (this.#status === 'open') this.submit()
		const failure = signal === undefined ? await this.#result.promise : await this.#race(signal)
		if (failure !== undefined) throw failure
	}

	abort(): void {
		this.#aborted = true
		const error = new WGSLError('The batch was aborted, and its pending reads were rejected.', {
			code: 'ABORT',
		})
		for (const read of this.#reads) read.reject(error)
		if (this.#status !== 'open') return
		this.#status = 'aborted'
		this.#slab.clear()
		for (const read of this.#reads.slice(this.#flushedReads)) this.#options.restore(read.buffer)
		this.#options.release(this)
		this.#result.resolve(this.#discard(error))
		this.#options.track(this.#result.promise)
	}

	// Validates and records a single-range read into one leased staging buffer.
	#readSingle(
		buffer: GPUBuffer,
		offset: number | undefined,
		size: number | undefined,
	): Promise<ArrayBuffer> {
		this.#checkUsage(buffer, 'source', 'read')
		const start = this.#checkOffset(offset, 'read')
		const length = this.#checkSize(size, 'read')
		this.#checkRange(buffer, start, length, 'read')
		this.#checkReadLimit(length)
		this.#close('read')
		if (this.#mode !== 'off') this.#bytes += length
		const staging = this.#options.lease(length)
		this.#encoder.copyBufferToBuffer(buffer, start, staging, 0, length)
		this.#recorded = true
		const result = Promise.withResolvers<ArrayBuffer>()
		// Marks the rejection handled, so an aborted read nobody awaits raises no unhandled rejection; an awaiting caller still receives it.
		result.promise.catch(() => undefined)
		this.#reads.push({
			buffer: staging,
			size: length,
			ranges: Object.freeze([Object.freeze({ offset: 0, size: length })]),
			resolve: (buffers) => {
				const first = buffers[0]
				if (first !== undefined) result.resolve(first)
			},
			reject: result.reject,
		})
		return result.promise
	}

	// Validates and coalesces one or more buffer spans into one leased staging buffer.
	#readSpans(spans: readonly WGSLSpan[]): Promise<readonly ArrayBuffer[]> {
		if (spans.length === 0) {
			throw new WGSLError('A coalesced read needs at least one span; pass a non-empty array.', {
				code: 'ARGUMENT',
				context: { length: 0 },
			})
		}
		const entries = Array.from({ length: spans.length }, (_, index) => {
			if (!Object.hasOwn(spans, index)) {
				throw new WGSLError(
					`A read span at index ${index} is missing; pass a dense array of spans.`,
					{ code: 'ARGUMENT', context: { index } },
				)
			}
			const span = spans[index]
			if (!isObject(span)) {
				throw new WGSLError(
					`A read span at index ${index} must be an object such as { buffer, offset: 0, size: 16 }; received ${preview(span)}.`,
					{ code: 'ARGUMENT', context: { index, span } },
				)
			}
			const { buffer, offset = 0, size } = span
			this.#checkUsage(buffer, 'source', 'read')
			const start = this.#checkOffset(offset, 'read')
			const length = this.#checkSize(size, 'read')
			this.#checkRange(buffer, start, length, 'read')
			return Object.freeze({ buffer, offset: start, size: length })
		})
		const planned = entries.reduce<{
			readonly total: number
			readonly ranges: readonly WGSLReadRange[]
		}>(
			(accumulator, entry) => ({
				total: accumulator.total + entry.size,
				ranges: [
					...accumulator.ranges,
					Object.freeze({ offset: accumulator.total, size: entry.size }),
				],
			}),
			{ total: 0, ranges: [] },
		)
		this.#checkReadLimit(planned.total)
		this.#close('read')
		if (this.#mode !== 'off') this.#bytes += planned.total
		const staging = this.#options.lease(planned.total)
		for (const [index, entry] of entries.entries()) {
			const range = planned.ranges[index]
			if (range === undefined) continue
			this.#encoder.copyBufferToBuffer(
				entry.buffer,
				entry.offset,
				staging,
				range.offset,
				entry.size,
			)
		}
		this.#recorded = true
		const result = Promise.withResolvers<readonly ArrayBuffer[]>()
		// Marks the rejection handled, so an aborted read nobody awaits raises no unhandled rejection; an awaiting caller still receives it.
		result.promise.catch(() => undefined)
		this.#reads.push({
			buffer: staging,
			size: planned.total,
			ranges: Object.freeze(planned.ranges),
			resolve: (buffers) => result.resolve(Object.freeze(buffers)),
			reject: result.reject,
		})
		return result.promise
	}

	// Throws a LIMIT error when a read total passes the device's maxBufferSize.
	#checkReadLimit(size: number): void {
		const limit = this.#device.limits.maxBufferSize
		if (isSafeInteger(size) && size <= limit) return
		throw new WGSLError(
			`A read of ${size} bytes passes the device's maxBufferSize of ${limit}; split the read.`,
			{ code: 'LIMIT', context: { size, limit } },
		)
	}

	// Throws when the session refuses commands or the batch has ended.
	#check(): void {
		this.#options.check()
		if (this.#status !== 'open') {
			throw new WGSLError(
				`The batch is ${this.#status} and takes no more commands; open another with session.batch().`,
				{ code: 'VALIDATION', context: { status: this.#status } },
			)
		}
	}

	// Throws an ARGUMENT error unless the value is a buffer carrying the named WGSL_USAGE bit.
	#checkUsage(buffer: GPUBuffer, usage: keyof typeof WGSL_USAGE, operation: string): void {
		if (isObject(buffer) && (buffer.usage & WGSL_USAGE[usage]) !== 0) return
		const received = isObject(buffer) ? buffer.usage : undefined
		throw new WGSLError(
			`A ${operation} needs a buffer with the ${usage} usage (WGSL_USAGE.${usage}); its usage is ${preview(received)}.`,
			{ code: 'ARGUMENT', context: { usage: received } },
		)
	}

	// Throws an ARGUMENT error unless the offset is a non-negative safe multiple of 4 bytes.
	#checkOffset(offset: unknown, operation: string): number {
		if (isNonNegativeInteger(offset) && isSafeInteger(offset) && offset % 4 === 0) return offset
		throw new WGSLError(
			`A ${operation} starts at ${preview(offset)}; a ${operation} offset must be a non-negative safe multiple of 4 bytes.`,
			{ code: 'ARGUMENT', context: { offset } },
		)
	}

	// Throws an ARGUMENT error unless the size is a safe multiple of 4 bytes, at least 4.
	#checkSize(size: unknown, operation: string): number {
		if (isSafeInteger(size) && size >= 4 && size % 4 === 0) return size
		throw new WGSLError(
			`A ${operation} spans ${preview(size)} bytes; a ${operation} size must be a safe multiple of 4 bytes, at least 4.`,
			{ code: 'ARGUMENT', context: { size } },
		)
	}

	// Throws an ARGUMENT error when the range passes the buffer's end.
	#checkRange(buffer: GPUBuffer, offset: number, size: number, operation: string): void {
		if (offset + size <= buffer.size) return
		throw new WGSLError(
			`A ${operation} ends at byte ${offset + size}, past its buffer's ${buffer.size} bytes; shorten the range.`,
			{ code: 'ARGUMENT', context: { offset, size, length: buffer.size } },
		)
	}

	// Reads a slice's buffer and offset once, refusing a non-object slice, a missing usage, and a malformed offset.
	#readSlice(
		slice: WGSLSlice,
		usage: keyof typeof WGSL_USAGE,
		operation: string,
	): readonly [buffer: GPUBuffer, offset: number] {
		if (!isObject(slice)) {
			throw new WGSLError(
				`A ${operation} must be a slice such as { buffer, offset: 0 }; received ${preview(slice)}.`,
				{ code: 'ARGUMENT', context: { slice } },
			)
		}
		const { buffer, offset = 0 } = slice
		this.#checkUsage(buffer, usage, operation)
		const checked = this.#checkOffset(offset, operation)
		return [buffer, checked]
	}

	// Checks grid coordinates when the fast 32-bit integer check misses, throwing ARGUMENT or LIMIT.
	#checkGrid(grid: unknown, x: unknown, y: unknown, z: unknown): void {
		if (
			typeof x !== 'number' ||
			typeof y !== 'number' ||
			typeof z !== 'number' ||
			x < 1 ||
			y < 1 ||
			z < 1 ||
			((x | 0) !== x && !Number.isSafeInteger(x)) ||
			((y | 0) !== y && !Number.isSafeInteger(y)) ||
			((z | 0) !== z && !Number.isSafeInteger(z))
		) {
			this.#refuseGrid(grid)
		}
		const limit = this.#limit
		if (x > limit || y > limit || z > limit) {
			throw new WGSLError(
				`The grid [${x}, ${y}, ${z}] passes the device's ${limit} workgroups per axis; compute the grid with computeWGSLGrid or split the dispatch.`,
				{ code: 'LIMIT', context: { grid: [x, y, z], limit } },
			)
		}
	}

	// Throws an ARGUMENT error for a malformed dispatch grid.
	#refuseGrid(grid: unknown): never {
		throw new WGSLError(
			`A dispatch grid must hold three positive safe integer workgroup counts, such as [4, 1, 1]; received ${preview(grid)}.`,
			{ code: 'ARGUMENT', context: { grid } },
		)
	}

	// Flushes the current batch and retries one slab write on the cleared slab.
	#flushWrite<F extends WGSLFieldMap>(struct: WGSLStruct<F>, values: WGSLValueMap<F>): number {
		this.flush()
		const retry = this.#slab.write(struct, values)
		if (retry === undefined) {
			throw new WGSLError(
				`The struct ${preview(struct.name)} takes ${struct.size} bytes, more than the slab's ${this.#slab.capacity}; raise the session's uniform size.`,
				{ code: 'ARGUMENT', context: { name: struct.name, size: struct.size } },
			)
		}
		return retry
	}

	// Returns the open compute pass, beginning one when none is open.
	#open(): GPUComputePassEncoder {
		if (this.#pass !== undefined) return this.#pass
		const pass = this.#mode === 'off' ? this.#encoder.beginComputePass() : this.#begin()
		this.#pass = pass
		return pass
	}

	// Begins a traced pass: a pass within the capacity takes the next index and, with a query set, its 2 timestamp writes; a pass past it counts as dropped.
	#begin(): GPUComputePassEncoder {
		const passes = this.#passes
		if (passes === undefined) return this.#encoder.beginComputePass()
		const index = passes.length
		this.#dispatched = 0
		this.#switched = 0
		if (index >= this.#capacity) {
			this.#dropped += 1
			return this.#encoder.beginComputePass()
		}
		this.#index = index
		const querySet = this.#options.queries
		if (querySet === undefined) return this.#encoder.beginComputePass()
		return this.#encoder.beginComputePass({
			timestampWrites: {
				querySet,
				beginningOfPassWriteIndex: index * 2,
				endOfPassWriteIndex: index * 2 + 1,
			},
		})
	}

	// Ends the open compute pass, records a traced pass with its cause, and forgets the pipeline, storage group, and uniform cache it set.
	#close(cause: WGSLTraceCause): void {
		this.#pass?.end()
		this.#pass = undefined
		this.#pipeline = undefined
		this.#group = undefined
		this.#binding = undefined
		this.#struct = undefined
		this.#uniform = undefined
		const index = this.#index
		if (index === undefined || this.#passes === undefined) return
		this.#index = undefined
		this.#passes.push({ index, dispatches: this.#dispatched, switches: this.#switched, cause })
	}

	// Counts one traced dispatch, and in statement mode ends its pass so the pass holds that dispatch alone.
	#note(name: string, switched: boolean): void {
		if (this.#counts === undefined || this.#swaps === undefined) return
		const step = switched ? 1 : 0
		this.#dispatches += 1
		this.#switches += step
		this.#dispatched += 1
		this.#switched += step
		this.#counts.set(name, (this.#counts.get(name) ?? 0) + 1)
		this.#swaps.set(name, (this.#swaps.get(name) ?? 0) + step)
		if (this.#mode !== 'statement') return
		if (this.#index !== undefined && this.#names !== undefined) this.#names[this.#index] = name
		this.#close('statement')
	}

	// Resolves the recorded passes' timestamps and copies them to a leased staging buffer before the final commit.
	#resolve(): void {
		const passes = this.#passes
		const querySet = this.#options.queries
		const timestamps = this.#options.timestamps
		if (
			passes === undefined ||
			querySet === undefined ||
			timestamps === undefined ||
			passes.length === 0
		) {
			return
		}
		const count = passes.length
		const size = count * 16
		const staging = this.#options.lease(size)
		this.#encoder.resolveQuerySet(querySet, 0, count * 2, timestamps, 0)
		this.#encoder.copyBufferToBuffer(timestamps, 0, staging, 0, size)
		this.#stamps = staging
	}

	// Uploads the slab and submits the encoder inside one synchronous pair of error scopes.
	#commit(): void {
		const device = this.#device
		device.pushErrorScope('out-of-memory')
		device.pushErrorScope('validation')
		this.#options.slab.upload()
		device.queue.submit([this.#encoder.finish()])
		const validation = device.popErrorScope()
		const memory = device.popErrorScope()
		this.#slab.clear()
		this.#submissions.push(this.#scope(validation, memory))
	}

	// Maps one submission's popped error scopes to its device failure; it never rejects.
	async #scope(
		validation: Promise<GPUError | null>,
		memory: Promise<GPUError | null>,
	): Promise<WGSLError | undefined> {
		try {
			const [invalid, exhausted] = await Promise.all([validation, memory])
			const error = invalid ?? exhausted
			if (error === null) return undefined
			const filter = invalid === null ? 'out-of-memory' : 'validation'
			return new WGSLError(`The device refused a submitted batch (${filter}): ${error.message}`, {
				code: 'VALIDATION',
				context: { filter, message: error.message },
			})
		} catch (cause) {
			return new WGSLError(
				`The device stopped reporting a submitted batch's errors: ${errorToMessage(cause)}`,
				{ code: 'HOST', cause },
			)
		}
	}

	// Returns the session's non-destroyed terminal failure when the device failed or was lost.
	#sessionFailure(): WGSLError | undefined {
		try {
			this.#checkSession()
			return undefined
		} catch (cause) {
			return isWGSLError(cause) && cause.code !== 'DESTROYED' ? cause : undefined
		}
	}

	// Waits for every submission, records the first device failure on the session, and returns it.
	async #drain(): Promise<WGSLError | undefined> {
		try {
			const done = this.#device.queue.onSubmittedWorkDone()
			const [errors] = await Promise.all([Promise.all(this.#submissions), done])
			const failure = errors.find((error) => error !== undefined)
			if (failure !== undefined) {
				this.#options.fail(failure)
				return failure
			}
			return this.#sessionFailure()
		} catch (cause) {
			const failure = new WGSLError(
				`The device stopped before the batch finished: ${errorToMessage(cause)}`,
				{ code: 'HOST', cause },
			)
			this.#options.fail(failure)
			return failure
		}
	}

	// Settles a submitted batch: maps every read and timestamp readback alongside the submission
	// drain, and only resolves or rejects reads and records traces once drain completes.
	async #finish(): Promise<WGSLError | undefined> {
		if (this.#reads.length === 0 && this.#stamps === undefined) {
			const failure = await this.#drain()
			if (failure !== undefined) return failure
			if (this.#mode !== 'off') this.#settle(undefined)
			return undefined
		}
		const drain = this.#drain()
		const mapped =
			this.#reads.length === 0 ? undefined : Promise.all(this.#reads.map((read) => this.#map(read)))
		const timed = this.#stamps === undefined ? undefined : this.#time()
		const [failure, results, durations] = await Promise.all([drain, mapped, timed])
		for (const read of this.#reads) this.#options.restore(read.buffer)
		if (this.#stamps !== undefined) this.#options.restore(this.#stamps)
		const terminal = failure ?? this.#sessionFailure()
		if (terminal !== undefined) {
			for (const read of this.#reads) read.reject(terminal)
			return terminal
		}
		if (results !== undefined) {
			for (const [index, read] of this.#reads.entries()) {
				const outcome = results[index]
				if (outcome === undefined) continue
				const [buffers, error] = outcome
				if (buffers !== undefined) read.resolve(buffers)
				else if (error !== undefined) read.reject(error)
			}
		}
		this.#settle(durations)
		return undefined
	}

	// Maps the timestamp staging buffer and returns each recorded pass's GPU time in nanoseconds, or undefined without timestamps.
	async #time(): Promise<readonly number[] | undefined> {
		const staging = this.#stamps
		const passes = this.#passes
		if (staging === undefined || passes === undefined) return undefined
		const size = passes.length * 16
		try {
			await staging.mapAsync(WGSL_MAP.read, 0, size)
			const stamps = new BigUint64Array(staging.getMappedRange(0, size))
			const durations = passes.map((pass) => {
				const start = stamps[pass.index * 2] ?? 0n
				const end = stamps[pass.index * 2 + 1] ?? 0n
				return end >= start ? Number(end - start) : 0
			})
			staging.unmap()
			return durations
		} catch {
			if (staging.mapState === 'mapped') staging.unmap()
			// A device that cannot map the timestamps still yields the structural counts.
			return undefined
		}
	}

	// Freezes the traced batch's record, keeps it, and hands it to the session.
	#settle(durations: readonly number[] | undefined): void {
		const mode = this.#mode
		const passes = this.#passes
		const names = this.#names
		const counts = this.#counts
		const swaps = this.#swaps
		if (
			mode === 'off' ||
			passes === undefined ||
			names === undefined ||
			counts === undefined ||
			swaps === undefined
		) {
			return
		}
		const traced = passes.map((pass, index) => {
			const duration = durations?.[index]
			return Object.freeze(duration === undefined ? { ...pass } : { ...pass, duration })
		})
		// Only a statement-mode pass holds one program's dispatch, so only that mode attributes GPU time to a program.
		const timed = mode === 'statement' ? (durations ?? []) : []
		const statements = [...counts].map(([name, dispatches]): WGSLTraceStatement => {
			const switches = swaps.get(name) ?? 0
			const owned = timed.filter((_, index) => names[index] === name)
			if (owned.length === 0) return Object.freeze({ name, dispatches, switches })
			const duration = owned.reduce((total, value) => total + value, 0)
			return Object.freeze({ name, dispatches, switches, duration })
		})
		const record: WGSLTraceRecord = Object.freeze({
			mode,
			flushes: this.#flushes,
			dispatches: this.#dispatches,
			copies: this.#copies,
			clears: this.#clears,
			writes: this.#writes,
			bytes: this.#bytes,
			switches: this.#switches,
			dropped: this.#dropped,
			passes: Object.freeze(traced),
			statements: Object.freeze(statements),
		})
		this.#trace = record
		this.#options.record(record)
	}

	// Settles an aborted batch after its earlier flushes finish, restoring flushed staging buffers only after drain completes.
	async #discard(error: WGSLError): Promise<WGSLError> {
		const failure = await this.#drain()
		for (const read of this.#reads.slice(0, this.#flushedReads)) this.#options.restore(read.buffer)
		return failure ?? error
	}

	// Maps one staging buffer to caller-owned copies of its ranges and unmaps it before settlement.
	async #map(
		read: WGSLRead,
	): Promise<readonly [buffers: readonly ArrayBuffer[] | undefined, error: WGSLError | undefined]> {
		const { buffer: staging, size, ranges } = read
		try {
			await staging.mapAsync(WGSL_MAP.read, 0, size)
			if (this.#aborted) {
				staging.unmap()
				return [undefined, undefined]
			}
			const mapped = staging.getMappedRange(0, size)
			const buffers = ranges.map((range) => mapped.slice(range.offset, range.offset + range.size))
			staging.unmap()
			return [buffers, undefined]
		} catch (cause) {
			if (staging.mapState === 'mapped') staging.unmap()
			return [
				undefined,
				new WGSLError(`The device could not map a read: ${errorToMessage(cause)}`, {
					code: 'HOST',
					cause,
				}),
			]
		}
	}

	// Waits for the batch's settlement or the signal's abort, whichever comes first.
	async #race(signal: AbortSignal): Promise<WGSLError | undefined> {
		const cleanup = new AbortController()
		const aborted = new Promise<WGSLError>((resolve) => {
			signal.addEventListener(
				'abort',
				() => {
					this.abort()
					const error = new WGSLError('The signal aborted the batch while it ran.', {
						code: 'ABORT',
						cause: signal.reason,
					})
					resolve(error)
				},
				{ once: true, signal: cleanup.signal },
			)
		})
		try {
			return await Promise.race([this.#result.promise, aborted])
		} finally {
			cleanup.abort()
		}
	}
}
