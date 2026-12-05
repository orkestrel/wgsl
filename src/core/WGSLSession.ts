import type {
	WGSLAccess,
	WGSLBatchInterface,
	WGSLExtension,
	WGSLFieldMap,
	WGSLGrid,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSessionOptions,
	WGSLSessionStatus,
	WGSLSlotMap,
	WGSLStatementInterface,
	WGSLTraceOptions,
	WGSLTraceRecord,
} from './types.js'
import type { OptionFieldsFor } from '@orkestrel/contract'
import {
	defaultOption,
	errorToMessage,
	groupOption,
	isBoolean,
	isNumber,
	isSafeInteger,
	literalOf,
	optionalGroupOption,
	optionalOption,
	optionFaultToError,
	preview,
	resolveOptions,
} from '@orkestrel/contract'
import {
	WGSL_EXTENSIONS,
	WGSL_STAGE,
	WGSL_TRACE_CAPACITY,
	WGSL_TRACE_MODES,
	WGSL_UNIFORM_SIZE,
	WGSL_USAGE,
} from './constants.js'
import { isWGSLError, WGSLError } from './errors.js'
import { collectWGSLSections, renderWGSLProgram } from './helpers.js'
import { WGSLBatch } from './WGSLBatch.js'
import { WGSLSlab } from './WGSLSlab.js'
import { WGSLStatement } from './WGSLStatement.js'

/**
 * Prepares programs as statements on a borrowed device and opens one batch of dispatches at a time.
 *
 * @remarks
 * The session reads its limits and features from the device and never requests or destroys the
 * device. An extension is active when the device reports its feature and the `extensions` option
 * does not switch it off. Pipelines sit in a table keyed on the rendered WGSL text: a ready map
 * beside a pending map, so a warm `prepare` creates no pipeline. A pending entry that fails with any
 * code but `COMPILE` leaves the table, so a later `prepare` retries it. Shader compilation runs
 * inside one synchronous push and pop of a `validation` error scope, and a compiler error rejects
 * that `prepare` with code `COMPILE` and its `line` and `column` in `context`; the session stays
 * `open`. When the line falls inside a `collectWGSLSections` section, `context` also carries the
 * section's `role` and the 1-based `local` line within it, and a `fragment` section's name as
 * `fragment`, which the message names too. Thrown with code `LIMIT` when a program's workgroup size or slot count passes the device's
 * limits, and with code `VALIDATION` from `batch()` while another batch is open. A device failure on
 * a submitted batch, or the device's `lost` promise, moves the session to `failed`, making
 * `prepare`, `batch`, and any open batch's `encode`, `read`, `copy`, `clear`, and `submit` throw that failure while
 * `destroy` resolves. `destroy` moves the session to `destroyed` at once, aborts the open batch,
 * waits for submitted work and reads, and destroys the uniform buffer and the staging buffers the
 * session created; a repeated `destroy` returns the same promise, settled `abort` and `execute`
 * replay their batch's own settlement, and `prepare`, `batch`, `encode`, `read`, and `submit` throw
 * with code `DESTROYED`, and so do `copy` and `clear` on its batch. The constructor reads its options
 * through `resolveOptions` and throws with code `ARGUMENT`, carrying the option fault as `cause`,
 * when `options` is not a record, when a key is not `extensions`, `uniform`, or `trace` at the top
 * level, `f16` or `subgroups` inside `extensions`, `size` inside `uniform`, or `mode` or `capacity`
 * inside `trace`, when an `extensions` value is not a boolean, when `uniform.size` or
 * `trace.capacity` is `null` or not a number, and when `trace.mode` is not one of
 * `WGSL_TRACE_MODES`. It throws with code `ARGUMENT` and the received `size` in `context` when
 * `uniform.size` is not a positive safe multiple of 4, and with the received `capacity` when
 * `trace.capacity` is not a safe integer from 1 to 2048. A traced session on a device that reports
 * `'timestamp-query'` creates one timestamp query set and one resolve buffer, and `destroy` destroys
 * both.
 *
 * @example
 * ```ts
 * const session = new WGSLSession(device, { extensions: { f16: false } })
 * const statement = await session.prepare(program)
 * await statement.execute(statement.bind({ destination: { buffer } }), { count: 64 }, [1, 1, 1])
 * await session.destroy()
 * ```
 */
export class WGSLSession implements WGSLSessionInterface {
	readonly #device: GPUDevice
	readonly #extensions: Readonly<Record<WGSLExtension, boolean>>
	readonly #buffer: GPUBuffer
	readonly #slab: WGSLSlab
	readonly #uniform: GPUBindGroupLayout
	readonly #ready = new Map<string, GPUComputePipeline>()
	readonly #pending = new Map<string, Promise<GPUComputePipeline>>()
	readonly #layouts = new Map<string, GPUBindGroupLayout>()
	readonly #groups = new Map<number, GPUBindGroup>()
	readonly #staging = new Set<GPUBuffer>()
	readonly #leased = new Set<GPUBuffer>()
	readonly #inflight = new Set<Promise<unknown>>()
	readonly #tracer: Required<WGSLTraceOptions>
	readonly #queries: GPUQuerySet | undefined
	readonly #timestamps: GPUBuffer | undefined
	#trace: WGSLTraceRecord | undefined
	#batch: WGSLBatchInterface | undefined
	#failure: WGSLError | undefined
	#ending: Promise<void> | undefined

	/**
	 * Creates an open session over a borrowed device, with its uniform slab and uniform layout.
	 *
	 * @param device - The device the session borrows
	 * @param options - The extensions to switch off, the slab's byte size, and the tracer's mode and capacity
	 */
	constructor(device: GPUDevice, options?: WGSLSessionOptions) {
		const resolved = resolveOptions(
			options,
			{
				extensions: optionalGroupOption({
					f16: optionalOption(isBoolean),
					subgroups: optionalOption(isBoolean),
				}),
				uniform: groupOption({ size: defaultOption(isNumber, WGSL_UNIFORM_SIZE) }),
				trace: groupOption({
					mode: defaultOption(literalOf(WGSL_TRACE_MODES), 'off'),
					capacity: defaultOption(isNumber, WGSL_TRACE_CAPACITY),
				}),
			} satisfies OptionFieldsFor<WGSLSessionOptions>,
			{
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'createWGSLSession')
					return new WGSLError(`The session options are malformed: ${cause.message}`, {
						code: 'ARGUMENT',
						context: { reason: fault.reason, path: fault.path },
						cause,
					})
				},
				check: ({ uniform: { size }, trace: { capacity } }) => {
					if (!isSafeInteger(size) || size < 4 || size % 4 !== 0) {
						throw new WGSLError(
							`A session's uniform size must be a positive safe multiple of 4 bytes; received ${preview(size)}.`,
							{ code: 'ARGUMENT', context: { size } },
						)
					}
					// Each pass writes 2 timestamps, and a WebGPU query set holds at most 4096, so 2048 passes fit.
					if (isSafeInteger(capacity) && capacity >= 1 && capacity <= 2048) return
					throw new WGSLError(
						`A session's trace capacity must be a safe integer from 1 to 2048 passes; received ${preview(capacity)}.`,
						{ code: 'ARGUMENT', context: { capacity } },
					)
				},
			},
		)
		const size = resolved.uniform.size
		const requested = resolved.extensions
		const tracer = resolved.trace
		const features = device.features
		const timed = tracer.mode !== 'off' && features.has('timestamp-query')
		const usage = WGSL_USAGE.uniform | WGSL_USAGE.destination
		const entry: GPUBindGroupLayoutEntry = {
			binding: 0,
			visibility: WGSL_STAGE.compute,
			buffer: { type: 'uniform', hasDynamicOffset: true },
		}
		this.#device = device
		this.#extensions = Object.freeze({
			f16: features.has(WGSL_EXTENSIONS.f16) && requested?.f16 !== false,
			subgroups: features.has(WGSL_EXTENSIONS.subgroups) && requested?.subgroups !== false,
		})
		this.#buffer = device.createBuffer({ label: 'wgsl uniform', size, usage })
		this.#slab = new WGSLSlab(device, { buffer: this.#buffer, capacity: size })
		this.#uniform = device.createBindGroupLayout({ label: 'wgsl uniform', entries: [entry] })
		this.#tracer = { mode: tracer.mode, capacity: tracer.capacity }
		this.#queries = timed
			? device.createQuerySet({
					label: 'wgsl trace',
					type: 'timestamp',
					count: tracer.capacity * 2,
				})
			: undefined
		this.#timestamps = timed
			? device.createBuffer({
					label: 'wgsl trace',
					size: tracer.capacity * 16,
					usage: WGSL_USAGE.query | WGSL_USAGE.source,
				})
			: undefined
		device.lost.then((info) => this.#lose(info))
	}

	get device(): GPUDevice {
		return this.#device
	}

	get extensions(): Readonly<Record<WGSLExtension, boolean>> {
		return this.#extensions
	}

	get status(): WGSLSessionStatus {
		if (this.#ending !== undefined) return 'destroyed'
		return this.#failure === undefined ? 'open' : 'failed'
	}

	get trace(): WGSLTraceRecord | undefined {
		return this.#trace
	}

	async prepare<S extends WGSLSlotMap, F extends WGSLFieldMap>(
		program: WGSLProgram<S, F>,
	): Promise<WGSLStatementInterface<S, F>> {
		this.#check()
		const { name, entry } = program
		const slots: WGSLSlotMap = program.slots
		const accesses = Object.values(slots).map((slot) => slot.access)
		this.#fit(name, entry.size, accesses.length)
		const text = renderWGSLProgram(program, this.#extensions)
		const layout = this.#layout(accesses)
		const ready = this.#ready.get(text)
		const pipeline = ready ?? (await this.#compile(program, text, layout))
		this.#check()
		const uniform = this.#group(program.uniform.struct.size)
		return new WGSLStatement(this, { program, pipeline, layout, uniform })
	}

	batch(): WGSLBatchInterface {
		this.#check()
		if (this.#batch !== undefined) {
			throw new WGSLError(
				'The session already holds an open batch; submit or abort it before opening another.',
				{ code: 'VALIDATION' },
			)
		}
		const batch = new WGSLBatch(this.#device, {
			slab: this.#slab,
			check: () => this.#check(),
			lease: (size) => this.#lease(size),
			restore: (buffer) => this.#restore(buffer),
			release: (ended) => this.#release(ended),
			fail: (error) => this.#fail(error),
			track: (work) => this.#track(work),
			trace: this.#tracer,
			queries: this.#queries,
			timestamps: this.#timestamps,
			record: (record) => {
				if (this.#failure === undefined) this.#trace = record
			},
		})
		this.#batch = batch
		return batch
	}

	destroy(): Promise<void> {
		if (this.#ending !== undefined) return this.#ending
		const ending = Promise.withResolvers<void>()
		this.#ending = ending.promise
		ending.resolve(this.#end())
		return ending.promise
	}

	// Throws when the session is destroyed or failed.
	#check(): void {
		if (this.#ending !== undefined) {
			throw new WGSLError('The session was destroyed; create another with createWGSLSession.', {
				code: 'DESTROYED',
			})
		}
		if (this.#failure !== undefined) throw this.#failure
	}

	// Throws when a workgroup size or a slot count passes the device's limits.
	#fit(name: string, size: WGSLGrid, count: number): void {
		const limits = this.#device.limits
		const [x, y, z] = size
		const wide = x > limits.maxComputeWorkgroupSizeX || y > limits.maxComputeWorkgroupSizeY
		const deep = z > limits.maxComputeWorkgroupSizeZ
		if (wide || deep || x * y * z > limits.maxComputeInvocationsPerWorkgroup) {
			throw new WGSLError(
				`The program ${preview(name)} declares a workgroup of [${x}, ${y}, ${z}], past the device's per-axis workgroup sizes or its ${limits.maxComputeInvocationsPerWorkgroup} invocations per workgroup.`,
				{ code: 'LIMIT', context: { name, size: [x, y, z] } },
			)
		}
		if (count > limits.maxStorageBuffersPerShaderStage) {
			throw new WGSLError(
				`The program ${preview(name)} declares ${count} storage slots, past the device's ${limits.maxStorageBuffersPerShaderStage} storage buffers per shader stage.`,
				{ code: 'LIMIT', context: { name, count, limit: limits.maxStorageBuffersPerShaderStage } },
			)
		}
	}

	// Returns the storage bind-group layout of one slot access list, creating it once.
	#layout(accesses: readonly WGSLAccess[]): GPUBindGroupLayout {
		const key = accesses.join(',')
		const cached = this.#layouts.get(key)
		if (cached !== undefined) return cached
		const entries = accesses.map((access, binding): GPUBindGroupLayoutEntry => ({
			binding,
			visibility: WGSL_STAGE.compute,
			buffer: { type: access === 'read' ? 'read-only-storage' : 'storage' },
		}))
		const layout = this.#device.createBindGroupLayout({ label: key, entries })
		this.#layouts.set(key, layout)
		return layout
	}

	// Returns the uniform bind group over the slab for one struct size, creating it once.
	#group(size: number): GPUBindGroup {
		const cached = this.#groups.get(size)
		if (cached !== undefined) return cached
		const resource: GPUBufferBinding = { buffer: this.#buffer, offset: 0, size }
		const group = this.#device.createBindGroup({
			label: 'wgsl uniform',
			layout: this.#uniform,
			entries: [{ binding: 0, resource }],
		})
		this.#groups.set(size, group)
		return group
	}

	// Returns the pending pipeline of one rendered text, or starts it; a failure other than COMPILE leaves the table.
	#compile(
		program: WGSLProgram,
		text: string,
		layout: GPUBindGroupLayout,
	): Promise<GPUComputePipeline> {
		const pending = this.#pending.get(text)
		if (pending !== undefined) return pending
		const created = this.#build(program, text, layout)
		this.#pending.set(text, created)
		created.then(
			(pipeline) => {
				this.#ready.set(text, pipeline)
				this.#pending.delete(text)
			},
			(error: unknown) => {
				if (!isWGSLError(error) || error.code !== 'COMPILE') this.#pending.delete(text)
			},
		)
		return created
	}

	// Compiles the text inside one synchronous error scope, then creates its pipeline; a compiler error names the section its line falls in.
	async #build(
		program: WGSLProgram,
		text: string,
		layout: GPUBindGroupLayout,
	): Promise<GPUComputePipeline> {
		const { name, entry } = program
		const device = this.#device
		const groups = [layout, this.#uniform]
		device.pushErrorScope('validation')
		const module = device.createShaderModule({ label: name, code: text })
		const layouts = device.createPipelineLayout({ label: name, bindGroupLayouts: groups })
		const popped = device.popErrorScope()
		const [info, error] = await Promise.all([module.getCompilationInfo(), popped])
		const message = info.messages.find((candidate) => candidate.type === 'error')
		if (message !== undefined) {
			const { lineNum: line, linePos: column } = message
			const section = collectWGSLSections(program, this.#extensions).find(
				(candidate) => candidate.line <= line && line <= candidate.end,
			)
			const located =
				section === undefined ? {} : { role: section.role, local: line - section.line + 1 }
			const fragment = section?.role === 'fragment' ? section.name : undefined
			const owner = fragment === undefined ? {} : { fragment }
			const within = fragment === undefined ? '' : ` in the fragment ${preview(fragment)}`
			throw new WGSLError(
				`The program ${preview(name)} does not compile at line ${line}, column ${column}${within}: ${message.message}`,
				{
					code: 'COMPILE',
					context: { name, line, column, message: message.message, ...located, ...owner },
				},
			)
		}
		if (error !== null) {
			throw new WGSLError(
				`The device refused the shader module or pipeline layout of ${preview(name)}: ${error.message}`,
				{ code: 'VALIDATION', context: { name, message: error.message } },
			)
		}
		return this.#pipeline(module, layouts, name, entry.name)
	}

	// Creates the compute pipeline and maps the device's refusal to code VALIDATION.
	async #pipeline(
		module: GPUShaderModule,
		layout: GPUPipelineLayout,
		name: string,
		entry: string,
	): Promise<GPUComputePipeline> {
		try {
			return await this.#device.createComputePipelineAsync({
				label: name,
				layout,
				compute: { module, entryPoint: entry },
			})
		} catch (cause) {
			throw new WGSLError(
				`The device refused the compute pipeline of ${preview(name)}: ${errorToMessage(cause)}`,
				{ code: 'VALIDATION', context: { name }, cause },
			)
		}
	}

	// Leases an idle staging buffer of at least `size` bytes, creating one when none fits.
	#lease(size: number): GPUBuffer {
		const buffer = this.#idle(size) ?? this.#allocate(size)
		this.#leased.add(buffer)
		return buffer
	}

	// Returns an unleased, unmapped staging buffer of at least `size` bytes, or `undefined`.
	#idle(size: number): GPUBuffer | undefined {
		for (const buffer of this.#staging) {
			if (this.#leased.has(buffer) || buffer.mapState !== 'unmapped') continue
			if (buffer.size >= size) return buffer
		}
		return undefined
	}

	// Creates a staging buffer the session owns.
	#allocate(size: number): GPUBuffer {
		const usage = WGSL_USAGE.read | WGSL_USAGE.destination
		const buffer = this.#device.createBuffer({ label: 'wgsl staging', size, usage })
		this.#staging.add(buffer)
		return buffer
	}

	// Ends a staging buffer's lease.
	#restore(buffer: GPUBuffer): void {
		this.#leased.delete(buffer)
		this.#trim()
	}

	// Frees the open-batch slot when the ending batch holds it.
	#release(batch: WGSLBatchInterface): void {
		if (this.#batch === batch) this.#batch = undefined
		this.#trim()
	}

	// Retires unleased staging buffers until the pool holds 2 while no batch is open.
	#trim(): void {
		if (this.#batch !== undefined || this.#ending !== undefined) return
		const idle = [...this.#staging].filter((buffer) => !this.#leased.has(buffer))
		const excess = idle.slice(0, Math.max(0, this.#staging.size - 2))
		for (const buffer of excess) {
			this.#staging.delete(buffer)
			this.#retire(buffer)
		}
	}

	// Destroys a retired buffer after the work submitted before it finishes.
	#retire(buffer: GPUBuffer): void {
		const done = this.#device.queue.onSubmittedWorkDone()
		this.#track(
			done.then(
				() => buffer.destroy(),
				() => buffer.destroy(),
			),
		)
	}

	// Records the first device failure of a submitted batch as the session's terminal failure.
	#fail(error: WGSLError): void {
		this.#failure ??= error
	}

	// Registers a settling promise that never rejects until it settles.
	#track(work: Promise<unknown>): void {
		this.#inflight.add(work)
		work.then(
			() => this.#inflight.delete(work),
			() => this.#inflight.delete(work),
		)
	}

	// Records the device's loss as the session's terminal failure.
	#lose(info: GPUDeviceLostInfo): void {
		this.#failure ??= new WGSLError(`The device was lost (${info.reason}): ${info.message}`, {
			code: 'HOST',
			context: { reason: info.reason, message: info.message },
		})
	}

	// Aborts the open batch, waits for submitted work, reads, and trace readbacks, and destroys the session's buffers and query set.
	async #end(): Promise<void> {
		this.#batch?.abort()
		while (this.#inflight.size > 0) await Promise.allSettled([...this.#inflight])
		for (const buffer of this.#staging) buffer.destroy()
		this.#buffer.destroy()
		this.#timestamps?.destroy()
		this.#queries?.destroy()
		this.#staging.clear()
		this.#leased.clear()
		this.#ready.clear()
		this.#pending.clear()
		this.#layouts.clear()
		this.#groups.clear()
	}
}
