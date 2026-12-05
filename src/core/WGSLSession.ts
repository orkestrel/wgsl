import type {
	WGSLBatchInterface,
	WGSLBatchOptions,
	WGSLExtension,
	WGSLFieldMap,
	WGSLGrid,
	WGSLLanguage,
	WGSLOverrideMap,
	WGSLPrepareOptions,
	WGSLProgram,
	WGSLRenderOptions,
	WGSLSessionInterface,
	WGSLSessionOptions,
	WGSLSessionStatus,
	WGSLSlot,
	WGSLSlotMap,
	WGSLStatementInterface,
	WGSLSubgroupRange,
	WGSLTraceOptions,
	WGSLTraceRecord,
} from './types.js'
import type { OptionFieldsFor } from '@orkestrel/contract'
import {
	arrayOf,
	defaultOption,
	errorToMessage,
	groupOption,
	holds,
	isArray,
	isBoolean,
	isFiniteNumber,
	isFunction,
	isIterable,
	isMap,
	isNonNegativeInteger,
	isNumber,
	isObject,
	isRecord,
	isSafeInteger,
	isSet,
	isString,
	literalOf,
	optionalGroupOption,
	optionalOption,
	optionFaultToError,
	pickDefined,
	preview,
	resolveOptions,
	setOf,
} from '@orkestrel/contract'
import {
	WGSL_EXTENSIONS,
	WGSL_STAGE,
	WGSL_STORAGE_STRIDES,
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
 * The session reads its limits, features, and subgroup size bounds from the borrowed device and
 * reads no host global. An extension is active when the device reports its feature and the
 * `extensions` option does not switch it off; WGSL language extensions derive once at construction
 * from the caller-supplied `languages` set or list intersected with `WGSL_LANGUAGES`. Shader
 * modules sit in a cache keyed on rendered WGSL text, separate from the ready and pending pipeline
 * tables keyed on rendered text plus canonical override constants (keeping `-0` distinct from `0`),
 * so specializing one program with distinct override values compiles its shader module once. A
 * pending pipeline or module entry that fails with any code but `COMPILE` leaves its table, so a
 * later `prepare` retries it. Shader compilation and pipeline layout creation each run inside one
 * synchronous push and pop of a `validation` error scope; a compiler error rejects that `prepare`
 * with code `COMPILE` and its `line`, `column`, and section attribution in `context` while the
 * session stays `open`. Thrown with code `LIMIT` when `uniform.size`, a staging allocation, a
 * uniform struct size, a workgroup size, or a slot count passes the device's limits; with code
 * `VALIDATION` when half-precision storage slots lack an active `f16` extension or `batch()` is
 * called while another batch is open; and with code `ARGUMENT` for malformed options or invalid
 * override constants. Staging buffers lease through a best-fit power-of-two pool that retains up to
 * 8 idle buffers. A device failure on a submitted batch, or `device.lost`, moves the session to
 * `failed`; `destroy` moves the session to `destroyed` at once, aborts the open batch, waits for
 * submitted work and reads, and destroys every session-owned buffer and query set while leaving the
 * borrowed device open.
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
	readonly #languages: Readonly<Record<WGSLLanguage, boolean>>
	readonly #subgroup: Required<WGSLSubgroupRange> | undefined
	readonly #buffer: GPUBuffer
	readonly #slab: WGSLSlab
	readonly #uniform: GPUBindGroupLayout
	readonly #modules = new Map<string, Promise<GPUShaderModule>>()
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
	readonly #batchOptions: WGSLBatchOptions
	#trace: WGSLTraceRecord | undefined
	#batch: WGSLBatchInterface | undefined
	#failure: WGSLError | undefined
	#ending: Promise<void> | undefined

	/**
	 * Creates an open session over a borrowed device, with its uniform slab and uniform layout.
	 *
	 * @param device - The device the session borrows
	 * @param options - The extensions to switch off, host language extensions, slab byte size, and tracer mode and capacity
	 */
	constructor(device: GPUDevice, options?: WGSLSessionOptions) {
		const resolved = resolveOptions(
			options,
			{
				extensions: optionalGroupOption({
					f16: optionalOption(isBoolean),
					subgroups: optionalOption(isBoolean),
				}),
				languages: optionalOption(
					(value: unknown): value is ReadonlySet<string> | readonly string[] =>
						holds(() => {
							if (isArray(value)) return arrayOf(isString)(value)
							if (isSet(value)) return setOf(isString)(value)
							if (
								!isObject(value) ||
								isMap(value) ||
								!isIterable(value) ||
								!('has' in value) ||
								!isFunction(value.has) ||
								!('size' in value) ||
								!isNonNegativeInteger(value.size) ||
								!('forEach' in value) ||
								!isFunction(value.forEach) ||
								!('entries' in value) ||
								!isFunction(value.entries) ||
								!('keys' in value) ||
								!isFunction(value.keys) ||
								!('values' in value) ||
								!isFunction(value.values)
							) {
								return false
							}
							for (const entry of value) {
								if (!isString(entry)) return false
							}
							return true
						}),
				),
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
					if (size > device.limits.maxBufferSize) {
						throw new WGSLError(
							`A session's uniform size of ${size} bytes passes the device's maxBufferSize of ${device.limits.maxBufferSize}.`,
							{ code: 'LIMIT', context: { size, limit: device.limits.maxBufferSize } },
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
		const advertised =
			resolved.languages === undefined
				? undefined
				: isArray(resolved.languages)
					? new Set(resolved.languages)
					: resolved.languages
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
		this.#languages = Object.freeze({
			packed_4x8_integer_dot_product: advertised?.has('packed_4x8_integer_dot_product') === true,
			subgroup_id: advertised?.has('subgroup_id') === true,
		})
		const adapter = device.adapterInfo
		const minSubgroup = isObject(adapter) ? adapter.subgroupMinSize : undefined
		const maxSubgroup = isObject(adapter) ? adapter.subgroupMaxSize : undefined
		this.#subgroup =
			this.#extensions.subgroups &&
			isSafeInteger(minSubgroup) &&
			minSubgroup >= 1 &&
			isSafeInteger(maxSubgroup) &&
			maxSubgroup >= minSubgroup
				? Object.freeze({ minimum: minSubgroup, maximum: maxSubgroup })
				: undefined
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
		this.#batchOptions = Object.freeze<WGSLBatchOptions>({
			slab: this.#slab,
			check: () => this.#check(),
			lease: (requestedSize: number) => this.#lease(requestedSize),
			restore: (buffer: GPUBuffer) => this.#restore(buffer),
			release: (ended: WGSLBatchInterface) => this.#release(ended),
			fail: (error: WGSLError) => this.#fail(error),
			track: (work: Promise<unknown>) => this.#track(work),
			trace: this.#tracer,
			queries: this.#queries,
			timestamps: this.#timestamps,
			record: (record: WGSLTraceRecord) => {
				if (this.#failure === undefined) this.#trace = record
			},
		})
		device.lost.then((info) => this.#lose(info))
	}

	get device(): GPUDevice {
		return this.#device
	}

	get extensions(): Readonly<Record<WGSLExtension, boolean>> {
		return this.#extensions
	}

	get languages(): Readonly<Record<WGSLLanguage, boolean>> {
		return this.#languages
	}

	get subgroup(): Required<WGSLSubgroupRange> | undefined {
		return this.#subgroup
	}

	get status(): WGSLSessionStatus {
		return this.#ending !== undefined
			? 'destroyed'
			: this.#failure === undefined
				? 'open'
				: 'failed'
	}

	get trace(): WGSLTraceRecord | undefined {
		return this.#trace
	}

	async prepare<S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap>(
		program: WGSLProgram<S, F, O>,
		options?: WGSLPrepareOptions<O>,
	): Promise<WGSLStatementInterface<S, F, O>> {
		this.#check()
		const { name, entry } = program
		const resolved = resolveOptions(
			options,
			{
				extensions: optionalGroupOption({
					f16: optionalOption(isBoolean),
					subgroups: optionalOption(isBoolean),
				}),
				constants: optionalOption(isRecord),
			},
			{
				refuse: (fault) => {
					const cause = optionFaultToError(fault, 'WGSLSession.prepare')
					return new WGSLError(`The prepare options are malformed: ${cause.message}`, {
						code: 'ARGUMENT',
						context: { name, reason: fault.reason, path: fault.path },
						cause,
					})
				},
			},
		)
		const extensions: Readonly<Record<WGSLExtension, boolean>> = Object.freeze({
			f16: this.#extensions.f16 && resolved.extensions?.f16 !== false,
			subgroups: this.#extensions.subgroups && resolved.extensions?.subgroups !== false,
		})
		const renderOptions: WGSLRenderOptions = pickDefined({
			extensions,
			languages: this.#languages,
			subgroup: extensions.subgroups ? this.#subgroup : undefined,
		})
		const slots: WGSLSlotMap = program.slots
		const slotEntries = Object.entries(slots)
		const halfSlots = slotEntries
			.filter(
				([, slot]) =>
					slot.element === 'f16' || slot.element === 'vec2h' || slot.element === 'vec4h',
			)
			.map(([slotName]) => slotName)
		if (halfSlots.length > 0 && !extensions.f16) {
			throw new WGSLError(
				`The program ${preview(name)} declares half-precision storage slots (${halfSlots.map(preview).join(', ')}), which need the f16 extension active on this pipeline.`,
				{ code: 'VALIDATION', context: { name, slots: halfSlots, extension: 'f16' } },
			)
		}
		const [constantsKey, stageConstants] = this.#constants(
			name,
			program.overrides,
			resolved.constants,
		)
		const slotList = slotEntries.map(([, slot]) => slot)
		this.#fit(name, entry.size, slotList.length, program.uniform.struct.size)
		const text = renderWGSLProgram(program, renderOptions)
		const layout = this.#layout(slotList)
		const pipelineKey = constantsKey.length === 0 ? text : `${text}\0${constantsKey}`
		const ready = this.#ready.get(pipelineKey)
		const pipeline =
			ready ??
			(await this.#compile(program, text, pipelineKey, renderOptions, layout, stageConstants))
		this.#check()
		const uniform = this.#group(program.uniform.struct.size)
		return new WGSLStatement(this, {
			program,
			pipeline,
			layout,
			uniform,
			check: this.#batchOptions.check,
		})
	}

	batch(): WGSLBatchInterface {
		this.#check()
		if (this.#batch !== undefined) {
			throw new WGSLError(
				'The session already holds an open batch; submit or abort it before opening another.',
				{ code: 'VALIDATION' },
			)
		}
		const batch = new WGSLBatch(this.#device, this.#batchOptions)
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

	// Validates caller override constants against the program's declarations and builds the cache key and WebGPU stage record.
	#constants(
		name: string,
		overrides: WGSLOverrideMap,
		supplied: Readonly<Record<string, unknown>> | undefined,
	): readonly [key: string, values: Record<string, number> | undefined] {
		const record = supplied ?? {}
		const extra = Object.keys(record).filter((key) => !Object.hasOwn(overrides, key))
		if (extra.length > 0) {
			throw new WGSLError(
				`The program ${preview(name)} declares no override constants named ${extra.map(preview).join(', ')}.`,
				{ code: 'ARGUMENT', context: { name, extra } },
			)
		}
		const entries: ReadonlyArray<
			readonly [name: string, stageKey: string, token: string, value: number]
		> = Object.entries(overrides).flatMap(([key, declaration]) => {
			if (!Object.hasOwn(record, key)) {
				if (declaration.value === undefined) {
					throw new WGSLError(
						`The program ${preview(name)} requires an override constant for ${preview(key)}.`,
						{ code: 'ARGUMENT', context: { name, constant: key } },
					)
				}
				return []
			}
			const raw = record[key]
			const stageKey = declaration.id === undefined ? key : String(declaration.id)
			if (declaration.element === 'bool') {
				if (!isBoolean(raw)) {
					throw new WGSLError(
						`The override constant ${preview(key)} of ${preview(name)} expects a boolean; received ${preview(raw)}.`,
						{ code: 'ARGUMENT', context: { name, constant: key, element: declaration.element } },
					)
				}
				return [[key, stageKey, raw ? 'true' : 'false', raw ? 1 : 0] as const]
			}
			const valid =
				declaration.element === 'u32'
					? isSafeInteger(raw) && !Object.is(raw, -0) && raw >= 0 && raw <= 0xffff_ffff
					: declaration.element === 'i32'
						? isSafeInteger(raw) && !Object.is(raw, -0) && raw >= -0x8000_0000 && raw <= 0x7fff_ffff
						: isFiniteNumber(raw) && Math.abs(raw) <= 3.4028234663852886e38
			if (!valid || !isNumber(raw)) {
				throw new WGSLError(
					`The override constant ${preview(key)} of ${preview(name)} expects a ${declaration.element} value; received ${preview(raw)}.`,
					{ code: 'ARGUMENT', context: { name, constant: key, element: declaration.element } },
				)
			}
			const token = Object.is(raw, -0) ? '-0' : String(raw)
			return [[key, stageKey, token, raw] as const]
		})
		if (entries.length === 0) return ['', undefined]
		const key = entries.map(([overrideName, , token]) => `${overrideName}=${token}`).join('\0')
		const values: Record<string, number> = Object.fromEntries(
			entries.map(([, stageKey, , value]) => [stageKey, value]),
		)
		return [key, values]
	}

	// Throws when a workgroup size, a slot count, or a uniform struct size passes the device's limits.
	#fit(name: string, size: WGSLGrid, count: number, uniformSize: number): void {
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
		if (uniformSize > limits.maxUniformBufferBindingSize) {
			throw new WGSLError(
				`The program ${preview(name)} declares a ${uniformSize}-byte uniform struct, past the device's maxUniformBufferBindingSize of ${limits.maxUniformBufferBindingSize}.`,
				{
					code: 'LIMIT',
					context: { name, size: uniformSize, limit: limits.maxUniformBufferBindingSize },
				},
			)
		}
	}

	// Returns the storage bind-group layout of one slot access and element-stride list, creating it once.
	#layout(slots: readonly WGSLSlot[]): GPUBindGroupLayout {
		const key = slots
			.map((slot) => `${slot.access}:${Math.max(4, WGSL_STORAGE_STRIDES[slot.element])}`)
			.join(',')
		const cached = this.#layouts.get(key)
		if (cached !== undefined) return cached
		const entries = slots.map((slot, binding): GPUBindGroupLayoutEntry => ({
			binding,
			visibility: WGSL_STAGE.compute,
			buffer: {
				type: slot.access === 'read' ? 'read-only-storage' : 'storage',
				minBindingSize: Math.max(4, WGSL_STORAGE_STRIDES[slot.element]),
			},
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

	// Returns the pending or compiled shader module of one rendered text, evicting non-COMPILE failures.
	#module(
		program: WGSLProgram,
		text: string,
		renderOptions: WGSLRenderOptions,
	): Promise<GPUShaderModule> {
		const cached = this.#modules.get(text)
		if (cached !== undefined) return cached
		const created = this.#compileModule(program, text, renderOptions)
		this.#modules.set(text, created)
		created.then(undefined, (error: unknown) => {
			if (!isWGSLError(error) || error.code !== 'COMPILE') this.#modules.delete(text)
		})
		return created
	}

	// Compiles one shader module inside a synchronous error scope; a compiler error names the section its line falls in.
	async #compileModule(
		program: WGSLProgram,
		text: string,
		renderOptions: WGSLRenderOptions,
	): Promise<GPUShaderModule> {
		const { name } = program
		const device = this.#device
		device.pushErrorScope('validation')
		const module = device.createShaderModule({ label: name, code: text })
		const popped = device.popErrorScope()
		const [info, error] = await Promise.all([module.getCompilationInfo(), popped])
		const message = info.messages.find((candidate) => candidate.type === 'error')
		if (message !== undefined) {
			const { lineNum: line, linePos: column } = message
			const section = collectWGSLSections(program, renderOptions).find(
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
				`The device refused the shader module of ${preview(name)}: ${error.message}`,
				{ code: 'VALIDATION', context: { name, message: error.message } },
			)
		}
		return module
	}

	// Returns the pending pipeline of one rendered text and constant specialization, or starts it; a failure other than COMPILE leaves the table.
	#compile(
		program: WGSLProgram,
		text: string,
		pipelineKey: string,
		renderOptions: WGSLRenderOptions,
		layout: GPUBindGroupLayout,
		constants: Record<string, number> | undefined,
	): Promise<GPUComputePipeline> {
		const pending = this.#pending.get(pipelineKey)
		if (pending !== undefined) return pending
		const created = this.#build(program, text, renderOptions, layout, constants)
		this.#pending.set(pipelineKey, created)
		created.then(
			(pipeline) => {
				this.#ready.set(pipelineKey, pipeline)
				this.#pending.delete(pipelineKey)
			},
			(error: unknown) => {
				if (!isWGSLError(error) || error.code !== 'COMPILE') this.#pending.delete(pipelineKey)
			},
		)
		return created
	}

	// Reuses or compiles the shader module, builds the pipeline layout inside a synchronous error scope, and specializes the pipeline.
	async #build(
		program: WGSLProgram,
		text: string,
		renderOptions: WGSLRenderOptions,
		layout: GPUBindGroupLayout,
		constants: Record<string, number> | undefined,
	): Promise<GPUComputePipeline> {
		const { name, entry } = program
		const module = await this.#module(program, text, renderOptions)
		const device = this.#device
		const groups = [layout, this.#uniform]
		device.pushErrorScope('validation')
		const layouts = device.createPipelineLayout({ label: name, bindGroupLayouts: groups })
		const error = await device.popErrorScope()
		if (error !== null) {
			throw new WGSLError(
				`The device refused the pipeline layout of ${preview(name)}: ${error.message}`,
				{ code: 'VALIDATION', context: { name, message: error.message } },
			)
		}
		return this.#pipeline(module, layouts, name, entry.name, constants)
	}

	// Creates the compute pipeline and maps the device's refusal to code VALIDATION.
	async #pipeline(
		module: GPUShaderModule,
		layout: GPUPipelineLayout,
		name: string,
		entry: string,
		constants: Record<string, number> | undefined,
	): Promise<GPUComputePipeline> {
		const compute: GPUProgrammableStage =
			constants === undefined
				? { module, entryPoint: entry }
				: { module, entryPoint: entry, constants }
		try {
			return await this.#device.createComputePipelineAsync({ label: name, layout, compute })
		} catch (cause) {
			throw new WGSLError(
				`The device refused the compute pipeline of ${preview(name)}: ${errorToMessage(cause)}`,
				{ code: 'VALIDATION', context: { name }, cause },
			)
		}
	}

	// Leases the smallest idle staging buffer of at least `size` bytes, creating a power-of-two buffer when none fits.
	#lease(size: number): GPUBuffer {
		const buffer = this.#idle(size) ?? this.#allocate(size)
		this.#leased.add(buffer)
		return buffer
	}

	// Returns the smallest unleased, unmapped staging buffer of at least `size` bytes, or `undefined`.
	#idle(size: number): GPUBuffer | undefined {
		return [...this.#staging].reduce<GPUBuffer | undefined>((best, buffer) => {
			if (this.#leased.has(buffer) || buffer.mapState !== 'unmapped' || buffer.size < size) {
				return best
			}
			return best === undefined || buffer.size < best.size ? buffer : best
		}, undefined)
	}

	// Creates a power-of-two staging buffer (at least 256 bytes, capped at maxBufferSize) owned by the session.
	#allocate(size: number): GPUBuffer {
		const limit = this.#device.limits.maxBufferSize
		if (size > limit) {
			throw new WGSLError(
				`A staging allocation of ${size} bytes passes the device's maxBufferSize of ${limit}; split the read.`,
				{ code: 'LIMIT', context: { size, limit } },
			)
		}
		const rounded =
			size <= 256
				? 256
				: size <= 0x8000_0000
					? (1 << (32 - Math.clz32(size - 1))) >>> 0
					: 2 ** Math.ceil(Math.log2(size))
		const allocated = Math.min(limit, rounded)
		const usage = WGSL_USAGE.read | WGSL_USAGE.destination
		const buffer = this.#device.createBuffer({ label: 'wgsl staging', size: allocated, usage })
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

	// Retires unleased staging buffers until the pool holds 8 while no batch is open.
	#trim(): void {
		if (this.#batch !== undefined || this.#ending !== undefined) return
		const idle = [...this.#staging].filter((buffer) => !this.#leased.has(buffer))
		const excess = idle.slice(0, Math.max(0, this.#staging.size - 8))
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
		this.#modules.clear()
		this.#ready.clear()
		this.#pending.clear()
		this.#layouts.clear()
		this.#groups.clear()
	}
}
