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
 * uniform struct size, a workgroup size, linked workgroup storage, or a slot count passes the
 * device's limits; with code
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
		this.#budget(name, text, program.overrides, resolved.constants)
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

	// Rejects a linked program whose static var<workgroup> declarations exceed maxComputeWorkgroupStorageSize.
	#budget(
		name: string,
		text: string,
		overrides: WGSLOverrideMap,
		supplied: Readonly<Record<string, unknown>> | undefined,
	): void {
		const limit = this.#device.limits?.maxComputeWorkgroupStorageSize ?? 16_384
		const stripped = this.#stripComments(text)
		const moduleScope = this.#extractModuleScope(stripped)
		const constants = this.#collectNumericConstants(moduleScope, overrides, supplied)
		const aliases = this.#collectAliases(moduleScope)
		const structs = this.#collectStructs(stripped)
		const cache = new Map<string, { readonly size: number; readonly align: number }>()
		const matches = [
			...moduleScope.matchAll(
				/\bvar\s*<\s*workgroup\s*>\s+[A-Za-z_][A-Za-z0-9_]*\s*:\s*([^;=]+?)\s*(?:=[^;]*)?;/gu,
			),
		]
		const bytes = matches.reduce((total, match) => {
			const typeText = match[1]?.trim() ?? ''
			const layout = this.#resolveWGSLType(typeText, structs, aliases, constants, cache, new Set())
			if (layout === undefined) return total
			const aligned = Math.ceil(layout.size / layout.align) * layout.align
			const padded = Math.ceil(aligned / 16) * 16
			return total + padded
		}, 0)
		if (bytes > limit) {
			throw new WGSLError(
				`The workgroup storage of ${preview(name)} requires ${bytes} bytes, exceeding the device limit of ${limit} bytes.`,
				{ code: 'LIMIT', context: { name, bytes, limit } },
			)
		}
	}

	// Strips WGSL line comments and nested block comments while keeping token separation.
	#stripComments(source: string): string {
		const chunks: string[] = []
		let depth = 0
		let inLine = false
		let skipNext = false
		let spanStart = 0
		for (let index = 0; index < source.length; index += 1) {
			if (skipNext) {
				skipNext = false
				continue
			}
			const ch = source[index]
			const next = source[index + 1]
			if (inLine) {
				if (ch === '\n') {
					inLine = false
					spanStart = index
				}
				continue
			}
			if (depth > 0) {
				if (ch === '/' && next === '*') {
					depth += 1
					skipNext = true
				} else if (ch === '*' && next === '/') {
					depth -= 1
					skipNext = true
					if (depth === 0) {
						chunks.push(' ')
						spanStart = index + 2
					}
				}
				continue
			}
			if (ch === '/' && next === '/') {
				if (index > spanStart) chunks.push(source.slice(spanStart, index))
				inLine = true
				skipNext = true
			} else if (ch === '/' && next === '*') {
				if (index > spanStart) chunks.push(source.slice(spanStart, index))
				depth = 1
				skipNext = true
			}
		}
		if (depth === 0 && !inLine && spanStart < source.length) {
			chunks.push(source.slice(spanStart))
		}
		return chunks.join('')
	}

	// Replaces braced block bodies with empty braces so module-scope matching ignores function bodies.
	#extractModuleScope(source: string): string {
		const chunks: string[] = []
		let braceDepth = 0
		let spanStart = 0
		for (let index = 0; index < source.length; index += 1) {
			const ch = source[index]
			if (ch === '{') {
				if (braceDepth === 0) chunks.push(source.slice(spanStart, index + 1))
				braceDepth += 1
			} else if (ch === '}' && braceDepth > 0) {
				braceDepth -= 1
				if (braceDepth === 0) spanStart = index
			}
		}
		if (braceDepth === 0 && spanStart < source.length) {
			chunks.push(source.slice(spanStart))
		}
		return chunks.join('')
	}

	// Collects numeric override and module-scope const values for array-length resolution.
	#collectNumericConstants(
		moduleScope: string,
		overrides: WGSLOverrideMap,
		supplied: Readonly<Record<string, unknown>> | undefined,
	): ReadonlyMap<string, number> {
		const constants = new Map<string, number>()
		for (const [key, declaration] of Object.entries(overrides)) {
			if (declaration.element !== 'u32' && declaration.element !== 'i32') continue
			const raw =
				supplied !== undefined && Object.hasOwn(supplied, key) ? supplied[key] : declaration.value
			if (isSafeInteger(raw)) constants.set(key, raw)
		}
		for (const match of moduleScope.matchAll(
			/\boverride\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([^=]+?))?\s*=\s*([^;]+)\s*;/gu,
		)) {
			const ident = match[1]
			const scalarType = match[2]?.trim()
			const expr = match[3]
			if (ident === undefined || expr === undefined || constants.has(ident)) continue
			if (scalarType !== undefined && scalarType !== 'u32' && scalarType !== 'i32') continue
			const evaluated = this.#evaluateCount(expr, constants)
			if (evaluated !== undefined) constants.set(ident, evaluated)
		}
		const constDecls = [
			...moduleScope.matchAll(
				/\bconst\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([^=]+?))?\s*=\s*([^;]+)\s*;/gu,
			),
		].flatMap((match): ReadonlyArray<readonly [string, string]> => {
			const ident = match[1]
			const scalarType = match[2]?.trim()
			const expr = match[3]
			if (ident === undefined || expr === undefined) return []
			if (scalarType !== undefined && scalarType !== 'u32' && scalarType !== 'i32') return []
			return [[ident, expr]]
		})
		for (let pass = 0; pass < constDecls.length; pass += 1) {
			for (const [constName, expr] of constDecls) {
				if (constants.has(constName)) continue
				const evaluated = this.#evaluateCount(expr, constants)
				if (evaluated !== undefined) constants.set(constName, evaluated)
			}
		}
		return constants
	}

	// Collects module-scope WGSL type aliases.
	#collectAliases(moduleScope: string): ReadonlyMap<string, string> {
		const aliases = new Map<string, string>()
		for (const match of moduleScope.matchAll(
			/\b(?:alias|type)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+)\s*;/gu,
		)) {
			const aliasName = match[1]
			const target = match[2]?.trim()
			if (aliasName !== undefined && target !== undefined && target.length > 0) {
				aliases.set(aliasName, target)
			}
		}
		return aliases
	}

	// Collects declared WGSL structs and their unparsed member bodies.
	#collectStructs(stripped: string): ReadonlyMap<string, string> {
		const structs = new Map<string, string>()
		for (const match of stripped.matchAll(/\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^{}]*)\}/gu)) {
			const structName = match[1]
			const body = match[2]
			if (structName !== undefined && body !== undefined) structs.set(structName, body)
		}
		return structs
	}

	// Resolves a WGSL type expression to its byte size and alignment, or undefined if unresolvable.
	#resolveWGSLType(
		typeExpr: string,
		structs: ReadonlyMap<string, string>,
		aliases: ReadonlyMap<string, string>,
		constants: ReadonlyMap<string, number>,
		cache: Map<string, { readonly size: number; readonly align: number }>,
		seen: ReadonlySet<string>,
	): { readonly size: number; readonly align: number } | undefined {
		const raw = typeExpr.trim()
		if (raw.length === 0) return undefined
		const aliasTarget = aliases.get(raw)
		if (aliasTarget !== undefined) {
			if (seen.has(raw)) return undefined
			return this.#resolveWGSLType(
				aliasTarget,
				structs,
				aliases,
				constants,
				cache,
				new Set([...seen, raw]),
			)
		}
		const cachedStruct = cache.get(raw)
		if (cachedStruct !== undefined) return cachedStruct
		const structBody = structs.get(raw)
		if (structBody !== undefined) {
			if (seen.has(raw)) return undefined
			return this.#computeStructLayout(
				raw,
				structBody,
				structs,
				aliases,
				constants,
				cache,
				new Set([...seen, raw]),
			)
		}
		if (raw === 'f32' || raw === 'i32' || raw === 'u32' || raw === 'bool') {
			return { size: 4, align: 4 }
		}
		if (raw === 'f16') return { size: 2, align: 2 }
		if (raw === 'vec2f' || raw === 'vec2i' || raw === 'vec2u') return { size: 8, align: 8 }
		if (raw === 'vec2h') return { size: 4, align: 4 }
		if (raw === 'vec3f' || raw === 'vec3i' || raw === 'vec3u') return { size: 12, align: 16 }
		if (raw === 'vec3h') return { size: 6, align: 8 }
		if (raw === 'vec4f' || raw === 'vec4i' || raw === 'vec4u') return { size: 16, align: 16 }
		if (raw === 'vec4h') return { size: 8, align: 8 }
		const atomicMatch = raw.match(/^atomic\s*<\s*(.+)\s*>$/u)
		if (atomicMatch !== null) {
			const inner = this.#resolveWGSLType(
				atomicMatch[1] ?? '',
				structs,
				aliases,
				constants,
				cache,
				seen,
			)
			return inner !== undefined && inner.size === 4 && inner.align === 4 ? inner : undefined
		}
		const vecMatch = raw.match(/^vec([234])\s*<\s*(.+)\s*>$/u)
		if (vecMatch !== null) {
			const lanes = Number(vecMatch[1])
			const elem = this.#resolveWGSLType(
				vecMatch[2] ?? '',
				structs,
				aliases,
				constants,
				cache,
				seen,
			)
			if (elem === undefined || elem.size !== elem.align || (elem.size !== 2 && elem.size !== 4)) {
				return undefined
			}
			const align = (lanes === 2 ? 2 : 4) * elem.size
			return { size: lanes * elem.size, align }
		}
		const matAliasMatch = raw.match(/^mat([234])x([234])([fh])$/u)
		if (matAliasMatch !== null) {
			const cols = Number(matAliasMatch[1])
			const rows = Number(matAliasMatch[2])
			const scalar = matAliasMatch[3] === 'h' ? 2 : 4
			const colAlign = (rows === 2 ? 2 : 4) * scalar
			return { size: cols * colAlign, align: colAlign }
		}
		const matMatch = raw.match(/^mat([234])x([234])\s*<\s*(.+)\s*>$/u)
		if (matMatch !== null) {
			const cols = Number(matMatch[1])
			const rows = Number(matMatch[2])
			const elem = this.#resolveWGSLType(
				matMatch[3] ?? '',
				structs,
				aliases,
				constants,
				cache,
				seen,
			)
			if (elem === undefined || elem.size !== elem.align || (elem.size !== 2 && elem.size !== 4)) {
				return undefined
			}
			const colAlign = (rows === 2 ? 2 : 4) * elem.size
			return { size: cols * colAlign, align: colAlign }
		}
		const arrayMatch = raw.match(/^array\s*<([\s\S]+)>$/u)
		if (arrayMatch !== null) {
			const args = this.#splitTopLevel(arrayMatch[1] ?? '', ',')
			if (args.length !== 2) return undefined
			const elem = this.#resolveWGSLType(args[0] ?? '', structs, aliases, constants, cache, seen)
			const count = this.#evaluateCount(args[1] ?? '', constants)
			if (elem === undefined || count === undefined || !isSafeInteger(count) || count <= 0) {
				return undefined
			}
			const stride = Math.ceil(elem.size / elem.align) * elem.align
			const size = stride * count
			return isFiniteNumber(size) ? { size, align: elem.align } : undefined
		}
		return undefined
	}

	// Computes and caches WGSL struct byte size and alignment from its member declarations.
	#computeStructLayout(
		structName: string,
		body: string,
		structs: ReadonlyMap<string, string>,
		aliases: ReadonlyMap<string, string>,
		constants: ReadonlyMap<string, number>,
		cache: Map<string, { readonly size: number; readonly align: number }>,
		seen: ReadonlySet<string>,
	): { readonly size: number; readonly align: number } | undefined {
		const members = this.#splitTopLevel(body, ',')
			.map((part) => part.trim())
			.filter((part) => part.length > 0)
		if (members.length === 0) return undefined
		const layout = members.reduce<{ readonly cursor: number; readonly align: number } | undefined>(
			(acc, member) => {
				if (acc === undefined) return undefined
				const parsed = this.#parseMemberAttributes(member, constants, undefined, undefined)
				if (parsed === undefined) return undefined
				const colon = parsed.rest.indexOf(':')
				if (colon === -1) return undefined
				const memberType = parsed.rest.slice(colon + 1).trim()
				const memberLayout = this.#resolveWGSLType(
					memberType,
					structs,
					aliases,
					constants,
					cache,
					seen,
				)
				if (memberLayout === undefined) return undefined
				const align =
					parsed.align !== undefined
						? Math.max(memberLayout.align, parsed.align)
						: memberLayout.align
				const size =
					parsed.size !== undefined ? Math.max(memberLayout.size, parsed.size) : memberLayout.size
				const offset = Math.ceil(acc.cursor / align) * align
				return { cursor: offset + size, align: Math.max(acc.align, align) }
			},
			{ cursor: 0, align: 1 },
		)
		if (layout === undefined) return undefined
		const totalSize = Math.ceil(layout.cursor / layout.align) * layout.align
		const result = { size: totalSize, align: layout.align }
		cache.set(structName, result)
		return result
	}

	// Extracts @align and @size member attributes before a struct field declaration.
	#parseMemberAttributes(
		text: string,
		constants: ReadonlyMap<string, number>,
		customAlign: number | undefined,
		customSize: number | undefined,
	):
		| {
				readonly align: number | undefined
				readonly size: number | undefined
				readonly rest: string
		  }
		| undefined {
		const trimmed = text.trimStart()
		if (!trimmed.startsWith('@')) return { align: customAlign, size: customSize, rest: trimmed }
		const nameMatch = trimmed.match(/^@([A-Za-z_][A-Za-z0-9_]*)\s*/u)
		if (nameMatch === null) return undefined
		const attrName = nameMatch[1]
		const afterName = nameMatch[0].length
		if (trimmed[afterName] !== '(') {
			return this.#parseMemberAttributes(
				trimmed.slice(afterName),
				constants,
				customAlign,
				customSize,
			)
		}
		const closeIndex = this.#findClosingParen(trimmed, afterName)
		if (closeIndex === -1) return undefined
		const arg = trimmed.slice(afterName + 1, closeIndex)
		const rest = trimmed.slice(closeIndex + 1)
		if (attrName === 'align') {
			const value = this.#evaluateCount(arg, constants)
			if (value === undefined || value <= 0 || (value & (value - 1)) !== 0) return undefined
			return this.#parseMemberAttributes(rest, constants, value, customSize)
		}
		if (attrName === 'size') {
			const value = this.#evaluateCount(arg, constants)
			if (value === undefined || value <= 0) return undefined
			return this.#parseMemberAttributes(rest, constants, customAlign, value)
		}
		return this.#parseMemberAttributes(rest, constants, customAlign, customSize)
	}

	// Finds the matching ')' for '(' at openIndex, or -1 if unbalanced.
	#findClosingParen(text: string, openIndex: number): number {
		let depth = 0
		for (let index = openIndex; index < text.length; index += 1) {
			const ch = text[index]
			if (ch === '(') depth += 1
			else if (ch === ')') {
				depth -= 1
				if (depth === 0) return index
			}
		}
		return -1
	}

	// Splits text on delimiter only outside <...>, (...), and [...] template/paren groups.
	#splitTopLevel(text: string, delimiter: string): readonly string[] {
		const parts: string[] = []
		let angleDepth = 0
		let parenDepth = 0
		let bracketDepth = 0
		let skipNext = false
		let start = 0
		for (let index = 0; index < text.length; index += 1) {
			if (skipNext) {
				skipNext = false
				continue
			}
			const ch = text[index]
			const next = text[index + 1]
			if (ch === '(') parenDepth += 1
			else if (ch === ')') parenDepth = Math.max(0, parenDepth - 1)
			else if (ch === '[') bracketDepth += 1
			else if (ch === ']') bracketDepth = Math.max(0, bracketDepth - 1)
			else if (parenDepth === 0 && bracketDepth === 0) {
				if (ch === '-' && next === '>') {
					skipNext = true
					continue
				}
				if (ch === '<') {
					if (next === '<' || next === '=') skipNext = true
					else angleDepth += 1
					continue
				}
				if (ch === '>') {
					if (next === '=') skipNext = true
					else angleDepth = Math.max(0, angleDepth - 1)
					continue
				}
			}
			if (ch === delimiter && angleDepth === 0 && parenDepth === 0 && bracketDepth === 0) {
				parts.push(text.slice(start, index))
				start = index + 1
			}
		}
		parts.push(text.slice(start))
		return parts
	}

	// Evaluates a static integer expression of WGSL literals, const/override identifiers, and integer ops.
	#evaluateCount(expr: string, constants: ReadonlyMap<string, number>): number | undefined {
		const trimmed = expr.trim()
		if (trimmed.length === 0) return undefined
		const [value, next] = this.#parseBinary(trimmed, 0, 0, constants)
		if (value === undefined || !isSafeInteger(value)) return undefined
		return this.#skipSpaces(trimmed, next) === trimmed.length ? value : undefined
	}

	// Parses a binary expression at precedence level 0..5.
	#parseBinary(
		expr: string,
		pos: number,
		level: number,
		constants: ReadonlyMap<string, number>,
	): readonly [number | undefined, number] {
		const [left, next] =
			level >= 5
				? this.#parseUnary(expr, pos, constants)
				: this.#parseBinary(expr, pos, level + 1, constants)
		return this.#parseBinaryTail(expr, next, left, level, constants)
	}

	// Continues parsing left-associative binary operators at precedence level 0..5.
	#parseBinaryTail(
		expr: string,
		pos: number,
		left: number | undefined,
		level: number,
		constants: ReadonlyMap<string, number>,
	): readonly [number | undefined, number] {
		const start = this.#skipSpaces(expr, pos)
		const ch = expr[start]
		const two = expr.slice(start, start + 2)
		const op =
			level === 0 && ch === '|' && two !== '||'
				? '|'
				: level === 1 && ch === '^'
					? '^'
					: level === 2 && ch === '&' && two !== '&&'
						? '&'
						: level === 3 && (two === '<<' || two === '>>')
							? two
							: level === 4 && (ch === '+' || ch === '-')
								? ch
								: level === 5 && (ch === '*' || ch === '/' || ch === '%')
									? ch
									: undefined
		if (op === undefined) return [left, start]
		const [right, next] =
			level >= 5
				? this.#parseUnary(expr, start + op.length, constants)
				: this.#parseBinary(expr, start + op.length, level + 1, constants)
		const raw =
			left === undefined || right === undefined
				? undefined
				: op === '|'
					? left | right
					: op === '^'
						? left ^ right
						: op === '&'
							? left & right
							: op === '<<'
								? right >= 0 && right <= 30
									? left * 2 ** right
									: undefined
								: op === '>>'
									? right >= 0 && right <= 31
										? Math.floor(left / 2 ** right)
										: undefined
									: op === '+'
										? left + right
										: op === '-'
											? left - right
											: op === '*'
												? left * right
												: right === 0
													? undefined
													: op === '/'
														? Math.trunc(left / right)
														: left % right
		const combined = raw !== undefined && isSafeInteger(raw) ? raw : undefined
		return this.#parseBinaryTail(expr, next, combined, level, constants)
	}

	// Parses unary + or - before a primary integer expression.
	#parseUnary(
		expr: string,
		pos: number,
		constants: ReadonlyMap<string, number>,
	): readonly [number | undefined, number] {
		const start = this.#skipSpaces(expr, pos)
		const ch = expr[start]
		if (ch === '+' || ch === '-') {
			const [inner, next] = this.#parseUnary(expr, start + 1, constants)
			const value = inner === undefined ? undefined : ch === '-' ? -inner : inner
			return [value !== undefined && isSafeInteger(value) ? value : undefined, next]
		}
		return this.#parsePrimary(expr, start, constants)
	}

	// Parses a parenthesized expression, WGSL integer literal, or known constant identifier.
	#parsePrimary(
		expr: string,
		pos: number,
		constants: ReadonlyMap<string, number>,
	): readonly [number | undefined, number] {
		const start = this.#skipSpaces(expr, pos)
		const rest = expr.slice(start)
		if (rest.startsWith('(')) {
			const [inner, afterInner] = this.#parseBinary(expr, start + 1, 0, constants)
			const close = this.#skipSpaces(expr, afterInner)
			if (expr[close] !== ')') return [undefined, close]
			return [inner, close + 1]
		}
		const hexMatch = rest.match(/^(0[xX][0-9A-Fa-f]+)([ui]?)(?![A-Za-z0-9_.])/u)
		if (hexMatch !== null) {
			const parsed = Number.parseInt(hexMatch[1] ?? '', 16)
			return [isSafeInteger(parsed) ? parsed : undefined, start + hexMatch[0].length]
		}
		const decMatch = rest.match(/^([0-9]+)([ui]?)(?![A-Za-z0-9_.])/u)
		if (decMatch !== null) {
			const digits = decMatch[1] ?? ''
			if (digits.length > 1 && digits.startsWith('0')) return [undefined, start]
			const parsed = Number.parseInt(digits, 10)
			return [isSafeInteger(parsed) ? parsed : undefined, start + decMatch[0].length]
		}
		const identMatch = rest.match(/^([A-Za-z_][A-Za-z0-9_]*)/u)
		if (identMatch !== null) {
			const afterIdent = this.#skipSpaces(expr, start + identMatch[0].length)
			if (expr[afterIdent] === '(') return [undefined, afterIdent]
			return [constants.get(identMatch[1] ?? ''), start + identMatch[0].length]
		}
		return [undefined, start]
	}

	// Advances pos past ASCII whitespace.
	#skipSpaces(text: string, pos: number): number {
		for (let index = pos; index < text.length; index += 1) {
			const ch = text[index]
			if (ch !== ' ' && ch !== '\t' && ch !== '\n' && ch !== '\r') return index
		}
		return text.length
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
				if (this.#ending === undefined) this.#ready.set(pipelineKey, pipeline)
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
		this.#check()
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
		this.#check()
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
