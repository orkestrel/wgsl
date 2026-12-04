import type {
	WGSLBatchInterface,
	WGSLBinding,
	WGSLFragment,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSessionStatus,
} from '@src/core'
import type { MatrixCase, MatrixSubject, RecorderInterface } from '@orkestrel/test'
import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	isWGSLError,
	WGSL_HALF,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
	WGSL_USAGE,
} from '@src/core'
import {
	buildMatrixSubjects,
	captureError,
	createRecorder,
	requireValue,
	waitForDelay,
} from '@orkestrel/test'

/** Holds the arguments of one `queue.writeBuffer` call, the data being the caller's own `ArrayBuffer`. */
export type WGSLWriteCall = readonly [
	buffer: GPUBuffer,
	offset: number,
	data: ArrayBuffer,
	start: number,
	size: number,
]

/** Pairs a recorder `GPUDevice` with the record of its `queue.writeBuffer` calls. */
export interface WGSLRecorder {
	readonly device: GPUDevice
	readonly writes: RecorderInterface<WGSLWriteCall>
}

/** Holds the message a recorder device member throws when a test reaches a member it never implements. */
export const WGSL_RECORDER_UNUSED = 'The recorder device implements this member for its type alone.'

/** Holds the adapter information every fake device reports. */
export const WGSL_ADAPTER: GPUAdapterInfo = Object.freeze({
	architecture: '',
	description: '',
	device: '',
	isFallbackAdapter: false,
	subgroupMaxSize: 64,
	subgroupMinSize: 4,
	vendor: '',
})

/**
 * Holds the limits every fake device reports unless a test overrides one.
 *
 * @remarks
 * The values are the WebGPU specification's default limits, with a 256-byte uniform and storage
 * offset alignment.
 */
export const WGSL_LIMITS: GPUSupportedLimits = Object.freeze({
	maxBindGroups: 4,
	maxBindGroupsPlusVertexBuffers: 24,
	maxBindingsPerBindGroup: 1000,
	maxBufferSize: 268_435_456,
	maxColorAttachmentBytesPerSample: 32,
	maxColorAttachments: 8,
	maxComputeInvocationsPerWorkgroup: 256,
	maxComputeWorkgroupSizeX: 256,
	maxComputeWorkgroupSizeY: 256,
	maxComputeWorkgroupSizeZ: 64,
	maxComputeWorkgroupStorageSize: 16_384,
	maxComputeWorkgroupsPerDimension: 65_535,
	maxDynamicStorageBuffersPerPipelineLayout: 4,
	maxDynamicUniformBuffersPerPipelineLayout: 8,
	maxInterStageShaderVariables: 16,
	maxSampledTexturesPerShaderStage: 16,
	maxSamplersPerShaderStage: 16,
	maxStorageBufferBindingSize: 134_217_728,
	maxStorageBuffersPerShaderStage: 8,
	maxStorageTexturesPerShaderStage: 4,
	maxTextureArrayLayers: 256,
	maxTextureDimension1D: 8192,
	maxTextureDimension2D: 8192,
	maxTextureDimension3D: 2048,
	maxUniformBufferBindingSize: 65_536,
	maxUniformBuffersPerShaderStage: 12,
	maxVertexAttributes: 16,
	maxVertexBufferArrayStride: 2048,
	maxVertexBuffers: 8,
	minStorageBufferOffsetAlignment: 256,
	minUniformBufferOffsetAlignment: 256,
})

/** Holds the usage of a storage buffer a test binds, copies from, and writes to. */
export const WGSL_STORAGE_USAGE = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination

/**
 * Creates an inert `GPUBuffer` that reports the descriptor's size, usage, and label.
 *
 * @param descriptor - The size, usage, and optional label the buffer reports
 * @returns A buffer whose methods do nothing
 */
export function createWGSLStubBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
	return {
		label: descriptor.label ?? '',
		mapState: 'unmapped',
		size: descriptor.size,
		usage: descriptor.usage,
		destroy: () => undefined,
		getMappedRange: () => new ArrayBuffer(0),
		mapAsync: () => Promise.resolve(),
		unmap: () => undefined,
	}
}

/**
 * Creates a recorder `GPUDevice` whose queue records each `writeBuffer` call and whose `createBuffer` returns an inert buffer.
 *
 * @remarks
 * Every member a slab never reaches throws `WGSL_RECORDER_UNUSED`.
 *
 * @param alignment - The `minUniformBufferOffsetAlignment` the device reports
 * @returns The device and the record of its writes
 */
export function createWGSLRecorder(alignment = 256): WGSLRecorder {
	const writes = createRecorder<WGSLWriteCall>()
	return {
		writes,
		device: {
			label: 'recorder',
			adapterInfo: WGSL_ADAPTER,
			features: new Set<string>(),
			limits: { ...WGSL_LIMITS, minUniformBufferOffsetAlignment: alignment },
			lost: Promise.withResolvers<GPUDeviceLostInfo>().promise,
			onuncapturederror: null,
			queue: {
				label: 'recorder',
				copyExternalImageToTexture: () => undefined,
				onSubmittedWorkDone: () => Promise.resolve(),
				submit: () => undefined,
				writeBuffer: writes.handler,
				writeTexture: () => undefined,
			},
			createBindGroup: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createBindGroupLayout: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createBuffer: createWGSLStubBuffer,
			createCommandEncoder: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createComputePipeline: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createComputePipelineAsync: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createPipelineLayout: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createQuerySet: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderBundleEncoder: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderPipeline: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderPipelineAsync: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createSampler: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createShaderModule: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createTexture: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			destroy: () => undefined,
			importExternalTexture: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			popErrorScope: () => Promise.resolve(null),
			pushErrorScope: () => undefined,
			addEventListener: () => undefined,
			removeEventListener: () => undefined,
			dispatchEvent: () => false,
		},
	}
}

/**
 * Holds the multiply uniform block of `infer/src/core/constants.ts:431-440`, member by member, with one pass's values.
 *
 * @remarks
 * `count` carries `0xFFFFFFFF`, the largest `u32`.
 */
export const WGSL_MULTIPLY_BLOCK = Object.freeze({
	fields: Object.freeze({
		weights: 'u32',
		scales: 'u32',
		rows: 'u32',
		columns: 'u32',
		source: 'u32',
		destination: 'u32',
		stride: 'u32',
		count: 'u32',
	} as const),
	values: Object.freeze({
		weights: 0,
		scales: 4096,
		rows: 64,
		columns: 128,
		source: 0,
		destination: 8192,
		stride: 128,
		count: 0xffff_ffff,
	}),
})

/**
 * Holds the normalize uniform block of `infer/src/core/constants.ts:1825-1837`, member by member, with one pass's values.
 *
 * @remarks
 * Every member is a `u32`, as in infer: `gain` is a word index into the weights
 * (`infer/src/core/constants.ts:1865`), and `epsilon` carries `0x358637BD`, the binary32 bits of
 * `1e-6`, which the shader reads through `bitcast<f32>` (`:1862`).
 */
export const WGSL_NORM_BLOCK = Object.freeze({
	fields: Object.freeze({
		source: 'u32',
		sourceStride: 'u32',
		sourcePitch: 'u32',
		destination: 'u32',
		destinationStride: 'u32',
		destinationPitch: 'u32',
		count: 'u32',
		heads: 'u32',
		width: 'u32',
		gain: 'u32',
		epsilon: 'u32',
	} as const),
	values: Object.freeze({
		source: 0,
		sourceStride: 576,
		sourcePitch: 0,
		destination: 576,
		destinationStride: 576,
		destinationPitch: 0,
		count: 1,
		heads: 1,
		width: 576,
		gain: 1152,
		epsilon: 0x3586_37bd,
	}),
})

/**
 * Holds the rotate uniform block of `infer/src/core/constants.ts:1902-1912`, member by member, with one pass's values.
 *
 * @remarks
 * Every member is a `u32`, as in infer, `past` included.
 */
export const WGSL_ROTATE_BLOCK = Object.freeze({
	fields: Object.freeze({
		base: 'u32',
		stride: 'u32',
		heads: 'u32',
		pitch: 'u32',
		pairs: 'u32',
		interleaved: 'u32',
		past: 'u32',
		count: 'u32',
		angles: 'u32',
	} as const),
	values: Object.freeze({
		base: 0,
		stride: 64,
		heads: 8,
		pitch: 128,
		pairs: 32,
		interleaved: 1,
		past: 5,
		count: 4,
		angles: 0,
	}),
})

/**
 * Holds the words `buildPassUniforms` (`infer/src/core/helpers.ts:30394-30406`) returns for the multiply, normalize, and rotate passes at a 256-byte alignment.
 *
 * @remarks
 * Each pass fills a 64-word slot with its parameters in member order, and the rest of its slot is
 * zeros.
 */
export const WGSL_BLOCK_WORDS: readonly number[] = Object.freeze([
	...[0, 4096, 64, 128, 0, 8192, 128, 0xffff_ffff],
	...Array.from({ length: 56 }, () => 0),
	...[0, 576, 0, 576, 576, 0, 1, 1, 576, 1152, 0x3586_37bd],
	...Array.from({ length: 53 }, () => 0),
	...[0, 64, 8, 128, 32, 1, 5, 4, 0],
	...Array.from({ length: 55 }, () => 0),
])

/**
 * Holds a uniform block of `u32`, `f32`, and `i32` members whose values are `-0`, the smallest `f32` subnormal, and `-5`.
 *
 * @remarks
 * No infer block declares an `f32` or `i32` member, so this block is the package's own.
 */
export const WGSL_MIXED_BLOCK = Object.freeze({
	fields: Object.freeze({ count: 'u32', scale: 'f32', tiny: 'f32', past: 'i32' } as const),
	values: Object.freeze({ count: 64, scale: -0, tiny: 2 ** -149, past: -5 }),
})

/**
 * Holds the words `buildPassUniforms` (`infer/src/core/helpers.ts:30394-30406`) returns for the mixed block at a 256-byte alignment.
 *
 * @remarks
 * The parameters are `[64, readFloatBits(-0), readFloatBits(2 ** -149), -5]`, so `-0` is
 * `0x80000000`, the smallest subnormal is `0x00000001`, and `-5` is `0xFFFFFFFB` after the
 * `Uint32Array` conversion. The rest of the 64-word slot is zeros.
 */
export const WGSL_MIXED_WORDS: readonly number[] = Object.freeze([
	...[64, 0x8000_0000, 0x0000_0001, 0xffff_fffb],
	...Array.from({ length: 60 }, () => 0),
])

/** Holds the fragment both sides of the diamond use. */
export const WGSL_DIAMOND_BASE = createWGSLFragment({
	name: 'base',
	source: 'fn base(value: f32) -> f32 { return value; }',
})

/** Holds the left side of the diamond, which uses `WGSL_DIAMOND_BASE`. */
export const WGSL_DIAMOND_LEFT = createWGSLFragment({
	name: 'left',
	source: 'fn left(value: f32) -> f32 { return base(value) + 1.0; }',
	uses: [WGSL_DIAMOND_BASE],
})

/** Holds the right side of the diamond, which uses `WGSL_DIAMOND_BASE`. */
export const WGSL_DIAMOND_RIGHT = createWGSLFragment({
	name: 'right',
	source: 'fn right(value: f32) -> f32 { return base(value) * 2.0; }',
	uses: [WGSL_DIAMOND_BASE],
})

/** Holds the top of the diamond, which uses `WGSL_DIAMOND_LEFT` and `WGSL_DIAMOND_RIGHT`. */
export const WGSL_DIAMOND_TOP = createWGSLFragment({
	name: 'top',
	source: 'fn top(value: f32) -> f32 { return left(value) + right(value); }',
	uses: [WGSL_DIAMOND_LEFT, WGSL_DIAMOND_RIGHT],
})

/**
 * Creates two fragments named `first` and `second` that use each other.
 *
 * @remarks
 * `createWGSLFragment` copies and freezes its uses, so it cannot build a cycle; these fragments are
 * plain objects.
 *
 * @returns The `first` fragment and the `second` fragment
 */
export function createWGSLCycle(): readonly [first: WGSLFragment, second: WGSLFragment] {
	const uses: WGSLFragment[] = []
	const first: WGSLFragment = { name: 'first', source: 'fn first() {}', uses }
	const second: WGSLFragment = { name: 'second', source: 'fn second() {}', uses: [first] }
	uses.push(second)
	return [first, second]
}

/**
 * Names one call the counting device records: a device method by its own name, and a member of
 * another object as `<object>.<method>`, the names `createDawnCounter` logs on a real device.
 */
export type WGSLMethod =
	| 'createBuffer'
	| 'createBindGroup'
	| 'createBindGroupLayout'
	| 'createPipelineLayout'
	| 'createShaderModule'
	| 'createComputePipeline'
	| 'createComputePipelineAsync'
	| 'createCommandEncoder'
	| 'pushErrorScope'
	| 'popErrorScope'
	| 'destroy'
	| 'queue.submit'
	| 'queue.writeBuffer'
	| 'queue.onSubmittedWorkDone'
	| 'encoder.beginComputePass'
	| 'encoder.copyBufferToBuffer'
	| 'encoder.clearBuffer'
	| 'encoder.finish'
	| 'pass.setPipeline'
	| 'pass.setBindGroup'
	| 'pass.dispatchWorkgroups'
	| 'pass.end'
	| 'buffer.mapAsync'
	| 'buffer.getMappedRange'
	| 'buffer.unmap'
	| 'buffer.destroy'
	| 'module.getCompilationInfo'

/** Holds one call the counting device records. */
export type WGSLCall = readonly [method: WGSLMethod]

/** Holds one `setBindGroup` call: the group index, the group, and a copy of the dynamic offsets it read. */
export type WGSLBindCall = readonly [
	index: number,
	group: GPUBindGroup | null,
	offsets: readonly number[],
]

/** Holds one `copyBufferToBuffer` call in its 5-argument form. */
export type WGSLCopyCall = readonly [
	source: GPUBuffer,
	from: number,
	destination: GPUBuffer,
	to: number,
	size: number,
]

/** Holds one `clearBuffer` call: the buffer, its byte offset, and its byte size, defaults resolved. */
export type WGSLClearCall = readonly [buffer: GPUBuffer, offset: number, size: number]

/** Holds one `dispatchWorkgroups` call's workgroup counts. */
export type WGSLDispatchCall = readonly [x: number, y: number, z: number]

/** Configures what a shader module reports when its code carries a marker. */
export interface WGSLShaderRule {
	/** Lists the compilation messages `getCompilationInfo` reports. Default: none. */
	readonly messages?: readonly GPUCompilationMessage[]
	/** Holds the message of the validation error `createShaderModule` raises. Default: none. */
	readonly error?: string
}

/** Configures a counting device's limits and features. */
export interface WGSLCounterOptions {
	/** Replaces each named limit of `WGSL_LIMITS`. */
	readonly limits?: Partial<GPUSupportedLimits>
	/** Lists the features `device.features` reports. Default: none. */
	readonly features?: readonly string[]
}

/** Holds one open error scope of a counting device: its filter and the errors it caught, first first. */
export interface WGSLScope {
	readonly filter: GPUErrorFilter
	readonly errors: GPUError[]
}

/**
 * Holds a `GPUBuffer` of a counting device: real bytes, a real map state, and a destroyed flag.
 *
 * @remarks
 * `mapAsync` moves the state to `pending`, then `mapped` on a later microtask, and rejects when the
 * buffer was destroyed first. `getMappedRange` returns a copy of the bytes and `unmap` detaches each
 * range it handed out, as WebGPU detaches a mapped range on unmap.
 */
export class WGSLCounterBuffer implements GPUBuffer {
	label: string
	readonly size: number
	readonly usage: number
	readonly bytes: Uint8Array<ArrayBuffer>
	readonly ranges = createRecorder<readonly [range: ArrayBuffer]>()
	readonly #calls: RecorderInterface<WGSLCall>
	#state: GPUBufferMapState = 'unmapped'
	#destroyed = false

	/**
	 * Creates a zeroed buffer that records its calls.
	 *
	 * @param descriptor - The size, usage, and optional label
	 * @param calls - The recorder of the owning device
	 */
	constructor(descriptor: GPUBufferDescriptor, calls: RecorderInterface<WGSLCall>) {
		this.label = descriptor.label ?? ''
		this.size = descriptor.size
		this.usage = descriptor.usage
		this.bytes = new Uint8Array(descriptor.size)
		this.#calls = calls
	}

	/** Reports the buffer's map state. */
	get mapState(): GPUBufferMapState {
		return this.#state
	}

	/** Reports whether `destroy` ran. */
	get destroyed(): boolean {
		return this.#destroyed
	}

	/** Destroys the buffer. */
	destroy(): void {
		this.#calls.handler('buffer.destroy')
		this.#destroyed = true
		this.#state = 'unmapped'
	}

	/** Maps the buffer on a later microtask; rejects on a destroyed or already mapped buffer. */
	mapAsync(_mode?: GPUMapModeFlags): Promise<void> {
		this.#calls.handler('buffer.mapAsync')
		if (this.#destroyed || this.#state !== 'unmapped') {
			return Promise.reject(new Error(`A ${this.#state} or destroyed buffer refuses mapAsync.`))
		}
		this.#state = 'pending'
		return Promise.resolve().then(() => this.#settle())
	}

	/** Returns a copy of a mapped range; thrown when the buffer is not mapped. */
	getMappedRange(offset = 0, size = this.size - offset): ArrayBuffer {
		this.#calls.handler('buffer.getMappedRange')
		if (this.#state !== 'mapped') throw new Error('getMappedRange needs a mapped buffer.')
		const range = this.bytes.slice(offset, offset + size).buffer
		this.ranges.handler(range)
		return range
	}

	/** Unmaps the buffer and detaches every range it handed out. */
	unmap(): void {
		this.#calls.handler('buffer.unmap')
		this.#state = 'unmapped'
		for (const [range] of this.ranges.calls) if (!range.detached) range.transfer()
	}

	// Completes a pending mapping, or refuses it when the buffer was destroyed first.
	#settle(): void {
		if (this.#destroyed) throw new Error('The buffer was destroyed before its mapping completed.')
		this.#state = 'mapped'
	}
}

/**
 * Holds a counting `GPUDevice`: every call it, its queue, its encoders, its passes, its modules, and
 * its buffers receive lands in `calls`, a protocol-faithful error scope stack, and switches a test
 * flips to drive failures.
 *
 * @remarks
 * `shader` sets what a module whose code carries a marker reports, `refuse` rejects the next
 * `createComputePipelineAsync`, `raise` puts an error in the innermost matching scope at the next
 * `queue.submit`, `hold` parks every later `onSubmittedWorkDone` until `release`, and `lose`
 * resolves `device.lost`. A copy moves real bytes between `WGSLCounterBuffer` instances; a dispatch
 * computes nothing.
 */
export class WGSLCounter {
	readonly calls = createRecorder<WGSLCall>()
	readonly bindings = createRecorder<WGSLBindCall>()
	readonly copies = createRecorder<WGSLCopyCall>()
	readonly clears = createRecorder<WGSLClearCall>()
	readonly dispatches = createRecorder<WGSLDispatchCall>()
	readonly shaders = createRecorder<readonly [code: string]>()
	readonly device: GPUDevice
	readonly #lost = Promise.withResolvers<GPUDeviceLostInfo>()
	readonly #buffers: WGSLCounterBuffer[] = []
	readonly #scopes: WGSLScope[] = []
	readonly #rules = new Map<string, WGSLShaderRule>()
	readonly #waiting = new Set<PromiseWithResolvers<void>>()
	#refusal: string | undefined
	#fault: readonly [filter: GPUErrorFilter, message: string] | undefined
	#held = false

	/**
	 * Creates a counting device.
	 *
	 * @param options - The limits to replace and the features to report
	 */
	constructor(options?: WGSLCounterOptions) {
		this.device = this.#build(options)
	}

	/** Lists every buffer the device created, in creation order. */
	get buffers(): readonly WGSLCounterBuffer[] {
		return [...this.#buffers]
	}

	/** Counts the recorded calls of one method. */
	count(method: WGSLMethod): number {
		return this.calls.calls.filter(([name]) => name === method).length
	}

	/** Creates a buffer through the device's own `createBuffer` path and returns it typed. */
	buffer(descriptor: GPUBufferDescriptor): WGSLCounterBuffer {
		this.calls.handler('createBuffer')
		const buffer = new WGSLCounterBuffer(descriptor, this.calls)
		this.#buffers.push(buffer)
		return buffer
	}

	/** Sets what every later module whose code carries `marker` reports. */
	shader(marker: string, rule: WGSLShaderRule): void {
		this.#rules.set(marker, rule)
	}

	/** Rejects the next `createComputePipelineAsync` with `message`. */
	refuse(message: string): void {
		this.#refusal = message
	}

	/** Raises an error of `filter` into the innermost matching scope at the next `queue.submit`. */
	raise(filter: GPUErrorFilter, message: string): void {
		this.#fault = [filter, message]
	}

	/** Parks every later `onSubmittedWorkDone` until `release`. */
	hold(): void {
		this.#held = true
	}

	/** Resolves every parked `onSubmittedWorkDone` and stops parking. */
	release(): void {
		this.#held = false
		for (const waiting of this.#waiting) waiting.resolve()
		this.#waiting.clear()
	}

	/** Resolves `device.lost` with `info`. */
	lose(info: GPUDeviceLostInfo): void {
		this.#lost.resolve(info)
	}

	/** Discards every recorded call and keeps the device's state. */
	clear(): void {
		this.calls.clear()
		this.bindings.clear()
		this.copies.clear()
		this.clears.clear()
		this.dispatches.clear()
		this.shaders.clear()
	}

	// Builds the device object whose members route to this counter.
	#build(options: WGSLCounterOptions | undefined): GPUDevice {
		return {
			label: 'counter',
			adapterInfo: WGSL_ADAPTER,
			features: new Set(options?.features ?? []),
			limits: { ...WGSL_LIMITS, ...options?.limits },
			lost: this.#lost.promise,
			onuncapturederror: null,
			queue: {
				label: 'counter',
				copyExternalImageToTexture: () => undefined,
				onSubmittedWorkDone: () => this.#done(),
				submit: () => this.#submit(),
				writeBuffer: (
					buffer: GPUBuffer,
					offset: number,
					data: AllowSharedBufferSource,
					start?: number,
					size?: number,
				) => this.#write(buffer, offset, data, start, size),
				writeTexture: () => undefined,
			},
			createBindGroup: (descriptor) => this.#object('createBindGroup', descriptor.label),
			createBindGroupLayout: (descriptor) =>
				this.#object('createBindGroupLayout', descriptor.label),
			createBuffer: (descriptor) => this.buffer(descriptor),
			createCommandEncoder: () => this.#encoder(),
			createComputePipeline: (descriptor) => this.#pipeline(descriptor.label),
			createComputePipelineAsync: (descriptor) => this.#compile(descriptor.label),
			createPipelineLayout: (descriptor) => this.#object('createPipelineLayout', descriptor.label),
			createQuerySet: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderBundleEncoder: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderPipeline: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createRenderPipelineAsync: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createSampler: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			createShaderModule: (descriptor) => this.#module(descriptor),
			createTexture: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			destroy: () => this.calls.handler('destroy'),
			importExternalTexture: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			popErrorScope: () => this.#pop(),
			pushErrorScope: (filter) => this.#push(filter),
			addEventListener: () => undefined,
			removeEventListener: () => undefined,
			dispatchEvent: () => false,
		}
	}

	// Records one creation and returns an inert labelled object.
	#object(method: WGSLMethod, label: string | undefined): GPUObjectBase {
		this.calls.handler(method)
		return { label: label ?? '' }
	}

	// Returns an inert compute pipeline.
	#create(label: string | undefined): GPUComputePipeline {
		return { label: label ?? '', getBindGroupLayout: () => ({ label: '' }) }
	}

	// Records a synchronous pipeline creation.
	#pipeline(label: string | undefined): GPUComputePipeline {
		this.calls.handler('createComputePipeline')
		return this.#create(label)
	}

	// Records an asynchronous pipeline creation and consumes a pending refusal.
	#compile(label: string | undefined): Promise<GPUComputePipeline> {
		this.calls.handler('createComputePipelineAsync')
		const refusal = this.#refusal
		this.#refusal = undefined
		if (refusal !== undefined) return Promise.reject(new Error(refusal))
		return Promise.resolve(this.#create(label))
	}

	// Records a shader module and applies the first rule whose marker its code carries.
	#module(descriptor: GPUShaderModuleDescriptor): GPUShaderModule {
		this.calls.handler('createShaderModule')
		this.shaders.handler(descriptor.code)
		const rule = [...this.#rules].find(([marker]) => descriptor.code.includes(marker))?.[1]
		if (rule?.error !== undefined) this.#raise('validation', rule.error)
		const messages = rule?.messages ?? []
		return {
			label: descriptor.label ?? '',
			getCompilationInfo: () => this.#compilation(messages),
		}
	}

	// Records a compilation info read.
	#compilation(messages: readonly GPUCompilationMessage[]): Promise<GPUCompilationInfo> {
		this.calls.handler('module.getCompilationInfo')
		return Promise.resolve({ messages })
	}

	// Records a command encoder whose copies move real bytes.
	#encoder(): GPUCommandEncoder {
		this.calls.handler('createCommandEncoder')
		return {
			label: '',
			beginComputePass: () => this.#pass(),
			beginRenderPass: () => {
				throw new Error(WGSL_RECORDER_UNUSED)
			},
			clearBuffer: (buffer: GPUBuffer, offset?: number, size?: number) =>
				this.#clear(buffer, offset, size),
			copyBufferToBuffer: (
				source: GPUBuffer,
				second: GPUBuffer | number,
				third?: GPUBuffer | number,
				fourth?: number,
				fifth?: number,
			) => this.#copy(source, second, third, fourth, fifth),
			copyBufferToTexture: () => undefined,
			copyTextureToBuffer: () => undefined,
			copyTextureToTexture: () => undefined,
			finish: () => this.#finish(),
			resolveQuerySet: () => undefined,
			insertDebugMarker: () => undefined,
			popDebugGroup: () => undefined,
			pushDebugGroup: () => undefined,
		}
	}

	// Records a compute pass.
	#pass(): GPUComputePassEncoder {
		this.calls.handler('encoder.beginComputePass')
		return {
			label: '',
			dispatchWorkgroups: (x: number, y = 1, z = 1) => this.#dispatch(x, y, z),
			dispatchWorkgroupsIndirect: () => undefined,
			end: () => this.calls.handler('pass.end'),
			setPipeline: () => this.calls.handler('pass.setPipeline'),
			setBindGroup: (
				index: number,
				group: GPUBindGroup | null,
				data?: Uint32Array | readonly number[],
				start?: number,
				length?: number,
			) => this.#bind(index, group, data, start, length),
			insertDebugMarker: () => undefined,
			popDebugGroup: () => undefined,
			pushDebugGroup: () => undefined,
		}
	}

	// Records a dispatch and its workgroup counts.
	#dispatch(x: number, y: number, z: number): void {
		this.calls.handler('pass.dispatchWorkgroups')
		this.dispatches.handler(x, y, z)
	}

	// Records a setBindGroup call with a copy of the dynamic offsets it reads.
	#bind(
		index: number,
		group: GPUBindGroup | null,
		data: Uint32Array | readonly number[] | undefined,
		start = 0,
		length?: number,
	): void {
		this.calls.handler('pass.setBindGroup')
		const offsets =
			data instanceof Uint32Array
				? Array.from(data.subarray(start, start + (length ?? data.length - start)))
				: [...(data ?? [])]
		this.bindings.handler(index, group, offsets)
	}

	// Records a copy and moves its bytes between counter buffers.
	#copy(
		source: GPUBuffer,
		second: GPUBuffer | number,
		third: GPUBuffer | number | undefined,
		fourth: number | undefined,
		fifth: number | undefined,
	): void {
		this.calls.handler('encoder.copyBufferToBuffer')
		const call: WGSLCopyCall =
			typeof second === 'number'
				? [
						source,
						second,
						requireValue(typeof third === 'object' ? third : undefined, 'copy destination'),
						fourth ?? 0,
						fifth ?? source.size - second,
					]
				: [source, 0, second, 0, typeof third === 'number' ? third : source.size]
		this.copies.handler(...call)
		const [from, start, to, at, size] = call
		if (from instanceof WGSLCounterBuffer && to instanceof WGSLCounterBuffer) {
			to.bytes.set(from.bytes.subarray(start, start + size), at)
		}
	}

	// Records a clear and zeroes its range of a counter buffer.
	#clear(buffer: GPUBuffer, offset = 0, size?: number): void {
		this.calls.handler('encoder.clearBuffer')
		const length = size ?? buffer.size - offset
		this.clears.handler(buffer, offset, length)
		if (buffer instanceof WGSLCounterBuffer) buffer.bytes.fill(0, offset, offset + length)
	}

	// Records an encoder finish.
	#finish(): GPUCommandBuffer {
		this.calls.handler('encoder.finish')
		return { label: '' }
	}

	// Records a queue write and moves its bytes into a counter buffer.
	#write(
		buffer: GPUBuffer,
		offset: number,
		data: AllowSharedBufferSource,
		start = 0,
		size?: number,
	): void {
		this.calls.handler('queue.writeBuffer')
		if (!(buffer instanceof WGSLCounterBuffer)) return
		const unit =
			'BYTES_PER_ELEMENT' in data && typeof data.BYTES_PER_ELEMENT === 'number'
				? data.BYTES_PER_ELEMENT
				: 1
		const bytes = ArrayBuffer.isView(data)
			? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
			: new Uint8Array(data)
		const end = size === undefined ? bytes.length : (start + size) * unit
		buffer.bytes.set(bytes.subarray(start * unit, end), offset)
	}

	// Records a submit and raises a pending fault.
	#submit(): void {
		this.calls.handler('queue.submit')
		const fault = this.#fault
		this.#fault = undefined
		if (fault !== undefined) this.#raise(...fault)
	}

	// Records an onSubmittedWorkDone and parks it while held.
	#done(): Promise<void> {
		this.calls.handler('queue.onSubmittedWorkDone')
		if (!this.#held) return Promise.resolve()
		const waiting = Promise.withResolvers<void>()
		this.#waiting.add(waiting)
		return waiting.promise
	}

	// Opens an error scope.
	#push(filter: GPUErrorFilter): void {
		this.calls.handler('pushErrorScope')
		this.#scopes.push({ filter, errors: [] })
	}

	// Closes the innermost error scope and resolves to its first error.
	#pop(): Promise<GPUError | null> {
		this.calls.handler('popErrorScope')
		const scope = this.#scopes.pop()
		if (scope === undefined) {
			return Promise.reject(new Error('popErrorScope found no open error scope.'))
		}
		return Promise.resolve(scope.errors[0] ?? null)
	}

	// Puts an error in the innermost open scope of its filter.
	#raise(filter: GPUErrorFilter, message: string): void {
		this.#scopes.findLast((scope) => scope.filter === filter)?.errors.push({ message })
	}
}

/**
 * Computes the binary32 words of each float.
 *
 * @param floats - The values to encode
 * @returns One `u32` word per value
 */
export function computeWGSLWords(floats: readonly number[]): readonly number[] {
	return Array.from(new Uint32Array(Float32Array.from(floats).buffer))
}

/**
 * Computes the float each binary32 word holds.
 *
 * @param words - The `u32` words to decode
 * @returns One value per word
 */
export function computeWGSLFloats(words: readonly number[]): readonly number[] {
	return Array.from(new Float32Array(Uint32Array.from(words).buffer))
}

/** Holds the one-field uniform struct every fixture program reads. */
export const WGSL_COUNT_SHAPE = createWGSLStruct('Shape', { count: 'u32' })

/** Holds a program that copies `source[i]` to `destination[i]` for `i < shape.count`. */
export const WGSL_COPY_PROGRAM = createWGSLProgram({
	name: 'copy',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tif (index < shape.count) {',
			'\t\tdestination[index] = source[index];',
			'\t}',
		].join('\n'),
	},
	slots: {
		source: { access: 'read', element: 'u32' },
		destination: { access: 'read_write', element: 'u32' },
	},
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a program that writes `shape.count` to each `destination[i]`. */
export const WGSL_FILL_PROGRAM = createWGSLProgram({
	name: 'fill',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: '\tdestination[invocation.local_invocation_index] = shape.count;',
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a program that adds two `read` slots into a `read_write` slot. */
export const WGSL_PAIR_PROGRAM = createWGSLProgram({
	name: 'pair',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tdestination[index] = first[index] + second[index];',
		].join('\n'),
	},
	slots: {
		first: { access: 'read', element: 'u32' },
		second: { access: 'read', element: 'u32' },
		destination: { access: 'read_write', element: 'u32' },
	},
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a one-invocation program that adds `shape.count` to `destination[0]`, so successive dispatches accumulate. */
export const WGSL_ADD_PROGRAM = createWGSLProgram({
	name: 'add',
	entry: {
		name: 'main',
		size: [1, 1, 1],
		source: '\tdestination[0] = destination[0] + shape.count;',
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a program that declares no slot. */
export const WGSL_EMPTY_PROGRAM = createWGSLProgram({
	name: 'empty',
	entry: { name: 'main', size: [1, 1, 1], source: '' },
	slots: {},
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds the text the broken program's entry carries, which Tint refuses. */
export const WGSL_BROKEN_MARKER = 'let broken: u32 = 1.5;'

/** Holds a program whose entry assigns an abstract float to a `u32`, which Tint refuses. */
export const WGSL_BROKEN_PROGRAM = createWGSLProgram({
	name: 'broken',
	entry: { name: 'main', size: [1, 1, 1], source: `\t${WGSL_BROKEN_MARKER}` },
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a single-slot program where place `i` of a two-axis grid writes `i + 1` through `WGSL_PLACE`. */
export const WGSL_PLACE_PROGRAM = createWGSLProgram({
	name: 'place',
	entry: {
		name: 'main',
		size: [1, 1, 1],
		source: [
			'\tlet index = readPlace(dispatch);',
			'\tif (index < shape.count) {',
			'\t\tvalues[index] = index + 1u;',
			'\t}',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_PLACE],
})

/** Holds a single-slot program that replaces each of 64 values with their `WGSL_SUM` total. */
export const WGSL_SUM_PROGRAM = createWGSLProgram({
	name: 'sum',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tlet total = sumPartials(invocation, values[index]);',
			'\tvalues[index] = total;',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'f32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_SUM],
})

/** Holds a single-slot program that replaces each of 64 values with their `WGSL_PEAK` maximum. */
export const WGSL_PEAK_PROGRAM = createWGSLProgram({
	name: 'peak',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tlet largest = peakPartials(invocation, values[index]);',
			'\tvalues[index] = largest;',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'f32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_PEAK],
})

/** Holds a single-slot program that replaces each half word with the `f32` bits `WGSL_HALF` widens it to. */
export const WGSL_HALF_PROGRAM = createWGSLProgram({
	name: 'half',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tif (index < shape.count) {',
			'\t\tvalues[index] = bitcast<u32>(widenHalf(values[index]));',
			'\t}',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_HALF],
})

/** Holds a fragment that sums widened half words, using `WGSL_HALF` and `WGSL_SUM`. */
export const WGSL_TOTAL_FRAGMENT = createWGSLFragment({
	name: 'total',
	source:
		'fn total(invocation: Invocation, bits: u32) -> f32 {\n\treturn sumPartials(invocation, widenHalf(bits));\n}',
	uses: [WGSL_HALF, WGSL_SUM],
})

/** Holds a diamond program: the entry reaches `WGSL_HALF` directly and through `WGSL_TOTAL_FRAGMENT`, and writes each total minus its own widened value. */
export const WGSL_DIAMOND_PROGRAM = createWGSLProgram({
	name: 'diamond',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tdestination[index] = total(invocation, source[index]) - widenHalf(source[index]);',
		].join('\n'),
	},
	slots: {
		source: { access: 'read', element: 'u32' },
		destination: { access: 'read_write', element: 'f32' },
	},
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_TOTAL_FRAGMENT, WGSL_HALF],
})

/** Holds a program where each 64-invocation workgroup writes its `WGSL_PEAK` maximum at its `WGSL_PLACE` index. */
export const WGSL_COMPOSED_PROGRAM = createWGSLProgram({
	name: 'composed',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet tile = readPlace(dispatch);',
			'\tlet index = invocation.local_invocation_index;',
			'\tlet largest = peakPartials(invocation, source[tile * 64u + index]);',
			'\tif (index == 0u) {',
			'\t\tdestination[tile] = largest;',
			'\t}',
		].join('\n'),
	},
	slots: {
		source: { access: 'read', element: 'f32' },
		destination: { access: 'read_write', element: 'f32' },
	},
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_PEAK, WGSL_PLACE],
})

/**
 * Holds a program whose `WGSL_PLACE` index returns early past `shape.count`, then bounds a barrier loop, so place `i` writes its `i + 1` loop passes.
 *
 * @remarks
 * Tint accepts the barriers only when `readPlace(dispatch)` reads uniform values, because both the
 * early return and the loop bound depend on it.
 */
export const WGSL_BARRIER_PROGRAM = createWGSLProgram({
	name: 'barrier',
	entry: {
		name: 'main',
		size: [4, 1, 1],
		source: [
			'\tlet placeIndex = readPlace(dispatch);',
			'\tif (placeIndex >= shape.count) {',
			'\t\treturn;',
			'\t}',
			'\tvar passes = 0u;',
			'\tfor (var lap = 0u; lap <= placeIndex; lap += 1u) {',
			'\t\tworkgroupBarrier();',
			'\t\tpasses += 1u;',
			'\t}',
			'\tworkgroupBarrier();',
			'\tif (invocation.local_invocation_index == 0u) {',
			'\t\tvalues[placeIndex] = passes;',
			'\t}',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_PLACE],
})

/** Holds a program that returns early on `local_invocation_index` before a barrier, which Tint refuses as non-uniform control flow. */
export const WGSL_DIVERGENT_PROGRAM = createWGSLProgram({
	name: 'divergent',
	entry: {
		name: 'main',
		size: [4, 1, 1],
		source: [
			'\tlet local = invocation.local_invocation_index;',
			'\tif (local >= shape.count) {',
			'\t\treturn;',
			'\t}',
			'\tworkgroupBarrier();',
			'\tvalues[local] = local + 1u;',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
})

/** Holds a fragment that declares one `f32` of workgroup storage and no function. */
export const WGSL_CELL_FRAGMENT = createWGSLFragment({
	name: 'cell',
	source: 'var<workgroup> cellShared: f32;',
})

/**
 * Holds a program that links `WGSL_SUM` and `WGSL_PLACE`, takes a `ptr<workgroup, f32>` to `WGSL_CELL_FRAGMENT` storage in its entry, and writes the workgroup total through it to every value.
 *
 * @remarks
 * The pointer type names the `workgroup` address space inside an entry whose parameters are
 * `invocation` and `dispatch`, so no parameter hides it.
 */
export const WGSL_POINTER_PROGRAM = createWGSLProgram({
	name: 'pointer',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet local = invocation.local_invocation_index;',
			'\tlet index = readPlace(dispatch) * 64u + local;',
			'\tlet total = sumPartials(invocation, values[index]);',
			'\tlet cell: ptr<workgroup, f32> = &cellShared;',
			'\tif (local == 0u) {',
			'\t\t*cell = total;',
			'\t}',
			'\tworkgroupBarrier();',
			'\tvalues[index] = *cell;',
		].join('\n'),
	},
	slots: { values: { access: 'read_write', element: 'f32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [WGSL_SUM, WGSL_PLACE, WGSL_CELL_FRAGMENT],
})

/** Holds the uniform struct of `WGSL_SLICE_PROGRAM`: the first word a dispatch writes and the value it writes there. */
export const WGSL_SLICE_SHAPE = createWGSLStruct('Slice', { base: 'u32', value: 'u32' })

/** Holds a 4-invocation program that writes `slice.value + i` to `destination[slice.base + i]`, so each dispatch fills one 16-byte slice. */
export const WGSL_SLICE_PROGRAM = createWGSLProgram({
	name: 'slice',
	entry: {
		name: 'main',
		size: [4, 1, 1],
		source: [
			'\tlet local = invocation.local_invocation_index;',
			'\tdestination[slice.base + local] = slice.value + local;',
		].join('\n'),
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'slice', struct: WGSL_SLICE_SHAPE },
})

/**
 * Lists half-precision words beside the `f32` bits each widens to, written out by hand.
 *
 * @remarks
 * The rows cover both zeros, the smallest and largest subnormals of each sign, the smallest normal,
 * ordinary normals, the largest finite half, both infinities, and quiet NaNs with and without a
 * payload.
 */
export const WGSL_HALF_CASES: ReadonlyArray<readonly [half: number, bits: number]> = Object.freeze([
	[0x0000, 0x0000_0000],
	[0x8000, 0x8000_0000],
	[0x0001, 0x3380_0000],
	[0x8001, 0xb380_0000],
	[0x0002, 0x3400_0000],
	[0x03ff, 0x387f_c000],
	[0x0400, 0x3880_0000],
	[0x3c00, 0x3f80_0000],
	[0xc000, 0xc000_0000],
	[0x3555, 0x3eaa_a000],
	[0x7bff, 0x477f_e000],
	[0x7c00, 0x7f80_0000],
	[0xfc00, 0xff80_0000],
	[0x7e00, 0x7fc0_0000],
	[0x7e01, 0x7fc0_2000],
	[0xfe00, 0xffc0_0000],
])

/** Holds the 64 values the sum program reads, 1 to 64, whose total is 2080. */
export const WGSL_SUM_VALUES: readonly number[] = Object.freeze(
	Array.from({ length: 64 }, (_, index) => index + 1),
)

/** Holds 128 values: the first 64 peak at 17.5 at index 41, and the last 64 peak at -4 at index 64. */
export const WGSL_PEAK_VALUES: readonly number[] = Object.freeze(
	Array.from({ length: 128 }, (_, index) =>
		index < 64 ? (index === 41 ? 17.5 : -index) : -(index - 60),
	),
)

/** Holds 64 half words cycling 0, 0.5, 1, and 1.5, whose total is 48. */
export const WGSL_DIAMOND_HALVES: readonly number[] = Object.freeze(
	Array.from({ length: 64 }, (_, index) => [0x0000, 0x3800, 0x3c00, 0x3e00][index % 4] ?? 0),
)

/**
 * Lists every status `WGSLSessionStatus` declares.
 *
 * @remarks
 * The session keeps its status in private fields on its dispatch path, so the session matrix reads
 * this frozen catalog rather than a runtime table in `src/core`.
 */
export const WGSL_SESSION_STATUSES = Object.freeze([
	'open',
	'failed',
	'destroyed',
] as const satisfies readonly WGSLSessionStatus[])

/** Names a state the session matrix reads: a session status, or `batched` for an open session holding an open batch. */
export type WGSLSessionState = WGSLSessionStatus | 'batched'

/** Lists every state the session matrix reads. */
export const WGSL_SESSION_STATES: readonly WGSLSessionState[] = Object.freeze([
	...WGSL_SESSION_STATUSES,
	'batched',
])

/** Lists the `WGSLSessionInterface` methods the session matrix drives. */
export const WGSL_SESSION_CALLS = Object.freeze([
	'prepare',
	'batch',
	'destroy',
] as const satisfies ReadonlyArray<keyof WGSLSessionInterface>)

/** Lists the `WGSLBatchInterface` methods the session matrix drives. */
export const WGSL_BATCH_CALLS = Object.freeze([
	'encode',
	'read',
	'copy',
	'clear',
	'submit',
	'execute',
	'abort',
] as const satisfies ReadonlyArray<keyof WGSLBatchInterface>)

/** Names one session matrix event: a session call, a batch call, or `lose`, which resolves the device's `lost` promise. */
export type WGSLSessionEvent =
	| (typeof WGSL_SESSION_CALLS)[number]
	| (typeof WGSL_BATCH_CALLS)[number]
	| 'lose'

/** Lists every event the session matrix reads. */
export const WGSL_SESSION_EVENTS: readonly WGSLSessionEvent[] = Object.freeze([
	...WGSL_SESSION_CALLS,
	...WGSL_BATCH_CALLS,
	'lose',
])

/** Names whether the counting device raises a `validation` error at the event's next `queue.submit`. */
export type WGSLSessionDevice = 'sound' | 'faulted'

/** Lists both device guards of the session matrix. */
export const WGSL_SESSION_DEVICES: readonly WGSLSessionDevice[] = Object.freeze([
	'sound',
	'faulted',
])

/** Names how the batch a session opened last stands: open, settled cleanly, refused by the device, or aborted. */
export type WGSLSessionHandle = 'open' | 'settled' | 'faulted' | 'aborted'

/** Lists every handle guard of the session matrix. */
export const WGSL_SESSION_HANDLES: readonly WGSLSessionHandle[] = Object.freeze([
	'open',
	'settled',
	'faulted',
	'aborted',
])

/** Lists every guard assignment `scanMatrixTransitions` checks the session matrix across. */
export const WGSL_SESSION_GUARDS: readonly MatrixSubject[] = Object.freeze(
	buildMatrixSubjects({ device: WGSL_SESSION_DEVICES, last: WGSL_SESSION_HANDLES }),
)

/** Holds the message of the validation error a `faulted` device raises. */
export const WGSL_SESSION_FAULT = 'The bind group is invalid.'

/** Holds the information a `lose` event resolves the device's `lost` promise with. */
export const WGSL_SESSION_LOSS: GPUDeviceLostInfo = Object.freeze({
	reason: 'unknown',
	message: 'The adapter reset.',
})

/** Holds one event a session arrangement performs and the device guard it performs it under. */
export type WGSLSessionStep = readonly [event: WGSLSessionEvent, device: WGSLSessionDevice]

/** Declares how a session fixture reaches one matrix state with one handle guard. */
export interface WGSLSessionArrangement {
	/** Holds the state the steps reach. */
	readonly from: WGSLSessionState
	/** Holds how the batch the session opened last stands after the steps. */
	readonly last: WGSLSessionHandle
	/** Lists the events the fixture performs, in order, after its settled first batch. */
	readonly steps: readonly WGSLSessionStep[]
}

/** Lists every reachable pair of a session matrix state and a handle guard, with the steps that reach it. */
export const WGSL_SESSION_ARRANGEMENTS: readonly WGSLSessionArrangement[] = Object.freeze([
	{ from: 'open', last: 'settled', steps: [] },
	{
		from: 'open',
		last: 'aborted',
		steps: [
			['batch', 'sound'],
			['abort', 'sound'],
		],
	},
	{ from: 'batched', last: 'open', steps: [['batch', 'sound']] },
	{
		from: 'failed',
		last: 'open',
		steps: [
			['batch', 'sound'],
			['lose', 'sound'],
		],
	},
	{ from: 'failed', last: 'settled', steps: [['lose', 'sound']] },
	{
		from: 'failed',
		last: 'faulted',
		steps: [
			['batch', 'sound'],
			['execute', 'faulted'],
		],
	},
	{
		from: 'failed',
		last: 'aborted',
		steps: [
			['batch', 'sound'],
			['abort', 'sound'],
			['lose', 'sound'],
		],
	},
	{ from: 'destroyed', last: 'settled', steps: [['destroy', 'sound']] },
	{
		from: 'destroyed',
		last: 'faulted',
		steps: [
			['batch', 'sound'],
			['execute', 'faulted'],
			['destroy', 'sound'],
		],
	},
	{
		from: 'destroyed',
		last: 'aborted',
		steps: [
			['batch', 'sound'],
			['destroy', 'sound'],
		],
	},
])

/** Holds the binding type `WGSL_FILL_PROGRAM` produces. */
export type WGSLFillBinding =
	typeof WGSL_FILL_PROGRAM extends WGSLProgram<infer S, infer F> ? WGSLBinding<S, F> : never

/** Holds the parts a session fixture starts from. */
export interface WGSLSessionParts {
	/** Holds the counting device. */
	readonly counter: WGSLCounter
	/** Holds the session over the counting device. */
	readonly session: WGSLSessionInterface
	/** Holds the storage buffer the binding writes, a `read` or `copy` event copies, and a `clear` event zeroes. */
	readonly buffer: WGSLCounterBuffer
	/** Holds the second storage buffer a `copy` event writes. */
	readonly spare: WGSLCounterBuffer
	/** Holds the binding of `WGSL_FILL_PROGRAM` over `buffer`. */
	readonly binding: WGSLFillBinding
	/** Holds the batch the session opened last. */
	readonly batch: WGSLBatchInterface
}

/**
 * Drives one session matrix subject: a session over a counting device, the batch it opened last,
 * and the failure it recorded.
 *
 * @remarks
 * `perform` raises the device fault a `faulted` guard names, runs the event, waits one macrotask so
 * the work it submitted settles, and records the session's failure the first time the session reads
 * `failed`. The batch events act on the batch the session's last `batch` event returned.
 */
export class WGSLSessionFixture {
	readonly counter: WGSLCounter
	readonly session: WGSLSessionInterface
	readonly #buffer: WGSLCounterBuffer
	readonly #spare: WGSLCounterBuffer
	readonly #binding: WGSLFillBinding
	#last: WGSLBatchInterface
	#failure: unknown

	/**
	 * Creates a fixture over parts whose last batch has settled.
	 *
	 * @param parts - The device, the session, the buffers, the binding, and the last batch
	 */
	constructor(parts: WGSLSessionParts) {
		this.counter = parts.counter
		this.session = parts.session
		this.#buffer = parts.buffer
		this.#spare = parts.spare
		this.#binding = parts.binding
		this.#last = parts.batch
	}

	/**
	 * Performs one event under one device guard and reports what it returned.
	 *
	 * @param event - The event to perform
	 * @param device - Whether the device raises a validation error at the event's next submission
	 * @returns `accepted`, `failure` for the recorded failure by identity, or the thrown error's code
	 */
	async perform(event: WGSLSessionEvent, device: WGSLSessionDevice): Promise<string> {
		if (device === 'faulted') this.counter.raise('validation', WGSL_SESSION_FAULT)
		const result = await this.#settle(event)
		// Every promise the counting device returns settles on a microtask, so one macrotask lets the submitted work finish.
		await waitForDelay()
		this.#record()
		return result
	}

	/**
	 * Reads the fixture's matrix state.
	 *
	 * @remarks
	 * An open session is read by opening a probe batch and aborting it, so read the state after the
	 * fixture's last event.
	 *
	 * @returns The session's status, or `batched` while the session refuses `batch()` with `VALIDATION`
	 */
	read(): WGSLSessionState {
		const { status } = this.session
		if (status !== 'open') return status
		try {
			this.session.batch().abort()
			return 'open'
		} catch (error) {
			if (isWGSLError(error) && error.code === 'VALIDATION') return 'batched'
			throw error
		}
	}

	// Runs one event and maps its completion or refusal to a matrix result.
	async #settle(event: WGSLSessionEvent): Promise<string> {
		try {
			await this.#act(event)
			return 'accepted'
		} catch (error) {
			if (error === this.#failure) return 'failure'
			if (isWGSLError(error)) return error.code
			throw error
		}
	}

	// Calls the session, the last batch, or the device; a read's promise settles only after a submission, so it is not awaited.
	#act(event: WGSLSessionEvent): unknown {
		switch (event) {
			case 'prepare':
				return this.session.prepare(WGSL_FILL_PROGRAM)
			case 'batch':
				this.#last = this.session.batch()
				return undefined
			case 'encode':
				return this.#last.encode(this.#binding, { count: 1 }, [1, 1, 1])
			case 'read':
				this.#last.read(this.#buffer, 0, 16)
				return undefined
			case 'copy':
				return this.#last.copy({ buffer: this.#buffer }, { buffer: this.#spare }, 16)
			case 'clear':
				return this.#last.clear(this.#buffer)
			case 'submit':
				return this.#last.submit()
			case 'execute':
				return this.#last.execute()
			case 'abort':
				return this.#last.abort()
			case 'destroy':
				return this.session.destroy()
			case 'lose':
				return this.counter.lose(WGSL_SESSION_LOSS)
		}
	}

	// Records the session's failure the first time the session reads failed.
	#record(): void {
		if (this.#failure !== undefined || this.session.status !== 'failed') return
		this.#failure = captureError(() => this.session.batch())
	}
}

/**
 * Creates a session fixture: a session over a fresh counting device that has prepared and bound
 * `WGSL_FILL_PROGRAM` and executed one batch of one dispatch.
 *
 * @returns The fixture, in state `open` with a settled last batch
 */
export async function createWGSLSessionFixture(): Promise<WGSLSessionFixture> {
	const counter = new WGSLCounter()
	const session = createWGSLSession(counter.device)
	const statement = await session.prepare(WGSL_FILL_PROGRAM)
	const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
	const spare = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
	const binding = statement.bind({ destination: { buffer } })
	const batch = session.batch()
	batch.encode(binding, { count: 1 }, [1, 1, 1])
	await batch.execute()
	return new WGSLSessionFixture({ counter, session, buffer, spare, binding, batch })
}

/**
 * Arranges a session fixture, performs one event on it, and records what the real session did.
 *
 * @param arrangement - The state and handle guard to reach, and the steps that reach them
 * @param event - The event to perform
 * @param device - The device guard to perform it under
 * @returns The subject the matrix reads and the state and result the session reached
 */
export async function observeWGSLSessionCase(
	arrangement: WGSLSessionArrangement,
	event: WGSLSessionEvent,
	device: WGSLSessionDevice,
): Promise<MatrixCase> {
	const fixture = await createWGSLSessionFixture()
	for (const [step, guard] of arrangement.steps) await fixture.perform(step, guard)
	const result = await fixture.perform(event, device)
	return {
		label: `${arrangement.from} with a ${arrangement.last} batch, ${event}, ${device} device`,
		subject: { from: arrangement.from, event, device, last: arrangement.last },
		observed: { to: fixture.read(), result },
	}
}

/**
 * Observes every arrangement against every event under every device guard.
 *
 * @returns One case per arrangement, event, and device guard, in that order
 */
export async function collectWGSLSessionCases(): Promise<readonly MatrixCase[]> {
	return Promise.all(
		WGSL_SESSION_ARRANGEMENTS.flatMap((arrangement) =>
			WGSL_SESSION_EVENTS.flatMap((event) =>
				WGSL_SESSION_DEVICES.map((device) => observeWGSLSessionCase(arrangement, event, device)),
			),
		),
	)
}
