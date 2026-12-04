import type { WGSLFragment } from '@src/core'
import type { RecorderInterface } from '@orkestrel/test'
import { createWGSLFragment } from '@src/core'
import { createRecorder } from '@orkestrel/test'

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
			adapterInfo: {
				architecture: '',
				description: '',
				device: '',
				isFallbackAdapter: false,
				subgroupMaxSize: 64,
				subgroupMinSize: 4,
				vendor: '',
			},
			features: new Set<string>(),
			limits: {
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
				minUniformBufferOffsetAlignment: alignment,
			},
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
