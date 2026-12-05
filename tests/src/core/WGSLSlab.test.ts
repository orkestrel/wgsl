import type { WGSLStruct } from '@src/core'
import { createWGSLStruct, WGSL_USAGE, WGSLSlab } from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	createWGSLRecorder,
	createWGSLStubBuffer,
	WGSL_BLOCK_WORDS,
	WGSL_EIGHT_FIELD_BLOCK,
	WGSL_MIXED_BLOCK,
	WGSL_MIXED_WORDS,
	WGSL_MULTIPLY_BLOCK,
	WGSL_NORM_BLOCK,
	WGSL_ROTATE_BLOCK,
} from '../../setup.js'

const BUFFER = createWGSLStubBuffer({
	label: 'slab',
	size: 1024,
	usage: WGSL_USAGE.uniform | WGSL_USAGE.destination,
})
const MULTIPLY = createWGSLStruct('Shape', WGSL_MULTIPLY_BLOCK.fields)
const NORM = createWGSLStruct('Shape', WGSL_NORM_BLOCK.fields)
const ROTATE = createWGSLStruct('Shape', WGSL_ROTATE_BLOCK.fields)
const MIXED = createWGSLStruct('Shape', WGSL_MIXED_BLOCK.fields)
const EIGHT = createWGSLStruct('EightField', WGSL_EIGHT_FIELD_BLOCK.fields)

describe('WGSLSlab', () => {
	it('reports its capacity and starts empty', () => {
		const slab = new WGSLSlab(createWGSLRecorder().device, { buffer: BUFFER, capacity: 1024 })
		expect(slab.capacity).toBe(1024)
		expect(slab.used).toBe(0)
	})

	it('writes each block at the next multiple of the device alignment', () => {
		const slab = new WGSLSlab(createWGSLRecorder().device, { buffer: BUFFER, capacity: 1024 })
		expect(slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)).toBe(0)
		expect(slab.used).toBe(32)
		expect(slab.write(NORM, WGSL_NORM_BLOCK.values)).toBe(256)
		expect(slab.used).toBe(300)
		expect(slab.write(ROTATE, WGSL_ROTATE_BLOCK.values)).toBe(512)
		expect(slab.used).toBe(548)
	})

	it('writes at the alignment the device reports', () => {
		const slab = new WGSLSlab(createWGSLRecorder(64).device, { buffer: BUFFER, capacity: 1024 })
		expect(slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)).toBe(0)
		expect(slab.write(NORM, WGSL_NORM_BLOCK.values)).toBe(64)
	})

	it('uploads the buildPassUniforms words for the three infer blocks in one write', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)
		slab.write(NORM, WGSL_NORM_BLOCK.values)
		slab.write(ROTATE, WGSL_ROTATE_BLOCK.values)
		slab.upload()
		expect(writes.count).toBe(1)
		const [buffer, offset, data, start, size] = requireValue(writes.calls[0])
		expect(buffer).toBe(BUFFER)
		expect(offset).toBe(0)
		expect(data).toBeInstanceOf(ArrayBuffer)
		expect(start).toBe(0)
		expect(size).toBe(548)
		expect(Array.from(new Uint32Array(data, start, size / 4))).toStrictEqual(
			WGSL_BLOCK_WORDS.slice(0, 137),
		)
		expect(Array.from(new Uint32Array(data, size, 192 - 137))).toStrictEqual(
			WGSL_BLOCK_WORDS.slice(137),
		)
	})

	it('uploads the buildPassUniforms words for -0, the smallest subnormal, and a negative i32', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		expect(slab.write(MIXED, WGSL_MIXED_BLOCK.values)).toBe(0)
		slab.upload()
		const [, , data, start, size] = requireValue(writes.calls[0])
		expect(size).toBe(16)
		expect(Array.from(new Uint32Array(data, start, 64))).toStrictEqual(WGSL_MIXED_WORDS)
	})

	it('preserves NaN values written through the float view', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 256 })
		const single = createWGSLStruct('Signal', { scale: 'f32' })
		expect(slab.write(single, { scale: Number.NaN })).toBe(0)
		slab.upload()
		const [, , data, start, size] = requireValue(writes.calls[0])
		expect(size).toBe(4)
		expect(Number.isNaN(new Float32Array(data, start, 1)[0])).toBe(true)
	})

	it('returns undefined when the next block does not fit and keeps its span', () => {
		const slab = new WGSLSlab(createWGSLRecorder().device, { buffer: BUFFER, capacity: 512 })
		expect(slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)).toBe(0)
		expect(slab.write(NORM, WGSL_NORM_BLOCK.values)).toBe(256)
		expect(slab.write(ROTATE, WGSL_ROTATE_BLOCK.values)).toBeUndefined()
		expect(slab.used).toBe(300)
	})

	it('records no write when nothing was written', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		slab.upload()
		expect(writes.count).toBe(0)
	})

	it('empties and zeroes the written span on clear', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)
		slab.write(NORM, WGSL_NORM_BLOCK.values)
		slab.clear()
		expect(slab.used).toBe(0)
		expect(slab.write(ROTATE, WGSL_ROTATE_BLOCK.values)).toBe(0)
		slab.upload()
		const [, , data] = requireValue(writes.calls[0])
		expect(Array.from(new Uint32Array(data, 0, 80))).toStrictEqual([
			...WGSL_BLOCK_WORDS.slice(128, 137),
			...Array.from({ length: 71 }, () => 0),
		])
	})

	it('refuses a value the struct names but the values omit with ARGUMENT', () => {
		const struct: WGSLStruct = createWGSLStruct('Shape', { rows: 'u32', scale: 'f32' })
		const slab = new WGSLSlab(createWGSLRecorder().device, { buffer: BUFFER, capacity: 1024 })
		expect(() => slab.write(struct, { rows: 1 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { name: 'Shape', field: 'scale' } }),
		)
	})

	it('leaves the buffer past its span zeroed after a refused write', () => {
		const { device, writes } = createWGSLRecorder()
		const struct: WGSLStruct = createWGSLStruct('Shape', { rows: 'u32', scale: 'f32' })
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)
		expect(() => slab.write(struct, { rows: 7 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(slab.used).toBe(32)
		slab.upload()
		const [, , data, , size] = requireValue(writes.calls[0])
		expect(size).toBe(32)
		expect(new Uint32Array(data).slice(8).every((word) => word === 0)).toBe(true)
	})

	it('refuses a struct larger than its capacity with ARGUMENT', () => {
		const slab = new WGSLSlab(createWGSLRecorder().device, { buffer: BUFFER, capacity: 16 })
		expect(() => slab.write(MULTIPLY, WGSL_MULTIPLY_BLOCK.values)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})

	it.for([
		{ capacity: 0, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination, size: 1024 },
		{ capacity: 6, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination, size: 1024 },
		{ capacity: 2048, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination, size: 1024 },
		{ capacity: 1024, usage: WGSL_USAGE.storage | WGSL_USAGE.destination, size: 1024 },
		{ capacity: 1024, usage: WGSL_USAGE.uniform, size: 1024 },
	])(
		'refuses capacity $capacity over usage $usage and size $size with ARGUMENT',
		({ capacity, usage, size }) => {
			const buffer = createWGSLStubBuffer({ size, usage })
			expect(() => new WGSLSlab(createWGSLRecorder().device, { buffer, capacity })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		},
	)

	it('refuses a device alignment that is not a positive multiple of 4 with ARGUMENT', () => {
		expect(
			() => new WGSLSlab(createWGSLRecorder(6).device, { buffer: BUFFER, capacity: 1024 }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { alignment: 6 } }))
	})

	it('caches split word and float plans across repeated mixed writes and distinct structs', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		expect(slab.write(EIGHT, WGSL_EIGHT_FIELD_BLOCK.values)).toBe(0)
		expect(
			slab.write(EIGHT, {
				rows: 10,
				cols: 20,
				depth: 30,
				stride: 40,
				scale: Number.NaN,
				bias: 2 ** -149,
				alpha: -3.5,
				beta: 0,
			}),
		).toBe(256)
		expect(slab.write(MIXED, WGSL_MIXED_BLOCK.values)).toBe(512)
		slab.upload()
		const [, , data, start, size] = requireValue(writes.calls[0])
		expect(size).toBe(528)
		const firstWords = new Uint32Array(data, start, 8)
		const firstFloats = new Float32Array(data, start, 8)
		expect(Array.from(firstWords.slice(0, 4))).toStrictEqual([64, 128, 4, 256])
		expect(firstFloats[4]).toBe(0.5)
		expect(firstFloats[5]).toBe(-1.25)
		expect(firstFloats[6]).toBe(2.5)
		expect(Object.is(firstFloats[7], -0)).toBe(true)
		const secondWords = new Uint32Array(data, start + 256, 8)
		const secondFloats = new Float32Array(data, start + 256, 8)
		expect(Array.from(secondWords.slice(0, 4))).toStrictEqual([10, 20, 30, 40])
		expect(Number.isNaN(secondFloats[4])).toBe(true)
		expect(secondFloats[5]).toBe(2 ** -149)
		expect(secondFloats[6]).toBe(-3.5)
		expect(Object.is(secondFloats[7], 0)).toBe(true)
		expect(Array.from(new Uint32Array(data, start + 512, 4))).toStrictEqual(
			WGSL_MIXED_WORDS.slice(0, 4),
		)
	})

	it('zeroes written words on a non-number float field and skips empty clears cleanly', () => {
		const { device, writes } = createWGSLRecorder()
		const slab = new WGSLSlab(device, { buffer: BUFFER, capacity: 1024 })
		slab.clear()
		expect(slab.used).toBe(0)
		slab.write(EIGHT, WGSL_EIGHT_FIELD_BLOCK.values)
		const loose: WGSLStruct = EIGHT
		expect(() =>
			slab.write(loose, {
				rows: 99,
				cols: 88,
				depth: 77,
				stride: 66,
				scale: 1.5,
				bias: 2.5,
				alpha: 3.5,
			}),
		).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { name: 'EightField', field: 'beta' } }),
		)
		expect(slab.used).toBe(32)
		slab.upload()
		const [, , data] = requireValue(writes.calls[0])
		expect(Array.from(new Uint32Array(data, 256, 8))).toStrictEqual([0, 0, 0, 0, 0, 0, 0, 0])
	})
})
