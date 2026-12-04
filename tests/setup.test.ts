import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	createWGSLCycle,
	createWGSLRecorder,
	createWGSLStubBuffer,
	WGSL_BLOCK_WORDS,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
	WGSL_MIXED_BLOCK,
	WGSL_MIXED_WORDS,
	WGSL_MULTIPLY_BLOCK,
	WGSL_NORM_BLOCK,
	WGSL_RECORDER_UNUSED,
	WGSL_ROTATE_BLOCK,
} from './setup.js'

describe('createWGSLRecorder', () => {
	it('records each queue.writeBuffer call with its arguments', () => {
		const { device, writes } = createWGSLRecorder()
		const buffer = device.createBuffer({ size: 64, usage: 72 })
		const data = new ArrayBuffer(16)
		device.queue.writeBuffer(buffer, 0, data, 0, 16)
		expect(writes.count).toBe(1)
		const [target, offset, bytes, start, size] = requireValue(writes.calls[0])
		expect(target).toBe(buffer)
		expect(offset).toBe(0)
		expect(bytes).toBe(data)
		expect(start).toBe(0)
		expect(size).toBe(16)
	})

	it('keeps the writes of two devices apart', () => {
		const first = createWGSLRecorder()
		const second = createWGSLRecorder()
		first.device.queue.writeBuffer(
			first.device.createBuffer({ size: 4, usage: 8 }),
			0,
			new ArrayBuffer(4),
		)
		expect(first.writes.count).toBe(1)
		expect(second.writes.count).toBe(0)
	})

	it('reports the given uniform offset alignment, 256 by default', () => {
		expect(createWGSLRecorder().device.limits.minUniformBufferOffsetAlignment).toBe(256)
		expect(createWGSLRecorder(64).device.limits.minUniformBufferOffsetAlignment).toBe(64)
	})

	it('throws WGSL_RECORDER_UNUSED from a member it implements for its type alone', () => {
		const { device } = createWGSLRecorder()
		expect(() => device.createShaderModule({ code: '' })).toThrow(WGSL_RECORDER_UNUSED)
		expect(() => device.createCommandEncoder()).toThrow(WGSL_RECORDER_UNUSED)
	})
})

describe('createWGSLStubBuffer', () => {
	it('reports the size, usage, and label of its descriptor', () => {
		const buffer = createWGSLStubBuffer({ label: 'slab', size: 1024, usage: 72 })
		expect(buffer.label).toBe('slab')
		expect(buffer.size).toBe(1024)
		expect(buffer.usage).toBe(72)
		expect(buffer.mapState).toBe('unmapped')
	})

	it('reports an empty label when the descriptor carries none', () => {
		expect(createWGSLStubBuffer({ size: 4, usage: 8 }).label).toBe('')
	})
})

describe('createWGSLCycle', () => {
	it('returns two fragments that use each other', () => {
		const [first, second] = createWGSLCycle()
		expect(first.name).toBe('first')
		expect(second.name).toBe('second')
		expect(first.uses).toStrictEqual([second])
		expect(second.uses[0]).toBe(first)
		expect(first.uses[0]).toBe(second)
	})

	it('returns a distinct pair on each call', () => {
		const [first] = createWGSLCycle()
		const [again] = createWGSLCycle()
		expect(again).not.toBe(first)
	})
})

describe('WGSL_DIAMOND_TOP', () => {
	it('reaches WGSL_DIAMOND_BASE through both sides', () => {
		expect(WGSL_DIAMOND_TOP.uses).toStrictEqual([WGSL_DIAMOND_LEFT, WGSL_DIAMOND_RIGHT])
		expect(WGSL_DIAMOND_LEFT.uses[0]).toBe(WGSL_DIAMOND_BASE)
		expect(WGSL_DIAMOND_RIGHT.uses[0]).toBe(WGSL_DIAMOND_BASE)
	})
})

describe('WGSL_BLOCK_WORDS', () => {
	it('declares every member of the three infer blocks as u32', () => {
		expect(new Set(Object.values(WGSL_MULTIPLY_BLOCK.fields))).toStrictEqual(new Set(['u32']))
		expect(new Set(Object.values(WGSL_NORM_BLOCK.fields))).toStrictEqual(new Set(['u32']))
		expect(new Set(Object.values(WGSL_ROTATE_BLOCK.fields))).toStrictEqual(new Set(['u32']))
	})

	it('starts each 64-word slot with its block values in member order', () => {
		expect(Object.keys(WGSL_MULTIPLY_BLOCK.values)).toStrictEqual(
			Object.keys(WGSL_MULTIPLY_BLOCK.fields),
		)
		expect(Object.keys(WGSL_NORM_BLOCK.values)).toStrictEqual(Object.keys(WGSL_NORM_BLOCK.fields))
		expect(Object.keys(WGSL_ROTATE_BLOCK.values)).toStrictEqual(
			Object.keys(WGSL_ROTATE_BLOCK.fields),
		)
		expect(WGSL_BLOCK_WORDS).toHaveLength(192)
		expect(WGSL_BLOCK_WORDS.slice(0, 8)).toStrictEqual(Object.values(WGSL_MULTIPLY_BLOCK.values))
		expect(WGSL_BLOCK_WORDS.slice(64, 75)).toStrictEqual(Object.values(WGSL_NORM_BLOCK.values))
		expect(WGSL_BLOCK_WORDS.slice(128, 137)).toStrictEqual(Object.values(WGSL_ROTATE_BLOCK.values))
	})

	it('fills the rest of each slot with zeros', () => {
		expect(WGSL_BLOCK_WORDS.slice(8, 64).every((word) => word === 0)).toBe(true)
		expect(WGSL_BLOCK_WORDS.slice(75, 128).every((word) => word === 0)).toBe(true)
		expect(WGSL_BLOCK_WORDS.slice(137).every((word) => word === 0)).toBe(true)
	})
})

describe('WGSL_MIXED_WORDS', () => {
	it('decodes to the mixed block values through float and signed views', () => {
		const bytes = Uint32Array.from(WGSL_MIXED_WORDS).buffer
		const floats = new Float32Array(bytes)
		const integers = new Int32Array(bytes)
		expect(WGSL_MIXED_WORDS[0]).toBe(WGSL_MIXED_BLOCK.values.count)
		expect(floats[1]).toBe(WGSL_MIXED_BLOCK.values.scale)
		expect(Object.is(floats[1], -0)).toBe(true)
		expect(floats[2]).toBe(WGSL_MIXED_BLOCK.values.tiny)
		expect(integers[3]).toBe(WGSL_MIXED_BLOCK.values.past)
	})

	it('fills the rest of its 64-word slot with zeros', () => {
		expect(WGSL_MIXED_WORDS).toHaveLength(64)
		expect(WGSL_MIXED_WORDS.slice(4).every((word) => word === 0)).toBe(true)
	})
})
