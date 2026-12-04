import type { WGSLScalar, WGSLSlot, WGSLVariant } from '@src/core'
import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	WGSL_UNIFORM_SIZE,
	WGSL_USAGE,
	WGSLSession,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	WGSLCounter,
	createWGSLCycle,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
	WGSL_MIXED_BLOCK,
	WGSL_MULTIPLY_BLOCK,
	WGSL_NORM_BLOCK,
	WGSL_ROTATE_BLOCK,
} from '../../setup.js'

const SLOTS = Object.freeze({ destination: { access: 'read_write', element: 'f32' } } as const)
const ENTRY = Object.freeze({
	name: 'main',
	size: [64, 1, 1],
	source: '\tdestination[invocation.local_invocation_index] = 0.0;',
} as const)

describe('createWGSLStruct', () => {
	it('lays out the multiply block in 4-byte steps', () => {
		const struct = createWGSLStruct('Shape', WGSL_MULTIPLY_BLOCK.fields)
		expect(struct.size).toBe(32)
		expect(struct.offsets).toStrictEqual({
			weights: 0,
			scales: 4,
			rows: 8,
			columns: 12,
			source: 16,
			destination: 20,
			stride: 24,
			count: 28,
		})
		expect(struct.members).toStrictEqual([
			{ name: 'weights', element: 'u32', word: 0 },
			{ name: 'scales', element: 'u32', word: 1 },
			{ name: 'rows', element: 'u32', word: 2 },
			{ name: 'columns', element: 'u32', word: 3 },
			{ name: 'source', element: 'u32', word: 4 },
			{ name: 'destination', element: 'u32', word: 5 },
			{ name: 'stride', element: 'u32', word: 6 },
			{ name: 'count', element: 'u32', word: 7 },
		])
		expect(struct.source).toBe(
			[
				'struct Shape {',
				'\tweights: u32,',
				'\tscales: u32,',
				'\trows: u32,',
				'\tcolumns: u32,',
				'\tsource: u32,',
				'\tdestination: u32,',
				'\tstride: u32,',
				'\tcount: u32,',
				'}',
			].join('\n'),
		)
	})

	it('lays out the norm block in 4-byte steps', () => {
		const struct = createWGSLStruct('Shape', WGSL_NORM_BLOCK.fields)
		expect(struct.size).toBe(44)
		expect(struct.offsets).toStrictEqual({
			source: 0,
			sourceStride: 4,
			sourcePitch: 8,
			destination: 12,
			destinationStride: 16,
			destinationPitch: 20,
			count: 24,
			heads: 28,
			width: 32,
			gain: 36,
			epsilon: 40,
		})
		expect(struct.members.slice(9)).toStrictEqual([
			{ name: 'gain', element: 'u32', word: 9 },
			{ name: 'epsilon', element: 'u32', word: 10 },
		])
		expect(struct.source).toContain('\tgain: u32,\n\tepsilon: u32,\n}')
	})

	it('lays out the rotate block in 4-byte steps', () => {
		const struct = createWGSLStruct('Shape', WGSL_ROTATE_BLOCK.fields)
		expect(struct.size).toBe(36)
		expect(struct.offsets).toStrictEqual({
			base: 0,
			stride: 4,
			heads: 8,
			pitch: 12,
			pairs: 16,
			interleaved: 20,
			past: 24,
			count: 28,
			angles: 32,
		})
		expect(struct.members[6]).toStrictEqual({ name: 'past', element: 'u32', word: 6 })
		expect(struct.source).toContain('\tpast: u32,\n')
	})

	it('lays out f32 and i32 members in place beside u32 members', () => {
		const struct = createWGSLStruct('Shape', WGSL_MIXED_BLOCK.fields)
		expect(struct.size).toBe(16)
		expect(struct.offsets).toStrictEqual({ count: 0, scale: 4, tiny: 8, past: 12 })
		expect(struct.members).toStrictEqual([
			{ name: 'count', element: 'u32', word: 0 },
			{ name: 'scale', element: 'f32', word: 1 },
			{ name: 'tiny', element: 'f32', word: 2 },
			{ name: 'past', element: 'i32', word: 3 },
		])
		expect(struct.source).toBe(
			'struct Shape {\n\tcount: u32,\n\tscale: f32,\n\ttiny: f32,\n\tpast: i32,\n}',
		)
	})

	it('freezes the struct and copies its fields', () => {
		const fields = { rows: 'u32', epsilon: 'f32' } as const
		const struct = createWGSLStruct('Shape', fields)
		expect(Object.isFrozen(struct)).toBe(true)
		expect(Object.isFrozen(struct.fields)).toBe(true)
		expect(Object.isFrozen(struct.offsets)).toBe(true)
		expect(Object.isFrozen(struct.members)).toBe(true)
		expect(struct.members.every((member) => Object.isFrozen(member))).toBe(true)
		expect(struct.fields).not.toBe(fields)
		expect(struct.fields).toStrictEqual({ rows: 'u32', epsilon: 'f32' })
	})

	it('refuses a field type outside the scalars with ARGUMENT naming the field', () => {
		const fields: Record<string, WGSLScalar> = { rows: 'u32' }
		Object.defineProperty(fields, 'depth', { value: 'f64', enumerable: true })
		expect(() => createWGSLStruct('Shape', fields)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { name: 'Shape', fields: ['depth'] } }),
		)
	})

	it('refuses an empty field map and an empty name with ARGUMENT', () => {
		expect(() => createWGSLStruct('Shape', {})).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLStruct('', { rows: 'u32' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('createWGSLFragment', () => {
	it('defaults its uses to a frozen empty list and freezes itself', () => {
		const fragment = createWGSLFragment({
			name: 'square',
			source: 'fn square(value: f32) -> f32 { return value * value; }',
		})
		expect(fragment).toStrictEqual({
			name: 'square',
			source: 'fn square(value: f32) -> f32 { return value * value; }',
			uses: [],
		})
		expect(Object.isFrozen(fragment)).toBe(true)
		expect(Object.isFrozen(fragment.uses)).toBe(true)
		expect(Object.hasOwn(fragment, 'variant')).toBe(false)
	})

	it('copies its uses and its variant', () => {
		const base = createWGSLFragment({ name: 'base', source: 'fn base() {}' })
		const uses = [base]
		const variant: WGSLVariant = { extension: 'subgroups', source: 'fn total() {}' }
		const fragment = createWGSLFragment({ name: 'total', source: 'fn total() {}', uses, variant })
		expect(fragment.uses).toStrictEqual([base])
		expect(fragment.uses).not.toBe(uses)
		expect(fragment.variant).toStrictEqual(variant)
		expect(fragment.variant).not.toBe(variant)
		expect(Object.isFrozen(fragment.variant)).toBe(true)
	})

	it('refuses a variant extension outside the extensions with ARGUMENT', () => {
		const variant: WGSLVariant = { extension: 'f16', source: 'fn pack() {}' }
		Object.defineProperty(variant, 'extension', { value: 'packed' })
		expect(() => createWGSLFragment({ name: 'pack', source: 'fn pack() {}', variant })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { name: 'pack' } }),
		)
	})

	it('refuses an empty name with ARGUMENT', () => {
		expect(() => createWGSLFragment({ name: '', source: 'fn base() {}' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('createWGSLSession', () => {
	it('returns an open session over the borrowed device with a default-sized uniform buffer', () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const [uniform] = counter.buffers
		expect(session).toBeInstanceOf(WGSLSession)
		expect(session.device).toBe(counter.device)
		expect(session.status).toBe('open')
		expect(session.extensions).toStrictEqual({ f16: false, subgroups: false })
		expect(requireValue(uniform).size).toBe(WGSL_UNIFORM_SIZE)
		expect(requireValue(uniform).usage).toBe(WGSL_USAGE.uniform | WGSL_USAGE.destination)
		expect(counter.count('destroy')).toBe(0)
	})

	it('sizes the uniform buffer from the uniform option', () => {
		const counter = new WGSLCounter()
		createWGSLSession(counter.device, { uniform: { size: 4 } })
		expect(requireValue(counter.buffers[0]).size).toBe(4)
	})

	it.for([0, -4, 6, 1.5, Number.NaN, 2 ** 53])(
		'refuses a uniform size of %s with ARGUMENT before creating a buffer',
		(size) => {
			const counter = new WGSLCounter()
			expect(() => createWGSLSession(counter.device, { uniform: { size } })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { size } }),
			)
			expect(counter.count('createBuffer')).toBe(0)
		},
	)
})

describe('createWGSLProgram', () => {
	it('links the used fragments in dependency order and freezes the program', () => {
		const struct = createWGSLStruct('Shape', { rows: 'u32' })
		const program = createWGSLProgram({
			name: 'clear',
			entry: ENTRY,
			slots: SLOTS,
			uniform: { name: 'shape', struct },
			uses: [WGSL_DIAMOND_TOP],
		})
		expect(program.fragments).toStrictEqual([
			WGSL_DIAMOND_BASE,
			WGSL_DIAMOND_LEFT,
			WGSL_DIAMOND_RIGHT,
			WGSL_DIAMOND_TOP,
		])
		expect(program.entry).toStrictEqual(ENTRY)
		expect(program.slots).toStrictEqual(SLOTS)
		expect(program.uniform.struct).toBe(struct)
		expect(Object.isFrozen(program)).toBe(true)
		expect(Object.isFrozen(program.entry.size)).toBe(true)
		expect(Object.isFrozen(program.slots)).toBe(true)
		expect(program.slots).not.toBe(SLOTS)
	})

	it('keeps the slots in declaration order', () => {
		const program = createWGSLProgram({
			name: 'copy',
			entry: ENTRY,
			slots: {
				source: { access: 'read', element: 'u32' },
				destination: { access: 'read_write', element: 'u32' },
			},
			uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
		})
		expect(Object.keys(program.slots)).toStrictEqual(['source', 'destination'])
		expect(program.fragments).toStrictEqual([])
	})

	it('refuses two distinct fragments of one name with VALIDATION', () => {
		const first = createWGSLFragment({ name: 'square', source: 'fn square() {}' })
		const second = createWGSLFragment({ name: 'square', source: 'fn square() { }' })
		expect(() =>
			createWGSLProgram({
				name: 'clear',
				entry: ENTRY,
				slots: SLOTS,
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [first, second],
			}),
		).toThrow(expect.objectContaining({ code: 'VALIDATION', context: { name: 'square' } }))
	})

	it('refuses a cycle with VALIDATION naming the cycle path', () => {
		const [, second] = createWGSLCycle()
		expect(() =>
			createWGSLProgram({
				name: 'clear',
				entry: ENTRY,
				slots: SLOTS,
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [second],
			}),
		).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: { cycle: ['second', 'first', 'second'] },
			}),
		)
	})

	it('refuses a workgroup size outside three positive integers with ARGUMENT', () => {
		expect(() =>
			createWGSLProgram({
				name: 'clear',
				entry: { name: 'main', size: [0, 1, 1], source: '' },
				slots: SLOTS,
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it('refuses a slot access outside the access modes with ARGUMENT naming the slot', () => {
		const slot: WGSLSlot = { access: 'read', element: 'f32' }
		Object.defineProperty(slot, 'access', { value: 'write' })
		expect(() =>
			createWGSLProgram({
				name: 'clear',
				entry: ENTRY,
				slots: { destination: slot },
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
			}),
		).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'clear', slots: ['destination'] },
			}),
		)
	})
})
