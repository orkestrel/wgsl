import type { WGSLScalar, WGSLSlot, WGSLVariant } from '@src/core'
import {
	createWGSLArgReduce,
	createWGSLBitonic,
	createWGSLBroadcast,
	createWGSLFragment,
	createWGSLProgram,
	createWGSLReduce,
	createWGSLScan,
	createWGSLSession,
	createWGSLStruct,
	createWGSLTranspose,
	WGSL_JOIN,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_ROW,
	WGSL_SUM,
	WGSL_TILE,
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

	it('keeps a declared workgroup beside its variant and leaves the key out when none is declared', () => {
		const sized = createWGSLFragment({ name: 'pool', source: 'fn pool() {}', workgroup: 64 })
		const variant: WGSLVariant = { extension: 'subgroups', source: 'fn pool() { }' }
		const varied = createWGSLFragment({
			name: 'pool',
			source: 'fn pool() {}',
			variant,
			workgroup: 1,
		})
		expect(sized).toStrictEqual({ name: 'pool', source: 'fn pool() {}', uses: [], workgroup: 64 })
		expect(Object.isFrozen(sized)).toBe(true)
		expect(varied.workgroup).toBe(1)
		expect(varied.variant).toStrictEqual(variant)
		expect(Object.hasOwn(createWGSLFragment({ name: 'pool', source: '' }), 'workgroup')).toBe(false)
	})

	it.for([0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53])(
		'refuses a workgroup of %s with ARGUMENT naming the fragment and the count',
		(workgroup) => {
			expect(() => createWGSLFragment({ name: 'pool', source: 'fn pool() {}', workgroup })).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { name: 'pool', workgroup },
				}),
			)
		},
	)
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

	it.for([
		{ label: 'WGSL_SUM in [64, 1, 1]', size: [64, 1, 1], uses: [WGSL_SUM] },
		{ label: 'WGSL_SUM and WGSL_JOIN in [8, 8, 1]', size: [8, 8, 1], uses: [WGSL_SUM, WGSL_JOIN] },
		{ label: 'WGSL_ROW in [16, 4, 4]', size: [16, 4, 4], uses: [WGSL_ROW] },
		{ label: 'WGSL_PLACE in [3, 1, 1]', size: [3, 1, 1], uses: [WGSL_PLACE] },
	] as const)('links $label, whose entry size holds each fragment workgroup', ({ size, uses }) => {
		const program = createWGSLProgram({
			name: 'fit',
			entry: { name: 'main', size, source: '' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
			uses,
		})
		expect(program.fragments).toStrictEqual(uses)
	})

	it.for([
		{ size: [32, 1, 1], uses: [WGSL_SUM], fragment: 'sumPartials', expected: 64, actual: 32 },
		{ size: [64, 2, 1], uses: [WGSL_PEAK], fragment: 'peakPartials', expected: 64, actual: 128 },
		{ size: [64, 1, 1], uses: [WGSL_ROW], fragment: 'sumRows', expected: 256, actual: 64 },
		{
			size: [256, 1, 1],
			uses: [WGSL_ROW, WGSL_JOIN],
			fragment: 'joinFlags',
			expected: 64,
			actual: 256,
		},
	] as const)(
		'refuses $fragment in an entry of $actual invocations with VALIDATION',
		({ size, uses, fragment, expected, actual }) => {
			expect(() =>
				createWGSLProgram({
					name: 'unfit',
					entry: { name: 'main', size, source: '' },
					slots: SLOTS,
					uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
					uses,
				}),
			).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'VALIDATION',
					message: expect.stringContaining(`${expected} invocations`),
					context: { name: 'unfit', fragment, expected, actual },
				}),
			)
		},
	)

	it('refuses a sized fragment reached only through another fragment with VALIDATION naming it', () => {
		const outer = createWGSLFragment({
			name: 'outer',
			source: 'fn outer(invocation: Invocation) -> f32 { return sumRow(invocation, 1.0); }',
			uses: [WGSL_ROW],
		})
		expect(() =>
			createWGSLProgram({
				name: 'nested',
				entry: ENTRY,
				slots: SLOTS,
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [outer],
			}),
		).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: { name: 'nested', fragment: 'sumRows', expected: 256, actual: 64 },
			}),
		)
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

describe('Tier 2 compute canon factories', () => {
	it('builds frozen reduce fragments and attaches a subgroups variant only when reordered is true', () => {
		const exact = createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32' })
		expect(exact.name).toBe('reduceSumF3264')
		expect(exact.workgroup).toBe(64)
		expect(Object.isFrozen(exact)).toBe(true)
		expect(Object.hasOwn(exact, 'variant')).toBe(false)
		expect(exact.source).toContain('var<workgroup> reduceSumF3264Shared: array<f32, 64>;')
		expect(exact.source).toContain('fn reduceSumF3264(invocation: Invocation, value: f32) -> f32 {')

		const reordered = createWGSLReduce({
			name: 'sumFast',
			workgroup: 256,
			operation: 'and',
			element: 'u32',
			reordered: true,
		})
		expect(reordered.name).toBe('sumFast')
		expect(reordered.workgroup).toBe(256)
		expect(reordered.variant?.extension).toBe('subgroups')
		expect(reordered.variant?.source).toContain('subgroupAnd(value)')
		expect(reordered.variant?.source).toContain('i += 4u')
		expect(reordered.source).toContain('var<workgroup> sumFastShared: array<u32, 256>;')
	})

	it('builds frozen arg-reduce, scan, broadcast, bitonic, and tile-linking transpose fragments', () => {
		const arg = createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' })
		expect(arg.name).toBe('argReduceMaxF32128')
		expect(arg.workgroup).toBe(128)
		expect(arg.source).toContain('struct ArgReduceMaxF32128Entry {')
		expect(arg.source).toContain(
			'fn argReduceMaxF32128(invocation: Invocation, value: f32, index: u32) -> u32 {',
		)

		const inclusive = createWGSLScan({ workgroup: 64, element: 'i32' })
		const exclusive = createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true })
		expect(inclusive.name).toBe('scanInclusiveI3264')
		expect(exclusive.name).toBe('scanExclusiveU32256')
		expect(exclusive.workgroup).toBe(256)

		const broadcast = createWGSLBroadcast({ workgroup: 128, element: 'u32' })
		expect(broadcast.name).toBe('broadcastU32128')
		expect(broadcast.source).toContain('workgroupUniformLoad(&broadcastU32128Shared[0u])')

		const ascending = createWGSLBitonic({ workgroup: 64, order: 'ascending', element: 'f32' })
		const descending = createWGSLBitonic({ workgroup: 256, order: 'descending', element: 'i32' })
		expect(ascending.name).toBe('bitonicAscendingF3264')
		expect(descending.name).toBe('bitonicDescendingI32256')

		const t16 = createWGSLTranspose({ tile: 16, element: 'f32' })
		const t32 = createWGSLTranspose({ tile: 32, element: 'u32' })
		expect([t16.name, t16.workgroup, t16.uses]).toStrictEqual(['transposeF3216', 256, [WGSL_TILE]])
		expect([t32.name, t32.workgroup, t32.uses]).toStrictEqual(['transposeU3232', 256, [WGSL_TILE]])
		expect(t32.source).toContain('vec4<u32>')
	})

	it('links generated fragments cleanly and refuses mismatched entry workgroup sizes with VALIDATION', () => {
		const reduce = createWGSLReduce({ workgroup: 128, operation: 'max', element: 'i32' })
		const program = createWGSLProgram({
			name: 'fitReduce',
			entry: { name: 'main', size: [128, 1, 1], source: '' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
			uses: [reduce],
		})
		expect(program.fragments).toStrictEqual([reduce])
		expect(() =>
			createWGSLProgram({
				name: 'mismatch',
				entry: { name: 'main', size: [64, 1, 1], source: '' },
				slots: SLOTS,
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [reduce],
			}),
		).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: {
					name: 'mismatch',
					fragment: 'reduceMaxI32128',
					expected: 128,
					actual: 64,
				},
			}),
		)
	})

	it('refuses invalid factory options, f32 bitwise reductions, and invalid WGSL identifiers with ARGUMENT', () => {
		expect(() => createWGSLReduce({ workgroup: 64, operation: 'and', element: 'f32' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLReduce({ workgroup: 64, operation: 'or', element: 'f32' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		for (const badName of [
			'',
			'1bad',
			'bad name',
			'fn',
			'let',
			'class',
			'self',
			'mut',
			'static',
			'type',
			'enum',
			'a;b',
		]) {
			expect(() =>
				createWGSLReduce({ name: badName, workgroup: 64, operation: 'sum', element: 'f32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() =>
				createWGSLArgReduce({ name: badName, workgroup: 64, operation: 'max', element: 'f32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() => createWGSLScan({ name: badName, workgroup: 64, element: 'u32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() => createWGSLBroadcast({ name: badName, workgroup: 64, element: 'u32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() =>
				createWGSLBitonic({ name: badName, workgroup: 64, order: 'ascending', element: 'u32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() => createWGSLTranspose({ name: badName, tile: 16, element: 'f32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
		}
		expect(createWGSLScan({ workgroup: 64, element: 'u32' }).source).not.toContain('let step =')
		expect(() =>
			Reflect.apply(createWGSLScan, undefined, [{ workgroup: 32, element: 'f32' }]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(createWGSLTranspose, undefined, [{ tile: 8, element: 'f32' }]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(createWGSLArgReduce, undefined, [
				{ workgroup: 64, operation: 'sum', element: 'f32' },
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(createWGSLBitonic, undefined, [
				{ workgroup: 64, order: 'random', element: 'u32' },
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})
