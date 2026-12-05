import type { WGSLOverride, WGSLScalar, WGSLSlot, WGSLVariant } from '@src/core'
import {
	createWGSLArgReduce,
	createWGSLBroadcast,
	createWGSLFragment,
	createWGSLMonoidReduce,
	createWGSLPairSort,
	createWGSLProgram,
	createWGSLReduce,
	createWGSLScan,
	createWGSLSession,
	createWGSLSort,
	createWGSLStruct,
	createWGSLTranspose,
	WGSL_COMPENSATED,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_ORDER,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
	WGSL_TILE,
	WGSL_UNIFORM_SIZE,
	WGSL_USAGE,
	WGSL_WELFORD,
	WGSLSession,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	createWGSLCycle,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
	WGSL_MIXED_BLOCK,
	WGSL_MULTIPLY_BLOCK,
	WGSL_NORM_BLOCK,
	WGSL_ROTATE_BLOCK,
	WGSL_ROW_FRAGMENT,
	WGSLCounter,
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

	it('accepts struct member names such as length that appear in WGSL_RESERVED_WORDS', () => {
		const struct = createWGSLStruct('Shape', { length: 'u32' })
		expect(struct.size).toBe(4)
		expect(struct.offsets).toStrictEqual({ length: 0 })
		expect(struct.source).toBe('struct Shape {\n\tlength: u32,\n}')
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

	it('refuses an empty field map, an empty name, or a reserved module-scope struct name with ARGUMENT', () => {
		expect(() => createWGSLStruct('Shape', {})).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		for (const badName of ['', '1Shape', 'struct', 'Dispatch', 'storage', 'uniform']) {
			expect(() => createWGSLStruct(badName, { rows: 'u32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
		}
	})
})

describe('createWGSLFragment', () => {
	it('defaults uses and variants to frozen empty lists and freezes itself', () => {
		const fragment = createWGSLFragment({
			name: 'square',
			source: 'fn square(value: f32) -> f32 { return value * value; }',
		})
		expect(fragment).toStrictEqual({
			name: 'square',
			source: 'fn square(value: f32) -> f32 { return value * value; }',
			uses: [],
			variants: [],
		})
		expect(Object.isFrozen(fragment)).toBe(true)
		expect(Object.isFrozen(fragment.uses)).toBe(true)
		expect(Object.isFrozen(fragment.variants)).toBe(true)
	})

	it('copies and freezes uses, variants, extensions, languages, and subgroup bounds', () => {
		const base = createWGSLFragment({ name: 'base', source: 'fn base() {}' })
		const uses = [base]
		const variant: WGSLVariant = {
			extensions: ['subgroups'],
			languages: ['subgroup_id'],
			subgroup: { minimum: 16, maximum: 64 },
			linear: true,
			source: 'fn total() {}',
		}
		const fragment = createWGSLFragment({
			name: 'total',
			source: 'fn total() {}',
			uses,
			variants: [variant],
		})
		expect(fragment.uses).toStrictEqual([base])
		expect(fragment.uses).not.toBe(uses)
		expect(fragment.variants).toStrictEqual([variant])
		expect(fragment.variants[0]).not.toBe(variant)
		expect(Object.isFrozen(fragment.variants[0])).toBe(true)
		expect(Object.isFrozen(fragment.variants[0]?.extensions)).toBe(true)
		expect(Object.isFrozen(fragment.variants[0]?.languages)).toBe(true)
		expect(Object.isFrozen(fragment.variants[0]?.subgroup)).toBe(true)
	})

	it('refuses unconstrained variants, invalid extensions, invalid languages, and invalid subgroup bounds with ARGUMENT', () => {
		expect(() =>
			createWGSLFragment({
				name: 'unconstrained',
				source: 'fn a() {}',
				variants: [{ source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'unconstrained' } }))
		expect(() =>
			createWGSLFragment({
				name: 'linearFalse',
				source: 'fn a() {}',
				variants: [{ linear: false, source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'linearFalse' } }))
		const badExt: WGSLVariant = { extensions: ['f16'], source: 'fn pack() {}' }
		Object.defineProperty(badExt, 'extensions', { value: ['packed'] })
		expect(() =>
			createWGSLFragment({ name: 'pack', source: 'fn pack() {}', variants: [badExt] }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'pack' } }))
		const badLang: WGSLVariant = { languages: ['subgroup_id'], source: 'fn pack() {}' }
		Object.defineProperty(badLang, 'languages', { value: ['bogus_lang'] })
		expect(() =>
			createWGSLFragment({ name: 'lang', source: 'fn pack() {}', variants: [badLang] }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'lang' } }))
		expect(() =>
			createWGSLFragment({
				name: 'sgRange',
				source: 'fn a() {}',
				variants: [{ subgroup: { minimum: 64, maximum: 32 }, source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			createWGSLFragment({
				name: 'sgLow',
				source: 'fn a() {}',
				variants: [{ subgroup: { minimum: 2 }, source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			createWGSLFragment({
				name: 'sgHigh',
				source: 'fn a() {}',
				variants: [{ subgroup: { maximum: 256 }, source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			createWGSLFragment({
				name: 'sgIdNoExt',
				source: 'fn a() {}',
				variants: [{ languages: ['subgroup_id'], source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'sgIdNoExt' } }))
		expect(() =>
			createWGSLFragment({
				name: 'sgIdWrongExt',
				source: 'fn a() {}',
				variants: [{ extensions: ['f16'], languages: ['subgroup_id'], source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'sgIdWrongExt' } }))
		expect(() =>
			createWGSLFragment({
				name: 'sgBoundsNoExt',
				source: 'fn a() {}',
				variants: [{ subgroup: { minimum: 32, maximum: 32 }, source: 'fn a() { }' }],
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: 'sgBoundsNoExt' } }))
	})

	it('refuses an empty name with ARGUMENT', () => {
		expect(() => createWGSLFragment({ name: '', source: 'fn base() {}' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})

	it('keeps a declared workgroup beside its variants and leaves the key out when none is declared', () => {
		const sized = createWGSLFragment({ name: 'pool', source: 'fn pool() {}', workgroup: 64 })
		const variant: WGSLVariant = { extensions: ['subgroups'], source: 'fn pool() { }' }
		const varied = createWGSLFragment({
			name: 'pool',
			source: 'fn pool() {}',
			variants: [variant],
			workgroup: 1,
		})
		expect(sized).toStrictEqual({
			name: 'pool',
			source: 'fn pool() {}',
			uses: [],
			variants: [],
			workgroup: 64,
		})
		expect(Object.isFrozen(sized)).toBe(true)
		expect(varied.workgroup).toBe(1)
		expect(varied.variants).toStrictEqual([variant])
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
	it('links the used fragments in dependency order and freezes the program and overrides', () => {
		const struct = createWGSLStruct('Shape', { rows: 'u32' })
		const program = createWGSLProgram({
			name: 'clear',
			entry: ENTRY,
			slots: SLOTS,
			uniform: { name: 'shape', struct },
			overrides: { SCALE: { element: 'f32', value: 1.5, id: 0 } },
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
		expect(program.overrides).toStrictEqual({ SCALE: { element: 'f32', value: 1.5, id: 0 } })
		expect(Object.isFrozen(program)).toBe(true)
		expect(Object.isFrozen(program.entry.size)).toBe(true)
		expect(Object.isFrozen(program.slots)).toBe(true)
		expect(Object.isFrozen(program.overrides)).toBe(true)
		expect(Object.isFrozen(program.overrides.SCALE)).toBe(true)
		expect(program.slots).not.toBe(SLOTS)
	})

	it('accepts all WGSL_STORAGE_ELEMENTS including f16, vectors, and read_write atomics', () => {
		const program = createWGSLProgram({
			name: 'wideSlots',
			entry: ENTRY,
			slots: {
				halfBuf: { access: 'read', element: 'f16' },
				vec2Buf: { access: 'read', element: 'vec2h' },
				vec4Buf: { access: 'read_write', element: 'vec4f' },
				atomicU: { access: 'read_write', element: 'atomic<u32>' },
				atomicI: { access: 'read_write', element: 'atomic<i32>' },
			},
			uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
		})
		expect(Object.keys(program.slots)).toStrictEqual([
			'halfBuf',
			'vec2Buf',
			'vec4Buf',
			'atomicU',
			'atomicI',
		])
		expect(program.overrides).toStrictEqual({})
	})

	it('refuses atomic elements on read-only slots with ARGUMENT', () => {
		for (const atomicEl of ['atomic<u32>', 'atomic<i32>'] as const) {
			const badSlot: WGSLSlot = { access: 'read_write', element: atomicEl }
			Object.defineProperty(badSlot, 'access', { value: 'read' })
			expect(() =>
				createWGSLProgram({
					name: 'readAtomic',
					entry: ENTRY,
					slots: { counter: badSlot },
					uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				}),
			).toThrow(
				expect.objectContaining({
					code: 'ARGUMENT',
					context: { name: 'readAtomic', slots: ['counter'] },
				}),
			)
		}
	})

	it('refuses invalid module-scope identifiers for entry, uniform, slots, and overrides with ARGUMENT', () => {
		const shape = createWGSLStruct('Shape', { rows: 'u32' })
		for (const bad of ['', 'storage', 'uniform', 'Dispatch', '1bad']) {
			expect(() =>
				createWGSLProgram({
					name: 'badEntry',
					entry: { name: bad, size: [64, 1, 1], source: '' },
					slots: SLOTS,
					uniform: { name: 'shape', struct: shape },
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				createWGSLProgram({
					name: 'badUniform',
					entry: ENTRY,
					slots: SLOTS,
					uniform: { name: bad, struct: shape },
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				createWGSLProgram({
					name: 'badSlot',
					entry: ENTRY,
					slots: { [bad]: { access: 'read_write', element: 'u32' } },
					uniform: { name: 'shape', struct: shape },
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				createWGSLProgram({
					name: 'badOverride',
					entry: ENTRY,
					slots: SLOTS,
					uniform: { name: 'shape', struct: shape },
					overrides: { [bad]: { element: 'u32', value: 1 } },
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}
	})

	it('refuses invalid override elements, out-of-range defaults, and duplicate or invalid ids with ARGUMENT', () => {
		const shape = createWGSLStruct('Shape', { rows: 'u32' })
		const badOverrides: ReadonlyArray<Record<string, WGSLOverride>> = [
			{ X: { element: 'u32', value: -1 } },
			{ X: { element: 'u32', value: 0x1_0000_0000 } },
			{ X: { element: 'i32', value: 2_147_483_648 } },
			{ X: { element: 'f32', value: Number.NaN } },
			{ X: { element: 'f32', value: 1e40 } },
			{ X: { element: 'f32', value: 3.4028235e38 } },
			{ X: { element: 'f32', value: -3.4028235e38 } },
			{ X: { element: 'u32', value: 1, id: 65_536 } },
			{ X: { element: 'u32', value: 1, id: -1 } },
			{ A: { element: 'u32', value: 1, id: 3 }, B: { element: 'f32', value: 1, id: 3 } },
		]
		for (const overrides of badOverrides) {
			expect(() =>
				createWGSLProgram({
					name: 'badOver',
					entry: ENTRY,
					slots: SLOTS,
					uniform: { name: 'shape', struct: shape },
					overrides,
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}
		const badBool: WGSLOverride = { element: 'bool', value: true }
		Object.defineProperty(badBool, 'value', { value: 1 })
		expect(() =>
			createWGSLProgram({
				name: 'badBool',
				entry: ENTRY,
				slots: SLOTS,
				uniform: { name: 'shape', struct: shape },
				overrides: { FLAG: badBool },
			}),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		const maxF32 = createWGSLProgram({
			name: 'maxF32Override',
			entry: ENTRY,
			slots: SLOTS,
			uniform: { name: 'shape', struct: shape },
			overrides: {
				POS: { element: 'f32', value: 3.4028234663852886e38 },
				NEG: { element: 'f32', value: -3.4028234663852886e38 },
			},
		})
		expect(maxF32.overrides['POS']?.value).toBe(3.4028234663852886e38)
		expect(maxF32.overrides['NEG']?.value).toBe(-3.4028234663852886e38)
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
		{ label: 'WGSL_ROW_FRAGMENT in [16, 4, 4]', size: [16, 4, 4], uses: [WGSL_ROW_FRAGMENT] },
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
		{
			size: [64, 1, 1],
			uses: [WGSL_ROW_FRAGMENT],
			fragment: 'sumRow',
			expected: 256,
			actual: 64,
		},
		{
			size: [256, 1, 1],
			uses: [WGSL_ROW_FRAGMENT, WGSL_JOIN],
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
			source:
				'fn outer(invocation: Invocation, dispatch: Dispatch) -> f32 { return sumRow(invocation, dispatch, 1.0); }',
			uses: [WGSL_ROW_FRAGMENT],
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
				context: { name: 'nested', fragment: 'sumRow', expected: 256, actual: 64 },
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
	it('builds frozen reduce fragments with partitioned width, vectors, xor, mul, exact butterfly, and reordered variants', () => {
		const exact = createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32' })
		expect(exact.name).toBe('reduceSumF3264')
		expect(exact.workgroup).toBe(64)
		expect(Object.isFrozen(exact)).toBe(true)
		expect(exact.variants).toHaveLength(1)
		expect(exact.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(exact.variants[0]?.linear).toBe(true)
		expect(exact.variants[0]?.source).toContain('subgroupShuffleXor')
		expect(exact.source).toContain(
			'fn reduceSumF3264(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {',
		)

		const row = createWGSLReduce({ workgroup: 256, width: 32, operation: 'sum', element: 'vec4f' })
		expect(row.name).toBe('reduceSumVEC4F256Width32')
		expect(row.workgroup).toBe(256)
		expect(row.variants).toHaveLength(1)
		expect(row.variants[0]?.source).toContain('if (sgSize >= 32u)')

		const reordered = createWGSLReduce({
			name: 'xorFast',
			workgroup: 256,
			operation: 'xor',
			element: 'u32',
			reordered: true,
		})
		expect(reordered.name).toBe('xorFast')
		expect(reordered.variants).toHaveLength(2)
		expect(reordered.variants[0]?.linear).toBe(true)
		expect(reordered.variants[0]?.source).toContain('subgroupXor(value)')
		expect(reordered.variants[1]?.languages).toStrictEqual(['subgroup_id'])
		expect(reordered.variants[1]?.source).toContain('dispatch.num_subgroups')

		const mulVec2 = createWGSLReduce({
			workgroup: 64,
			width: 16,
			operation: 'mul',
			element: 'vec2f',
			reordered: true,
		})
		expect(mulVec2.name).toBe('reduceMulVEC2F64Width16')
		expect(mulVec2.variants).toHaveLength(1)
		expect(mulVec2.variants[0]?.source).toContain('subgroupMul(value)')
	})

	it('builds frozen arg-reduce, scan, broadcast, sort, pair-sort, monoid-reduce, and transpose fragments', () => {
		const arg = createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' })
		expect(arg.name).toBe('argReduceMaxF32128')
		expect(arg.workgroup).toBe(128)
		expect(arg.source).toContain('struct ArgReduceMaxF32128Result {')
		expect(arg.source).toContain(
			'fn argReduceMaxF32128(invocation: Invocation, dispatch: Dispatch, value: f32, index: u32) -> ArgReduceMaxF32128Result {',
		)
		expect(arg.variants).toHaveLength(1)
		expect(arg.variants[0]?.linear).toBe(true)

		const inclusive = createWGSLScan({ workgroup: 64, element: 'i32' })
		const exclusive = createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true })
		const revXor = createWGSLScan({
			workgroup: 64,
			operation: 'xor',
			element: 'u32',
			exclusive: true,
			reverse: true,
		})
		const f32Exact = createWGSLScan({ workgroup: 64, operation: 'sum', element: 'f32' })
		const f32Reordered = createWGSLScan({
			workgroup: 64,
			operation: 'sum',
			element: 'f32',
			reordered: true,
		})
		expect(inclusive.name).toBe('scanInclusiveI3264')
		expect(exclusive.name).toBe('scanExclusiveU32256')
		expect(revXor.name).toBe('scanReverseExclusiveXorU3264')
		expect(inclusive.variants).toHaveLength(2)
		expect(inclusive.variants[0]?.linear).toBe(true)
		expect(inclusive.variants[1]?.linear).toBeUndefined()
		expect(f32Exact.variants).toHaveLength(0)
		expect(f32Reordered.variants).toHaveLength(2)

		const revU32 = createWGSLScan({ workgroup: 64, element: 'u32', reverse: true })
		expect(revU32.variants[0]?.source).toContain('let activeSg = min(sgSize, 64u);')
		expect(revU32.variants[0]?.source).toContain('let revLane = (activeSg - 1u) - sgLane;')
		expect(revU32.variants[0]?.source).toContain('if (sgLane == activeSg - 1u) {')
		expect(revU32.variants[1]?.source).toContain('let activeSg = min(sgSize, 64u);')
		expect(revU32.variants[1]?.source).toContain('if (sgLane == activeSg - 1u) {')

		const maxExcl = createWGSLScan({
			workgroup: 64,
			operation: 'max',
			element: 'f32',
			exclusive: true,
		})
		const minIncl = createWGSLScan({
			workgroup: 64,
			operation: 'min',
			element: 'f32',
			exclusive: false,
		})
		expect(maxExcl.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(maxExcl.source).toContain('select(excl, -3.4028234663852886e38, slot == 0u)')
		expect(maxExcl.variants[0]?.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(maxExcl.variants[0]?.source).toContain(
			'select(excl, -3.4028234663852886e38, local == 0u)',
		)
		expect(maxExcl.variants[1]?.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(minIncl.source).toContain('bitcast<f32>(0x7f800000u | (local & 0u))')
		expect(minIncl.variants[0]?.source).toContain('bitcast<f32>(0x7f800000u | (local & 0u))')
		expect(minIncl.variants[1]?.source).toContain('bitcast<f32>(0x7f800000u | (local & 0u))')

		const broadcast = createWGSLBroadcast({ workgroup: 128, element: 'u32' })
		expect(broadcast.name).toBe('broadcastU32128')
		expect(broadcast.source).toContain('struct BroadcastU32128Slot {')
		expect(broadcast.source).toContain('workgroupUniformLoad(&broadcastU32128Shared.value)')

		const sortAsc = createWGSLSort({ workgroup: 64, order: 'ascending', element: 'f32' })
		const sortDesc = createWGSLSort({ workgroup: 256, order: 'descending', element: 'i32' })
		expect(sortAsc.name).toBe('sortAscendingF3264')
		expect(sortAsc.uses).toStrictEqual([WGSL_ORDER])
		expect(sortAsc.variants).toHaveLength(1)
		expect(sortDesc.name).toBe('sortDescendingI32256')
		expect(sortDesc.uses).toStrictEqual([])

		const pairSort = createWGSLPairSort({ workgroup: 128, order: 'descending', element: 'f32' })
		expect(pairSort.name).toBe('pairSortDescendingF32128')
		expect(pairSort.uses).toStrictEqual([WGSL_ORDER])
		expect(pairSort.source).toContain('struct PairSortDescendingF32128Result {')
		expect(pairSort.variants).toHaveLength(1)

		const monoidExp = createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' })
		const monoidMom = createWGSLMonoidReduce({ workgroup: 256, width: 32, monoid: 'moments' })
		const monoidComp = createWGSLMonoidReduce({ workgroup: 128, monoid: 'compensated' })
		expect([monoidExp.name, monoidExp.uses]).toStrictEqual(['monoidReduceExp64', [WGSL_MATH]])
		expect([monoidMom.name, monoidMom.uses]).toStrictEqual([
			'monoidReduceMoments256Width32',
			[WGSL_WELFORD],
		])
		expect([monoidComp.name, monoidComp.uses]).toStrictEqual([
			'monoidReduceCompensated128',
			[WGSL_COMPENSATED],
		])
		expect(monoidExp.variants).toHaveLength(1)

		const t16 = createWGSLTranspose({ tile: 16, element: 'f32' })
		const t32 = createWGSLTranspose({ tile: 32, element: 'u32' })
		expect([t16.name, t16.workgroup, t16.uses]).toStrictEqual(['transposeF3216', 256, [WGSL_TILE]])
		expect(t16.source).toContain('array<f32, 256>')
		expect(t16.source).toContain('swizzleTileIndex')
		expect([t32.name, t32.workgroup, t32.uses]).toStrictEqual(['transposeU3232', 256, [WGSL_TILE]])
		expect(t32.source).toContain('array<u32, 1056>')
		expect(t32.source).toContain('computeTileIndex')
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

	it('refuses invalid factory options, width > workgroup, float bitwise ops, and invalid WGSL identifiers with ARGUMENT', () => {
		for (const op of ['and', 'or', 'xor'] as const) {
			for (const el of ['f32', 'vec2f', 'vec4f'] as const) {
				expect(() => createWGSLReduce({ workgroup: 64, operation: op, element: el })).toThrow(
					expect.objectContaining({ code: 'ARGUMENT' }),
				)
			}
			expect(() => createWGSLScan({ workgroup: 64, operation: op, element: 'f32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() =>
			createWGSLReduce({ workgroup: 64, width: 128, operation: 'sum', element: 'f32' }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 64, width: 128 } }))
		expect(() => createWGSLMonoidReduce({ workgroup: 64, width: 128, monoid: 'exp' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 64, width: 128 } }),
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
			'storage',
			'uniform',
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
				createWGSLSort({ name: badName, workgroup: 64, order: 'ascending', element: 'u32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() =>
				createWGSLPairSort({ name: badName, workgroup: 64, order: 'ascending', element: 'u32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() => createWGSLMonoidReduce({ name: badName, workgroup: 64, monoid: 'exp' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() => createWGSLTranspose({ name: badName, tile: 16, element: 'f32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
		}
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
			Reflect.apply(createWGSLSort, undefined, [
				{ workgroup: 64, order: 'random', element: 'u32' },
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(createWGSLMonoidReduce, undefined, [{ workgroup: 64, monoid: 'unknown' }]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})
