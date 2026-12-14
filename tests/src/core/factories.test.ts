import type { WGSLFragment, WGSLOverride, WGSLScalar, WGSLSlot, WGSLVariant } from '@src/core'
import {
	createWGSLArgReduce,
	createWGSLBroadcast,
	createWGSLButterfly,
	createWGSLCompact,
	createWGSLFourier,
	createWGSLFragment,
	createWGSLHadamard,
	createWGSLHistogram,
	createWGSLMonoidReduce,
	createWGSLMonoidScan,
	createWGSLPairSort,
	createWGSLPartition,
	createWGSLPermute,
	createWGSLPolar,
	createWGSLProgram,
	createWGSLRadixRank,
	createWGSLReduce,
	createWGSLScan,
	createWGSLSegmentedReduce,
	createWGSLSegmentedScan,
	createWGSLSession,
	createWGSLSort,
	createWGSLStruct,
	createWGSLTranspose,
	renderWGSLProgram,
	WGSL_ACTIVATION,
	WGSL_AFFINE,
	WGSL_COMPENSATED,
	WGSL_COMPLEX,
	WGSL_HISTOGRAM_SIZES,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_MONOIDS,
	WGSL_ORDER,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_POLAR,
	WGSL_REDUCE_ELEMENTS,
	WGSL_REDUCE_OPERATIONS,
	WGSL_REDUCE_WIDTHS,
	WGSL_RESERVED_WORDS,
	WGSL_SCALARS,
	WGSL_SUM,
	WGSL_TILE,
	WGSL_UNIFORM_SIZE,
	WGSL_USAGE,
	WGSL_WELFORD,
	WGSL_WORKGROUPS,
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
const SIM_SUBGROUP_SIZES = Object.freeze([4, 8, 16, 32, 64, 128] as const)
const SIM_GRID = Object.freeze(
	WGSL_WORKGROUPS.flatMap((workgroup) =>
		SIM_SUBGROUP_SIZES.map((sgSize) => Object.freeze({ workgroup, sgSize })),
	),
)
const SIM_VEC4_MASK_PATTERN =
	/let (a|l)([0-3]) = select\(0u, 0xffffffffu >> \(\((\d+)u - min\((activeSg|sgLane)(?: - (\d+)u)?, 32u\)\) & (\d+)u\), (activeSg|sgLane) (>=|>) (\d+)u\);/gu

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

	it('refuses an empty name, an invalid identifier, or a reserved WGSL keyword with ARGUMENT', () => {
		for (const badName of ['', 'bad name', '123abc', 'a-b', 'fn', 'struct', 'var']) {
			expect(() => createWGSLFragment({ name: badName, source: 'fn base() {}' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
		}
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

	it('widens createWGSLSort and createWGSLPairSort with partitioned width, preserving 0.0.6 stems and 0-barrier subgroup fast path', () => {
		const sortFull = createWGSLSort({
			workgroup: 256,
			width: 256,
			order: 'ascending',
			element: 'f32',
		})
		const sortDefault = createWGSLSort({ workgroup: 256, order: 'ascending', element: 'f32' })
		expect(sortFull.name).toBe('sortAscendingF32256')
		expect(sortFull.source).toBe(sortDefault.source)
		expect(sortFull.variants[0]?.source).toBe(sortDefault.variants[0]?.source)

		const sortPartAsc = createWGSLSort({
			workgroup: 256,
			width: 64,
			order: 'ascending',
			element: 'u32',
		})
		const sortPartDesc = createWGSLSort({
			workgroup: 256,
			width: 32,
			order: 'descending',
			element: 'f32',
		})
		expect(sortPartAsc.name).toBe('sortAscendingU32256Width64')
		expect(sortPartAsc.workgroup).toBe(256)
		expect(sortPartAsc.uses).toStrictEqual([])
		expect(sortPartAsc.source).toContain('let lane = local & 63u;')
		expect(sortPartAsc.source).toContain('for (var size = 2u; size <= 64u; size = size << 1u)')
		expect(sortPartAsc.source).toContain('let dir = (lane & size) == 0u;')
		expect(sortPartAsc.variants).toHaveLength(1)
		expect(sortPartAsc.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(sortPartAsc.variants[0]?.linear).toBe(true)
		expect(sortPartAsc.variants[0]?.source).toContain('if (sgSize >= 64u) {')
		expect(sortPartAsc.variants[0]?.source).toContain('let dir = (lane & size) == 0u;')

		expect(sortPartDesc.name).toBe('sortDescendingF32256Width32')
		expect(sortPartDesc.uses).toStrictEqual([WGSL_ORDER])
		expect(sortPartDesc.source).toContain('let lane = local & 31u;')
		expect(sortPartDesc.source).toContain('let dir = (lane & size) != 0u;')
		expect(sortPartDesc.variants[0]?.source).toContain('if (sgSize >= 32u) {')
		expect(sortPartDesc.variants[0]?.source).toContain('let dir = (lane & size) != 0u;')

		const pairFull = createWGSLPairSort({
			workgroup: 256,
			width: 256,
			order: 'descending',
			element: 'f32',
		})
		const pairDefault = createWGSLPairSort({
			workgroup: 256,
			order: 'descending',
			element: 'f32',
		})
		expect(pairFull.name).toBe('pairSortDescendingF32256')
		expect(pairFull.source).toBe(pairDefault.source)
		expect(pairFull.variants[0]?.source).toBe(pairDefault.variants[0]?.source)

		const pairPart = createWGSLPairSort({
			workgroup: 256,
			width: 64,
			order: 'descending',
			element: 'f32',
		})
		expect(pairPart.name).toBe('pairSortDescendingF32256Width64')
		expect(pairPart.workgroup).toBe(256)
		expect(pairPart.uses).toStrictEqual([WGSL_ORDER])
		expect(pairPart.source).toContain('struct PairSortDescendingF32256Width64Result {')
		expect(pairPart.source).toContain('let lane = local & 63u;')
		expect(pairPart.source).toContain('for (var size = 2u; size <= 64u; size = size << 1u)')
		expect(pairPart.source).toContain('let forward = (lane & size) == 0u;')
		expect(pairPart.variants).toHaveLength(1)
		expect(pairPart.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(pairPart.variants[0]?.linear).toBe(true)
		expect(pairPart.variants[0]?.source).toContain('if (sgSize >= 64u) {')
		expect(pairPart.variants[0]?.source).toContain('let forward = (lane & size) == 0u;')
		expect(pairPart.variants[0]?.source).not.toContain('(local & size)')
	})

	it('builds frozen compact and partition fragments with direct linear, 2D remapped, and Blelloch paths', () => {
		const compact = createWGSLCompact({ workgroup: 256 })
		expect(compact.name).toBe('compact256')
		expect(compact.workgroup).toBe(256)
		expect(Object.isFrozen(compact)).toBe(true)
		expect(compact.uses).toStrictEqual([])
		expect(compact.source).toContain('struct Compact256Result {\n\toffset: u32,\n\ttotal: u32,\n}')
		expect(compact.source).toContain(
			'fn compact256(invocation: Invocation, dispatch: Dispatch, keep: bool) -> Compact256Result {',
		)
		expect(compact.source).toContain('workgroupUniformLoad(&compact256Shared.total)')
		expect(compact.variants).toHaveLength(2)
		expect(compact.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(compact.variants[0]?.languages).toStrictEqual(['subgroup_id'])
		expect(compact.variants[0]?.linear).toBe(true)
		expect(compact.variants[0]?.source).toContain('let activeSg = min(sgSize, 256u);')
		expect(compact.variants[0]?.source).toContain('subgroupBallot(keep)')
		expect(compact.variants[0]?.source).toContain('if (sgSize <= 32u)')
		expect(compact.variants[0]?.source).toContain('vec4u(a0, a1, a2, a3)')
		expect(compact.variants[0]?.source).toContain('workgroupUniformLoad(&compact256Shared.total)')
		expect(compact.variants[1]?.extensions).toStrictEqual(['subgroups'])
		expect(compact.variants[1]?.languages).toStrictEqual(['subgroup_id'])
		expect(compact.variants[1]?.linear).toBeUndefined()
		expect(compact.variants[1]?.source).toContain('let lin = sgId * sgSize + sgLane;')
		expect(compact.variants[1]?.source).toContain('let activeSg = min(sgSize, 256u);')

		const partition = createWGSLPartition({ workgroup: 64 })
		expect(partition.name).toBe('partition64')
		expect(partition.workgroup).toBe(64)
		expect(Object.isFrozen(partition)).toBe(true)
		expect(partition.source).toContain(
			'struct Partition64Result {\n\toffset: u32,\n\tpivot: u32,\n}',
		)
		expect(partition.source).toContain(
			'fn partition64(invocation: Invocation, dispatch: Dispatch, keep: bool) -> Partition64Result {',
		)
		expect(partition.source).toContain('workgroupUniformLoad(&partition64Shared.pivot)')
		expect(partition.source).toContain('let offset = select(pivot + (local - rank), rank, keep);')
		expect(partition.variants).toHaveLength(2)
		expect(partition.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(partition.variants[0]?.languages).toStrictEqual(['subgroup_id'])
		expect(partition.variants[0]?.linear).toBe(true)
		expect(partition.variants[0]?.source).toContain('let activeSg = min(sgSize, 64u);')
		expect(partition.variants[1]?.extensions).toStrictEqual(['subgroups'])
		expect(partition.variants[1]?.languages).toStrictEqual(['subgroup_id'])
		expect(partition.variants[1]?.linear).toBeUndefined()
		expect(partition.variants[1]?.source).toContain('let lin = sgId * sgSize + sgLane;')

		const customCompact = createWGSLCompact({ name: 'keepMask', workgroup: 128 })
		expect(customCompact.name).toBe('keepMask')
		expect(customCompact.source).toContain('struct KeepMaskResult {')
		expect(customCompact.source).toContain('var<workgroup> keepMaskShared: KeepMaskScratch;')
	})

	it('builds frozen histogram fragments with strided clear, weighted record, safe OOB read, and direct atomicAdd', () => {
		const hist = createWGSLHistogram({ workgroup: 64, bins: 256 })
		expect(hist.name).toBe('histogram256W64')
		expect(hist.workgroup).toBe(64)
		expect(Object.isFrozen(hist)).toBe(true)
		expect(hist.uses).toStrictEqual([])
		expect(hist.variants).toStrictEqual([])
		expect(hist.source).toContain('var<workgroup> histogram256W64Shared: array<atomic<u32>, 256>;')
		expect(hist.source).toContain('fn clearHistogram256W64(invocation: Invocation) {')
		expect(hist.source).toContain('for (var b = local; b < 256u; b += 64u) {')
		expect(hist.source).toContain('fn recordHistogram256W64(bin: u32, weight: u32) {')
		expect(hist.source).toContain('if (bin < 256u && weight != 0u) {')
		expect(hist.source).toContain('fn readHistogram256W64(bin: u32) -> u32 {')
		expect(hist.source).toContain(
			'return select(0u, atomicLoad(&histogram256W64Shared[min(bin, 255u)]), bin < 256u);',
		)
		expect(hist.source).toContain(
			'fn histogram256W64(invocation: Invocation, dispatch: Dispatch, bin: u32, valid: bool) -> u32 {',
		)
		expect(hist.source).toContain('atomicAdd(&histogram256W64Shared[bin], 1u);')
		expect(hist.source).not.toContain('subgroupAll')

		const custom = createWGSLHistogram({ name: 'bucket', workgroup: 256, bins: 16 })
		expect(custom.name).toBe('bucket')
		expect(custom.source).toContain('fn clearBucket(invocation: Invocation) {')
		expect(custom.source).toContain('fn recordBucket(bin: u32, weight: u32) {')
		expect(custom.source).toContain('fn readBucket(bin: u32) -> u32 {')
		expect(custom.source).toContain('var<workgroup> bucketShared: array<atomic<u32>, 16>;')
	})

	it('builds frozen segmented-scan and segmented-reduce fragments honoring I3, I4, and I5', () => {
		const scanF32Exact = createWGSLSegmentedScan({ workgroup: 256, element: 'f32' })
		const scanF32Reordered = createWGSLSegmentedScan({
			workgroup: 256,
			element: 'f32',
			exclusive: true,
			reordered: true,
		})
		const scanMulExact = createWGSLSegmentedScan({
			workgroup: 64,
			operation: 'mul',
			element: 'f32',
		})
		const scanMaxExcl = createWGSLSegmentedScan({
			workgroup: 64,
			operation: 'max',
			element: 'f32',
			exclusive: true,
		})
		const scanMinIncl = createWGSLSegmentedScan({
			workgroup: 128,
			operation: 'min',
			element: 'f32',
		})
		const scanXor = createWGSLSegmentedScan({
			workgroup: 64,
			operation: 'xor',
			element: 'u32',
			exclusive: true,
		})
		expect(scanF32Exact.name).toBe('segmentedScanInclusiveF32256')
		expect(scanF32Exact.variants).toHaveLength(0)
		expect(scanMulExact.name).toBe('segmentedScanInclusiveMulF3264')
		expect(scanMulExact.variants).toHaveLength(0)
		expect(scanF32Reordered.name).toBe('segmentedScanExclusiveF32256')
		expect(scanF32Reordered.variants).toHaveLength(2)
		expect(scanF32Reordered.variants[0]?.linear).toBe(true)
		expect(scanF32Reordered.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(scanF32Reordered.variants[0]?.languages).toStrictEqual(['subgroup_id'])
		expect(scanF32Reordered.variants[1]?.linear).toBeUndefined()
		expect(scanF32Reordered.variants[1]?.extensions).toStrictEqual(['subgroups'])
		expect(scanF32Reordered.variants[1]?.languages).toStrictEqual(['subgroup_id'])
		expect(scanMaxExcl.name).toBe('segmentedScanExclusiveMaxF3264')
		expect(scanMaxExcl.variants).toHaveLength(2)
		expect(scanMaxExcl.source).toContain('values: array<f32, 64>,')
		expect(scanMaxExcl.source).toContain('heads: array<u32, 64>,')
		expect(scanMaxExcl.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(scanMaxExcl.source).toContain('select(prev, -3.4028234663852886e38, segHead)')
		expect(scanMaxExcl.variants[0]?.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(scanMaxExcl.variants[0]?.source).toContain('let activeSg = min(sgSize, 64u);')
		expect(scanMaxExcl.variants[1]?.source).toContain('bitcast<f32>(0xff800000u | (local & 0u))')
		expect(scanMinIncl.name).toBe('segmentedScanInclusiveMinF32128')
		expect(scanMinIncl.variants).toHaveLength(2)
		expect(scanMinIncl.variants[0]?.source).toContain('bitcast<f32>(0x7f800000u | (local & 0u))')
		expect(scanMinIncl.variants[1]?.source).toContain('bitcast<f32>(0x7f800000u | (local & 0u))')
		expect(scanXor.name).toBe('segmentedScanExclusiveXorU3264')
		expect(scanXor.variants).toHaveLength(2)

		const redF32Exact = createWGSLSegmentedReduce({
			workgroup: 256,
			operation: 'sum',
			element: 'f32',
		})
		const redVec4Exact = createWGSLSegmentedReduce({
			workgroup: 64,
			operation: 'mul',
			element: 'vec4f',
		})
		const redVec2Reordered = createWGSLSegmentedReduce({
			workgroup: 128,
			operation: 'sum',
			element: 'vec2f',
			reordered: true,
		})
		const redVec4Max = createWGSLSegmentedReduce({
			workgroup: 64,
			operation: 'max',
			element: 'vec4f',
		})
		const redU32And = createWGSLSegmentedReduce({
			workgroup: 64,
			operation: 'and',
			element: 'u32',
		})
		expect(redF32Exact.name).toBe('segmentedReduceSumF32256')
		expect(redF32Exact.variants).toHaveLength(0)
		expect(redVec4Exact.name).toBe('segmentedReduceMulVEC4F64')
		expect(redVec4Exact.variants).toHaveLength(0)
		expect(redVec2Reordered.name).toBe('segmentedReduceSumVEC2F128')
		expect(redVec2Reordered.variants).toHaveLength(2)
		expect(redVec4Max.name).toBe('segmentedReduceMaxVEC4F64')
		expect(redVec4Max.variants).toHaveLength(2)
		expect(redVec4Max.source).toContain(
			'struct SegmentedReduceMaxVEC4F64Result {\n\tvalue: vec4f,\n\tvalid: bool,\n}',
		)
		expect(redVec4Max.source).not.toContain('3.4028234663852886e38')
		expect(redVec4Max.variants[0]?.source).not.toContain('3.4028234663852886e38')
		expect(redVec4Max.variants[1]?.source).not.toContain('3.4028234663852886e38')
		expect(redU32And.name).toBe('segmentedReduceAndU3264')
		expect(redU32And.variants).toHaveLength(2)
		expect(redU32And.source).not.toContain('0xffffffffu')
	})

	it('builds frozen radix-rank and permute fragments with count field, WLMS activeSg masking, and 0-barrier shuffle', () => {
		const radix = createWGSLRadixRank({ workgroup: 256 })
		expect(radix.name).toBe('radixRank256')
		expect(radix.workgroup).toBe(256)
		expect(Object.isFrozen(radix)).toBe(true)
		expect(radix.uses).toStrictEqual([])
		expect(radix.source).toContain(
			'struct RadixRank256Result {\n\toffset: u32,\n\trank: u32,\n\tcount: u32,\n}',
		)
		expect(radix.source).not.toContain('bin: u32')
		expect(radix.source).toContain(
			'fn radixRank256(invocation: Invocation, dispatch: Dispatch, digit: u32) -> RadixRank256Result {',
		)
		expect(radix.source).toContain('let d = digit & 15u;')
		expect(radix.source).not.toContain('atomic')
		expect(radix.variants).toHaveLength(1)
		expect(radix.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(radix.variants[0]?.languages).toStrictEqual(['subgroup_id'])
		expect(radix.variants[0]?.linear).toBe(true)
		expect(radix.variants[0]?.source).toContain('let activeSg = min(sgSize, 256u);')
		expect(radix.variants[0]?.source).toContain('let peers = m0 & m1 & m2 & m3 & activeMask;')
		expect(radix.variants[0]?.source).toContain(
			'let peers = m0 & m1 & m2 & m3 & vec4u(a0, a1, a2, a3);',
		)
		expect(radix.variants[0]?.source).toContain(
			'struct RadixRank256Result {\n\toffset: u32,\n\trank: u32,\n\tcount: u32,\n}',
		)

		const permF32 = createWGSLPermute({ workgroup: 128, element: 'f32' })
		const permVec2 = createWGSLPermute({ workgroup: 64, element: 'vec2f' })
		const permVec4 = createWGSLPermute({ workgroup: 256, element: 'vec4f' })
		expect(permF32.name).toBe('permuteF32128')
		expect(permF32.workgroup).toBe(128)
		expect(permF32.source).toContain('var<workgroup> permuteF32128Shared: array<f32, 128>;')
		expect(permF32.source).toContain(
			'fn permuteF32128(invocation: Invocation, dispatch: Dispatch, value: f32, index: u32) -> f32 {',
		)
		expect(permF32.source).toContain('min(index, 127u)')
		expect(permF32.variants).toHaveLength(1)
		expect(permF32.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(permF32.variants[0]?.languages).toBeUndefined()
		expect(permF32.variants[0]?.linear).toBe(true)
		expect(permF32.variants[0]?.source).toContain('if (dispatch.subgroup_size >= 128u) {')
		expect(permF32.variants[0]?.source).toContain('return subgroupShuffle(value, clamped);')
		expect(permVec2.name).toBe('permuteVEC2F64')
		expect(permVec4.name).toBe('permuteVEC4F256')
	})

	it('enforces I1, I3, I4, I5, zero fma(), single Shared variable, and zero WGSL_RESERVED_WORDS collisions across all Tier 2 factories', () => {
		const fragments: readonly WGSLFragment[] = [
			createWGSLSort({ workgroup: 256, width: 64, order: 'ascending', element: 'f32' }),
			createWGSLSort({ workgroup: 64, width: 16, order: 'descending', element: 'i32' }),
			createWGSLPairSort({ workgroup: 256, width: 64, order: 'descending', element: 'f32' }),
			createWGSLPairSort({ workgroup: 128, width: 32, order: 'ascending', element: 'u32' }),
			...WGSL_WORKGROUPS.map((workgroup) => createWGSLCompact({ workgroup })),
			...WGSL_WORKGROUPS.map((workgroup) => createWGSLPartition({ workgroup })),
			...WGSL_HISTOGRAM_SIZES.map((bins) => createWGSLHistogram({ workgroup: 64, bins })),
			...WGSL_REDUCE_OPERATIONS.map((operation) =>
				createWGSLSegmentedScan({
					workgroup: 64,
					operation,
					element: 'u32',
					exclusive: true,
				}),
			),
			createWGSLSegmentedScan({ workgroup: 256, operation: 'sum', element: 'f32' }),
			createWGSLSegmentedScan({
				workgroup: 256,
				operation: 'sum',
				element: 'f32',
				reordered: true,
			}),
			createWGSLSegmentedScan({
				workgroup: 256,
				operation: 'max',
				element: 'f32',
				exclusive: true,
			}),
			createWGSLSegmentedScan({
				workgroup: 256,
				operation: 'min',
				element: 'f32',
				exclusive: false,
			}),
			...WGSL_REDUCE_OPERATIONS.map((operation) =>
				createWGSLSegmentedReduce({ workgroup: 64, operation, element: 'i32' }),
			),
			createWGSLSegmentedReduce({
				workgroup: 256,
				operation: 'sum',
				element: 'vec4f',
				reordered: true,
			}),
			createWGSLSegmentedReduce({ workgroup: 64, operation: 'max', element: 'vec2f' }),
			...WGSL_WORKGROUPS.map((workgroup) => createWGSLRadixRank({ workgroup })),
			...WGSL_REDUCE_ELEMENTS.map((element) => createWGSLPermute({ workgroup: 64, element })),
			...([2, 4, 8] as const).flatMap((width) => [
				createWGSLReduce({
					workgroup: 64,
					width,
					operation: 'sum',
					element: 'f32',
					reordered: false,
				}),
				createWGSLReduce({
					workgroup: 64,
					width,
					operation: 'sum',
					element: 'f32',
					reordered: true,
				}),
				createWGSLMonoidReduce({ workgroup: 64, width, monoid: 'affine' }),
				createWGSLSort({ workgroup: 64, width, order: 'ascending', element: 'f32' }),
				createWGSLPairSort({ workgroup: 64, width, order: 'descending', element: 'f32' }),
			]),
			...WGSL_MONOIDS.flatMap((monoid) => [
				createWGSLMonoidScan({ workgroup: 64, monoid }),
				createWGSLMonoidScan({ workgroup: 64, monoid, exclusive: true, reverse: true }),
				createWGSLMonoidScan({
					workgroup: 64,
					monoid,
					exclusive: false,
					reverse: true,
					reordered: true,
				}),
			]),
			...([2, 4, 8, 64] as const).flatMap((width) => [
				createWGSLHadamard({ workgroup: 64, width, normalized: true }),
				createWGSLHadamard({ workgroup: 64, width, normalized: false }),
				createWGSLFourier({ workgroup: 64, width, inverse: false, normalized: true }),
				createWGSLFourier({ workgroup: 64, width, inverse: true, normalized: false }),
			]),
			createWGSLPolar({ tile: 8, stages: 7 }),
			createWGSLPolar({ tile: 16, stages: 5 }),
		]
		const reserved = new Set(WGSL_RESERVED_WORDS)
		const bannedMembers = new Set(['data', 'info', 'item', 'items', 'obj', 'kind', 'type'])
		for (const fragment of fragments) {
			for (const variant of fragment.variants) {
				const needsSubgroups =
					variant.languages?.includes('subgroup_id') === true || variant.subgroup !== undefined
				expect(!needsSubgroups || variant.extensions?.includes('subgroups') === true).toBe(true)
			}
			const bodies = [fragment.source, ...fragment.variants.map((variant) => variant.source)]
			for (const body of bodies) {
				expect(body).not.toContain('fma(')
				const sharedMatches = body.match(/var<workgroup>\s+[A-Za-z0-9_]+/gu) ?? []
				expect(sharedMatches.length).toBeLessThanOrEqual(1)
				expect(sharedMatches[0] ?? `var<workgroup> ${fragment.name}Shared`).toBe(
					`var<workgroup> ${fragment.name}Shared`,
				)
				for (const structMatch of body.matchAll(/struct\s+([A-Za-z0-9_]+)\s*\{([^}]+)\}/gu)) {
					const structName = requireValue(structMatch[1])
					const structBody = requireValue(structMatch[2])
					expect(reserved.has(structName)).toBe(false)
					for (const fieldMatch of structBody.matchAll(/^\s*([A-Za-z0-9_]+)\s*:/gmu)) {
						const field = requireValue(fieldMatch[1])
						expect(reserved.has(field)).toBe(false)
						expect(bannedMembers.has(field)).toBe(false)
						expect(field.endsWith('ing')).toBe(false)
						expect(/^[a-z]+$/u.test(field)).toBe(true)
					}
				}
				for (const declMatch of body.matchAll(/\b(?:fn|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\b/gu)) {
					const ident = requireValue(declMatch[1])
					expect(reserved.has(ident), `${fragment.name}:${ident}`).toBe(false)
				}
				for (const fnMatch of body.matchAll(/fn\s+[A-Za-z0-9_]+\(([^)]*)\)/gu)) {
					const params = requireValue(fnMatch[1])
					for (const paramMatch of params.matchAll(/([A-Za-z_][A-Za-z0-9_]*)\s*:/gu)) {
						const param = requireValue(paramMatch[1])
						expect(reserved.has(param), `${fragment.name}:${param}`).toBe(false)
					}
				}
			}
		}
	})

	it('renders Tier 2 collectives cleanly across 1D subgroup, 2D remapped, and base fallback capabilities', () => {
		const shape = createWGSLStruct('Shape', { count: 'u32' })
		const compact = createWGSLCompact({ workgroup: 64 })
		const radix = createWGSLRadixRank({ workgroup: 64 })
		const prog1D = createWGSLProgram({
			name: 'tier2Linear',
			entry: { name: 'main', size: [64, 1, 1], source: '' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: shape },
			uses: [compact, radix],
		})
		const prog2D = createWGSLProgram({
			name: 'tier2Grid',
			entry: { name: 'main', size: [8, 8, 1], source: '' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: shape },
			uses: [compact, radix],
		})
		const caps = {
			extensions: { subgroups: true },
			languages: { subgroup_id: true },
		} as const
		const rendered1D = renderWGSLProgram(prog1D, caps)
		expect(rendered1D).toContain('requires subgroup_id;')
		expect(rendered1D).toContain('enable subgroups;')
		expect(rendered1D).toContain('subgroupBallot(keep)')
		expect(rendered1D).toContain('let peers = m0 & m1 & m2 & m3 & activeMask;')
		const rendered2D = renderWGSLProgram(prog2D, caps)
		expect(rendered2D).toContain('requires subgroup_id;')
		expect(rendered2D).toContain('let sgKeep = compact64Shared.flags[lin] != 0u;')
		expect(rendered2D).not.toContain('subgroupBallot(keep)')
		expect(rendered2D).not.toContain('let peers = m0 & m1 & m2 & m3 & activeMask;')
		expect(rendered2D).toContain('let tileBase = tile << 4u;')
	})

	it('refuses invalid Tier 2 options, width > workgroup, invalid bins, float bitwise ops, reserved names, and -0 with ARGUMENT', () => {
		expect(() =>
			createWGSLSort({ workgroup: 64, width: 128, order: 'ascending', element: 'f32' }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 64, width: 128 } }))
		expect(() =>
			createWGSLPairSort({ workgroup: 64, width: 128, order: 'descending', element: 'f32' }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 64, width: 128 } }))
		expect(() =>
			createWGSLPairSort({ workgroup: 128, width: 256, order: 'ascending', element: 'u32' }),
		).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 128, width: 256 } }),
		)

		for (const badWidth of [0, -0, 12, 48, 512, Number.NaN]) {
			expect(() =>
				Reflect.apply(createWGSLSort, undefined, [
					{ workgroup: 64, width: badWidth, order: 'ascending', element: 'u32' },
				]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLPairSort, undefined, [
					{ workgroup: 64, width: badWidth, order: 'descending', element: 'f32' },
				]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}

		for (const badBins of [0, -0, 8, 24, 512, Number.NaN]) {
			expect(() =>
				Reflect.apply(createWGSLHistogram, undefined, [{ workgroup: 64, bins: badBins }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}

		for (const badWorkgroup of [0, -0, 32, 512, Number.NaN]) {
			expect(() =>
				Reflect.apply(createWGSLCompact, undefined, [{ workgroup: badWorkgroup }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLPartition, undefined, [{ workgroup: badWorkgroup }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLHistogram, undefined, [{ workgroup: badWorkgroup, bins: 16 }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLSegmentedScan, undefined, [
					{ workgroup: badWorkgroup, element: 'u32' },
				]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLSegmentedReduce, undefined, [
					{ workgroup: badWorkgroup, operation: 'sum', element: 'u32' },
				]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLRadixRank, undefined, [{ workgroup: badWorkgroup }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
			expect(() =>
				Reflect.apply(createWGSLPermute, undefined, [{ workgroup: badWorkgroup, element: 'f32' }]),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}

		for (const op of ['and', 'or', 'xor'] as const) {
			expect(() =>
				createWGSLSegmentedScan({ workgroup: 64, operation: op, element: 'f32' }),
			).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { operation: op, element: 'f32' } }),
			)
			for (const el of ['f32', 'vec2f', 'vec4f'] as const) {
				expect(() =>
					createWGSLSegmentedReduce({ workgroup: 64, operation: op, element: el }),
				).toThrow(
					expect.objectContaining({ code: 'ARGUMENT', context: { operation: op, element: el } }),
				)
			}
		}

		for (const badName of [
			'',
			'1bad',
			'active',
			'partition',
			'target',
			'filter',
			'pass',
			'shared',
			'final',
			'read',
			'write',
			'meta',
		]) {
			expect(() => createWGSLCompact({ name: badName, workgroup: 64 })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() => createWGSLPartition({ name: badName, workgroup: 64 })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() => createWGSLHistogram({ name: badName, workgroup: 64, bins: 16 })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() =>
				createWGSLSegmentedScan({ name: badName, workgroup: 64, element: 'u32' }),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() =>
				createWGSLSegmentedReduce({
					name: badName,
					workgroup: 64,
					operation: 'sum',
					element: 'u32',
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }))
			expect(() => createWGSLRadixRank({ name: badName, workgroup: 64 })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
			expect(() => createWGSLPermute({ name: badName, workgroup: 64, element: 'f32' })).toThrow(
				expect.objectContaining({ code: 'ARGUMENT', context: { name: badName } }),
			)
		}

		const shape = createWGSLStruct('Shape', { rows: 'u32' })
		for (const overrides of [
			{ A: { element: 'u32', value: -0 } },
			{ A: { element: 'i32', value: -0 } },
			{ A: { element: 'u32', value: 1, id: -0 } },
		] as const) {
			expect(() =>
				createWGSLProgram({
					name: 'negZeroOverride',
					entry: ENTRY,
					slots: SLOTS,
					uniform: { name: 'shape', struct: shape },
					overrides,
				}),
			).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		}
		expect(() => createWGSLFragment({ name: 'negZeroWg', source: '', workgroup: -0 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)

		expect(WGSL_REDUCE_WIDTHS).toContain(64)
		expect(WGSL_SCALARS).toContain('f32')
	})
})

describe('Tier 2 multi-subgroup collective simulation', () => {
	it.for(SIM_GRID)(
		'simulates compact and partition ballot masks, single-subgroup, and serial spines at workgroup $workgroup and subgroup_size $sgSize',
		({ workgroup, sgSize }) => {
			const compact = createWGSLCompact({ workgroup })
			const partition = createWGSLPartition({ workgroup })
			const numSg = Math.ceil(workgroup / sgSize)
			const patterns: ReadonlyArray<readonly boolean[]> = [
				Array.from(
					{ length: workgroup },
					(_, index) => (index * 7 + 3) % 5 === 0 || index === 0 || index === workgroup - 1,
				),
				Array.from({ length: workgroup }, () => false),
				Array.from({ length: workgroup }, () => true),
				Array.from({ length: workgroup }, (_, index) => index === workgroup - 1),
			]
			const perm2D = Array.from(
				{ length: workgroup },
				(_, lin) => ((lin & ~3) | ((lin & 1) << 1) | ((lin & 2) >> 1)) ^ (workgroup > 64 ? 4 : 0),
			)

			const cases = [
				{
					kind: 'compact' as const,
					remapped: false,
					source: requireValue(compact.variants[0]).source,
				},
				{
					kind: 'compact' as const,
					remapped: true,
					source: requireValue(compact.variants[1]).source,
				},
				{
					kind: 'partition' as const,
					remapped: false,
					source: requireValue(partition.variants[0]).source,
				},
				{
					kind: 'partition' as const,
					remapped: true,
					source: requireValue(partition.variants[1]).source,
				},
			]

			for (const entry of cases) {
				const activeBoundMatch = /let activeSg = min\(sgSize, (\d+)u\);/u.exec(entry.source)
				const activeMaskMatch =
					/let activeMask = 0xffffffffu >> \(\((\d+)u - activeSg\) & (\d+)u\);/u.exec(entry.source)
				const vec4Clauses = Array.from(entry.source.matchAll(SIM_VEC4_MASK_PATTERN)).map(
					(match) => ({
						group: requireValue(match[1]),
						slot: Number(requireValue(match[2])),
						shiftBase: Number(requireValue(match[3])),
						subOffset: match[5] === undefined ? 0 : Number(match[5]),
						shiftMask: Number(requireValue(match[6])),
						cmpOp: requireValue(match[8]),
						cmpOffset: Number(requireValue(match[9])),
					}),
				)
				expect(activeBoundMatch).not.toBeNull()
				expect(activeMaskMatch).not.toBeNull()
				expect(vec4Clauses).toHaveLength(8)

				const activeBound = Number(requireValue(activeBoundMatch?.[1]))
				const activeSg = Math.min(sgSize, activeBound)
				const maskShiftBase = Number(requireValue(activeMaskMatch?.[1]))
				const maskShiftMod = Number(requireValue(activeMaskMatch?.[2]))
				const activeClauses = vec4Clauses.filter((clause) => clause.group === 'a')
				const lowerClauses = vec4Clauses.filter((clause) => clause.group === 'l')
				expect(activeClauses).toHaveLength(4)
				expect(lowerClauses).toHaveLength(4)

				for (const keeps of patterns) {
					const expectedRanks: number[] = []
					const expectedTotal = keeps.reduce((acc, keep) => {
						expectedRanks.push(acc)
						return acc + (keep ? 1 : 0)
					}, 0)
					const expectedOffsets =
						entry.kind === 'compact'
							? expectedRanks
							: expectedRanks.map((rank, local) =>
									keeps[local] === true ? rank : expectedTotal + (local - rank),
								)

					const flags = new Uint32Array(workgroup)
					for (let lin = 0; lin < workgroup; lin += 1) {
						const local = entry.remapped ? requireValue(perm2D[lin]) : lin
						flags[local] = keeps[local] === true ? 1 : 0
					}
					const sgCounts = new Uint32Array(numSg)
					const sgRanks = new Uint32Array(workgroup)
					for (let sg = 0; sg < numSg; sg += 1) {
						// Plant 1-bits in every inactive lane >= activeSg (including lanes 64..127 when W=64, sgSize=128).
						const ballot = new Uint32Array(4)
						for (let bit = 0; bit < 128; bit += 1) {
							const bitOn = bit < activeSg ? flags[sg * sgSize + bit] !== 0 : true
							ballot[bit >> 5] = ((ballot[bit >> 5] ?? 0) | (bitOn ? 1 << (bit & 31) : 0)) >>> 0
						}
						for (let lane = 0; lane < activeSg; lane += 1) {
							const activeMask32 =
								(0xffffffff >>> ((maskShiftBase - activeSg) & maskShiftMod)) >>> 0
							const lowerMask32 = ((1 << lane) - 1) >>> 0
							const masked32 = ((ballot[0] ?? 0) & activeMask32) >>> 0
							const maskedWords = activeClauses.map((clause) => {
								const activeCond =
									clause.cmpOp === '>' ? activeSg > clause.cmpOffset : activeSg >= clause.cmpOffset
								const activeDiff = (activeSg - clause.subOffset) >>> 0
								const activeWord = activeCond
									? (0xffffffff >>>
											((clause.shiftBase - Math.min(activeDiff, 32)) & clause.shiftMask)) >>>
										0
									: 0
								return ((ballot[clause.slot] ?? 0) & activeWord) >>> 0
							})
							const lowerMaskedWords = lowerClauses.map((clause, idx) => {
								const lowerCond =
									clause.cmpOp === '>' ? lane > clause.cmpOffset : lane >= clause.cmpOffset
								const lowerDiff = (lane - clause.subOffset) >>> 0
								const lowerWord = lowerCond
									? (0xffffffff >>>
											((clause.shiftBase - Math.min(lowerDiff, 32)) & clause.shiftMask)) >>>
										0
									: 0
								return ((maskedWords[idx] ?? 0) & lowerWord) >>> 0
							})
							const countWords = sgSize <= 32 ? [masked32] : maskedWords
							const rankWords = sgSize <= 32 ? [(masked32 & lowerMask32) >>> 0] : lowerMaskedWords
							const sgCount = countWords.reduce((acc, word) => {
								const x1 = word - ((word >>> 1) & 0x55555555)
								const x2 = (x1 & 0x33333333) + ((x1 >>> 2) & 0x33333333)
								return acc + (Math.imul((x2 + (x2 >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24)
							}, 0)
							const sgRank = rankWords.reduce((acc, word) => {
								const x1 = word - ((word >>> 1) & 0x55555555)
								const x2 = (x1 & 0x33333333) + ((x1 >>> 2) & 0x33333333)
								return acc + (Math.imul((x2 + (x2 >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24)
							}, 0)
							sgCounts[sg] = lane === 0 ? sgCount : (sgCounts[sg] ?? 0)
							sgRanks[sg * sgSize + lane] = sgRank
						}
					}

					const spine = new Uint32Array(numSg)
					const totalByBranch =
						numSg === 1
							? (sgCounts[0] ?? 0)
							: numSg <= sgSize
								? Array.from({ length: numSg }, (_, idx) => sgCounts[idx] ?? 0).reduce(
										(acc, val, idx) => {
											spine[idx] = acc
											return acc + val
										},
										0,
									)
								: Array.from({ length: numSg }, (_, idx) => sgCounts[idx] ?? 0).reduce(
										(acc, val, idx) => {
											spine[idx] = acc
											return acc + val
										},
										0,
									)

					const linearRanks = new Uint32Array(workgroup)
					for (let lin = 0; lin < workgroup; lin += 1) {
						const sg = Math.floor(lin / sgSize)
						linearRanks[lin] =
							numSg === 1 ? (sgRanks[lin] ?? 0) : (spine[sg] ?? 0) + (sgRanks[lin] ?? 0)
					}
					for (let lin = 0; lin < workgroup; lin += 1) {
						flags[lin] = entry.remapped ? (linearRanks[lin] ?? 0) : (flags[lin] ?? 0)
					}
					const actualOffsets = Array.from({ length: workgroup }, (_, lin) => {
						const local = entry.remapped ? requireValue(perm2D[lin]) : lin
						const rank = entry.remapped ? (flags[local] ?? 0) : (linearRanks[local] ?? 0)
						return {
							local,
							offset:
								entry.kind === 'compact'
									? rank
									: keeps[local] === true
										? rank
										: totalByBranch + (local - rank),
						}
					})
					const orderedOffsets = new Array<number>(workgroup)
					for (const slot of actualOffsets) {
						orderedOffsets[slot.local] = slot.offset
					}
					expect(totalByBranch).toBe(expectedTotal)
					expect(orderedOffsets).toStrictEqual(expectedOffsets)
				}
			}
		},
	)

	it.for(SIM_GRID)(
		'simulates radix-rank WLMS ballots and serial vs subgroup bin scans at workgroup $workgroup and subgroup_size $sgSize',
		({ workgroup, sgSize }) => {
			const radix = createWGSLRadixRank({ workgroup })
			const source = requireValue(radix.variants[0]).source
			const activeBoundMatch = /let activeSg = min\(sgSize, (\d+)u\);/u.exec(source)
			const activeMaskMatch =
				/let activeMask = 0xffffffffu >> \(\((\d+)u - activeSg\) & (\d+)u\);/u.exec(source)
			const binScanMatch = /if \(sgSize (>=|>) (\d+)u\) \{/u.exec(source)
			const vec4Clauses = Array.from(source.matchAll(SIM_VEC4_MASK_PATTERN)).map((match) => ({
				group: requireValue(match[1]),
				slot: Number(requireValue(match[2])),
				shiftBase: Number(requireValue(match[3])),
				subOffset: match[5] === undefined ? 0 : Number(match[5]),
				shiftMask: Number(requireValue(match[6])),
				cmpOp: requireValue(match[8]),
				cmpOffset: Number(requireValue(match[9])),
			}))
			expect(activeBoundMatch).not.toBeNull()
			expect(activeMaskMatch).not.toBeNull()
			expect(binScanMatch).not.toBeNull()
			expect(vec4Clauses).toHaveLength(8)

			const activeSg = Math.min(sgSize, Number(requireValue(activeBoundMatch?.[1])))
			const numSg = Math.ceil(workgroup / sgSize)
			const maskShiftBase = Number(requireValue(activeMaskMatch?.[1]))
			const maskShiftMod = Number(requireValue(activeMaskMatch?.[2]))
			const binScanOp = requireValue(binScanMatch?.[1])
			const binScanThreshold = Number(requireValue(binScanMatch?.[2]))
			const useSubgroupBinScan =
				binScanOp === '>=' ? sgSize >= binScanThreshold : sgSize > binScanThreshold
			expect(useSubgroupBinScan).toBe(sgSize >= 16)

			const activeClauses = vec4Clauses.filter((clause) => clause.group === 'a')
			const lowerClauses = vec4Clauses.filter((clause) => clause.group === 'l')
			const distributions: ReadonlyArray<readonly number[]> = [
				Array.from({ length: workgroup }, (_, i) => ((i * 37 + 11) ^ (i >> 2)) & 15),
				Array.from({ length: workgroup }, () => 0),
				Array.from({ length: workgroup }, () => 15),
				Array.from({ length: workgroup }, (_, i) => (i + 32) & 15),
			]

			for (const digits of distributions) {
				const refTotals = new Uint32Array(16)
				const refRanks = Array.from({ length: workgroup }, (_, i) => {
					const digit = requireValue(digits[i])
					const rank = refTotals[digit] ?? 0
					refTotals[digit] = rank + 1
					return rank
				})
				const refBases = new Uint32Array(16)
				for (let bin = 1; bin < 16; bin += 1) {
					refBases[bin] = (refBases[bin - 1] ?? 0) + (refTotals[bin - 1] ?? 0)
				}
				const expected = Array.from({ length: workgroup }, (_, i) => {
					const digit = requireValue(digits[i])
					const rank = requireValue(refRanks[i])
					return {
						offset: (refBases[digit] ?? 0) + rank,
						rank,
						count: refTotals[i & 15] ?? 0,
					}
				})

				const sgTable = new Uint32Array(numSg * 16)
				const peerRanks = new Uint32Array(workgroup)
				for (let sg = 0; sg < numSg; sg += 1) {
					// Plant 1-bits in every inactive lane >= activeSg across all 4 bit-plane ballots.
					const ballots = [0, 1, 2, 3].map((plane) => {
						const words = new Uint32Array(4)
						for (let bit = 0; bit < 128; bit += 1) {
							const bitOn =
								bit < activeSg ? ((digits[sg * sgSize + bit] ?? 0) & (1 << plane)) !== 0 : true
							words[bit >> 5] = ((words[bit >> 5] ?? 0) | (bitOn ? 1 << (bit & 31) : 0)) >>> 0
						}
						return words
					})
					for (let lane = 0; lane < activeSg; lane += 1) {
						const digit = requireValue(digits[sg * sgSize + lane])
						const activeMask32 = (0xffffffff >>> ((maskShiftBase - activeSg) & maskShiftMod)) >>> 0
						const lowerMask32 = ((1 << lane) - 1) >>> 0
						const peers32 =
							ballots.reduce((acc, words, plane) => {
								const raw = words[0] ?? 0
								const planeMask = (digit & (1 << plane)) !== 0 ? raw : ~raw >>> 0
								return (acc & planeMask) >>> 0
							}, activeMask32) >>> 0
						const peerWords = activeClauses.map((clause) => {
							const activeCond =
								clause.cmpOp === '>' ? activeSg > clause.cmpOffset : activeSg >= clause.cmpOffset
							const activeDiff = (activeSg - clause.subOffset) >>> 0
							const activeWord = activeCond
								? (0xffffffff >>>
										((clause.shiftBase - Math.min(activeDiff, 32)) & clause.shiftMask)) >>>
									0
								: 0
							return (
								ballots.reduce((acc, words, plane) => {
									const raw = words[clause.slot] ?? 0
									const planeMask = (digit & (1 << plane)) !== 0 ? raw : ~raw >>> 0
									return (acc & planeMask) >>> 0
								}, activeWord) >>> 0
							)
						})
						const lowerPeerWords = lowerClauses.map((clause, idx) => {
							const lowerCond =
								clause.cmpOp === '>' ? lane > clause.cmpOffset : lane >= clause.cmpOffset
							const lowerDiff = (lane - clause.subOffset) >>> 0
							const lowerWord = lowerCond
								? (0xffffffff >>>
										((clause.shiftBase - Math.min(lowerDiff, 32)) & clause.shiftMask)) >>>
									0
								: 0
							return ((peerWords[idx] ?? 0) & lowerWord) >>> 0
						})
						const countWords = sgSize <= 32 ? [peers32] : peerWords
						const rankWords = sgSize <= 32 ? [(peers32 & lowerMask32) >>> 0] : lowerPeerWords
						const peerCount = countWords.reduce((acc, word) => {
							const x1 = word - ((word >>> 1) & 0x55555555)
							const x2 = (x1 & 0x33333333) + ((x1 >>> 2) & 0x33333333)
							return acc + (Math.imul((x2 + (x2 >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24)
						}, 0)
						const peerRank = rankWords.reduce((acc, word) => {
							const x1 = word - ((word >>> 1) & 0x55555555)
							const x2 = (x1 & 0x33333333) + ((x1 >>> 2) & 0x33333333)
							return acc + (Math.imul((x2 + (x2 >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24)
						}, 0)
						peerRanks[sg * sgSize + lane] = peerRank
						sgTable[sg * 16 + digit] = peerRank === 0 ? peerCount : (sgTable[sg * 16 + digit] ?? 0)
					}
				}

				const totals = new Uint32Array(16)
				for (let bin = 0; bin < 16; bin += 1) {
					let carry = 0
					for (let sg = 0; sg < numSg; sg += 1) {
						const idx = sg * 16 + bin
						const count = sgTable[idx] ?? 0
						sgTable[idx] = carry
						carry += count
					}
					totals[bin] = carry
				}
				const bases = new Uint32Array(16)
				Array.from({ length: 16 }, (_, bin) => totals[bin] ?? 0).reduce((acc, val, bin) => {
					bases[bin] = useSubgroupBinScan ? acc : 0
					return acc + val
				}, 0)

				const actual = Array.from({ length: workgroup }, (_, local) => {
					const sg = Math.floor(local / sgSize)
					const digit = requireValue(digits[local])
					const rank = (sgTable[sg * 16 + digit] ?? 0) + (peerRanks[local] ?? 0)
					const count = totals[local & 15] ?? 0
					let serialBase = 0
					for (let bin = 0; bin < digit; bin += 1) {
						serialBase += totals[bin] ?? 0
					}
					const binBase = useSubgroupBinScan ? (bases[digit] ?? 0) : serialBase
					return { offset: binBase + rank, rank, count }
				})
				expect(actual).toStrictEqual(expected)
			}
		},
	)

	it.for(SIM_GRID)(
		'simulates permute shuffle vs shared-memory gather branches at workgroup $workgroup and subgroup_size $sgSize',
		({ workgroup, sgSize }) => {
			for (const element of ['u32', 'f32', 'vec4f'] as const) {
				const permute = createWGSLPermute({ workgroup, element })
				const source = requireValue(permute.variants[0]).source
				const clampMatch = /let clamped = min\(index, (\d+)u\);/u.exec(source)
				const shuffleMatch = /if \(dispatch\.subgroup_size (>=|>) (\d+)u\) \{/u.exec(source)
				expect(clampMatch).not.toBeNull()
				expect(shuffleMatch).not.toBeNull()

				const clampMax = Number(requireValue(clampMatch?.[1]))
				const shuffleOp = requireValue(shuffleMatch?.[1])
				const shuffleThreshold = Number(requireValue(shuffleMatch?.[2]))
				const useShuffle =
					shuffleOp === '>=' ? sgSize >= shuffleThreshold : sgSize > shuffleThreshold
				expect(useShuffle).toBe(sgSize >= workgroup)

				const values = Array.from({ length: workgroup }, (_, i) => i * 3 + 7)
				const indexSets: ReadonlyArray<readonly number[]> = [
					Array.from({ length: workgroup }, (_, i) => workgroup - 1 - i),
					Array.from({ length: workgroup }, () => workgroup - 1),
					Array.from({ length: workgroup }, (_, i) => (i + 13) % workgroup),
					Array.from({ length: workgroup }, (_, i) =>
						i % 3 === 0 ? 0xffffffff : i % 3 === 1 ? workgroup + 5 : i,
					),
				]
				for (const indices of indexSets) {
					const expected = indices.map((idx) => requireValue(values[Math.min(idx, workgroup - 1)]))
					const shared = new Int32Array(workgroup)
					for (let local = 0; local < workgroup; local += 1) {
						shared[local] = useShuffle ? -1 : requireValue(values[local])
					}
					const actual = indices.map((idx) => {
						const clamped = Math.min(idx, clampMax)
						return useShuffle ? requireValue(values[clamped]) : (shared[clamped] ?? -1)
					})
					expect(actual).toStrictEqual(expected)
				}
			}
		},
	)

	it.for(SIM_GRID)(
		'simulates segmented-scan cross-subgroup infinity carry at workgroup $workgroup and subgroup_size $sgSize',
		({ workgroup, sgSize }) => {
			const numSg = Math.ceil(workgroup / sgSize)
			const perm2D = Array.from(
				{ length: workgroup },
				(_, lin) => ((lin & ~3) | ((lin & 1) << 1) | ((lin & 2) >> 1)) ^ (workgroup > 64 ? 4 : 0),
			)
			for (const operation of ['max', 'min'] as const) {
				const scan = createWGSLSegmentedScan({
					workgroup,
					operation,
					element: 'f32',
					exclusive: true,
				})
				const isMax = operation === 'max'
				const expectedInf = isMax ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY
				const expectedHeadId = isMax ? -3.4028234663852886e38 : 3.4028234663852886e38
				const cases = [
					{ remapped: false, source: requireValue(scan.variants[0]).source },
					{ remapped: true, source: requireValue(scan.variants[1]).source },
				]
				const vectors = [
					{
						heads: Array.from({ length: workgroup }, (_, i) => i === 0),
						values: Array.from({ length: workgroup }, () => expectedInf),
					},
					{
						heads: Array.from(
							{ length: workgroup },
							(_, i) =>
								i === 0 || i === 1 || i === 5 || i === 31 || i === 32 || i === 33 || i === 63,
						),
						values: Array.from({ length: workgroup }, (_, i) =>
							(i >= 5 && i < 31) || (i >= 33 && i < 63) ? expectedInf : i - 20,
						),
					},
				]

				for (const entry of cases) {
					const activeBoundMatch = /let activeSg = min\(sgSize, (\d+)u\);/u.exec(entry.source)
					const carryMatch = /bitcast<f32>\(0x([0-9a-f]+)u \| \(local & 0u\)\)/u.exec(entry.source)
					const headIdMatch =
						/select\(prev(?:InSg)?, (-?3\.4028234663852886e38), (?:segHead|sgSegHead)\)/u.exec(
							entry.source,
						)
					expect(activeBoundMatch).not.toBeNull()
					expect(carryMatch).not.toBeNull()
					expect(headIdMatch).not.toBeNull()

					const activeSg = Math.min(sgSize, Number(requireValue(activeBoundMatch?.[1])))
					const carryBits = Number.parseInt(requireValue(carryMatch?.[1]), 16)
					const carryView = new DataView(new ArrayBuffer(4))
					carryView.setUint32(0, carryBits, true)
					const carryIdentity = carryView.getFloat32(0, true)
					const headIdentity = Number(requireValue(headIdMatch?.[1]))
					expect(Object.is(carryIdentity, expectedInf)).toBe(true)
					expect(headIdentity).toBe(expectedHeadId)

					for (const vector of vectors) {
						const refIncl: number[] = []
						const refExcl: number[] = []
						let running = expectedInf
						for (let i = 0; i < workgroup; i += 1) {
							const isHead = vector.heads[i] === true
							const val = requireValue(vector.values[i])
							refExcl.push(isHead ? expectedHeadId : running)
							running = isHead ? val : isMax ? Math.max(running, val) : Math.min(running, val)
							refIncl.push(running)
						}

						const sharedVals = new Float32Array(workgroup)
						const sharedHeads = new Uint32Array(workgroup)
						for (let lin = 0; lin < workgroup; lin += 1) {
							const local = entry.remapped ? requireValue(perm2D[lin]) : lin
							sharedVals[local] = requireValue(vector.values[local])
							sharedHeads[local] = vector.heads[local] === true ? 1 : 0
						}

						const sgVals = new Float32Array(workgroup)
						const sgFlags = new Uint32Array(workgroup)
						for (let sg = 0; sg < numSg; sg += 1) {
							const laneVals = Array.from(
								{ length: activeSg },
								(_, l) => sharedVals[sg * sgSize + l] ?? 0,
							)
							const laneFlags = Array.from(
								{ length: activeSg },
								(_, l) => sharedHeads[sg * sgSize + l] ?? 0,
							)
							for (let delta = 1; delta < activeSg; delta <<= 1) {
								const nextVals = [...laneVals]
								const nextFlags = [...laneFlags]
								for (let l = 0; l < activeSg; l += 1) {
									const canCombine = l >= delta && (laneFlags[l] ?? 0) === 0
									const upVal = laneVals[l - delta] ?? carryIdentity
									const curVal = laneVals[l] ?? carryIdentity
									nextVals[l] = canCombine
										? isMax
											? Math.max(upVal, curVal)
											: Math.min(upVal, curVal)
										: curVal
									nextFlags[l] = canCombine ? (laneFlags[l - delta] ?? 1) : (laneFlags[l] ?? 0)
								}
								for (let l = 0; l < activeSg; l += 1) {
									laneVals[l] = nextVals[l] ?? carryIdentity
									laneFlags[l] = nextFlags[l] ?? 0
								}
							}
							for (let l = 0; l < activeSg; l += 1) {
								sgVals[sg * sgSize + l] = laneVals[l] ?? carryIdentity
								sgFlags[sg * sgSize + l] = laneFlags[l] ?? 0
							}
						}

						const spineTotals = Array.from(
							{ length: numSg },
							(_, sg) => sgVals[sg * sgSize + activeSg - 1] ?? carryIdentity,
						)
						const spineFlags = Array.from(
							{ length: numSg },
							(_, sg) => sgFlags[sg * sgSize + activeSg - 1] ?? 0,
						)
						const scannedSpine = [...spineTotals]
						for (let step = 0; step < (numSg <= 1 ? 0 : numSg <= sgSize ? 1 : 0); step += 1) {
							const sv = Array.from({ length: activeSg }, (_, l) =>
								l < numSg ? (spineTotals[l] ?? carryIdentity) : carryIdentity,
							)
							const sf = Array.from({ length: activeSg }, (_, l) =>
								l < numSg ? (spineFlags[l] ?? 1) : 1,
							)
							for (let delta = 1; delta < activeSg; delta <<= 1) {
								const nv = [...sv]
								const nf = [...sf]
								for (let l = 0; l < activeSg; l += 1) {
									const canCombine = l >= delta && (sf[l] ?? 1) === 0
									const upVal = sv[l - delta] ?? carryIdentity
									const curVal = sv[l] ?? carryIdentity
									nv[l] = canCombine
										? isMax
											? Math.max(upVal, curVal)
											: Math.min(upVal, curVal)
										: curVal
									nf[l] = canCombine ? (sf[l - delta] ?? 1) : (sf[l] ?? 1)
								}
								for (let l = 0; l < activeSg; l += 1) {
									sv[l] = nv[l] ?? carryIdentity
									sf[l] = nf[l] ?? 1
								}
							}
							for (let l = 0; l < numSg; l += 1) {
								scannedSpine[l] = sv[l] ?? carryIdentity
							}
						}
						let serialCarry = spineTotals[0] ?? carryIdentity
						for (let i = 1; i < (numSg > sgSize ? numSg : 1); i += 1) {
							const current = spineTotals[i] ?? carryIdentity
							const hasHead = (spineFlags[i] ?? 0) !== 0
							serialCarry = hasHead
								? current
								: isMax
									? Math.max(serialCarry, current)
									: Math.min(serialCarry, current)
							scannedSpine[i] = serialCarry
						}

						const incl = Array.from({ length: workgroup }, (_, lin) => {
							const sg = Math.floor(lin / sgSize)
							const val = sgVals[lin] ?? carryIdentity
							const carry = numSg > 1 && sg > 0 && (sgFlags[lin] ?? 0) === 0
							const prefix = scannedSpine[sg - 1] ?? carryIdentity
							return carry ? (isMax ? Math.max(prefix, val) : Math.min(prefix, val)) : val
						})
						const exclLin = Array.from({ length: workgroup }, (_, lin) => {
							const sg = Math.floor(lin / sgSize)
							const lane = lin % sgSize
							const prevFromSpine = sg > 0 ? (scannedSpine[sg - 1] ?? carryIdentity) : carryIdentity
							const prev = lane > 0 ? (incl[lin - 1] ?? carryIdentity) : prevFromSpine
							return (sharedHeads[lin] ?? 0) !== 0 ? headIdentity : prev
						})
						for (let lin = 0; lin < workgroup; lin += 1) {
							sharedVals[lin] = entry.remapped
								? (exclLin[lin] ?? carryIdentity)
								: (sharedVals[lin] ?? 0)
						}
						const orderedExcl = new Array<number>(workgroup)
						for (let lin = 0; lin < workgroup; lin += 1) {
							const local = entry.remapped ? requireValue(perm2D[lin]) : lin
							orderedExcl[local] = entry.remapped
								? (sharedVals[local] ?? carryIdentity)
								: (exclLin[local] ?? carryIdentity)
						}
						expect(incl.every((val, idx) => Object.is(val, refIncl[idx]))).toBe(true)
						expect(orderedExcl.every((val, idx) => Object.is(val, refExcl[idx]))).toBe(true)
					}
				}
			}
		},
	)

	it.for(SIM_GRID)(
		'simulates segmented-reduce suffix scans without synthetic identities at workgroup $workgroup and subgroup_size $sgSize',
		({ workgroup, sgSize }) => {
			const numSg = Math.ceil(workgroup / sgSize)
			const redMax = createWGSLSegmentedReduce({ workgroup, operation: 'max', element: 'f32' })
			const redSum = createWGSLSegmentedReduce({ workgroup, operation: 'sum', element: 'u32' })
			const cases = [
				{ op: 'max' as const, source: requireValue(redMax.variants[0]).source },
				{ op: 'max' as const, source: requireValue(redMax.variants[1]).source },
				{ op: 'sum' as const, source: requireValue(redSum.variants[0]).source },
				{ op: 'sum' as const, source: requireValue(redSum.variants[1]).source },
			]
			const headPatterns: ReadonlyArray<readonly boolean[]> = [
				Array.from({ length: workgroup }, (_, i) => i === 0),
				Array.from(
					{ length: workgroup },
					(_, i) => i === 0 || i === 1 || i === 5 || i === 31 || i === 32 || i === 33 || i === 63,
				),
			]

			for (const entry of cases) {
				const activeBoundMatch = /let activeSg = min\(sgSize, (\d+)u\);/u.exec(entry.source)
				expect(activeBoundMatch).not.toBeNull()
				expect(entry.source).not.toContain('3.4028234663852886e38')
				const activeSg = Math.min(sgSize, Number(requireValue(activeBoundMatch?.[1])))
				const isMax = entry.op === 'max'

				for (const heads of headPatterns) {
					const vals = Array.from({ length: workgroup }, (_, i) =>
						isMax
							? i < 31 || (i >= 33 && i < 63)
								? Number.NEGATIVE_INFINITY
								: i - 25
							: (i * 5 + 1) & 255,
					)
					const ref = Array.from({ length: workgroup }, (_, i) => {
						const isHead = heads[i] === true
						let acc = requireValue(vals[i])
						let stopped = !isHead
						for (let j = i + 1; j < workgroup; j += 1) {
							stopped = stopped || heads[j] === true
							const nextVal = requireValue(vals[j])
							acc = stopped ? acc : isMax ? Math.max(acc, nextVal) : (acc + nextVal) >>> 0
						}
						return { value: acc, valid: isHead }
					})

					const sgVals = new Array<number>(workgroup)
					const sgClosed = new Uint32Array(workgroup)
					for (let sg = 0; sg < numSg; sg += 1) {
						const laneVals = Array.from({ length: activeSg }, (_, l) =>
							requireValue(vals[sg * sgSize + l]),
						)
						const laneHeads = Array.from({ length: activeSg }, (_, l) =>
							heads[sg * sgSize + l] === true ? 1 : 0,
						)
						const laneClosed = Array.from({ length: activeSg }, (_, l) =>
							l < activeSg - 1 ? (laneHeads[l + 1] ?? 0) : 0,
						)
						for (let delta = 1; delta < activeSg; delta <<= 1) {
							const nv = [...laneVals]
							const nc = [...laneClosed]
							for (let l = 0; l < activeSg; l += 1) {
								const canCombine = l + delta < activeSg && (laneClosed[l] ?? 0) === 0
								const curVal = requireValue(laneVals[l])
								const downVal = laneVals[l + delta] ?? curVal
								nv[l] = canCombine
									? isMax
										? Math.max(curVal, downVal)
										: (curVal + downVal) >>> 0
									: curVal
								nc[l] = canCombine ? (laneClosed[l + delta] ?? 0) : (laneClosed[l] ?? 0)
							}
							for (let l = 0; l < activeSg; l += 1) {
								laneVals[l] = requireValue(nv[l])
								laneClosed[l] = nc[l] ?? 0
							}
						}
						for (let l = 0; l < activeSg; l += 1) {
							sgVals[sg * sgSize + l] = requireValue(laneVals[l])
							sgClosed[sg * sgSize + l] = laneClosed[l] ?? 0
						}
					}

					const spTotals = Array.from({ length: numSg }, (_, sg) =>
						requireValue(sgVals[sg * sgSize]),
					)
					const spFlags = Array.from(
						{ length: numSg },
						(_, sg) => ((heads[sg * sgSize] === true ? 1 : 0) << 1) | (sgClosed[sg * sgSize] ?? 0),
					)
					const scannedTotals = [...spTotals]
					for (let step = 0; step < (numSg <= 1 ? 0 : numSg <= sgSize ? 1 : 0); step += 1) {
						const sv = Array.from({ length: activeSg }, (_, l) =>
							requireValue(spTotals[l < numSg ? l : 0]),
						)
						const se = Array.from({ length: activeSg }, (_, l) => {
							const fl = spFlags[l < numSg ? l : 0] ?? 0
							const nfl = spFlags[Math.min(l + 1, numSg - 1)] ?? 0
							return l >= numSg || (fl & 1) !== 0 || l === numSg - 1 || (nfl & 2) !== 0 ? 1 : 0
						})
						for (let delta = 1; delta < activeSg; delta <<= 1) {
							const nv = [...sv]
							const ne = [...se]
							for (let l = 0; l < activeSg; l += 1) {
								const canCombine = l + delta < numSg && (se[l] ?? 1) === 0
								const curVal = requireValue(sv[l])
								const downVal = sv[l + delta] ?? curVal
								nv[l] = canCombine
									? isMax
										? Math.max(curVal, downVal)
										: (curVal + downVal) >>> 0
									: curVal
								ne[l] = canCombine ? (se[l + delta] ?? 1) : (se[l] ?? 1)
							}
							for (let l = 0; l < activeSg; l += 1) {
								sv[l] = requireValue(nv[l])
								se[l] = ne[l] ?? 1
							}
						}
						for (let l = 0; l < numSg; l += 1) {
							scannedTotals[l] = requireValue(sv[l])
						}
					}
					let serialCarry = requireValue(spTotals[numSg - 1])
					for (let k = 1; k < (numSg > sgSize ? numSg : 1); k += 1) {
						const idx = numSg - 1 - k
						const curVal = requireValue(spTotals[idx])
						const curClosed = ((spFlags[idx] ?? 0) & 1) !== 0 || ((spFlags[idx + 1] ?? 0) & 2) !== 0
						serialCarry = curClosed
							? curVal
							: isMax
								? Math.max(curVal, serialCarry)
								: (curVal + serialCarry) >>> 0
						scannedTotals[idx] = serialCarry
					}

					const actual = Array.from({ length: workgroup }, (_, i) => {
						const sg = Math.floor(i / sgSize)
						const cur = requireValue(sgVals[i])
						const stitch =
							numSg > 1 &&
							(sgClosed[i] ?? 0) === 0 &&
							sg + 1 < numSg &&
							((spFlags[sg + 1] ?? 0) & 2) === 0
						const suffix = scannedTotals[Math.min(sg + 1, numSg - 1)] ?? cur
						const combined = stitch ? (isMax ? Math.max(cur, suffix) : (cur + suffix) >>> 0) : cur
						const isHead = heads[i] === true
						return { value: isHead ? combined : requireValue(vals[i]), valid: isHead }
					})
					const exactMatch = actual.every(
						(item, idx) => item.valid === ref[idx]?.valid && Object.is(item.value, ref[idx]?.value),
					)
					expect(exactMatch).toBe(true)
				}
			}
		},
	)

	it.for(SIM_SUBGROUP_SIZES)(
		'simulates partitioned bitonic sort widths across subgroup_size $sgSize',
		(sgSize) => {
			for (const width of [32, 64] as const) {
				for (const order of ['ascending', 'descending'] as const) {
					const sort = createWGSLSort({ workgroup: 256, width, order, element: 'u32' })
					const source = requireValue(sort.variants[0]).source
					const laneMaskMatch = /let lane = local & (\d+)u;/u.exec(source)
					const fastPathMatch = /if \(sgSize (>=|>) (\d+)u\) \{/u.exec(source)
					const dirMatch = /let dir = \(lane & size\) (==|!=) 0u;/u.exec(source)
					expect(laneMaskMatch).not.toBeNull()
					expect(fastPathMatch).not.toBeNull()
					expect(dirMatch).not.toBeNull()

					const laneMask = Number(requireValue(laneMaskMatch?.[1]))
					const fastOp = requireValue(fastPathMatch?.[1])
					const fastThresh = Number(requireValue(fastPathMatch?.[2]))
					const dirOp = requireValue(dirMatch?.[1])
					const skipShared = fastOp === '>=' ? sgSize >= fastThresh : sgSize > fastThresh
					expect(skipShared).toBe(sgSize >= width)

					const input = Array.from({ length: 256 }, (_, i) => ((i * 73 + 19) ^ (i << 3)) & 1023)
					const expected = Array.from({ length: 256 / width }, (_, part) => {
						const slice = input.slice(part * width, (part + 1) * width)
						return slice.toSorted((left, right) =>
							order === 'ascending' ? left - right : right - left,
						)
					}).flat()

					const state = [...input]
					for (let size = 2; size <= width; size <<= 1) {
						for (let step = size >> 1; step > 0; step >>= 1) {
							const next = [...state]
							for (let local = 0; local < 256; local += 1) {
								const lane = local & laneMask
								const partner = local ^ step
								const dir = dirOp === '==' ? (lane & size) === 0 : (lane & size) !== 0
								const mine = requireValue(state[local])
								const theirs = requireValue(state[partner])
								const keepMin = dir === local < partner
								next[local] = keepMin ? Math.min(mine, theirs) : Math.max(mine, theirs)
							}
							for (let local = 0; local < 256; local += 1) {
								state[local] = requireValue(next[local])
							}
						}
					}
					expect(state).toStrictEqual(expected)
				}
			}
		},
	)

	it('creates narrow width<=4 pure-register subgroup variants, monoid scans, and Hadamard transforms cleanly', () => {
		expect(WGSL_REDUCE_WIDTHS).toStrictEqual([2, 4, 8, 16, 32, 64, 128, 256])
		expect(WGSL_MONOIDS).toStrictEqual(['exp', 'moments', 'compensated', 'affine', 'decay'])

		for (const width of [2, 4] as const) {
			const r0 = createWGSLReduce({ workgroup: 64, width, operation: 'sum', element: 'f32' })
			const r1 = createWGSLReduce({
				workgroup: 64,
				width,
				operation: 'sum',
				element: 'f32',
				reordered: true,
			})
			const m0 = createWGSLMonoidReduce({ workgroup: 64, width, monoid: 'affine' })
			const s0 = createWGSLSort({ workgroup: 64, width, order: 'ascending', element: 'u32' })
			const p0 = createWGSLPairSort({ workgroup: 64, width, order: 'descending', element: 'f32' })
			const h0 = createWGSLHadamard({ workgroup: 64, width })
			for (const frag of [r0, r1, m0, s0, p0, h0]) {
				const variantBody = requireValue(frag.variants[0]).source
				expect(variantBody).not.toContain('var<workgroup>')
			}
		}

		const aff = createWGSLMonoidReduce({ workgroup: 64, monoid: 'affine' })
		expect(aff.uses).toStrictEqual([WGSL_AFFINE])
		expect(aff.name).toBe('monoidReduceAffine64')

		const scanDet = createWGSLMonoidScan({
			workgroup: 64,
			monoid: 'affine',
			exclusive: true,
			reverse: true,
		})
		expect(scanDet.name).toBe('monoidScanReverseExclusiveAffine64')
		expect(scanDet.uses).toStrictEqual([WGSL_AFFINE])
		expect(scanDet.variants).toStrictEqual([])

		const scanSg = createWGSLMonoidScan({ workgroup: 64, monoid: 'exp', reordered: true })
		expect(scanSg.variants).toHaveLength(2)

		const h64 = createWGSLHadamard({ workgroup: 64, width: 16, normalized: false })
		expect(h64.name).toBe('hadamardRaw64Width16')
		expect(h64.variants).toHaveLength(1)
		expect(WGSL_ACTIVATION.uses).toHaveLength(2)

		expect(() => createWGSLHadamard({ workgroup: 64, width: 128 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT', context: { workgroup: 64, width: 128 } }),
		)
		expect(() =>
			Reflect.apply(createWGSLMonoidScan, undefined, [{ workgroup: 64, monoid: 'bad' }]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() => createWGSLMonoidScan({ workgroup: 64, monoid: 'affine', name: 'step' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})

	it('constructs Wave W2a createWGSLFourier and createWGSLPolar fragments and validates options', () => {
		for (const width of [2, 4] as const) {
			const f = createWGSLFourier({ workgroup: 64, width })
			expect(requireValue(f.variants[0]).source).not.toContain('var<workgroup>')
		}
		for (const width of WGSL_REDUCE_WIDTHS) {
			const f = createWGSLFourier({ workgroup: 256, width })
			expect(f.workgroup).toBe(256)
			expect(f.uses).toStrictEqual([WGSL_COMPLEX])
			expect(f.variants).toHaveLength(1)
		}
		const f64 = createWGSLFourier({ workgroup: 64 })
		expect(f64.name).toBe('fourier64')
		expect(f64.uses).toStrictEqual([WGSL_COMPLEX])
		expect(f64.variants).toHaveLength(1)

		const fInvRaw = createWGSLFourier({
			workgroup: 64,
			width: 16,
			inverse: true,
			normalized: false,
		})
		expect(fInvRaw.name).toBe('fourierInverseRaw64Width16')

		const p8 = createWGSLPolar({ tile: 8 })
		expect([p8.name, p8.workgroup]).toStrictEqual(['polar8', 64])
		expect(p8.uses).toStrictEqual([WGSL_POLAR])
		const p16 = createWGSLPolar({ tile: 16, stages: 5 })
		expect([p16.name, p16.workgroup]).toStrictEqual(['polar16Stages5', 256])

		const decayRed = createWGSLMonoidReduce({ workgroup: 64, monoid: 'decay' })
		expect(decayRed.name).toBe('monoidReduceDecay64')
		expect(decayRed.uses).toStrictEqual([WGSL_AFFINE])

		expect(() => createWGSLFourier({ workgroup: 64, width: 128 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLFourier({ workgroup: 64, name: 'step' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => Reflect.apply(createWGSLPolar, undefined, [{ tile: 12 }])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLPolar({ tile: 8, stages: 0 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLPolar({ tile: 8, stages: 13 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => createWGSLPolar({ tile: 8, name: 'target' })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('createWGSLButterfly', () => {
	it('builds canonical ascending butterfly fragments with default stems and single workgroup arrays', () => {
		const full = createWGSLButterfly({ workgroup: 64, operation: 'sum', element: 'f32' })
		expect([full.name, full.workgroup]).toStrictEqual(['butterflySumF3264', 64])
		expect(Object.isFrozen(full)).toBe(true)
		expect(full.uses).toStrictEqual([])
		expect(full.variants).toStrictEqual([
			expect.objectContaining({
				extensions: ['subgroups'],
				linear: true,
			}),
		])
		expect(full.source.split('var<workgroup>').length - 1).toBe(1)
		expect(full.source).toContain('var<workgroup> butterflySumF3264Shared: array<f32, 64>;')
		expect(full.source).toContain('lanes >= stride * 2u')
		expect(full.source).toContain('select(other, acc, isLower)')
		expect(full.source).toContain('select(acc, other, isLower)')
		expect(full.variants[0]?.source).toContain('select(other, acc, isLower)')
		expect(full.variants[0]?.source).toContain('select(acc, other, isLower)')

		const narrowWidth = createWGSLButterfly({
			workgroup: 64,
			width: 16,
			operation: 'sum',
			element: 'f32',
		})
		expect(narrowWidth.name).toBe('butterflySumF3264Width16')

		const vec2Width = createWGSLButterfly({
			workgroup: 64,
			width: 16,
			operation: 'sum',
			element: 'vec2f',
		})
		expect(vec2Width.name).toBe('butterflySumVEC2F64Width16')
		expect(vec2Width.source).toContain(
			'var<workgroup> butterflySumVEC2F64Width16Shared: array<vec2f, 64>;',
		)

		const named = createWGSLButterfly({
			name: 'reduceD',
			workgroup: 64,
			width: 16,
			operation: 'sum',
			element: 'f32',
		})
		expect(named.name).toBe('reduceD')
		expect(named.source).toContain('var<workgroup> reduceDShared: array<f32, 64>;')
		expect(named.source).toContain(
			'fn reduceD(invocation: Invocation, dispatch: Dispatch, value: f32, lanes: u32) -> f32 {',
		)

		const width4 = createWGSLButterfly({
			workgroup: 64,
			width: 4,
			operation: 'min',
			element: 'i32',
		})
		const width4Variant = width4.variants[0]
		expect(width4Variant?.source).not.toContain('var<workgroup>')
		expect(width4Variant?.source).toContain('subgroupShuffleXor(acc, stride)')
		expect(width4Variant?.source).toContain('lanes >= stride * 2u')
		expect(width4Variant?.source).toContain('select(other, acc, isLower)')
		expect(width4Variant?.source).toContain('select(acc, other, isLower)')

		const width8 = createWGSLButterfly({
			workgroup: 64,
			width: 8,
			operation: 'max',
			element: 'u32',
		})
		const width8Variant = width8.variants[0]
		expect(width8Variant?.source).toContain(
			'var<workgroup> butterflyMaxU3264Width8Shared: array<u32, 64>;',
		)
		expect(width8Variant?.source).toContain('let inlineLimit = min(dispatch.subgroup_size, 8u);')
	})

	it.for([
		{
			label: 'width > workgroup',
			input: { workgroup: 64, width: 128, operation: 'sum', element: 'f32' },
		},
		{ label: 'and on f32', input: { workgroup: 64, operation: 'and', element: 'f32' } },
		{ label: 'and on vec2f', input: { workgroup: 64, operation: 'and', element: 'vec2f' } },
		{ label: 'and on vec4f', input: { workgroup: 64, operation: 'and', element: 'vec4f' } },
		{ label: 'or on f32', input: { workgroup: 64, operation: 'or', element: 'f32' } },
		{ label: 'or on vec2f', input: { workgroup: 64, operation: 'or', element: 'vec2f' } },
		{ label: 'or on vec4f', input: { workgroup: 64, operation: 'or', element: 'vec4f' } },
		{ label: 'xor on f32', input: { workgroup: 64, operation: 'xor', element: 'f32' } },
		{ label: 'xor on vec2f', input: { workgroup: 64, operation: 'xor', element: 'vec2f' } },
		{ label: 'xor on vec4f', input: { workgroup: 64, operation: 'xor', element: 'vec4f' } },
		{
			label: 'invalid name',
			input: { name: '1bad', workgroup: 64, operation: 'sum', element: 'u32' },
		},
		{ label: 'empty name', input: { name: '', workgroup: 64, operation: 'sum', element: 'u32' } },
		{
			label: 'reserved name step',
			input: { name: 'step', workgroup: 64, operation: 'sum', element: 'u32' },
		},
		{
			label: 'reserved name target',
			input: { name: 'target', workgroup: 64, operation: 'sum', element: 'u32' },
		},
		{ label: 'missing operation', input: { workgroup: 64, element: 'f32' } },
		{ label: 'unknown element', input: { workgroup: 64, operation: 'sum', element: 'f16' } },
		{ label: 'null input', input: null },
		{ label: 'string input', input: 'sum' },
		{ label: 'number input', input: 42 },
	])('refuses $label with ARGUMENT', ({ input }) => {
		expect(() => Reflect.apply(createWGSLButterfly, undefined, [input])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
	})
})
