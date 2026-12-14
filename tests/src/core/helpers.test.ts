import type { WGSLFragment, WGSLProgram, WGSLRenderOptions } from '@src/core'
import {
	collectWGSLFragments,
	collectWGSLSections,
	computeWGSLAffine,
	computeWGSLDecay,
	computeWGSLErf,
	computeWGSLErfc,
	computeWGSLFourier,
	computeWGSLGelu,
	computeWGSLGeluTanh,
	computeWGSLGrid,
	computeWGSLHadamard,
	computeWGSLInverseErf,
	computeWGSLLogGamma,
	computeWGSLOffset,
	computeWGSLPhilox,
	computeWGSLPolar,
	computeWGSLNormalizationScale,
	computeWGSLSilu,
	computeWGSLSwiglu,
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	decodeWGSLDouble,
	decodeWGSLFloatOrder,
	decodeWGSLMorton2,
	decodeWGSLMorton3,
	divideWGSLComplex,
	encodeWGSLDouble,
	encodeWGSLFloatOrder,
	encodeWGSLMorton2,
	encodeWGSLMorton3,
	invertWGSLMatrix3,
	isWGSLFloatPair,
	multiplyWGSLQuaternion,
	narrowWGSLBFloat,
	narrowWGSLE4M3,
	narrowWGSLE5M2,
	narrowWGSLHalf,
	packWGSLSignedBytes,
	readWGSLUnalignedWord,
	renderWGSLFragment,
	renderWGSLMonoidShuffle,
	renderWGSLProgram,
	resolveWGSLVariant,
	rotateWGSLVector,
	sampleWGSLHalton,
	sampleWGSLPlastic2,
	sampleWGSLSobol2,
	unpackWGSLQ4KScale,
	unpackWGSLQ5Code,
	unpackWGSLQ6KQuad,
	unpackWGSLSignedBytes,
	unpackWGSLUnsignedBytes,
	WGSL_BFLOAT,
	WGSL_BYTES,
	WGSL_COMPENSATED,
	WGSL_COMPLEX,
	WGSL_COMPLEX_ALGEBRA,
	WGSL_DOUBLE,
	WGSL_DUAL,
	WGSL_EFT,
	WGSL_FLOAT,
	WGSL_FP8,
	WGSL_HALF,
	WGSL_HASH,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_MATRIX,
	WGSL_MORTON,
	WGSL_NORMALIZATION,
	WGSL_ORDER,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_POLAR_COEFFICIENTS,
	WGSL_QUANTIZED,
	WGSL_QUASI,
	WGSL_QUATERNION,
	WGSL_RANDOM,
	WGSL_SECTION_ROLES,
	WGSL_SPECIAL,
	WGSL_SUM,
	WGSL_TILE,
	WGSL_WELFORD,
	widenWGSLBFloat,
	widenWGSLE4M3,
	widenWGSLE5M2,
	widenWGSLHalf,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	computeWGSLFloats,
	computeWGSLWords,
	createWGSLCycle,
	WGSL_BFLOAT_WORDS,
	WGSL_BYTES_WORDS,
	WGSL_COMPOSED_PROGRAM,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_PROGRAM,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
	WGSL_HALF_CASES,
	WGSL_HALF_PROGRAM,
	WGSL_JOIN_PROGRAM,
	WGSL_MEGA_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_SPLIT_PROGRAM,
	WGSL_SUM_PROGRAM,
	WGSL_WIDE_PROGRAM,
} from '../../setup.js'

const HALF = createWGSLFragment({
	name: 'half',
	source: 'fn half(value: f32) -> f32 { return value * 0.5; }',
	variants: [
		{
			extensions: ['f16'],
			source: 'fn half(value: f32) -> f32 { return f32(f16(value) * 0.5h); }',
		},
	],
})
const TOTAL = createWGSLFragment({
	name: 'total',
	source: 'fn total(value: f32, invocation: Invocation) -> f32 { return value; }',
	variants: [
		{
			extensions: ['subgroups'],
			source: 'fn total(value: f32, invocation: Invocation) -> f32 { return subgroupAdd(value); }',
		},
	],
})
const SUBGROUP_ID_FRAG = createWGSLFragment({
	name: 'sgIdFrag',
	source: 'fn sgIdFrag(invocation: Invocation, dispatch: Dispatch) -> u32 { return 0u; }',
	variants: [
		{
			extensions: ['subgroups'],
			languages: ['subgroup_id'],
			linear: true,
			source:
				'fn sgIdFrag(invocation: Invocation, dispatch: Dispatch) -> u32 { return invocation.subgroup_id + dispatch.num_subgroups; }',
		},
		{
			extensions: ['subgroups'],
			languages: ['subgroup_id'],
			source:
				'fn sgIdFrag(invocation: Invocation, dispatch: Dispatch) -> u32 { return dispatch.num_subgroups; }',
		},
	],
})
const SHAPE = createWGSLStruct('Shape', { rows: 'u32', scale: 'f32' })
const SLOTS = Object.freeze({
	source: { access: 'read', element: 'f32' },
	destination: { access: 'read_write', element: 'f32' },
} as const)
const ENTRY = Object.freeze({
	name: 'main',
	size: [64, 1, 1],
	source: [
		'\tlet index = invocation.local_invocation_index;',
		'\tif (index < shape.rows) {',
		'\t\tdestination[index] = top(source[index]) * shape.scale;',
		'\t}',
	].join('\n'),
} as const)
const DIAMOND = createWGSLProgram({
	name: 'diamond',
	entry: ENTRY,
	slots: SLOTS,
	uniform: { name: 'shape', struct: SHAPE },
	uses: [WGSL_DIAMOND_TOP],
})
const VARIANTS = createWGSLProgram({
	name: 'variants',
	entry: ENTRY,
	slots: SLOTS,
	uniform: { name: 'shape', struct: SHAPE },
	uses: [HALF, TOTAL],
})
const SQUARE = createWGSLFragment({
	name: 'square',
	source: 'fn square(value: f32) -> f32 {\n\treturn value * value;\n}',
})
const SQUARES = createWGSLProgram({
	name: 'squares',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: '\tdestination[invocation.local_invocation_index] = square(shape.scale);',
	},
	slots: SLOTS,
	uniform: { name: 'shape', struct: SHAPE },
	uses: [SQUARE],
})
const BLANK = createWGSLFragment({ name: 'blank', source: '' })
const GONE = createWGSLFragment({
	name: 'gone',
	source: 'fn gone() {}',
	variants: [{ extensions: ['f16'], source: '' }],
})
const HOLLOW = createWGSLProgram({
	name: 'hollow',
	entry: ENTRY,
	slots: SLOTS,
	uniform: { name: 'shape', struct: SHAPE },
	uses: [BLANK, GONE, SQUARE],
})
const OPTION_SETS: readonly WGSLRenderOptions[] = Object.freeze([
	{},
	{ extensions: { f16: false, subgroups: false } },
	{ extensions: { f16: true, subgroups: false } },
	{ extensions: { f16: false, subgroups: true } },
	{ extensions: { f16: true, subgroups: true } },
	{
		extensions: { f16: true, subgroups: true },
		languages: { packed_4x8_integer_dot_product: true, subgroup_id: true },
		subgroup: { minimum: 32, maximum: 32 },
	},
	{
		extensions: { f16: true, subgroups: true },
		languages: { packed_4x8_integer_dot_product: true, subgroup_id: true },
		linear: false,
	},
])
const DISPATCH_TEXT = [
	'struct Dispatch {',
	'\t@builtin(workgroup_id) workgroup_id: vec3u,',
	'\t@builtin(num_workgroups) num_workgroups: vec3u,',
	'}',
].join('\n')
const SUBGROUP_DISPATCH_TEXT = [
	'struct Dispatch {',
	'\t@builtin(workgroup_id) workgroup_id: vec3u,',
	'\t@builtin(num_workgroups) num_workgroups: vec3u,',
	'\t@builtin(subgroup_size) subgroup_size: u32,',
	'}',
].join('\n')
const SUBGROUP_ID_DISPATCH_TEXT = [
	'struct Dispatch {',
	'\t@builtin(workgroup_id) workgroup_id: vec3u,',
	'\t@builtin(num_workgroups) num_workgroups: vec3u,',
	'\t@builtin(subgroup_size) subgroup_size: u32,',
	'\t@builtin(num_subgroups) num_subgroups: u32,',
	'}',
].join('\n')
const INVOCATION_TEXT = [
	'struct Invocation {',
	'\t@builtin(local_invocation_index) local_invocation_index: u32,',
	'}',
].join('\n')
const SUBGROUP_INVOCATION_TEXT = [
	'struct Invocation {',
	'\t@builtin(local_invocation_index) local_invocation_index: u32,',
	'\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,',
	'}',
].join('\n')
const SUBGROUP_ID_INVOCATION_TEXT = [
	'struct Invocation {',
	'\t@builtin(local_invocation_index) local_invocation_index: u32,',
	'\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,',
	'\t@builtin(subgroup_id) subgroup_id: u32,',
	'}',
].join('\n')

describe('computeWGSLOffset', () => {
	it.for([
		{ offset: 0, alignment: 256, expected: 0 },
		{ offset: 1, alignment: 256, expected: 256 },
		{ offset: 256, alignment: 256, expected: 256 },
		{ offset: 257, alignment: 256, expected: 512 },
		{ offset: 36, alignment: 256, expected: 256 },
		{ offset: 33, alignment: 32, expected: 64 },
	])(
		'rounds $offset up to a multiple of $alignment as $expected',
		({ offset, alignment, expected }) => {
			expect(computeWGSLOffset(offset, alignment)).toBe(expected)
		},
	)

	it.for([
		{ offset: -1, alignment: 256 },
		{ offset: -0, alignment: 256 },
		{ offset: 1.5, alignment: 256 },
		{ offset: Number.NaN, alignment: 256 },
		{ offset: 2 ** 53, alignment: 256 },
		{ offset: 0, alignment: 0 },
		{ offset: 0, alignment: 2.5 },
	])('refuses offset $offset at alignment $alignment with ARGUMENT', ({ offset, alignment }) => {
		expect(() => computeWGSLOffset(offset, alignment)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
	})
})

describe('computeWGSLGrid', () => {
	it.for([
		{ total: 64, limit: 65_535, expected: [64, 1, 1] },
		{ total: 0, limit: 65_535, expected: [1, 1, 1] },
		{ total: 65_535, limit: 65_535, expected: [65_535, 1, 1] },
		{ total: 70_000, limit: 65_535, expected: [65_535, 2, 1] },
		{ total: 65_535 * 65_535, limit: 65_535, expected: [65_535, 65_535, 1] },
		{ total: 65_536 * 65_536, limit: 65_536, expected: [65_536, 65_536, 1] },
		{ total: 0xffff_ffff, limit: 0xffff_ffff, expected: [0xffff_ffff, 1, 1] },
		{ total: 10, limit: 4, expected: [4, 3, 1] },
	])('splits $total workgroups under a limit of $limit', ({ total, limit, expected }) => {
		const grid = computeWGSLGrid(total, limit)
		expect(grid).toStrictEqual(expected)
		expect(Object.isFrozen(grid)).toBe(true)
	})

	it('refuses a total past the limit squared or past u32 readPlace bounds with LIMIT', () => {
		expect(() => computeWGSLGrid(17, 4)).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { total: 17, limit: 4 } }),
		)
		expect(() => computeWGSLGrid(0x1_0000_0001, 100_000)).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { total: 0x1_0000_0001, limit: 100_000 } }),
		)
		expect(() => computeWGSLGrid(0x1_0000_0000, 100_000)).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { total: 0x1_0000_0000, limit: 100_000 } }),
		)
		expect(() => computeWGSLGrid(0x1_0000_0000, 0x1_0000_0000)).toThrow(
			expect.objectContaining({
				code: 'LIMIT',
				context: { total: 0x1_0000_0000, limit: 0x1_0000_0000 },
			}),
		)
	})

	it.for([
		{ total: -1, limit: 65_535 },
		{ total: -0, limit: 65_535 },
		{ total: 1.5, limit: 65_535 },
		{ total: Number.NaN, limit: 65_535 },
		{ total: 64, limit: 0 },
		{ total: 64, limit: Number.POSITIVE_INFINITY },
	])('refuses total $total under limit $limit with ARGUMENT', ({ total, limit }) => {
		expect(() => computeWGSLGrid(total, limit)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('collectWGSLFragments', () => {
	it('orders a diamond so each fragment follows the fragments it uses, once each', () => {
		expect(collectWGSLFragments([WGSL_DIAMOND_TOP])).toStrictEqual([
			WGSL_DIAMOND_BASE,
			WGSL_DIAMOND_LEFT,
			WGSL_DIAMOND_RIGHT,
			WGSL_DIAMOND_TOP,
		])
	})

	it('keeps a fragment reached from two roots once, in first-reach order', () => {
		expect(
			collectWGSLFragments([WGSL_DIAMOND_RIGHT, WGSL_DIAMOND_LEFT, WGSL_DIAMOND_BASE]),
		).toStrictEqual([WGSL_DIAMOND_BASE, WGSL_DIAMOND_RIGHT, WGSL_DIAMOND_LEFT])
	})

	it('collects WGSL_COMPLEX_ALGEBRA once and first when reached beside WGSL_COMPLEX', () => {
		const order = collectWGSLFragments([WGSL_COMPLEX, WGSL_COMPLEX_ALGEBRA])
		expect(order[0]).toBe(WGSL_COMPLEX_ALGEBRA)
		expect(order.filter((fragment) => fragment === WGSL_COMPLEX_ALGEBRA)).toHaveLength(1)
	})

	it('returns a frozen empty list for no roots', () => {
		const order = collectWGSLFragments([])
		expect(order).toStrictEqual([])
		expect(Object.isFrozen(order)).toBe(true)
	})

	it('refuses two distinct fragments of one name with VALIDATION', () => {
		const other = createWGSLFragment({
			name: 'base',
			source: 'fn base(value: f32) -> f32 { return 0.0; }',
		})
		expect(() => collectWGSLFragments([WGSL_DIAMOND_LEFT, other])).toThrow(
			expect.objectContaining({ code: 'VALIDATION', context: { name: 'base' } }),
		)
	})

	it('refuses a cycle with VALIDATION naming the cycle path', () => {
		const [first] = createWGSLCycle()
		expect(() => collectWGSLFragments([first])).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				message: expect.stringContaining('first -> second -> first'),
				context: { cycle: ['first', 'second', 'first'] },
			}),
		)
	})
})

describe('resolveWGSLVariant', () => {
	it('picks the first matching variant in declaration order across extensions, languages, subgroup bounds, and linearity', () => {
		const tiered = createWGSLFragment({
			name: 'tiered',
			source: 'fn tiered() -> u32 { return 0u; }',
			variants: [
				{
					extensions: ['subgroups'],
					subgroup: { minimum: 32, maximum: 32 },
					linear: true,
					source: 'fn tiered() -> u32 { return 1u; }',
				},
				{
					extensions: ['subgroups'],
					languages: ['subgroup_id'],
					subgroup: { minimum: 16 },
					source: 'fn tiered() -> u32 { return 2u; }',
				},
				{
					extensions: ['subgroups'],
					source: 'fn tiered() -> u32 { return 3u; }',
				},
			],
		})
		expect(resolveWGSLVariant(tiered)).toBeUndefined()
		expect(
			resolveWGSLVariant(tiered, {
				extensions: { subgroups: true },
				subgroup: { minimum: 32, maximum: 32 },
			})?.source,
		).toBe('fn tiered() -> u32 { return 1u; }')
		expect(
			resolveWGSLVariant(tiered, {
				extensions: { subgroups: true },
				languages: { subgroup_id: true },
				subgroup: { minimum: 32, maximum: 32 },
				linear: false,
			})?.source,
		).toBe('fn tiered() -> u32 { return 2u; }')
		expect(
			resolveWGSLVariant(tiered, {
				extensions: { subgroups: true },
				languages: { subgroup_id: true },
				subgroup: { minimum: 16, maximum: 64 },
			})?.source,
		).toBe('fn tiered() -> u32 { return 2u; }')
		expect(
			resolveWGSLVariant(tiered, {
				extensions: { subgroups: true },
				languages: { subgroup_id: true },
				subgroup: { minimum: 8, maximum: 32 },
			})?.source,
		).toBe('fn tiered() -> u32 { return 3u; }')
		expect(
			resolveWGSLVariant(tiered, {
				extensions: { subgroups: true },
				subgroup: { minimum: 64, maximum: 32 },
			})?.source,
		).toBe('fn tiered() -> u32 { return 3u; }')
	})

	it('skips linear variants when linear is false and accepts them when omitted or true', () => {
		expect(resolveWGSLVariant(WGSL_JOIN, { extensions: { subgroups: true } })).toBe(
			WGSL_JOIN.variants[0],
		)
		expect(resolveWGSLVariant(WGSL_JOIN, { extensions: { subgroups: true }, linear: true })).toBe(
			WGSL_JOIN.variants[0],
		)
		expect(
			resolveWGSLVariant(WGSL_JOIN, { extensions: { subgroups: true }, linear: false }),
		).toBeUndefined()
	})

	it('requires extensions.subgroups when a raw variant declares subgroup_id or subgroup bounds', () => {
		const rawSgId: WGSLFragment = Object.freeze({
			name: 'rawSgId',
			source: 'fn rawSgId() -> u32 { return 0u; }',
			uses: Object.freeze([]),
			variants: Object.freeze([
				Object.freeze({
					languages: Object.freeze(['subgroup_id'] as const),
					source: 'fn rawSgId() -> u32 { return 1u; }',
				}),
			]),
		})
		const rawBounds: WGSLFragment = Object.freeze({
			name: 'rawBounds',
			source: 'fn rawBounds() -> u32 { return 0u; }',
			uses: Object.freeze([]),
			variants: Object.freeze([
				Object.freeze({
					subgroup: Object.freeze({ minimum: 32, maximum: 32 }),
					source: 'fn rawBounds() -> u32 { return 1u; }',
				}),
			]),
		})
		expect(resolveWGSLVariant(rawSgId, { languages: { subgroup_id: true } })).toBeUndefined()
		expect(
			resolveWGSLVariant(rawSgId, {
				extensions: { subgroups: false },
				languages: { subgroup_id: true },
			}),
		).toBeUndefined()
		expect(
			resolveWGSLVariant(rawSgId, {
				extensions: { subgroups: true },
				languages: { subgroup_id: true },
			}),
		).toBe(rawSgId.variants[0])
		expect(
			resolveWGSLVariant(rawBounds, { subgroup: { minimum: 32, maximum: 32 } }),
		).toBeUndefined()
		expect(
			resolveWGSLVariant(rawBounds, {
				extensions: { subgroups: false },
				subgroup: { minimum: 32, maximum: 32 },
			}),
		).toBeUndefined()
		expect(
			resolveWGSLVariant(rawBounds, {
				extensions: { subgroups: true },
				subgroup: { minimum: 32, maximum: 32 },
			}),
		).toBe(rawBounds.variants[0])
	})
})

describe('renderWGSLProgram', () => {
	it('renders the struct, builtins, bindings, fragments, and entry in order', () => {
		const square = createWGSLFragment({
			name: 'square',
			source: 'fn square(value: f32) -> f32 {\n\treturn value * value;\n}',
		})
		const program = createWGSLProgram({
			name: 'squares',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: '\tdestination[invocation.local_invocation_index] = square(shape.scale);',
			},
			slots: SLOTS,
			uniform: { name: 'shape', struct: SHAPE },
			uses: [square],
		})
		expect(renderWGSLProgram(program, { extensions: { f16: true, subgroups: true } })).toBe(
			[
				'struct Shape {',
				'\trows: u32,',
				'\tscale: f32,',
				'}',
				'',
				'struct Dispatch {',
				'\t@builtin(workgroup_id) workgroup_id: vec3u,',
				'\t@builtin(num_workgroups) num_workgroups: vec3u,',
				'}',
				'',
				'struct Invocation {',
				'\t@builtin(local_invocation_index) local_invocation_index: u32,',
				'}',
				'',
				'@group(0) @binding(0) var<storage, read> source: array<f32>;',
				'@group(0) @binding(1) var<storage, read_write> destination: array<f32>;',
				'@group(1) @binding(0) var<uniform> shape: Shape;',
				'',
				'fn square(value: f32) -> f32 {',
				'\treturn value * value;',
				'}',
				'',
				'@compute @workgroup_size(64, 1, 1)',
				'fn main(invocation: Invocation, dispatch: Dispatch) {',
				'\tdestination[invocation.local_invocation_index] = square(shape.scale);',
				'}',
				'',
			].join('\n'),
		)
	})

	it('renders a diamond fragment shared by two users exactly once', () => {
		const text = renderWGSLProgram(DIAMOND)
		expect(text.split(WGSL_DIAMOND_BASE.source)).toHaveLength(2)
		expect(text.indexOf(WGSL_DIAMOND_BASE.source)).toBeLessThan(
			text.indexOf(WGSL_DIAMOND_LEFT.source),
		)
		expect(text.indexOf(WGSL_DIAMOND_RIGHT.source)).toBeLessThan(
			text.indexOf(WGSL_DIAMOND_TOP.source),
		)
	})

	it('emits enable f16 before enable subgroups when both variants are active', () => {
		const text = renderWGSLProgram(VARIANTS, { extensions: { f16: true, subgroups: true } })
		expect(text.startsWith('enable f16;\nenable subgroups;\n\nstruct Shape {')).toBe(true)
		expect(text).toContain(requireValue(HALF.variants[0]).source)
		expect(text).toContain(requireValue(TOTAL.variants[0]).source)
		expect(text).not.toContain(HALF.source)
		expect(text).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(text).toContain('\t@builtin(subgroup_size) subgroup_size: u32,')
	})

	it('emits requires before enable and adds subgroup_id builtins when subgroup_id is required', () => {
		const program = createWGSLProgram({
			name: 'sgId',
			entry: {
				name: 'main',
				size: [64, 1, 1],
				source: '\tlet x = sgIdFrag(invocation, dispatch);',
			},
			slots: SLOTS,
			uniform: { name: 'shape', struct: SHAPE },
			uses: [SUBGROUP_ID_FRAG],
		})
		const oneDim = renderWGSLProgram(program, {
			extensions: { subgroups: true },
			languages: { subgroup_id: true },
		})
		expect(oneDim.startsWith('requires subgroup_id;\n\nenable subgroups;\n\nstruct Shape {')).toBe(
			true,
		)
		expect(oneDim).toContain(SUBGROUP_ID_DISPATCH_TEXT)
		expect(oneDim).toContain(SUBGROUP_ID_INVOCATION_TEXT)
		expect(oneDim).toContain(requireValue(SUBGROUP_ID_FRAG.variants[0]).source)

		const twoDimProgram = createWGSLProgram({
			name: 'sgId2D',
			entry: { name: 'main', size: [8, 8, 1], source: '\tlet x = sgIdFrag(invocation, dispatch);' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: SHAPE },
			uses: [SUBGROUP_ID_FRAG],
		})
		const twoDim = renderWGSLProgram(twoDimProgram, {
			extensions: { subgroups: true },
			languages: { subgroup_id: true },
		})
		expect(twoDim).toContain(requireValue(SUBGROUP_ID_FRAG.variants[1]).source)
		expect(twoDim).not.toContain('invocation.subgroup_id +')
	})

	it('emits enable f16 automatically when a storage slot uses f16, vec2h, or vec4h', () => {
		for (const element of ['f16', 'vec2h', 'vec4h'] as const) {
			const program = createWGSLProgram({
				name: `half_${element}`,
				entry: { name: 'main', size: [64, 1, 1], source: '' },
				slots: { dataSlot: { access: 'read_write', element } },
				uniform: { name: 'shape', struct: SHAPE },
			})
			const rendered = renderWGSLProgram(program)
			expect(rendered.startsWith('enable f16;\n\nstruct Shape {')).toBe(true)
			expect(rendered).toContain(`var<storage, read_write> dataSlot: array<${element}>;`)
		}
	})

	it('emits pipeline-overridable constant declarations with clean WGSL literals and optional ids', () => {
		const program = createWGSLProgram({
			name: 'withOverrides',
			entry: { name: 'main', size: [64, 1, 1], source: '' },
			slots: SLOTS,
			uniform: { name: 'shape', struct: SHAPE },
			overrides: {
				FLAG: { element: 'bool', value: true, id: 0 },
				OFF: { element: 'bool', value: false },
				COUNT: { element: 'u32', value: 64, id: 1 },
				SHIFT: { element: 'i32', value: -2_147_483_648 },
				NEG: { element: 'i32', value: -7 },
				SCALE: { element: 'f32', value: 2 },
				NEGZERO: { element: 'f32', value: -0 },
				EPS: { element: 'f32', value: 1e-7 },
				REQUIRED: { element: 'u32', id: 7 },
			},
		})
		const sections = collectWGSLSections(program)
		expect(sections[0]).toStrictEqual({
			role: 'override',
			name: 'override',
			source: [
				'@id(0) override FLAG: bool = true;',
				'override OFF: bool = false;',
				'@id(1) override COUNT: u32 = 64u;',
				'override SHIFT: i32 = bitcast<i32>(0x80000000u);',
				'override NEG: i32 = -7i;',
				'override SCALE: f32 = 2.0;',
				'override NEGZERO: f32 = -0.0;',
				'override EPS: f32 = 1e-7;',
				'@id(7) override REQUIRED: u32;',
			].join('\n'),
			line: 1,
			end: 9,
		})
	})

	it('keeps subgroup_size on uniform Dispatch and subgroup_invocation_id on per-lane Invocation', () => {
		const text = renderWGSLProgram(VARIANTS, { extensions: { f16: false, subgroups: true } })
		expect(text).toContain(`${SUBGROUP_DISPATCH_TEXT}\n\n${SUBGROUP_INVOCATION_TEXT}`)
		expect(text).toContain('fn main(invocation: Invocation, dispatch: Dispatch) {')
		expect(text.split('@builtin(workgroup_id)')).toHaveLength(2)
	})

	it('emits no enable directive and the default bodies when no extension is active', () => {
		const text = renderWGSLProgram(VARIANTS)
		expect(text).not.toContain('enable ')
		expect(text).toContain(HALF.source)
		expect(text).toContain(TOTAL.source)
		expect(text).not.toContain('subgroup_size')
	})

	it('emits only the directive whose variant is active', () => {
		const text = renderWGSLProgram(VARIANTS, { extensions: { f16: true, subgroups: false } })
		expect(text.startsWith('enable f16;\n\nstruct Shape {')).toBe(true)
		expect(text).not.toContain('enable subgroups;')
		expect(text).not.toContain('subgroup_invocation_id')
	})

	it('emits no directive for an active extension no linked variant names', () => {
		const text = renderWGSLProgram(DIAMOND, { extensions: { f16: true, subgroups: true } })
		expect(text).not.toContain('enable ')
		expect(text).not.toContain('subgroup_size')
	})

	it('renders WGSL_SUM and WGSL_PEAK with their subgroups variants only when subgroups are active', () => {
		const sum = renderWGSLProgram(WGSL_SUM_PROGRAM, { extensions: { f16: true, subgroups: true } })
		const peak = renderWGSLProgram(WGSL_PEAK_PROGRAM)
		expect(sum.startsWith('enable subgroups;\n\n')).toBe(true)
		expect(sum).toContain(requireValue(WGSL_SUM.variants[0]).source)
		expect(sum).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(peak).toContain(WGSL_PEAK.source)
		expect(peak).not.toContain('subgroupMax')
	})

	it('renders WGSL_PLACE and WGSL_HALF with no directive under any extension set', () => {
		const place = renderWGSLProgram(WGSL_PLACE_PROGRAM, {
			extensions: { f16: true, subgroups: true },
		})
		const half = renderWGSLProgram(WGSL_HALF_PROGRAM, {
			extensions: { f16: true, subgroups: true },
		})
		expect(place).not.toContain('enable ')
		expect(place).toContain(WGSL_PLACE.source)
		expect(half).not.toContain('enable ')
		expect(half).toContain(WGSL_HALF.source)
	})

	it('renders WGSL_HALF once in a diamond that reaches it directly and through WGSL_SUM beside it', () => {
		const text = renderWGSLProgram(WGSL_DIAMOND_PROGRAM, { extensions: { subgroups: true } })
		expect(text.split(WGSL_HALF.source)).toHaveLength(2)
		expect(text.indexOf(WGSL_HALF.source)).toBeLessThan(text.indexOf('fn total('))
		expect(text).toContain(requireValue(WGSL_SUM.variants[0]).source)
		expect(renderWGSLProgram(WGSL_COMPOSED_PROGRAM).indexOf(WGSL_PEAK.source)).toBeLessThan(
			renderWGSLProgram(WGSL_COMPOSED_PROGRAM).indexOf(WGSL_PLACE.source),
		)
	})
})

describe('collectWGSLSections', () => {
	it('returns each section with its role, producer, text, and 1-based inclusive line range in render order', () => {
		const sections = collectWGSLSections(SQUARES, { extensions: { f16: true, subgroups: true } })
		expect(sections).toStrictEqual([
			{ role: 'struct', name: 'Shape', source: SHAPE.source, line: 1, end: 4 },
			{ role: 'dispatch', name: 'Dispatch', source: DISPATCH_TEXT, line: 6, end: 9 },
			{ role: 'invocation', name: 'Invocation', source: INVOCATION_TEXT, line: 11, end: 13 },
			{
				role: 'bindings',
				name: 'bindings',
				source: [
					'@group(0) @binding(0) var<storage, read> source: array<f32>;',
					'@group(0) @binding(1) var<storage, read_write> destination: array<f32>;',
					'@group(1) @binding(0) var<uniform> shape: Shape;',
				].join('\n'),
				line: 15,
				end: 17,
			},
			{ role: 'fragment', name: 'square', source: SQUARE.source, line: 19, end: 21 },
			{
				role: 'entry',
				name: 'main',
				source: [
					'@compute @workgroup_size(64, 1, 1)',
					'fn main(invocation: Invocation, dispatch: Dispatch) {',
					'\tdestination[invocation.local_invocation_index] = square(shape.scale);',
					'}',
				].join('\n'),
				line: 23,
				end: 26,
			},
		])
		expect(Object.isFrozen(sections)).toBe(true)
		expect(sections.every((section) => Object.isFrozen(section))).toBe(true)
	})

	it('opens with the enable section and shifts each later section past it', () => {
		const sections = collectWGSLSections(VARIANTS, { extensions: { f16: true, subgroups: true } })
		expect(sections[0]).toStrictEqual({
			role: 'enable',
			name: 'enable',
			source: 'enable f16;\nenable subgroups;',
			line: 1,
			end: 2,
		})
		expect(
			sections.map((section) => [section.role, section.name, section.line, section.end]),
		).toStrictEqual([
			['enable', 'enable', 1, 2],
			['struct', 'Shape', 4, 7],
			['dispatch', 'Dispatch', 9, 13],
			['invocation', 'Invocation', 15, 18],
			['bindings', 'bindings', 20, 22],
			['fragment', 'half', 24, 24],
			['fragment', 'total', 26, 26],
			['entry', 'main', 28, 34],
		])
		expect(sections[2]?.source).toBe(SUBGROUP_DISPATCH_TEXT)
		expect(sections[3]?.source).toBe(SUBGROUP_INVOCATION_TEXT)
	})

	it('joins to renderWGSLProgram verbatim and indexes its lines for every program and render option set', () => {
		const programs: readonly WGSLProgram[] = [
			SQUARES,
			DIAMOND,
			VARIANTS,
			HOLLOW,
			WGSL_SUM_PROGRAM,
			WGSL_DIAMOND_PROGRAM,
			WGSL_COMPOSED_PROGRAM,
			WGSL_JOIN_PROGRAM,
			WGSL_SPLIT_PROGRAM,
			WGSL_MEGA_PROGRAM,
			WGSL_WIDE_PROGRAM,
		]
		const mismatches = programs.flatMap((program) =>
			OPTION_SETS.flatMap((options) => {
				const text = renderWGSLProgram(program, options)
				const lines = text.split('\n')
				const sections = collectWGSLSections(program, options)
				const joined = `${sections.map((section) => section.source).join('\n\n')}\n` === text
				const indexed = sections.every(
					(section) => lines.slice(section.line - 1, section.end).join('\n') === section.source,
				)
				const spaced = sections.every(
					(section, index) =>
						section.line === (index === 0 ? 1 : requireValue(sections[index - 1]).end + 2),
				)
				const ordered = sections.every(
					(section, index) =>
						index === 0 ||
						WGSL_SECTION_ROLES.indexOf(section.role) >=
							WGSL_SECTION_ROLES.indexOf(requireValue(sections[index - 1]).role),
				)
				const closed = requireValue(sections.at(-1)).end === lines.length - 1
				return joined && indexed && spaced && ordered && closed ? [] : [[program.name, options]]
			}),
		)
		expect(mismatches).toStrictEqual([])
	})

	it('leaves out an empty fragment body and an empty active variant, keeping the directive the variant names', () => {
		const off = collectWGSLSections(HOLLOW)
		const on = collectWGSLSections(HOLLOW, { extensions: { f16: true, subgroups: false } })
		expect(
			off.filter((section) => section.role === 'fragment').map((section) => section.name),
		).toStrictEqual(['gone', 'square'])
		expect(
			on.filter((section) => section.role === 'fragment').map((section) => section.name),
		).toStrictEqual(['square'])
		expect(off.some((section) => section.role === 'enable')).toBe(false)
		expect(on[0]).toStrictEqual({
			role: 'enable',
			name: 'enable',
			source: 'enable f16;',
			line: 1,
			end: 1,
		})
		expect(on.every((section) => section.source.length > 0)).toBe(true)
	})

	it('names each fragment section for its fragment in link order', () => {
		const sections = collectWGSLSections(WGSL_MEGA_PROGRAM, { extensions: { subgroups: true } })
		expect(
			sections.filter((section) => section.role === 'fragment').map((section) => section.name),
		).toStrictEqual(WGSL_MEGA_PROGRAM.fragments.map((fragment) => fragment.name))
		expect(sections.filter((section) => section.role === 'entry')).toHaveLength(1)
	})
})

describe('renderWGSLFragment', () => {
	it('renders the Dispatch and Invocation structs before a fragment that uses none', () => {
		expect(renderWGSLFragment(WGSL_HALF, { extensions: { f16: true, subgroups: true } })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT, WGSL_HALF.source].join('\n\n')}\n`,
		)
	})

	it('renders the enable directive and subgroup builtins only when a matching linear variant is active', () => {
		expect(renderWGSLFragment(WGSL_JOIN, { extensions: { subgroups: true } })).toBe(
			`${[
				'enable subgroups;',
				SUBGROUP_DISPATCH_TEXT,
				SUBGROUP_INVOCATION_TEXT,
				requireValue(WGSL_JOIN.variants[0]).source,
			].join('\n\n')}\n`,
		)
		expect(renderWGSLFragment(WGSL_JOIN, { extensions: { subgroups: true }, linear: false })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT, WGSL_JOIN.source].join('\n\n')}\n`,
		)
		expect(renderWGSLFragment(WGSL_JOIN, { extensions: { f16: true, subgroups: false } })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT, WGSL_JOIN.source].join('\n\n')}\n`,
		)
	})

	it('renders requires directives when a language-gated variant matches', () => {
		expect(
			renderWGSLFragment(WGSL_BYTES, { languages: { packed_4x8_integer_dot_product: true } }),
		).toBe(
			`${[
				'requires packed_4x8_integer_dot_product;',
				DISPATCH_TEXT,
				INVOCATION_TEXT,
				requireValue(WGSL_BYTES.variants[0]).source,
			].join('\n\n')}\n`,
		)
	})

	it('renders every fragment the root reaches once, in dependency order', () => {
		expect(renderWGSLFragment(WGSL_DIAMOND_TOP)).toBe(
			`${[
				DISPATCH_TEXT,
				INVOCATION_TEXT,
				WGSL_DIAMOND_BASE.source,
				WGSL_DIAMOND_LEFT.source,
				WGSL_DIAMOND_RIGHT.source,
				WGSL_DIAMOND_TOP.source,
			].join('\n\n')}\n`,
		)
	})

	it('leaves out an empty fragment body', () => {
		expect(renderWGSLFragment(BLANK)).toBe(`${[DISPATCH_TEXT, INVOCATION_TEXT].join('\n\n')}\n`)
		expect(renderWGSLFragment(GONE, { extensions: { f16: true } })).toBe(
			`${['enable f16;', DISPATCH_TEXT, INVOCATION_TEXT].join('\n\n')}\n`,
		)
	})

	it('holds no group, binding, compute, or uniform text for any shipped fragment under any render option set', () => {
		const shipped = [
			WGSL_PLACE,
			WGSL_SUM,
			WGSL_PEAK,
			WGSL_HALF,
			WGSL_BYTES,
			WGSL_BFLOAT,
			WGSL_FLOAT,
			WGSL_MATH,
			WGSL_JOIN,
			WGSL_WELFORD,
			WGSL_COMPENSATED,
			WGSL_HASH,
			WGSL_TILE,
			WGSL_ORDER,
			WGSL_EFT,
			WGSL_RANDOM,
			WGSL_DOUBLE,
			WGSL_SPECIAL,
			WGSL_COMPLEX_ALGEBRA,
			WGSL_COMPLEX,
			WGSL_QUATERNION,
			WGSL_DUAL,
			WGSL_MATRIX,
			WGSL_MORTON,
			WGSL_FP8,
			WGSL_QUASI,
			WGSL_QUANTIZED,
			WGSL_NORMALIZATION,
		]
		const texts = shipped.flatMap((fragment) =>
			OPTION_SETS.map((options) => renderWGSLFragment(fragment, options)),
		)
		expect(
			texts.filter((text) =>
				['@group', '@binding', '@compute', 'var<uniform>'].some((term) => text.includes(term)),
			),
		).toStrictEqual([])
		expect(texts.every((text) => text.endsWith('}\n'))).toBe(true)
	})

	it('refuses a cycle with VALIDATION', () => {
		const [first] = createWGSLCycle()
		expect(() => renderWGSLFragment(first)).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: { cycle: ['first', 'second', 'first'] },
			}),
		)
	})

	it('renders readUnalignedWord, finishOnlineExp, WGSL_QUANTIZED, and WGSL_NORMALIZATION bodies and the packed_4x8_integer_dot_product variant of WGSL_BYTES', () => {
		expect(renderWGSLFragment(WGSL_BYTES)).toContain('fn readUnalignedWord(')
		expect(
			renderWGSLFragment(WGSL_BYTES, {
				languages: { packed_4x8_integer_dot_product: true },
			}),
		).toContain('unpack4xU8')
		expect(renderWGSLFragment(WGSL_MATH)).toContain('fn finishOnlineExp(')
		expect(renderWGSLFragment(WGSL_QUANTIZED)).toContain('fn unpackQ4KScale(')
		expect(renderWGSLFragment(WGSL_NORMALIZATION)).toContain('fn computeNormalizationScale(')
		const complexAlgebra = renderWGSLFragment(WGSL_COMPLEX_ALGEBRA)
		expect(complexAlgebra).toContain('fn multiplyComplex(')
		expect(complexAlgebra).not.toContain('computeErf')
	})
})

describe('widenWGSLHalf', () => {
	it.for([
		{ bits: 0x0000, value: 0 },
		{ bits: 0x8000, value: -0 },
		{ bits: 0x3c00, value: 1 },
		{ bits: 0xbc00, value: -1 },
		{ bits: 0x3555, value: 0.333_251_953_125 },
		{ bits: 0x7bff, value: 65_504 },
		{ bits: 0x0001, value: 2 ** -24 },
		{ bits: 0x03ff, value: 1023 * 2 ** -24 },
		{ bits: 0x0400, value: 2 ** -14 },
		{ bits: 0x7c00, value: Number.POSITIVE_INFINITY },
		{ bits: 0xfc00, value: Number.NEGATIVE_INFINITY },
	])('widens $bits to $value exactly', ({ bits, value }) => {
		expect(widenWGSLHalf(bits)).toBe(value)
	})

	it('gives the f32 bits widenHalf gives for each WGSL_HALF_CASES row, and NaN for a NaN pattern', () => {
		const nan = WGSL_HALF_CASES.filter(
			([half]) => (half & 0x7c00) === 0x7c00 && (half & 0x3ff) !== 0,
		)
		const rest = WGSL_HALF_CASES.filter(([half]) => !nan.some(([other]) => other === half))
		expect(computeWGSLWords(rest.map(([half]) => widenWGSLHalf(half)))).toStrictEqual(
			rest.map(([, bits]) => bits),
		)
		expect(nan.map(([half]) => widenWGSLHalf(half))).toStrictEqual([
			Number.NaN,
			Number.NaN,
			Number.NaN,
		])
	})

	it.for([-1, 0x1_0000, 1.5, Number.NaN, Number.POSITIVE_INFINITY])(
		'refuses %s with ARGUMENT',
		(bits) => {
			expect(() => widenWGSLHalf(bits)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { bits } }),
			)
		},
	)
})

describe('narrowWGSLHalf', () => {
	it.for([
		{ value: 0, bits: 0x0000 },
		{ value: -0, bits: 0x8000 },
		{ value: 1, bits: 0x3c00 },
		{ value: -2, bits: 0xc000 },
		{ value: 65_504, bits: 0x7bff },
		{ value: 65_519, bits: 0x7bff },
		{ value: 65_520, bits: 0x7c00 },
		{ value: -65_520, bits: 0xfc00 },
		{ value: Number.POSITIVE_INFINITY, bits: 0x7c00 },
		{ value: Number.NEGATIVE_INFINITY, bits: 0xfc00 },
		{ value: Number.NaN, bits: 0x7e00 },
		{ value: 2 ** -14, bits: 0x0400 },
		{ value: 2 ** -24, bits: 0x0001 },
		{ value: 2 ** -25, bits: 0x0000 },
		{ value: -(2 ** -25), bits: 0x8000 },
		{ value: 3 * 2 ** -25, bits: 0x0002 },
		{ value: 1 + 2 ** -11, bits: 0x3c00 },
		{ value: 1 + 3 * 2 ** -11, bits: 0x3c02 },
		{ value: 1 + 2 ** -11 + 2 ** -23, bits: 0x3c01 },
		{ value: 1 + 2 ** -40, bits: 0x3c00 },
	])('narrows $value to $bits', ({ value, bits }) => {
		expect(narrowWGSLHalf(value)).toBe(bits)
	})

	it('inverts widenWGSLHalf for every pattern but NaN, which narrows to 0x7e00', () => {
		const mismatches = Array.from({ length: 0x1_0000 }, (_, bits) => bits).filter((bits) => {
			const nan = (bits & 0x7c00) === 0x7c00 && (bits & 0x3ff) !== 0
			return narrowWGSLHalf(widenWGSLHalf(bits)) !== (nan ? 0x7e00 : bits)
		})
		expect(mismatches).toStrictEqual([])
	})

	it.for(['1', undefined, null, 1n])('refuses %s with ARGUMENT', (value) => {
		expect(() => Reflect.apply(narrowWGSLHalf, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
	})
})

describe('widenWGSLBFloat', () => {
	it.for([
		{ bits: 0x0000, value: 0 },
		{ bits: 0x8000, value: -0 },
		{ bits: 0x3f80, value: 1 },
		{ bits: 0xbf80, value: -1 },
		{ bits: 0x4049, value: 3.140_625 },
		{ bits: 0x7f7f, value: 255 * 2 ** 120 },
		{ bits: 0x0001, value: 2 ** -133 },
		{ bits: 0x7f80, value: Number.POSITIVE_INFINITY },
		{ bits: 0xff80, value: Number.NEGATIVE_INFINITY },
		{ bits: 0x7fc0, value: Number.NaN },
		{ bits: 0xffc1, value: Number.NaN },
	])('widens $bits to $value exactly', ({ bits, value }) => {
		expect(widenWGSLBFloat(bits)).toBe(value)
	})

	it.for([-1, 0x1_0000, 0.5, Number.NaN])('refuses %s with ARGUMENT', (bits) => {
		expect(() => widenWGSLBFloat(bits)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { bits } }),
		)
	})
})

describe('narrowWGSLBFloat', () => {
	it.for([
		{ value: 0, bits: 0x0000 },
		{ value: -0, bits: 0x8000 },
		{ value: 1, bits: 0x3f80 },
		{ value: Number.POSITIVE_INFINITY, bits: 0x7f80 },
		{ value: Number.NEGATIVE_INFINITY, bits: 0xff80 },
		{ value: Number.NaN, bits: 0x7fc0 },
		{ value: 1 + 2 ** -8, bits: 0x3f80 },
		{ value: 1 + 3 * 2 ** -8, bits: 0x3f82 },
		{ value: 1 + 2 ** -8 + 2 ** -23, bits: 0x3f81 },
		{ value: Math.PI, bits: 0x4049 },
		{ value: 255 * 2 ** 120, bits: 0x7f7f },
		{ value: 3.402_823_466_385_288_6e38, bits: 0x7f80 },
		{ value: 2 ** -149, bits: 0x0000 },
	])('narrows $value to $bits', ({ value, bits }) => {
		expect(narrowWGSLBFloat(value)).toBe(bits)
	})

	it('inverts widenWGSLBFloat for every pattern but NaN, which narrows to 0x7fc0', () => {
		const mismatches = Array.from({ length: 0x1_0000 }, (_, bits) => bits).filter((bits) => {
			const nan = (bits & 0x7f80) === 0x7f80 && (bits & 0x7f) !== 0
			return narrowWGSLBFloat(widenWGSLBFloat(bits)) !== (nan ? 0x7fc0 : bits)
		})
		expect(mismatches).toStrictEqual([])
	})

	it('rounds each WGSL_BFLOAT_WORDS f32 that is not NaN as narrowBFloat rounds its bits', () => {
		const rows = WGSL_BFLOAT_WORDS.map((word) => ({
			word,
			value: requireValue(computeWGSLFloats([word])[0]),
		})).filter(({ value }) => !Number.isNaN(value))
		expect(rows.map(({ value }) => narrowWGSLBFloat(value))).toStrictEqual(
			rows.map(({ word }) => (word + 0x7fff + ((word >>> 16) & 1)) >>> 16),
		)
		expect(rows).toHaveLength(WGSL_BFLOAT_WORDS.length - 3)
	})

	it.for(['1', undefined, null, 1n])('refuses %s with ARGUMENT', (value) => {
		expect(() => Reflect.apply(narrowWGSLBFloat, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
	})
})

describe('unpackWGSLSignedBytes', () => {
	it.for([
		{ word: 0x80ff_7f01, bytes: [1, 127, -1, -128] },
		{ word: 0x0000_0000, bytes: [0, 0, 0, 0] },
		{ word: 0xffff_ffff, bytes: [-1, -1, -1, -1] },
		{ word: 0x1234_5678, bytes: [0x78, 0x56, 0x34, 0x12] },
		{ word: 0x0000_0080, bytes: [-128, 0, 0, 0] },
		{ word: 0x7fff_ffff, bytes: [-1, -1, -1, 127] },
	])('unpacks $word byte 0 first', ({ word, bytes }) => {
		const unpacked = unpackWGSLSignedBytes(word)
		expect(unpacked).toStrictEqual(bytes)
		expect(Object.isFrozen(unpacked)).toBe(true)
	})

	it.for([-1, 2 ** 32, 0.5, Number.NaN])('refuses %s with ARGUMENT', (word) => {
		expect(() => unpackWGSLSignedBytes(word)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { word } }),
		)
	})
})

describe('packWGSLSignedBytes', () => {
	it('packs byte 0 lowest', () => {
		expect(packWGSLSignedBytes([1, 127, -1, -128])).toBe(0x80ff_7f01)
		expect(packWGSLSignedBytes([0, 0, 0, 0])).toBe(0)
		expect(packWGSLSignedBytes([-1, -1, -1, -1])).toBe(0xffff_ffff)
	})

	it('inverts unpackWGSLSignedBytes for every WGSL_BYTES_WORDS word', () => {
		expect(
			WGSL_BYTES_WORDS.map((word) => packWGSLSignedBytes(unpackWGSLSignedBytes(word))),
		).toStrictEqual(WGSL_BYTES_WORDS)
	})

	it.for([
		{ label: 'a byte past 127', values: [128, 0, 0, 0] },
		{ label: 'a byte under -128', values: [0, 0, 0, -129] },
		{ label: 'a fractional byte', values: [0.5, 0, 0, 0] },
		{ label: 'a NaN byte', values: [0, 0, 0, Number.NaN] },
		{ label: '3 bytes', values: [1, 2, 3] },
		{ label: '5 bytes', values: [1, 2, 3, 4, 5] },
		{ label: 'a string', values: '1234' },
	])('refuses $label with ARGUMENT', ({ values }) => {
		expect(() => Reflect.apply(packWGSLSignedBytes, undefined, [values])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { values } }),
		)
	})
})

describe('encodeWGSLFloatOrder and decodeWGSLFloatOrder', () => {
	it('orders IEEE-754 f32 values strictly from -Infinity through -0, +0, +Infinity to canonical NaN', () => {
		const ordered = [
			Number.NEGATIVE_INFINITY,
			-3.402_823_466_385_288_6e38,
			-1.5,
			-(2 ** -149),
			-0,
			0,
			2 ** -149,
			1.5,
			3.402_823_466_385_288_6e38,
			Number.POSITIVE_INFINITY,
			Number.NaN,
		]
		const keys = ordered.map((value) => encodeWGSLFloatOrder(value))
		expect(keys[0]).toBe(0x007f_ffff)
		expect(keys[4]).toBe(0x7fff_ffff)
		expect(keys[5]).toBe(0x8000_0000)
		expect(keys[9]).toBe(0xff80_0000)
		expect(keys[10]).toBe(0xffc0_0000)
		expect(keys.every((key, index) => index === 0 || key > requireValue(keys[index - 1]))).toBe(
			true,
		)
		const decoded = keys.map((key) => decodeWGSLFloatOrder(key))
		expect(Object.is(decoded[4], -0)).toBe(true)
		expect(Object.is(decoded[5], 0)).toBe(true)
		expect(Number.isNaN(decoded[10])).toBe(true)
		expect(decoded.slice(0, 10)).toStrictEqual(ordered.slice(0, 10))
	})

	it('refuses invalid values and bit patterns with ARGUMENT', () => {
		for (const bad of ['1', undefined, null, 1n]) {
			expect(() => Reflect.apply(encodeWGSLFloatOrder, undefined, [bad])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
		for (const badBits of [-1, 0x1_0000_0000, 0.5, Number.NaN]) {
			expect(() => decodeWGSLFloatOrder(badBits)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { bits: badBits },
				}),
			)
		}
	})
})

describe('computeWGSLPhilox', () => {
	it.for([
		{
			label: 'zero counter and zero key',
			counter: [0, 0, 0, 0] as const,
			key: [0, 0] as const,
			expected: [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8] as const,
		},
		{
			label: 'all-ones counter and key',
			counter: [0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff] as const,
			key: [0xffff_ffff, 0xffff_ffff] as const,
			expected: [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd] as const,
		},
		{
			label: 'pi-digits Random123 vector',
			counter: [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344] as const,
			key: [0xa409_3822, 0x299f_31d0] as const,
			expected: [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1] as const,
		},
	])('matches Random123 Philox4x32-10 KAT for $label', ({ counter, key, expected }) => {
		const output = computeWGSLPhilox(counter, key)
		expect(output).toStrictEqual(expected)
		expect(Object.isFrozen(output)).toBe(true)
	})

	it('refuses malformed counter or key tuples with ARGUMENT', () => {
		expect(() =>
			Reflect.apply(computeWGSLPhilox, undefined, [
				[0, 0, 0],
				[0, 0],
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(computeWGSLPhilox, undefined, [
				[-1, 0, 0, 0],
				[0, 0],
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(computeWGSLPhilox, undefined, [
				[0, 0, 0, 0],
				[0, 0x1_0000_0000],
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() => Reflect.apply(computeWGSLPhilox, undefined, [[0, 0, 0, 0], [0]])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('computeWGSLErf and computeWGSLErfc', () => {
	it('matches known reference values, preserves signed zero, and keeps odd and complementary symmetry', () => {
		expect(Object.is(computeWGSLErf(0), 0)).toBe(true)
		expect(Object.is(computeWGSLErf(-0), -0)).toBe(true)
		expect(computeWGSLErfc(0)).toBe(1)
		expect(computeWGSLErfc(-0)).toBe(1)
		expect(computeWGSLErf(Number.POSITIVE_INFINITY)).toBe(1)
		expect(computeWGSLErf(Number.NEGATIVE_INFINITY)).toBe(-1)
		expect(computeWGSLErfc(Number.POSITIVE_INFINITY)).toBe(0)
		expect(computeWGSLErfc(Number.NEGATIVE_INFINITY)).toBe(2)
		expect(Number.isNaN(computeWGSLErf(Number.NaN))).toBe(true)
		expect(Number.isNaN(computeWGSLErfc(Number.NaN))).toBe(true)
		expect(computeWGSLErf(2 ** -149)).toBeCloseTo(2 ** -149 * (2 / Math.sqrt(Math.PI)), 50)
		expect(computeWGSLErf(1)).toBeCloseTo(0.842_700_792_949_714_9, 14)
		expect(computeWGSLErf(0.468_75)).toBeCloseTo(0.492_613_473_217_937_9, 14)
		expect(computeWGSLErfc(1)).toBeCloseTo(0.157_299_207_050_285_13, 14)
		expect(computeWGSLErfc(4)).toBeCloseTo(1.541_725_790_028_002e-8, 22)
		expect(computeWGSLErfc(5)).toBeCloseTo(1.537_459_794_428_034_7e-12, 26)
		expect(computeWGSLErfc(10)).toBeCloseTo(2.088_487_583_762_544_6e-45, 58)
		expect(computeWGSLErfc(26.5)).toBeGreaterThan(2e-307)
		expect(computeWGSLErfc(27.5)).toBe(0)
		expect(computeWGSLErfc(-27.5)).toBe(2)
		const samples = [-3.5, -1.25, -0.3, 0.3, 0.468_75, 1.25, 3.5]
		expect(
			samples.every(
				(x) =>
					Math.abs(computeWGSLErf(-x) + computeWGSLErf(x)) < 1e-15 &&
					Math.abs(computeWGSLErf(x) + computeWGSLErfc(x) - 1) < 1e-14,
			),
		).toBe(true)
	})

	it.for(['1', undefined, null, 1n])('refuses non-number %s with ARGUMENT', (value) => {
		expect(() => Reflect.apply(computeWGSLErf, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
		expect(() => Reflect.apply(computeWGSLErfc, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
	})
})

describe('computeWGSLInverseErf', () => {
	it('inverts computeWGSLErf across the full domain and handles signed zero, endpoints, and out-of-range inputs', () => {
		expect(Object.is(computeWGSLInverseErf(0), 0)).toBe(true)
		expect(Object.is(computeWGSLInverseErf(-0), -0)).toBe(true)
		expect(computeWGSLInverseErf(1)).toBe(Number.POSITIVE_INFINITY)
		expect(computeWGSLInverseErf(-1)).toBe(Number.NEGATIVE_INFINITY)
		expect(Number.isNaN(computeWGSLInverseErf(1.000_1))).toBe(true)
		expect(Number.isNaN(computeWGSLInverseErf(-1.5))).toBe(true)
		expect(Number.isNaN(computeWGSLInverseErf(Number.POSITIVE_INFINITY))).toBe(true)
		expect(Number.isNaN(computeWGSLInverseErf(Number.NaN))).toBe(true)
		expect(computeWGSLInverseErf(0.5)).toBeCloseTo(0.476_936_276_204_469_9, 14)
		const points = [-0.999_9, -0.75, -0.1, -1e-12, 1e-12, 0.1, 0.5, 0.9, 0.999_9, 1 - 1e-12]
		const errors = points.map((y) => {
			const x = computeWGSLInverseErf(y)
			const back =
				Math.abs(y) > 0.5 ? Math.sign(y) * (1 - computeWGSLErfc(Math.abs(x))) : computeWGSLErf(x)
			return Math.abs(back - y) / Math.abs(y)
		})
		expect(errors.every((error) => error < 1e-14)).toBe(true)
	})

	it.for(['0.5', undefined, null, 1n])('refuses non-number %s with ARGUMENT', (value) => {
		expect(() => Reflect.apply(computeWGSLInverseErf, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
	})
})

describe('computeWGSLLogGamma', () => {
	it('matches exact factorials, half-integers, reflection, near-root values, Stirling tail, subnormals, and poles', () => {
		expect(computeWGSLLogGamma(1)).toBe(0)
		expect(computeWGSLLogGamma(2)).toBe(0)
		expect(computeWGSLLogGamma(0.25)).toBeCloseTo(Math.log(3.625_609_908_221_908), 13)
		expect(computeWGSLLogGamma(0.5)).toBeCloseTo(0.5 * Math.log(Math.PI), 14)
		expect(computeWGSLLogGamma(1.5)).toBeCloseTo(Math.log(0.5 * Math.sqrt(Math.PI)), 14)
		expect(computeWGSLLogGamma(3)).toBeCloseTo(Math.log(2), 14)
		expect(computeWGSLLogGamma(6)).toBeCloseTo(Math.log(120), 13)
		expect(computeWGSLLogGamma(10)).toBeCloseTo(Math.log(362_880), 13)
		expect(computeWGSLLogGamma(-0.5)).toBeCloseTo(Math.log(2 * Math.sqrt(Math.PI)), 14)
		expect(computeWGSLLogGamma(-2.5)).toBeCloseTo(Math.log((8 / 15) * Math.sqrt(Math.PI)), 14)
		const nearOneDelta = 1 + 1e-6 - 1
		expect(computeWGSLLogGamma(1 + 1e-6)).toBeCloseTo(
			-0.577_215_664_901_532_9 * nearOneDelta +
				((Math.PI * Math.PI) / 12) * nearOneDelta * nearOneDelta,
			15,
		)
		const nearTwoDelta = 2 + 1e-6 - 2
		expect(computeWGSLLogGamma(2 + 1e-6)).toBeCloseTo(
			0.422_784_335_098_467_1 * nearTwoDelta +
				((Math.PI * Math.PI) / 12 - 0.5) * nearTwoDelta * nearTwoDelta,
			15,
		)
		expect(computeWGSLLogGamma(1e10)).toBeCloseTo(
			(1e10 - 0.5) * Math.log(1e10) - 1e10 + 0.5 * Math.log(2 * Math.PI),
			4,
		)
		expect(computeWGSLLogGamma(2 ** -149)).toBeCloseTo(-Math.log(2 ** -149), 12)
		expect(computeWGSLLogGamma(-(2 ** -149))).toBeCloseTo(-Math.log(2 ** -149), 12)
		expect(
			[0, -0, -1, -2, -100, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY].map(
				computeWGSLLogGamma,
			),
		).toStrictEqual([
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
			Number.POSITIVE_INFINITY,
		])
		expect(Number.isNaN(computeWGSLLogGamma(Number.NaN))).toBe(true)
	})

	it.for(['1', undefined, null, 1n])('refuses non-number %s with ARGUMENT', (value) => {
		expect(() => Reflect.apply(computeWGSLLogGamma, undefined, [value])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { value } }),
		)
	})
})

describe('divideWGSLComplex', () => {
	it('divides standard, overflow-prone, underflow-prone, and infinite complex pairs into frozen tuples', () => {
		const simple = divideWGSLComplex([4, 2], [1, 1])
		expect(simple).toStrictEqual([3, -1])
		expect(Object.isFrozen(simple)).toBe(true)
		expect(divideWGSLComplex([1, 0], [0, 1])).toStrictEqual([0, -1])
		expect(divideWGSLComplex([1e308, 1e308], [1e308, 1e308])).toStrictEqual([1, 0])
		expect(divideWGSLComplex([1e308, 1e308], [2, 2])).toStrictEqual([5e307, 0])
		expect(divideWGSLComplex([1e-308, 1e-308], [1e-308, 1e-308])).toStrictEqual([1, 0])
		expect(
			divideWGSLComplex([1, 2], [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY]),
		).toStrictEqual([0, 0])
		expect(divideWGSLComplex([1, -2], [0, 0])).toStrictEqual([
			Number.POSITIVE_INFINITY,
			Number.NEGATIVE_INFINITY,
		])
		expect(divideWGSLComplex([Number.NaN, 1], [1, 0]).every(Number.isNaN)).toBe(true)
	})

	it('refuses malformed or sparse complex tuples with ARGUMENT', () => {
		const sparse = new Array<number>(2)
		for (const [left, right] of [
			[[1], [1, 1]],
			[
				[1, 2, 3],
				[1, 1],
			],
			[sparse, [1, 1]],
			[
				['1', 2],
				[1, 1],
			],
			[[1, 2], [1]],
			[[1, 2], sparse],
			[
				[1, 2],
				[1, null],
			],
			['12', [1, 1]],
		]) {
			expect(() => Reflect.apply(divideWGSLComplex, undefined, [left, right])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('multiplyWGSLQuaternion and rotateWGSLVector', () => {
	it('follows Hamilton basis rules and rotates 3D vectors accurately into frozen tuples', () => {
		const ij = multiplyWGSLQuaternion([1, 0, 0, 0], [0, 1, 0, 0])
		expect(ij).toStrictEqual([0, 0, 1, 0])
		expect(Object.isFrozen(ij)).toBe(true)
		expect(multiplyWGSLQuaternion([0, 1, 0, 0], [1, 0, 0, 0])).toStrictEqual([0, 0, -1, 0])
		expect(multiplyWGSLQuaternion([0, 1, 0, 0], [0, 0, 1, 0])).toStrictEqual([1, 0, 0, 0])
		expect(multiplyWGSLQuaternion([0, 0, 1, 0], [1, 0, 0, 0])).toStrictEqual([0, 1, 0, 0])
		expect(multiplyWGSLQuaternion([1, 0, 0, 0], [1, 0, 0, 0])).toStrictEqual([0, 0, 0, -1])

		const identity = rotateWGSLVector([0, 0, 0, 1], [1, 2, 3])
		expect(identity).toStrictEqual([1, 2, 3])
		expect(Object.isFrozen(identity)).toBe(true)

		const s = Math.SQRT1_2
		const rotZ90 = rotateWGSLVector([0, 0, s, s], [1, 0, 0])
		expect(rotZ90[0]).toBeCloseTo(0, 14)
		expect(rotZ90[1]).toBeCloseTo(1, 14)
		expect(rotZ90[2]).toBeCloseTo(0, 14)

		const rotX180 = rotateWGSLVector([1, 0, 0, 0], [1, 2, 3])
		expect(rotX180).toStrictEqual([1, -2, -3])

		const composed = multiplyWGSLQuaternion([0, 0, s, s], [s, 0, 0, s])
		const seq = rotateWGSLVector([0, 0, s, s], rotateWGSLVector([s, 0, 0, s], [1, 2, 3]))
		const direct = rotateWGSLVector(composed, [1, 2, 3])
		expect(direct[0]).toBeCloseTo(seq[0], 13)
		expect(direct[1]).toBeCloseTo(seq[1], 13)
		expect(direct[2]).toBeCloseTo(seq[2], 13)
	})

	it('refuses malformed or sparse quaternion and vector tuples with ARGUMENT', () => {
		const sparse4 = new Array<number>(4)
		const sparse3 = new Array<number>(3)
		for (const [left, right] of [
			[
				[1, 0, 0],
				[0, 0, 0, 1],
			],
			[sparse4, [0, 0, 0, 1]],
			[
				[0, 0, 0, 1],
				[1, 2, 3, '4'],
			],
			[[0, 0, 0, 1], null],
		]) {
			expect(() => Reflect.apply(multiplyWGSLQuaternion, undefined, [left, right])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
		for (const [rotation, vector] of [
			[
				[0, 0, 1],
				[1, 2, 3],
			],
			[sparse4, [1, 2, 3]],
			[
				[0, 0, 0, 1],
				[1, 2],
			],
			[[0, 0, 0, 1], sparse3],
			[
				[0, 0, 0, 1],
				[1, '2', 3],
			],
		]) {
			expect(() => Reflect.apply(rotateWGSLVector, undefined, [rotation, vector])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('invertWGSLMatrix3', () => {
	it('inverts column-major 3x3 matrices so M * M^-1 equals identity and freezes the result', () => {
		const diag = invertWGSLMatrix3([2, 0, 0, 0, 4, 0, 0, 0, 8])
		expect(diag).toStrictEqual([0.5, 0, 0, 0, 0.25, 0, 0, 0, 0.125])
		expect(Object.isFrozen(diag)).toBe(true)

		// Column-major [[1, 2, 3], [0, 1, 4], [5, 6, 0]] (det = 1)
		const m: readonly [number, number, number, number, number, number, number, number, number] = [
			1, 0, 5, 2, 1, 6, 3, 4, 0,
		]
		const inv = invertWGSLMatrix3(m)
		expect(inv).toStrictEqual([-24, 20, -5, 18, -15, 4, 5, -4, 1])

		const singular = invertWGSLMatrix3([1, 2, 3, 2, 4, 6, 3, 6, 9])
		expect(singular.some((entry) => !Number.isFinite(entry))).toBe(true)
	})

	it('refuses malformed or sparse 9-tuples with ARGUMENT', () => {
		const sparse = new Array<number>(9)
		for (const bad of [[1, 0, 0, 0, 1, 0, 0, 0], sparse, [1, 0, 0, 0, '1', 0, 0, 0, 1], null]) {
			expect(() => Reflect.apply(invertWGSLMatrix3, undefined, [bad])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('encodeWGSLMorton2, decodeWGSLMorton2, encodeWGSLMorton3, and decodeWGSLMorton3', () => {
	it('round-trips 2D and 3D coordinates including all boundary extremes', () => {
		expect(encodeWGSLMorton2(0, 0)).toBe(0)
		expect(encodeWGSLMorton2(1, 0)).toBe(1)
		expect(encodeWGSLMorton2(0, 1)).toBe(2)
		expect(encodeWGSLMorton2(1, 2)).toBe(9)
		expect(encodeWGSLMorton2(0xffff, 0)).toBe(0x5555_5555)
		expect(encodeWGSLMorton2(0, 0xffff)).toBe(0xaaaa_aaaa)
		expect(encodeWGSLMorton2(0xffff, 0xffff)).toBe(0xffff_ffff)
		const d2 = decodeWGSLMorton2(0xffff_ffff)
		expect(d2).toStrictEqual([0xffff, 0xffff])
		expect(Object.isFrozen(d2)).toBe(true)
		expect(
			[
				[0, 0],
				[1, 2],
				[1234, 56_789],
				[65_535, 0],
				[0, 65_535],
				[65_535, 65_535],
			].every(([x, y]) => {
				const [rx, ry] = decodeWGSLMorton2(encodeWGSLMorton2(x ?? 0, y ?? 0))
				return rx === x && ry === y
			}),
		).toBe(true)

		expect(encodeWGSLMorton3(0, 0, 0)).toBe(0)
		expect(encodeWGSLMorton3(1, 0, 0)).toBe(1)
		expect(encodeWGSLMorton3(0, 1, 0)).toBe(2)
		expect(encodeWGSLMorton3(0, 0, 1)).toBe(4)
		expect(encodeWGSLMorton3(1, 2, 3)).toBe(53)
		expect(encodeWGSLMorton3(0x3ff, 0x3ff, 0x3ff)).toBe(0x3fff_ffff)
		const d3 = decodeWGSLMorton3(0xffff_ffff)
		expect(d3).toStrictEqual([0x3ff, 0x3ff, 0x3ff])
		expect(Object.isFrozen(d3)).toBe(true)
		expect(
			[
				[0, 0, 0],
				[1, 2, 3],
				[512, 255, 1023],
				[1023, 0, 0],
				[0, 1023, 0],
				[0, 0, 1023],
			].every(([x, y, z]) => {
				const [rx, ry, rz] = decodeWGSLMorton3(encodeWGSLMorton3(x ?? 0, y ?? 0, z ?? 0))
				return rx === x && ry === y && rz === z
			}),
		).toBe(true)
	})

	it('refuses -0, out-of-range integers, fractions, and non-numbers with ARGUMENT', () => {
		for (const bad of [-0, -1, 65_536, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => encodeWGSLMorton2(bad, 0)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
			expect(() => encodeWGSLMorton2(0, bad)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
		for (const bad of [-0, -1, 1024, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => encodeWGSLMorton3(bad, 0, 0)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
			expect(() => encodeWGSLMorton3(0, bad, 0)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
			expect(() => encodeWGSLMorton3(0, 0, bad)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
		for (const badCode of [-0, -1, 0x1_0000_0000, 0.5, Number.NaN]) {
			expect(() => decodeWGSLMorton2(badCode)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { code: badCode },
				}),
			)
			expect(() => decodeWGSLMorton3(badCode)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { code: badCode },
				}),
			)
		}
	})
})

describe('encodeWGSLDouble and decodeWGSLDouble', () => {
	it('preserves ~48 bits of precision, signed zero, subnormals, infinities, NaN, and f32 overflow cleanly', () => {
		const piPair = encodeWGSLDouble(Math.PI)
		expect(Object.isFrozen(piPair)).toBe(true)
		expect(isWGSLFloatPair(piPair)).toBe(true)
		expect(Math.abs(decodeWGSLDouble(piPair) - Math.PI)).toBeLessThan(1e-14)

		const negZero = encodeWGSLDouble(-0)
		expect(Object.is(negZero.head, -0)).toBe(true)
		expect(Object.is(decodeWGSLDouble(negZero), -0)).toBe(true)
		expect(Object.is(decodeWGSLDouble(encodeWGSLDouble(0)), 0)).toBe(true)
		expect(decodeWGSLDouble(encodeWGSLDouble(2 ** -149))).toBe(2 ** -149)

		const inf = encodeWGSLDouble(Number.POSITIVE_INFINITY)
		expect(inf).toStrictEqual({ head: Number.POSITIVE_INFINITY, tail: 0 })
		expect(decodeWGSLDouble(inf)).toBe(Number.POSITIVE_INFINITY)
		expect(decodeWGSLDouble(encodeWGSLDouble(Number.NEGATIVE_INFINITY))).toBe(
			Number.NEGATIVE_INFINITY,
		)
		expect(Number.isNaN(decodeWGSLDouble(encodeWGSLDouble(Number.NaN)))).toBe(true)

		const overflow = encodeWGSLDouble(1e39)
		expect(overflow).toStrictEqual({ head: Number.POSITIVE_INFINITY, tail: 0 })
		expect(isWGSLFloatPair(overflow)).toBe(true)
	})

	it('refuses non-numbers on encode and out-of-range or malformed pairs on decode with ARGUMENT', () => {
		for (const bad of ['1', undefined, null, 1n]) {
			expect(() => Reflect.apply(encodeWGSLDouble, undefined, [bad])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
		for (const badPair of [
			{ head: 3.402_823_5e38, tail: 0 },
			{ head: 0, tail: -1e39 },
			{ head: 1, tail: 0, extra: 1 },
			{ head: 1 },
			null,
			[1, 0],
		]) {
			expect(() => Reflect.apply(decodeWGSLDouble, undefined, [badPair])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('widenWGSLE4M3 and narrowWGSLE4M3', () => {
	it.for([
		{ value: 0, bits: 0x00 },
		{ value: -0, bits: 0x80 },
		{ value: 2 ** -9, bits: 0x01 },
		{ value: 7 * 2 ** -9, bits: 0x07 },
		{ value: 2 ** -6, bits: 0x08 },
		{ value: 1, bits: 0x38 },
		{ value: -1, bits: 0xb8 },
		{ value: 416, bits: 0x7d },
		{ value: 431.9, bits: 0x7d },
		{ value: 432, bits: 0x7e },
		{ value: 448, bits: 0x7e },
		{ value: 449, bits: 0x7e },
		{ value: -448, bits: 0xfe },
		{ value: Number.POSITIVE_INFINITY, bits: 0x7e },
		{ value: Number.NEGATIVE_INFINITY, bits: 0xfe },
		{ value: Number.NaN, bits: 0x7f },
		{ value: 2 ** -10, bits: 0x00 },
		{ value: -(2 ** -10), bits: 0x80 },
		{ value: 2 ** -10 + 2 ** -20, bits: 0x01 },
		{ value: 3 * 2 ** -10, bits: 0x02 },
		{ value: 15 * 2 ** -10, bits: 0x08 },
	])('narrows $value to OCP E4M3FN byte $bits', ({ value, bits }) => {
		expect(narrowWGSLE4M3(value)).toBe(bits)
	})

	it('round-trips all 256 OCP E4M3FN bit patterns with NaN canonicalizing to 0x7f', () => {
		expect(Object.is(widenWGSLE4M3(0x00), 0)).toBe(true)
		expect(Object.is(widenWGSLE4M3(0x80), -0)).toBe(true)
		expect(widenWGSLE4M3(0x7e)).toBe(448)
		expect(widenWGSLE4M3(0xfe)).toBe(-448)
		expect(Number.isNaN(widenWGSLE4M3(0x7f))).toBe(true)
		expect(Number.isNaN(widenWGSLE4M3(0xff))).toBe(true)
		const mismatches = Array.from({ length: 256 }, (_, bits) => bits).filter((bits) => {
			const expected = bits === 0x7f || bits === 0xff ? 0x7f : bits
			return narrowWGSLE4M3(widenWGSLE4M3(bits)) !== expected
		})
		expect(mismatches).toStrictEqual([])
	})

	it('refuses -0, out-of-range bits, and non-numbers with ARGUMENT', () => {
		for (const badBits of [-0, -1, 256, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => widenWGSLE4M3(badBits)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { bits: badBits },
				}),
			)
		}
		for (const badValue of ['1', undefined, null, 1n]) {
			expect(() => Reflect.apply(narrowWGSLE4M3, undefined, [badValue])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('widenWGSLE5M2 and narrowWGSLE5M2', () => {
	it.for([
		{ value: 0, bits: 0x00 },
		{ value: -0, bits: 0x80 },
		{ value: 2 ** -16, bits: 0x01 },
		{ value: 3 * 2 ** -16, bits: 0x03 },
		{ value: 2 ** -14, bits: 0x04 },
		{ value: 1, bits: 0x3c },
		{ value: -1, bits: 0xbc },
		{ value: 57_344, bits: 0x7b },
		{ value: 61_439, bits: 0x7b },
		{ value: 61_440, bits: 0x7c },
		{ value: -61_440, bits: 0xfc },
		{ value: Number.POSITIVE_INFINITY, bits: 0x7c },
		{ value: Number.NEGATIVE_INFINITY, bits: 0xfc },
		{ value: Number.NaN, bits: 0x7e },
		{ value: 2 ** -17, bits: 0x00 },
		{ value: -(2 ** -17), bits: 0x80 },
		{ value: 2 ** -17 + 2 ** -25, bits: 0x01 },
		{ value: 3 * 2 ** -17, bits: 0x02 },
		{ value: 7 * 2 ** -17, bits: 0x04 },
	])('narrows $value to OCP E5M2 byte $bits', ({ value, bits }) => {
		expect(narrowWGSLE5M2(value)).toBe(bits)
	})

	it('round-trips all 256 OCP E5M2 bit patterns with NaN canonicalizing to 0x7e', () => {
		expect(Object.is(widenWGSLE5M2(0x00), 0)).toBe(true)
		expect(Object.is(widenWGSLE5M2(0x80), -0)).toBe(true)
		expect(widenWGSLE5M2(0x7b)).toBe(57_344)
		expect(widenWGSLE5M2(0x7c)).toBe(Number.POSITIVE_INFINITY)
		expect(widenWGSLE5M2(0xfc)).toBe(Number.NEGATIVE_INFINITY)
		expect(Number.isNaN(widenWGSLE5M2(0x7d))).toBe(true)
		expect(Number.isNaN(widenWGSLE5M2(0x7e))).toBe(true)
		expect(Number.isNaN(widenWGSLE5M2(0xff))).toBe(true)
		const mismatches = Array.from({ length: 256 }, (_, bits) => bits).filter((bits) => {
			const nan = (bits & 0x7c) === 0x7c && (bits & 0x03) !== 0
			return narrowWGSLE5M2(widenWGSLE5M2(bits)) !== (nan ? 0x7e : bits)
		})
		expect(mismatches).toStrictEqual([])
	})

	it('refuses -0, out-of-range bits, and non-numbers with ARGUMENT', () => {
		for (const badBits of [-0, -1, 256, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => widenWGSLE5M2(badBits)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { bits: badBits },
				}),
			)
		}
		for (const badValue of ['1', undefined, null, 1n]) {
			expect(() => Reflect.apply(narrowWGSLE5M2, undefined, [badValue])).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})
})

describe('sampleWGSLHalton, sampleWGSLPlastic2, and sampleWGSLSobol2', () => {
	it('produces known low-discrepancy points and stays strictly inside [0, 1) at 0xffffffff', () => {
		expect([0, 1, 2, 3, 4].map((index) => sampleWGSLHalton(index, 2))).toStrictEqual([
			0, 0.5, 0.25, 0.75, 0.125,
		])
		expect(sampleWGSLHalton(1, 3)).toBeCloseTo(1 / 3, 15)
		expect(sampleWGSLHalton(2, 3)).toBeCloseTo(2 / 3, 15)
		expect(sampleWGSLHalton(3, 3)).toBeCloseTo(1 / 9, 15)
		expect(sampleWGSLHalton(4, 3)).toBeCloseTo(4 / 9, 15)
		expect(sampleWGSLHalton(1, 5)).toBe(0.2)
		expect(sampleWGSLHalton(0xffff_ffff, 2)).toBe(0.999_999_940_395_355_2)
		expect(sampleWGSLHalton(3 ** 20 - 1, 3)).toBe(0.999_999_940_395_355_2)
		expect(
			[2, 3, 5, 7, 11].every((base) => {
				const sample = sampleWGSLHalton(0xffff_ffff, base)
				return sample >= 0 && sample < 1
			}),
		).toBe(true)

		const p0 = sampleWGSLPlastic2(0)
		expect(p0).toStrictEqual([0.5, 0.5])
		expect(Object.isFrozen(p0)).toBe(true)
		const pMax = sampleWGSLPlastic2(0xffff_ffff)
		expect(pMax[0]).toBeGreaterThanOrEqual(0)
		expect(pMax[0]).toBeLessThan(1)
		expect(pMax[1]).toBeGreaterThanOrEqual(0)
		expect(pMax[1]).toBeLessThan(1)
		expect(
			[0, 1, 2, 17, 1024, 0xffff_ffff].every((index) => {
				const [x, y] = sampleWGSLPlastic2(index)
				return (
					x >= 0 &&
					x < 1 &&
					y >= 0 &&
					y < 1 &&
					Number.isInteger(x * 16_777_216) &&
					Number.isInteger(y * 16_777_216)
				)
			}),
		).toBe(true)

		const sobolFirst8 = [0, 1, 2, 3, 4, 5, 6, 7].map(sampleWGSLSobol2)
		expect(sobolFirst8).toStrictEqual([
			[0, 0],
			[0.5, 0.5],
			[0.25, 0.75],
			[0.75, 0.25],
			[0.125, 0.625],
			[0.625, 0.125],
			[0.375, 0.375],
			[0.875, 0.875],
		])
		expect(Object.isFrozen(sobolFirst8[0])).toBe(true)
		const sMax = sampleWGSLSobol2(0xffff_ffff)
		expect(sMax[0]).toBe(0.999_999_940_395_355_2)
		expect(sMax[1]).toBeGreaterThanOrEqual(0)
		expect(sMax[1]).toBeLessThan(1)
	})

	it('refuses -0, negative indices, out-of-range u32 values, and bases below 2 with ARGUMENT', () => {
		for (const badIndex of [-0, -1, 0x1_0000_0000, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
			expect(() => sampleWGSLHalton(badIndex, 2)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { index: badIndex },
				}),
			)
			expect(() => sampleWGSLPlastic2(badIndex)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { index: badIndex },
				}),
			)
			expect(() => sampleWGSLSobol2(badIndex)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { index: badIndex },
				}),
			)
		}
		for (const badBase of [-0, 0, 1, -2, 2.5, 0x1_0000_0000, Number.NaN]) {
			expect(() => sampleWGSLHalton(1, badBase)).toThrow(
				expect.objectContaining({
					name: 'WGSLError',
					code: 'ARGUMENT',
					context: { base: badBase },
				}),
			)
		}
	})

	it('evaluates Wave W1 CPU twins for activation, affine composition, and Hadamard transform', () => {
		expect(computeWGSLSilu(0)).toBe(0)
		expect(computeWGSLSilu(-120)).toBe(0)
		expect(computeWGSLSilu(90)).toBe(90)
		expect(Number.isNaN(computeWGSLSilu(Number.NaN))).toBe(true)
		expect(computeWGSLSwiglu(90, 2)).toBe(180)
		expect(computeWGSLGelu(0)).toBe(0)
		expect(computeWGSLGelu(-20)).toBe(0)
		expect(computeWGSLGelu(20)).toBe(20)
		expect(computeWGSLGeluTanh(0)).toBe(0)
		expect(computeWGSLGeluTanh(-20)).toBe(0)
		expect(computeWGSLGeluTanh(20)).toBe(20)
		expect(Math.abs(computeWGSLGelu(1.25) - 1.117_937_8)).toBeLessThan(1e-5)
		expect(
			Math.abs(
				computeWGSLGeluTanh(1.25) -
					0.5 * 1.25 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (1.25 + 0.044_715 * 1.25 ** 3))),
			),
		).toBeLessThan(1e-5)

		const composed = computeWGSLAffine({ scale: 2, shift: 1 }, { scale: 3, shift: 4 })
		expect(composed).toStrictEqual({ scale: 6, shift: 7 })
		expect(Object.isFrozen(composed)).toBe(true)
		expect(computeWGSLAffine({ scale: 3, shift: 4 }, { scale: 2, shift: 1 })).toStrictEqual({
			scale: 6,
			shift: 9,
		})

		const raw = computeWGSLHadamard([1, 2, 3, 4], false)
		expect(raw).toStrictEqual([10, -2, -4, 0])
		expect(Object.isFrozen(raw)).toBe(true)
		const input = [1.5, -0.75, 2.25, 0.5, -1.25, 3, -0.25, 0.75]
		const transformed = computeWGSLHadamard(input)
		const restored = computeWGSLHadamard(transformed)
		for (let i = 0; i < input.length; i += 1) {
			expect(Math.abs((restored[i] ?? 0) - (input[i] ?? 0))).toBeLessThan(1e-6)
		}

		for (const badValues of [[], [1], [1, 2, 3], [1, 'x']]) {
			expect(() => Reflect.apply(computeWGSLHadamard, undefined, [badValues])).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() => Reflect.apply(computeWGSLSilu, undefined, ['bad'])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() =>
			Reflect.apply(computeWGSLAffine, undefined, [null, { scale: 1, shift: 0 }]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// Wave W1 edge cases & argument rejections (NaN, ±Infinity, -0, guard boundaries, invalid args)
		expect(Object.is(computeWGSLSilu(-0), -0)).toBe(true)
		expect(computeWGSLSilu(-88)).toBeLessThan(0)
		expect(computeWGSLSilu(-104.1)).toBe(0)
		expect(computeWGSLSilu(88.9)).toBeCloseTo(Math.fround(88.9), 5)
		expect(computeWGSLSilu(89)).toBe(Math.fround(89))
		expect(computeWGSLSilu(Number.NEGATIVE_INFINITY)).toBe(0)
		expect(computeWGSLSilu(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)

		expect(Object.is(computeWGSLSwiglu(-0, 3), -0)).toBe(true)
		expect(Number.isNaN(computeWGSLSwiglu(Number.NaN, 2))).toBe(true)
		expect(computeWGSLSwiglu(Number.NEGATIVE_INFINITY, 2)).toBe(0)
		expect(computeWGSLSwiglu(Number.POSITIVE_INFINITY, 2)).toBe(Number.POSITIVE_INFINITY)

		expect(Object.is(computeWGSLGelu(-0), -0)).toBe(true)
		expect(computeWGSLGelu(-14.3)).toBe(0)
		expect(computeWGSLGelu(14.3)).toBe(Math.fround(14.3))
		expect(Number.isNaN(computeWGSLGelu(Number.NaN))).toBe(true)
		expect(computeWGSLGelu(Number.NEGATIVE_INFINITY)).toBe(0)
		expect(computeWGSLGelu(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)

		expect(Object.is(computeWGSLGeluTanh(-0), -0)).toBe(true)
		expect(computeWGSLGeluTanh(-10)).toBeLessThan(0)
		expect(computeWGSLGeluTanh(-15.1)).toBe(0)
		expect(computeWGSLGeluTanh(15)).toBe(15)
		expect(computeWGSLGeluTanh(15.1)).toBe(Math.fround(15.1))
		expect(Number.isNaN(computeWGSLGeluTanh(Number.NaN))).toBe(true)
		expect(computeWGSLGeluTanh(Number.NEGATIVE_INFINITY)).toBe(0)
		expect(computeWGSLGeluTanh(Number.POSITIVE_INFINITY)).toBe(Number.POSITIVE_INFINITY)

		expect(() => Reflect.apply(computeWGSLHadamard, undefined, [[1, 2], 'x'])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		for (const [fn, args] of [
			[computeWGSLSwiglu, ['bad', 1]],
			[computeWGSLSwiglu, [1, 'bad']],
			[computeWGSLGelu, ['bad']],
			[computeWGSLGeluTanh, ['bad']],
			[computeWGSLAffine, [{ scale: 1 }, { scale: 1, shift: 0 }]],
			[computeWGSLAffine, [{ scale: 1, shift: 0 }, { shift: 2 }]],
			[
				computeWGSLAffine,
				[
					{ scale: '1', shift: 0 },
					{ scale: 1, shift: 0 },
				],
			],
		] as const) {
			expect(() => Reflect.apply(fn, undefined, [...args])).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}

		expect(renderWGSLMonoidShuffle('exp', 'subgroupShuffleXor', 'acc', 'stride')).toBe(
			'OnlineExp(subgroupShuffleXor(acc.peak, stride), subgroupShuffleXor(acc.mass, stride))',
		)
		expect(renderWGSLMonoidShuffle('moments', 'subgroupShuffleUp', 'sgIncl', 'delta')).toBe(
			'OnlineMoments(subgroupShuffleUp(sgIncl.count, delta), subgroupShuffleUp(sgIncl.mean, delta), subgroupShuffleUp(sgIncl.square, delta))',
		)
		expect(renderWGSLMonoidShuffle('compensated', 'subgroupShuffleUp', 'baseIncl', '1u')).toBe(
			'CompensatedSum(subgroupShuffleUp(baseIncl.sum, 1u), subgroupShuffleUp(baseIncl.error, 1u))',
		)
		expect(renderWGSLMonoidShuffle('affine', 'subgroupShuffle', 'state', 'revLane')).toBe(
			'AffineState(subgroupShuffle(state.scale, revLane), subgroupShuffle(state.shift, revLane))',
		)
		expect(() =>
			Reflect.apply(renderWGSLMonoidShuffle, undefined, ['invalid', 'subgroupShuffle', 's', '0u']),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(renderWGSLMonoidShuffle, undefined, ['affine', '', 's', '0u']),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(renderWGSLMonoidShuffle, undefined, ['affine', 'subgroupShuffle', '', '0u']),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(renderWGSLMonoidShuffle, undefined, ['affine', 'subgroupShuffle', 's', '']),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})

	it('evaluates Wave W2a CPU twins for contractive decay, Fourier DFT, and Polar Express orthogonalization', () => {
		// Contractive decay composition & associativity
		const d1 = { decay: -0.25, shift: 1.5 }
		const d2 = { decay: -0.75, shift: -0.5 }
		const d3 = { decay: -0.5, shift: 0.25 }
		const d12 = computeWGSLDecay(d1, d2)
		expect(Object.isFrozen(d12)).toBe(true)
		expect(d12.decay).toBeCloseTo(-1, 6)
		expect(d12.shift).toBeCloseTo(Math.exp(-0.75) * 1.5 - 0.5, 5)
		const assocL = computeWGSLDecay(computeWGSLDecay(d1, d2), d3)
		const assocR = computeWGSLDecay(d1, computeWGSLDecay(d2, d3))
		expect(Math.abs(assocL.decay - assocR.decay)).toBeLessThan(1e-6)
		expect(Math.abs(assocL.shift - assocR.shift)).toBeLessThan(1e-6)
		expect(computeWGSLDecay({ decay: 0, shift: 2 }, { decay: 0, shift: 3 })).toStrictEqual({
			decay: 0,
			shift: 5,
		})
		expect(computeWGSLDecay({ decay: -200, shift: 1e30 }, { decay: -200, shift: 2 })).toStrictEqual(
			{
				decay: -400,
				shift: 2,
			},
		)
		expect(
			computeWGSLDecay({ decay: -1000, shift: 1e30 }, { decay: -1000, shift: 4 }),
		).toStrictEqual({
			decay: -2000,
			shift: 4,
		})
		expect(
			computeWGSLDecay(
				{ decay: Number.NEGATIVE_INFINITY, shift: Number.POSITIVE_INFINITY },
				{ decay: -150, shift: 3 },
			),
		).toStrictEqual({ decay: Number.NEGATIVE_INFINITY, shift: 3 })
		expect(
			Number.isNaN(
				computeWGSLDecay({ decay: -1, shift: Number.NaN }, { decay: -150, shift: 3 }).shift,
			),
		).toBe(true)
		expect(() => computeWGSLDecay({ decay: 0.1, shift: 0 }, { decay: -1, shift: 0 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => computeWGSLDecay({ decay: -1, shift: 0 }, { decay: 0.01, shift: 0 })).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() =>
			computeWGSLDecay({ decay: Number.NaN, shift: 1 }, { decay: -1, shift: 0 }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			computeWGSLDecay({ decay: -1, shift: 0 }, { decay: Number.NaN, shift: 0 }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			computeWGSLDecay({ decay: Number.POSITIVE_INFINITY, shift: 1 }, { decay: -1, shift: 0 }),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// Fourier direction-sensitive impulse check + naive O(N^2) DFT reference + unitary roundtrip & Parseval
		const impulse = [
			[0, 0],
			[1, 0],
			[0, 0],
			[0, 0],
		] as const
		const impulseFwd = computeWGSLFourier(impulse, false, false)
		const impulseFwdExpected = [
			[1, 0],
			[0, -1],
			[-1, 0],
			[0, 1],
		] as const
		const impulseInv = computeWGSLFourier(impulse, true, false)
		const impulseInvExpected = [
			[0.25, 0],
			[0, 0.25],
			[-0.25, 0],
			[0, -0.25],
		] as const
		for (let i = 0; i < 4; i += 1) {
			const [fr, fi] = requireValue(impulseFwd[i])
			const [efr, efi] = requireValue(impulseFwdExpected[i])
			expect(Math.abs(fr - efr)).toBeLessThan(1e-6)
			expect(Math.abs(fi - efi)).toBeLessThan(1e-6)
			const [ir, ii] = requireValue(impulseInv[i])
			const [eir, eii] = requireValue(impulseInvExpected[i])
			expect(Math.abs(ir - eir)).toBeLessThan(1e-6)
			expect(Math.abs(ii - eii)).toBeLessThan(1e-6)
		}
		for (const n of [2, 4, 8, 16, 64] as const) {
			const signal = Array.from(
				{ length: n },
				(_, k) =>
					[Math.fround(Math.sin(k * 0.7) + 0.25), Math.fround(Math.cos(k * 1.1) - 0.5)] as const,
			)
			for (const inverse of [false, true] as const) {
				for (const normalized of [true, false] as const) {
					const actual = computeWGSLFourier(signal, inverse, normalized)
					const scale = normalized ? 1 / Math.sqrt(n) : inverse ? 1 / n : 1
					const sign = inverse ? 1 : -1
					for (let k = 0; k < n; k += 1) {
						let sumRe = 0
						let sumIm = 0
						for (let j = 0; j < n; j += 1) {
							const angle = sign * ((2 * Math.PI * k * j) / n)
							const cosA = Math.cos(angle)
							const sinA = Math.sin(angle)
							const [xRe, xIm] = requireValue(signal[j])
							sumRe += xRe * cosA - xIm * sinA
							sumIm += xRe * sinA + xIm * cosA
						}
						const [actRe, actIm] = requireValue(actual[k])
						expect(Math.abs(actRe - sumRe * scale)).toBeLessThan(1e-4)
						expect(Math.abs(actIm - sumIm * scale)).toBeLessThan(1e-4)
					}
				}
			}
			const spectrum = computeWGSLFourier(signal, false, true)
			expect(Object.isFrozen(spectrum)).toBe(true)
			expect(Object.isFrozen(spectrum[0])).toBe(true)
			const inEnergy = signal.reduce((acc, [re, im]) => acc + re * re + im * im, 0)
			const outEnergy = spectrum.reduce((acc, [re, im]) => acc + re * re + im * im, 0)
			expect(Math.abs(outEnergy - inEnergy)).toBeLessThan(1e-4)
			const recovered = computeWGSLFourier(spectrum, true, true)
			for (let i = 0; i < n; i += 1) {
				expect(Math.abs((recovered[i]?.[0] ?? 0) - (signal[i]?.[0] ?? 0))).toBeLessThan(1e-5)
				expect(Math.abs((recovered[i]?.[1] ?? 0) - (signal[i]?.[1] ?? 0))).toBeLessThan(1e-5)
			}
			const rawSpec = computeWGSLFourier(signal, false, false)
			const rawRec = computeWGSLFourier(rawSpec, true, false)
			for (let i = 0; i < n; i += 1) {
				expect(Math.abs((rawRec[i]?.[0] ?? 0) - (signal[i]?.[0] ?? 0))).toBeLessThan(1e-5)
				expect(Math.abs((rawRec[i]?.[1] ?? 0) - (signal[i]?.[1] ?? 0))).toBeLessThan(1e-5)
			}
		}
		expect(() => Reflect.apply(computeWGSLFourier, undefined, [[], false, true])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() =>
			Reflect.apply(computeWGSLFourier, undefined, [
				[
					[1, 0],
					[0, 1],
					[0, 0],
				],
				false,
				true,
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(computeWGSLFourier, undefined, [
				[
					[1, 'x'],
					[0, 1],
				],
				false,
				true,
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() =>
			Reflect.apply(computeWGSLFourier, undefined, [
				[
					[1, 0],
					[0, 1],
				],
				'no',
				true,
			]),
		).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))

		// Polar Express scalar residual check <= 3 ULP at 7 stages and 0 ULP at 8 stages
		for (const [stages, maxUlpBound] of [
			[7, 2.5e-7],
			[8, 1e-7],
		] as const) {
			let maxErr = 0
			for (let i = 0; i <= 5000; i += 1) {
				let x = Math.fround(1e-3 * (1.009 / 1e-3) ** (i / 5000))
				for (let st = 0; st < stages; st += 1) {
					const [a, b, c] = requireValue(WGSL_POLAR_COEFFICIENTS[Math.min(st, 6)])
					const g = Math.fround(x * x)
					const gx = Math.fround(g * x)
					const g2x = Math.fround(g * gx)
					x = Math.fround(
						Math.fround(Math.fround(a * x) + Math.fround(b * gx)) + Math.fround(c * g2x),
					)
				}
				maxErr = Math.max(maxErr, Math.abs(x - 1))
			}
			expect(maxErr).toBeLessThan(maxUlpBound)
		}

		// Polar Express matrix orthogonalization across 2x2, 3x3, 4x4, 8x8, 16x16 + extreme scales + edges
		for (const side of [2, 3, 4, 8, 16] as const) {
			const mat = Array.from({ length: side * side }, (_, idx) => {
				const row = idx % side
				const col = Math.floor(idx / side)
				return Math.fround((row === col ? 2.5 : 0) + Math.sin(idx * 1.37) * 0.4)
			})
			const orth = computeWGSLPolar(mat, 7)
			expect(Object.isFrozen(orth)).toBe(true)
			let resid2 = 0
			for (let r = 0; r < side; r += 1) {
				for (let c = 0; c < side; c += 1) {
					let dot = 0
					for (let k = 0; k < side; k += 1) {
						dot += (orth[k * side + r] ?? 0) * (orth[k * side + c] ?? 0)
					}
					const d = dot - (r === c ? 1 : 0)
					resid2 += d * d
				}
			}
			expect(Math.sqrt(resid2)).toBeLessThan(1e-5)
		}
		expect(computeWGSLPolar([0, 0, 0, 0], 7)).toStrictEqual([0, 0, 0, 0])
		expect(computeWGSLPolar([1, Number.NaN, 0, 1], 7).every(Number.isNaN)).toBe(true)
		expect(computeWGSLPolar([1e20, 0, 0, -1e20], 7)).toStrictEqual([1, 0, 0, -1])
		expect(computeWGSLPolar([1e-20, 0, 0, -1e-20], 7)).toStrictEqual([1, 0, 0, -1])
		expect(computeWGSLPolar([1e-40, 0, 0, 1e-40], 7)).toStrictEqual([
			Math.fround(1e-40),
			0,
			0,
			Math.fround(1e-40),
		])
		expect(() => Reflect.apply(computeWGSLPolar, undefined, [[1, 2, 3, 4, 5], 7])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => computeWGSLPolar([1, 0, 0, 1], 0)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})

describe('readWGSLUnalignedWord and unpackWGSLUnsignedBytes', () => {
	it('reads unaligned u32 words matching DataView and unpacks unsigned bytes across all offsets', () => {
		const words = [0, 0xffff_ffff, 0x8000_0000, 0x0123_4567, 0x89ab_cdef] as const
		const raw = new Uint8Array(8)
		const dv = new DataView(raw.buffer)
		for (const low of words) {
			for (const high of words) {
				dv.setUint32(0, low, true)
				dv.setUint32(4, high, true)
				for (let offset = 0; offset < 4; offset += 1) {
					expect(readWGSLUnalignedWord(low, high, offset)).toBe(dv.getUint32(offset, true))
					expect(readWGSLUnalignedWord(low, high, offset + 4)).toBe(dv.getUint32(offset, true))
				}
			}
		}
		expect(readWGSLUnalignedWord(0x1234_5678, 0xffff_ffff, 0)).toBe(0x1234_5678)
		expect(unpackWGSLUnsignedBytes(0x80ff_7f01)).toStrictEqual([1, 127, 255, 128])
		expect(unpackWGSLUnsignedBytes(0)).toStrictEqual([0, 0, 0, 0])
		expect(unpackWGSLUnsignedBytes(0xffff_ffff)).toStrictEqual([255, 255, 255, 255])

		for (const bad of [-1, 1.5, 0x1_0000_0000, Number.NaN]) {
			expect(() => readWGSLUnalignedWord(bad, 0, 0)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
			expect(() => readWGSLUnalignedWord(0, bad, 0)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
			expect(() => readWGSLUnalignedWord(0, 0, bad)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
			expect(() => unpackWGSLUnsignedBytes(bad)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
	})
})

describe('unpackWGSLQ4KScale, unpackWGSLQ6KQuad, and unpackWGSLQ5Code', () => {
	it('unpacks GGML Q4_K scales, Q6_K quads across 2^24 byte triples, and Q5 codes bit-identically', () => {
		const raw = new Uint8Array(12)
		const dv = new DataView(raw.buffer)
		for (let trial = 0; trial < 256; trial += 1) {
			const w0 = (Math.imul(trial + 1, 0x9e37_79b1) ^ 0x1357_9bdf) >>> 0
			const w1 = (Math.imul(trial + 3, 0x85eb_ca77) ^ 0x2468_ace0) >>> 0
			const w2 = (Math.imul(trial + 7, 0xc2b2_ae3d) ^ 0xdead_beef) >>> 0
			dv.setUint32(0, w0, true)
			dv.setUint32(4, w1, true)
			dv.setUint32(8, w2, true)
			for (let part = 0; part < 16; part += 1) {
				const p = part & 7
				const refScale =
					p < 4 ? (raw[p] ?? 0) & 63 : ((raw[p + 4] ?? 0) & 0xf) | (((raw[p - 4] ?? 0) >>> 6) << 4)
				const refMin =
					p < 4 ? (raw[p + 4] ?? 0) & 63 : ((raw[p + 4] ?? 0) >>> 4) | (((raw[p] ?? 0) >>> 6) << 4)
				expect(unpackWGSLQ4KScale([w0, w1, w2], part)).toStrictEqual([refScale, refMin])
			}
		}

		// Exhaustive 2^24 sweep of Q6_K byte triples against infer inline bit formula & [-32, 31] range.
		const diffMask = new Int32Array(1)
		const rangeViolation = new Int32Array(1)
		for (let first = 0; first < 256; first += 1) {
			for (let second = 0; second < 256; second += 1) {
				for (let high = 0; high < 256; high += 1) {
					const q = unpackWGSLQ6KQuad(first, second, high)
					const r0 = ((first & 0xf) | ((high & 3) << 4)) - 32
					const r1 = ((second & 0xf) | (((high >> 2) & 3) << 4)) - 32
					const r2 = ((first >> 4) | (((high >> 4) & 3) << 4)) - 32
					const r3 = ((second >> 4) | (((high >> 6) & 3) << 4)) - 32
					diffMask[0] = (diffMask[0] ?? 0) | (q[0] ^ r0) | (q[1] ^ r1) | (q[2] ^ r2) | (q[3] ^ r3)
					rangeViolation[0] =
						(rangeViolation[0] ?? 0) |
						Number(
							q[0] < -32 ||
								q[0] > 31 ||
								q[1] < -32 ||
								q[1] > 31 ||
								q[2] < -32 ||
								q[2] > 31 ||
								q[3] < -32 ||
								q[3] > 31,
						)
				}
			}
		}
		expect(diffMask[0]).toBe(0)
		expect(rangeViolation[0]).toBe(0)

		// Exhaustive Q5_0/Q5_1 code extraction across 256 bytes x 32 lanes x 3 high masks.
		const q5Diff = new Int32Array(1)
		for (let packed = 0; packed < 256; packed += 1) {
			for (let lane = 0; lane < 32; lane += 1) {
				const oneHot = (1 << lane) >>> 0
				for (const high of [0, 0xffff_ffff, oneHot]) {
					const got = unpackWGSLQ5Code(packed, high, lane)
					const ref =
						lane < 16
							? (packed & 0xf) | (((high >>> lane) << 4) & 0x10)
							: (packed >>> 4) | ((high >>> (lane - 4)) & 0x10)
					q5Diff[0] = (q5Diff[0] ?? 0) | (got ^ ref)
				}
			}
		}
		expect(q5Diff[0]).toBe(0)

		expect(() => Reflect.apply(unpackWGSLQ4KScale, undefined, [[0, 0], 0])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => unpackWGSLQ4KScale([0, 0, -1], 0)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => unpackWGSLQ6KQuad(0, 0, -1)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		expect(() => unpackWGSLQ5Code(0, -1, 0)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
	})
})

describe('computeWGSLNormalizationScale', () => {
	it('computes the normalization scale within 1 ULP of an f64 oracle over f32-rounded inputs and preserves IEEE-754 edge cases', () => {
		expect(computeWGSLNormalizationScale(0, 1, 0)).toBe(Number.POSITIVE_INFINITY)
		expect(computeWGSLNormalizationScale(-0.0, 1, 0)).toBe(Number.POSITIVE_INFINITY)
		expect(Number.isNaN(computeWGSLNormalizationScale(-1, 1, 0))).toBe(true)
		expect(Number.isNaN(computeWGSLNormalizationScale(Number.NaN, 1, 0))).toBe(true)
		expect(computeWGSLNormalizationScale(1e-40, 1, 1e-12)).toBeCloseTo(1e6, 0)
		expect(computeWGSLNormalizationScale(3e38, 1, 1e-6)).toBeGreaterThan(0)

		const f32Bits = new Uint32Array(1)
		const f32View = new Float32Array(f32Bits.buffer)
		for (const [sq, count, eps] of [
			[12.5, 64, 1e-6],
			[1e-30, 8, 1e-12],
			[1e20, 1024, 1e-5],
			[1, 1, 0],
		] as const) {
			const got = computeWGSLNormalizationScale(sq, count, eps)
			const oracle = Math.fround(
				1 / Math.sqrt(Math.fround(sq) / Math.fround(count) + Math.fround(eps)),
			)
			f32View[0] = got
			const gotBits = f32Bits[0] ?? 0
			f32View[0] = oracle
			const oracleBits = f32Bits[0] ?? 0
			expect(Math.abs(gotBits - oracleBits)).toBeLessThanOrEqual(1)
		}

		expect(() => Reflect.apply(computeWGSLNormalizationScale, undefined, ['1', 1, 1e-6])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
	})
})
