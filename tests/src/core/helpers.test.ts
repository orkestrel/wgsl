import {
	collectWGSLFragments,
	computeWGSLGrid,
	computeWGSLOffset,
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	renderWGSLProgram,
	WGSL_HALF,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	WGSL_COMPOSED_PROGRAM,
	WGSL_DIAMOND_PROGRAM,
	WGSL_HALF_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_SUM_PROGRAM,
	createWGSLCycle,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
} from '../../setup.js'

const HALF = createWGSLFragment({
	name: 'half',
	source: 'fn half(value: f32) -> f32 { return value * 0.5; }',
	variant: {
		extension: 'f16',
		source: 'fn half(value: f32) -> f32 { return f32(f16(value) * 0.5h); }',
	},
})
const TOTAL = createWGSLFragment({
	name: 'total',
	source: 'fn total(value: f32, invocation: Invocation) -> f32 { return value; }',
	variant: {
		extension: 'subgroups',
		source: 'fn total(value: f32, invocation: Invocation) -> f32 { return subgroupAdd(value); }',
	},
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
		{ total: 10, limit: 4, expected: [4, 3, 1] },
	])('splits $total workgroups under a limit of $limit', ({ total, limit, expected }) => {
		const grid = computeWGSLGrid(total, limit)
		expect(grid).toStrictEqual(expected)
		expect(Object.isFrozen(grid)).toBe(true)
	})

	it('refuses a total past the limit squared with LIMIT', () => {
		expect(() => computeWGSLGrid(17, 4)).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { total: 17, limit: 4 } }),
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
		expect(renderWGSLProgram(program, { f16: true, subgroups: true })).toBe(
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
		const text = renderWGSLProgram(DIAMOND, { f16: false, subgroups: false })
		expect(text.split(WGSL_DIAMOND_BASE.source)).toHaveLength(2)
		expect(text.indexOf(WGSL_DIAMOND_BASE.source)).toBeLessThan(
			text.indexOf(WGSL_DIAMOND_LEFT.source),
		)
		expect(text.indexOf(WGSL_DIAMOND_RIGHT.source)).toBeLessThan(
			text.indexOf(WGSL_DIAMOND_TOP.source),
		)
	})

	it('emits enable f16 before enable subgroups when both variants are active', () => {
		const text = renderWGSLProgram(VARIANTS, { f16: true, subgroups: true })
		expect(text.startsWith('enable f16;\nenable subgroups;\n\nstruct Shape {')).toBe(true)
		expect(text).toContain(requireValue(HALF.variant).source)
		expect(text).toContain(requireValue(TOTAL.variant).source)
		expect(text).not.toContain(HALF.source)
		expect(text).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(text).toContain('\t@builtin(subgroup_size) subgroup_size: u32,')
	})

	it('keeps the subgroup builtins in Invocation and only the uniform workgroup builtins in Dispatch', () => {
		const text = renderWGSLProgram(VARIANTS, { f16: false, subgroups: true })
		expect(text).toContain(
			[
				'struct Dispatch {',
				'\t@builtin(workgroup_id) workgroup_id: vec3u,',
				'\t@builtin(num_workgroups) num_workgroups: vec3u,',
				'}',
				'',
				'struct Invocation {',
				'\t@builtin(local_invocation_index) local_invocation_index: u32,',
				'\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,',
				'\t@builtin(subgroup_size) subgroup_size: u32,',
				'}',
			].join('\n'),
		)
		expect(text).toContain('fn main(invocation: Invocation, dispatch: Dispatch) {')
		expect(text.split('@builtin(workgroup_id)')).toHaveLength(2)
	})

	it('emits no enable directive and the default bodies when no extension is active', () => {
		const text = renderWGSLProgram(VARIANTS, { f16: false, subgroups: false })
		expect(text).not.toContain('enable ')
		expect(text).toContain(HALF.source)
		expect(text).toContain(TOTAL.source)
		expect(text).not.toContain('subgroup_size')
	})

	it('emits only the directive whose variant is active', () => {
		const text = renderWGSLProgram(VARIANTS, { f16: true, subgroups: false })
		expect(text.startsWith('enable f16;\n\nstruct Shape {')).toBe(true)
		expect(text).not.toContain('enable subgroups;')
		expect(text).not.toContain('subgroup_invocation_id')
	})

	it('emits no directive for an active extension no linked variant names', () => {
		const text = renderWGSLProgram(DIAMOND, { f16: true, subgroups: true })
		expect(text).not.toContain('enable ')
		expect(text).not.toContain('subgroup_size')
	})

	it('renders WGSL_SUM and WGSL_PEAK with their subgroups variants only when subgroups are active', () => {
		const sum = renderWGSLProgram(WGSL_SUM_PROGRAM, { f16: true, subgroups: true })
		const peak = renderWGSLProgram(WGSL_PEAK_PROGRAM, { f16: false, subgroups: false })
		expect(sum.startsWith('enable subgroups;\n\n')).toBe(true)
		expect(sum).toContain(requireValue(WGSL_SUM.variant).source)
		expect(sum).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(peak).toContain(WGSL_PEAK.source)
		expect(peak).not.toContain('subgroupMax')
	})

	it('renders WGSL_PLACE and WGSL_HALF with no directive under any extension set', () => {
		const place = renderWGSLProgram(WGSL_PLACE_PROGRAM, { f16: true, subgroups: true })
		const half = renderWGSLProgram(WGSL_HALF_PROGRAM, { f16: true, subgroups: true })
		expect(place).not.toContain('enable ')
		expect(place).toContain(WGSL_PLACE.source)
		expect(half).not.toContain('enable ')
		expect(half).toContain(WGSL_HALF.source)
	})

	it('renders WGSL_HALF once in a diamond that reaches it directly and through WGSL_SUM beside it', () => {
		const text = renderWGSLProgram(WGSL_DIAMOND_PROGRAM, { f16: false, subgroups: true })
		expect(text.split(WGSL_HALF.source)).toHaveLength(2)
		expect(text.indexOf(WGSL_HALF.source)).toBeLessThan(text.indexOf('fn total('))
		expect(text).toContain(requireValue(WGSL_SUM.variant).source)
		expect(
			renderWGSLProgram(WGSL_COMPOSED_PROGRAM, { f16: false, subgroups: false }).indexOf(
				WGSL_PEAK.source,
			),
		).toBeLessThan(
			renderWGSLProgram(WGSL_COMPOSED_PROGRAM, { f16: false, subgroups: false }).indexOf(
				WGSL_PLACE.source,
			),
		)
	})
})
