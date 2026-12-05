import type { WGSLProgram } from '@src/core'
import {
	collectWGSLFragments,
	collectWGSLSections,
	computeWGSLGrid,
	computeWGSLOffset,
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	narrowWGSLBFloat,
	narrowWGSLHalf,
	packWGSLBytes,
	renderWGSLFragment,
	renderWGSLProgram,
	unpackWGSLBytes,
	WGSL_HALF,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_ROW,
	WGSL_SECTION_ROLES,
	WGSL_SUM,
	widenWGSLBFloat,
	widenWGSLHalf,
} from '@src/core'
import { requireValue } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	computeWGSLFloats,
	computeWGSLWords,
	WGSL_BFLOAT_WORDS,
	WGSL_BYTES_WORDS,
	WGSL_COMPOSED_PROGRAM,
	WGSL_DIAMOND_PROGRAM,
	WGSL_HALF_CASES,
	WGSL_HALF_PROGRAM,
	WGSL_JOIN_PROGRAM,
	WGSL_MEGA_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_SPLIT_PROGRAM,
	WGSL_SUM_PROGRAM,
	WGSL_WIDE_PROGRAM,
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
	variant: { extension: 'f16', source: '' },
})
const HOLLOW = createWGSLProgram({
	name: 'hollow',
	entry: ENTRY,
	slots: SLOTS,
	uniform: { name: 'shape', struct: SHAPE },
	uses: [BLANK, GONE, SQUARE],
})
const EXTENSION_SETS = Object.freeze([
	{ f16: false, subgroups: false },
	{ f16: true, subgroups: false },
	{ f16: false, subgroups: true },
	{ f16: true, subgroups: true },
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

	it('keeps subgroup_size on uniform Dispatch and subgroup_invocation_id on per-lane Invocation', () => {
		const text = renderWGSLProgram(VARIANTS, { f16: false, subgroups: true })
		expect(text).toContain(
			[
				'struct Dispatch {',
				'\t@builtin(workgroup_id) workgroup_id: vec3u,',
				'\t@builtin(num_workgroups) num_workgroups: vec3u,',
				'\t@builtin(subgroup_size) subgroup_size: u32,',
				'}',
				'',
				'struct Invocation {',
				'\t@builtin(local_invocation_index) local_invocation_index: u32,',
				'\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,',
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

describe('collectWGSLSections', () => {
	it('returns each section with its role, producer, text, and 1-based inclusive line range in render order', () => {
		const sections = collectWGSLSections(SQUARES, { f16: true, subgroups: true })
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
		const sections = collectWGSLSections(VARIANTS, { f16: true, subgroups: true })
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

	it('joins to renderWGSLProgram verbatim and indexes its lines for every program and extension set', () => {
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
			EXTENSION_SETS.flatMap((extensions) => {
				const text = renderWGSLProgram(program, extensions)
				const lines = text.split('\n')
				const sections = collectWGSLSections(program, extensions)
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
				return joined && indexed && spaced && ordered && closed ? [] : [[program.name, extensions]]
			}),
		)
		expect(mismatches).toStrictEqual([])
	})

	it('leaves out an empty fragment body and an empty active variant, keeping the directive the variant names', () => {
		const off = collectWGSLSections(HOLLOW, { f16: false, subgroups: false })
		const on = collectWGSLSections(HOLLOW, { f16: true, subgroups: false })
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
		const sections = collectWGSLSections(WGSL_MEGA_PROGRAM, { f16: false, subgroups: true })
		expect(
			sections.filter((section) => section.role === 'fragment').map((section) => section.name),
		).toStrictEqual(WGSL_MEGA_PROGRAM.fragments.map((fragment) => fragment.name))
		expect(sections.filter((section) => section.role === 'entry')).toHaveLength(1)
	})
})

describe('renderWGSLFragment', () => {
	it('renders the Dispatch and Invocation structs before a fragment that uses none', () => {
		expect(renderWGSLFragment(WGSL_HALF, { f16: true, subgroups: true })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT, WGSL_HALF.source].join('\n\n')}\n`,
		)
	})

	it('renders the enable directive and the subgroup builtins only when the variant is active', () => {
		expect(renderWGSLFragment(WGSL_JOIN, { f16: false, subgroups: true })).toBe(
			`${[
				'enable subgroups;',
				SUBGROUP_DISPATCH_TEXT,
				SUBGROUP_INVOCATION_TEXT,
				requireValue(WGSL_JOIN.variant).source,
			].join('\n\n')}\n`,
		)
		expect(renderWGSLFragment(WGSL_JOIN, { f16: true, subgroups: false })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT, WGSL_JOIN.source].join('\n\n')}\n`,
		)
	})

	it('renders every fragment the root reaches once, in dependency order', () => {
		expect(renderWGSLFragment(WGSL_DIAMOND_TOP, { f16: false, subgroups: false })).toBe(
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
		expect(renderWGSLFragment(BLANK, { f16: false, subgroups: false })).toBe(
			`${[DISPATCH_TEXT, INVOCATION_TEXT].join('\n\n')}\n`,
		)
		expect(renderWGSLFragment(GONE, { f16: true, subgroups: false })).toBe(
			`${['enable f16;', DISPATCH_TEXT, INVOCATION_TEXT].join('\n\n')}\n`,
		)
	})

	it('holds no group, binding, compute, or uniform text for any shipped fragment under any extension set', () => {
		const texts = [
			WGSL_PLACE,
			WGSL_SUM,
			WGSL_PEAK,
			WGSL_HALF,
			WGSL_MATH,
			WGSL_JOIN,
			WGSL_ROW,
		].flatMap((fragment) =>
			EXTENSION_SETS.map((extensions) => renderWGSLFragment(fragment, extensions)),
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
		expect(() => renderWGSLFragment(first, { f16: false, subgroups: false })).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: { cycle: ['first', 'second', 'first'] },
			}),
		)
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

describe('unpackWGSLBytes', () => {
	it.for([
		{ word: 0x80ff_7f01, bytes: [1, 127, -1, -128] },
		{ word: 0x0000_0000, bytes: [0, 0, 0, 0] },
		{ word: 0xffff_ffff, bytes: [-1, -1, -1, -1] },
		{ word: 0x1234_5678, bytes: [0x78, 0x56, 0x34, 0x12] },
		{ word: 0x0000_0080, bytes: [-128, 0, 0, 0] },
		{ word: 0x7fff_ffff, bytes: [-1, -1, -1, 127] },
	])('unpacks $word byte 0 first', ({ word, bytes }) => {
		const unpacked = unpackWGSLBytes(word)
		expect(unpacked).toStrictEqual(bytes)
		expect(Object.isFrozen(unpacked)).toBe(true)
	})

	it.for([-1, 2 ** 32, 0.5, Number.NaN])('refuses %s with ARGUMENT', (word) => {
		expect(() => unpackWGSLBytes(word)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { word } }),
		)
	})
})

describe('packWGSLBytes', () => {
	it('packs byte 0 lowest', () => {
		expect(packWGSLBytes([1, 127, -1, -128])).toBe(0x80ff_7f01)
		expect(packWGSLBytes([0, 0, 0, 0])).toBe(0)
		expect(packWGSLBytes([-1, -1, -1, -1])).toBe(0xffff_ffff)
	})

	it('inverts unpackWGSLBytes for every WGSL_BYTES_WORDS word', () => {
		expect(WGSL_BYTES_WORDS.map((word) => packWGSLBytes(unpackWGSLBytes(word)))).toStrictEqual(
			WGSL_BYTES_WORDS,
		)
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
		expect(() => Reflect.apply(packWGSLBytes, undefined, [values])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { values } }),
		)
	})
})
