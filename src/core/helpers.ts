import type {
	WGSLExtension,
	WGSLFragment,
	WGSLGrid,
	WGSLProgram,
	WGSLSection,
	WGSLSectionRole,
} from './types.js'
import {
	isArray,
	isNonNegativeInteger,
	isNumber,
	isSafeInteger,
	preview,
} from '@orkestrel/contract'
import { WGSL_EXTENSIONS } from './constants.js'
import { WGSLError } from './errors.js'

/**
 * Collects every fragment the roots reach, each once, in dependency order.
 *
 * @remarks
 * The walk is an iterative postorder over each fragment's `uses`, so a fragment follows every
 * fragment it uses. A fragment reached twice, as in a diamond, appears once, keyed on identity.
 * Thrown with code `VALIDATION` when two distinct fragments share one name, and when a fragment
 * reaches itself, with the cycle's names in order in `context.cycle`.
 *
 * @param roots - The fragments an entry body calls, in the order they are listed
 * @returns The reached fragments, frozen
 *
 * @example
 * ```ts
 * const square = createWGSLFragment({ name: 'square', source: 'fn square(value: f32) -> f32 { return value * value; }' })
 * const cube = createWGSLFragment({ name: 'cube', source: 'fn cube(value: f32) -> f32 { return square(value) * value; }', uses: [square] })
 * collectWGSLFragments([cube, square]).map((fragment) => fragment.name) // ['square', 'cube']
 * ```
 */
export function collectWGSLFragments(roots: readonly WGSLFragment[]): readonly WGSLFragment[] {
	const order: WGSLFragment[] = []
	const linked = new Set<WGSLFragment>()
	const names = new Set<string>()
	const path: WGSLFragment[] = []
	const stack = roots
		.toReversed()
		.map((root): readonly [fragment: WGSLFragment, exit: boolean] => [root, false])
	while (stack.length > 0) {
		const frame = stack.pop()
		if (frame === undefined) break
		const [fragment, exit] = frame
		if (exit) {
			path.pop()
			linked.add(fragment)
			order.push(fragment)
			continue
		}
		if (linked.has(fragment)) continue
		const start = path.indexOf(fragment)
		if (start !== -1) {
			const cycle = [...path.slice(start), fragment].map((member) => member.name)
			throw new WGSLError(
				`The fragment ${preview(fragment.name)} reaches itself through ${cycle.join(' -> ')}; remove one of these uses.`,
				{ code: 'VALIDATION', context: { cycle } },
			)
		}
		if (names.has(fragment.name)) {
			throw new WGSLError(
				`Two distinct fragments are named ${preview(fragment.name)}; a linked program holds one fragment per name, so rename one or pass the same fragment object.`,
				{ code: 'VALIDATION', context: { name: fragment.name } },
			)
		}
		names.add(fragment.name)
		path.push(fragment)
		stack.push(
			[fragment, true],
			...fragment.uses
				.toReversed()
				.map((used): readonly [fragment: WGSLFragment, exit: boolean] => [used, false]),
		)
	}
	return Object.freeze(order)
}

/**
 * Collects the sections of a program's rendered WGSL text, each with its role, its producer, and its line range.
 *
 * @remarks
 * The sections follow `WGSL_SECTION_ROLES` order: the `enable` directives, named `enable`, when an
 * active variant names an extension; the uniform struct declaration, named for the struct; the
 * `Dispatch` struct, named `Dispatch`; the `Invocation` struct, named `Invocation`; the binding
 * lines, named `bindings`; one `fragment` section per linked fragment whose active body is not
 * empty, named for the fragment; and the entry function, named for the entry. An empty section is
 * left out, as the renderer leaves it out. `line` is the section's 1-based first line and `end` its
 * inclusive last line in `renderWGSLProgram` output, which joins the sections' `source` values with
 * one blank line and ends with a line feed, so the next section starts at `end + 2`.
 *
 * @param program - The program to render
 * @param extensions - Whether each extension is active
 * @returns The sections in render order, each frozen, in a frozen list
 *
 * @example
 * ```ts
 * collectWGSLSections(program, { f16: false, subgroups: false })[0]?.role // 'struct'
 * ```
 */
export function collectWGSLSections(
	program: WGSLProgram,
	extensions: Readonly<Record<WGSLExtension, boolean>>,
): readonly WGSLSection[] {
	const variants = program.fragments.map((fragment) =>
		fragment.variant !== undefined && extensions[fragment.variant.extension]
			? fragment.variant
			: undefined,
	)
	const enabled = Object.keys(WGSL_EXTENSIONS).filter((name) =>
		variants.some((variant) => variant?.extension === name),
	)
	const subgroupsEnabled = enabled.includes('subgroups')
	const dispatchSubgroup = subgroupsEnabled ? ['\t@builtin(subgroup_size) subgroup_size: u32,'] : []
	const invocationSubgroup = subgroupsEnabled
		? ['\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,']
		: []
	const dispatch = [
		'struct Dispatch {',
		'\t@builtin(workgroup_id) workgroup_id: vec3u,',
		'\t@builtin(num_workgroups) num_workgroups: vec3u,',
		...dispatchSubgroup,
		'}',
	]
	const invocation = [
		'struct Invocation {',
		'\t@builtin(local_invocation_index) local_invocation_index: u32,',
		...invocationSubgroup,
		'}',
	]
	const bindings = [
		...Object.entries(program.slots).map(
			([name, slot], index) =>
				`@group(0) @binding(${index}) var<storage, ${slot.access}> ${name}: array<${slot.element}>;`,
		),
		`@group(1) @binding(0) var<uniform> ${program.uniform.name}: ${program.uniform.struct.name};`,
	]
	const [x, y, z] = program.entry.size
	const entry = [
		`@compute @workgroup_size(${x}, ${y}, ${z})`,
		`fn ${program.entry.name}(invocation: Invocation, dispatch: Dispatch) {`,
		program.entry.source,
		'}',
	]
	const parts: ReadonlyArray<readonly [role: WGSLSectionRole, name: string, source: string]> = [
		['enable', 'enable', enabled.map((name) => `enable ${name};`).join('\n')],
		['struct', program.uniform.struct.name, program.uniform.struct.source],
		['dispatch', 'Dispatch', dispatch.join('\n')],
		['invocation', 'Invocation', invocation.join('\n')],
		['bindings', 'bindings', bindings.join('\n')],
		...program.fragments.map(
			(fragment, index): readonly [role: WGSLSectionRole, name: string, source: string] => [
				'fragment',
				fragment.name,
				variants[index]?.source ?? fragment.source,
			],
		),
		['entry', program.entry.name, entry.join('\n')],
	]
	const sections = parts.reduce<readonly WGSLSection[]>((accumulator, [role, name, source]) => {
		if (source.length === 0) return accumulator
		const last = accumulator.at(-1)
		const line = last === undefined ? 1 : last.end + 2
		const end = line + source.split('\n').length - 1
		return [...accumulator, Object.freeze({ role, name, source, line, end })]
	}, [])
	return Object.freeze(sections)
}

/**
 * Renders a program's complete WGSL text for one set of active extensions.
 *
 * @remarks
 * The text holds, in order: an `enable` directive for each extension a linked fragment's active
 * variant names, in `WGSL_EXTENSIONS` order; the uniform struct declaration; the `Dispatch` struct,
 * which carries the workgroup-uniform builtins `workgroup_id` and `num_workgroups`, plus
 * `subgroup_size` when `enable subgroups;` is emitted; the `Invocation` struct, which carries the
 * per-lane builtin `local_invocation_index`, plus `subgroup_invocation_id` when `enable subgroups;`
 * is emitted; one
 * `@group(0) @binding(N)` storage line per slot in declaration order and the `@group(1) @binding(0)`
 * uniform line; each linked fragment's active body, unchanged; and the entry function
 * `fn <entry>(invocation: Invocation, dispatch: Dispatch)`. The split lets a helper that takes only
 * `dispatch` return early before a barrier without a per-lane value reaching that condition. A
 * fragment's variant is active when `extensions` switches its extension on. The text joins the
 * `source` of each `collectWGSLSections` section with one blank line, so the two never disagree.
 *
 * @param program - The program to render
 * @param extensions - Whether each extension is active
 * @returns The WGSL text, ending in a line feed
 *
 * @example
 * ```ts
 * renderWGSLProgram(program, { f16: false, subgroups: false }).startsWith('struct Shape {') // true
 * ```
 */
export function renderWGSLProgram(
	program: WGSLProgram,
	extensions: Readonly<Record<WGSLExtension, boolean>>,
): string {
	const sections = collectWGSLSections(program, extensions)
	return `${sections.map((section) => section.source).join('\n\n')}\n`
}

/**
 * Renders one fragment and every fragment it reaches as WGSL text a tool or a test can compile beside its own entry.
 *
 * @remarks
 * The text holds the sections `collectWGSLSections` gives a program that links only `[fragment]`,
 * keeping the `enable` directives, the `Dispatch` struct, with its `subgroup_size` member when
 * `enable subgroups;` is emitted, the `Invocation` struct, with its `subgroup_invocation_id` member
 * when `enable subgroups;` is emitted, and each linked fragment's active body
 * that is not empty, in dependency order. It leaves out the uniform struct, the binding lines, and
 * the entry function, so the text holds no `@group`, `@binding`, or `@compute` attribute. Thrown with
 * code `VALIDATION` when the linker finds two distinct fragments of one name or a cycle.
 *
 * @param fragment - The fragment to render
 * @param extensions - Whether each extension is active
 * @returns The WGSL text, ending in a line feed
 *
 * @example
 * ```ts
 * renderWGSLFragment(WGSL_HALF, { f16: false, subgroups: false }).endsWith('}\n') // true
 * ```
 */
export function renderWGSLFragment(
	fragment: WGSLFragment,
	extensions: Readonly<Record<WGSLExtension, boolean>>,
): string {
	const program: WGSLProgram = {
		name: fragment.name,
		entry: { name: fragment.name, size: [1, 1, 1], source: '' },
		slots: {},
		uniform: {
			name: fragment.name,
			struct: { name: '', fields: {}, size: 0, offsets: {}, members: [], source: '' },
		},
		fragments: collectWGSLFragments([fragment]),
	}
	const roles: readonly WGSLSectionRole[] = ['enable', 'dispatch', 'invocation', 'fragment']
	const sections = collectWGSLSections(program, extensions).filter((section) =>
		roles.includes(section.role),
	)
	return `${sections.map((section) => section.source).join('\n\n')}\n`
}

/**
 * Widens IEEE 754 half-precision bits to the number they hold, as `widenHalf` in `WGSL_HALF` does.
 *
 * @remarks
 * The result is the `f32` value `widenHalf` returns for the same bits, so signed zeros, subnormals,
 * and infinities widen exactly; a NaN pattern returns `NaN`, whose payload a number does not carry.
 * Thrown with code `ARGUMENT` when `bits` is not an integer from `0` to `0xffff`.
 *
 * @param bits - The half-precision bits
 * @returns The value
 *
 * @example
 * ```ts
 * widenWGSLHalf(0x3c00) // 1
 * ```
 */
export function widenWGSLHalf(bits: number): number {
	if (!isSafeInteger(bits) || bits < 0 || bits > 0xffff) {
		throw new WGSLError(
			`Half-precision bits must be an integer from 0 to 0xffff; received ${preview(bits)}.`,
			{ code: 'ARGUMENT', context: { bits } },
		)
	}
	const negative = (bits & 0x8000) << 16
	const exponent = (bits >> 10) & 0x1f
	const fraction = bits & 0x3ff
	const top = 31 - Math.clz32(fraction)
	const word =
		exponent === 0x1f
			? negative | 0x7f80_0000 | (fraction << 13)
			: exponent !== 0
				? negative | ((exponent + 112) << 23) | (fraction << 13)
				: fraction === 0
					? negative
					: negative | ((top + 103) << 23) | ((fraction << (23 - top)) & 0x7f_ffff)
	const view = new DataView(new ArrayBuffer(4))
	view.setUint32(0, word >>> 0)
	return view.getFloat32(0)
}

/**
 * Narrows a number to IEEE 754 half-precision bits, as `narrowHalf` in `WGSL_FLOAT` does.
 *
 * @remarks
 * The number first rounds to the nearest `f32`, as a `Float32Array` store rounds it, and then to the
 * nearest half, ties to even: `-0` keeps its sign, a magnitude from `65520` up gives an infinity, and
 * `NaN` gives `0x7e00`, the quiet pattern of the canonical `f32` NaN. Thrown with code `ARGUMENT`
 * when `value` is not a number.
 *
 * @param value - The value to narrow
 * @returns The half-precision bits, from `0` to `0xffff`
 *
 * @example
 * ```ts
 * narrowWGSLHalf(1) // 0x3c00
 * ```
 */
export function narrowWGSLHalf(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A value to narrow must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value)
	const bits = Number.isNaN(value) ? 0x7fc0_0000 : view.getUint32(0)
	const negative = (bits >>> 16) & 0x8000
	const magnitude = bits & 0x7fff_ffff
	if (magnitude > 0x7f80_0000) return negative | 0x7e00 | ((magnitude >>> 13) & 0x3ff)
	if (magnitude >= 0x477f_f000) return negative | 0x7c00
	if (magnitude >= 0x3880_0000) {
		return negative | ((magnitude + 0xfff + ((magnitude >>> 13) & 1) - 0x3800_0000) >>> 13)
	}
	if (magnitude <= 0x3300_0000) return negative
	const shift = 126 - (magnitude >>> 23)
	const mantissa = (magnitude & 0x7f_ffff) | 0x80_0000
	const kept = mantissa >>> shift
	const rest = mantissa & ((1 << shift) - 1)
	const midpoint = 1 << (shift - 1)
	const up = rest > midpoint || (rest === midpoint && (kept & 1) === 1)
	return negative | (kept + (up ? 1 : 0))
}

/**
 * Widens bfloat16 bits to the number they hold, as `widenBFloat` in `WGSL_BFLOAT` does.
 *
 * @remarks
 * The bits become the top half of an `f32` word, so every pattern widens exactly; a NaN pattern
 * returns `NaN`, whose payload a number does not carry. Thrown with code `ARGUMENT` when `bits` is
 * not an integer from `0` to `0xffff`.
 *
 * @param bits - The bfloat16 bits
 * @returns The value
 *
 * @example
 * ```ts
 * widenWGSLBFloat(0x3f80) // 1
 * ```
 */
export function widenWGSLBFloat(bits: number): number {
	if (!isSafeInteger(bits) || bits < 0 || bits > 0xffff) {
		throw new WGSLError(
			`Bfloat16 bits must be an integer from 0 to 0xffff; received ${preview(bits)}.`,
			{ code: 'ARGUMENT', context: { bits } },
		)
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setUint32(0, (bits << 16) >>> 0)
	return view.getFloat32(0)
}

/**
 * Narrows a number to bfloat16 bits, as `narrowBFloat` in `WGSL_BFLOAT` does.
 *
 * @remarks
 * The number first rounds to the nearest `f32`, as a `Float32Array` store rounds it, and then to the
 * nearest bfloat16, ties to even: `-0` and both infinities keep their patterns, a finite value past
 * the largest bfloat16 gives an infinity, and `NaN` gives `0x7fc0`, the quiet pattern of the
 * canonical `f32` NaN. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The value to narrow
 * @returns The bfloat16 bits, from `0` to `0xffff`
 *
 * @example
 * ```ts
 * narrowWGSLBFloat(1) // 0x3f80
 * ```
 */
export function narrowWGSLBFloat(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A value to narrow must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value)
	const bits = Number.isNaN(value) ? 0x7fc0_0000 : view.getUint32(0)
	if ((bits & 0x7fff_ffff) > 0x7f80_0000) return (bits >>> 16) | 0x0040
	return (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16
}

/**
 * Unpacks the 4 bytes of a `u32` word as signed integers, as `unpackSignedBytes` in `WGSL_BYTES` does.
 *
 * @remarks
 * Byte 0, the lowest, comes first. Thrown with code `ARGUMENT` when `word` is not an integer from
 * `0` to `0xffffffff`.
 *
 * @param word - The packed word
 * @returns The 4 signed bytes, each from `-128` to `127`, frozen
 *
 * @example
 * ```ts
 * unpackWGSLBytes(0x80ff_7f01) // [1, 127, -1, -128]
 * ```
 */
export function unpackWGSLBytes(word: number): readonly [number, number, number, number] {
	if (!isSafeInteger(word) || word < 0 || word > 0xffff_ffff) {
		throw new WGSLError(
			`A packed word must be an integer from 0 to 0xffffffff; received ${preview(word)}.`,
			{ code: 'ARGUMENT', context: { word } },
		)
	}
	const bytes: readonly [number, number, number, number] = [
		(word << 24) >> 24,
		(word << 16) >> 24,
		(word << 8) >> 24,
		word >> 24,
	]
	return Object.freeze(bytes)
}

/**
 * Packs 4 signed bytes into a `u32` word, as `packSignedBytes` in `WGSL_BYTES` does.
 *
 * @remarks
 * The first value lands in byte 0, the lowest, so it inverts `unpackWGSLBytes`. Thrown with code
 * `ARGUMENT` when `values` is not an array of 4 integers, each from `-128` to `127`.
 *
 * @param values - The 4 signed bytes, byte 0 first
 * @returns The packed word, from `0` to `0xffffffff`
 *
 * @example
 * ```ts
 * packWGSLBytes([1, 127, -1, -128]) // 0x80ff7f01
 * ```
 */
export function packWGSLBytes(values: readonly [number, number, number, number]): number {
	if (
		!isArray(values) ||
		values.length !== 4 ||
		!values.every((value) => isSafeInteger(value) && value >= -128 && value <= 127)
	) {
		throw new WGSLError(
			`Packed bytes must be 4 integers, each from -128 to 127; received ${preview(values)}.`,
			{ code: 'ARGUMENT', context: { values } },
		)
	}
	const [x, y, z, w] = values
	return ((x & 0xff) | ((y & 0xff) << 8) | ((z & 0xff) << 16) | ((w & 0xff) << 24)) >>> 0
}

/**
 * Computes a dispatch's workgroup counts for a total: the x axis up to the limit, then the y axis.
 *
 * @remarks
 * A program reads its workgroup's index as
 * `dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x`, which the
 * `WGSL_PLACE` fragment declares as `readPlace(dispatch: Dispatch)`, so a workgroup past the total
 * finds no work. A total of 0 gives one workgroup. Thrown with code
 * `ARGUMENT` when `total` is not a non-negative safe integer, `-0` included, or `limit` is not a
 * positive safe integer, and with code `LIMIT` when the total passes `limit * limit`.
 *
 * @param total - The number of workgroups
 * @param limit - The device's `maxComputeWorkgroupsPerDimension`
 * @returns The counts on the x, y, and z axes
 *
 * @example
 * ```ts
 * computeWGSLGrid(70_000, 65_535) // [65535, 2, 1]
 * ```
 */
export function computeWGSLGrid(total: number, limit: number): WGSLGrid {
	if (!isNonNegativeInteger(total) || !isSafeInteger(total)) {
		throw new WGSLError(
			`A workgroup total must be a non-negative safe integer; received ${preview(total)}.`,
			{ code: 'ARGUMENT', context: { total } },
		)
	}
	if (!isSafeInteger(limit) || limit < 1) {
		throw new WGSLError(
			`A per-axis workgroup limit must be a positive safe integer; received ${preview(limit)}.`,
			{ code: 'ARGUMENT', context: { limit } },
		)
	}
	const x = Math.max(1, Math.min(total, limit))
	const y = Math.max(1, Math.ceil(total / x))
	if (y > limit) {
		throw new WGSLError(
			`A dispatch of ${total} workgroups passes the limit of ${limit} on each of two axes; split it into dispatches of at most ${limit * limit} workgroups.`,
			{ code: 'LIMIT', context: { total, limit } },
		)
	}
	const grid: WGSLGrid = [x, y, 1]
	return Object.freeze(grid)
}

/**
 * Computes the smallest multiple of an alignment at or above an offset.
 *
 * @remarks
 * Thrown with code `ARGUMENT` when `offset` is not a non-negative safe integer, `-0` included, or
 * `alignment` is not a positive safe integer.
 *
 * @param offset - The byte offset to align
 * @param alignment - The byte alignment
 * @returns The aligned byte offset
 *
 * @example
 * ```ts
 * computeWGSLOffset(36, 256) // 256
 * ```
 */
export function computeWGSLOffset(offset: number, alignment: number): number {
	if (!isNonNegativeInteger(offset) || !isSafeInteger(offset)) {
		throw new WGSLError(
			`A byte offset must be a non-negative safe integer; received ${preview(offset)}.`,
			{ code: 'ARGUMENT', context: { offset } },
		)
	}
	if (!isSafeInteger(alignment) || alignment < 1) {
		throw new WGSLError(
			`A byte alignment must be a positive safe integer; received ${preview(alignment)}.`,
			{ code: 'ARGUMENT', context: { alignment } },
		)
	}
	return Math.ceil(offset / alignment) * alignment
}
