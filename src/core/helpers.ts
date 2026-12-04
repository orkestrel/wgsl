import type { WGSLExtension, WGSLFragment, WGSLGrid, WGSLProgram } from './types.js'
import { isNonNegativeInteger, isSafeInteger, preview } from '@orkestrel/contract'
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
 * Renders a program's complete WGSL text for one set of active extensions.
 *
 * @remarks
 * The text holds, in order: an `enable` directive for each extension a linked fragment's active
 * variant names, in `WGSL_EXTENSIONS` order; the uniform struct declaration; the `Dispatch` struct,
 * which carries the workgroup-uniform builtins `workgroup_id` and `num_workgroups`; the
 * `Invocation` struct, which carries the per-lane builtin `local_invocation_index`, plus
 * `subgroup_invocation_id` and `subgroup_size` when `enable subgroups;` is emitted; one
 * `@group(0) @binding(N)` storage line per slot in declaration order and the `@group(1) @binding(0)`
 * uniform line; each linked fragment's active body, unchanged; and the entry function
 * `fn <entry>(invocation: Invocation, dispatch: Dispatch)`. The split lets a helper that takes only
 * `dispatch` return early before a barrier without a per-lane value reaching that condition. A
 * fragment's variant is active when `extensions` switches its extension on.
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
	const variants = program.fragments.map((fragment) =>
		fragment.variant !== undefined && extensions[fragment.variant.extension]
			? fragment.variant
			: undefined,
	)
	const enabled = Object.keys(WGSL_EXTENSIONS).filter((name) =>
		variants.some((variant) => variant?.extension === name),
	)
	const subgroups = enabled.includes('subgroups')
		? [
				'\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,',
				'\t@builtin(subgroup_size) subgroup_size: u32,',
			]
		: []
	const dispatch = [
		'struct Dispatch {',
		'\t@builtin(workgroup_id) workgroup_id: vec3u,',
		'\t@builtin(num_workgroups) num_workgroups: vec3u,',
		'}',
	]
	const invocation = [
		'struct Invocation {',
		'\t@builtin(local_invocation_index) local_invocation_index: u32,',
		...subgroups,
		'}',
	]
	const bindings = [
		...Object.entries(program.slots).map(
			([name, slot], index) =>
				`@group(0) @binding(${index}) var<storage, ${slot.access}> ${name}: array<${slot.element}>;`,
		),
		`@group(1) @binding(0) var<uniform> ${program.uniform.name}: ${program.uniform.struct.name};`,
	]
	const bodies = program.fragments.map(
		(fragment, index) => variants[index]?.source ?? fragment.source,
	)
	const [x, y, z] = program.entry.size
	const entry = [
		`@compute @workgroup_size(${x}, ${y}, ${z})`,
		`fn ${program.entry.name}(invocation: Invocation, dispatch: Dispatch) {`,
		program.entry.source,
		'}',
	]
	const sections = [
		enabled.map((name) => `enable ${name};`).join('\n'),
		program.uniform.struct.source,
		dispatch.join('\n'),
		invocation.join('\n'),
		bindings.join('\n'),
		...bodies,
		entry.join('\n'),
	]
	return `${sections.filter((section) => section.length > 0).join('\n\n')}\n`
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
