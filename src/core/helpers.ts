import type {
	WGSLFragment,
	WGSLGrid,
	WGSLProgram,
	WGSLRenderOptions,
	WGSLSection,
	WGSLSectionRole,
	WGSLVariant,
} from './types.js'
import {
	isArray,
	isNonNegativeInteger,
	isNumber,
	isSafeInteger,
	preview,
} from '@orkestrel/contract'
import { WGSL_EXTENSIONS, WGSL_LANGUAGES } from './constants.js'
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
 * Resolves the first matching conditional variant of a fragment for one render capability set.
 *
 * @remarks
 * Evaluates `fragment.variants` in declaration order and returns the first variant whose
 * `extensions`, `languages`, `subgroup` bounds (`options.subgroup.minimum >= (variant.subgroup.minimum ?? 4)`
 * and `options.subgroup.maximum <= (variant.subgroup.maximum ?? 128)`), and `linear` requirement
 * (`options?.linear !== false` when `variant.linear === true`) all hold, or `undefined` when none
 * matches. A variant declaring `'subgroup_id'` in `languages` or `subgroup` bounds also requires
 * `options?.extensions?.subgroups === true`.
 *
 * @param fragment - The fragment whose variants are checked
 * @param options - The active extensions, language extensions, subgroup bounds, and linearity flag
 * @returns The first matching variant, or `undefined` to fall back to `fragment.source`
 *
 * @example
 * ```ts
 * resolveWGSLVariant(WGSL_JOIN, { extensions: { subgroups: true }, linear: true }) !== undefined // true
 * ```
 */
export function resolveWGSLVariant(
	fragment: WGSLFragment,
	options?: WGSLRenderOptions,
): WGSLVariant | undefined {
	return fragment.variants.find((variant) => {
		if (
			variant.extensions !== undefined &&
			!variant.extensions.every((extension) => options?.extensions?.[extension] === true)
		) {
			return false
		}
		const subgroupRequired =
			variant.subgroup !== undefined ||
			(variant.languages !== undefined && variant.languages.includes('subgroup_id'))
		if (subgroupRequired && options?.extensions?.subgroups !== true) {
			return false
		}
		if (
			variant.languages !== undefined &&
			!variant.languages.every((language) => options?.languages?.[language] === true)
		) {
			return false
		}
		if (variant.subgroup !== undefined) {
			const range = options?.subgroup
			if (range === undefined || range.minimum > range.maximum) return false
			const minimum = variant.subgroup.minimum ?? 4
			const maximum = variant.subgroup.maximum ?? 128
			if (range.minimum < minimum || range.maximum > maximum) return false
		}
		if (variant.linear === true && options?.linear === false) {
			return false
		}
		return true
	})
}

/**
 * Collects the sections of a program's rendered WGSL text, each with its role, its producer, and its line range.
 *
 * @remarks
 * The sections follow `WGSL_SECTION_ROLES` order: `requires` language-extension directives in
 * `WGSL_LANGUAGES` order; `enable` extension directives in `WGSL_EXTENSIONS` order (including `f16`
 * whenever any storage slot declares `f16`, `vec2h`, or `vec4h`, and `subgroups` whenever
 * `subgroup_id` is active); `override` pipeline-overridable
 * constant declarations; the uniform struct declaration; the `Dispatch` struct (adding
 * `subgroup_size` when `subgroups` is enabled and `num_subgroups` when `subgroup_id` is required);
 * the `Invocation` struct (adding `subgroup_invocation_id` when `subgroups` is enabled and
 * `subgroup_id` when `subgroup_id` is required); the binding lines; one `fragment` section per
 * linked fragment whose active body is non-empty; and the entry function. Variant linearity holds
 * only when `(options?.linear ?? true) && program.entry.size[1] === 1 && program.entry.size[2] === 1`.
 *
 * @param program - The program to render
 * @param options - The active extensions, language extensions, subgroup bounds, and linearity flag
 * @returns The sections in render order, each frozen, in a frozen list
 *
 * @example
 * ```ts
 * collectWGSLSections(program)[0]?.role // 'struct'
 * ```
 */
export function collectWGSLSections(
	program: WGSLProgram,
	options?: WGSLRenderOptions,
): readonly WGSLSection[] {
	const [x, y, z] = program.entry.size
	const linear = (options?.linear ?? true) && y === 1 && z === 1
	const resolvedOptions: WGSLRenderOptions = {
		...(options?.extensions !== undefined ? { extensions: options.extensions } : {}),
		...(options?.languages !== undefined ? { languages: options.languages } : {}),
		...(options?.subgroup !== undefined ? { subgroup: options.subgroup } : {}),
		linear,
	}
	const variants = program.fragments.map((fragment) =>
		resolveWGSLVariant(fragment, resolvedOptions),
	)
	const required = WGSL_LANGUAGES.filter((name) =>
		variants.some((variant) => variant?.languages?.includes(name) === true),
	)
	const subgroupIdRequired = required.includes('subgroup_id')
	const halfSlot = Object.values(program.slots).some(
		(slot) => slot.element === 'f16' || slot.element === 'vec2h' || slot.element === 'vec4h',
	)
	const enabled = Object.keys(WGSL_EXTENSIONS).filter(
		(name) =>
			(name === 'f16' && halfSlot) ||
			(name === 'subgroups' && subgroupIdRequired) ||
			variants.some((variant) => variant?.extensions?.some((ext) => ext === name) === true),
	)
	const overrides = Object.entries(program.overrides).map(([name, declaration]) => {
		const prefix = declaration.id === undefined ? '' : `@id(${declaration.id}) `
		if (declaration.value === undefined) {
			return `${prefix}override ${name}: ${declaration.element};`
		}
		if (declaration.element === 'bool') {
			return `${prefix}override ${name}: bool = ${declaration.value ? 'true' : 'false'};`
		}
		if (declaration.element === 'u32') {
			return `${prefix}override ${name}: u32 = ${declaration.value}u;`
		}
		if (declaration.element === 'i32') {
			const literal =
				declaration.value === -2_147_483_648 ? 'bitcast<i32>(0x80000000u)' : `${declaration.value}i`
			return `${prefix}override ${name}: i32 = ${literal};`
		}
		const text = Object.is(declaration.value, -0) ? '-0.0' : String(declaration.value)
		const literal =
			text.includes('.') || text.includes('e') || text.includes('E') ? text : `${text}.0`
		return `${prefix}override ${name}: f32 = ${literal};`
	})
	const subgroupsEnabled = enabled.includes('subgroups')
	const dispatchSubgroup = [
		...(subgroupsEnabled ? ['\t@builtin(subgroup_size) subgroup_size: u32,'] : []),
		...(subgroupIdRequired ? ['\t@builtin(num_subgroups) num_subgroups: u32,'] : []),
	]
	const invocationSubgroup = [
		...(subgroupsEnabled
			? ['\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,']
			: []),
		...(subgroupIdRequired ? ['\t@builtin(subgroup_id) subgroup_id: u32,'] : []),
	]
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
	const entry = [
		`@compute @workgroup_size(${x}, ${y}, ${z})`,
		`fn ${program.entry.name}(invocation: Invocation, dispatch: Dispatch) {`,
		program.entry.source,
		'}',
	]
	const parts: ReadonlyArray<readonly [role: WGSLSectionRole, name: string, source: string]> = [
		['requires', 'requires', required.map((name) => `requires ${name};`).join('\n')],
		['enable', 'enable', enabled.map((name) => `enable ${name};`).join('\n')],
		['override', 'override', overrides.join('\n')],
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
 * Renders a program's complete WGSL text for one render capability set.
 *
 * @remarks
 * Joins the `source` of each `collectWGSLSections` section with one blank line and terminates with
 * a line feed, so `renderWGSLProgram` and `collectWGSLSections` never disagree.
 *
 * @param program - The program to render
 * @param options - The active extensions, language extensions, subgroup bounds, and linearity flag
 * @returns The WGSL text, ending in a line feed
 *
 * @example
 * ```ts
 * renderWGSLProgram(program).startsWith('struct Shape {') // true
 * ```
 */
export function renderWGSLProgram(program: WGSLProgram, options?: WGSLRenderOptions): string {
	const sections = collectWGSLSections(program, options)
	return `${sections.map((section) => section.source).join('\n\n')}\n`
}

/**
 * Renders one fragment and every fragment it reaches as WGSL text a tool or a test can compile beside its own entry.
 *
 * @remarks
 * Builds a synthetic program whose entry size is `[fragment.workgroup ?? 1, 1, 1]` when
 * `options?.linear !== false` or `[1, fragment.workgroup ?? 1, 1]` when `options?.linear === false`,
 * delegates to `collectWGSLSections`, and keeps only `requires`, `enable`, `dispatch`, `invocation`,
 * and `fragment` sections. Leaves out the uniform struct, overrides, bindings, and entry function.
 * Thrown with code `VALIDATION` when the linker finds two distinct fragments of one name or a cycle.
 *
 * @param fragment - The fragment to render
 * @param options - The active extensions, language extensions, subgroup bounds, and linearity flag
 * @returns The WGSL text, ending in a line feed
 *
 * @example
 * ```ts
 * renderWGSLFragment(WGSL_HALF).endsWith('}\n') // true
 * ```
 */
export function renderWGSLFragment(fragment: WGSLFragment, options?: WGSLRenderOptions): string {
	const count = fragment.workgroup ?? 1
	const size: WGSLGrid = (options?.linear ?? true) ? [count, 1, 1] : [1, count, 1]
	const program: WGSLProgram = {
		name: fragment.name,
		entry: { name: fragment.name, size, source: '' },
		slots: {},
		uniform: {
			name: fragment.name,
			struct: { name: '', fields: {}, size: 0, offsets: {}, members: [], source: '' },
		},
		overrides: {},
		fragments: collectWGSLFragments([fragment]),
	}
	const roles: readonly WGSLSectionRole[] = [
		'requires',
		'enable',
		'dispatch',
		'invocation',
		'fragment',
	]
	const sections = collectWGSLSections(program, options).filter((section) =>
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
 * Encodes an `f32` value into an order-preserving `u32` key, as `encodeFloatOrder` in `WGSL_ORDER` does.
 *
 * @remarks
 * Rounds `value` to `f32`, canonicalizes every `NaN` to quiet `0x7fc00000` (encoded as
 * `0xffc00000`), and maps IEEE-754 total order (`-Infinity < ... < -0.0 < +0.0 < ... < +Infinity`)
 * bijectively into `u32` unsigned order. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The floating-point value to encode
 * @returns The order-preserving unsigned 32-bit key
 *
 * @example
 * ```ts
 * encodeWGSLFloatOrder(-0) < encodeWGSLFloatOrder(0) // true
 * ```
 */
export function encodeWGSLFloatOrder(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A value to encode must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value)
	const raw = Number.isNaN(value) ? 0x7fc0_0000 : view.getUint32(0)
	const mask = (raw & 0x8000_0000) !== 0 ? 0xffff_ffff : 0x8000_0000
	return (raw ^ mask) >>> 0
}

/**
 * Decodes an order-preserving `u32` key back to its `f32` value, as `decodeFloatOrder` in `WGSL_ORDER` does.
 *
 * @remarks
 * Inverts `encodeWGSLFloatOrder` bit-for-bit across all non-NaN `f32` values (including `-0` and
 * `+0`) and returns `NaN` for NaN keys. Thrown with code `ARGUMENT` when `bits` is not an integer
 * from `0` to `0xffffffff`.
 *
 * @param bits - The order-preserving unsigned 32-bit key
 * @returns The decoded `f32` value
 *
 * @example
 * ```ts
 * decodeWGSLFloatOrder(encodeWGSLFloatOrder(-1.5)) // -1.5
 * ```
 */
export function decodeWGSLFloatOrder(bits: number): number {
	if (!isSafeInteger(bits) || bits < 0 || bits > 0xffff_ffff) {
		throw new WGSLError(
			`An encoded float key must be an integer from 0 to 0xffffffff; received ${preview(bits)}.`,
			{ code: 'ARGUMENT', context: { bits } },
		)
	}
	const mask = (bits & 0x8000_0000) !== 0 ? 0x8000_0000 : 0xffff_ffff
	const view = new DataView(new ArrayBuffer(4))
	view.setUint32(0, (bits ^ mask) >>> 0)
	return view.getFloat32(0)
}

/**
 * Computes one 10-round Random123 Philox4x32 output block, as `computePhilox` in `WGSL_RANDOM` does.
 *
 * @remarks
 * Uses exact 32-by-32-to-64-bit multiplication (`0xd2511f53` and `0xcd9e8d57`) and Weyl key schedule
 * (`0x9e3779b9` and `0xbb67ae85`), matching the official Random123 known-answer vectors bit-for-bit.
 * Thrown with code `ARGUMENT` when `counter` is not 4 unsigned 32-bit integers or `key` is not 2
 * unsigned 32-bit integers.
 *
 * @param counter - The 4-word 128-bit counter
 * @param key - The 2-word 64-bit key
 * @returns The 4 unsigned 32-bit output words, frozen
 *
 * @example
 * ```ts
 * computeWGSLPhilox([0, 0, 0, 0], [0, 0])[0] // 0x6627e8d5
 * ```
 */
export function computeWGSLPhilox(
	counter: readonly [number, number, number, number],
	key: readonly [number, number],
): readonly [number, number, number, number] {
	if (
		!isArray(counter) ||
		counter.length !== 4 ||
		!counter.every((word) => isSafeInteger(word) && word >= 0 && word <= 0xffff_ffff)
	) {
		throw new WGSLError(
			`A Philox counter must be 4 integers, each from 0 to 0xffffffff; received ${preview(counter)}.`,
			{ code: 'ARGUMENT', context: { counter } },
		)
	}
	if (
		!isArray(key) ||
		key.length !== 2 ||
		!key.every((word) => isSafeInteger(word) && word >= 0 && word <= 0xffff_ffff)
	) {
		throw new WGSLError(
			`A Philox key must be 2 integers, each from 0 to 0xffffffff; received ${preview(key)}.`,
			{ code: 'ARGUMENT', context: { key } },
		)
	}
	const [x0, x1, x2, x3] = counter
	const [k0, k1] = key
	const [out0, out1, out2, out3] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].reduce<
		readonly [number, number, number, number, number, number]
	>(
		([c0, c1, c2, c3, key0, key1]) => {
			const p0 = 0xd251_1f53n * BigInt(c0)
			const p1 = 0xcd9e_8d57n * BigInt(c2)
			const hi0 = Number((p0 >> 32n) & 0xffff_ffffn)
			const lo0 = Number(p0 & 0xffff_ffffn)
			const hi1 = Number((p1 >> 32n) & 0xffff_ffffn)
			const lo1 = Number(p1 & 0xffff_ffffn)
			return [
				(hi1 ^ c1 ^ key0) >>> 0,
				lo1 >>> 0,
				(hi0 ^ c3 ^ key1) >>> 0,
				lo0 >>> 0,
				(key0 + 0x9e37_79b9) >>> 0,
				(key1 + 0xbb67_ae85) >>> 0,
			]
		},
		[x0, x1, x2, x3, k0, k1],
	)
	const result: readonly [number, number, number, number] = [out0, out1, out2, out3]
	return Object.freeze(result)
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
 * positive safe integer, and with code `LIMIT` when the grid exceeds `limit` on `y`, exceeds a
 * `u32` axis count, or makes `x * y` exceed `2^32` (which would wrap `readPlace`).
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
	if (y > limit || x > 0xffff_ffff || x * y > 0x1_0000_0000) {
		const cap = limit <= 65_536 ? limit * limit : 0x1_0000_0000
		throw new WGSLError(
			`A dispatch of ${total} workgroups passes the two-axis u32 grid limit under ${limit} per axis; split it into dispatches of at most ${cap} workgroups.`,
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
