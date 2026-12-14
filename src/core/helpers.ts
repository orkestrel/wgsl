import type {
	WGSLAffinePair,
	WGSLDecayPair,
	WGSLFloatPair,
	WGSLFragment,
	WGSLGrid,
	WGSLMonoid,
	WGSLProgram,
	WGSLRenderOptions,
	WGSLSection,
	WGSLSectionRole,
	WGSLVariant,
} from './types.js'
import {
	isArray,
	isBoolean,
	isNonEmptyString,
	isNonNegativeInteger,
	isNumber,
	isRecord,
	isSafeInteger,
	isString,
	preview,
} from '@orkestrel/contract'
import {
	WGSL_EXTENSIONS,
	WGSL_LANGUAGES,
	WGSL_MONOID_LAYOUTS,
	WGSL_POLAR_COEFFICIENTS,
} from './constants.js'
import { WGSLError } from './errors.js'
import { isWGSLFloatPair } from './validators.js'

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
 * unpackWGSLSignedBytes(0x80ff_7f01) // [1, 127, -1, -128]
 * ```
 */
export function unpackWGSLSignedBytes(word: number): readonly [number, number, number, number] {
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
 * The first value lands in byte 0, the lowest, so it inverts `unpackWGSLSignedBytes`. Thrown with
 * code `ARGUMENT` when `values` is not an array of 4 integers, each from `-128` to `127`.
 *
 * @param values - The 4 signed bytes, byte 0 first
 * @returns The packed word, from `0` to `0xffffffff`
 *
 * @example
 * ```ts
 * packWGSLSignedBytes([1, 127, -1, -128]) // 0x80ff7f01
 * ```
 */
export function packWGSLSignedBytes(values: readonly [number, number, number, number]): number {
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

/**
 * Computes the Gauss error function `erf(value)` to IEEE-754 `f64` accuracy, pairing with `computeErf` in `WGSL_SPECIAL`.
 *
 * @remarks
 * Uses Cody's rational Chebyshev approximation directly for `|value| <= 0.46875` and delegates
 * larger magnitudes to `computeWGSLErfc` so `erf(x)` keeps full double precision and preserves `-0`,
 * `±Infinity`, and `NaN`. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The real input
 * @returns The value of `erf(value)` in `[-1, 1]`
 *
 * @example
 * ```ts
 * computeWGSLErf(0) // 0
 * ```
 */
export function computeWGSLErf(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`An error-function input must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Number.isNaN(value) || value === 0) return value
	const ax = Math.abs(value)
	if (ax > 0.468_75) {
		return (value < 0 ? -1 : 1) * (1 - computeWGSLErfc(ax))
	}
	const y = value * value
	const num =
		(((1.857_777_061_846_031_5e-1 * y + 3.161_123_743_870_565_5) * y + 1.138_641_541_510_501_6e2) *
			y +
			3.774_852_376_853_02e2) *
			y +
		3209.377_589_138_469_4
	const den =
		(((y + 2.360_129_095_234_412e1) * y + 2.440_246_379_344_441_7e2) * y +
			1.282_616_526_077_372_3e3) *
			y +
		2844.236_833_439_171
	return (value * num) / den
}

/**
 * Computes the complementary error function `erfc(value)` without tail cancellation, pairing with `computeErfc` in `WGSL_SPECIAL`.
 *
 * @remarks
 * Uses Cody's rational Chebyshev approximation with exact `1/16` exponential range splitting so
 * `erfc(value)` stays accurate into the subnormal tail (`value <= 27.3`), returns `1` at `±0`, `0`
 * at `+Infinity`, `2` at `-Infinity`, and `NaN` for `NaN`. Thrown with code `ARGUMENT` when `value`
 * is not a number.
 *
 * @param value - The real input
 * @returns The value of `erfc(value)` in `[0, 2]`
 *
 * @example
 * ```ts
 * computeWGSLErfc(0) // 1
 * ```
 */
export function computeWGSLErfc(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(
			`A complementary error-function input must be a number; received ${preview(value)}.`,
			{ code: 'ARGUMENT', context: { value } },
		)
	}
	if (Number.isNaN(value)) return Number.NaN
	if (value === 0) return 1
	const ax = Math.abs(value)
	if (ax <= 0.468_75) return 1 - computeWGSLErf(value)
	if (ax >= 27.3) return value > 0 ? 0 : 2
	const xsq = Math.trunc(ax * 16) / 16
	const del = (ax - xsq) * (ax + xsq)
	const scale = Math.exp(-xsq * xsq) * Math.exp(-del)
	const invSq = 1 / (ax * ax)
	const pos =
		ax <= 4
			? (scale *
					((((((((2.153_115_354_744_038_3e-8 * ax + 5.641_884_969_886_701e-1) * ax +
						8.883_149_794_388_377) *
						ax +
						6.611_919_063_714_163e1) *
						ax +
						298.635_138_197_400_1) *
						ax +
						8.819_522_212_417_691e2) *
						ax +
						1712.047_612_634_070_7) *
						ax +
						2051.078_377_826_071_6) *
						ax +
						1230.339_354_797_997_2)) /
				((((((((ax + 1.574_492_611_070_983_5e1) * ax + 1.176_939_508_913_125e2) * ax +
					5.371_811_018_620_099e2) *
					ax +
					1621.389_574_566_690_3) *
					ax +
					3290.799_235_733_459_7) *
					ax +
					4.362_619_090_143_247e3) *
					ax +
					3.439_367_674_143_721_6e3) *
					ax +
					1230.339_354_803_749_3)
			: (scale *
					(0.564_189_583_547_756_3 -
						(invSq *
							(((((0.016_315_387_137_302_097 * invSq + 0.305_326_634_961_232_36) * invSq +
								0.360_344_899_949_804_45) *
								invSq +
								0.125_781_726_111_229_26) *
								invSq +
								0.016_083_785_148_742_28) *
								invSq +
								6.587_491_615_298_378e-4)) /
							(((((invSq + 2.568_520_192_289_822) * invSq + 1.872_952_849_923_460_4) * invSq +
								0.527_905_102_951_428_5) *
								invSq +
								6.051_834_131_244_132e-2) *
								invSq +
								2.335_204_976_268_692e-3))) /
				ax
	return value < 0 ? 2 - pos : pos
}

/**
 * Computes the inverse Gauss error function `erfinv(value)` to IEEE-754 `f64` accuracy, pairing with `computeInverseErf` in `WGSL_SPECIAL`.
 *
 * @remarks
 * Seeds with Giles's minimax approximation and polishes with two cubic Halley steps using
 * `computeWGSLErf` and `computeWGSLErfc`. Preserves `-0`, returns `±Infinity` at `±1`, and returns
 * `NaN` for `|value| > 1` or `NaN`. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The probability-domain input in `[-1, 1]`
 * @returns The real value `x` satisfying `erf(x) = value`
 *
 * @example
 * ```ts
 * computeWGSLInverseErf(0) // 0
 * ```
 */
export function computeWGSLInverseErf(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(
			`An inverse error-function input must be a number; received ${preview(value)}.`,
			{ code: 'ARGUMENT', context: { value } },
		)
	}
	if (Number.isNaN(value) || value === 0) return value
	const ay = Math.abs(value)
	if (ay > 1) return Number.NaN
	if (ay === 1) return value > 0 ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY
	if (ay < 1e-8) return value * 0.886_226_925_452_758
	const w = -Math.log((1 - ay) * (1 + ay))
	const t = w < 5 ? w - 2.5 : Math.sqrt(w) - 3
	const initial =
		w < 5
			? ay *
				((((((((2.810_226_36e-8 * t + 3.432_739_39e-7) * t - 3.523_387_7e-6) * t -
					4.391_506_54e-6) *
					t +
					0.000_218_580_87) *
					t -
					0.001_253_725_03) *
					t -
					0.004_177_681_64) *
					t +
					0.246_640_727) *
					t +
					1.501_409_41)
			: ay *
				((((((((-0.000_200_214_257 * t + 0.000_100_950_558) * t + 0.001_349_343_22) * t -
					0.003_673_428_44) *
					t +
					0.005_739_507_73) *
					t -
					0.007_622_461_3) *
					t +
					0.009_438_870_47) *
					t +
					1.001_674_06) *
					t +
					2.832_976_82)
	const refined = [0, 1].reduce((current) => {
		const error = ay > 0.5 ? 1 - ay - computeWGSLErfc(current) : computeWGSLErf(current) - ay
		const step = error / (1.128_379_167_095_512_6 * Math.exp(-current * current))
		return current - step / (1 + current * step)
	}, initial)
	return value < 0 ? -refined : refined
}

/**
 * Computes `ln(|Gamma(value)|)` to IEEE-754 `f64` accuracy, pairing with `computeLogGamma` in `WGSL_SPECIAL`.
 *
 * @remarks
 * Uses a zeta-series expansion near the zeros `1` and `2`, Lanczos `g = 7` on moderate positive
 * values, Stirling's asymptotic series above `1e8`, and Euler's reflection formula on negative
 * non-integers. Returns `+Infinity` at `±Infinity`, `±0`, and negative integers, `0` at `1` and
 * `2`, and `NaN` for `NaN`. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The real input
 * @returns The natural logarithm of `|Gamma(value)|`
 *
 * @example
 * ```ts
 * computeWGSLLogGamma(1) // 0
 * ```
 */
export function computeWGSLLogGamma(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A log-gamma input must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Number.isNaN(value)) return Number.NaN
	if (!Number.isFinite(value)) return Number.POSITIVE_INFINITY
	if (value <= 0 && Math.floor(value) === value) return Number.POSITIVE_INFINITY
	if (value === 1 || value === 2) return 0
	if (value < 0) {
		const reduced = Math.abs(value - Math.round(value))
		return (
			Math.log(Math.PI) - Math.log(Math.sin(Math.PI * reduced)) - computeWGSLLogGamma(1 - value)
		)
	}
	if (Math.abs(value - 1) < 1e-4) {
		const u = value - 1
		return (
			u *
			(-0.577_215_664_901_532_9 +
				u *
					(0.822_467_033_424_113_2 + u * (-0.400_685_634_386_531_4 + u * 0.270_580_808_427_784_5)))
		)
	}
	if (Math.abs(value - 2) < 1e-4) {
		const u = value - 2
		return computeWGSLLogGamma(1 + u) + Math.log1p(u)
	}
	if (value > 1e8) {
		return (value - 0.5) * Math.log(value) - value + 0.918_938_533_204_672_7 + 1 / (12 * value)
	}
	if (value < 0.5) {
		return computeWGSLLogGamma(value + 1) - Math.log(value)
	}
	const z = value - 1
	const sum =
		0.999_999_999_999_809_9 +
		676.520_368_121_885_1 / (z + 1) -
		1259.139_216_722_402_8 / (z + 2) +
		771.323_428_777_653_1 / (z + 3) -
		176.615_029_162_140_6 / (z + 4) +
		12.507_343_278_686_905 / (z + 5) -
		0.138_571_095_265_720_12 / (z + 6) +
		9.984_369_578_019_572e-6 / (z + 7) +
		1.505_632_735_149_311_6e-7 / (z + 8)
	const t = z + 7.5
	return 0.918_938_533_204_672_7 + (z + 0.5) * Math.log(t) - t + Math.log(sum)
}

/**
 * Divides two complex numbers using overflow-safe Smith division, as `divideComplex` in `WGSL_COMPLEX_ALGEBRA` does.
 *
 * @remarks
 * Prescales operands near the `f64` overflow threshold so finite quotients up to `±Number.MAX_VALUE`
 * avoid intermediate overflow. Thrown with code `ARGUMENT` when `left` or `right` is not a dense
 * 2-tuple of numbers.
 *
 * @param left - The dividend `(real, imaginary)`
 * @param right - The divisor `(real, imaginary)`
 * @returns The quotient `(real, imaginary)`, frozen
 *
 * @example
 * ```ts
 * divideWGSLComplex([4, 2], [1, 1]) // [3, -1]
 * ```
 */
export function divideWGSLComplex(
	left: readonly [number, number],
	right: readonly [number, number],
): readonly [number, number] {
	if (
		!isArray(left) ||
		left.length !== 2 ||
		!Object.hasOwn(left, 0) ||
		!Object.hasOwn(left, 1) ||
		!isNumber(left[0]) ||
		!isNumber(left[1])
	) {
		throw new WGSLError(
			`A complex dividend must be a dense 2-tuple of numbers; received ${preview(left)}.`,
			{ code: 'ARGUMENT', context: { left } },
		)
	}
	if (
		!isArray(right) ||
		right.length !== 2 ||
		!Object.hasOwn(right, 0) ||
		!Object.hasOwn(right, 1) ||
		!isNumber(right[0]) ||
		!isNumber(right[1])
	) {
		throw new WGSLError(
			`A complex divisor must be a dense 2-tuple of numbers; received ${preview(right)}.`,
			{ code: 'ARGUMENT', context: { right } },
		)
	}
	const [rawA, rawB] = left
	const [rawC, rawD] = right
	const denomMax = Math.max(Math.abs(rawC), Math.abs(rawD))
	if (denomMax === 0) {
		const zeroResult: readonly [number, number] = [rawA / rawC, rawB / rawC]
		return Object.freeze(zeroResult)
	}
	const numMax = Math.max(Math.abs(rawA), Math.abs(rawB))
	if (!Number.isFinite(rawC) && !Number.isFinite(rawD) && Number.isFinite(numMax)) {
		const finiteOverInf: readonly [number, number] = [0, 0]
		return Object.freeze(finiteOverInf)
	}
	const scaleDenom = Number.isFinite(denomMax) && denomMax > 1e300
	const scaleNumOnly = !scaleDenom && Number.isFinite(numMax) && numMax > 1e300
	const a = scaleDenom || scaleNumOnly ? rawA * 0.25 : rawA
	const b = scaleDenom || scaleNumOnly ? rawB * 0.25 : rawB
	const c = scaleDenom ? rawC * 0.25 : rawC
	const d = scaleDenom ? rawD * 0.25 : rawD
	const post = scaleNumOnly ? 4 : 1
	if (Math.abs(c) >= Math.abs(d)) {
		const ratio = d / c
		const denom = c + d * ratio
		const result: readonly [number, number] = [
			((a + b * ratio) / denom) * post,
			((b - a * ratio) / denom) * post,
		]
		return Object.freeze(result)
	}
	const ratio = c / d
	const denom = d + c * ratio
	const result: readonly [number, number] = [
		((a * ratio + b) / denom) * post,
		((b * ratio - a) / denom) * post,
	]
	return Object.freeze(result)
}

/**
 * Multiplies two scalar-last (`xyzw`) Hamilton quaternions, as `multiplyQuaternion` in `WGSL_QUATERNION` does.
 *
 * @remarks
 * Thrown with code `ARGUMENT` when `left` or `right` is not a dense 4-tuple of numbers.
 *
 * @param left - The left quaternion `[x, y, z, w]`
 * @param right - The right quaternion `[x, y, z, w]`
 * @returns The product quaternion `[x, y, z, w]`, frozen
 *
 * @example
 * ```ts
 * multiplyWGSLQuaternion([1, 0, 0, 0], [0, 1, 0, 0]) // [0, 0, 1, 0]
 * ```
 */
export function multiplyWGSLQuaternion(
	left: readonly [number, number, number, number],
	right: readonly [number, number, number, number],
): readonly [number, number, number, number] {
	if (
		!isArray(left) ||
		left.length !== 4 ||
		![0, 1, 2, 3].every((index) => Object.hasOwn(left, index) && isNumber(left[index]))
	) {
		throw new WGSLError(
			`A left quaternion must be a dense 4-tuple of numbers; received ${preview(left)}.`,
			{ code: 'ARGUMENT', context: { left } },
		)
	}
	if (
		!isArray(right) ||
		right.length !== 4 ||
		![0, 1, 2, 3].every((index) => Object.hasOwn(right, index) && isNumber(right[index]))
	) {
		throw new WGSLError(
			`A right quaternion must be a dense 4-tuple of numbers; received ${preview(right)}.`,
			{ code: 'ARGUMENT', context: { right } },
		)
	}
	const [lx, ly, lz, lw] = left
	const [rx, ry, rz, rw] = right
	const result: readonly [number, number, number, number] = [
		lw * rx + lx * rw + ly * rz - lz * ry,
		lw * ry - lx * rz + ly * rw + lz * rx,
		lw * rz + lx * ry - ly * rx + lz * rw,
		lw * rw - lx * rx - ly * ry - lz * rz,
	]
	return Object.freeze(result)
}

/**
 * Rotates a 3D vector by a scalar-last (`xyzw`) unit quaternion, as `rotateVector` in `WGSL_QUATERNION` does.
 *
 * @remarks
 * Evaluates `vector + w * t + cross(q.xyz, t)` with `t = 2 * cross(q.xyz, vector)`. Thrown with
 * code `ARGUMENT` when `rotation` is not a dense 4-tuple of numbers or `vector` is not a dense
 * 3-tuple of numbers.
 *
 * @param rotation - The unit quaternion `[x, y, z, w]`
 * @param vector - The 3D vector `[x, y, z]`
 * @returns The rotated 3D vector `[x, y, z]`, frozen
 *
 * @example
 * ```ts
 * rotateWGSLVector([0, 0, 0, 1], [1, 2, 3]) // [1, 2, 3]
 * ```
 */
export function rotateWGSLVector(
	rotation: readonly [number, number, number, number],
	vector: readonly [number, number, number],
): readonly [number, number, number] {
	if (
		!isArray(rotation) ||
		rotation.length !== 4 ||
		![0, 1, 2, 3].every((index) => Object.hasOwn(rotation, index) && isNumber(rotation[index]))
	) {
		throw new WGSLError(
			`A rotation quaternion must be a dense 4-tuple of numbers; received ${preview(rotation)}.`,
			{ code: 'ARGUMENT', context: { rotation } },
		)
	}
	if (
		!isArray(vector) ||
		vector.length !== 3 ||
		![0, 1, 2].every((index) => Object.hasOwn(vector, index) && isNumber(vector[index]))
	) {
		throw new WGSLError(
			`A vector to rotate must be a dense 3-tuple of numbers; received ${preview(vector)}.`,
			{ code: 'ARGUMENT', context: { vector } },
		)
	}
	const [qx, qy, qz, qw] = rotation
	const [vx, vy, vz] = vector
	const tx = 2 * (qy * vz - qz * vy)
	const ty = 2 * (qz * vx - qx * vz)
	const tz = 2 * (qx * vy - qy * vx)
	const result: readonly [number, number, number] = [
		vx + qw * tx + (qy * tz - qz * ty),
		vy + qw * ty + (qz * tx - qx * tz),
		vz + qw * tz + (qx * ty - qy * tx),
	]
	return Object.freeze(result)
}

/**
 * Inverts a column-major `3x3` matrix, as `invertMatrix3` in `WGSL_MATRIX` does.
 *
 * @remarks
 * Reads the 9-tuple in WGSL `mat3x3f` column-major order (`[c0.x, c0.y, c0.z, c1.x, c1.y, c1.z,
 * c2.x, c2.y, c2.z]`). Singular inputs produce non-finite components from division by zero,
 * matching `invertMatrix3`. Thrown with code `ARGUMENT` when `elements` is not a dense 9-tuple of
 * numbers.
 *
 * @param elements - The column-major 9-tuple of matrix entries
 * @returns The column-major 9-tuple of inverse matrix entries, frozen
 *
 * @example
 * ```ts
 * invertWGSLMatrix3([2, 0, 0, 0, 4, 0, 0, 0, 8])[0] // 0.5
 * ```
 */
export function invertWGSLMatrix3(
	elements: readonly [number, number, number, number, number, number, number, number, number],
): readonly [number, number, number, number, number, number, number, number, number] {
	if (
		!isArray(elements) ||
		elements.length !== 9 ||
		![0, 1, 2, 3, 4, 5, 6, 7, 8].every(
			(index) => Object.hasOwn(elements, index) && isNumber(elements[index]),
		)
	) {
		throw new WGSLError(
			`A 3x3 matrix must be a dense 9-tuple of numbers; received ${preview(elements)}.`,
			{ code: 'ARGUMENT', context: { elements } },
		)
	}
	const [m0, m1, m2, m3, m4, m5, m6, m7, m8] = elements
	const r0x = m4 * m8 - m5 * m7
	const r0y = m5 * m6 - m3 * m8
	const r0z = m3 * m7 - m4 * m6
	const r1x = m7 * m2 - m8 * m1
	const r1y = m8 * m0 - m6 * m2
	const r1z = m6 * m1 - m7 * m0
	const r2x = m1 * m5 - m2 * m4
	const r2y = m2 * m3 - m0 * m5
	const r2z = m0 * m4 - m1 * m3
	const invDet = 1 / (m0 * r0x + m1 * r0y + m2 * r0z)
	const result: readonly [number, number, number, number, number, number, number, number, number] =
		[
			r0x * invDet,
			r1x * invDet,
			r2x * invDet,
			r0y * invDet,
			r1y * invDet,
			r2y * invDet,
			r0z * invDet,
			r1z * invDet,
			r2z * invDet,
		]
	return Object.freeze(result)
}

/**
 * Encodes a 16-bit 2D grid coordinate into a 32-bit Morton Z-order code, as `encodeMorton2` in `WGSL_MORTON` does.
 *
 * @remarks
 * Interleaves `x` into even bits and `y` into odd bits. Thrown with code `ARGUMENT` when `x` or
 * `y` is not a non-negative integer from `0` to `65535`, `-0` included.
 *
 * @param x - The 16-bit unsigned x coordinate
 * @param y - The 16-bit unsigned y coordinate
 * @returns The 32-bit unsigned Morton code
 *
 * @example
 * ```ts
 * encodeWGSLMorton2(1, 2) // 9
 * ```
 */
export function encodeWGSLMorton2(x: number, y: number): number {
	if (!isNonNegativeInteger(x) || x > 0xffff) {
		throw new WGSLError(
			`A 2D Morton x coordinate must be an integer from 0 to 65535; received ${preview(x)}.`,
			{ code: 'ARGUMENT', context: { x } },
		)
	}
	if (!isNonNegativeInteger(y) || y > 0xffff) {
		throw new WGSLError(
			`A 2D Morton y coordinate must be an integer from 0 to 65535; received ${preview(y)}.`,
			{ code: 'ARGUMENT', context: { y } },
		)
	}
	const x1 = (x | (x << 8)) & 0x00ff_00ff
	const x2 = (x1 | (x1 << 4)) & 0x0f0f_0f0f
	const x3 = (x2 | (x2 << 2)) & 0x3333_3333
	const sx = (x3 | (x3 << 1)) & 0x5555_5555
	const y1 = (y | (y << 8)) & 0x00ff_00ff
	const y2 = (y1 | (y1 << 4)) & 0x0f0f_0f0f
	const y3 = (y2 | (y2 << 2)) & 0x3333_3333
	const sy = (y3 | (y3 << 1)) & 0x5555_5555
	return (sx | (sy << 1)) >>> 0
}

/**
 * Decodes a 32-bit Morton Z-order code into 16-bit 2D grid coordinates, as `decodeMorton2` in `WGSL_MORTON` does.
 *
 * @remarks
 * Inverts `encodeWGSLMorton2` across all 32-bit codes. Thrown with code `ARGUMENT` when `code` is
 * not an unsigned 32-bit integer from `0` to `0xffffffff`, `-0` included.
 *
 * @param code - The 32-bit unsigned Morton code
 * @returns The decoded `[x, y]` coordinate pair, frozen
 *
 * @example
 * ```ts
 * decodeWGSLMorton2(9) // [1, 2]
 * ```
 */
export function decodeWGSLMorton2(code: number): readonly [number, number] {
	if (!isNonNegativeInteger(code) || code > 0xffff_ffff) {
		throw new WGSLError(
			`A Morton code must be an integer from 0 to 0xffffffff; received ${preview(code)}.`,
			{ code: 'ARGUMENT', context: { code } },
		)
	}
	const x0 = code & 0x5555_5555
	const x1 = (x0 | (x0 >>> 1)) & 0x3333_3333
	const x2 = (x1 | (x1 >>> 2)) & 0x0f0f_0f0f
	const x3 = (x2 | (x2 >>> 4)) & 0x00ff_00ff
	const x = (x3 | (x3 >>> 8)) & 0x0000_ffff
	const y0 = (code >>> 1) & 0x5555_5555
	const y1 = (y0 | (y0 >>> 1)) & 0x3333_3333
	const y2 = (y1 | (y1 >>> 2)) & 0x0f0f_0f0f
	const y3 = (y2 | (y2 >>> 4)) & 0x00ff_00ff
	const y = (y3 | (y3 >>> 8)) & 0x0000_ffff
	const point: readonly [number, number] = [x, y]
	return Object.freeze(point)
}

/**
 * Encodes a 10-bit 3D grid coordinate into a 30-bit Morton Z-order code, as `encodeMorton3` in `WGSL_MORTON` does.
 *
 * @remarks
 * Interleaves `x`, `y`, and `z` into bit lanes `3k`, `3k + 1`, and `3k + 2`. Thrown with code
 * `ARGUMENT` when `x`, `y`, or `z` is not a non-negative integer from `0` to `1023`, `-0` included.
 *
 * @param x - The 10-bit unsigned x coordinate
 * @param y - The 10-bit unsigned y coordinate
 * @param z - The 10-bit unsigned z coordinate
 * @returns The 30-bit unsigned Morton code
 *
 * @example
 * ```ts
 * encodeWGSLMorton3(1, 2, 3) // 53
 * ```
 */
export function encodeWGSLMorton3(x: number, y: number, z: number): number {
	if (!isNonNegativeInteger(x) || x > 0x3ff) {
		throw new WGSLError(
			`A 3D Morton x coordinate must be an integer from 0 to 1023; received ${preview(x)}.`,
			{ code: 'ARGUMENT', context: { x } },
		)
	}
	if (!isNonNegativeInteger(y) || y > 0x3ff) {
		throw new WGSLError(
			`A 3D Morton y coordinate must be an integer from 0 to 1023; received ${preview(y)}.`,
			{ code: 'ARGUMENT', context: { y } },
		)
	}
	if (!isNonNegativeInteger(z) || z > 0x3ff) {
		throw new WGSLError(
			`A 3D Morton z coordinate must be an integer from 0 to 1023; received ${preview(z)}.`,
			{ code: 'ARGUMENT', context: { z } },
		)
	}
	const x1 = (x | (x << 16)) & 0x0300_00ff
	const x2 = (x1 | (x1 << 8)) & 0x0300_f00f
	const x3 = (x2 | (x2 << 4)) & 0x030c_30c3
	const sx = (x3 | (x3 << 2)) & 0x0924_9249
	const y1 = (y | (y << 16)) & 0x0300_00ff
	const y2 = (y1 | (y1 << 8)) & 0x0300_f00f
	const y3 = (y2 | (y2 << 4)) & 0x030c_30c3
	const sy = (y3 | (y3 << 2)) & 0x0924_9249
	const z1 = (z | (z << 16)) & 0x0300_00ff
	const z2 = (z1 | (z1 << 8)) & 0x0300_f00f
	const z3 = (z2 | (z2 << 4)) & 0x030c_30c3
	const sz = (z3 | (z3 << 2)) & 0x0924_9249
	return (sx | (sy << 1) | (sz << 2)) >>> 0
}

/**
 * Decodes a 32-bit Morton Z-order code into 10-bit 3D grid coordinates, as `decodeMorton3` in `WGSL_MORTON` does.
 *
 * @remarks
 * Reads the low 30 interleaved bits into `[x, y, z]`, inverting `encodeWGSLMorton3`. Thrown with
 * code `ARGUMENT` when `code` is not an unsigned 32-bit integer from `0` to `0xffffffff`, `-0`
 * included.
 *
 * @param code - The 32-bit unsigned Morton code
 * @returns The decoded `[x, y, z]` coordinate triple, frozen
 *
 * @example
 * ```ts
 * decodeWGSLMorton3(53) // [1, 2, 3]
 * ```
 */
export function decodeWGSLMorton3(code: number): readonly [number, number, number] {
	if (!isNonNegativeInteger(code) || code > 0xffff_ffff) {
		throw new WGSLError(
			`A Morton code must be an integer from 0 to 0xffffffff; received ${preview(code)}.`,
			{ code: 'ARGUMENT', context: { code } },
		)
	}
	const x0 = code & 0x0924_9249
	const x1 = (x0 | (x0 >>> 2)) & 0x030c_30c3
	const x2 = (x1 | (x1 >>> 4)) & 0x0300_f00f
	const x3 = (x2 | (x2 >>> 8)) & 0x0300_00ff
	const x = (x3 | (x3 >>> 16)) & 0x0000_03ff
	const y0 = (code >>> 1) & 0x0924_9249
	const y1 = (y0 | (y0 >>> 2)) & 0x030c_30c3
	const y2 = (y1 | (y1 >>> 4)) & 0x0300_f00f
	const y3 = (y2 | (y2 >>> 8)) & 0x0300_00ff
	const y = (y3 | (y3 >>> 16)) & 0x0000_03ff
	const z0 = (code >>> 2) & 0x0924_9249
	const z1 = (z0 | (z0 >>> 2)) & 0x030c_30c3
	const z2 = (z1 | (z1 >>> 4)) & 0x0300_f00f
	const z3 = (z2 | (z2 >>> 8)) & 0x0300_00ff
	const z = (z3 | (z3 >>> 16)) & 0x0000_03ff
	const point: readonly [number, number, number] = [x, y, z]
	return Object.freeze(point)
}

/**
 * Encodes an IEEE-754 `f64` number into a frozen `WGSLFloatPair` (`head`, `tail`) for `WGSL_DOUBLE`.
 *
 * @remarks
 * Sets `head = Math.fround(value)` and `tail = Math.fround(value - head)` for finite `f32` heads.
 * Non-finite heads (`±Infinity`, `NaN`, and finite values past the `f32` overflow threshold) set
 * `tail` to `0` so `decodeWGSLDouble` recovers `head` without `Infinity - Infinity` cancellation;
 * `-0` encodes as `{ head: -0, tail: -0 }` so `-0` round-trips through `decodeWGSLDouble`. Thrown
 * with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The double-precision number to split
 * @returns The frozen `{ head, tail }` pair
 *
 * @example
 * ```ts
 * encodeWGSLDouble(1.5) // { head: 1.5, tail: 0 }
 * ```
 */
export function encodeWGSLDouble(value: number): WGSLFloatPair {
	if (!isNumber(value)) {
		throw new WGSLError(`A double value to encode must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Object.is(value, -0)) {
		return Object.freeze({ head: -0, tail: -0 })
	}
	const head = Math.fround(value)
	if (!Number.isFinite(head)) {
		return Object.freeze({ head, tail: 0 })
	}
	const tail = Math.fround(value - head)
	return Object.freeze({ head, tail })
}

/**
 * Decodes a `WGSLFloatPair` back into an IEEE-754 `f64` number as `pair.head + pair.tail`.
 *
 * @remarks
 * Validates `pair` with `isWGSLFloatPair` so non-records, missing or extra keys, non-numbers, and
 * finite values past `±3.4028234663852886e38` throw with code `ARGUMENT`.
 *
 * @param pair - The float pair to sum
 * @returns The combined `f64` value
 *
 * @example
 * ```ts
 * decodeWGSLDouble(encodeWGSLDouble(Math.PI)) // 3.1415926535897967
 * ```
 */
export function decodeWGSLDouble(pair: WGSLFloatPair): number {
	if (!isWGSLFloatPair(pair)) {
		throw new WGSLError(
			`A float pair must have f32-bounded numeric head and tail fields; received ${preview(pair)}.`,
			{ code: 'ARGUMENT', context: { pair } },
		)
	}
	return pair.head + pair.tail
}

/**
 * Widens OCP FP8 `E4M3FN` bits to the `f32` value they hold, as `widenE4M3` in `WGSL_FP8` does.
 *
 * @remarks
 * Decodes signed zeros (`0x00`/`0x80`), subnormals (`2^-9` to `7 * 2^-9`), normals up to `±448`,
 * and `NaN` (`0x7f`/`0xff`). Thrown with code `ARGUMENT` when `bits` is not a non-negative integer
 * from `0` to `255`, `-0` included.
 *
 * @param bits - The 8-bit `E4M3FN` pattern
 * @returns The widened numeric value
 *
 * @example
 * ```ts
 * widenWGSLE4M3(0x38) // 1
 * ```
 */
export function widenWGSLE4M3(bits: number): number {
	if (!isNonNegativeInteger(bits) || bits > 0xff) {
		throw new WGSLError(
			`E4M3FN bits must be an integer from 0 to 255; received ${preview(bits)}.`,
			{ code: 'ARGUMENT', context: { bits } },
		)
	}
	const signBit = (bits & 0x80) << 24
	const exponent = (bits >>> 3) & 0x0f
	const fraction = bits & 0x07
	if (exponent === 0x0f && fraction === 0x07) return Number.NaN
	const top = 31 - Math.clz32(fraction)
	const word =
		exponent !== 0
			? signBit | ((exponent + 120) << 23) | (fraction << 20)
			: fraction === 0
				? signBit
				: signBit | ((top + 118) << 23) | ((fraction << (23 - top)) & 0x7f_ffff)
	const view = new DataView(new ArrayBuffer(4))
	view.setUint32(0, word >>> 0)
	return view.getFloat32(0)
}

/**
 * Narrows a number to OCP FP8 `E4M3FN` bits with round-to-nearest-even and finite saturation, as `narrowE4M3` in `WGSL_FP8` does.
 *
 * @remarks
 * Rounds first to `f32`, then rounds ties to even into `E4M3FN`: `-0` maps to `0x80`, magnitudes
 * at or above `448` (including `±Infinity`) saturate to `0x7e`/`0xfe`, and `NaN` maps to `0x7f`.
 * Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The value to narrow
 * @returns The 8-bit `E4M3FN` pattern, from `0` to `255`
 *
 * @example
 * ```ts
 * narrowWGSLE4M3(448) // 0x7e
 * ```
 */
export function narrowWGSLE4M3(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A value to narrow must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value)
	const bits = Number.isNaN(value) ? 0x7fc0_0000 : view.getUint32(0)
	const signBit = (bits >>> 24) & 0x80
	const magnitude = bits & 0x7fff_ffff
	if (magnitude > 0x7f80_0000) return signBit | 0x7f
	if (magnitude >= 0x43e0_0000) return signBit | 0x7e
	if (magnitude >= 0x3c80_0000) {
		return signBit | ((magnitude + 0x7_ffff + ((magnitude >>> 20) & 1) - 0x3c00_0000) >>> 20)
	}
	if (magnitude <= 0x3a80_0000) return signBit
	const shift = 141 - (magnitude >>> 23)
	const mantissa = (magnitude & 0x7f_ffff) | 0x80_0000
	const kept = mantissa >>> shift
	const rest = mantissa & ((1 << shift) - 1)
	const midpoint = 1 << (shift - 1)
	const up = rest > midpoint || (rest === midpoint && (kept & 1) === 1)
	return signBit | (kept + (up ? 1 : 0))
}

/**
 * Widens OCP FP8 `E5M2` bits to the `f32` value they hold, as `widenE5M2` in `WGSL_FP8` does.
 *
 * @remarks
 * Decodes signed zeros (`0x00`/`0x80`), subnormals (`2^-16` to `3 * 2^-16`), normals up to
 * `±57344`, `±Infinity` (`0x7c`/`0xfc`), and `NaN` (`0x7d..0x7f`, `0xfd..0xff`). Thrown with code
 * `ARGUMENT` when `bits` is not a non-negative integer from `0` to `255`, `-0` included.
 *
 * @param bits - The 8-bit `E5M2` pattern
 * @returns The widened numeric value
 *
 * @example
 * ```ts
 * widenWGSLE5M2(0x3c) // 1
 * ```
 */
export function widenWGSLE5M2(bits: number): number {
	if (!isNonNegativeInteger(bits) || bits > 0xff) {
		throw new WGSLError(`E5M2 bits must be an integer from 0 to 255; received ${preview(bits)}.`, {
			code: 'ARGUMENT',
			context: { bits },
		})
	}
	const signBit = (bits & 0x80) << 24
	const exponent = (bits >>> 2) & 0x1f
	const fraction = bits & 0x03
	const top = 31 - Math.clz32(fraction)
	const word =
		exponent === 0x1f
			? signBit | 0x7f80_0000 | (fraction << 21)
			: exponent !== 0
				? signBit | ((exponent + 112) << 23) | (fraction << 21)
				: fraction === 0
					? signBit
					: signBit | ((top + 111) << 23) | ((fraction << (23 - top)) & 0x7f_ffff)
	const view = new DataView(new ArrayBuffer(4))
	view.setUint32(0, word >>> 0)
	return view.getFloat32(0)
}

/**
 * Narrows a number to OCP FP8 `E5M2` bits with IEEE-754 round-to-nearest-even, as `narrowE5M2` in `WGSL_FP8` does.
 *
 * @remarks
 * Rounds first to `f32`, then rounds ties to even into `E5M2`: `-0` maps to `0x80`, magnitudes at
 * or above `61440` overflow to `±Infinity` (`0x7c`/`0xfc`), and `NaN` maps to `0x7e`. Thrown with
 * code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The value to narrow
 * @returns The 8-bit `E5M2` pattern, from `0` to `255`
 *
 * @example
 * ```ts
 * narrowWGSLE5M2(61_440) // 0x7c
 * ```
 */
export function narrowWGSLE5M2(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A value to narrow must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	const view = new DataView(new ArrayBuffer(4))
	view.setFloat32(0, value)
	const bits = Number.isNaN(value) ? 0x7fc0_0000 : view.getUint32(0)
	const signBit = (bits >>> 24) & 0x80
	const magnitude = bits & 0x7fff_ffff
	if (magnitude > 0x7f80_0000) return signBit | 0x7e | ((magnitude >>> 21) & 0x03)
	if (magnitude >= 0x4770_0000) return signBit | 0x7c
	if (magnitude >= 0x3880_0000) {
		return signBit | ((magnitude + 0xf_ffff + ((magnitude >>> 21) & 1) - 0x3800_0000) >>> 21)
	}
	if (magnitude <= 0x3700_0000) return signBit
	const shift = 134 - (magnitude >>> 23)
	const mantissa = (magnitude & 0x7f_ffff) | 0x80_0000
	const kept = mantissa >>> shift
	const rest = mantissa & ((1 << shift) - 1)
	const midpoint = 1 << (shift - 1)
	const up = rest > midpoint || (rest === midpoint && (kept & 1) === 1)
	return signBit | (kept + (up ? 1 : 0))
}

/**
 * Samples one radical-inverse Halton coordinate strictly in `[0, 1)`, as `sampleHalton` in `WGSL_QUASI` does.
 *
 * @remarks
 * Base `2` takes the top 24 reversed bits scaled by `2^-24`, matching `sampleVanDerCorput`
 * bit-for-bit; larger bases clamp at `1 - 2^-24` (`0.9999999403953552`) so rounding never reaches
 * `1.0`. Thrown with code `ARGUMENT` when `index` is not an unsigned 32-bit integer (`-0` refused)
 * or `base` is not an integer from `2` to `0xffffffff` (`-0` refused).
 *
 * @param index - The 0-based sequence index (`0` to `0xffffffff`)
 * @param base - The integer radix (`2` to `0xffffffff`)
 * @returns The sample strictly in `[0, 1)`
 *
 * @example
 * ```ts
 * sampleWGSLHalton(1, 2) // 0.5
 * ```
 */
export function sampleWGSLHalton(index: number, base: number): number {
	if (!isNonNegativeInteger(index) || index > 0xffff_ffff) {
		throw new WGSLError(
			`A Halton index must be an integer from 0 to 0xffffffff; received ${preview(index)}.`,
			{ code: 'ARGUMENT', context: { index } },
		)
	}
	if (!isNonNegativeInteger(base) || base < 2 || base > 0xffff_ffff) {
		throw new WGSLError(
			`A Halton base must be an integer from 2 to 0xffffffff; received ${preview(base)}.`,
			{ code: 'ARGUMENT', context: { base } },
		)
	}
	if (index === 0) return 0
	if (base === 2) {
		const b1 = ((index >>> 1) & 0x5555_5555) | ((index & 0x5555_5555) << 1)
		const b2 = ((b1 >>> 2) & 0x3333_3333) | ((b1 & 0x3333_3333) << 2)
		const b4 = ((b2 >>> 4) & 0x0f0f_0f0f) | ((b2 & 0x0f0f_0f0f) << 4)
		const b8 = ((b4 >>> 8) & 0x00ff_00ff) | ((b4 & 0x00ff_00ff) << 8)
		const reversed = ((b8 >>> 16) | (b8 << 16)) >>> 0
		return (reversed >>> 8) * 5.960_464_477_539_063e-8
	}
	const [sum] = Array.from({ length: 21 }).reduce<
		readonly [acc: number, rem: number, factor: number]
	>(
		([acc, rem, factor]) => {
			if (rem === 0) return [acc, 0, factor]
			const nextFactor = factor / base
			return [acc + (rem % base) * nextFactor, Math.floor(rem / base), nextFactor]
		},
		[0, index, 1],
	)
	return Math.min(sum, 0.999_999_940_395_355_2)
}

/**
 * Samples one 2D plastic-constant (`R2`) quasi-random point strictly in `[0, 1)^2`, as `samplePlastic2` in `WGSL_QUASI` does.
 *
 * @remarks
 * Uses 32-bit fixed-point Weyl recurrence (`0x80000000 + index * 0xc13fa9a9`,
 * `0x80000000 + index * 0x91e10da5`) truncated to the top 24 bits and scaled by `2^-24`, matching
 * `samplePlastic2` bit-for-bit up to `index = 0xffffffff`. Thrown with code `ARGUMENT` when `index`
 * is not an unsigned 32-bit integer, `-0` included.
 *
 * @param index - The 0-based sequence index (`0` to `0xffffffff`)
 * @returns The 2D sample strictly in `[0, 1)^2`, frozen
 *
 * @example
 * ```ts
 * sampleWGSLPlastic2(0) // [0.5, 0.5]
 * ```
 */
export function sampleWGSLPlastic2(index: number): readonly [number, number] {
	if (!isNonNegativeInteger(index) || index > 0xffff_ffff) {
		throw new WGSLError(
			`A Plastic2 index must be an integer from 0 to 0xffffffff; received ${preview(index)}.`,
			{ code: 'ARGUMENT', context: { index } },
		)
	}
	const x = ((0x8000_0000 + Math.imul(index, 0xc13f_a9a9)) >>> 8) * 5.960_464_477_539_063e-8
	const y = ((0x8000_0000 + Math.imul(index, 0x91e1_0da5)) >>> 8) * 5.960_464_477_539_063e-8
	const point: readonly [number, number] = [x, y]
	return Object.freeze(point)
}

/**
 * Samples one 2D Sobol quasi-random point strictly in `[0, 1)^2`, as `sampleSobol2` in `WGSL_QUASI` does.
 *
 * @remarks
 * Computes dimension 0 from reversed index bits and dimension 1 from the Sobol primitive-polynomial
 * direction recurrence `v = v ^ (v >> 1)`, truncating both to the top 24 bits scaled by `2^-24` so
 * every output matches `sampleSobol2` bit-for-bit and stays strictly in `[0, 1)`. Thrown with code
 * `ARGUMENT` when `index` is not an unsigned 32-bit integer, `-0` included.
 *
 * @param index - The 0-based sequence index (`0` to `0xffffffff`)
 * @returns The 2D sample strictly in `[0, 1)^2`, frozen
 *
 * @example
 * ```ts
 * sampleWGSLSobol2(1) // [0.5, 0.5]
 * ```
 */
export function sampleWGSLSobol2(index: number): readonly [number, number] {
	if (!isNonNegativeInteger(index) || index > 0xffff_ffff) {
		throw new WGSLError(
			`A Sobol2 index must be an integer from 0 to 0xffffffff; received ${preview(index)}.`,
			{ code: 'ARGUMENT', context: { index } },
		)
	}
	const b1 = ((index >>> 1) & 0x5555_5555) | ((index & 0x5555_5555) << 1)
	const b2 = ((b1 >>> 2) & 0x3333_3333) | ((b1 & 0x3333_3333) << 2)
	const b4 = ((b2 >>> 4) & 0x0f0f_0f0f) | ((b2 & 0x0f0f_0f0f) << 4)
	const b8 = ((b4 >>> 8) & 0x00ff_00ff) | ((b4 & 0x00ff_00ff) << 8)
	const bits0 = ((b8 >>> 16) | (b8 << 16)) >>> 0
	const bitCount = index === 0 ? 0 : 32 - Math.clz32(index)
	const [bits1] = Array.from({ length: bitCount }).reduce<
		readonly [acc: number, direction: number, rem: number]
	>(
		([acc, direction, rem]) => [
			(rem & 1) !== 0 ? (acc ^ direction) >>> 0 : acc,
			(direction ^ (direction >>> 1)) >>> 0,
			rem >>> 1,
		],
		[0, 0x8000_0000, index],
	)
	const x = (bits0 >>> 8) * 5.960_464_477_539_063e-8
	const y = (bits1 >>> 8) * 5.960_464_477_539_063e-8
	const point: readonly [number, number] = [x, y]
	return Object.freeze(point)
}

/**
 * Computes the SiLU activation `value * sigmoid(value)` in IEEE single precision, pairing with `computeSilu` in `WGSL_ACTIVATION`.
 *
 * @remarks
 * Guards `value < -104` to `0` and `value >= 89` to `Math.fround(value)`, evaluates sigmoid
 * with `exp(-|value|)`, and returns single-precision values matching `computeSilu`. Thrown with code
 * `ARGUMENT` when `value` is not a number.
 *
 * @param value - The real input
 * @returns The activated `f32` value
 *
 * @example
 * ```ts
 * computeWGSLSilu(0) // 0
 * ```
 */
export function computeWGSLSilu(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A SiLU input must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Number.isNaN(value)) return Number.NaN
	const x = Math.fround(value)
	if (x < -104) return 0
	if (x >= 89) return x
	const decay = Math.fround(Math.exp(Math.fround(-Math.abs(x))))
	const prob = Math.fround(Math.fround(x >= 0 ? 1 : decay) / Math.fround(1 + decay))
	return Math.fround(x * prob)
}

/**
 * Computes the SwiGLU gated activation `computeWGSLSilu(gate) * value` in IEEE single precision, pairing with `computeSwiglu` in `WGSL_ACTIVATION`.
 *
 * @remarks
 * Thrown with code `ARGUMENT` when `gate` or `value` is not a number.
 *
 * @param gate - The gating input
 * @param value - The linear branch input
 * @returns The gated `f32` product
 *
 * @example
 * ```ts
 * computeWGSLSwiglu(0, 3) // 0
 * ```
 */
export function computeWGSLSwiglu(gate: number, value: number): number {
	if (!isNumber(gate) || !isNumber(value)) {
		throw new WGSLError(
			`SwiGLU inputs must be numbers; received (${preview(gate)}, ${preview(value)}).`,
			{ code: 'ARGUMENT', context: { gate, value } },
		)
	}
	return Math.fround(computeWGSLSilu(gate) * Math.fround(value))
}

/**
 * Computes the exact Gaussian Error Linear Unit `0.5 * value * erfc(-value / sqrt(2))` in IEEE single precision, pairing with `computeGelu` in `WGSL_ACTIVATION`.
 *
 * @remarks
 * Guards `value <= -14.3` to `0` and `value >= 14.3` to `Math.fround(value)` to prevent
 * infinity-times-zero `NaN` propagation, and delegates the negative tail to `computeWGSLErfc` for
 * cancellation-free accuracy. Thrown with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The real input
 * @returns The GELU-activated `f32` value
 *
 * @example
 * ```ts
 * computeWGSLGelu(0) // 0
 * ```
 */
export function computeWGSLGelu(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A GELU input must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Number.isNaN(value)) return Number.NaN
	const x = Math.fround(value)
	if (x <= -14.3) return 0
	if (x >= 14.3) return x
	const invSqrt2 = Math.fround(0.707_106_769)
	const tail = Math.fround(computeWGSLErfc(Math.fround(-x * invSqrt2)))
	return Math.fround(0.5 * x * tail)
}

/**
 * Computes the tanh-approximated GELU activation with cancellation-free sigmoid composition in IEEE single precision, pairing with `computeGeluTanh` in `WGSL_ACTIVATION`.
 *
 * @remarks
 * Evaluates `x * sigmoid(1.5957691 * (x + 0.044715 * x^3))` with `x > 15` -> `x` and `x < -15` -> `0`
 * bounds, matching `computeGeluTanh` without negative-tail cancellation or `x^3` overflow. Thrown
 * with code `ARGUMENT` when `value` is not a number.
 *
 * @param value - The real input
 * @returns The tanh-GELU `f32` value
 *
 * @example
 * ```ts
 * computeWGSLGeluTanh(0) // 0
 * ```
 */
export function computeWGSLGeluTanh(value: number): number {
	if (!isNumber(value)) {
		throw new WGSLError(`A tanh-GELU input must be a number; received ${preview(value)}.`, {
			code: 'ARGUMENT',
			context: { value },
		})
	}
	if (Number.isNaN(value)) return Number.NaN
	const x = Math.fround(value)
	if (x > 15) return x
	if (x < -15) return 0
	const x2 = Math.fround(x * x)
	const x3 = Math.fround(x2 * x)
	const inner = Math.fround(
		Math.fround(1.595_769_1) * Math.fround(x + Math.fround(Math.fround(0.044_715) * x3)),
	)
	const decay = Math.fround(Math.exp(Math.fround(-Math.abs(inner))))
	const prob = Math.fround(Math.fround(inner >= 0 ? 1 : decay) / Math.fround(1 + decay))
	return Math.fround(x * prob)
}

/**
 * Composes two 1D affine maps `left` then `right` (`x -> right.scale * (left.scale * x + left.shift) + right.shift`) in IEEE single precision, pairing with `mergeAffineState` in `WGSL_AFFINE`.
 *
 * @remarks
 * `left` is the earlier transition and `right` is the subsequent transition, returning
 * `{ scale: Math.fround(right.scale * left.scale), shift: Math.fround(right.scale * left.shift + right.shift) }`.
 * Notice composition is associative mathematically but not commutative (`left` before `right`).
 * Thrown with code `ARGUMENT` when either operand is not a plain `{ scale, shift }` record with
 * numeric fields.
 *
 * @param left - The first affine transition applied
 * @param right - The second affine transition applied after `left`
 * @returns The composed affine pair, frozen
 *
 * @example
 * ```ts
 * computeWGSLAffine({ scale: 2, shift: 1 }, { scale: 3, shift: 4 }) // { scale: 6, shift: 7 }
 * ```
 */
export function computeWGSLAffine(left: WGSLAffinePair, right: WGSLAffinePair): WGSLAffinePair {
	if (
		!isRecord(left) ||
		!isRecord(right) ||
		!isNumber(left.scale) ||
		!isNumber(left.shift) ||
		!isNumber(right.scale) ||
		!isNumber(right.shift)
	) {
		throw new WGSLError(
			'An affine composition needs { scale, shift } objects with numeric fields.',
			{
				code: 'ARGUMENT',
				context: { left, right },
			},
		)
	}
	const ls = Math.fround(left.scale)
	const lt = Math.fround(left.shift)
	const rs = Math.fround(right.scale)
	const rt = Math.fround(right.shift)
	return Object.freeze({
		scale: Math.fround(rs * ls),
		shift: Math.fround(Math.fround(rs * lt) + rt),
	})
}

/**
 * Computes the in-place Fast Walsh-Hadamard Transform of a power-of-two `f32` vector, pairing with `createWGSLHadamard`.
 *
 * @remarks
 * Requires `values.length >= 2` and a power of two (`(n & (n - 1)) === 0`). Runs radix-2
 * butterflies `(a, b) -> (a + b, a - b)` across stages `1, 2, 4, ..., n / 2` in IEEE single
 * precision and multiplies by `1 / sqrt(n)` when `normalized` is `true` (default), making the
 * normalized transform involutive in exact arithmetic (`H(H(x)) ≈ x` within a few `f32` ULP).
 * Thrown with code `ARGUMENT` when `values` is not an array of numbers of power-of-two length `>= 2`,
 * or when `normalized` is provided and not a boolean.
 *
 * @param values - Input vector of power-of-two length `>= 2`
 * @param normalized - Divides by `sqrt(values.length)` when `true` (default)
 * @returns The transformed single-precision elements, frozen
 *
 * @example
 * ```ts
 * computeWGSLHadamard([1, 1, 1, 1]) // [2, 0, 0, 0]
 * ```
 */
export function computeWGSLHadamard(
	values: readonly number[],
	normalized = true,
): readonly number[] {
	if (!isBoolean(normalized)) {
		throw new WGSLError(
			`The Hadamard normalized option must be a boolean; received ${preview(normalized)}.`,
			{ code: 'ARGUMENT', context: { normalized } },
		)
	}
	if (
		!isArray(values) ||
		values.length < 2 ||
		(values.length & (values.length - 1)) !== 0 ||
		!values.every(isNumber)
	) {
		throw new WGSLError(
			`A Hadamard transform requires an array of numbers whose length is a power of two of at least 2; received length ${isArray(values) ? values.length : preview(values)}.`,
			{ code: 'ARGUMENT', context: { length: isArray(values) ? values.length : undefined } },
		)
	}
	const length = values.length
	const buffer = values.map((entry) => Math.fround(entry))
	for (let stride = 1; stride < length; stride <<= 1) {
		for (let i = 0; i < length; i += 1) {
			const partner = i ^ stride
			if (partner > i) {
				const left = buffer[i] ?? 0
				const right = buffer[partner] ?? 0
				buffer[i] = Math.fround(left + right)
				buffer[partner] = Math.fround(left - right)
			}
		}
	}
	if (normalized) {
		const invScale = Math.fround(1 / Math.fround(Math.sqrt(length)))
		for (let i = 0; i < length; i += 1) {
			buffer[i] = Math.fround((buffer[i] ?? 0) * invScale)
		}
	}
	return Object.freeze(buffer)
}

/**
 * Renders a WGSL field-wise subgroup shuffle expression rebuilding one monoid state struct.
 *
 * @remarks
 * Looks up the monoid's WGSL struct identifier and ordered field list in `WGSL_MONOID_LAYOUTS` and
 * expands each field through `${shuffle}(${target}.${field}, ${operand})`. Thrown with code
 * `ARGUMENT` when `monoid` is not a key in `WGSL_MONOID_LAYOUTS` or when `shuffle`, `target`, or
 * `operand` is not a non-empty string.
 *
 * @param monoid - The monoid state kind (`'exp'`, `'moments'`, `'compensated'`, or `'affine'`)
 * @param shuffle - The WGSL subgroup shuffle builtin identifier (`subgroupShuffle`, `subgroupShuffleXor`, or `subgroupShuffleUp`)
 * @param target - The WGSL struct variable identifier being shuffled
 * @param operand - The WGSL shuffle lane, XOR mask, or delta expression
 * @returns The rendered WGSL struct constructor call
 *
 * @example
 * ```ts
 * renderWGSLMonoidShuffle('affine', 'subgroupShuffleXor', 'acc', 'stride')
 * // 'AffineState(subgroupShuffleXor(acc.scale, stride), subgroupShuffleXor(acc.shift, stride))'
 * ```
 */
export function renderWGSLMonoidShuffle(
	monoid: WGSLMonoid,
	shuffle: string,
	target: string,
	operand: string,
): string {
	if (!isString(monoid) || !Object.hasOwn(WGSL_MONOID_LAYOUTS, monoid)) {
		throw new WGSLError(
			`A monoid shuffle kind must name a member of WGSL_MONOIDS; received ${preview(monoid)}.`,
			{ code: 'ARGUMENT', context: { monoid } },
		)
	}
	if (!isNonEmptyString(shuffle) || !isNonEmptyString(target) || !isNonEmptyString(operand)) {
		throw new WGSLError(
			'A monoid shuffle requires non-empty strings for shuffle, target, and operand.',
			{ code: 'ARGUMENT', context: { shuffle, target, operand } },
		)
	}
	const layout = WGSL_MONOID_LAYOUTS[monoid]
	return `${layout.state}(${layout.fields.map((field) => `${shuffle}(${target}.${field}, ${operand})`).join(', ')})`
}

/**
 * Composes two contractive 1D semi-log affine transitions `left` then `right` in IEEE single precision, pairing with `mergeDecayState` in `WGSL_AFFINE`.
 *
 * @remarks
 * Composes `x -> exp(decay) * x + shift` with `left` applied first and `right` applied second,
 * returning `{ decay: Math.fround(left.decay + right.decay), shift: Math.fround(Math.exp(right.decay) * left.shift + right.shift) }`.
 * Guards `left.shift === 0` and extreme underflow `right.decay < -104` (for non-`NaN` `left.shift`)
 * to prevent `0 * Infinity` `NaN`s. Accepts `-Infinity` decay as a full reset, and refuses positive
 * `decay`, `+Infinity`, `NaN` decay, or malformed records with code `ARGUMENT`.
 *
 * @param left - The first contractive semi-log transition applied
 * @param right - The second contractive semi-log transition applied after `left`
 * @returns The composed decay pair, frozen
 *
 * @example
 * ```ts
 * computeWGSLDecay({ decay: 0, shift: 2 }, { decay: 0, shift: 3 }) // { decay: 0, shift: 5 }
 * ```
 */
export function computeWGSLDecay(left: WGSLDecayPair, right: WGSLDecayPair): WGSLDecayPair {
	if (
		!isRecord(left) ||
		!isRecord(right) ||
		!isNumber(left.decay) ||
		!isNumber(left.shift) ||
		!isNumber(right.decay) ||
		!isNumber(right.shift) ||
		!(left.decay <= 0) ||
		!(right.decay <= 0)
	) {
		throw new WGSLError(
			'A contractive decay composition needs { decay, shift } objects with numeric fields and decay <= 0.',
			{ code: 'ARGUMENT', context: { left, right } },
		)
	}
	const ld = Math.fround(left.decay)
	const ls = Math.fround(left.shift)
	const rd = Math.fround(right.decay)
	const rs = Math.fround(right.shift)
	const decay = Math.fround(ld + rd)
	if (ls === 0 || (rd < -104 && !Number.isNaN(ls))) {
		return Object.freeze({ decay, shift: rs })
	}
	return Object.freeze({
		decay,
		shift: Math.fround(Math.fround(Math.fround(Math.exp(rd)) * ls) + rs),
	})
}

/**
 * Computes the radix-2 discrete Fourier transform of a complex `f32` vector, pairing with `createWGSLFourier`.
 *
 * @remarks
 * Requires `values.length >= 2` and a power of two (`(n & (n - 1)) === 0`). Executes iterative
 * Cooley-Tukey decimation-in-time butterflies in IEEE single precision. When `normalized` is `true`
 * (default), scales outputs by `1 / sqrt(values.length)` in both directions; when `normalized` is
 * `false`, leaves forward transforms unscaled and multiplies inverse transforms by `1 / values.length`.
 * Thrown with code `ARGUMENT` when `values` is not a power-of-two array of `[real, imag]` numeric
 * tuples or when `inverse` or `normalized` is not a boolean.
 *
 * @param values - Input array of `[real, imag]` pairs whose length is a power of two `>= 2`
 * @param inverse - Computes the inverse transform when `true` and the forward transform when `false`. Default: `false`.
 * @param normalized - Applies unitary `1 / sqrt(values.length)` scaling when `true`. Default: `true`.
 * @returns The transformed `[real, imag]` single-precision pairs, each and all frozen
 *
 * @example
 * ```ts
 * computeWGSLFourier([[0, 0], [1, 0], [0, 0], [0, 0]], false, false).map(([r, i]) => [Math.round(r), Math.round(i)]) // [[1, 0], [0, -1], [-1, 0], [0, 1]]
 * ```
 */
export function computeWGSLFourier(
	values: ReadonlyArray<readonly [number, number]>,
	inverse = false,
	normalized = true,
): ReadonlyArray<readonly [number, number]> {
	if (!isBoolean(inverse) || !isBoolean(normalized)) {
		throw new WGSLError('Fourier inverse and normalized options must be booleans when supplied.', {
			code: 'ARGUMENT',
			context: { inverse, normalized },
		})
	}
	if (
		!isArray(values) ||
		values.length < 2 ||
		(values.length & (values.length - 1)) !== 0 ||
		!values.every(
			(item) => isArray(item) && item.length === 2 && isNumber(item[0]) && isNumber(item[1]),
		)
	) {
		throw new WGSLError(
			`A Fourier transform requires an array of [real, imag] number pairs whose length is a power of two of at least 2; received length ${isArray(values) ? values.length : preview(values)}.`,
			{ code: 'ARGUMENT', context: { length: isArray(values) ? values.length : undefined } },
		)
	}
	const length = values.length
	const logN = Math.round(Math.log2(length))
	const bufRe = new Array<number>(length).fill(0)
	const bufIm = new Array<number>(length).fill(0)
	for (let i = 0; i < length; i += 1) {
		let rev = 0
		let x = i
		for (let b = 0; b < logN; b += 1) {
			rev = (rev << 1) | (x & 1)
			x >>= 1
		}
		const pair = values[rev]
		bufRe[i] = Math.fround(pair?.[0] ?? 0)
		bufIm[i] = Math.fround(pair?.[1] ?? 0)
	}
	for (let half = 1; half < length; half <<= 1) {
		const stepSize = half << 1
		for (let base = 0; base < length; base += stepSize) {
			for (let k = 0; k < half; k += 1) {
				const idx0 = base + k
				const idx1 = idx0 + half
				const evenRe = bufRe[idx0] ?? 0
				const evenIm = bufIm[idx0] ?? 0
				const oddRe = bufRe[idx1] ?? 0
				const oddIm = bufIm[idx1] ?? 0
				const theta = (Math.PI * k) / half
				const twRe = k === 0 ? 1 : 2 * k === half ? 0 : Math.fround(Math.cos(theta))
				const rawSin = k === 0 ? 0 : 2 * k === half ? 1 : Math.fround(Math.sin(theta))
				const twIm = rawSin === 0 ? 0 : inverse ? rawSin : -rawSin
				const rotRe = Math.fround(Math.fround(oddRe * twRe) - Math.fround(oddIm * twIm))
				const rotIm = Math.fround(Math.fround(oddRe * twIm) + Math.fround(oddIm * twRe))
				bufRe[idx0] = Math.fround(evenRe + rotRe)
				bufIm[idx0] = Math.fround(evenIm + rotIm)
				bufRe[idx1] = Math.fround(evenRe - rotRe)
				bufIm[idx1] = Math.fround(evenIm - rotIm)
			}
		}
	}
	const scale = normalized
		? Math.fround(1 / Math.fround(Math.sqrt(length)))
		: inverse
			? Math.fround(1 / length)
			: 1
	return Object.freeze(
		bufRe.map((re, idx) => {
			const im = bufIm[idx] ?? 0
			const tuple: readonly [number, number] =
				scale === 1 ? [re, im] : [Math.fround(re * scale), Math.fround(im * scale)]
			return Object.freeze(tuple)
		}),
	)
}

/**
 * Orthogonalizes a flat column-major square `f32` matrix by cushioned quintic Polar Express iterations, pairing with `WGSL_POLAR` and `createWGSLPolar`.
 *
 * @remarks
 * Accepts column-major matrices of side `n in {2, 3, 4, 8, 16}` (`matrix.length` in `[4, 9, 16, 64, 256]`)
 * and `stages` in `1..12` (default `7`) from `WGSL_POLAR_COEFFICIENTS`. Returns quiet `NaN` across
 * all entries when any entry is non-finite, returns zero or subnormal matrices
 * (`maxAbs < 1.17549435e-38`) unchanged, and otherwise prescales by maximum element magnitude before Frobenius normalization and `stages` quintic passes
 * `X_{k+1} = (a_k X_k + b_k G_k X_k) + c_k G_k^2 X_k` (`G_k = X_k X_k^T`). Thrown with code
 * `ARGUMENT` when `matrix` is invalid or `stages` is not an integer in `1..12`.
 *
 * @param matrix - Column-major square matrix array of length `4`, `9`, `16`, `64`, or `256`
 * @param stages - Number of quintic orthogonalization iterations (`1..12`). Default: `7`.
 * @returns The column-major single-precision orthogonalized entries, frozen
 *
 * @example
 * ```ts
 * computeWGSLPolar([2, 0, 0, 2], 7).map((v) => Math.round(v * 1000) / 1000) // [0.707, 0, 0, 0.707]
 * ```
 */
export function computeWGSLPolar(matrix: readonly number[], stages = 7): readonly number[] {
	if (!isSafeInteger(stages) || stages < 1 || stages > 12) {
		throw new WGSLError(
			`Polar orthogonalization stages must be an integer from 1 to 12; received ${preview(stages)}.`,
			{ code: 'ARGUMENT', context: { stages } },
		)
	}
	if (!isArray(matrix) || ![4, 9, 16, 64, 256].includes(matrix.length) || !matrix.every(isNumber)) {
		throw new WGSLError(
			`A Polar orthogonalization requires a number array of length 4, 9, 16, 64, or 256; received ${isArray(matrix) ? matrix.length : preview(matrix)}.`,
			{ code: 'ARGUMENT', context: { length: isArray(matrix) ? matrix.length : undefined } },
		)
	}
	if (matrix.some((v) => !Number.isFinite(v))) {
		return Object.freeze(matrix.map(() => Number.NaN))
	}
	const side = Math.round(Math.sqrt(matrix.length))
	const f32 = matrix.map((v) => Math.fround(v))
	const maxAbs = f32.reduce((best, v) => Math.max(best, Math.abs(v)), 0)
	if (maxAbs < 1.175_494_350_822_287_5e-38) {
		return Object.freeze(f32)
	}
	const invMax = Math.fround(1 / maxAbs)
	const scaled = f32.map((v) => Math.fround(v * invMax))
	const f2 = scaled.reduce((acc, v) => Math.fround(acc + Math.fround(v * v)), 0)
	const invFrob = Math.fround(1 / Math.fround(Math.sqrt(f2)))
	const cur = scaled.map((v) => Math.fround(v * invFrob))
	const gram = new Array<number>(matrix.length).fill(0)
	const gx = new Array<number>(matrix.length).fill(0)
	const g2x = new Array<number>(matrix.length).fill(0)
	for (let st = 0; st < stages; st += 1) {
		const coeff = WGSL_POLAR_COEFFICIENTS[Math.min(st, WGSL_POLAR_COEFFICIENTS.length - 1)]
		if (!coeff) {
			continue
		}
		const [a, b, c] = coeff
		for (let col = 0; col < side; col += 1) {
			for (let row = 0; row < side; row += 1) {
				let sumG = 0
				for (let k = 0; k < side; k += 1) {
					sumG = Math.fround(
						sumG + Math.fround((cur[k * side + row] ?? 0) * (cur[k * side + col] ?? 0)),
					)
				}
				gram[col * side + row] = sumG
			}
		}
		for (let col = 0; col < side; col += 1) {
			for (let row = 0; row < side; row += 1) {
				let sumGX = 0
				for (let k = 0; k < side; k += 1) {
					sumGX = Math.fround(
						sumGX + Math.fround((gram[k * side + row] ?? 0) * (cur[col * side + k] ?? 0)),
					)
				}
				gx[col * side + row] = sumGX
			}
		}
		for (let col = 0; col < side; col += 1) {
			for (let row = 0; row < side; row += 1) {
				let sumG2X = 0
				for (let k = 0; k < side; k += 1) {
					sumG2X = Math.fround(
						sumG2X + Math.fround((gram[k * side + row] ?? 0) * (gx[col * side + k] ?? 0)),
					)
				}
				g2x[col * side + row] = sumG2X
			}
		}
		for (let idx = 0; idx < cur.length; idx += 1) {
			const x = cur[idx] ?? 0
			cur[idx] = Math.fround(
				Math.fround(Math.fround(a * x) + Math.fround(b * (gx[idx] ?? 0))) +
					Math.fround(c * (g2x[idx] ?? 0)),
			)
		}
	}
	return Object.freeze(cur)
}

/**
 * Reads a little-endian unaligned 32-bit word spanning `low` and `high` at byte `offset`, as `readUnalignedWord` in `WGSL_BYTES` does.
 *
 * @remarks
 * Uses `((high << (31 - shift)) << 1)` so byte offset `0` drops `high` without JavaScript/WGSL
 * 5-bit shift-count masking bugs. Thrown with code `ARGUMENT` when any argument is not an unsigned
 * 32-bit safe integer (`0..0xffffffff`).
 *
 * @param low - Aligned lower `u32` word
 * @param high - Aligned upper `u32` word immediately following `low`
 * @param offset - Byte offset (masked `& 3` internally)
 * @returns The unaligned unsigned 32-bit word (`0..0xffffffff`)
 *
 * @example
 * ```ts
 * readWGSLUnalignedWord(0x04030201, 0x08070605, 1) // 0x05040302
 * ```
 */
export function readWGSLUnalignedWord(low: number, high: number, offset: number): number {
	if (
		!isSafeInteger(low) ||
		low < 0 ||
		low > 0xffff_ffff ||
		!isSafeInteger(high) ||
		high < 0 ||
		high > 0xffff_ffff ||
		!isSafeInteger(offset) ||
		offset < 0 ||
		offset > 0xffff_ffff
	) {
		throw new WGSLError(
			`An unaligned word read expects unsigned 32-bit integers; received (${preview(low)}, ${preview(high)}, ${preview(offset)}).`,
			{ code: 'ARGUMENT', context: { low, high, offset } },
		)
	}
	const shift = (offset & 3) * 8
	return ((low >>> shift) | ((high << (31 - shift)) << 1)) >>> 0
}

/**
 * Unpacks the 4 bytes of a `u32` word as unsigned integers, as `unpackUnsignedBytes` in `WGSL_BYTES` does.
 *
 * @remarks
 * Byte 0, the lowest, comes first. Thrown with code `ARGUMENT` when `word` is not an integer from
 * `0` to `0xffffffff`.
 *
 * @param word - The packed word
 * @returns The 4 unsigned bytes, each from `0` to `255`, frozen
 *
 * @example
 * ```ts
 * unpackWGSLUnsignedBytes(0x80ff_7f01) // [1, 127, 255, 128]
 * ```
 */
export function unpackWGSLUnsignedBytes(word: number): readonly [number, number, number, number] {
	if (!isSafeInteger(word) || word < 0 || word > 0xffff_ffff) {
		throw new WGSLError(
			`A packed word must be an integer from 0 to 0xffffffff; received ${preview(word)}.`,
			{ code: 'ARGUMENT', context: { word } },
		)
	}
	return Object.freeze([
		word & 0xff,
		(word >>> 8) & 0xff,
		(word >>> 16) & 0xff,
		word >>> 24,
	] as const)
}

/**
 * Unpacks one `(scale, minimum)` 6-bit integer code pair from a GGML `Q4_K` 12-byte scale table, as `unpackQ4KScale` in `WGSL_QUANTIZED` does.
 *
 * @remarks
 * Implements GGML `Q4_K` super-block scale and minimum bit packing (`get_scale_min_k4`) over three
 * little-endian `u32` words for sub-block index `part & 7`. Thrown with code `ARGUMENT` when
 * `words` is not a 3-element `u32` tuple or `part` is not an unsigned 32-bit integer.
 *
 * @param words - Three little-endian `u32` words holding the 12-byte GGML `Q4_K` scale block
 * @param part - Sub-block index (`0..7`, masked `& 7` internally)
 * @returns Frozen `[scale, minimum]` integer pair, each in `0..63`
 *
 * @example
 * ```ts
 * unpackWGSLQ4KScale([0x04030201, 0x08070605, 0], 0) // [1, 5]
 * ```
 */
export function unpackWGSLQ4KScale(
	words: readonly [number, number, number],
	part: number,
): readonly [number, number] {
	if (
		!isArray(words) ||
		words.length !== 3 ||
		!words.every((word) => isSafeInteger(word) && word >= 0 && word <= 0xffff_ffff) ||
		!isSafeInteger(part) ||
		part < 0 ||
		part > 0xffff_ffff
	) {
		throw new WGSLError(
			`A GGML Q4_K scale unpack requires a 3-word u32 tuple and a u32 part index; received (${preview(words)}, ${preview(part)}).`,
			{ code: 'ARGUMENT', context: { words, part } },
		)
	}
	const [low, middle, rest] = words
	const index = part & 7
	if (index < 4) {
		const shift = index * 8
		return Object.freeze([(low >>> shift) & 63, (middle >>> shift) & 63] as const)
	}
	const shift = (index - 4) * 8
	const pair = (rest >>> shift) & 0xff
	return Object.freeze([
		(pair & 0xf) | (((low >>> (shift + 6)) & 3) << 4),
		(pair >>> 4) | (((middle >>> (shift + 6)) & 3) << 4),
	] as const)
}

/**
 * Unpacks four signed 6-bit integer weight codes (offset by `-32`) from GGML `Q6_K` low-nibble and upper-bit bytes, as `unpackQ6KQuad` in `WGSL_QUANTIZED` does.
 *
 * @remarks
 * Implements GGML `Q6_K` 6-bit reconstruction across one lane byte pair `(first, second)` and one
 * shared `high` bit byte, masking each input to 8 bits and subtracting `32`. Thrown with code
 * `ARGUMENT` when any input is not an unsigned 32-bit integer.
 *
 * @param first - First low-nibble `ql` byte
 * @param second - Second low-nibble `ql` byte (`+32` stride)
 * @param high - Shared 2-bit upper `qh` byte
 * @returns Frozen 4-tuple of signed codes in `-32..31`
 *
 * @example
 * ```ts
 * unpackWGSLQ6KQuad(0, 0, 0) // [-32, -32, -32, -32]
 * ```
 */
export function unpackWGSLQ6KQuad(
	first: number,
	second: number,
	high: number,
): readonly [number, number, number, number] {
	if (
		!isSafeInteger(first) ||
		first < 0 ||
		first > 0xffff_ffff ||
		!isSafeInteger(second) ||
		second < 0 ||
		second > 0xffff_ffff ||
		!isSafeInteger(high) ||
		high < 0 ||
		high > 0xffff_ffff
	) {
		throw new WGSLError(
			`A GGML Q6_K quad unpack expects unsigned 32-bit integers; received (${preview(first)}, ${preview(second)}, ${preview(high)}).`,
			{ code: 'ARGUMENT', context: { first, second, high } },
		)
	}
	const low0 = first & 0xff
	const low1 = second & 0xff
	const upper = high & 0xff
	return Object.freeze([
		((low0 & 0xf) | ((upper & 3) << 4)) - 32,
		((low1 & 0xf) | (((upper >>> 2) & 3) << 4)) - 32,
		((low0 >>> 4) | (((upper >>> 4) & 3) << 4)) - 32,
		((low1 >>> 4) | (((upper >>> 6) & 3) << 4)) - 32,
	] as const)
}

/**
 * Extracts one 5-bit unsigned quant code (`0..31`) from GGML `Q5_0`/`Q5_1` packed nibble and high-bit words, as `unpackQ5Code` in `WGSL_QUANTIZED` does.
 *
 * @remarks
 * Combines the lower nibble (`lane & 31 < 16`) or upper nibble of `packed & 0xff` with bit `lane & 31`
 * of `high` shifted to bit `4`. Thrown with code `ARGUMENT` when any argument is not an unsigned
 * 32-bit integer.
 *
 * @param packed - Packed `qs` byte carrying low and high nibbles
 * @param high - Packed 32-bit `qh` fifth-bit word
 * @param lane - Element index inside the 32-weight block (`0..31`, masked `& 31` internally)
 * @returns Unsigned 5-bit code in `0..31`
 *
 * @example
 * ```ts
 * unpackWGSLQ5Code(0x25, 1, 0) // 21
 * ```
 */
export function unpackWGSLQ5Code(packed: number, high: number, lane: number): number {
	if (
		!isSafeInteger(packed) ||
		packed < 0 ||
		packed > 0xffff_ffff ||
		!isSafeInteger(high) ||
		high < 0 ||
		high > 0xffff_ffff ||
		!isSafeInteger(lane) ||
		lane < 0 ||
		lane > 0xffff_ffff
	) {
		throw new WGSLError(
			`A GGML Q5 code unpack expects unsigned 32-bit integers; received (${preview(packed)}, ${preview(high)}, ${preview(lane)}).`,
			{ code: 'ARGUMENT', context: { packed, high, lane } },
		)
	}
	const index = lane & 31
	const byte = packed & 0xff
	const nibble = index < 16 ? byte & 0xf : byte >>> 4
	const bit = ((high >>> index) & 1) << 4
	return nibble | bit
}

/**
 * Computes a correctly rounded IEEE single-precision inverse-root-mean-square scale factor; GPU `inverseSqrt` in `WGSL_NORMALIZATION` agrees within `2` ULP.
 *
 * @remarks
 * Evaluates `Math.fround(1 / Math.sqrt(Math.fround(mean + Math.fround(epsilon))))` where `mean = Math.fround(Math.fround(square) / Math.fround(count))`,
 * taking the reciprocal before single-precision rounding so the oracle stays within `0.5` ULP of exact and GPU `inverseSqrt` agrees within `2` ULP.
 * Thrown with code `ARGUMENT` when any argument is not a number.
 *
 * @param square - Sum of squared elements
 * @param count - Divisor count (`width` for RMS/LayerNorm, `1` for unit L2 normalization)
 * @param epsilon - Numerical stability floor added after division
 * @returns The `f32` inverse scale factor
 *
 * @example
 * ```ts
 * computeWGSLNormalizationScale(4, 4, 0) // 1
 * ```
 */
export function computeWGSLNormalizationScale(
	square: number,
	count: number,
	epsilon: number,
): number {
	if (!isNumber(square) || !isNumber(count) || !isNumber(epsilon)) {
		throw new WGSLError(
			`Normalization scale expects numeric inputs; received (${preview(square)}, ${preview(count)}, ${preview(epsilon)}).`,
			{ code: 'ARGUMENT', context: { square, count, epsilon } },
		)
	}
	const mean = Math.fround(Math.fround(square) / Math.fround(count))
	return Math.fround(1 / Math.sqrt(Math.fround(mean + Math.fround(epsilon))))
}
