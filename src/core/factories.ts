import type {
	WGSLArgReduceInput,
	WGSLBitonicInput,
	WGSLBroadcastInput,
	WGSLFieldMap,
	WGSLFragment,
	WGSLFragmentInput,
	WGSLGrid,
	WGSLProgram,
	WGSLProgramInput,
	WGSLReduceInput,
	WGSLScanInput,
	WGSLSessionInterface,
	WGSLSessionOptions,
	WGSLSlotMap,
	WGSLStruct,
	WGSLTransposeInput,
} from './types.js'
import {
	defaultOption,
	isBoolean,
	isNonEmptyString,
	isRecord,
	isSafeInteger,
	isString,
	literalOf,
	optionFaultToError,
	optionalOption,
	type OptionFieldsFor,
	preview,
	requiredOption,
	resolveOptions,
} from '@orkestrel/contract'
import {
	WGSL_ARG_REDUCE_OPERATIONS,
	WGSL_BITONIC_ORDERS,
	WGSL_REDUCE_IDENTITIES,
	WGSL_REDUCE_OPERATIONS,
	WGSL_SCALARS,
	WGSL_TILE,
	WGSL_TILE_SIZES,
	WGSL_WORKGROUPS,
} from './constants.js'
import { WGSLError } from './errors.js'
import { collectWGSLFragments } from './helpers.js'
import {
	isWGSLAccess,
	isWGSLExtension,
	isWGSLGrid,
	isWGSLIdentifier,
	isWGSLScalar,
} from './validators.js'
import { WGSLSession } from './WGSLSession.js'

/**
 * Creates a frozen uniform struct with its scalar layout and its rendered WGSL declaration.
 *
 * @remarks
 * Each `u32`, `i32`, and `f32` member aligns to 4 bytes and takes 4 bytes in the `uniform` address
 * space, so members sit in declaration order and the struct's size is the member count times 4.
 * Thrown with code `ARGUMENT` when `name` is empty, when `fields` is not a plain record or declares
 * no field, and when a field names a type outside `WGSL_SCALARS`; `context.fields` lists each such
 * field.
 *
 * @param name - The struct's WGSL name
 * @param fields - Each field's scalar type, in declaration order
 * @returns The struct, frozen
 *
 * @example
 * ```ts
 * createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32' }).offsets // { rows: 0, epsilon: 4 }
 * ```
 */
export function createWGSLStruct<F extends WGSLFieldMap>(name: string, fields: F): WGSLStruct<F>
export function createWGSLStruct(name: string, fields: WGSLFieldMap): WGSLStruct {
	if (!isNonEmptyString(name)) {
		throw new WGSLError(`A struct name must be a non-empty string; received ${preview(name)}.`, {
			code: 'ARGUMENT',
			context: { name },
		})
	}
	if (!isRecord(fields)) {
		throw new WGSLError(
			`The struct ${preview(name)} needs a plain record of fields; received ${preview(fields)}.`,
			{ code: 'ARGUMENT', context: { name } },
		)
	}
	const entries = Object.entries(fields)
	if (entries.length === 0) {
		throw new WGSLError(
			`The struct ${preview(name)} declares no field; declare at least one 'u32', 'i32', or 'f32' field.`,
			{ code: 'ARGUMENT', context: { name } },
		)
	}
	const invalid = entries.filter(([, element]) => !isWGSLScalar(element)).map(([field]) => field)
	if (invalid.length > 0) {
		throw new WGSLError(
			`The struct ${preview(name)} declares ${invalid.map(preview).join(', ')} with a type outside 'u32', 'i32', and 'f32'.`,
			{ code: 'ARGUMENT', context: { name, fields: invalid } },
		)
	}
	const members = Object.freeze(
		entries.map(([field, element], word) => Object.freeze({ name: field, element, word })),
	)
	const lines = members.map((member) => `\t${member.name}: ${member.element},`)
	return Object.freeze({
		name,
		fields: Object.freeze(Object.fromEntries(entries)),
		size: members.length * 4,
		offsets: Object.freeze(
			Object.fromEntries(members.map((member) => [member.name, member.word * 4])),
		),
		members,
		source: `struct ${name} {\n${lines.join('\n')}\n}`,
	})
}

/**
 * Creates a frozen fragment from author-written WGSL text and the fragments it uses.
 *
 * @remarks
 * The text reaches the compiler unchanged. The fragment carries `workgroup` only when the input
 * declares it. Thrown with code `ARGUMENT` when the name is empty, when a source is not a string,
 * when the variant names an extension outside `WGSL_EXTENSIONS`, and when `workgroup` is declared
 * and is not a positive safe integer.
 *
 * @param input - The fragment's name, text, used fragments, and optional variant
 * @returns The fragment, frozen
 *
 * @example
 * ```ts
 * createWGSLFragment({ name: 'square', source: 'fn square(value: f32) -> f32 { return value * value; }' }).uses // []
 * ```
 */
export function createWGSLFragment(input: WGSLFragmentInput): WGSLFragment {
	if (!isNonEmptyString(input.name)) {
		throw new WGSLError(
			`A fragment name must be a non-empty string; received ${preview(input.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isString(input.source)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs WGSL text in source; received ${preview(input.source)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const { variant, workgroup } = input
	if (workgroup !== undefined && (!isSafeInteger(workgroup) || workgroup < 1)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs a workgroup invocation count that is a positive safe integer; received ${preview(workgroup)}.`,
			{ code: 'ARGUMENT', context: { name: input.name, workgroup } },
		)
	}
	const uses = Object.freeze([...(input.uses ?? [])])
	const sized = workgroup === undefined ? {} : { workgroup }
	if (variant === undefined) {
		return Object.freeze({ name: input.name, source: input.source, uses, ...sized })
	}
	if (!isWGSLExtension(variant.extension)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} names the extension ${preview(variant.extension)}; use 'f16' or 'subgroups'.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isString(variant.source)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs WGSL text in variant.source; received ${preview(variant.source)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	return Object.freeze({
		name: input.name,
		source: input.source,
		uses,
		variant: Object.freeze({ extension: variant.extension, source: variant.source }),
		...sized,
	})
}

/**
 * Creates a frozen compute program and links every fragment its entry body reaches.
 *
 * @remarks
 * The slots keep their declaration order, which is their binding order. Thrown with code
 * `ARGUMENT` when a name is empty, when the entry size is not three positive safe integers, when the
 * entry source is not a string, and when a slot names an access outside `WGSL_ACCESSES` or an
 * element outside `WGSL_SCALARS`; `context.slots` lists each such slot. Thrown with code
 * `VALIDATION` when the linker finds two distinct fragments of one name or a cycle, and when a linked
 * fragment declares a `workgroup` other than the entry size's `x * y * z`, with the program, the
 * fragment, and both counts in `context`.
 *
 * @param input - The program's name, entry, slots, uniform, and used fragments
 * @returns The program, frozen
 *
 * @example
 * ```ts
 * createWGSLProgram({ name: 'clear', entry, slots, uniform }).fragments // []
 * ```
 */
export function createWGSLProgram<S extends WGSLSlotMap, F extends WGSLFieldMap>(
	input: WGSLProgramInput<S, F>,
): WGSLProgram<S, F>
export function createWGSLProgram(input: WGSLProgramInput<WGSLSlotMap, WGSLFieldMap>): WGSLProgram {
	const { entry, uniform } = input
	if (!isNonEmptyString(input.name)) {
		throw new WGSLError(
			`A program name must be a non-empty string; received ${preview(input.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isNonEmptyString(entry.name)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a non-empty entry name; received ${preview(entry.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isWGSLGrid(entry.size)) {
		throw new WGSLError(
			`The entry ${preview(entry.name)} needs a workgroup size of three positive safe integers, such as [64, 1, 1].`,
			{ code: 'ARGUMENT', context: { name: input.name, size: entry.size } },
		)
	}
	if (!isString(entry.source)) {
		throw new WGSLError(
			`The entry ${preview(entry.name)} needs WGSL text in source; received ${preview(entry.source)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const slots = Object.entries(input.slots)
	const invalid = slots
		.filter(([, slot]) => !isWGSLAccess(slot.access) || !isWGSLScalar(slot.element))
		.map(([name]) => name)
	if (invalid.length > 0) {
		throw new WGSLError(
			`The program ${preview(input.name)} declares slots ${invalid.map(preview).join(', ')} with an access outside 'read' and 'read_write' or an element outside 'u32', 'i32', and 'f32'.`,
			{ code: 'ARGUMENT', context: { name: input.name, slots: invalid } },
		)
	}
	if (!isNonEmptyString(uniform.name)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a non-empty uniform name; received ${preview(uniform.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const [x, y, z] = entry.size
	const size: WGSLGrid = [x, y, z]
	const fragments = collectWGSLFragments(input.uses ?? [])
	const count = x * y * z
	const unfit = fragments.find(
		(fragment) => fragment.workgroup !== undefined && fragment.workgroup !== count,
	)
	if (unfit?.workgroup !== undefined) {
		throw new WGSLError(
			`The fragment ${preview(unfit.name)} needs a workgroup of ${unfit.workgroup} invocations, but the entry ${preview(entry.name)} declares [${x}, ${y}, ${z}], which holds ${count}; match the entry size to the fragment.`,
			{
				code: 'VALIDATION',
				context: {
					name: input.name,
					fragment: unfit.name,
					expected: unfit.workgroup,
					actual: count,
				},
			},
		)
	}
	return Object.freeze({
		name: input.name,
		entry: Object.freeze({ name: entry.name, size: Object.freeze(size), source: entry.source }),
		slots: Object.freeze(
			Object.fromEntries(
				slots.map(([name, slot]) => [
					name,
					Object.freeze({ access: slot.access, element: slot.element }),
				]),
			),
		),
		uniform: Object.freeze({ name: uniform.name, struct: uniform.struct }),
		fragments,
	})
}

/**
 * Creates an open session that prepares programs and runs batches on a borrowed device.
 *
 * @remarks
 * The session never requests or destroys the device; its `destroy` releases only the buffers it
 * created. Thrown with code `ARGUMENT` when `options` is malformed, when `uniform.size` is not a
 * positive safe multiple of 4, when `trace.mode` is outside `WGSL_TRACE_MODES`, or when
 * `trace.capacity` is outside integers 1 to 2048.
 *
 * @param device - The device the session borrows
 * @param options - The extensions to switch off, the uniform slab's byte size, and optional tracer settings
 * @returns The session
 *
 * @example
 * ```ts
 * const session = createWGSLSession(device, { extensions: { f16: false } })
 * session.status // 'open'
 * ```
 */
export function createWGSLSession(
	device: GPUDevice,
	options?: WGSLSessionOptions,
): WGSLSessionInterface {
	return new WGSLSession(device, options)
}

/**
 * Creates a frozen workgroup-reduction fragment for `sum`, `max`, `min`, `and`, or `or`.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` and
 * `fn {stem}(invocation: Invocation, value: {element}) -> {element}`, setting `workgroup` so
 * `createWGSLProgram` refuses an entry of another invocation count. When `reordered` is `false`
 * (the default), no `subgroups` variant is attached and the reduction runs in a fixed halving-stride
 * tree order. When `reordered` is `true`, a `subgroups` variant is attached that combines subgroup
 * results before a workgroup fold. Returns a fresh frozen fragment on each call; reuse the
 * returned constant or pass distinct `name` values when linking multiple helpers in one program.
 * Thrown with code `ARGUMENT` for malformed options, a non-identifier or `WGSL_RESERVED_WORDS`
 * entry in `name`, or `'and'` / `'or'` paired with `'f32'`.
 *
 * @param input - The reduction's workgroup count, combining operation, element type, and optional name and reordering flag
 * @returns The frozen reduction fragment
 *
 * @example
 * ```ts
 * createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32' }).name // 'reduceSumF3264'
 * ```
 */
export function createWGSLReduce(input: WGSLReduceInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			operation: requiredOption(literalOf(WGSL_REDUCE_OPERATIONS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
			reordered: defaultOption(isBoolean, false),
		} satisfies OptionFieldsFor<WGSLReduceInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLReduce')
				return new WGSLError(`The reduction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (element === 'f32' && (operation === 'and' || operation === 'or')) {
					throw new WGSLError(
						`Bitwise reduction operation ${preview(operation)} requires 'u32' or 'i32', never 'f32'.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, operation, element, reordered } = resolved
	const operationTag = operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem = name ?? `reduce${operationTag}${elementTag}${workgroup}`
	const identity =
		element === 'f32'
			? operation === 'and' || operation === 'or'
				? ''
				: WGSL_REDUCE_IDENTITIES[operation].f32
			: WGSL_REDUCE_IDENTITIES[operation][element]
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'max'
				? ['max(', ', ', ')']
				: operation === 'min'
					? ['min(', ', ', ')']
					: operation === 'and'
						? ['', ' & ', '']
						: ['', ' | ', '']
	const combineTree = `${opPrefix}left${opInfix}right${opSuffix}`
	const pair01 = `${opPrefix}a0${opInfix}a1${opSuffix}`
	const pair23 = `${opPrefix}a2${opInfix}a3${opSuffix}`
	const mergeTree =
		opPrefix === ''
			? `(${pair01})${opInfix}(${pair23})`
			: `${opPrefix}${pair01}${opInfix}${pair23}${opSuffix}`
	const subgroupFunction =
		operation === 'sum'
			? 'subgroupAdd'
			: operation === 'max'
				? 'subgroupMax'
				: operation === 'min'
					? 'subgroupMin'
					: operation === 'and'
						? 'subgroupAnd'
						: 'subgroupOr'
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tfor (var stride = ${workgroup >> 1}u; stride > 0u; stride = stride >> 1u) {`,
		'\t\tif (local < stride) {',
		`\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\tlet right = ${stem}Shared[local + stride];`,
		`\t\t\t${stem}Shared[local] = ${combineTree};`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet total = ${stem}Shared[0u];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	if (!reordered) {
		return createWGSLFragment({ name: stem, source, workgroup })
	}
	const variantSource = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet partial = ${subgroupFunction}(value);`,
		`\t${stem}Shared[local] = select(${identity}, partial, invocation.subgroup_invocation_id == 0u);`,
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		`\t\tvar a0: ${element} = ${identity};`,
		`\t\tvar a1: ${element} = ${identity};`,
		`\t\tvar a2: ${element} = ${identity};`,
		`\t\tvar a3: ${element} = ${identity};`,
		`\t\tfor (var i = 0u; i < ${workgroup}u; i += 4u) {`,
		`\t\t\ta0 = ${opPrefix}a0${opInfix}${stem}Shared[i]${opSuffix};`,
		`\t\t\ta1 = ${opPrefix}a1${opInfix}${stem}Shared[i + 1u]${opSuffix};`,
		`\t\t\ta2 = ${opPrefix}a2${opInfix}${stem}Shared[i + 2u]${opSuffix};`,
		`\t\t\ta3 = ${opPrefix}a3${opInfix}${stem}Shared[i + 3u]${opSuffix};`,
		'\t\t}',
		`\t\t${stem}Shared[0u] = ${mergeTree};`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet total = ${stem}Shared[0u];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variant: { extension: 'subgroups', source: variantSource },
		workgroup,
	})
}

/**
 * Creates a frozen workgroup arg-reduction fragment returning the index of the extreme value.
 *
 * @remarks
 * Declares `struct {Stem}Entry { value: {element}, index: u32 }`,
 * `var<workgroup> {stem}Shared: array<{Stem}Entry, {workgroup}>`, and
 * `fn {stem}(invocation: Invocation, value: {element}, index: u32) -> u32`. Ties always resolve to
 * the lowest `index`, and `f32` comparisons treat finite values as winning over NaN through
 * bit-pattern checks. Returns a fresh frozen fragment on each call; reuse the returned constant or
 * pass distinct `name` values when linking multiple helpers in one program. Thrown with code
 * `ARGUMENT` for malformed options or a non-identifier or `WGSL_RESERVED_WORDS` entry in `name`.
 *
 * @param input - The arg-reduction's workgroup count, selecting operation, element type, and optional name
 * @returns The frozen arg-reduction fragment
 *
 * @example
 * ```ts
 * createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' }).name // 'argReduceMaxF32128'
 * ```
 */
export function createWGSLArgReduce(input: WGSLArgReduceInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			operation: requiredOption(literalOf(WGSL_ARG_REDUCE_OPERATIONS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLArgReduceInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLArgReduce')
				return new WGSLError(`The arg-reduction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`An arg-reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, operation, element } = resolved
	const operationTag = operation === 'max' ? 'Max' : 'Min'
	const elementTag = element.toUpperCase()
	const stem = name ?? `argReduce${operationTag}${elementTag}${workgroup}`
	const entryType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Entry`
	const compare = operation === 'max' ? '>' : '<'
	const comparisonLines =
		element === 'f32'
			? [
					'\t\t\tlet leftBits = bitcast<u32>(left.value);',
					'\t\t\tlet rightBits = bitcast<u32>(right.value);',
					'\t\t\tlet leftNaN = (leftBits & 0x7f800000u) == 0x7f800000u && (leftBits & 0x7fffffu) != 0u;',
					'\t\t\tlet rightNaN = (rightBits & 0x7f800000u) == 0x7f800000u && (rightBits & 0x7fffffu) != 0u;',
					`\t\t\tlet takeRight = (!rightNaN && (leftNaN || right.value ${compare} left.value || (right.value == left.value && right.index < left.index))) || (leftNaN && rightNaN && right.index < left.index);`,
				]
			: [
					`\t\t\tlet takeRight = right.value ${compare} left.value || (right.value == left.value && right.index < left.index);`,
				]
	const source = [
		`struct ${entryType} {`,
		`\tvalue: ${element},`,
		'\tindex: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: array<${entryType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}, index: u32) -> u32 {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = ${entryType}(value, index);`,
		'\tworkgroupBarrier();',
		`\tfor (var stride = ${workgroup >> 1}u; stride > 0u; stride = stride >> 1u) {`,
		'\t\tif (local < stride) {',
		`\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\tlet right = ${stem}Shared[local + stride];`,
		...comparisonLines,
		'\t\t\tif (takeRight) {',
		`\t\t\t\t${stem}Shared[local] = right;`,
		'\t\t\t}',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet winner = workgroupUniformLoad(&${stem}Shared[0u].index);`,
		'\tworkgroupBarrier();',
		'\treturn winner;',
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen work-efficient workgroup prefix-sum fragment (inclusive or exclusive).
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` and
 * `fn {stem}(invocation: Invocation, value: {element}) -> {element}`, running a Blelloch
 * up-sweep/down-sweep over the workgroup. Set `exclusive: true` to exclude each invocation's own
 * element from its prefix sum (default: `false`, inclusive). Returns a fresh frozen fragment on each
 * call; reuse the returned constant or pass distinct `name` values when linking multiple helpers in
 * one program. Thrown with code `ARGUMENT` for malformed options or a non-identifier or
 * `WGSL_RESERVED_WORDS` entry in `name`.
 *
 * @param input - The scan's workgroup count, element type, and optional name and exclusivity flag
 * @returns The frozen prefix-sum fragment
 *
 * @example
 * ```ts
 * createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true }).name // 'scanExclusiveU32256'
 * ```
 */
export function createWGSLScan(input: WGSLScanInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
			exclusive: defaultOption(isBoolean, false),
		} satisfies OptionFieldsFor<WGSLScanInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLScan')
				return new WGSLError(`The scan options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A scan fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, element, exclusive } = resolved
	const elementTag = element.toUpperCase()
	const stem = name ?? `scan${exclusive ? 'Exclusive' : 'Inclusive'}${elementTag}${workgroup}`
	const zero = element === 'f32' ? '0.0' : element === 'u32' ? '0u' : '0i'
	const resultExpression = exclusive ? `${stem}Shared[local]` : `${stem}Shared[local] + value`
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tfor (var offset = 1u; offset < ${workgroup}u; offset = offset << 1u) {`,
		'\t\tlet stride = offset << 1u;',
		'\t\tif (((local + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\t${stem}Shared[local] = ${stem}Shared[local] + ${stem}Shared[local - offset];`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tif (local == ${workgroup - 1}u) {`,
		`\t\t${stem}Shared[${workgroup - 1}u] = ${zero};`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tfor (var offset = ${workgroup >> 1}u; offset > 0u; offset = offset >> 1u) {`,
		'\t\tlet stride = offset << 1u;',
		'\t\tif (((local + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\tlet prior = ${stem}Shared[local - offset];`,
		`\t\t\t${stem}Shared[local - offset] = ${stem}Shared[local];`,
		`\t\t\t${stem}Shared[local] = ${stem}Shared[local] + prior;`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet result = ${resultExpression};`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen workgroup broadcast fragment returning one selected lane's value uniformly.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` and
 * `fn {stem}(invocation: Invocation, value: {element}, lane: u32) -> {element}`. Invocation `0`
 * supplies the winning `lane`, clamped to `workgroup - 1`, and the selected element is loaded with
 * `workgroupUniformLoad`, so Tint treats the returned scalar as workgroup-uniform even when `lane`
 * varies across invocations. Returns a fresh frozen fragment on each call; reuse the returned
 * constant or pass distinct `name` values when linking multiple helpers in one program. Thrown with
 * code `ARGUMENT` for malformed options or a non-identifier or `WGSL_RESERVED_WORDS` entry in
 * `name`.
 *
 * @param input - The broadcast's workgroup count, element type, and optional name
 * @returns The frozen broadcast fragment
 *
 * @example
 * ```ts
 * createWGSLBroadcast({ workgroup: 64, element: 'f32' }).name // 'broadcastF3264'
 * ```
 */
export function createWGSLBroadcast(input: WGSLBroadcastInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLBroadcastInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLBroadcast')
				return new WGSLError(`The broadcast options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A broadcast fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, element } = resolved
	const stem = name ?? `broadcast${element.toUpperCase()}${workgroup}`
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}, lane: u32) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		`\t\t${stem}Shared[0u] = ${stem}Shared[min(lane, ${workgroup - 1}u)];`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet result = workgroupUniformLoad(&${stem}Shared[0u]);`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen workgroup bitonic sort fragment in `'ascending'` or `'descending'` order.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` and
 * `fn {stem}(invocation: Invocation, value: {element}) -> {element}`, sorting one element per
 * invocation in shared memory. `f32` comparisons use WGSL `<` and `>`, so `NaN` values remain
 * unordered. Returns a fresh frozen fragment on each call; reuse the returned constant or pass
 * distinct `name` values when linking multiple helpers in one program. Thrown with code `ARGUMENT`
 * for malformed options or a non-identifier or `WGSL_RESERVED_WORDS` entry in `name`.
 *
 * @param input - The bitonic sort's workgroup count, sort direction, element type, and optional name
 * @returns The frozen bitonic sort fragment
 *
 * @example
 * ```ts
 * createWGSLBitonic({ workgroup: 128, order: 'ascending', element: 'u32' }).name // 'bitonicAscendingU32128'
 * ```
 */
export function createWGSLBitonic(input: WGSLBitonicInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			order: requiredOption(literalOf(WGSL_BITONIC_ORDERS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLBitonicInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLBitonic')
				return new WGSLError(`The bitonic sort options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A bitonic sort fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, order, element } = resolved
	const orderTag = order === 'ascending' ? 'Ascending' : 'Descending'
	const stem = name ?? `bitonic${orderTag}${element.toUpperCase()}${workgroup}`
	const wantAscending = order === 'ascending' ? '(local & size) == 0u' : '(local & size) != 0u'
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tfor (var size = 2u; size <= ${workgroup}u; size = size << 1u) {`,
		'\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
		'\t\t\tlet partner = local ^ stride;',
		'\t\t\tif (partner > local) {',
		`\t\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\t\tlet right = ${stem}Shared[partner];`,
		`\t\t\t\tlet ascending = ${wantAscending};`,
		'\t\t\t\tif (select((left < right), (left > right), ascending)) {',
		`\t\t\t\t\t${stem}Shared[local] = right;`,
		`\t\t\t\t\t${stem}Shared[partner] = left;`,
		'\t\t\t\t}',
		'\t\t\t}',
		'\t\t\tworkgroupBarrier();',
		'\t\t}',
		'\t}',
		`\tlet result = ${stem}Shared[local];`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen padded shared-memory tile transpose fragment linking `WGSL_TILE`.
 *
 * @remarks
 * Always sets `workgroup: 256` for both `tile: 16` (`16 * 17` elements, 1 element per invocation)
 * and `tile: 32` (`32 * 33` elements, `vec4<{element}>` carrying 4 rows per invocation across 8 bands).
 * Returns a fresh frozen fragment on each call; reuse the returned constant or pass distinct `name`
 * values when linking multiple helpers in one program. Thrown with code `ARGUMENT` for malformed
 * options or a non-identifier or `WGSL_RESERVED_WORDS` entry in `name`.
 *
 * @param input - The transpose's tile side length (`16 | 32`), element type, and optional name
 * @returns The frozen tile transpose fragment, linking `WGSL_TILE`
 *
 * @example
 * ```ts
 * createWGSLTranspose({ tile: 32, element: 'f32' }).workgroup // 256
 * ```
 */
export function createWGSLTranspose(input: WGSLTransposeInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			tile: requiredOption(literalOf(WGSL_TILE_SIZES)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLTransposeInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLTranspose')
				return new WGSLError(`The transpose options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A transpose fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, tile, element } = resolved
	const stem = name ?? `transpose${element.toUpperCase()}${tile}`
	const source =
		tile === 16
			? [
					`var<workgroup> ${stem}Shared: array<${element}, 272>;`,
					'',
					`fn ${stem}(invocation: Invocation, value: ${element}) -> ${element} {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tlet row = local >> 4u;',
					'\tlet column = local & 15u;',
					`\t${stem}Shared[computeTileIndex(row, column, 16u)] = value;`,
					'\tworkgroupBarrier();',
					`\tlet result = ${stem}Shared[computeTileIndex(column, row, 16u)];`,
					'\tworkgroupBarrier();',
					'\treturn result;',
					'}',
				].join('\n')
			: [
					`var<workgroup> ${stem}Shared: array<${element}, 1056>;`,
					'',
					`fn ${stem}(invocation: Invocation, values: vec4<${element}>) -> vec4<${element}> {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tlet band = local >> 5u;',
					'\tlet column = local & 31u;',
					`\t${stem}Shared[computeTileIndex(band, column, 32u)] = values.x;`,
					`\t${stem}Shared[computeTileIndex(band + 8u, column, 32u)] = values.y;`,
					`\t${stem}Shared[computeTileIndex(band + 16u, column, 32u)] = values.z;`,
					`\t${stem}Shared[computeTileIndex(band + 24u, column, 32u)] = values.w;`,
					'\tworkgroupBarrier();',
					`\tlet result = vec4<${element}>(`,
					`\t\t${stem}Shared[computeTileIndex(column, band, 32u)],`,
					`\t\t${stem}Shared[computeTileIndex(column, band + 8u, 32u)],`,
					`\t\t${stem}Shared[computeTileIndex(column, band + 16u, 32u)],`,
					`\t\t${stem}Shared[computeTileIndex(column, band + 24u, 32u)],`,
					'\t);',
					'\tworkgroupBarrier();',
					'\treturn result;',
					'}',
				].join('\n')
	return createWGSLFragment({ name: stem, source, uses: [WGSL_TILE], workgroup: 256 })
}
