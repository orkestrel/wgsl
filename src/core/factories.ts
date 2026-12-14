import type {
	WGSLArgReduceInput,
	WGSLBroadcastInput,
	WGSLButterflyInput,
	WGSLCompactInput,
	WGSLFieldMap,
	WGSLFourierInput,
	WGSLFragment,
	WGSLFragmentInput,
	WGSLGrid,
	WGSLHadamardInput,
	WGSLHistogramInput,
	WGSLMonoidReduceInput,
	WGSLMonoidScanInput,
	WGSLOverride,
	WGSLOverrideMap,
	WGSLPairSortInput,
	WGSLPartitionInput,
	WGSLPermuteInput,
	WGSLPolarInput,
	WGSLProgram,
	WGSLProgramInput,
	WGSLRadixRankInput,
	WGSLReduceInput,
	WGSLScanInput,
	WGSLSegmentedReduceInput,
	WGSLSegmentedScanInput,
	WGSLSessionInterface,
	WGSLSessionOptions,
	WGSLSlot,
	WGSLSlotMap,
	WGSLSortInput,
	WGSLStruct,
	WGSLSubgroupRange,
	WGSLTransposeInput,
	WGSLVariant,
} from './types.js'
import {
	defaultOption,
	isArray,
	isBoolean,
	isNonEmptyString,
	isNumber,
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
	WGSL_COMPLEX,
	WGSL_HISTOGRAM_SIZES,
	WGSL_MONOID_LAYOUTS,
	WGSL_MONOIDS,
	WGSL_ORDER,
	WGSL_POLAR,
	WGSL_POLAR_SIZES,
	WGSL_REDUCE_ELEMENTS,
	WGSL_REDUCE_IDENTITIES,
	WGSL_REDUCE_OPERATIONS,
	WGSL_REDUCE_WIDTHS,
	WGSL_SCALARS,
	WGSL_SORT_ORDERS,
	WGSL_TILE,
	WGSL_TILE_SIZES,
	WGSL_WORKGROUPS,
} from './constants.js'
import { WGSLError } from './errors.js'
import { collectWGSLFragments, renderWGSLMonoidShuffle } from './helpers.js'
import {
	isWGSLAccess,
	isWGSLExtension,
	isWGSLGrid,
	isWGSLIdentifier,
	isWGSLLanguage,
	isWGSLOverrideScalar,
	isWGSLScalar,
	isWGSLStorageElement,
} from './validators.js'
import { WGSLSession } from './WGSLSession.js'

/**
 * Creates a frozen uniform struct with its scalar layout and its rendered WGSL declaration.
 *
 * @remarks
 * Each `u32`, `i32`, and `f32` member aligns to 4 bytes and takes 4 bytes in the `uniform` address
 * space, so members sit in declaration order and the struct's size is the member count times 4.
 * The struct `name` must pass `isWGSLIdentifier`; field names sit in struct member scope rather than
 * module scope, so member names such as `length` are admitted without module-scope identifier
 * rejection. Thrown with code `ARGUMENT` when `name` is not a valid WGSL identifier, when `fields`
 * is not a plain record or declares no field, and when a field names a type outside `WGSL_SCALARS`;
 * `context.fields` lists each such field.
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
	if (!isWGSLIdentifier(name)) {
		throw new WGSLError(
			`A struct name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
			{ code: 'ARGUMENT', context: { name } },
		)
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
 * Creates a frozen fragment from author-written WGSL text, its used fragments, and its conditional variants.
 *
 * @remarks
 * The text reaches the compiler unchanged. The fragment always carries a frozen `variants` list and
 * carries `workgroup` only when the input declares it. Each variant must declare at least one active
 * constraint (a non-empty `extensions` or `languages` list, a `subgroup` bound, or `linear: true`)
 * so no unconstrained variant shadows `source`. Thrown with code `ARGUMENT` when `name` is not
 * a valid WGSL identifier, when a source is not a string, when `uses` or `variants` is not an
 * array, when any variant names an extension outside `WGSL_EXTENSIONS`, a language outside
 * `WGSL_LANGUAGES`, an invalid subgroup range outside `[4, 128]` or with `minimum > maximum`,
 * `'subgroup_id'` in `languages` or `subgroup` bounds without `'subgroups'` in `extensions`, a
 * non-boolean `linear`, or no active constraint, and when `workgroup` is declared and is not a
 * positive safe integer.
 *
 * @param input - The fragment's name, text, used fragments, optional variants, and optional workgroup count
 * @returns The fragment, frozen
 *
 * @example
 * ```ts
 * createWGSLFragment({ name: 'square', source: 'fn square(value: f32) -> f32 { return value * value; }' }).variants // []
 * ```
 */
export function createWGSLFragment(input: WGSLFragmentInput): WGSLFragment {
	if (!isWGSLIdentifier(input.name)) {
		throw new WGSLError(
			`A fragment name must be a valid WGSL identifier starting with a letter; received ${preview(input.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isString(input.source)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs WGSL text in source; received ${preview(input.source)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const { workgroup } = input
	if (workgroup !== undefined && (!isSafeInteger(workgroup) || workgroup < 1)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs a workgroup invocation count that is a positive safe integer; received ${preview(workgroup)}.`,
			{ code: 'ARGUMENT', context: { name: input.name, workgroup } },
		)
	}
	if (input.uses !== undefined && !isArray(input.uses)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs an array in uses; received ${preview(input.uses)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (input.variants !== undefined && !isArray(input.variants)) {
		throw new WGSLError(
			`The fragment ${preview(input.name)} needs an array in variants; received ${preview(input.variants)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const uses = Object.freeze([...(input.uses ?? [])])
	const variants = Object.freeze(
		(input.variants ?? []).map((variant): WGSLVariant => {
			if (!isRecord(variant)) {
				throw new WGSLError(
					`Each variant of fragment ${preview(input.name)} must be a record; received ${preview(variant)}.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			if (!isString(variant.source)) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} needs WGSL text in variant.source; received ${preview(variant.source)}.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			if (
				variant.extensions !== undefined &&
				(!isArray(variant.extensions) ||
					!variant.extensions.every((extension) => isWGSLExtension(extension)))
			) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} declares an invalid extension in variant.extensions; use 'f16' or 'subgroups'.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			if (
				variant.languages !== undefined &&
				(!isArray(variant.languages) ||
					!variant.languages.every((language) => isWGSLLanguage(language)))
			) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} declares an invalid language in variant.languages; use 'packed_4x8_integer_dot_product' or 'subgroup_id'.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			if (variant.linear !== undefined && !isBoolean(variant.linear)) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} needs a boolean in variant.linear; received ${preview(variant.linear)}.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			const rawSubgroup = variant.subgroup
			if (rawSubgroup !== undefined && !isRecord(rawSubgroup)) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} needs a record in variant.subgroup; received ${preview(rawSubgroup)}.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			const rawMinimum = rawSubgroup?.minimum
			const rawMaximum = rawSubgroup?.maximum
			if (
				rawMinimum !== undefined &&
				(!isSafeInteger(rawMinimum) || rawMinimum < 4 || rawMinimum > 128)
			) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} needs subgroup.minimum from 4 to 128; received ${preview(rawMinimum)}.`,
					{ code: 'ARGUMENT', context: { name: input.name, minimum: rawMinimum } },
				)
			}
			if (
				rawMaximum !== undefined &&
				(!isSafeInteger(rawMaximum) || rawMaximum < 4 || rawMaximum > 128)
			) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} needs subgroup.maximum from 4 to 128; received ${preview(rawMaximum)}.`,
					{ code: 'ARGUMENT', context: { name: input.name, maximum: rawMaximum } },
				)
			}
			if (rawSubgroup !== undefined && (rawMinimum ?? 4) > (rawMaximum ?? 128)) {
				throw new WGSLError(
					`The fragment ${preview(input.name)} declares subgroup.minimum (${rawMinimum ?? 4}) greater than subgroup.maximum (${rawMaximum ?? 128}).`,
					{
						code: 'ARGUMENT',
						context: { name: input.name, minimum: rawMinimum, maximum: rawMaximum },
					},
				)
			}
			const subgroupBounds: WGSLSubgroupRange | undefined =
				rawSubgroup === undefined
					? undefined
					: Object.freeze({
							...(rawMinimum !== undefined ? { minimum: rawMinimum } : {}),
							...(rawMaximum !== undefined ? { maximum: rawMaximum } : {}),
						})
			const subgroupRequired =
				(variant.languages !== undefined && variant.languages.includes('subgroup_id')) ||
				subgroupBounds !== undefined
			const subgroupsDeclared =
				variant.extensions !== undefined && variant.extensions.includes('subgroups')
			if (subgroupRequired && !subgroupsDeclared) {
				throw new WGSLError(
					`Each variant of fragment ${preview(input.name)} that declares 'subgroup_id' or subgroup bounds must also include 'subgroups' in variant.extensions.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			const constrained =
				(variant.extensions !== undefined && variant.extensions.length > 0) ||
				(variant.languages !== undefined && variant.languages.length > 0) ||
				subgroupBounds !== undefined ||
				variant.linear === true
			if (!constrained) {
				throw new WGSLError(
					`Each variant of fragment ${preview(input.name)} must declare at least one extension, language, subgroup bound, or linear: true.`,
					{ code: 'ARGUMENT', context: { name: input.name } },
				)
			}
			return Object.freeze({
				...(variant.extensions !== undefined
					? { extensions: Object.freeze([...variant.extensions]) }
					: {}),
				...(variant.languages !== undefined
					? { languages: Object.freeze([...variant.languages]) }
					: {}),
				...(subgroupBounds !== undefined ? { subgroup: subgroupBounds } : {}),
				...(variant.linear !== undefined ? { linear: variant.linear } : {}),
				source: variant.source,
			})
		}),
	)
	const sized = workgroup === undefined ? {} : { workgroup }
	return Object.freeze({ name: input.name, source: input.source, uses, variants, ...sized })
}

/**
 * Creates a frozen compute program and links every fragment its entry body reaches.
 *
 * @remarks
 * The slots keep their declaration order, which is their binding order. Module-scope WGSL names
 * (`entry.name`, `uniform.name`, every slot key, and every override key) must pass
 * `isWGSLIdentifier`. Atomic storage elements (`'atomic<u32>'` and `'atomic<i32>'`) require
 * `'read_write'` access. Pipeline-overridable constants validate their scalar type, optional default
 * value, and optional unique `@id(N)` integer from `0` to `65535`. Thrown with code `ARGUMENT` for
 * any invalid declaration and with code `VALIDATION` for duplicate fragment names, cycles, or
 * mismatched fragment `workgroup` counts.
 *
 * @param input - The program's name, entry, slots, uniform, optional overrides, and used fragments
 * @returns The program, frozen
 *
 * @example
 * ```ts
 * createWGSLProgram({ name: 'clear', entry, slots, uniform }).fragments // []
 * ```
 */
export function createWGSLProgram<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
	O extends WGSLOverrideMap = Readonly<Record<never, WGSLOverride>>,
>(input: WGSLProgramInput<S, F, O>): WGSLProgram<S, F, O>
export function createWGSLProgram(
	input: WGSLProgramInput<WGSLSlotMap, WGSLFieldMap, WGSLOverrideMap>,
): WGSLProgram {
	const { entry, uniform } = input
	if (!isNonEmptyString(input.name)) {
		throw new WGSLError(
			`A program name must be a non-empty string; received ${preview(input.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (!isWGSLIdentifier(entry.name)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a valid WGSL identifier for entry.name; received ${preview(entry.name)}.`,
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
	if (!isRecord(input.slots)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a plain record of slots; received ${preview(input.slots)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const slots = Object.entries(input.slots)
	const invalidSlots = slots
		.filter(([slotName, slot]) => {
			if (!isWGSLIdentifier(slotName) || !isRecord(slot)) return true
			const access: unknown = slot.access
			const element: unknown = slot.element
			if (!isWGSLAccess(access) || !isWGSLStorageElement(element)) return true
			return access === 'read' && (element === 'atomic<u32>' || element === 'atomic<i32>')
		})
		.map(([slotName]) => slotName)
	if (invalidSlots.length > 0) {
		throw new WGSLError(
			`The program ${preview(input.name)} declares invalid slots ${invalidSlots.map(preview).join(', ')}; use valid WGSL identifiers, 'read' or 'read_write' access, storage elements from WGSL_STORAGE_ELEMENTS, and 'read_write' for atomics.`,
			{ code: 'ARGUMENT', context: { name: input.name, slots: invalidSlots } },
		)
	}
	if (!isWGSLIdentifier(uniform.name)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a valid WGSL identifier for uniform.name; received ${preview(uniform.name)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	if (input.overrides !== undefined && !isRecord(input.overrides)) {
		throw new WGSLError(
			`The program ${preview(input.name)} needs a plain record in overrides; received ${preview(input.overrides)}.`,
			{ code: 'ARGUMENT', context: { name: input.name } },
		)
	}
	const seenIds = new Set<number>()
	const overrideEntries = Object.entries(input.overrides ?? {}).map(
		([overrideName, declaration]): readonly [string, WGSLOverride] => {
			if (!isWGSLIdentifier(overrideName)) {
				throw new WGSLError(
					`The program ${preview(input.name)} declares an invalid override name ${preview(overrideName)}.`,
					{ code: 'ARGUMENT', context: { name: input.name, override: overrideName } },
				)
			}
			if (!isRecord(declaration) || !isWGSLOverrideScalar(declaration.element)) {
				throw new WGSLError(
					`The override ${preview(overrideName)} in program ${preview(input.name)} needs an element in 'bool', 'u32', 'i32', or 'f32'.`,
					{ code: 'ARGUMENT', context: { name: input.name, override: overrideName } },
				)
			}
			if (declaration.id !== undefined) {
				if (
					!isSafeInteger(declaration.id) ||
					declaration.id < 0 ||
					declaration.id > 65_535 ||
					Object.is(declaration.id, -0)
				) {
					throw new WGSLError(
						`The override ${preview(overrideName)} in program ${preview(input.name)} needs an integer @id from 0 to 65535; received ${preview(declaration.id)}.`,
						{
							code: 'ARGUMENT',
							context: { name: input.name, override: overrideName, id: declaration.id },
						},
					)
				}
				if (seenIds.has(declaration.id)) {
					throw new WGSLError(
						`The program ${preview(input.name)} reuses override @id(${declaration.id}) on ${preview(overrideName)}; every override id must be unique.`,
						{
							code: 'ARGUMENT',
							context: { name: input.name, override: overrideName, id: declaration.id },
						},
					)
				}
				seenIds.add(declaration.id)
			}
			const idPart = declaration.id === undefined ? {} : { id: declaration.id }
			if (declaration.element === 'bool') {
				if (declaration.value !== undefined && !isBoolean(declaration.value)) {
					throw new WGSLError(
						`The bool override ${preview(overrideName)} in program ${preview(input.name)} needs a boolean default value; received ${preview(declaration.value)}.`,
						{ code: 'ARGUMENT', context: { name: input.name, override: overrideName } },
					)
				}
				return [
					overrideName,
					Object.freeze({
						element: declaration.element,
						...(declaration.value !== undefined ? { value: declaration.value } : {}),
						...idPart,
					}),
				]
			}
			if (declaration.value !== undefined) {
				const value = declaration.value
				const valid =
					declaration.element === 'u32'
						? isSafeInteger(value) && value >= 0 && value <= 0xffff_ffff && !Object.is(value, -0)
						: declaration.element === 'i32'
							? isSafeInteger(value) &&
								value >= -2_147_483_648 &&
								value <= 2_147_483_647 &&
								!Object.is(value, -0)
							: isNumber(value) &&
								Number.isFinite(value) &&
								Math.abs(value) <= 3.4028234663852886e38
				if (!valid) {
					throw new WGSLError(
						`The ${declaration.element} override ${preview(overrideName)} in program ${preview(input.name)} received an out-of-range default ${preview(value)}.`,
						{ code: 'ARGUMENT', context: { name: input.name, override: overrideName } },
					)
				}
			}
			return [
				overrideName,
				Object.freeze({
					element: declaration.element,
					...(declaration.value !== undefined ? { value: declaration.value } : {}),
					...idPart,
				}),
			]
		},
	)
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
				slots.map(([name, slot]): readonly [string, WGSLSlot] => [
					name,
					slot.access === 'read'
						? Object.freeze({ access: slot.access, element: slot.element })
						: Object.freeze({ access: slot.access, element: slot.element }),
				]),
			),
		),
		uniform: Object.freeze({ name: uniform.name, struct: uniform.struct }),
		overrides: Object.freeze(Object.fromEntries(overrideEntries)),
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
 * @param options - The extensions to switch off, host language features, uniform slab size, and optional tracer settings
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
 * Creates a frozen workgroup or partitioned reduction fragment for `sum`, `max`, `min`, `and`, `or`, `xor`, or `mul`.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared` and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}) -> {element}`, setting
 * `workgroup` so `createWGSLProgram` refuses an entry of another invocation count. When `reordered`
 * is `false` (the default), attaches a `linear: true` `subgroups` variant running an exact top-down
 * `subgroupShuffleXor` butterfly (`0` ULP vs the 2D-safe halving tree, `0` barriers when
 * `subgroup_size >= width`). When `reordered` is `true`, attaches a `linear: true` `subgroups`
 * collective variant (and a 2D-safe `subgroup_id` variant when `width === workgroup`) seeded from
 * lane 0 without synthetic identity constants, preserving `±Infinity` and `-0.0`. Thrown with code
 * `ARGUMENT` for malformed options, a non-identifier `name`, `width > workgroup`, or bitwise
 * operations (`and`, `or`, `xor`) paired with floating-point elements (`f32`, `vec2f`, `vec4f`).
 *
 * @param input - The reduction's workgroup count, optional partition width, operation, element type, and optional name and reordering flag
 * @returns The frozen reduction fragment
 *
 * @example
 * ```ts
 * createWGSLReduce({ workgroup: 256, width: 32, operation: 'sum', element: 'f32' }).name // 'reduceSumF32256Width32'
 * ```
 */
export function createWGSLReduce(input: WGSLReduceInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			operation: requiredOption(literalOf(WGSL_REDUCE_OPERATIONS)),
			element: requiredOption(literalOf(WGSL_REDUCE_ELEMENTS)),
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
			check: ({ name, workgroup, width, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A reduction partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
				if (
					(operation === 'and' || operation === 'or' || operation === 'xor') &&
					(element === 'f32' || element === 'vec2f' || element === 'vec4f')
				) {
					throw new WGSLError(
						`Bitwise reduction operation ${preview(operation)} requires 'u32' or 'i32', never ${preview(element)}.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, operation, element, reordered } = resolved
	const effectiveWidth = width ?? workgroup
	const half = effectiveWidth >> 1
	const widthLog2 = Math.log2(effectiveWidth)
	const partitioned = effectiveWidth < workgroup
	const operationTag = operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem =
		name ??
		(partitioned
			? `reduce${operationTag}${elementTag}${workgroup}Width${effectiveWidth}`
			: `reduce${operationTag}${elementTag}${workgroup}`)
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'mul'
				? ['', ' * ', '']
				: operation === 'max'
					? ['max(', ', ', ')']
					: operation === 'min'
						? ['min(', ', ', ')']
						: operation === 'and'
							? ['', ' & ', '']
							: operation === 'or'
								? ['', ' | ', '']
								: ['', ' ^ ', '']
	const combineLeftRight = `${opPrefix}left${opInfix}right${opSuffix}`
	const combineAccRight = `${opPrefix}acc${opInfix}right${opSuffix}`
	const subgroupFunction =
		operation === 'sum'
			? 'subgroupAdd'
			: operation === 'mul'
				? 'subgroupMul'
				: operation === 'max'
					? 'subgroupMax'
					: operation === 'min'
						? 'subgroupMin'
						: operation === 'and'
							? 'subgroupAnd'
							: operation === 'or'
								? 'subgroupOr'
								: 'subgroupXor'
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned
			? [`\tlet lane = local & ${effectiveWidth - 1}u;`, '\tlet base = local - lane;']
			: []),
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tfor (var stride = ${half}u; stride > 0u; stride = stride >> 1u) {`,
		`\t\tif (${partitioned ? 'lane' : 'local'} < stride) {`,
		`\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\tlet right = ${stem}Shared[local + stride];`,
		`\t\t\t${stem}Shared[local] = ${combineLeftRight};`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet total = ${stem}Shared[${partitioned ? 'base' : '0u'}];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	if (!reordered) {
		if (effectiveWidth <= 4) {
			const narrowVariantSource = [
				`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
				'\tlet local = invocation.local_invocation_index;',
				'\tvar acc = value;',
				`\tfor (var stride = ${half}u; stride > 0u; stride = stride >> 1u) {`,
				'\t\tlet other = subgroupShuffleXor(acc, stride);',
				'\t\tlet isLower = (local & stride) == 0u;',
				'\t\tlet left = select(other, acc, isLower);',
				'\t\tlet right = select(acc, other, isLower);',
				`\t\tacc = ${combineLeftRight};`,
				'\t}',
				'\treturn acc;',
				'}',
			].join('\n')
			return createWGSLFragment({
				name: stem,
				source,
				variants: [{ extensions: ['subgroups'], linear: true, source: narrowVariantSource }],
				workgroup,
			})
		}
		const laneExpr = partitioned ? 'lane' : 'local'
		const rowIndex = partitioned ? 'rowBase + lane' : 'local'
		const rowZero = partitioned ? 'rowBase' : '0u'
		const exactSubgroupSource = [
			`var<workgroup> ${stem}Shared: array<${element}, ${workgroup >> 1}>;`,
			'',
			`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
			'\tlet local = invocation.local_invocation_index;',
			'\tlet sgSize = dispatch.subgroup_size;',
			`\tif (sgSize >= ${effectiveWidth}u) {`,
			'\t\tvar acc = value;',
			`\t\tfor (var stride = ${half}u; stride > 0u; stride = stride >> 1u) {`,
			'\t\t\tlet other = subgroupShuffleXor(acc, stride);',
			'\t\t\tlet isLower = (local & stride) == 0u;',
			'\t\t\tlet left = select(other, acc, isLower);',
			'\t\t\tlet right = select(acc, other, isLower);',
			`\t\t\tacc = ${combineLeftRight};`,
			'\t\t}',
			'\t\treturn acc;',
			'\t}',
			...(partitioned
				? [
						`\tlet lane = local & ${effectiveWidth - 1}u;`,
						`\tlet rowBase = (local >> ${widthLog2}u) * ${half}u;`,
					]
				: []),
			`\tif (${laneExpr} >= ${half}u) {`,
			`\t\t${stem}Shared[${rowIndex} - ${half}u] = value;`,
			'\t}',
			'\tworkgroupBarrier();',
			'\tvar acc = value;',
			`\tif (${laneExpr} < ${half}u) {`,
			`\t\tlet right = ${stem}Shared[${rowIndex}];`,
			`\t\tacc = ${combineAccRight};`,
			`\t\tif (${half}u > sgSize) {`,
			`\t\t\t${stem}Shared[${rowIndex}] = acc;`,
			'\t\t}',
			'\t}',
			`\tif (${half}u > sgSize) {`,
			'\t\tworkgroupBarrier();',
			`\t\tfor (var stride = ${half >> 1}u; stride >= sgSize; stride = stride >> 1u) {`,
			`\t\t\tif (${laneExpr} < stride) {`,
			`\t\t\t\tlet left = ${stem}Shared[${rowIndex}];`,
			`\t\t\t\tlet right = ${stem}Shared[${rowIndex} + stride];`,
			`\t\t\t\t${stem}Shared[${rowIndex}] = ${combineLeftRight};`,
			'\t\t\t}',
			'\t\t\tworkgroupBarrier();',
			'\t\t}',
			`\t\tif (${laneExpr} < sgSize) {`,
			`\t\t\tacc = ${stem}Shared[${rowIndex}];`,
			'\t\t}',
			'\t}',
			'\tfor (var stride = sgSize >> 1u; stride > 0u; stride = stride >> 1u) {',
			'\t\tlet other = subgroupShuffleXor(acc, stride);',
			'\t\tlet isLower = (local & stride) == 0u;',
			'\t\tlet left = select(other, acc, isLower);',
			'\t\tlet right = select(acc, other, isLower);',
			`\t\tacc = ${combineLeftRight};`,
			'\t}',
			`\tif (${laneExpr} == 0u) {`,
			`\t\t${stem}Shared[${rowZero}] = acc;`,
			'\t}',
			'\tworkgroupBarrier();',
			`\tlet total = ${stem}Shared[${rowZero}];`,
			'\tworkgroupBarrier();',
			'\treturn total;',
			'}',
		].join('\n')
		return createWGSLFragment({
			name: stem,
			source,
			variants: [{ extensions: ['subgroups'], linear: true, source: exactSubgroupSource }],
			workgroup,
		})
	}
	if (effectiveWidth <= 4) {
		const narrowReorderedSource = [
			`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
			'\tlet local = invocation.local_invocation_index;',
			...(effectiveWidth === 4
				? [`\tif (dispatch.subgroup_size == 4u) {\n\t\treturn ${subgroupFunction}(value);\n\t}`]
				: []),
			'\tvar acc = value;',
			`\tfor (var stride = ${half}u; stride > 0u; stride = stride >> 1u) {`,
			'\t\tlet other = subgroupShuffleXor(acc, stride);',
			'\t\tlet isLower = (local & stride) == 0u;',
			'\t\tlet left = select(other, acc, isLower);',
			'\t\tlet right = select(acc, other, isLower);',
			`\t\tacc = ${combineLeftRight};`,
			'\t}',
			'\treturn acc;',
			'}',
		].join('\n')
		return createWGSLFragment({
			name: stem,
			source,
			variants: [{ extensions: ['subgroups'], linear: true, source: narrowReorderedSource }],
			workgroup,
		})
	}
	const laneExpr = partitioned ? 'lane' : 'local'
	const reorderedLinearSource = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup >> 2}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgSize = dispatch.subgroup_size;',
		`\tif (sgSize == ${effectiveWidth}u) {`,
		`\t\treturn ${subgroupFunction}(value);`,
		'\t}',
		`\tif (sgSize > ${effectiveWidth}u) {`,
		'\t\tvar acc = value;',
		`\t\tfor (var stride = ${half}u; stride > 0u; stride = stride >> 1u) {`,
		'\t\t\tlet other = subgroupShuffleXor(acc, stride);',
		'\t\t\tlet isLower = (local & stride) == 0u;',
		'\t\t\tlet left = select(other, acc, isLower);',
		'\t\t\tlet right = select(acc, other, isLower);',
		`\t\t\tacc = ${combineLeftRight};`,
		'\t\t}',
		'\t\treturn acc;',
		'\t}',
		...(partitioned
			? [`\tlet lane = local & ${effectiveWidth - 1}u;`, '\tlet baseSlot = (local - lane) >> 2u;']
			: []),
		`\tlet partial = ${subgroupFunction}(value);`,
		'\tif (invocation.subgroup_invocation_id == 0u) {',
		`\t\t${stem}Shared[local >> 2u] = partial;`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tif (${laneExpr} == 0u) {`,
		'\t\tlet sgStride = sgSize >> 2u;',
		`\t\tvar acc = ${stem}Shared[${partitioned ? 'baseSlot' : '0u'}];`,
		`\t\tfor (var i = ${partitioned ? 'baseSlot + sgStride' : 'sgStride'}; i < ${partitioned ? `baseSlot + ${effectiveWidth >> 2}u` : `${workgroup >> 2}u`}; i += sgStride) {`,
		`\t\t\tlet right = ${stem}Shared[i];`,
		`\t\t\tacc = ${combineAccRight};`,
		'\t\t}',
		`\t\t${stem}Shared[${partitioned ? 'baseSlot' : '0u'}] = acc;`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet total = ${stem}Shared[${partitioned ? 'baseSlot' : '0u'}];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	const reorderedGeneralSource = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup >> 2}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet partial = ${subgroupFunction}(value);`,
		'\tif (dispatch.num_subgroups == 1u) {',
		'\t\treturn partial;',
		'\t}',
		'\tif (invocation.subgroup_invocation_id == 0u) {',
		`\t\t${stem}Shared[invocation.subgroup_id] = partial;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		`\t\tvar acc = ${stem}Shared[0u];`,
		'\t\tfor (var i = 1u; i < dispatch.num_subgroups; i += 1u) {',
		`\t\t\tlet right = ${stem}Shared[i];`,
		`\t\t\tacc = ${combineAccRight};`,
		'\t\t}',
		`\t\t${stem}Shared[0u] = acc;`,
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
		variants: partitioned
			? [{ extensions: ['subgroups'], linear: true, source: reorderedLinearSource }]
			: [
					{ extensions: ['subgroups'], linear: true, source: reorderedLinearSource },
					{
						extensions: ['subgroups'],
						languages: ['subgroup_id'],
						source: reorderedGeneralSource,
					},
				],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup arg-reduction fragment returning both the winning value and its index.
 *
 * @remarks
 * Declares `struct {Stem}Result { value: {element}, index: u32 }`, one workgroup variable
 * `{stem}Shared`, and `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element},
 * index: u32) -> {Stem}Result`. Ties always resolve to the lowest `index`, `f32` comparisons use
 * bit-level subnormal-safe total-order keys (`-0.0` ties `+0.0` by index while preserving original
 * bits, and finite or infinite values always beat `NaN`), and both the 2D-safe base and the
 * `linear: true` `subgroups` variant return through `workgroupUniformLoad`. When padding inactive
 * `f32` lanes with a `NaN` or `±Infinity` sentinel, mask the bit pattern with a runtime input such
 * as `bitcast<f32>(0x7fc00000u | (invocation.local_invocation_index & 0u))` (`0xff800000u` for
 * `-Infinity`, `0x7f800000u` for `+Infinity`), because Tint rejects const-expression `NaN` and
 * `Infinity` bitcasts. Thrown with code `ARGUMENT` for malformed options or an invalid `name`.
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
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const compare = operation === 'max' ? '>' : '<'
	const nanSentinel = operation === 'max' ? '0u' : '0xffffffffu'
	const subgroupBest = operation === 'max' ? 'subgroupMax' : 'subgroupMin'
	const keyType = element === 'f32' ? 'u32' : element
	const baseComparisonLines =
		element === 'f32'
			? [
					'\t\t\tlet leftRaw = bitcast<u32>(left.value);',
					'\t\t\tlet leftMag = leftRaw & 0x7fffffffu;',
					'\t\t\tlet leftCanon = select(leftRaw, 0u, leftMag == 0u);',
					'\t\t\tlet leftOrdered = leftCanon ^ select(0x80000000u, 0xffffffffu, (leftCanon & 0x80000000u) != 0u);',
					`\t\t\tlet leftKey = select(leftOrdered, ${nanSentinel}, leftMag > 0x7f800000u);`,
					'\t\t\tlet rightRaw = bitcast<u32>(right.value);',
					'\t\t\tlet rightMag = rightRaw & 0x7fffffffu;',
					'\t\t\tlet rightCanon = select(rightRaw, 0u, rightMag == 0u);',
					'\t\t\tlet rightOrdered = rightCanon ^ select(0x80000000u, 0xffffffffu, (rightCanon & 0x80000000u) != 0u);',
					`\t\t\tlet rightKey = select(rightOrdered, ${nanSentinel}, rightMag > 0x7f800000u);`,
					`\t\t\tlet takeRight = rightKey ${compare} leftKey || (rightKey == leftKey && right.index < left.index);`,
				]
			: [
					`\t\t\tlet takeRight = right.value ${compare} left.value || (right.value == left.value && right.index < left.index);`,
				]
	const source = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tindex: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: array<${resultType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = ${resultType}(value, index);`,
		'\tworkgroupBarrier();',
		`\tfor (var stride = ${workgroup >> 1}u; stride > 0u; stride = stride >> 1u) {`,
		'\t\tif (local < stride) {',
		`\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\tlet right = ${stem}Shared[local + stride];`,
		...baseComparisonLines,
		'\t\t\tif (takeRight) {',
		`\t\t\t\t${stem}Shared[local] = right;`,
		'\t\t\t}',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\treturn workgroupUniformLoad(&${stem}Shared[0u]);`,
		'}',
	].join('\n')
	const keyInitLines =
		element === 'f32'
			? [
					'\tlet raw = bitcast<u32>(value);',
					'\tlet mag = raw & 0x7fffffffu;',
					'\tlet canon = select(raw, 0u, mag == 0u);',
					'\tlet ordered = canon ^ select(0x80000000u, 0xffffffffu, (canon & 0x80000000u) != 0u);',
					`\tlet key = select(ordered, ${nanSentinel}, mag > 0x7f800000u);`,
				]
			: ['\tlet key = value;']
	const variantSource = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tindex: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tkeys: array<${keyType}, ${workgroup >> 2}>,`,
		`\tindices: array<u32, ${workgroup >> 2}>,`,
		`\tvalues: array<${element}, ${workgroup >> 2}>,`,
		`\twinner: ${resultType},`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		...keyInitLines,
		`\tlet bestKey = ${subgroupBest}(key);`,
		'\tlet bestIndex = subgroupMin(select(0xffffffffu, index, key == bestKey));',
		'\tlet winLane = subgroupMin(select(0xffffffffu, sgLane, key == bestKey && index == bestIndex));',
		'\tlet bestValue = subgroupShuffle(value, winLane);',
		`\tif (dispatch.subgroup_size >= ${workgroup}u) {`,
		'\t\tif (local == 0u) {',
		`\t\t\t${stem}Shared.winner = ${resultType}(bestValue, bestIndex);`,
		'\t\t}',
		`\t\treturn workgroupUniformLoad(&${stem}Shared.winner);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		'\t\tlet slot = local >> 2u;',
		`\t\t${stem}Shared.keys[slot] = bestKey;`,
		`\t\t${stem}Shared.indices[slot] = bestIndex;`,
		`\t\t${stem}Shared.values[slot] = bestValue;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		'\t\tlet step = dispatch.subgroup_size >> 2u;',
		`\t\tvar bk = ${stem}Shared.keys[0u];`,
		`\t\tvar bi = ${stem}Shared.indices[0u];`,
		`\t\tvar bv = ${stem}Shared.values[0u];`,
		`\t\tfor (var i = step; i < ${workgroup >> 2}u; i += step) {`,
		`\t\t\tlet rk = ${stem}Shared.keys[i];`,
		`\t\t\tlet ri = ${stem}Shared.indices[i];`,
		`\t\t\tif (rk ${compare} bk || (rk == bk && ri < bi)) {`,
		'\t\t\t\tbk = rk;',
		'\t\t\t\tbi = ri;',
		`\t\t\t\tbv = ${stem}Shared.values[i];`,
		'\t\t\t}',
		'\t\t}',
		`\t\t${stem}Shared.winner = ${resultType}(bv, bi);`,
		'\t}',
		`\treturn workgroupUniformLoad(&${stem}Shared.winner);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen work-efficient workgroup prefix or suffix scan fragment for any reduction operation.
 *
 * @remarks
 * Declares one workgroup variable `{stem}Shared` and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}) -> {element}`. The
 * 2D-safe base uses trimmed Blelloch (removing the dead final up-sweep iteration and zeroing
 * barrier). For associative exact scans (`u32` and `i32` on all operations, `f32` on `max`/`min`),
 * attaches both a 1D `linear: true` direct subgroup variant and a 2D-safe remapped subgroup variant
 * requiring `subgroup_id`; for floating-point `sum` and `mul`, attaches those variants only when
 * `reordered: true`. For `f32` `max` and `min` scans, neutral carry slots use runtime `±Infinity`
 * and exclusive logical slot `0` maps to the finite `WGSL_REDUCE_IDENTITIES` boundary so the base
 * Blelloch, 1D direct, and 2D remapped variants stay bit-identical on `±Infinity` prefixes. Thrown
 * with code `ARGUMENT` for malformed options, an invalid `name`, or bitwise operations (`and`,
 * `or`, `xor`) paired with `'f32'`.
 *
 * @param input - The scan's workgroup count, element type, and optional operation, direction, exclusivity, reordering, and name
 * @returns The frozen scan fragment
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
			operation: defaultOption(literalOf(WGSL_REDUCE_OPERATIONS), 'sum'),
			element: requiredOption(literalOf(WGSL_SCALARS)),
			exclusive: defaultOption(isBoolean, false),
			reverse: defaultOption(isBoolean, false),
			reordered: defaultOption(isBoolean, false),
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
			check: ({ name, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A scan fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (
					element === 'f32' &&
					(operation === 'and' || operation === 'or' || operation === 'xor')
				) {
					throw new WGSLError(
						`Bitwise scan operation ${preview(operation)} requires 'u32' or 'i32', never 'f32'.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, operation, element, exclusive, reverse, reordered } = resolved
	const reverseTag = reverse ? 'Reverse' : ''
	const exclusiveTag = exclusive ? 'Exclusive' : 'Inclusive'
	const operationTag =
		operation === 'sum' ? '' : operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem = name ?? `scan${reverseTag}${exclusiveTag}${operationTag}${elementTag}${workgroup}`
	const scratchType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Scratch`
	const identity =
		element === 'f32'
			? operation === 'and' || operation === 'or' || operation === 'xor'
				? ''
				: WGSL_REDUCE_IDENTITIES[operation].f32
			: WGSL_REDUCE_IDENTITIES[operation][element]
	const floatExtremum = element === 'f32' && (operation === 'max' || operation === 'min')
	const carryIdentity = floatExtremum
		? operation === 'max'
			? 'bitcast<f32>(0xff800000u | (local & 0u))'
			: 'bitcast<f32>(0x7f800000u | (local & 0u))'
		: identity
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'mul'
				? ['', ' * ', '']
				: operation === 'max'
					? ['max(', ', ', ')']
					: operation === 'min'
						? ['min(', ', ', ')']
						: operation === 'and'
							? ['', ' & ', '']
							: operation === 'or'
								? ['', ' | ', '']
								: ['', ' ^ ', '']
	const slotExpr = reverse ? `${workgroup - 1}u - local` : 'local'
	const baseResultExpr = exclusive
		? floatExtremum
			? `select(excl, ${identity}, slot == 0u)`
			: 'excl'
		: `select(${opPrefix}excl${opInfix}value${opSuffix}, value, slot == 0u)`
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet slot = ${slotExpr};`,
		`\t${stem}Shared[slot] = select(value, ${carryIdentity}, slot == ${workgroup - 1}u);`,
		'\tworkgroupBarrier();',
		`\tfor (var offset = 1u; offset < ${workgroup >> 1}u; offset = offset << 1u) {`,
		'\t\tlet stride = offset << 1u;',
		`\t\tif (slot < ${workgroup - 1}u && ((slot + 1u) & (stride - 1u)) == 0u) {`,
		`\t\t\tlet left = ${stem}Shared[slot - offset];`,
		`\t\t\tlet right = ${stem}Shared[slot];`,
		`\t\t\t${stem}Shared[slot] = ${opPrefix}left${opInfix}right${opSuffix};`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tfor (var offset = ${workgroup >> 1}u; offset > 0u; offset = offset >> 1u) {`,
		'\t\tlet stride = offset << 1u;',
		'\t\tif (((slot + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\tlet prior = ${stem}Shared[slot - offset];`,
		`\t\t\tlet carried = ${stem}Shared[slot];`,
		`\t\t\t${stem}Shared[slot - offset] = carried;`,
		`\t\t\t${stem}Shared[slot] = ${opPrefix}carried${opInfix}prior${opSuffix};`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet excl = ${stem}Shared[slot];`,
		`\tlet result = ${baseResultExpr};`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	const attachSubgroup =
		reordered || element !== 'f32' || operation === 'max' || operation === 'min'
	if (!attachSubgroup) {
		return createWGSLFragment({ name: stem, source, workgroup })
	}
	const stage1Lines =
		operation === 'sum'
			? ['\tlet sgExclRaw = subgroupExclusiveAdd(sgInput);', '\tlet sgTotal = sgExclRaw + sgInput;']
			: operation === 'mul'
				? [
						'\tlet sgExclRaw = subgroupExclusiveMul(sgInput);',
						'\tlet sgTotal = sgExclRaw * sgInput;',
					]
				: [
						'\tvar sgIncl = sgInput;',
						'\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
						'\t\tlet up = subgroupShuffleUp(sgIncl, delta);',
						'\t\tif (sgLane >= delta) {',
						`\t\t\tsgIncl = ${opPrefix}up${opInfix}sgIncl${opSuffix};`,
						'\t\t}',
						'\t}',
						'\tlet prev = subgroupShuffleUp(sgIncl, 1u);',
						`\tlet sgExclRaw = select(${carryIdentity}, prev, sgLane > 0u);`,
						'\tlet sgTotal = sgIncl;',
					]
	const stage2ScanLines =
		operation === 'sum'
			? ['\t\tlet sgBase = subgroupExclusiveAdd(sgVal);']
			: operation === 'mul'
				? ['\t\tlet sgBase = subgroupExclusiveMul(sgVal);']
				: [
						'\t\tvar baseIncl = sgVal;',
						'\t\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
						'\t\t\tlet up = subgroupShuffleUp(baseIncl, delta);',
						'\t\t\tif (sgLane >= delta) {',
						`\t\t\t\tbaseIncl = ${opPrefix}up${opInfix}baseIncl${opSuffix};`,
						'\t\t\t}',
						'\t\t}',
						'\t\tlet basePrev = subgroupShuffleUp(baseIncl, 1u);',
						`\t\tlet sgBase = select(${carryIdentity}, basePrev, sgLane > 0u);`,
					]
	const firstLocal = reverse ? `${workgroup - 1}u` : '0u'
	const directResultExpr = exclusive
		? floatExtremum
			? `select(excl, ${identity}, local == ${firstLocal})`
			: 'excl'
		: `select(${opPrefix}excl${opInfix}value${opSuffix}, value, local == ${firstLocal})`
	const directSource = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup >> 2}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		...(reverse
			? [
					'\tlet revLane = (activeSg - 1u) - sgLane;',
					'\tlet sgSlot = (numSg - 1u) - sgId;',
					'\tlet sgInput = subgroupShuffle(value, revLane);',
				]
			: ['\tlet sgSlot = sgId;', '\tlet sgInput = value;']),
		...stage1Lines,
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared[sgSlot] = sgTotal;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tlet sgVal = select(${carryIdentity}, ${stem}Shared[select(0u, sgLane, isLive)], isLive);`,
		...stage2ScanLines,
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared[sgLane] = sgBase;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar running: ${element} = ${carryIdentity};`,
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared[i];`,
		`\t\t\t\t${stem}Shared[i] = running;`,
		`\t\t\t\trunning = ${opPrefix}running${opInfix}current${opSuffix};`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		reverse ? '\tlet sgExcl = subgroupShuffle(sgExclRaw, revLane);' : '\tlet sgExcl = sgExclRaw;',
		`\tlet prefix = ${stem}Shared[sgSlot];`,
		`\tlet excl = select(${opPrefix}prefix${opInfix}sgExcl${opSuffix}, sgExcl, sgSlot == 0u);`,
		`\tlet result = ${directResultExpr};`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	const remappedSource = [
		`struct ${scratchType} {`,
		`\titems: array<${element}, ${workgroup}>,`,
		`\ttotals: array<${element}, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet slot = ${slotExpr};`,
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.items[slot] = value;`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgInput = ${stem}Shared.items[lin];`,
		...stage1Lines,
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared.totals[sgId] = sgTotal;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tlet sgVal = select(${carryIdentity}, ${stem}Shared.totals[select(0u, sgLane, isLive)], isLive);`,
		...stage2ScanLines,
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.totals[sgLane] = sgBase;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar running: ${element} = ${carryIdentity};`,
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared.totals[i];`,
		`\t\t\t\t${stem}Shared.totals[i] = running;`,
		`\t\t\t\trunning = ${opPrefix}running${opInfix}current${opSuffix};`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet prefix = ${stem}Shared.totals[sgId];`,
		`\t${stem}Shared.items[lin] = select(${opPrefix}prefix${opInfix}sgExclRaw${opSuffix}, sgExclRaw, sgId == 0u);`,
		'\tworkgroupBarrier();',
		`\tlet excl = ${stem}Shared.items[slot];`,
		`\tlet result = ${baseResultExpr};`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup broadcast fragment returning one selected lane's value uniformly.
 *
 * @remarks
 * Declares an 8-byte `struct {Stem}Slot { lane: u32, value: {element} }`,
 * `var<workgroup> {stem}Shared: {Stem}Slot`, and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}, lane: u32) -> {element}`.
 * Invocation `0` supplies the winning `lane`, clamped to `workgroup - 1`, and the selected element
 * is loaded with `workgroupUniformLoad` (3 total barriers), so Tint treats the returned scalar as
 * workgroup-uniform even when `lane` varies across invocations. Thrown with code `ARGUMENT` for
 * malformed options or an invalid `name`.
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
	const slotType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Slot`
	const source = [
		`struct ${slotType} {`,
		'\tlane: u32,',
		`\tvalue: ${element},`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${slotType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, lane: u32) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tif (local == 0u) {',
		`\t\t${stem}Shared.lane = min(lane, ${workgroup - 1}u);`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tif (local == ${stem}Shared.lane) {`,
		`\t\t${stem}Shared.value = value;`,
		'\t}',
		`\treturn workgroupUniformLoad(&${stem}Shared.value);`,
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen workgroup or partitioned bitonic sort fragment in `'ascending'` or `'descending'` order.
 *
 * @remarks
 * Declares one 4-byte-per-lane shared array `var<workgroup> {stem}Shared` and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}) -> {element}`. `width`
 * defaults to `workgroup` and must not exceed `workgroup`; when `width < workgroup`, each
 * contiguous `width`-lane partition sorts independently using `lane = local & (width - 1)`. For
 * `'f32'`, links `WGSL_ORDER` and sorts invertible total-order `u32` keys so `-0.0` stays distinct
 * from `+0.0` and `NaN` always lands at the end of both `'ascending'` and `'descending'` outputs.
 * When padding inactive `f32` lanes with a `NaN` or `±Infinity` sentinel, mask the bit pattern with
 * a runtime input such as `bitcast<f32>(0x7fc00000u | (invocation.local_invocation_index & 0u))`
 * (`0xff800000u` for `-Infinity`, `0x7f800000u` for `+Infinity`), because Tint rejects
 * const-expression `NaN` and `Infinity` bitcasts. Attaches a `linear: true` `subgroups` variant
 * running all strides `< subgroup_size` in registers through `subgroupShuffleXor` (`0` barriers
 * when `subgroup_size >= width`). Thrown with code `ARGUMENT` for malformed options, an invalid
 * `name`, or `width > workgroup`.
 *
 * @param input - The sort's workgroup count, optional partition width, direction, element type, and optional name
 * @returns The frozen sort fragment
 *
 * @example
 * ```ts
 * createWGSLSort({ workgroup: 128, order: 'ascending', element: 'u32' }).name // 'sortAscendingU32128'
 * ```
 */
export function createWGSLSort(input: WGSLSortInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			order: requiredOption(literalOf(WGSL_SORT_ORDERS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLSortInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLSort')
				return new WGSLError(`The sort options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A sort fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A sort partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, order, element } = resolved
	const effectiveWidth = width ?? workgroup
	const partitioned = effectiveWidth < workgroup
	const orderTag = order === 'ascending' ? 'Ascending' : 'Descending'
	const stem =
		name ??
		(partitioned
			? `sort${orderTag}${element.toUpperCase()}${workgroup}Width${effectiveWidth}`
			: `sort${orderTag}${element.toUpperCase()}${workgroup}`)
	const sharedType = element === 'f32' ? 'u32' : element
	const laneExpr = partitioned ? 'lane' : 'local'
	const wantAscending =
		order === 'ascending' ? `(${laneExpr} & size) == 0u` : `(${laneExpr} & size) != 0u`
	const encodeLines =
		element === 'f32'
			? order === 'ascending'
				? ['\tlet encoded = encodeFloatOrder(value);']
				: [
						'\tlet rawKey = encodeFloatOrder(value);',
						'\tlet encoded = select(rawKey, 0x003fffffu, rawKey == 0xffc00000u);',
					]
			: []
	const initialKey = element === 'f32' ? 'encoded' : 'value'
	const decodeSorted =
		element === 'f32'
			? order === 'ascending'
				? 'decodeFloatOrder(sorted)'
				: 'decodeFloatOrder(select(sorted, 0xffc00000u, sorted == 0x003fffffu))'
			: 'sorted'
	const decodeCur =
		element === 'f32'
			? order === 'ascending'
				? 'decodeFloatOrder(cur)'
				: 'decodeFloatOrder(select(cur, 0xffc00000u, cur == 0x003fffffu))'
			: 'cur'
	const source = [
		`var<workgroup> ${stem}Shared: array<${sharedType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
		...encodeLines,
		`\t${stem}Shared[local] = ${initialKey};`,
		'\tworkgroupBarrier();',
		`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\tlet dir = ${wantAscending};`,
		'\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
		'\t\t\tlet partner = local ^ stride;',
		'\t\t\tif (partner > local) {',
		`\t\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\t\tlet right = ${stem}Shared[partner];`,
		'\t\t\t\tlet swap = select((left < right), (left > right), dir);',
		`\t\t\t\t${stem}Shared[local] = select(left, right, swap);`,
		`\t\t\t\t${stem}Shared[partner] = select(right, left, swap);`,
		'\t\t\t}',
		'\t\t\tworkgroupBarrier();',
		'\t\t}',
		'\t}',
		`\tlet sorted = ${stem}Shared[local];`,
		'\tworkgroupBarrier();',
		`\treturn ${decodeSorted};`,
		'}',
	].join('\n')
	if (effectiveWidth <= 4) {
		const narrowSource = [
			`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
			'\tlet local = invocation.local_invocation_index;',
			...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
			...encodeLines,
			`\tvar cur = ${initialKey};`,
			`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
			`\t\tlet dir = ${wantAscending};`,
			'\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
			'\t\t\tlet other = subgroupShuffleXor(cur, stride);',
			'\t\t\tlet isUpper = (local & stride) != 0u;',
			'\t\t\tlet wantMax = dir == isUpper;',
			'\t\t\tlet takeOther = select((other < cur), (other > cur), wantMax);',
			'\t\t\tcur = select(cur, other, takeOther);',
			'\t\t}',
			'\t}',
			`\treturn ${decodeCur};`,
			'}',
		].join('\n')
		return createWGSLFragment({
			name: stem,
			source,
			uses: element === 'f32' ? [WGSL_ORDER] : [],
			variants: [{ extensions: ['subgroups'], linear: true, source: narrowSource }],
			workgroup,
		})
	}
	const variantSource = [
		`var<workgroup> ${stem}Shared: array<${sharedType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
		'\tlet sgSize = dispatch.subgroup_size;',
		...encodeLines,
		`\tvar cur = ${initialKey};`,
		`\tif (sgSize >= ${effectiveWidth}u) {`,
		`\t\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\t\tlet dir = ${wantAscending};`,
		'\t\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
		'\t\t\t\tlet other = subgroupShuffleXor(cur, stride);',
		'\t\t\t\tlet isUpper = (local & stride) != 0u;',
		'\t\t\t\tlet wantMax = dir == isUpper;',
		'\t\t\t\tlet takeOther = select((other < cur), (other > cur), wantMax);',
		'\t\t\t\tcur = select(cur, other, takeOther);',
		'\t\t\t}',
		'\t\t}',
		`\t\treturn ${decodeCur};`,
		'\t}',
		`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\tlet dir = ${wantAscending};`,
		'\t\tvar stride = size >> 1u;',
		'\t\tif (stride >= sgSize) {',
		`\t\t\t${stem}Shared[local] = cur;`,
		'\t\t\tworkgroupBarrier();',
		'\t\t\tfor (; stride >= sgSize; stride = stride >> 1u) {',
		'\t\t\t\tlet partner = local ^ stride;',
		'\t\t\t\tif (partner > local) {',
		`\t\t\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\t\t\tlet right = ${stem}Shared[partner];`,
		'\t\t\t\t\tlet swap = select((left < right), (left > right), dir);',
		`\t\t\t\t\t${stem}Shared[local] = select(left, right, swap);`,
		`\t\t\t\t\t${stem}Shared[partner] = select(right, left, swap);`,
		'\t\t\t\t}',
		'\t\t\t\tworkgroupBarrier();',
		'\t\t\t}',
		`\t\t\tcur = ${stem}Shared[local];`,
		'\t\t}',
		'\t\tfor (; stride > 0u; stride = stride >> 1u) {',
		'\t\t\tlet other = subgroupShuffleXor(cur, stride);',
		'\t\t\tlet isUpper = (local & stride) != 0u;',
		'\t\t\tlet wantMax = dir == isUpper;',
		'\t\t\tlet takeOther = select((other < cur), (other > cur), wantMax);',
		'\t\t\tcur = select(cur, other, takeOther);',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\treturn ${decodeCur};`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: element === 'f32' ? [WGSL_ORDER] : [],
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup or partitioned key-index pair sort fragment with deterministic ascending-index tie-breaking.
 *
 * @remarks
 * Declares `struct {Stem}Result { value: {element}, index: u32 }`, one workgroup scratch variable
 * `{stem}Shared`, and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}, index: u32) -> {Stem}Result`.
 * `width` defaults to `workgroup` and must not exceed `workgroup`; when `width < workgroup`, each
 * contiguous `width`-lane partition sorts independently using `lane = local & (width - 1)`. Equal
 * keys always break ties by ascending `u32` index in both `'ascending'` and `'descending'` orders.
 * For `'f32'`, links `WGSL_ORDER`, treats `-0.0` and `+0.0` as equal keys while preserving each
 * element's original bits in `result.value`, and places `NaN` at the end in both orders. When
 * padding inactive `f32` lanes with a `NaN` or `±Infinity` sentinel, mask the bit pattern with a
 * runtime input such as `bitcast<f32>(0x7fc00000u | (invocation.local_invocation_index & 0u))`
 * (`0xff800000u` for `-Infinity`, `0x7f800000u` for `+Infinity`), because Tint rejects
 * const-expression `NaN` and `Infinity` bitcasts. Attaches a `linear: true` `subgroups` variant
 * running strides `< subgroup_size` in registers through `subgroupShuffleXor` (`0` barriers when
 * `subgroup_size >= width`). Thrown with code `ARGUMENT` for malformed options, an invalid `name`,
 * or `width > workgroup`.
 *
 * @param input - The pair sort's workgroup count, optional partition width, direction, key element type, and optional name
 * @returns The frozen key-index pair sort fragment
 *
 * @example
 * ```ts
 * createWGSLPairSort({ workgroup: 128, order: 'descending', element: 'f32' }).name // 'pairSortDescendingF32128'
 * ```
 */
export function createWGSLPairSort(input: WGSLPairSortInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			order: requiredOption(literalOf(WGSL_SORT_ORDERS)),
			element: requiredOption(literalOf(WGSL_SCALARS)),
		} satisfies OptionFieldsFor<WGSLPairSortInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLPairSort')
				return new WGSLError(`The pair sort options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A pair sort fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A pair sort partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, order, element } = resolved
	const effectiveWidth = width ?? workgroup
	const partitioned = effectiveWidth < workgroup
	const orderTag = order === 'ascending' ? 'Ascending' : 'Descending'
	const stem =
		name ??
		(partitioned
			? `pairSort${orderTag}${element.toUpperCase()}${workgroup}Width${effectiveWidth}`
			: `pairSort${orderTag}${element.toUpperCase()}${workgroup}`)
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const isFloat = element === 'f32'
	const laneExpr = partitioned ? 'lane' : 'local'
	const beforeOp = order === 'ascending' ? '<' : '>'
	const afterOp = order === 'ascending' ? '>' : '<'
	const encodeLines = isFloat
		? order === 'ascending'
			? [
					'\tlet rawBits = bitcast<u32>(value);',
					'\tlet canonVal = select(value, 0.0, (rawBits & 0x7fffffffu) == 0u);',
					'\tlet encoded = encodeFloatOrder(canonVal);',
				]
			: [
					'\tlet rawBits = bitcast<u32>(value);',
					'\tlet canonVal = select(value, 0.0, (rawBits & 0x7fffffffu) == 0u);',
					'\tlet baseKey = encodeFloatOrder(canonVal);',
					'\tlet encoded = select(baseKey, 0u, baseKey == 0xffc00000u);',
				]
		: []
	const scratchFields = isFloat
		? [
				`\tkeys: array<u32, ${workgroup}>,`,
				`\tindices: array<u32, ${workgroup}>,`,
				`\tvalues: array<f32, ${workgroup}>,`,
			]
		: [`\tvalues: array<${element}, ${workgroup}>,`, `\tindices: array<u32, ${workgroup}>,`]
	const ldsLoadSwap = isFloat
		? [
				`\t\t\t\tlet lk = ${stem}Shared.keys[local];`,
				`\t\t\t\tlet rk = ${stem}Shared.keys[partner];`,
				`\t\t\t\tlet li = ${stem}Shared.indices[local];`,
				`\t\t\t\tlet ri = ${stem}Shared.indices[partner];`,
				`\t\t\t\tlet lv = ${stem}Shared.values[local];`,
				`\t\t\t\tlet rv = ${stem}Shared.values[partner];`,
				`\t\t\t\tlet leftBefore = (lk ${beforeOp} rk) || (lk == rk && li < ri);`,
				`\t\t\t\tlet leftAfter = (lk ${afterOp} rk) || (lk == rk && li > ri);`,
				'\t\t\t\tlet swap = select(leftBefore, leftAfter, forward);',
				`\t\t\t\t${stem}Shared.keys[local] = select(lk, rk, swap);`,
				`\t\t\t\t${stem}Shared.keys[partner] = select(rk, lk, swap);`,
				`\t\t\t\t${stem}Shared.indices[local] = select(li, ri, swap);`,
				`\t\t\t\t${stem}Shared.indices[partner] = select(ri, li, swap);`,
				`\t\t\t\t${stem}Shared.values[local] = select(lv, rv, swap);`,
				`\t\t\t\t${stem}Shared.values[partner] = select(rv, lv, swap);`,
			]
		: [
				`\t\t\t\tlet lk = ${stem}Shared.values[local];`,
				`\t\t\t\tlet rk = ${stem}Shared.values[partner];`,
				`\t\t\t\tlet li = ${stem}Shared.indices[local];`,
				`\t\t\t\tlet ri = ${stem}Shared.indices[partner];`,
				`\t\t\t\tlet leftBefore = (lk ${beforeOp} rk) || (lk == rk && li < ri);`,
				`\t\t\t\tlet leftAfter = (lk ${afterOp} rk) || (lk == rk && li > ri);`,
				'\t\t\t\tlet swap = select(leftBefore, leftAfter, forward);',
				`\t\t\t\t${stem}Shared.values[local] = select(lk, rk, swap);`,
				`\t\t\t\t${stem}Shared.values[partner] = select(rk, lk, swap);`,
				`\t\t\t\t${stem}Shared.indices[local] = select(li, ri, swap);`,
				`\t\t\t\t${stem}Shared.indices[partner] = select(ri, li, swap);`,
			]
	const shuffleStepLines = [
		...(isFloat ? ['\t\t\tlet ok = subgroupShuffleXor(curKey, stride);'] : []),
		'\t\t\tlet ov = subgroupShuffleXor(curVal, stride);',
		'\t\t\tlet oi = subgroupShuffleXor(curIdx, stride);',
		'\t\t\tlet isUpper = (local & stride) != 0u;',
		'\t\t\tlet wantAfter = forward == isUpper;',
		...(isFloat
			? [
					`\t\t\tlet otherBefore = (ok ${beforeOp} curKey) || (ok == curKey && oi < curIdx);`,
					`\t\t\tlet otherAfter = (ok ${afterOp} curKey) || (ok == curKey && oi > curIdx);`,
					'\t\t\tlet takeOther = select(otherBefore, otherAfter, wantAfter);',
					'\t\t\tcurKey = select(curKey, ok, takeOther);',
				]
			: [
					`\t\t\tlet otherBefore = (ov ${beforeOp} curVal) || (ov == curVal && oi < curIdx);`,
					`\t\t\tlet otherAfter = (ov ${afterOp} curVal) || (ov == curVal && oi > curIdx);`,
					'\t\t\tlet takeOther = select(otherBefore, otherAfter, wantAfter);',
				]),
		'\t\t\tcurVal = select(curVal, ov, takeOther);',
		'\t\t\tcurIdx = select(curIdx, oi, takeOther);',
	]
	const source = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tindex: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		...scratchFields,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
		...encodeLines,
		...(isFloat ? [`\t${stem}Shared.keys[local] = encoded;`] : []),
		`\t${stem}Shared.values[local] = value;`,
		`\t${stem}Shared.indices[local] = index;`,
		'\tworkgroupBarrier();',
		`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\tlet forward = (${laneExpr} & size) == 0u;`,
		'\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
		'\t\t\tlet partner = local ^ stride;',
		'\t\t\tif (partner > local) {',
		...ldsLoadSwap,
		'\t\t\t}',
		'\t\t\tworkgroupBarrier();',
		'\t\t}',
		'\t}',
		`\tlet result = ${resultType}(${stem}Shared.values[local], ${stem}Shared.indices[local]);`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	if (effectiveWidth <= 4) {
		const narrowPairSource = [
			`struct ${resultType} {`,
			`\tvalue: ${element},`,
			'\tindex: u32,',
			'}',
			'',
			`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${resultType} {`,
			'\tlet local = invocation.local_invocation_index;',
			...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
			...encodeLines,
			...(isFloat ? ['\tvar curKey = encoded;'] : []),
			'\tvar curVal = value;',
			'\tvar curIdx = index;',
			`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
			`\t\tlet forward = (${laneExpr} & size) == 0u;`,
			'\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
			...shuffleStepLines,
			'\t\t}',
			'\t}',
			`\treturn ${resultType}(curVal, curIdx);`,
			'}',
		].join('\n')
		return createWGSLFragment({
			name: stem,
			source,
			uses: isFloat ? [WGSL_ORDER] : [],
			variants: [{ extensions: ['subgroups'], linear: true, source: narrowPairSource }],
			workgroup,
		})
	}
	const variantLdsSwap = ldsLoadSwap.map((line) => `\t${line}`)
	const fastShuffleLines = shuffleStepLines.map((line) => `\t${line}`)
	const variantSource = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tindex: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		...scratchFields,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
		'\tlet sgSize = dispatch.subgroup_size;',
		...encodeLines,
		...(isFloat ? ['\tvar curKey = encoded;'] : []),
		'\tvar curVal = value;',
		'\tvar curIdx = index;',
		`\tif (sgSize >= ${effectiveWidth}u) {`,
		`\t\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\t\tlet forward = (${laneExpr} & size) == 0u;`,
		'\t\t\tfor (var stride = size >> 1u; stride > 0u; stride = stride >> 1u) {',
		...fastShuffleLines,
		'\t\t\t}',
		'\t\t}',
		`\t\treturn ${resultType}(curVal, curIdx);`,
		'\t}',
		`\tfor (var size = 2u; size <= ${effectiveWidth}u; size = size << 1u) {`,
		`\t\tlet forward = (${laneExpr} & size) == 0u;`,
		'\t\tvar stride = size >> 1u;',
		'\t\tif (stride >= sgSize) {',
		...(isFloat ? [`\t\t\t${stem}Shared.keys[local] = curKey;`] : []),
		`\t\t\t${stem}Shared.values[local] = curVal;`,
		`\t\t\t${stem}Shared.indices[local] = curIdx;`,
		'\t\t\tworkgroupBarrier();',
		'\t\t\tfor (; stride >= sgSize; stride = stride >> 1u) {',
		'\t\t\t\tlet partner = local ^ stride;',
		'\t\t\t\tif (partner > local) {',
		...variantLdsSwap,
		'\t\t\t\t}',
		'\t\t\t\tworkgroupBarrier();',
		'\t\t\t}',
		...(isFloat ? [`\t\t\tcurKey = ${stem}Shared.keys[local];`] : []),
		`\t\t\tcurVal = ${stem}Shared.values[local];`,
		`\t\t\tcurIdx = ${stem}Shared.indices[local];`,
		'\t\t}',
		'\t\tfor (; stride > 0u; stride = stride >> 1u) {',
		...shuffleStepLines,
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(curVal, curIdx);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: isFloat ? [WGSL_ORDER] : [],
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup or partitioned online monoid reduction fragment for `exp`, `moments`, `compensated`, `affine`, or `decay`.
 *
 * @remarks
 * Links `WGSL_MATH` (`OnlineExp` / `mergeOnlineExp`), `WGSL_WELFORD` (`OnlineMoments` /
 * `mergeOnlineMoments`), `WGSL_COMPENSATED` (`CompensatedSum` / `mergeCompensatedSum`), or
 * `WGSL_AFFINE` (`AffineState` / `mergeAffineState`, `DecayState` / `mergeDecayState`), declares
 * `var<workgroup> {stem}Shared`, and exposes
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, state: {State}) -> {State}`. Both the base
 * workgroup reduction tree (updated in `0.0.11` from top-down halving to bottom-up contiguous
 * pairing) and the attached `linear: true` `subgroups` `subgroupShuffleXor` butterfly execute
 * bottom-up contiguous binary tree order preserving left-to-right non-commutative composition for
 * `'affine'` and `'decay'` with exact `0`-ULP subgroup-vs-base parity across all five monoids
 * (`0` `var<workgroup>` and `0` barriers when `width <= 4`, `0` barriers when `subgroup_size >= width`,
 * and `workgroup / 4` shared slots otherwise). Thrown with code `ARGUMENT` for malformed options, an
 * invalid `name`, or `width > workgroup`.
 *
 * @param input - The monoid reduction's workgroup count, optional partition width, monoid kind, and optional name
 * @returns The frozen monoid reduction fragment
 *
 * @example
 * ```ts
 * createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' }).name // 'monoidReduceExp64'
 * ```
 */
export function createWGSLMonoidReduce(input: WGSLMonoidReduceInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			monoid: requiredOption(literalOf(WGSL_MONOIDS)),
		} satisfies OptionFieldsFor<WGSLMonoidReduceInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLMonoidReduce')
				return new WGSLError(`The monoid reduction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A monoid reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A monoid reduction partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, monoid } = resolved
	const effectiveWidth = width ?? workgroup
	const widthLog2 = Math.log2(effectiveWidth)
	const partitioned = effectiveWidth < workgroup
	const { tag: monoidTag, fragment: dependency, state: stateType } = WGSL_MONOID_LAYOUTS[monoid]
	const stem =
		name ??
		(partitioned
			? `monoidReduce${monoidTag}${workgroup}Width${effectiveWidth}`
			: `monoidReduce${monoidTag}${workgroup}`)
	const mergeFn = `merge${stateType}`
	const shuffleOther = renderWGSLMonoidShuffle(monoid, 'subgroupShuffleXor', 'acc', 'stride')
	const laneExpr = partitioned ? 'lane' : 'local'
	const source = [
		`var<workgroup> ${stem}Shared: array<${stateType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned
			? [`\tlet lane = local & ${effectiveWidth - 1}u;`, '\tlet base = local - lane;']
			: []),
		`\t${stem}Shared[local] = state;`,
		'\tworkgroupBarrier();',
		`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
		`\t\tif ((${laneExpr} & ((stride << 1u) - 1u)) == 0u) {`,
		`\t\t\tlet left = ${stem}Shared[local];`,
		`\t\t\tlet right = ${stem}Shared[local + stride];`,
		`\t\t\t${stem}Shared[local] = ${mergeFn}(left, right);`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet total = ${stem}Shared[${partitioned ? 'base' : '0u'}];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	if (effectiveWidth <= 4) {
		const narrowSource = [
			`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
			'\tlet local = invocation.local_invocation_index;',
			'\tvar acc = state;',
			`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
			`\t\tlet other = ${shuffleOther};`,
			'\t\tif ((local & stride) == 0u) {',
			`\t\t\tacc = ${mergeFn}(acc, other);`,
			'\t\t} else {',
			`\t\t\tacc = ${mergeFn}(other, acc);`,
			'\t\t}',
			'\t}',
			'\treturn acc;',
			'}',
		].join('\n')
		return createWGSLFragment({
			name: stem,
			source,
			uses: [dependency],
			variants: [{ extensions: ['subgroups'], linear: true, source: narrowSource }],
			workgroup,
		})
	}
	const variantSource = [
		`var<workgroup> ${stem}Shared: array<${stateType}, ${workgroup >> 2}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgSize = dispatch.subgroup_size;',
		`\tlet inlineLimit = min(sgSize, ${effectiveWidth}u);`,
		'\tvar acc = state;',
		'\tfor (var stride = 1u; stride < inlineLimit; stride = stride << 1u) {',
		`\t\tlet other = ${shuffleOther};`,
		'\t\tif ((local & stride) == 0u) {',
		`\t\t\tacc = ${mergeFn}(acc, other);`,
		'\t\t} else {',
		`\t\t\tacc = ${mergeFn}(other, acc);`,
		'\t\t}',
		'\t}',
		`\tif (sgSize >= ${effectiveWidth}u) {`,
		'\t\treturn acc;',
		'\t}',
		`\tlet sgCount = ${effectiveWidth}u / sgSize;`,
		...(partitioned
			? [
					`\tlet lane = local & ${effectiveWidth - 1}u;`,
					`\tlet rowBase = (local >> ${widthLog2}u) * sgCount;`,
					'\tlet slotInPart = lane / sgSize;',
				]
			: ['\tlet slotInPart = local / sgSize;']),
		'\tif ((local & (sgSize - 1u)) == 0u) {',
		`\t\t${stem}Shared[${partitioned ? 'rowBase + slotInPart' : 'slotInPart'}] = acc;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 1u; stride < sgCount; stride = stride << 1u) {',
		`\t\tif ((${laneExpr} < sgCount) && ((${laneExpr} & ((stride << 1u) - 1u)) == 0u)) {`,
		`\t\t\tlet left = ${stem}Shared[${partitioned ? 'rowBase + lane' : 'local'}];`,
		`\t\t\tlet right = ${stem}Shared[${partitioned ? 'rowBase + lane' : 'local'} + stride];`,
		`\t\t\t${stem}Shared[${partitioned ? 'rowBase + lane' : 'local'}] = ${mergeFn}(left, right);`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet total = ${stem}Shared[${partitioned ? 'rowBase' : '0u'}];`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: [dependency],
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup online monoid prefix-scan fragment for `exp`, `moments`, `compensated`, `affine`, or `decay`.
 *
 * @remarks
 * Links `WGSL_MATH` (`OnlineExp` / `emptyOnlineExp` / `mergeOnlineExp`), `WGSL_WELFORD`
 * (`OnlineMoments` / `emptyOnlineMoments` / `mergeOnlineMoments`), `WGSL_COMPENSATED`
 * (`CompensatedSum` / `emptyCompensatedSum` / `mergeCompensatedSum`), or `WGSL_AFFINE`
 * (`AffineState` / `emptyAffineState` / `mergeAffineState`, `DecayState` / `emptyDecayState` /
 * `mergeDecayState`), declares `var<workgroup> {stem}Shared`, and exposes
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, state: {State}) -> {State}`. The default
 * scan runs in deterministic Blelloch tree order preserving exact left-to-right monoid composition
 * (`merge(left, right)`). Setting `reordered: true` attaches a `linear: true` direct
 * `subgroupShuffleUp` variant (`subgroup_id`, `workgroup / 4` shared spine slots) and a 2D-safe
 * remapped `subgroups` variant (`subgroup_id`). Notice `reverse: true` scans from `workgroup - 1`
 * down toward lane `0` in reverse index order. Thrown with code `ARGUMENT` for malformed options or
 * an invalid `name`.
 *
 * @param input - The monoid scan's workgroup count, monoid kind, and optional exclusivity, direction, reordering, and name
 * @returns The frozen monoid scan fragment
 *
 * @example
 * ```ts
 * createWGSLMonoidScan({ workgroup: 64, monoid: 'affine' }).name // 'monoidScanInclusiveAffine64'
 * ```
 */
export function createWGSLMonoidScan(input: WGSLMonoidScanInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			monoid: requiredOption(literalOf(WGSL_MONOIDS)),
			exclusive: defaultOption(isBoolean, false),
			reverse: defaultOption(isBoolean, false),
			reordered: defaultOption(isBoolean, false),
		} satisfies OptionFieldsFor<WGSLMonoidScanInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLMonoidScan')
				return new WGSLError(`The monoid scan options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A monoid scan fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, monoid, exclusive, reverse, reordered } = resolved
	const exclusiveTag = exclusive ? 'Exclusive' : 'Inclusive'
	const reverseTag = reverse ? 'Reverse' : ''
	const { tag: monoidTag, fragment: dependency, state: stateType } = WGSL_MONOID_LAYOUTS[monoid]
	const stem = name ?? `monoidScan${reverseTag}${exclusiveTag}${monoidTag}${workgroup}`
	const scratchType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Scratch`
	const emptyFn = `empty${stateType}`
	const mergeFn = `merge${stateType}`
	const shuffleLaneExpr = renderWGSLMonoidShuffle(monoid, 'subgroupShuffle', 'state', 'revLane')
	const shuffleExclExpr = renderWGSLMonoidShuffle(monoid, 'subgroupShuffle', 'sgExclRaw', 'revLane')
	const shuffleUpStage1 = renderWGSLMonoidShuffle(monoid, 'subgroupShuffleUp', 'sgIncl', 'delta')
	const shufflePrevStage1 = renderWGSLMonoidShuffle(monoid, 'subgroupShuffleUp', 'sgIncl', '1u')
	const shuffleUpStage2 = renderWGSLMonoidShuffle(monoid, 'subgroupShuffleUp', 'baseIncl', 'delta')
	const shufflePrevStage2 = renderWGSLMonoidShuffle(monoid, 'subgroupShuffleUp', 'baseIncl', '1u')
	const slotExpr = reverse ? `${workgroup - 1}u - local` : 'local'
	const baseResultLines = exclusive
		? ['\tlet result = excl;']
		: [
				'\tvar result = state;',
				'\tif (slot > 0u) {',
				`\t\tresult = ${mergeFn}(excl, state);`,
				'\t}',
			]
	const source = [
		`var<workgroup> ${stem}Shared: array<${stateType}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet slot = ${slotExpr};`,
		`\tif (slot == ${workgroup - 1}u) {`,
		`\t\t${stem}Shared[slot] = ${emptyFn}();`,
		'\t} else {',
		`\t\t${stem}Shared[slot] = state;`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tfor (var offset = 1u; offset < ${workgroup >> 1}u; offset = offset << 1u) {`,
		'\t\tlet stride = offset << 1u;',
		`\t\tif (slot < ${workgroup - 1}u && ((slot + 1u) & (stride - 1u)) == 0u) {`,
		`\t\t\tlet left = ${stem}Shared[slot - offset];`,
		`\t\t\tlet right = ${stem}Shared[slot];`,
		`\t\t\t${stem}Shared[slot] = ${mergeFn}(left, right);`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tfor (var offset = ${workgroup >> 1}u; offset > 0u; offset = offset >> 1u) {`,
		'\t\tlet stride = offset << 1u;',
		'\t\tif (((slot + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\tlet prior = ${stem}Shared[slot - offset];`,
		`\t\t\tlet carried = ${stem}Shared[slot];`,
		`\t\t\t${stem}Shared[slot - offset] = carried;`,
		`\t\t\t${stem}Shared[slot] = ${mergeFn}(carried, prior);`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet excl = ${stem}Shared[slot];`,
		...baseResultLines,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	if (!reordered) {
		return createWGSLFragment({ name: stem, source, uses: [dependency], workgroup })
	}
	const stage1Lines = [
		'\tvar sgIncl = sgInput;',
		'\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		`\t\tlet up = ${shuffleUpStage1};`,
		'\t\tif (sgLane >= delta) {',
		`\t\t\tsgIncl = ${mergeFn}(up, sgIncl);`,
		'\t\t}',
		'\t}',
		`\tlet prev = ${shufflePrevStage1};`,
		`\tvar sgExclRaw = ${emptyFn}();`,
		'\tif (sgLane > 0u) {',
		'\t\tsgExclRaw = prev;',
		'\t}',
		'\tlet sgTotal = sgIncl;',
	]
	const stage2Lines = [
		'\t\tvar baseIncl = sgVal;',
		'\t\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		`\t\t\tlet up = ${shuffleUpStage2};`,
		'\t\t\tif (sgLane >= delta) {',
		`\t\t\t\tbaseIncl = ${mergeFn}(up, baseIncl);`,
		'\t\t\t}',
		'\t\t}',
		`\t\tlet basePrev = ${shufflePrevStage2};`,
		`\t\tvar sgBase = ${emptyFn}();`,
		'\t\tif (sgLane > 0u) {',
		'\t\t\tsgBase = basePrev;',
		'\t\t}',
	]
	const firstLocal = reverse ? `${workgroup - 1}u` : '0u'
	const directResultLines = exclusive
		? ['\tlet result = excl;']
		: [
				'\tvar result = state;',
				`\tif (local != ${firstLocal}) {`,
				`\t\tresult = ${mergeFn}(excl, state);`,
				'\t}',
			]
	const directSource = [
		`var<workgroup> ${stem}Shared: array<${stateType}, ${workgroup >> 2}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		...(reverse
			? [
					'\tlet revLane = (activeSg - 1u) - sgLane;',
					'\tlet sgSlot = (numSg - 1u) - sgId;',
					`\tlet sgInput = ${shuffleLaneExpr};`,
				]
			: ['\tlet sgSlot = sgId;', '\tlet sgInput = state;']),
		...stage1Lines,
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared[sgSlot] = sgTotal;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tvar sgVal = ${emptyFn}();`,
		'\t\tif (isLive) {',
		`\t\t\tsgVal = ${stem}Shared[sgLane];`,
		'\t\t}',
		...stage2Lines,
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared[sgLane] = sgBase;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar running = ${emptyFn}();`,
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared[i];`,
		`\t\t\t\t${stem}Shared[i] = running;`,
		`\t\t\t\trunning = ${mergeFn}(running, current);`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		reverse ? `\tlet sgExcl = ${shuffleExclExpr};` : '\tlet sgExcl = sgExclRaw;',
		`\tlet prefix = ${stem}Shared[sgSlot];`,
		'\tvar excl = sgExcl;',
		'\tif (sgSlot > 0u) {',
		`\t\texcl = ${mergeFn}(prefix, sgExcl);`,
		'\t}',
		...directResultLines,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	const remappedSource = [
		`struct ${scratchType} {`,
		`\tlanes: array<${stateType}, ${workgroup}>,`,
		`\ttotals: array<${stateType}, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, state: ${stateType}) -> ${stateType} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet slot = ${slotExpr};`,
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.lanes[slot] = state;`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgInput = ${stem}Shared.lanes[lin];`,
		...stage1Lines,
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared.totals[sgId] = sgTotal;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tvar sgVal = ${emptyFn}();`,
		'\t\tif (isLive) {',
		`\t\t\tsgVal = ${stem}Shared.totals[sgLane];`,
		'\t\t}',
		...stage2Lines,
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.totals[sgLane] = sgBase;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar running = ${emptyFn}();`,
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared.totals[i];`,
		`\t\t\t\t${stem}Shared.totals[i] = running;`,
		`\t\t\t\trunning = ${mergeFn}(running, current);`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet prefix = ${stem}Shared.totals[sgId];`,
		'\tif (sgId == 0u) {',
		`\t\t${stem}Shared.lanes[lin] = sgExclRaw;`,
		'\t} else {',
		`\t\t${stem}Shared.lanes[lin] = ${mergeFn}(prefix, sgExclRaw);`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet excl = ${stem}Shared.lanes[slot];`,
		...baseResultLines,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: [dependency],
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup or partitioned Fast Walsh-Hadamard Transform fragment.
 *
 * @remarks
 * Declares at most one `var<workgroup> {stem}Shared` and exposes
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32`. Runs radix-2
 * butterfly stages across `stride = 1, 2, ..., width / 2` where the lower lane evaluates
 * `even + odd` and the upper lane `(local & stride) != 0` evaluates `even - odd`, dividing by
 * `sqrt(width)` when `normalized` is `true` (default). Attaches a `linear: true` `subgroups`
 * variant executing stages `stride < subgroup_size` purely in registers through
 * `subgroupShuffleXor` (`0` `var<workgroup>` and `0` barriers when `width <= 4`, and `0` barriers
 * whenever `subgroup_size >= width`). `computeWGSLHadamard` is the TypeScript twin. Thrown with
 * code `ARGUMENT` for malformed options, an invalid `name`, or `width > workgroup`.
 *
 * @param input - The Hadamard transform's workgroup count and optional partition width, normalization flag, and name
 * @returns The frozen Fast Walsh-Hadamard Transform fragment
 *
 * @example
 * ```ts
 * createWGSLHadamard({ workgroup: 64, width: 64 }).name // 'hadamard64'
 * ```
 */
export function createWGSLHadamard(input: WGSLHadamardInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			normalized: defaultOption(isBoolean, true),
		} satisfies OptionFieldsFor<WGSLHadamardInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLHadamard')
				return new WGSLError(`The Hadamard options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A Hadamard fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A Hadamard partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, normalized } = resolved
	const effectiveWidth = width ?? workgroup
	const partitioned = effectiveWidth < workgroup
	const normalizedTag = normalized ? '' : 'Raw'
	const stem =
		name ??
		(partitioned
			? `hadamard${normalizedTag}${workgroup}Width${effectiveWidth}`
			: `hadamard${normalizedTag}${workgroup}`)
	const scaleLines = normalized
		? [`\treturn acc * (1.0 / sqrt(f32(${effectiveWidth}u)));`]
		: ['\treturn acc;']
	const source = [
		`var<workgroup> ${stem}Shared: array<f32, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tvar acc = value;',
		`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
		`\t\t${stem}Shared[local] = acc;`,
		'\t\tworkgroupBarrier();',
		`\t\tlet other = ${stem}Shared[local ^ stride];`,
		'\t\tacc = select(acc + other, other - acc, (local & stride) != 0u);',
		'\t\tworkgroupBarrier();',
		'\t}',
		...scaleLines,
		'}',
	].join('\n')
	const variantSource =
		effectiveWidth <= 4
			? [
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tvar acc = value;',
					`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
					'\t\tlet other = subgroupShuffleXor(acc, stride);',
					'\t\tacc = select(acc + other, other - acc, (local & stride) != 0u);',
					'\t}',
					...scaleLines,
					'}',
				].join('\n')
			: [
					`var<workgroup> ${stem}Shared: array<f32, ${workgroup}>;`,
					'',
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tvar acc = value;',
					`\tlet inlineLimit = min(dispatch.subgroup_size, ${effectiveWidth}u);`,
					'\tfor (var stride = 1u; stride < inlineLimit; stride = stride << 1u) {',
					'\t\tlet other = subgroupShuffleXor(acc, stride);',
					'\t\tacc = select(acc + other, other - acc, (local & stride) != 0u);',
					'\t}',
					`\tfor (var stride = inlineLimit; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
					`\t\t${stem}Shared[local] = acc;`,
					'\t\tworkgroupBarrier();',
					`\t\tlet other = ${stem}Shared[local ^ stride];`,
					'\t\tacc = select(acc + other, other - acc, (local & stride) != 0u);',
					'\t\tworkgroupBarrier();',
					'\t}',
					...scaleLines,
					'}',
				].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen shared-memory tile transpose fragment linking `WGSL_TILE`.
 *
 * @remarks
 * Always sets `workgroup: 256` and takes `(invocation: Invocation, dispatch: Dispatch, ...)`:
 * `tile: 16` uses `swizzleTileIndex` over a 256-element shared array (1 element per invocation),
 * while `tile: 32` uses `computeTileIndex` over a 1056-element padded shared array (`vec4<{element}>`
 * carrying 4 rows per invocation across 8 bands). Thrown with code `ARGUMENT` for malformed options
 * or an invalid `name`.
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
					`var<workgroup> ${stem}Shared: array<${element}, 256>;`,
					'',
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}) -> ${element} {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tlet row = local >> 4u;',
					'\tlet column = local & 15u;',
					`\t${stem}Shared[swizzleTileIndex(row, column, 16u)] = value;`,
					'\tworkgroupBarrier();',
					`\tlet result = ${stem}Shared[swizzleTileIndex(column, row, 16u)];`,
					'\tworkgroupBarrier();',
					'\treturn result;',
					'}',
				].join('\n')
			: [
					`var<workgroup> ${stem}Shared: array<${element}, 1056>;`,
					'',
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, values: vec4<${element}>) -> vec4<${element}> {`,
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

/**
 * Creates a frozen workgroup stream-compaction fragment returning each lane's exclusive kept offset and workgroup-wide total.
 *
 * @remarks
 * Declares `struct {Stem}Result { offset: u32, total: u32 }`, one workgroup scratch variable
 * `{stem}Shared`, and `fn {stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> {Stem}Result`.
 * `offset` holds the `0`-based count of preceding lanes with `keep == true`, and every lane
 * receives the same workgroup-wide `total` count of kept lanes (`sgCount` when `num_subgroups == 1`
 * on the 1D ballot path, `workgroupUniformLoad` otherwise). Because WGSL static uniformity analysis
 * taints a returned `struct` carrying per-lane `offset`, callers branching before a barrier must
 * reload `total` through `workgroupUniformLoad`, or pair with `WGSL_JOIN` or `createWGSLBroadcast`.
 * Attaches both a 1D `linear: true` direct `subgroupBallot` variant (`0` barriers when
 * `num_subgroups == 1`) and a 2D-safe remapped `subgroupBallot` variant requiring `subgroup_id`,
 * clamping every ballot mask to `activeSg = min(dispatch.subgroup_size, workgroup)` across
 * `subgroup_size <= 32` and `vec4u` paths. Thrown with code `ARGUMENT` for malformed options or an
 * invalid `name`.
 *
 * @param input - The compaction's workgroup count and optional name
 * @returns The frozen stream-compaction fragment
 *
 * @example
 * ```ts
 * createWGSLCompact({ workgroup: 256 }).name // 'compact256'
 * ```
 */
export function createWGSLCompact(input: WGSLCompactInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
		} satisfies OptionFieldsFor<WGSLCompactInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLCompact')
				return new WGSLError(`The compaction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A compaction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup } = resolved
	const stem = name ?? `compact${workgroup}`
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const ballotCountLines = [
		'\tvar sgCount = 0u;',
		'\tvar sgRank = 0u;',
		'\tif (sgSize <= 32u) {',
		'\t\tlet activeMask = 0xffffffffu >> ((32u - activeSg) & 31u);',
		'\t\tlet lowerMask = (1u << sgLane) - 1u;',
		'\t\tlet masked = ballot.x & activeMask;',
		'\t\tsgCount = countOneBits(masked);',
		'\t\tsgRank = countOneBits(masked & lowerMask);',
		'\t} else {',
		'\t\tlet a0 = select(0u, 0xffffffffu >> ((32u - min(activeSg, 32u)) & 31u), activeSg > 0u);',
		'\t\tlet a1 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 32u, 32u)) & 31u), activeSg > 32u);',
		'\t\tlet a2 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 64u, 32u)) & 31u), activeSg > 64u);',
		'\t\tlet a3 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 96u, 32u)) & 31u), activeSg > 96u);',
		'\t\tlet l0 = select(0u, 0xffffffffu >> ((32u - min(sgLane, 32u)) & 31u), sgLane > 0u);',
		'\t\tlet l1 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 32u, 32u)) & 31u), sgLane > 32u);',
		'\t\tlet l2 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 64u, 32u)) & 31u), sgLane > 64u);',
		'\t\tlet l3 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 96u, 32u)) & 31u), sgLane > 96u);',
		'\t\tlet masked = ballot & vec4u(a0, a1, a2, a3);',
		'\t\tlet cVec = countOneBits(masked);',
		'\t\tsgCount = cVec.x + cVec.y + cVec.z + cVec.w;',
		'\t\tlet rVec = countOneBits(masked & vec4u(l0, l1, l2, l3));',
		'\t\tsgRank = rVec.x + rVec.y + rVec.z + rVec.w;',
		'\t}',
	]
	const spineScanLines = [
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tlet sgVal = select(0u, ${stem}Shared.counts[select(0u, sgLane, isLive)], isLive);`,
		'\t\tlet sgBase = subgroupExclusiveAdd(sgVal);',
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.counts[sgLane] = sgBase;`,
		'\t\t}',
		'\t\tif (sgId == 0u && sgLane == numSg - 1u) {',
		`\t\t\t${stem}Shared.total = sgBase + sgVal;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		'\t\t\tvar carry = 0u;',
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared.counts[i];`,
		`\t\t\t\t${stem}Shared.counts[i] = carry;`,
		'\t\t\t\tcarry += current;',
		'\t\t\t}',
		`\t\t\t${stem}Shared.total = carry;`,
		'\t\t}',
		'\t}',
	]
	const source = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\ttotal: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tcounts: array<u32, ${workgroup}>,`,
		'\ttotal: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet flag = select(0u, 1u, keep);',
		`\t${stem}Shared.counts[local] = select(flag, 0u, local == ${workgroup - 1}u);`,
		'\tworkgroupBarrier();',
		`\tfor (var span = 1u; span < ${workgroup >> 1}u; span = span << 1u) {`,
		'\t\tlet stride = span << 1u;',
		`\t\tif (local < ${workgroup - 1}u && ((local + 1u) & (stride - 1u)) == 0u) {`,
		`\t\t\t${stem}Shared.counts[local] = ${stem}Shared.counts[local - span] + ${stem}Shared.counts[local];`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tfor (var span = ${workgroup >> 1}u; span > 0u; span = span >> 1u) {`,
		'\t\tlet stride = span << 1u;',
		'\t\tif (((local + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\tlet prior = ${stem}Shared.counts[local - span];`,
		`\t\t\tlet carried = ${stem}Shared.counts[local];`,
		`\t\t\t${stem}Shared.counts[local - span] = carried;`,
		`\t\t\t${stem}Shared.counts[local] = carried + prior;`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet offset = ${stem}Shared.counts[local];`,
		`\tif (local == ${workgroup - 1}u) {`,
		`\t\t${stem}Shared.total = offset + flag;`,
		'\t}',
		`\tlet total = workgroupUniformLoad(&${stem}Shared.total);`,
		`\treturn ${resultType}(offset, total);`,
		'}',
	].join('\n')
	const directSource = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\ttotal: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tcounts: array<u32, ${workgroup >> 2}>,`,
		'\ttotal: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		'\tlet ballot = subgroupBallot(keep);',
		...ballotCountLines,
		'\tif (numSg == 1u) {',
		`\t\treturn ${resultType}(sgRank, sgCount);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.counts[sgId] = sgCount;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineScanLines,
		`\tlet total = workgroupUniformLoad(&${stem}Shared.total);`,
		`\tlet offset = ${stem}Shared.counts[sgId] + sgRank;`,
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(offset, total);`,
		'}',
	].join('\n')
	const remappedSource = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\ttotal: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tflags: array<u32, ${workgroup}>,`,
		`\tcounts: array<u32, ${workgroup >> 2}>,`,
		'\ttotal: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.flags[local] = select(0u, 1u, keep);`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgKeep = ${stem}Shared.flags[lin] != 0u;`,
		'\tlet ballot = subgroupBallot(sgKeep);',
		...ballotCountLines,
		'\tif (numSg == 1u) {',
		`\t\t${stem}Shared.flags[lin] = sgRank;`,
		'\t\tif (sgLane == 0u) {',
		`\t\t\t${stem}Shared.total = sgCount;`,
		'\t\t}',
		`\t\tlet total = workgroupUniformLoad(&${stem}Shared.total);`,
		`\t\tlet offset = ${stem}Shared.flags[local];`,
		'\t\tworkgroupBarrier();',
		`\t\treturn ${resultType}(offset, total);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.counts[sgId] = sgCount;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineScanLines,
		`\tlet total = workgroupUniformLoad(&${stem}Shared.total);`,
		`\t${stem}Shared.flags[lin] = ${stem}Shared.counts[sgId] + sgRank;`,
		'\tworkgroupBarrier();',
		`\tlet offset = ${stem}Shared.flags[local];`,
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(offset, total);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup stable-partition fragment returning each lane's output offset and workgroup-wide pivot.
 *
 * @remarks
 * Declares `struct {Stem}Result { offset: u32, pivot: u32 }`, one workgroup scratch variable
 * `{stem}Shared`, and `fn {stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> {Stem}Result`.
 * Every lane receives the same workgroup-wide `pivot` count of kept lanes (`sgCount` when
 * `num_subgroups == 1` on the 1D ballot path, `workgroupUniformLoad` otherwise), and `offset` maps
 * `keep == true` lanes stably into `0 .. pivot - 1` and `keep == false` lanes stably into
 * `pivot .. workgroup - 1`. Because WGSL static uniformity analysis taints a returned `struct`
 * carrying per-lane `offset`, callers branching before a barrier must reload `pivot` through
 * `workgroupUniformLoad`, or pair with `WGSL_JOIN` or `createWGSLBroadcast`. Attaches both a 1D
 * `linear: true` direct `subgroupBallot` variant (`0` barriers when `num_subgroups == 1`) and a
 * 2D-safe remapped `subgroupBallot` variant requiring `subgroup_id`, clamping every ballot mask to
 * `activeSg = min(dispatch.subgroup_size, workgroup)` across `subgroup_size <= 32` and `vec4u`
 * paths. Thrown with code `ARGUMENT` for malformed options or an invalid `name`.
 *
 * @param input - The partition's workgroup count and optional name
 * @returns The frozen stable-partition fragment
 *
 * @example
 * ```ts
 * createWGSLPartition({ workgroup: 256 }).name // 'partition256'
 * ```
 */
export function createWGSLPartition(input: WGSLPartitionInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
		} satisfies OptionFieldsFor<WGSLPartitionInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLPartition')
				return new WGSLError(`The partition options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A partition fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup } = resolved
	const stem = name ?? `partition${workgroup}`
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const ballotCountLines = [
		'\tvar sgCount = 0u;',
		'\tvar sgRank = 0u;',
		'\tif (sgSize <= 32u) {',
		'\t\tlet activeMask = 0xffffffffu >> ((32u - activeSg) & 31u);',
		'\t\tlet lowerMask = (1u << sgLane) - 1u;',
		'\t\tlet masked = ballot.x & activeMask;',
		'\t\tsgCount = countOneBits(masked);',
		'\t\tsgRank = countOneBits(masked & lowerMask);',
		'\t} else {',
		'\t\tlet a0 = select(0u, 0xffffffffu >> ((32u - min(activeSg, 32u)) & 31u), activeSg > 0u);',
		'\t\tlet a1 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 32u, 32u)) & 31u), activeSg > 32u);',
		'\t\tlet a2 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 64u, 32u)) & 31u), activeSg > 64u);',
		'\t\tlet a3 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 96u, 32u)) & 31u), activeSg > 96u);',
		'\t\tlet l0 = select(0u, 0xffffffffu >> ((32u - min(sgLane, 32u)) & 31u), sgLane > 0u);',
		'\t\tlet l1 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 32u, 32u)) & 31u), sgLane > 32u);',
		'\t\tlet l2 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 64u, 32u)) & 31u), sgLane > 64u);',
		'\t\tlet l3 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 96u, 32u)) & 31u), sgLane > 96u);',
		'\t\tlet masked = ballot & vec4u(a0, a1, a2, a3);',
		'\t\tlet cVec = countOneBits(masked);',
		'\t\tsgCount = cVec.x + cVec.y + cVec.z + cVec.w;',
		'\t\tlet rVec = countOneBits(masked & vec4u(l0, l1, l2, l3));',
		'\t\tsgRank = rVec.x + rVec.y + rVec.z + rVec.w;',
		'\t}',
	]
	const spineScanLines = [
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tlet sgVal = select(0u, ${stem}Shared.counts[select(0u, sgLane, isLive)], isLive);`,
		'\t\tlet sgBase = subgroupExclusiveAdd(sgVal);',
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.counts[sgLane] = sgBase;`,
		'\t\t}',
		'\t\tif (sgId == 0u && sgLane == numSg - 1u) {',
		`\t\t\t${stem}Shared.pivot = sgBase + sgVal;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		'\t\t\tvar carry = 0u;',
		'\t\t\tfor (var i = 0u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared.counts[i];`,
		`\t\t\t\t${stem}Shared.counts[i] = carry;`,
		'\t\t\t\tcarry += current;',
		'\t\t\t}',
		`\t\t\t${stem}Shared.pivot = carry;`,
		'\t\t}',
		'\t}',
	]
	const source = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\tpivot: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tcounts: array<u32, ${workgroup}>,`,
		'\tpivot: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet flag = select(0u, 1u, keep);',
		`\t${stem}Shared.counts[local] = select(flag, 0u, local == ${workgroup - 1}u);`,
		'\tworkgroupBarrier();',
		`\tfor (var span = 1u; span < ${workgroup >> 1}u; span = span << 1u) {`,
		'\t\tlet stride = span << 1u;',
		`\t\tif (local < ${workgroup - 1}u && ((local + 1u) & (stride - 1u)) == 0u) {`,
		`\t\t\t${stem}Shared.counts[local] = ${stem}Shared.counts[local - span] + ${stem}Shared.counts[local];`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tfor (var span = ${workgroup >> 1}u; span > 0u; span = span >> 1u) {`,
		'\t\tlet stride = span << 1u;',
		'\t\tif (((local + 1u) & (stride - 1u)) == 0u) {',
		`\t\t\tlet prior = ${stem}Shared.counts[local - span];`,
		`\t\t\tlet carried = ${stem}Shared.counts[local];`,
		`\t\t\t${stem}Shared.counts[local - span] = carried;`,
		`\t\t\t${stem}Shared.counts[local] = carried + prior;`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		`\tlet rank = ${stem}Shared.counts[local];`,
		`\tif (local == ${workgroup - 1}u) {`,
		`\t\t${stem}Shared.pivot = rank + flag;`,
		'\t}',
		`\tlet pivot = workgroupUniformLoad(&${stem}Shared.pivot);`,
		'\tlet offset = select(pivot + (local - rank), rank, keep);',
		`\treturn ${resultType}(offset, pivot);`,
		'}',
	].join('\n')
	const directSource = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\tpivot: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tcounts: array<u32, ${workgroup >> 2}>,`,
		'\tpivot: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		'\tlet ballot = subgroupBallot(keep);',
		...ballotCountLines,
		'\tif (numSg == 1u) {',
		'\t\tlet offset = select(sgCount + (local - sgRank), sgRank, keep);',
		`\t\treturn ${resultType}(offset, sgCount);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.counts[sgId] = sgCount;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineScanLines,
		`\tlet pivot = workgroupUniformLoad(&${stem}Shared.pivot);`,
		`\tlet rank = ${stem}Shared.counts[sgId] + sgRank;`,
		'\tlet offset = select(pivot + (local - rank), rank, keep);',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(offset, pivot);`,
		'}',
	].join('\n')
	const remappedSource = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\tpivot: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tflags: array<u32, ${workgroup}>,`,
		`\tcounts: array<u32, ${workgroup >> 2}>,`,
		'\tpivot: u32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, keep: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.flags[local] = select(0u, 1u, keep);`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgKeep = ${stem}Shared.flags[lin] != 0u;`,
		'\tlet ballot = subgroupBallot(sgKeep);',
		...ballotCountLines,
		'\tif (numSg == 1u) {',
		`\t\t${stem}Shared.flags[lin] = sgRank;`,
		'\t\tif (sgLane == 0u) {',
		`\t\t\t${stem}Shared.pivot = sgCount;`,
		'\t\t}',
		`\t\tlet pivot = workgroupUniformLoad(&${stem}Shared.pivot);`,
		`\t\tlet rank = ${stem}Shared.flags[local];`,
		'\t\tlet offset = select(pivot + (local - rank), rank, keep);',
		'\t\tworkgroupBarrier();',
		`\t\treturn ${resultType}(offset, pivot);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.counts[sgId] = sgCount;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineScanLines,
		`\tlet pivot = workgroupUniformLoad(&${stem}Shared.pivot);`,
		`\t${stem}Shared.flags[lin] = ${stem}Shared.counts[sgId] + sgRank;`,
		'\tworkgroupBarrier();',
		`\tlet rank = ${stem}Shared.flags[local];`,
		'\tlet offset = select(pivot + (local - rank), rank, keep);',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(offset, pivot);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup atomic histogram fragment with strided clear, weighted tally, bounds-checked read, and single-call convenience collective.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<atomic<u32>, {bins}>` and four functions:
 * `clear{Stem}(invocation)`, `record{Stem}(bin, weight)`, `read{Stem}(bin)`, and
 * `{stem}(invocation, dispatch, bin, valid)`. Supports `bins` independent of `workgroup`, including
 * `bins > workgroup`, and uses direct `atomicAdd` without subgroup coalescing. The single-call
 * `{stem}` function returns bin `local` for `local < bins` (`0u` for `local >= bins`), so when
 * `bins > workgroup`, bins `workgroup .. bins - 1` are read through `clear{Stem}`, `record{Stem}`,
 * and `read{Stem}`. Thrown with code `ARGUMENT` for malformed options or an invalid `name`.
 *
 * @param input - The histogram's workgroup count, bin count, and optional name
 * @returns The frozen histogram fragment
 *
 * @example
 * ```ts
 * createWGSLHistogram({ workgroup: 64, bins: 256 }).name // 'histogram256W64'
 * ```
 */
export function createWGSLHistogram(input: WGSLHistogramInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			bins: requiredOption(literalOf(WGSL_HISTOGRAM_SIZES)),
		} satisfies OptionFieldsFor<WGSLHistogramInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLHistogram')
				return new WGSLError(`The histogram options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A histogram fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, bins } = resolved
	const stem = name ?? `histogram${bins}W${workgroup}`
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const source = [
		`var<workgroup> ${stem}Shared: array<atomic<u32>, ${bins}>;`,
		'',
		`fn clear${pascal}(invocation: Invocation) {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tfor (var b = local; b < ${bins}u; b += ${workgroup}u) {`,
		`\t\tatomicStore(&${stem}Shared[b], 0u);`,
		'\t}',
		'\tworkgroupBarrier();',
		'}',
		'',
		`fn record${pascal}(bin: u32, weight: u32) {`,
		`\tif (bin < ${bins}u && weight != 0u) {`,
		`\t\tatomicAdd(&${stem}Shared[bin], weight);`,
		'\t}',
		'}',
		'',
		`fn read${pascal}(bin: u32) -> u32 {`,
		`\treturn select(0u, atomicLoad(&${stem}Shared[min(bin, ${bins - 1}u)]), bin < ${bins}u);`,
		'}',
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, bin: u32, valid: bool) -> u32 {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tclear${pascal}(invocation);`,
		`\tif (valid && bin < ${bins}u) {`,
		`\t\tatomicAdd(&${stem}Shared[bin], 1u);`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet total = select(0u, atomicLoad(&${stem}Shared[min(local, ${bins - 1}u)]), local < ${bins}u);`,
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n')
	return createWGSLFragment({ name: stem, source, workgroup })
}

/**
 * Creates a frozen workgroup segmented prefix scan fragment for any reduction operation.
 *
 * @remarks
 * Declares one workgroup scratch variable `{stem}Shared` and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}, head: bool) -> {element}`.
 * Lane `0` always starts a segment (`local == 0u || head`). When `exclusive` is `true`, every
 * segment head returns its finite identity from `WGSL_REDUCE_IDENTITIES` (finite `±FLT_MAX`,
 * `±3.4028234663852886e38`, for `f32` `max` and `min`), while internal neutral carry slots use
 * runtime `±Infinity` across reductions so all-`±Infinity` segments remain exact. When padding
 * inactive `f32` lanes with a `NaN` or `±Infinity` sentinel, mask the bit pattern with a runtime
 * input such as `bitcast<f32>(0x7fc00000u | (invocation.local_invocation_index & 0u))`
 * (`0xff800000u` for `-Infinity`, `0x7f800000u` for `+Infinity`), because Tint rejects
 * const-expression `NaN` and `Infinity` bitcasts. For associative exact operations (`u32` and `i32`
 * on all operations, `f32` on `max`/`min`), attaches both a 1D `linear: true` direct subgroup
 * variant and a 2D-safe remapped subgroup variant requiring `subgroup_id`; for floating-point `sum`
 * and `mul`, attaches those variants only when `reordered: true`. Thrown with code `ARGUMENT` for
 * malformed options, an invalid `name`, or bitwise operations (`and`, `or`, `xor`) paired with
 * `'f32'`.
 *
 * @param input - The segmented scan's workgroup count, element type, and optional operation, exclusivity, reordering, and name
 * @returns The frozen segmented scan fragment
 *
 * @example
 * ```ts
 * createWGSLSegmentedScan({ workgroup: 256, element: 'f32', exclusive: true }).name // 'segmentedScanExclusiveF32256'
 * ```
 */
export function createWGSLSegmentedScan(input: WGSLSegmentedScanInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			operation: defaultOption(literalOf(WGSL_REDUCE_OPERATIONS), 'sum'),
			element: requiredOption(literalOf(WGSL_SCALARS)),
			exclusive: defaultOption(isBoolean, false),
			reordered: defaultOption(isBoolean, false),
		} satisfies OptionFieldsFor<WGSLSegmentedScanInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLSegmentedScan')
				return new WGSLError(`The segmented scan options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A segmented scan fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (
					element === 'f32' &&
					(operation === 'and' || operation === 'or' || operation === 'xor')
				) {
					throw new WGSLError(
						`Bitwise segmented scan operation ${preview(operation)} requires 'u32' or 'i32', never 'f32'.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, operation, element, exclusive, reordered } = resolved
	const exclusiveTag = exclusive ? 'Exclusive' : 'Inclusive'
	const operationTag =
		operation === 'sum' ? '' : operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem = name ?? `segmentedScan${exclusiveTag}${operationTag}${elementTag}${workgroup}`
	const scratchType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Scratch`
	const identity =
		element === 'f32'
			? operation === 'and' || operation === 'or' || operation === 'xor'
				? ''
				: WGSL_REDUCE_IDENTITIES[operation].f32
			: WGSL_REDUCE_IDENTITIES[operation][element]
	const floatExtremum = element === 'f32' && (operation === 'max' || operation === 'min')
	const carryIdentity = floatExtremum
		? operation === 'max'
			? 'bitcast<f32>(0xff800000u | (local & 0u))'
			: 'bitcast<f32>(0x7f800000u | (local & 0u))'
		: identity
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'mul'
				? ['', ' * ', '']
				: operation === 'max'
					? ['max(', ', ', ')']
					: operation === 'min'
						? ['min(', ', ', ')']
						: operation === 'and'
							? ['', ' & ', '']
							: operation === 'or'
								? ['', ' | ', '']
								: ['', ' ^ ', '']
	const baseLoopWriteLines = exclusive
		? [
				'\t\tworkgroupBarrier();',
				`\t\t${stem}Shared.values[local] = val;`,
				`\t\t${stem}Shared.heads[local] = flag;`,
				'\t\tworkgroupBarrier();',
			]
		: [
				`\t\tif (span < ${workgroup >> 1}u) {`,
				'\t\t\tworkgroupBarrier();',
				`\t\t\t${stem}Shared.values[local] = val;`,
				`\t\t\t${stem}Shared.heads[local] = flag;`,
				'\t\t\tworkgroupBarrier();',
				'\t\t}',
			]
	const baseTailLines = exclusive
		? [
				`\tlet prev = select(${carryIdentity}, ${stem}Shared.values[select(0u, local - 1u, local > 0u)], !segHead);`,
				`\tlet result = select(prev, ${identity}, segHead);`,
				'\tworkgroupBarrier();',
				'\treturn result;',
			]
		: ['\tworkgroupBarrier();', '\treturn val;']
	const source = [
		`struct ${scratchType} {`,
		`\tvalues: array<${element}, ${workgroup}>,`,
		`\theads: array<u32, ${workgroup}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		'\tvar val = value;',
		'\tvar flag = select(0u, 1u, segHead);',
		`\t${stem}Shared.values[local] = val;`,
		`\t${stem}Shared.heads[local] = flag;`,
		'\tworkgroupBarrier();',
		`\tfor (var span = 1u; span < ${workgroup}u; span = span << 1u) {`,
		'\t\tif (local >= span && flag == 0u) {',
		`\t\t\tlet left = ${stem}Shared.values[local - span];`,
		`\t\t\tlet leftFlag = ${stem}Shared.heads[local - span];`,
		`\t\t\tval = ${opPrefix}left${opInfix}val${opSuffix};`,
		'\t\t\tflag = leftFlag;',
		'\t\t}',
		...baseLoopWriteLines,
		'\t}',
		...baseTailLines,
		'}',
	].join('\n')
	const attachSubgroup =
		reordered || element !== 'f32' || operation === 'max' || operation === 'min'
	if (!attachSubgroup) {
		return createWGSLFragment({ name: stem, source, workgroup })
	}
	const intraScanLines = [
		'\tvar sgVal = sgInput;',
		'\tvar sgFlag = select(0u, 1u, sgSegHead);',
		'\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		'\t\tlet upVal = subgroupShuffleUp(sgVal, delta);',
		'\t\tlet upFlag = subgroupShuffleUp(sgFlag, delta);',
		'\t\tif (sgLane >= delta && sgFlag == 0u) {',
		`\t\t\tsgVal = ${opPrefix}upVal${opInfix}sgVal${opSuffix};`,
		'\t\t\tsgFlag = upFlag;',
		'\t\t}',
		'\t}',
	]
	const spineLines = [
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tvar spVal = select(${carryIdentity}, ${stem}Shared.totals[select(0u, sgLane, isLive)], isLive);`,
		`\t\tvar spFlag = select(1u, ${stem}Shared.flags[select(0u, sgLane, isLive)], isLive);`,
		'\t\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		'\t\t\tlet upVal = subgroupShuffleUp(spVal, delta);',
		'\t\t\tlet upFlag = subgroupShuffleUp(spFlag, delta);',
		'\t\t\tif (sgLane >= delta && spFlag == 0u) {',
		`\t\t\t\tspVal = ${opPrefix}upVal${opInfix}spVal${opSuffix};`,
		'\t\t\t\tspFlag = upFlag;',
		'\t\t\t}',
		'\t\t}',
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.totals[sgLane] = spVal;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar carry = ${stem}Shared.totals[0u];`,
		'\t\t\tfor (var i = 1u; i < numSg; i += 1u) {',
		`\t\t\t\tlet current = ${stem}Shared.totals[i];`,
		`\t\t\t\tlet hasHead = ${stem}Shared.flags[i] != 0u;`,
		`\t\t\t\tcarry = select(${opPrefix}carry${opInfix}current${opSuffix}, current, hasHead);`,
		`\t\t\t\t${stem}Shared.totals[i] = carry;`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
	]
	const directSingleLines = exclusive
		? [
				'\t\tlet prevInSg = subgroupShuffleUp(sgVal, 1u);',
				`\t\treturn select(prevInSg, ${identity}, segHead);`,
			]
		: ['\t\treturn sgVal;']
	const directTailLines = exclusive
		? [
				'\tlet prevInSg = subgroupShuffleUp(incl, 1u);',
				`\tlet prevFromSpine = select(${carryIdentity}, ${stem}Shared.totals[select(0u, sgId - 1u, sgId > 0u)], sgId > 0u);`,
				'\tlet prev = select(prevFromSpine, prevInSg, sgLane > 0u);',
				`\tlet result = select(prev, ${identity}, segHead);`,
				'\tworkgroupBarrier();',
				'\treturn result;',
			]
		: ['\tworkgroupBarrier();', '\treturn incl;']
	const directSource = [
		`struct ${scratchType} {`,
		`\ttotals: array<${element}, ${workgroup >> 2}>,`,
		`\tflags: array<u32, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		'\tlet sgInput = value;',
		'\tlet sgSegHead = segHead;',
		...intraScanLines,
		'\tif (numSg == 1u) {',
		...directSingleLines,
		'\t}',
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared.totals[sgId] = sgVal;`,
		`\t\t${stem}Shared.flags[sgId] = sgFlag;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineLines,
		'\tworkgroupBarrier();',
		'\tvar incl = sgVal;',
		'\tif (sgId > 0u && sgFlag == 0u) {',
		`\t\tlet prefix = ${stem}Shared.totals[sgId - 1u];`,
		`\t\tincl = ${opPrefix}prefix${opInfix}sgVal${opSuffix};`,
		'\t}',
		...directTailLines,
		'}',
	].join('\n')
	const remappedSingleLines = exclusive
		? [
				'\t\tlet prevInSg = subgroupShuffleUp(sgVal, 1u);',
				`\t\t${stem}Shared.values[lin] = select(prevInSg, ${identity}, sgSegHead);`,
				'\t\tworkgroupBarrier();',
				`\t\tlet result = ${stem}Shared.values[local];`,
				'\t\tworkgroupBarrier();',
				'\t\treturn result;',
			]
		: [
				`\t\t${stem}Shared.values[lin] = sgVal;`,
				'\t\tworkgroupBarrier();',
				`\t\tlet result = ${stem}Shared.values[local];`,
				'\t\tworkgroupBarrier();',
				'\t\treturn result;',
			]
	const remappedTailLines = exclusive
		? [
				'\tlet prevInSg = subgroupShuffleUp(incl, 1u);',
				`\tlet prevFromSpine = select(${carryIdentity}, ${stem}Shared.totals[select(0u, sgId - 1u, sgId > 0u)], sgId > 0u);`,
				'\tlet prev = select(prevFromSpine, prevInSg, sgLane > 0u);',
				`\tlet exclLin = select(prev, ${identity}, sgSegHead);`,
				`\t${stem}Shared.values[lin] = exclLin;`,
				'\tworkgroupBarrier();',
				`\tlet result = ${stem}Shared.values[local];`,
				'\tworkgroupBarrier();',
				'\treturn result;',
			]
		: [
				`\t${stem}Shared.values[lin] = incl;`,
				'\tworkgroupBarrier();',
				`\tlet result = ${stem}Shared.values[local];`,
				'\tworkgroupBarrier();',
				'\treturn result;',
			]
	const remappedSource = [
		`struct ${scratchType} {`,
		`\tvalues: array<${element}, ${workgroup}>,`,
		`\theads: array<u32, ${workgroup}>,`,
		`\ttotals: array<${element}, ${workgroup >> 2}>,`,
		`\tflags: array<u32, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.values[local] = value;`,
		`\t${stem}Shared.heads[local] = select(0u, 1u, segHead);`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgInput = ${stem}Shared.values[lin];`,
		`\tlet sgSegHead = ${stem}Shared.heads[lin] != 0u;`,
		...intraScanLines,
		'\tif (numSg == 1u) {',
		...remappedSingleLines,
		'\t}',
		'\tif (sgLane == activeSg - 1u) {',
		`\t\t${stem}Shared.totals[sgId] = sgVal;`,
		`\t\t${stem}Shared.flags[sgId] = sgFlag;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineLines,
		'\tworkgroupBarrier();',
		'\tvar incl = sgVal;',
		'\tif (sgId > 0u && sgFlag == 0u) {',
		`\t\tlet prefix = ${stem}Shared.totals[sgId - 1u];`,
		`\t\tincl = ${opPrefix}prefix${opInfix}sgVal${opSuffix};`,
		'\t}',
		...remappedTailLines,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup segmented reduction fragment delivering each segment's total at its head lane.
 *
 * @remarks
 * Declares `struct {Stem}Result { value: {element}, valid: bool }`, one workgroup scratch variable
 * `{stem}Shared`, and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}, head: bool) -> {Stem}Result`.
 * Lane `0` always starts a segment (`local == 0u || head`). Every segment head receives its full
 * segment reduction with `valid: true`, and non-head lanes receive their own input with
 * `valid: false`, using `0` synthetic identity constants so `±Infinity`, `-0.0`, `vec2f`, and
 * `vec4f` remain exact. When padding inactive `f32` lanes with a `NaN` or `±Infinity` sentinel,
 * mask the bit pattern with a runtime input such as
 * `bitcast<f32>(0x7fc00000u | (invocation.local_invocation_index & 0u))` (`0xff800000u` for
 * `-Infinity`, `0x7f800000u` for `+Infinity`), because Tint rejects const-expression `NaN` and
 * `Infinity` bitcasts. For associative exact operations (`u32` and `i32` on all operations,
 * floating-point elements on `max`/`min`), attaches both a 1D `linear: true` direct subgroup
 * variant and a 2D-safe remapped subgroup variant requiring `subgroup_id`; for floating-point `sum`
 * and `mul`, attaches those variants only when `reordered: true`. Thrown with code `ARGUMENT` for
 * malformed options, an invalid `name`, or bitwise operations (`and`, `or`, `xor`) paired with
 * floating-point elements (`f32`, `vec2f`, `vec4f`).
 *
 * @param input - The segmented reduction's workgroup count, operation, element type, and optional reordering and name
 * @returns The frozen segmented reduction fragment
 *
 * @example
 * ```ts
 * createWGSLSegmentedReduce({ workgroup: 256, operation: 'sum', element: 'f32' }).name // 'segmentedReduceSumF32256'
 * ```
 */
export function createWGSLSegmentedReduce(input: WGSLSegmentedReduceInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			operation: requiredOption(literalOf(WGSL_REDUCE_OPERATIONS)),
			element: requiredOption(literalOf(WGSL_REDUCE_ELEMENTS)),
			reordered: defaultOption(isBoolean, false),
		} satisfies OptionFieldsFor<WGSLSegmentedReduceInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLSegmentedReduce')
				return new WGSLError(`The segmented reduction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A segmented reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (
					(operation === 'and' || operation === 'or' || operation === 'xor') &&
					(element === 'f32' || element === 'vec2f' || element === 'vec4f')
				) {
					throw new WGSLError(
						`Bitwise segmented reduction operation ${preview(operation)} requires 'u32' or 'i32', never ${preview(element)}.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, operation, element, reordered } = resolved
	const operationTag = operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem = name ?? `segmentedReduce${operationTag}${elementTag}${workgroup}`
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'mul'
				? ['', ' * ', '']
				: operation === 'max'
					? ['max(', ', ', ')']
					: operation === 'min'
						? ['min(', ', ', ')']
						: operation === 'and'
							? ['', ' & ', '']
							: operation === 'or'
								? ['', ' | ', '']
								: ['', ' ^ ', '']
	const source = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tvalid: bool,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tvalues: array<${element}, ${workgroup}>,`,
		`\theads: array<u32, ${workgroup}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		`\t${stem}Shared.values[local] = value;`,
		`\t${stem}Shared.heads[local] = select(0u, 1u, segHead);`,
		'\tworkgroupBarrier();',
		'\tvar val = value;',
		`\tvar closed = select(${stem}Shared.heads[min(local + 1u, ${workgroup - 1}u)], 1u, local == ${workgroup - 1}u);`,
		'\tworkgroupBarrier();',
		`\t${stem}Shared.heads[local] = closed;`,
		'\tworkgroupBarrier();',
		`\tfor (var span = 1u; span < ${workgroup}u; span = span << 1u) {`,
		`\t\tif (local + span < ${workgroup}u && closed == 0u) {`,
		`\t\t\tlet right = ${stem}Shared.values[local + span];`,
		`\t\t\tlet rightClosed = ${stem}Shared.heads[local + span];`,
		`\t\t\tval = ${opPrefix}val${opInfix}right${opSuffix};`,
		'\t\t\tclosed = rightClosed;',
		'\t\t}',
		`\t\tif (span < ${workgroup >> 1}u) {`,
		'\t\t\tworkgroupBarrier();',
		`\t\t\t${stem}Shared.values[local] = val;`,
		`\t\t\t${stem}Shared.heads[local] = closed;`,
		'\t\t\tworkgroupBarrier();',
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(select(value, val, segHead), segHead);`,
		'}',
	].join('\n')
	const isFloat = element === 'f32' || element === 'vec2f' || element === 'vec4f'
	const attachSubgroup = reordered || !isFloat || operation === 'max' || operation === 'min'
	if (!attachSubgroup) {
		return createWGSLFragment({ name: stem, source, workgroup })
	}
	const intraReduceLines = [
		'\tlet nextHeadInSg = subgroupShuffleDown(headBit, 1u);',
		'\tvar sgVal = sgInput;',
		'\tvar sgClosed = select(0u, nextHeadInSg, sgLane < activeSg - 1u);',
		'\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		'\t\tlet downVal = subgroupShuffleDown(sgVal, delta);',
		'\t\tlet downClosed = subgroupShuffleDown(sgClosed, delta);',
		'\t\tif (sgLane + delta < activeSg && sgClosed == 0u) {',
		`\t\t\tsgVal = ${opPrefix}sgVal${opInfix}downVal${opSuffix};`,
		'\t\t\tsgClosed = downClosed;',
		'\t\t}',
		'\t}',
	]
	const spineLines = [
		'\tif (numSg <= sgSize) {',
		'\t\tlet isLive = sgId == 0u && sgLane < numSg;',
		`\t\tvar spVal = ${stem}Shared.totals[select(0u, sgLane, isLive)];`,
		`\t\tlet spFlags = ${stem}Shared.flags[select(0u, sgLane, isLive)];`,
		`\t\tlet nextFlags = ${stem}Shared.flags[select(0u, min(sgLane + 1u, numSg - 1u), isLive)];`,
		'\t\tvar spEnd = select(',
		'\t\t\t1u,',
		'\t\t\tselect(0u, 1u, (spFlags & 1u) != 0u || sgLane == numSg - 1u || (nextFlags & 2u) != 0u),',
		'\t\t\tisLive,',
		'\t\t);',
		'\t\tfor (var delta = 1u; delta < activeSg; delta = delta << 1u) {',
		'\t\t\tlet downVal = subgroupShuffleDown(spVal, delta);',
		'\t\t\tlet downEnd = subgroupShuffleDown(spEnd, delta);',
		'\t\t\tif (sgLane + delta < numSg && spEnd == 0u) {',
		`\t\t\t\tspVal = ${opPrefix}spVal${opInfix}downVal${opSuffix};`,
		'\t\t\t\tspEnd = downEnd;',
		'\t\t\t}',
		'\t\t}',
		'\t\tif (isLive) {',
		`\t\t\t${stem}Shared.totals[sgLane] = spVal;`,
		'\t\t}',
		'\t} else {',
		'\t\tif (local == 0u) {',
		`\t\t\tvar carry = ${stem}Shared.totals[numSg - 1u];`,
		'\t\t\tfor (var k = 1u; k < numSg; k += 1u) {',
		'\t\t\t\tlet i = (numSg - 1u) - k;',
		`\t\t\t\tlet curVal = ${stem}Shared.totals[i];`,
		`\t\t\t\tlet curClosed = (${stem}Shared.flags[i] & 1u) != 0u || (${stem}Shared.flags[i + 1u] & 2u) != 0u;`,
		`\t\t\t\tcarry = select(${opPrefix}curVal${opInfix}carry${opSuffix}, curVal, curClosed);`,
		`\t\t\t\t${stem}Shared.totals[i] = carry;`,
		'\t\t\t}',
		'\t\t}',
		'\t}',
	]
	const directSource = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tvalid: bool,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\ttotals: array<${element}, ${workgroup >> 2}>,`,
		`\tflags: array<u32, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		'\tlet sgInput = value;',
		'\tlet headBit = select(0u, 1u, segHead);',
		...intraReduceLines,
		'\tif (numSg == 1u) {',
		`\t\treturn ${resultType}(select(value, sgVal, segHead), segHead);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.totals[sgId] = sgVal;`,
		`\t\t${stem}Shared.flags[sgId] = (headBit << 1u) | sgClosed;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineLines,
		'\tworkgroupBarrier();',
		'\tvar outVal = sgVal;',
		'\tif (sgClosed == 0u && sgId + 1u < numSg) {',
		`\t\tif ((${stem}Shared.flags[sgId + 1u] & 2u) == 0u) {`,
		`\t\t\tlet suffix = ${stem}Shared.totals[sgId + 1u];`,
		`\t\t\toutVal = ${opPrefix}sgVal${opInfix}suffix${opSuffix};`,
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(select(value, outVal, segHead), segHead);`,
		'}',
	].join('\n')
	const remappedSource = [
		`struct ${resultType} {`,
		`\tvalue: ${element},`,
		'\tvalid: bool,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tvalues: array<${element}, ${workgroup}>,`,
		`\theads: array<u32, ${workgroup}>,`,
		`\ttotals: array<${element}, ${workgroup >> 2}>,`,
		`\tflags: array<u32, ${workgroup >> 2}>,`,
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, head: bool) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet segHead = local == 0u || head;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		`\t${stem}Shared.values[local] = value;`,
		`\t${stem}Shared.heads[local] = select(0u, 1u, segHead);`,
		'\tworkgroupBarrier();',
		'\tlet lin = sgId * sgSize + sgLane;',
		`\tlet sgInput = ${stem}Shared.values[lin];`,
		`\tlet headBit = ${stem}Shared.heads[lin];`,
		...intraReduceLines,
		'\tif (numSg == 1u) {',
		`\t\t${stem}Shared.values[lin] = sgVal;`,
		'\t\tworkgroupBarrier();',
		`\t\tlet total = ${stem}Shared.values[local];`,
		'\t\tworkgroupBarrier();',
		`\t\treturn ${resultType}(select(value, total, segHead), segHead);`,
		'\t}',
		'\tif (sgLane == 0u) {',
		`\t\t${stem}Shared.totals[sgId] = sgVal;`,
		`\t\t${stem}Shared.flags[sgId] = (headBit << 1u) | sgClosed;`,
		'\t}',
		'\tworkgroupBarrier();',
		...spineLines,
		'\tworkgroupBarrier();',
		'\tvar outVal = sgVal;',
		'\tif (sgClosed == 0u && sgId + 1u < numSg) {',
		`\t\tif ((${stem}Shared.flags[sgId + 1u] & 2u) == 0u) {`,
		`\t\t\tlet suffix = ${stem}Shared.totals[sgId + 1u];`,
		`\t\t\toutVal = ${opPrefix}sgVal${opInfix}suffix${opSuffix};`,
		'\t\t}',
		'\t}',
		`\t${stem}Shared.values[lin] = outVal;`,
		'\tworkgroupBarrier();',
		`\tlet total = ${stem}Shared.values[local];`,
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(select(value, total, segHead), segHead);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: directSource,
			},
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				source: remappedSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup 4-bit radix-rank fragment returning each lane's sorted offset, in-digit rank, and per-digit count.
 *
 * @remarks
 * Declares `struct {Stem}Result { offset: u32, rank: u32, count: u32 }`, one workgroup scratch
 * variable `{stem}Shared`, and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, digit: u32) -> {Stem}Result`. Masks
 * `digit` with `& 15u`; `offset` and `rank` belong to the lane's own masked digit, while `count`
 * holds the workgroup's total count for digit `local & 15u` (giving lanes `0..15` the 16-bin
 * histogram directly). The 2D-safe base runs a deterministic `16`-lane tile scan (`4` barriers, `0`
 * atomics); the `linear: true` `subgroups` + `subgroup_id` variant uses 4-bit `subgroupBallot`
 * warp-level multi-split (WLMS) peer masks clamped to `activeSg = min(dispatch.subgroup_size, workgroup)`
 * across `subgroup_size <= 32` and `vec4u` paths. Thrown with code `ARGUMENT` for malformed options
 * or an invalid `name`.
 *
 * @param input - The radix rank's workgroup count and optional name
 * @returns The frozen 4-bit radix-rank fragment
 *
 * @example
 * ```ts
 * createWGSLRadixRank({ workgroup: 256 }).name // 'radixRank256'
 * ```
 */
export function createWGSLRadixRank(input: WGSLRadixRankInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
		} satisfies OptionFieldsFor<WGSLRadixRankInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLRadixRank')
				return new WGSLError(`The radix rank options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A radix rank fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup } = resolved
	const stem = name ?? `radixRank${workgroup}`
	const pascal = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}`
	const resultType = `${pascal}Result`
	const scratchType = `${pascal}Scratch`
	const tiles = workgroup >> 4
	const source = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\trank: u32,',
		'\tcount: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tdigits: array<u32, ${workgroup}>,`,
		`\ttiles: array<u32, ${tiles * 16}>,`,
		'\ttotals: array<u32, 16>,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, digit: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet d = digit & 15u;',
		'\tlet tile = local >> 4u;',
		'\tlet tileLane = local & 15u;',
		`\t${stem}Shared.digits[local] = d;`,
		'\tworkgroupBarrier();',
		'\tlet tileBase = tile << 4u;',
		'\tvar tileCount = 0u;',
		'\tvar inTileRank = 0u;',
		'\tfor (var k = 0u; k < 16u; k += 1u) {',
		`\t\tlet otherDigit = ${stem}Shared.digits[tileBase + k];`,
		'\t\ttileCount += select(0u, 1u, otherDigit == tileLane);',
		'\t\tinTileRank += select(0u, 1u, k < tileLane && otherDigit == d);',
		'\t}',
		`\t${stem}Shared.tiles[tile * 16u + tileLane] = tileCount;`,
		'\tworkgroupBarrier();',
		'\tif (local < 16u) {',
		'\t\tvar carry = 0u;',
		`\t\tfor (var t = 0u; t < ${tiles}u; t += 1u) {`,
		'\t\t\tlet idx = t * 16u + local;',
		`\t\t\tlet c = ${stem}Shared.tiles[idx];`,
		`\t\t\t${stem}Shared.tiles[idx] = carry;`,
		'\t\t\tcarry += c;',
		'\t\t}',
		`\t\t${stem}Shared.totals[local] = carry;`,
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet tilePrefix = ${stem}Shared.tiles[tile * 16u + d];`,
		`\tlet count = ${stem}Shared.totals[tileLane];`,
		'\tvar binBase = 0u;',
		'\tfor (var b = 0u; b < d; b += 1u) {',
		`\t\tbinBase += ${stem}Shared.totals[b];`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tlet rank = tilePrefix + inTileRank;',
		`\treturn ${resultType}(binBase + rank, rank, count);`,
		'}',
	].join('\n')
	const variantSource = [
		`struct ${resultType} {`,
		'\toffset: u32,',
		'\trank: u32,',
		'\tcount: u32,',
		'}',
		'',
		`struct ${scratchType} {`,
		`\tcounts: array<u32, ${(workgroup >> 2) * 16}>,`,
		'\ttotals: array<u32, 16>,',
		'\tbases: array<u32, 16>,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, digit: u32) -> ${resultType} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tlet sgId = invocation.subgroup_id;',
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		'\tlet sgSize = dispatch.subgroup_size;',
		'\tlet numSg = dispatch.num_subgroups;',
		`\tlet activeSg = min(sgSize, ${workgroup}u);`,
		'\tlet d = digit & 15u;',
		'\tlet b0 = subgroupBallot((d & 1u) != 0u);',
		'\tlet b1 = subgroupBallot((d & 2u) != 0u);',
		'\tlet b2 = subgroupBallot((d & 4u) != 0u);',
		'\tlet b3 = subgroupBallot((d & 8u) != 0u);',
		'\tvar sgPeerCount = 0u;',
		'\tvar sgPeerRank = 0u;',
		'\tif (sgSize <= 32u) {',
		'\t\tlet activeMask = 0xffffffffu >> ((32u - activeSg) & 31u);',
		'\t\tlet lowerMask = (1u << sgLane) - 1u;',
		'\t\tlet m0 = select(~b0.x, b0.x, (d & 1u) != 0u);',
		'\t\tlet m1 = select(~b1.x, b1.x, (d & 2u) != 0u);',
		'\t\tlet m2 = select(~b2.x, b2.x, (d & 4u) != 0u);',
		'\t\tlet m3 = select(~b3.x, b3.x, (d & 8u) != 0u);',
		'\t\tlet peers = m0 & m1 & m2 & m3 & activeMask;',
		'\t\tsgPeerCount = countOneBits(peers);',
		'\t\tsgPeerRank = countOneBits(peers & lowerMask);',
		'\t} else {',
		'\t\tlet a0 = select(0u, 0xffffffffu >> ((32u - min(activeSg, 32u)) & 31u), activeSg > 0u);',
		'\t\tlet a1 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 32u, 32u)) & 31u), activeSg > 32u);',
		'\t\tlet a2 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 64u, 32u)) & 31u), activeSg > 64u);',
		'\t\tlet a3 = select(0u, 0xffffffffu >> ((32u - min(activeSg - 96u, 32u)) & 31u), activeSg > 96u);',
		'\t\tlet l0 = select(0u, 0xffffffffu >> ((32u - min(sgLane, 32u)) & 31u), sgLane > 0u);',
		'\t\tlet l1 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 32u, 32u)) & 31u), sgLane > 32u);',
		'\t\tlet l2 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 64u, 32u)) & 31u), sgLane > 64u);',
		'\t\tlet l3 = select(0u, 0xffffffffu >> ((32u - min(sgLane - 96u, 32u)) & 31u), sgLane > 96u);',
		'\t\tlet m0 = select(~b0, b0, (d & 1u) != 0u);',
		'\t\tlet m1 = select(~b1, b1, (d & 2u) != 0u);',
		'\t\tlet m2 = select(~b2, b2, (d & 4u) != 0u);',
		'\t\tlet m3 = select(~b3, b3, (d & 8u) != 0u);',
		'\t\tlet peers = m0 & m1 & m2 & m3 & vec4u(a0, a1, a2, a3);',
		'\t\tlet cVec = countOneBits(peers);',
		'\t\tsgPeerCount = cVec.x + cVec.y + cVec.z + cVec.w;',
		'\t\tlet rVec = countOneBits(peers & vec4u(l0, l1, l2, l3));',
		'\t\tsgPeerRank = rVec.x + rVec.y + rVec.z + rVec.w;',
		'\t}',
		'\tlet totalSlots = numSg * 16u;',
		`\tfor (var slot = local; slot < totalSlots; slot += ${workgroup}u) {`,
		`\t\t${stem}Shared.counts[slot] = 0u;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (sgPeerRank == 0u) {',
		`\t\t${stem}Shared.counts[sgId * 16u + d] = sgPeerCount;`,
		'\t}',
		'\tworkgroupBarrier();',
		'\tvar binTotal = 0u;',
		'\tif (local < 16u) {',
		'\t\tfor (var s = 0u; s < numSg; s += 1u) {',
		'\t\t\tlet idx = s * 16u + local;',
		`\t\t\tlet c = ${stem}Shared.counts[idx];`,
		`\t\t\t${stem}Shared.counts[idx] = binTotal;`,
		'\t\t\tbinTotal += c;',
		'\t\t}',
		`\t\t${stem}Shared.totals[local] = binTotal;`,
		'\t}',
		'\tif (sgSize >= 16u) {',
		'\t\tlet binBaseScan = subgroupExclusiveAdd(select(0u, binTotal, local < 16u));',
		'\t\tif (local < 16u) {',
		`\t\t\t${stem}Shared.bases[local] = binBaseScan;`,
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\tlet rank = ${stem}Shared.counts[sgId * 16u + d] + sgPeerRank;`,
		`\tlet count = ${stem}Shared.totals[local & 15u];`,
		'\tvar binBase = 0u;',
		'\tif (sgSize >= 16u) {',
		`\t\tbinBase = ${stem}Shared.bases[d];`,
		'\t} else {',
		'\t\tfor (var b = 0u; b < d; b += 1u) {',
		`\t\t\tbinBase += ${stem}Shared.totals[b];`,
		'\t\t}',
		'\t}',
		'\tworkgroupBarrier();',
		`\treturn ${resultType}(binBase + rank, rank, count);`,
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [
			{
				extensions: ['subgroups'],
				languages: ['subgroup_id'],
				linear: true,
				source: variantSource,
			},
		],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup lane-gather permutation fragment.
 *
 * @remarks
 * Declares `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` and
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: {element}, index: u32) -> {element}`.
 * Clamps `index` with `min(index, workgroup - 1)`. Attaches a `linear: true` `subgroups` variant
 * returning `subgroupShuffle(value, min(index, workgroup - 1))` in `0` barriers when
 * `dispatch.subgroup_size >= workgroup` and falling back to a 2-barrier shared-memory gather
 * otherwise. Thrown with code `ARGUMENT` for malformed options or an invalid `name`.
 *
 * @param input - The permutation's workgroup count, element type, and optional name
 * @returns The frozen lane-gather fragment
 *
 * @example
 * ```ts
 * createWGSLPermute({ workgroup: 128, element: 'f32' }).name // 'permuteF32128'
 * ```
 */
export function createWGSLPermute(input: WGSLPermuteInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			element: requiredOption(literalOf(WGSL_REDUCE_ELEMENTS)),
		} satisfies OptionFieldsFor<WGSLPermuteInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLPermute')
				return new WGSLError(`The permute options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A permute fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
			},
		},
	)
	const { name, workgroup, element } = resolved
	const stem = name ?? `permute${element.toUpperCase()}${workgroup}`
	const source = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tlet result = ${stem}Shared[min(index, ${workgroup - 1}u)];`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	const variantSource = [
		`var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, index: u32) -> ${element} {`,
		`\tlet clamped = min(index, ${workgroup - 1}u);`,
		`\tif (dispatch.subgroup_size >= ${workgroup}u) {`,
		'\t\treturn subgroupShuffle(value, clamped);',
		'\t}',
		'\tlet local = invocation.local_invocation_index;',
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tlet result = ${stem}Shared[clamped];`,
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup or partitioned radix-2 discrete Fourier transform fragment linking `WGSL_COMPLEX`.
 *
 * @remarks
 * Composes `computeTwiddle` and `computeRadixButterfly` from `WGSL_COMPLEX`, declares at most one
 * `var<workgroup> {stem}Shared`, and exposes `fn {stem}(invocation: Invocation, dispatch: Dispatch,
 * value: vec2f) -> vec2f`. When `normalized` is `true` (default), both forward and inverse transforms
 * multiply outputs by `1 / sqrt(width)`; when `normalized` is `false`, forward transforms are
 * unscaled and inverse transforms multiply by `1 / width`. Attaches a `linear: true` `subgroups`
 * variant running bit-reversal and butterflies in registers (`0` `var<workgroup>` and `0` barriers
 * when `width <= 4`; `0` barriers whenever `subgroup_size >= width`) with `0`-ULP bit-for-bit
 * agreement against the deterministic base. `computeWGSLFourier` is the TypeScript twin. Thrown
 * with code `ARGUMENT` for malformed options, an invalid `name`, or `width > workgroup`.
 *
 * @param input - The Fourier transform's workgroup count, optional partition width, direction, normalization flag, and name
 * @returns The frozen radix-2 Fourier transform fragment
 *
 * @example
 * ```ts
 * createWGSLFourier({ workgroup: 64, width: 64 }).name // 'fourier64'
 * ```
 */
export function createWGSLFourier(input: WGSLFourierInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			inverse: defaultOption(isBoolean, false),
			normalized: defaultOption(isBoolean, true),
		} satisfies OptionFieldsFor<WGSLFourierInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLFourier')
				return new WGSLError(`The Fourier options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A Fourier fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A Fourier partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, inverse, normalized } = resolved
	const effectiveWidth = width ?? workgroup
	const widthLog2 = Math.log2(effectiveWidth)
	const partitioned = effectiveWidth < workgroup
	const inverseTag = inverse ? 'Inverse' : ''
	const normalizedTag = normalized ? '' : 'Raw'
	const stem =
		name ??
		`fourier${inverseTag}${normalizedTag}${workgroup}${partitioned ? `Width${effectiveWidth}` : ''}`
	const laneExpr = partitioned ? 'lane' : 'local'
	const scaleLine = normalized
		? `\treturn acc * (1.0 / sqrt(f32(${effectiveWidth}u)));`
		: inverse
			? `\treturn acc * (1.0 / f32(${effectiveWidth}u));`
			: '\treturn acc;'
	const butterflyStepLines = [
		'\t\tlet isUpper = (local & halfStride) != 0u;',
		'\t\tlet even = select(acc, other, isUpper);',
		'\t\tlet odd = select(other, acc, isUpper);',
		`\t\tlet twiddle = computeTwiddle(${laneExpr} & (halfStride - 1u), halfStride << 1u, ${inverse});`,
		'\t\tlet pair = computeRadixButterfly(even, odd, twiddle);',
		'\t\tacc = select(pair.even, pair.odd, isUpper);',
	]
	const sharedButterflyLines = [
		`\t\t${stem}Shared[local] = acc;`,
		'\t\tworkgroupBarrier();',
		'\t\tlet partner = local ^ halfStride;',
		`\t\tlet other = ${stem}Shared[partner];`,
		'\t\tworkgroupBarrier();',
		...butterflyStepLines,
	]
	const revExpr = partitioned
		? `base + (reverseBits(lane) >> ${32 - widthLog2}u)`
		: `reverseBits(local) >> ${32 - widthLog2}u`
	const source = [
		`var<workgroup> ${stem}Shared: array<vec2f, ${workgroup}>;`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: vec2f) -> vec2f {`,
		'\tlet local = invocation.local_invocation_index;',
		...(partitioned
			? [`\tlet lane = local & ${effectiveWidth - 1}u;`, '\tlet base = local - lane;']
			: []),
		`\tlet rev = ${revExpr};`,
		`\t${stem}Shared[local] = value;`,
		'\tworkgroupBarrier();',
		`\tvar acc = ${stem}Shared[rev];`,
		'\tworkgroupBarrier();',
		`\tfor (var halfStride = 1u; halfStride < ${effectiveWidth}u; halfStride = halfStride << 1u) {`,
		...sharedButterflyLines,
		'\t}',
		scaleLine,
		'}',
	].join('\n')
	const registerShuffleLines: readonly string[] = [
		'\tlet sgLane = invocation.subgroup_invocation_id;',
		`\tlet revSg = (sgLane & ~${effectiveWidth - 1}u) | (reverseBits(${laneExpr}) >> ${32 - widthLog2}u);`,
		'\tvar acc = subgroupShuffle(value, revSg);',
		`\tfor (var halfStride = 1u; halfStride < ${effectiveWidth}u; halfStride = halfStride << 1u) {`,
		'\t\tlet other = subgroupShuffleXor(acc, halfStride);',
		...butterflyStepLines.map((line) => line.slice(1)),
		'\t}',
		scaleLine,
	]
	const variantSource =
		effectiveWidth <= 4
			? [
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: vec2f) -> vec2f {`,
					'\tlet local = invocation.local_invocation_index;',
					...(partitioned ? [`\tlet lane = local & ${effectiveWidth - 1}u;`] : []),
					...registerShuffleLines,
					'}',
				].join('\n')
			: [
					`var<workgroup> ${stem}Shared: array<vec2f, ${workgroup}>;`,
					'',
					`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: vec2f) -> vec2f {`,
					'\tlet local = invocation.local_invocation_index;',
					'\tlet sgSize = dispatch.subgroup_size;',
					...(partitioned
						? [`\tlet lane = local & ${effectiveWidth - 1}u;`, '\tlet base = local - lane;']
						: []),
					`\tif (sgSize >= ${effectiveWidth}u) {`,
					...registerShuffleLines.map((line) => `\t${line}`),
					'\t}',
					`\tlet rev = ${revExpr};`,
					`\t${stem}Shared[local] = value;`,
					'\tworkgroupBarrier();',
					`\tvar acc = ${stem}Shared[rev];`,
					'\tworkgroupBarrier();',
					'\tfor (var halfStride = 1u; halfStride < sgSize; halfStride = halfStride << 1u) {',
					'\t\tlet other = subgroupShuffleXor(acc, halfStride);',
					...butterflyStepLines,
					'\t}',
					`\tfor (var halfStride = sgSize; halfStride < ${effectiveWidth}u; halfStride = halfStride << 1u) {`,
					...sharedButterflyLines,
					'\t}',
					scaleLine,
					'}',
				].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: [WGSL_COMPLEX],
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup Polar Express matrix orthogonalization fragment linking `WGSL_POLAR`.
 *
 * @remarks
 * Sets `workgroup` to `tile * tile` (`64` for `tile: 8`, `256` for `tile: 16`), maps each lane
 * column-major using `col = local / tile` and `row = local % tile`, declares one bank-padded
 * `var<workgroup> {stem}Shared` scratch struct, and exposes
 * `fn {stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32`. Propagates quiet
 * `NaN` across all lanes on any non-finite input, returns zero or subnormal matrices
 * (`maxAbs < 1.17549435e-38`) unchanged, and otherwise prescales by `maxAbs` and Frobenius norm before running `stages` compile-time uniform
 * quintic Polar Express iterations (`WGSL_POLAR_COEFFICIENTS`). `computeWGSLPolar` is the TypeScript
 * twin. Thrown with code `ARGUMENT` for malformed options, an invalid `name`, or `stages` outside
 * `1..12`.
 *
 * @param input - The matrix tile side length (`8` or `16`), optional stage count (`1..12`), and optional name
 * @returns The frozen workgroup matrix orthogonalization fragment
 *
 * @example
 * ```ts
 * createWGSLPolar({ tile: 8 }).workgroup // 64
 * ```
 */
export function createWGSLPolar(input: WGSLPolarInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			tile: requiredOption(literalOf(WGSL_POLAR_SIZES)),
			stages: defaultOption(isSafeInteger, 7),
		} satisfies OptionFieldsFor<WGSLPolarInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLPolar')
				return new WGSLError(`The Polar options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, stages }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A Polar fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (stages < 1 || stages > 12) {
					throw new WGSLError(
						`Polar orthogonalization stages must be an integer from 1 to 12; received ${stages}.`,
						{ code: 'ARGUMENT', context: { stages } },
					)
				}
			},
		},
	)
	const { name, tile, stages } = resolved
	const workgroup = tile * tile
	const stride = tile + 1
	const paddedCount = tile * stride
	const stem = name ?? (stages === 7 ? `polar${tile}` : `polar${tile}Stages${stages}`)
	const scratchType = `${stem.slice(0, 1).toUpperCase()}${stem.slice(1)}Scratch`
	const source = [
		`struct ${scratchType} {`,
		`\tx: array<f32, ${paddedCount}>,`,
		`\tg: array<f32, ${paddedCount}>,`,
		`\th: array<f32, ${paddedCount}>,`,
		'\tscale: f32,',
		'}',
		'',
		`var<workgroup> ${stem}Shared: ${scratchType};`,
		'',
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {`,
		'\tlet local = invocation.local_invocation_index;',
		`\tlet col = local / ${tile}u;`,
		`\tlet row = local % ${tile}u;`,
		`\tlet slot = col * ${stride}u + row;`,
		'\tlet absVal = select(abs(value), -1.0, (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u);',
		`\t${stem}Shared.h[local] = absVal;`,
		'\tworkgroupBarrier();',
		`\tfor (var red = ${workgroup >> 1}u; red > 0u; red = red >> 1u) {`,
		'\t\tif (local < red) {',
		`\t\t\tlet left = ${stem}Shared.h[local];`,
		`\t\t\tlet right = ${stem}Shared.h[local + red];`,
		'\t\t\tif (left < 0.0 || right < 0.0) {',
		`\t\t\t\t${stem}Shared.h[local] = -1.0;`,
		'\t\t\t} else {',
		`\t\t\t\t${stem}Shared.h[local] = max(left, right);`,
		'\t\t\t}',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tif (local == 0u) {',
		`\t\t${stem}Shared.scale = ${stem}Shared.h[0u];`,
		'\t}',
		`\tlet maxAbs = workgroupUniformLoad(&${stem}Shared.scale);`,
		'\tif (maxAbs < 0.0) {',
		'\t\treturn bitcast<f32>(0x7fc00000u | (local & 0u));',
		'\t}',
		'\tif (maxAbs < 1.17549435e-38) {',
		'\t\treturn value;',
		'\t}',
		'\tvar cur = value * (1.0 / maxAbs);',
		`\t${stem}Shared.h[local] = cur * cur;`,
		'\tworkgroupBarrier();',
		`\tfor (var red = ${workgroup >> 1}u; red > 0u; red = red >> 1u) {`,
		'\t\tif (local < red) {',
		`\t\t\t${stem}Shared.h[local] = ${stem}Shared.h[local] + ${stem}Shared.h[local + red];`,
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tif (local == 0u) {',
		`\t\t${stem}Shared.scale = 1.0 / sqrt(${stem}Shared.h[0u]);`,
		'\t}',
		`\tlet invFrob = workgroupUniformLoad(&${stem}Shared.scale);`,
		'\tcur = cur * invFrob;',
		`\t${stem}Shared.x[slot] = cur;`,
		'\tworkgroupBarrier();',
		`\tfor (var stage = 0u; stage < ${stages}u; stage += 1u) {`,
		'\t\tvar gramVal = 0.0;',
		`\t\tfor (var k = 0u; k < ${tile}u; k += 1u) {`,
		`\t\t\tgramVal = gramVal + ${stem}Shared.x[k * ${stride}u + row] * ${stem}Shared.x[k * ${stride}u + col];`,
		'\t\t}',
		`\t\t${stem}Shared.g[slot] = gramVal;`,
		'\t\tworkgroupBarrier();',
		'\t\tvar gxVal = 0.0;',
		`\t\tfor (var k = 0u; k < ${tile}u; k += 1u) {`,
		`\t\t\tgxVal = gxVal + ${stem}Shared.g[k * ${stride}u + row] * ${stem}Shared.x[col * ${stride}u + k];`,
		'\t\t}',
		`\t\t${stem}Shared.h[slot] = gxVal;`,
		'\t\tworkgroupBarrier();',
		'\t\tvar g2xVal = 0.0;',
		`\t\tfor (var k = 0u; k < ${tile}u; k += 1u) {`,
		`\t\t\tg2xVal = g2xVal + ${stem}Shared.g[k * ${stride}u + row] * ${stem}Shared.h[col * ${stride}u + k];`,
		'\t\t}',
		'\t\tlet coeff = computePolarCoefficients(stage);',
		'\t\tcur = (coeff.x * cur + coeff.y * gxVal) + coeff.z * g2xVal;',
		'\t\tworkgroupBarrier();',
		`\t\t${stem}Shared.x[slot] = cur;`,
		'\t\tworkgroupBarrier();',
		'\t}',
		'\treturn cur;',
		'}',
	].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		uses: [WGSL_POLAR],
		workgroup,
	})
}

/**
 * Creates a frozen workgroup or partitioned ascending XOR butterfly reduction fragment for `sum`, `max`, `min`, `and`, `or`, `xor`, or `mul`.
 *
 * @remarks
 * Declares at most one `var<workgroup> {stem}Shared: array<{element}, {workgroup}>` (`workgroup *
 * sizeof(element)` bytes: `256` B for `f32` and `512` B for `vec2f` at workgroup `64`; `4` KiB
 * for `vec4f` at workgroup `256`) and exposes `fn {stem}(invocation: Invocation, dispatch:
 * Dispatch, value: {element}, lanes: u32) -> {element}`. Each ascending power-of-two stride (`1..width / 2`)
 * executes under `lanes >= stride * 2u` and combines canonical `(lower, upper)` pairs (`(local &
 * stride) == 0u`), reducing each aligned block of `min(2^floor(log2(lanes)), width)` lanes
 * (`lanes <= 1` returns `value` unchanged; `lanes > width` caps at `width`); canonical `(lower,
 * upper)` `select` ordering preserves cross-backend lane agreement on backends whose `min`/`max`
 * break `±0` ties by operand order. Callers must pass a uniform `lanes` argument and never return
 * early on `Invocation` before invoking the helper. Attaches a `linear: true` `subgroups` variant
 * (`0` shared memory and `0` barriers when `width <= 4`; `subgroupShuffleXor` below
 * `min(dispatch.subgroup_size, width)` and `{stem}Shared` above) with `0`-ULP agreement against
 * the default body (`NaN` results compare as a class whose payload bits can differ, and `min`/`max`
 * with a `NaN` operand are indeterminate). Thrown with code `ARGUMENT` for
 * malformed options, an invalid `name`, `width > workgroup`, or bitwise operations on float
 * elements.
 *
 * @param input - The butterfly reduction's workgroup count, optional width cap, required operation, element type, and name
 * @returns The frozen butterfly reduction fragment
 *
 * @example
 * ```ts
 * createWGSLButterfly({ workgroup: 64, width: 16, operation: 'sum', element: 'f32' }).name // 'butterflySumF3264Width16'
 * ```
 */
export function createWGSLButterfly(input: WGSLButterflyInput): WGSLFragment {
	const resolved = resolveOptions(
		input,
		{
			name: optionalOption(isString),
			workgroup: requiredOption(literalOf(WGSL_WORKGROUPS)),
			width: optionalOption(literalOf(WGSL_REDUCE_WIDTHS)),
			operation: requiredOption(literalOf(WGSL_REDUCE_OPERATIONS)),
			element: requiredOption(literalOf(WGSL_REDUCE_ELEMENTS)),
		} satisfies OptionFieldsFor<WGSLButterflyInput>,
		{
			refuse: (fault) => {
				const cause = optionFaultToError(fault, 'createWGSLButterfly')
				return new WGSLError(`The butterfly reduction options are malformed: ${cause.message}`, {
					code: 'ARGUMENT',
					context: { reason: fault.reason, path: fault.path },
					cause,
				})
			},
			check: ({ name, workgroup, width, operation, element }) => {
				if (name !== undefined && !isWGSLIdentifier(name)) {
					throw new WGSLError(
						`A butterfly reduction fragment name must be a valid WGSL identifier starting with a letter; received ${preview(name)}.`,
						{ code: 'ARGUMENT', context: { name } },
					)
				}
				if (width !== undefined && width > workgroup) {
					throw new WGSLError(
						`A butterfly reduction partition width (${width}) must not exceed its workgroup (${workgroup}).`,
						{ code: 'ARGUMENT', context: { workgroup, width } },
					)
				}
				if (
					(operation === 'and' || operation === 'or' || operation === 'xor') &&
					(element === 'f32' || element === 'vec2f' || element === 'vec4f')
				) {
					throw new WGSLError(
						`Bitwise butterfly reduction operation ${preview(operation)} requires 'u32' or 'i32', never ${preview(element)}.`,
						{ code: 'ARGUMENT', context: { operation, element } },
					)
				}
			},
		},
	)
	const { name, workgroup, width, operation, element } = resolved
	const effectiveWidth = width ?? workgroup
	const partitioned = effectiveWidth < workgroup
	const operationTag = operation.slice(0, 1).toUpperCase() + operation.slice(1)
	const elementTag = element.toUpperCase()
	const stem =
		name ??
		(partitioned
			? `butterfly${operationTag}${elementTag}${workgroup}Width${effectiveWidth}`
			: `butterfly${operationTag}${elementTag}${workgroup}`)
	const [opPrefix, opInfix, opSuffix] =
		operation === 'sum'
			? ['', ' + ', '']
			: operation === 'mul'
				? ['', ' * ', '']
				: operation === 'max'
					? ['max(', ', ', ')']
					: operation === 'min'
						? ['min(', ', ', ')']
						: operation === 'and'
							? ['', ' & ', '']
							: operation === 'or'
								? ['', ' | ', '']
								: ['', ' ^ ', '']
	const combineLeftRight = `${opPrefix}left${opInfix}right${opSuffix}`
	const sharedLine = `var<workgroup> ${stem}Shared: array<${element}, ${workgroup}>;`
	const headerLines = [
		`fn ${stem}(invocation: Invocation, dispatch: Dispatch, value: ${element}, lanes: u32) -> ${element} {`,
		'\tlet local = invocation.local_invocation_index;',
		'\tvar acc = value;',
	]
	const canonicalLines = [
		'\t\t\tlet isLower = (local & stride) == 0u;',
		'\t\t\tlet left = select(other, acc, isLower);',
		'\t\t\tlet right = select(acc, other, isLower);',
		`\t\t\tacc = ${combineLeftRight};`,
	]
	const source = [
		sharedLine,
		'',
		...headerLines,
		`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
		'\t\tif (lanes >= stride * 2u) {',
		`\t\t\t${stem}Shared[local] = acc;`,
		'\t\t\tworkgroupBarrier();',
		`\t\t\tlet other = ${stem}Shared[local ^ stride];`,
		...canonicalLines,
		'\t\t\tworkgroupBarrier();',
		'\t\t}',
		'\t}',
		'\treturn acc;',
		'}',
	].join('\n')
	const variantSource =
		effectiveWidth <= 4
			? [
					...headerLines,
					`\tfor (var stride = 1u; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
					'\t\tif (lanes >= stride * 2u) {',
					'\t\t\tlet other = subgroupShuffleXor(acc, stride);',
					...canonicalLines,
					'\t\t}',
					'\t}',
					'\treturn acc;',
					'}',
				].join('\n')
			: [
					sharedLine,
					'',
					...headerLines,
					`\tlet inlineLimit = min(dispatch.subgroup_size, ${effectiveWidth}u);`,
					'\tfor (var stride = 1u; stride < inlineLimit; stride = stride << 1u) {',
					'\t\tif (lanes >= stride * 2u) {',
					'\t\t\tlet other = subgroupShuffleXor(acc, stride);',
					...canonicalLines,
					'\t\t}',
					'\t}',
					`\tfor (var stride = inlineLimit; stride < ${effectiveWidth}u; stride = stride << 1u) {`,
					'\t\tif (lanes >= stride * 2u) {',
					`\t\t\t${stem}Shared[local] = acc;`,
					'\t\t\tworkgroupBarrier();',
					`\t\t\tlet other = ${stem}Shared[local ^ stride];`,
					...canonicalLines,
					'\t\t\tworkgroupBarrier();',
					'\t\t}',
					'\t}',
					'\treturn acc;',
					'}',
				].join('\n')
	return createWGSLFragment({
		name: stem,
		source,
		variants: [{ extensions: ['subgroups'], linear: true, source: variantSource }],
		workgroup,
	})
}
