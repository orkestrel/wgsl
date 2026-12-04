import type {
	WGSLFieldMap,
	WGSLFragment,
	WGSLFragmentInput,
	WGSLGrid,
	WGSLProgram,
	WGSLProgramInput,
	WGSLSessionInterface,
	WGSLSessionOptions,
	WGSLSlotMap,
	WGSLStruct,
} from './types.js'
import { isNonEmptyString, isRecord, isString, preview } from '@orkestrel/contract'
import { WGSLError } from './errors.js'
import { collectWGSLFragments } from './helpers.js'
import { isWGSLAccess, isWGSLExtension, isWGSLGrid, isWGSLScalar } from './validators.js'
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
 * The text reaches the compiler unchanged. Thrown with code `ARGUMENT` when the name is empty, when
 * a source is not a string, and when the variant names an extension outside `WGSL_EXTENSIONS`.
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
	const uses = Object.freeze([...(input.uses ?? [])])
	const variant = input.variant
	if (variant === undefined) return Object.freeze({ name: input.name, source: input.source, uses })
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
 * `VALIDATION` when the linker finds two distinct fragments of one name or a cycle.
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
		fragments: collectWGSLFragments(input.uses ?? []),
	})
}

/**
 * Creates an open session that prepares programs and runs batches on a borrowed device.
 *
 * @remarks
 * The session never requests or destroys the device; its `destroy` releases only the buffers it
 * created. Thrown with code `ARGUMENT` when `uniform.size` is not a positive safe multiple of 4.
 *
 * @param device - The device the session borrows
 * @param options - The extensions to switch off and the uniform slab's byte size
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
