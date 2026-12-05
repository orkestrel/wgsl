import type {
	WGSLAccess,
	WGSLExtension,
	WGSLGrid,
	WGSLLanguage,
	WGSLOverrideScalar,
	WGSLScalar,
	WGSLStorageElement,
} from './types.js'
import { holds, isArray, isSafeInteger, isString } from '@orkestrel/contract'
import {
	WGSL_ACCESSES,
	WGSL_EXTENSIONS,
	WGSL_LANGUAGES,
	WGSL_OVERRIDE_SCALARS,
	WGSL_RESERVED_WORDS,
	WGSL_SCALARS,
	WGSL_STORAGE_ELEMENTS,
} from './constants.js'

/**
 * Checks whether a value names a scalar type a uniform struct member can hold.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of the `WGSL_SCALARS` members; false otherwise
 *
 * @example
 * ```ts
 * isWGSLScalar('f32') // true
 * isWGSLScalar('f64') // false
 * ```
 */
export function isWGSLScalar(value: unknown): value is WGSLScalar {
	return WGSL_SCALARS.some((scalar) => scalar === value)
}

/**
 * Checks whether a value names an element type a storage slot array can hold.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of the `WGSL_STORAGE_ELEMENTS` members; false otherwise
 *
 * @example
 * ```ts
 * isWGSLStorageElement('vec4f') // true
 * isWGSLStorageElement('vec3f') // false
 * ```
 */
export function isWGSLStorageElement(value: unknown): value is WGSLStorageElement {
	return WGSL_STORAGE_ELEMENTS.some((element) => element === value)
}

/**
 * Checks whether a value names a scalar type a pipeline-overridable constant can declare.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of the `WGSL_OVERRIDE_SCALARS` members; false otherwise
 *
 * @example
 * ```ts
 * isWGSLOverrideScalar('bool') // true
 * isWGSLOverrideScalar('f16') // false
 * ```
 */
export function isWGSLOverrideScalar(value: unknown): value is WGSLOverrideScalar {
	return WGSL_OVERRIDE_SCALARS.some((scalar) => scalar === value)
}

/**
 * Checks whether a value names a storage slot access mode.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of the `WGSL_ACCESSES` members; false otherwise
 *
 * @example
 * ```ts
 * isWGSLAccess('read_write') // true
 * isWGSLAccess('write') // false
 * ```
 */
export function isWGSLAccess(value: unknown): value is WGSLAccess {
	return WGSL_ACCESSES.some((access) => access === value)
}

/**
 * Checks whether a value names a WGSL extension a fragment variant can enable.
 *
 * @remarks
 * Only an own key of `WGSL_EXTENSIONS` passes, so an inherited name such as `toString` fails.
 *
 * @param value - The value to inspect
 * @returns True if the value is a key of `WGSL_EXTENSIONS`; false otherwise
 *
 * @example
 * ```ts
 * isWGSLExtension('subgroups') // true
 * isWGSLExtension('shader-f16') // false
 * ```
 */
export function isWGSLExtension(value: unknown): value is WGSLExtension {
	return isString(value) && Object.hasOwn(WGSL_EXTENSIONS, value)
}

/**
 * Checks whether a value names a WGSL language extension a fragment variant can require.
 *
 * @param value - The value to inspect
 * @returns True if the value is one of the `WGSL_LANGUAGES` members; false otherwise
 *
 * @example
 * ```ts
 * isWGSLLanguage('subgroup_id') // true
 * isWGSLLanguage('subgroups') // false
 * ```
 */
export function isWGSLLanguage(value: unknown): value is WGSLLanguage {
	return WGSL_LANGUAGES.some((language) => language === value)
}

/**
 * Checks whether a value holds a positive safe integer count on each of three axes.
 *
 * @remarks
 * The value must be a dense array of length 3, and each of its indices must hold a safe integer of
 * at least 1, so a sparse array, a zero count, and a fraction fail.
 *
 * @param value - The value to inspect
 * @returns True if the value is a `WGSLGrid`; false otherwise
 *
 * @example
 * ```ts
 * isWGSLGrid([64, 1, 1]) // true
 * isWGSLGrid([0, 1, 1]) // false
 * ```
 */
export function isWGSLGrid(value: unknown): value is WGSLGrid {
	return holds(() => {
		if (!isArray(value) || value.length !== 3) return false
		if (!Object.hasOwn(value, 0) || !Object.hasOwn(value, 1) || !Object.hasOwn(value, 2)) {
			return false
		}
		const x: unknown = value[0]
		const y: unknown = value[1]
		const z: unknown = value[2]
		return isSafeInteger(x) && x >= 1 && isSafeInteger(y) && y >= 1 && isSafeInteger(z) && z >= 1
	})
}

/**
 * Checks whether a value is a non-reserved WGSL identifier starting with a letter.
 *
 * @remarks
 * Accepts ASCII letters followed by letters, digits, or underscores, and refuses every entry in
 * `WGSL_RESERVED_WORDS`.
 *
 * @param value - The value to inspect
 * @returns True if the value is a valid WGSL identifier outside `WGSL_RESERVED_WORDS`; false otherwise
 *
 * @example
 * ```ts
 * isWGSLIdentifier('reduceSum') // true
 * isWGSLIdentifier('class') // false
 * ```
 */
export function isWGSLIdentifier(value: unknown): value is string {
	return (
		isString(value) &&
		/^[A-Za-z][A-Za-z0-9_]*$/u.test(value) &&
		!WGSL_RESERVED_WORDS.includes(value)
	)
}
