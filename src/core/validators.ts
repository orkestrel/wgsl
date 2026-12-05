import type { WGSLAccess, WGSLExtension, WGSLGrid, WGSLScalar } from './types.js'
import { isArray, isSafeInteger, isString } from '@orkestrel/contract'
import { WGSL_ACCESSES, WGSL_EXTENSIONS, WGSL_RESERVED_WORDS, WGSL_SCALARS } from './constants.js'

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
 * Checks whether a value holds a positive safe integer count on each of three axes.
 *
 * @remarks
 * The value must be an array of length 3, and each of its indices must hold a safe integer of at
 * least 1, so a sparse array, a zero count, and a fraction fail.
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
	if (!isArray(value) || value.length !== 3) return false
	try {
		const [x, y, z] = value
		return isSafeInteger(x) && x >= 1 && isSafeInteger(y) && y >= 1 && isSafeInteger(z) && z >= 1
	} catch {
		return false
	}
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
