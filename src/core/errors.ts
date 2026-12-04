import type { WGSLErrorCode, WGSLErrorOptions } from './types.js'
import { holds, INTRINSICS, isError, isFunction, isObject } from '@orkestrel/contract'
import { WGSL_ERROR_BRAND, WGSL_ERROR_CODES } from './constants.js'

/**
 * Reports one WGSL failure under a stable condition code.
 *
 * @remarks
 * Every refusal the factories, the linker, the helpers, and the slab raise arrives as one of these,
 * so a caller branches on `code` rather than on message text. Narrow a caught value with
 * `isWGSLError` before reading `code`.
 *
 * @example
 * ```ts
 * const error = new WGSLError('The slab capacity must be a multiple of 4.', { code: 'ARGUMENT' })
 * error.code // 'ARGUMENT'
 * ```
 */
export class WGSLError extends Error {
	override readonly name = 'WGSLError'
	readonly code: WGSLErrorCode
	readonly context: Readonly<Record<string, unknown>> | undefined

	/**
	 * Creates one classified WGSL failure.
	 *
	 * @param message - Human-readable description of what failed
	 * @param options - The condition, optional structured context, and optional cause
	 */
	constructor(message: string, options: WGSLErrorOptions) {
		super(message, 'cause' in options ? { cause: options.cause } : undefined)
		INTRINSICS.define(this, WGSL_ERROR_BRAND, { value: this })
		this.code = options.code
		this.context = options.context
	}
}

/**
 * Checks whether an unknown value is a WGSL error.
 *
 * @remarks
 * Recognition requires a native `Error` whose prototype is not `Error.prototype`, an own brand
 * property holding the tested value itself, a declared condition code, and an object, callable, or
 * absent context. It recognizes an error from another installed copy of this package, and refuses a
 * look-alike with the same code and no brand, a proxy over a branded error, and a plain object that
 * only carries the brand.
 *
 * @param value - The value to inspect
 * @returns True if the value is a `WGSLError`; false otherwise
 *
 * @example
 * ```ts
 * isWGSLError(new WGSLError('The batch was aborted.', { code: 'ABORT' })) // true
 * isWGSLError(new Error('The batch was aborted.')) // false
 * ```
 */
export function isWGSLError(value: unknown): value is WGSLError {
	return holds(() => {
		if (!isError(value) || INTRINSICS.prototype(value) === INTRINSICS.error.prototype) return false
		if (INTRINSICS.describe(value, WGSL_ERROR_BRAND)?.value !== value) return false
		const code: unknown = INTRINSICS.reflect.read(value, 'code')
		const context: unknown = INTRINSICS.reflect.read(value, 'context')
		return (
			WGSL_ERROR_CODES.some((declared) => declared === code) &&
			(context === undefined || isObject(context) || isFunction(context))
		)
	})
}
