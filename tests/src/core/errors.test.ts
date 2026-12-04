import { isWGSLError, WGSL_ERROR_BRAND, WGSL_ERROR_CODES, WGSLError } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('WGSLError', () => {
	it('carries its message, name, code, context, and cause', () => {
		const cause = new Error('The device was lost.')
		const error = new WGSLError('The session failed.', {
			code: 'HOST',
			context: { reason: 'destroyed' },
			cause,
		})
		expect(error).toBeInstanceOf(Error)
		expect(error.message).toBe('The session failed.')
		expect(error.name).toBe('WGSLError')
		expect(error.code).toBe('HOST')
		expect(error.context).toStrictEqual({ reason: 'destroyed' })
		expect(error.cause).toBe(cause)
	})

	it('omits the cause and context the options leave out', () => {
		const error = new WGSLError('The batch was aborted.', { code: 'ABORT' })
		expect(Object.hasOwn(error, 'cause')).toBe(false)
		expect(error.context).toBeUndefined()
	})

	it('stamps a non-enumerable, non-writable own brand holding the error', () => {
		const error = new WGSLError('The slab is full.', { code: 'LIMIT' })
		expect(Object.getOwnPropertyDescriptor(error, WGSL_ERROR_BRAND)).toStrictEqual({
			value: error,
			writable: false,
			enumerable: false,
			configurable: false,
		})
	})
})

describe('isWGSLError', () => {
	it('accepts an error for every declared code', () => {
		expect(
			WGSL_ERROR_CODES.map((code) => isWGSLError(new WGSLError('A failure.', { code }))),
		).toStrictEqual(WGSL_ERROR_CODES.map(() => true))
	})

	it('accepts a callable context', () => {
		const error = new WGSLError('A failure.', { code: 'ARGUMENT' })
		Object.defineProperty(error, 'context', { value: Object.assign(() => 0, { field: 'rows' }) })
		expect(isWGSLError(error)).toBe(true)
	})

	it('refuses a look-alike error with a declared code and no brand', () => {
		expect(isWGSLError(Object.assign(new Error('A failure.'), { code: 'ARGUMENT' }))).toBe(false)
	})

	it('refuses a proxy over a branded error', () => {
		expect(isWGSLError(new Proxy(new WGSLError('A failure.', { code: 'ARGUMENT' }), {}))).toBe(
			false,
		)
	})

	it('refuses a plain object that only carries the brand', () => {
		const plain = {}
		Object.defineProperty(plain, WGSL_ERROR_BRAND, { value: plain })
		expect(isWGSLError(plain)).toBe(false)
		expect(isWGSLError({ [WGSL_ERROR_BRAND]: true })).toBe(false)
	})

	it('refuses a branded error whose code is undeclared', () => {
		const error = new WGSLError('A failure.', { code: 'ARGUMENT' })
		Object.defineProperty(error, 'code', { value: 'UNKNOWN' })
		expect(isWGSLError(error)).toBe(false)
	})

	it('refuses a branded error whose context is a primitive', () => {
		const error = new WGSLError('A failure.', { code: 'ARGUMENT' })
		Object.defineProperty(error, 'context', { value: 7 })
		expect(isWGSLError(error)).toBe(false)
	})

	it('refuses primitives and null', () => {
		expect([undefined, null, 'WGSLError', 0].map(isWGSLError)).toStrictEqual([
			false,
			false,
			false,
			false,
		])
	})
})
