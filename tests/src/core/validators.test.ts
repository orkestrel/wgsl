import { isWGSLAccess, isWGSLExtension, isWGSLGrid, isWGSLScalar } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('isWGSLScalar', () => {
	it('accepts each 32-bit scalar', () => {
		expect(['u32', 'i32', 'f32'].map(isWGSLScalar)).toStrictEqual([true, true, true])
	})

	it('refuses other types, other cases, and non-strings', () => {
		expect(['f16', 'f64', 'U32', '', undefined, 32].map(isWGSLScalar)).toStrictEqual([
			false,
			false,
			false,
			false,
			false,
			false,
		])
	})
})

describe('isWGSLAccess', () => {
	it('accepts each storage access mode', () => {
		expect(['read', 'read_write'].map(isWGSLAccess)).toStrictEqual([true, true])
	})

	it('refuses other modes and non-strings', () => {
		expect(['write', 'uniform', undefined, 1].map(isWGSLAccess)).toStrictEqual([
			false,
			false,
			false,
			false,
		])
	})
})

describe('isWGSLExtension', () => {
	it('accepts each extension key', () => {
		expect(['f16', 'subgroups'].map(isWGSLExtension)).toStrictEqual([true, true])
	})

	it('refuses feature names, inherited keys, and non-strings', () => {
		expect(['shader-f16', 'packed', 'toString', undefined].map(isWGSLExtension)).toStrictEqual([
			false,
			false,
			false,
			false,
		])
	})
})

describe('isWGSLGrid', () => {
	it('accepts three positive safe integers', () => {
		expect(
			[
				[64, 1, 1],
				[1, 1, 1],
				[65_535, 65_535, 1],
			].map(isWGSLGrid),
		).toStrictEqual([true, true, true])
	})

	it('refuses zero, fractions, unsafe integers, NaN, and wrong arity', () => {
		expect(
			[
				[0, 1, 1],
				[1.5, 1, 1],
				[2 ** 53, 1, 1],
				[Number.NaN, 1, 1],
				[-1, 1, 1],
				[1, 1],
				[1, 1, 1, 1],
				'111',
				undefined,
			].map(isWGSLGrid),
		).toStrictEqual([false, false, false, false, false, false, false, false, false])
	})

	it('refuses a sparse array of length 3', () => {
		expect(isWGSLGrid(new Array<number>(3))).toBe(false)
	})
})
