import {
	decodeWGSLDouble,
	isWGSLAccess,
	isWGSLExtension,
	isWGSLFloatPair,
	isWGSLGrid,
	isWGSLIdentifier,
	isWGSLLanguage,
	isWGSLOverrideScalar,
	isWGSLScalar,
	isWGSLStorageElement,
	WGSL_LANGUAGES,
	WGSL_OVERRIDE_SCALARS,
	WGSL_STORAGE_ELEMENTS,
	WGSLError,
} from '@src/core'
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

describe('isWGSLStorageElement', () => {
	it('accepts every supported storage element type', () => {
		expect(WGSL_STORAGE_ELEMENTS.map(isWGSLStorageElement)).toStrictEqual(
			WGSL_STORAGE_ELEMENTS.map(() => true),
		)
	})

	it('refuses 3-lane vectors, atomic floats, other strings, and non-strings', () => {
		expect(
			[
				'vec3f',
				'vec3u',
				'vec3i',
				'vec3h',
				'atomic<f32>',
				'bool',
				'f64',
				'toString',
				undefined,
				4,
			].map(isWGSLStorageElement),
		).toStrictEqual([false, false, false, false, false, false, false, false, false, false])
	})
})

describe('isWGSLOverrideScalar', () => {
	it('accepts every WGSL override scalar type', () => {
		expect(WGSL_OVERRIDE_SCALARS.map(isWGSLOverrideScalar)).toStrictEqual([true, true, true, true])
	})

	it('refuses half, vector, atomic, and non-string values', () => {
		expect(
			['f16', 'f64', 'vec2f', 'atomic<u32>', 'BOOL', '', null, 1].map(isWGSLOverrideScalar),
		).toStrictEqual([false, false, false, false, false, false, false, false])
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

describe('isWGSLLanguage', () => {
	it('accepts each WGSL language extension key', () => {
		expect(WGSL_LANGUAGES.map(isWGSLLanguage)).toStrictEqual([true, true])
	})

	it('refuses unsupported language features, extensions, inherited keys, and non-strings', () => {
		expect(
			['subgroup_uniformity', 'subgroups', 'f16', 'toString', '', undefined, 1].map(isWGSLLanguage),
		).toStrictEqual([false, false, false, false, false, false, false])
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

	it('never throws on a throwing getter or a revoked Proxy', () => {
		const throwing: number[] = [1, 1, 1]
		Object.defineProperty(throwing, 1, {
			enumerable: true,
			get: () => {
				throw new Error('boom')
			},
		})
		const { proxy, revoke } = Proxy.revocable([1, 1, 1], {})
		revoke()
		expect(isWGSLGrid(throwing)).toBe(false)
		expect(isWGSLGrid(proxy)).toBe(false)
	})
})

describe('isWGSLIdentifier', () => {
	it('accepts valid ASCII WGSL identifiers outside WGSL_RESERVED_WORDS', () => {
		expect(
			['shape', 'Shape0', 'reduceSumF3264', 'work_item_1', 'a', 'Z_9'].map(isWGSLIdentifier),
		).toStrictEqual([true, true, true, true, true, true])
	})

	it('refuses leading underscores, leading digits, punctuation, and non-strings', () => {
		expect(
			['', '_hidden', '__double', '0digit', 'has-dash', 'has space', 'café', undefined, 42].map(
				isWGSLIdentifier,
			),
		).toStrictEqual([false, false, false, false, false, false, false, false, false])
	})

	it('refuses WGSL keywords, reserved words, enumerants, builtins, and rendered entry struct names', () => {
		expect(
			[
				'fn',
				'struct',
				'override',
				'storage',
				'uniform',
				'read',
				'read_write',
				'length',
				'subgroupAdd',
				'f32',
				'vec4f',
				'Dispatch',
				'Invocation',
			].map(isWGSLIdentifier),
		).toStrictEqual([
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
		])
	})
})

describe('isWGSLFloatPair', () => {
	it('accepts f32-bounded plain and null-prototype pairs, including signed zeros, subnormals, infinities, and NaN', () => {
		const nullProto = Object.assign(Object.create(null), { head: 1.5, tail: -1e-8 })
		expect(
			[
				{ head: 0, tail: 0 },
				{ head: -0, tail: -0 },
				{ head: 3.141_592_741_012_573_2, tail: -8.742_277_657_347_586e-8 },
				{ head: 3.402_823_466_385_288_6e38, tail: 0 },
				{ head: -3.402_823_466_385_288_6e38, tail: 2 ** -149 },
				{ head: Number.POSITIVE_INFINITY, tail: 0 },
				{ head: Number.NEGATIVE_INFINITY, tail: 0 },
				{ head: Number.NaN, tail: 0 },
				{ head: 0, tail: Number.NaN },
				Object.freeze({ head: 2, tail: -0.25 }),
				nullProto,
			].map(isWGSLFloatPair),
		).toStrictEqual([true, true, true, true, true, true, true, true, true, true, true])
	})

	it('refuses finite f64 values past f32 bounds, missing or extra keys, inherited keys, non-numbers, and non-records', () => {
		const inherited = Object.create({ head: 1, tail: 0 })
		expect(
			[
				{ head: 3.402_823_5e38, tail: 0 },
				{ head: -3.402_823_5e38, tail: 0 },
				{ head: 1e39, tail: 0 },
				{ head: 0, tail: 1e39 },
				{ head: 0, tail: -1e308 },
				{ head: 1 },
				{ tail: 0 },
				{ head: 1, tail: 0, extra: 2 },
				{ head: '1', tail: 0 },
				{ head: 1, tail: null },
				{ head: 1, tail: undefined },
				[1, 0],
				null,
				undefined,
				42,
				new Date(),
				inherited,
			].map(isWGSLFloatPair),
		).toStrictEqual([
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
			false,
		])
	})

	it('refuses non-enumerable head or tail, extra non-enumerable keys, and extra symbol own keys', () => {
		const hiddenHeadWithExtra = { head: 1, tail: 0, extra: 'sneaky' }
		Object.defineProperty(hiddenHeadWithExtra, 'head', { value: 1, enumerable: false })
		const hiddenHeadOnly = { head: 1, tail: 0 }
		Object.defineProperty(hiddenHeadOnly, 'head', { value: 1, enumerable: false })
		const hiddenTailOnly = { head: 1, tail: 0 }
		Object.defineProperty(hiddenTailOnly, 'tail', { value: 0, enumerable: false })
		const extraNonEnumerable = { head: 1, tail: 0 }
		Object.defineProperty(extraNonEnumerable, 'extra', { value: 2, enumerable: false })
		const extraSymbol = { head: 1, tail: 0, [Symbol('extra')]: 2 }
		expect(
			[hiddenHeadWithExtra, hiddenHeadOnly, hiddenTailOnly, extraNonEnumerable, extraSymbol].map(
				isWGSLFloatPair,
			),
		).toStrictEqual([false, false, false, false, false])
		for (const bad of [
			hiddenHeadWithExtra,
			hiddenHeadOnly,
			hiddenTailOnly,
			extraNonEnumerable,
			extraSymbol,
		]) {
			expect(() => decodeWGSLDouble(bad)).toThrow(WGSLError)
			expect(() => decodeWGSLDouble(bad)).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
			)
		}
	})

	it('never throws on a throwing getter or a revoked Proxy', () => {
		const throwing = {}
		Object.defineProperty(throwing, 'head', {
			enumerable: true,
			get: () => {
				throw new Error('boom')
			},
		})
		Object.defineProperty(throwing, 'tail', { enumerable: true, value: 0 })
		const { proxy, revoke } = Proxy.revocable({ head: 1, tail: 0 }, {})
		revoke()
		expect(isWGSLFloatPair(throwing)).toBe(false)
		expect(isWGSLFloatPair(proxy)).toBe(false)
	})
})
