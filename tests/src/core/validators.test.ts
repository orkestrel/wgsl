import {
	isWGSLAccess,
	isWGSLExtension,
	isWGSLGrid,
	isWGSLIdentifier,
	isWGSLLanguage,
	isWGSLOverrideScalar,
	isWGSLScalar,
	isWGSLStorageElement,
	WGSL_LANGUAGES,
	WGSL_OVERRIDE_SCALARS,
	WGSL_STORAGE_ELEMENTS,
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
