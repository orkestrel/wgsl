import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'

describe('src core entry', () => {
	it('publishes the declarations, the linker, and the slab', () => {
		expect(Object.keys(entry).sort()).toStrictEqual([
			'WGSLError',
			'WGSLSlab',
			'WGSL_ACCESSES',
			'WGSL_ERROR_BRAND',
			'WGSL_ERROR_CODES',
			'WGSL_EXTENSIONS',
			'WGSL_MAP',
			'WGSL_SCALARS',
			'WGSL_STAGE',
			'WGSL_UNIFORM_SIZE',
			'WGSL_USAGE',
			'collectWGSLFragments',
			'computeWGSLGrid',
			'computeWGSLOffset',
			'createWGSLFragment',
			'createWGSLProgram',
			'createWGSLStruct',
			'isWGSLAccess',
			'isWGSLError',
			'isWGSLExtension',
			'isWGSLGrid',
			'isWGSLScalar',
			'renderWGSLProgram',
		])
	})

	// The bit values that follow are the W3C WebGPU specification's, written out by hand.
	it('mirrors the GPUBufferUsage bits under WGSL_USAGE', () => {
		expect(entry.WGSL_USAGE).toStrictEqual({
			read: 0x0001,
			write: 0x0002,
			source: 0x0004,
			destination: 0x0008,
			uniform: 0x0040,
			storage: 0x0080,
			indirect: 0x0100,
			query: 0x0200,
		})
		expect(Object.isFrozen(entry.WGSL_USAGE)).toBe(true)
	})

	it('mirrors the GPUMapMode bits under WGSL_MAP', () => {
		expect(entry.WGSL_MAP).toStrictEqual({ read: 0x0001, write: 0x0002 })
		expect(Object.isFrozen(entry.WGSL_MAP)).toBe(true)
	})

	it('mirrors the GPUShaderStage compute bit under WGSL_STAGE', () => {
		expect(entry.WGSL_STAGE).toStrictEqual({ compute: 0x0004 })
		expect(Object.isFrozen(entry.WGSL_STAGE)).toBe(true)
	})

	it('holds a 65536-byte default slab capacity in WGSL_UNIFORM_SIZE', () => {
		expect(entry.WGSL_UNIFORM_SIZE).toBe(65_536)
	})

	it('maps f16 then subgroups to their device features in WGSL_EXTENSIONS', () => {
		expect(Object.entries(entry.WGSL_EXTENSIONS)).toStrictEqual([
			['f16', 'shader-f16'],
			['subgroups', 'subgroups'],
		])
		expect(Object.isFrozen(entry.WGSL_EXTENSIONS)).toBe(true)
	})

	it('keys WGSL_ERROR_BRAND on the global symbol registry', () => {
		expect(entry.WGSL_ERROR_BRAND).toBe(Symbol.for('@orkestrel/wgsl.WGSLError'))
	})
})
