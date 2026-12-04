import * as entry from '@src/core'
import { describe, expect, it } from 'vitest'
import { WGSLCounter } from '../../setup.js'

describe('src core entry', () => {
	it('publishes the declarations, the linker, the slab, the execution classes, and the primitives', () => {
		expect(Object.keys(entry).sort()).toStrictEqual([
			'WGSLBatch',
			'WGSLError',
			'WGSLSession',
			'WGSLSlab',
			'WGSLStatement',
			'WGSL_ACCESSES',
			'WGSL_ERROR_BRAND',
			'WGSL_ERROR_CODES',
			'WGSL_EXTENSIONS',
			'WGSL_HALF',
			'WGSL_MAP',
			'WGSL_PEAK',
			'WGSL_PLACE',
			'WGSL_SCALARS',
			'WGSL_STAGE',
			'WGSL_SUM',
			'WGSL_UNIFORM_SIZE',
			'WGSL_USAGE',
			'collectWGSLFragments',
			'computeWGSLGrid',
			'computeWGSLOffset',
			'createWGSLFragment',
			'createWGSLProgram',
			'createWGSLSession',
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

	it('freezes the 4 primitive fragments and their uses, each with no used fragment', () => {
		const fragments = [entry.WGSL_PLACE, entry.WGSL_SUM, entry.WGSL_PEAK, entry.WGSL_HALF]
		expect(fragments.map((fragment) => fragment.name)).toStrictEqual([
			'readPlace',
			'sumPartials',
			'peakPartials',
			'widenHalf',
		])
		expect(
			fragments.every((fragment) => Object.isFrozen(fragment) && Object.isFrozen(fragment.uses)),
		).toBe(true)
		expect(fragments.every((fragment) => fragment.uses.length === 0)).toBe(true)
	})

	it('gives WGSL_SUM and WGSL_PEAK a frozen subgroups variant and WGSL_PLACE and WGSL_HALF none', () => {
		expect(entry.WGSL_SUM.variant?.extension).toBe('subgroups')
		expect(entry.WGSL_PEAK.variant?.extension).toBe('subgroups')
		expect(Object.isFrozen(entry.WGSL_SUM.variant)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_PEAK.variant)).toBe(true)
		expect(Object.hasOwn(entry.WGSL_PLACE, 'variant')).toBe(false)
		expect(Object.hasOwn(entry.WGSL_HALF, 'variant')).toBe(false)
	})

	it('declares the signature each primitive fragment documents', () => {
		expect(entry.WGSL_PLACE.source).toBe(
			[
				'fn readPlace(dispatch: Dispatch) -> u32 {',
				'\treturn dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x;',
				'}',
			].join('\n'),
		)
		expect(entry.WGSL_SUM.source).toContain('var<workgroup> sumShared: array<f32, 64>;')
		expect(entry.WGSL_SUM.source).toContain(
			'fn sumPartials(invocation: Invocation, value: f32) -> f32 {',
		)
		expect(entry.WGSL_PEAK.source).toContain('var<workgroup> peakShared: array<f32, 64>;')
		expect(entry.WGSL_PEAK.source).toContain(
			'fn peakPartials(invocation: Invocation, value: f32) -> f32 {',
		)
		expect(entry.WGSL_HALF.source).toContain('fn widenHalf(bits: u32) -> f32 {')
	})

	it('keeps the retired bare identifiers out of every primitive body and variant', () => {
		const bodies = [entry.WGSL_PLACE, entry.WGSL_SUM, entry.WGSL_PEAK, entry.WGSL_HALF].flatMap(
			(fragment) => [fragment.source, fragment.variant?.source ?? ''],
		)
		const retired = [
			'fn place(',
			'fn sum(',
			'fn peak(',
			'fn widen(',
			'sums[',
			'peaks[',
			'Invocation) -> u32',
		]
		expect(bodies.filter((body) => retired.some((name) => body.includes(name)))).toStrictEqual([])
	})

	// The texts that follow are the settled alignment of the wgsl-m2-tests brief, written out by hand.
	it('holds the 3-barrier subgroup reduction in the WGSL_SUM variant', () => {
		expect(entry.WGSL_SUM.variant?.source).toBe(
			[
				'var<workgroup> sumShared: array<f32, 64>;',
				'',
				'fn sumPartials(invocation: Invocation, value: f32) -> f32 {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupAdd(value);',
				'\tsumShared[local] = select(0.0, partial, invocation.subgroup_invocation_id == 0u);',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar acc = 0.0;',
				'\t\tfor (var i = 0u; i < 64u; i += 1u) {',
				'\t\t\tacc = acc + sumShared[i];',
				'\t\t}',
				'\t\tsumShared[0] = acc;',
				'\t}',
				'\tworkgroupBarrier();',
				'\tlet total = sumShared[0];',
				'\tworkgroupBarrier();',
				'\treturn total;',
				'}',
			].join('\n'),
		)
	})

	it('holds the 3-barrier subgroup maximum in the WGSL_PEAK variant', () => {
		expect(entry.WGSL_PEAK.variant?.source).toBe(
			[
				'var<workgroup> peakShared: array<f32, 64>;',
				'',
				'fn peakPartials(invocation: Invocation, value: f32) -> f32 {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupMax(value);',
				'\tpeakShared[local] = select(-3.4028234663852886e38, partial, invocation.subgroup_invocation_id == 0u);',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar acc = -3.4028234663852886e38;',
				'\t\tfor (var i = 0u; i < 64u; i += 1u) {',
				'\t\t\tacc = max(acc, peakShared[i]);',
				'\t\t}',
				'\t\tpeakShared[0] = acc;',
				'\t}',
				'\tworkgroupBarrier();',
				'\tlet largest = peakShared[0];',
				'\tworkgroupBarrier();',
				'\treturn largest;',
				'}',
			].join('\n'),
		)
	})

	it('holds the firstLeadingBit subnormal reconstruction in WGSL_HALF', () => {
		expect(entry.WGSL_HALF.source).toBe(
			[
				'fn widenHalf(bits: u32) -> f32 {',
				'\tlet sign = (bits & 0x8000u) << 16u;',
				'\tlet exponent = (bits >> 10u) & 0x1fu;',
				'\tlet fraction = bits & 0x3ffu;',
				'\tif (exponent == 0x1fu) {',
				'\t\treturn bitcast<f32>(sign | 0x7f800000u | (fraction << 13u));',
				'\t}',
				'\tif (exponent != 0u) {',
				'\t\treturn bitcast<f32>(sign | ((exponent + 112u) << 23u) | (fraction << 13u));',
				'\t}',
				'\tif (fraction == 0u) {',
				'\t\treturn bitcast<f32>(sign);',
				'\t}',
				'\tlet top = firstLeadingBit(fraction);',
				'\treturn bitcast<f32>(sign | ((top + 103u) << 23u) | ((fraction << (23u - top)) & 0x7fffffu));',
				'}',
			].join('\n'),
		)
	})

	it('publishes createWGSLSession, which returns a WGSLSession', () => {
		const session = entry.createWGSLSession(new WGSLCounter().device)
		expect(session).toBeInstanceOf(entry.WGSLSession)
		expect(session.status).toBe('open')
	})
})
