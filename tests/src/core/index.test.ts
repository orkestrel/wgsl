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
			'WGSL_ARG_REDUCE_OPERATIONS',
			'WGSL_BFLOAT',
			'WGSL_BITONIC_ORDERS',
			'WGSL_BYTES',
			'WGSL_COMPENSATED',
			'WGSL_ERROR_BRAND',
			'WGSL_ERROR_CODES',
			'WGSL_EXTENSIONS',
			'WGSL_FLOAT',
			'WGSL_HALF',
			'WGSL_HASH',
			'WGSL_JOIN',
			'WGSL_MAP',
			'WGSL_MATH',
			'WGSL_PEAK',
			'WGSL_PLACE',
			'WGSL_REDUCE_IDENTITIES',
			'WGSL_REDUCE_OPERATIONS',
			'WGSL_RESERVED_WORDS',
			'WGSL_ROW',
			'WGSL_SCALARS',
			'WGSL_SECTION_ROLES',
			'WGSL_STAGE',
			'WGSL_SUM',
			'WGSL_TILE',
			'WGSL_TILE_SIZES',
			'WGSL_TRACE_CAPACITY',
			'WGSL_TRACE_MODES',
			'WGSL_UNIFORM_SIZE',
			'WGSL_USAGE',
			'WGSL_WELFORD',
			'WGSL_WORKGROUPS',
			'collectWGSLFragments',
			'collectWGSLSections',
			'computeWGSLGrid',
			'computeWGSLOffset',
			'createWGSLArgReduce',
			'createWGSLBitonic',
			'createWGSLBroadcast',
			'createWGSLFragment',
			'createWGSLProgram',
			'createWGSLReduce',
			'createWGSLScan',
			'createWGSLSession',
			'createWGSLStruct',
			'createWGSLTranspose',
			'isWGSLAccess',
			'isWGSLError',
			'isWGSLExtension',
			'isWGSLGrid',
			'isWGSLIdentifier',
			'isWGSLScalar',
			'narrowWGSLBFloat',
			'narrowWGSLHalf',
			'packWGSLBytes',
			'renderWGSLFragment',
			'renderWGSLProgram',
			'unpackWGSLBytes',
			'widenWGSLBFloat',
			'widenWGSLHalf',
		])
	})

	it('lists the 7 section roles in render order under a frozen WGSL_SECTION_ROLES', () => {
		expect(entry.WGSL_SECTION_ROLES).toStrictEqual([
			'enable',
			'struct',
			'dispatch',
			'invocation',
			'bindings',
			'fragment',
			'entry',
		])
		expect(Object.isFrozen(entry.WGSL_SECTION_ROLES)).toBe(true)
	})

	it('publishes frozen WGSL_TRACE_MODES and positive WGSL_TRACE_CAPACITY', () => {
		expect(entry.WGSL_TRACE_MODES).toStrictEqual(['off', 'pass', 'statement'])
		expect(Object.isFrozen(entry.WGSL_TRACE_MODES)).toBe(true)
		expect(entry.WGSL_TRACE_CAPACITY).toBe(512)
	})

	it('publishes frozen WGSL_REDUCE_OPERATIONS and WGSL_BITONIC_ORDERS lists', () => {
		expect(entry.WGSL_REDUCE_OPERATIONS).toStrictEqual(['sum', 'max', 'min', 'and', 'or'])
		expect(Object.isFrozen(entry.WGSL_REDUCE_OPERATIONS)).toBe(true)
		expect(entry.WGSL_BITONIC_ORDERS).toStrictEqual(['ascending', 'descending'])
		expect(Object.isFrozen(entry.WGSL_BITONIC_ORDERS)).toBe(true)
	})

	it('freezes the 4 Tier 2 fragments with exact signatures and no foreign bindings', () => {
		const fragments = [entry.WGSL_WELFORD, entry.WGSL_COMPENSATED, entry.WGSL_HASH, entry.WGSL_TILE]
		expect(fragments.map((fragment) => fragment.name)).toStrictEqual([
			'welford',
			'compensated',
			'hash',
			'tile',
		])
		expect(
			fragments.every(
				(fragment) =>
					Object.isFrozen(fragment) &&
					Object.isFrozen(fragment.uses) &&
					fragment.uses.length === 0 &&
					!Object.hasOwn(fragment, 'variant') &&
					!Object.hasOwn(fragment, 'workgroup'),
			),
		).toBe(true)
		const signatures = [
			[entry.WGSL_WELFORD, 'struct OnlineMoments {'],
			[entry.WGSL_WELFORD, 'fn emptyOnlineMoments() -> OnlineMoments {'],
			[
				entry.WGSL_WELFORD,
				'fn pushOnlineMoments(state: OnlineMoments, value: f32) -> OnlineMoments {',
			],
			[
				entry.WGSL_WELFORD,
				'fn mergeOnlineMoments(left: OnlineMoments, right: OnlineMoments) -> OnlineMoments {',
			],
			[entry.WGSL_COMPENSATED, 'struct CompensatedSum {'],
			[entry.WGSL_COMPENSATED, 'fn emptyCompensatedSum() -> CompensatedSum {'],
			[
				entry.WGSL_COMPENSATED,
				'fn pushCompensatedSum(state: CompensatedSum, value: f32) -> CompensatedSum {',
			],
			[
				entry.WGSL_COMPENSATED,
				'fn mergeCompensatedSum(left: CompensatedSum, right: CompensatedSum) -> CompensatedSum {',
			],
			[entry.WGSL_HASH, 'fn hashWord(value: u32) -> u32 {'],
			[entry.WGSL_HASH, 'fn hashPair(left: u32, right: u32) -> u32 {'],
			[entry.WGSL_TILE, 'fn computeTileIndex(row: u32, column: u32, side: u32) -> u32 {'],
		] as const
		expect(
			signatures.filter(([fragment, signature]) => !fragment.source.includes(signature)),
		).toStrictEqual([])
		expect(
			fragments.filter((fragment) =>
				['@group', '@binding', 'shape.', 'scratch.'].some((term) => fragment.source.includes(term)),
			),
		).toStrictEqual([])
	})

	it('freezes the 6 added fragments and their uses, each with no used fragment', () => {
		const fragments = [
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_JOIN,
			entry.WGSL_ROW,
		]
		expect(fragments.map((fragment) => fragment.name)).toStrictEqual([
			'bytes',
			'bfloat',
			'float',
			'math',
			'joinFlags',
			'sumRows',
		])
		expect(
			fragments.every((fragment) => Object.isFrozen(fragment) && Object.isFrozen(fragment.uses)),
		).toBe(true)
		expect(fragments.every((fragment) => fragment.uses.length === 0)).toBe(true)
		expect(entry.WGSL_JOIN.variant?.extension).toBe('subgroups')
		expect(Object.isFrozen(entry.WGSL_JOIN.variant)).toBe(true)
		expect(
			[entry.WGSL_BYTES, entry.WGSL_BFLOAT, entry.WGSL_FLOAT, entry.WGSL_MATH, entry.WGSL_ROW].map(
				(fragment) => Object.hasOwn(fragment, 'variant'),
			),
		).toStrictEqual([false, false, false, false, false])
	})

	it('declares the workgroup each shared-memory fragment requires and none on the others', () => {
		expect(entry.WGSL_SUM.workgroup).toBe(64)
		expect(entry.WGSL_PEAK.workgroup).toBe(64)
		expect(entry.WGSL_JOIN.workgroup).toBe(64)
		expect(entry.WGSL_ROW.workgroup).toBe(256)
		const unsized = [
			entry.WGSL_PLACE,
			entry.WGSL_HALF,
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
		]
		expect(unsized.map((fragment) => Object.hasOwn(fragment, 'workgroup'))).toStrictEqual([
			false,
			false,
			false,
			false,
			false,
			false,
		])
	})

	it('declares the signature each added fragment documents', () => {
		const signatures = [
			[entry.WGSL_BYTES, 'fn signByte(value: u32) -> i32 {'],
			[entry.WGSL_BYTES, 'fn readWordByte(word: u32, lane: u32) -> u32 {'],
			[entry.WGSL_BYTES, 'fn readWordHalf(word: u32, lane: u32) -> u32 {'],
			[entry.WGSL_BYTES, 'fn unpackSignedBytes(word: u32) -> vec4i {'],
			[entry.WGSL_BYTES, 'fn packSignedBytes(quad: vec4i) -> u32 {'],
			[entry.WGSL_BFLOAT, 'fn widenBFloat(bits: u32) -> f32 {'],
			[entry.WGSL_BFLOAT, 'fn narrowBFloat(value: f32) -> u32 {'],
			[entry.WGSL_FLOAT, 'fn narrowHalf(value: f32) -> u32 {'],
			[entry.WGSL_FLOAT, 'fn clampHalf(value: f32) -> f32 {'],
			[entry.WGSL_FLOAT, 'fn isFiniteFloat(value: f32) -> bool {'],
			[entry.WGSL_FLOAT, 'fn isNaNFloat(value: f32) -> bool {'],
			[entry.WGSL_MATH, 'struct OnlineExp {'],
			[entry.WGSL_MATH, 'fn computeLogOnePlus(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeSigmoid(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeSoftplus(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn emptyOnlineExp() -> OnlineExp {'],
			[entry.WGSL_MATH, 'fn pushOnlineExp(state: OnlineExp, value: f32) -> OnlineExp {'],
			[entry.WGSL_MATH, 'fn mergeOnlineExp(left: OnlineExp, right: OnlineExp) -> OnlineExp {'],
			[entry.WGSL_JOIN, 'var<workgroup> joinShared: array<u32, 64>;'],
			[entry.WGSL_JOIN, 'fn joinAny(invocation: Invocation, value: bool) -> bool {'],
			[entry.WGSL_JOIN, 'fn joinAll(invocation: Invocation, value: bool) -> bool {'],
			[entry.WGSL_ROW, 'var<workgroup> rowShared: array<f32, 256>;'],
			[entry.WGSL_ROW, 'fn sumRow(invocation: Invocation, value: f32) -> f32 {'],
		] as const
		expect(
			signatures.filter(([fragment, signature]) => !fragment.source.includes(signature)),
		).toStrictEqual([])
		expect(entry.WGSL_JOIN.variant?.source).toContain('subgroupAny(value)')
		expect(entry.WGSL_JOIN.variant?.source).toContain('subgroupAll(value)')
	})

	it('keeps every added fragment body free of bindings and of the uniform', () => {
		const bodies = [
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_JOIN,
			entry.WGSL_ROW,
		].flatMap((fragment) => [fragment.source, fragment.variant?.source ?? ''])
		expect(
			bodies.filter((body) =>
				['@group', '@binding', 'shape.', 'scratch.'].some((term) => body.includes(term)),
			),
		).toStrictEqual([])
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
				'\t\tvar a0 = 0.0;',
				'\t\tvar a1 = 0.0;',
				'\t\tvar a2 = 0.0;',
				'\t\tvar a3 = 0.0;',
				'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
				'\t\t\ta0 = a0 + sumShared[i];',
				'\t\t\ta1 = a1 + sumShared[i + 1u];',
				'\t\t\ta2 = a2 + sumShared[i + 2u];',
				'\t\t\ta3 = a3 + sumShared[i + 3u];',
				'\t\t}',
				'\t\tsumShared[0] = (a0 + a1) + (a2 + a3);',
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
				'\t\tvar a0 = -3.4028234663852886e38;',
				'\t\tvar a1 = -3.4028234663852886e38;',
				'\t\tvar a2 = -3.4028234663852886e38;',
				'\t\tvar a3 = -3.4028234663852886e38;',
				'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
				'\t\t\ta0 = max(a0, peakShared[i]);',
				'\t\t\ta1 = max(a1, peakShared[i + 1u]);',
				'\t\t\ta2 = max(a2, peakShared[i + 2u]);',
				'\t\t\ta3 = max(a3, peakShared[i + 3u]);',
				'\t\t}',
				'\t\tpeakShared[0] = max(max(a0, a1), max(a2, a3));',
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

	it('freezes the Tier 2 catalog constants and validates WGSL identifiers against keywords and reserved words', () => {
		expect(Object.isFrozen(entry.WGSL_WORKGROUPS)).toBe(true)
		expect(entry.WGSL_WORKGROUPS).toStrictEqual([64, 128, 256])
		expect(Object.isFrozen(entry.WGSL_TILE_SIZES)).toBe(true)
		expect(entry.WGSL_TILE_SIZES).toStrictEqual([16, 32])
		expect(Object.isFrozen(entry.WGSL_ARG_REDUCE_OPERATIONS)).toBe(true)
		expect(entry.WGSL_ARG_REDUCE_OPERATIONS).toStrictEqual(['max', 'min'])
		expect(Object.isFrozen(entry.WGSL_REDUCE_IDENTITIES)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_REDUCE_IDENTITIES.sum)).toBe(true)
		expect(entry.WGSL_REDUCE_IDENTITIES.sum.f32).toBe('0.0')
		expect(Object.isFrozen(entry.WGSL_RESERVED_WORDS)).toBe(true)
		expect(new Set(entry.WGSL_RESERVED_WORDS).size).toBe(entry.WGSL_RESERVED_WORDS.length)

		expect(entry.isWGSLIdentifier('reduceSum')).toBe(true)
		expect(entry.isWGSLIdentifier('custom_helper_2')).toBe(true)
		for (const invalid of [
			'',
			'1abc',
			'_under',
			'a-b',
			'struct',
			'fn',
			'f32',
			'class',
			'self',
			'mut',
			'static',
			'type',
			'enum',
			42,
			null,
		]) {
			expect(entry.isWGSLIdentifier(invalid)).toBe(false)
		}
	})
})
