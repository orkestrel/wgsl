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
			'WGSL_ACTIVATION',
			'WGSL_AFFINE',
			'WGSL_ARG_REDUCE_OPERATIONS',
			'WGSL_BFLOAT',
			'WGSL_BYTES',
			'WGSL_COMPENSATED',
			'WGSL_COMPLEX',
			'WGSL_COMPLEX_ALGEBRA',
			'WGSL_DOUBLE',
			'WGSL_DUAL',
			'WGSL_EFT',
			'WGSL_ERROR_BRAND',
			'WGSL_ERROR_CODES',
			'WGSL_EXTENSIONS',
			'WGSL_FLOAT',
			'WGSL_FP8',
			'WGSL_HALF',
			'WGSL_HASH',
			'WGSL_HISTOGRAM_SIZES',
			'WGSL_JOIN',
			'WGSL_LANGUAGES',
			'WGSL_MAP',
			'WGSL_MATH',
			'WGSL_MATRIX',
			'WGSL_MONOIDS',
			'WGSL_MONOID_LAYOUTS',
			'WGSL_MORTON',
			'WGSL_NORMALIZATION',
			'WGSL_ORDER',
			'WGSL_OVERRIDE_SCALARS',
			'WGSL_PEAK',
			'WGSL_PLACE',
			'WGSL_POLAR',
			'WGSL_POLAR_COEFFICIENTS',
			'WGSL_POLAR_SIZES',
			'WGSL_QUANTIZED',
			'WGSL_QUASI',
			'WGSL_QUATERNION',
			'WGSL_RANDOM',
			'WGSL_REDUCE_ELEMENTS',
			'WGSL_REDUCE_IDENTITIES',
			'WGSL_REDUCE_OPERATIONS',
			'WGSL_REDUCE_WIDTHS',
			'WGSL_RESERVED_WORDS',
			'WGSL_SCALARS',
			'WGSL_SECTION_ROLES',
			'WGSL_SORT_ORDERS',
			'WGSL_SPECIAL',
			'WGSL_STAGE',
			'WGSL_STORAGE_ELEMENTS',
			'WGSL_STORAGE_STRIDES',
			'WGSL_SUM',
			'WGSL_TILE',
			'WGSL_TILE_SIZES',
			'WGSL_TRACE_CAPACITY',
			'WGSL_TRACE_CAUSES',
			'WGSL_TRACE_MODES',
			'WGSL_UNIFORM_SIZE',
			'WGSL_USAGE',
			'WGSL_WELFORD',
			'WGSL_WORKGROUPS',
			'collectWGSLFragments',
			'collectWGSLSections',
			'computeWGSLAffine',
			'computeWGSLDecay',
			'computeWGSLErf',
			'computeWGSLErfc',
			'computeWGSLFourier',
			'computeWGSLGelu',
			'computeWGSLGeluTanh',
			'computeWGSLGrid',
			'computeWGSLHadamard',
			'computeWGSLInverseErf',
			'computeWGSLLogGamma',
			'computeWGSLNormalizationScale',
			'computeWGSLOffset',
			'computeWGSLPhilox',
			'computeWGSLPolar',
			'computeWGSLSilu',
			'computeWGSLSwiglu',
			'createWGSLArgReduce',
			'createWGSLBroadcast',
			'createWGSLButterfly',
			'createWGSLCompact',
			'createWGSLFourier',
			'createWGSLFragment',
			'createWGSLHadamard',
			'createWGSLHistogram',
			'createWGSLMonoidReduce',
			'createWGSLMonoidScan',
			'createWGSLPairSort',
			'createWGSLPartition',
			'createWGSLPermute',
			'createWGSLPolar',
			'createWGSLProgram',
			'createWGSLRadixRank',
			'createWGSLReduce',
			'createWGSLScan',
			'createWGSLSegmentedReduce',
			'createWGSLSegmentedScan',
			'createWGSLSession',
			'createWGSLSort',
			'createWGSLStruct',
			'createWGSLTranspose',
			'decodeWGSLDouble',
			'decodeWGSLFloatOrder',
			'decodeWGSLMorton2',
			'decodeWGSLMorton3',
			'divideWGSLComplex',
			'encodeWGSLDouble',
			'encodeWGSLFloatOrder',
			'encodeWGSLMorton2',
			'encodeWGSLMorton3',
			'invertWGSLMatrix3',
			'isWGSLAccess',
			'isWGSLError',
			'isWGSLExtension',
			'isWGSLFloatPair',
			'isWGSLGrid',
			'isWGSLIdentifier',
			'isWGSLLanguage',
			'isWGSLOverrideScalar',
			'isWGSLScalar',
			'isWGSLStorageElement',
			'multiplyWGSLQuaternion',
			'narrowWGSLBFloat',
			'narrowWGSLE4M3',
			'narrowWGSLE5M2',
			'narrowWGSLHalf',
			'packWGSLSignedBytes',
			'readWGSLUnalignedWord',
			'renderWGSLFragment',
			'renderWGSLMonoidShuffle',
			'renderWGSLProgram',
			'resolveWGSLVariant',
			'rotateWGSLVector',
			'sampleWGSLHalton',
			'sampleWGSLPlastic2',
			'sampleWGSLSobol2',
			'unpackWGSLQ4KScale',
			'unpackWGSLQ5Code',
			'unpackWGSLQ6KQuad',
			'unpackWGSLSignedBytes',
			'unpackWGSLUnsignedBytes',
			'widenWGSLBFloat',
			'widenWGSLE4M3',
			'widenWGSLE5M2',
			'widenWGSLHalf',
		])
	})

	it('lists the 9 section roles in render order under a frozen WGSL_SECTION_ROLES', () => {
		expect(entry.WGSL_SECTION_ROLES).toStrictEqual([
			'requires',
			'enable',
			'override',
			'struct',
			'dispatch',
			'invocation',
			'bindings',
			'fragment',
			'entry',
		])
		expect(Object.isFrozen(entry.WGSL_SECTION_ROLES)).toBe(true)
	})

	it('publishes frozen WGSL_TRACE_MODES, WGSL_TRACE_CAUSES, and positive WGSL_TRACE_CAPACITY', () => {
		expect(entry.WGSL_TRACE_MODES).toStrictEqual(['off', 'pass', 'statement'])
		expect(Object.isFrozen(entry.WGSL_TRACE_MODES)).toBe(true)
		expect(entry.WGSL_TRACE_CAUSES).toStrictEqual([
			'copy',
			'clear',
			'write',
			'read',
			'flush',
			'statement',
			'submit',
		])
		expect(Object.isFrozen(entry.WGSL_TRACE_CAUSES)).toBe(true)
		expect(entry.WGSL_TRACE_CAPACITY).toBe(512)
	})

	it('publishes frozen schema tuples for operations, elements, widths, orders, monoids, languages, and overrides', () => {
		expect(entry.WGSL_REDUCE_OPERATIONS).toStrictEqual([
			'sum',
			'max',
			'min',
			'and',
			'or',
			'xor',
			'mul',
		])
		expect(entry.WGSL_REDUCE_ELEMENTS).toStrictEqual(['u32', 'i32', 'f32', 'vec2f', 'vec4f'])
		expect(entry.WGSL_REDUCE_WIDTHS).toStrictEqual([2, 4, 8, 16, 32, 64, 128, 256])
		expect(entry.WGSL_HISTOGRAM_SIZES).toStrictEqual([16, 32, 64, 128, 256])
		expect(entry.WGSL_SORT_ORDERS).toStrictEqual(['ascending', 'descending'])
		expect(entry.WGSL_MONOIDS).toStrictEqual(['exp', 'moments', 'compensated', 'affine', 'decay'])
		expect(entry.WGSL_LANGUAGES).toStrictEqual(['packed_4x8_integer_dot_product', 'subgroup_id'])
		expect(entry.WGSL_OVERRIDE_SCALARS).toStrictEqual(['bool', 'u32', 'i32', 'f32'])
		expect(Object.isFrozen(entry.WGSL_REDUCE_OPERATIONS)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_HISTOGRAM_SIZES)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_SORT_ORDERS)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_MONOIDS)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_STORAGE_ELEMENTS)).toBe(true)
		expect(Object.isFrozen(entry.WGSL_STORAGE_STRIDES)).toBe(true)
	})

	it('freezes the 7 general math and compute fragments with exact signatures and no foreign bindings', () => {
		const fragments = [
			entry.WGSL_WELFORD,
			entry.WGSL_COMPENSATED,
			entry.WGSL_HASH,
			entry.WGSL_TILE,
			entry.WGSL_ORDER,
			entry.WGSL_EFT,
			entry.WGSL_RANDOM,
		]
		expect(fragments.map((fragment) => fragment.name)).toStrictEqual([
			'welford',
			'compensated',
			'hash',
			'tile',
			'order',
			'eft',
			'random',
		])
		expect(
			fragments.every(
				(fragment) =>
					Object.isFrozen(fragment) &&
					Object.isFrozen(fragment.uses) &&
					Object.isFrozen(fragment.variants) &&
					fragment.uses.length === 0 &&
					fragment.variants.length === 0 &&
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
			[entry.WGSL_TILE, 'fn swizzleTileIndex(row: u32, column: u32, side: u32) -> u32 {'],
			[entry.WGSL_ORDER, 'fn encodeFloatOrder(value: f32) -> u32 {'],
			[entry.WGSL_ORDER, 'fn decodeFloatOrder(bits: u32) -> f32 {'],
			[entry.WGSL_ORDER, 'fn encodeSignedOrder(value: i32) -> u32 {'],
			[entry.WGSL_ORDER, 'fn decodeSignedOrder(bits: u32) -> i32 {'],
			[entry.WGSL_EFT, 'struct FloatPair {'],
			[entry.WGSL_EFT, 'fn computeExactSum(left: f32, right: f32) -> FloatPair {'],
			[entry.WGSL_EFT, 'fn computeOrderedSum(left: f32, right: f32) -> FloatPair {'],
			[entry.WGSL_EFT, 'fn splitFloat(value: f32) -> FloatPair {'],
			[entry.WGSL_EFT, 'fn computeExactProduct(left: f32, right: f32) -> FloatPair {'],
			[entry.WGSL_RANDOM, 'fn computePhilox(counter: vec4u, key: vec2u) -> vec4u {'],
			[entry.WGSL_RANDOM, 'fn computeUnitFloat(bits: u32) -> f32 {'],
			[entry.WGSL_RANDOM, 'fn computeOpenFloat(bits: u32) -> f32 {'],
			[entry.WGSL_RANDOM, 'fn sampleNormalPair(u0: u32, u1: u32) -> vec2f {'],
			[entry.WGSL_RANDOM, 'fn sampleExponential(bits: u32) -> f32 {'],
			[entry.WGSL_RANDOM, 'fn sampleGumbel(bits: u32) -> f32 {'],
			[entry.WGSL_RANDOM, 'fn narrowStochasticHalf(value: f32, random: u32) -> u32 {'],
			[entry.WGSL_RANDOM, 'fn narrowStochasticBFloat(value: f32, random: u32) -> u32 {'],
		] as const
		expect(
			signatures.filter(([fragment, signature]) => !fragment.source.includes(signature)),
		).toStrictEqual([])
		expect(
			fragments.filter((fragment) =>
				['@group', '@binding', 'shape.', 'scratch.', 'fma('].some((term) =>
					fragment.source.includes(term),
				),
			),
		).toStrictEqual([])
	})

	it('freezes the 5 numeric and voting fragments with exact signatures and variants', () => {
		const fragments = [
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_JOIN,
		]
		expect(fragments.map((fragment) => fragment.name)).toStrictEqual([
			'bytes',
			'bfloat',
			'float',
			'math',
			'joinFlags',
		])
		expect(
			fragments.every(
				(fragment) =>
					Object.isFrozen(fragment) &&
					Object.isFrozen(fragment.uses) &&
					Object.isFrozen(fragment.variants) &&
					fragment.uses.length === 0,
			),
		).toBe(true)
		expect(entry.WGSL_BYTES.variants).toHaveLength(1)
		expect(entry.WGSL_BYTES.variants[0]?.languages).toStrictEqual([
			'packed_4x8_integer_dot_product',
		])
		expect(entry.WGSL_JOIN.variants).toHaveLength(1)
		expect(entry.WGSL_JOIN.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(entry.WGSL_JOIN.variants[0]?.linear).toBe(true)
		expect(Object.isFrozen(entry.WGSL_JOIN.variants[0])).toBe(true)
		expect(
			[entry.WGSL_BFLOAT, entry.WGSL_FLOAT, entry.WGSL_MATH].map(
				(fragment) => fragment.variants.length,
			),
		).toStrictEqual([0, 0, 0])
	})

	it('declares the workgroup each shared-memory fragment requires and none on the others', () => {
		expect(entry.WGSL_SUM.workgroup).toBe(64)
		expect(entry.WGSL_PEAK.workgroup).toBe(64)
		expect(entry.WGSL_JOIN.workgroup).toBe(64)
		const unsized = [
			entry.WGSL_PLACE,
			entry.WGSL_HALF,
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_ORDER,
			entry.WGSL_EFT,
			entry.WGSL_RANDOM,
		]
		expect(unsized.every((fragment) => !Object.hasOwn(fragment, 'workgroup'))).toBe(true)
	})

	it('declares every documented WGSL signature across bytes, bfloat, float, math, and join', () => {
		const signatures = [
			[entry.WGSL_BYTES, 'fn signByte(value: u32) -> i32 {'],
			[entry.WGSL_BYTES, 'fn readWordByte(word: u32, lane: u32) -> u32 {'],
			[entry.WGSL_BYTES, 'fn readWordHalf(word: u32, lane: u32) -> u32 {'],
			[entry.WGSL_BYTES, 'fn unpackSignedBytes(word: u32) -> vec4i {'],
			[entry.WGSL_BYTES, 'fn packSignedBytes(quad: vec4i) -> u32 {'],
			[entry.WGSL_BYTES, 'fn unpackSignedNibbles(word: u32) -> vec4i {'],
			[entry.WGSL_BYTES, 'fn unpackUnsignedNibbles(word: u32) -> vec4u {'],
			[entry.WGSL_BYTES, 'fn packNibbles(quad: vec4u) -> u32 {'],
			[entry.WGSL_BYTES, 'fn dotSignedBytes(left: u32, right: u32) -> i32 {'],
			[entry.WGSL_BYTES, 'fn dotUnsignedBytes(left: u32, right: u32) -> u32 {'],
			[entry.WGSL_BFLOAT, 'fn widenBFloat(bits: u32) -> f32 {'],
			[entry.WGSL_BFLOAT, 'fn narrowBFloat(value: f32) -> u32 {'],
			[entry.WGSL_BFLOAT, 'fn widenBFloatPair(word: u32) -> vec2f {'],
			[entry.WGSL_BFLOAT, 'fn narrowBFloatPair(values: vec2f) -> u32 {'],
			[entry.WGSL_FLOAT, 'fn narrowHalf(value: f32) -> u32 {'],
			[entry.WGSL_FLOAT, 'fn clampHalf(value: f32) -> f32 {'],
			[entry.WGSL_FLOAT, 'fn clampHalfQuad(value: vec4f) -> vec4f {'],
			[entry.WGSL_FLOAT, 'fn isFiniteFloat(value: f32) -> bool {'],
			[entry.WGSL_FLOAT, 'fn isNaNFloat(value: f32) -> bool {'],
			[entry.WGSL_MATH, 'struct OnlineExp {'],
			[entry.WGSL_MATH, 'struct OnlineNorm {'],
			[entry.WGSL_MATH, 'fn computeLogOnePlus(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeExpMinusOne(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeHypot(left: f32, right: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeLogAddExp(left: f32, right: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeLogOneMinusExp(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeSigmoid(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn computeSoftplus(value: f32) -> f32 {'],
			[entry.WGSL_MATH, 'fn emptyOnlineExp() -> OnlineExp {'],
			[entry.WGSL_MATH, 'fn pushOnlineExp(state: OnlineExp, value: f32) -> OnlineExp {'],
			[entry.WGSL_MATH, 'fn mergeOnlineExp(left: OnlineExp, right: OnlineExp) -> OnlineExp {'],
			[entry.WGSL_MATH, 'fn emptyOnlineNorm() -> OnlineNorm {'],
			[entry.WGSL_MATH, 'fn pushOnlineNorm(state: OnlineNorm, value: f32) -> OnlineNorm {'],
			[entry.WGSL_MATH, 'fn mergeOnlineNorm(left: OnlineNorm, right: OnlineNorm) -> OnlineNorm {'],
			[entry.WGSL_MATH, 'fn finishOnlineNorm(state: OnlineNorm) -> f32 {'],
			[entry.WGSL_JOIN, 'struct JoinSlot {'],
			[entry.WGSL_JOIN, 'var<workgroup> joinShared: JoinSlot;'],
			[entry.WGSL_JOIN, 'fn joinAny(invocation: Invocation, value: bool) -> bool {'],
			[entry.WGSL_JOIN, 'fn joinAll(invocation: Invocation, value: bool) -> bool {'],
		] as const
		expect(
			signatures.filter(([fragment, signature]) => !fragment.source.includes(signature)),
		).toStrictEqual([])
		expect(entry.WGSL_JOIN.variants[0]?.source).toContain('subgroupAny(value)')
		expect(entry.WGSL_JOIN.variants[0]?.source).toContain('subgroupAll(value)')
		expect(entry.WGSL_BYTES.variants[0]?.source).toContain('dot4I8Packed')
		expect(entry.WGSL_BYTES.variants[0]?.source).toContain('dot4U8Packed')
	})

	it('keeps every shipped fragment body and variant free of bindings and of the uniform', () => {
		const bodies = [
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_JOIN,
			entry.WGSL_ORDER,
			entry.WGSL_EFT,
			entry.WGSL_RANDOM,
		].flatMap((fragment) => [
			fragment.source,
			...fragment.variants.map((variant) => variant.source),
		])
		expect(
			bodies.filter((body) =>
				['@group', '@binding', 'shape.', 'scratch.'].some((term) => body.includes(term)),
			),
		).toStrictEqual([])
	})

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
			fragments.every(
				(fragment) =>
					Object.isFrozen(fragment) &&
					Object.isFrozen(fragment.uses) &&
					Object.isFrozen(fragment.variants) &&
					fragment.uses.length === 0,
			),
		).toBe(true)
	})

	it('gives WGSL_SUM and WGSL_PEAK a frozen subgroups variant and WGSL_PLACE and WGSL_HALF none', () => {
		expect(entry.WGSL_SUM.variants).toHaveLength(1)
		expect(entry.WGSL_SUM.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(entry.WGSL_PEAK.variants).toHaveLength(1)
		expect(entry.WGSL_PEAK.variants[0]?.extensions).toStrictEqual(['subgroups'])
		expect(Object.isFrozen(entry.WGSL_SUM.variants[0])).toBe(true)
		expect(Object.isFrozen(entry.WGSL_PEAK.variants[0])).toBe(true)
		expect(entry.WGSL_PLACE.variants).toHaveLength(0)
		expect(entry.WGSL_HALF.variants).toHaveLength(0)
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
			(fragment) => [fragment.source, ...fragment.variants.map((variant) => variant.source)],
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

	it('holds the 3-barrier subgroup reduction in the WGSL_SUM variant', () => {
		expect(entry.WGSL_SUM.variants[0]?.source).toBe(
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
		expect(entry.WGSL_PEAK.variants[0]?.source).toBe(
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

	it('freezes the catalog constants and validates WGSL identifiers against all 438 reserved words', () => {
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
		expect(entry.WGSL_RESERVED_WORDS).toHaveLength(438)
		expect(new Set(entry.WGSL_RESERVED_WORDS).size).toBe(438)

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
			'storage',
			'uniform',
			'Dispatch',
			'Invocation',
			'length',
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

	it('freezes the 9 Tier 2 mathematical and numerical fragments with exact uses, ratified signatures, and zero fma calls', () => {
		const tier2 = [
			entry.WGSL_DOUBLE,
			entry.WGSL_SPECIAL,
			entry.WGSL_COMPLEX_ALGEBRA,
			entry.WGSL_COMPLEX,
			entry.WGSL_QUATERNION,
			entry.WGSL_DUAL,
			entry.WGSL_MATRIX,
			entry.WGSL_MORTON,
			entry.WGSL_FP8,
			entry.WGSL_QUASI,
			entry.WGSL_ACTIVATION,
			entry.WGSL_AFFINE,
			entry.WGSL_POLAR,
		]
		expect(tier2.map((fragment) => fragment.name)).toStrictEqual([
			'double',
			'special',
			'complexAlgebra',
			'complex',
			'quaternion',
			'dual',
			'matrix',
			'morton',
			'fp8',
			'quasi',
			'activation',
			'affine',
			'polar',
		])
		expect(
			tier2.every(
				(fragment) =>
					Object.isFrozen(fragment) &&
					Object.isFrozen(fragment.uses) &&
					Object.isFrozen(fragment.variants) &&
					fragment.variants.length === 0 &&
					!Object.hasOwn(fragment, 'workgroup'),
			),
		).toBe(true)
		expect(entry.WGSL_DOUBLE.uses).toStrictEqual([entry.WGSL_EFT])
		expect(entry.WGSL_SPECIAL.uses).toStrictEqual([entry.WGSL_EFT, entry.WGSL_DOUBLE])
		expect(entry.WGSL_COMPLEX_ALGEBRA.uses).toStrictEqual([])
		expect(entry.WGSL_COMPLEX.uses).toStrictEqual([
			entry.WGSL_COMPLEX_ALGEBRA,
			entry.WGSL_MATH,
			entry.WGSL_SPECIAL,
		])
		expect(entry.WGSL_QUATERNION.uses).toStrictEqual([])
		expect(entry.WGSL_DUAL.uses).toStrictEqual([entry.WGSL_MATH])
		expect(entry.WGSL_MATRIX.uses).toStrictEqual([])
		expect(entry.WGSL_MORTON.uses).toStrictEqual([])
		expect(entry.WGSL_FP8.uses).toStrictEqual([])
		expect(entry.WGSL_QUASI.uses).toStrictEqual([])
		expect(entry.WGSL_ACTIVATION.uses).toStrictEqual([entry.WGSL_MATH, entry.WGSL_SPECIAL])
		expect(entry.WGSL_AFFINE.uses).toStrictEqual([])
		expect(entry.WGSL_POLAR.uses).toStrictEqual([])

		const signatures = [
			[entry.WGSL_DOUBLE, 'fn normalizeDouble(pair: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn negateDouble(value: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn addDouble(left: FloatPair, right: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn subtractDouble(left: FloatPair, right: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn multiplyDouble(left: FloatPair, right: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn divideDouble(left: FloatPair, right: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn computeDoubleSqrt(value: FloatPair) -> FloatPair {'],
			[entry.WGSL_DOUBLE, 'fn compareDouble(left: FloatPair, right: FloatPair) -> i32 {'],
			[entry.WGSL_SPECIAL, 'fn computeErf(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeErfc(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeInverseErf(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeLogGamma(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeGamma(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeLogBeta(left: f32, right: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeSinc(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeSinPi(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeCosPi(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeBesselZero(value: f32) -> f32 {'],
			[entry.WGSL_SPECIAL, 'fn computeScaledBesselZero(value: f32) -> f32 {'],
			[entry.WGSL_COMPLEX_ALGEBRA, 'fn conjugateComplex(value: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX_ALGEBRA, 'fn multiplyComplex(left: vec2f, right: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX_ALGEBRA, 'fn divideComplex(left: vec2f, right: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX, 'struct ComplexPair {'],
			[entry.WGSL_COMPLEX, 'fn computeComplexSqrt(value: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX, 'fn computeComplexExp(value: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX, 'fn computeComplexLog(value: vec2f) -> vec2f {'],
			[entry.WGSL_COMPLEX, 'fn computeTwiddle(index: u32, count: u32, inverse: bool) -> vec2f {'],
			[
				entry.WGSL_COMPLEX,
				'fn computeRadixButterfly(even: vec2f, odd: vec2f, twiddle: vec2f) -> ComplexPair {',
			],
			[entry.WGSL_QUATERNION, 'fn conjugateQuaternion(value: vec4f) -> vec4f {'],
			[entry.WGSL_QUATERNION, 'fn invertQuaternion(value: vec4f) -> vec4f {'],
			[entry.WGSL_QUATERNION, 'fn multiplyQuaternion(left: vec4f, right: vec4f) -> vec4f {'],
			[entry.WGSL_QUATERNION, 'fn rotateVector(rotation: vec4f, vector: vec3f) -> vec3f {'],
			[entry.WGSL_QUATERNION, 'fn buildAxisQuaternion(axis: vec3f, angle: f32) -> vec4f {'],
			[
				entry.WGSL_QUATERNION,
				'fn interpolateQuaternion(start: vec4f, end: vec4f, factor: f32) -> vec4f {',
			],
			[entry.WGSL_QUATERNION, 'fn computeRotationMatrix(rotation: vec4f) -> mat3x3f {'],
			[entry.WGSL_DUAL, 'fn multiplyDual(left: vec2f, right: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn divideDual(left: vec2f, right: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualSqrt(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualExp(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualLog(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualPow(base: vec2f, exponent: f32) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualSin(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualCos(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualSigmoid(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualSilu(value: vec2f) -> vec2f {'],
			[entry.WGSL_DUAL, 'fn computeDualTanh(value: vec2f) -> vec2f {'],
			[entry.WGSL_ACTIVATION, 'fn computeSilu(value: f32) -> f32 {'],
			[entry.WGSL_ACTIVATION, 'fn computeSiluGradient(value: f32, grad: f32) -> f32 {'],
			[entry.WGSL_ACTIVATION, 'fn computeSwiglu(gate: f32, value: f32) -> f32 {'],
			[
				entry.WGSL_ACTIVATION,
				'fn computeSwigluGradient(gate: f32, value: f32, grad: f32) -> vec2f {',
			],
			[entry.WGSL_ACTIVATION, 'fn computeGelu(value: f32) -> f32 {'],
			[entry.WGSL_ACTIVATION, 'fn computeGeluTanh(value: f32) -> f32 {'],
			[entry.WGSL_ACTIVATION, 'fn computeSigmoidGradient(value: f32, grad: f32) -> f32 {'],
			[entry.WGSL_AFFINE, 'struct AffineState {'],
			[entry.WGSL_AFFINE, 'fn emptyAffineState() -> AffineState {'],
			[
				entry.WGSL_AFFINE,
				'fn mergeAffineState(left: AffineState, right: AffineState) -> AffineState {',
			],
			[entry.WGSL_AFFINE, 'struct DecayState {'],
			[entry.WGSL_AFFINE, 'fn emptyDecayState() -> DecayState {'],
			[
				entry.WGSL_AFFINE,
				'fn mergeDecayState(left: DecayState, right: DecayState) -> DecayState {',
			],
			[entry.WGSL_POLAR, 'fn computePolarCoefficients(stage: u32) -> vec3f {'],
			[entry.WGSL_POLAR, 'fn orthogonalizeMatrix2(matrix: mat2x2f, stages: u32) -> mat2x2f {'],
			[entry.WGSL_POLAR, 'fn orthogonalizeMatrix3(matrix: mat3x3f, stages: u32) -> mat3x3f {'],
			[entry.WGSL_POLAR, 'fn orthogonalizeMatrix4(matrix: mat4x4f, stages: u32) -> mat4x4f {'],
			[entry.WGSL_MATRIX, 'fn invertMatrix2(matrix: mat2x2f) -> mat2x2f {'],
			[entry.WGSL_MATRIX, 'fn invertMatrix3(matrix: mat3x3f) -> mat3x3f {'],
			[entry.WGSL_MATRIX, 'fn invertMatrix4(matrix: mat4x4f) -> mat4x4f {'],
			[entry.WGSL_MATRIX, 'fn solveMatrix3(matrix: mat3x3f, vector: vec3f) -> vec3f {'],
			[entry.WGSL_MATRIX, 'fn factorCholesky3(matrix: mat3x3f) -> mat3x3f {'],
			[entry.WGSL_MORTON, 'fn encodeMorton2(point: vec2u) -> u32 {'],
			[entry.WGSL_MORTON, 'fn decodeMorton2(code: u32) -> vec2u {'],
			[entry.WGSL_MORTON, 'fn encodeMorton3(point: vec3u) -> u32 {'],
			[entry.WGSL_MORTON, 'fn decodeMorton3(code: u32) -> vec3u {'],
			[entry.WGSL_FP8, 'fn widenE4M3(bits: u32) -> f32 {'],
			[entry.WGSL_FP8, 'fn narrowE4M3(value: f32) -> u32 {'],
			[entry.WGSL_FP8, 'fn widenE4M3Quad(word: u32) -> vec4f {'],
			[entry.WGSL_FP8, 'fn narrowE4M3Quad(values: vec4f) -> u32 {'],
			[entry.WGSL_FP8, 'fn widenE5M2(bits: u32) -> f32 {'],
			[entry.WGSL_FP8, 'fn narrowE5M2(value: f32) -> u32 {'],
			[entry.WGSL_FP8, 'fn widenE5M2Quad(word: u32) -> vec4f {'],
			[entry.WGSL_FP8, 'fn narrowE5M2Quad(values: vec4f) -> u32 {'],
			[entry.WGSL_QUASI, 'fn sampleVanDerCorput(index: u32) -> f32 {'],
			[entry.WGSL_QUASI, 'fn sampleHalton(index: u32, base: u32) -> f32 {'],
			[entry.WGSL_QUASI, 'fn samplePlastic2(index: u32) -> vec2f {'],
			[entry.WGSL_QUASI, 'fn samplePlastic3(index: u32) -> vec3f {'],
			[entry.WGSL_QUASI, 'fn sampleSobol2(index: u32) -> vec2f {'],
		] as const
		expect(
			signatures.filter(([fragment, signature]) => !fragment.source.includes(signature)),
		).toStrictEqual([])
		expect(entry.WGSL_COMPLEX.source).not.toContain('computeComplexMagnitude')
		expect(entry.WGSL_SPECIAL.source).not.toContain('computeNormalizedSinc')
		expect(entry.WGSL_RANDOM.source).toContain('f32(bits >> 8u) * 5.960464477539063e-8;')
		expect(entry.WGSL_QUASI.source).toContain('>> 8u')
		expect(entry.WGSL_QUASI.source).toContain('5.960464477539063e-8')
		expect(entry.WGSL_QUASI.source).not.toContain('2.3283064')
		expect(entry.WGSL_QUASI.source).toContain('min(sum, bitcast<f32>(0x3f7fffffu))')

		const allShipped = [
			entry.WGSL_PLACE,
			entry.WGSL_SUM,
			entry.WGSL_PEAK,
			entry.WGSL_HALF,
			entry.WGSL_BYTES,
			entry.WGSL_BFLOAT,
			entry.WGSL_FLOAT,
			entry.WGSL_MATH,
			entry.WGSL_JOIN,
			entry.WGSL_WELFORD,
			entry.WGSL_COMPENSATED,
			entry.WGSL_HASH,
			entry.WGSL_TILE,
			entry.WGSL_ORDER,
			entry.WGSL_EFT,
			entry.WGSL_RANDOM,
			...tier2,
		]
		const allBodies = allShipped.flatMap((fragment) => [
			fragment.source,
			...fragment.variants.map((variant) => variant.source),
		])
		expect(
			allBodies.filter((body) =>
				['@group', '@binding', 'shape.', 'scratch.', 'fma('].some((term) => body.includes(term)),
			),
		).toStrictEqual([])

		const reserved = new Set(entry.WGSL_RESERVED_WORDS)
		const collisions = tier2.flatMap((fragment) => [
			...(reserved.has(fragment.name) ? [`${fragment.name}:fragment`] : []),
			...[...fragment.source.matchAll(/\b(?:fn|struct|let|var)\s+([A-Za-z_]\w*)/gu)]
				.map((match) => match[1] ?? '')
				.filter((identifier) => reserved.has(identifier))
				.map((identifier) => `${fragment.name}:${identifier}`),
		])
		expect(collisions).toStrictEqual([])

		expect(Object.isFrozen(entry.WGSL_MONOID_LAYOUTS)).toBe(true)
		for (const monoid of entry.WGSL_MONOIDS) {
			const layout = entry.WGSL_MONOID_LAYOUTS[monoid]
			expect(Object.isFrozen(layout)).toBe(true)
			expect(Object.isFrozen(layout.fields)).toBe(true)
			expect(layout.fields.length).toBeGreaterThanOrEqual(2)
		}
		expect(Object.isFrozen(entry.WGSL_POLAR_COEFFICIENTS)).toBe(true)
		expect(entry.WGSL_POLAR_COEFFICIENTS.every((row) => Object.isFrozen(row))).toBe(true)
		expect(Object.isFrozen(entry.WGSL_POLAR_SIZES)).toBe(true)
	})
})
