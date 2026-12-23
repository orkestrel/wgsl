import type * as WGSLCore from '@src/core'
import { requireValue } from '@orkestrel/test'
import {
	computeWGSLAffine,
	computeWGSLDecay,
	computeWGSLErf,
	computeWGSLErfc,
	computeWGSLFourier,
	computeWGSLGelu,
	computeWGSLGeluTanh,
	computeWGSLHadamard,
	computeWGSLInverseErf,
	computeWGSLLogGamma,
	computeWGSLPhilox,
	computeWGSLPolar,
	computeWGSLSilu,
	computeWGSLSwiglu,
	createWGSLArgReduce,
	createWGSLBroadcast,
	createWGSLButterfly,
	createWGSLCompact,
	createWGSLFourier,
	createWGSLFragment,
	createWGSLHadamard,
	createWGSLHistogram,
	createWGSLMonoidReduce,
	createWGSLMonoidScan,
	createWGSLPairSort,
	createWGSLPartition,
	createWGSLPermute,
	createWGSLPolar,
	createWGSLProgram,
	createWGSLRadixRank,
	createWGSLReduce,
	createWGSLScan,
	createWGSLSegmentedReduce,
	createWGSLSegmentedScan,
	createWGSLSort,
	createWGSLStruct,
	createWGSLTranspose,
	decodeWGSLDouble,
	decodeWGSLFloatOrder,
	decodeWGSLMorton2,
	decodeWGSLMorton3,
	divideWGSLComplex,
	encodeWGSLDouble,
	encodeWGSLFloatOrder,
	encodeWGSLMorton2,
	encodeWGSLMorton3,
	invertWGSLMatrix3,
	isWGSLFloatPair,
	multiplyWGSLQuaternion,
	narrowWGSLBFloat,
	narrowWGSLE4M3,
	narrowWGSLE5M2,
	narrowWGSLHalf,
	packWGSLSignedBytes,
	renderWGSLFragment,
	renderWGSLProgram,
	rotateWGSLVector,
	sampleWGSLHalton,
	sampleWGSLPlastic2,
	sampleWGSLSobol2,
	unpackWGSLSignedBytes,
	WGSL_ACTIVATION,
	WGSL_ARG_REDUCE_OPERATIONS,
	WGSL_BFLOAT,
	WGSL_BYTES,
	WGSL_COMPENSATED,
	WGSL_COMPLEX,
	WGSL_COMPLEX_ALGEBRA,
	WGSL_DOUBLE,
	WGSL_DUAL,
	WGSL_EFT,
	WGSL_FLOAT,
	WGSL_FP8,
	WGSL_HASH,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_MATRIX,
	WGSL_MONOIDS,
	WGSL_MORTON,
	WGSL_NORMALIZATION,
	WGSL_ORDER,
	WGSL_POLAR,
	WGSL_QUANTIZED,
	WGSL_QUASI,
	WGSL_QUATERNION,
	WGSL_RANDOM,
	WGSL_REDUCE_OPERATIONS,
	WGSL_SCALARS,
	WGSL_SORT_ORDERS,
	WGSL_SPECIAL,
	WGSL_TILE,
	WGSL_TILE_SIZES,
	WGSL_USAGE,
	WGSL_WELFORD,
	WGSL_WORKGROUPS,
	computeWGSLNormalizationScale,
	readWGSLUnalignedWord,
	unpackWGSLQ4KScale,
	unpackWGSLQ5Code,
	unpackWGSLQ6KQuad,
	unpackWGSLUnsignedBytes,
	widenWGSLBFloat,
	widenWGSLE4M3,
	widenWGSLE5M2,
} from '@src/core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	computeWGSLFloats,
	computeWGSLSequence,
	computeWGSLWelfordReference,
	computeWGSLWords,
	hashWGSLPairReference,
	hashWGSLWordReference,
	WGSL_BFLOAT_WORDS,
	WGSL_BROKEN_MARKER,
	WGSL_BROKEN_PROGRAM,
	WGSL_BYTES_WORDS,
	WGSL_FLOAT_WORDS,
	WGSL_HALF_CASES,
	WGSL_JOIN_CASES,
	WGSL_JOIN_SEED,
	WGSL_MATH_VALUES,
	WGSL_ROW_WORDS,
	WGSL_SUM_WORDS,
} from '../../setup.js'
import type { createDawnCounter } from '../../setupServices.js'
import {
	createDawnComposedRun,
	createDawnDevice,
	createDawnDiamondRun,
	createDawnJoinRun,
	createDawnMegaRun,
	createDawnWideRun,
	DAWN_BARRIER_RUN,
	DAWN_BFLOAT_RUN,
	DAWN_BROKEN_RUN,
	DAWN_BYTES_RUN,
	DAWN_CORE,
	DAWN_DIVERGENT_RUN,
	DAWN_FAULT_RUN,
	DAWN_FLOAT_RUN,
	DAWN_FLUSH_RUN,
	DAWN_GATED_RUN,
	DAWN_HALF_RUN,
	DAWN_LONG_RUN,
	DAWN_MATH_RUN,
	DAWN_ONLINE_RUN,
	DAWN_PEAK_RUN,
	DAWN_PLACE_RUN,
	DAWN_POINTER_RUN,
	DAWN_POOL_RUN,
	DAWN_REWRITE_RUN,
	DAWN_ROW_RUN,
	DAWN_SLICE_RUN,
	DAWN_SPLIT_RUN,
	DAWN_STEADY_RUN,
	DAWN_SUM_RUN,
	DAWN_WRITE_RUN,
	DawnSuite,
	evaluateDawnFaults,
	evaluateDawnProgram,
	executeDawnPlan,
	installDawnScenarios,
	readDawnScope,
	readDawnTrigonometry,
} from '../../setupServices.js'

const DAWN_SUITE = new DawnSuite()
const DAWN_CREATIONS: readonly string[] = Object.freeze([
	'createBuffer',
	'createBindGroup',
	'createShaderModule',
	'createComputePipeline',
	'createComputePipelineAsync',
])
// The queue calls whose order shows where a write made while a batch is open lands among its submissions.
const DAWN_QUEUE_ORDER: readonly string[] = Object.freeze(['queue.writeBuffer', 'queue.submit'])
const DOUBLE_FLOAT_ULP_BAR = 2 * 2 ** -48

// Measures IEEE-754 f32 ULP distance between a GPU u32 bit pattern and a Float64 reference.
function measureFloatUlp(gotBits: number, expected: number): number {
	const rounded = Math.fround(expected)
	const expectedBits = requireValue(computeWGSLWords([rounded])[0])
	if (Number.isNaN(expected)) {
		return (gotBits & 0x7fff_ffff) > 0x7f80_0000 ? 0 : Number.POSITIVE_INFINITY
	}
	if ((gotBits & 0x7fff_ffff) > 0x7f80_0000) return Number.POSITIVE_INFINITY
	if (!Number.isFinite(rounded)) {
		return gotBits === expectedBits ? 0 : Number.POSITIVE_INFINITY
	}
	if ((gotBits & 0x7fff_ffff) === 0 && (expectedBits & 0x7fff_ffff) === 0) return 0
	const gotOrd = (gotBits & 0x8000_0000) !== 0 ? -(gotBits & 0x7fff_ffff) : gotBits
	const expOrd = (expectedBits & 0x8000_0000) !== 0 ? -(expectedBits & 0x7fff_ffff) : expectedBits
	return Math.abs(gotOrd - expOrd)
}

function computeSinPiReference(value: number): number {
	if (!Number.isFinite(value)) return Number.NaN
	if (value === 0) return value
	const sign = value < 0 ? -1 : 1
	const ax = Math.abs(value)
	const mod = ax - 2 * Math.floor(ax * 0.5)
	if (mod === 0 || mod === 1) return sign < 0 ? -0 : 0
	if (mod === 0.5) return sign
	if (mod === 1.5) return -sign
	if (mod < 0.5) return sign * Math.sin(Math.PI * mod)
	if (mod < 1) return sign * Math.sin(Math.PI * (1 - mod))
	if (mod < 1.5) return -sign * Math.sin(Math.PI * (mod - 1))
	return -sign * Math.sin(Math.PI * (2 - mod))
}

function computeCosPiReference(value: number): number {
	if (!Number.isFinite(value)) return Number.NaN
	const ax = Math.abs(value)
	const mod = ax - 2 * Math.floor(ax * 0.5)
	if (mod === 0) return 1
	if (mod === 1) return -1
	if (mod === 0.5 || mod === 1.5) return 0
	if (mod < 0.5) return Math.cos(Math.PI * mod)
	if (mod < 1) return -Math.sin(Math.PI * (mod - 0.5))
	if (mod < 1.5) return -Math.cos(Math.PI * (mod - 1))
	return Math.sin(Math.PI * (mod - 1.5))
}

function computeGammaReference(value: number): number {
	if (Number.isNaN(value)) return Number.NaN
	if (value === Number.POSITIVE_INFINITY) return Number.POSITIVE_INFINITY
	if (value === Number.NEGATIVE_INFINITY) return Number.NaN
	if (value === 0) return Object.is(value, -0) ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY
	if (value < 0 && Math.floor(value) === value) return Number.NaN
	if (value > 0) {
		return value > 171.6 ? Number.POSITIVE_INFINITY : Math.exp(computeWGSLLogGamma(value))
	}
	const sp = computeSinPiReference(value)
	if (value < -170) return sp < 0 ? -0 : 0
	return Math.PI / (sp * Math.exp(computeWGSLLogGamma(1 - value)))
}

function computeStirlingResidual(value: number): number {
	const inv = 1 / value
	const inv2 = inv * inv
	return inv * (1 / 12 + inv2 * (-1 / 360 + inv2 * (1 / 1260 - inv2 / 1680)))
}

function computeLogBetaReference(left: number, right: number): number {
	if (Number.isNaN(left) || Number.isNaN(right)) return Number.NaN
	if (left <= 0 || right <= 0) return Number.NaN
	if (!Number.isFinite(left) || !Number.isFinite(right)) return Number.NEGATIVE_INFINITY
	const p = Math.min(left, right)
	const q = Math.max(left, right)
	if (p < 1e-15) return Math.log1p(p / q) - Math.log(p)
	if (q >= 1e6) {
		const ratio = p / q
		const log1pRatio = Math.log1p(ratio)
		if (p >= 14) {
			const corr =
				computeStirlingResidual(p) + computeStirlingResidual(q) - computeStirlingResidual(p + q)
			return (
				0.5 * Math.log(2 * Math.PI) -
				0.5 * Math.log(q) +
				(p - 0.5) * (Math.log(ratio) - log1pRatio) -
				q * log1pRatio +
				corr
			)
		}
		const ratioDiff =
			ratio < 1e-4
				? q * ratio * ratio * (0.5 - ratio * (1 / 3 - ratio * (0.25 - ratio * 0.2)))
				: p - q * log1pRatio
		const corr = computeStirlingResidual(q) - computeStirlingResidual(q + p)
		return computeWGSLLogGamma(p) - p * Math.log(q) + ratioDiff - (p - 0.5) * log1pRatio + corr
	}
	return computeWGSLLogGamma(p) + computeWGSLLogGamma(q) - computeWGSLLogGamma(p + q)
}

function computeComplexSqrtReference(re: number, im: number): readonly [number, number] {
	const mag = Math.hypot(re, im)
	if (re >= 0) {
		const realPart = Math.sqrt(0.5 * (mag + re))
		return [realPart, im === 0 ? 0 : im / (2 * realPart)]
	}
	const imagAbs = Math.sqrt(0.5 * (mag - re))
	const imagPart = im < 0 || Object.is(im, -0) ? -imagAbs : imagAbs
	return [Math.abs(im) / (2 * imagAbs), imagPart]
}

function computeComplexLogReference(re: number, im: number): readonly [number, number] {
	return [Math.log(Math.hypot(re, im)), Math.atan2(im, re)]
}

function computeSincReference(value: number): number {
	if (Number.isNaN(value)) return Number.NaN
	if (!Number.isFinite(value)) return 0
	if (value === 0) return 1
	return Math.sin(value) / value
}

function computeBesselSeries(ax: number): number {
	const u = 0.25 * ax * ax
	const [sum] = Array.from({ length: 80 }, (_, index) => index + 1).reduce<
		readonly [acc: number, term: number]
	>(
		([acc, term], k) => {
			const next = (term * u) / (k * k)
			return [acc + next, next]
		},
		[1, 1],
	)
	return sum
}

function computeScaledBesselReference(value: number): number {
	if (Number.isNaN(value)) return Number.NaN
	if (!Number.isFinite(value)) return 0
	if (value === 0) return 1
	const ax = Math.abs(value)
	if (ax <= 25) return Math.exp(-ax) * computeBesselSeries(ax)
	const inv8x = 1 / (8 * ax)
	const [sum] = Array.from({ length: 40 }, (_, index) => index + 1).reduce<
		readonly [acc: number, term: number, stopped: boolean]
	>(
		([acc, term, stopped], k) => {
			if (stopped) return [acc, term, true]
			const next = (term * (2 * k - 1) * (2 * k - 1) * inv8x) / k
			if (next > term) return [acc, term, true]
			return [acc + next, next, false]
		},
		[1, 1, false],
	)
	return sum / Math.sqrt(2 * Math.PI * ax)
}

function computeBesselReference(value: number): number {
	if (Number.isNaN(value)) return Number.NaN
	if (!Number.isFinite(value)) return Number.POSITIVE_INFINITY
	if (value === 0) return 1
	const ax = Math.abs(value)
	if (ax > 92) return Number.POSITIVE_INFINITY
	if (ax <= 25) return computeBesselSeries(ax)
	return computeScaledBesselReference(ax) * Math.exp(ax)
}

// Returns the f32 whose 32 bits are the complement of the bits of `value`.
function complementFloat(value: number): number {
	const word = requireValue(computeWGSLWords([value])[0])
	return requireValue(computeWGSLFloats([~word >>> 0])[0])
}

// Searches the f32 words in [start, end) for each value whose bits complement the bits of its companion.
function findComplementaryFloats(
	start: number,
	end: number,
	pair: (value: number) => number,
): readonly number[] {
	const floats = new Float32Array(2)
	const words = new Uint32Array(floats.buffer)
	const found: number[] = []
	for (let word = start; word < end; word += 1) {
		words[0] = word
		const value = requireValue(floats[0])
		floats[1] = pair(value)
		if ((requireValue(words[0]) ^ requireValue(words[1])) === -1) found.push(value)
	}
	return found
}

// Runs the 6 f32 operations of `computeExactSum`, each rounded once.
function computeExactSumReference(left: number, right: number): readonly [number, number] {
	const sum = Math.fround(left + right)
	const delta = Math.fround(sum - left)
	const lost = Math.fround(left - Math.fround(sum - delta))
	return [sum, Math.fround(lost + Math.fround(right - delta))]
}

function computeOrderedSumReference(left: number, right: number): readonly [number, number] {
	const sum = Math.fround(left + right)
	return [sum, Math.fround(right - Math.fround(sum - left))]
}

function computeCompensatedReference(left: number, right: number): readonly [number, number] {
	const [large, small] = Math.abs(left) >= Math.abs(right) ? [left, right] : [right, left]
	const total = Math.fround(left + right)
	return [total, Math.fround(Math.fround(large - total) + small)]
}

function computeDoubleSumReference(
	left: readonly [number, number],
	right: readonly [number, number],
): readonly [number, number] {
	const heads = computeExactSumReference(left[0], right[0])
	if (!Number.isFinite(heads[0])) return [heads[0], 0]
	const tails = computeExactSumReference(left[1], right[1])
	const middle = computeExactSumReference(heads[0], Math.fround(heads[1] + tails[0]))
	if (!Number.isFinite(middle[0])) return [middle[0], 0]
	const sum = computeExactSumReference(middle[0], Math.fround(tails[1] + middle[1]))
	return Number.isFinite(sum[0]) ? sum : [sum[0], 0]
}

function computeSegmentedScanReference(
	values: readonly number[],
	heads: readonly boolean[],
	combine: (left: number, right: number) => number,
	identity: number,
	exclusive: boolean,
): readonly number[] {
	const inclusive = values.reduce<readonly number[]>((acc, value, index) => {
		const isHead = index === 0 || requireValue(heads[index])
		return [...acc, isHead ? value : combine(requireValue(acc[index - 1]), value)]
	}, [])
	if (!exclusive) return inclusive
	return values.map((_, index) => {
		const isHead = index === 0 || requireValue(heads[index])
		return isHead ? identity : requireValue(inclusive[index - 1])
	})
}

function computeSegmentedReduceReference<T>(
	values: readonly T[],
	heads: readonly boolean[],
	combine: (left: T, right: T) => T,
): ReadonlyArray<{ readonly value: T; readonly valid: boolean }> {
	const count = values.length
	return values.map((value, index) => {
		const isHead = index === 0 || requireValue(heads[index])
		if (!isHead) return { value, valid: false }
		const nextHead = heads.findIndex((flag, pos) => pos > index && flag)
		const end = nextHead === -1 ? count : nextHead
		const total = values.slice(index + 1, end).reduce((acc, item) => combine(acc, item), value)
		return { value: total, valid: true }
	})
}

function computeRadixRankReference(
	digits: readonly number[],
): ReadonlyArray<{ readonly offset: number; readonly rank: number; readonly count: number }> {
	const masked = digits.map((digit) => digit & 15)
	const counts = Array.from({ length: 16 }, (_, bin) => masked.filter((d) => d === bin).length)
	const bases = counts.reduce<readonly number[]>(
		(acc, _, bin) => [
			...acc,
			bin === 0 ? 0 : requireValue(acc[bin - 1]) + requireValue(counts[bin - 1]),
		],
		[],
	)
	return masked.map((digit, lane) => {
		const rank = masked.slice(0, lane).filter((other) => other === digit).length
		return {
			offset: requireValue(bases[digit]) + rank,
			rank,
			count: requireValue(counts[lane & 15]),
		}
	})
}

function measureMaxFloatUlp(words: readonly number[], refs: readonly number[]): number {
	return Math.max(...words.map((word, index) => measureFloatUlp(word, requireValue(refs[index]))))
}

function measureMaxAbsError(actual: readonly number[], expected: readonly number[]): number {
	return Math.max(...expected.map((value, index) => Math.abs(requireValue(actual[index]) - value)))
}

function sortPartitionedFloatsReference(
	words: readonly number[],
	width: number,
	order: 'ascending' | 'descending',
): readonly number[] {
	const partitions = words.length / width
	return Array.from({ length: partitions }, (_, part) => {
		const slice = words.slice(part * width, (part + 1) * width)
		return [...slice]
			.toSorted((left, right) => {
				const leftIsNaN = (left & 0x7fff_ffff) > 0x7f80_0000
				const rightIsNaN = (right & 0x7fff_ffff) > 0x7f80_0000
				if (leftIsNaN && rightIsNaN) return 0
				if (leftIsNaN) return 1
				if (rightIsNaN) return -1
				const leftKey = ((left & 0x8000_0000) !== 0 ? left ^ 0xffff_ffff : left ^ 0x8000_0000) >>> 0
				const rightKey =
					((right & 0x8000_0000) !== 0 ? right ^ 0xffff_ffff : right ^ 0x8000_0000) >>> 0
				return order === 'ascending' ? leftKey - rightKey : rightKey - leftKey
			})
			.map((word) => ((word & 0x7fff_ffff) > 0x7f80_0000 ? 0x7fc0_0000 : word))
	}).flat()
}

function sortPartitionedPairsReference(
	words: readonly number[],
	indices: readonly number[],
	width: number,
	order: 'ascending' | 'descending',
): ReadonlyArray<{ readonly word: number; readonly index: number }> {
	const partitions = words.length / width
	return Array.from({ length: partitions }, (_, part) => {
		const items = Array.from({ length: width }, (_item, lane) => ({
			word: requireValue(words[part * width + lane]),
			index: requireValue(indices[part * width + lane]),
		}))
		return [...items].toSorted((left, right) => {
			const leftIsNaN = (left.word & 0x7fff_ffff) > 0x7f80_0000
			const rightIsNaN = (right.word & 0x7fff_ffff) > 0x7f80_0000
			if (leftIsNaN && rightIsNaN) return left.index - right.index
			if (leftIsNaN) return 1
			if (rightIsNaN) return -1
			const leftCanon = (left.word & 0x7fff_ffff) === 0 ? 0 : left.word
			const rightCanon = (right.word & 0x7fff_ffff) === 0 ? 0 : right.word
			const leftKey =
				((leftCanon & 0x8000_0000) !== 0 ? leftCanon ^ 0xffff_ffff : leftCanon ^ 0x8000_0000) >>> 0
			const rightKey =
				((rightCanon & 0x8000_0000) !== 0 ? rightCanon ^ 0xffff_ffff : rightCanon ^ 0x8000_0000) >>>
				0
			if (leftKey !== rightKey) {
				return order === 'ascending' ? leftKey - rightKey : rightKey - leftKey
			}
			return left.index - right.index
		})
	}).flat()
}

describe('Dawn execution', () => {
	beforeAll(async () => {
		const { page } = await DAWN_SUITE.start()
		await installDawnScenarios(page)
	})

	afterAll(() => DAWN_SUITE.destroy())

	describe('each primitive compiled alone', () => {
		it('writes places 1 to 6 across a two-axis grid through WGSL_PLACE', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_PLACE_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(requireValue(result.batches[0]).reads).toStrictEqual([[1, 2, 3, 4, 5, 6]])
		})

		it('hands every invocation the 62 tree total of WGSL_SUM_WORDS rather than the 31 sequential total', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_SUM_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [words] = requireValue(result.batches[0]).reads
			expect(computeWGSLSequence(computeWGSLFloats(WGSL_SUM_WORDS))).toBe(31)
			expect(computeWGSLFloats(requireValue(words))).toStrictEqual(
				Array.from({ length: 64 }, () => 62),
			)
		})

		it('hands every invocation the 17.5 maximum through WGSL_PEAK', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_PEAK_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [words] = requireValue(result.batches[0]).reads
			expect(computeWGSLFloats(requireValue(words))).toStrictEqual(
				Array.from({ length: 64 }, () => 17.5),
			)
		})

		it('widens zeros, subnormals, normals, infinities, and NaN payloads exactly through WGSL_HALF', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_HALF_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(requireValue(result.batches[0]).reads).toStrictEqual([
				WGSL_HALF_CASES.map(([, bits]) => bits),
			])
		})

		it('unpacks and repacks signed bytes and half words bit-identically through WGSL_BYTES', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_BYTES_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_BYTES_WORDS.length
			expect(words.slice(count, count * 2)).toStrictEqual(
				WGSL_BYTES_WORDS.map((word) => ((word << 24) >> 24) >>> 0),
			)
			expect(words.slice(count * 2, count * 3)).toStrictEqual(
				WGSL_BYTES_WORDS.map((word, index) => (word >>> ((index & 3) * 8)) & 0xff),
			)
			expect(words.slice(count * 3, count * 4)).toStrictEqual(
				WGSL_BYTES_WORDS.map((word, index) => (word >>> ((index & 1) * 16)) & 0xffff),
			)
			expect(words.slice(count * 4, count * 8)).toStrictEqual(
				WGSL_BYTES_WORDS.flatMap((word) => unpackWGSLSignedBytes(word).map((value) => value >>> 0)),
			)
			expect(words.slice(count * 8, count * 9)).toStrictEqual(
				WGSL_BYTES_WORDS.map((word) => packWGSLSignedBytes(unpackWGSLSignedBytes(word))),
			)
		})

		it('widens and narrows bfloat16 words bit-identically against widenWGSLBFloat and narrowWGSLBFloat', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_BFLOAT_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_BFLOAT_WORDS.length
			const widened = words.slice(count, count * 2)
			const narrowed = words.slice(count * 2, count * 3)
			expect(widened).toStrictEqual(WGSL_BFLOAT_WORDS.map((word) => ((word & 0xffff) << 16) >>> 0))
			const finiteIndices = WGSL_BFLOAT_WORDS.flatMap((word, index) =>
				(word & 0x7fff) <= 0x7f80 ? [index] : [],
			)
			expect(
				finiteIndices.map((index) => computeWGSLFloats([requireValue(widened[index])])[0]),
			).toStrictEqual(
				finiteIndices.map((index) =>
					Math.fround(widenWGSLBFloat(requireValue(WGSL_BFLOAT_WORDS[index]) & 0xffff)),
				),
			)
			expect(narrowed).toStrictEqual(
				WGSL_BFLOAT_WORDS.map((word) =>
					(word & 0x7fff_ffff) > 0x7f80_0000
						? ((word >>> 16) | 0x0040) >>> 0
						: narrowWGSLBFloat(requireValue(computeWGSLFloats([word])[0])),
				),
			)
		})

		it('narrows f32 words and clamps half ranges while keeping NaN patterns through WGSL_FLOAT', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_FLOAT_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_FLOAT_WORDS.length
			const narrowed = words.slice(count, count * 2)
			const clamped = words.slice(count * 2, count * 3)
			const flags = words.slice(count * 3, count * 4)
			for (const [index, word] of WGSL_FLOAT_WORDS.entries()) {
				const magnitude = word & 0x7fff_ffff
				const expectedHalf =
					magnitude > 0x7f80_0000
						? (((word >>> 16) & 0x8000) | 0x7e00 | ((magnitude >>> 13) & 0x3ff)) >>> 0
						: narrowWGSLHalf(requireValue(computeWGSLFloats([word])[0]))
				expect(narrowed[index]).toBe(expectedHalf)
				const expectedClamp =
					magnitude > 0x477f_e000 && magnitude <= 0x7f80_0000
						? ((word & 0x8000_0000) | 0x477f_e000) >>> 0
						: word
				expect(clamped[index]).toBe(expectedClamp)
				const expectedFinite = (word & 0x7f80_0000) !== 0x7f80_0000 ? 1 : 0
				const expectedNaN = (word & 0x7f80_0000) === 0x7f80_0000 && (word & 0x7f_ffff) !== 0 ? 2 : 0
				expect(flags[index]).toBe(expectedFinite | expectedNaN)
			}
		})

		it('keeps computeLogOnePlus compensation un-folded and tracks sigmoid, softplus, and OnlineExp', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_MATH_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_MATH_VALUES.length
			const logOnePlus = computeWGSLFloats(words.slice(count, count * 2))
			const plainLog = computeWGSLFloats(words.slice(count * 2, count * 3))
			const sigmoid = computeWGSLFloats(words.slice(count * 3, count * 4))
			const softplus = computeWGSLFloats(words.slice(count * 4, count * 5))
			const inputs = computeWGSLWords(WGSL_MATH_VALUES)
			expect(words.slice(count, count + 4)).toStrictEqual(inputs.slice(0, 4))
			expect(words[count + 4]).not.toBe(words[count * 2 + 4])
			expect(words[count + 5]).not.toBe(words[count * 2 + 5])
			expect(plainLog[4]).not.toBe(logOnePlus[4])
			expect(plainLog[5]).not.toBe(logOnePlus[5])
			const validLogIndices = WGSL_MATH_VALUES.flatMap((value, index) =>
				value > -1 ? [index] : [],
			)
			expect(
				validLogIndices.map(
					(index) =>
						Math.abs(
							requireValue(logOnePlus[index]) - Math.log1p(requireValue(WGSL_MATH_VALUES[index])),
						) < 1e-5,
				),
			).toStrictEqual(validLogIndices.map(() => true))
			expect(
				WGSL_MATH_VALUES.map(
					(value, index) =>
						Math.abs(requireValue(sigmoid[index]) - 1 / (1 + Math.exp(-value))) < 1e-5,
				),
			).toStrictEqual(WGSL_MATH_VALUES.map(() => true))
			expect(
				WGSL_MATH_VALUES.map((value, index) =>
					value > 20
						? softplus[index] === Math.fround(value)
						: Math.abs(requireValue(softplus[index]) - Math.log1p(Math.exp(value))) < 1e-5,
				),
			).toStrictEqual(WGSL_MATH_VALUES.map(() => true))

			const online = await evaluateDawnProgram(page, DAWN_ONLINE_RUN)
			expect(online.failure).toBeUndefined()
			expect(online.error).toBeUndefined()
			const state = requireValue(requireValue(online.batches[0]).reads[0])
			const floats = computeWGSLFloats(state.slice(4, 16))
			expect(state[4]).toBe(computeWGSLWords([-3.4028234663852886e38])[0])
			expect(floats.slice(1)).toStrictEqual([0, 2, 1, 2, 2, 3, 1, 3, 1, 2, 3])
		})

		it('reduces all 8 rows of 32 lanes across a 256-invocation workgroup in tree order through createWGSLReduce width 32', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_ROW_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const rowFloats = computeWGSLFloats(WGSL_ROW_WORDS)
			for (let row = 0; row < 8; row += 1) {
				expect(computeWGSLSequence(rowFloats.slice(row * 32, row * 32 + 32))).toBe(15 * (row + 1))
			}
			expect(computeWGSLFloats(words)).toStrictEqual(
				Array.from({ length: 256 }, (_, index) => 30 * ((index >> 5) + 1)),
			)
		})

		it('returns uniform joinAny and joinAll votes ahead of an early return and barrier with subgroups off', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, createDawnJoinRun(false))
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_JOIN_CASES.length
			const votes = count * 64
			expect(words.slice(votes, votes + count * 2)).toStrictEqual(
				WGSL_JOIN_CASES.flatMap((row) => [
					row.some((value) => value !== 0) ? 1 : 0,
					row.every((value) => value !== 0) ? 1 : 0,
				]),
			)
			expect(words.slice(votes + count * 2, votes + count * 3)).toStrictEqual(
				WGSL_JOIN_CASES.map((row) => (row.every((value) => value !== 0) ? WGSL_JOIN_SEED : 1)),
			)
		})

		it('returns uniform joinAny and joinAll votes through the subgroups variant when supported', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature the variant needs',
			)
			const result = await evaluateDawnProgram(page, createDawnJoinRun(true), ['subgroups'])
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const words = requireValue(requireValue(result.batches[0]).reads[0])
			const count = WGSL_JOIN_CASES.length
			const votes = count * 64
			expect(words.slice(votes, votes + count * 2)).toStrictEqual(
				WGSL_JOIN_CASES.flatMap((row) => [
					row.some((value) => value !== 0) ? 1 : 0,
					row.every((value) => value !== 0) ? 1 : 0,
				]),
			)
			expect(words.slice(votes + count * 2, votes + count * 3)).toStrictEqual(
				WGSL_JOIN_CASES.map((row) => (row.every((value) => value !== 0) ? WGSL_JOIN_SEED : 1)),
			)
		})

		it('compiles all 64-invocation shipped fragments in one program with subgroups off and on', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			const plain = await evaluateDawnProgram(page, createDawnMegaRun(false))
			expect(plain.failure).toBeUndefined()
			expect(plain.error).toBeUndefined()
			expect(requireValue(plain.batches[0]).reads).toStrictEqual([
				Array.from({ length: 64 }, () => 64),
			])
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature the variant needs',
			)
			const active = await evaluateDawnProgram(page, createDawnMegaRun(true), ['subgroups'])
			expect(active.failure).toBeUndefined()
			expect(active.error).toBeUndefined()
			expect(requireValue(active.batches[0]).reads).toStrictEqual([
				Array.from({ length: 64 }, () => 64),
			])
		})

		it('compiles all 256-invocation shipped fragments in one program with subgroups off and on', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			const plain = await evaluateDawnProgram(page, createDawnWideRun(false))
			expect(plain.failure).toBeUndefined()
			expect(plain.error).toBeUndefined()
			expect(requireValue(plain.batches[0]).reads).toStrictEqual([
				Array.from({ length: 256 }, () => 32),
			])
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature the variant needs',
			)
			const active = await evaluateDawnProgram(page, createDawnWideRun(true), ['subgroups'])
			expect(active.failure).toBeUndefined()
			expect(active.error).toBeUndefined()
			expect(requireValue(active.batches[0]).reads).toStrictEqual([
				Array.from({ length: 256 }, () => 32),
			])
		})
	})

	describe('composed programs with subgroups off and on', () => {
		it('sums widened halves in the WGSL_HALF and WGSL_SUM diamond with subgroups off', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, createDawnDiamondRun(false))
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(
				computeWGSLFloats(requireValue(requireValue(result.batches[0]).reads[0])),
			).toStrictEqual(Array.from({ length: 64 }, (_, index) => 48 - (index % 4) * 0.5))
		})

		it('sums widened halves in the diamond through the subgroups variant', async ({ skip }) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature the variant needs',
			)
			const result = await evaluateDawnProgram(page, createDawnDiamondRun(true), ['subgroups'])
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const values = computeWGSLFloats(requireValue(requireValue(result.batches[0]).reads[0]))
			expect(values.slice(0, 4)).toStrictEqual([48, 47.5, 47, 46.5])
		})

		it('writes each workgroup maximum at its place through WGSL_PEAK and WGSL_PLACE with subgroups off', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, createDawnComposedRun(false))
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(
				computeWGSLFloats(requireValue(requireValue(result.batches[0]).reads[0])),
			).toStrictEqual([17.5, -4])
		})

		it('writes each workgroup maximum through the WGSL_PEAK subgroups variant', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature the variant needs',
			)
			const result = await evaluateDawnProgram(page, createDawnComposedRun(true), ['subgroups'])
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(
				computeWGSLFloats(requireValue(requireValue(result.batches[0]).reads[0])),
			).toStrictEqual([17.5, -4])
		})
	})

	describe('steady dispatch and slab flush', () => {
		it('creates no buffer, bind group, module, or pipeline across 100 warm dispatches in one coalesced pass', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_STEADY_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const steady = requireValue(result.batches[1]).calls
			expect(steady.filter((call) => DAWN_CREATIONS.includes(call))).toStrictEqual([])
			expect(steady.filter((call) => call === 'pass.dispatchWorkgroups')).toHaveLength(100)
			expect(steady.filter((call) => call === 'pass.setPipeline')).toHaveLength(1)
			expect(steady.filter((call) => call === 'pass.setBindGroup')).toHaveLength(101)
			expect(steady.filter((call) => call === 'queue.submit')).toHaveLength(1)
			expect(requireValue(result.batches[2]).reads).toStrictEqual([[101]])
		})

		it('flushes a 512-byte slab mid-batch and accumulates all 10 dispatches', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_FLUSH_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [batch] = result.batches
			expect(requireValue(batch).reads).toStrictEqual([[55]])
			expect(
				requireValue(batch).calls.filter((call) => call === 'queue.submit').length,
			).toBeGreaterThan(1)
		})

		it('accumulates 300 dispatches in one batch across at least 2 flushes of a 32,768-byte slab', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_LONG_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const batch = requireValue(result.batches[0])
			expect(batch.reads).toStrictEqual([[45_150]])
			expect(batch.calls.filter((call) => call === 'pass.dispatchWorkgroups')).toHaveLength(300)
			expect(batch.calls.filter((call) => call === 'queue.submit').length).toBeGreaterThanOrEqual(3)
		})
	})

	describe('writes made while a batch is open', () => {
		it('lands a writeBuffer made before the submission ahead of the dispatch that reads it', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_WRITE_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const batch = requireValue(result.batches[0])
			expect(batch.reads).toStrictEqual([[105]])
			expect(batch.calls.filter((call) => DAWN_QUEUE_ORDER.includes(call))).toStrictEqual([
				'queue.writeBuffer',
				'queue.writeBuffer',
				'queue.submit',
			])
		})

		it('lands a writeBuffer made after a flush between the flushed dispatches and the final ones', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_REWRITE_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const batch = requireValue(result.batches[0])
			expect(batch.reads).toStrictEqual([[102]])
			expect(batch.calls.filter((call) => DAWN_QUEUE_ORDER.includes(call))).toStrictEqual([
				'queue.writeBuffer',
				'queue.submit',
				'queue.writeBuffer',
				'queue.writeBuffer',
				'queue.submit',
			])
		})
	})

	describe('staging reads', () => {
		it('resolves 4 reads to distinct copies and reuses all 4 pooled staging buffers across batches', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_POOL_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [first, second] = result.batches
			const expected = [0, 16, 32, 48].map((start) =>
				Array.from({ length: 16 }, (_, index) => start + index + 1),
			)
			expect(requireValue(first).reads).toStrictEqual(expected)
			expect(requireValue(first).distinct).toBe(true)
			expect(requireValue(first).calls.filter((call) => call === 'createBuffer')).toHaveLength(4)
			expect(requireValue(second).reads).toStrictEqual(expected)
			expect(requireValue(second).distinct).toBe(true)
			expect(requireValue(second).calls.filter((call) => call === 'createBuffer')).toHaveLength(0)
		})
	})

	describe('uniform dispatch builtins, workgroup pointers, and batch copy and clear', () => {
		it('compiles readPlace(dispatch) ahead of an early return and a barrier loop and writes each place its loop passes', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_BARRIER_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			expect(requireValue(result.batches[0]).reads).toStrictEqual([[1, 2, 99, 0, 0, 0]])
		})

		it('refuses a barrier past a return on local_invocation_index with COMPILE', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_DIVERGENT_RUN)
			expect(requireValue(result.failure, 'the COMPILE failure').code).toBe('COMPILE')
			expect(result.batches).toStrictEqual([])
		})

		it('refuses an invocation-gated barrier inside a fragment with COMPILE attributed to that fragment', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_SPLIT_RUN)
			const failure = requireValue(result.failure, 'the COMPILE failure')
			expect(failure.code).toBe('COMPILE')
			expect(failure.context).toMatchObject({
				name: 'split',
				role: 'fragment',
				fragment: 'splitBarrier',
			})
			expect(failure.context?.['local']).toBeGreaterThan(0)
			expect(failure.context?.['line']).toBeGreaterThan(0)
			expect(failure.context?.['column']).toBeGreaterThan(0)
			expect(result.batches).toStrictEqual([])
		})

		it('refuses an invocation-gated barrier inside the entry with COMPILE attributed to entry', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_GATED_RUN)
			const failure = requireValue(result.failure, 'the COMPILE failure')
			expect(failure.code).toBe('COMPILE')
			expect(failure.context).toMatchObject({ name: 'gated', role: 'entry' })
			expect(failure.context?.['local']).toBeGreaterThan(0)
			expect('fragment' in (failure.context ?? {})).toBe(false)
			expect(result.batches).toStrictEqual([])
		})

		it('takes a ptr<workgroup, f32> in an entry beside WGSL_SUM and WGSL_PLACE storage and hands every value the 2080 total', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_POINTER_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [words] = requireValue(result.batches[0]).reads
			expect(computeWGSLFloats(requireValue(words))).toStrictEqual(
				Array.from({ length: 64 }, () => 2080),
			)
		})

		it('reads two dispatch slices and two cleared slices through one copy-coalesced readout in one read', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_SLICE_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const batch = requireValue(result.batches[0])
			expect(batch.reads).toStrictEqual([
				[100, 101, 102, 103, 200, 201, 202, 203, 0, 0, 0, 0, 0, 0, 0, 0],
			])
			expect(batch.calls.filter((call) => call === 'encoder.clearBuffer')).toHaveLength(2)
			expect(batch.calls.filter((call) => call === 'encoder.beginComputePass')).toHaveLength(1)
			expect(batch.calls.filter((call) => call === 'encoder.copyBufferToBuffer')).toHaveLength(4)
			expect(batch.calls.filter((call) => call === 'queue.submit')).toHaveLength(1)
		})
	})

	describe('rendered fragment compilation on Dawn', () => {
		it('compiles and executes renderWGSLFragment(WGSL_MATH) beside a standalone entry', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const code = [
					renderWGSLFragment(WGSL_MATH),
					'@group(0) @binding(0) var<storage, read_write> out: array<f32>;',
					'',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tlet pushed = pushOnlineExp(emptyOnlineExp(), 1e35);',
					'\tout[0] = computeSigmoid(0.0);',
					'\tout[1] = pushed.peak;',
					'\tout[2] = pushed.mass;',
					'}',
				].join('\n')
				const result = await executeDawnPlan(device, {
					code,
					layouts: [[{ type: 'storage', dynamic: false, minimum: 12 }]],
					buffers: [{ size: 12, usage: WGSL_USAGE.storage | WGSL_USAGE.source }],
					groups: [{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 12 }] }],
					offsets: [],
					submissions: [
						{
							writes: [],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 0, offset: 0, count: 3 }],
				})
				expect(result.error).toBeUndefined()
				expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
				expect(computeWGSLFloats(requireValue(result.reads[0]))).toStrictEqual([
					0.5,
					Math.fround(1e35),
					1,
				])
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})

		it('compiles and executes renderWGSLFragment(WGSL_JOIN) beside a 64-invocation entry', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const code = [
					renderWGSLFragment(WGSL_JOIN),
					'@group(0) @binding(0) var<storage, read_write> out: array<u32>;',
					'',
					'@compute @workgroup_size(64)',
					'fn main(invocation: Invocation) {',
					'\tlet anyHit = joinAny(invocation, invocation.local_invocation_index == 63u);',
					'\tlet allHit = joinAll(invocation, true);',
					'\tif (invocation.local_invocation_index == 0u) {',
					'\t\tout[0] = select(0u, 1u, anyHit);',
					'\t\tout[1] = select(0u, 1u, allHit);',
					'\t}',
					'}',
				].join('\n')
				const result = await executeDawnPlan(device, {
					code,
					layouts: [[{ type: 'storage', dynamic: false, minimum: 8 }]],
					buffers: [{ size: 8, usage: WGSL_USAGE.storage | WGSL_USAGE.source }],
					groups: [{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 8 }] }],
					offsets: [],
					submissions: [
						{
							writes: [],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 0, offset: 0, count: 2 }],
				})
				expect(result.error).toBeUndefined()
				expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
				expect(result.reads).toStrictEqual([[1, 1]])
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})

		it('compiles and executes WGSL_WELFORD standalone with empty, push, merge, and non-power-of-two vectors', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const samples = [1.1, 2.3, -0.7, 4.9, 100.25, 100.75]
				const code = [
					renderWGSLFragment(WGSL_WELFORD),
					'@group(0) @binding(0) var<storage, read> src: array<f32>;',
					'@group(0) @binding(1) var<storage, read_write> out: array<f32>;',
					'',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tlet e = emptyOnlineMoments();',
					'\tvar full = emptyOnlineMoments();',
					'\tfull = pushOnlineMoments(full, 2.0);',
					'\tfull = pushOnlineMoments(full, 4.0);',
					'\tfull = pushOnlineMoments(full, 6.0);',
					'\tfull = pushOnlineMoments(full, 8.0);',
					'\tvar left = emptyOnlineMoments();',
					'\tleft = pushOnlineMoments(left, 2.0);',
					'\tleft = pushOnlineMoments(left, 4.0);',
					'\tvar right = emptyOnlineMoments();',
					'\tright = pushOnlineMoments(right, 6.0);',
					'\tright = pushOnlineMoments(right, 8.0);',
					'\tlet merged = mergeOnlineMoments(left, right);',
					'\tlet fromEmptyLeft = mergeOnlineMoments(e, right);',
					'\tlet fromEmptyRight = mergeOnlineMoments(left, e);',
					'\tvar np = emptyOnlineMoments();',
					'\tfor (var i = 0u; i < 6u; i += 1u) {',
					'\t\tnp = pushOnlineMoments(np, src[i]);',
					'\t}',
					'\tout[0] = e.count;',
					'\tout[1] = full.count;',
					'\tout[2] = full.mean;',
					'\tout[3] = full.square;',
					'\tout[4] = merged.count;',
					'\tout[5] = merged.mean;',
					'\tout[6] = merged.square;',
					'\tout[7] = fromEmptyLeft.mean;',
					'\tout[8] = fromEmptyRight.mean;',
					'\tout[9] = np.count;',
					'\tout[10] = np.mean;',
					'\tout[11] = np.square;',
					'}',
				].join('\n')
				const result = await executeDawnPlan(device, {
					code,
					layouts: [
						[
							{ type: 'read-only-storage', dynamic: false, minimum: 24 },
							{ type: 'storage', dynamic: false, minimum: 48 },
						],
					],
					buffers: [
						{ size: 24, usage: WGSL_USAGE.storage | WGSL_USAGE.destination },
						{ size: 48, usage: WGSL_USAGE.storage | WGSL_USAGE.source },
					],
					groups: [
						{
							layout: 0,
							entries: [
								{ buffer: 0, offset: 0, size: 24 },
								{ buffer: 1, offset: 0, size: 48 },
							],
						},
					],
					offsets: [],
					submissions: [
						{
							writes: [{ buffer: 0, offset: 0, words: computeWGSLWords(samples) }],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 1, offset: 0, count: 12 }],
				})
				expect(result.error).toBeUndefined()
				expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
				const floats = computeWGSLFloats(requireValue(result.reads[0]))
				expect(floats.slice(0, 9)).toStrictEqual([0, 4, 5, 20, 4, 5, 20, 7, 3])
				const [refCount, refMean, refSquare] = computeWGSLWelfordReference(samples)
				expect(floats[9]).toBe(refCount)
				expect(Math.abs(requireValue(floats[10]) - refMean)).toBeLessThan(1e-4)
				expect(Math.abs(requireValue(floats[11]) - refSquare)).toBeLessThan(1e-2)
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})

		it('compiles and executes WGSL_COMPENSATED standalone and proves 1e8 + 1.0 - 1e8 cancellation survival', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const code = [
					renderWGSLFragment(WGSL_COMPENSATED),
					'@group(0) @binding(0) var<storage, read> src: array<f32>;',
					'@group(0) @binding(1) var<storage, read_write> out: array<f32>;',
					'',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tvar naive = 0.0;',
					'\tvar comp = emptyCompensatedSum();',
					'\tfor (var i = 0u; i < 3u; i += 1u) {',
					'\t\tnaive = naive + src[i];',
					'\t\tcomp = pushCompensatedSum(comp, src[i]);',
					'\t}',
					'\tvar smallFirst = emptyCompensatedSum();',
					'\tsmallFirst = pushCompensatedSum(smallFirst, src[1]);',
					'\tsmallFirst = pushCompensatedSum(smallFirst, src[0]);',
					'\tsmallFirst = pushCompensatedSum(smallFirst, src[2]);',
					'\tvar left = emptyCompensatedSum();',
					'\tleft = pushCompensatedSum(left, src[0]);',
					'\tleft = pushCompensatedSum(left, src[1]);',
					'\tvar right = emptyCompensatedSum();',
					'\tright = pushCompensatedSum(right, src[2]);',
					'\tright = pushCompensatedSum(right, 0.5);',
					'\tlet merged = mergeCompensatedSum(left, right);',
					'\tout[0] = naive;',
					'\tout[1] = comp.sum + comp.error;',
					'\tout[2] = smallFirst.sum + smallFirst.error;',
					'\tout[3] = merged.sum + merged.error;',
					'}',
				].join('\n')
				const result = await executeDawnPlan(device, {
					code,
					layouts: [
						[
							{ type: 'read-only-storage', dynamic: false, minimum: 12 },
							{ type: 'storage', dynamic: false, minimum: 16 },
						],
					],
					buffers: [
						{ size: 12, usage: WGSL_USAGE.storage | WGSL_USAGE.destination },
						{ size: 16, usage: WGSL_USAGE.storage | WGSL_USAGE.source },
					],
					groups: [
						{
							layout: 0,
							entries: [
								{ buffer: 0, offset: 0, size: 12 },
								{ buffer: 1, offset: 0, size: 16 },
							],
						},
					],
					offsets: [],
					submissions: [
						{
							writes: [{ buffer: 0, offset: 0, words: computeWGSLWords([1e8, 1.0, -1e8]) }],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 1, offset: 0, count: 4 }],
				})
				expect(result.error).toBeUndefined()
				expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
				expect(computeWGSLFloats(requireValue(result.reads[0]))).toStrictEqual([0, 1, 1, 1.5])
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})

		it('compiles and executes WGSL_HASH and WGSL_TILE standalone with bit-exact host agreement', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const inputs = [0, 1, 0x8000_0000, 0xffff_ffff, 0x1234_5678]
				const hashCode = [
					renderWGSLFragment(WGSL_HASH),
					'@group(0) @binding(0) var<storage, read> src: array<u32>;',
					'@group(0) @binding(1) var<storage, read_write> out: array<u32>;',
					'',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tfor (var i = 0u; i < 5u; i += 1u) {',
					'\t\tout[i] = hashWord(src[i]);',
					'\t}',
					'\tout[5] = hashPair(1u, 2u);',
					'\tout[6] = hashPair(2u, 1u);',
					'\tout[7] = hashPair(src[2], src[4]);',
					'}',
				].join('\n')
				const hashResult = await executeDawnPlan(device, {
					code: hashCode,
					layouts: [
						[
							{ type: 'read-only-storage', dynamic: false, minimum: 20 },
							{ type: 'storage', dynamic: false, minimum: 32 },
						],
					],
					buffers: [
						{ size: 20, usage: WGSL_USAGE.storage | WGSL_USAGE.destination },
						{ size: 32, usage: WGSL_USAGE.storage | WGSL_USAGE.source },
					],
					groups: [
						{
							layout: 0,
							entries: [
								{ buffer: 0, offset: 0, size: 20 },
								{ buffer: 1, offset: 0, size: 32 },
							],
						},
					],
					offsets: [],
					submissions: [
						{
							writes: [{ buffer: 0, offset: 0, words: inputs }],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 1, offset: 0, count: 8 }],
				})
				expect(hashResult.error).toBeUndefined()
				expect(hashResult.reads[0]).toStrictEqual([
					...inputs.map((v) => hashWGSLWordReference(v)),
					hashWGSLPairReference(1, 2),
					hashWGSLPairReference(2, 1),
					hashWGSLPairReference(0x8000_0000, 0x1234_5678),
				])
				expect(hashResult.reads[0]?.[5]).not.toBe(hashResult.reads[0]?.[6])

				const tileCode = [
					renderWGSLFragment(WGSL_TILE),
					'@group(0) @binding(0) var<storage, read_write> out: array<u32>;',
					'',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tout[0] = computeTileIndex(0u, 0u, 16u);',
					'\tout[1] = computeTileIndex(3u, 5u, 16u);',
					'\tout[2] = computeTileIndex(15u, 15u, 16u);',
					'\tout[3] = computeTileIndex(31u, 31u, 32u);',
					'}',
				].join('\n')
				const tileResult = await executeDawnPlan(device, {
					code: tileCode,
					layouts: [[{ type: 'storage', dynamic: false, minimum: 16 }]],
					buffers: [{ size: 16, usage: WGSL_USAGE.storage | WGSL_USAGE.source }],
					groups: [{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 16 }] }],
					offsets: [],
					submissions: [
						{
							writes: [],
							dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
						},
					],
					reads: [{ buffer: 0, offset: 0, count: 4 }],
				})
				expect(tileResult.error).toBeUndefined()
				expect(tileResult.reads[0]).toStrictEqual([0, 3 * 17 + 5, 15 * 17 + 15, 31 * 33 + 31])
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})
	})

	describe('tier 2 compute canon factories on Dawn', () => {
		it('executes createWGSLReduce across tree exact sum, i32 min identity, and bitwise ops', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const exactSum = createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32' })
			const sumProgram = createWGSLProgram({
				name: 'tier2SumExact',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source:
						'\tlet local = invocation.local_invocation_index;\n\tvalues[local] = bitcast<u32>(reduceSumF3264(invocation, dispatch, bitcast<f32>(values[local])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [exactSum],
			})
			const sumRes = await evaluateDawnProgram(page, {
				program: sumProgram,
				buffers: [{ size: 256, words: WGSL_SUM_WORDS }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { length: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 64 }],
					},
				],
			})
			expect(sumRes.failure).toBeUndefined()
			expect(sumRes.error).toBeUndefined()
			expect(computeWGSLFloats(requireValue(sumRes.batches[0]?.reads[0]))).toStrictEqual(
				Array.from({ length: 64 }, () => 62),
			)

			const maxI32 = createWGSLReduce({ workgroup: 128, operation: 'max', element: 'i32' })
			const i32Prog = createWGSLProgram({
				name: 'tier2MaxI32',
				entry: {
					name: 'main',
					size: [128, 1, 1],
					source:
						'\tlet local = invocation.local_invocation_index;\n\tvalues[local] = bitcast<u32>(reduceMaxI32128(invocation, dispatch, bitcast<i32>(values[local])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [maxI32],
			})
			const i32Words = Array.from({ length: 128 }, (_, i) => (i === 77 ? -42 : -0x8000_0000) >>> 0)
			const i32Res = await evaluateDawnProgram(page, {
				program: i32Prog,
				buffers: [{ size: 512, words: i32Words }],
				slots: { values: { buffer: 0, offset: 0, size: 512 } },
				batches: [
					{
						steps: [{ values: { length: 128 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 4 }],
					},
				],
			})
			expect(i32Res.failure).toBeUndefined()
			expect(i32Res.error).toBeUndefined()
			expect(i32Res.batches[0]?.reads[0]).toStrictEqual(Array.from({ length: 4 }, () => -42 >>> 0))

			const andU32 = createWGSLReduce({ workgroup: 256, operation: 'and', element: 'u32' })
			const orI32 = createWGSLReduce({ workgroup: 256, operation: 'or', element: 'i32' })
			const bitProg = createWGSLProgram({
				name: 'tier2Bitwise',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: [
						'\tlet local = invocation.local_invocation_index;',
						'\tlet a = reduceAndU32256(invocation, dispatch, values[local]);',
						'\tlet o = reduceOrI32256(invocation, dispatch, bitcast<i32>(values[local]));',
						'\tif (local == 0u) {',
						'\t\tvalues[0] = a;',
						'\t\tvalues[1] = bitcast<u32>(o);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [andU32, orI32],
			})
			const bitWords = Array.from({ length: 256 }, (_, i) =>
				(i & 1) === 0 ? 0xff00_00ff : 0x0f0f_0f0f,
			)
			const bitRes = await evaluateDawnProgram(page, {
				program: bitProg,
				buffers: [{ size: 1024, words: bitWords }],
				slots: { values: { buffer: 0, offset: 0, size: 1024 } },
				batches: [
					{
						steps: [{ values: { length: 256 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 2 }],
					},
				],
			})
			expect(bitRes.failure).toBeUndefined()
			expect(bitRes.error).toBeUndefined()
			expect(bitRes.batches[0]?.reads[0]).toStrictEqual([0x0f00_000f, 0xff0f_0fff])
		})

		it('executes createWGSLReduce reordered subgroup variants across all 7 operations', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			for (const op of WGSL_REDUCE_OPERATIONS) {
				const elem = op === 'and' || op === 'or' || op === 'xor' ? 'u32' : 'i32'
				const frag = createWGSLReduce({
					workgroup: 64,
					operation: op,
					element: elem,
					reordered: true,
				})
				const prog = createWGSLProgram({
					name: `tier2Sub_${op}`,
					entry: {
						name: 'main',
						size: [64, 1, 1],
						source: `\tlet l = invocation.local_invocation_index;\n\tvalues[l] = u32(${frag.name}(invocation, dispatch, ${elem}(values[l])));`,
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [frag],
				})
				const words = Array.from({ length: 64 }, (_, i) =>
					op === 'and' ? 0x100 | (i & 1 ? 0x0f : 0xf0) : op === 'mul' ? (i < 4 ? 2 : 1) : i + 1,
				)
				const sgRes = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: true } },
						buffers: [{ size: 256, words }],
						slots: { values: { buffer: 0, offset: 0, size: 256 } },
						batches: [
							{
								steps: [{ values: { length: 64 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 0, offset: 0, count: 1 }],
							},
						],
					},
					['subgroups'],
				)
				expect(sgRes.failure).toBeUndefined()
				expect(sgRes.error).toBeUndefined()
				const expected =
					op === 'sum'
						? 2080
						: op === 'max'
							? 64
							: op === 'min'
								? 1
								: op === 'and'
									? 0x100
									: op === 'or'
										? 0x7f
										: op === 'xor'
											? 64
											: 16
				expect(sgRes.batches[0]?.reads[0]).toStrictEqual([expected])
			}
		})

		it('compiles every non-subgroup Tier 2 factory variant on Dawn', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const fragments = [
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.filter(
							(element) =>
								!(
									element === 'f32' &&
									(operation === 'and' || operation === 'or' || operation === 'xor')
								),
						).map((element) => createWGSLReduce({ workgroup, operation, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_ARG_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.map((element) => createWGSLArgReduce({ workgroup, operation, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.filter(
							(element) =>
								!(
									element === 'f32' &&
									(operation === 'and' || operation === 'or' || operation === 'xor')
								),
						).flatMap((element) =>
							[false, true].map((reverse) =>
								createWGSLScan({ workgroup, operation, element, exclusive: reverse, reverse }),
							),
						),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SCALARS.map((element) => createWGSLBroadcast({ workgroup, element })),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SORT_ORDERS.flatMap((order) =>
						WGSL_SCALARS.map((element) => createWGSLSort({ workgroup, order, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SORT_ORDERS.flatMap((order) =>
						WGSL_SCALARS.map((element) => createWGSLPairSort({ workgroup, order, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_MONOIDS.map((monoid) => createWGSLMonoidReduce({ workgroup, monoid })),
				),
				...WGSL_TILE_SIZES.flatMap((tile) =>
					WGSL_SCALARS.map((element) => createWGSLTranspose({ tile, element })),
				),
			]
			const shaders = fragments.map((fragment) => ({
				name: fragment.name,
				code: renderWGSLProgram(
					createWGSLProgram({
						name: fragment.name,
						entry: { name: 'main', size: [fragment.workgroup ?? 256, 1, 1], source: '' },
						slots,
						uniform: { name: 'shape', struct: shape },
						uses: [fragment],
					}),
				),
			}))
			const errors = await page.evaluate(async (entries) => {
				const adapter =
					(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
					(await navigator.gpu.requestAdapter())
				if (adapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
				const device = await adapter.requestDevice()
				try {
					const found: Array<{ readonly name: string; readonly message: string }> = []
					for (const { name, code } of entries) {
						const module = device.createShaderModule({ label: name, code })
						const info = await module.getCompilationInfo()
						for (const item of info.messages) {
							if (item.type === 'error') found.push({ name, message: item.message })
						}
					}
					return found
				} finally {
					device.destroy()
				}
			}, shaders)
			expect(errors).toStrictEqual([])
		})

		it('compiles every subgroup Tier 2 factory variant on Dawn across 1D and 2D geometries', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const hasSgId = adapter.languages.includes('subgroup_id')
			const fragments = [
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.filter(
							(element) =>
								!(
									element === 'f32' &&
									(operation === 'and' || operation === 'or' || operation === 'xor')
								),
						).flatMap((element) => [
							createWGSLReduce({ workgroup, operation, element }),
							createWGSLReduce({ workgroup, operation, element, reordered: true }),
						]),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_ARG_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.map((element) => createWGSLArgReduce({ workgroup, operation, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.filter(
							(element) =>
								!(
									element === 'f32' &&
									(operation === 'and' || operation === 'or' || operation === 'xor')
								),
						).map((element) =>
							createWGSLScan({ workgroup, operation, element, exclusive: true, reordered: true }),
						),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SORT_ORDERS.flatMap((order) =>
						WGSL_SCALARS.flatMap((element) => [
							createWGSLSort({ workgroup, order, element }),
							createWGSLPairSort({ workgroup, order, element }),
						]),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_MONOIDS.map((monoid) => createWGSLMonoidReduce({ workgroup, monoid })),
				),
			]
			const options = {
				extensions: { f16: false, subgroups: true },
				languages: { subgroup_id: hasSgId },
			}
			const shaders = fragments.flatMap((fragment) => {
				const count = fragment.workgroup ?? 256
				return [
					{
						name: `${fragment.name}_1d`,
						code: renderWGSLProgram(
							createWGSLProgram({
								name: fragment.name,
								entry: { name: 'main', size: [count, 1, 1], source: '' },
								slots,
								uniform: { name: 'shape', struct: shape },
								uses: [fragment],
							}),
							options,
						),
					},
					{
						name: `${fragment.name}_2d`,
						code: renderWGSLProgram(
							createWGSLProgram({
								name: fragment.name,
								entry: { name: 'main', size: [8, count / 8, 1], source: '' },
								slots,
								uniform: { name: 'shape', struct: shape },
								uses: [fragment],
							}),
							options,
						),
					},
				]
			})
			const errors = await page.evaluate(async (entries) => {
				const gpuAdapter =
					(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
					(await navigator.gpu.requestAdapter())
				if (gpuAdapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
				const device = await gpuAdapter.requestDevice({ requiredFeatures: ['subgroups'] })
				try {
					const found: Array<{ readonly name: string; readonly message: string }> = []
					for (const { name, code } of entries) {
						const module = device.createShaderModule({ label: name, code })
						const info = await module.getCompilationInfo()
						for (const item of info.messages) {
							if (item.type === 'error') found.push({ name, message: item.message })
						}
					}
					return found
				} finally {
					device.destroy()
				}
			}, shaders)
			expect(errors).toStrictEqual([])
		})

		it('executes createWGSLArgReduce returning value and index while breaking ties and preferring finite values over NaN', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const argMax = createWGSLArgReduce({ workgroup: 64, operation: 'max', element: 'f32' })
			const f32Arr = Array.from({ length: 64 }, (_, i) => (i === 19 || i === 41 ? 42.5 : -i))
			const f32Words = computeWGSLWords(f32Arr).map((w, i) => (i === 5 ? 0x7fc0_0001 : w))
			const maxProg = createWGSLProgram({
				name: 'tier2ArgMaxF32',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet winner = argReduceMaxF3264(invocation, dispatch, bitcast<f32>(values[l]), l);',
						'\tif (l == 0u) {',
						'\t\tvalues[0] = winner.index;',
						'\t\tvalues[1] = bitcast<u32>(winner.value);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [argMax],
			})
			const maxRes = await evaluateDawnProgram(page, {
				program: maxProg,
				buffers: [{ size: 256, words: f32Words }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { length: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 2 }],
					},
				],
			})
			expect(maxRes.failure).toBeUndefined()
			expect(maxRes.error).toBeUndefined()
			expect(maxRes.batches[0]?.reads[0]).toStrictEqual([
				19,
				requireValue(computeWGSLWords([42.5])[0]),
			])

			const argMin = createWGSLArgReduce({ workgroup: 128, operation: 'min', element: 'i32' })
			const i32Words = Array.from(
				{ length: 128 },
				(_, i) => (i === 33 || i === 99 ? -500 : i) >>> 0,
			)
			const minProg = createWGSLProgram({
				name: 'tier2ArgMinI32',
				entry: {
					name: 'main',
					size: [128, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet winner = argReduceMinI32128(invocation, dispatch, bitcast<i32>(values[l]), l);',
						'\tif (l == 0u) {',
						'\t\tvalues[0] = winner.index;',
						'\t\tvalues[1] = bitcast<u32>(winner.value);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [argMin],
			})
			const minRes = await evaluateDawnProgram(page, {
				program: minProg,
				buffers: [{ size: 512, words: i32Words }],
				slots: { values: { buffer: 0, offset: 0, size: 512 } },
				batches: [
					{
						steps: [{ values: { length: 128 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 2 }],
					},
				],
			})
			expect(minRes.failure).toBeUndefined()
			expect(minRes.error).toBeUndefined()
			expect(minRes.batches[0]?.reads[0]).toStrictEqual([33, -500 >>> 0])
		})

		it('executes inclusive and exclusive createWGSLScan fragments matching exact prefix sums', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const incF32 = createWGSLScan({ workgroup: 64, element: 'f32' })
			const excU32 = createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true })

			const incProg = createWGSLProgram({
				name: 'tier2ScanInc',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(scanInclusiveF3264(invocation, dispatch, bitcast<f32>(values[l])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [incF32],
			})
			const incRes = await evaluateDawnProgram(page, {
				program: incProg,
				buffers: [
					{ size: 256, words: computeWGSLWords(Array.from({ length: 64 }, (_, i) => i + 1)) },
				],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { length: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 64 }],
					},
				],
			})
			expect(incRes.failure).toBeUndefined()
			expect(incRes.error).toBeUndefined()
			expect(computeWGSLFloats(requireValue(incRes.batches[0]?.reads[0]))).toStrictEqual(
				Array.from({ length: 64 }, (_, i) => ((i + 1) * (i + 2)) / 2),
			)

			const excProg = createWGSLProgram({
				name: 'tier2ScanExc',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = scanExclusiveU32256(invocation, dispatch, values[l]);',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [excU32],
			})
			const excRes = await evaluateDawnProgram(page, {
				program: excProg,
				buffers: [{ size: 1024, words: Array.from({ length: 256 }, () => 3) }],
				slots: { values: { buffer: 0, offset: 0, size: 1024 } },
				batches: [
					{
						steps: [{ values: { length: 256 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 256 }],
					},
				],
			})
			expect(excRes.failure).toBeUndefined()
			expect(excRes.error).toBeUndefined()
			expect(excRes.batches[0]?.reads[0]).toStrictEqual(
				Array.from({ length: 256 }, (_, i) => i * 3),
			)
		})

		it('executes createWGSLBroadcast uniformly so Tint accepts the return value as a barrier loop bound', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { lane: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const broadcastU32 = createWGSLBroadcast({ workgroup: 64, element: 'u32' })
			const prog = createWGSLProgram({
				name: 'tier2BroadcastUniform',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet bound = broadcastU3264(invocation, dispatch, values[l], shape.lane);',
						'\tvar count = 0u;',
						'\tfor (var step = 0u; step < bound; step += 1u) {',
						'\t\tworkgroupBarrier();',
						'\t\tcount += 1u;',
						'\t}',
						'\tvalues[l] = count;',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [broadcastU32],
			})
			const words = Array.from({ length: 64 }, (_, i) => (i === 17 ? 5 : 1))
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 256, words }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { lane: 17 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 64 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			expect(res.batches[0]?.reads[0]).toStrictEqual(Array.from({ length: 64 }, () => 5))
		})

		it('executes createWGSLSort ascending and descending sorts with negatives, NaNs, and duplicates', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const ascF32 = createWGSLSort({ workgroup: 64, order: 'ascending', element: 'f32' })
			const rawF32 = Array.from(
				{ length: 64 },
				(_, i) => ((i * 19) % 13) - 6 + (i % 3 === 0 ? 0.5 : 0),
			)
			const ascProg = createWGSLProgram({
				name: 'tier2SortAsc',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(sortAscendingF3264(invocation, dispatch, bitcast<f32>(values[l])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [ascF32],
			})
			const ascRes = await evaluateDawnProgram(page, {
				program: ascProg,
				buffers: [{ size: 256, words: computeWGSLWords(rawF32) }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { length: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 64 }],
					},
				],
			})
			expect(ascRes.failure).toBeUndefined()
			expect(ascRes.error).toBeUndefined()
			expect(computeWGSLFloats(requireValue(ascRes.batches[0]?.reads[0]))).toStrictEqual(
				[...rawF32].toSorted((a, b) => a - b),
			)

			const descI32 = createWGSLSort({ workgroup: 128, order: 'descending', element: 'i32' })
			const rawI32 = Array.from({ length: 128 }, (_, i) => ((i * 29) % 23) - 11)
			const descProg = createWGSLProgram({
				name: 'tier2SortDesc',
				entry: {
					name: 'main',
					size: [128, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(sortDescendingI32128(invocation, dispatch, bitcast<i32>(values[l])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [descI32],
			})
			const descRes = await evaluateDawnProgram(page, {
				program: descProg,
				buffers: [{ size: 512, words: rawI32.map((v) => v >>> 0) }],
				slots: { values: { buffer: 0, offset: 0, size: 512 } },
				batches: [
					{
						steps: [{ values: { length: 128 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 128 }],
					},
				],
			})
			expect(descRes.failure).toBeUndefined()
			expect(descRes.error).toBeUndefined()
			expect(descRes.batches[0]?.reads[0]).toStrictEqual(
				[...rawI32].toSorted((a, b) => b - a).map((v) => v >>> 0),
			)
		})

		it('executes createWGSLTranspose tile 16 and tile 32 bit-identically and composes multiple Tier 2 fragments in [256, 1, 1]', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { side: 'u32' })
			const slots = {
				src: { access: 'read', element: 'u32' },
				dst: { access: 'read_write', element: 'u32' },
			} as const

			const t16 = createWGSLTranspose({ tile: 16, element: 'u32' })
			const t16Prog = createWGSLProgram({
				name: 'tier2Trans16',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet transposed = transposeU3216(invocation, dispatch, src[l]);',
						'\tdst[l] = transposed;',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [t16],
			})
			const matrix16 = Array.from({ length: 256 }, (_, i) => i + 1)
			const t16Res = await evaluateDawnProgram(page, {
				program: t16Prog,
				buffers: [
					{ size: 1024, words: matrix16 },
					{ size: 1024, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: 1024 },
					dst: { buffer: 1, offset: 0, size: 1024 },
				},
				batches: [
					{
						steps: [{ values: { side: 16 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 256 }],
					},
				],
			})
			expect(t16Res.failure).toBeUndefined()
			expect(t16Res.error).toBeUndefined()
			expect(t16Res.batches[0]?.reads[0]).toStrictEqual(
				Array.from({ length: 256 }, (_, idx) => {
					const r = idx >> 4
					const c = idx & 15
					return requireValue(matrix16[c * 16 + r])
				}),
			)

			const t32 = createWGSLTranspose({ name: 'flipTile', tile: 32, element: 'f32' })
			const sum256 = createWGSLReduce({
				name: 'sumWorkgroup',
				workgroup: 256,
				operation: 'sum',
				element: 'u32',
			})
			const scan256 = createWGSLScan({ name: 'scanWorkgroup', workgroup: 256, element: 'u32' })
			const cast256 = createWGSLBroadcast({ name: 'shareLane', workgroup: 256, element: 'u32' })
			const t32Prog = createWGSLProgram({
				name: 'tier2Trans32Composed',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet band = l >> 5u;',
						'\tlet col = l & 31u;',
						'\tlet inVec = vec4<f32>(',
						'\t\tbitcast<f32>(src[band * 32u + col]),',
						'\t\tbitcast<f32>(src[(band + 8u) * 32u + col]),',
						'\t\tbitcast<f32>(src[(band + 16u) * 32u + col]),',
						'\t\tbitcast<f32>(src[(band + 24u) * 32u + col]),',
						'\t);',
						'\tlet outVec = flipTile(invocation, dispatch, inVec);',
						'\tdst[band * 32u + col] = bitcast<u32>(outVec.x);',
						'\tdst[(band + 8u) * 32u + col] = bitcast<u32>(outVec.y);',
						'\tdst[(band + 16u) * 32u + col] = bitcast<u32>(outVec.z);',
						'\tdst[(band + 24u) * 32u + col] = bitcast<u32>(outVec.w);',
						'\tlet total = sumWorkgroup(invocation, dispatch, 1u);',
						'\tlet prefix = scanWorkgroup(invocation, dispatch, 1u);',
						'\tlet picked = shareLane(invocation, dispatch, prefix, 10u);',
						'\tif (l == 0u) {',
						'\t\tdst[1024] = total + picked;',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [t32, sum256, scan256, cast256],
			})
			const matrix32 = Array.from({ length: 1024 }, (_, i) => i * 0.25 - 10)
			const t32Res = await evaluateDawnProgram(page, {
				program: t32Prog,
				buffers: [
					{ size: 4096, words: computeWGSLWords(matrix32) },
					{ size: 4100, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: 4096 },
					dst: { buffer: 1, offset: 0, size: 4100 },
				},
				batches: [
					{
						steps: [{ values: { side: 32 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 1025 }],
					},
				],
			})
			expect(t32Res.failure).toBeUndefined()
			expect(t32Res.error).toBeUndefined()
			const out32 = requireValue(t32Res.batches[0]?.reads[0])
			expect(computeWGSLFloats(out32.slice(0, 1024))).toStrictEqual(
				Array.from({ length: 1024 }, (_, idx) => {
					const r = idx >> 5
					const c = idx & 31
					return requireValue(matrix32[c * 32 + r])
				}),
			)
			expect(out32[1024]).toBe(256 + 11)
		})
	})

	describe('0.0.6 hardware templates, math canon, overrides, and safety proofs', () => {
		it('proves 0-ULP exact butterfly parity, vec2f/vec4f width reductions, and reordered infinity preservation', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const exactSum = createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32' })
			const prog = createWGSLProgram({
				name: 'exactButterflyParity',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(reduceSumF3264(invocation, dispatch, bitcast<f32>(values[l])));',
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [exactSum],
			})
			const cancelWords = computeWGSLWords(
				Array.from({ length: 64 }, (_, i) => (i === 0 ? 1e10 : i === 32 ? -1e10 : (i + 1) * 0.125)),
			)
			const baseRes = await evaluateDawnProgram(page, {
				program: prog,
				options: { extensions: { subgroups: false } },
				buffers: [{ size: 256, words: cancelWords }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 64 }],
					},
				],
			})
			const sgRes = await evaluateDawnProgram(
				page,
				{
					program: prog,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 256, words: cancelWords }],
					slots: { values: { buffer: 0, offset: 0, size: 256 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 64 }],
						},
					],
				},
				['subgroups'],
			)
			expect(baseRes.failure).toBeUndefined()
			expect(sgRes.failure).toBeUndefined()
			expect(sgRes.batches[0]?.reads[0]).toStrictEqual(baseRes.batches[0]?.reads[0])

			const vec4Row = createWGSLReduce({
				workgroup: 64,
				width: 16,
				operation: 'sum',
				element: 'vec4f',
			})
			const vec4Prog = createWGSLProgram({
				name: 'vec4Width16',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet row = l >> 4u;',
						'\tlet v = vec4f(f32(row + 1u), 2.0, -1.0, 0.5);',
						'\tlet total = reduceSumVEC4F64Width16(invocation, dispatch, v);',
						'\tif ((l & 15u) == 0u) {',
						'\t\tvalues[row * 4u] = bitcast<u32>(total.x);',
						'\t\tvalues[row * 4u + 1u] = bitcast<u32>(total.y);',
						'\t\tvalues[row * 4u + 2u] = bitcast<u32>(total.z);',
						'\t\tvalues[row * 4u + 3u] = bitcast<u32>(total.w);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [vec4Row],
			})
			const vec4Res = await evaluateDawnProgram(
				page,
				{
					program: vec4Prog,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 256, words: [] }],
					slots: { values: { buffer: 0, offset: 0, size: 256 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 16 }],
						},
					],
				},
				['subgroups'],
			)
			expect(vec4Res.failure).toBeUndefined()
			expect(computeWGSLFloats(requireValue(vec4Res.batches[0]?.reads[0]))).toStrictEqual([
				16, 32, -16, 8, 32, 32, -16, 8, 48, 32, -16, 8, 64, 32, -16, 8,
			])

			const maxInf = createWGSLReduce({
				workgroup: 64,
				operation: 'max',
				element: 'f32',
				reordered: true,
			})
			const minInf = createWGSLReduce({
				workgroup: 64,
				operation: 'min',
				element: 'f32',
				reordered: true,
			})
			const sumNegZero = createWGSLReduce({
				workgroup: 64,
				operation: 'sum',
				element: 'f32',
				reordered: true,
			})
			const infProg = createWGSLProgram({
				name: 'reorderedEdges',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tvar ninfBits = 0xff800000u;',
						'\tvar infBits = 0x7f800000u;',
						'\tlet mx = reduceMaxF3264(invocation, dispatch, bitcast<f32>(ninfBits));',
						'\tlet mn = reduceMinF3264(invocation, dispatch, bitcast<f32>(infBits));',
						'\tlet nz = reduceSumF3264(invocation, dispatch, bitcast<f32>(0x80000000u));',
						'\tif (l == 0u) {',
						'\t\tvalues[0] = bitcast<u32>(mx);',
						'\t\tvalues[1] = bitcast<u32>(mn);',
						'\t\tvalues[2] = bitcast<u32>(nz);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [maxInf, minInf, sumNegZero],
			})
			const infRes = await evaluateDawnProgram(
				page,
				{
					program: infProg,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 256, words: [] }],
					slots: { values: { buffer: 0, offset: 0, size: 256 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 3 }],
						},
					],
				},
				['subgroups'],
			)
			expect(infRes.failure).toBeUndefined()
			expect(infRes.batches[0]?.reads[0]).toStrictEqual([0xff80_0000, 0x7f80_0000, 0x8000_0000])
		})

		it('proves 2D [16, 16, 1] quad-swizzle safety on scan, reduce, sort, and pair-sort with subgroups active', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const scan2d = createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true })
			const reduce2d = createWGSLReduce({
				workgroup: 256,
				operation: 'sum',
				element: 'u32',
				reordered: true,
			})
			const sort2d = createWGSLSort({ workgroup: 256, order: 'ascending', element: 'u32' })
			const pair2d = createWGSLPairSort({ workgroup: 256, order: 'descending', element: 'u32' })

			const inputs = Array.from({ length: 256 }, (_, i) => ((i * 37 + 13) & 255) + 1)
			const scanProg = createWGSLProgram({
				name: 'quadScan2D',
				entry: {
					name: 'main',
					size: [16, 16, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet v = values[l];',
						'\tlet excl = scanExclusiveU32256(invocation, dispatch, v);',
						'\tlet total = reduceSumU32256(invocation, dispatch, v);',
						'\tlet sorted = sortAscendingU32256(invocation, dispatch, v);',
						'\tlet pair = pairSortDescendingU32256(invocation, dispatch, v & 7u, 255u - l);',
						'\tvalues[l] = excl;',
						'\tvalues[256u + l] = sorted;',
						'\tvalues[512u + l] = pair.value;',
						'\tvalues[768u + l] = pair.index;',
						'\tif (l == 0u) {',
						'\t\tvalues[1024u] = total;',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [scan2d, reduce2d, sort2d, pair2d],
			})
			const res = await evaluateDawnProgram(
				page,
				{
					program: scanProg,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 4100, words: inputs }],
					slots: { values: { buffer: 0, offset: 0, size: 4100 } },
					batches: [
						{
							steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 1025 }],
						},
					],
				},
				['subgroups'],
			)
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const expectedExcl = inputs.reduce<readonly number[]>(
				(acc, _, idx) => [
					...acc,
					idx === 0 ? 0 : requireValue(acc[idx - 1]) + requireValue(inputs[idx - 1]),
				],
				[],
			)
			expect(out.slice(0, 256)).toStrictEqual(expectedExcl)
			expect(out.slice(256, 512)).toStrictEqual([...inputs].toSorted((a, b) => a - b))
			const expectedPairs = inputs
				.map((v, l) => ({ value: v & 7, index: 255 - l }))
				.toSorted((a, b) => (a.value !== b.value ? b.value - a.value : a.index - b.index))
			expect(out.slice(512, 768)).toStrictEqual(expectedPairs.map((pair) => pair.value))
			expect(out.slice(768, 1024)).toStrictEqual(expectedPairs.map((pair) => pair.index))
			expect(out[1024]).toBe(inputs.reduce((a, b) => a + b, 0))
		})

		it('executes createWGSLScan across reverse, max, xor, and mul operations on subgroups', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const revSum = createWGSLScan({
				workgroup: 64,
				operation: 'sum',
				element: 'u32',
				exclusive: true,
				reverse: true,
			})
			const maxScan = createWGSLScan({
				workgroup: 64,
				operation: 'max',
				element: 'f32',
				exclusive: false,
			})
			const xorScan = createWGSLScan({
				workgroup: 64,
				operation: 'xor',
				element: 'u32',
				exclusive: false,
			})
			const mulScan = createWGSLScan({
				workgroup: 64,
				operation: 'mul',
				element: 'u32',
				exclusive: true,
			})
			const prog = createWGSLProgram({
				name: 'scanOpsSuite',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet a = scanReverseExclusiveU3264(invocation, dispatch, l + 1u);',
						'\tlet b = scanInclusiveMaxF3264(invocation, dispatch, f32((l * 7u) & 31u) - 10.0);',
						'\tlet c = scanInclusiveXorU3264(invocation, dispatch, l + 1u);',
						'\tlet d = scanExclusiveMulU3264(invocation, dispatch, select(1u, 2u, l < 5u));',
						'\tvalues[l] = a;',
						'\tvalues[64u + l] = bitcast<u32>(b);',
						'\tvalues[128u + l] = c;',
						'\tvalues[192u + l] = d;',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [revSum, maxScan, xorScan, mulScan],
			})
			const res = await evaluateDawnProgram(
				page,
				{
					program: prog,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 1024, words: [] }],
					slots: { values: { buffer: 0, offset: 0, size: 1024 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 256 }],
						},
					],
				},
				['subgroups'],
			)
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			expect(out[63]).toBe(0)
			expect(out[62]).toBe(64)
			expect(out[0]).toBe(2080 - 1)
			const maxFloats = computeWGSLFloats(out.slice(64, 128))
			const expectedMax = Array.from({ length: 64 }, (_, i) => ((i * 7) & 31) - 10).reduce<
				readonly number[]
			>(
				(acc, value, i) => [...acc, i === 0 ? value : Math.max(requireValue(acc[i - 1]), value)],
				[],
			)
			expect(maxFloats).toStrictEqual(expectedMax)
			expect(out[128 + 63]).toBe(64)
			expect(out.slice(192, 198)).toStrictEqual([1, 2, 4, 8, 16, 32])
			expect(out[192 + 63]).toBe(32)
		})

		it('matches f32 max/min scans bit-for-bit across Blelloch, 1D sg_direct, and 2D sg_remapped on ±Infinity inputs', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = {
				src: { access: 'read', element: 'u32' },
				out: { access: 'read_write', element: 'u32' },
			} as const

			const maxIncl64 = createWGSLScan({
				workgroup: 64,
				operation: 'max',
				element: 'f32',
				exclusive: false,
			})
			const maxExcl64 = createWGSLScan({
				workgroup: 64,
				operation: 'max',
				element: 'f32',
				exclusive: true,
			})
			const maxRevExcl64 = createWGSLScan({
				workgroup: 64,
				operation: 'max',
				element: 'f32',
				exclusive: true,
				reverse: true,
			})
			const scan64Source = [
				'\tlet l = invocation.local_invocation_index;',
				'\tlet v = bitcast<f32>(src[l]);',
				'\tout[l] = bitcast<u32>(scanInclusiveMaxF3264(invocation, dispatch, v));',
				'\tout[64u + l] = bitcast<u32>(scanExclusiveMaxF3264(invocation, dispatch, v));',
				'\tout[128u + l] = bitcast<u32>(scanReverseExclusiveMaxF3264(invocation, dispatch, v));',
			].join('\n')
			const prog64Linear = createWGSLProgram({
				name: 'scanInfMax64Linear',
				entry: { name: 'main', size: [64, 1, 1], source: scan64Source },
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [maxIncl64, maxExcl64, maxRevExcl64],
			})
			const prog64TwoDim = createWGSLProgram({
				name: 'scanInfMax64TwoDim',
				entry: { name: 'main', size: [8, 8, 1], source: scan64Source },
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [maxIncl64, maxExcl64, maxRevExcl64],
			})

			const prefixNinf = Array.from({ length: 64 }, (_, i) =>
				i < 40 ? 0xff80_0000 : requireValue(computeWGSLWords([i - 50])[0]),
			)
			const maxFiniteWord = requireValue(computeWGSLWords([13])[0])
			const allNinf = Array.from({ length: 64 }, () => 0xff80_0000)
			const cases = [
				{
					words: prefixNinf,
					expected: [
						...prefixNinf,
						0xff7f_ffff,
						...prefixNinf.slice(0, 63),
						...Array.from({ length: 63 }, () => maxFiniteWord),
						0xff7f_ffff,
					],
				},
				{
					words: allNinf,
					expected: [
						...allNinf,
						0xff7f_ffff,
						...Array.from({ length: 63 }, () => 0xff80_0000),
						...Array.from({ length: 63 }, () => 0xff80_0000),
						0xff7f_ffff,
					],
				},
			]
			for (const { words, expected } of cases) {
				const base = await evaluateDawnProgram(page, {
					program: prog64Linear,
					options: { extensions: { subgroups: false } },
					buffers: [
						{ size: 256, words },
						{ size: 768, words: [] },
					],
					slots: {
						src: { buffer: 0, offset: 0, size: 256 },
						out: { buffer: 1, offset: 0, size: 768 },
					},
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 1, offset: 0, count: 192 }],
						},
					],
				})
				const sgDirect = await evaluateDawnProgram(
					page,
					{
						program: prog64Linear,
						options: { extensions: { subgroups: true } },
						buffers: [
							{ size: 256, words },
							{ size: 768, words: [] },
						],
						slots: {
							src: { buffer: 0, offset: 0, size: 256 },
							out: { buffer: 1, offset: 0, size: 768 },
						},
						batches: [
							{
								steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 1, offset: 0, count: 192 }],
							},
						],
					},
					['subgroups'],
				)
				const sgRemapped = await evaluateDawnProgram(
					page,
					{
						program: prog64TwoDim,
						options: { extensions: { subgroups: true } },
						buffers: [
							{ size: 256, words },
							{ size: 768, words: [] },
						],
						slots: {
							src: { buffer: 0, offset: 0, size: 256 },
							out: { buffer: 1, offset: 0, size: 768 },
						},
						batches: [
							{
								steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 1, offset: 0, count: 192 }],
							},
						],
					},
					['subgroups'],
				)
				expect(base.failure).toBeUndefined()
				expect(sgDirect.failure).toBeUndefined()
				expect(sgRemapped.failure).toBeUndefined()
				const baseOut = requireValue(base.batches[0]?.reads[0])
				expect(baseOut).toStrictEqual(expected)
				expect(sgDirect.batches[0]?.reads[0]).toStrictEqual(baseOut)
				expect(sgRemapped.batches[0]?.reads[0]).toStrictEqual(baseOut)
			}

			const minIncl256 = createWGSLScan({
				workgroup: 256,
				operation: 'min',
				element: 'f32',
				exclusive: false,
			})
			const minExcl256 = createWGSLScan({
				workgroup: 256,
				operation: 'min',
				element: 'f32',
				exclusive: true,
			})
			const scan256Source = [
				'\tlet l = invocation.local_invocation_index;',
				'\tlet v = bitcast<f32>(src[l]);',
				'\tout[l] = bitcast<u32>(scanInclusiveMinF32256(invocation, dispatch, v));',
				'\tout[256u + l] = bitcast<u32>(scanExclusiveMinF32256(invocation, dispatch, v));',
			].join('\n')
			const prog256Linear = createWGSLProgram({
				name: 'scanInfMin256Linear',
				entry: { name: 'main', size: [256, 1, 1], source: scan256Source },
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [minIncl256, minExcl256],
			})
			const prog256TwoDim = createWGSLProgram({
				name: 'scanInfMin256TwoDim',
				entry: { name: 'main', size: [16, 16, 1], source: scan256Source },
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [minIncl256, minExcl256],
			})
			const allPinf = Array.from({ length: 256 }, () => 0x7f80_0000)
			const baseMin = await evaluateDawnProgram(page, {
				program: prog256Linear,
				options: { extensions: { subgroups: false } },
				buffers: [
					{ size: 1024, words: allPinf },
					{ size: 2048, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: 1024 },
					out: { buffer: 1, offset: 0, size: 2048 },
				},
				batches: [
					{
						steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 512 }],
					},
				],
			})
			const directMin = await evaluateDawnProgram(
				page,
				{
					program: prog256Linear,
					options: { extensions: { subgroups: true } },
					buffers: [
						{ size: 1024, words: allPinf },
						{ size: 2048, words: [] },
					],
					slots: {
						src: { buffer: 0, offset: 0, size: 1024 },
						out: { buffer: 1, offset: 0, size: 2048 },
					},
					batches: [
						{
							steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 1, offset: 0, count: 512 }],
						},
					],
				},
				['subgroups'],
			)
			const remappedMin = await evaluateDawnProgram(
				page,
				{
					program: prog256TwoDim,
					options: { extensions: { subgroups: true } },
					buffers: [
						{ size: 1024, words: allPinf },
						{ size: 2048, words: [] },
					],
					slots: {
						src: { buffer: 0, offset: 0, size: 1024 },
						out: { buffer: 1, offset: 0, size: 2048 },
					},
					batches: [
						{
							steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 1, offset: 0, count: 512 }],
						},
					],
				},
				['subgroups'],
			)
			expect(baseMin.failure).toBeUndefined()
			expect(directMin.failure).toBeUndefined()
			expect(remappedMin.failure).toBeUndefined()
			const baseMinOut = requireValue(baseMin.batches[0]?.reads[0])
			expect(directMin.batches[0]?.reads[0]).toStrictEqual(baseMinOut)
			expect(remappedMin.batches[0]?.reads[0]).toStrictEqual(baseMinOut)
			expect(baseMinOut.slice(0, 256)).toStrictEqual(allPinf)
			expect(baseMinOut[256]).toBe(0x7f7f_ffff)
			expect(baseMinOut.slice(257, 512)).toStrictEqual(
				Array.from({ length: 255 }, () => 0x7f80_0000),
			)
		})

		it('executes createWGSLArgReduce, createWGSLSort, and createWGSLPairSort on NaN, -0.0/+0.0, subnormals, and ties with subgroups', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const argMax = createWGSLArgReduce({ workgroup: 64, operation: 'max', element: 'f32' })
			const sortAsc = createWGSLSort({ workgroup: 64, order: 'ascending', element: 'f32' })
			const sortDesc = createWGSLSort({ workgroup: 64, order: 'descending', element: 'f32' })
			const pairAsc = createWGSLPairSort({ workgroup: 64, order: 'ascending', element: 'f32' })
			const pairDesc = createWGSLPairSort({ workgroup: 64, order: 'descending', element: 'f32' })

			const inputBits = Array.from({ length: 64 }, (_, i) => {
				if (i === 0) return 0x7fc0_0001
				if (i === 1) return 0x8000_0000
				if (i === 2) return 0x0000_0000
				if (i === 3) return 0xff80_0000
				if (i === 4) return 0x7f80_0000
				if (i === 5) return 0x0000_0001
				if (i === 6) return 0x8000_0001
				if (i === 10 || i === 40) return requireValue(computeWGSLWords([3.5])[0])
				return requireValue(computeWGSLWords([((i * 17) % 20) - 10])[0])
			})
			const indices = Array.from({ length: 64 }, (_, i) => (63 - i) * 2)
			const prog = createWGSLProgram({
				name: 'sortArgEdgeSuite',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet v = bitcast<f32>(values[l]);',
						'\tlet idx = values[64u + l];',
						'\tlet sa = sortAscendingF3264(invocation, dispatch, v);',
						'\tlet sd = sortDescendingF3264(invocation, dispatch, v);',
						'\tlet pa = pairSortAscendingF3264(invocation, dispatch, v, idx);',
						'\tlet pd = pairSortDescendingF3264(invocation, dispatch, v, idx);',
						'\tlet zeroTie = select(bitcast<f32>(0xbf800000u), v, l == 1u || l == 2u);',
						'\tlet zeroIdx = select(100u + l, select(3u, 7u, l == 2u), l == 1u || l == 2u);',
						'\tlet argZero = argReduceMaxF3264(invocation, dispatch, zeroTie, zeroIdx);',
						'\tvalues[128u + l] = bitcast<u32>(sa);',
						'\tvalues[192u + l] = bitcast<u32>(sd);',
						'\tvalues[256u + l] = bitcast<u32>(pa.value);',
						'\tvalues[320u + l] = pa.index;',
						'\tvalues[384u + l] = bitcast<u32>(pd.value);',
						'\tvalues[448u + l] = pd.index;',
						'\tif (l == 0u) {',
						'\t\tvalues[512u] = bitcast<u32>(argZero.value);',
						'\t\tvalues[513u] = argZero.index;',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [argMax, sortAsc, sortDesc, pairAsc, pairDesc],
			})
			const res = await evaluateDawnProgram(
				page,
				{
					program: prog,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 2064, words: [...inputBits, ...indices] }],
					slots: { values: { buffer: 0, offset: 0, size: 2064 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 514 }],
						},
					],
				},
				['subgroups'],
			)
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const ascOut = out.slice(128, 192)
			const descOut = out.slice(192, 256)
			expect(ascOut[0]).toBe(0xff80_0000)
			expect(ascOut[62]).toBe(0x7f80_0000)
			expect((requireValue(ascOut[63]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(descOut[0]).toBe(0x7f80_0000)
			expect(descOut[62]).toBe(0xff80_0000)
			expect((requireValue(descOut[63]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)

			const pairAscVals = out.slice(256, 320)
			const pairAscIdx = out.slice(320, 384)
			const pairDescVals = out.slice(384, 448)
			const pairDescIdx = out.slice(448, 512)
			const threeFiveBits = requireValue(computeWGSLWords([3.5])[0])
			const ascTiePos = pairAscVals.flatMap((w, i) => (w === threeFiveBits ? [i] : []))
			expect(ascTiePos).toHaveLength(2)
			expect(pairAscIdx[requireValue(ascTiePos[0])]).toBeLessThan(
				requireValue(pairAscIdx[requireValue(ascTiePos[1])]),
			)
			const descTiePos = pairDescVals.flatMap((w, i) => (w === threeFiveBits ? [i] : []))
			expect(descTiePos).toHaveLength(2)
			expect(pairDescIdx[requireValue(descTiePos[0])]).toBeLessThan(
				requireValue(pairDescIdx[requireValue(descTiePos[1])]),
			)
			expect((requireValue(pairDescVals[63]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(out[512]).toBe(0x8000_0000)
			expect(out[513]).toBe(3)
		})

		it('executes createWGSLMonoidReduce across exp, moments, and compensated with 0-ULP subgroup parity', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const monExp = createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' })
			const monMom = createWGSLMonoidReduce({ workgroup: 64, width: 32, monoid: 'moments' })
			const monComp = createWGSLMonoidReduce({ workgroup: 64, monoid: 'compensated' })
			const prog = createWGSLProgram({
				name: 'monoidReduceParity',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet v = f32(l) * 0.25 - 4.0;',
						'\tlet re = monoidReduceExp64(invocation, dispatch, pushOnlineExp(emptyOnlineExp(), v));',
						'\tlet rm = monoidReduceMoments64Width32(invocation, dispatch, pushOnlineMoments(emptyOnlineMoments(), v));',
						'\tlet rc = monoidReduceCompensated64(invocation, dispatch, pushCompensatedSum(emptyCompensatedSum(), select(v, 1e8, l == 0u) + select(0.0, -1e8, l == 32u)));',
						'\tif (l == 0u) {',
						'\t\tvalues[0] = bitcast<u32>(re.peak);',
						'\t\tvalues[1] = bitcast<u32>(re.mass);',
						'\t\tvalues[2] = bitcast<u32>(rm.count);',
						'\t\tvalues[3] = bitcast<u32>(rm.mean);',
						'\t\tvalues[4] = bitcast<u32>(rm.square);',
						'\t\tvalues[5] = bitcast<u32>(rc.sum);',
						'\t\tvalues[6] = bitcast<u32>(rc.error);',
						'\t}',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [monExp, monMom, monComp],
			})
			const baseRes = await evaluateDawnProgram(page, {
				program: prog,
				options: { extensions: { subgroups: false } },
				buffers: [{ size: 256, words: [] }],
				slots: { values: { buffer: 0, offset: 0, size: 256 } },
				batches: [
					{
						steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 7 }],
					},
				],
			})
			const sgRes = await evaluateDawnProgram(
				page,
				{
					program: prog,
					options: { extensions: { subgroups: true } },
					buffers: [{ size: 256, words: [] }],
					slots: { values: { buffer: 0, offset: 0, size: 256 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 7 }],
						},
					],
				},
				['subgroups'],
			)
			expect(baseRes.failure).toBeUndefined()
			expect(sgRes.failure).toBeUndefined()
			expect(sgRes.batches[0]?.reads[0]).toStrictEqual(baseRes.batches[0]?.reads[0])
			const floats = computeWGSLFloats(requireValue(sgRes.batches[0]?.reads[0]))
			expect(floats[0]).toBe(11.75)
			expect(floats[2]).toBe(32)
		})

		it('executes WGSL_BYTES nibbles and packed dot products, WGSL_BFLOAT pairs, WGSL_FLOAT clampHalfQuad, and WGSL_MATH Tier 1 functions', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const mathAndPackProg = createWGSLProgram({
				name: 'tier1MathPack',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet nibWord = packNibbles(vec4u(0u, 7u, 8u, 15u));',
						'\tlet sn = unpackSignedNibbles(nibWord);',
						'\tlet un = unpackUnsignedNibbles(nibWord);',
						'\tlet dSigned = dotSignedBytes(0x04fd02ffu, 0xf807fa05u);',
						'\tlet dUnsigned = dotUnsignedBytes(0x04030201u, 0x08070605u);',
						'\tlet bfWord = narrowBFloatPair(vec2f(1.5, -2.25));',
						'\tlet bfPair = widenBFloatPair(bfWord);',
						'\tlet clamped4 = clampHalfQuad(vec4f(70000.0, -70000.0, 1.5, 0.0));',
						'\tlet inf = bitcast<f32>(values[0]);',
						'\tlet ninf = bitcast<f32>(values[1]);',
						'\tlet allNinf = pushOnlineExp(pushOnlineExp(emptyOnlineExp(), ninf), ninf);',
						'\tlet normA = pushOnlineNorm(pushOnlineNorm(emptyOnlineNorm(), 3e30), 4e30);',
						'\tlet normB = pushOnlineNorm(emptyOnlineNorm(), 0.0);',
						'\tlet normM = mergeOnlineNorm(normA, normB);',
						'\tvalues[0] = nibWord;',
						'\tvalues[1] = bitcast<u32>(sn.z);',
						'\tvalues[2] = un.w;',
						'\tvalues[3] = bitcast<u32>(dSigned);',
						'\tvalues[4] = dUnsigned;',
						'\tvalues[5] = bitcast<u32>(bfPair.x);',
						'\tvalues[6] = bitcast<u32>(bfPair.y);',
						'\tvalues[7] = bitcast<u32>(clamped4.x);',
						'\tvalues[8] = bitcast<u32>(clamped4.y);',
						'\tvalues[9] = bitcast<u32>(computeSigmoid(-100.0));',
						'\tvalues[10] = bitcast<u32>(computeLogOnePlus(inf));',
						'\tvalues[11] = bitcast<u32>(allNinf.peak);',
						'\tvalues[12] = bitcast<u32>(allNinf.mass);',
						'\tvalues[13] = bitcast<u32>(computeExpMinusOne(1e-6));',
						'\tvalues[14] = bitcast<u32>(computeHypot(3e30, 4e30));',
						'\tvalues[15] = bitcast<u32>(computeLogAddExp(100.0, 100.0));',
						'\tvalues[16] = bitcast<u32>(computeLogOneMinusExp(-1.0));',
						'\tvalues[17] = bitcast<u32>(finishOnlineNorm(normM));',
						'\tvalues[18] = bitcast<u32>(computeSigmoid(-1000.0));',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_BYTES, WGSL_BFLOAT, WGSL_FLOAT, WGSL_MATH],
			})
			for (const languages of [[], ['packed_4x8_integer_dot_product']] as const) {
				const res = await evaluateDawnProgram(page, {
					program: mathAndPackProg,
					options: { languages },
					buffers: [{ size: 256, words: [0x7f80_0000, 0xff80_0000] }],
					slots: { values: { buffer: 0, offset: 0, size: 256 } },
					batches: [
						{
							steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 19 }],
						},
					],
				})
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()
				const w = requireValue(res.batches[0]?.reads[0])
				expect(w[0]).toBe(0xf870)
				expect(w[1]).toBe(-8 >>> 0)
				expect(w[2]).toBe(15)
				expect(w[3]).toBe(-70 >>> 0)
				expect(w[4]).toBe(70)
				const f = computeWGSLFloats(w)
				expect(f[5]).toBe(1.5)
				expect(f[6]).toBe(-2.25)
				expect(f[7]).toBe(65_504)
				expect(f[8]).toBe(-65_504)
				expect(requireValue(f[9])).toBeGreaterThanOrEqual(0)
				expect(requireValue(f[9])).toBeLessThan(1e-42)
				expect(f[10]).toBe(Number.POSITIVE_INFINITY)
				expect(w[11]).toBe(0xff7f_ffff)
				expect(f[12]).toBe(0)
				expect(Math.abs(requireValue(f[13]) - Math.expm1(1e-6))).toBeLessThan(1e-11)
				expect(Math.abs(requireValue(f[14]) - 5e30) / 5e30).toBeLessThan(1e-5)
				expect(Math.abs(requireValue(f[15]) - (100 + Math.LN2))).toBeLessThan(1e-4)
				expect(Math.abs(requireValue(f[16]) - Math.log(-Math.expm1(-1)))).toBeLessThan(1e-5)
				expect(Math.abs(requireValue(f[17]) - 5e30) / 5e30).toBeLessThan(1e-5)
				expect(f[18]).toBe(0)
			}
		})

		it('executes WGSL_EFT non-folding 512-vector proof for exact sum and exact product without fma', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const count = 512
			const leftVals = Array.from({ length: count }, (_, i) =>
				Math.fround((1 + ((i * 73) % 997) / 997) * 2 ** (((i * 11) % 21) - 10)),
			)
			const rightVals = Array.from({ length: count }, (_, i) =>
				Math.fround((1 + ((i * 131) % 991) / 991) * 2 ** (((i * 7) % 19) - 9)),
			)
			const prog = createWGSLProgram({
				name: 'eftProof512',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
						'\tif (idx < shape.count) {',
						'\t\tlet a = lhs[idx];',
						'\t\tlet b = rhs[idx];',
						'\t\tlet s = computeExactSum(a, b);',
						'\t\tlet big = select(b, a, abs(a) >= abs(b));',
						'\t\tlet small = select(a, b, abs(a) >= abs(b));',
						'\t\tlet os = computeOrderedSum(big, small);',
						'\t\tlet p = computeExactProduct(a, b);',
						'\t\tout[idx * 6u] = s.head;',
						'\t\tout[idx * 6u + 1u] = s.tail;',
						'\t\tout[idx * 6u + 2u] = os.head;',
						'\t\tout[idx * 6u + 3u] = os.tail;',
						'\t\tout[idx * 6u + 4u] = p.head;',
						'\t\tout[idx * 6u + 5u] = p.tail;',
						'\t}',
					].join('\n'),
				},
				slots: {
					lhs: { access: 'read', element: 'f32' },
					rhs: { access: 'read', element: 'f32' },
					out: { access: 'read_write', element: 'f32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_EFT],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: count * 4, words: computeWGSLWords(leftVals) },
					{ size: count * 4, words: computeWGSLWords(rightVals) },
					{ size: count * 24, words: [] },
				],
				slots: {
					lhs: { buffer: 0, offset: 0, size: count * 4 },
					rhs: { buffer: 1, offset: 0, size: count * 4 },
					out: { buffer: 2, offset: 0, size: count * 24 },
				},
				batches: [
					{
						steps: [{ values: { count }, grid: [count / 64, 1, 1] }],
						reads: [{ buffer: 2, offset: 0, count: count * 6 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const floats = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			const failures = leftVals.flatMap((a, i) => {
				const b = requireValue(rightVals[i])
				const sH = requireValue(floats[i * 6])
				const sT = requireValue(floats[i * 6 + 1])
				const oH = requireValue(floats[i * 6 + 2])
				const oT = requireValue(floats[i * 6 + 3])
				const pH = requireValue(floats[i * 6 + 4])
				const pT = requireValue(floats[i * 6 + 5])
				const sumOk = sH + sT === a + b && oH + oT === a + b
				const prodOk = pH + pT === a * b
				return sumOk && prodOk ? [] : [i]
			})
			expect(failures).toStrictEqual([])
			const nonZeroProdTails = leftVals.filter((_, i) => requireValue(floats[i * 6 + 5]) !== 0)
			expect(nonZeroProdTails.length).toBeGreaterThan(200)
		})

		it('executes WGSL_ORDER round-trip and wait-free atomicMax on atomic<u32> storage slot', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const samples = [
				Number.NEGATIVE_INFINITY,
				-100.5,
				-0,
				0,
				2 ** -149,
				42.25,
				Number.POSITIVE_INFINITY,
			]
			const sampleWords = computeWGSLWords(samples)
			const prog = createWGSLProgram({
				name: 'orderAtomicMax',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tif (l < shape.count) {',
						'\t\tlet encoded = encodeFloatOrder(bitcast<f32>(src[l]));',
						'\t\tout[l] = encoded;',
						'\t\tout[shape.count + l] = bitcast<u32>(decodeFloatOrder(encoded));',
						'\t}',
						'\tlet signedEnc = encodeSignedOrder(i32(l) - 32i);',
						'\tif (l == 0u) {',
						'\t\tout[shape.count * 2u] = bitcast<u32>(decodeSignedOrder(signedEnc));',
						'\t}',
						'\tlet laneVal = f32(l) * 0.5 - 10.0;',
						'\tatomicMax(&best[0], encodeFloatOrder(laneVal));',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
					best: { access: 'read_write', element: 'atomic<u32>' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_ORDER],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: 64, words: sampleWords },
					{ size: 128, words: [] },
					{ size: 16, words: [0] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: 64 },
					out: { buffer: 1, offset: 0, size: 128 },
					best: { buffer: 2, offset: 0, size: 16 },
				},
				batches: [
					{
						steps: [{ values: { count: samples.length }, grid: [1, 1, 1] }],
						reads: [
							{ buffer: 1, offset: 0, count: samples.length * 2 + 1 },
							{ buffer: 2, offset: 0, count: 1 },
						],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const outWords = requireValue(res.batches[0]?.reads[0])
			expect(outWords.slice(0, samples.length)).toStrictEqual(
				samples.map((value) => encodeWGSLFloatOrder(value)),
			)
			expect(outWords.slice(samples.length, samples.length * 2)).toStrictEqual(sampleWords)
			expect(outWords[samples.length * 2]).toBe(-32 >>> 0)
			expect(decodeWGSLFloatOrder(requireValue(res.batches[0]?.reads[1]?.[0]))).toBe(21.5)
		})

		it('executes WGSL_RANDOM matching Random123 Philox4x32-10 KATs, open floats, samplers, and stochastic rounding', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const katInputs = [
				[0, 0, 0, 0, 0, 0],
				[0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff],
				[0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344, 0xa409_3822, 0x299f_31d0],
			] as const
			const prog = createWGSLProgram({
				name: 'randomSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tfor (var i = 0u; i < 3u; i += 1u) {',
						'\t\tlet base = i * 6u;',
						'\t\tlet c = vec4u(src[base], src[base + 1u], src[base + 2u], src[base + 3u]);',
						'\t\tlet k = vec2u(src[base + 4u], src[base + 5u]);',
						'\t\tlet p = computePhilox(c, k);',
						'\t\tout[i * 4u] = p.x;',
						'\t\tout[i * 4u + 1u] = p.y;',
						'\t\tout[i * 4u + 2u] = p.z;',
						'\t\tout[i * 4u + 3u] = p.w;',
						'\t}',
						'\tout[12] = bitcast<u32>(computeUnitFloat(0u));',
						'\tout[13] = bitcast<u32>(computeUnitFloat(0xffffffffu));',
						'\tout[14] = bitcast<u32>(computeOpenFloat(0u));',
						'\tout[15] = bitcast<u32>(computeOpenFloat(0xffffffffu));',
						'\tlet n = sampleNormalPair(0x12345678u, 0x9abcdef0u);',
						'\tout[16] = bitcast<u32>(n.x);',
						'\tout[17] = bitcast<u32>(n.y);',
						'\tout[18] = bitcast<u32>(sampleExponential(0x80000000u));',
						'\tout[19] = bitcast<u32>(sampleGumbel(0x80000000u));',
						'\tout[20] = narrowStochasticHalf(1.0, 0x1fffu);',
						'\tout[21] = narrowStochasticHalf(bitcast<f32>(0x80000000u), 0xffffffffu);',
						'\tout[22] = narrowStochasticBFloat(1.0, 0xffffu);',
						'\tvar infBits = 0x7f800000u;',
						'\tout[23] = narrowStochasticBFloat(bitcast<f32>(infBits), 0xffffu);',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_RANDOM],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: 128, words: katInputs.flat() },
					{ size: 128, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: 128 },
					out: { buffer: 1, offset: 0, size: 128 },
				},
				batches: [
					{
						steps: [{ values: { count: 3 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 24 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const expectedKats = katInputs.flatMap(([c0, c1, c2, c3, k0, k1]) =>
				computeWGSLPhilox([c0, c1, c2, c3], [k0, k1]),
			)
			expect(out.slice(0, 12)).toStrictEqual(expectedKats)
			const f = computeWGSLFloats(out)
			expect(f[12]).toBe(0)
			expect(requireValue(f[13])).toBeLessThan(1)
			expect(requireValue(f[14])).toBeGreaterThan(0)
			expect(requireValue(f[15])).toBeLessThan(1)
			expect(Number.isFinite(f[16])).toBe(true)
			expect(Number.isFinite(f[17])).toBe(true)
			expect(requireValue(f[18])).toBeGreaterThan(0)
			expect(Number.isFinite(f[19])).toBe(true)
			expect(out[20]).toBe(0x3c00)
			expect(out[21]).toBe(0x8000)
			expect(out[22]).toBe(0x3f80)
			expect(out[23]).toBe(0x7f80)
		})

		it('specializes overrides on one shared module, runs f16 storage slots, and executes batch.read(spans) and batch.write', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.features.includes('shader-f16'), 'adapter lacks shader-f16 feature')
			const result = await page.evaluate(async (coreName) => {
				const gpuAdapter =
					(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
					(await navigator.gpu.requestAdapter())
				if (gpuAdapter === null) throw new Error('missing GPU adapter')
				const device = await gpuAdapter.requestDevice({ requiredFeatures: ['shader-f16'] })
				const core: typeof WGSLCore = Reflect.get(globalThis, coreName)
				const log: string[] = []
				const count: typeof createDawnCounter = Reflect.get(globalThis, 'createDawnCounter')
				const session = core.createWGSLSession(count(device, log, ''))
				const shape = core.createWGSLStruct('Shape', { offset: 'u32' })
				const overProg = core.createWGSLProgram({
					name: 'overrideShared',
					entry: {
						name: 'main',
						size: [1, 1, 1],
						source: [
							'\tlet base = select(0i, MIN_I32, ENABLED);',
							'\tdst[shape.offset] = bitcast<u32>(f32(COUNT) * SCALE) ^ select(0u, 1u, base == bitcast<i32>(0x80000000u) && MAX_F32 == 3.4028234663852886e38);',
						].join('\n'),
					},
					slots: { dst: { access: 'read_write', element: 'u32' } },
					uniform: { name: 'shape', struct: shape },
					overrides: {
						ENABLED: { element: 'bool', value: true, id: 0 },
						COUNT: { element: 'u32', value: 4, id: 1 },
						MIN_I32: { element: 'i32', value: -2_147_483_648 },
						SCALE: { element: 'f32', value: 2.5 },
						MAX_F32: { element: 'f32', value: 3.4028234663852886e38 },
					},
				})
				const f16Prog = core.createWGSLProgram({
					name: 'halfStorage',
					entry: {
						name: 'main',
						size: [1, 1, 1],
						source: '\thalfDst[0] = halfSrc[0] + 1.5h;\n\thalfDst[1] = halfSrc[1] * 2.0h;',
					},
					slots: {
						halfSrc: { access: 'read', element: 'f16' },
						halfDst: { access: 'read_write', element: 'f16' },
					},
					uniform: { name: 'shape', struct: shape },
				})
				device.pushErrorScope('validation')
				const stmtA = await session.prepare(overProg)
				const stmtB = await session.prepare(overProg, { constants: { COUNT: 8, SCALE: 1.5 } })
				const shaderModules = log.filter((c) => c === 'createShaderModule').length
				const pipelines = log.filter((c) => c === 'createComputePipelineAsync').length
				const stmtHalf = await session.prepare(f16Prog)
				const buf = device.createBuffer({
					size: 64,
					usage: core.WGSL_USAGE.storage | core.WGSL_USAGE.source | core.WGSL_USAGE.destination,
				})
				const halfIn = device.createBuffer({
					size: 16,
					usage: core.WGSL_USAGE.storage | core.WGSL_USAGE.destination,
				})
				const halfOut = device.createBuffer({
					size: 16,
					usage: core.WGSL_USAGE.storage | core.WGSL_USAGE.source,
				})
				const bindA = stmtA.bind({ dst: { buffer: buf } })
				const bindB = stmtB.bind({ dst: { buffer: buf } })
				const bindH = stmtHalf.bind({ halfSrc: { buffer: halfIn }, halfDst: { buffer: halfOut } })
				const batch = session.batch()
				batch.write({ buffer: halfIn, offset: 0 }, new Uint16Array([0x3c00, 0x4000]))
				batch.encode(bindA, { offset: 0 }, [1, 1, 1])
				batch.encode(bindB, { offset: 4 }, [1, 1, 1])
				batch.encode(bindH, { offset: 0 }, [1, 1, 1])
				const markBeforeRead = log.length
				const spansPromise = batch.read([
					{ buffer: buf, offset: 0, size: 4 },
					{ buffer: buf, offset: 16, size: 4 },
					{ buffer: halfOut, offset: 0, size: 4 },
				])
				await batch.execute()
				const [ab0, ab1, abH] = await spansPromise
				if (ab0 === undefined || ab1 === undefined || abH === undefined) {
					throw new Error('missing readback span')
				}
				const readStagingBuffers = log
					.slice(markBeforeRead)
					.filter((c) => c === 'createBuffer').length
				await session.destroy()
				const err = await device.popErrorScope()
				buf.destroy()
				halfIn.destroy()
				halfOut.destroy()
				device.destroy()
				return {
					err: err?.message,
					shaderModules,
					pipelines,
					readStagingBuffers,
					outA: new Uint32Array(ab0)[0],
					outB: new Uint32Array(ab1)[0],
					outHalf: [...new Uint16Array(abH)],
				}
			}, DAWN_CORE)
			expect(result.err).toBeUndefined()
			expect(result.shaderModules).toBe(1)
			expect(result.pipelines).toBe(2)
			expect(result.readStagingBuffers).toBe(1)
			expect(result.outA).toBe(requireValue(computeWGSLWords([10])[0]) ^ 1)
			expect(result.outB).toBe(requireValue(computeWGSLWords([12])[0]) ^ 1)
			expect(result.outHalf).toStrictEqual([narrowWGSLHalf(2.5), narrowWGSLHalf(4)])
		})

		it('proves unguarded WGSL enumerant shadowing breaks Tint compilation on Dawn', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const shadowedCode = [
					'struct storage {',
					'\tcount: u32,',
					'}',
					'@group(0) @binding(0) var<storage, read_write> uniform: array<u32>;',
					'@compute @workgroup_size(1)',
					'fn main() {',
					'\tuniform[0] = 1u;',
					'}',
				].join('\n')
				const result = await executeDawnPlan(device, {
					code: shadowedCode,
					layouts: [[{ type: 'storage', dynamic: false, minimum: 4 }]],
					buffers: [{ size: 4, usage: WGSL_USAGE.storage | WGSL_USAGE.source }],
					groups: [{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 4 }] }],
					offsets: [],
					submissions: [],
					reads: [],
				})
				expect(result.messages.some((message) => message.startsWith('error'))).toBe(true)
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})
	})

	describe('fault contracts on a real device', () => {
		it('rejects broken WGSL with COMPILE carrying the line and column Tint reports', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_BROKEN_RUN)
			const lines = renderWGSLProgram(WGSL_BROKEN_PROGRAM).split('\n')
			const line = lines.findIndex((text) => text.includes(WGSL_BROKEN_MARKER)) + 1
			const failure = requireValue(result.failure, 'the COMPILE failure')
			expect(failure.code).toBe('COMPILE')
			expect(failure.context).toMatchObject({ name: 'broken', line })
			expect(failure.context?.['column']).toBeGreaterThan(0)
			expect(result.batches).toStrictEqual([])
		})

		it('raises each session and batch fault code and leaves the borrowed device alive after destroy', async () => {
			const { page } = await DAWN_SUITE.host
			const faults = await evaluateDawnFaults(page, DAWN_FAULT_RUN)
			expect(faults.second).toBe('VALIDATION')
			expect(faults.late).toBe('VALIDATION')
			expect(faults.aborted).toBe('ABORT')
			expect(faults.discarded).toBe('ABORT')
			expect(faults.alias).toBe('VALIDATION')
			expect(faults.status).toBe('destroyed')
			expect(faults.flight).toStrictEqual([41, 0, 0, 0])
			expect(faults.prepare).toBe('DESTROYED')
			expect(faults.batch).toBe('DESTROYED')
			expect(faults.alive).toStrictEqual([41, 0, 0, 0])
			expect(faults.calls).not.toContain('destroy')
		})

		it('records structural pass and statement traces on a plain Dawn device', async () => {
			const { page } = await DAWN_SUITE.host
			const modes: ReadonlyArray<'pass' | 'statement'> = ['pass', 'statement']
			for (const mode of modes) {
				const result = await evaluateDawnProgram(page, {
					...DAWN_FLUSH_RUN,
					options: { ...DAWN_FLUSH_RUN.options, trace: { mode } },
				})
				expect(result.error).toBeUndefined()
				expect(result.failure).toBeUndefined()
				expect(result.timestamps).toBe(false)
				const sessionTrace = requireValue(result.trace, `${mode} session trace`)
				const lastBatch = requireValue(result.batches.at(-1), `${mode} last batch`)
				const batchTrace = requireValue(lastBatch.trace, `${mode} batch trace`)
				expect(batchTrace).toStrictEqual(sessionTrace)
				expect(batchTrace.mode).toBe(mode)
				expect(batchTrace.dispatches).toBe(DAWN_FLUSH_RUN.batches.at(-1)?.steps.length)
				expect(batchTrace.flushes).toBe(4)
				expect(batchTrace.dropped).toBe(0)
				expect(batchTrace.statements).toHaveLength(1)
				expect(batchTrace.statements[0]?.dispatches).toBe(10)
				expect(batchTrace.statements[0]?.duration).toBeUndefined()
				expect(batchTrace.passes.length).toBe(mode === 'pass' ? 5 : 10)
				expect(batchTrace.passes.every((pass) => pass.duration === undefined)).toBe(true)
			}
		})

		it('records timed pass and statement traces on a Dawn device with timestamp-query', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.features.includes('timestamp-query'), 'adapter lacks timestamp-query feature')
			const modes: ReadonlyArray<'pass' | 'statement'> = ['pass', 'statement']
			for (const mode of modes) {
				const result = await evaluateDawnProgram(
					page,
					{
						...DAWN_FLUSH_RUN,
						options: { ...DAWN_FLUSH_RUN.options, trace: { mode } },
					},
					['timestamp-query'],
				)
				expect(result.error).toBeUndefined()
				expect(result.failure).toBeUndefined()
				expect(result.timestamps).toBe(true)
				const sessionTrace = requireValue(result.trace, `${mode} session trace`)
				const lastBatch = requireValue(result.batches.at(-1), `${mode} last batch`)
				const batchTrace = requireValue(lastBatch.trace, `${mode} batch trace`)
				expect(batchTrace).toStrictEqual(sessionTrace)
				expect(batchTrace.mode).toBe(mode)
				expect(batchTrace.dispatches).toBe(DAWN_FLUSH_RUN.batches.at(-1)?.steps.length)
				expect(batchTrace.flushes).toBe(4)
				expect(batchTrace.dropped).toBe(0)
				expect(batchTrace.passes.length).toBe(mode === 'pass' ? 5 : 10)
				expect(
					batchTrace.passes.every(
						(pass) =>
							typeof pass.duration === 'number' &&
							Number.isFinite(pass.duration) &&
							pass.duration >= 0,
					),
				).toBe(true)
				const statement = requireValue(batchTrace.statements[0], `${mode} statement`)
				const summed = batchTrace.passes.reduce((total, pass) => total + (pass.duration ?? 0), 0)
				expect(statement.duration).toBe(mode === 'pass' ? undefined : summed)
			}
		})

		it('executes batch.flush and double-buffered pipelined reads cleanly on real Dawn', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await page.evaluate(async (coreName) => {
				const gpuAdapter =
					(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
					(await navigator.gpu.requestAdapter())
				if (gpuAdapter === null) throw new Error('missing GPU adapter')
				const device = await gpuAdapter.requestDevice()
				const core: typeof WGSLCore = Reflect.get(globalThis, coreName)
				const session = core.createWGSLSession(device)
				const uniformStruct = core.createWGSLStruct('Shape', { slot: 'u32', val: 'u32' })
				const prog = core.createWGSLProgram({
					name: 'dawnFlushPipelined',
					entry: {
						name: 'main',
						size: [1, 1, 1],
						source: '\tdst[shape.slot] = dst[shape.slot] + shape.val;',
					},
					slots: { dst: { access: 'read_write', element: 'u32' } },
					uniform: { name: 'shape', struct: uniformStruct },
				})
				device.pushErrorScope('validation')
				const stmt = await session.prepare(prog)
				const buf = device.createBuffer({
					size: 32,
					usage: core.WGSL_USAGE.storage | core.WGSL_USAGE.source | core.WGSL_USAGE.destination,
				})
				const bind = stmt.bind({ dst: { buffer: buf } })
				const b0 = session.batch()
				b0.encode(bind, { slot: 0, val: 10 }, [1, 1, 1])
				b0.flush()
				b0.encode(bind, { slot: 0, val: 1 }, [1, 1, 1])
				const r0 = b0.read(buf, 0, 4)
				b0.submit()
				const b1 = session.batch()
				b1.encode(bind, { slot: 1, val: 22 }, [1, 1, 1])
				const r1 = b1.read(buf, 4, 4)
				b1.submit()
				const [ab0, ab1] = await Promise.all([r0, r1])
				await Promise.all([b0.execute(), b1.execute()])
				await session.destroy()
				const err = await device.popErrorScope()
				buf.destroy()
				device.destroy()
				return {
					err: err?.message,
					out0: [...new Uint32Array(ab0)],
					out1: [...new Uint32Array(ab1)],
				}
			}, DAWN_CORE)
			expect(result.err).toBeUndefined()
			expect(result.out0).toStrictEqual([11])
			expect(result.out1).toStrictEqual([22])
		})

		it('runs Dispatch.subgroup_size uniform branch cleanly on real Dawn', async ({ skip }) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const result = await page.evaluate(async (coreName) => {
				const gpuAdapter =
					(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
					(await navigator.gpu.requestAdapter())
				if (gpuAdapter === null) throw new Error('missing GPU adapter')
				const device = await gpuAdapter.requestDevice({ requiredFeatures: ['subgroups'] })
				const core: typeof WGSLCore = Reflect.get(globalThis, coreName)
				const session = core.createWGSLSession(device)
				const uniformStruct = core.createWGSLStruct('Shape', { count: 'u32' })
				const uniformSubgroup = core.createWGSLFragment({
					name: 'sumRowUniform',
					source: [
						'var<workgroup> rowScratch: array<f32, 64>;',
						'',
						'fn sumRowUniform(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {',
						'\tlet local = invocation.local_invocation_index;',
						'\trowScratch[local] = value;',
						'\tworkgroupBarrier();',
						'\tif ((local & 31u) == 0u) {',
						'\t\tvar acc = 0.0;',
						'\t\tfor (var i = 0u; i < 32u; i += 1u) { acc = acc + rowScratch[local + i]; }',
						'\t\trowScratch[local] = acc;',
						'\t}',
						'\tworkgroupBarrier();',
						'\treturn rowScratch[local - (local & 31u)];',
						'}',
					].join('\n'),
					variants: [
						{
							extensions: ['subgroups'],
							source: [
								'var<workgroup> rowScratch: array<f32, 64>;',
								'',
								'fn sumRowUniform(invocation: Invocation, dispatch: Dispatch, value: f32) -> f32 {',
								'\tlet local = invocation.local_invocation_index;',
								'\tif (dispatch.subgroup_size == 32u) {',
								'\t\treturn subgroupAdd(value);',
								'\t}',
								'\trowScratch[local] = value;',
								'\tworkgroupBarrier();',
								'\tif ((local & 31u) == 0u) {',
								'\t\tvar acc = 0.0;',
								'\t\tfor (var i = 0u; i < 32u; i += 1u) { acc = acc + rowScratch[local + i]; }',
								'\t\trowScratch[local] = acc;',
								'\t}',
								'\tworkgroupBarrier();',
								'\treturn rowScratch[local - (local & 31u)];',
								'}',
							].join('\n'),
						},
					],
					workgroup: 64,
				})
				const prog = core.createWGSLProgram({
					name: 'dawnSubgroupFlush',
					entry: {
						name: 'main',
						size: [64, 1, 1],
						source: [
							'\tlet local = invocation.local_invocation_index;',
							'\tlet row = sumRowUniform(invocation, dispatch, f32(local + 1u));',
							'\tif (local == 0u || local == 32u) {',
							'\t\tdst[shape.count + local / 32u] = row;',
							'\t}',
						].join('\n'),
					},
					slots: { dst: { access: 'read_write', element: 'f32' } },
					uniform: { name: 'shape', struct: uniformStruct },
					uses: [uniformSubgroup],
				})
				device.pushErrorScope('validation')
				const stmt = await session.prepare(prog)
				const buf = device.createBuffer({
					size: 64,
					usage: core.WGSL_USAGE.storage | core.WGSL_USAGE.source | core.WGSL_USAGE.destination,
				})
				const bind = stmt.bind({ dst: { buffer: buf } })
				const b0 = session.batch()
				b0.encode(bind, { count: 0 }, [1, 1, 1])
				b0.flush()
				b0.encode(bind, { count: 2 }, [1, 1, 1])
				const r0 = b0.read(buf, 0, 16)
				b0.submit()
				const b1 = session.batch()
				b1.encode(bind, { count: 4 }, [1, 1, 1])
				const r1 = b1.read(buf, 16, 8)
				b1.submit()
				const [ab0, ab1] = await Promise.all([r0, r1])
				await Promise.all([b0.execute(), b1.execute()])
				await session.destroy()
				const err = await device.popErrorScope()
				buf.destroy()
				device.destroy()
				return {
					err: err?.message,
					out0: [...new Float32Array(ab0)],
					out1: [...new Float32Array(ab1)],
				}
			}, DAWN_CORE)
			expect(result.err).toBeUndefined()
			expect(result.out0).toStrictEqual([528, 1552, 528, 1552])
			expect(result.out1).toStrictEqual([528, 1552])
		})
	})

	describe('tier 2 mathematical fragments and twins on Dawn', () => {
		it('reads native sin and cos within the 2^-11 absolute error WGSL allows on [-π, π]', async () => {
			const { page } = await DAWN_SUITE.host
			const angles = Array.from({ length: 64 }, (_, i) =>
				Math.fround(-Math.PI + (2 * Math.PI * (i + 0.5)) / 64),
			)
			const native = await readDawnTrigonometry(page, angles)
			const sines = native.map((entry) => entry.sine)
			const cosines = native.map((entry) => entry.cosine)
			expect(measureMaxAbsError(sines, angles.map(Math.sin))).toBeLessThanOrEqual(2 ** -11)
			expect(measureMaxAbsError(cosines, angles.map(Math.cos))).toBeLessThanOrEqual(2 ** -11)
		})

		it('compiles all 9 Tier 2 fragments standalone via renderWGSLFragment with zero Tint errors', async () => {
			const { page } = await DAWN_SUITE.host
			const device = await createDawnDevice(page)
			try {
				const entries = [
					{
						fragment: WGSL_DOUBLE,
						body: '\tvar a = FloatPair(1.0, 0.0);\n\tvar b = FloatPair(2.0, 0.0);\n\t_ = addDouble(a, b);',
					},
					{
						fragment: WGSL_SPECIAL,
						body: '\tvar x = 0.5;\n\t_ = computeErf(x) + computeLogBeta(1.5, 2.5) + computeBesselZero(x);',
					},
					{
						fragment: WGSL_COMPLEX,
						body: '\tvar z = vec2f(1.0, 2.0);\n\t_ = computeRadixButterfly(z, z, computeTwiddle(1u, 8u, false));',
					},
					{
						fragment: WGSL_QUATERNION,
						body: '\tvar q = buildAxisQuaternion(vec3f(0.0, 0.0, 1.0), 1.0);\n\t_ = computeRotationMatrix(q) * rotateVector(q, vec3f(1.0, 0.0, 0.0));',
					},
					{
						fragment: WGSL_DUAL,
						body: '\tvar d = vec2f(0.5, 1.0);\n\t_ = computeDualSigmoid(d);',
					},
					{
						fragment: WGSL_MATRIX,
						body: '\tvar m = mat3x3f(vec3f(4.0, 1.0, 0.0), vec3f(1.0, 4.0, 1.0), vec3f(0.0, 1.0, 4.0));\n\t_ = factorCholesky3(m);',
					},
					{
						fragment: WGSL_MORTON,
						body: '\tvar p = vec3u(1u, 2u, 3u);\n\t_ = decodeMorton3(encodeMorton3(p));',
					},
					{
						fragment: WGSL_FP8,
						body: '\tvar w = 0x383c0080u;\n\t_ = narrowE4M3Quad(widenE4M3Quad(w)) ^ narrowE5M2Quad(widenE5M2Quad(w));',
					},
					{
						fragment: WGSL_QUASI,
						body: '\tvar idx = 0xffffffffu;\n\t_ = sampleVanDerCorput(idx) + sampleHalton(idx, 3u) + samplePlastic2(idx).x + samplePlastic3(idx).z + sampleSobol2(idx).y;',
					},
				] as const
				const sources = entries.map(
					({ fragment, body }) =>
						`${renderWGSLFragment(fragment)}\n@compute @workgroup_size(1, 1, 1)\nfn main() {\n${body}\n}\n`,
				)
				const results = await readDawnScope(device, sources)
				expect(results).toStrictEqual(entries.map(() => ({ error: undefined, errors: 0 })))
			} finally {
				await device.evaluate((gpu) => gpu.destroy())
				await device.dispose()
			}
		})

		it('executes WGSL_DOUBLE arithmetic, sqrt, normalization, negation, comparison, and edge cases within 2 dfUlp', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const count = 256
			const pairs = Array.from({ length: count }, (_, index) => {
				if (index === 0) return [1e6 + Math.PI, -1e6] as const
				if (index === 1) return [Math.PI, Math.E] as const
				if (index === 2) return [1 / 3, 1 / 7] as const
				const signA = index % 2 === 0 ? 1 : -1
				const signB = index % 3 === 0 ? -1 : 1
				const expA = ((index * 5) % 13) - 6
				const expB = ((index * 7) % 13) - 6
				const a = signA * (1 + ((index * 73 + 11) % 997) / 997) * Math.SQRT2 * 10 ** expA
				const b = signB * (1 + ((index * 131 + 29) % 991) / 991) * Math.LN2 * 10 ** expB
				return [a, b] as const
			})
			const encodedPairs = pairs.map(
				([a, b]) => [encodeWGSLDouble(a), encodeWGSLDouble(b)] as const,
			)
			const pairWords = computeWGSLWords(
				encodedPairs.flatMap(([pa, pb]) => [pa.head, pa.tail, pb.head, pb.tail]),
			)
			const edgeWords = [
				0x0000_0000,
				0x8000_0000,
				0x7f80_0000,
				0xff80_0000,
				0x7fc0_0000,
				requireValue(computeWGSLWords([1])[0]),
				requireValue(computeWGSLWords([-1])[0]),
				requireValue(computeWGSLWords([-2])[0]),
			]
			const prog = createWGSLProgram({
				name: 'tier2DoubleSuite',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
						'\tif (idx < shape.count) {',
						'\t\tlet base = idx * 4u;',
						'\t\tlet a = FloatPair(bitcast<f32>(src[base]), bitcast<f32>(src[base + 1u]));',
						'\t\tlet b = FloatPair(bitcast<f32>(src[base + 2u]), bitcast<f32>(src[base + 3u]));',
						'\t\tvar posA = a;',
						'\t\tif (a.head < 0.0) {',
						'\t\t\tposA = negateDouble(a);',
						'\t\t}',
						'\t\tlet added = addDouble(a, b);',
						'\t\tlet subbed = subtractDouble(a, b);',
						'\t\tlet mulled = multiplyDouble(a, b);',
						'\t\tlet divided = divideDouble(a, b);',
						'\t\tlet rooted = computeDoubleSqrt(posA);',
						'\t\tlet negated = negateDouble(a);',
						'\t\tlet normed = normalizeDouble(FloatPair(a.head, a.tail + a.head * 1.0e-5));',
						'\t\tlet cmp = compareDouble(a, b);',
						'\t\tlet dst = idx * 15u;',
						'\t\tout[dst] = bitcast<u32>(added.head);',
						'\t\tout[dst + 1u] = bitcast<u32>(added.tail);',
						'\t\tout[dst + 2u] = bitcast<u32>(subbed.head);',
						'\t\tout[dst + 3u] = bitcast<u32>(subbed.tail);',
						'\t\tout[dst + 4u] = bitcast<u32>(mulled.head);',
						'\t\tout[dst + 5u] = bitcast<u32>(mulled.tail);',
						'\t\tout[dst + 6u] = bitcast<u32>(divided.head);',
						'\t\tout[dst + 7u] = bitcast<u32>(divided.tail);',
						'\t\tout[dst + 8u] = bitcast<u32>(rooted.head);',
						'\t\tout[dst + 9u] = bitcast<u32>(rooted.tail);',
						'\t\tout[dst + 10u] = bitcast<u32>(negated.head);',
						'\t\tout[dst + 11u] = bitcast<u32>(negated.tail);',
						'\t\tout[dst + 12u] = bitcast<u32>(normed.head);',
						'\t\tout[dst + 13u] = bitcast<u32>(normed.tail);',
						'\t\tout[dst + 14u] = bitcast<u32>(cmp);',
						'\t}',
						'\tif (idx == 0u) {',
						'\t\tlet pZero = FloatPair(bitcast<f32>(edges[0]), bitcast<f32>(edges[0]));',
						'\t\tlet nZero = FloatPair(bitcast<f32>(edges[1]), bitcast<f32>(edges[1]));',
						'\t\tlet pInf = FloatPair(bitcast<f32>(edges[2]), 0.0);',
						'\t\tlet nInf = FloatPair(bitcast<f32>(edges[3]), 0.0);',
						'\t\tlet qNaN = FloatPair(bitcast<f32>(edges[4]), 0.0);',
						'\t\tlet one = FloatPair(bitcast<f32>(edges[5]), 0.0);',
						'\t\tlet negOne = FloatPair(bitcast<f32>(edges[6]), 0.0);',
						'\t\tlet negTwo = FloatPair(bitcast<f32>(edges[7]), 0.0);',
						'\t\tlet e0 = addDouble(nZero, nZero);',
						'\t\tlet e1 = negateDouble(pZero);',
						'\t\tlet e2 = computeDoubleSqrt(pZero);',
						'\t\tlet e3 = computeDoubleSqrt(nZero);',
						'\t\tlet e4 = computeDoubleSqrt(negOne);',
						'\t\tlet e5 = computeDoubleSqrt(pInf);',
						'\t\tlet e6 = addDouble(pInf, one);',
						'\t\tlet e7 = addDouble(pInf, nInf);',
						'\t\tlet e8 = multiplyDouble(pInf, negTwo);',
						'\t\tlet e9 = multiplyDouble(pZero, pInf);',
						'\t\tlet e10 = divideDouble(one, pZero);',
						'\t\tlet e11 = divideDouble(negOne, pZero);',
						'\t\tlet e12 = divideDouble(pZero, pZero);',
						'\t\tlet e13 = normalizeDouble(FloatPair(bitcast<f32>(edges[2]), 1.0));',
						'\t\tlet e14 = addDouble(qNaN, one);',
						'\t\tlet c0 = compareDouble(nZero, pZero);',
						'\t\tlet unnorm = FloatPair(1.0, 1.0e-6);',
						'\t\tlet c1 = compareDouble(unnorm, normalizeDouble(unnorm));',
						'\t\tlet c2 = compareDouble(FloatPair(1.0, 1.0e-10), FloatPair(1.0, 2.0e-10));',
						'\t\tedgeOut[0] = bitcast<u32>(e0.head);',
						'\t\tedgeOut[1] = bitcast<u32>(e0.tail);',
						'\t\tedgeOut[2] = bitcast<u32>(e1.head);',
						'\t\tedgeOut[3] = bitcast<u32>(e1.tail);',
						'\t\tedgeOut[4] = bitcast<u32>(e2.head);',
						'\t\tedgeOut[5] = bitcast<u32>(e2.tail);',
						'\t\tedgeOut[6] = bitcast<u32>(e3.head);',
						'\t\tedgeOut[7] = bitcast<u32>(e3.tail);',
						'\t\tedgeOut[8] = bitcast<u32>(e4.head);',
						'\t\tedgeOut[9] = bitcast<u32>(e4.tail);',
						'\t\tedgeOut[10] = bitcast<u32>(e5.head);',
						'\t\tedgeOut[11] = bitcast<u32>(e5.tail);',
						'\t\tedgeOut[12] = bitcast<u32>(e6.head);',
						'\t\tedgeOut[13] = bitcast<u32>(e6.tail);',
						'\t\tedgeOut[14] = bitcast<u32>(e7.head);',
						'\t\tedgeOut[15] = bitcast<u32>(e7.tail);',
						'\t\tedgeOut[16] = bitcast<u32>(e8.head);',
						'\t\tedgeOut[17] = bitcast<u32>(e8.tail);',
						'\t\tedgeOut[18] = bitcast<u32>(e9.head);',
						'\t\tedgeOut[19] = bitcast<u32>(e9.tail);',
						'\t\tedgeOut[20] = bitcast<u32>(e10.head);',
						'\t\tedgeOut[21] = bitcast<u32>(e10.tail);',
						'\t\tedgeOut[22] = bitcast<u32>(e11.head);',
						'\t\tedgeOut[23] = bitcast<u32>(e11.tail);',
						'\t\tedgeOut[24] = bitcast<u32>(e12.head);',
						'\t\tedgeOut[25] = bitcast<u32>(e12.tail);',
						'\t\tedgeOut[26] = bitcast<u32>(e13.head);',
						'\t\tedgeOut[27] = bitcast<u32>(e13.tail);',
						'\t\tedgeOut[28] = bitcast<u32>(e14.head);',
						'\t\tedgeOut[29] = bitcast<u32>(e14.tail);',
						'\t\tedgeOut[30] = bitcast<u32>(c0);',
						'\t\tedgeOut[31] = bitcast<u32>(c1);',
						'\t\tedgeOut[32] = bitcast<u32>(c2);',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					edges: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
					edgeOut: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_DOUBLE],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: pairWords.length * 4, words: pairWords },
					{ size: edgeWords.length * 4, words: edgeWords },
					{ size: count * 15 * 4, words: [] },
					{ size: 36 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: pairWords.length * 4 },
					edges: { buffer: 1, offset: 0, size: edgeWords.length * 4 },
					out: { buffer: 2, offset: 0, size: count * 15 * 4 },
					edgeOut: { buffer: 3, offset: 0, size: 36 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count }, grid: [count / 64, 1, 1] }],
						reads: [
							{ buffer: 2, offset: 0, count: count * 15 },
							{ buffer: 3, offset: 0, count: 33 },
						],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const outWords = requireValue(res.batches[0]?.reads[0])
			const outFloats = computeWGSLFloats(outWords)
			const metrics = encodedPairs.map(([pa, pb], index) => {
				const da = decodeWGSLDouble(pa)
				const db = decodeWGSLDouble(pb)
				const dst = index * 15
				const addPair = {
					head: requireValue(outFloats[dst]),
					tail: requireValue(outFloats[dst + 1]),
				}
				const subPair = {
					head: requireValue(outFloats[dst + 2]),
					tail: requireValue(outFloats[dst + 3]),
				}
				const mulPair = {
					head: requireValue(outFloats[dst + 4]),
					tail: requireValue(outFloats[dst + 5]),
				}
				const divPair = {
					head: requireValue(outFloats[dst + 6]),
					tail: requireValue(outFloats[dst + 7]),
				}
				const sqrtPair = {
					head: requireValue(outFloats[dst + 8]),
					tail: requireValue(outFloats[dst + 9]),
				}
				const negPair = {
					head: requireValue(outFloats[dst + 10]),
					tail: requireValue(outFloats[dst + 11]),
				}
				const normPair = {
					head: requireValue(outFloats[dst + 12]),
					tail: requireValue(outFloats[dst + 13]),
				}
				const cmp = requireValue(outWords[dst + 14]) | 0
				const validPairs = [addPair, subPair, mulPair, divPair, sqrtPair, negPair, normPair].every(
					isWGSLFloatPair,
				)
				const refAdd = da + db
				const refSub = da - db
				const refMul = da * db
				const refDiv = da / db
				const refSqrt = Math.sqrt(Math.abs(da))
				const refNorm = pa.head + Math.fround(pa.tail + Math.fround(pa.head * Math.fround(1e-5)))
				const refCmp = da < db ? -1 : da > db ? 1 : 0
				return {
					validPairs,
					addRel: Math.abs(decodeWGSLDouble(addPair) - refAdd) / Math.abs(refAdd),
					subRel: Math.abs(decodeWGSLDouble(subPair) - refSub) / Math.abs(refSub),
					mulRel: Math.abs(decodeWGSLDouble(mulPair) - refMul) / Math.abs(refMul),
					divRel: Math.abs(decodeWGSLDouble(divPair) - refDiv) / Math.abs(refDiv),
					sqrtRel: Math.abs(decodeWGSLDouble(sqrtPair) - refSqrt) / Math.abs(refSqrt),
					negOk: decodeWGSLDouble(negPair) === -da,
					normRel: Math.abs(decodeWGSLDouble(normPair) - refNorm) / Math.abs(refNorm),
					cmpOk: cmp === refCmp,
				}
			})
			expect(metrics.every((entry) => entry.validPairs)).toBe(true)
			expect(Math.max(...metrics.map((entry) => entry.addRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(Math.max(...metrics.map((entry) => entry.subRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(Math.max(...metrics.map((entry) => entry.mulRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(Math.max(...metrics.map((entry) => entry.divRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(Math.max(...metrics.map((entry) => entry.sqrtRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(metrics.every((entry) => entry.negOk)).toBe(true)
			expect(Math.max(...metrics.map((entry) => entry.normRel))).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
			expect(metrics.every((entry) => entry.cmpOk)).toBe(true)

			const edgeOutWords = requireValue(res.batches[0]?.reads[1])
			const edgeOutFloats = computeWGSLFloats(edgeOutWords)
			expect(
				decodeWGSLDouble({
					head: requireValue(edgeOutFloats[0]),
					tail: requireValue(edgeOutFloats[1]),
				}),
			).toBe(0)
			expect(edgeOutWords[2]).toBe(0x8000_0000)
			expect(edgeOutWords[4]).toBe(0x0000_0000)
			expect(edgeOutWords[6]).toBe(0x8000_0000)
			expect((requireValue(edgeOutWords[8]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(edgeOutWords[10]).toBe(0x7f80_0000)
			expect(edgeOutWords[12]).toBe(0x7f80_0000)
			expect(edgeOutWords[13]).toBe(0x0000_0000)
			expect((requireValue(edgeOutWords[14]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(edgeOutWords[16]).toBe(0xff80_0000)
			expect((requireValue(edgeOutWords[18]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(edgeOutWords[20]).toBe(0x7f80_0000)
			expect(edgeOutWords[22]).toBe(0xff80_0000)
			expect((requireValue(edgeOutWords[24]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(edgeOutWords[26]).toBe(0x7f80_0000)
			expect(edgeOutWords[27]).toBe(0x0000_0000)
			expect((requireValue(edgeOutWords[28]) & 0x7fff_ffff) > 0x7f80_0000).toBe(true)
			expect(requireValue(edgeOutWords[30]) | 0).toBe(0)
			expect(requireValue(edgeOutWords[31]) | 0).toBe(0)
			expect(requireValue(edgeOutWords[32]) | 0).toBe(-1)
		})

		it('preserves WGSL_DOUBLE division by ±Infinity (R2) and WGSL_EFT/WGSL_DOUBLE prescaling above 8.305646e34 (R3) on Dawn', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const e10 = Math.fround(1e10)
			const e35 = Math.fround(1e35)
			const e36 = Math.fround(1e36)
			const factor = Math.fround(1 + 2 ** -12 + 2 ** -23)
			const srcWords = [
				...computeWGSLWords([1, 0, -1, e10, e35, e36, factor]),
				0x7f80_0000,
				0xff80_0000,
			]
			const prog = createWGSLProgram({
				name: 'tier2DoubleR2R3',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet one = bitcast<f32>(src[0]);',
						'\tlet zero = bitcast<f32>(src[1]);',
						'\tlet negOne = bitcast<f32>(src[2]);',
						'\tlet e10 = bitcast<f32>(src[3]);',
						'\tlet e35 = bitcast<f32>(src[4]);',
						'\tlet e36 = bitcast<f32>(src[5]);',
						'\tlet factor = bitcast<f32>(src[6]);',
						'\tlet pInf = bitcast<f32>(src[7]);',
						'\tlet nInf = bitcast<f32>(src[8]);',
						// R2: non-finite divisor in divideDouble.
						'\tlet r2a = divideDouble(FloatPair(one, zero), FloatPair(pInf, zero));',
						'\tlet r2b = divideDouble(FloatPair(one, zero), FloatPair(nInf, zero));',
						'\tlet r2c = divideDouble(FloatPair(zero, zero), FloatPair(pInf, zero));',
						'\tlet r2d = divideDouble(FloatPair(negOne, zero), FloatPair(nInf, zero));',
						// R3: computeExactProduct, multiplyDouble, and divideDouble above FLT_MAX / 4097.
						'\tlet r3a = computeExactProduct(e36, one);',
						'\tlet r3b = multiplyDouble(FloatPair(e35, zero), FloatPair(one, zero));',
						'\tlet r3c = multiplyDouble(FloatPair(e36, zero), FloatPair(one, zero));',
						'\tlet r3d = divideDouble(FloatPair(one, zero), FloatPair(e35, zero));',
						'\tlet r3e = divideDouble(FloatPair(e36, zero), FloatPair(e36, zero));',
						'\tlet r3f = computeExactProduct(e36, factor);',
						'\tlet r3g = divideDouble(FloatPair(e10, zero), FloatPair(e35, zero));',
						'\tout[0] = bitcast<u32>(r2a.head);',
						'\tout[1] = bitcast<u32>(r2a.tail);',
						'\tout[2] = bitcast<u32>(r2b.head);',
						'\tout[3] = bitcast<u32>(r2b.tail);',
						'\tout[4] = bitcast<u32>(r2c.head);',
						'\tout[5] = bitcast<u32>(r2c.tail);',
						'\tout[6] = bitcast<u32>(r2d.head);',
						'\tout[7] = bitcast<u32>(r2d.tail);',
						'\tout[8] = bitcast<u32>(r3a.head);',
						'\tout[9] = bitcast<u32>(r3a.tail);',
						'\tout[10] = bitcast<u32>(r3b.head);',
						'\tout[11] = bitcast<u32>(r3b.tail);',
						'\tout[12] = bitcast<u32>(r3c.head);',
						'\tout[13] = bitcast<u32>(r3c.tail);',
						'\tout[14] = bitcast<u32>(r3d.head);',
						'\tout[15] = bitcast<u32>(r3d.tail);',
						'\tout[16] = bitcast<u32>(r3e.head);',
						'\tout[17] = bitcast<u32>(r3e.tail);',
						'\tout[18] = bitcast<u32>(r3f.head);',
						'\tout[19] = bitcast<u32>(r3f.tail);',
						'\tout[20] = bitcast<u32>(r3g.head);',
						'\tout[21] = bitcast<u32>(r3g.tail);',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_EFT, WGSL_DOUBLE],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: srcWords.length * 4, words: srcWords },
					{ size: 22 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: srcWords.length * 4 },
					out: { buffer: 1, offset: 0, size: 22 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 22 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const floats = computeWGSLFloats(words)

			// R2: (1,0)/(+Inf,0) -> (+0,0), (1,0)/(-Inf,0) -> (-0,0), (0,0)/(+Inf,0) -> (+0,0), (-1,0)/(-Inf,0) -> (+0,0).
			expect(words.slice(0, 8)).toStrictEqual([
				0x0000_0000, 0x0000_0000, 0x8000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
				0x0000_0000,
			])

			// R3: computeExactProduct(1e36, 1.0), multiplyDouble({1e35|1e36,0},{1,0}), divideDouble({1|1e10,0},{1e35,0}), divideDouble({1e36,0},{1e36,0}).
			const e35Word = requireValue(computeWGSLWords([e35])[0])
			const e36Word = requireValue(computeWGSLWords([e36])[0])
			expect(words[8]).toBe(e36Word)
			expect(words[9]).toBe(0x0000_0000)
			expect(words[10]).toBe(e35Word)
			expect(words[11]).toBe(0x0000_0000)
			expect(words[12]).toBe(e36Word)
			expect(words[13]).toBe(0x0000_0000)

			// 1 / 1e35 has tail ~ -1.28e-43 < 2^-126 (subnormal under GPU FTZ), so head is exact nearest f32 and never NaN.
			const invE35Pair = { head: requireValue(floats[14]), tail: requireValue(floats[15]) }
			expect(isWGSLFloatPair(invE35Pair)).toBe(true)
			expect(invE35Pair.head).toBe(Math.fround(1 / e35))
			const invE35Ref = 1 / e35
			expect(Math.abs(decodeWGSLDouble(invE35Pair) - invE35Ref) / invE35Ref).toBeLessThanOrEqual(
				2 ** -24,
			)

			expect(words[16]).toBe(0x3f80_0000)
			expect(words[17]).toBe(0x0000_0000)

			const prodPair = { head: requireValue(floats[18]), tail: requireValue(floats[19]) }
			expect(isWGSLFloatPair(prodPair)).toBe(true)
			expect(prodPair.head).toBe(Math.fround(e36 * factor))
			expect(prodPair.tail).not.toBe(0)
			expect(decodeWGSLDouble(prodPair)).toBe(e36 * factor)

			// 1e10 / 1e35 = 1e-25 > 2^-102 keeps both head and tail normal across the prescaled > 8.305646e34 divisor.
			const divHighPair = { head: requireValue(floats[20]), tail: requireValue(floats[21]) }
			expect(isWGSLFloatPair(divHighPair)).toBe(true)
			const divHighRef = e10 / e35
			expect(Math.abs(decodeWGSLDouble(divHighPair) - divHighRef) / divHighRef).toBeLessThanOrEqual(
				DOUBLE_FLOAT_ULP_BAR,
			)
		})

		it('keeps every guarded intermediate un-folded at rounding operands, complementary guard operands, literal operands, and non-finite inputs', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const infinity = Number.POSITIVE_INFINITY
			const values = [1, 1.5, -1.25, 3, -7.3, 1e-3, 1e10, -1e-15, 1e20].map(Math.fround)
			const complements = values.map((value) => [value, complementFloat(value)] as const)
			const ordered = complements.map(([left, right]) =>
				Math.abs(left) >= Math.abs(right) ? ([left, right] as const) : ([right, left] as const),
			)
			const literals = [
				complementFloat(1),
				...Array.from({ length: 24 }, (_, i) => (i % 2 === 0 ? 1 : -1) * 0.7 ** i * 0.913),
			].map(Math.fround)
			const edges: ReadonlyArray<readonly [number, number]> = [
				[infinity, 1],
				[-1, -infinity],
				[infinity, -infinity],
				[Number.NaN, 1],
				[1, Number.NaN],
			]

			// computeLogOnePlus compares 1 + value with -value, and only value in [1, 2) can complement it above -1.
			const logs = findComplementaryFloats(0xbf80_0000, 0xc000_0000, (value) => 1 - value).map(
				(value) => -value,
			)
			expect(computeWGSLWords(logs)).toStrictEqual([0x3fd5_5555])
			// Rounding 1 + value moves each of these by 19%, which a folded (1 + value) - 1 leaves in the result.
			const smallLogs = [1e-7, 2e-7, 3e-7].map(Math.fround)
			// computeSpecialReducedSin compares π/2 - |head| with head, whose exponents allow a complement only in [2, 4), where none exists.
			expect(
				findComplementaryFloats(0x4000_0000, 0x4080_0000, (value) => 1.5707963705062866 - value),
			).toStrictEqual([])
			const angles = [0.8, 1, 1.25, 1.5, -0.8, -1.5].map(Math.fround)
			// Merging the two π/2 constants of computeSpecialReducedSin puts computeSinc 3 ULP away at each of these.
			const sincs = computeWGSLFloats([
				0x3f49_8a06, 0x413b_e293, 0x413b_f665, 0x413c_0015, 0x41b6_3707, 0x41b6_37f1, 0x41b6_3ba0,
			])

			// The first quotient complements the divisor in one set, and the second quotient does in the other.
			const firstQuotients = complements.flatMap(([divisor, quotient]) => {
				const head = Math.fround(quotient * divisor)
				return Math.fround(head / divisor) === quotient ? [[head, 0, divisor, 0] as const] : []
			})
			const secondQuotients = complements.flatMap(([divisor, quotient]) => {
				const head = divisor * 2 ** (28 - Math.floor(Math.log2(Math.abs(divisor))))
				const tail = Math.fround(quotient * divisor)
				return Math.fround(tail / divisor) === quotient ? [[head, tail, divisor, 0] as const] : []
			})
			expect(firstQuotients.length).toBeGreaterThan(0)
			expect(secondQuotients.length).toBeGreaterThan(0)
			// Every quotient here rounds, so a folded (a / b) * b hides the remainder that corrects it.
			const roundedQuotients = [
				[1, 3],
				[-10, 7],
				[Math.PI, Math.E],
				[1e10, 1e35],
				...Array.from({ length: 24 }, (_, i) => [
					1.37 ** i,
					(i % 2 === 0 ? 1 : -1) * 0.913 ** i * 3,
				]),
			].map(
				([dividend = 0, divisor = 0]) =>
					[Math.fround(dividend), 0, Math.fround(divisor), 0] as const,
			)
			const quotients = [...firstQuotients, ...secondQuotients, ...roundedQuotients]
			// Each tail here is subnormal, so only the head is comparable; a folded second quotient turns the pair into NaN.
			const tinyQuotients = [
				[1, 1e35],
				[-3, 2e35],
				[5, 1e36],
			].map(
				([dividend = 0, divisor = 0]) =>
					[Math.fround(dividend), 0, Math.fround(divisor), 0] as const,
			)
			// computeExactSum guards the head sum that addDouble also guards, so removing the addDouble guard alone fails no case.
			const doubleSums = complements.map(([left, right]) => {
				const head = Math.fround(Math.max(Math.abs(left), Math.abs(right)) * 2 ** 26)
				return [head, left, Math.fround(head * -1.5), right] as const
			})
			const literalSum = [0.9189385175704956, 1.56343402e-8].map(Math.fround)
			const literalHead = requireValue(literalSum[0])
			const literalTail = requireValue(literalSum[1])

			interface GuardCase {
				readonly operation: number
				readonly input: readonly [number, number, number, number]
				readonly expected: readonly [number, number]
				/** Relative bound on `head + tail`; absent with `ulp` for operations WGSL rounds correctly. */
				readonly bound?: number
				/** Bound on the f32 ULP distance between `head` and the expected head. */
				readonly ulp?: number
			}
			const cases: readonly GuardCase[] = [
				...logs.map((value): GuardCase => ({
					operation: 0,
					input: [value, 0, 0, 0],
					expected: [Math.log1p(value), 0],
					bound: 1e-5,
				})),
				...smallLogs.map((value): GuardCase => ({
					operation: 0,
					input: [value, 0, 0, 0],
					expected: [Math.log1p(value), 0],
					bound: 1e-2,
				})),
				...[infinity, Number.NaN].map((value): GuardCase => ({
					operation: 0,
					input: [value, 0, 0, 0],
					expected: [value, 0],
				})),
				...[...complements, ...edges].map(([left, right]): GuardCase => ({
					operation: 1,
					input: [left, right, 0, 0],
					expected: computeExactSumReference(left, right),
				})),
				...[...ordered, ...edges].map(([left, right]): GuardCase => ({
					operation: 2,
					input: [left, right, 0, 0],
					expected: computeOrderedSumReference(left, right),
				})),
				...[...complements, ...edges].map(([left, right]): GuardCase => ({
					operation: 3,
					input: [left, right, 0, 0],
					expected: computeCompensatedReference(left, right),
				})),
				...[
					...doubleSums,
					...edges.flatMap(([left, right]) => [
						[left, 0, right, 0] as const,
						[1, left, 1, right] as const,
					]),
				].map((input): GuardCase => ({
					operation: 4,
					input,
					expected: computeDoubleSumReference([input[0], input[1]], [input[2], input[3]]),
				})),
				...quotients.map((input): GuardCase => ({
					operation: 5,
					input,
					expected: [(input[0] + input[1]) / input[2], 0],
					bound: DOUBLE_FLOAT_ULP_BAR,
				})),
				...tinyQuotients.map((input): GuardCase => ({
					operation: 5,
					input,
					expected: [input[0] / input[2], 0],
					bound: 2 ** -24,
				})),
				...edges.map(([left, right]): GuardCase => ({
					operation: 5,
					input: [left, 0, right, 0],
					expected: [left / right, 0],
				})),
				...angles.map((angle): GuardCase => ({
					operation: 6,
					input: [angle, 0, 0, 0],
					expected: [Math.sin(angle), 0],
					ulp: 2,
				})),
				...[infinity, -infinity, Number.NaN].map((value): GuardCase => ({
					operation: 6,
					input: [value, 0, 0, 0],
					expected: [Number.NaN, 0],
				})),
				...[...sincs, infinity, -infinity, Number.NaN].map((value): GuardCase => ({
					operation: 7,
					input: [value, 0, 0, 0],
					expected: [computeSincReference(value), 0],
					ulp: 2,
				})),
				...literals.flatMap((value): readonly GuardCase[] => [
					{
						operation: 8,
						input: [0, value, 0, 0],
						expected: computeExactSumReference(1, value),
					},
					{
						operation: 9,
						input: [0, value, 0, 0],
						expected: computeOrderedSumReference(1, value),
					},
					{
						operation: 10,
						input: [0, value, 0, 0],
						expected: computeCompensatedReference(1, value),
					},
					{
						operation: 11,
						input: [0, 0, value, Math.fround(value * 2 ** -26)],
						expected: computeDoubleSumReference(
							[literalHead, literalTail],
							[value, Math.fround(value * 2 ** -26)],
						),
					},
				]),
			]
			const count = cases.length
			const operations = cases.map((entry) => entry.operation)
			const inputWords = computeWGSLWords(cases.flatMap((entry) => entry.input))
			const prog = createWGSLProgram({
				name: 'guardedIntermediates',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
						'\tif (idx < shape.count) {',
						'\t\tlet a = bitcast<f32>(src[4u * idx]);',
						'\t\tlet b = bitcast<f32>(src[4u * idx + 1u]);',
						'\t\tlet c = bitcast<f32>(src[4u * idx + 2u]);',
						'\t\tlet d = bitcast<f32>(src[4u * idx + 3u]);',
						'\t\tvar pair = FloatPair(0.0, 0.0);',
						'\t\tvar state = CompensatedSum(0.0, 0.0);',
						'\t\tswitch (operations[idx]) {',
						'\t\t\tcase 0u: { pair.head = computeLogOnePlus(a); }',
						'\t\t\tcase 1u: { pair = computeExactSum(a, b); }',
						'\t\t\tcase 2u: { pair = computeOrderedSum(a, b); }',
						'\t\t\tcase 3u: { state = pushCompensatedSum(CompensatedSum(a, 0.0), b); }',
						'\t\t\tcase 4u: { pair = addDouble(FloatPair(a, b), FloatPair(c, d)); }',
						'\t\t\tcase 5u: { pair = divideDouble(FloatPair(a, b), FloatPair(c, d)); }',
						'\t\t\tcase 6u: { pair.head = computeSpecialReducedSin(FloatPair(a, b)); }',
						'\t\t\tcase 7u: { pair.head = computeSinc(a); }',
						'\t\t\tcase 8u: { pair = computeExactSum(1.0, b); }',
						'\t\t\tcase 9u: { pair = computeOrderedSum(1.0, b); }',
						'\t\t\tcase 10u: { state = pushCompensatedSum(CompensatedSum(1.0, 0.0), b); }',
						'\t\t\tdefault: { pair = addDouble(FloatPair(0.9189385175704956, 1.56343402e-8), FloatPair(c, d)); }',
						'\t\t}',
						'\t\tif (operations[idx] == 3u || operations[idx] == 10u) {',
						'\t\t\tpair = FloatPair(state.sum, state.error);',
						'\t\t}',
						'\t\tout[2u * idx] = bitcast<u32>(pair.head);',
						'\t\tout[2u * idx + 1u] = bitcast<u32>(pair.tail);',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					operations: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_MATH, WGSL_COMPENSATED, WGSL_SPECIAL],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: inputWords.length * 4, words: inputWords },
					{ size: count * 4, words: operations },
					{ size: count * 2 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: inputWords.length * 4 },
					operations: { buffer: 1, offset: 0, size: count * 4 },
					out: { buffer: 2, offset: 0, size: count * 2 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count }, grid: [Math.ceil(count / 64), 1, 1] }],
						reads: [{ buffer: 2, offset: 0, count: count * 2 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const floats = computeWGSLFloats(words)
			const mismatches = cases.flatMap((entry, index) => {
				const actual = [requireValue(floats[2 * index]), requireValue(floats[2 * index + 1])]
				const [head = 0, tail = 0] = actual
				const [wantHead, wantTail] = entry.expected
				if (entry.ulp !== undefined) {
					const distance = measureFloatUlp(requireValue(words[2 * index]), wantHead)
					return distance <= entry.ulp ? [] : [{ ...entry, actual }]
				}
				const wanted = wantHead + wantTail
				const met =
					entry.bound === undefined
						? Object.is(head, wantHead) && Object.is(tail, wantTail)
						: Math.abs(head + tail - wanted) <= entry.bound * Math.abs(wanted)
				return met ? [] : [{ ...entry, actual }]
			})
			expect(mismatches).toStrictEqual([])
		})

		it('executes all 11 WGSL_SPECIAL functions across dense domains and edges within 2 and 3 ULP bounds', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const count = 256
			const commonEdges = [
				0,
				-0,
				2 ** -149,
				-(2 ** -149),
				2 ** -126,
				-(2 ** -126),
				Number.POSITIVE_INFINITY,
				Number.NEGATIVE_INFINITY,
				Number.NaN,
			]
			const erfInputs = [
				...commonEdges,
				2 ** -122,
				-(2 ** -122),
				0.5,
				-0.5,
				1,
				-1,
				4,
				-4,
				...Array.from({ length: count - 17 }, (_, i) => -4.5 + (9 * i) / (count - 18)),
			].map(Math.fround)
			const erfcInputs = [
				...commonEdges,
				-4,
				0.5,
				2,
				4,
				5,
				6,
				7,
				8,
				9,
				9.5,
				10,
				10.1,
				20,
				...Array.from({ length: count - 22 }, (_, i) => -4.5 + (14.6 * i) / (count - 23)),
			].map(Math.fround)
			const invErfInputs = [
				...commonEdges,
				1,
				-1,
				1.5,
				-1.5,
				0.78,
				-0.78,
				0.99,
				-0.99,
				0.9999,
				-0.9999,
				0.999_999,
				-0.999_999,
				...Array.from({ length: count - 21 }, (_, i) => -0.999 + (1.998 * i) / (count - 22)),
			].map(Math.fround)
			const logGammaInputs = [
				...commonEdges,
				1,
				2,
				-1,
				-2,
				-10,
				0.5,
				1.5,
				2.5,
				1 + 1e-5,
				2 - 1e-5,
				14,
				1e5,
				...Array.from({ length: 140 }, (_, i) => 0.01 + (25 * i) / 139),
				...Array.from(
					{ length: count - 161 },
					(_, i) => -(i * 0.27 + 0.13) - (i % 2 === 0 ? 0 : 0.21),
				),
			].map(Math.fround)
			const gammaInputs = [
				...commonEdges,
				1,
				2,
				-1,
				-2,
				0.5,
				-0.5,
				35,
				35.5,
				-36.5,
				-42.5,
				-46.5,
				...Array.from({ length: 140 }, (_, i) => 0.02 + (34.9 * i) / 139),
				...Array.from(
					{ length: count - 160 },
					(_, i) => -0.15 - Math.floor(i * 0.45) - ((i % 7) + 1) * 0.1,
				),
			].map(Math.fround)
			const betaR4Edges: ReadonlyArray<readonly [number, number]> = [
				// Subnormals under FTZ (R4).
				[Math.fround(1.401298464324817e-45), Math.fround(2.5)],
				[Math.fround(1.401298464324817e-45), Math.fround(1)],
				[Math.fround(2.802596928649634e-45), Math.fround(14)],
				[Math.fround(1.1754942106924411e-38), Math.fround(20)],
				[Math.fround(1.401298464324817e-45), Math.fround(2.802596928649634e-45)],
				// Huge finite inputs > 8.305646e34 (R4).
				[Math.fround(1), Math.fround(1e35)],
				[Math.fround(1), Math.fround(1e36)],
				[Math.fround(20), Math.fround(1e36)],
				[Math.fround(8.31e34), Math.fround(100)],
				[Math.fround(1e36), Math.fround(1e36)],
			]
			const betaEdges: ReadonlyArray<readonly [number, number]> = [
				[1, 1],
				[0, 1],
				[-1, 2],
				[2, -0.5],
				[Number.POSITIVE_INFINITY, 2],
				[2, Number.POSITIVE_INFINITY],
				[Number.NaN, 1],
				[1, Number.NaN],
				[0.01, 500],
				[0.005, 1000],
				[14, 14],
				[50, 200],
				...betaR4Edges,
			]
			const betaPairs: ReadonlyArray<readonly [number, number]> = [
				...betaEdges,
				...Array.from({ length: count - betaEdges.length }, (_, i): readonly [number, number] => {
					const a = i % 3 === 0 ? 0.05 + (i % 13) * 1.1 : 14 + (i % 40) * 5.25
					const b = i % 2 === 0 ? 0.05 + ((i * 7) % 19) * 0.75 : 15 + ((i * 11) % 60) * 7.5
					return [Math.fround(a), Math.fround(b)]
				}),
			]
			const sincInputs = [
				...commonEdges,
				0.01,
				-0.01,
				0.049,
				0.051,
				Math.PI,
				...Array.from({ length: count - 14 }, (_, i) => -55 + (110 * i) / (count - 15)),
			].map(Math.fround)
			const piTrigInputs = [
				...commonEdges,
				0.5,
				-0.5,
				1,
				-1,
				1.5,
				-1.5,
				2,
				-2,
				100,
				-100,
				1000,
				1_000_000,
				8_388_608,
				8_388_609,
				-8_388_609,
				16_777_216,
				...Array.from({ length: count - 25 }, (_, i) => -18.37 + (36.74 * i) / (count - 26)),
			].map(Math.fround)
			const besselInputs = [
				...commonEdges,
				1,
				3.75,
				-3.75,
				8,
				25,
				-25,
				88,
				-88,
				95,
				-95,
				...Array.from({ length: count - 19 }, (_, i) => -86 + (172 * i) / (count - 20)),
			].map(Math.fround)
			const scaledBesselInputs = [
				...commonEdges,
				1.5,
				3.75,
				8,
				25,
				100,
				-100,
				...Array.from({ length: count - 15 }, (_, i) => -180 + (360 * i) / (count - 16)),
			].map(Math.fround)

			const allInputWords = computeWGSLWords([
				...erfInputs,
				...erfcInputs,
				...invErfInputs,
				...logGammaInputs,
				...gammaInputs,
				...betaPairs.map(([a]) => a),
				...betaPairs.map(([, b]) => b),
				...sincInputs,
				...piTrigInputs,
				...piTrigInputs,
				...besselInputs,
				...scaledBesselInputs,
			])
			const prog = createWGSLProgram({
				name: 'tier2SpecialSuite',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
						'\tif (idx < shape.count) {',
						'\t\tlet n = shape.count;',
						'\t\tout[idx] = bitcast<u32>(computeErf(bitcast<f32>(src[idx])));',
						'\t\tout[n + idx] = bitcast<u32>(computeErfc(bitcast<f32>(src[n + idx])));',
						'\t\tout[2u * n + idx] = bitcast<u32>(computeInverseErf(bitcast<f32>(src[2u * n + idx])));',
						'\t\tout[3u * n + idx] = bitcast<u32>(computeLogGamma(bitcast<f32>(src[3u * n + idx])));',
						'\t\tout[4u * n + idx] = bitcast<u32>(computeGamma(bitcast<f32>(src[4u * n + idx])));',
						'\t\tout[5u * n + idx] = bitcast<u32>(computeLogBeta(bitcast<f32>(src[5u * n + idx]), bitcast<f32>(src[6u * n + idx])));',
						'\t\tout[6u * n + idx] = bitcast<u32>(computeSinc(bitcast<f32>(src[7u * n + idx])));',
						'\t\tout[7u * n + idx] = bitcast<u32>(computeSinPi(bitcast<f32>(src[8u * n + idx])));',
						'\t\tout[8u * n + idx] = bitcast<u32>(computeCosPi(bitcast<f32>(src[9u * n + idx])));',
						'\t\tout[9u * n + idx] = bitcast<u32>(computeBesselZero(bitcast<f32>(src[10u * n + idx])));',
						'\t\tout[10u * n + idx] = bitcast<u32>(computeScaledBesselZero(bitcast<f32>(src[11u * n + idx])));',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_SPECIAL],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: allInputWords.length * 4, words: allInputWords },
					{ size: count * 11 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: allInputWords.length * 4 },
					out: { buffer: 1, offset: 0, size: count * 11 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count }, grid: [count / 64, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: count * 11 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const erfOut = out.slice(0, count)
			const erfcOut = out.slice(count, count * 2)
			const invErfOut = out.slice(count * 2, count * 3)
			const logGammaOut = out.slice(count * 3, count * 4)
			const gammaOut = out.slice(count * 4, count * 5)
			const logBetaOut = out.slice(count * 5, count * 6)
			const sincOut = out.slice(count * 6, count * 7)
			const sinPiOut = out.slice(count * 7, count * 8)
			const cosPiOut = out.slice(count * 8, count * 9)
			const besselOut = out.slice(count * 9, count * 10)
			const scaledBesselOut = out.slice(count * 10, count * 11)

			expect(measureMaxFloatUlp(erfOut, erfInputs.map(computeWGSLErf))).toBeLessThanOrEqual(2)
			expect(measureMaxFloatUlp(erfcOut, erfcInputs.map(computeWGSLErfc))).toBeLessThanOrEqual(3)
			expect(
				measureMaxFloatUlp(invErfOut, invErfInputs.map(computeWGSLInverseErf)),
			).toBeLessThanOrEqual(2)
			expect(
				measureMaxFloatUlp(logGammaOut, logGammaInputs.map(computeWGSLLogGamma)),
			).toBeLessThanOrEqual(3)
			expect(
				measureMaxFloatUlp(gammaOut, gammaInputs.map(computeGammaReference)),
			).toBeLessThanOrEqual(3)
			expect(
				measureMaxFloatUlp(
					logBetaOut,
					betaPairs.map(([a, b]) => computeLogBetaReference(a, b)),
				),
			).toBeLessThanOrEqual(3)
			expect(measureMaxFloatUlp(sincOut, sincInputs.map(computeSincReference))).toBeLessThanOrEqual(
				2,
			)
			expect(
				measureMaxFloatUlp(sinPiOut, piTrigInputs.map(computeSinPiReference)),
			).toBeLessThanOrEqual(2)
			expect(
				measureMaxFloatUlp(cosPiOut, piTrigInputs.map(computeCosPiReference)),
			).toBeLessThanOrEqual(2)
			expect(
				measureMaxFloatUlp(besselOut, besselInputs.map(computeBesselReference)),
			).toBeLessThanOrEqual(3)
			expect(
				measureMaxFloatUlp(scaledBesselOut, scaledBesselInputs.map(computeScaledBesselReference)),
			).toBeLessThanOrEqual(3)

			// Signed-zero, large-integer sinPi/cosPi, and deep erfc tail exact checks.
			expect(erfOut[1]).toBe(0x8000_0000)
			expect(invErfOut[1]).toBe(0x8000_0000)
			expect(sinPiOut[1]).toBe(0x8000_0000)
			expect(sinPiOut[17]).toBe(0x0000_0000)
			expect(sinPiOut[21]).toBe(0x0000_0000)
			expect(sinPiOut[23]).toBe(0x8000_0000)
			expect(cosPiOut[21]).toBe(requireValue(computeWGSLWords([1])[0]))
			expect(cosPiOut[22]).toBe(requireValue(computeWGSLWords([-1])[0]))
			expect(cosPiOut[24]).toBe(requireValue(computeWGSLWords([1])[0]))
			const erfcTailAt9 = requireValue(computeWGSLFloats([requireValue(erfcOut[17])])[0])
			expect(erfcTailAt9).toBeGreaterThan(3e-37)
			expect(erfcTailAt9).toBeLessThan(5e-37)

			// Explicit R4 checks: all 10 subnormal and huge (> 8.305646e34) computeLogBeta outputs are finite and <= 3 ULP.
			const betaR4Start = betaEdges.length - betaR4Edges.length
			const betaR4Out = logBetaOut.slice(betaR4Start, betaEdges.length)
			const betaR4Refs = betaR4Edges.map(([a, b]) => computeLogBetaReference(a, b))
			expect(betaR4Out.every((word) => (word & 0x7f80_0000) !== 0x7f80_0000)).toBe(true)
			expect(measureMaxFloatUlp(betaR4Out, betaR4Refs)).toBeLessThanOrEqual(3)
		})

		it('executes WGSL_COMPLEX operations, Smith overflow-safe division, twiddles, and an 8-point FFT roundtrip', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const signal: ReadonlyArray<readonly [number, number]> = [
				[1.5, -0.5],
				[-2, 1.25],
				[0.75, 3],
				[-0.25, -1.5],
				[2.5, 0.5],
				[-1, 2],
				[0.5, -2.25],
				[1.25, 0.75],
			]
			const extraWords = [
				0x7f80_0000,
				0x8000_0000,
				...computeWGSLWords([3e38, 1e38, 2e38, -2e38]),
				...computeWGSLWords(signal.flat()),
			]
			const prog = createWGSLProgram({
				name: 'tier2ComplexSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet inf = bitcast<f32>(src[0]);',
						'\tlet nZero = bitcast<f32>(src[1]);',
						'\tlet big3 = bitcast<f32>(src[2]);',
						'\tlet big1 = bitcast<f32>(src[3]);',
						'\tlet big2 = bitcast<f32>(src[4]);',
						'\tlet negBig2 = bitcast<f32>(src[5]);',
						'\tlet conj = conjugateComplex(vec2f(3.0, -4.0));',
						'\tlet prod = multiplyComplex(vec2f(3.0, 2.0), vec2f(1.0, -4.0));',
						'\tlet divStd = divideComplex(vec2f(4.0, 2.0), vec2f(1.0, 1.0));',
						'\tlet divBig = divideComplex(vec2f(big3, big1), vec2f(big3, big1));',
						'\tlet divNumBig = divideComplex(vec2f(big2, negBig2), vec2f(1.0, 1.0));',
						'\tlet divInf = divideComplex(vec2f(1.0, 2.0), vec2f(inf, inf));',
						'\tlet sqrtPos = computeComplexSqrt(vec2f(3.0, 4.0));',
						'\tlet sqrtNegPos = computeComplexSqrt(vec2f(-4.0, 0.0));',
						'\tlet sqrtNegNeg = computeComplexSqrt(vec2f(-4.0, nZero));',
						'\tlet expEuler = computeComplexExp(vec2f(0.0, 3.14159265));',
						'\tlet logVal = computeComplexLog(vec2f(-3.0, 4.0));',
						'\tlet twZero = computeTwiddle(0u, 0u, false);',
						'\tlet twQ = computeTwiddle(2u, 8u, false);',
						'\tlet twQInv = computeTwiddle(2u, 8u, true);',
						'\tout[0] = conj.x;',
						'\tout[1] = conj.y;',
						'\tout[2] = prod.x;',
						'\tout[3] = prod.y;',
						'\tout[4] = divStd.x;',
						'\tout[5] = divStd.y;',
						'\tout[6] = divBig.x;',
						'\tout[7] = divBig.y;',
						'\tout[8] = divNumBig.x;',
						'\tout[9] = divNumBig.y;',
						'\tout[10] = divInf.x;',
						'\tout[11] = divInf.y;',
						'\tout[12] = sqrtPos.x;',
						'\tout[13] = sqrtPos.y;',
						'\tout[14] = sqrtNegPos.x;',
						'\tout[15] = sqrtNegPos.y;',
						'\tout[16] = sqrtNegNeg.x;',
						'\tout[17] = sqrtNegNeg.y;',
						'\tout[18] = expEuler.x;',
						'\tout[19] = expEuler.y;',
						'\tout[20] = logVal.x;',
						'\tout[21] = logVal.y;',
						'\tout[22] = twZero.x;',
						'\tout[23] = twZero.y;',
						'\tout[24] = twQ.x;',
						'\tout[25] = twQ.y;',
						'\tout[26] = twQInv.x;',
						'\tout[27] = twQInv.y;',
						// 8-point forward DIT radix-2 FFT then inverse FFT roundtrip.
						'\tvar x: array<vec2f, 8>;',
						'\tfor (var i = 0u; i < 8u; i += 1u) {',
						'\t\tx[i] = vec2f(bitcast<f32>(src[6u + i * 2u]), bitcast<f32>(src[7u + i * 2u]));',
						'\t}',
						'\tvar f = array<vec2f, 8>(x[0], x[4], x[2], x[6], x[1], x[5], x[3], x[7]);',
						'\tfor (var k = 0u; k < 8u; k += 2u) {',
						'\t\tlet b = computeRadixButterfly(f[k], f[k + 1u], computeTwiddle(0u, 2u, false));',
						'\t\tf[k] = b.even;',
						'\t\tf[k + 1u] = b.odd;',
						'\t}',
						'\tfor (var g = 0u; g < 8u; g += 4u) {',
						'\t\tfor (var j = 0u; j < 2u; j += 1u) {',
						'\t\t\tlet b = computeRadixButterfly(f[g + j], f[g + j + 2u], computeTwiddle(j, 4u, false));',
						'\t\t\tf[g + j] = b.even;',
						'\t\t\tf[g + j + 2u] = b.odd;',
						'\t\t}',
						'\t}',
						'\tfor (var j = 0u; j < 4u; j += 1u) {',
						'\t\tlet b = computeRadixButterfly(f[j], f[j + 4u], computeTwiddle(j, 8u, false));',
						'\t\tf[j] = b.even;',
						'\t\tf[j + 4u] = b.odd;',
						'\t}',
						'\tfor (var i = 0u; i < 8u; i += 1u) {',
						'\t\tout[28u + i * 2u] = f[i].x;',
						'\t\tout[29u + i * 2u] = f[i].y;',
						'\t}',
						'\tvar r = array<vec2f, 8>(f[0], f[4], f[2], f[6], f[1], f[5], f[3], f[7]);',
						'\tfor (var k = 0u; k < 8u; k += 2u) {',
						'\t\tlet b = computeRadixButterfly(r[k], r[k + 1u], computeTwiddle(0u, 2u, true));',
						'\t\tr[k] = b.even;',
						'\t\tr[k + 1u] = b.odd;',
						'\t}',
						'\tfor (var g = 0u; g < 8u; g += 4u) {',
						'\t\tfor (var j = 0u; j < 2u; j += 1u) {',
						'\t\t\tlet b = computeRadixButterfly(r[g + j], r[g + j + 2u], computeTwiddle(j, 4u, true));',
						'\t\t\tr[g + j] = b.even;',
						'\t\t\tr[g + j + 2u] = b.odd;',
						'\t\t}',
						'\t}',
						'\tfor (var j = 0u; j < 4u; j += 1u) {',
						'\t\tlet b = computeRadixButterfly(r[j], r[j + 4u], computeTwiddle(j, 8u, true));',
						'\t\tr[j] = b.even * 0.125;',
						'\t\tr[j + 4u] = b.odd * 0.125;',
						'\t}',
						'\tfor (var i = 0u; i < 8u; i += 1u) {',
						'\t\tout[44u + i * 2u] = r[i].x;',
						'\t\tout[45u + i * 2u] = r[i].y;',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'f32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_COMPLEX],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: extraWords.length * 4, words: extraWords },
					{ size: 64 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: extraWords.length * 4 },
					out: { buffer: 1, offset: 0, size: 64 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 60 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const f = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			expect(f.slice(0, 4)).toStrictEqual([3, 4, 11, -10])
			expect(f.slice(4, 6)).toStrictEqual([...divideWGSLComplex([4, 2], [1, 1])])
			const [divBig3Re, divBig3Im] = divideWGSLComplex(
				[Math.fround(3e38), Math.fround(1e38)],
				[Math.fround(3e38), Math.fround(1e38)],
			)
			expect(Math.abs(requireValue(f[6]) - divBig3Re)).toBeLessThan(1e-6)
			expect(Math.abs(requireValue(f[7]) - divBig3Im)).toBeLessThan(1e-6)
			const [divBigRe, divBigIm] = divideWGSLComplex(
				[Math.fround(2e38), Math.fround(-2e38)],
				[1, 1],
			)
			expect(f[8]).toBe(Math.fround(divBigRe))
			expect(
				Math.abs(requireValue(f[9]) - Math.fround(divBigIm)) / Math.abs(divBigIm),
			).toBeLessThan(1e-6)
			expect(f.slice(10, 12)).toStrictEqual([
				...divideWGSLComplex([1, 2], [Number.POSITIVE_INFINITY, Number.POSITIVE_INFINITY]),
			])
			expect(Math.abs(requireValue(f[12]) - 2)).toBeLessThan(1e-6)
			expect(Math.abs(requireValue(f[13]) - 1)).toBeLessThan(1e-6)
			expect(f.slice(14, 18)).toStrictEqual([0, 2, 0, -2])
			expect(Math.abs(requireValue(f[18]) + 1)).toBeLessThan(1e-5)
			expect(Math.abs(requireValue(f[19]))).toBeLessThan(1e-5)
			expect(measureMaxAbsError(f.slice(20, 22), computeComplexLogReference(-3, 4))).toBeLessThan(
				1e-5,
			)
			expect(f.slice(22, 28)).toStrictEqual([1, 0, 0, -1, 0, 1])

			const expectedDft = Array.from({ length: 8 }, (_, k) =>
				signal.reduce<readonly [number, number]>(
					([accRe, accIm], [re, im], n) => {
						const angle = (-2 * Math.PI * k * n) / 8
						const c = Math.cos(angle)
						const s = Math.sin(angle)
						return [accRe + re * c - im * s, accIm + re * s + im * c]
					},
					[0, 0],
				),
			)
			const dftErrors = expectedDft.flatMap(([re, im], k) => [
				Math.abs(requireValue(f[28 + k * 2]) - re),
				Math.abs(requireValue(f[29 + k * 2]) - im),
			])
			expect(Math.max(...dftErrors)).toBeLessThan(1e-4)
			const roundtripErrors = signal.flatMap(([re, im], i) => [
				Math.abs(requireValue(f[44 + i * 2]) - re),
				Math.abs(requireValue(f[45 + i * 2]) - im),
			])
			expect(Math.max(...roundtripErrors)).toBeLessThan(1e-5)
		})

		it('returns the operand of computeComplexExp(computeComplexLog(value)) within 1e-5', async ({
			skip,
		}) => {
			const { page } = await DAWN_SUITE.host
			// The helper scales the native cosine and sine by |-3 + 4i|, so their error reaches it 5 times larger.
			const angle = Math.atan2(4, -3)
			const native = requireValue((await readDawnTrigonometry(page, [angle]))[0])
			const inherited =
				5 * measureMaxAbsError([native.cosine, native.sine], [Math.cos(angle), Math.sin(angle)])
			skip(
				inherited >= 1e-5,
				`the adapter's native sin and cos carry an error of ${inherited} into computeComplexExp, past the 1e-5 bound`,
			)
			const prog = createWGSLProgram({
				name: 'tier2ComplexInverse',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet value = computeComplexExp(computeComplexLog(vec2f(-3.0, 4.0)));',
						'\tout[0] = value.x;',
						'\tout[1] = value.y;',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
				uses: [WGSL_COMPLEX],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 8, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 8 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 2 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const value = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			expect(measureMaxAbsError(value, [-3, 4])).toBeLessThan(1e-5)
		})

		it('preserves WGSL_COMPLEX computeComplexSqrt and computeComplexLog on subnormal and top-binade inputs (R5)', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const subMin = Math.fround(2 ** -149)
			const topVal = Math.fround(3e38)
			const sqrtCases: ReadonlyArray<readonly [number, number]> = [
				[0, subMin],
				[subMin, subMin],
				[topVal, topVal],
			]
			const logCases: ReadonlyArray<readonly [number, number]> = [
				[topVal, topVal],
				[0, subMin],
			]
			const srcWords = computeWGSLWords([...sqrtCases.flat(), ...logCases.flat()])
			const prog = createWGSLProgram({
				name: 'tier2ComplexR5',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet s0 = computeComplexSqrt(vec2f(bitcast<f32>(src[0]), bitcast<f32>(src[1])));',
						'\tlet s1 = computeComplexSqrt(vec2f(bitcast<f32>(src[2]), bitcast<f32>(src[3])));',
						'\tlet s2 = computeComplexSqrt(vec2f(bitcast<f32>(src[4]), bitcast<f32>(src[5])));',
						'\tlet l0 = computeComplexLog(vec2f(bitcast<f32>(src[6]), bitcast<f32>(src[7])));',
						'\tlet l1 = computeComplexLog(vec2f(bitcast<f32>(src[8]), bitcast<f32>(src[9])));',
						'\tout[0] = bitcast<u32>(s0.x);',
						'\tout[1] = bitcast<u32>(s0.y);',
						'\tout[2] = bitcast<u32>(s1.x);',
						'\tout[3] = bitcast<u32>(s1.y);',
						'\tout[4] = bitcast<u32>(s2.x);',
						'\tout[5] = bitcast<u32>(s2.y);',
						'\tout[6] = bitcast<u32>(l0.x);',
						'\tout[7] = bitcast<u32>(l0.y);',
						'\tout[8] = bitcast<u32>(l1.x);',
						'\tout[9] = bitcast<u32>(l1.y);',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_COMPLEX],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: srcWords.length * 4, words: srcWords },
					{ size: 10 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: srcWords.length * 4 },
					out: { buffer: 1, offset: 0, size: 10 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 10 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const floats = computeWGSLFloats(words)
			expect(floats.every((value) => Number.isFinite(value))).toBe(true)

			const sqrtRefs = sqrtCases.flatMap(([re, im]) => computeComplexSqrtReference(re, im))
			const logRefs = logCases.flatMap(([re, im]) => computeComplexLogReference(re, im))
			expect(measureMaxFloatUlp(words.slice(0, 6), sqrtRefs)).toBeLessThanOrEqual(4)
			expect(measureMaxFloatUlp(words.slice(6, 10), logRefs)).toBeLessThanOrEqual(4)
			expect(Math.abs(requireValue(floats[6]) - Math.log(Math.hypot(topVal, topVal)))).toBeLessThan(
				1e-4,
			)
			expect(Math.abs(requireValue(floats[7]) - Math.PI / 4)).toBeLessThan(1e-5)
			expect(requireValue(floats[8])).toBeLessThan(-103)
			expect(Math.abs(requireValue(floats[9]) - Math.PI / 2)).toBeLessThan(1e-5)
		})

		it('executes WGSL_QUATERNION algebra, shortest-path slerp, vector rotation, and rotation matrix parity', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const prog = createWGSLProgram({
				name: 'tier2QuaternionSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet qA = buildAxisQuaternion(vec3f(2.0, 4.0, 6.0), 1.1);',
						'\tlet qB = buildAxisQuaternion(vec3f(-1.0, 3.0, 2.0), 2.3);',
						'\tlet qZeroAxis = buildAxisQuaternion(vec3f(0.0, 0.0, 0.0), 1.0);',
						'\tlet conjA = conjugateQuaternion(qA);',
						'\tlet scaled = qA * 2.5;',
						'\tlet invScaled = invertQuaternion(scaled);',
						'\tlet invProd = multiplyQuaternion(scaled, invScaled);',
						'\tlet invZero = invertQuaternion(vec4f(0.0, 0.0, 0.0, 0.0));',
						'\tlet composed = multiplyQuaternion(qA, qB);',
						'\tlet v = vec3f(1.5, -2.25, 3.75);',
						'\tlet rotVec = rotateVector(composed, v);',
						'\tlet rotMat = computeRotationMatrix(composed);',
						'\tlet matVec = rotMat * v;',
						'\tlet rtr = transpose(rotMat) * rotMat;',
						'\tlet slerpMid = interpolateQuaternion(qA, qB, 0.5);',
						'\tlet slerpNeg = interpolateQuaternion(qA, -qB, 0.5);',
						'\tlet qNear = buildAxisQuaternion(vec3f(2.0, 4.0, 6.0), 1.102);',
						'\tlet slerpNear = interpolateQuaternion(qA, qNear, 0.5);',
						'\tlet slerpAnti = interpolateQuaternion(qA, -qA, 0.5);',
						'\tout[0] = qA.x;',
						'\tout[1] = qA.y;',
						'\tout[2] = qA.z;',
						'\tout[3] = qA.w;',
						'\tout[4] = qB.x;',
						'\tout[5] = qB.y;',
						'\tout[6] = qB.z;',
						'\tout[7] = qB.w;',
						'\tout[8] = qZeroAxis.x;',
						'\tout[9] = qZeroAxis.y;',
						'\tout[10] = qZeroAxis.z;',
						'\tout[11] = qZeroAxis.w;',
						'\tout[12] = conjA.x;',
						'\tout[13] = conjA.y;',
						'\tout[14] = conjA.z;',
						'\tout[15] = conjA.w;',
						'\tout[16] = invProd.x;',
						'\tout[17] = invProd.y;',
						'\tout[18] = invProd.z;',
						'\tout[19] = invProd.w;',
						'\tout[20] = invZero.x;',
						'\tout[21] = invZero.y;',
						'\tout[22] = invZero.z;',
						'\tout[23] = invZero.w;',
						'\tout[24] = composed.x;',
						'\tout[25] = composed.y;',
						'\tout[26] = composed.z;',
						'\tout[27] = composed.w;',
						'\tout[28] = rotVec.x;',
						'\tout[29] = rotVec.y;',
						'\tout[30] = rotVec.z;',
						'\tout[31] = matVec.x;',
						'\tout[32] = matVec.y;',
						'\tout[33] = matVec.z;',
						'\tout[34] = slerpMid.x;',
						'\tout[35] = slerpMid.y;',
						'\tout[36] = slerpMid.z;',
						'\tout[37] = slerpMid.w;',
						'\tout[38] = slerpNeg.x;',
						'\tout[39] = slerpNeg.y;',
						'\tout[40] = slerpNeg.z;',
						'\tout[41] = slerpNeg.w;',
						'\tout[42] = slerpNear.x;',
						'\tout[43] = slerpNear.y;',
						'\tout[44] = slerpNear.z;',
						'\tout[45] = slerpNear.w;',
						'\tout[46] = slerpAnti.x;',
						'\tout[47] = slerpAnti.y;',
						'\tout[48] = slerpAnti.z;',
						'\tout[49] = slerpAnti.w;',
						'\tout[50] = rtr[0].x;',
						'\tout[51] = rtr[1].y;',
						'\tout[52] = rtr[2].z;',
						'\tout[53] = rtr[0].y;',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_QUATERNION],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 64 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 64 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 54 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const f = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			const qA: readonly [number, number, number, number] = [
				requireValue(f[0]),
				requireValue(f[1]),
				requireValue(f[2]),
				requireValue(f[3]),
			]
			const qB: readonly [number, number, number, number] = [
				requireValue(f[4]),
				requireValue(f[5]),
				requireValue(f[6]),
				requireValue(f[7]),
			]
			expect(f.slice(8, 12)).toStrictEqual([0, 0, 0, 1])
			expect(f.slice(12, 16)).toStrictEqual([-qA[0], -qA[1], -qA[2], qA[3]])
			expect(
				Math.hypot(
					requireValue(f[16]),
					requireValue(f[17]),
					requireValue(f[18]),
					requireValue(f[19]) - 1,
				),
			).toBeLessThan(1e-5)
			expect(f.slice(20, 24)).toStrictEqual([0, 0, 0, 0])

			const expectedComposed = multiplyWGSLQuaternion(qA, qB)
			expect(
				Math.max(...expectedComposed.map((val, i) => Math.abs(requireValue(f[24 + i]) - val))),
			).toBeLessThan(1e-5)
			const expectedRot = rotateWGSLVector(expectedComposed, [1.5, -2.25, 3.75])
			expect(
				Math.max(...expectedRot.map((val, i) => Math.abs(requireValue(f[28 + i]) - val))),
			).toBeLessThan(1e-5)
			expect(
				Math.max(
					...[0, 1, 2].map((i) => Math.abs(requireValue(f[31 + i]) - requireValue(f[28 + i]))),
				),
			).toBeLessThan(1e-5)

			// Shortest-path slerp: slerp(qA, qB, 0.5) and slerp(qA, -qB, 0.5) represent identical rotations.
			const mid = f.slice(34, 38)
			const negMid = f.slice(38, 42)
			expect(
				Math.max(
					...[0, 1, 2, 3].map((i) => Math.abs(requireValue(mid[i]) - requireValue(negMid[i]))),
				),
			).toBeLessThan(1e-5)

			// Small-angle linear-normalized slerp and antipodal slerp stay unit-length.
			expect(
				Math.abs(
					Math.hypot(
						requireValue(f[42]),
						requireValue(f[43]),
						requireValue(f[44]),
						requireValue(f[45]),
					) - 1,
				),
			).toBeLessThan(1e-5)
			expect(Math.max(...qA.map((val, i) => Math.abs(requireValue(f[46 + i]) - val)))).toBeLessThan(
				1e-5,
			)
			expect(Math.abs(requireValue(f[50]) - 1)).toBeLessThan(1e-5)
			expect(Math.abs(requireValue(f[51]) - 1)).toBeLessThan(1e-5)
			expect(Math.abs(requireValue(f[52]) - 1)).toBeLessThan(1e-5)
			expect(Math.abs(requireValue(f[53]))).toBeLessThan(1e-5)
		})

		it('holds unit length within 1e-5 at the midpoint of an interpolateQuaternion slerp', async ({
			skip,
		}) => {
			const { page } = await DAWN_SUITE.host
			const prog = createWGSLProgram({
				name: 'tier2QuaternionSlerp',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet qA = buildAxisQuaternion(vec3f(2.0, 4.0, 6.0), 1.1);',
						'\tlet qB = buildAxisQuaternion(vec3f(-1.0, 3.0, 2.0), 2.3);',
						'\tlet mid = interpolateQuaternion(qA, qB, 0.5);',
						'\tfor (var i = 0u; i < 4u; i += 1u) {',
						'\t\tout[i] = qA[i];',
						'\t\tout[4u + i] = qB[i];',
						'\t\tout[8u + i] = mid[i];',
						'\t}',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
				uses: [WGSL_QUATERNION],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 48, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 48 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 12 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const f = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			expect(Math.abs(Math.hypot(...f.slice(0, 4)) - 1)).toBeLessThan(1e-5)
			expect(Math.abs(Math.hypot(...f.slice(4, 8)) - 1)).toBeLessThan(1e-5)

			// The slerp weighs both ends by sin(theta / 2) / sin(theta), so that ratio's error is the midpoint's length error.
			const theta = Math.acos(
				f.slice(0, 4).reduce((sum, value, i) => sum + value * requireValue(f[4 + i]), 0),
			)
			const [whole, half] = await readDawnTrigonometry(page, [theta, theta / 2])
			const ratio = requireValue(half).sine / requireValue(whole).sine
			const inherited = Math.abs((ratio * Math.sin(theta)) / Math.sin(theta / 2) - 1)
			skip(
				inherited >= 1e-5,
				`the adapter's native sin carries an error of ${inherited} into the interpolateQuaternion weights, past the 1e-5 unit-length bound`,
			)
			expect(Math.abs(Math.hypot(...f.slice(8, 12)) - 1)).toBeLessThan(1e-5)
		})

		it('executes all 9 WGSL_DUAL operations matching exact primal values and analytic tangents', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const prog = createWGSLProgram({
				name: 'tier2DualSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet a = vec2f(2.25, 1.75);',
						'\tlet b = vec2f(1.5, -0.5);',
						'\tlet mulD = multiplyDual(a, b);',
						'\tlet divD = divideDual(a, b);',
						'\tlet sqrtD = computeDualSqrt(a);',
						'\tlet expD = computeDualExp(b);',
						'\tlet logD = computeDualLog(a);',
						'\tlet pow0 = computeDualPow(a, 0.0);',
						'\tlet pow1 = computeDualPow(a, 1.0);',
						'\tlet powG = computeDualPow(a, 2.5);',
						'\tlet sinD = computeDualSin(b);',
						'\tlet cosD = computeDualCos(b);',
						'\tlet sigD = computeDualSigmoid(vec2f(-0.75, 1.25));',
						'\tlet chain = computeDualSigmoid(divideDual(multiplyDual(computeDualSin(computeDualExp(vec2f(0.4, 1.0))), computeDualSqrt(vec2f(0.4, 1.0))), computeDualLog(vec2f(2.4, 1.0))));',
						'\tout[0] = mulD.x; out[1] = mulD.y;',
						'\tout[2] = divD.x; out[3] = divD.y;',
						'\tout[4] = sqrtD.x; out[5] = sqrtD.y;',
						'\tout[6] = expD.x; out[7] = expD.y;',
						'\tout[8] = logD.x; out[9] = logD.y;',
						'\tout[10] = pow0.x; out[11] = pow0.y;',
						'\tout[12] = pow1.x; out[13] = pow1.y;',
						'\tout[14] = powG.x; out[15] = powG.y;',
						'\tout[16] = sinD.x; out[17] = sinD.y;',
						'\tout[18] = cosD.x; out[19] = cosD.y;',
						'\tout[20] = sigD.x; out[21] = sigD.y;',
						'\tout[22] = chain.x; out[23] = chain.y;',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_DUAL],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 32 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 32 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 24 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const f = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			const ax = 2.25
			const ad = 1.75
			const bx = 1.5
			const bd = -0.5
			const sigVal = 1 / (1 + Math.exp(0.75))
			const u = 0.4
			const expU = Math.exp(u)
			const sinExp = Math.sin(expU)
			const sqrtU = Math.sqrt(u)
			const logU2 = Math.log(u + 2)
			const num = sinExp * sqrtU
			const dNum = Math.cos(expU) * expU * sqrtU + sinExp / (2 * sqrtU)
			const quo = num / logU2
			const dQuo = (dNum - quo / (u + 2)) / logU2
			const chainPrimal = 1 / (1 + Math.exp(-quo))
			const chainTangent = chainPrimal * (1 - chainPrimal) * dQuo
			const expected = [
				ax * bx,
				ax * bd + ad * bx,
				ax / bx,
				(ad - (ax / bx) * bd) / bx,
				Math.sqrt(ax),
				ad / (2 * Math.sqrt(ax)),
				Math.exp(bx),
				Math.exp(bx) * bd,
				Math.log(ax),
				ad / ax,
				1,
				0,
				ax,
				ad,
				ax ** 2.5,
				2.5 * ax ** 1.5 * ad,
				Math.sin(bx),
				Math.cos(bx) * bd,
				Math.cos(bx),
				-Math.sin(bx) * bd,
				sigVal,
				sigVal * (1 - sigVal) * 1.25,
				chainPrimal,
				chainTangent,
			]
			expect(
				Math.max(...expected.map((val, i) => Math.abs(requireValue(f[i]) - val))),
			).toBeLessThan(1e-5)
		})

		it('executes WGSL_MATRIX inversions, partial-pivoted solve, and SPD and non-SPD Cholesky factorization', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const m3ColMajor: readonly [
				number,
				number,
				number,
				number,
				number,
				number,
				number,
				number,
				number,
			] = [1, 0, 5, 2, 1, 6, 3, 4, 0]
			const prog = createWGSLProgram({
				name: 'tier2MatrixSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet m2 = mat2x2f(vec2f(4.0, 2.0), vec2f(7.0, 6.0));',
						'\tlet p2 = m2 * invertMatrix2(m2);',
						'\tlet m3 = mat3x3f(vec3f(1.0, 0.0, 5.0), vec3f(2.0, 1.0, 6.0), vec3f(3.0, 4.0, 0.0));',
						'\tlet inv3 = invertMatrix3(m3);',
						'\tlet p3 = m3 * inv3;',
						'\tlet m4 = mat4x4f(',
						'\t\tvec4f(2.0, 1.0, 0.0, 3.0),',
						'\t\tvec4f(1.0, 3.0, 2.0, -1.0),',
						'\t\tvec4f(0.0, -1.0, 4.0, 2.0),',
						'\t\tvec4f(1.0, 2.0, -1.0, 5.0),',
						'\t);',
						'\tlet p4 = m4 * invertMatrix4(m4);',
						// Pivot test 1: M[0][0] == 0 forces row swap in column 0.
						'\tlet mp1 = mat3x3f(vec3f(0.0, 2.0, 1.0), vec3f(3.0, 1.0, 4.0), vec3f(1.0, -1.0, 2.0));',
						'\tlet x1 = solveMatrix3(mp1, mp1 * vec3f(1.5, -2.0, 3.5));',
						// Pivot test 2: M[0][0] == 0 and second column swap required.
						'\tlet mp2 = mat3x3f(vec3f(0.0, 0.0, 2.0), vec3f(0.0, 3.0, 1.0), vec3f(5.0, 1.0, 4.0));',
						'\tlet x2 = solveMatrix3(mp2, mp2 * vec3f(-1.0, 2.5, 4.0));',
						// SPD Cholesky A = [[4, 2, -2], [2, 10, 4], [-2, 4, 9]]
						'\tlet spd = mat3x3f(vec3f(4.0, 2.0, -2.0), vec3f(2.0, 10.0, 4.0), vec3f(-2.0, 4.0, 9.0));',
						'\tlet lMat = factorCholesky3(spd);',
						'\tlet recon = lMat * transpose(lMat);',
						// Non-SPD inputs failing at a00, d11, and d22.
						'\tlet bad0 = factorCholesky3(mat3x3f(vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 2.0, 0.0), vec3f(0.0, 0.0, 2.0)));',
						'\tlet bad1 = factorCholesky3(mat3x3f(vec3f(1.0, 2.0, 0.0), vec3f(2.0, 1.0, 0.0), vec3f(0.0, 0.0, 2.0)));',
						'\tlet bad2 = factorCholesky3(mat3x3f(vec3f(4.0, 2.0, 2.0), vec3f(2.0, 5.0, 3.0), vec3f(2.0, 3.0, 1.0)));',
						'\tout[0] = bitcast<u32>(p2[0].x); out[1] = bitcast<u32>(p2[0].y);',
						'\tout[2] = bitcast<u32>(p2[1].x); out[3] = bitcast<u32>(p2[1].y);',
						'\tfor (var c = 0u; c < 3u; c += 1u) {',
						'\t\tout[4u + c * 3u] = bitcast<u32>(inv3[c].x);',
						'\t\tout[5u + c * 3u] = bitcast<u32>(inv3[c].y);',
						'\t\tout[6u + c * 3u] = bitcast<u32>(inv3[c].z);',
						'\t\tout[13u + c * 3u] = bitcast<u32>(p3[c].x);',
						'\t\tout[14u + c * 3u] = bitcast<u32>(p3[c].y);',
						'\t\tout[15u + c * 3u] = bitcast<u32>(p3[c].z);',
						'\t}',
						'\tfor (var c = 0u; c < 4u; c += 1u) {',
						'\t\tout[22u + c * 4u] = bitcast<u32>(p4[c].x);',
						'\t\tout[23u + c * 4u] = bitcast<u32>(p4[c].y);',
						'\t\tout[24u + c * 4u] = bitcast<u32>(p4[c].z);',
						'\t\tout[25u + c * 4u] = bitcast<u32>(p4[c].w);',
						'\t}',
						'\tout[38] = bitcast<u32>(x1.x); out[39] = bitcast<u32>(x1.y); out[40] = bitcast<u32>(x1.z);',
						'\tout[41] = bitcast<u32>(x2.x); out[42] = bitcast<u32>(x2.y); out[43] = bitcast<u32>(x2.z);',
						'\tout[44] = bitcast<u32>(lMat[1].x); out[45] = bitcast<u32>(lMat[2].x); out[46] = bitcast<u32>(lMat[2].y);',
						'\tfor (var c = 0u; c < 3u; c += 1u) {',
						'\t\tout[47u + c * 3u] = bitcast<u32>(recon[c].x);',
						'\t\tout[48u + c * 3u] = bitcast<u32>(recon[c].y);',
						'\t\tout[49u + c * 3u] = bitcast<u32>(recon[c].z);',
						'\t}',
						'\tout[56] = bitcast<u32>(bad0[0].x); out[57] = bitcast<u32>(bad0[1].y); out[58] = bitcast<u32>(bad0[2].z);',
						'\tout[59] = bitcast<u32>(bad1[0].x); out[60] = bitcast<u32>(bad1[1].y); out[61] = bitcast<u32>(bad1[2].z);',
						'\tout[62] = bitcast<u32>(bad2[0].x); out[63] = bitcast<u32>(bad2[1].y); out[64] = bitcast<u32>(bad2[2].z);',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'u32' } },
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_MATRIX],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 68 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 68 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 65 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const f = computeWGSLFloats(words)

			expect(measureMaxAbsError(f.slice(0, 4), [1, 0, 0, 1])).toBeLessThan(1e-5)
			expect(measureMaxAbsError(f.slice(4, 13), [...invertWGSLMatrix3(m3ColMajor)])).toBeLessThan(
				1e-4,
			)
			expect(measureMaxAbsError(f.slice(13, 22), [1, 0, 0, 0, 1, 0, 0, 0, 1])).toBeLessThan(1e-4)
			expect(
				measureMaxAbsError(f.slice(22, 38), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
			).toBeLessThan(1e-4)
			expect(measureMaxAbsError(f.slice(38, 44), [1.5, -2, 3.5, -1, 2.5, 4])).toBeLessThan(1e-4)
			expect(f.slice(44, 47)).toStrictEqual([0, 0, 0])
			expect(measureMaxAbsError(f.slice(47, 56), [4, 2, -2, 2, 10, 4, -2, 4, 9])).toBeLessThan(1e-5)
			expect(words.slice(56, 65).every((word) => (word & 0x7fff_ffff) > 0x7f80_0000)).toBe(true)
		})

		it('executes WGSL_MORTON 2D and 3D encode and decode bit-identically against TypeScript twins', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const pts2: ReadonlyArray<readonly [number, number]> = [
				[0, 0],
				[1, 0],
				[0, 1],
				[1, 2],
				[0xffff, 0],
				[0, 0xffff],
				[0xffff, 0xffff],
				[0xaaaa, 0x5555],
				[0x1234, 0xfedc],
				[32_768, 16_384],
			]
			const pts3: ReadonlyArray<readonly [number, number, number]> = [
				[0, 0, 0],
				[1, 0, 0],
				[0, 1, 0],
				[0, 0, 1],
				[1, 2, 3],
				[1023, 0, 0],
				[0, 1023, 0],
				[0, 0, 1023],
				[1023, 1023, 1023],
				[0x2aa, 0x155, 0x3c3],
			]
			const inputWords = [
				...pts2.flatMap(([x, y]) => [x, y]),
				...pts3.flatMap(([x, y, z]) => [x, y, z]),
			]
			const prog = createWGSLProgram({
				name: 'tier2MortonSuite',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tfor (var i = 0u; i < 10u; i += 1u) {',
						'\t\tlet p2 = vec2u(src[i * 2u], src[i * 2u + 1u]);',
						'\t\tlet c2 = encodeMorton2(p2);',
						'\t\tlet d2 = decodeMorton2(c2);',
						'\t\tout[i * 3u] = c2;',
						'\t\tout[i * 3u + 1u] = d2.x;',
						'\t\tout[i * 3u + 2u] = d2.y;',
						'\t}',
						'\tfor (var i = 0u; i < 10u; i += 1u) {',
						'\t\tlet base = 20u + i * 3u;',
						'\t\tlet p3 = vec3u(src[base], src[base + 1u], src[base + 2u]);',
						'\t\tlet c3 = encodeMorton3(p3);',
						'\t\tlet d3 = decodeMorton3(c3 | 0xc0000000u);',
						'\t\tout[30u + i * 4u] = c3;',
						'\t\tout[30u + i * 4u + 1u] = d3.x;',
						'\t\tout[30u + i * 4u + 2u] = d3.y;',
						'\t\tout[30u + i * 4u + 3u] = d3.z;',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_MORTON],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: inputWords.length * 4, words: inputWords },
					{ size: 72 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: inputWords.length * 4 },
					out: { buffer: 1, offset: 0, size: 72 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: 10 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 70 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const expected2 = pts2.flatMap(([x, y]) => {
				const code = encodeWGSLMorton2(x, y)
				const [dx, dy] = decodeWGSLMorton2(code)
				return [code, dx, dy]
			})
			const expected3 = pts3.flatMap(([x, y, z]) => {
				const code = encodeWGSLMorton3(x, y, z)
				const [dx, dy, dz] = decodeWGSLMorton3((code | 0xc000_0000) >>> 0)
				return [code, dx, dy, dz]
			})
			expect(out.slice(0, 30)).toStrictEqual(expected2)
			expect(out.slice(30, 70)).toStrictEqual(expected3)
		})

		it('executes exhaustive 0..255 WGSL_FP8 scalar and quad sweeps with zero bit mismatches against TypeScript twins', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const edgeFloats = [
				0,
				-0,
				2 ** -10,
				-(2 ** -10),
				2 ** -10 + 2 ** -20,
				3 * 2 ** -10,
				15 * 2 ** -10,
				2 ** -17,
				-(2 ** -17),
				2 ** -17 + 2 ** -25,
				3 * 2 ** -17,
				7 * 2 ** -17,
				416,
				431.9,
				432,
				448,
				-448,
				500,
				-500,
				57_344,
				61_439,
				61_440,
				-61_440,
				Number.POSITIVE_INFINITY,
				Number.NEGATIVE_INFINITY,
				Number.NaN,
			]
			const edgeFloatWords = computeWGSLWords(edgeFloats)
			const prog = createWGSLProgram({
				name: 'tier2Fp8Sweep',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source: [
						'\tlet b = invocation.local_invocation_index;',
						'\tlet w4 = widenE4M3(b);',
						'\tlet n4 = narrowE4M3(w4);',
						'\tlet w5 = widenE5M2(b);',
						'\tlet n5 = narrowE5M2(w5);',
						'\tout[b] = bitcast<u32>(w4);',
						'\tout[256u + b] = n4;',
						'\tout[512u + b] = bitcast<u32>(w5);',
						'\tout[768u + b] = n5;',
						'\tif (b < 64u) {',
						'\t\tlet base = b * 4u;',
						'\t\tlet packed = base | ((base + 1u) << 8u) | ((base + 2u) << 16u) | ((base + 3u) << 24u);',
						'\t\tlet q4 = widenE4M3Quad(packed);',
						'\t\tlet q5 = widenE5M2Quad(packed);',
						'\t\tout[1024u + b] = narrowE4M3Quad(q4);',
						'\t\tout[1088u + b] = narrowE5M2Quad(q5);',
						'\t\tout[1152u + base] = bitcast<u32>(q4.x);',
						'\t\tout[1152u + base + 1u] = bitcast<u32>(q4.y);',
						'\t\tout[1152u + base + 2u] = bitcast<u32>(q4.z);',
						'\t\tout[1152u + base + 3u] = bitcast<u32>(q4.w);',
						'\t\tout[1408u + base] = bitcast<u32>(q5.x);',
						'\t\tout[1408u + base + 1u] = bitcast<u32>(q5.y);',
						'\t\tout[1408u + base + 2u] = bitcast<u32>(q5.z);',
						'\t\tout[1408u + base + 3u] = bitcast<u32>(q5.w);',
						'\t}',
						'\tif (b < shape.count) {',
						'\t\tlet v = bitcast<f32>(edges[b]);',
						'\t\tedgeOut[b] = narrowE4M3(v);',
						'\t\tedgeOut[shape.count + b] = narrowE5M2(v);',
						'\t}',
					].join('\n'),
				},
				slots: {
					edges: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
					edgeOut: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_FP8],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: edgeFloatWords.length * 4, words: edgeFloatWords },
					{ size: 1664 * 4, words: [] },
					{ size: edgeFloatWords.length * 8, words: [] },
				],
				slots: {
					edges: { buffer: 0, offset: 0, size: edgeFloatWords.length * 4 },
					out: { buffer: 1, offset: 0, size: 1664 * 4 },
					edgeOut: { buffer: 2, offset: 0, size: edgeFloatWords.length * 8 },
				},
				batches: [
					{
						steps: [{ values: { count: edgeFloats.length }, grid: [1, 1, 1] }],
						reads: [
							{ buffer: 1, offset: 0, count: 1664 },
							{ buffer: 2, offset: 0, count: edgeFloats.length * 2 },
						],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const out = requireValue(res.batches[0]?.reads[0])
			const widen4 = out.slice(0, 256)
			const narrow4 = out.slice(256, 512)
			const widen5 = out.slice(512, 768)
			const narrow5 = out.slice(768, 1024)
			const quadNarrow4 = out.slice(1024, 1088)
			const quadNarrow5 = out.slice(1088, 1152)
			const quadWiden4 = out.slice(1152, 1408)
			const quadWiden5 = out.slice(1408, 1664)

			expect(quadWiden4).toStrictEqual(widen4)
			expect(quadWiden5).toStrictEqual(widen5)
			const mismatches = Array.from({ length: 256 }, (_, b) => b).filter((b) => {
				const isE4NaN = b === 0x7f || b === 0xff
				const isE5NaN = (b & 0x7c) === 0x7c && (b & 0x03) !== 0
				const w4Word = requireValue(widen4[b])
				const w5Word = requireValue(widen5[b])
				const e4WidenOk = isE4NaN
					? (w4Word & 0x7fff_ffff) > 0x7f80_0000
					: w4Word === requireValue(computeWGSLWords([widenWGSLE4M3(b)])[0])
				const e4NarrowOk =
					requireValue(narrow4[b]) === (isE4NaN ? b : narrowWGSLE4M3(widenWGSLE4M3(b)))
				const e5WidenOk = isE5NaN
					? (w5Word & 0x7fff_ffff) > 0x7f80_0000
					: w5Word === requireValue(computeWGSLWords([widenWGSLE5M2(b)])[0])
				const e5NarrowOk =
					requireValue(narrow5[b]) === (isE5NaN ? b | 0x02 : narrowWGSLE5M2(widenWGSLE5M2(b)))
				return !(e4WidenOk && e4NarrowOk && e5WidenOk && e5NarrowOk)
			})
			expect(mismatches).toStrictEqual([])
			expect(quadNarrow4).toStrictEqual(
				Array.from(
					{ length: 64 },
					(_, q) =>
						(requireValue(narrow4[q * 4]) |
							(requireValue(narrow4[q * 4 + 1]) << 8) |
							(requireValue(narrow4[q * 4 + 2]) << 16) |
							(requireValue(narrow4[q * 4 + 3]) << 24)) >>>
						0,
				),
			)
			expect(quadNarrow5).toStrictEqual(
				Array.from(
					{ length: 64 },
					(_, q) =>
						(requireValue(narrow5[q * 4]) |
							(requireValue(narrow5[q * 4 + 1]) << 8) |
							(requireValue(narrow5[q * 4 + 2]) << 16) |
							(requireValue(narrow5[q * 4 + 3]) << 24)) >>>
						0,
				),
			)

			const edgeOut = requireValue(res.batches[0]?.reads[1])
			expect(edgeOut.slice(0, edgeFloats.length)).toStrictEqual(edgeFloats.map(narrowWGSLE4M3))
			expect(edgeOut.slice(edgeFloats.length, edgeFloats.length * 2)).toStrictEqual(
				edgeFloats.map(narrowWGSLE5M2),
			)
		})

		it('executes WGSL_QUASI samplers including index 0xffffffffu strictly inside [0, 1) matching TypeScript twins', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const indices = [
				0,
				1,
				2,
				3,
				4,
				5,
				6,
				7,
				15,
				16,
				17,
				255,
				1024,
				65_535,
				3 ** 20 - 1,
				0x7fff_ffff,
				0xffff_fffe,
				0xffff_ffff,
			]
			const prog = createWGSLProgram({
				name: 'tier2QuasiSuite',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet i = invocation.local_invocation_index;',
						'\tif (i < shape.count) {',
						'\t\tlet idx = src[i];',
						'\t\tlet dst = i * 13u;',
						'\t\tout[dst] = bitcast<u32>(sampleVanDerCorput(idx));',
						'\t\tout[dst + 1u] = bitcast<u32>(sampleHalton(idx, 2u));',
						'\t\tout[dst + 2u] = bitcast<u32>(sampleHalton(idx, 3u));',
						'\t\tout[dst + 3u] = bitcast<u32>(sampleHalton(idx, 5u));',
						'\t\tout[dst + 4u] = bitcast<u32>(sampleHalton(idx, 7u));',
						'\t\tout[dst + 5u] = bitcast<u32>(sampleHalton(idx, 1u));',
						'\t\tlet p2 = samplePlastic2(idx);',
						'\t\tout[dst + 6u] = bitcast<u32>(p2.x);',
						'\t\tout[dst + 7u] = bitcast<u32>(p2.y);',
						'\t\tlet p3 = samplePlastic3(idx);',
						'\t\tout[dst + 8u] = bitcast<u32>(p3.x);',
						'\t\tout[dst + 9u] = bitcast<u32>(p3.y);',
						'\t\tout[dst + 10u] = bitcast<u32>(p3.z);',
						'\t\tlet s2 = sampleSobol2(idx);',
						'\t\tout[dst + 11u] = bitcast<u32>(s2.x);',
						'\t\tout[dst + 12u] = bitcast<u32>(s2.y);',
						'\t}',
					].join('\n'),
				},
				slots: {
					src: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_QUASI],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: indices.length * 4, words: indices },
					{ size: indices.length * 13 * 4, words: [] },
				],
				slots: {
					src: { buffer: 0, offset: 0, size: indices.length * 4 },
					out: { buffer: 1, offset: 0, size: indices.length * 13 * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: indices.length }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: indices.length * 13 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.error).toBeUndefined()
			const outWords = requireValue(res.batches[0]?.reads[0])
			const outFloats = computeWGSLFloats(outWords)
			expect(outFloats.every((value) => value >= 0 && value < 1)).toBe(true)

			const checks = indices.map((idx, row) => {
				const base = row * 13
				const vdc = requireValue(outFloats[base])
				const h2 = requireValue(outFloats[base + 1])
				const h3Word = requireValue(outWords[base + 2])
				const h5Word = requireValue(outWords[base + 3])
				const h7Word = requireValue(outWords[base + 4])
				const hBad = requireValue(outFloats[base + 5])
				const p2 = [requireValue(outFloats[base + 6]), requireValue(outFloats[base + 7])]
				const p3 = [
					requireValue(outFloats[base + 8]),
					requireValue(outFloats[base + 9]),
					requireValue(outFloats[base + 10]),
				]
				const s2 = [requireValue(outFloats[base + 11]), requireValue(outFloats[base + 12])]
				const expectedP3 = [0xd1b5_4a33, 0xabc9_8389, 0x8cb9_2ba7].map(
					(step) => ((0x8000_0000 + Math.imul(idx, step)) >>> 8) * 5.960_464_477_539_063e-8,
				)
				return {
					vdcExact: vdc === sampleWGSLHalton(idx, 2) && h2 === vdc,
					h3Ulp: measureFloatUlp(h3Word, sampleWGSLHalton(idx, 3)),
					h5Ulp: measureFloatUlp(h5Word, sampleWGSLHalton(idx, 5)),
					h7Ulp: measureFloatUlp(h7Word, sampleWGSLHalton(idx, 7)),
					hBadZero: hBad === 0,
					p2Exact: p2[0] === sampleWGSLPlastic2(idx)[0] && p2[1] === sampleWGSLPlastic2(idx)[1],
					p3Exact: p3[0] === expectedP3[0] && p3[1] === expectedP3[1] && p3[2] === expectedP3[2],
					s2Exact: s2[0] === sampleWGSLSobol2(idx)[0] && s2[1] === sampleWGSLSobol2(idx)[1],
				}
			})
			expect(checks.every((entry) => entry.vdcExact)).toBe(true)
			expect(Math.max(...checks.map((entry) => entry.h3Ulp))).toBeLessThanOrEqual(1)
			expect(Math.max(...checks.map((entry) => entry.h5Ulp))).toBeLessThanOrEqual(1)
			expect(Math.max(...checks.map((entry) => entry.h7Ulp))).toBeLessThanOrEqual(1)
			expect(checks.every((entry) => entry.hBadZero)).toBe(true)
			expect(checks.every((entry) => entry.p2Exact)).toBe(true)
			expect(checks.every((entry) => entry.p3Exact)).toBe(true)
			expect(checks.every((entry) => entry.s2Exact)).toBe(true)

			// Explicit 0xffffffff edge vector strictly in [0, 1).
			const maxRow = outFloats.slice((indices.length - 1) * 13, indices.length * 13)
			expect(maxRow.every((value) => value >= 0 && value < 1)).toBe(true)
		})
	})

	describe('tier 2 parallel compute collectives on Dawn', () => {
		it('executes partitioned createWGSLSort and createWGSLPairSort at widths 32 and 64 on 1D and 2D workgroups of 256', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = {
				src: { access: 'read', element: 'u32' },
				idx: { access: 'read', element: 'u32' },
				out: { access: 'read_write', element: 'u32' },
			} as const
			const inputWords = Array.from({ length: 256 }, (_, lane) => {
				const part = lane >> 5
				const k = lane & 31
				if (k === 0) return 0x7fc0_0001
				if (k === 1) return 0x8000_0000
				if (k === 2) return 0x0000_0000
				if (k === 3) return 0xff80_0000
				if (k === 4) return 0x7f80_0000
				if (k === 5) return 0x0000_0001
				if (k === 6) return 0x8000_0001
				if (k === 10 || k === 22) return requireValue(computeWGSLWords([3.5])[0])
				return requireValue(
					computeWGSLWords([((k * 17 + part * 7) % 23) - 11 + (part % 2 === 0 ? 0.25 : -0.25)])[0],
				)
			})
			const inputIndices = Array.from({ length: 256 }, (_, lane) => (255 - lane) * 3 + 1)

			for (const width of [32, 64] as const) {
				const sortAsc = createWGSLSort({
					workgroup: 256,
					width,
					order: 'ascending',
					element: 'f32',
				})
				const sortDesc = createWGSLSort({
					workgroup: 256,
					width,
					order: 'descending',
					element: 'f32',
				})
				const pairAsc = createWGSLPairSort({
					workgroup: 256,
					width,
					order: 'ascending',
					element: 'f32',
				})
				const pairDesc = createWGSLPairSort({
					workgroup: 256,
					width,
					order: 'descending',
					element: 'f32',
				})
				const entrySource = [
					'\tlet l = invocation.local_invocation_index;',
					'\tlet v = bitcast<f32>(src[l]);',
					'\tlet ix = idx[l];',
					`\tlet sa = ${sortAsc.name}(invocation, dispatch, v);`,
					`\tlet sd = ${sortDesc.name}(invocation, dispatch, v);`,
					`\tlet pa = ${pairAsc.name}(invocation, dispatch, v, ix);`,
					`\tlet pd = ${pairDesc.name}(invocation, dispatch, v, ix);`,
					'\tout[l] = bitcast<u32>(sa);',
					'\tout[256u + l] = bitcast<u32>(sd);',
					'\tout[512u + l] = bitcast<u32>(pa.value);',
					'\tout[768u + l] = pa.index;',
					'\tout[1024u + l] = bitcast<u32>(pd.value);',
					'\tout[1280u + l] = pd.index;',
				].join('\n')
				const prog1D = createWGSLProgram({
					name: `partSort1DW${width}`,
					entry: { name: 'main', size: [256, 1, 1], source: entrySource },
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [sortAsc, sortDesc, pairAsc, pairDesc],
				})
				const prog2D = createWGSLProgram({
					name: `partSort2DW${width}`,
					entry: { name: 'main', size: [16, 16, 1], source: entrySource },
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [sortAsc, sortDesc, pairAsc, pairDesc],
				})
				const res1D = await evaluateDawnProgram(
					page,
					{
						program: prog1D,
						options: { extensions: { subgroups: true } },
						buffers: [
							{ size: 1024, words: inputWords },
							{ size: 1024, words: inputIndices },
							{ size: 1536 * 4, words: [] },
						],
						slots: {
							src: { buffer: 0, offset: 0, size: 1024 },
							idx: { buffer: 1, offset: 0, size: 1024 },
							out: { buffer: 2, offset: 0, size: 1536 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 2, offset: 0, count: 1536 }],
							},
						],
					},
					['subgroups'],
				)
				const res2D = await evaluateDawnProgram(
					page,
					{
						program: prog2D,
						options: { extensions: { subgroups: true } },
						buffers: [
							{ size: 1024, words: inputWords },
							{ size: 1024, words: inputIndices },
							{ size: 1536 * 4, words: [] },
						],
						slots: {
							src: { buffer: 0, offset: 0, size: 1024 },
							idx: { buffer: 1, offset: 0, size: 1024 },
							out: { buffer: 2, offset: 0, size: 1536 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: 256 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 2, offset: 0, count: 1536 }],
							},
						],
					},
					['subgroups'],
				)
				expect(res1D.failure).toBeUndefined()
				expect(res1D.error).toBeUndefined()
				expect(res2D.failure).toBeUndefined()
				expect(res2D.error).toBeUndefined()
				const out1D = requireValue(res1D.batches[0]?.reads[0])
				const out2D = requireValue(res2D.batches[0]?.reads[0])
				expect(out1D).toStrictEqual(out2D)

				const expectedSortAsc = sortPartitionedFloatsReference(inputWords, width, 'ascending')
				const expectedSortDesc = sortPartitionedFloatsReference(inputWords, width, 'descending')
				const expectedPairAsc = sortPartitionedPairsReference(
					inputWords,
					inputIndices,
					width,
					'ascending',
				)
				const expectedPairDesc = sortPartitionedPairsReference(
					inputWords,
					inputIndices,
					width,
					'descending',
				)
				expect(out1D.slice(0, 256)).toStrictEqual(expectedSortAsc)
				expect(out1D.slice(256, 512)).toStrictEqual(expectedSortDesc)
				expect(out1D.slice(512, 768)).toStrictEqual(expectedPairAsc.map((item) => item.word))
				expect(out1D.slice(768, 1024)).toStrictEqual(expectedPairAsc.map((item) => item.index))
				expect(out1D.slice(1024, 1280)).toStrictEqual(expectedPairDesc.map((item) => item.word))
				expect(out1D.slice(1280, 1536)).toStrictEqual(expectedPairDesc.map((item) => item.index))
			}
		})

		it('executes createWGSLCompact and createWGSLPartition across 1D ballot, 2D remapped ballot, and base fallback', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { mode: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const configs = [
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: true },
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: false },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [16, 16, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: false },
			] as const

			for (const { workgroup, size, subgroups } of configs) {
				const compact = createWGSLCompact({ workgroup })
				const partition = createWGSLPartition({ workgroup })
				const prog = createWGSLProgram({
					name: `compactPart_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tvar keep = false;',
							'\tif (shape.mode == 1u) {',
							'\t\tkeep = true;',
							'\t} else if (shape.mode == 2u) {',
							'\t\tkeep = (l & 1u) == 0u;',
							'\t} else if (shape.mode == 3u) {',
							`\t\tkeep = (l == ${workgroup - 1}u) || ((l % 7u) == 0u && l < 90u) || (l >= 128u && l < 135u);`,
							'\t}',
							`\tlet comp = ${compact.name}(invocation, dispatch, keep);`,
							`\tlet part = ${partition.name}(invocation, dispatch, keep);`,
							'\tout[l] = comp.offset;',
							`\tout[${workgroup}u + l] = comp.total;`,
							`\tout[${workgroup * 2}u + l] = part.offset;`,
							`\tout[${workgroup * 3}u + l] = part.pivot;`,
							`\tout[${workgroup * 4}u + part.offset] = l;`,
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [compact, partition],
				})
				const totalWords = workgroup * 5
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups } },
						buffers: [{ size: totalWords * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: totalWords * 4 } },
						batches: [0, 1, 2, 3].map((mode) => ({
							steps: [{ values: { mode }, grid: [1, 1, 1] as const }],
							reads: [{ buffer: 0, offset: 0, count: totalWords }],
						})),
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()

				for (const mode of [0, 1, 2, 3] as const) {
					const out = requireValue(res.batches[mode]?.reads[0])
					const keeps = Array.from({ length: workgroup }, (_, l) =>
						mode === 0
							? false
							: mode === 1
								? true
								: mode === 2
									? (l & 1) === 0
									: l === workgroup - 1 || (l % 7 === 0 && l < 90) || (l >= 128 && l < 135),
					)
					const total = keeps.filter(Boolean).length
					const ranks = keeps.reduce<readonly number[]>(
						(acc, _, i) => [
							...acc,
							i === 0 ? 0 : requireValue(acc[i - 1]) + (requireValue(keeps[i - 1]) ? 1 : 0),
						],
						[],
					)
					const partOffsets = keeps.map((keep, l) =>
						keep ? requireValue(ranks[l]) : total + (l - requireValue(ranks[l])),
					)
					const expectedScatter = [
						...keeps.flatMap((keep, l) => (keep ? [l] : [])),
						...keeps.flatMap((keep, l) => (keep ? [] : [l])),
					]
					expect(out.slice(0, workgroup)).toStrictEqual(ranks)
					expect(out.slice(workgroup, workgroup * 2)).toStrictEqual(
						Array.from({ length: workgroup }, () => total),
					)
					expect(out.slice(workgroup * 2, workgroup * 3)).toStrictEqual(partOffsets)
					expect(out.slice(workgroup * 3, workgroup * 4)).toStrictEqual(
						Array.from({ length: workgroup }, () => total),
					)
					expect(out.slice(workgroup * 4, workgroup * 5)).toStrictEqual(expectedScatter)
				}
			}
		})

		it('refuses direct barrier control flow on Compact/Partition struct fields with COMPILE and succeeds when reloaded via workgroupUniformLoad (R7)', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { mode: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const compact = createWGSLCompact({ workgroup: 64 })
			const partition = createWGSLPartition({ workgroup: 64 })

			// Negative controls: branching directly on r.total / r.pivot before workgroupBarrier() fails Tint uniformity analysis.
			for (const subgroups of [true, false] as const) {
				for (const entry of [
					{
						label: 'compact',
						fragment: compact,
						field: 'total',
					},
					{
						label: 'partition',
						fragment: partition,
						field: 'pivot',
					},
				] as const) {
					const negative = createWGSLProgram({
						name: `${entry.label}UniformityNeg_${subgroups ? 'sg' : 'base'}`,
						entry: {
							name: 'main',
							size: [64, 1, 1],
							source: [
								'\tlet l = invocation.local_invocation_index;',
								'\tlet keep = shape.mode == 1u && (l & 1u) == 0u;',
								`\tlet r = ${entry.fragment.name}(invocation, dispatch, keep);`,
								`\tif (r.${entry.field} == 0u) {`,
								'\t\treturn;',
								'\t}',
								'\tworkgroupBarrier();',
								'\tout[l] = r.offset;',
							].join('\n'),
						},
						slots,
						uniform: { name: 'shape', struct: shape },
						uses: [entry.fragment],
					})
					const negRes = await evaluateDawnProgram(
						page,
						{
							program: negative,
							options: { extensions: { subgroups } },
							buffers: [{ size: 64 * 4, words: [] }],
							slots: { out: { buffer: 0, offset: 0, size: 64 * 4 } },
							batches: [
								{
									steps: [{ values: { mode: 1 }, grid: [1, 1, 1] }],
									reads: [{ buffer: 0, offset: 0, count: 64 }],
								},
							],
						},
						subgroups ? ['subgroups'] : [],
					)
					const failure = requireValue(negRes.failure, 'the COMPILE uniformity failure')
					expect(failure.code).toBe('COMPILE')
					expect(failure.message.toLowerCase()).toContain('uniform')
					expect(negRes.batches).toStrictEqual([])
				}
			}

			// Positive reload proof: copying r.total / r.pivot into var<workgroup> and reloading through workgroupUniformLoad compiles and runs cleanly.
			const reloadStorage = {
				name: 'uniformCountReload',
				source: 'var<workgroup> reloadedTotal: u32;\nvar<workgroup> reloadedPivot: u32;\n',
				uses: [],
				variants: [],
			} as const
			for (const { size, subgroups } of [
				{ size: [64, 1, 1] as const, subgroups: true },
				{ size: [8, 8, 1] as const, subgroups: true },
				{ size: [64, 1, 1] as const, subgroups: false },
			] as const) {
				const positive = createWGSLProgram({
					name: `compactPartReload_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet keep = shape.mode == 1u && (l & 1u) == 0u;',
							`\tlet comp = ${compact.name}(invocation, dispatch, keep);`,
							'\tif (l == 0u) {',
							'\t\treloadedTotal = comp.total;',
							'\t}',
							'\tlet safeTotal = workgroupUniformLoad(&reloadedTotal);',
							'\tif (safeTotal == 0u) {',
							'\t\tout[l] = 999u;',
							'\t\treturn;',
							'\t}',
							'\tworkgroupBarrier();',
							`\tlet part = ${partition.name}(invocation, dispatch, keep);`,
							'\tif (l == 0u) {',
							'\t\treloadedPivot = part.pivot;',
							'\t}',
							'\tlet safePivot = workgroupUniformLoad(&reloadedPivot);',
							'\tif (safePivot == 0u) {',
							'\t\tout[l] = 888u;',
							'\t\treturn;',
							'\t}',
							'\tworkgroupBarrier();',
							'\tout[l] = comp.offset;',
							'\tout[64u + l] = safeTotal;',
							'\tout[128u + l] = part.offset;',
							'\tout[192u + l] = safePivot;',
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [reloadStorage, compact, partition],
				})
				const posRes = await evaluateDawnProgram(
					page,
					{
						program: positive,
						options: { extensions: { subgroups } },
						buffers: [{ size: 256 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: 256 * 4 } },
						batches: [0, 1].map((mode) => ({
							steps: [{ values: { mode }, grid: [1, 1, 1] as const }],
							reads: [{ buffer: 0, offset: 0, count: 256 }],
						})),
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(posRes.failure).toBeUndefined()
				expect(posRes.error).toBeUndefined()
				const earlyOut = requireValue(posRes.batches[0]?.reads[0])
				expect(earlyOut.slice(0, 64)).toStrictEqual(Array.from({ length: 64 }, () => 999))
				const activeOut = requireValue(posRes.batches[1]?.reads[0])
				const expectedRanks = Array.from({ length: 64 }, (_, l) => Math.ceil(l / 2))
				const expectedPartOffsets = Array.from({ length: 64 }, (_, l) =>
					(l & 1) === 0 ? l / 2 : 32 + Math.floor(l / 2),
				)
				expect(activeOut.slice(0, 64)).toStrictEqual(expectedRanks)
				expect(activeOut.slice(64, 128)).toStrictEqual(Array.from({ length: 64 }, () => 32))
				expect(activeOut.slice(128, 192)).toStrictEqual(expectedPartOffsets)
				expect(activeOut.slice(192, 256)).toStrictEqual(Array.from({ length: 64 }, () => 32))
			}
		})

		it('executes createWGSLHistogram across bins 16 and 256 on workgroups 64 and 256 in single-call and multi-step modes', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const configs = [
				{ workgroup: 64 as const, bins: 16 as const },
				{ workgroup: 64 as const, bins: 256 as const },
				{ workgroup: 256 as const, bins: 16 as const },
				{ workgroup: 256 as const, bins: 256 as const },
			] as const

			for (const { workgroup, bins } of configs) {
				const hist = createWGSLHistogram({ workgroup, bins })
				const pascal = `${hist.name.slice(0, 1).toUpperCase()}${hist.name.slice(1)}`
				const prog = createWGSLProgram({
					name: `hist_${workgroup}_${bins}`,
					entry: {
						name: 'main',
						size: [workgroup, 1, 1],
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet valid = (l % 5u) != 0u;',
							`\tvar bin = (l * 7u + 3u) % ${bins}u;`,
							`\tif (l == 3u) { bin = ${bins}u; }`,
							'\tif (l == 7u) { bin = 0xffffffffu; }',
							`\tlet single = ${hist.name}(invocation, dispatch, bin, valid);`,
							'\tout[l] = single;',
							// Multi-step pass 1: weighted records + zero weight + OOB bin.
							`\tclear${pascal}(invocation);`,
							`\trecord${pascal}((l * 13u) % ${bins}u, (l & 3u) + 1u);`,
							`\trecord${pascal}(0u, 0u);`,
							`\trecord${pascal}(${bins + 5}u, 9u);`,
							'\tworkgroupBarrier();',
							`\tfor (var b = l; b < ${bins}u; b += ${workgroup}u) {`,
							`\t\tout[${workgroup}u + b] = read${pascal}(b);`,
							'\t}',
							`\tif (l == 0u) { out[${workgroup + bins}u] = read${pascal}(${bins}u); }`,
							'\tworkgroupBarrier();',
							// Multi-step pass 2: re-clear proves prior counts do not leak, 100% contended on bin 0.
							`\tclear${pascal}(invocation);`,
							`\trecord${pascal}(0u, 1u);`,
							'\tworkgroupBarrier();',
							`\tfor (var b = l; b < ${bins}u; b += ${workgroup}u) {`,
							`\t\tout[${workgroup + bins + 1}u + b] = read${pascal}(b);`,
							'\t}',
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [hist],
				})
				const totalWords = workgroup + bins * 2 + 1
				const res = await evaluateDawnProgram(page, {
					program: prog,
					buffers: [{ size: totalWords * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: totalWords * 4 } },
					batches: [
						{
							steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: totalWords }],
						},
					],
				})
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()
				const out = requireValue(res.batches[0]?.reads[0])

				const singleBins = Array.from(
					{ length: bins },
					(_, b) =>
						Array.from({ length: workgroup }, (_lane, l) => l).filter((l) => {
							const valid = l % 5 !== 0
							const bin = l === 3 ? bins : l === 7 ? 0xffff_ffff : (l * 7 + 3) % bins
							return valid && bin === b
						}).length,
				)
				const expectedSingle = Array.from({ length: workgroup }, (_, l) =>
					l < bins ? requireValue(singleBins[l]) : 0,
				)
				const expectedMulti1 = Array.from({ length: bins }, (_, b) =>
					Array.from({ length: workgroup }, (_lane, l) =>
						(l * 13) % bins === b ? (l & 3) + 1 : 0,
					).reduce((a, c) => a + c, 0),
				)
				const expectedMulti2 = Array.from({ length: bins }, (_, b) => (b === 0 ? workgroup : 0))

				expect(out.slice(0, workgroup)).toStrictEqual(expectedSingle)
				expect(out.slice(workgroup, workgroup + bins)).toStrictEqual(expectedMulti1)
				expect(out[workgroup + bins]).toBe(0)
				expect(out.slice(workgroup + bins + 1, totalWords)).toStrictEqual(expectedMulti2)
			}
		})

		it('executes createWGSLSegmentedScan across u32 ops, f32 reordered modes, and ±Infinity segments on 1D, 2D, and base', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const configs = [
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: true },
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: false },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [16, 16, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: false },
			] as const

			for (const { workgroup, size, subgroups } of configs) {
				// Lane 0 has head === false to prove implicit lane-0 head; lanes 24..47 span subgroup boundary 31->32.
				const heads = Array.from(
					{ length: workgroup },
					(_, l) =>
						l === 5 ||
						l === 24 ||
						l === 48 ||
						l === 49 ||
						(workgroup === 256 && (l === 96 || l === 130 || l === 191 || l === 224)),
				)
				const headWords = heads.map((flag) => (flag ? 1 : 0))
				const u32Vals = Array.from({ length: workgroup }, (_, l) => ((l * 11 + 3) & 31) + 1)
				const bitVals = Array.from({ length: workgroup }, (_, l) => 0xf0 | ((l * 5 + 1) & 15))
				const sumF32Vals = Array.from({ length: workgroup }, (_, l) => ((l % 7) - 3) * 0.25)
				const maxF32Words = Array.from({ length: workgroup }, (_, l) =>
					(l >= 24 && l <= 48) || (workgroup === 256 && l >= 191 && l < 224)
						? 0xff80_0000
						: requireValue(computeWGSLWords([((l * 13) % 19) - 9])[0]),
				)
				const minF32Words = Array.from({ length: workgroup }, (_, l) =>
					(l >= 24 && l <= 48) || (workgroup === 256 && l >= 191 && l < 224)
						? 0x7f80_0000
						: requireValue(computeWGSLWords([((l * 17) % 19) - 9])[0]),
				)

				const uSumIncl = createWGSLSegmentedScan({ workgroup, operation: 'sum', element: 'u32' })
				const uSumExcl = createWGSLSegmentedScan({
					workgroup,
					operation: 'sum',
					element: 'u32',
					exclusive: true,
				})
				const uAndIncl = createWGSLSegmentedScan({ workgroup, operation: 'and', element: 'u32' })
				const uOrExcl = createWGSLSegmentedScan({
					workgroup,
					operation: 'or',
					element: 'u32',
					exclusive: true,
				})
				const uXorIncl = createWGSLSegmentedScan({ workgroup, operation: 'xor', element: 'u32' })

				const progU32 = createWGSLProgram({
					name: `segScanU32_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet v = valBuf[l];',
							'\tlet b = bitBuf[l];',
							`\tout[l] = ${uSumIncl.name}(invocation, dispatch, v, h);`,
							`\tout[${workgroup}u + l] = ${uSumExcl.name}(invocation, dispatch, v, h);`,
							`\tout[${workgroup * 2}u + l] = ${uAndIncl.name}(invocation, dispatch, b, h);`,
							`\tout[${workgroup * 3}u + l] = ${uOrExcl.name}(invocation, dispatch, b, h);`,
							`\tout[${workgroup * 4}u + l] = ${uXorIncl.name}(invocation, dispatch, v, h);`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						valBuf: { access: 'read', element: 'u32' },
						bitBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [uSumIncl, uSumExcl, uAndIncl, uOrExcl, uXorIncl],
				})
				const resU32 = await evaluateDawnProgram(
					page,
					{
						program: progU32,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: u32Vals },
							{ size: workgroup * 4, words: bitVals },
							{ size: workgroup * 5 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							valBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							bitBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							out: { buffer: 3, offset: 0, size: workgroup * 5 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 3, offset: 0, count: workgroup * 5 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resU32.failure).toBeUndefined()
				expect(resU32.error).toBeUndefined()
				const outU32 = requireValue(resU32.batches[0]?.reads[0])
				expect(outU32.slice(0, workgroup)).toStrictEqual(
					computeSegmentedScanReference(u32Vals, heads, (a, b) => (a + b) >>> 0, 0, false),
				)
				expect(outU32.slice(workgroup, workgroup * 2)).toStrictEqual(
					computeSegmentedScanReference(u32Vals, heads, (a, b) => (a + b) >>> 0, 0, true),
				)
				expect(outU32.slice(workgroup * 2, workgroup * 3)).toStrictEqual(
					computeSegmentedScanReference(
						bitVals,
						heads,
						(a, b) => (a & b) >>> 0,
						0xffff_ffff,
						false,
					),
				)
				expect(outU32.slice(workgroup * 3, workgroup * 4)).toStrictEqual(
					computeSegmentedScanReference(bitVals, heads, (a, b) => (a | b) >>> 0, 0, true),
				)
				expect(outU32.slice(workgroup * 4, workgroup * 5)).toStrictEqual(
					computeSegmentedScanReference(u32Vals, heads, (a, b) => (a ^ b) >>> 0, 0, false),
				)

				const fSumExact = createWGSLSegmentedScan({
					name: `segScanSumExact${workgroup}`,
					workgroup,
					operation: 'sum',
					element: 'f32',
					reordered: false,
				})
				const fSumReord = createWGSLSegmentedScan({
					name: `segScanSumReord${workgroup}`,
					workgroup,
					operation: 'sum',
					element: 'f32',
					exclusive: true,
					reordered: true,
				})
				const fMaxIncl = createWGSLSegmentedScan({ workgroup, operation: 'max', element: 'f32' })
				const fMaxExcl = createWGSLSegmentedScan({
					workgroup,
					operation: 'max',
					element: 'f32',
					exclusive: true,
				})
				const fMinIncl = createWGSLSegmentedScan({ workgroup, operation: 'min', element: 'f32' })
				const fMinExcl = createWGSLSegmentedScan({
					workgroup,
					operation: 'min',
					element: 'f32',
					exclusive: true,
				})
				const progF32 = createWGSLProgram({
					name: `segScanF32_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet sv = bitcast<f32>(sumBuf[l]);',
							'\tlet xv = bitcast<f32>(maxBuf[l]);',
							'\tlet nv = bitcast<f32>(minBuf[l]);',
							`\tout[l] = bitcast<u32>(${fSumExact.name}(invocation, dispatch, sv, h));`,
							`\tout[${workgroup}u + l] = bitcast<u32>(${fSumReord.name}(invocation, dispatch, sv, h));`,
							`\tout[${workgroup * 2}u + l] = bitcast<u32>(${fMaxIncl.name}(invocation, dispatch, xv, h));`,
							`\tout[${workgroup * 3}u + l] = bitcast<u32>(${fMaxExcl.name}(invocation, dispatch, xv, h));`,
							`\tout[${workgroup * 4}u + l] = bitcast<u32>(${fMinIncl.name}(invocation, dispatch, nv, h));`,
							`\tout[${workgroup * 5}u + l] = bitcast<u32>(${fMinExcl.name}(invocation, dispatch, nv, h));`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						sumBuf: { access: 'read', element: 'u32' },
						maxBuf: { access: 'read', element: 'u32' },
						minBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [fSumExact, fSumReord, fMaxIncl, fMaxExcl, fMinIncl, fMinExcl],
				})
				const resF32 = await evaluateDawnProgram(
					page,
					{
						program: progF32,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: computeWGSLWords(sumF32Vals) },
							{ size: workgroup * 4, words: maxF32Words },
							{ size: workgroup * 4, words: minF32Words },
							{ size: workgroup * 6 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							sumBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							maxBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							minBuf: { buffer: 3, offset: 0, size: workgroup * 4 },
							out: { buffer: 4, offset: 0, size: workgroup * 6 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 4, offset: 0, count: workgroup * 6 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resF32.failure).toBeUndefined()
				expect(resF32.error).toBeUndefined()
				const outF32 = requireValue(resF32.batches[0]?.reads[0])
				expect(computeWGSLFloats(outF32.slice(0, workgroup))).toStrictEqual(
					computeSegmentedScanReference(sumF32Vals, heads, (a, b) => a + b, 0, false),
				)
				expect(computeWGSLFloats(outF32.slice(workgroup, workgroup * 2))).toStrictEqual(
					computeSegmentedScanReference(sumF32Vals, heads, (a, b) => a + b, 0, true),
				)
				const maxFloatsIn = computeWGSLFloats(maxF32Words)
				const minFloatsIn = computeWGSLFloats(minF32Words)
				const expectedMaxIncl = computeWGSLWords(
					computeSegmentedScanReference(
						maxFloatsIn,
						heads,
						Math.max,
						-3.4028234663852886e38,
						false,
					),
				)
				const expectedMaxExcl = computeWGSLWords(
					computeSegmentedScanReference(maxFloatsIn, heads, Math.max, -3.4028234663852886e38, true),
				)
				const expectedMinIncl = computeWGSLWords(
					computeSegmentedScanReference(minFloatsIn, heads, Math.min, 3.4028234663852886e38, false),
				)
				const expectedMinExcl = computeWGSLWords(
					computeSegmentedScanReference(minFloatsIn, heads, Math.min, 3.4028234663852886e38, true),
				)
				expect(outF32.slice(workgroup * 2, workgroup * 3)).toStrictEqual(expectedMaxIncl)
				expect(outF32.slice(workgroup * 3, workgroup * 4)).toStrictEqual(expectedMaxExcl)
				expect(outF32.slice(workgroup * 4, workgroup * 5)).toStrictEqual(expectedMinIncl)
				expect(outF32.slice(workgroup * 5, workgroup * 6)).toStrictEqual(expectedMinExcl)
				// Explicit I4 proof: all-Infinity segments spanning lanes 24..47 never collapse to ±FLT_MAX.
				expect(outF32[workgroup * 2 + 40]).toBe(0xff80_0000)
				expect(outF32[workgroup * 3 + 24]).toBe(0xff7f_ffff)
				expect(outF32[workgroup * 3 + 40]).toBe(0xff80_0000)
				expect(outF32[workgroup * 4 + 40]).toBe(0x7f80_0000)
				expect(outF32[workgroup * 5 + 24]).toBe(0x7f7f_ffff)
				expect(outF32[workgroup * 5 + 40]).toBe(0x7f80_0000)
			}
		})

		it('preserves runtime ±Infinity across subgroup boundary 31->32 in single-segment workgroup-64 exclusive createWGSLSegmentedScan (R7 I4)', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const headWords = Array.from({ length: 64 }, (_, l) => (l === 0 ? 1 : 0))
			const negInfWords = Array.from({ length: 64 }, () => 0xff80_0000)
			const posInfWords = Array.from({ length: 64 }, () => 0x7f80_0000)
			const expectedMax = [0xff7f_ffff, ...Array.from({ length: 63 }, () => 0xff80_0000)]
			const expectedMin = [0x7f7f_ffff, ...Array.from({ length: 63 }, () => 0x7f80_0000)]

			for (const { size, subgroups } of [
				{ size: [64, 1, 1] as const, subgroups: true },
				{ size: [8, 8, 1] as const, subgroups: true },
				{ size: [64, 1, 1] as const, subgroups: false },
			] as const) {
				const fMaxExcl = createWGSLSegmentedScan({
					workgroup: 64,
					operation: 'max',
					element: 'f32',
					exclusive: true,
				})
				const fMinExcl = createWGSLSegmentedScan({
					workgroup: 64,
					operation: 'min',
					element: 'f32',
					exclusive: true,
				})
				const prog = createWGSLProgram({
					name: `segScanInfSpine64_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet negInf = bitcast<f32>(maxBuf[l]);',
							'\tlet posInf = bitcast<f32>(minBuf[l]);',
							`\tout[l] = bitcast<u32>(${fMaxExcl.name}(invocation, dispatch, negInf, h));`,
							`\tout[64u + l] = bitcast<u32>(${fMinExcl.name}(invocation, dispatch, posInf, h));`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						maxBuf: { access: 'read', element: 'u32' },
						minBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [fMaxExcl, fMinExcl],
				})
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: 64 * 4, words: headWords },
							{ size: 64 * 4, words: negInfWords },
							{ size: 64 * 4, words: posInfWords },
							{ size: 128 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: 64 * 4 },
							maxBuf: { buffer: 1, offset: 0, size: 64 * 4 },
							minBuf: { buffer: 2, offset: 0, size: 64 * 4 },
							out: { buffer: 3, offset: 0, size: 128 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 3, offset: 0, count: 128 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()
				const out = requireValue(res.batches[0]?.reads[0])
				expect(out.slice(0, 64)).toStrictEqual(expectedMax)
				expect(out.slice(64, 128)).toStrictEqual(expectedMin)
				expect(out[0]).toBe(0xff7f_ffff)
				expect(out[32]).toBe(0xff80_0000)
				expect(out[64]).toBe(0x7f7f_ffff)
				expect(out[96]).toBe(0x7f80_0000)
			}
		})

		it('executes createWGSLSegmentedReduce across scalars, vec2f, vec4f, and ±Infinity segments on 1D, 2D, and base', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const configs = [
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: true },
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: false },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [16, 16, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: false },
			] as const

			for (const { workgroup, size, subgroups } of configs) {
				const heads = Array.from(
					{ length: workgroup },
					(_, l) =>
						l === 7 ||
						l === 20 ||
						l === 45 ||
						l === 46 ||
						(workgroup === 256 && (l === 90 || l === 140 || l === 180 || l === 220)),
				)
				const headWords = heads.map((flag) => (flag ? 1 : 0))
				const u32Vals = Array.from({ length: workgroup }, (_, l) => ((l * 7 + 2) & 31) + 1)
				const bitVals = Array.from({ length: workgroup }, (_, l) => 0xaa | ((l * 3) & 15))
				const sumF32Vals = Array.from({ length: workgroup }, (_, l) => ((l % 9) - 4) * 0.25)
				const maxF32Words = Array.from({ length: workgroup }, (_, l) =>
					(l >= 20 && l <= 45) || (workgroup === 256 && l >= 180 && l < 220)
						? 0xff80_0000
						: requireValue(computeWGSLWords([((l * 11) % 17) - 8])[0]),
				)
				const minF32Words = Array.from({ length: workgroup }, (_, l) =>
					(l >= 20 && l <= 45) || (workgroup === 256 && l >= 180 && l < 220)
						? 0x7f80_0000
						: requireValue(computeWGSLWords([((l * 13) % 17) - 8])[0]),
				)

				// Part 1: u32 sum, and, or, xor.
				const uSum = createWGSLSegmentedReduce({ workgroup, operation: 'sum', element: 'u32' })
				const uAnd = createWGSLSegmentedReduce({ workgroup, operation: 'and', element: 'u32' })
				const uOr = createWGSLSegmentedReduce({ workgroup, operation: 'or', element: 'u32' })
				const uXor = createWGSLSegmentedReduce({ workgroup, operation: 'xor', element: 'u32' })
				const progU = createWGSLProgram({
					name: `segRedU_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet v = valBuf[l];',
							'\tlet b = bitBuf[l];',
							`\tlet rs = ${uSum.name}(invocation, dispatch, v, h);`,
							`\tlet ra = ${uAnd.name}(invocation, dispatch, b, h);`,
							`\tlet ro = ${uOr.name}(invocation, dispatch, b, h);`,
							`\tlet rx = ${uXor.name}(invocation, dispatch, v, h);`,
							'\tout[l] = rs.value;',
							`\tout[${workgroup}u + l] = select(0u, 1u, rs.valid);`,
							`\tout[${workgroup * 2}u + l] = ra.value;`,
							`\tout[${workgroup * 3}u + l] = ro.value;`,
							`\tout[${workgroup * 4}u + l] = rx.value;`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						valBuf: { access: 'read', element: 'u32' },
						bitBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [uSum, uAnd, uOr, uXor],
				})
				const resU = await evaluateDawnProgram(
					page,
					{
						program: progU,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: u32Vals },
							{ size: workgroup * 4, words: bitVals },
							{ size: workgroup * 5 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							valBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							bitBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							out: { buffer: 3, offset: 0, size: workgroup * 5 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 3, offset: 0, count: workgroup * 5 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resU.failure).toBeUndefined()
				expect(resU.error).toBeUndefined()
				const outU = requireValue(resU.batches[0]?.reads[0])
				const refSum = computeSegmentedReduceReference(u32Vals, heads, (a, b) => (a + b) >>> 0)
				expect(outU.slice(0, workgroup)).toStrictEqual(refSum.map((entry) => entry.value))
				expect(outU.slice(workgroup, workgroup * 2)).toStrictEqual(
					refSum.map((entry) => (entry.valid ? 1 : 0)),
				)
				expect(outU.slice(workgroup * 2, workgroup * 3)).toStrictEqual(
					computeSegmentedReduceReference(bitVals, heads, (a, b) => (a & b) >>> 0).map(
						(entry) => entry.value,
					),
				)
				expect(outU.slice(workgroup * 3, workgroup * 4)).toStrictEqual(
					computeSegmentedReduceReference(bitVals, heads, (a, b) => (a | b) >>> 0).map(
						(entry) => entry.value,
					),
				)
				expect(outU.slice(workgroup * 4, workgroup * 5)).toStrictEqual(
					computeSegmentedReduceReference(u32Vals, heads, (a, b) => (a ^ b) >>> 0).map(
						(entry) => entry.value,
					),
				)

				// Part 2: f32 sum (reordered false/true), max (all -Inf segment), min (all +Inf segment).
				const fSumExact = createWGSLSegmentedReduce({
					name: `segRedSumExact${workgroup}`,
					workgroup,
					operation: 'sum',
					element: 'f32',
					reordered: false,
				})
				const fSumReord = createWGSLSegmentedReduce({
					name: `segRedSumReord${workgroup}`,
					workgroup,
					operation: 'sum',
					element: 'f32',
					reordered: true,
				})
				const fMax = createWGSLSegmentedReduce({ workgroup, operation: 'max', element: 'f32' })
				const fMin = createWGSLSegmentedReduce({ workgroup, operation: 'min', element: 'f32' })
				const progF = createWGSLProgram({
					name: `segRedF_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet sv = bitcast<f32>(sumBuf[l]);',
							'\tlet xv = bitcast<f32>(maxBuf[l]);',
							'\tlet nv = bitcast<f32>(minBuf[l]);',
							`\tlet rse = ${fSumExact.name}(invocation, dispatch, sv, h);`,
							`\tlet rsr = ${fSumReord.name}(invocation, dispatch, sv, h);`,
							`\tlet rx = ${fMax.name}(invocation, dispatch, xv, h);`,
							`\tlet rn = ${fMin.name}(invocation, dispatch, nv, h);`,
							'\tout[l] = bitcast<u32>(rse.value);',
							`\tout[${workgroup}u + l] = bitcast<u32>(rsr.value);`,
							`\tout[${workgroup * 2}u + l] = bitcast<u32>(rx.value);`,
							`\tout[${workgroup * 3}u + l] = bitcast<u32>(rn.value);`,
							`\tout[${workgroup * 4}u + l] = select(0u, 1u, rx.valid && rn.valid);`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						sumBuf: { access: 'read', element: 'u32' },
						maxBuf: { access: 'read', element: 'u32' },
						minBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [fSumExact, fSumReord, fMax, fMin],
				})
				const resF = await evaluateDawnProgram(
					page,
					{
						program: progF,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: computeWGSLWords(sumF32Vals) },
							{ size: workgroup * 4, words: maxF32Words },
							{ size: workgroup * 4, words: minF32Words },
							{ size: workgroup * 5 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							sumBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							maxBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							minBuf: { buffer: 3, offset: 0, size: workgroup * 4 },
							out: { buffer: 4, offset: 0, size: workgroup * 5 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 4, offset: 0, count: workgroup * 5 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resF.failure).toBeUndefined()
				expect(resF.error).toBeUndefined()
				const outF = requireValue(resF.batches[0]?.reads[0])
				const refFSum = computeSegmentedReduceReference(sumF32Vals, heads, (a, b) => a + b)
				const refFMax = computeSegmentedReduceReference(
					computeWGSLFloats(maxF32Words),
					heads,
					Math.max,
				)
				const refFMin = computeSegmentedReduceReference(
					computeWGSLFloats(minF32Words),
					heads,
					Math.min,
				)
				expect(computeWGSLFloats(outF.slice(0, workgroup))).toStrictEqual(
					refFSum.map((entry) => entry.value),
				)
				expect(computeWGSLFloats(outF.slice(workgroup, workgroup * 2))).toStrictEqual(
					refFSum.map((entry) => entry.value),
				)
				expect(outF.slice(workgroup * 2, workgroup * 3)).toStrictEqual(
					computeWGSLWords(refFMax.map((entry) => entry.value)),
				)
				expect(outF.slice(workgroup * 3, workgroup * 4)).toStrictEqual(
					computeWGSLWords(refFMin.map((entry) => entry.value)),
				)
				expect(outF.slice(workgroup * 4, workgroup * 5)).toStrictEqual(
					refFMax.map((entry) => (entry.valid ? 1 : 0)),
				)
				expect(outF[workgroup * 2 + 20]).toBe(0xff80_0000)
				expect(outF[workgroup * 3 + 20]).toBe(0x7f80_0000)

				// Part 3: vec2f sum + max (including -Infinity component).
				const v2Sum = createWGSLSegmentedReduce({
					workgroup,
					operation: 'sum',
					element: 'vec2f',
					reordered: true,
				})
				const v2Max = createWGSLSegmentedReduce({ workgroup, operation: 'max', element: 'vec2f' })
				const progV2 = createWGSLProgram({
					name: `segRedV2_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet sv = vec2f(bitcast<f32>(sumBuf[l]), f32(l & 3u) * 0.5);',
							'\tlet xv = vec2f(bitcast<f32>(maxBuf[l]), -bitcast<f32>(minBuf[l]));',
							`\tlet rs = ${v2Sum.name}(invocation, dispatch, sv, h);`,
							`\tlet rx = ${v2Max.name}(invocation, dispatch, xv, h);`,
							'\tout[l * 2u] = bitcast<u32>(rs.value.x);',
							'\tout[l * 2u + 1u] = bitcast<u32>(rs.value.y);',
							`\tout[${workgroup * 2}u + l * 2u] = bitcast<u32>(rx.value.x);`,
							`\tout[${workgroup * 2}u + l * 2u + 1u] = bitcast<u32>(rx.value.y);`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						sumBuf: { access: 'read', element: 'u32' },
						maxBuf: { access: 'read', element: 'u32' },
						minBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [v2Sum, v2Max],
				})
				const resV2 = await evaluateDawnProgram(
					page,
					{
						program: progV2,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: computeWGSLWords(sumF32Vals) },
							{ size: workgroup * 4, words: maxF32Words },
							{ size: workgroup * 4, words: minF32Words },
							{ size: workgroup * 4 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							sumBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							maxBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							minBuf: { buffer: 3, offset: 0, size: workgroup * 4 },
							out: { buffer: 4, offset: 0, size: workgroup * 4 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 4, offset: 0, count: workgroup * 4 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resV2.failure).toBeUndefined()
				expect(resV2.error).toBeUndefined()
				const outV2 = requireValue(resV2.batches[0]?.reads[0])
				const v2SumInputs = sumF32Vals.map((x, l): readonly [number, number] => [x, (l & 3) * 0.5])
				const refV2Sum = computeSegmentedReduceReference(
					v2SumInputs,
					heads,
					(a, b): readonly [number, number] => [a[0] + b[0], a[1] + b[1]],
				)
				expect(computeWGSLFloats(outV2.slice(0, workgroup * 2))).toStrictEqual(
					refV2Sum.flatMap((entry) => [...entry.value]),
				)
				const maxFlts = computeWGSLFloats(maxF32Words)
				const minFlts = computeWGSLFloats(minF32Words)
				const v2MaxInputs = maxFlts.map((x, l): readonly [number, number] => [
					x,
					-requireValue(minFlts[l]),
				])
				const refV2Max = computeSegmentedReduceReference(
					v2MaxInputs,
					heads,
					(a, b): readonly [number, number] => [Math.max(a[0], b[0]), Math.max(a[1], b[1])],
				)
				expect(outV2.slice(workgroup * 2, workgroup * 4)).toStrictEqual(
					computeWGSLWords(refV2Max.flatMap((entry) => [...entry.value])),
				)

				// Part 4: vec4f sum (reordered false) + min (including +Infinity component).
				const v4Sum = createWGSLSegmentedReduce({
					workgroup,
					operation: 'sum',
					element: 'vec4f',
					reordered: false,
				})
				const v4Min = createWGSLSegmentedReduce({ workgroup, operation: 'min', element: 'vec4f' })
				const progV4 = createWGSLProgram({
					name: `segRedV4_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet h = headBuf[l] != 0u;',
							'\tlet sv = vec4f(bitcast<f32>(sumBuf[l]), 0.5, -0.25, f32(l & 1u));',
							'\tlet nv = vec4f(bitcast<f32>(minBuf[l]), f32(l), -f32(l), bitcast<f32>(minBuf[l]));',
							`\tlet rs = ${v4Sum.name}(invocation, dispatch, sv, h);`,
							`\tlet rn = ${v4Min.name}(invocation, dispatch, nv, h);`,
							'\tout[l * 4u] = bitcast<u32>(rs.value.x);',
							'\tout[l * 4u + 1u] = bitcast<u32>(rs.value.y);',
							'\tout[l * 4u + 2u] = bitcast<u32>(rs.value.z);',
							'\tout[l * 4u + 3u] = bitcast<u32>(rs.value.w);',
							`\tout[${workgroup * 4}u + l * 4u] = bitcast<u32>(rn.value.x);`,
							`\tout[${workgroup * 4}u + l * 4u + 1u] = bitcast<u32>(rn.value.y);`,
							`\tout[${workgroup * 4}u + l * 4u + 2u] = bitcast<u32>(rn.value.z);`,
							`\tout[${workgroup * 4}u + l * 4u + 3u] = bitcast<u32>(rn.value.w);`,
						].join('\n'),
					},
					slots: {
						headBuf: { access: 'read', element: 'u32' },
						sumBuf: { access: 'read', element: 'u32' },
						minBuf: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [v4Sum, v4Min],
				})
				const resV4 = await evaluateDawnProgram(
					page,
					{
						program: progV4,
						options: { extensions: { subgroups } },
						buffers: [
							{ size: workgroup * 4, words: headWords },
							{ size: workgroup * 4, words: computeWGSLWords(sumF32Vals) },
							{ size: workgroup * 4, words: minF32Words },
							{ size: workgroup * 8 * 4, words: [] },
						],
						slots: {
							headBuf: { buffer: 0, offset: 0, size: workgroup * 4 },
							sumBuf: { buffer: 1, offset: 0, size: workgroup * 4 },
							minBuf: { buffer: 2, offset: 0, size: workgroup * 4 },
							out: { buffer: 3, offset: 0, size: workgroup * 8 * 4 },
						},
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 3, offset: 0, count: workgroup * 8 }],
							},
						],
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(resV4.failure).toBeUndefined()
				expect(resV4.error).toBeUndefined()
				const outV4 = requireValue(resV4.batches[0]?.reads[0])
				const v4SumInputs = sumF32Vals.map((x, l): readonly [number, number, number, number] => [
					x,
					0.5,
					-0.25,
					l & 1,
				])
				const refV4Sum = computeSegmentedReduceReference(
					v4SumInputs,
					heads,
					(a, b): readonly [number, number, number, number] => [
						a[0] + b[0],
						a[1] + b[1],
						a[2] + b[2],
						a[3] + b[3],
					],
				)
				expect(computeWGSLFloats(outV4.slice(0, workgroup * 4))).toStrictEqual(
					refV4Sum.flatMap((entry) => [...entry.value]),
				)
				const v4MinInputs = minFlts.map((x, l): readonly [number, number, number, number] => [
					x,
					l,
					-l,
					x,
				])
				const refV4Min = computeSegmentedReduceReference(
					v4MinInputs,
					heads,
					(a, b): readonly [number, number, number, number] => [
						Math.min(a[0], b[0]),
						Math.min(a[1], b[1]),
						Math.min(a[2], b[2]),
						Math.min(a[3], b[3]),
					],
				)
				expect(outV4.slice(workgroup * 4, workgroup * 8)).toStrictEqual(
					computeWGSLWords(refV4Min.flatMap((entry) => [...entry.value])),
				)
			}
		})

		it('executes createWGSLRadixRank across 1D WLMS ballot, 2D tile base, and base fallback on all 16 digits', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id support',
			)
			const shape = createWGSLStruct('Shape', { mode: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const configs = [
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: true },
				{ workgroup: 64 as const, size: [64, 1, 1] as const, subgroups: false },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [16, 16, 1] as const, subgroups: true },
				{ workgroup: 256 as const, size: [256, 1, 1] as const, subgroups: false },
			] as const

			for (const { workgroup, size, subgroups } of configs) {
				const radix = createWGSLRadixRank({ workgroup })
				const prog = createWGSLProgram({
					name: `radixRank_${workgroup}_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: {
						name: 'main',
						size,
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tvar digit = 0xf7u;',
							'\tif (shape.mode == 1u) {',
							'\t\tdigit = l & 15u;',
							'\t} else if (shape.mode == 2u) {',
							'\t\tdigit = 15u - (l & 15u);',
							'\t} else if (shape.mode == 3u) {',
							'\t\tdigit = select((l * 7u + 3u) & 15u, 11u, l >= 48u && l < 110u);',
							'\t}',
							`\tlet r = ${radix.name}(invocation, dispatch, digit);`,
							'\tout[l] = r.offset;',
							`\tout[${workgroup}u + l] = r.rank;`,
							`\tout[${workgroup * 2}u + l] = r.count;`,
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [radix],
				})
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups } },
						buffers: [{ size: workgroup * 3 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: workgroup * 3 * 4 } },
						batches: [0, 1, 2, 3].map((mode) => ({
							steps: [{ values: { mode }, grid: [1, 1, 1] as const }],
							reads: [{ buffer: 0, offset: 0, count: workgroup * 3 }],
						})),
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()
				for (const mode of [0, 1, 2, 3] as const) {
					const out = requireValue(res.batches[mode]?.reads[0])
					const digits = Array.from({ length: workgroup }, (_, l) =>
						mode === 0
							? 0xf7
							: mode === 1
								? l & 15
								: mode === 2
									? 15 - (l & 15)
									: l >= 48 && l < 110
										? 11
										: (l * 7 + 3) & 15,
					)
					const expected = computeRadixRankReference(digits)
					expect(out.slice(0, workgroup)).toStrictEqual(expected.map((entry) => entry.offset))
					expect(out.slice(workgroup, workgroup * 2)).toStrictEqual(
						expected.map((entry) => entry.rank),
					)
					expect(out.slice(workgroup * 2, workgroup * 3)).toStrictEqual(
						expected.map((entry) => entry.count),
					)
				}
			}
		})

		it('executes createWGSLPermute across u32, f32, and vec4f on 1D and 2D workgroups with clamping', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { mode: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const permU = createWGSLPermute({ workgroup: 64, element: 'u32' })
			const permF = createWGSLPermute({ workgroup: 64, element: 'f32' })
			const permV4 = createWGSLPermute({ workgroup: 64, element: 'vec4f' })
			const entrySource = [
				'\tlet l = invocation.local_invocation_index;',
				'\tvar srcLane = 63u - l;',
				'\tif (shape.mode == 1u) {',
				'\t\tsrcLane = 17u;',
				'\t} else if (shape.mode == 2u) {',
				'\t\tsrcLane = (l * 13u + 7u) & 63u;',
				'\t} else if (shape.mode == 3u) {',
				'\t\tsrcLane = select(select(l, 64u + l * 10u, (l & 1u) == 1u), 0xffffffffu, l == 63u);',
				'\t}',
				'\tlet uVal = l * 100u + 7u;',
				'\tlet fVal = f32(l) * 0.5 - 12.25;',
				'\tlet v4Val = vec4f(f32(l), -f32(l), f32(l) * 0.25, 100.0 + f32(l));',
				`\tlet pu = ${permU.name}(invocation, dispatch, uVal, srcLane);`,
				`\tlet pf = ${permF.name}(invocation, dispatch, fVal, srcLane);`,
				`\tlet pv = ${permV4.name}(invocation, dispatch, v4Val, srcLane);`,
				'\tout[l] = pu;',
				'\tout[64u + l] = bitcast<u32>(pf);',
				'\tout[128u + l * 4u] = bitcast<u32>(pv.x);',
				'\tout[128u + l * 4u + 1u] = bitcast<u32>(pv.y);',
				'\tout[128u + l * 4u + 2u] = bitcast<u32>(pv.z);',
				'\tout[128u + l * 4u + 3u] = bitcast<u32>(pv.w);',
			].join('\n')
			const configs = [
				{ size: [64, 1, 1] as const, subgroups: true },
				{ size: [8, 8, 1] as const, subgroups: true },
				{ size: [64, 1, 1] as const, subgroups: false },
			] as const

			for (const { size, subgroups } of configs) {
				const prog = createWGSLProgram({
					name: `permute64_${size[0]}x${size[1]}_${subgroups ? 'sg' : 'base'}`,
					entry: { name: 'main', size, source: entrySource },
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [permU, permF, permV4],
				})
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups } },
						buffers: [{ size: 384 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: 384 * 4 } },
						batches: [0, 1, 2, 3].map((mode) => ({
							steps: [{ values: { mode }, grid: [1, 1, 1] as const }],
							reads: [{ buffer: 0, offset: 0, count: 384 }],
						})),
					},
					subgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				expect(res.error).toBeUndefined()
				for (const mode of [0, 1, 2, 3] as const) {
					const out = requireValue(res.batches[mode]?.reads[0])
					const targets = Array.from({ length: 64 }, (_, l) =>
						Math.min(
							mode === 0
								? 63 - l
								: mode === 1
									? 17
									: mode === 2
										? (l * 13 + 7) & 63
										: l === 63
											? 0xffff_ffff
											: (l & 1) === 1
												? 64 + l * 10
												: l,
							63,
						),
					)
					expect(out.slice(0, 64)).toStrictEqual(targets.map((t) => t * 100 + 7))
					expect(computeWGSLFloats(out.slice(64, 128))).toStrictEqual(
						targets.map((t) => t * 0.5 - 12.25),
					)
					expect(computeWGSLFloats(out.slice(128, 384))).toStrictEqual(
						targets.flatMap((t) => [t, -t, t * 0.25, 100 + t]),
					)
				}
			}
		})

		it('executes width=2, 4, 8 partitions for reduce, monoidReduce (affine), sort, and pairSort across default and subgroups', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			for (const width of [2, 4, 8] as const) {
				const redExact = createWGSLReduce({
					workgroup: 64,
					width,
					operation: 'sum',
					element: 'f32',
				})
				const redReord = createWGSLReduce({
					name: `reduceSumReord64Width${width}`,
					workgroup: 64,
					width,
					operation: 'sum',
					element: 'f32',
					reordered: true,
				})
				const monAff = createWGSLMonoidReduce({ workgroup: 64, width, monoid: 'affine' })
				const srt = createWGSLSort({ workgroup: 64, width, order: 'ascending', element: 'u32' })
				const pr = createWGSLPairSort({ workgroup: 64, width, order: 'descending', element: 'f32' })
				const prog = createWGSLProgram({
					name: `narrowPartitionW${width}`,
					entry: {
						name: 'main',
						size: [64, 1, 1],
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet v = 0.1 * f32(l) + 0.001 * f32(l * l) - 1.37;',
							'\tlet pk = f32((l >> 1u) & 3u) - 1.5;',
							'\tlet aState = AffineState(1.0 + f32(l & 3u) * 0.0625, v * 0.25);',
							`\tlet r0 = ${redExact.name}(invocation, dispatch, v);`,
							`\tlet r1 = ${redReord.name}(invocation, dispatch, v);`,
							`\tlet ma = ${monAff.name}(invocation, dispatch, aState);`,
							`\tlet su = ${srt.name}(invocation, dispatch, (63u - l) * 3u + (l & 1u));`,
							`\tlet pf = ${pr.name}(invocation, dispatch, pk, l);`,
							'\tout[l] = bitcast<u32>(r0);',
							'\tout[64u + l] = bitcast<u32>(r1);',
							'\tout[128u + l] = bitcast<u32>(ma.scale);',
							'\tout[192u + l] = bitcast<u32>(ma.shift);',
							'\tout[256u + l] = su;',
							'\tout[320u + l] = bitcast<u32>(pf.value);',
							'\tout[384u + l] = pf.index;',
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [redExact, redReord, monAff, srt, pr],
				})
				const baseRes = await evaluateDawnProgram(page, {
					program: prog,
					options: { extensions: { subgroups: false } },
					buffers: [{ size: 448 * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: 448 * 4 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 448 }],
						},
					],
				})
				const sgRes = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: true } },
						buffers: [{ size: 448 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: 448 * 4 } },
						batches: [
							{
								steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 0, offset: 0, count: 448 }],
							},
						],
					},
					['subgroups'],
				)
				expect(baseRes.failure).toBeUndefined()
				expect(sgRes.failure).toBeUndefined()
				const bWords = requireValue(baseRes.batches[0]?.reads[0])
				const sWords = requireValue(sgRes.batches[0]?.reads[0])
				const bFloats = computeWGSLFloats(bWords.slice(0, 256))
				const sFloats = computeWGSLFloats(sWords.slice(0, 256))
				const bPairValues = computeWGSLFloats(bWords.slice(320, 384))
				// Exact non-reordered reductions, affine monoid reductions, uint32 sort, and pair sort match bit-for-bit across subgroups.
				expect(sWords.slice(0, 64)).toStrictEqual(bWords.slice(0, 64))
				expect(sWords.slice(128, 448)).toStrictEqual(bWords.slice(128, 448))
				// Reordered sum agrees closely with exact sum.
				for (let l = 0; l < 64; l += 1) {
					expect(Math.abs((bFloats[64 + l] ?? 0) - (bFloats[l] ?? 0))).toBeLessThan(1e-5)
					expect(Math.abs((sFloats[64 + l] ?? 0) - (bFloats[l] ?? 0))).toBeLessThan(1e-5)
				}
				// Verify partition-level CPU reference for affine monoid, uint32 sort, and tied key-index pair sort.
				for (let part = 0; part < 64 / width; part += 1) {
					let acc = { scale: 1, shift: 0 }
					const partU: number[] = []
					const partPairs: Array<{ value: number; index: number }> = []
					for (let k = 0; k < width; k += 1) {
						const l = part * width + k
						const v = Math.fround(
							Math.fround(
								Math.fround(Math.fround(0.1) * l) + Math.fround(Math.fround(0.001) * (l * l)),
							) - Math.fround(1.37),
						)
						acc = computeWGSLAffine(acc, {
							scale: Math.fround(1 + (l & 3) * 0.0625),
							shift: Math.fround(v * 0.25),
						})
						partU.push((63 - l) * 3 + (l & 1))
						partPairs.push({ value: ((l >> 1) & 3) - 1.5, index: l })
					}
					partU.sort((a, b) => a - b)
					partPairs.sort((a, b) => (b.value !== a.value ? b.value - a.value : a.index - b.index))
					for (let k = 0; k < width; k += 1) {
						const l = part * width + k
						expect(Math.abs((bFloats[128 + l] ?? 0) - acc.scale)).toBeLessThan(1e-5)
						expect(Math.abs((bFloats[192 + l] ?? 0) - acc.shift)).toBeLessThan(1e-4)
						expect(bWords[256 + l]).toBe(partU[k])
						const pair = requireValue(partPairs[k])
						expect(bPairValues[l]).toBe(Math.fround(pair.value))
						expect(bWords[384 + l]).toBe(pair.index)
					}
				}
			}
		})

		it('executes WGSL_DUAL computeDualSilu/Tanh and all WGSL_ACTIVATION functions matching CPU and central finite differences', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const prog = createWGSLProgram({
				name: 'tier3ActivationDual',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet xs = array<f32, 6>(-120.0, -5.5, -0.75, 0.0, 1.25, 90.0);',
						'\tfor (var i = 0u; i < 6u; i += 1u) {',
						'\t\tlet x = xs[i];',
						'\t\tlet ds = computeDualSilu(vec2f(x, 1.0));',
						'\t\tlet dt = computeDualTanh(vec2f(x, 1.0));',
						'\t\tlet sg = computeSiluGradient(x, 1.5);',
						'\t\tlet sw = computeSwiglu(x, 2.0);',
						'\t\tlet swg = computeSwigluGradient(x, 2.0, 1.5);',
						'\t\tlet ge = computeGelu(x);',
						'\t\tlet gt = computeGeluTanh(x);',
						'\t\tlet sigg = computeSigmoidGradient(x, 1.5);',
						'\t\tlet base = i * 11u;',
						'\t\tout[base + 0u] = computeSilu(x);',
						'\t\tout[base + 1u] = ds.x;',
						'\t\tout[base + 2u] = ds.y;',
						'\t\tout[base + 3u] = dt.x;',
						'\t\tout[base + 4u] = dt.y;',
						'\t\tout[base + 5u] = sg;',
						'\t\tout[base + 6u] = sw;',
						'\t\tout[base + 7u] = swg.x;',
						'\t\tout[base + 8u] = swg.y;',
						'\t\tout[base + 9u] = ge;',
						'\t\tout[base + 10u] = gt;',
						'\t\tout[66u + i] = sigg;',
						'\t}',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_DUAL, WGSL_ACTIVATION],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: 96 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 96 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 6 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 72 }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			const f = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
			const xs = [-120, -5.5, -0.75, 0, 1.25, 90] as const
			for (let i = 0; i < xs.length; i += 1) {
				const x = requireValue(xs[i])
				const b = i * 11
				expect(Math.abs((f[b] ?? 0) - computeWGSLSilu(x))).toBeLessThan(1e-6)
				expect(Math.abs((f[b + 1] ?? 0) - computeWGSLSilu(x))).toBeLessThan(1e-6)
				const sig = 1 / (1 + Math.exp(-x))
				const analyticSiluGrad = x <= -104 ? 0 : x >= 89 ? 1 : sig * (1 + x * (1 - sig))
				expect(Math.abs((f[b + 2] ?? 0) - analyticSiluGrad)).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 3] ?? 0) - Math.tanh(x))).toBeLessThan(1e-5)
				const sech2 = 1 / Math.cosh(Math.min(Math.abs(x), 45)) ** 2
				expect(Math.abs((f[b + 4] ?? 0) - sech2)).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 5] ?? 0) - 1.5 * (f[b + 2] ?? 0))).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 6] ?? 0) - computeWGSLSwiglu(x, 2))).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 7] ?? 0) - 3 * (f[b + 2] ?? 0))).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 8] ?? 0) - 1.5 * computeWGSLSilu(x))).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 9] ?? 0) - computeWGSLGelu(x))).toBeLessThan(1e-5)
				expect(Math.abs((f[b + 10] ?? 0) - computeWGSLGeluTanh(x))).toBeLessThan(1e-5)
				const expSigGrad = 1.5 * sig * (1 - sig)
				expect(Math.abs((f[66 + i] ?? 0) - expSigGrad)).toBeLessThan(1e-5)
			}
		})

		it('executes createWGSLMonoidScan across all 4 monoids, directions, exclusivity, and subgroups matching CPU scan', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id',
			)
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			for (const reordered of [false, true] as const) {
				for (const reverse of [false, true] as const) {
					for (const exclusive of [false, true] as const) {
						const sAff = createWGSLMonoidScan({
							workgroup: 64,
							monoid: 'affine',
							exclusive,
							reverse,
							reordered,
						})
						const sExp = createWGSLMonoidScan({
							workgroup: 64,
							monoid: 'exp',
							exclusive,
							reverse,
							reordered,
						})
						const sMom = createWGSLMonoidScan({
							workgroup: 64,
							monoid: 'moments',
							exclusive,
							reverse,
							reordered,
						})
						const sComp = createWGSLMonoidScan({
							workgroup: 64,
							monoid: 'compensated',
							exclusive,
							reverse,
							reordered,
						})
						const prog = createWGSLProgram({
							name: `monoidScan_${reordered ? 'sg' : 'det'}_${reverse ? 'rev' : 'fwd'}_${exclusive ? 'excl' : 'incl'}`,
							entry: {
								name: 'main',
								size: [64, 1, 1],
								source: [
									'\tlet l = invocation.local_invocation_index;',
									'\tlet sc = 0.9 + f32(l & 3u) * 0.05;',
									'\tlet sh = f32(((l * 7u + 1u) % 9u)) - 4.0;',
									'\tlet compIn = select(select(sh, 1e8, l == 10u), -1e8, l == 20u);',
									`\tlet rAff = ${sAff.name}(invocation, dispatch, AffineState(sc, sh));`,
									`\tlet rExp = ${sExp.name}(invocation, dispatch, pushOnlineExp(emptyOnlineExp(), sh));`,
									`\tlet rMom = ${sMom.name}(invocation, dispatch, pushOnlineMoments(emptyOnlineMoments(), sh));`,
									`\tlet rComp = ${sComp.name}(invocation, dispatch, pushCompensatedSum(emptyCompensatedSum(), compIn));`,
									'\tout[l] = bitcast<u32>(rAff.scale);',
									'\tout[64u + l] = bitcast<u32>(rAff.shift);',
									'\tout[128u + l] = bitcast<u32>(rExp.mass);',
									'\tout[192u + l] = bitcast<u32>(rMom.count);',
									'\tout[256u + l] = bitcast<u32>(rComp.sum);',
									'\tout[320u + l] = bitcast<u32>(rComp.error);',
									'\tout[384u + l] = bitcast<u32>(rExp.peak);',
								].join('\n'),
							},
							slots,
							uniform: { name: 'shape', struct: shape },
							uses: [sAff, sExp, sMom, sComp],
						})
						const baseRes = await evaluateDawnProgram(page, {
							program: prog,
							options: { extensions: { subgroups: false } },
							buffers: [{ size: 448 * 4, words: [] }],
							slots: { out: { buffer: 0, offset: 0, size: 448 * 4 } },
							batches: [
								{
									steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
									reads: [{ buffer: 0, offset: 0, count: 448 }],
								},
							],
						})
						const sgRes = await evaluateDawnProgram(
							page,
							{
								program: prog,
								options: { extensions: { subgroups: true }, languages: ['subgroup_id'] },
								buffers: [{ size: 448 * 4, words: [] }],
								slots: { out: { buffer: 0, offset: 0, size: 448 * 4 } },
								batches: [
									{
										steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
										reads: [{ buffer: 0, offset: 0, count: 448 }],
									},
								],
							},
							['subgroups'],
						)
						expect(baseRes.failure).toBeUndefined()
						expect(sgRes.failure).toBeUndefined()
						const bf = computeWGSLFloats(requireValue(baseRes.batches[0]?.reads[0]))
						const sf = computeWGSLFloats(requireValue(sgRes.batches[0]?.reads[0]))
						let affAcc = { scale: 1, shift: 0 }
						let expAcc = { peak: Number.NEGATIVE_INFINITY, mass: 0 }
						let compAcc = 0
						for (let step = 0; step < 64; step += 1) {
							const l = reverse ? 63 - step : step
							const shift = Math.fround(((l * 7 + 1) % 9) - 4)
							const elem = { scale: Math.fround(0.9 + (l & 3) * 0.05), shift }
							const cVal = l === 10 ? 1e8 : l === 20 ? -1e8 : ((l * 7 + 1) % 9) - 4
							const nextExp =
								expAcc.mass <= 0
									? { peak: shift, mass: 1 }
									: shift > expAcc.peak
										? { peak: shift, mass: expAcc.mass * Math.exp(expAcc.peak - shift) + 1 }
										: { peak: expAcc.peak, mass: expAcc.mass + Math.exp(shift - expAcc.peak) }
							const affOut = exclusive ? affAcc : computeWGSLAffine(affAcc, elem)
							const expOut = exclusive ? expAcc : nextExp
							const compOut = exclusive ? compAcc : compAcc + cVal
							affAcc = computeWGSLAffine(affAcc, elem)
							expAcc = nextExp
							compAcc += cVal
							expect(Math.abs((bf[l] ?? 0) - affOut.scale)).toBeLessThan(1e-5)
							expect(Math.abs((bf[64 + l] ?? 0) - affOut.shift)).toBeLessThan(1e-4)
							expect(Math.abs((sf[l] ?? 0) - affOut.scale)).toBeLessThan(1e-5)
							expect(Math.abs((sf[64 + l] ?? 0) - affOut.shift)).toBeLessThan(1e-4)
							expect(Math.abs((bf[128 + l] ?? 0) - expOut.mass)).toBeLessThan(1e-4)
							expect(Math.abs((sf[128 + l] ?? 0) - expOut.mass)).toBeLessThan(1e-4)
							const expectedPeak =
								expOut.mass > 0 ? expOut.peak : Math.fround(-3.402_823_466_385_288_6e38)
							expect(bf[384 + l]).toBe(expectedPeak)
							expect(sf[384 + l]).toBe(expectedPeak)
							expect(bf[192 + l]).toBe(exclusive ? step : step + 1)
							expect(sf[192 + l]).toBe(exclusive ? step : step + 1)
							expect(Math.abs((bf[256 + l] ?? 0) + (bf[320 + l] ?? 0) - compOut)).toBeLessThan(1e-4)
							expect(Math.abs((sf[256 + l] ?? 0) + (sf[320 + l] ?? 0) - compOut)).toBeLessThan(1e-4)
						}
					}
				}
			}
			const sAff2d = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'affine',
				exclusive: false,
				reverse: true,
				reordered: true,
			})
			const sExp2d = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'exp',
				exclusive: false,
				reverse: true,
				reordered: true,
			})
			const sMom2d = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'moments',
				exclusive: false,
				reverse: true,
				reordered: true,
			})
			const sComp2d = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'compensated',
				exclusive: false,
				reverse: true,
				reordered: true,
			})
			const prog2d = createWGSLProgram({
				name: 'monoidScan2dRevInclAll',
				entry: {
					name: 'main',
					size: [8, 8, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet sc = 0.9 + f32(l & 3u) * 0.05;',
						'\tlet sh = f32(((l * 7u + 1u) % 9u)) - 4.0;',
						'\tlet compIn = select(select(sh, 1e8, l == 10u), -1e8, l == 20u);',
						`\tlet rAff = ${sAff2d.name}(invocation, dispatch, AffineState(sc, sh));`,
						`\tlet rExp = ${sExp2d.name}(invocation, dispatch, pushOnlineExp(emptyOnlineExp(), sh));`,
						`\tlet rMom = ${sMom2d.name}(invocation, dispatch, pushOnlineMoments(emptyOnlineMoments(), sh));`,
						`\tlet rComp = ${sComp2d.name}(invocation, dispatch, pushCompensatedSum(emptyCompensatedSum(), compIn));`,
						'\tout[l] = bitcast<u32>(rAff.scale);',
						'\tout[64u + l] = bitcast<u32>(rAff.shift);',
						'\tout[128u + l] = bitcast<u32>(rExp.mass);',
						'\tout[192u + l] = bitcast<u32>(rMom.count);',
						'\tout[256u + l] = bitcast<u32>(rComp.sum);',
						'\tout[320u + l] = bitcast<u32>(rComp.error);',
						'\tout[384u + l] = bitcast<u32>(rExp.peak);',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [sAff2d, sExp2d, sMom2d, sComp2d],
			})
			const res2d = await evaluateDawnProgram(
				page,
				{
					program: prog2d,
					options: { extensions: { subgroups: true }, languages: ['subgroup_id'] },
					buffers: [{ size: 448 * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: 448 * 4 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 448 }],
						},
					],
				},
				['subgroups'],
			)
			expect(res2d.failure).toBeUndefined()
			const f2d = computeWGSLFloats(requireValue(res2d.batches[0]?.reads[0]))
			let acc2d = { scale: 1, shift: 0 }
			let exp2d = { peak: Number.NEGATIVE_INFINITY, mass: 0 }
			let comp2d = 0
			for (let step = 0; step < 64; step += 1) {
				const l = 63 - step
				const shift = Math.fround(((l * 7 + 1) % 9) - 4)
				acc2d = computeWGSLAffine(acc2d, {
					scale: Math.fround(0.9 + (l & 3) * 0.05),
					shift,
				})
				exp2d =
					exp2d.mass <= 0
						? { peak: shift, mass: 1 }
						: shift > exp2d.peak
							? { peak: shift, mass: exp2d.mass * Math.exp(exp2d.peak - shift) + 1 }
							: { peak: exp2d.peak, mass: exp2d.mass + Math.exp(shift - exp2d.peak) }
				comp2d += l === 10 ? 1e8 : l === 20 ? -1e8 : ((l * 7 + 1) % 9) - 4
				expect(Math.abs((f2d[l] ?? 0) - acc2d.scale)).toBeLessThan(1e-5)
				expect(Math.abs((f2d[64 + l] ?? 0) - acc2d.shift)).toBeLessThan(1e-4)
				expect(Math.abs((f2d[128 + l] ?? 0) - exp2d.mass)).toBeLessThan(1e-4)
				expect(f2d[384 + l]).toBe(exp2d.peak)
				expect(f2d[192 + l]).toBe(step + 1)
				expect(Math.abs((f2d[256 + l] ?? 0) + (f2d[320 + l] ?? 0) - comp2d)).toBeLessThan(1e-4)
			}
		})

		it('executes createWGSLHadamard across widths 2, 4, 8, 16, 64, 256 (normalized and raw, default and subgroups)', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			for (const [workgroup, width, normalized] of [
				[64, 2, true],
				[64, 4, true],
				[64, 8, true],
				[64, 16, false],
				[64, 64, true],
				[256, 256, true],
			] as const) {
				const had = createWGSLHadamard({ workgroup, width, normalized })
				const prog = createWGSLProgram({
					name: `hadamardParity_${workgroup}_${width}_${normalized ? 'norm' : 'raw'}`,
					entry: {
						name: 'main',
						size: [workgroup, 1, 1],
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet x = f32(((l * 11u + 3u) & 31u)) * 0.25 - 2.0;',
							`\tlet y = ${had.name}(invocation, dispatch, x);`,
							`\tlet back = ${had.name}(invocation, dispatch, y);`,
							'\tout[l] = bitcast<u32>(y);',
							`\tout[${workgroup}u + l] = bitcast<u32>(back);`,
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [had],
				})
				const baseRes = await evaluateDawnProgram(page, {
					program: prog,
					options: { extensions: { subgroups: false } },
					buffers: [{ size: workgroup * 2 * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: workgroup * 2 * 4 } },
					batches: [
						{
							steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: workgroup * 2 }],
						},
					],
				})
				const sgRes = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: true } },
						buffers: [{ size: workgroup * 2 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: workgroup * 2 * 4 } },
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 0, offset: 0, count: workgroup * 2 }],
							},
						],
					},
					['subgroups'],
				)
				expect(baseRes.failure).toBeUndefined()
				expect(sgRes.failure).toBeUndefined()
				const bOut = requireValue(baseRes.batches[0]?.reads[0])
				const sOut = requireValue(sgRes.batches[0]?.reads[0])
				expect(sOut).toStrictEqual(bOut)
				const bf = computeWGSLFloats(bOut)
				const inputs = Array.from({ length: workgroup }, (_, l) =>
					Math.fround(((l * 11 + 3) & 31) * 0.25 - 2),
				)
				const expected = Array.from({ length: workgroup / width }, (_, part) =>
					computeWGSLHadamard(inputs.slice(part * width, (part + 1) * width), normalized),
				).flat()
				for (let l = 0; l < workgroup; l += 1) {
					expect(Math.abs((bf[l] ?? 0) - (expected[l] ?? 0))).toBeLessThan(1e-5)
					const roundtrip = normalized ? (inputs[l] ?? 0) : (inputs[l] ?? 0) * width
					expect(Math.abs((bf[workgroup + l] ?? 0) - roundtrip)).toBeLessThan(1e-4)
				}
			}
		})

		it('executes createWGSLFourier across widths 2..256 (forward/inverse, unitary/raw) with 0-ULP subgroup parity', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			for (const [workgroup, width, normalized] of [
				[64, 2, true],
				[64, 4, true],
				[64, 8, false],
				[64, 16, true],
				[64, 64, false],
				[128, 32, true],
				[128, 128, false],
				[256, 128, true],
				[256, 256, true],
			] as const) {
				const fwd = createWGSLFourier({ workgroup, width, inverse: false, normalized })
				const inv = createWGSLFourier({ workgroup, width, inverse: true, normalized })
				const prog = createWGSLProgram({
					name: `fourierParity_${workgroup}_${width}_${normalized ? 'unit' : 'raw'}`,
					entry: {
						name: 'main',
						size: [workgroup, 1, 1],
						source: [
							'\tlet l = invocation.local_invocation_index;',
							'\tlet inp = vec2f(f32(((l * 7u + 3u) & 15u)) * 0.25 - 1.5, f32(((l * 5u + 1u) & 7u)) * 0.125 - 0.5);',
							`\tlet freq = ${fwd.name}(invocation, dispatch, inp);`,
							`\tlet back = ${inv.name}(invocation, dispatch, freq);`,
							'\tout[l * 2u] = bitcast<u32>(freq.x);',
							'\tout[l * 2u + 1u] = bitcast<u32>(freq.y);',
							`\tout[${workgroup * 2}u + l * 2u] = bitcast<u32>(back.x);`,
							`\tout[${workgroup * 2}u + l * 2u + 1u] = bitcast<u32>(back.y);`,
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [fwd, inv],
				})
				const baseRes = await evaluateDawnProgram(page, {
					program: prog,
					options: { extensions: { subgroups: false } },
					buffers: [{ size: workgroup * 4 * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: workgroup * 4 * 4 } },
					batches: [
						{
							steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: workgroup * 4 }],
						},
					],
				})
				const sgRes = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: true } },
						buffers: [{ size: workgroup * 4 * 4, words: [] }],
						slots: { out: { buffer: 0, offset: 0, size: workgroup * 4 * 4 } },
						batches: [
							{
								steps: [{ values: { count: workgroup }, grid: [1, 1, 1] }],
								reads: [{ buffer: 0, offset: 0, count: workgroup * 4 }],
							},
						],
					},
					['subgroups'],
				)
				expect(baseRes.failure).toBeUndefined()
				expect(sgRes.failure).toBeUndefined()
				const bWords = requireValue(baseRes.batches[0]?.reads[0])
				const sWords = requireValue(sgRes.batches[0]?.reads[0])
				expect(sWords).toStrictEqual(bWords)
				const bf = computeWGSLFloats(bWords)
				const inputs = Array.from({ length: workgroup }, (_, l) => {
					const re = Math.fround(Math.fround(Math.fround((l * 7 + 3) & 15) * 0.25) - 1.5)
					const im = Math.fround(Math.fround(Math.fround((l * 5 + 1) & 7) * 0.125) - 0.5)
					return [re, im] as const
				})
				const expected = Array.from({ length: workgroup / width }, (_, part) =>
					computeWGSLFourier(inputs.slice(part * width, (part + 1) * width), false, normalized),
				)
				const expectedFwd = expected.flat()
				const expectedInv = expected
					.map((partSpectrum) => computeWGSLFourier(partSpectrum, true, normalized))
					.flat()
				for (let l = 0; l < workgroup; l += 1) {
					const [expRe, expIm] = requireValue(expectedFwd[l])
					const [invRe, invIm] = requireValue(expectedInv[l])
					const [inpRe, inpIm] = requireValue(inputs[l])
					expect(Math.abs((bf[l * 2] ?? 0) - expRe)).toBeLessThan(1e-4)
					expect(Math.abs((bf[l * 2 + 1] ?? 0) - expIm)).toBeLessThan(1e-4)
					expect(Math.abs((bf[workgroup * 2 + l * 2] ?? 0) - invRe)).toBeLessThan(1e-4)
					expect(Math.abs((bf[workgroup * 2 + l * 2 + 1] ?? 0) - invIm)).toBeLessThan(1e-4)
					expect(Math.abs((bf[workgroup * 2 + l * 2] ?? 0) - inpRe)).toBeLessThan(1e-4)
					expect(Math.abs((bf[workgroup * 2 + l * 2 + 1] ?? 0) - inpIm)).toBeLessThan(1e-4)
				}
			}
		})

		it('executes WGSL_POLAR and createWGSLPolar on Dawn matching CPU orthogonalization', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'f32' } } as const
			const p8 = createWGSLPolar({ tile: 8, stages: 7 })
			const p16 = createWGSLPolar({ tile: 16, stages: 7 })

			const smallProg = createWGSLProgram({
				name: 'polarSmallEdge',
				entry: {
					name: 'main',
					size: [1, 1, 1],
					source: [
						'\tlet m2 = mat2x2f(vec2f(1.5, 0.2), vec2f(-0.3, 0.8));',
						'\tlet o2 = orthogonalizeMatrix2(m2, 7u);',
						'\tlet m3 = mat3x3f(vec3f(1e20, 0.0, 0.0), vec3f(0.0, 2e20, 0.0), vec3f(0.0, 0.0, -3e20));',
						'\tlet o3 = orthogonalizeMatrix3(m3, 7u);',
						'\tlet z4 = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));',
						'\tlet o4z = orthogonalizeMatrix4(z4, 7u);',
						'\tlet bad4 = mat4x4f(vec4f(1.0, bitcast<f32>(0x7f800000u | (shape.count & 0u)), 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));',
						'\tlet o4bad = orthogonalizeMatrix4(bad4, 7u);',
						'\tlet subVal = bitcast<f32>(0x000116c2u | (shape.count & 0u));',
						'\tlet sub2 = mat2x2f(vec2f(subVal, 0.0), vec2f(0.0, subVal));',
						'\tlet o2sub = orthogonalizeMatrix2(sub2, 7u);',
						'\tout[0u] = o2[0u].x; out[1u] = o2[0u].y; out[2u] = o2[1u].x; out[3u] = o2[1u].y;',
						'\tout[4u] = o3[0u].x; out[5u] = o3[1u].y; out[6u] = o3[2u].z;',
						'\tout[7u] = o4z[0u].x + o4z[3u].w;',
						'\tout[8u] = o4bad[0u].x;',
						'\tout[9u] = o2sub[0u].x; out[10u] = o2sub[0u].y;',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_POLAR],
			})
			const smallRes = await evaluateDawnProgram(page, {
				program: smallProg,
				buffers: [{ size: 16 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 16 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 1 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 11 }],
					},
				],
			})
			expect(smallRes.failure).toBeUndefined()
			const sf = computeWGSLFloats(requireValue(smallRes.batches[0]?.reads[0]))
			const cpuO2 = computeWGSLPolar([1.5, 0.2, -0.3, 0.8], 7)
			for (let i = 0; i < 4; i += 1) {
				expect(Math.abs((sf[i] ?? 0) - (cpuO2[i] ?? 0))).toBeLessThan(1e-5)
			}
			expect(Math.abs((sf[4] ?? 0) - 1)).toBeLessThan(1e-5)
			expect(Math.abs((sf[5] ?? 0) - 1)).toBeLessThan(1e-5)
			expect(Math.abs((sf[6] ?? 0) + 1)).toBeLessThan(1e-5)
			expect(sf[7]).toBe(0)
			expect(Number.isNaN(sf[8] ?? 0)).toBe(true)
			expect(Number.isFinite(sf[9] ?? Number.NaN)).toBe(true)
			expect(Math.abs(sf[9] ?? 1)).toBeLessThan(1e-37)
			expect(sf[10]).toBe(0)

			for (const [frag, tile] of [
				[p8, 8],
				[p16, 16],
			] as const) {
				const count = tile * tile
				const prog = createWGSLProgram({
					name: `polarTileDawn${tile}`,
					entry: {
						name: 'main',
						size: [count, 1, 1],
						source: [
							'\tlet l = invocation.local_invocation_index;',
							`\tlet col = l / ${tile}u;`,
							`\tlet row = l % ${tile}u;`,
							'\tlet base = select(0.0, 2.0, col == row);',
							`\tlet v = base + f32(((l * 13u + 5u) & 31u)) * 0.03125 - 0.5;`,
							`\tout[l] = ${frag.name}(invocation, dispatch, v);`,
						].join('\n'),
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [frag],
				})
				const res = await evaluateDawnProgram(page, {
					program: prog,
					buffers: [{ size: count * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: count * 4 } },
					batches: [
						{
							steps: [{ values: { count }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count }],
						},
					],
				})
				expect(res.failure).toBeUndefined()
				const gf = computeWGSLFloats(requireValue(res.batches[0]?.reads[0]))
				const inputs = Array.from({ length: count }, (_, l) => {
					const col = Math.floor(l / tile)
					const row = l % tile
					return Math.fround((col === row ? 2 : 0) + (((l * 13 + 5) & 31) * 0.03125 - 0.5))
				})
				const cpu = computeWGSLPolar(inputs, 7)
				for (let l = 0; l < count; l += 1) {
					expect(Math.abs((gf[l] ?? 0) - (cpu[l] ?? 0))).toBeLessThan(1e-5)
				}
				let resid2 = 0
				for (let r = 0; r < tile; r += 1) {
					for (let c = 0; c < tile; c += 1) {
						let dot = 0
						for (let k = 0; k < tile; k += 1) {
							dot += (gf[k * tile + r] ?? 0) * (gf[k * tile + c] ?? 0)
						}
						const d = dot - (r === c ? 1 : 0)
						resid2 += d * d
					}
				}
				expect(Math.sqrt(resid2)).toBeLessThan(2e-5)
			}
		})

		it('executes contractive decay monoid reduce and scan (1D + 2D subgroups) on Dawn matching computeWGSLDecay', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported || !adapter.languages.includes('subgroup_id'),
				'adapter lacks subgroups or subgroup_id',
			)
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const slots = { out: { access: 'read_write', element: 'u32' } } as const
			const red8 = createWGSLMonoidReduce({ workgroup: 64, width: 8, monoid: 'decay' })
			const scanDet = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'decay',
				exclusive: false,
				reverse: false,
				reordered: false,
			})
			const scanSg = createWGSLMonoidScan({
				workgroup: 64,
				monoid: 'decay',
				exclusive: true,
				reverse: true,
				reordered: true,
			})
			const prog = createWGSLProgram({
				name: 'decayMonoidDawn',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet dec = select(-f32(l & 7u) * 0.15 - 0.05, -140.0, l == 19u);',
						'\tlet sh = f32(((l * 5u + 2u) % 11u)) - 5.0;',
						'\tlet st = DecayState(dec, sh);',
						`\tlet r0 = ${red8.name}(invocation, dispatch, st);`,
						`\tlet s0 = ${scanDet.name}(invocation, dispatch, st);`,
						`\tlet s1 = ${scanSg.name}(invocation, dispatch, st);`,
						'\tout[l] = bitcast<u32>(r0.decay);',
						'\tout[64u + l] = bitcast<u32>(r0.shift);',
						'\tout[128u + l] = bitcast<u32>(s0.shift);',
						'\tout[192u + l] = bitcast<u32>(s1.shift);',
					].join('\n'),
				},
				slots,
				uniform: { name: 'shape', struct: shape },
				uses: [red8, scanDet, scanSg],
			})
			const baseRes = await evaluateDawnProgram(page, {
				program: prog,
				options: { extensions: { subgroups: false } },
				buffers: [{ size: 256 * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: 256 * 4 } },
				batches: [
					{
						steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: 256 }],
					},
				],
			})
			const sgRes = await evaluateDawnProgram(
				page,
				{
					program: prog,
					options: { extensions: { subgroups: true }, languages: ['subgroup_id'] },
					buffers: [{ size: 256 * 4, words: [] }],
					slots: { out: { buffer: 0, offset: 0, size: 256 * 4 } },
					batches: [
						{
							steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 0, offset: 0, count: 256 }],
						},
					],
				},
				['subgroups'],
			)
			expect(baseRes.failure).toBeUndefined()
			expect(sgRes.failure).toBeUndefined()
			const bWords = requireValue(baseRes.batches[0]?.reads[0])
			const sWords = requireValue(sgRes.batches[0]?.reads[0])
			expect(sWords.slice(0, 128)).toStrictEqual(bWords.slice(0, 128))
			const bf = computeWGSLFloats(bWords)
			const sf = computeWGSLFloats(sWords)
			for (let part = 0; part < 8; part += 1) {
				let partAcc = { decay: 0, shift: 0 }
				for (let lane = part * 8; lane < (part + 1) * 8; lane += 1) {
					const d = lane === 19 ? -140 : Math.fround(-Math.fround((lane & 7) * 0.15) - 0.05)
					const s = Math.fround(((lane * 5 + 2) % 11) - 5)
					partAcc = computeWGSLDecay(partAcc, { decay: d, shift: s })
				}
				for (let lane = part * 8; lane < (part + 1) * 8; lane += 1) {
					expect(Math.abs((bf[lane] ?? 0) - partAcc.decay)).toBeLessThan(1e-4)
					expect(Math.abs((sf[lane] ?? 0) - partAcc.decay)).toBeLessThan(1e-4)
					expect(Math.abs((bf[64 + lane] ?? 0) - partAcc.shift)).toBeLessThan(1e-4)
					expect(Math.abs((sf[64 + lane] ?? 0) - partAcc.shift)).toBeLessThan(1e-4)
				}
			}
			let fwd = { decay: 0, shift: 0 }
			let rev = { decay: 0, shift: 0 }
			for (let step = 0; step < 64; step += 1) {
				const d = step === 19 ? -140 : Math.fround(-Math.fround((step & 7) * 0.15) - 0.05)
				const s = Math.fround(((step * 5 + 2) % 11) - 5)
				fwd = computeWGSLDecay(fwd, { decay: d, shift: s })
				expect(Math.abs((bf[128 + step] ?? 0) - fwd.shift)).toBeLessThan(1e-4)
				const rl = 63 - step
				const rd = rl === 19 ? -140 : Math.fround(-Math.fround((rl & 7) * 0.15) - 0.05)
				const rs = Math.fround(((rl * 5 + 2) % 11) - 5)
				expect(Math.abs((bf[192 + rl] ?? 0) - rev.shift)).toBeLessThan(1e-4)
				expect(Math.abs((sf[192 + rl] ?? 0) - rev.shift)).toBeLessThan(1e-4)
				rev = computeWGSLDecay(rev, { decay: rd, shift: rs })
			}
		})

		it.for([false, true] as const)(
			'executes WGSL_BYTES unaligned bridge and unsigned/signed unpack across 65K sweep (packed4x8=%s)',
			async (packed4x8, { skip }) => {
				const { page, adapter } = await DAWN_SUITE.host
				skip(
					packed4x8 && !adapter.languages.includes('packed_4x8_integer_dot_product'),
					'adapter lacks packed_4x8_integer_dot_product',
				)
				const shape = createWGSLStruct('Shape', { last: 'u32' })
				const endWords = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0x0102_0304] as const
				const prog = createWGSLProgram({
					name: 'w3aBytesDawn',
					entry: {
						name: 'main',
						size: [64, 1, 1],
						source: [
							'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
							'\tlet low = (idx * 0x9e3779b1u) ^ 0x13579bdfu;',
							'\tlet high = (idx * 0x85ebca77u) ^ 0xffffffffu;',
							'\tlet off = idx & 3u;',
							'\tlet bridged = readUnalignedWord(low, high, off);',
							'\tlet uq = unpackUnsignedBytes(bridged);',
							'\tlet sq = unpackSignedBytes(bridged);',
							'\tlet endIdx = min(idx & 3u, shape.last);',
							'\tlet endWord = readUnalignedWord(tail[endIdx], tail[min(endIdx + 1u, shape.last)], 0u);',
							'\tout[idx * 4u] = bridged;',
							'\tout[idx * 4u + 1u] = uq.x | (uq.y << 8u) | (uq.z << 16u) | (uq.w << 24u);',
							'\tout[idx * 4u + 2u] = packSignedBytes(sq);',
							'\tout[idx * 4u + 3u] = select(endWord, 1u, readUnalignedWord(low, 0xffffffffu, 0u) != low);',
						].join('\n'),
					},
					slots: {
						tail: { access: 'read', element: 'u32' },
						out: { access: 'read_write', element: 'u32' },
					},
					uniform: { name: 'shape', struct: shape },
					uses: [WGSL_BYTES],
				})
				const outCount = 65_536 * 4
				const runRes = await evaluateDawnProgram(page, {
					program: prog,
					options: { languages: packed4x8 ? ['packed_4x8_integer_dot_product'] : [] },
					buffers: [
						{ size: endWords.length * 4, words: [...endWords] },
						{ size: outCount * 4, words: [] },
					],
					slots: {
						tail: { buffer: 0, offset: 0, size: endWords.length * 4 },
						out: { buffer: 1, offset: 0, size: outCount * 4 },
					},
					batches: [
						{
							steps: [{ values: { last: 3 }, grid: [1024, 1, 1] }],
							reads: [{ buffer: 1, offset: 0, count: outCount }],
						},
					],
				})
				expect(runRes.failure).toBeUndefined()
				const bWords = requireValue(runRes.batches[0]?.reads[0])
				const mismatch = new Uint32Array(1)
				for (let idx = 0; idx < 65_536; idx += 1) {
					const low = (Math.imul(idx, 0x9e37_79b1) ^ 0x1357_9bdf) >>> 0
					const high = (Math.imul(idx, 0x85eb_ca77) ^ 0xffff_ffff) >>> 0
					const expBridged = readWGSLUnalignedWord(low, high, idx & 3)
					const expUnsigned = unpackWGSLUnsignedBytes(expBridged)
					const expUWord =
						((expUnsigned[0] ?? 0) |
							((expUnsigned[1] ?? 0) << 8) |
							((expUnsigned[2] ?? 0) << 16) |
							((expUnsigned[3] ?? 0) << 24)) >>>
						0
					const expSigned = unpackWGSLSignedBytes(expBridged)
					const expSWord =
						(((expSigned[0] ?? 0) & 0xff) |
							(((expSigned[1] ?? 0) & 0xff) << 8) |
							(((expSigned[2] ?? 0) & 0xff) << 16) |
							(((expSigned[3] ?? 0) & 0xff) << 24)) >>>
						0
					const expEndWord = endWords[idx & 3] ?? 0
					mismatch[0] =
						(mismatch[0] ?? 0) |
						((bWords[idx * 4] ?? 0) ^ expBridged) |
						((bWords[idx * 4 + 1] ?? 0) ^ expUWord) |
						((bWords[idx * 4 + 2] ?? 0) ^ expSWord) |
						((bWords[idx * 4 + 3] ?? 0) ^ expEndWord)
				}
				expect(mismatch[0]).toBe(0)
			},
		)

		it('executes WGSL_QUANTIZED over 65K sweep matching TS twins and text-equivalent inline WGSL', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const prog = createWGSLProgram({
				name: 'w3aQuantizedDawn',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = dispatch.workgroup_id.x * 64u + invocation.local_invocation_index;',
						'\tlet w0 = (idx * 0x9e3779b1u) ^ 0x13579bdfu;',
						'\tlet w1 = (idx * 0x85ebca77u) ^ 0x2468ace0u;',
						'\tlet w2 = (idx * 0xc2b2ae3du) ^ 0xdeadbeefu;',
						'\tlet part = idx & 7u;',
						'\tlet q4 = unpackQ4KScale(vec3u(w0, w1, w2), part);',
						'\tvar refQ4: vec2u;',
						'\tif (part < 4u) {',
						'\t\tlet s = part * 8u;',
						'\t\trefQ4 = vec2u((w0 >> s) & 63u, (w1 >> s) & 63u);',
						'\t} else {',
						'\t\tlet s = (part - 4u) * 8u;',
						'\t\tlet pr = (w2 >> s) & 0xffu;',
						'\t\trefQ4 = vec2u((pr & 0xfu) | (((w0 >> (s + 6u)) & 3u) << 4u), (pr >> 4u) | (((w1 >> (s + 6u)) & 3u) << 4u));',
						'\t}',
						'\tlet b0 = w0 & 0xffu;',
						'\tlet b1 = (w0 >> 8u) & 0xffu;',
						'\tlet bh = w1 & 0xffu;',
						'\tlet q6 = unpackQ6KQuad(b0, b1, bh);',
						'\tlet rq0 = i32((b0 & 0xfu) | ((bh & 3u) << 4u)) - 32;',
						'\tlet rq1 = i32((b1 & 0xfu) | (((bh >> 2u) & 3u) << 4u)) - 32;',
						'\tlet rq2 = i32((b0 >> 4u) | (((bh >> 4u) & 3u) << 4u)) - 32;',
						'\tlet rq3 = i32((b1 >> 4u) | (((bh >> 6u) & 3u) << 4u)) - 32;',
						'\tlet lane = idx & 31u;',
						'\tlet q5 = unpackQ5Code(b0, w2, lane);',
						'\tlet refQ5 = select((b0 >> 4u) | ((w2 >> (lane - 4u)) & 0x10u), (b0 & 0xfu) | (((w2 >> lane) << 4u) & 0x10u), lane < 16u);',
						'\tlet diff = select(0u, 1u, any(q4 != refQ4) || any(q6 != vec4i(rq0, rq1, rq2, rq3)) || q5 != refQ5);',
						'\tout[idx * 4u] = q4.x | (q4.y << 8u) | (q5 << 16u);',
						'\tout[idx * 4u + 1u] = u32(q6.x + 32) | (u32(q6.y + 32) << 8u) | (u32(q6.z + 32) << 16u) | (u32(q6.w + 32) << 24u);',
						'\tout[idx * 4u + 2u] = diff;',
						'\tout[idx * 4u + 3u] = 0u;',
					].join('\n'),
				},
				slots: { out: { access: 'read_write', element: 'u32' } },
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_QUANTIZED],
			})
			const outCount = 65_536 * 4
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [{ size: outCount * 4, words: [] }],
				slots: { out: { buffer: 0, offset: 0, size: outCount * 4 } },
				batches: [
					{
						steps: [{ values: { count: 65_536 }, grid: [1024, 1, 1] }],
						reads: [{ buffer: 0, offset: 0, count: outCount }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const mismatch = new Uint32Array(1)
			for (let idx = 0; idx < 65_536; idx += 1) {
				const w0 = (Math.imul(idx, 0x9e37_79b1) ^ 0x1357_9bdf) >>> 0
				const w1 = (Math.imul(idx, 0x85eb_ca77) ^ 0x2468_ace0) >>> 0
				const w2 = (Math.imul(idx, 0xc2b2_ae3d) ^ 0xdead_beef) >>> 0
				const q4 = unpackWGSLQ4KScale([w0, w1, w2], idx & 7)
				const q5 = unpackWGSLQ5Code(w0 & 0xff, w2, idx & 31)
				const q6 = unpackWGSLQ6KQuad(w0 & 0xff, (w0 >>> 8) & 0xff, w1 & 0xff)
				const p0 = ((q4[0] ?? 0) | ((q4[1] ?? 0) << 8) | (q5 << 16)) >>> 0
				const p1 =
					(((q6[0] ?? 0) + 32) |
						(((q6[1] ?? 0) + 32) << 8) |
						(((q6[2] ?? 0) + 32) << 16) |
						(((q6[3] ?? 0) + 32) << 24)) >>>
					0
				mismatch[0] =
					(mismatch[0] ?? 0) |
					((words[idx * 4] ?? 0) ^ p0) |
					((words[idx * 4 + 1] ?? 0) ^ p1) |
					(words[idx * 4 + 2] ?? 0)
			}
			expect(mismatch[0]).toBe(0)
		})

		it('executes finishOnlineExp, mergeOnlineExp, and WGSL_NORMALIZATION matching text-equivalent inline WGSL and <= 2 ULP oracle', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			// [prevMaxBits, prevSumBits, newPeakBits, newSumBits, sqBits, cntBits, epsBits, gradBits, valBits, projBits]
			const cases = [
				// Normal + prevSum=0 + equal peaks + -3.4028234663852886e38 + Inf + NaN (positive-domain normalization inputs)
				[-2.0, 0.0, 1.5, 2.25, 12.5, 64.0, 1e-6, 0.75, -0.5, 0.25],
				[3.0, 1.5, 3.0, 2.5, 1e-20, 8.0, 1e-12, -1.25, 0.25, -0.5],
				[-3.4028234663852886e38, 0.0, 0.0, 1.0, 1e20, 1024.0, 1e-5, 2.0, 1.5, 0.125],
				[Number.POSITIVE_INFINITY, 1.0, 2.0, 1.0, 4.0, 4.0, 0.0, 1.0, 0.5, 0.25],
				[
					Number.NEGATIVE_INFINITY,
					0.0,
					Number.NEGATIVE_INFINITY,
					0.0,
					0.0,
					1.0,
					1e-12,
					0.0,
					0.0,
					0.0,
				],
				[Number.NaN, 1.0, 1.0, 1.0, 1e-38, 1.0, 1e-6, 1.0, 0.5, 0.25],
			] as const
			const inWords = Array.from(new Uint32Array(new Float32Array(cases.flat()).buffer))
			const outCount = cases.length * 6
			const prog = createWGSLProgram({
				name: 'w3aMathNormDawn',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = invocation.local_invocation_index;',
						'\tif (idx >= shape.count) { return; }',
						'\tlet b = idx * 10u;',
						'\tlet pMax = bitcast<f32>(inputs[b]);',
						'\tlet pSum = bitcast<f32>(inputs[b + 1u]);',
						'\tlet nPeak = bitcast<f32>(inputs[b + 2u]);',
						'\tlet nSum = bitcast<f32>(inputs[b + 3u]);',
						'\tlet merged = mergeOnlineExp(OnlineExp(pMax, pSum), OnlineExp(nPeak, nSum));',
						'\tvar refMax = nPeak;',
						'\tvar refSum = nSum;',
						'\tif (pSum > 0.0) {',
						'\t\tif (nSum <= 0.0) {',
						'\t\t\trefMax = pMax; refSum = pSum;',
						'\t\t} else if (pMax > nPeak) {',
						'\t\t\trefMax = pMax; refSum = pSum + nSum * exp(nPeak - pMax);',
						'\t\t} else {',
						'\t\t\trefMax = nPeak; refSum = nSum + pSum * exp(pMax - nPeak);',
						'\t\t}',
						'\t}',
						'\tlet fin = finishOnlineExp(merged);',
						'\tlet refFin = refMax + log(refSum);',
						'\tlet sq = bitcast<f32>(inputs[b + 4u]);',
						'\tlet cnt = bitcast<f32>(inputs[b + 5u]);',
						'\tlet eps = bitcast<f32>(inputs[b + 6u]);',
						'\tlet grad = bitcast<f32>(inputs[b + 7u]);',
						'\tlet val = bitcast<f32>(inputs[b + 8u]);',
						'\tlet proj = bitcast<f32>(inputs[b + 9u]);',
						'\tlet sc = computeNormalizationScale(sq, cnt, eps);',
						'\tlet refSc = inverseSqrt(sq / cnt + eps);',
						'\tlet gr = computeNormalizationGradient(grad, val, sc, proj);',
						'\tlet refGr = refSc * (grad - val * proj);',
						'\tout[idx * 6u] = bitcast<u32>(fin);',
						'\tout[idx * 6u + 1u] = bitcast<u32>(refFin);',
						'\tout[idx * 6u + 2u] = bitcast<u32>(merged.mass);',
						'\tout[idx * 6u + 3u] = bitcast<u32>(refSum);',
						'\tout[idx * 6u + 4u] = bitcast<u32>(sc);',
						'\tout[idx * 6u + 5u] = select(1u, 0u, bitcast<u32>(sc) == bitcast<u32>(refSc) && bitcast<u32>(gr) == bitcast<u32>(refGr));',
					].join('\n'),
				},
				slots: {
					inputs: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_MATH, WGSL_NORMALIZATION],
			})
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: inWords.length * 4, words: inWords },
					{ size: outCount * 4, words: [] },
				],
				slots: {
					inputs: { buffer: 0, offset: 0, size: inWords.length * 4 },
					out: { buffer: 1, offset: 0, size: outCount * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: cases.length }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: outCount }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			const words = requireValue(res.batches[0]?.reads[0])
			const floats = computeWGSLFloats(words)
			for (let rowIdx = 0; rowIdx < cases.length; rowIdx += 1) {
				const row = requireValue(cases[rowIdx])
				const finBits = words[rowIdx * 6] ?? 0
				const refFinBits = words[rowIdx * 6 + 1] ?? 0
				const massBits = words[rowIdx * 6 + 2] ?? 0
				const refSumBits = words[rowIdx * 6 + 3] ?? 0
				const scBits = words[rowIdx * 6 + 4] ?? 0
				const normMismatch = words[rowIdx * 6 + 5] ?? 1
				const finVal = floats[rowIdx * 6] ?? Number.NaN
				const refFinVal = floats[rowIdx * 6 + 1] ?? Number.NaN
				expect(Number.isNaN(finVal) ? Number.isNaN(refFinVal) : finBits === refFinBits).toBe(true)
				const massVal = floats[rowIdx * 6 + 2] ?? Number.NaN
				const refSumVal = floats[rowIdx * 6 + 3] ?? Number.NaN
				expect(Number.isNaN(massVal) ? Number.isNaN(refSumVal) : massBits === refSumBits).toBe(true)

				const oracle = computeWGSLNormalizationScale(row[4], row[5], row[6])
				const oracleBits = new Uint32Array(Float32Array.of(oracle).buffer)[0] ?? 0
				expect(Math.abs(scBits - oracleBits)).toBeLessThanOrEqual(2)
				expect(normMismatch).toBe(0)
			}
		})

		it('executes createWGSLButterfly matching infer reduceD and reduceD2 bit-for-bit across all lanes caps', async () => {
			const { page, adapter } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { lanes: 'u32', step: 'u32' })
			const bF32 = createWGSLButterfly({
				workgroup: 64,
				width: 16,
				operation: 'sum',
				element: 'f32',
			})
			const bVec2 = createWGSLButterfly({
				workgroup: 64,
				width: 16,
				operation: 'sum',
				element: 'vec2f',
			})
			const prog = createWGSLProgram({
				name: 'w3bButterflyInferParity',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet v1 = bitcast<f32>(in1[l]);',
						'\tlet v2 = vec2f(bitcast<f32>(in2[l * 2u]), bitcast<f32>(in2[l * 2u + 1u]));',
						'\tvar ref1 = v1;',
						'\tfor (var s = 1u; s < 16u; s = s << 1u) {',
						'\t\tif (shape.lanes >= s * 2u) {',
						'\t\t\trefSh1[l] = ref1;',
						'\t\t\tworkgroupBarrier();',
						'\t\t\tref1 = ref1 + refSh1[l ^ s];',
						'\t\t\tworkgroupBarrier();',
						'\t\t}',
						'\t}',
						'\tvar ref2 = v2;',
						'\tfor (var s = 1u; s < 16u; s = s << 1u) {',
						'\t\tif (shape.lanes >= s * 2u) {',
						'\t\t\trefSh2A[l] = ref2.x;',
						'\t\t\trefSh2B[l] = ref2.y;',
						'\t\t\tworkgroupBarrier();',
						'\t\t\tref2.x = ref2.x + refSh2A[l ^ s];',
						'\t\t\tref2.y = ref2.y + refSh2B[l ^ s];',
						'\t\t\tworkgroupBarrier();',
						'\t\t}',
						'\t}',
						'\tlet got1 = butterflySumF3264Width16(invocation, dispatch, v1, shape.lanes);',
						'\tlet got2 = butterflySumVEC2F64Width16(invocation, dispatch, v2, shape.lanes);',
						'\tlet base = (shape.step * 64u + l) * 6u;',
						'\tout[base] = bitcast<u32>(got1);',
						'\tout[base + 1u] = bitcast<u32>(ref1);',
						'\tout[base + 2u] = bitcast<u32>(got2.x);',
						'\tout[base + 3u] = bitcast<u32>(ref2.x);',
						'\tout[base + 4u] = bitcast<u32>(got2.y);',
						'\tout[base + 5u] = bitcast<u32>(ref2.y);',
					].join('\n'),
				},
				slots: {
					in1: { access: 'read', element: 'u32' },
					in2: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [
					bF32,
					bVec2,
					createWGSLFragment({
						name: 'inferRefShared',
						source: [
							'var<workgroup> refSh1: array<f32, 64>;',
							'var<workgroup> refSh2A: array<f32, 64>;',
							'var<workgroup> refSh2B: array<f32, 64>;',
						].join('\n'),
					}),
				],
			})
			const in1Vals = Array.from({ length: 64 }, (_, i) =>
				i === 0
					? 1e10
					: i === 1
						? -1e10
						: i === 2
							? 0.25
							: i === 3
								? -0.0
								: i < 16
									? Math.fround((i - 7) * 0.125)
									: i === 16
										? Number.POSITIVE_INFINITY
										: i === 17
											? Number.NEGATIVE_INFINITY
											: i === 32
												? Number.NaN
												: i < 48
													? Math.fround(1e-40 * (i + 1))
													: Math.fround((i - 50) * 0.0625),
			)
			const in2Vals = Array.from({ length: 128 }, (_, i) =>
				Math.fround(((i % 13) - 6) * 0.125 + (i === 4 ? 1e9 : i === 6 ? -1e9 : 0)),
			)
			const in1Words = computeWGSLWords(in1Vals)
			const in2Words = computeWGSLWords(in2Vals)
			const lanesList = [0, 1, 2, 3, 5, 6, 7, 8, 15, 16, 17, 64, 0xffff_ffff] as const
			const outCount = lanesList.length * 64 * 6
			const modeList = adapter.subgroups.supported ? ([false, true] as const) : ([false] as const)
			for (const useSubgroups of modeList) {
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: useSubgroups } },
						buffers: [
							{ size: in1Words.length * 4, words: in1Words },
							{ size: in2Words.length * 4, words: in2Words },
							{ size: outCount * 4, words: [] },
						],
						slots: {
							in1: { buffer: 0, offset: 0, size: in1Words.length * 4 },
							in2: { buffer: 1, offset: 0, size: in2Words.length * 4 },
							out: { buffer: 2, offset: 0, size: outCount * 4 },
						},
						batches: [
							{
								steps: lanesList.map((lanes, step) => ({
									values: { lanes, step },
									grid: [1, 1, 1],
								})),
								reads: [{ buffer: 2, offset: 0, count: outCount }],
							},
						],
					},
					useSubgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				const words = requireValue(res.batches[0]?.reads[0])
				const floats = computeWGSLFloats(words)
				for (let stepIdx = 0; stepIdx < lanesList.length; stepIdx += 1) {
					const cap = Math.min(lanesList[stepIdx] ?? 0, 16)
					const host1 = in1Vals.slice()
					for (let s = 1; s < 16; s <<= 1) {
						const prev = host1.slice()
						for (let l = 0; l < 64; l += 1) {
							host1[l] =
								cap >= s * 2 ? Math.fround((prev[l] ?? 0) + (prev[l ^ s] ?? 0)) : (prev[l] ?? 0)
						}
					}
					for (let l = 0; l < 64; l += 1) {
						const base = (stepIdx * 64 + l) * 6
						const g1Bits = words[base] ?? 0
						const r1Bits = words[base + 1] ?? 0
						const g1Val = floats[base] ?? Number.NaN
						const r1Val = floats[base + 1] ?? Number.NaN
						expect(Number.isNaN(g1Val) ? Number.isNaN(r1Val) : g1Bits === r1Bits).toBe(true)
						const h1 = host1[l] ?? Number.NaN
						expect(
							Number.isFinite(h1)
								? l < 16 || l >= 48
									? g1Val === h1
									: true
								: Number.isNaN(h1) === Number.isNaN(g1Val),
						).toBe(true)
						expect(words[base + 2]).toBe(words[base + 3])
						expect(words[base + 4]).toBe(words[base + 5])
					}
				}
			}
		})

		it('proves 0-ULP parity between default and subgroups butterfly across elements, operations, and hybrid split widths', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { lanes: 'u32' })
			const bF32Ops = (['sum', 'mul', 'max', 'min'] as const).map((op) =>
				createWGSLButterfly({ workgroup: 64, width: 64, operation: op, element: 'f32' }),
			)
			const bU32Ops = (['sum', 'mul', 'max', 'min', 'and', 'or', 'xor'] as const).map((op) =>
				createWGSLButterfly({ workgroup: 64, width: 16, operation: op, element: 'u32' }),
			)
			const bI32Ops = (['sum', 'mul', 'max', 'min', 'and', 'or', 'xor'] as const).map((op) =>
				createWGSLButterfly({ workgroup: 64, width: 16, operation: op, element: 'i32' }),
			)
			const bVec2Ops = (['sum', 'mul', 'max', 'min'] as const).map((op) =>
				createWGSLButterfly({ workgroup: 64, width: 32, operation: op, element: 'vec2f' }),
			)
			const bVec4Ops = (['sum', 'max', 'min'] as const).map((op) =>
				createWGSLButterfly({ workgroup: 64, width: 8, operation: op, element: 'vec4f' }),
			)
			const bWidth4 = createWGSLButterfly({
				workgroup: 64,
				width: 4,
				operation: 'sum',
				element: 'f32',
			})
			const bVec4Mul = createWGSLButterfly({
				workgroup: 64,
				width: 4,
				operation: 'mul',
				element: 'vec4f',
			})
			const readSubgroupSize = createWGSLFragment({
				name: 'readSubgroupSize',
				source: 'fn readSubgroupSize(dispatch: Dispatch) -> u32 {\n\treturn 0u;\n}',
				variants: [
					{
						extensions: ['subgroups'],
						linear: true,
						source:
							'fn readSubgroupSize(dispatch: Dispatch) -> u32 {\n\treturn dispatch.subgroup_size;\n}',
					},
				],
			})
			const prog64 = createWGSLProgram({
				name: 'w3bButterflyParity64',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet f = bitcast<f32>(fin[l]);',
						'\tlet u = uin[l];',
						'\tlet iv = bitcast<i32>(uin[l]);',
						'\tlet v2 = vec2f(f, bitcast<f32>(fin[(l + 17u) & 63u]));',
						'\tlet v4 = vec4f(v2.x, v2.y, bitcast<f32>(fin[(l + 31u) & 63u]), 1.0);',
						'\tvar h = 0u;',
						'\th = h ^ bitcast<u32>(butterflySumF3264(invocation, dispatch, f, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMulF3264(invocation, dispatch, 1.0 + f * 0.015625, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMaxF3264(invocation, dispatch, f, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMinF3264(invocation, dispatch, f, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflySumF3264Width4(invocation, dispatch, f, shape.lanes));',
						'\th = h ^ butterflySumU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ butterflyMulU3264Width16(invocation, dispatch, u | 1u, shape.lanes);',
						'\th = h ^ butterflyMaxU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ butterflyMinU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ butterflyAndU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ butterflyOrU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ butterflyXorU3264Width16(invocation, dispatch, u, shape.lanes);',
						'\th = h ^ bitcast<u32>(butterflySumI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMulI3264Width16(invocation, dispatch, iv | 1i, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMaxI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyMinI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyAndI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyOrI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\th = h ^ bitcast<u32>(butterflyXorI3264Width16(invocation, dispatch, iv, shape.lanes));',
						'\tlet r2a = butterflySumVEC2F64Width32(invocation, dispatch, v2, shape.lanes);',
						'\tlet r2b = butterflyMulVEC2F64Width32(invocation, dispatch, vec2f(1.0) + v2 * 0.015625, shape.lanes);',
						'\tlet r2c = butterflyMaxVEC2F64Width32(invocation, dispatch, v2, shape.lanes);',
						'\tlet r2d = butterflyMinVEC2F64Width32(invocation, dispatch, v2, shape.lanes);',
						'\th = h ^ bitcast<u32>(r2a.x) ^ bitcast<u32>(r2a.y) ^ bitcast<u32>(r2b.x) ^ bitcast<u32>(r2b.y) ^ bitcast<u32>(r2c.x) ^ bitcast<u32>(r2c.y) ^ bitcast<u32>(r2d.x) ^ bitcast<u32>(r2d.y);',
						'\tlet r4a = butterflySumVEC4F64Width8(invocation, dispatch, v4, shape.lanes);',
						'\tlet r4b = butterflyMulVEC4F64Width4(invocation, dispatch, vec4f(1.0) + v4 * 0.015625, shape.lanes);',
						'\tlet r4c = butterflyMaxVEC4F64Width8(invocation, dispatch, v4, shape.lanes);',
						'\tlet r4d = butterflyMinVEC4F64Width8(invocation, dispatch, v4, shape.lanes);',
						'\tout[l] = h ^ bitcast<u32>(r4a.x) ^ bitcast<u32>(r4a.w) ^ bitcast<u32>(r4b.y) ^ bitcast<u32>(r4c.z) ^ bitcast<u32>(r4d.w);',
						'\tif (l == 0u) { out[64u] = readSubgroupSize(dispatch); }',
					].join('\n'),
				},
				slots: {
					fin: { access: 'read', element: 'u32' },
					uin: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [
					readSubgroupSize,
					...bF32Ops,
					...bU32Ops,
					...bI32Ops,
					...bVec2Ops,
					...bVec4Ops,
					bWidth4,
					bVec4Mul,
				],
			})
			const fWords = computeWGSLWords(
				Array.from({ length: 64 }, (_, i) => Math.fround((((i * 7) % 19) - 9) * 0.25)),
			)
			const uWords = Array.from(
				{ length: 64 },
				(_, i) => (Math.imul(i + 1, 0x9e37_79b1) ^ 0x1357_9bdf) >>> 0,
			)
			const base64 = await evaluateDawnProgram(page, {
				program: prog64,
				options: { extensions: { subgroups: false } },
				buffers: [
					{ size: 256, words: fWords },
					{ size: 256, words: uWords },
					{ size: 260, words: [] },
				],
				slots: {
					fin: { buffer: 0, offset: 0, size: 256 },
					uin: { buffer: 1, offset: 0, size: 256 },
					out: { buffer: 2, offset: 0, size: 260 },
				},
				batches: [
					{
						steps: [{ values: { lanes: 64 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 2, offset: 0, count: 65 }],
					},
				],
			})
			const sg64 = await evaluateDawnProgram(
				page,
				{
					program: prog64,
					options: { extensions: { subgroups: true } },
					buffers: [
						{ size: 256, words: fWords },
						{ size: 256, words: uWords },
						{ size: 260, words: [] },
					],
					slots: {
						fin: { buffer: 0, offset: 0, size: 256 },
						uin: { buffer: 1, offset: 0, size: 256 },
						out: { buffer: 2, offset: 0, size: 260 },
					},
					batches: [
						{
							steps: [{ values: { lanes: 64 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 2, offset: 0, count: 65 }],
						},
					],
				},
				['subgroups'],
			)
			expect(base64.failure).toBeUndefined()
			expect(sg64.failure).toBeUndefined()
			const baseReads = requireValue(base64.batches[0]?.reads[0])
			const sgReads = requireValue(sg64.batches[0]?.reads[0])
			expect(sgReads[64]).toBeGreaterThanOrEqual(4)
			expect(sgReads.slice(0, 64)).toStrictEqual(baseReads.slice(0, 64))

			const b128 = createWGSLButterfly({
				workgroup: 256,
				width: 128,
				operation: 'sum',
				element: 'f32',
			})
			const prog256 = createWGSLProgram({
				name: 'w3bButterflyHybrid256',
				entry: {
					name: 'main',
					size: [256, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tout[l] = bitcast<u32>(butterflySumF32256Width128(invocation, dispatch, bitcast<f32>(fin[l]), shape.lanes));',
				},
				slots: {
					fin: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [b128],
			})
			const f256 = computeWGSLWords(
				Array.from({ length: 256 }, (_, i) => Math.fround(((i % 23) - 11) * 0.5)),
			)
			const base256 = await evaluateDawnProgram(page, {
				program: prog256,
				options: { extensions: { subgroups: false } },
				buffers: [
					{ size: 1024, words: f256 },
					{ size: 1024, words: [] },
				],
				slots: {
					fin: { buffer: 0, offset: 0, size: 1024 },
					out: { buffer: 1, offset: 0, size: 1024 },
				},
				batches: [
					{
						steps: [{ values: { lanes: 128 }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: 256 }],
					},
				],
			})
			const sg256 = await evaluateDawnProgram(
				page,
				{
					program: prog256,
					options: { extensions: { subgroups: true } },
					buffers: [
						{ size: 1024, words: f256 },
						{ size: 1024, words: [] },
					],
					slots: {
						fin: { buffer: 0, offset: 0, size: 1024 },
						out: { buffer: 1, offset: 0, size: 1024 },
					},
					batches: [
						{
							steps: [{ values: { lanes: 128 }, grid: [1, 1, 1] }],
							reads: [{ buffer: 1, offset: 0, count: 256 }],
						},
					],
				},
				['subgroups'],
			)
			expect(sg256.batches[0]?.reads[0]).toStrictEqual(base256.batches[0]?.reads[0])
		})

		it('keeps every lane in each butterfly group bit-identical including +/-0 min and max', async () => {
			const { page, adapter } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { lanes: 'u32' })
			const bMin = createWGSLButterfly({
				workgroup: 64,
				width: 16,
				operation: 'min',
				element: 'f32',
			})
			const bMax = createWGSLButterfly({
				workgroup: 64,
				width: 16,
				operation: 'max',
				element: 'f32',
			})
			const prog = createWGSLProgram({
				name: 'w3bButterflySignedZero',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet l = invocation.local_invocation_index;',
						'\tlet v = bitcast<f32>(inputs[l]);',
						'\tout[l] = bitcast<u32>(butterflyMinF3264Width16(invocation, dispatch, v, shape.lanes));',
						'\tout[64u + l] = bitcast<u32>(butterflyMaxF3264Width16(invocation, dispatch, v, shape.lanes));',
					].join('\n'),
				},
				slots: {
					inputs: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [bMin, bMax],
			})
			const zeroSignBits = Array.from({ length: 64 }, (_, i) =>
				i < 32
					? i % 2 === 0
						? 0x0000_0000
						: 0x8000_0000
					: (computeWGSLWords([Math.fround((i % 7) - 3)])[0] ?? 0),
			)
			const modes = adapter.subgroups.supported ? ([false, true] as const) : ([false] as const)
			for (const useSubgroups of modes) {
				const res = await evaluateDawnProgram(
					page,
					{
						program: prog,
						options: { extensions: { subgroups: useSubgroups } },
						buffers: [
							{ size: 256, words: zeroSignBits },
							{ size: 512, words: [] },
						],
						slots: {
							inputs: { buffer: 0, offset: 0, size: 256 },
							out: { buffer: 1, offset: 0, size: 512 },
						},
						batches: [
							{
								steps: [{ values: { lanes: 16 }, grid: [1, 1, 1] }],
								reads: [{ buffer: 1, offset: 0, count: 128 }],
							},
						],
					},
					useSubgroups ? ['subgroups'] : [],
				)
				expect(res.failure).toBeUndefined()
				const out = requireValue(res.batches[0]?.reads[0])
				for (let group = 0; group < 4; group += 1) {
					const gMin = out[group * 16]
					const gMax = out[64 + group * 16]
					for (let offset = 1; offset < 16; offset += 1) {
						expect(out[group * 16 + offset]).toBe(gMin)
						expect(out[64 + group * 16 + offset]).toBe(gMax)
					}
				}
			}
		})

		it('compiles WGSL_COMPLEX_ALGEBRA standalone and matches infer RoPE arithmetic bit-identically', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { count: 'u32' })
			const prog = createWGSLProgram({
				name: 'w3bComplexRopeDawn',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet idx = invocation.local_invocation_index;',
						'\tif (idx >= shape.count) { return; }',
						'\tlet b = idx * 4u;',
						'\tlet first = bitcast<f32>(inputs[b]);',
						'\tlet second = bitcast<f32>(inputs[b + 1u]);',
						'\tlet cosine = bitcast<f32>(inputs[b + 2u]);',
						'\tlet sine = bitcast<f32>(inputs[b + 3u]);',
						'\tlet fwd = multiplyComplex(vec2f(first, second), vec2f(cosine, sine));',
						'\tlet inv = multiplyComplex(vec2f(first, second), conjugateComplex(vec2f(cosine, sine)));',
						'\tlet refFwdX = first * cosine - second * sine;',
						'\tlet refFwdY = second * cosine + first * sine;',
						'\tlet refInvX = first * cosine + second * sine;',
						'\tlet refInvY = second * cosine - first * sine;',
						'\tout[b] = select(1u, 0u, bitcast<u32>(fwd.x) == bitcast<u32>(refFwdX));',
						'\tout[b + 1u] = select(1u, 0u, bitcast<u32>(fwd.y) == bitcast<u32>(refFwdY));',
						'\tout[b + 2u] = select(1u, 0u, bitcast<u32>(inv.x) == bitcast<u32>(refInvX));',
						'\tout[b + 3u] = select(1u, 0u, bitcast<u32>(inv.y) == bitcast<u32>(refInvY));',
					].join('\n'),
				},
				slots: {
					inputs: { access: 'read', element: 'u32' },
					out: { access: 'read_write', element: 'u32' },
				},
				uniform: { name: 'shape', struct: shape },
				uses: [WGSL_COMPLEX_ALGEBRA],
			})
			expect(renderWGSLProgram(prog)).not.toContain('fn computeErf(')
			const ropeInputs = [
				[1.5, -2.25, 0.8, 0.6],
				[-0.5, 3.0, 0.0, 1.0],
				[0.0, -0.0, -1.0, 0.0],
				[1e-20, -1e-20, 0.70710677, -0.70710677],
				[42.5, 13.75, -0.5, 0.8660254],
			] as const
			const inWords = Array.from(new Uint32Array(new Float32Array(ropeInputs.flat()).buffer))
			const outCount = ropeInputs.length * 4
			const res = await evaluateDawnProgram(page, {
				program: prog,
				buffers: [
					{ size: inWords.length * 4, words: inWords },
					{ size: outCount * 4, words: [] },
				],
				slots: {
					inputs: { buffer: 0, offset: 0, size: inWords.length * 4 },
					out: { buffer: 1, offset: 0, size: outCount * 4 },
				},
				batches: [
					{
						steps: [{ values: { count: ropeInputs.length }, grid: [1, 1, 1] }],
						reads: [{ buffer: 1, offset: 0, count: outCount }],
					},
				],
			})
			expect(res.failure).toBeUndefined()
			expect(res.batches[0]?.reads[0]).toStrictEqual(Array.from({ length: outCount }, () => 0))
		})
	})
})
