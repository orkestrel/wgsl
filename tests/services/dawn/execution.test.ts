import type * as WGSLCore from '@src/core'
import { requireValue } from '@orkestrel/test'
import {
	createWGSLArgReduce,
	createWGSLBitonic,
	createWGSLBroadcast,
	createWGSLProgram,
	createWGSLReduce,
	createWGSLScan,
	createWGSLStruct,
	createWGSLTranspose,
	narrowWGSLBFloat,
	narrowWGSLHalf,
	packWGSLBytes,
	renderWGSLFragment,
	renderWGSLProgram,
	unpackWGSLBytes,
	WGSL_ARG_REDUCE_OPERATIONS,
	WGSL_BITONIC_ORDERS,
	WGSL_COMPENSATED,
	WGSL_HASH,
	WGSL_JOIN,
	WGSL_MATH,
	WGSL_REDUCE_OPERATIONS,
	WGSL_SCALARS,
	WGSL_TILE,
	WGSL_TILE_SIZES,
	WGSL_USAGE,
	WGSL_WELFORD,
	WGSL_WORKGROUPS,
	widenWGSLBFloat,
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
				WGSL_BYTES_WORDS.flatMap((word) => unpackWGSLBytes(word).map((value) => value >>> 0)),
			)
			expect(words.slice(count * 8, count * 9)).toStrictEqual(
				WGSL_BYTES_WORDS.map((word) => packWGSLBytes(unpackWGSLBytes(word))),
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

		it('reduces all 8 rows of 32 lanes across a 256-invocation workgroup in tree order through WGSL_ROW', async () => {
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
		it('resolves 4 reads to distinct copies and reuses the 2 staging buffers the trim keeps', async () => {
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
			expect(requireValue(second).calls.filter((call) => call === 'createBuffer')).toHaveLength(2)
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
					renderWGSLFragment(WGSL_MATH, { f16: false, subgroups: false }),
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
					renderWGSLFragment(WGSL_JOIN, { f16: false, subgroups: false }),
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
					renderWGSLFragment(WGSL_WELFORD, { f16: false, subgroups: false }),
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
					renderWGSLFragment(WGSL_COMPENSATED, { f16: false, subgroups: false }),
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
					renderWGSLFragment(WGSL_HASH, { f16: false, subgroups: false }),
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
					renderWGSLFragment(WGSL_TILE, { f16: false, subgroups: false }),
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
						'\tlet local = invocation.local_invocation_index;\n\tvalues[local] = bitcast<u32>(reduceSumF3264(invocation, bitcast<f32>(values[local])));',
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
						'\tlet local = invocation.local_invocation_index;\n\tvalues[local] = bitcast<u32>(reduceMaxI32128(invocation, bitcast<i32>(values[local])));',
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
						'\tlet a = reduceAndU32256(invocation, values[local]);',
						'\tlet o = reduceOrI32256(invocation, bitcast<i32>(values[local]));',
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

		it('executes createWGSLReduce reordered subgroup variants across operations', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			for (const op of WGSL_REDUCE_OPERATIONS) {
				const elem = op === 'and' || op === 'or' ? 'u32' : 'i32'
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
						source: `\tlet l = invocation.local_invocation_index;\n\tvalues[l] = u32(${frag.name}(invocation, ${elem}(values[l])));`,
					},
					slots,
					uniform: { name: 'shape', struct: shape },
					uses: [frag],
				})
				const words = Array.from({ length: 64 }, (_, i) =>
					op === 'and' ? 0x100 | (i & 1 ? 0x0f : 0xf0) : i + 1,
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
					op === 'sum' ? 2080 : op === 'max' ? 64 : op === 'min' ? 1 : op === 'and' ? 0x100 : 0x7f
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
							(element) => !(element === 'f32' && (operation === 'and' || operation === 'or')),
						).map((element) => createWGSLReduce({ workgroup, operation, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_ARG_REDUCE_OPERATIONS.flatMap((operation) =>
						WGSL_SCALARS.map((element) => createWGSLArgReduce({ workgroup, operation, element })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SCALARS.flatMap((element) =>
						[false, true].map((exclusive) => createWGSLScan({ workgroup, element, exclusive })),
					),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_SCALARS.map((element) => createWGSLBroadcast({ workgroup, element })),
				),
				...WGSL_WORKGROUPS.flatMap((workgroup) =>
					WGSL_BITONIC_ORDERS.flatMap((order) =>
						WGSL_SCALARS.map((element) => createWGSLBitonic({ workgroup, order, element })),
					),
				),
				...WGSL_TILE_SIZES.flatMap((tile) =>
					WGSL_SCALARS.map((element) => createWGSLTranspose({ tile, element })),
				),
			]
			expect(fragments).toHaveLength(108)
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
					{ f16: false, subgroups: false },
				),
			}))
			const errors = await page.evaluate(async (entries) => {
				const adapter = await navigator.gpu.requestAdapter()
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

		it('compiles every subgroup Tier 2 factory variant on Dawn', async ({ skip }) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(!adapter.subgroups.supported, 'adapter lacks subgroups extension')
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const
			const fragments = WGSL_WORKGROUPS.flatMap((workgroup) =>
				WGSL_REDUCE_OPERATIONS.flatMap((operation) =>
					WGSL_SCALARS.filter(
						(element) => !(element === 'f32' && (operation === 'and' || operation === 'or')),
					).map((element) => createWGSLReduce({ workgroup, operation, element, reordered: true })),
				),
			)
			expect(fragments).toHaveLength(39)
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
					{ f16: false, subgroups: true },
				),
			}))
			const errors = await page.evaluate(async (entries) => {
				const gpuAdapter = await navigator.gpu.requestAdapter()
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

		it('executes createWGSLArgReduce and breaks ties by lowest index while preferring finite values over NaN', async () => {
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
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = argReduceMaxF3264(invocation, bitcast<f32>(values[l]), l);',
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
						reads: [{ buffer: 0, offset: 0, count: 4 }],
					},
				],
			})
			expect(maxRes.failure).toBeUndefined()
			expect(maxRes.error).toBeUndefined()
			expect(maxRes.batches[0]?.reads[0]).toStrictEqual([19, 19, 19, 19])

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
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = argReduceMinI32128(invocation, bitcast<i32>(values[l]), l);',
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
			expect(minRes.batches[0]?.reads[0]).toStrictEqual([33, 33])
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
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(scanInclusiveF3264(invocation, bitcast<f32>(values[l])));',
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
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = scanExclusiveU32256(invocation, values[l]);',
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
						'\tlet bound = broadcastU3264(invocation, values[l], shape.lane);',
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

		it('executes createWGSLBitonic ascending and descending sorts with negatives and duplicates', async () => {
			const { page } = await DAWN_SUITE.host
			const shape = createWGSLStruct('Shape', { length: 'u32' })
			const slots = { values: { access: 'read_write', element: 'u32' } } as const

			const ascF32 = createWGSLBitonic({ workgroup: 64, order: 'ascending', element: 'f32' })
			const rawF32 = Array.from(
				{ length: 64 },
				(_, i) => ((i * 19) % 13) - 6 + (i % 3 === 0 ? 0.5 : 0),
			)
			const ascProg = createWGSLProgram({
				name: 'tier2BitonicAsc',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(bitonicAscendingF3264(invocation, bitcast<f32>(values[l])));',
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

			const descI32 = createWGSLBitonic({ workgroup: 128, order: 'descending', element: 'i32' })
			const rawI32 = Array.from({ length: 128 }, (_, i) => ((i * 29) % 23) - 11)
			const descProg = createWGSLProgram({
				name: 'tier2BitonicDesc',
				entry: {
					name: 'main',
					size: [128, 1, 1],
					source:
						'\tlet l = invocation.local_invocation_index;\n\tvalues[l] = bitcast<u32>(bitonicDescendingI32128(invocation, bitcast<i32>(values[l])));',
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
						'\tlet transposed = transposeU3216(invocation, src[l]);',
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
						'\tlet outVec = flipTile(invocation, inVec);',
						'\tdst[band * 32u + col] = bitcast<u32>(outVec.x);',
						'\tdst[(band + 8u) * 32u + col] = bitcast<u32>(outVec.y);',
						'\tdst[(band + 16u) * 32u + col] = bitcast<u32>(outVec.z);',
						'\tdst[(band + 24u) * 32u + col] = bitcast<u32>(outVec.w);',
						'\tlet total = sumWorkgroup(invocation, 1u);',
						'\tlet prefix = scanWorkgroup(invocation, 1u);',
						'\tlet picked = shareLane(invocation, prefix, 10u);',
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

	describe('fault contracts on a real device', () => {
		it('rejects broken WGSL with COMPILE carrying the line and column Tint reports', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_BROKEN_RUN)
			const lines = renderWGSLProgram(WGSL_BROKEN_PROGRAM, { f16: false, subgroups: false }).split(
				'\n',
			)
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
				const gpuAdapter = await navigator.gpu.requestAdapter()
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
				const gpuAdapter = await navigator.gpu.requestAdapter()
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
					variant: {
						extension: 'subgroups',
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
})
