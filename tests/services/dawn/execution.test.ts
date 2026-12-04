import { requireValue } from '@orkestrel/test'
import { renderWGSLProgram } from '@src/core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	computeWGSLFloats,
	WGSL_BROKEN_MARKER,
	WGSL_BROKEN_PROGRAM,
	WGSL_HALF_CASES,
} from '../../setup.js'
import {
	createDawnComposedRun,
	createDawnDiamondRun,
	DAWN_BARRIER_RUN,
	DAWN_BROKEN_RUN,
	DAWN_DIVERGENT_RUN,
	DAWN_FAULT_RUN,
	DAWN_FLUSH_RUN,
	DAWN_HALF_RUN,
	DAWN_LONG_RUN,
	DAWN_PEAK_RUN,
	DAWN_PLACE_RUN,
	DAWN_POINTER_RUN,
	DAWN_POOL_RUN,
	DAWN_REWRITE_RUN,
	DAWN_SLICE_RUN,
	DAWN_STEADY_RUN,
	DAWN_SUM_RUN,
	DAWN_WRITE_RUN,
	DawnSuite,
	evaluateDawnFaults,
	evaluateDawnProgram,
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

		it('hands every invocation the 2080 total of 1 to 64 through WGSL_SUM', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await evaluateDawnProgram(page, DAWN_SUM_RUN)
			expect(result.failure).toBeUndefined()
			expect(result.error).toBeUndefined()
			const [words] = requireValue(result.batches[0]).reads
			expect(computeWGSLFloats(requireValue(words))).toStrictEqual(
				Array.from({ length: 64 }, () => 2080),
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
	})
})
