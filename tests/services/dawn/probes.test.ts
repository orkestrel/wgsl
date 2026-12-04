import { requireValue } from '@orkestrel/test'
import { renderWGSLProgram } from '@src/core'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
	createDawnAliasPlan,
	createDawnDevice,
	createDawnEntryPlan,
	createDawnEntryProgram,
	createDawnMergePlan,
	createDawnOffsetPlan,
	createDawnReusePlan,
	createDawnRouteProgram,
	createDawnSplitPlan,
	DAWN_ENTRY_EXTENSIONS,
	DAWN_INVALID_CODE,
	DAWN_VALID_CODE,
	DawnSuite,
	describeDawnVerdict,
	executeDawnPlan,
	inferDawnVerdict,
	readDawnInterleave,
	readDawnRoute,
	readDawnScope,
} from '../../setupServices.js'

const DAWN_SUITE = new DawnSuite()

describe('Dawn M0 probes', () => {
	beforeAll(async () => {
		await DAWN_SUITE.start()
	})

	afterAll(() => DAWN_SUITE.destroy())

	describe('probe (a): the entry input struct', () => {
		it('fills each place of a two-axis grid through num_workgroups without subgroups', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(
				await createDawnDevice(page),
				createDawnEntryPlan(
					renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.plain),
				),
			)
			expect(result.error).toBeUndefined()
			expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
			expect(result.reads).toStrictEqual([
				Array.from({ length: 16 }, (_, index) => index + 1),
				Array.from({ length: 16 }, () => 0),
			])
		})

		it('passes subgroup_invocation_id and subgroup_size by value under enable subgroups', async ({
			skip,
		}) => {
			const { page, adapter } = await DAWN_SUITE.host
			skip(
				!adapter.subgroups.supported,
				'adapter.features.has("subgroups") is false, so requestDevice refuses the subgroups feature that enable subgroups needs',
			)
			const result = await executeDawnPlan(
				await createDawnDevice(page, ['subgroups']),
				createDawnEntryPlan(
					renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.subgroups),
				),
			)
			const lanes = requireValue(result.reads[1], 'the lanes read')
			const sizes = lanes.map((word) => word >>> 16)
			const ids = lanes.map((word) => word & 0xffff)
			console.info(`DAWN (a) subgroup sizes: ${[...new Set(sizes)].join(', ')}`)
			expect(result.error).toBeUndefined()
			expect(result.messages.filter((message) => message.startsWith('error'))).toStrictEqual([])
			expect(result.reads[0]).toStrictEqual(Array.from({ length: 16 }, (_, index) => index + 1))
			expect(Math.min(...sizes)).toBeGreaterThanOrEqual(adapter.subgroups.minimum)
			expect(Math.max(...sizes)).toBeLessThanOrEqual(adapter.subgroups.maximum)
			expect(Math.max(...ids)).toBeLessThan(Math.min(...sizes))
		})
	})

	describe('probe (b): the dynamic uniform offset', () => {
		it('reads offsets 0 and 256 through the 5-argument setBindGroup over a 16-byte binding', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnOffsetPlan(16))
			expect(result.error).toBeUndefined()
			expect(result.reads).toStrictEqual([[41], [73]])
		})

		it('logs whether Dawn admits a 4-byte binding at its 4-byte minBindingSize', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnOffsetPlan(4))
			console.info(describeDawnVerdict('DAWN (b) unrounded 4-byte uniform binding', result))
			expect([
				{ verdict: 'accepted', reads: [[41], [73]] },
				{ verdict: 'refused', reads: [[0], [0]] },
			]).toContainEqual({ verdict: inferDawnVerdict(result), reads: result.reads })
		})
	})

	describe('probe (c): synchronous error scopes', () => {
		it('attributes the error to the invalid build alone under synchronous brackets', async () => {
			const { page } = await DAWN_SUITE.host
			const [valid, invalid] = await readDawnScope(await createDawnDevice(page), [
				DAWN_VALID_CODE,
				DAWN_INVALID_CODE,
			])
			expect(requireValue(valid).error).toBeUndefined()
			expect(requireValue(valid).errors).toBe(0)
			expect(requireValue(invalid).error).toBeTypeOf('string')
			expect(requireValue(invalid).errors).toBeGreaterThan(0)
		})

		it('still attributes the error to the invalid build when it starts first', async () => {
			const { page } = await DAWN_SUITE.host
			const [invalid, valid] = await readDawnScope(await createDawnDevice(page), [
				DAWN_INVALID_CODE,
				DAWN_VALID_CODE,
			])
			expect(requireValue(invalid).error).toBeTypeOf('string')
			expect(requireValue(valid).error).toBeUndefined()
		})

		it('misattributes the error to the valid build when an await splits each bracket', async () => {
			const { page } = await DAWN_SUITE.host
			const control = await readDawnInterleave(await createDawnDevice(page), [
				DAWN_VALID_CODE,
				DAWN_INVALID_CODE,
			])
			expect(control.map((entry) => entry.error === undefined)).toStrictEqual([false, true])
			expect(control.map((entry) => entry.errors > 0)).toStrictEqual([false, true])
		})
	})

	describe('probe (d): slab reuse across submits', () => {
		it('reads distinct values from two submits that rewrite one uniform range', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnReusePlan())
			expect(result.error).toBeUndefined()
			expect(result.reads).toStrictEqual([[11], [22]])
		})

		it('reads the second value twice when both dispatches share one submit', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnMergePlan())
			expect(result.error).toBeUndefined()
			expect(result.reads).toStrictEqual([[22], [22]])
		})
	})

	describe('probe (e): disjoint read and read_write ranges of one buffer', () => {
		it('logs whether Dawn admits disjoint read and read_write ranges of one GPUBuffer', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnAliasPlan())
			console.info(
				describeDawnVerdict('DAWN (e) one GPUBuffer, read at 0 and read_write at 256', result),
			)
			expect([
				{ verdict: 'accepted', reads: [[42]] },
				{ verdict: 'refused', reads: [[0]] },
			]).toContainEqual({ verdict: inferDawnVerdict(result), reads: result.reads })
		})

		it('adds one to the source word when the two slots sit on two buffers', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await executeDawnPlan(await createDawnDevice(page), createDawnSplitPlan())
			expect(result.error).toBeUndefined()
			expect(result.reads).toStrictEqual([[42]])
		})
	})

	describe('probe (f): the service:dawn route', () => {
		it('executes the @src/core factories, renderer, and WGSLSlab on the Chromium device', async () => {
			const { page, adapter } = await DAWN_SUITE.host
			const result = await readDawnRoute(page)
			console.info(
				`DAWN adapter: ${adapter.vendor} ${adapter.architecture}; features: ${adapter.features.join(', ')}`,
			)
			expect(result.error).toBeUndefined()
			expect(result.code).toBe(
				renderWGSLProgram(createDawnRouteProgram(), DAWN_ENTRY_EXTENSIONS.plain),
			)
			expect(result.offsets).toStrictEqual([0, result.alignment])
			expect(result.values).toStrictEqual([6, -6])
		})

		it('reports the WebGPU constants @src/core mirrors as the page reports them', async () => {
			const { page } = await DAWN_SUITE.host
			const result = await readDawnRoute(page)
			expect(result.usage.core).toStrictEqual(result.usage.host)
			expect(result.map.core).toStrictEqual(result.map.host)
			expect(result.stage.core).toBe(result.stage.host)
		})
	})
})
