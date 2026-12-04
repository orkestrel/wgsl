import type { WGSLGrid } from '@src/core'
import { createWGSLSession, WGSL_STAGE, WGSL_USAGE } from '@src/core'
import { describe, expect, it } from 'vitest'
import { WGSL_FILL_PROGRAM, WGSL_STORAGE_USAGE, WGSLCounter } from '../../setup.js'

// One warm statement serves both sides, so each measures 1,000 dispatches over the same fake device.
const SLAB_CAPACITY = 262_144
const COUNTER = new WGSLCounter()
const SESSION = createWGSLSession(COUNTER.device, { uniform: { size: SLAB_CAPACITY } })
const STATEMENT = await SESSION.prepare(WGSL_FILL_PROGRAM)
const BINDING = STATEMENT.bind({
	destination: { buffer: COUNTER.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
})
const UNIFORM = COUNTER.device.createBuffer({
	size: SLAB_CAPACITY,
	usage: WGSL_USAGE.uniform | WGSL_USAGE.destination,
})
const LAYOUT = COUNTER.device.createBindGroupLayout({
	entries: [
		{
			binding: 0,
			visibility: WGSL_STAGE.compute,
			buffer: { type: 'uniform', hasDynamicOffset: true },
		},
	],
})
const GROUP = COUNTER.device.createBindGroup({
	layout: LAYOUT,
	entries: [{ binding: 0, resource: { buffer: UNIFORM, offset: 0, size: 4 } }],
})
const WORDS = new Uint32Array(SLAB_CAPACITY / 4)
const OFFSETS = new Uint32Array(1)
const DISPATCHES = 1_000
const STEPS: readonly number[] = Array.from({ length: DISPATCHES }, (_, index) => index)
// The batch side reads its uniform values and its grid from these, so neither side allocates per dispatch.
const VALUES: ReadonlyArray<{ readonly count: number }> = Object.freeze(
	STEPS.map((index) => Object.freeze({ count: index })),
)
const GRID: WGSLGrid = [1, 1, 1]
// Carbon's per-dispatch budget the absolute medians are recorded beside.
const BUDGET = 500

describe('WGSLBatch', () => {
	// Both sides open an encoder and one pass, record 1,000 dispatches of one pipeline and one storage
	// group with a dynamic uniform offset 256 bytes apart from the same pre-built values and grid,
	// upload the uniform words in one write, and submit once.
	it('keeps 1,000 warm encode calls and their submit within 1.15 times a raw loop, after an identical-sides calibration', async ({
		bench,
	}) => {
		const result = await bench.compare(
			bench('batch', () => {
				COUNTER.clear()
				const batch = SESSION.batch()
				for (const values of VALUES) batch.encode(BINDING, values, GRID)
				batch.submit()
			}),
			bench('raw', () => {
				COUNTER.clear()
				const { device } = COUNTER
				const encoder = device.createCommandEncoder()
				const pass = encoder.beginComputePass()
				pass.setPipeline(STATEMENT.pipeline)
				pass.setBindGroup(0, BINDING.group)
				for (const index of STEPS) {
					const values = VALUES[index]
					if (values !== undefined) WORDS[index * 64] = values.count
					OFFSETS[0] = index * 256
					pass.setBindGroup(1, GROUP, OFFSETS, 0, 1)
					pass.dispatchWorkgroups(GRID[0], GRID[1], GRID[2])
				}
				pass.end()
				device.queue.writeBuffer(UNIFORM, 0, WORDS, 0, DISPATCHES * 64)
				device.queue.submit([encoder.finish()])
			}),
		)
		const batch = (result.get('batch').latency.p50 / DISPATCHES) * 1e6
		const raw = (result.get('raw').latency.p50 / DISPATCHES) * 1e6
		console.info(
			`WGSLBatch encode+submit: ${batch} ns per dispatch against Carbon's ${BUDGET} ns budget; raw: ${raw} ns per dispatch; ratio: ${batch / raw}`,
		)
		expect(Number.isFinite(batch) && Number.isFinite(raw)).toBe(true)
		expect(batch / raw).toBeLessThanOrEqual(1.15)
	})

	it('reads an identical-sides calibration ratio between 0.95 and 1.05', async ({ bench }) => {
		const pass = COUNTER.device.createCommandEncoder().beginComputePass()
		const result = await bench.compare(
			bench('raw baseline', () => {
				for (const index of STEPS) {
					OFFSETS[0] = index * 256
					pass.setBindGroup(1, GROUP, OFFSETS, 0, 1)
					pass.dispatchWorkgroups(1, 1, 1)
				}
				COUNTER.clear()
			}),
			bench('raw baseline twin', () => {
				for (const index of STEPS) {
					OFFSETS[0] = index * 256
					pass.setBindGroup(1, GROUP, OFFSETS, 0, 1)
					pass.dispatchWorkgroups(1, 1, 1)
				}
				COUNTER.clear()
			}),
		)
		const ratio =
			result.get('raw baseline').latency.p50 / result.get('raw baseline twin').latency.p50
		console.info(`WGSLBatch calibration ratio: ${ratio}`)
		expect(ratio).toBeGreaterThanOrEqual(0.95)
		expect(ratio).toBeLessThanOrEqual(1.05)
	})
})
