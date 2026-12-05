import type { WGSLGrid } from '@src/core'
import {
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	WGSL_STAGE,
	WGSL_USAGE,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	WGSL_EIGHT_FIELD_BLOCK,
	WGSL_FILL_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSLCounter,
} from '../../setup.js'

// One warm statement per shape serves both sides, so each measures 1,000 dispatches over the same fake device.
const SLAB_CAPACITY = 262_144
const COUNTER = new WGSLCounter()
const SESSION = createWGSLSession(COUNTER.device, { uniform: { size: SLAB_CAPACITY } })
const TARGET = COUNTER.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
const STATEMENT = await SESSION.prepare(WGSL_FILL_PROGRAM)
const BINDING = STATEMENT.bind({ destination: { buffer: TARGET } })
const EIGHT_STRUCT = createWGSLStruct('EightField', WGSL_EIGHT_FIELD_BLOCK.fields)
const EIGHT_PROGRAM = createWGSLProgram({
	name: 'eight',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: '\tdestination[invocation.local_invocation_index] = shape.rows;',
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: EIGHT_STRUCT },
})
const EIGHT_STATEMENT = await SESSION.prepare(EIGHT_PROGRAM)
const EIGHT_BINDING = EIGHT_STATEMENT.bind({ destination: { buffer: TARGET } })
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
const EIGHT_GROUP = COUNTER.device.createBindGroup({
	layout: LAYOUT,
	entries: [{ binding: 0, resource: { buffer: UNIFORM, offset: 0, size: 32 } }],
})
const WORDS = new Uint32Array(SLAB_CAPACITY / 4)
const FLOATS = new Float32Array(WORDS.buffer)
const OFFSETS = new Uint32Array(1)
const DISPATCHES = 1_000
const STEPS: readonly number[] = Array.from({ length: DISPATCHES }, (_, index) => index)
// The batch side reads its uniform values and its grid from these, so neither side allocates per dispatch.
const VALUES: ReadonlyArray<{ readonly count: number }> = Object.freeze(
	STEPS.map((index) => Object.freeze({ count: index })),
)
const EIGHT_VALUES: ReadonlyArray<{
	readonly rows: number
	readonly cols: number
	readonly depth: number
	readonly stride: number
	readonly scale: number
	readonly bias: number
	readonly alpha: number
	readonly beta: number
}> = Object.freeze(
	STEPS.map((index) =>
		Object.freeze({
			rows: index,
			cols: 128,
			depth: 4,
			stride: 256,
			scale: index * 0.5,
			bias: -1.25,
			alpha: 2.5,
			beta: -0,
		}),
	),
)
const WORD_NAMES: readonly string[] = Object.freeze(['rows', 'cols', 'depth', 'stride'])
const WORD_OFFSETS: readonly number[] = Object.freeze([0, 1, 2, 3])
const FLOAT_NAMES: readonly string[] = Object.freeze(['scale', 'bias', 'alpha', 'beta'])
const FLOAT_OFFSETS: readonly number[] = Object.freeze([4, 5, 6, 7])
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
			`WGSLBatch 1-field encode+submit: ${batch} ns per dispatch against Carbon's ${BUDGET} ns budget; raw: ${raw} ns per dispatch; ratio: ${batch / raw}`,
		)
		expect(Number.isFinite(batch) && Number.isFinite(raw)).toBe(true)
		expect(batch / raw).toBeLessThanOrEqual(1.15)
	})

	it('keeps 1,000 warm 8-field mixed encode calls within 1.15 times a schema raw loop and 1.40 times a static raw loop', async ({
		bench,
	}) => {
		const schemaResult = await bench.compare(
			bench('batch8-schema', () => {
				COUNTER.clear()
				const batch = SESSION.batch()
				for (let index = 0; index < DISPATCHES; index += 1) {
					const values = EIGHT_VALUES[index]
					if (values !== undefined) batch.encode(EIGHT_BINDING, values, GRID)
				}
				batch.submit()
			}),
			bench('raw8-schema', () => {
				COUNTER.clear()
				const { device } = COUNTER
				const encoder = device.createCommandEncoder()
				const pass = encoder.beginComputePass()
				pass.setPipeline(EIGHT_STATEMENT.pipeline)
				pass.setBindGroup(0, EIGHT_BINDING.group)
				for (let index = 0; index < DISPATCHES; index += 1) {
					const values: Readonly<Record<string, number>> | undefined = EIGHT_VALUES[index]
					if (values !== undefined) {
						const base = index * 64
						for (let i = 0; i < WORD_NAMES.length; i += 1) {
							const key = WORD_NAMES[i]
							const value = key === undefined ? undefined : values[key]
							if (typeof value === 'number') WORDS[base + (WORD_OFFSETS[i] ?? 0)] = value
						}
						for (let i = 0; i < FLOAT_NAMES.length; i += 1) {
							const key = FLOAT_NAMES[i]
							const value = key === undefined ? undefined : values[key]
							if (typeof value === 'number') FLOATS[base + (FLOAT_OFFSETS[i] ?? 0)] = value
						}
					}
					OFFSETS[0] = index * 256
					pass.setBindGroup(1, EIGHT_GROUP, OFFSETS, 0, 1)
					pass.dispatchWorkgroups(GRID[0], GRID[1], GRID[2])
				}
				pass.end()
				device.queue.writeBuffer(UNIFORM, 0, WORDS, 0, DISPATCHES * 64)
				device.queue.submit([encoder.finish()])
			}),
		)
		const staticResult = await bench.compare(
			bench('batch8-static', () => {
				COUNTER.clear()
				const batch = SESSION.batch()
				for (let index = 0; index < DISPATCHES; index += 1) {
					const values = EIGHT_VALUES[index]
					if (values !== undefined) batch.encode(EIGHT_BINDING, values, GRID)
				}
				batch.submit()
			}),
			bench('raw8-static', () => {
				COUNTER.clear()
				const { device } = COUNTER
				const encoder = device.createCommandEncoder()
				const pass = encoder.beginComputePass()
				pass.setPipeline(EIGHT_STATEMENT.pipeline)
				pass.setBindGroup(0, EIGHT_BINDING.group)
				for (let index = 0; index < DISPATCHES; index += 1) {
					const values = EIGHT_VALUES[index]
					if (values !== undefined) {
						const base = index * 64
						WORDS[base] = values.rows
						WORDS[base + 1] = values.cols
						WORDS[base + 2] = values.depth
						WORDS[base + 3] = values.stride
						FLOATS[base + 4] = values.scale
						FLOATS[base + 5] = values.bias
						FLOATS[base + 6] = values.alpha
						FLOATS[base + 7] = values.beta
					}
					OFFSETS[0] = index * 256
					pass.setBindGroup(1, EIGHT_GROUP, OFFSETS, 0, 1)
					pass.dispatchWorkgroups(GRID[0], GRID[1], GRID[2])
				}
				pass.end()
				device.queue.writeBuffer(UNIFORM, 0, WORDS, 0, DISPATCHES * 64)
				device.queue.submit([encoder.finish()])
			}),
		)
		const batchSchema = (schemaResult.get('batch8-schema').latency.p50 / DISPATCHES) * 1e6
		const rawSchema = (schemaResult.get('raw8-schema').latency.p50 / DISPATCHES) * 1e6
		const batchStatic = (staticResult.get('batch8-static').latency.p50 / DISPATCHES) * 1e6
		const rawStatic = (staticResult.get('raw8-static').latency.p50 / DISPATCHES) * 1e6
		console.info(
			`WGSLBatch 8-field encode+submit: ${batchStatic} ns per dispatch against Carbon's ${BUDGET} ns budget; schema ratio: ${batchSchema / rawSchema}; static ratio: ${batchStatic / rawStatic}`,
		)
		expect(Number.isFinite(batchSchema) && Number.isFinite(rawSchema)).toBe(true)
		expect(Number.isFinite(batchStatic) && Number.isFinite(rawStatic)).toBe(true)
		expect(batchSchema / rawSchema).toBeLessThanOrEqual(1.15)
		expect(batchStatic / rawStatic).toBeLessThanOrEqual(1.4)
		expect(batchStatic).toBeLessThanOrEqual(BUDGET)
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
