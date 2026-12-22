import { requireValue } from '@orkestrel/test'
import * as core from '@src/core'
import { createContext, runInContext } from 'node:vm'
import { describe, expect, it } from 'vitest'
import {
	computeWGSLWords,
	WGSL_BFLOAT_WORDS,
	WGSL_BROKEN_MARKER,
	WGSL_BYTES_WORDS,
	WGSL_FLOAT_WORDS,
	WGSL_JOIN_CASES,
	WGSL_JOIN_SEED,
	WGSL_MATH_VALUES,
	WGSL_STORAGE_USAGE,
	WGSLCounter,
} from './setup.js'
import {
	buildDawnBindings,
	createDawnAddRun,
	createDawnBuffers,
	createDawnComposedRun,
	createDawnCounter,
	createDawnDiamondRun,
	createDawnJoinRun,
	createDawnMegaRun,
	createDawnPrimitiveRun,
	createDawnProbeRun,
	createDawnTrigonometryRun,
	createDawnWideRun,
	createDawnWriteRun,
	DAWN_BARRIER_RUN,
	DAWN_BFLOAT_RUN,
	DAWN_BROKEN_RUN,
	DAWN_BYTES_RUN,
	DAWN_DIVERGENT_RUN,
	DAWN_FAULT_RUN,
	DAWN_FLOAT_RUN,
	DAWN_FLUSH_RUN,
	DAWN_GATED_RUN,
	DAWN_HALF_RUN,
	DAWN_LONG_RUN,
	DAWN_MATH_RUN,
	DAWN_ONLINE_RUN,
	DAWN_PAGE_FUNCTIONS,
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
	executeDawnBatches,
	executeDawnProgram,
	inferDawnFailure,
	readDawnBuffer,
	readDawnCode,
	readDawnFaults,
	readDawnRejection,
	renderDawnScenarios,
	buildDawnCore,
	createDawnAliasPlan,
	createDawnCopyDispatch,
	createDawnCopyPlan,
	createDawnEntryPlan,
	createDawnEntryProgram,
	createDawnMergePlan,
	createDawnOffsetPlan,
	createDawnPairPlan,
	createDawnReusePlan,
	DAWN_INVALID_CODE,
	DAWN_VALID_CODE,
	createDawnRouteProgram,
	createDawnSplitPlan,
	DAWN_CORE,
	DAWN_ENTRY_EXTENSIONS,
	DawnSuite,
	describeDawnVerdict,
	inferDawnVerdict,
	resolveDawnLaunch,
} from './setupServices.js'

describe('resolveDawnLaunch', () => {
	it('returns the chromium channel in headless mode with the WebGPU arguments by default', () => {
		expect(resolveDawnLaunch({})).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu', '--force_high_performance_gpu'],
			channel: 'chromium',
		})
	})

	it('returns PLAYWRIGHT_EXECUTABLE_PATH ahead of PLAYWRIGHT_CHANNEL', () => {
		expect(
			resolveDawnLaunch({
				PLAYWRIGHT_EXECUTABLE_PATH: '/opt/chromium/chrome',
				PLAYWRIGHT_CHANNEL: 'msedge',
			}),
		).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu', '--force_high_performance_gpu'],
			executablePath: '/opt/chromium/chrome',
		})
	})

	it('returns PLAYWRIGHT_CHANNEL when no executable path is set', () => {
		expect(resolveDawnLaunch({ PLAYWRIGHT_CHANNEL: 'msedge' })).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu', '--force_high_performance_gpu'],
			channel: 'msedge',
		})
	})

	it('ignores empty overrides', () => {
		expect(
			resolveDawnLaunch({ PLAYWRIGHT_EXECUTABLE_PATH: '', PLAYWRIGHT_CHANNEL: '' }),
		).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu', '--force_high_performance_gpu'],
			channel: 'chromium',
		})
	})

	it('adds the software adapter argument to the default, channel, and executable launches', () => {
		const args = [
			'--enable-unsafe-webgpu',
			'--force_high_performance_gpu',
			'--use-webgpu-adapter=swiftshader',
		]
		expect(resolveDawnLaunch({ PLAYWRIGHT_ADAPTER: 'software' })).toStrictEqual({
			headless: true,
			args,
			channel: 'chromium',
		})
		expect(
			resolveDawnLaunch({
				PLAYWRIGHT_CHANNEL: 'msedge',
				PLAYWRIGHT_ADAPTER: 'software',
				PLAYWRIGHT_WS_ENDPOINT: '',
			}),
		).toStrictEqual({ headless: true, args, channel: 'msedge' })
		expect(
			resolveDawnLaunch({
				PLAYWRIGHT_EXECUTABLE_PATH: '/opt/chromium/chrome',
				PLAYWRIGHT_CHANNEL: 'msedge',
				PLAYWRIGHT_ADAPTER: 'software',
			}),
		).toStrictEqual({ headless: true, args, executablePath: '/opt/chromium/chrome' })
	})

	it('returns the unset launch when PLAYWRIGHT_ADAPTER is empty', () => {
		expect(resolveDawnLaunch({ PLAYWRIGHT_ADAPTER: '' })).toStrictEqual(resolveDawnLaunch({}))
	})

	it('refuses unsupported adapter values', () => {
		for (const adapter of ['hardware', 'Software', ' software ', 'true']) {
			expect(() => resolveDawnLaunch({ PLAYWRIGHT_ADAPTER: adapter })).toThrow(
				'PLAYWRIGHT_ADAPTER must be software or empty',
			)
		}
	})

	it('refuses the software adapter with an endpoint even when an executable outranks it', () => {
		for (const executable of ['', '/opt/chromium/chrome']) {
			expect(() =>
				resolveDawnLaunch({
					PLAYWRIGHT_EXECUTABLE_PATH: executable,
					PLAYWRIGHT_WS_ENDPOINT: 'ws://operator:9222/session',
					PLAYWRIGHT_ADAPTER: 'software',
				}),
			).toThrow('PLAYWRIGHT_ADAPTER=software cannot be used with PLAYWRIGHT_WS_ENDPOINT')
		}
	})
})

describe('createDawnEntryProgram', () => {
	it('renders the S13 builtins and no subgroup builtin with subgroups off', () => {
		const code = core.renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.plain)
		expect(code).toContain('\t@builtin(local_invocation_index) local_invocation_index: u32,')
		expect(code).toContain('\t@builtin(workgroup_id) workgroup_id: vec3u,')
		expect(code).toContain('\t@builtin(num_workgroups) num_workgroups: vec3u,')
		expect(code).toContain(
			'fn lane(invocation: Invocation, dispatch: Dispatch) -> u32 {\n\treturn 0u;\n}',
		)
		expect(code).not.toContain('enable subgroups;')
		expect(code).not.toContain('subgroup_size')
	})

	it('renders enable subgroups and both subgroup builtins with subgroups on', () => {
		const code = core.renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.subgroups)
		expect(code.startsWith('enable subgroups;\n')).toBe(true)
		expect(code).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(code).toContain('\t@builtin(subgroup_size) subgroup_size: u32,')
		expect(code).toContain('(dispatch.subgroup_size << 16u) | invocation.subgroup_invocation_id')
		expect(code).toContain('fn place(invocation: Invocation, dispatch: Dispatch) -> u32 {')
	})
})

describe('createDawnRouteProgram', () => {
	it('declares an 8-byte Shape uniform at group 1 and an f32 destination at group 0', () => {
		const program = createDawnRouteProgram()
		const code = core.renderWGSLProgram(program, DAWN_ENTRY_EXTENSIONS.plain)
		expect(program.uniform.struct.size).toBe(8)
		expect(program.uniform.struct.offsets).toStrictEqual({ scale: 0, count: 4 })
		expect(code).toContain(
			'@group(0) @binding(0) var<storage, read_write> destination: array<f32>;',
		)
		expect(code).toContain('@group(1) @binding(0) var<uniform> shape: Shape;')
		expect(code).toContain('fn product(count: u32, scale: f32) -> f32 {')
	})
})

describe('createDawnOffsetPlan', () => {
	it('passes starts 0 and 1 of one two-offset window to the dynamic uniform group', () => {
		const plan = createDawnOffsetPlan(4)
		const [submission] = plan.submissions
		expect(plan.offsets).toStrictEqual([0, 256])
		expect(plan.layouts[1]).toStrictEqual([{ type: 'uniform', dynamic: true, minimum: 4 }])
		expect(requireValue(submission).dispatches.map((dispatch) => dispatch.bound[1])).toStrictEqual([
			{ group: 2, start: 0, length: 1 },
			{ group: 2, start: 1, length: 1 },
		])
	})

	it('binds the uniform at the given byte size', () => {
		expect(requireValue(createDawnOffsetPlan(4).groups[2]).entries).toStrictEqual([
			{ buffer: 1, offset: 0, size: 4 },
		])
		expect(requireValue(createDawnOffsetPlan(16).groups[2]).entries).toStrictEqual([
			{ buffer: 1, offset: 0, size: 16 },
		])
	})
})

describe('createDawnReusePlan', () => {
	it('writes 11 and 22 to one uniform range across two submissions', () => {
		expect(
			createDawnReusePlan().submissions.map((submission) =>
				submission.writes.map((write) => [write.buffer, write.offset, ...write.words]),
			),
		).toStrictEqual([[[1, 0, 11]], [[1, 0, 22]]])
	})
})

describe('createDawnMergePlan', () => {
	it('writes both values to one range before its one submission', () => {
		const plan = createDawnMergePlan()
		expect(plan.submissions).toHaveLength(1)
		expect(requireValue(plan.submissions[0]).writes.map((write) => write.words)).toStrictEqual([
			[11],
			[22],
		])
		expect(requireValue(plan.submissions[0]).dispatches).toHaveLength(2)
	})
})

describe('createDawnAliasPlan', () => {
	it('binds disjoint 16-byte ranges of one buffer to the read and read_write slots', () => {
		const plan = createDawnAliasPlan()
		expect(plan.buffers).toHaveLength(1)
		expect(requireValue(plan.groups[0]).entries).toStrictEqual([
			{ buffer: 0, offset: 0, size: 16 },
			{ buffer: 0, offset: 256, size: 16 },
		])
		expect(plan.reads).toStrictEqual([{ buffer: 0, offset: 256, count: 1 }])
	})
})

describe('createDawnSplitPlan', () => {
	it('binds the read_write slot to a second buffer', () => {
		const plan = createDawnSplitPlan()
		expect(plan.buffers).toHaveLength(2)
		expect(requireValue(plan.groups[0]).entries).toStrictEqual([
			{ buffer: 0, offset: 0, size: 16 },
			{ buffer: 1, offset: 256, size: 16 },
		])
		expect(plan.reads).toStrictEqual([{ buffer: 1, offset: 256, count: 1 }])
	})
})

describe('inferDawnVerdict', () => {
	it('returns accepted for a scope that held no error and refused for one that did', () => {
		expect(inferDawnVerdict({ error: undefined })).toBe('accepted')
		expect(inferDawnVerdict({ error: 'Binding size is too small.' })).toBe('refused')
	})
})

describe('describeDawnVerdict', () => {
	it('names the label and the error a refusal carries', () => {
		expect(describeDawnVerdict('probe', { error: undefined })).toBe('probe: accepted')
		expect(describeDawnVerdict('probe', { error: 'Binding size is too small.' })).toBe(
			'probe: refused: Binding size is too small.',
		)
	})
})

describe('DawnSuite', () => {
	it('throws from host before start', () => {
		expect(() => new DawnSuite().host).toThrow('The Dawn suite has not started')
	})

	it('resolves destroy before start without closing anything', async () => {
		await expect(new DawnSuite().destroy()).resolves.toBeUndefined()
	})
})

describe('createDawnCounter', () => {
	it('logs device, queue, encoder, and pass calls under the names WGSLCounter counts', () => {
		const counter = new WGSLCounter()
		const log: string[] = []
		const device = createDawnCounter(counter.device, log, '')
		device.createBuffer({ size: 4, usage: WGSL_STORAGE_USAGE })
		const encoder = device.createCommandEncoder()
		const pass = encoder.beginComputePass()
		pass.dispatchWorkgroups(1)
		pass.end()
		device.queue.submit([encoder.finish()])
		expect(log).toStrictEqual([
			'createBuffer',
			'createCommandEncoder',
			'encoder.beginComputePass',
			'pass.dispatchWorkgroups',
			'pass.end',
			'encoder.finish',
			'queue.submit',
		])
		expect(counter.calls.calls.map(([method]) => method)).toStrictEqual(log)
	})

	it('passes non-function members through unchanged', () => {
		const counter = new WGSLCounter()
		const device = createDawnCounter(counter.device, [], '')
		expect(device.limits).toBe(counter.device.limits)
		expect(device.lost).toBe(counter.device.lost)
	})
})

describe('readDawnBuffer', () => {
	it('returns the buffer at an index and throws past the end', () => {
		const buffer = new WGSLCounter().buffer({ size: 4, usage: WGSL_STORAGE_USAGE })
		expect(readDawnBuffer([buffer], 0)).toBe(buffer)
		expect(() => readDawnBuffer([buffer], 1)).toThrow('names buffer 1 of 1')
	})
})

describe('createDawnBuffers', () => {
	it('creates storage buffers and writes each seed at its start', () => {
		const counter = new WGSLCounter()
		const buffers = createDawnBuffers(core, counter.device, [
			{ size: 16, words: [5, 6] },
			{ size: 8, words: [] },
		])
		const [first, second] = counter.buffers
		expect(buffers).toStrictEqual([first, second])
		expect(Array.from(new Uint32Array(requireValue(first).bytes.buffer))).toStrictEqual([
			5, 6, 0, 0,
		])
		expect(requireValue(second).usage).toBe(WGSL_STORAGE_USAGE)
	})
})

describe('buildDawnBindings', () => {
	it('maps each slot to its buffer and range', () => {
		const buffer = new WGSLCounter().buffer({ size: 512, usage: WGSL_STORAGE_USAGE })
		expect(
			buildDawnBindings({ values: { buffer: 0, offset: 256, size: 16 } }, [buffer]),
		).toStrictEqual({
			values: { buffer, offset: 256, size: 16 },
		})
	})
})

describe('inferDawnFailure', () => {
	it('projects a WGSLError and marks any other value UNKNOWN', () => {
		const error = new core.WGSLError('The batch was aborted.', {
			code: 'ABORT',
			context: { at: 1 },
		})
		expect(inferDawnFailure(core, error)).toStrictEqual({
			code: 'ABORT',
			message: 'The batch was aborted.',
			context: { at: 1 },
		})
		expect(inferDawnFailure(core, new Error('lost'))).toStrictEqual({
			code: 'UNKNOWN',
			message: 'Error: lost',
			context: undefined,
		})
	})
})

describe('readDawnCode', () => {
	it('returns the thrown code, or undefined when the call returns', () => {
		expect(readDawnCode(core, () => core.computeWGSLGrid(-1, 4))).toBe('ARGUMENT')
		expect(readDawnCode(core, () => core.computeWGSLGrid(1, 4))).toBeUndefined()
	})
})

describe('readDawnRejection', () => {
	it('returns the rejection code, or undefined when the promise fulfills', async () => {
		const error = new core.WGSLError('The session was destroyed.', { code: 'DESTROYED' })
		await expect(readDawnRejection(core, Promise.reject(error))).resolves.toBe('DESTROYED')
		await expect(readDawnRejection(core, Promise.resolve(1))).resolves.toBeUndefined()
	})
})

describe('executeDawnBatches', () => {
	it('reads each batch and slices the log to its own calls', async () => {
		const counter = new WGSLCounter()
		const log: string[] = []
		const device = createDawnCounter(counter.device, log, '')
		const session = core.createWGSLSession(device)
		const buffers = createDawnBuffers(core, device, DAWN_POOL_RUN.buffers)
		const statement = await session.prepare(DAWN_POOL_RUN.program)
		const binding = statement.bind(buildDawnBindings(DAWN_POOL_RUN.slots, buffers))
		const [first, second] = await executeDawnBatches(
			session,
			binding,
			DAWN_POOL_RUN.batches,
			buffers,
			log,
		)
		expect(requireValue(first).reads).toStrictEqual(
			[0, 16, 32, 48].map((start) => Array.from({ length: 16 }, (_, index) => start + index + 1)),
		)
		expect(requireValue(first).distinct).toBe(true)
		expect(requireValue(first).calls.filter((call) => call === 'createBuffer')).toHaveLength(4)
		expect(requireValue(second).calls.filter((call) => call === 'createBuffer')).toHaveLength(0)
		expect(requireValue(second).reads).toStrictEqual(requireValue(first).reads)
		await session.destroy()
	})

	it.for([
		['an unflushed', DAWN_WRITE_RUN, ['queue.writeBuffer', 'queue.writeBuffer', 'queue.submit']],
		[
			'a flushed',
			DAWN_REWRITE_RUN,
			[
				'queue.writeBuffer',
				'queue.submit',
				'queue.writeBuffer',
				'queue.writeBuffer',
				'queue.submit',
			],
		],
	] as const)(
		'writes the declared words while %s batch is open, before its last submission',
		async ([, run, order]) => {
			const counter = new WGSLCounter()
			const log: string[] = []
			const device = createDawnCounter(counter.device, log, '')
			const session = core.createWGSLSession(device, run.options)
			const buffers = createDawnBuffers(core, device, run.buffers)
			const statement = await session.prepare(run.program)
			const binding = statement.bind(buildDawnBindings(run.slots, buffers))
			const [batch] = await executeDawnBatches(session, binding, run.batches, buffers, log)
			const queue = requireValue(batch).calls.filter((call) =>
				['queue.writeBuffer', 'queue.submit'].includes(call),
			)
			expect(queue).toStrictEqual(order)
			// The counting device computes no dispatch, so word 0 holds the words the write put there.
			expect(requireValue(batch).reads).toStrictEqual([[100]])
			await session.destroy()
		},
	)
})

describe('executeDawnProgram', () => {
	it('executes a run and destroys every buffer it created', async () => {
		const counter = new WGSLCounter()
		const log: string[] = []
		const result = await executeDawnProgram(
			core,
			createDawnCounter(counter.device, log, ''),
			DAWN_STEADY_RUN,
			log,
		)
		expect(result.failure).toBeUndefined()
		expect(result.error).toBeUndefined()
		expect(result.batches).toHaveLength(3)
		const steady = requireValue(result.batches[1]).calls
		expect(steady.filter((call) => call === 'pass.dispatchWorkgroups')).toHaveLength(100)
		expect(steady.filter((call) => call === 'pass.setPipeline')).toHaveLength(1)
		expect(
			steady.filter((call) => call.startsWith('create') && call !== 'createCommandEncoder'),
		).toStrictEqual([])
		expect(counter.buffers.every((buffer) => buffer.destroyed)).toBe(true)
	})

	it('returns a COMPILE failure with its line and column for a module the compiler refuses', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, {
			messages: [
				{ type: 'error', lineNum: 17, linePos: 6, length: 1, offset: 0, message: 'refused' },
			],
		})
		const result = await executeDawnProgram(core, counter.device, DAWN_BROKEN_RUN, [])
		expect(result.failure).toStrictEqual({
			code: 'COMPILE',
			message: expect.stringContaining('line 17, column 6'),
			context: {
				name: 'broken',
				line: 17,
				column: 6,
				message: 'refused',
				role: 'entry',
				local: 1,
			},
		})
		expect(result.batches).toStrictEqual([])
	})

	it.for([
		['place', DAWN_PLACE_RUN],
		['sum', DAWN_SUM_RUN],
		['peak', DAWN_PEAK_RUN],
		['half', DAWN_HALF_RUN],
		['diamond', createDawnDiamondRun(false)],
		['composed', createDawnComposedRun(true)],
		['flush', DAWN_FLUSH_RUN],
		['long', DAWN_LONG_RUN],
		['write', DAWN_WRITE_RUN],
		['rewrite', DAWN_REWRITE_RUN],
		['barrier', DAWN_BARRIER_RUN],
		['divergent', DAWN_DIVERGENT_RUN],
		['pointer', DAWN_POINTER_RUN],
		['slice', DAWN_SLICE_RUN],
		['bytes', DAWN_BYTES_RUN],
		['bfloat', DAWN_BFLOAT_RUN],
		['float', DAWN_FLOAT_RUN],
		['math', DAWN_MATH_RUN],
		['online', DAWN_ONLINE_RUN],
		['row', DAWN_ROW_RUN],
		['join', createDawnJoinRun(false)],
		['subgroup join', createDawnJoinRun(true)],
		['split', DAWN_SPLIT_RUN],
		['gated', DAWN_GATED_RUN],
		['mega', createDawnMegaRun(false)],
		['wide', createDawnWideRun(false)],
	] as const)('executes the %s run on a fake device without a failure', async ([, run]) => {
		const result = await executeDawnProgram(core, new WGSLCounter().device, run, [])
		expect(result.failure).toBeUndefined()
		expect(result.error).toBeUndefined()
		expect(result.batches).toHaveLength(run.batches.length)
	})
})

describe('DAWN_SLICE_RUN', () => {
	it('clears both buffers, copies three work slices into one readout range, and reads it once on a counting device', async () => {
		const counter = new WGSLCounter()
		const log: string[] = []
		const result = await executeDawnProgram(
			core,
			createDawnCounter(counter.device, log, ''),
			DAWN_SLICE_RUN,
			log,
		)
		expect(result.failure).toBeUndefined()
		const batch = requireValue(result.batches[0])
		const encoder = batch.calls.filter((call) => call.startsWith('encoder.'))
		expect(encoder).toStrictEqual([
			'encoder.clearBuffer',
			'encoder.clearBuffer',
			'encoder.beginComputePass',
			'encoder.copyBufferToBuffer',
			'encoder.copyBufferToBuffer',
			'encoder.copyBufferToBuffer',
			'encoder.copyBufferToBuffer',
			'encoder.finish',
		])
		// A counting device computes nothing, so the readout holds the three cleared work slices.
		expect(batch.reads).toStrictEqual([Array.from({ length: 16 }, () => 0)])
		// The session creates its uniform buffer first, so the run's buffers follow it.
		const [, work, readout] = counter.buffers
		expect(counter.clears.calls).toStrictEqual([
			[work, 0, 256],
			[readout, 0, 256],
		])
	})
})

describe('createDawnPrimitiveRun', () => {
	it('seeds one 256-byte values slot and reads at least 6 words', () => {
		const run = createDawnPrimitiveRun(DAWN_PLACE_RUN.program, [1, 2], [2, 1, 1], 2)
		expect(run.buffers).toStrictEqual([{ size: 256, words: [1, 2] }])
		expect(run.slots).toStrictEqual({ values: { buffer: 0, offset: 0, size: 256 } })
		expect(requireValue(run.batches[0]).reads).toStrictEqual([{ buffer: 0, offset: 0, count: 6 }])
	})
})

describe('createDawnProbeRun', () => {
	it('seeds one values slot of the given size, sets the subgroups option, and reads every word', () => {
		const run = createDawnProbeRun(DAWN_PLACE_RUN.program, [1, 2], [2, 1, 1], 2, 512, true)
		const batch = requireValue(run.batches[0])
		expect(run.options).toStrictEqual({ extensions: { subgroups: true } })
		expect(run.buffers).toStrictEqual([{ size: 512, words: [1, 2] }])
		expect(run.slots).toStrictEqual({ values: { buffer: 0, offset: 0, size: 512 } })
		expect(batch.steps).toStrictEqual([{ values: { length: 2 }, grid: [2, 1, 1] }])
		expect(batch.reads).toStrictEqual([{ buffer: 0, offset: 0, count: 128 }])
	})

	it('sizes each probe run to hold every region its program writes', () => {
		const runs = [
			[DAWN_BYTES_RUN, WGSL_BYTES_WORDS.length * 9],
			[DAWN_BFLOAT_RUN, WGSL_BFLOAT_WORDS.length * 3],
			[DAWN_FLOAT_RUN, WGSL_FLOAT_WORDS.length * 4],
			[DAWN_MATH_RUN, WGSL_MATH_VALUES.length * 5],
			[DAWN_ONLINE_RUN, 16],
			[DAWN_ROW_RUN, 256],
		] as const
		expect(
			runs.filter(([run, words]) => requireValue(run.buffers[0]).size < words * 4),
		).toStrictEqual([])
		expect(DAWN_ROW_RUN.program.entry.size).toStrictEqual([256, 1, 1])
		expect(createDawnWideRun(false).program.entry.size).toStrictEqual([256, 1, 1])
		expect(createDawnMegaRun(true).program.entry.size).toStrictEqual([64, 1, 1])
		expect(createDawnMegaRun(true).options).toStrictEqual({ extensions: { subgroups: true } })
	})
})

describe('createDawnTrigonometryRun', () => {
	it('seeds the angles, links no fragment, and holds both regions of 64 angles', () => {
		const angles = Array.from({ length: 64 }, (_, index) => index / 16)
		const run = createDawnTrigonometryRun(angles)
		expect(run.program.fragments).toStrictEqual([])
		expect(run.buffers).toStrictEqual([{ size: 1024, words: computeWGSLWords(angles) }])
		expect(requireValue(run.batches[0]).steps).toStrictEqual([
			{ values: { length: 64 }, grid: [1, 1, 1] },
		])
		expect(requireValue(run.buffers[0]).size).toBeGreaterThanOrEqual(angles.length * 3 * 4)
	})
})

describe('createDawnJoinRun', () => {
	it('seeds each case its flags, zeroed votes, and seeded marks over one workgroup per case', () => {
		const run = createDawnJoinRun(false)
		const count = WGSL_JOIN_CASES.length
		const [seed] = run.buffers
		const batch = requireValue(run.batches[0])
		expect(requireValue(seed).words).toStrictEqual([
			...WGSL_JOIN_CASES.flat(),
			...Array.from({ length: count * 2 }, () => 0),
			...Array.from({ length: count }, () => WGSL_JOIN_SEED),
		])
		expect(requireValue(seed).size).toBe(2048)
		expect(batch.steps).toStrictEqual([{ values: { length: count }, grid: [count, 1, 1] }])
		expect(createDawnJoinRun(true).options).toStrictEqual({ extensions: { subgroups: true } })
	})
})

describe('createDawnAddRun', () => {
	it('reads word 0 in the last batch alone', () => {
		const run = createDawnAddRun([[1, 2], []], { uniform: { size: 512 } })
		expect(run.batches.map((batch) => batch.reads.length)).toStrictEqual([0, 1])
		expect(requireValue(run.batches[0]).steps.map((step) => step.values)).toStrictEqual([
			{ count: 1 },
			{ count: 2 },
		])
		expect(run.options).toStrictEqual({ uniform: { size: 512 } })
	})
})

describe('createDawnWriteRun', () => {
	it('declares one batch whose write follows its first dispatches and whose read is word 0', () => {
		const run = createDawnWriteRun([1, 2, 3], 2, [100], 512)
		const batch = requireValue(run.batches[0])
		expect(run.batches).toHaveLength(1)
		expect(run.options).toStrictEqual({ uniform: { size: 512 } })
		expect(batch.steps.map((step) => step.values)).toStrictEqual([
			{ count: 1 },
			{ count: 2 },
			{ count: 3 },
		])
		expect(batch.write).toStrictEqual({ buffer: 0, offset: 0, words: [100], after: 2 })
		expect(batch.reads).toStrictEqual([{ buffer: 0, offset: 0, count: 1 }])
	})

	it('declares 300 dispatches adding 1 to 300 through a 32,768-byte slab for the long run', () => {
		const [batch] = DAWN_LONG_RUN.batches
		expect(requireValue(batch).steps.map((step) => step.values['count'])).toStrictEqual(
			Array.from({ length: 300 }, (_, index) => index + 1),
		)
		expect(DAWN_LONG_RUN.options).toStrictEqual({ uniform: { size: 32_768 } })
	})
})

describe('createDawnDiamondRun', () => {
	it('switches subgroups through the session option', () => {
		expect(createDawnDiamondRun(true).options).toStrictEqual({ extensions: { subgroups: true } })
		expect(createDawnComposedRun(false).options).toStrictEqual({ extensions: { subgroups: false } })
	})
})

describe('readDawnFaults', () => {
	it('reports each fault code and a live device after destroy', async () => {
		const counter = new WGSLCounter()
		const log: string[] = []
		const faults = await readDawnFaults(
			core,
			createDawnCounter(counter.device, log, ''),
			DAWN_FAULT_RUN,
			log,
		)
		expect(faults).toStrictEqual({
			second: 'VALIDATION',
			late: 'VALIDATION',
			aborted: 'ABORT',
			discarded: 'ABORT',
			alias: 'VALIDATION',
			status: 'destroyed',
			flight: [0, 0, 0, 0],
			prepare: 'DESTROYED',
			batch: 'DESTROYED',
			alive: [41, 0, 0, 0],
			calls: expect.any(Array),
		})
		expect(faults.calls).not.toContain('destroy')
	})
})

describe('renderDawnScenarios', () => {
	it('assigns each page function to a global of its own name', () => {
		const script = renderDawnScenarios()
		for (const install of DAWN_PAGE_FUNCTIONS) {
			expect(script).toContain(`globalThis[${JSON.stringify(install.name)}] = `)
		}
		const context = createContext({})
		runInContext(script, context)
		expect(runInContext('typeof readDawnFaults', context)).toBe('function')
		expect(runInContext('typeof createDawnCounter', context)).toBe('function')
	})
})

describe('createDawnCopyDispatch', () => {
	it('targets the given storage group beside the static uniform group', () => {
		expect(createDawnCopyDispatch(1)).toStrictEqual({
			bound: [
				{ group: 1, start: 0, length: 0 },
				{ group: 2, start: 0, length: 0 },
			],
			grid: [1, 1, 1],
		})
	})
})

describe('createDawnCopyPlan', () => {
	it('binds two storage regions, one uniform group, and two trailing word reads', () => {
		const plan = createDawnCopyPlan([{ writes: [], dispatches: [createDawnCopyDispatch(0)] }])
		expect(plan.groups).toHaveLength(3)
		expect(plan.reads).toHaveLength(2)
		expect(plan.submissions).toHaveLength(1)
	})
})

describe('createDawnPairPlan', () => {
	it('binds one buffer when count is 1 and distinct buffers when count exceeds 1', () => {
		const single = createDawnPairPlan([{ size: 512, usage: WGSL_STORAGE_USAGE }], 1)
		const split = createDawnPairPlan(
			[
				{ size: 512, usage: WGSL_STORAGE_USAGE },
				{ size: 512, usage: WGSL_STORAGE_USAGE },
			],
			2,
		)
		expect(single.groups[0]?.entries.map((entry) => entry.buffer)).toStrictEqual([0, 0])
		expect(split.groups[0]?.entries.map((entry) => entry.buffer)).toStrictEqual([0, 1])
	})
})

describe('buildDawnCore', () => {
	it(
		'defines the core global in a context that holds no Node global',
		{ timeout: 60_000 },
		async () => {
			const context = createContext({})
			runInContext(await buildDawnCore(), context)
			expect(runInContext('typeof process', context)).toBe('undefined')
			expect(
				runInContext(
					`${DAWN_CORE}.createWGSLStruct('Shape', { count: 'u32', scale: 'f32' }).size`,
					context,
				),
			).toBe(8)
			expect(runInContext(`${DAWN_CORE}.WGSL_USAGE.uniform`, context)).toBe(64)
		},
	)
})

describe('DAWN_VALID_CODE, DAWN_INVALID_CODE, and createDawnEntryPlan', () => {
	it('declares valid and invalid smoke shaders and builds the probe (a) entry plan', () => {
		expect(DAWN_VALID_CODE).toContain('@compute @workgroup_size(1, 1, 1)')
		expect(DAWN_INVALID_CODE).toContain('let value: u32 = 1.5;')
		const plan = createDawnEntryPlan(DAWN_VALID_CODE)
		expect(plan.code).toBe(DAWN_VALID_CODE)
		expect(plan.buffers).toHaveLength(3)
		expect(plan.groups).toHaveLength(2)
		expect(plan.submissions[0]?.dispatches[0]?.grid).toStrictEqual([2, 2, 1])
	})
})
