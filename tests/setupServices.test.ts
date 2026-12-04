import { requireValue } from '@orkestrel/test'
import { renderWGSLProgram } from '@src/core'
import { createContext, runInContext } from 'node:vm'
import { describe, expect, it } from 'vitest'
import {
	buildDawnCore,
	createDawnAliasPlan,
	createDawnEntryProgram,
	createDawnMergePlan,
	createDawnOffsetPlan,
	createDawnReusePlan,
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
	it('returns the chromium channel in headless mode with the WebGPU argument by default', () => {
		expect(resolveDawnLaunch({})).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu'],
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
			args: ['--enable-unsafe-webgpu'],
			executablePath: '/opt/chromium/chrome',
		})
	})

	it('returns PLAYWRIGHT_CHANNEL when no executable path is set', () => {
		expect(resolveDawnLaunch({ PLAYWRIGHT_CHANNEL: 'msedge' })).toStrictEqual({
			headless: true,
			args: ['--enable-unsafe-webgpu'],
			channel: 'msedge',
		})
	})

	it('ignores empty overrides', () => {
		expect(
			resolveDawnLaunch({ PLAYWRIGHT_EXECUTABLE_PATH: '', PLAYWRIGHT_CHANNEL: '' }),
		).toStrictEqual({ headless: true, args: ['--enable-unsafe-webgpu'], channel: 'chromium' })
	})
})

describe('createDawnEntryProgram', () => {
	it('renders the S13 builtins and no subgroup builtin with subgroups off', () => {
		const code = renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.plain)
		expect(code).toContain('\t@builtin(local_invocation_index) local_invocation_index: u32,')
		expect(code).toContain('\t@builtin(workgroup_id) workgroup_id: vec3u,')
		expect(code).toContain('\t@builtin(num_workgroups) num_workgroups: vec3u,')
		expect(code).toContain('fn lane(invocation: Invocation) -> u32 {\n\treturn 0u;\n}')
		expect(code).not.toContain('enable subgroups;')
		expect(code).not.toContain('subgroup_size')
	})

	it('renders enable subgroups and both subgroup builtins with subgroups on', () => {
		const code = renderWGSLProgram(createDawnEntryProgram(), DAWN_ENTRY_EXTENSIONS.subgroups)
		expect(code.startsWith('enable subgroups;\n')).toBe(true)
		expect(code).toContain('\t@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(code).toContain('\t@builtin(subgroup_size) subgroup_size: u32,')
		expect(code).toContain('(invocation.subgroup_size << 16u) | invocation.subgroup_invocation_id')
		expect(code).toContain('fn place(invocation: Invocation) -> u32 {')
	})
})

describe('createDawnRouteProgram', () => {
	it('declares an 8-byte Shape uniform at group 1 and an f32 destination at group 0', () => {
		const program = createDawnRouteProgram()
		const code = renderWGSLProgram(program, DAWN_ENTRY_EXTENSIONS.plain)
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
