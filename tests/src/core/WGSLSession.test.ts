import {
	collectWGSLSections,
	createWGSLFragment,
	createWGSLProgram,
	createWGSLSession,
	isWGSLError,
	WGSL_HALF,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
	WGSL_USAGE,
	WGSLSession,
} from '@src/core'
import { createRecorder, requireValue, waitForCondition, waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	WGSL_BROKEN_MARKER,
	WGSL_BROKEN_PROGRAM,
	WGSL_COPY_PROGRAM,
	WGSL_COUNT_SHAPE,
	WGSL_FILL_PROGRAM,
	WGSL_HALF_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSL_SUM_PROGRAM,
	WGSLCounter,
} from '../../setup.js'

const MARKED_FRAGMENT = createWGSLFragment({
	name: 'marked',
	source: ['fn marked(value: u32) -> u32 {', '\treturn value + 1u;', '}'].join('\n'),
})
const MARKED_PROGRAM = createWGSLProgram({
	name: 'marking',
	entry: {
		name: 'main',
		size: [1, 1, 1],
		source: ['\tlet value = marked(shape.count);', '\tdestination[0] = value;'].join('\n'),
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [MARKED_FRAGMENT],
})
const MARKED_SECTIONS = collectWGSLSections(MARKED_PROGRAM, { f16: false, subgroups: false })
const MARKED_FRAGMENT_LINE = requireValue(
	MARKED_SECTIONS.find((section) => section.role === 'fragment'),
).line
const MARKED_ENTRY_LINE = requireValue(
	MARKED_SECTIONS.find((section) => section.role === 'entry'),
).line
const MARKED_LAST_LINE = requireValue(MARKED_SECTIONS.at(-1)).end
const BROKEN_MESSAGE = Object.freeze({
	type: 'error',
	lineNum: 17,
	linePos: 6,
	length: 3,
	offset: 0,
	message: "cannot initialize let of type 'u32' with value of type 'abstract-float'",
} as const)

describe('WGSLSession', () => {
	it('creates its uniform buffer and uniform layout and borrows the device', () => {
		const counter = new WGSLCounter()
		const session = new WGSLSession(counter.device, { uniform: { size: 1024 } })
		const [uniform] = counter.buffers
		expect(session.device).toBe(counter.device)
		expect(session.status).toBe('open')
		expect(requireValue(uniform).size).toBe(1024)
		expect(requireValue(uniform).usage).toBe(WGSL_USAGE.uniform | WGSL_USAGE.destination)
		expect(counter.count('createBindGroupLayout')).toBe(1)
	})

	it('activates an extension the device reports unless the option switches it off', () => {
		const features = ['shader-f16', 'subgroups']
		expect(new WGSLSession(new WGSLCounter({ features }).device).extensions).toStrictEqual({
			f16: true,
			subgroups: true,
		})
		expect(
			new WGSLSession(new WGSLCounter({ features }).device, { extensions: { f16: false } })
				.extensions,
		).toStrictEqual({
			f16: false,
			subgroups: true,
		})
		expect(
			new WGSLSession(new WGSLCounter().device, { extensions: { subgroups: true } }).extensions,
		).toStrictEqual({
			f16: false,
			subgroups: false,
		})
	})

	it.for([
		{ label: 'a non-record options value', raw: 'bad' },
		{ label: 'a non-record extensions group', raw: { extensions: 'bad' } },
		{ label: 'a non-record uniform group', raw: { uniform: 128 } },
		{ label: 'an unknown top-level key', raw: { extra: true } },
		{ label: 'an unknown extensions key', raw: { extensions: { atomic: true } } },
		{ label: 'an unknown uniform key', raw: { uniform: { align: 256 } } },
		{ label: 'a non-boolean extension flag', raw: { extensions: { f16: 1 } } },
		{ label: 'a null uniform size', raw: { uniform: { size: null } } },
	])('refuses $label with ARGUMENT and a cause error', ({ raw }) => {
		const counter = new WGSLCounter()
		expect(() => Reflect.construct(WGSLSession, [counter.device, raw])).toThrow(
			expect.objectContaining({
				name: 'WGSLError',
				code: 'ARGUMENT',
				cause: expect.any(Error),
			}),
		)
		expect(counter.count('createBuffer')).toBe(0)
	})

	it.for([0, -4, 6, 3.5, Number.NaN])(
		'refuses an invalid uniform size %s with ARGUMENT',
		(size) => {
			const counter = new WGSLCounter()
			expect(() => createWGSLSession(counter.device, { uniform: { size } })).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { size } }),
			)
			expect(counter.count('createBuffer')).toBe(0)
		},
	)

	it('`prepare` returns one pipeline for identical text and compiles it once, concurrent or warm', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const [first, second] = await Promise.all([
			session.prepare(WGSL_FILL_PROGRAM),
			session.prepare(WGSL_FILL_PROGRAM),
		])
		const warm = await session.prepare(WGSL_FILL_PROGRAM)
		expect(requireValue(second).pipeline).toBe(requireValue(first).pipeline)
		expect(warm.pipeline).toBe(requireValue(first).pipeline)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(1)
		const other = await session.prepare(WGSL_COPY_PROGRAM)
		expect(other.pipeline).not.toBe(warm.pipeline)
		expect(counter.count('createShaderModule')).toBe(2)
	})

	it('`prepare` evicts a pending pipeline whose creation fails other than COMPILE, so a retry compiles again', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		counter.refuse('The pipeline layout does not match.')
		await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({
			code: 'VALIDATION',
			context: { name: 'fill' },
		})
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		expect(statement.program).toBe(WGSL_FILL_PROGRAM)
		expect(counter.count('createShaderModule')).toBe(2)
		expect(session.status).toBe('open')
	})

	it('`prepare` rejects a module the device refuses with VALIDATION and evicts it', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { error: 'Invalid ShaderModule.' })
		const session = createWGSLSession(counter.device)
		await expect(session.prepare(WGSL_BROKEN_PROGRAM)).rejects.toMatchObject({
			code: 'VALIDATION',
			context: { name: 'broken', message: 'Invalid ShaderModule.' },
		})
		await expect(session.prepare(WGSL_BROKEN_PROGRAM)).rejects.toMatchObject({ code: 'VALIDATION' })
		expect(counter.count('createShaderModule')).toBe(2)
		expect(counter.count('createComputePipelineAsync')).toBe(0)
	})

	it('`prepare` caches a COMPILE rejection carrying its line and column and stays open', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { messages: [BROKEN_MESSAGE] })
		const session = createWGSLSession(counter.device)
		const first = await session.prepare(WGSL_BROKEN_PROGRAM).then(
			() => undefined,
			(error: unknown) => error,
		)
		const second = await session.prepare(WGSL_BROKEN_PROGRAM).then(
			() => undefined,
			(error: unknown) => error,
		)
		expect(first).toMatchObject({
			code: 'COMPILE',
			context: { name: 'broken', line: 17, column: 6, message: BROKEN_MESSAGE.message },
		})
		expect(second).toBe(first)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(session.status).toBe('open')
		await expect(session.prepare(WGSL_FILL_PROGRAM)).resolves.toHaveProperty('pipeline')
	})

	it('renders the marked program with its fragment at line 17 and its entry at line 21', () => {
		expect(
			MARKED_SECTIONS.map((section) => [section.role, section.line, section.end]),
		).toStrictEqual([
			['struct', 1, 3],
			['dispatch', 5, 8],
			['invocation', 10, 12],
			['bindings', 14, 15],
			['fragment', 17, 19],
			['entry', 21, 25],
		])
	})

	it.for([
		{
			label: 'a fragment line',
			line: MARKED_FRAGMENT_LINE + 1,
			located: { role: 'fragment', local: 2, fragment: 'marked' },
		},
		{
			label: 'a fragment first line',
			line: MARKED_FRAGMENT_LINE,
			located: { role: 'fragment', local: 1, fragment: 'marked' },
		},
		{ label: 'an entry line', line: MARKED_ENTRY_LINE + 2, located: { role: 'entry', local: 3 } },
		{ label: 'the last line', line: MARKED_LAST_LINE, located: { role: 'entry', local: 5 } },
		{ label: 'a struct line', line: 1, located: { role: 'struct', local: 1 } },
		{ label: 'a bindings line', line: 15, located: { role: 'bindings', local: 2 } },
		{ label: 'line 0', line: 0, located: {} },
		{ label: 'a blank separator line', line: MARKED_FRAGMENT_LINE - 1, located: {} },
		{ label: 'a line past the text', line: MARKED_LAST_LINE + 1, located: {} },
	])(
		'`prepare` attributes a COMPILE error on $label to its section, keeping the name, line, column, and message',
		async ({ line, located }) => {
			const counter = new WGSLCounter()
			counter.shader('fn marked(', {
				messages: [
					{ type: 'error', lineNum: line, linePos: 4, length: 1, offset: 0, message: 'refused' },
				],
			})
			const session = createWGSLSession(counter.device)
			const error = await session.prepare(MARKED_PROGRAM).then(
				() => undefined,
				(caught: unknown) => caught,
			)
			expect(error).toMatchObject({ name: 'WGSLError', code: 'COMPILE' })
			expect(isWGSLError(error) ? error.context : undefined).toStrictEqual({
				name: 'marking',
				line,
				column: 4,
				message: 'refused',
				...located,
			})
			const within = `line ${line}, column 4 in the fragment`
			expect(isWGSLError(error) && error.message.includes(within)).toBe(
				Object.hasOwn(located, 'fragment'),
			)
			expect(session.status).toBe('open')
		},
	)

	it('`prepare` attributes a device error to its own module when two prepares run concurrently', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { error: 'Invalid ShaderModule.' })
		const session = createWGSLSession(counter.device)
		const [clean, broken] = await Promise.allSettled([
			session.prepare(WGSL_FILL_PROGRAM),
			session.prepare(WGSL_BROKEN_PROGRAM),
		])
		const [late, early] = await Promise.allSettled([
			session.prepare(WGSL_COPY_PROGRAM),
			session.prepare(WGSL_BROKEN_PROGRAM),
		])
		expect(clean?.status).toBe('fulfilled')
		expect(broken).toMatchObject({
			status: 'rejected',
			reason: { code: 'VALIDATION', context: { name: 'broken' } },
		})
		expect(late?.status).toBe('fulfilled')
		expect(early).toMatchObject({ status: 'rejected', reason: { code: 'VALIDATION' } })
	})

	it("`prepare` refuses a workgroup or a slot count past the device's limits with LIMIT", async () => {
		const narrow = createWGSLSession(
			new WGSLCounter({ limits: { maxComputeInvocationsPerWorkgroup: 32 } }).device,
		)
		await expect(narrow.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'fill', size: [64, 1, 1] },
		})
		const counter = new WGSLCounter({ limits: { maxStorageBuffersPerShaderStage: 1 } })
		await expect(
			createWGSLSession(counter.device).prepare(WGSL_COPY_PROGRAM),
		).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'copy', count: 2, limit: 1 },
		})
		expect(counter.count('createShaderModule')).toBe(0)
	})

	it('`prepare` renders each primitive with its default body when subgroups are off', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		await session.prepare(WGSL_PLACE_PROGRAM)
		await session.prepare(WGSL_SUM_PROGRAM)
		await session.prepare(WGSL_PEAK_PROGRAM)
		await session.prepare(WGSL_HALF_PROGRAM)
		const codes = counter.shaders.calls.map(([code]) => code)
		expect(codes).toHaveLength(4)
		expect(requireValue(codes[0])).toContain(WGSL_PLACE.source)
		expect(requireValue(codes[1])).toContain(WGSL_SUM.source)
		expect(requireValue(codes[2])).toContain(WGSL_PEAK.source)
		expect(requireValue(codes[3])).toContain(WGSL_HALF.source)
		expect(codes.some((code) => code.includes('enable '))).toBe(false)
	})

	it('`prepare` renders the subgroups variants of WGSL_SUM and WGSL_PEAK when the device reports subgroups', async () => {
		const counter = new WGSLCounter({ features: ['subgroups'] })
		const session = createWGSLSession(counter.device)
		await session.prepare(WGSL_SUM_PROGRAM)
		await session.prepare(WGSL_PEAK_PROGRAM)
		await session.prepare(WGSL_HALF_PROGRAM)
		const [sum, peak, half] = counter.shaders.calls.map(([code]) => code)
		expect(requireValue(sum).startsWith('enable subgroups;\n')).toBe(true)
		expect(sum).toContain(requireValue(WGSL_SUM.variant).source)
		expect(sum).not.toContain(WGSL_SUM.source)
		expect(peak).toContain(requireValue(WGSL_PEAK.variant).source)
		expect(peak).toContain('@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(half).not.toContain('enable ')
	})

	it('`batch` refuses a second open batch with VALIDATION and frees the slot on submit and abort', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const first = session.batch()
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'VALIDATION' }))
		first.submit()
		const second = session.batch()
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'VALIDATION' }))
		second.abort()
		expect(session.batch().submitted).toBe(false)
		await first.execute()
	})

	it('leases staging buffers, trims the idle pool to 2, and destroys the excess after the device finishes', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const first = session.batch()
		const reads = [0, 64, 128, 192].map((offset) => first.read(source, offset, 64))
		first.submit()
		counter.hold()
		await first.execute()
		const ranges = await Promise.all(reads)
		const staging = counter.buffers.filter((buffer) => buffer.label === 'wgsl staging')
		expect(staging).toHaveLength(4)
		expect(new Set(ranges).size).toBe(4)
		// Retirement waits on onSubmittedWorkDone, which the hold parks, so no staging buffer is destroyed yet.
		await waitForDelay()
		expect(staging.filter((buffer) => buffer.destroyed)).toHaveLength(0)
		counter.release()
		await waitForCondition(
			'two staging buffers destroyed',
			() => staging.filter((buffer) => buffer.destroyed).length === 2,
		)
		const kept = staging.filter((buffer) => !buffer.destroyed)
		expect(kept.every((buffer) => buffer.mapState === 'unmapped')).toBe(true)
		counter.clear()
		const second = session.batch()
		const again = [0, 64, 128, 192].map((offset) => second.read(source, offset, 64))
		await second.execute()
		expect((await Promise.all(again)).map((range) => range.byteLength)).toStrictEqual([
			64, 64, 64, 64,
		])
		expect(counter.count('createBuffer')).toBe(2)
		const targets = counter.copies.calls.map(([, , destination]) => destination)
		expect(targets.filter((target) => kept.some((buffer) => buffer === target))).toHaveLength(2)
	})

	it.for([
		{ filter: 'validation', message: 'The bind group is invalid.' },
		{ filter: 'out-of-memory', message: 'The device ran out of memory.' },
	] as const)(
		'moves to failed with VALIDATION when a submitted batch raises a $filter error',
		async ({ filter, message }) => {
			const counter = new WGSLCounter()
			const session = createWGSLSession(counter.device)
			const batch = session.batch()
			counter.raise(filter, message)
			const failure = await batch.execute().then(
				() => undefined,
				(error: unknown) => error,
			)
			expect(failure).toMatchObject({ code: 'VALIDATION', context: { filter, message } })
			expect(session.status).toBe('failed')
			expect(() => session.batch()).toThrow(
				expect.objectContaining({ code: 'VALIDATION', context: { filter, message } }),
			)
			await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toBe(failure)
		},
	)

	it('moves to failed with HOST when the device is lost', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		counter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await waitForCondition('the session fails', () => session.status === 'failed')
		expect(() => session.batch()).toThrow(
			expect.objectContaining({
				code: 'HOST',
				context: { reason: 'unknown', message: 'The adapter reset.' },
			}),
		)
	})

	it('`destroy` reports destroyed at once and waits for submitted work before releasing its buffers', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const owned = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer: owned } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const bytes = batch.read(owned, 0, 16)
		counter.hold()
		batch.submit()
		const finished = createRecorder<readonly []>()
		const ending = session.destroy().then(finished.handler)
		expect(session.status).toBe('destroyed')
		// Destroy waits on the submitted batch, whose completion the hold parks, so a yield shows it still waits.
		await waitForDelay()
		expect(finished.count).toBe(0)
		const [uniform] = counter.buffers
		expect(requireValue(uniform).destroyed).toBe(false)
		counter.release()
		await ending
		expect(finished.count).toBe(1)
		expect((await bytes).byteLength).toBe(16)
		expect(requireValue(uniform).destroyed).toBe(true)
		expect(
			counter.buffers
				.filter((buffer) => buffer.label === 'wgsl staging')
				.every((buffer) => buffer.destroyed),
		).toBe(true)
		expect(owned.destroyed).toBe(false)
		expect(counter.count('destroy')).toBe(0)
	})

	it('`destroy` aborts the open batch, returns one promise, and refuses later calls with DESTROYED', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const pending = session.batch().read(source, 0, 16)
		const ending = session.destroy()
		expect(session.destroy()).toBe(ending)
		await ending
		await expect(pending).rejects.toMatchObject({ code: 'ABORT' })
		expect(counter.count('queue.submit')).toBe(0)
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'DESTROYED' }))
		await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({ code: 'DESTROYED' })
		expect(session.status).toBe('destroyed')
	})

	it.for([
		{ label: 'a non-record trace group', options: { trace: 'pass' } },
		{ label: 'an unknown key inside trace', options: { trace: { mode: 'pass', extra: 1 } } },
		{ label: 'an unknown trace mode', options: { trace: { mode: 'full' } } },
		{ label: 'a non-number trace capacity', options: { trace: { capacity: '16' } } },
		{ label: 'a zero trace capacity', options: { trace: { capacity: 0 } } },
		{ label: 'a negative trace capacity', options: { trace: { capacity: -4 } } },
		{ label: 'a fractional trace capacity', options: { trace: { capacity: 4.5 } } },
		{ label: 'a trace capacity above 2048', options: { trace: { capacity: 2049 } } },
	])('refuses $label with ARGUMENT', ({ options }) => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		expect(() => Reflect.construct(WGSLSession, [counter.device, options])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
		expect(counter.queries).toHaveLength(0)
	})

	it('creates and destroys one timestamp query set and resolve buffer only when traced on a timestamp device', async () => {
		const offCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const offSession = createWGSLSession(offCounter.device, { trace: { mode: 'off', capacity: 8 } })
		expect(offCounter.queries).toHaveLength(0)
		expect(offCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')).toHaveLength(0)
		await offSession.destroy()

		const plainCounter = new WGSLCounter()
		const plainSession = createWGSLSession(plainCounter.device, {
			trace: { mode: 'pass', capacity: 8 },
		})
		expect(plainCounter.queries).toHaveLength(0)
		expect(plainCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')).toHaveLength(0)
		await plainSession.destroy()

		const timedCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const timedSession = createWGSLSession(timedCounter.device, {
			trace: { mode: 'pass', capacity: 8 },
		})
		expect(timedCounter.queries).toHaveLength(1)
		expect(timedCounter.queries[0]?.count).toBe(16)
		const resolveBuffers = timedCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')
		expect(resolveBuffers).toHaveLength(1)
		expect(resolveBuffers[0]?.size).toBe(128)
		expect(resolveBuffers[0]?.usage).toBe(WGSL_USAGE.query | WGSL_USAGE.source)
		await timedSession.destroy()
		expect(timedCounter.count('query.destroy')).toBe(1)
		expect(resolveBuffers[0]?.destroyed).toBe(true)
	})

	it('updates session.trace to the last settled traced batch and keeps it past destroy', async () => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		expect(session.trace).toBeUndefined()

		const first = session.batch()
		first.encode(binding, { count: 1 }, [1, 1, 1])
		await first.execute()
		const firstTrace = requireValue(session.trace, 'first session trace')
		expect(first.trace).toBe(firstTrace)
		expect(firstTrace.dispatches).toBe(1)

		const second = session.batch()
		second.encode(binding, { count: 1 }, [1, 1, 1])
		second.encode(binding, { count: 2 }, [1, 1, 1])
		await second.execute()
		const secondTrace = requireValue(session.trace, 'second session trace')
		expect(second.trace).toBe(secondTrace)
		expect(secondTrace.dispatches).toBe(2)

		await session.destroy()
		expect(session.trace).toBe(secondTrace)
	})

	it('`destroy` destroys all leased staging buffers above the pool cap after submitted reads finish', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const owned = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer: owned } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const first = batch.read(owned, 0, 16)
		const second = batch.read(owned, 16, 16)
		const third = batch.read(owned, 32, 16)
		counter.hold()
		batch.submit()
		const ending = session.destroy()
		await waitForDelay()
		counter.release()
		await ending
		const staging = counter.buffers.filter((buffer) => buffer.label === 'wgsl staging')
		expect(staging).toHaveLength(3)
		expect(staging.every((buffer) => buffer.destroyed)).toBe(true)
		expect((await first).byteLength).toBe(16)
		expect((await second).byteLength).toBe(16)
		expect((await third).byteLength).toBe(16)
	})
})
