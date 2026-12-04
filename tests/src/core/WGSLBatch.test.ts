import { createWGSLSession, WGSL_USAGE, WGSLBatch } from '@src/core'
import { createRecorder, requireValue, waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	WGSL_COPY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSLCounter,
} from '../../setup.js'

describe('WGSLBatch', () => {
	it('`encode` keeps one pass and skips a repeated setPipeline and setBindGroup(0) while moving the uniform offset', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.clear()
		const batch = session.batch()
		expect(batch).toBeInstanceOf(WGSLBatch)
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.encode(binding, { count: 2 }, [2, 1, 1])
		batch.encode(binding, { count: 3 }, [3, 1, 1])
		expect(counter.count('encoder.beginComputePass')).toBe(1)
		expect(counter.count('pass.setPipeline')).toBe(1)
		expect(
			counter.bindings.calls.map(([index, group, offsets]) => [index, group, offsets]),
		).toStrictEqual([
			[0, binding.group, []],
			[1, statement.uniform, [0]],
			[1, statement.uniform, [256]],
			[1, statement.uniform, [512]],
		])
		expect(counter.dispatches.calls).toStrictEqual([
			[1, 1, 1],
			[2, 1, 1],
			[3, 1, 1],
		])
		batch.abort()
	})

	it('`encode` sets the pipeline and storage group again when the statement or binding changes', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const fill = await session.prepare(WGSL_FILL_PROGRAM)
		const copy = await session.prepare(WGSL_COPY_PROGRAM)
		const first = counter.buffer({ size: 512, usage: WGSL_STORAGE_USAGE })
		const second = counter.buffer({ size: 512, usage: WGSL_STORAGE_USAGE })
		const left = fill.bind({ destination: { buffer: first } })
		const right = fill.bind({ destination: { buffer: second } })
		const moved = copy.bind({ source: { buffer: first }, destination: { buffer: second } })
		counter.clear()
		const batch = session.batch()
		batch.encode(left, { count: 1 }, [1, 1, 1])
		batch.encode(right, { count: 1 }, [1, 1, 1])
		batch.encode(moved, { count: 1 }, [1, 1, 1])
		batch.encode(moved, { count: 1 }, [1, 1, 1])
		expect(counter.count('pass.setPipeline')).toBe(2)
		expect(
			counter.bindings.calls.filter(([index]) => index === 0).map(([, group]) => group),
		).toStrictEqual([left.group, right.group, moved.group])
		expect(counter.count('pass.dispatchWorkgroups')).toBe(4)
		batch.abort()
	})

	it('`encode` flushes the batch when the slab is full and continues on a fresh encoder', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { uniform: { size: 512 } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		expect(counter.count('queue.submit')).toBe(0)
		batch.encode(binding, { count: 3 }, [1, 1, 1])
		expect(counter.count('queue.submit')).toBe(1)
		expect(counter.count('queue.writeBuffer')).toBe(1)
		expect(counter.count('createCommandEncoder')).toBe(2)
		expect(counter.count('pass.setPipeline')).toBe(2)
		expect(
			counter.bindings.calls.filter(([index]) => index === 1).map(([, , offsets]) => offsets),
		).toStrictEqual([[0], [256], [0]])
		await batch.execute()
		expect(counter.count('queue.submit')).toBe(2)
		expect(counter.count('queue.writeBuffer')).toBe(2)
	})

	it('creates no buffer, bind group, module, or pipeline across 1,000 warm encode calls and their submit', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		const warm = session.batch()
		warm.encode(binding, { count: 0 }, [1, 1, 1])
		await warm.execute()
		const steps = Array.from({ length: 1_000 }, (_, index) => index)
		counter.clear()
		const batch = session.batch()
		for (const index of steps) batch.encode(binding, { count: index }, [1, 1, 1])
		batch.submit()
		await batch.execute()
		expect(counter.count('createBuffer')).toBe(0)
		expect(counter.count('createBindGroup')).toBe(0)
		expect(counter.count('createBindGroupLayout')).toBe(0)
		expect(counter.count('createPipelineLayout')).toBe(0)
		expect(counter.count('createShaderModule')).toBe(0)
		expect(counter.count('createComputePipeline')).toBe(0)
		expect(counter.count('createComputePipelineAsync')).toBe(0)
		expect(counter.count('pass.dispatchWorkgroups')).toBe(1_000)
		// The default 65,536-byte slab holds 256 dispatches at a 256-byte alignment, so 1,000 dispatches flush 3 times before the final submit.
		expect(counter.count('queue.submit')).toBe(4)
		expect(counter.count('queue.writeBuffer')).toBe(4)
	})

	it('`read` ends the open pass before its copy and opens a fresh pass for the next encode', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const bytes = batch.read(buffer, 0, 16)
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		const order = counter.calls.calls
			.map(([method]) => method)
			.filter((method) => method.startsWith('pass.') || method.startsWith('encoder.'))
		expect(order).toStrictEqual([
			'encoder.beginComputePass',
			'pass.setPipeline',
			'pass.setBindGroup',
			'pass.setBindGroup',
			'pass.dispatchWorkgroups',
			'pass.end',
			'encoder.copyBufferToBuffer',
			'encoder.beginComputePass',
			'pass.setPipeline',
			'pass.setBindGroup',
			'pass.setBindGroup',
			'pass.dispatchWorkgroups',
		])
		await batch.execute()
		expect((await bytes).byteLength).toBe(16)
	})

	it('`read` resolves to a caller-owned copy of the bytes after submission', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set(Uint8Array.from(new Uint8Array(Uint32Array.from([7, 8, 9, 10]).buffer)), 64)
		const batch = session.batch()
		const bytes = batch.read(buffer, 64, 16)
		await batch.execute()
		const range = await bytes
		const staging = requireValue(
			counter.buffers.find((candidate) => candidate.label === 'wgsl staging'),
		)
		const [mapped] = requireValue(staging.ranges.calls[0])
		expect(Array.from(new Uint32Array(range))).toStrictEqual([7, 8, 9, 10])
		expect(range).not.toBe(mapped)
		expect(mapped.detached).toBe(true)
		new Uint32Array(range).fill(0)
		expect(Array.from(new Uint32Array(buffer.bytes.buffer, 64, 4))).toStrictEqual([7, 8, 9, 10])
		expect(counter.copies.calls).toStrictEqual([[buffer, 64, staging, 0, 16]])
	})

	it.for([
		{
			offset: 0,
			size: 16,
			usage: WGSL_USAGE.storage,
			condition: 'a buffer without the source usage',
		},
		{ offset: 2, size: 16, usage: WGSL_STORAGE_USAGE, condition: 'an offset off a multiple of 4' },
		{ offset: 0, size: 2, usage: WGSL_STORAGE_USAGE, condition: 'a size under 4' },
		{ offset: 0, size: 6, usage: WGSL_STORAGE_USAGE, condition: 'a size off a multiple of 4' },
		{
			offset: 240,
			size: 32,
			usage: WGSL_STORAGE_USAGE,
			condition: "a range past the buffer's end",
		},
	])('`read` refuses $condition with ARGUMENT', async ({ offset, size, usage }) => {
		const counter = new WGSLCounter()
		const batch = createWGSLSession(counter.device).batch()
		const buffer = counter.buffer({ size: 256, usage })
		expect(() => batch.read(buffer, offset, size)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		batch.abort()
	})

	it('`copy` ends the open pass before its copy and opens a fresh pass for the next encode', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const spare = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.copy({ buffer, offset: 16 }, { buffer: spare, offset: 64 }, 32)
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		batch.encode(binding, { count: 3 }, [1, 1, 1])
		const order = counter.calls.calls
			.map(([method]) => method)
			.filter((method) => method.startsWith('pass.') || method.startsWith('encoder.'))
		expect(order).toStrictEqual([
			'encoder.beginComputePass',
			'pass.setPipeline',
			'pass.setBindGroup',
			'pass.setBindGroup',
			'pass.dispatchWorkgroups',
			'pass.end',
			'encoder.copyBufferToBuffer',
			'encoder.beginComputePass',
			'pass.setPipeline',
			'pass.setBindGroup',
			'pass.setBindGroup',
			'pass.dispatchWorkgroups',
			'pass.setBindGroup',
			'pass.dispatchWorkgroups',
		])
		expect(counter.copies.calls).toStrictEqual([[buffer, 16, spare, 64, 32]])
		await batch.execute()
		expect(counter.count('queue.submit')).toBe(1)
	})

	it('`copy` defaults both offsets to 0 and moves the bytes after submission without changing its slices', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const destination = counter.buffer({ size: 128, usage: WGSL_STORAGE_USAGE })
		source.bytes.set(new Uint8Array(Uint32Array.from([5, 6, 7, 8]).buffer))
		const from = Object.freeze({ buffer: source })
		const to = Object.freeze({ buffer: destination, offset: 32 })
		const batch = session.batch()
		batch.copy(from, { buffer: destination }, 8)
		batch.copy(from, to, 16)
		await batch.execute()
		expect(counter.copies.calls).toStrictEqual([
			[source, 0, destination, 0, 8],
			[source, 0, destination, 32, 16],
		])
		expect(Array.from(new Uint32Array(destination.bytes.buffer, 0, 12))).toStrictEqual([
			5, 6, 0, 0, 0, 0, 0, 0, 5, 6, 7, 8,
		])
		expect(from).toStrictEqual({ buffer: source })
		expect(to).toStrictEqual({ buffer: destination, offset: 32 })
		expect(counter.count('encoder.beginComputePass')).toBe(0)
	})

	it('`copy` lets several dispatch slices land in one readout buffer that one read returns', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const work = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const readout = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		work.bytes.set(new Uint8Array(Uint32Array.from([1, 2, 3, 4]).buffer), 0)
		work.bytes.set(new Uint8Array(Uint32Array.from([9, 10, 11, 12]).buffer), 128)
		const binding = statement.bind({ destination: { buffer: work } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.copy({ buffer: work }, { buffer: readout }, 16)
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		batch.copy({ buffer: work, offset: 128 }, { buffer: readout, offset: 16 }, 16)
		const bytes = batch.read(readout, 0, 32)
		await batch.execute()
		expect(Array.from(new Uint32Array(await bytes))).toStrictEqual([1, 2, 3, 4, 9, 10, 11, 12])
		expect(counter.count('encoder.beginComputePass')).toBe(2)
		expect(counter.count('pass.end')).toBe(2)
		expect(counter.count('queue.submit')).toBe(1)
	})

	it('`clear` zeroes the whole buffer by default and an explicit range otherwise, outside any compute pass', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const whole = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const part = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const tail = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		for (const buffer of [whole, part, tail]) buffer.bytes.fill(0xff)
		const binding = statement.bind({ destination: { buffer: whole } })
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.clear(whole)
		batch.clear(part, 16, 8)
		batch.clear(tail, 48)
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		await batch.execute()
		expect(counter.clears.calls).toStrictEqual([
			[whole, 0, 64],
			[part, 16, 8],
			[tail, 48, 16],
		])
		expect(whole.bytes.every((byte) => byte === 0)).toBe(true)
		expect(
			Array.from(part.bytes).map((byte, index) => (index >= 16 && index < 24 ? byte : 1)),
		).toStrictEqual(Array.from({ length: 64 }, (_, index) => (index >= 16 && index < 24 ? 0 : 1)))
		expect(part.bytes[15]).toBe(0xff)
		expect(part.bytes[24]).toBe(0xff)
		expect(tail.bytes[47]).toBe(0xff)
		expect(tail.bytes.subarray(48).every((byte) => byte === 0)).toBe(true)
		expect(counter.count('encoder.beginComputePass')).toBe(2)
		expect(counter.count('pass.end')).toBe(2)
	})

	it('leaves the open pass open when `copy` or `clear` refuses its arguments', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		expect(() => batch.copy({ buffer }, { buffer }, 16)).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => batch.clear(buffer, 2)).toThrow(expect.objectContaining({ code: 'ARGUMENT' }))
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		expect(counter.count('encoder.beginComputePass')).toBe(1)
		expect(counter.count('pass.end')).toBe(0)
		expect(counter.count('encoder.copyBufferToBuffer')).toBe(0)
		expect(counter.count('encoder.clearBuffer')).toBe(0)
		batch.abort()
	})

	it.for([
		['the same buffer on both sides', 'first', 'first', 0, 64, 16],
		['a source without the source usage', 'bare', 'second', 0, 0, 16],
		['a destination without the destination usage', 'first', 'bare', 0, 0, 16],
		['a source offset off a multiple of 4', 'first', 'second', 2, 0, 16],
		['a destination offset off a multiple of 4', 'first', 'second', 0, 6, 16],
		['a negative source offset', 'first', 'second', -4, 0, 16],
		['a fractional destination offset', 'first', 'second', 0, 4.5, 16],
		['a zero size', 'first', 'second', 0, 0, 0],
		['a negative size', 'first', 'second', 0, 0, -4],
		['a size under 4', 'first', 'second', 0, 0, 2],
		['a size off a multiple of 4', 'first', 'second', 0, 0, 6],
		['a NaN size', 'first', 'second', 0, 0, Number.NaN],
		['a size past the safe integers', 'first', 'second', 0, 0, 2 ** 53],
		["a source range past the buffer's end", 'first', 'second', 240, 0, 32],
		["a destination range past the buffer's end", 'first', 'second', 0, 248, 16],
	] as const)('`copy` refuses %s with ARGUMENT', ([, left, right, start, at, size]) => {
		const counter = new WGSLCounter()
		const batch = createWGSLSession(counter.device).batch()
		const buffers = {
			first: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }),
			second: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }),
			bare: counter.buffer({ size: 256, usage: WGSL_USAGE.storage }),
		}
		const source = { buffer: buffers[left], offset: start }
		const destination = { buffer: buffers[right], offset: at }
		expect(() => batch.copy(source, destination, size)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
		expect(counter.count('encoder.copyBufferToBuffer')).toBe(0)
		batch.abort()
	})

	it('`copy` refuses a slice that is not an object or holds no buffer with ARGUMENT', () => {
		const counter = new WGSLCounter()
		const batch = createWGSLSession(counter.device).batch()
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const refusal = expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' })
		expect(() => Reflect.apply(batch.copy, batch, [null, { buffer }, 16])).toThrow(refusal)
		expect(() => Reflect.apply(batch.copy, batch, [{ buffer }, 'slice', 16])).toThrow(refusal)
		expect(() => Reflect.apply(batch.copy, batch, [{ offset: 0 }, { buffer }, 16])).toThrow(refusal)
		batch.abort()
	})

	it.for([
		{
			condition: 'a buffer without the destination usage',
			usage: WGSL_USAGE.storage | WGSL_USAGE.source,
			offset: undefined,
			size: undefined,
		},
		{
			condition: 'an offset off a multiple of 4',
			usage: WGSL_STORAGE_USAGE,
			offset: 2,
			size: undefined,
		},
		{ condition: 'a negative offset', usage: WGSL_STORAGE_USAGE, offset: -4, size: 16 },
		{
			condition: "an offset past the buffer's end",
			usage: WGSL_STORAGE_USAGE,
			offset: 260,
			size: undefined,
		},
		{
			condition: "an offset at the buffer's end, which leaves 0 bytes",
			usage: WGSL_STORAGE_USAGE,
			offset: 256,
			size: undefined,
		},
		{ condition: 'a zero size', usage: WGSL_STORAGE_USAGE, offset: 0, size: 0 },
		{ condition: 'a size off a multiple of 4', usage: WGSL_STORAGE_USAGE, offset: 0, size: 10 },
		{ condition: 'a NaN size', usage: WGSL_STORAGE_USAGE, offset: 0, size: Number.NaN },
		{
			condition: "a range past the buffer's end",
			usage: WGSL_STORAGE_USAGE,
			offset: 128,
			size: 132,
		},
	])('`clear` refuses $condition with ARGUMENT', ({ usage, offset, size }) => {
		const counter = new WGSLCounter()
		const batch = createWGSLSession(counter.device).batch()
		const buffer = counter.buffer({ size: 256, usage })
		expect(() => batch.clear(buffer, offset, size)).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
		expect(counter.count('encoder.clearBuffer')).toBe(0)
		batch.abort()
	})

	it('refuses `copy` and `clear` with the session failure on a failed session and DESTROYED on a destroyed one', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const first = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const second = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const open = session.batch()
		counter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await waitForDelay()
		expect(session.status).toBe('failed')
		expect(() => open.copy({ buffer: first }, { buffer: second }, 16)).toThrow(
			expect.objectContaining({ code: 'HOST' }),
		)
		expect(() => open.clear(first)).toThrow(expect.objectContaining({ code: 'HOST' }))
		const other = createWGSLSession(new WGSLCounter().device)
		const pending = other.batch()
		await other.destroy()
		expect(() => pending.copy({ buffer: first }, { buffer: second }, 16)).toThrow(
			expect.objectContaining({ code: 'DESTROYED' }),
		)
		expect(() => pending.clear(first)).toThrow(expect.objectContaining({ code: 'DESTROYED' }))
		expect(counter.count('encoder.copyBufferToBuffer')).toBe(0)
		expect(counter.count('encoder.clearBuffer')).toBe(0)
	})

	it('`encode` refuses a malformed grid with ARGUMENT and an axis past the device limit with LIMIT', async () => {
		const counter = new WGSLCounter({ limits: { maxComputeWorkgroupsPerDimension: 4 } })
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		const batch = session.batch()
		expect(() => batch.encode(binding, { count: 1 }, [1, 0, 1])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(() => batch.encode(binding, { count: 1 }, [5, 1, 1])).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { grid: [5, 1, 1], limit: 4 } }),
		)
		expect(counter.count('pass.dispatchWorkgroups')).toBe(0)
		batch.abort()
	})

	it('`submit` hands the commands to the queue at once while `execute` resolves after the device finishes', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		counter.hold()
		expect(batch.submitted).toBe(false)
		batch.submit()
		expect(batch.submitted).toBe(true)
		expect(counter.count('queue.submit')).toBe(1)
		const finished = createRecorder<readonly []>()
		const execution = batch.execute().then(finished.handler)
		// The device reports completion through onSubmittedWorkDone alone, which the hold parks, so a yield shows execute still waits.
		await waitForDelay()
		expect(finished.count).toBe(0)
		counter.release()
		await execution
		expect(finished.count).toBe(1)
		expect(counter.count('queue.submit')).toBe(1)
	})

	it('refuses encode, read, and submit after submit with VALIDATION', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		const batch = session.batch()
		batch.submit()
		const refusal = expect.objectContaining({
			code: 'VALIDATION',
			context: { status: 'submitted' },
		})
		expect(() => batch.encode(binding, { count: 1 }, [1, 1, 1])).toThrow(refusal)
		expect(() => batch.read(buffer, 0, 16)).toThrow(refusal)
		expect(() => batch.submit()).toThrow(refusal)
		await batch.execute()
	})

	it('refuses encode, read, and submit after abort with VALIDATION', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		const batch = session.batch()
		batch.abort()
		const refusal = expect.objectContaining({ code: 'VALIDATION', context: { status: 'aborted' } })
		expect(() => batch.encode(binding, { count: 1 }, [1, 1, 1])).toThrow(refusal)
		expect(() => batch.read(buffer, 0, 16)).toThrow(refusal)
		expect(() => batch.submit()).toThrow(refusal)
	})

	it('`abort` still returns without throwing after submit or a second abort', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const submitted = session.batch()
		submitted.submit()
		expect(() => submitted.abort()).not.toThrow()
		const aborted = session.batch()
		aborted.abort()
		expect(() => aborted.abort()).not.toThrow()
		await submitted.execute()
	})

	it('`abort` rejects pending reads with ABORT, discards the encoder, and frees the slot', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const bytes = batch.read(buffer, 0, 16)
		batch.abort()
		await expect(bytes).rejects.toMatchObject({ code: 'ABORT' })
		await expect(batch.execute()).rejects.toMatchObject({ code: 'ABORT' })
		expect(batch.submitted).toBe(false)
		expect(counter.count('queue.submit')).toBe(0)
		expect(counter.count('encoder.finish')).toBe(0)
		const next = session.batch()
		next.encode(binding, { count: 2 }, [1, 1, 1])
		expect(
			counter.bindings.calls.filter(([index]) => index === 1).map(([, , offsets]) => offsets),
		).toStrictEqual([[0], [0]])
		next.abort()
	})

	it('`execute` rejects with ABORT for a signal aborted before the call', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const batch = session.batch()
		const controller = new AbortController()
		controller.abort('stop')
		await expect(batch.execute(controller.signal)).rejects.toMatchObject({
			code: 'ABORT',
			cause: 'stop',
		})
		expect(batch.submitted).toBe(false)
		expect(counter.count('queue.submit')).toBe(0)
		expect(session.batch().submitted).toBe(false)
	})

	it('`execute` rejects with ABORT when its signal aborts while the device works', async () => {
		const counter = new WGSLCounter()
		const batch = createWGSLSession(counter.device).batch()
		const controller = new AbortController()
		counter.hold()
		const running = batch.execute(controller.signal)
		controller.abort()
		await expect(running).rejects.toMatchObject({ code: 'ABORT' })
		expect(batch.submitted).toBe(true)
		counter.release()
	})
})
