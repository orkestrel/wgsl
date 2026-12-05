import {
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	WGSL_USAGE,
	WGSLBatch,
} from '@src/core'
import { createRecorder, requireValue, waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	WGSL_COPY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_SESSION_LOSS,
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

	it('`encode` refuses malformed grids (including -0, NaN, floats, Infinity) with ARGUMENT and over-limit axes with LIMIT', () => {
		const counter = new WGSLCounter({ limits: { maxComputeWorkgroupsPerDimension: 4 } })
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		return session.prepare(WGSL_FILL_PROGRAM).then((statement) => {
			const binding = statement.bind({ destination: { buffer } })
			const batch = session.batch()
			for (const grid of [
				[1, 0, 1],
				[1, -0, 1],
				[Number.NaN, 1, 1],
				[1.5, 1, 1],
				[Number.POSITIVE_INFINITY, 1, 1],
			] as const) {
				expect(() => batch.encode(binding, { count: 1 }, grid)).toThrow(
					expect.objectContaining({ code: 'ARGUMENT' }),
				)
			}
			for (const grid of [
				[5, 1, 1],
				[2 ** 32, 1, 1],
			] as const) {
				expect(() => batch.encode(binding, { count: 1 }, grid)).toThrow(
					expect.objectContaining({ code: 'LIMIT', context: { grid, limit: 4 } }),
				)
			}
			expect(counter.count('pass.dispatchWorkgroups')).toBe(0)
			batch.abort()
		})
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

	it('records an identical command stream with trace mode off as an untraced session', async () => {
		const baselineCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const baselineSession = createWGSLSession(baselineCounter.device)
		const baselineStmt = await baselineSession.prepare(WGSL_FILL_PROGRAM)
		const baselineBuf = baselineCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const baselineBind = baselineStmt.bind({ destination: { buffer: baselineBuf } })
		baselineCounter.clear()
		const baselineBatch = baselineSession.batch()
		baselineBatch.encode(baselineBind, { count: 1 }, [1, 1, 1])
		baselineBatch.encode(baselineBind, { count: 2 }, [1, 1, 1])
		await baselineBatch.execute()
		const expectedCalls = baselineCounter.calls.calls.map(([method]) => method)

		const offCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const offSession = createWGSLSession(offCounter.device, { trace: { mode: 'off' } })
		const offStmt = await offSession.prepare(WGSL_FILL_PROGRAM)
		const offBuf = offCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const offBind = offStmt.bind({ destination: { buffer: offBuf } })
		offCounter.clear()
		const offBatch = offSession.batch()
		offBatch.encode(offBind, { count: 1 }, [1, 1, 1])
		offBatch.encode(offBind, { count: 2 }, [1, 1, 1])
		await offBatch.execute()
		expect(offCounter.calls.calls.map(([method]) => method)).toStrictEqual(expectedCalls)
		expect(offBatch.trace).toBeUndefined()
		expect(offSession.trace).toBeUndefined()
	})

	it('records structural counts without durations when timestamp-query is absent', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const fill = await session.prepare(WGSL_FILL_PROGRAM)
		const copyProg = await session.prepare(WGSL_COPY_PROGRAM)
		const source = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const target = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const fillBind = fill.bind({ destination: { buffer: source } })
		const copyBind = copyProg.bind({ source: { buffer: source }, destination: { buffer: target } })
		const batch = session.batch()
		batch.clear(source, 0, 16)
		batch.encode(fillBind, { count: 1 }, [1, 1, 1])
		batch.encode(copyBind, { count: 1 }, [1, 1, 1])
		batch.copy({ buffer: target }, { buffer: source }, 32)
		const bytes = batch.read(source, 0, 8)
		await batch.execute()
		await bytes
		const trace = requireValue(batch.trace, 'plain pass trace')
		expect(trace.mode).toBe('pass')
		expect(trace.dispatches).toBe(2)
		expect(trace.switches).toBe(1)
		expect(trace.copies).toBe(1)
		expect(trace.clears).toBe(1)
		expect(trace.writes).toBe(0)
		expect(trace.bytes).toBe(56)
		expect(trace.flushes).toBe(0)
		expect(trace.dropped).toBe(0)
		expect(trace.passes).toStrictEqual([{ index: 0, dispatches: 2, switches: 1, cause: 'copy' }])
		expect(trace.statements).toStrictEqual([
			{ name: 'fill', dispatches: 1, switches: 0 },
			{ name: 'copy', dispatches: 1, switches: 1 },
		])
		expect(counter.count('createQuerySet')).toBe(0)
		expect(counter.count('encoder.resolveQuerySet')).toBe(0)
	})

	it('records pass durations in pass mode and attributes per-statement durations in statement mode', async () => {
		const passCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const passSession = createWGSLSession(passCounter.device, { trace: { mode: 'pass' } })
		const passFill = await passSession.prepare(WGSL_FILL_PROGRAM)
		const passCopy = await passSession.prepare(WGSL_COPY_PROGRAM)
		const passBuf = passCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const passOut = passCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const passBatch = passSession.batch()
		passBatch.encode(passFill.bind({ destination: { buffer: passBuf } }), { count: 1 }, [1, 1, 1])
		passBatch.encode(
			passCopy.bind({ source: { buffer: passBuf }, destination: { buffer: passOut } }),
			{ count: 1 },
			[1, 1, 1],
		)
		await passBatch.execute()
		expect(passCounter.passes.calls[0]?.[0]?.timestampWrites).toStrictEqual({
			querySet: passCounter.queries[0],
			beginningOfPassWriteIndex: 0,
			endOfPassWriteIndex: 1,
		})
		const passTrace = requireValue(passBatch.trace, 'timed pass trace')
		expect(passTrace.passes).toStrictEqual([
			{ index: 0, dispatches: 2, switches: 1, cause: 'submit', duration: 1_000 },
		])
		expect(passTrace.statements).toStrictEqual([
			{ name: 'fill', dispatches: 1, switches: 0 },
			{ name: 'copy', dispatches: 1, switches: 1 },
		])

		const stmtCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const stmtSession = createWGSLSession(stmtCounter.device, { trace: { mode: 'statement' } })
		const stmtFill = await stmtSession.prepare(WGSL_FILL_PROGRAM)
		const stmtCopy = await stmtSession.prepare(WGSL_COPY_PROGRAM)
		const stmtBuf = stmtCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const stmtOut = stmtCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const stmtFillBind = stmtFill.bind({ destination: { buffer: stmtBuf } })
		const stmtBatch = stmtSession.batch()
		stmtBatch.encode(stmtFillBind, { count: 1 }, [1, 1, 1])
		stmtBatch.encode(stmtFillBind, { count: 2 }, [1, 1, 1])
		stmtBatch.encode(
			stmtCopy.bind({ source: { buffer: stmtBuf }, destination: { buffer: stmtOut } }),
			{ count: 1 },
			[1, 1, 1],
		)
		await stmtBatch.execute()
		const stmtTrace = requireValue(stmtBatch.trace, 'timed statement trace')
		expect(stmtTrace.passes).toStrictEqual([
			{ index: 0, dispatches: 1, switches: 0, cause: 'statement', duration: 1_000 },
			{ index: 1, dispatches: 1, switches: 0, cause: 'statement', duration: 2_000 },
			{ index: 2, dispatches: 1, switches: 0, cause: 'statement', duration: 3_000 },
		])
		expect(stmtTrace.statements).toStrictEqual([
			{ name: 'fill', dispatches: 2, switches: 0, duration: 3_000 },
			{ name: 'copy', dispatches: 1, switches: 0, duration: 3_000 },
		])
	})

	it('counts passes beyond trace capacity in dropped and keeps flushes exact', async () => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		const session = createWGSLSession(counter.device, {
			uniform: { size: 512 },
			trace: { mode: 'statement', capacity: 2 },
		})
		const fill = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = fill.bind({ destination: { buffer } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		batch.encode(binding, { count: 3 }, [1, 1, 1])
		await batch.execute()
		const trace = requireValue(batch.trace, 'overflow statement trace')
		expect(trace.dispatches).toBe(3)
		expect(trace.flushes).toBe(1)
		expect(trace.dropped).toBe(1)
		expect(trace.passes).toHaveLength(2)
		expect(counter.queries).toHaveLength(1)
	})

	it('keeps a settled timed trace intact and rejects pending reads with HOST when device.lost lands before completion', async () => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const fill = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = fill.bind({ destination: { buffer } })

		const settled = session.batch()
		settled.encode(binding, { count: 1 }, [1, 1, 1])
		await settled.execute()
		const priorTrace = requireValue(session.trace, 'prior timed trace')

		const pending = session.batch()
		pending.encode(binding, { count: 2 }, [1, 1, 1])
		const read = pending.read(buffer, 0, 16)
		counter.hold()
		pending.submit()
		counter.lose(WGSL_SESSION_LOSS)
		await waitForDelay()
		counter.release()

		await expect(read).rejects.toMatchObject({ code: 'HOST' })
		await expect(pending.execute()).rejects.toMatchObject({ code: 'HOST' })
		expect(pending.trace).toBeUndefined()
		expect(session.trace).toBe(priorTrace)
		expect(session.status).toBe('failed')
	})

	it('refuses a uniform struct exceeding slab capacity with ARGUMENT without an empty flush', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, {
			uniform: { size: 16 },
			trace: { mode: 'pass' },
		})
		const wide = createWGSLProgram({
			name: 'wideUniform',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: { destination: { access: 'read_write', element: 'u32' } },
			uniform: {
				name: 'shape',
				struct: createWGSLStruct('WideShape', {
					a: 'u32',
					b: 'u32',
					c: 'u32',
					d: 'u32',
					e: 'u32',
				}),
			},
		})
		const statement = await session.prepare(wide)
		const fill = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const wideBind = statement.bind({ destination: { buffer } })
		const fillBind = fill.bind({ destination: { buffer } })
		counter.clear()

		const batch = session.batch()
		expect(() => batch.encode(wideBind, { a: 1, b: 2, c: 3, d: 4, e: 5 }, [1, 1, 1])).toThrow(
			expect.objectContaining({ code: 'ARGUMENT' }),
		)
		expect(counter.count('queue.submit')).toBe(0)
		batch.encode(fillBind, { count: 1 }, [1, 1, 1])
		await batch.execute()
		expect(batch.trace?.flushes).toBe(0)
	})

	it('`flush` splits recorded dispatches across submissions, resets uniform offsets, and settles once', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.clear()
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.encode(binding, { count: 2 }, [1, 1, 1])
		batch.flush()
		expect(counter.count('queue.submit')).toBe(1)
		expect(counter.count('queue.onSubmittedWorkDone')).toBe(0)
		batch.encode(binding, { count: 3 }, [1, 1, 1])
		await batch.execute()
		expect(counter.count('queue.submit')).toBe(2)
		expect(counter.count('queue.onSubmittedWorkDone')).toBe(1)
		expect(
			counter.bindings.calls.filter(([index]) => index === 1).map(([, , offsets]) => offsets),
		).toStrictEqual([[0], [256], [0]])
		expect(batch.trace?.flushes).toBe(1)
	})

	it('makes `flush` a no-op when empty or repeated and skips empty post-flush submits', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.clear()
		const batch = session.batch()
		batch.flush()
		expect(counter.count('queue.submit')).toBe(0)
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.flush()
		batch.flush()
		expect(counter.count('queue.submit')).toBe(1)
		await batch.execute()
		expect(counter.count('queue.submit')).toBe(1)
		expect(batch.trace?.flushes).toBe(1)
	})

	it('refuses `flush` on submitted, aborted, failed, and destroyed handles', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const submitted = session.batch()
		submitted.submit()
		expect(() => submitted.flush()).toThrow(
			expect.objectContaining({ code: 'VALIDATION', context: { status: 'submitted' } }),
		)
		await submitted.execute()
		const aborted = session.batch()
		aborted.abort()
		expect(() => aborted.flush()).toThrow(
			expect.objectContaining({ code: 'VALIDATION', context: { status: 'aborted' } }),
		)
		const failedBatch = session.batch()
		counter.lose(WGSL_SESSION_LOSS)
		await waitForDelay()
		expect(() => failedBatch.flush()).toThrow(expect.objectContaining({ code: 'HOST' }))

		const dead = createWGSLSession(new WGSLCounter().device)
		const deadBatch = dead.batch()
		await dead.destroy()
		expect(() => deadBatch.flush()).toThrow(expect.objectContaining({ code: 'DESTROYED' }))
	})

	it('starts `mapAsync` synchronously at `submit` in parallel with drain and restores unmapped staging on failure', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set([1, 2, 3, 4], 0)
		counter.hold()
		counter.raise('validation', 'bad submit')
		const batch = session.batch()
		const read = batch.read(buffer, 0, 4)
		batch.submit()
		expect(counter.count('buffer.mapAsync')).toBe(1)
		const staging = requireValue(counter.buffers.find((b) => b.label === 'wgsl staging'))
		await waitForDelay()
		expect(staging.mapState).toBe('unmapped')
		counter.release()
		await expect(read).rejects.toMatchObject({ code: 'VALIDATION' })
		await expect(batch.execute()).rejects.toMatchObject({ code: 'VALIDATION' })
		expect(staging.mapState).toBe('unmapped')
	})

	it('keeps a sound held read pending after mapAsync completes until drain finishes, then reuses restored staging', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set([11, 12, 13, 14], 0)
		counter.hold()
		const batch = session.batch()
		const read = batch.read(buffer, 0, 4)
		const resolved = createRecorder<readonly [ArrayBuffer]>()
		read.then(resolved.handler)
		batch.submit()
		expect(counter.count('buffer.mapAsync')).toBe(1)
		await waitForDelay()
		expect(resolved.count).toBe(0)
		counter.release()
		expect(Array.from(new Uint8Array(await read))).toStrictEqual([11, 12, 13, 14])
		await batch.execute()
		const next = session.batch()
		const reread = next.read(buffer, 0, 4)
		await next.execute()
		expect(Array.from(new Uint8Array(await reread))).toStrictEqual([11, 12, 13, 14])
		expect(counter.buffers.filter((b) => b.label === 'wgsl staging')).toHaveLength(1)
	})

	it('pipelines double-buffered batches with at most two staging buffers total', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set([5, 6, 7, 8], 0)
		buffer.bytes.set([9, 10, 11, 12], 16)
		counter.hold()
		const first = session.batch()
		const read0 = first.read(buffer, 0, 4)
		first.submit()
		const second = session.batch()
		const read1 = second.read(buffer, 16, 4)
		second.submit()
		expect(counter.buffers.filter((b) => b.label === 'wgsl staging')).toHaveLength(2)
		counter.release()
		const [out0, out1] = await Promise.all([read0, read1])
		await Promise.all([first.execute(), second.execute()])
		expect(Array.from(new Uint8Array(out0))).toStrictEqual([5, 6, 7, 8])
		expect(Array.from(new Uint8Array(out1))).toStrictEqual([9, 10, 11, 12])
	})

	it('`read` coalesces multi-span arrays into one staging buffer and returns frozen caller-owned slices', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const first = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const second = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		first.bytes.set(new Uint8Array(Uint32Array.from([1, 2, 3, 4]).buffer), 0)
		second.bytes.set(new Uint8Array(Uint32Array.from([10, 20]).buffer), 64)
		first.bytes.set(new Uint8Array(Uint32Array.from([99, 100, 101]).buffer), 128)
		counter.clear()

		const batch = session.batch()
		const reading = batch.read([
			{ buffer: first, size: 16 },
			{ buffer: second, offset: 64, size: 8 },
			{ buffer: first, offset: 128, size: 12 },
		])
		await batch.execute()
		const slices = await reading

		const staging = counter.buffers.filter((buffer) => buffer.label === 'wgsl staging')
		expect(staging).toHaveLength(1)
		expect(counter.count('createBuffer')).toBe(1)
		expect(counter.count('buffer.mapAsync')).toBe(1)
		expect(counter.count('buffer.getMappedRange')).toBe(1)
		expect(counter.count('buffer.unmap')).toBe(1)
		expect(counter.copies.calls).toStrictEqual([
			[first, 0, staging[0], 0, 16],
			[second, 64, staging[0], 16, 8],
			[first, 128, staging[0], 24, 12],
		])
		expect(Object.isFrozen(slices)).toBe(true)
		expect(slices).toHaveLength(3)
		expect(Array.from(new Uint32Array(requireValue(slices[0])))).toStrictEqual([1, 2, 3, 4])
		expect(Array.from(new Uint32Array(requireValue(slices[1])))).toStrictEqual([10, 20])
		expect(Array.from(new Uint32Array(requireValue(slices[2])))).toStrictEqual([99, 100, 101])
		new Uint32Array(requireValue(slices[0])).fill(0)
		expect(Array.from(new Uint32Array(first.bytes.buffer, 0, 4))).toStrictEqual([1, 2, 3, 4])
		expect(batch.trace?.bytes).toBe(36)
	})

	it('`read` refuses malformed span arrays with ARGUMENT and over-limit totals with LIMIT while keeping the open pass', async () => {
		const counter = new WGSLCounter({ limits: { maxBufferSize: 64 } })
		const session = createWGSLSession(counter.device, { uniform: { size: 64 } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const bare = counter.buffer({ size: 64, usage: WGSL_USAGE.storage })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()

		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const sparse = new Array<{ readonly buffer: GPUBuffer; readonly size: number }>(2)
		sparse[0] = { buffer, size: 4 }
		for (const spans of [
			[],
			sparse,
			[null],
			[{ buffer: bare, size: 4 }],
			[{ buffer, offset: 2, size: 4 }],
			[{ buffer, offset: 0, size: 2 }],
			[{ buffer, offset: 60, size: 8 }],
		]) {
			expect(() => Reflect.apply(batch.read, batch, [spans])).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(() =>
			batch.read([
				{ buffer, offset: 0, size: 40 },
				{ buffer, offset: 0, size: 32 },
			]),
		).toThrow(expect.objectContaining({ code: 'LIMIT', context: { size: 72, limit: 64 } }))
		const oversized = counter.buffer({ size: 128, usage: WGSL_STORAGE_USAGE })
		expect(() => batch.read(oversized, 0, 80)).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { size: 80, limit: 64 } }),
		)
		expect(counter.count('pass.end')).toBe(0)
		expect(counter.count('encoder.copyBufferToBuffer')).toBe(0)
		batch.abort()
	})

	it('`write` flushes earlier commands before queue.writeBuffer, accepts every byte source, and records trace counts', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const target = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer: target } })
		counter.clear()

		const raw = new ArrayBuffer(16)
		new Uint32Array(raw).set([1, 2, 3, 4])
		const view = new Uint32Array([10, 20, 30, 40]).subarray(1, 3)
		const floats = Float32Array.from([1.5, -2.5])
		const dataView = new DataView(new Uint32Array([0, 77, 88, 0]).buffer, 4, 8)

		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		batch.write({ buffer: target, offset: 0 }, raw)
		batch.write({ buffer: target, offset: 16 }, view)
		batch.write({ buffer: target, offset: 24 }, floats)
		batch.write({ buffer: target, offset: 32 }, dataView)
		batch.encode(binding, { count: 2 }, [1, 1, 1])

		const order = counter.calls.calls
			.map(([method]) => method)
			.filter(
				(method) =>
					method === 'pass.end' ||
					method === 'encoder.finish' ||
					method === 'queue.submit' ||
					method === 'queue.writeBuffer',
			)
		expect(order.slice(0, 8)).toStrictEqual([
			'pass.end',
			'queue.writeBuffer',
			'encoder.finish',
			'queue.submit',
			'queue.writeBuffer',
			'queue.writeBuffer',
			'queue.writeBuffer',
			'queue.writeBuffer',
		])
		await batch.execute()
		expect(Array.from(new Uint32Array(target.bytes.buffer, 0, 10))).toStrictEqual([
			1, 2, 3, 4, 20, 30, 0x3fc0_0000, 0xc020_0000, 77, 88,
		])
		const trace = requireValue(batch.trace, 'write trace')
		expect(trace.writes).toBe(4)
		expect(trace.flushes).toBe(1)
		expect(trace.bytes).toBe(40)
		expect(trace.passes).toStrictEqual([
			{ index: 0, dispatches: 1, switches: 0, cause: 'write' },
			{ index: 1, dispatches: 1, switches: 0, cause: 'submit' },
		])
	})

	it('`write` skips flushing when nothing was recorded and scopes queue.writeBuffer errors onto the session', async () => {
		const cleanCounter = new WGSLCounter()
		const cleanSession = createWGSLSession(cleanCounter.device, { trace: { mode: 'pass' } })
		const cleanBuffer = cleanCounter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		cleanCounter.clear()
		const cleanBatch = cleanSession.batch()
		cleanBatch.write({ buffer: cleanBuffer }, Uint8Array.from([1, 2, 3, 4]))
		await cleanBatch.execute()
		expect(cleanCounter.count('queue.submit')).toBe(0)
		expect(cleanCounter.count('queue.writeBuffer')).toBe(1)
		expect(cleanBatch.trace?.flushes).toBe(0)
		expect(cleanBatch.trace?.writes).toBe(1)
		expect(cleanBatch.trace?.bytes).toBe(4)

		const faultCounter = new WGSLCounter()
		const faultSession = createWGSLSession(faultCounter.device)
		const faultBuffer = faultCounter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const faultBatch = faultSession.batch()
		faultCounter.raise('validation', 'The write failed.', 'write')
		faultBatch.write({ buffer: faultBuffer }, Uint32Array.from([9]))
		await expect(faultBatch.execute()).rejects.toMatchObject({
			code: 'VALIDATION',
			context: { filter: 'validation', message: 'The write failed.' },
		})
		expect(faultSession.status).toBe('failed')
	})

	it('`write` refuses invalid destinations, byte sources, and lifecycle states without closing an open pass', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		const bare = counter.buffer({ size: 64, usage: WGSL_USAGE.storage | WGSL_USAGE.source })
		const binding = statement.bind({ destination: { buffer } })
		counter.clear()

		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		for (const args of [
			[null, new ArrayBuffer(4)],
			[{ buffer: bare }, new ArrayBuffer(4)],
			[{ buffer, offset: 2 }, new ArrayBuffer(4)],
			[{ buffer, offset: -4 }, new ArrayBuffer(4)],
			[{ buffer }, 'bytes'],
			[{ buffer }, null],
			[{ buffer }, new ArrayBuffer(0)],
			[{ buffer }, new ArrayBuffer(2)],
			[{ buffer }, new ArrayBuffer(6)],
			[{ buffer, offset: 60 }, new ArrayBuffer(8)],
		]) {
			expect(() => Reflect.apply(batch.write, batch, args)).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
		expect(counter.count('pass.end')).toBe(0)
		expect(counter.count('queue.writeBuffer')).toBe(0)

		batch.submit()
		expect(() => batch.write({ buffer }, new ArrayBuffer(4))).toThrow(
			expect.objectContaining({ code: 'VALIDATION', context: { status: 'submitted' } }),
		)
		await batch.execute()

		const aborted = session.batch()
		aborted.abort()
		expect(() => aborted.write({ buffer }, new ArrayBuffer(4))).toThrow(
			expect.objectContaining({ code: 'VALIDATION', context: { status: 'aborted' } }),
		)
	})

	it('`abort` restores unsubmitted staging at once and defers flushed staging until earlier submissions drain', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const batch = session.batch()
		const flushedRead = batch.read(buffer, 0, 16)
		counter.hold()
		batch.flush()
		const unsubmittedRead = batch.read(buffer, 16, 16)
		const [flushedStaging, unsubmittedStaging] = counter.buffers.filter(
			(candidate) => candidate.label === 'wgsl staging',
		)
		expect(flushedStaging).toBeDefined()
		expect(unsubmittedStaging).toBeDefined()

		batch.abort()
		await expect(flushedRead).rejects.toMatchObject({ code: 'ABORT' })
		await expect(unsubmittedRead).rejects.toMatchObject({ code: 'ABORT' })

		const next = session.batch()
		const firstNext = next.read(buffer, 0, 16)
		const secondNext = next.read(buffer, 16, 16)
		const nextTargets = counter.copies.calls.slice(-2).map(([, , destination]) => destination)
		expect(nextTargets).toContain(unsubmittedStaging)
		expect(nextTargets).not.toContain(flushedStaging)

		counter.release()
		await next.execute()
		await Promise.all([firstNext, secondNext])

		const after = session.batch()
		const reads = [0, 16, 32].map((offset) => after.read(buffer, offset, 16))
		const afterTargets = counter.copies.calls.slice(-3).map(([, , destination]) => destination)
		expect(afterTargets).toContain(flushedStaging)
		await after.execute()
		await Promise.all(reads)
	})

	it('`abort` skips mapped slicing after submit while keeping submitted true and unmapping cleanly', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const buffer = counter.buffer({ size: 64, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set([1, 2, 3, 4], 0)
		counter.hold()
		const batch = session.batch()
		const read = batch.read(buffer, 0, 4)
		batch.submit()
		batch.abort()
		expect(batch.submitted).toBe(true)
		counter.release()
		await expect(read).rejects.toMatchObject({ code: 'ABORT' })
		await batch.execute()
		expect(counter.count('buffer.getMappedRange')).toBe(0)
		const staging = requireValue(counter.buffers.find((b) => b.label === 'wgsl staging'))
		expect(staging.mapState).toBe('unmapped')
	})
})
