import type { WGSLFieldMap, WGSLSlotMap, WGSLStatementInterface } from '@src/core'
import { createWGSLProgram, createWGSLSession, WGSL_USAGE, WGSLStatement } from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	WGSL_COPY_PROGRAM,
	WGSL_COUNT_SHAPE,
	WGSL_EMPTY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_PAIR_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSLCounter,
} from '../../setup.js'

describe('WGSLStatement', () => {
	it('exposes the prepared program, its pipeline, and the uniform group', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		expect(statement).toBeInstanceOf(WGSLStatement)
		expect(statement.program).toBe(WGSL_FILL_PROGRAM)
		expect(statement.pipeline.label).toBe('fill')
		expect(statement.uniform.label).toBe('wgsl uniform')
	})

	it('`bind` returns the same binding and creates no bind group when a range set repeats', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_COPY_PROGRAM)
		const source = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const destination = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const first = statement.bind({
			source: { buffer: source, offset: 256, size: 256 },
			destination: { buffer: destination, offset: 0, size: 512 },
		})
		const created = counter.count('createBindGroup')
		const again = statement.bind({
			source: { buffer: source, offset: 256, size: 256 },
			destination: { buffer: destination, offset: 0, size: 512 },
		})
		expect(again).toBe(first)
		expect(counter.count('createBindGroup')).toBe(created)
		expect(first.statement).toBe(statement)
	})

	it('`bind` treats an omitted size as the rest of the buffer and an omitted offset as 0', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const tail = statement.bind({ destination: { buffer, offset: 256 } })
		expect(statement.bind({ destination: { buffer, offset: 256, size: 768 } })).toBe(tail)
		const whole = statement.bind({ destination: { buffer } })
		expect(statement.bind({ destination: { buffer, offset: 0, size: 1024 } })).toBe(whole)
		expect(whole).not.toBe(tail)
	})

	it('`bind` creates one bind group per distinct range set', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const created = counter.count('createBindGroup')
		const first = statement.bind({ destination: { buffer, offset: 0, size: 256 } })
		const second = statement.bind({ destination: { buffer, offset: 256, size: 256 } })
		const third = statement.bind({ destination: { buffer, offset: 0, size: 512 } })
		expect(new Set([first, second, third]).size).toBe(3)
		expect(counter.count('createBindGroup') - created).toBe(3)
	})

	it('`bind` returns the binding made at construction for a program with no slots', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_EMPTY_PROGRAM)
		const created = counter.count('createBindGroup')
		expect(statement.bind({})).toBe(statement.bind({}))
		expect(counter.count('createBindGroup')).toBe(created)
	})

	it('`bind` refuses a missing slot and an extra key with ARGUMENT naming both', async () => {
		const counter = new WGSLCounter()
		const loose: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap> = await createWGSLSession(
			counter.device,
		).prepare(WGSL_COPY_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const created = counter.count('createBindGroup')
		expect(() => loose.bind({ source: { buffer }, extra: { buffer } })).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'copy', missing: ['destination'], extra: ['extra'] },
			}),
		)
		expect(() => loose.bind({})).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'copy', missing: ['source', 'destination'], extra: [] },
			}),
		)
		expect(counter.count('createBindGroup')).toBe(created)
	})

	it('`bind` refuses a buffer without the storage usage with ARGUMENT', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({
			size: 1024,
			usage: WGSL_USAGE.uniform | WGSL_USAGE.destination,
		})
		expect(() => statement.bind({ destination: { buffer } })).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'fill', slot: 'destination', usage: buffer.usage },
			}),
		)
	})

	it.for([
		{ offset: 128, size: 256, condition: 'an offset off the 256-byte alignment' },
		{ offset: -256, size: 256, condition: 'a negative offset' },
		{ offset: 0, size: 0, condition: 'an empty range' },
		{ offset: 0, size: 6, condition: 'a size off a multiple of 4' },
		{ offset: 768, size: 512, condition: "a range past the buffer's end" },
		{ offset: 0, size: 1.5, condition: 'a fractional size' },
	])('`bind` refuses $condition with ARGUMENT', async ({ offset, size }) => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const created = counter.count('createBindGroup')
		expect(() => statement.bind({ destination: { buffer, offset, size } })).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
		expect(counter.count('createBindGroup')).toBe(created)
	})

	it("`bind` refuses a range past the device's maxStorageBufferBindingSize with LIMIT", async () => {
		const counter = new WGSLCounter({ limits: { maxStorageBufferBindingSize: 512 } })
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		expect(() => statement.bind({ destination: { buffer } })).toThrow(
			expect.objectContaining({
				code: 'LIMIT',
				context: { name: 'fill', slot: 'destination', size: 1024, limit: 512 },
			}),
		)
		expect(statement.bind({ destination: { buffer, offset: 0, size: 512 } }).statement).toBe(
			statement,
		)
	})

	it('`bind` refuses a read_write slot sharing its GPUBuffer with another slot over disjoint ranges with VALIDATION', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_COPY_PROGRAM)
		const buffer = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const created = counter.count('createBindGroup')
		expect(() =>
			statement.bind({
				source: { buffer, offset: 0, size: 256 },
				destination: { buffer, offset: 512, size: 256 },
			}),
		).toThrow(
			expect.objectContaining({
				code: 'VALIDATION',
				context: { name: 'copy', slots: ['destination'] },
			}),
		)
		expect(counter.count('createBindGroup')).toBe(created)
	})

	it('`bind` admits two read slots on one GPUBuffer beside a read_write slot on another', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_PAIR_PROGRAM)
		const shared = counter.buffer({ size: 1024, usage: WGSL_STORAGE_USAGE })
		const destination = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({
			first: { buffer: shared, offset: 0, size: 256 },
			second: { buffer: shared, offset: 0, size: 256 },
			destination: { buffer: destination },
		})
		expect(binding.statement).toBe(statement)
	})

	it('`execute` dispatches once in one submission and resolves after the device finishes', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.clear()
		await statement.execute(binding, { count: 3 }, [2, 1, 1])
		expect(counter.dispatches.calls).toStrictEqual([[2, 1, 1]])
		expect(counter.count('queue.submit')).toBe(1)
		expect(counter.count('queue.writeBuffer')).toBe(1)
		expect(counter.bindings.calls.map(([index, , offsets]) => [index, offsets])).toStrictEqual([
			[0, []],
			[1, [0]],
		])
	})

	it('`execute` aborts its batch on a malformed grid and frees the open-batch slot', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		await expect(statement.execute(binding, { count: 1 }, [0, 1, 1])).rejects.toMatchObject({
			code: 'ARGUMENT',
		})
		expect(counter.count('queue.submit')).toBe(0)
		expect(session.batch().submitted).toBe(false)
	})

	it('`execute` rejects with ABORT for a signal aborted before the call and submits nothing', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		const controller = new AbortController()
		controller.abort('stop')
		await expect(
			statement.execute(binding, { count: 1 }, [1, 1, 1], controller.signal),
		).rejects.toMatchObject({
			code: 'ABORT',
			cause: 'stop',
		})
		expect(counter.count('queue.submit')).toBe(0)
		expect(session.batch().submitted).toBe(false)
	})

	it('`execute` rejects with ABORT when its signal aborts while the device works', async () => {
		const counter = new WGSLCounter()
		const statement = await createWGSLSession(counter.device).prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		const controller = new AbortController()
		counter.hold()
		const running = statement.execute(binding, { count: 1 }, [1, 1, 1], controller.signal)
		controller.abort()
		await expect(running).rejects.toMatchObject({ code: 'ABORT' })
		counter.release()
	})

	it('`execute` rejects with DESTROYED after the session is destroyed', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		await session.destroy()
		await expect(statement.execute(binding, { count: 1 }, [1, 1, 1])).rejects.toMatchObject({
			code: 'DESTROYED',
		})
	})

	it("`execute` rethrows the failed session's own failure on every call", async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const binding = statement.bind({
			destination: { buffer: counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE }) },
		})
		counter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await counter.device.lost
		const first = await statement.execute(binding, { count: 1 }, [1, 1, 1]).then(
			() => undefined,
			(error: unknown) => error,
		)
		const second = await statement.execute(binding, { count: 1 }, [1, 1, 1]).then(
			() => undefined,
			(error: unknown) => error,
		)
		expect(first).toMatchObject({
			code: 'HOST',
			context: { reason: 'unknown', message: 'The adapter reset.' },
		})
		expect(second).toBe(first)
	})

	it('`bind` throws DESTROYED on a destroyed session and the recorded failure on a failed session, even on warm or empty statements', async () => {
		const destroyedCounter = new WGSLCounter()
		const destroyedSession = createWGSLSession(destroyedCounter.device)
		const fill = await destroyedSession.prepare(WGSL_FILL_PROGRAM)
		const empty = await destroyedSession.prepare(WGSL_EMPTY_PROGRAM)
		const buffer = destroyedCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const fresh = destroyedCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		fill.bind({ destination: { buffer } })
		empty.bind({})
		await destroyedSession.destroy()
		expect(() => fill.bind({ destination: { buffer } })).toThrow(
			expect.objectContaining({ code: 'DESTROYED' }),
		)
		expect(() => fill.bind({ destination: { buffer: fresh } })).toThrow(
			expect.objectContaining({ code: 'DESTROYED' }),
		)
		expect(() => empty.bind({})).toThrow(expect.objectContaining({ code: 'DESTROYED' }))

		const failedCounter = new WGSLCounter()
		const failedSession = createWGSLSession(failedCounter.device)
		const failedFill = await failedSession.prepare(WGSL_FILL_PROGRAM)
		const failedEmpty = await failedSession.prepare(WGSL_EMPTY_PROGRAM)
		const failedBuffer = failedCounter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		failedFill.bind({ destination: { buffer: failedBuffer } })
		failedCounter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await failedCounter.device.lost
		expect(() => failedFill.bind({ destination: { buffer: failedBuffer } })).toThrow(
			expect.objectContaining({ code: 'HOST' }),
		)
		expect(() => failedEmpty.bind({})).toThrow(expect.objectContaining({ code: 'HOST' }))
	})

	it('`bind` refuses extra keys even after a warm cache hit and refuses non-record buffer maps', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const fill: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap> =
			await session.prepare(WGSL_FILL_PROGRAM)
		const empty: WGSLStatementInterface<WGSLSlotMap, WGSLFieldMap> =
			await session.prepare(WGSL_EMPTY_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		fill.bind({ destination: { buffer } })
		expect(() => fill.bind({ destination: { buffer }, extra: { buffer } })).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'fill', missing: [], extra: ['extra'] },
			}),
		)
		expect(() => empty.bind({ extra: { buffer } })).toThrow(
			expect.objectContaining({
				code: 'ARGUMENT',
				context: { name: 'empty', missing: [], extra: ['extra'] },
			}),
		)
		for (const malformed of [null, [], 'bad']) {
			expect(() => Reflect.apply(fill.bind, fill, [malformed])).toThrow(
				expect.objectContaining({ code: 'ARGUMENT' }),
			)
		}
	})

	it.for([
		{ element: 'f16', features: ['shader-f16'], stride: 4, bad: [2, 6], good: [4, 8] },
		{ element: 'vec2f', features: [], stride: 8, bad: [4, 12], good: [8, 16] },
		{ element: 'vec2u', features: [], stride: 8, bad: [4, 12], good: [8, 16] },
		{ element: 'vec2i', features: [], stride: 8, bad: [4, 12], good: [8, 16] },
		{ element: 'vec4h', features: ['shader-f16'], stride: 8, bad: [4, 12], good: [8, 16] },
		{ element: 'vec4f', features: [], stride: 16, bad: [4, 8, 12, 20], good: [16, 32] },
		{ element: 'vec4u', features: [], stride: 16, bad: [4, 8, 24], good: [16, 32] },
		{ element: 'vec4i', features: [], stride: 16, bad: [4, 12, 20], good: [16, 32] },
		{ element: 'atomic<u32>', features: [], stride: 4, bad: [2, 6], good: [4, 8] },
	] as const)(
		'`bind` enforces the $stride-byte storage stride of $element slots',
		async ({ element, features, stride, bad, good }) => {
			const counter = new WGSLCounter({ features: [...features] })
			const session = createWGSLSession(counter.device)
			const program = createWGSLProgram({
				name: 'typedSlot',
				entry: { name: 'main', size: [1, 1, 1], source: '' },
				slots: { values: { access: 'read_write', element } },
				uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			})
			const statement = await session.prepare(program)
			const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
			for (const size of bad) {
				expect(() => statement.bind({ values: { buffer, offset: 0, size } })).toThrow(
					expect.objectContaining({
						code: 'ARGUMENT',
						context: { name: 'typedSlot', slot: 'values', size, stride },
					}),
				)
			}
			for (const size of good) {
				expect(statement.bind({ values: { buffer, offset: 0, size } }).statement).toBe(statement)
			}
		},
	)
})
