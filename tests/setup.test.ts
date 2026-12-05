import {
	createWGSLSession,
	renderWGSLProgram,
	WGSL_HALF,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
} from '@src/core'
import { createRecorder, requireValue, waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	classifyWGSLTraceOutcome,
	collectWGSLTraceCases,
	computeWGSLFloats,
	computeWGSLWelfordReference,
	computeWGSLWords,
	createWGSLCycle,
	createWGSLRecorder,
	createWGSLSessionFixture,
	createWGSLSetlike,
	createWGSLStubBuffer,
	driveWGSLTraceTarget,
	hashWGSLPairReference,
	hashWGSLWordReference,
	observeWGSLSessionCase,
	observeWGSLTraceCase,
	WGSL_EIGHT_FIELD_BLOCK,
	WGSL_ROW_FRAGMENT,
	WGSL_ROW_PROGRAM,
	WGSL_SESSION_ARRANGEMENTS,
	WGSL_SESSION_EVENTS,
	WGSL_SESSION_GUARDS,
	WGSL_STATEMENT_CALLS,
	WGSL_TRACE_BATCHES,
	WGSL_TRACE_FEATURES,
	WGSL_TRACE_OUTCOMES,
	WGSL_TRACE_PRIORS,
	WGSL_TRACE_SESSIONS,
	WGSL_WIDE_PROGRAM,
	WGSL_ADAPTER,
	WGSL_ADD_PROGRAM,
	WGSL_BROKEN_MARKER,
	WGSL_BROKEN_PROGRAM,
	WGSL_COMPOSED_PROGRAM,
	WGSL_COPY_PROGRAM,
	WGSL_DIAMOND_HALVES,
	WGSL_DIAMOND_PROGRAM,
	WGSL_EMPTY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_HALF_CASES,
	WGSL_HALF_PROGRAM,
	WGSL_LIMITS,
	WGSL_PAIR_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PEAK_VALUES,
	WGSL_PLACE_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSL_SUM_PROGRAM,
	WGSL_SUM_VALUES,
	WGSL_TOTAL_FRAGMENT,
	WGSLCounter,
	WGSLCounterBuffer,
	WGSL_BLOCK_WORDS,
	WGSL_DIAMOND_BASE,
	WGSL_DIAMOND_LEFT,
	WGSL_DIAMOND_RIGHT,
	WGSL_DIAMOND_TOP,
	WGSL_MIXED_BLOCK,
	WGSL_MIXED_WORDS,
	WGSL_MULTIPLY_BLOCK,
	WGSL_NORM_BLOCK,
	WGSL_RECORDER_UNUSED,
	WGSL_ROTATE_BLOCK,
} from './setup.js'

describe('createWGSLRecorder', () => {
	it('records each queue.writeBuffer call with its arguments', () => {
		const { device, writes } = createWGSLRecorder()
		const buffer = device.createBuffer({ size: 64, usage: 72 })
		const data = new ArrayBuffer(16)
		device.queue.writeBuffer(buffer, 0, data, 0, 16)
		expect(writes.count).toBe(1)
		const [target, offset, bytes, start, size] = requireValue(writes.calls[0])
		expect(target).toBe(buffer)
		expect(offset).toBe(0)
		expect(bytes).toBe(data)
		expect(start).toBe(0)
		expect(size).toBe(16)
	})

	it('keeps the writes of two devices apart', () => {
		const first = createWGSLRecorder()
		const second = createWGSLRecorder()
		first.device.queue.writeBuffer(
			first.device.createBuffer({ size: 4, usage: 8 }),
			0,
			new ArrayBuffer(4),
		)
		expect(first.writes.count).toBe(1)
		expect(second.writes.count).toBe(0)
	})

	it('reports the given uniform offset alignment, 256 by default', () => {
		expect(createWGSLRecorder().device.limits.minUniformBufferOffsetAlignment).toBe(256)
		expect(createWGSLRecorder(64).device.limits.minUniformBufferOffsetAlignment).toBe(64)
	})

	it('throws WGSL_RECORDER_UNUSED from a member it implements for its type alone', () => {
		const { device } = createWGSLRecorder()
		expect(() => device.createShaderModule({ code: '' })).toThrow(WGSL_RECORDER_UNUSED)
		expect(() => device.createCommandEncoder()).toThrow(WGSL_RECORDER_UNUSED)
	})
})

describe('createWGSLStubBuffer', () => {
	it('reports the size, usage, and label of its descriptor', () => {
		const buffer = createWGSLStubBuffer({ label: 'slab', size: 1024, usage: 72 })
		expect(buffer.label).toBe('slab')
		expect(buffer.size).toBe(1024)
		expect(buffer.usage).toBe(72)
		expect(buffer.mapState).toBe('unmapped')
	})

	it('reports an empty label when the descriptor carries none', () => {
		expect(createWGSLStubBuffer({ size: 4, usage: 8 }).label).toBe('')
	})
})

describe('createWGSLCycle', () => {
	it('returns two fragments that use each other', () => {
		const [first, second] = createWGSLCycle()
		expect(first.name).toBe('first')
		expect(second.name).toBe('second')
		expect(first.uses).toStrictEqual([second])
		expect(first.variants).toStrictEqual([])
		expect(second.uses[0]).toBe(first)
		expect(second.variants).toStrictEqual([])
		expect(first.uses[0]).toBe(second)
	})

	it('returns a distinct pair on each call', () => {
		const [first] = createWGSLCycle()
		const [again] = createWGSLCycle()
		expect(again).not.toBe(first)
	})
})

describe('WGSL_DIAMOND_TOP', () => {
	it('reaches WGSL_DIAMOND_BASE through both sides', () => {
		expect(WGSL_DIAMOND_TOP.uses).toStrictEqual([WGSL_DIAMOND_LEFT, WGSL_DIAMOND_RIGHT])
		expect(WGSL_DIAMOND_LEFT.uses[0]).toBe(WGSL_DIAMOND_BASE)
		expect(WGSL_DIAMOND_RIGHT.uses[0]).toBe(WGSL_DIAMOND_BASE)
	})
})

describe('WGSL_BLOCK_WORDS', () => {
	it('declares every member of the three infer blocks as u32', () => {
		expect(new Set(Object.values(WGSL_MULTIPLY_BLOCK.fields))).toStrictEqual(new Set(['u32']))
		expect(new Set(Object.values(WGSL_NORM_BLOCK.fields))).toStrictEqual(new Set(['u32']))
		expect(new Set(Object.values(WGSL_ROTATE_BLOCK.fields))).toStrictEqual(new Set(['u32']))
	})

	it('starts each 64-word slot with its block values in member order', () => {
		expect(Object.keys(WGSL_MULTIPLY_BLOCK.values)).toStrictEqual(
			Object.keys(WGSL_MULTIPLY_BLOCK.fields),
		)
		expect(Object.keys(WGSL_NORM_BLOCK.values)).toStrictEqual(Object.keys(WGSL_NORM_BLOCK.fields))
		expect(Object.keys(WGSL_ROTATE_BLOCK.values)).toStrictEqual(
			Object.keys(WGSL_ROTATE_BLOCK.fields),
		)
		expect(WGSL_BLOCK_WORDS).toHaveLength(192)
		expect(WGSL_BLOCK_WORDS.slice(0, 8)).toStrictEqual(Object.values(WGSL_MULTIPLY_BLOCK.values))
		expect(WGSL_BLOCK_WORDS.slice(64, 75)).toStrictEqual(Object.values(WGSL_NORM_BLOCK.values))
		expect(WGSL_BLOCK_WORDS.slice(128, 137)).toStrictEqual(Object.values(WGSL_ROTATE_BLOCK.values))
	})

	it('fills the rest of each slot with zeros', () => {
		expect(WGSL_BLOCK_WORDS.slice(8, 64).every((word) => word === 0)).toBe(true)
		expect(WGSL_BLOCK_WORDS.slice(75, 128).every((word) => word === 0)).toBe(true)
		expect(WGSL_BLOCK_WORDS.slice(137).every((word) => word === 0)).toBe(true)
	})
})

describe('WGSL_MIXED_WORDS', () => {
	it('decodes to the mixed block values through float and signed views', () => {
		const bytes = Uint32Array.from(WGSL_MIXED_WORDS).buffer
		const floats = new Float32Array(bytes)
		const integers = new Int32Array(bytes)
		expect(WGSL_MIXED_WORDS[0]).toBe(WGSL_MIXED_BLOCK.values.count)
		expect(floats[1]).toBe(WGSL_MIXED_BLOCK.values.scale)
		expect(Object.is(floats[1], -0)).toBe(true)
		expect(floats[2]).toBe(WGSL_MIXED_BLOCK.values.tiny)
		expect(integers[3]).toBe(WGSL_MIXED_BLOCK.values.past)
	})

	it('fills the rest of its 64-word slot with zeros', () => {
		expect(WGSL_MIXED_WORDS).toHaveLength(64)
		expect(WGSL_MIXED_WORDS.slice(4).every((word) => word === 0)).toBe(true)
	})
})

describe('WGSL_EIGHT_FIELD_BLOCK and createWGSLSetlike', () => {
	it('declares four u32 fields and four f32 fields in WGSL_EIGHT_FIELD_BLOCK', () => {
		expect(Object.keys(WGSL_EIGHT_FIELD_BLOCK.values)).toStrictEqual(
			Object.keys(WGSL_EIGHT_FIELD_BLOCK.fields),
		)
		expect(Object.values(WGSL_EIGHT_FIELD_BLOCK.fields)).toStrictEqual([
			'u32',
			'u32',
			'u32',
			'u32',
			'f32',
			'f32',
			'f32',
			'f32',
		])
	})

	it('creates a frozen non-Set ReadonlySet that iterates and visits every entry', () => {
		const setlike = createWGSLSetlike(['subgroup_id', 'packed_4x8_integer_dot_product'])
		const visited: string[] = []
		setlike.forEach((value) => {
			visited.push(value)
		})
		expect(setlike instanceof Set).toBe(false)
		expect(Object.isFrozen(setlike)).toBe(true)
		expect(setlike.size).toBe(2)
		expect(setlike.has('subgroup_id')).toBe(true)
		expect(setlike.has('other')).toBe(false)
		expect([...setlike]).toStrictEqual(['subgroup_id', 'packed_4x8_integer_dot_product'])
		expect([...setlike.keys()]).toStrictEqual(['subgroup_id', 'packed_4x8_integer_dot_product'])
		expect([...setlike.values()]).toStrictEqual(['subgroup_id', 'packed_4x8_integer_dot_product'])
		expect([...setlike.entries()]).toStrictEqual([
			['subgroup_id', 'subgroup_id'],
			['packed_4x8_integer_dot_product', 'packed_4x8_integer_dot_product'],
		])
		expect(visited).toStrictEqual(['subgroup_id', 'packed_4x8_integer_dot_product'])
	})
})

describe('WGSL_LIMITS', () => {
	it('reports a 256-byte uniform and storage offset alignment and is frozen', () => {
		expect(WGSL_LIMITS.minUniformBufferOffsetAlignment).toBe(256)
		expect(WGSL_LIMITS.minStorageBufferOffsetAlignment).toBe(256)
		expect(WGSL_LIMITS.maxComputeWorkgroupsPerDimension).toBe(65_535)
		expect(Object.isFrozen(WGSL_LIMITS)).toBe(true)
		expect(Object.isFrozen(WGSL_ADAPTER)).toBe(true)
	})
})

describe('WGSLCounter', () => {
	it('counts each device, queue, encoder, and pass call by its qualified name', () => {
		const counter = new WGSLCounter()
		const { device } = counter
		const encoder = device.createCommandEncoder()
		const pass = encoder.beginComputePass()
		pass.setPipeline(
			device.createComputePipeline({
				layout: 'auto',
				compute: { module: device.createShaderModule({ code: '' }) },
			}),
		)
		pass.dispatchWorkgroups(2, 3)
		pass.end()
		device.queue.submit([encoder.finish()])
		expect(counter.count('createCommandEncoder')).toBe(1)
		expect(counter.count('encoder.beginComputePass')).toBe(1)
		expect(counter.count('pass.setPipeline')).toBe(1)
		expect(counter.count('createComputePipeline')).toBe(1)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('pass.end')).toBe(1)
		expect(counter.count('encoder.finish')).toBe(1)
		expect(counter.count('queue.submit')).toBe(1)
		expect(counter.dispatches.calls).toStrictEqual([[2, 3, 1]])
	})

	it('records a copy of the dynamic offsets setBindGroup reads', () => {
		const counter = new WGSLCounter()
		const pass = counter.device.createCommandEncoder().beginComputePass()
		const group = counter.device.createBindGroup({ layout: { label: '' }, entries: [] })
		const offsets = Uint32Array.from([0, 256, 512])
		pass.setBindGroup(1, group, offsets, 1, 1)
		offsets[1] = 7
		pass.setBindGroup(0, group)
		expect(counter.bindings.calls).toStrictEqual([
			[1, group, [256]],
			[0, group, []],
		])
		expect(counter.count('createBindGroup')).toBe(1)
	})

	it('reports the configured limits, features, and adapter metadata over WGSL_LIMITS and WGSL_ADAPTER', () => {
		const { device } = new WGSLCounter({
			limits: { maxStorageBufferBindingSize: 512 },
			features: ['subgroups'],
			adapter: { subgroupMinSize: 32, subgroupMaxSize: 32 },
		})
		expect(device.limits.maxStorageBufferBindingSize).toBe(512)
		expect(device.limits.minUniformBufferOffsetAlignment).toBe(256)
		expect(device.features.has('subgroups')).toBe(true)
		expect(device.adapterInfo.subgroupMinSize).toBe(32)
		expect(device.adapterInfo.subgroupMaxSize).toBe(32)
		expect(new WGSLCounter().device.features.size).toBe(0)
	})

	it('moves real bytes through writeBuffer and copyBufferToBuffer and records writes, layouts, and pipelines', async () => {
		const counter = new WGSLCounter()
		const source = counter.buffer({ size: 16, usage: WGSL_STORAGE_USAGE })
		const destination = counter.buffer({ size: 16, usage: WGSL_STORAGE_USAGE })
		counter.device.queue.writeBuffer(source, 4, Uint32Array.from([7, 9]))
		counter.device.createCommandEncoder().copyBufferToBuffer(source, 4, destination, 0, 8)
		const layoutDescriptor: GPUBindGroupLayoutDescriptor = { label: 'slots', entries: [] }
		counter.device.createBindGroupLayout(layoutDescriptor)
		const pipelineDescriptor: GPUComputePipelineDescriptor = {
			label: 'pipe',
			layout: 'auto',
			compute: { module: counter.device.createShaderModule({ code: '' }), constants: { A: 1 } },
		}
		await counter.device.createComputePipelineAsync(pipelineDescriptor)
		expect(Array.from(new Uint32Array(destination.bytes.buffer))).toStrictEqual([7, 9, 0, 0])
		expect(counter.writes.calls).toStrictEqual([[source, 4, 8]])
		expect(counter.copies.calls).toStrictEqual([[source, 4, destination, 0, 8]])
		expect(counter.layouts.calls).toStrictEqual([[layoutDescriptor]])
		expect(counter.pipelines.calls).toStrictEqual([[pipelineDescriptor]])
		expect(counter.buffers).toStrictEqual([source, destination])
		expect(counter.count('createBuffer')).toBe(2)
	})

	it('puts a raised write error in the innermost matching scope at the next writeBuffer', async () => {
		const counter = new WGSLCounter()
		const { device } = counter
		const target = counter.buffer({ size: 16, usage: WGSL_STORAGE_USAGE })
		counter.raise('validation', 'The write buffer range is invalid.', 'write')
		device.pushErrorScope('validation')
		device.queue.writeBuffer(target, 0, Uint32Array.from([1]))
		expect(await device.popErrorScope()).toStrictEqual({
			message: 'The write buffer range is invalid.',
		})
		device.pushErrorScope('validation')
		device.queue.writeBuffer(target, 0, Uint32Array.from([2]))
		expect(await device.popErrorScope()).toBeNull()
	})

	it('puts a raised error in the innermost scope of its filter at the next submit', async () => {
		const counter = new WGSLCounter()
		const { device } = counter
		counter.raise('validation', 'The command buffer is invalid.')
		device.pushErrorScope('validation')
		device.pushErrorScope('out-of-memory')
		device.queue.submit([])
		const memory = device.popErrorScope()
		const validation = device.popErrorScope()
		expect(await memory).toBeNull()
		expect(await validation).toStrictEqual({ message: 'The command buffer is invalid.' })
		device.pushErrorScope('validation')
		device.queue.submit([])
		expect(await device.popErrorScope()).toBeNull()
		await expect(device.popErrorScope()).rejects.toThrow('no open error scope')
	})

	it('reports the shader rule whose marker the module code carries', async () => {
		const counter = new WGSLCounter()
		const message = {
			type: 'error',
			lineNum: 3,
			linePos: 9,
			length: 1,
			offset: 0,
			message: 'refused',
		} as const
		counter.shader('broken', { messages: [message], error: 'invalid module' })
		counter.device.pushErrorScope('validation')
		const module = counter.device.createShaderModule({ code: 'let broken = 1;' })
		const popped = counter.device.popErrorScope()
		expect((await module.getCompilationInfo()).messages).toStrictEqual([message])
		expect(await popped).toStrictEqual({ message: 'invalid module' })
		const clean = counter.device.createShaderModule({ code: 'fn main() {}' })
		expect((await clean.getCompilationInfo()).messages).toStrictEqual([])
		expect(counter.shaders.calls).toStrictEqual([['let broken = 1;'], ['fn main() {}']])
	})

	it('rejects only the next pipeline creation after refuse', async () => {
		const counter = new WGSLCounter()
		const descriptor: GPUComputePipelineDescriptor = {
			layout: 'auto',
			compute: { module: counter.device.createShaderModule({ code: '' }) },
		}
		counter.refuse('The pipeline is invalid.')
		await expect(counter.device.createComputePipelineAsync(descriptor)).rejects.toThrow(
			'The pipeline is invalid.',
		)
		await expect(counter.device.createComputePipelineAsync(descriptor)).resolves.toHaveProperty(
			'label',
		)
	})

	it('parks onSubmittedWorkDone between hold and release', async () => {
		const counter = new WGSLCounter()
		const settled = createRecorder<readonly []>()
		counter.hold()
		const done = counter.device.queue.onSubmittedWorkDone().then(settled.handler)
		// No event marks a promise as still pending, so a yield shows it has not settled.
		await waitForDelay()
		expect(settled.count).toBe(0)
		counter.release()
		await done
		expect(settled.count).toBe(1)
		await expect(counter.device.queue.onSubmittedWorkDone()).resolves.toBeUndefined()
	})

	it('resolves device.lost with the info lose receives', async () => {
		const counter = new WGSLCounter()
		counter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await expect(counter.device.lost).resolves.toStrictEqual({
			reason: 'unknown',
			message: 'The adapter reset.',
		})
	})

	it('discards recorded calls, writes, layouts, and pipelines on clear and keeps its buffers', () => {
		const counter = new WGSLCounter()
		const target = counter.buffer({ size: 16, usage: WGSL_STORAGE_USAGE })
		counter.device.queue.writeBuffer(target, 0, Uint32Array.from([1]))
		counter.device.createBindGroupLayout({ entries: [] })
		counter.device.createComputePipeline({
			layout: 'auto',
			compute: { module: counter.device.createShaderModule({ code: '' }) },
		})
		counter.clear()
		expect(counter.calls.count).toBe(0)
		expect(counter.writes.count).toBe(0)
		expect(counter.layouts.count).toBe(0)
		expect(counter.pipelines.count).toBe(0)
		expect(counter.buffers).toHaveLength(1)
	})

	it('records device.destroy apart from buffer.destroy', () => {
		const counter = new WGSLCounter()
		counter.buffer({ size: 4, usage: WGSL_STORAGE_USAGE }).destroy()
		expect(counter.count('destroy')).toBe(0)
		expect(counter.count('buffer.destroy')).toBe(1)
		counter.device.destroy()
		expect(counter.count('destroy')).toBe(1)
	})
})

describe('WGSLCounterBuffer', () => {
	it('maps on a later microtask and hands out a copy that unmap detaches', async () => {
		const counter = new WGSLCounter()
		const buffer = counter.buffer({ label: 'staging', size: 8, usage: WGSL_STORAGE_USAGE })
		buffer.bytes.set([1, 2, 3, 4], 0)
		const mapping = buffer.mapAsync(1)
		expect(buffer.mapState).toBe('pending')
		await mapping
		expect(buffer.mapState).toBe('mapped')
		const range = buffer.getMappedRange(0, 4)
		expect(Array.from(new Uint8Array(range))).toStrictEqual([1, 2, 3, 4])
		buffer.unmap()
		expect(range.detached).toBe(true)
		expect(buffer.mapState).toBe('unmapped')
		expect(buffer.label).toBe('staging')
	})

	it('refuses getMappedRange on an unmapped buffer', () => {
		const buffer = new WGSLCounter().buffer({ size: 8, usage: WGSL_STORAGE_USAGE })
		expect(() => buffer.getMappedRange()).toThrow('needs a mapped buffer')
	})

	it('rejects a mapping the buffer was destroyed before', async () => {
		const buffer = new WGSLCounter().buffer({ size: 8, usage: WGSL_STORAGE_USAGE })
		const mapping = buffer.mapAsync(1)
		buffer.destroy()
		await expect(mapping).rejects.toThrow('destroyed before its mapping completed')
		expect(buffer.destroyed).toBe(true)
		await expect(buffer.mapAsync(1)).rejects.toThrow('refuses mapAsync')
		expect(buffer).toBeInstanceOf(WGSLCounterBuffer)
	})
})

describe('computeWGSLWords', () => {
	it('encodes floats as their binary32 words and decodes them back', () => {
		expect(computeWGSLWords([1, -0, 2 ** -149])).toStrictEqual([0x3f80_0000, 0x8000_0000, 1])
		expect(computeWGSLFloats([0x3f80_0000, 0x8000_0000])).toStrictEqual([1, -0])
		expect(Object.is(computeWGSLFloats([0x8000_0000])[0], -0)).toBe(true)
	})
})

describe('WGSL_HALF_CASES', () => {
	it('lists f32 bits that equal each finite half value decoded by its formula', () => {
		const finite = WGSL_HALF_CASES.filter(([half]) => ((half >> 10) & 0x1f) !== 0x1f)
		const decoded = finite.map(([half]) => {
			const sign = half & 0x8000 ? -1 : 1
			const exponent = (half >> 10) & 0x1f
			const fraction = half & 0x3ff
			return exponent === 0
				? sign * fraction * 2 ** -24
				: sign * (1 + fraction / 1024) * 2 ** (exponent - 15)
		})
		expect(computeWGSLWords(decoded)).toStrictEqual(finite.map(([, bits]) => bits))
		expect(finite.length).toBeGreaterThan(8)
	})

	it('lists all-ones exponents with the half fraction shifted under the f32 exponent', () => {
		const special = WGSL_HALF_CASES.filter(([half]) => ((half >> 10) & 0x1f) === 0x1f)
		expect(special.map(([, bits]) => bits)).toStrictEqual(
			special.map(
				([half]) => (((half & 0x8000) << 16) | 0x7f80_0000 | ((half & 0x3ff) << 13)) >>> 0,
			),
		)
		expect(special).toHaveLength(5)
	})
})

describe('WGSL_SUM_VALUES', () => {
	it('holds 1 to 64 and WGSL_PEAK_VALUES peaks at 17.5 and -4', () => {
		expect(WGSL_SUM_VALUES.reduce((total, value) => total + value, 0)).toBe(2080)
		expect(Math.max(...WGSL_PEAK_VALUES.slice(0, 64))).toBe(17.5)
		expect(WGSL_PEAK_VALUES.indexOf(17.5)).toBe(41)
		expect(Math.max(...WGSL_PEAK_VALUES.slice(64))).toBe(-4)
		expect(WGSL_PEAK_VALUES).toHaveLength(128)
	})

	it('holds 64 halves in WGSL_DIAMOND_HALVES that cycle 0, 0.5, 1, and 1.5', () => {
		expect(WGSL_DIAMOND_HALVES.slice(0, 4)).toStrictEqual([0x0000, 0x3800, 0x3c00, 0x3e00])
		expect(WGSL_DIAMOND_HALVES).toHaveLength(64)
	})
})

describe('WGSL_COPY_PROGRAM', () => {
	it('declares the fixture programs with their slots in binding order', () => {
		expect(Object.keys(WGSL_COPY_PROGRAM.slots)).toStrictEqual(['source', 'destination'])
		expect(Object.keys(WGSL_FILL_PROGRAM.slots)).toStrictEqual(['destination'])
		expect(Object.keys(WGSL_PAIR_PROGRAM.slots)).toStrictEqual(['first', 'second', 'destination'])
		expect(Object.keys(WGSL_ADD_PROGRAM.slots)).toStrictEqual(['destination'])
		expect(Object.keys(WGSL_EMPTY_PROGRAM.slots)).toStrictEqual([])
		expect(WGSL_BROKEN_PROGRAM.entry.source).toContain(WGSL_BROKEN_MARKER)
	})

	it('links each primitive program to its one fragment', () => {
		expect(WGSL_PLACE_PROGRAM.fragments).toStrictEqual([WGSL_PLACE])
		expect(WGSL_SUM_PROGRAM.fragments).toStrictEqual([WGSL_SUM])
		expect(WGSL_PEAK_PROGRAM.fragments).toStrictEqual([WGSL_PEAK])
		expect(WGSL_HALF_PROGRAM.fragments).toStrictEqual([WGSL_HALF])
		expect(Object.keys(WGSL_SUM_PROGRAM.slots)).toStrictEqual(['values'])
	})

	it('links the diamond program with WGSL_HALF once, before WGSL_TOTAL_FRAGMENT', () => {
		expect(WGSL_DIAMOND_PROGRAM.fragments).toStrictEqual([WGSL_HALF, WGSL_SUM, WGSL_TOTAL_FRAGMENT])
		const text = renderWGSLProgram(WGSL_DIAMOND_PROGRAM, {
			extensions: { f16: false, subgroups: false },
		})
		expect(text.split('fn widenHalf(bits: u32) -> f32 {')).toHaveLength(2)
		expect(WGSL_COMPOSED_PROGRAM.fragments).toStrictEqual([WGSL_PEAK, WGSL_PLACE])
		expect(requireValue(WGSL_COMPOSED_PROGRAM.fragments[0]).name).toBe('peakPartials')
		expect(WGSL_ROW_PROGRAM.fragments).toStrictEqual([WGSL_ROW_FRAGMENT])
		expect(WGSL_WIDE_PROGRAM.fragments).toContain(WGSL_ROW_FRAGMENT)
	})
})

describe('WGSL_SESSION_GUARDS', () => {
	it('pairs each device guard with each handle guard once', () => {
		expect(WGSL_SESSION_GUARDS).toHaveLength(8)
		expect(WGSL_SESSION_GUARDS).toContainEqual({ device: 'faulted', last: 'aborted' })
		expect(WGSL_SESSION_GUARDS).toContainEqual({ device: 'sound', last: 'open' })
	})
})

describe('WGSLSessionFixture', () => {
	it('reports VALIDATION for encode and write on the settled first batch and accepts bind while open', async () => {
		const fixture = await createWGSLSessionFixture()
		expect(WGSL_STATEMENT_CALLS).toStrictEqual(['bind'])
		expect(WGSL_SESSION_EVENTS).toContain('bind')
		expect(WGSL_SESSION_EVENTS).toContain('write')
		expect(await fixture.perform('encode', 'sound')).toBe('VALIDATION')
		expect(await fixture.perform('write', 'sound')).toBe('VALIDATION')
		expect(await fixture.perform('bind', 'sound')).toBe('accepted')
		expect(fixture.read()).toBe('open')
		expect(fixture.session.status).toBe('open')
	})

	it('accepts write on an open batch and refuses bind on a failed session with its recorded failure', async () => {
		const fixture = await createWGSLSessionFixture()
		expect(await fixture.perform('batch', 'sound')).toBe('accepted')
		expect(await fixture.perform('write', 'sound')).toBe('accepted')
		expect(await fixture.perform('bind', 'sound')).toBe('accepted')
		expect(await fixture.perform('encode', 'sound')).toBe('accepted')
		expect(fixture.read()).toBe('batched')
		expect(await fixture.perform('execute', 'faulted')).toBe('VALIDATION')
		expect(await fixture.perform('prepare', 'sound')).toBe('failure')
		expect(await fixture.perform('bind', 'sound')).toBe('failure')
		expect(await fixture.perform('write', 'sound')).toBe('failure')
		expect(await fixture.perform('execute', 'sound')).toBe('failure')
		expect(fixture.read()).toBe('failed')
	})
})

describe('observeWGSLSessionCase', () => {
	it('pairs the arranged subject with the state and result the session reached', async () => {
		const arrangement = requireValue(WGSL_SESSION_ARRANGEMENTS[0])
		const observed = await observeWGSLSessionCase(arrangement, 'batch', 'sound')
		expect(observed).toStrictEqual({
			label: 'open with a settled batch, batch, sound device',
			subject: { from: 'open', event: 'batch', device: 'sound', last: 'settled' },
			observed: { to: 'batched', result: 'accepted' },
		})
	})
})

describe('classifyWGSLTraceOutcome', () => {
	it('classifies undefined, untimed, and timed trace records distinctly', () => {
		expect(classifyWGSLTraceOutcome(undefined)).toBe('absent')
		expect(
			classifyWGSLTraceOutcome({
				mode: 'pass',
				flushes: 0,
				dispatches: 1,
				copies: 0,
				clears: 0,
				writes: 0,
				bytes: 0,
				switches: 0,
				dropped: 0,
				passes: [{ index: 0, dispatches: 1, switches: 0, cause: 'submit' }],
				statements: [],
			}),
		).toBe('structural')
		expect(
			classifyWGSLTraceOutcome({
				mode: 'pass',
				flushes: 0,
				dispatches: 1,
				copies: 0,
				clears: 0,
				writes: 0,
				bytes: 0,
				switches: 0,
				dropped: 0,
				passes: [{ index: 0, dispatches: 1, switches: 0, cause: 'submit', duration: 1.5 }],
				statements: [],
			}),
		).toBe('timed')
	})
})

describe('driveWGSLTraceTarget', () => {
	it('executes a settled target batch against a WGSLCounter session', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const handle = await driveWGSLTraceTarget({
			counter,
			session,
			binding: statement.bind({ destination: { buffer } }),
			sessionState: 'open',
			batchState: 'settled',
		})
		expect(handle.submitted).toBe(true)
		expect(classifyWGSLTraceOutcome(handle.trace)).toBe('structural')
		await session.destroy()
	})
})

describe('observeWGSLTraceCase', () => {
	it('records matching trace classifications for a live trace cell', async () => {
		const observed = await observeWGSLTraceCase({
			mode: 'pass',
			features: 'timestamp',
			session: 'open',
			batch: 'settled',
			prior: 'absent',
		})
		expect(observed.observed).toStrictEqual({
			batchTrace: 'timed',
			sessionTrace: 'timed',
		})

		const statementCell = await observeWGSLTraceCase({
			mode: 'statement',
			features: 'plain',
			session: 'open',
			batch: 'settled',
			prior: 'absent',
		})
		expect(statementCell.observed).toStrictEqual({
			batchTrace: 'structural',
			sessionTrace: 'structural',
		})

		const lostPending = await observeWGSLTraceCase({
			mode: 'pass',
			features: 'timestamp',
			session: 'failed',
			batch: 'pending',
			prior: 'settled',
		})
		expect(lostPending.observed).toStrictEqual({
			batchTrace: 'absent',
			sessionTrace: 'timed',
		})
	})
})

describe('collectWGSLTraceCases and trace catalogs', () => {
	it('freezes trace axis catalogs and collects all trace matrix configurations', async () => {
		expect(WGSL_TRACE_FEATURES).toStrictEqual(['plain', 'timestamp'])
		expect(WGSL_TRACE_SESSIONS).toStrictEqual(['open', 'failed', 'destroyed', 'batched'])
		expect(WGSL_TRACE_BATCHES).toStrictEqual(['open', 'pending', 'settled', 'aborted', 'faulted'])
		expect(WGSL_TRACE_PRIORS).toStrictEqual(['absent', 'settled'])
		expect(WGSL_TRACE_OUTCOMES).toStrictEqual(['absent', 'structural', 'timed'])
		const cases = await collectWGSLTraceCases()
		expect(cases).toHaveLength(156)
	})
})

describe('hashWGSLWordReference, hashWGSLPairReference, and computeWGSLWelfordReference', () => {
	it('matches known-answer integer hashes and exact single-precision Welford moments', () => {
		expect(hashWGSLWordReference(0)).toBe(0)
		expect(hashWGSLWordReference(1)).toBe(1_753_845_952)
		expect(hashWGSLPairReference(1, 2)).toBe(551_157_761)
		expect(hashWGSLPairReference(2, 1)).toBe(3_310_736_285)
		expect(computeWGSLWelfordReference([])).toStrictEqual([0, 0, 0])
		expect(computeWGSLWelfordReference([2, 4, 4, 4, 5, 5, 7, 9])).toStrictEqual([8, 5, 32])
	})
})
