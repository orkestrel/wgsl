import type {
	WGSLBinding,
	WGSLBindingNode,
	WGSLFieldMap,
	WGSLGrid,
	WGSLProgram,
	WGSLSessionInterface,
	WGSLSlot,
	WGSLSlotMap,
	WGSLStatementInterface,
	WGSLStatementOptions,
	WGSLValueMap,
} from './types.js'
import { isNonNegativeInteger, isObject, isSafeInteger, preview } from '@orkestrel/contract'
import { WGSL_USAGE } from './constants.js'
import { WGSLError } from './errors.js'

/**
 * Runs one prepared program on its session's device and caches a storage bind group per set of slot ranges.
 *
 * @remarks
 * `bind` walks a per-statement `WeakMap` trie keyed on each slot's buffer, byte offset, and byte
 * size, so a repeated range set returns the same `WGSLBinding` without allocating, and a destroyed
 * buffer's entries leave with the buffer. A range set the trie lacks is checked before its bind
 * group is created: thrown with code `ARGUMENT` when the slot names differ from the program's, when
 * a buffer lacks the `storage` usage, when an offset is not a multiple of the device's
 * `minStorageBufferOffsetAlignment`, when a size is under 4 bytes or not a multiple of 4, and when a
 * range passes its buffer's end; with code `LIMIT` when a size passes the device's
 * `maxStorageBufferBindingSize`; and with code `VALIDATION` when a `read_write` slot shares its
 * `GPUBuffer` with any other slot, even over disjoint ranges, because Dawn refuses that pair.
 * `execute` opens a batch on the session, records one dispatch, and resolves when the device
 * finishes it.
 *
 * @example
 * ```ts
 * const statement = await session.prepare(program)
 * const binding = statement.bind({ destination: { buffer } })
 * await statement.execute(binding, { count: 64 }, [1, 1, 1])
 * ```
 */
export class WGSLStatement<
	S extends WGSLSlotMap,
	F extends WGSLFieldMap,
> implements WGSLStatementInterface<S, F> {
	readonly program: WGSLProgram<S, F>
	readonly pipeline: GPUComputePipeline
	readonly uniform: GPUBindGroup
	readonly #session: WGSLSessionInterface
	readonly #layout: GPUBindGroupLayout
	readonly #slots: ReadonlyArray<readonly [name: string, slot: WGSLSlot]>
	readonly #root: WGSLBindingNode<S, F>

	/**
	 * Creates a statement over a pipeline its session prepared.
	 *
	 * @param session - The session whose device creates the bind groups and whose batches run the dispatches
	 * @param options - The program, the pipeline, the storage layout, and the uniform bind group
	 */
	constructor(session: WGSLSessionInterface, options: WGSLStatementOptions<S, F>) {
		const slots: WGSLSlotMap = options.program.slots
		this.program = options.program
		this.pipeline = options.pipeline
		this.uniform = options.uniform
		this.#session = session
		this.#layout = options.layout
		this.#slots = Object.freeze(Object.entries(slots))
		this.#root = {
			next: new WeakMap(),
			binding: this.#slots.length === 0 ? this.#create([]) : undefined,
		}
	}

	bind(buffers: { readonly [K in keyof S]: GPUBufferBinding }): WGSLBinding<S, F> {
		const record: Readonly<Record<string, GPUBufferBinding>> = buffers
		const cached = this.#find(this.#root, record, 0)
		if (cached !== undefined) return cached
		const entries = this.#resolve(record)
		const binding = this.#create(entries)
		this.#store(this.#root, entries, 0, binding)
		return binding
	}

	async execute(
		binding: WGSLBinding<S, F>,
		values: WGSLValueMap<F>,
		grid: WGSLGrid,
		signal?: AbortSignal,
	): Promise<void> {
		const batch = this.#session.batch()
		try {
			batch.encode(binding, values, grid)
		} catch (error) {
			batch.abort()
			throw error
		}
		await batch.execute(signal)
	}

	// Walks the trie one slot per level and returns the cached binding, or `undefined` on a miss; it allocates nothing.
	#find(
		node: WGSLBindingNode<S, F>,
		record: Readonly<Record<string, GPUBufferBinding>>,
		depth: number,
	): WGSLBinding<S, F> | undefined {
		const entry = this.#slots[depth]
		if (entry === undefined) return node.binding
		const binding = record[entry[0]]
		if (!isObject(binding)) return undefined
		const offset = binding.offset ?? 0
		const sizes = node.next.get(binding.buffer)?.get(offset)
		const next = sizes?.get(binding.size ?? binding.buffer.size - offset)
		return next === undefined ? undefined : this.#find(next, record, depth + 1)
	}

	// Checks a range set the trie lacks and returns each slot's range with its offset and size made explicit.
	#resolve(
		record: Readonly<Record<string, GPUBufferBinding>>,
	): ReadonlyArray<Required<GPUBufferBinding>> {
		const name = this.program.name
		const names = this.#slots.map(([slot]) => slot)
		const extra = Object.keys(record).filter((key) => !names.includes(key))
		const missing = names.filter((slot) => !isObject(record[slot]))
		if (extra.length > 0 || missing.length > 0) {
			throw new WGSLError(
				`The program ${preview(name)} binds exactly the slots ${names.map(preview).join(', ') || 'none'}; give each one a buffer range and no other key.`,
				{ code: 'ARGUMENT', context: { name, missing, extra } },
			)
		}
		const limits = this.#session.device.limits
		const entries = this.#slots.map(([slot]) => this.#range(slot, record[slot], limits))
		const shared = names.filter((_slot, index) => this.#aliased(entries, index))
		if (shared.length > 0) {
			throw new WGSLError(
				`The read_write slots ${shared.map(preview).join(', ')} of ${preview(name)} share a GPUBuffer with another slot; Dawn refuses a writable binding beside any other binding of one buffer, even over disjoint ranges, so bind a separate buffer.`,
				{ code: 'VALIDATION', context: { name, slots: shared } },
			)
		}
		return Object.freeze(entries)
	}

	// Checks whether slot `index` is read_write and another slot's range sits on the same buffer.
	#aliased(entries: ReadonlyArray<Required<GPUBufferBinding>>, index: number): boolean {
		if (this.#slots[index]?.[1].access !== 'read_write') return false
		const buffer = entries[index]?.buffer
		return entries.some((other, position) => position !== index && other.buffer === buffer)
	}

	// Checks one slot's range against its buffer and the device limits.
	#range(
		slot: string,
		binding: GPUBufferBinding | undefined,
		limits: GPUSupportedLimits,
	): Required<GPUBufferBinding> {
		const name = this.program.name
		if (binding === undefined || !isObject(binding.buffer)) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} needs a buffer range object whose buffer member holds a GPUBuffer.`,
				{ code: 'ARGUMENT', context: { name, slot } },
			)
		}
		const { buffer } = binding
		if ((buffer.usage & WGSL_USAGE.storage) === 0) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} needs a buffer with the storage usage (WGSL_USAGE.storage); its usage is ${buffer.usage}.`,
				{ code: 'ARGUMENT', context: { name, slot, usage: buffer.usage } },
			)
		}
		const offset = binding.offset ?? 0
		const alignment = limits.minStorageBufferOffsetAlignment
		if (!isNonNegativeInteger(offset) || !isSafeInteger(offset) || offset % alignment !== 0) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} starts at ${preview(offset)}; a storage offset must be a non-negative multiple of the device's ${alignment}-byte alignment.`,
				{ code: 'ARGUMENT', context: { name, slot, offset, alignment } },
			)
		}
		const size = binding.size ?? buffer.size - offset
		if (!isSafeInteger(size) || size < 4 || size % 4 !== 0) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} spans ${preview(size)} bytes; a storage range must span a multiple of 4 bytes, at least 4.`,
				{ code: 'ARGUMENT', context: { name, slot, size } },
			)
		}
		if (offset + size > buffer.size) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} ends at byte ${offset + size}, past its buffer's ${buffer.size} bytes.`,
				{ code: 'ARGUMENT', context: { name, slot, offset, size, length: buffer.size } },
			)
		}
		if (size > limits.maxStorageBufferBindingSize) {
			throw new WGSLError(
				`The slot ${preview(slot)} of ${preview(name)} spans ${size} bytes, past the device's maxStorageBufferBindingSize of ${limits.maxStorageBufferBindingSize}; split the range.`,
				{
					code: 'LIMIT',
					context: { name, slot, size, limit: limits.maxStorageBufferBindingSize },
				},
			)
		}
		return Object.freeze({ buffer, offset, size })
	}

	// Creates the storage bind group of one checked range set, one entry per slot in binding order.
	#create(entries: ReadonlyArray<Required<GPUBufferBinding>>): WGSLBinding<S, F> {
		const group = this.#session.device.createBindGroup({
			label: this.program.name,
			layout: this.#layout,
			entries: entries.map((resource, binding) => ({ binding, resource })),
		})
		return Object.freeze({ statement: this, group })
	}

	// Adds the levels a new range set needs below `node`, ending at the node that holds `binding`.
	#store(
		node: WGSLBindingNode<S, F>,
		entries: ReadonlyArray<Required<GPUBufferBinding>>,
		depth: number,
		binding: WGSLBinding<S, F>,
	): void {
		const entry = entries[depth]
		if (entry === undefined) return
		const offsets =
			node.next.get(entry.buffer) ?? new Map<number, Map<number, WGSLBindingNode<S, F>>>()
		const sizes = offsets.get(entry.offset) ?? new Map<number, WGSLBindingNode<S, F>>()
		const leaf = depth === entries.length - 1 ? binding : undefined
		const found = sizes.get(entry.size)
		const child: WGSLBindingNode<S, F> = found ?? { next: new WeakMap(), binding: leaf }
		sizes.set(entry.size, child)
		offsets.set(entry.offset, sizes)
		node.next.set(entry.buffer, offsets)
		this.#store(child, entries, depth + 1, binding)
	}
}
