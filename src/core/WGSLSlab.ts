import type {
	WGSLFieldMap,
	WGSLSlabInterface,
	WGSLSlabOptions,
	WGSLStruct,
	WGSLValueMap,
} from './types.js'
import { isSafeInteger, preview } from '@orkestrel/contract'
import { WGSL_USAGE } from './constants.js'
import { WGSLError } from './errors.js'

/**
 * Packs each dispatch's uniform values into one host buffer at the device's uniform offset alignment and uploads them in one write.
 *
 * @remarks
 * The slab owns one `ArrayBuffer` with a `Uint32Array` view and a `Float32Array` view over it, and
 * caches a split integer/float field plan per `WGSLStruct` so multi-field writes step directly into
 * each typed view without per-field type branching. An `f32` member writes through the float view,
 * so `-0` and subnormals keep their binary32 patterns; a `u32` or `i32` member writes through the
 * unsigned view, so `-5` stores `0xFFFFFFFB`. Each write starts at the next multiple of the
 * device's `minUniformBufferOffsetAlignment`. A write that meets a missing value zeroes the span it
 * started and throws, so the bytes past `used` stay zero. `clear` zeroes the bytes the written
 * values spanned.
 * The constructor throws with code `ARGUMENT` when `capacity` is not a positive safe multiple of 4
 * or passes the buffer's size, when the buffer lacks the `uniform` or `destination` usage, and when
 * the device reports an alignment that is not a positive safe multiple of 4.
 *
 * @example
 * ```ts
 * const slab = new WGSLSlab(device, { buffer, capacity: 65536 })
 * slab.write(createWGSLStruct('Shape', { rows: 'u32' }), { rows: 64 }) // 0
 * slab.upload()
 * ```
 */
export class WGSLSlab implements WGSLSlabInterface {
	readonly #device: GPUDevice
	readonly #buffer: GPUBuffer
	readonly #capacity: number
	readonly #alignment: number
	readonly #mask: number
	readonly #bytes: ArrayBuffer
	readonly #words: Uint32Array
	readonly #floats: Float32Array
	readonly #plans = new WeakMap<
		WGSLStruct,
		readonly [
			wordNames: readonly string[],
			wordOffsets: readonly number[],
			floatNames: readonly string[],
			floatOffsets: readonly number[],
		]
	>()
	#planStruct: WGSLStruct | undefined
	#plan:
		| readonly [
				wordNames: readonly string[],
				wordOffsets: readonly number[],
				floatNames: readonly string[],
				floatOffsets: readonly number[],
		  ]
		| undefined
	#used = 0

	/**
	 * Creates an empty slab over a uniform buffer.
	 *
	 * @param device - The device whose queue receives the upload and whose limits set the alignment
	 * @param options - The uniform buffer and the slab's byte capacity
	 */
	constructor(device: GPUDevice, options: WGSLSlabOptions) {
		const { buffer, capacity } = options
		const alignment = device.limits.minUniformBufferOffsetAlignment
		if (!isSafeInteger(capacity) || capacity < 4 || capacity % 4 !== 0) {
			throw new WGSLError(
				`A slab capacity must be a positive safe multiple of 4 bytes; received ${preview(capacity)}.`,
				{ code: 'ARGUMENT', context: { capacity } },
			)
		}
		if (
			(buffer.usage & WGSL_USAGE.uniform) === 0 ||
			(buffer.usage & WGSL_USAGE.destination) === 0
		) {
			throw new WGSLError(
				`A slab buffer must carry the uniform and destination usages (WGSL_USAGE.uniform | WGSL_USAGE.destination); its usage is ${buffer.usage}.`,
				{ code: 'ARGUMENT', context: { usage: buffer.usage } },
			)
		}
		if (capacity > buffer.size) {
			throw new WGSLError(
				`A slab capacity of ${capacity} bytes passes its buffer's ${buffer.size} bytes.`,
				{ code: 'ARGUMENT', context: { capacity, size: buffer.size } },
			)
		}
		if (!isSafeInteger(alignment) || alignment < 4 || alignment % 4 !== 0) {
			throw new WGSLError(
				`The device reports a minUniformBufferOffsetAlignment of ${preview(alignment)}; a slab needs a positive safe multiple of 4.`,
				{ code: 'ARGUMENT', context: { alignment } },
			)
		}
		this.#device = device
		this.#buffer = buffer
		this.#capacity = capacity
		this.#alignment = alignment
		this.#mask =
			capacity <= 0x4000_0000 && alignment <= 0x4000_0000 && (alignment & (alignment - 1)) === 0
				? alignment - 1
				: -1
		this.#bytes = new ArrayBuffer(capacity)
		this.#words = new Uint32Array(this.#bytes)
		this.#floats = new Float32Array(this.#bytes)
	}

	get capacity(): number {
		return this.#capacity
	}

	get used(): number {
		return this.#used
	}

	write<F extends WGSLFieldMap>(
		struct: WGSLStruct<F>,
		values: WGSLValueMap<F>,
	): number | undefined {
		const offset =
			this.#mask >= 0
				? (this.#used + this.#mask) & ~this.#mask
				: this.#used % this.#alignment === 0
					? this.#used
					: this.#used + (this.#alignment - (this.#used % this.#alignment))
		if (offset + struct.size > this.#capacity) {
			if (struct.size > this.#capacity) {
				throw new WGSLError(
					`The struct ${preview(struct.name)} takes ${struct.size} bytes, more than the slab's ${this.#capacity}; raise the uniform size.`,
					{ code: 'ARGUMENT', context: { name: struct.name, size: struct.size } },
				)
			}
			return undefined
		}
		const record: Readonly<Record<string, number>> = values
		const base = this.#mask >= 0 ? offset >>> 2 : offset / 4
		const { members } = struct
		const first = members[0]
		if (members.length === 1 && first !== undefined) {
			const value = record[first.name]
			if (typeof value !== 'number') {
				throw new WGSLError(
					`The values for ${preview(struct.name)} carry no number for the field ${preview(first.name)}.`,
					{ code: 'ARGUMENT', context: { name: struct.name, field: first.name } },
				)
			}
			// `typeof value === 'number'` preserves `-0` and `NaN` when assigned through the float view.
			if (first.element === 'f32') this.#floats[base + first.word] = value
			else this.#words[base + first.word] = value
			this.#used = offset + struct.size
			return offset
		}
		const plan =
			this.#planStruct === struct && this.#plan !== undefined
				? this.#plan
				: this.#resolvePlan(struct)
		const wordNames = plan[0]
		const wordOffsets = plan[1]
		const wordCount = wordNames.length
		const words = this.#words
		for (let i = 0; i < wordCount; i += 1) {
			const name = wordNames[i]
			const word = wordOffsets[i]
			if (name === undefined || word === undefined) continue
			const value = record[name]
			if (typeof value !== 'number') {
				words.fill(0, base, base + struct.size / 4)
				throw new WGSLError(
					`The values for ${preview(struct.name)} carry no number for the field ${preview(name)}.`,
					{ code: 'ARGUMENT', context: { name: struct.name, field: name } },
				)
			}
			words[base + word] = value
		}
		const floatNames = plan[2]
		const floatOffsets = plan[3]
		const floatCount = floatNames.length
		const floats = this.#floats
		for (let i = 0; i < floatCount; i += 1) {
			const name = floatNames[i]
			const word = floatOffsets[i]
			if (name === undefined || word === undefined) continue
			const value = record[name]
			if (typeof value !== 'number') {
				words.fill(0, base, base + struct.size / 4)
				throw new WGSLError(
					`The values for ${preview(struct.name)} carry no number for the field ${preview(name)}.`,
					{ code: 'ARGUMENT', context: { name: struct.name, field: name } },
				)
			}
			// `typeof value === 'number'` preserves `-0` and `NaN` when assigned through the float view.
			floats[base + word] = value
		}
		this.#used = offset + struct.size
		return offset
	}

	upload(): void {
		if (this.#used === 0) return
		this.#device.queue.writeBuffer(this.#buffer, 0, this.#bytes, 0, this.#used)
	}

	clear(): void {
		if (this.#used === 0) return
		this.#words.fill(0, 0, this.#mask >= 0 ? this.#used >>> 2 : this.#used / 4)
		this.#used = 0
	}

	// Splits a struct's members into integer-word and float arrays once per struct identity and remembers the last plan inline.
	#resolvePlan(
		struct: WGSLStruct,
	): readonly [
		wordNames: readonly string[],
		wordOffsets: readonly number[],
		floatNames: readonly string[],
		floatOffsets: readonly number[],
	] {
		const cached = this.#plans.get(struct)
		if (cached !== undefined) {
			this.#planStruct = struct
			this.#plan = cached
			return cached
		}
		const wordMembers = struct.members.filter((member) => member.element !== 'f32')
		const floatMembers = struct.members.filter((member) => member.element === 'f32')
		const plan: readonly [
			wordNames: readonly string[],
			wordOffsets: readonly number[],
			floatNames: readonly string[],
			floatOffsets: readonly number[],
		] = [
			wordMembers.map((member) => member.name),
			wordMembers.map((member) => member.word),
			floatMembers.map((member) => member.name),
			floatMembers.map((member) => member.word),
		]
		this.#plans.set(struct, plan)
		this.#planStruct = struct
		this.#plan = plan
		return plan
	}
}
