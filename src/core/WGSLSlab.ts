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
 * steps a struct's frozen `members` for each write. An `f32` member writes through the float view,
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
		for (const member of members) {
			const value = record[member.name]
			if (typeof value !== 'number') {
				this.#words.fill(0, base, base + struct.size / 4)
				throw new WGSLError(
					`The values for ${preview(struct.name)} carry no number for the field ${preview(member.name)}.`,
					{ code: 'ARGUMENT', context: { name: struct.name, field: member.name } },
				)
			}
			// `typeof value === 'number'` preserves `-0` and `NaN` when assigned through the float view.
			if (member.element === 'f32') this.#floats[base + member.word] = value
			else this.#words[base + member.word] = value
		}
		this.#used = offset + struct.size
		return offset
	}

	upload(): void {
		if (this.#used === 0) return
		this.#device.queue.writeBuffer(this.#buffer, 0, this.#bytes, 0, this.#used)
	}

	clear(): void {
		this.#words.fill(0, 0, this.#used / 4)
		this.#used = 0
	}
}
