/**
 * Lists the condition codes a `WGSLError` carries.
 *
 * @remarks
 * `ARGUMENT` marks a malformed argument, `COMPILE` a shader the compiler refuses, `VALIDATION` a
 * declaration or command the package or the device refuses, `LIMIT` an exceeded device limit,
 * `HOST` a lost device, `DESTROYED` a call after `destroy`, and `ABORT` an aborted signal or batch.
 *
 * @example
 * ```ts
 * WGSL_ERROR_CODES.includes('VALIDATION') // true
 * ```
 */
export const WGSL_ERROR_CODES = Object.freeze([
	'ARGUMENT',
	'COMPILE',
	'VALIDATION',
	'LIMIT',
	'HOST',
	'DESTROYED',
	'ABORT',
] as const)

/**
 * Keys the global brand a `WGSLError` carries, so another installed copy recognizes it.
 *
 * @remarks
 * The key follows the package-and-class form, `Symbol.for('<package>.<ClassName>')`. The brand is
 * a recognition marker and never proof that the class's constructor ran.
 *
 * @example
 * ```ts
 * WGSL_ERROR_BRAND === Symbol.for('@orkestrel/wgsl.WGSLError') // true
 * ```
 */
export const WGSL_ERROR_BRAND: unique symbol = Symbol.for('@orkestrel/wgsl.WGSLError')

/**
 * Lists the scalar types a uniform struct member can hold.
 *
 * @remarks
 * Each scalar aligns to 4 bytes and takes 4 bytes in the `uniform` and `storage` address spaces.
 *
 * @example
 * ```ts
 * WGSL_SCALARS.includes('f32') // true
 * ```
 */
export const WGSL_SCALARS = Object.freeze(['u32', 'i32', 'f32'] as const)

/**
 * Lists the access modes a storage slot can declare.
 *
 * @remarks
 * Each member mirrors the WGSL `var<storage, ACCESS>` access mode of the same spelling.
 *
 * @example
 * ```ts
 * WGSL_ACCESSES.includes('read_write') // true
 * ```
 */
export const WGSL_ACCESSES = Object.freeze(['read', 'read_write'] as const)

/**
 * Maps each WGSL extension a fragment variant can enable to the device feature that admits it.
 *
 * @remarks
 * Each key mirrors the WGSL `enable` directive of the same spelling, and each value mirrors the
 * WebGPU `GPUFeatureName` a device reports in `device.features`. The key order is the order in
 * which a rendered program emits its `enable` directives.
 *
 * @example
 * ```ts
 * WGSL_EXTENSIONS.f16 // 'shader-f16'
 * ```
 */
export const WGSL_EXTENSIONS = Object.freeze({ f16: 'shader-f16', subgroups: 'subgroups' } as const)

/**
 * Mirrors the WebGPU `GPUBufferUsage` bit values under one-word members.
 *
 * @remarks
 * `read` mirrors `MAP_READ`, `write` mirrors `MAP_WRITE`, `source` mirrors `COPY_SRC`,
 * `destination` mirrors `COPY_DST`, `uniform` mirrors `UNIFORM`, `storage` mirrors `STORAGE`,
 * `indirect` mirrors `INDIRECT`, and `query` mirrors `QUERY_RESOLVE`. The library declares
 * `GPUBufferUsage` only as a type, so `src/core` reads these values instead.
 *
 * @example
 * ```ts
 * WGSL_USAGE.uniform | WGSL_USAGE.destination // 72
 * ```
 */
export const WGSL_USAGE = Object.freeze({
	read: 0x0001,
	write: 0x0002,
	source: 0x0004,
	destination: 0x0008,
	uniform: 0x0040,
	storage: 0x0080,
	indirect: 0x0100,
	query: 0x0200,
} as const)

/**
 * Mirrors the WebGPU `GPUMapMode` bit values under one-word members.
 *
 * @remarks
 * `read` mirrors `READ` and `write` mirrors `WRITE`.
 *
 * @example
 * ```ts
 * WGSL_MAP.read // 1
 * ```
 */
export const WGSL_MAP = Object.freeze({ read: 0x0001, write: 0x0002 } as const)

/**
 * Mirrors the WebGPU `GPUShaderStage` bit value of the compute stage.
 *
 * @remarks
 * `compute` mirrors `COMPUTE`.
 *
 * @example
 * ```ts
 * WGSL_STAGE.compute // 4
 * ```
 */
export const WGSL_STAGE = Object.freeze({ compute: 0x0004 } as const)

/**
 * Holds the default byte capacity of a session's uniform slab.
 *
 * @remarks
 * The session's `uniform.size` option replaces it. At a 256-byte offset alignment the default
 * holds 256 dispatches before a batch flushes.
 *
 * @example
 * ```ts
 * WGSL_UNIFORM_SIZE // 65536
 * ```
 */
export const WGSL_UNIFORM_SIZE = 65_536
