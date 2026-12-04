import type { WGSLFragment } from './types.js'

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

/**
 * Holds the fragment that reads a workgroup's two-axis index from the entry's `Dispatch` struct.
 *
 * @remarks
 * It declares `fn readPlace(dispatch: Dispatch) -> u32`, which returns
 * `dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x`, the statement of
 * `@orkestrel/infer`'s `readPlace`. `Dispatch` holds only values that stay uniform across a
 * workgroup, so a call that returns early on the result stays in uniform control flow before a
 * later `workgroupBarrier()`. `Invocation` holds the per-lane builtins and is not a parameter. Pair
 * the fragment with `computeWGSLGrid`, and multiply by the workgroup size and add
 * `invocation.local_invocation_index` for an invocation's index. It reads no binding and no uniform
 * member.
 *
 * @example
 * ```ts
 * createWGSLProgram({ name: 'clear', entry, slots, uniform, uses: [WGSL_PLACE] }).fragments // [WGSL_PLACE]
 * ```
 */
export const WGSL_PLACE: WGSLFragment = Object.freeze({
	name: 'readPlace',
	source: [
		'fn readPlace(dispatch: Dispatch) -> u32 {',
		'\treturn dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
})

/**
 * Holds the fragment that sums one `f32` value from each invocation of a 64-invocation workgroup.
 *
 * @remarks
 * It declares `var<workgroup> sumShared: array<f32, 64>`, 256 bytes, and
 * `fn sumPartials(invocation: Invocation, value: f32) -> f32`, which returns the workgroup's total
 * to every invocation. The entry's workgroup size must hold 64 invocations, and every invocation
 * must call it from uniform control flow. It takes `Invocation` and never `Dispatch`, because it
 * reads only `local_invocation_index` and, in the variant, `subgroup_invocation_id`. The default
 * body reduces in a tree of halving strides. The
 * `subgroups` variant stores each subgroup's `subgroupAdd` partial at its first invocation's index
 * and `0.0` elsewhere, and invocation 0 adds the 64 entries in index order between 2 barriers; the
 * variant is `reordered`, so its rounding order differs from the default body's. It reads no
 * binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_SUM.variant?.extension // 'subgroups'
 * ```
 */
export const WGSL_SUM: WGSLFragment = Object.freeze({
	name: 'sumPartials',
	source: [
		'var<workgroup> sumShared: array<f32, 64>;',
		'',
		'fn sumPartials(invocation: Invocation, value: f32) -> f32 {',
		'\tlet local = invocation.local_invocation_index;',
		'\tsumShared[local] = value;',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 32u; stride > 0u; stride = stride >> 1u) {',
		'\t\tif (local < stride) {',
		'\t\t\tsumShared[local] = sumShared[local] + sumShared[local + stride];',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tlet total = sumShared[0];',
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variant: Object.freeze({
		extension: 'subgroups',
		source: [
			'var<workgroup> sumShared: array<f32, 64>;',
			'',
			'fn sumPartials(invocation: Invocation, value: f32) -> f32 {',
			'\tlet local = invocation.local_invocation_index;',
			'\tlet partial = subgroupAdd(value);',
			'\tsumShared[local] = select(0.0, partial, invocation.subgroup_invocation_id == 0u);',
			'\tworkgroupBarrier();',
			'\tif (local == 0u) {',
			'\t\tvar acc = 0.0;',
			'\t\tfor (var i = 0u; i < 64u; i += 1u) {',
			'\t\t\tacc = acc + sumShared[i];',
			'\t\t}',
			'\t\tsumShared[0] = acc;',
			'\t}',
			'\tworkgroupBarrier();',
			'\tlet total = sumShared[0];',
			'\tworkgroupBarrier();',
			'\treturn total;',
			'}',
		].join('\n'),
	}),
})

/**
 * Holds the fragment that finds the largest `f32` value across the invocations of a 64-invocation workgroup.
 *
 * @remarks
 * It declares `var<workgroup> peakShared: array<f32, 64>`, 256 bytes, and
 * `fn peakPartials(invocation: Invocation, value: f32) -> f32`, which returns the workgroup's
 * maximum to every invocation. The entry's workgroup size must hold 64 invocations, and every
 * invocation must call it from uniform control flow. It takes `Invocation` and never `Dispatch`. The
 * default body reduces with `max` in a tree of halving strides. The `subgroups` variant is
 * `reordered`: it stores each subgroup's `subgroupMax` partial at its first invocation's index and
 * the lowest finite `f32` (`-3.4028234663852886e38`) elsewhere, and invocation 0 folds the 64 entries
 * with `max` between 2 barriers (matching `@orkestrel/infer`, so it returns `-3.4028234663852886e38`
 * rather than `-Infinity` when every input is `-Infinity`). It reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_PEAK.variant?.extension // 'subgroups'
 * ```
 */
export const WGSL_PEAK: WGSLFragment = Object.freeze({
	name: 'peakPartials',
	source: [
		'var<workgroup> peakShared: array<f32, 64>;',
		'',
		'fn peakPartials(invocation: Invocation, value: f32) -> f32 {',
		'\tlet local = invocation.local_invocation_index;',
		'\tpeakShared[local] = value;',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 32u; stride > 0u; stride = stride >> 1u) {',
		'\t\tif (local < stride) {',
		'\t\t\tpeakShared[local] = max(peakShared[local], peakShared[local + stride]);',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tlet largest = peakShared[0];',
		'\tworkgroupBarrier();',
		'\treturn largest;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variant: Object.freeze({
		extension: 'subgroups',
		source: [
			'var<workgroup> peakShared: array<f32, 64>;',
			'',
			'fn peakPartials(invocation: Invocation, value: f32) -> f32 {',
			'\tlet local = invocation.local_invocation_index;',
			'\tlet partial = subgroupMax(value);',
			'\tpeakShared[local] = select(-3.4028234663852886e38, partial, invocation.subgroup_invocation_id == 0u);',
			'\tworkgroupBarrier();',
			'\tif (local == 0u) {',
			'\t\tvar acc = -3.4028234663852886e38;',
			'\t\tfor (var i = 0u; i < 64u; i += 1u) {',
			'\t\t\tacc = max(acc, peakShared[i]);',
			'\t\t}',
			'\t\tpeakShared[0] = acc;',
			'\t}',
			'\tworkgroupBarrier();',
			'\tlet largest = peakShared[0];',
			'\tworkgroupBarrier();',
			'\treturn largest;',
			'}',
		].join('\n'),
	}),
})

/**
 * Holds the fragment that widens the IEEE 754 half-precision bits in the low 16 bits of a `u32` to an `f32`.
 *
 * @remarks
 * It declares `fn widenHalf(bits: u32) -> f32`, which takes neither `Invocation` nor `Dispatch`
 * and builds the result from integer bit operations, so
 * signed zeros, subnormals, infinities, and NaN payloads widen exactly and no `f16` extension is
 * needed. An exponent of `0x1f` keeps the fraction under an all-ones `f32` exponent, so infinities
 * stay infinite and NaN payloads survive. A subnormal half rebuilds its `f32` bits from
 * `firstLeadingBit(fraction)`: the leading bit sets the exponent and the bits under it shift into
 * the `f32` fraction, with no float arithmetic. It reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_HALF.name // 'widenHalf'
 * ```
 */
export const WGSL_HALF: WGSLFragment = Object.freeze({
	name: 'widenHalf',
	source: [
		'fn widenHalf(bits: u32) -> f32 {',
		'\tlet sign = (bits & 0x8000u) << 16u;',
		'\tlet exponent = (bits >> 10u) & 0x1fu;',
		'\tlet fraction = bits & 0x3ffu;',
		'\tif (exponent == 0x1fu) {',
		'\t\treturn bitcast<f32>(sign | 0x7f800000u | (fraction << 13u));',
		'\t}',
		'\tif (exponent != 0u) {',
		'\t\treturn bitcast<f32>(sign | ((exponent + 112u) << 23u) | (fraction << 13u));',
		'\t}',
		'\tif (fraction == 0u) {',
		'\t\treturn bitcast<f32>(sign);',
		'\t}',
		'\tlet top = firstLeadingBit(fraction);',
		'\treturn bitcast<f32>(sign | ((top + 103u) << 23u) | ((fraction << (23u - top)) & 0x7fffffu));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
})
