import type { WGSLFragment, WGSLReduceElement, WGSLScalar, WGSLStorageElement } from './types.js'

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
 * Lists the element types a storage slot array can hold.
 *
 * @remarks
 * Covers 32-bit and 16-bit scalars, 2-lane and 4-lane vectors whose WGSL alignment matches their
 * byte stride, and 32-bit atomic integers. Three-lane vectors are excluded because their 16-byte
 * alignment pads 12-byte values in storage arrays. `WGSLStorageElement` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_STORAGE_ELEMENTS.includes('vec4f') // true
 * ```
 */
export const WGSL_STORAGE_ELEMENTS = Object.freeze([
	'u32',
	'i32',
	'f32',
	'f16',
	'vec2u',
	'vec2i',
	'vec2f',
	'vec2h',
	'vec4u',
	'vec4i',
	'vec4f',
	'vec4h',
	'atomic<u32>',
	'atomic<i32>',
] as const)

/**
 * Maps each storage slot element type to its WGSL array stride in bytes.
 *
 * @remarks
 * Every key matches a member of `WGSL_STORAGE_ELEMENTS`, and each stride equals the element's
 * host-shareable size and alignment in the `storage` address space.
 *
 * @example
 * ```ts
 * WGSL_STORAGE_STRIDES.vec4f // 16
 * ```
 */
export const WGSL_STORAGE_STRIDES: Readonly<Record<WGSLStorageElement, number>> = Object.freeze({
	u32: 4,
	i32: 4,
	f32: 4,
	f16: 2,
	vec2u: 8,
	vec2i: 8,
	vec2f: 8,
	vec2h: 4,
	vec4u: 16,
	vec4i: 16,
	vec4f: 16,
	vec4h: 8,
	'atomic<u32>': 4,
	'atomic<i32>': 4,
})

/**
 * Lists the scalar types a pipeline-overridable constant can declare.
 *
 * @remarks
 * Mirrors the W3C WGSL `override` scalar types (`bool`, `u32`, `i32`, and `f32`).
 * `WGSLOverrideScalar` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_OVERRIDE_SCALARS.includes('bool') // true
 * ```
 */
export const WGSL_OVERRIDE_SCALARS = Object.freeze(['bool', 'u32', 'i32', 'f32'] as const)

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
 * Lists the roles a rendered program section can hold, in the order a rendered program emits them.
 *
 * @remarks
 * `requires` marks language-extension directives, `enable` marks extension directives, `override`
 * marks pipeline-overridable constant declarations, `struct` marks the uniform `struct`
 * declaration, `dispatch` marks the `Dispatch` entry input struct, `invocation` marks the
 * `Invocation` entry input struct, `bindings` marks the `@group`/`@binding` lines, `fragment`
 * marks one linked fragment's body, and `entry` marks the compute entry point. A `WGSLSection`
 * carries one of these roles so a compiler message maps back to the section whose text produced
 * it.
 *
 * @example
 * ```ts
 * WGSL_SECTION_ROLES.includes('fragment') // true
 * ```
 */
export const WGSL_SECTION_ROLES = Object.freeze([
	'requires',
	'enable',
	'override',
	'struct',
	'dispatch',
	'invocation',
	'bindings',
	'fragment',
	'entry',
] as const)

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
 * Lists the WGSL language extensions a fragment variant can require.
 *
 * @remarks
 * Each member mirrors the W3C WGSL `requires` directive name and the corresponding entry in
 * `navigator.gpu.wgslLanguageFeatures`. Order matches the order in which a rendered program emits
 * its `requires` directives. `WGSLLanguage` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_LANGUAGES.includes('subgroup_id') // true
 * ```
 */
export const WGSL_LANGUAGES = Object.freeze([
	'packed_4x8_integer_dot_product',
	'subgroup_id',
] as const)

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
 * Lists the modes a session's tracer runs in.
 *
 * @remarks
 * `off` records nothing, `pass` records each compute pass the batch would open anyway, and
 * `statement` ends the compute pass after every dispatch so each pass's GPU time belongs to one
 * program. `WGSLTraceMode` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_TRACE_MODES.includes('pass') // true
 * ```
 */
export const WGSL_TRACE_MODES = Object.freeze(['off', 'pass', 'statement'] as const)

/**
 * Lists the causes that can end a recorded compute pass in a batch trace.
 *
 * @remarks
 * `WGSLTraceCause` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_TRACE_CAUSES.includes('write') // true
 * ```
 */
export const WGSL_TRACE_CAUSES = Object.freeze([
	'copy',
	'clear',
	'write',
	'read',
	'flush',
	'statement',
	'submit',
] as const)

/**
 * Holds the default number of compute passes a traced batch records.
 *
 * @remarks
 * The session's `trace.capacity` option replaces it, from 1 to 2048. Each pass takes 2 entries of
 * the session's timestamp query set, and each pass past the capacity counts in
 * `WGSLTraceRecord.dropped`.
 *
 * @example
 * ```ts
 * WGSL_TRACE_CAPACITY // 512
 * ```
 */
export const WGSL_TRACE_CAPACITY = 512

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
	variants: Object.freeze([]),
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
 * and `0.0` elsewhere, and invocation 0 folds the 64 entries with four accumulators in strides of 4
 * between 2 barriers; the variant is `reordered`, so its rounding order differs from the default
 * body's. It reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_SUM.variants[0]?.extensions // ['subgroups']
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
	variants: Object.freeze([
		Object.freeze({
			extensions: Object.freeze(['subgroups'] as const),
			source: [
				'var<workgroup> sumShared: array<f32, 64>;',
				'',
				'fn sumPartials(invocation: Invocation, value: f32) -> f32 {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupAdd(value);',
				'\tsumShared[local] = select(0.0, partial, invocation.subgroup_invocation_id == 0u);',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar a0 = 0.0;',
				'\t\tvar a1 = 0.0;',
				'\t\tvar a2 = 0.0;',
				'\t\tvar a3 = 0.0;',
				'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
				'\t\t\ta0 = a0 + sumShared[i];',
				'\t\t\ta1 = a1 + sumShared[i + 1u];',
				'\t\t\ta2 = a2 + sumShared[i + 2u];',
				'\t\t\ta3 = a3 + sumShared[i + 3u];',
				'\t\t}',
				'\t\tsumShared[0] = (a0 + a1) + (a2 + a3);',
				'\t}',
				'\tworkgroupBarrier();',
				'\tlet total = sumShared[0];',
				'\tworkgroupBarrier();',
				'\treturn total;',
				'}',
			].join('\n'),
		}),
	]),
	workgroup: 64,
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
 * with `max` across four accumulators in strides of 4 between 2 barriers (matching `@orkestrel/infer`,
 * so it returns `-3.4028234663852886e38` rather than `-Infinity` when every input is `-Infinity`). It
 * reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_PEAK.variants[0]?.extensions // ['subgroups']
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
	variants: Object.freeze([
		Object.freeze({
			extensions: Object.freeze(['subgroups'] as const),
			source: [
				'var<workgroup> peakShared: array<f32, 64>;',
				'',
				'fn peakPartials(invocation: Invocation, value: f32) -> f32 {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupMax(value);',
				'\tpeakShared[local] = select(-3.4028234663852886e38, partial, invocation.subgroup_invocation_id == 0u);',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar a0 = -3.4028234663852886e38;',
				'\t\tvar a1 = -3.4028234663852886e38;',
				'\t\tvar a2 = -3.4028234663852886e38;',
				'\t\tvar a3 = -3.4028234663852886e38;',
				'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
				'\t\t\ta0 = max(a0, peakShared[i]);',
				'\t\t\ta1 = max(a1, peakShared[i + 1u]);',
				'\t\t\ta2 = max(a2, peakShared[i + 2u]);',
				'\t\t\ta3 = max(a3, peakShared[i + 3u]);',
				'\t\t}',
				'\t\tpeakShared[0] = max(max(a0, a1), max(a2, a3));',
				'\t}',
				'\tworkgroupBarrier();',
				'\tlet largest = peakShared[0];',
				'\tworkgroupBarrier();',
				'\treturn largest;',
				'}',
			].join('\n'),
		}),
	]),
	workgroup: 64,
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
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that reads, writes, and takes dot products of bytes, nibbles, and halves packed in a `u32` word.
 *
 * @remarks
 * Declares `signByte`, `readWordByte`, `readWordHalf`, `unpackSignedBytes`, `packSignedBytes`,
 * `unpackSignedNibbles`, `unpackUnsignedNibbles`, `packNibbles`, `dotSignedBytes`, and
 * `dotUnsignedBytes`. The `packed_4x8_integer_dot_product` variant delegates `dotSignedBytes` and
 * `dotUnsignedBytes` to `dot4I8Packed` and `dot4U8Packed` with bit-identical (`exact`) results.
 * `unpackWGSLBytes` and `packWGSLBytes` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_BYTES.name // 'bytes'
 * ```
 */
export const WGSL_BYTES: WGSLFragment = Object.freeze({
	name: 'bytes',
	source: [
		'fn signByte(value: u32) -> i32 {',
		'\treturn bitcast<i32>(value << 24u) >> 24u;',
		'}',
		'',
		'fn readWordByte(word: u32, lane: u32) -> u32 {',
		'\treturn (word >> ((lane & 3u) * 8u)) & 0xffu;',
		'}',
		'',
		'fn readWordHalf(word: u32, lane: u32) -> u32 {',
		'\treturn (word >> ((lane & 1u) * 16u)) & 0xffffu;',
		'}',
		'',
		'fn unpackSignedBytes(word: u32) -> vec4i {',
		'\tlet spread = vec4u(word << 24u, word << 16u, word << 8u, word);',
		'\treturn bitcast<vec4i>(spread) >> vec4u(24u);',
		'}',
		'',
		'fn packSignedBytes(quad: vec4i) -> u32 {',
		'\tlet masked = bitcast<vec4u>(quad) & vec4u(0xffu);',
		'\treturn masked.x | (masked.y << 8u) | (masked.z << 16u) | (masked.w << 24u);',
		'}',
		'',
		'fn unpackSignedNibbles(word: u32) -> vec4i {',
		'\tlet spread = vec4u(word << 28u, word << 24u, word << 20u, word << 16u);',
		'\treturn bitcast<vec4i>(spread) >> vec4u(28u);',
		'}',
		'',
		'fn unpackUnsignedNibbles(word: u32) -> vec4u {',
		'\treturn vec4u(word, word >> 4u, word >> 8u, word >> 12u) & vec4u(0xfu);',
		'}',
		'',
		'fn packNibbles(quad: vec4u) -> u32 {',
		'\tlet masked = quad & vec4u(0xfu);',
		'\treturn masked.x | (masked.y << 4u) | (masked.z << 8u) | (masked.w << 12u);',
		'}',
		'',
		'fn dotSignedBytes(left: u32, right: u32) -> i32 {',
		'\tlet a = unpackSignedBytes(left);',
		'\tlet b = unpackSignedBytes(right);',
		'\treturn a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;',
		'}',
		'',
		'fn dotUnsignedBytes(left: u32, right: u32) -> u32 {',
		'\tlet a = vec4u(left & 0xffu, (left >> 8u) & 0xffu, (left >> 16u) & 0xffu, left >> 24u);',
		'\tlet b = vec4u(right & 0xffu, (right >> 8u) & 0xffu, (right >> 16u) & 0xffu, right >> 24u);',
		'\treturn a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([
		Object.freeze({
			languages: Object.freeze(['packed_4x8_integer_dot_product'] as const),
			source: [
				'fn signByte(value: u32) -> i32 {',
				'\treturn bitcast<i32>(value << 24u) >> 24u;',
				'}',
				'',
				'fn readWordByte(word: u32, lane: u32) -> u32 {',
				'\treturn (word >> ((lane & 3u) * 8u)) & 0xffu;',
				'}',
				'',
				'fn readWordHalf(word: u32, lane: u32) -> u32 {',
				'\treturn (word >> ((lane & 1u) * 16u)) & 0xffffu;',
				'}',
				'',
				'fn unpackSignedBytes(word: u32) -> vec4i {',
				'\tlet spread = vec4u(word << 24u, word << 16u, word << 8u, word);',
				'\treturn bitcast<vec4i>(spread) >> vec4u(24u);',
				'}',
				'',
				'fn packSignedBytes(quad: vec4i) -> u32 {',
				'\tlet masked = bitcast<vec4u>(quad) & vec4u(0xffu);',
				'\treturn masked.x | (masked.y << 8u) | (masked.z << 16u) | (masked.w << 24u);',
				'}',
				'',
				'fn unpackSignedNibbles(word: u32) -> vec4i {',
				'\tlet spread = vec4u(word << 28u, word << 24u, word << 20u, word << 16u);',
				'\treturn bitcast<vec4i>(spread) >> vec4u(28u);',
				'}',
				'',
				'fn unpackUnsignedNibbles(word: u32) -> vec4u {',
				'\treturn vec4u(word, word >> 4u, word >> 8u, word >> 12u) & vec4u(0xfu);',
				'}',
				'',
				'fn packNibbles(quad: vec4u) -> u32 {',
				'\tlet masked = quad & vec4u(0xfu);',
				'\treturn masked.x | (masked.y << 4u) | (masked.z << 8u) | (masked.w << 12u);',
				'}',
				'',
				'fn dotSignedBytes(left: u32, right: u32) -> i32 {',
				'\treturn dot4I8Packed(left, right);',
				'}',
				'',
				'fn dotUnsignedBytes(left: u32, right: u32) -> u32 {',
				'\treturn dot4U8Packed(left, right);',
				'}',
			].join('\n'),
		}),
	]),
})

/**
 * Holds the fragment that widens and narrows scalar and packed-pair bfloat16 values in `u32` words.
 *
 * @remarks
 * Declares `widenBFloat`, `narrowBFloat`, `widenBFloatPair`, and `narrowBFloatPair`. All bodies use
 * integer bit operations on `bitcast` words so subnormals, signed zeros, infinities, and quiet NaNs
 * stay exact. `widenWGSLBFloat` and `narrowWGSLBFloat` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_BFLOAT.name // 'bfloat'
 * ```
 */
export const WGSL_BFLOAT: WGSLFragment = Object.freeze({
	name: 'bfloat',
	source: [
		'fn widenBFloat(bits: u32) -> f32 {',
		'\treturn bitcast<f32>(bits << 16u);',
		'}',
		'',
		'fn narrowBFloat(value: f32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tif ((bits & 0x7fffffffu) > 0x7f800000u) {',
		'\t\treturn (bits >> 16u) | 0x0040u;',
		'\t}',
		'\treturn (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;',
		'}',
		'',
		'fn widenBFloatPair(word: u32) -> vec2f {',
		'\treturn vec2f(bitcast<f32>(word << 16u), bitcast<f32>(word & 0xffff0000u));',
		'}',
		'',
		'fn narrowBFloatPair(values: vec2f) -> u32 {',
		'\treturn narrowBFloat(values.x) | (narrowBFloat(values.y) << 16u);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that narrows an `f32` to half-precision bits, clamps scalar and quad half ranges, and classifies `f32` bit patterns.
 *
 * @remarks
 * Declares `narrowHalf`, `clampHalf`, `clampHalfQuad`, `isFiniteFloat`, and `isNaNFloat`. Every body
 * uses integer bit operations so NaN patterns and subnormals are preserved. `narrowWGSLHalf` is the
 * TypeScript twin of `narrowHalf`.
 *
 * @example
 * ```ts
 * WGSL_FLOAT.name // 'float'
 * ```
 */
export const WGSL_FLOAT: WGSLFragment = Object.freeze({
	name: 'float',
	source: [
		'fn narrowHalf(value: f32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet negative = (bits >> 16u) & 0x8000u;',
		'\tlet magnitude = bits & 0x7fffffffu;',
		'\tif (magnitude > 0x7f800000u) {',
		'\t\treturn negative | 0x7e00u | ((magnitude >> 13u) & 0x3ffu);',
		'\t}',
		'\tif (magnitude >= 0x477ff000u) {',
		'\t\treturn negative | 0x7c00u;',
		'\t}',
		'\tif (magnitude >= 0x38800000u) {',
		'\t\treturn negative | ((magnitude + 0xfffu + ((magnitude >> 13u) & 1u) - 0x38000000u) >> 13u);',
		'\t}',
		'\tif (magnitude <= 0x33000000u) {',
		'\t\treturn negative;',
		'\t}',
		'\tlet shift = 126u - (magnitude >> 23u);',
		'\tlet mantissa = (magnitude & 0x7fffffu) | 0x800000u;',
		'\tlet kept = mantissa >> shift;',
		'\tlet rest = mantissa & ((1u << shift) - 1u);',
		'\tlet midpoint = 1u << (shift - 1u);',
		'\tlet up = rest > midpoint || (rest == midpoint && (kept & 1u) == 1u);',
		'\treturn negative | (kept + select(0u, 1u, up));',
		'}',
		'',
		'fn clampHalf(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet magnitude = bits & 0x7fffffffu;',
		'\tif (magnitude > 0x477fe000u && magnitude <= 0x7f800000u) {',
		'\t\treturn bitcast<f32>((bits & 0x80000000u) | 0x477fe000u);',
		'\t}',
		'\treturn value;',
		'}',
		'',
		'fn clampHalfQuad(value: vec4f) -> vec4f {',
		'\tlet bits = bitcast<vec4u>(value);',
		'\tlet magnitude = bits & vec4u(0x7fffffffu);',
		'\tlet over = (magnitude > vec4u(0x477fe000u)) & (magnitude <= vec4u(0x7f800000u));',
		'\tlet clamped = (bits & vec4u(0x80000000u)) | vec4u(0x477fe000u);',
		'\treturn bitcast<vec4f>(select(bits, clamped, over));',
		'}',
		'',
		'fn isFiniteFloat(value: f32) -> bool {',
		'\treturn (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;',
		'}',
		'',
		'fn isNaNFloat(value: f32) -> bool {',
		'\treturn (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of numerically stable scalar elementary helpers and streaming log-sum-exp and Euclidean norm monoids.
 *
 * @remarks
 * Declares `OnlineExp` (`emptyOnlineExp`, `pushOnlineExp`, `mergeOnlineExp`), `OnlineNorm`
 * (`emptyOnlineNorm`, `pushOnlineNorm`, `mergeOnlineNorm`, `finishOnlineNorm`), and the pure scalar
 * helpers `computeLogOnePlus`, `computeExpMinusOne`, `computeHypot`, `computeLogAddExp`,
 * `computeLogOneMinusExp`, `computeSigmoid`, and `computeSoftplus`.
 *
 * @example
 * ```ts
 * WGSL_MATH.name // 'math'
 * ```
 */
export const WGSL_MATH: WGSLFragment = Object.freeze({
	name: 'math',
	source: [
		'struct OnlineExp {',
		'\tpeak: f32,',
		'\tmass: f32,',
		'}',
		'',
		'struct OnlineNorm {',
		'\tscale: f32,',
		'\tsumSq: f32,',
		'}',
		'',
		'fn computeLogOnePlus(value: f32) -> f32 {',
		'\tlet sum = 1.0 + value;',
		'\tif (sum == 1.0) {',
		'\t\treturn value;',
		'\t}',
		'\tif (sum == value) {',
		'\t\treturn log(sum);',
		'\t}',
		'\treturn log(sum) * (value / (sum - 1.0));',
		'}',
		'',
		'fn computeExpMinusOne(value: f32) -> f32 {',
		'\tif (abs(value) < 0.5) {',
		'\t\treturn value * (1.0 + value * (0.5 + value * (0.16666667 + value * (0.041666668 + value * (0.008333334 + value * (0.0013888889 + value * (0.0001984127 + value * 0.000024801587)))))));',
		'\t}',
		'\treturn exp(value) - 1.0;',
		'}',
		'',
		'fn computeHypot(left: f32, right: f32) -> f32 {',
		'\tlet a = abs(left);',
		'\tlet b = abs(right);',
		'\tif (bitcast<u32>(a) == 0x7f800000u) {',
		'\t\treturn a;',
		'\t}',
		'\tif (bitcast<u32>(b) == 0x7f800000u) {',
		'\t\treturn b;',
		'\t}',
		'\tif (bitcast<u32>(a) > 0x7f800000u || bitcast<u32>(b) > 0x7f800000u) {',
		'\t\treturn left + right;',
		'\t}',
		'\tlet hi = max(a, b);',
		'\tlet lo = min(a, b);',
		'\tif (hi == 0.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet ratio = lo / hi;',
		'\treturn hi * sqrt(1.0 + ratio * ratio);',
		'}',
		'',
		'fn computeLogAddExp(left: f32, right: f32) -> f32 {',
		'\tlet leftBits = bitcast<u32>(left);',
		'\tlet rightBits = bitcast<u32>(right);',
		'\tif ((leftBits & 0x7fffffffu) > 0x7f800000u || (rightBits & 0x7fffffffu) > 0x7f800000u) {',
		'\t\treturn left + right;',
		'\t}',
		'\tif (leftBits == 0x7f800000u) {',
		'\t\treturn left;',
		'\t}',
		'\tif (rightBits == 0x7f800000u) {',
		'\t\treturn right;',
		'\t}',
		'\tif (leftBits == 0xff800000u) {',
		'\t\treturn right;',
		'\t}',
		'\tif (rightBits == 0xff800000u) {',
		'\t\treturn left;',
		'\t}',
		'\tlet hi = max(left, right);',
		'\tlet lo = min(left, right);',
		'\treturn hi + computeLogOnePlus(exp(lo - hi));',
		'}',
		'',
		'fn computeLogOneMinusExp(value: f32) -> f32 {',
		'\tif (bitcast<u32>(value) == 0xff800000u) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (value > -0.69314718) {',
		'\t\treturn log(-computeExpMinusOne(value));',
		'\t}',
		'\treturn computeLogOnePlus(-exp(value));',
		'}',
		'',
		'fn computeSigmoid(value: f32) -> f32 {',
		'\tlet decay = exp(-abs(value));',
		'\treturn select(decay, 1.0, value >= 0.0) / (1.0 + decay);',
		'}',
		'',
		'fn computeSoftplus(value: f32) -> f32 {',
		'\tif (value > 20.0) {',
		'\t\treturn value;',
		'\t}',
		'\treturn computeLogOnePlus(exp(value));',
		'}',
		'',
		'fn emptyOnlineExp() -> OnlineExp {',
		'\treturn OnlineExp(-3.4028234663852886e38, 0.0);',
		'}',
		'',
		'fn pushOnlineExp(state: OnlineExp, value: f32) -> OnlineExp {',
		'\tif (bitcast<u32>(value) == 0xff800000u) {',
		'\t\treturn state;',
		'\t}',
		'\tif (state.mass <= 0.0) {',
		'\t\treturn OnlineExp(value, 1.0);',
		'\t}',
		'\tlet peak = max(state.peak, value);',
		'\tlet decay = exp(-abs(state.peak - value));',
		'\tlet mass = select(state.mass + decay, state.mass * decay + 1.0, value > state.peak);',
		'\treturn OnlineExp(peak, mass);',
		'}',
		'',
		'fn mergeOnlineExp(left: OnlineExp, right: OnlineExp) -> OnlineExp {',
		'\tif (left.mass <= 0.0) {',
		'\t\treturn right;',
		'\t}',
		'\tif (right.mass <= 0.0) {',
		'\t\treturn left;',
		'\t}',
		'\tlet peak = max(left.peak, right.peak);',
		'\tlet decay = exp(-abs(left.peak - right.peak));',
		'\tlet mass = select(left.mass + right.mass * decay, left.mass * decay + right.mass, right.peak > left.peak);',
		'\treturn OnlineExp(peak, mass);',
		'}',
		'',
		'fn emptyOnlineNorm() -> OnlineNorm {',
		'\treturn OnlineNorm(0.0, 0.0);',
		'}',
		'',
		'fn pushOnlineNorm(state: OnlineNorm, value: f32) -> OnlineNorm {',
		'\tlet mag = abs(value);',
		'\tif (mag == 0.0) {',
		'\t\treturn state;',
		'\t}',
		'\tif (state.scale == 0.0) {',
		'\t\treturn OnlineNorm(mag, 1.0);',
		'\t}',
		'\tif (bitcast<u32>(state.scale) == 0x7f800000u) {',
		'\t\treturn state;',
		'\t}',
		'\tif (bitcast<u32>(mag) == 0x7f800000u) {',
		'\t\treturn OnlineNorm(mag, 1.0);',
		'\t}',
		'\tif (mag > state.scale) {',
		'\t\tlet ratio = state.scale / mag;',
		'\t\treturn OnlineNorm(mag, 1.0 + state.sumSq * (ratio * ratio));',
		'\t}',
		'\tlet ratio = mag / state.scale;',
		'\treturn OnlineNorm(state.scale, state.sumSq + ratio * ratio);',
		'}',
		'',
		'fn mergeOnlineNorm(left: OnlineNorm, right: OnlineNorm) -> OnlineNorm {',
		'\tif (left.scale == 0.0) {',
		'\t\treturn right;',
		'\t}',
		'\tif (right.scale == 0.0) {',
		'\t\treturn left;',
		'\t}',
		'\tif (bitcast<u32>(left.scale) == 0x7f800000u) {',
		'\t\treturn OnlineNorm(left.scale, 1.0);',
		'\t}',
		'\tif (bitcast<u32>(right.scale) == 0x7f800000u) {',
		'\t\treturn OnlineNorm(right.scale, 1.0);',
		'\t}',
		'\tif (right.scale > left.scale) {',
		'\t\tlet ratio = left.scale / right.scale;',
		'\t\treturn OnlineNorm(right.scale, right.sumSq + left.sumSq * (ratio * ratio));',
		'\t}',
		'\tlet ratio = right.scale / left.scale;',
		'\treturn OnlineNorm(left.scale, left.sumSq + right.sumSq * (ratio * ratio));',
		'}',
		'',
		'fn finishOnlineNorm(state: OnlineNorm) -> f32 {',
		'\treturn state.scale * sqrt(state.sumSq);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that votes a `bool` across the invocations of a 64-invocation workgroup.
 *
 * @remarks
 * The default body declares an 8-byte `JoinSlot { vote: atomic<u32>, flag: u32 }` in `joinShared`
 * and runs 4 barriers (2D-safe, avoiding `workgroupUniformLoad` on an atomic). The `subgroups`
 * `linear: true` variant declares a 68-byte `JoinSlot { partials: array<u32, 16>, flag: u32 }` and
 * runs 3 barriers with `exact` parity. Both end with `workgroupUniformLoad(&joinShared.flag) != 0u`,
 * so callers may branch and return early before a later barrier.
 *
 * @example
 * ```ts
 * WGSL_JOIN.workgroup // 64
 * ```
 */
export const WGSL_JOIN: WGSLFragment = Object.freeze({
	name: 'joinFlags',
	source: [
		'struct JoinSlot {',
		'\tvote: atomic<u32>,',
		'\tflag: u32,',
		'}',
		'',
		'var<workgroup> joinShared: JoinSlot;',
		'',
		'fn joinAny(invocation: Invocation, value: bool) -> bool {',
		'\tlet local = invocation.local_invocation_index;',
		'\tif (local == 0u) {',
		'\t\tatomicStore(&joinShared.vote, 0u);',
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (value) {',
		'\t\tatomicOr(&joinShared.vote, 1u);',
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		'\t\tjoinShared.flag = atomicLoad(&joinShared.vote);',
		'\t}',
		'\treturn workgroupUniformLoad(&joinShared.flag) != 0u;',
		'}',
		'',
		'fn joinAll(invocation: Invocation, value: bool) -> bool {',
		'\tlet local = invocation.local_invocation_index;',
		'\tif (local == 0u) {',
		'\t\tatomicStore(&joinShared.vote, 1u);',
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (!value) {',
		'\t\tatomicAnd(&joinShared.vote, 0u);',
		'\t}',
		'\tworkgroupBarrier();',
		'\tif (local == 0u) {',
		'\t\tjoinShared.flag = atomicLoad(&joinShared.vote);',
		'\t}',
		'\treturn workgroupUniformLoad(&joinShared.flag) != 0u;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([
		Object.freeze({
			extensions: Object.freeze(['subgroups'] as const),
			linear: true,
			source: [
				'struct JoinSlot {',
				'\tpartials: array<u32, 16>,',
				'\tflag: u32,',
				'}',
				'',
				'var<workgroup> joinShared: JoinSlot;',
				'',
				'fn joinAny(invocation: Invocation, value: bool) -> bool {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupAny(value);',
				'\tif ((local & 3u) == 0u) {',
				'\t\tjoinShared.partials[local >> 2u] = select(0u, select(0u, 1u, partial), invocation.subgroup_invocation_id == 0u);',
				'\t}',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar acc = 0u;',
				'\t\tfor (var i = 0u; i < 16u; i += 1u) {',
				'\t\t\tacc = acc | joinShared.partials[i];',
				'\t\t}',
				'\t\tjoinShared.flag = acc;',
				'\t}',
				'\treturn workgroupUniformLoad(&joinShared.flag) != 0u;',
				'}',
				'',
				'fn joinAll(invocation: Invocation, value: bool) -> bool {',
				'\tlet local = invocation.local_invocation_index;',
				'\tlet partial = subgroupAll(value);',
				'\tif ((local & 3u) == 0u) {',
				'\t\tjoinShared.partials[local >> 2u] = select(1u, select(0u, 1u, partial), invocation.subgroup_invocation_id == 0u);',
				'\t}',
				'\tworkgroupBarrier();',
				'\tif (local == 0u) {',
				'\t\tvar acc = 1u;',
				'\t\tfor (var i = 0u; i < 16u; i += 1u) {',
				'\t\t\tacc = acc & joinShared.partials[i];',
				'\t\t}',
				'\t\tjoinShared.flag = acc;',
				'\t}',
				'\treturn workgroupUniformLoad(&joinShared.flag) != 0u;',
				'}',
			].join('\n'),
		}),
	]),
	workgroup: 64,
})

/**
 * Lists the combining operations supported by `createWGSLReduce` and `createWGSLScan`.
 *
 * @remarks
 * `and`, `or`, and `xor` operate bit-wise on `u32` and `i32` values and are refused for
 * floating-point elements. `WGSLReduceOperation` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_OPERATIONS.includes('sum') // true
 * ```
 */
export const WGSL_REDUCE_OPERATIONS = Object.freeze([
	'sum',
	'max',
	'min',
	'and',
	'or',
	'xor',
	'mul',
] as const)

/**
 * Lists the element types supported by `createWGSLReduce`.
 *
 * @remarks
 * `WGSLReduceElement` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_ELEMENTS.includes('vec4f') // true
 * ```
 */
export const WGSL_REDUCE_ELEMENTS = Object.freeze(['u32', 'i32', 'f32', 'vec2f', 'vec4f'] as const)

/**
 * Lists the partition widths supported by `createWGSLReduce` and `createWGSLMonoidReduce`.
 *
 * @remarks
 * `WGSLReduceWidth` derives from this list. A chosen width must not exceed the fragment's
 * workgroup invocation count.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_WIDTHS.includes(32) // true
 * ```
 */
export const WGSL_REDUCE_WIDTHS = Object.freeze([16, 32, 64, 128, 256] as const)

/**
 * Lists the sort directions supported by `createWGSLSort` and `createWGSLPairSort`.
 *
 * @remarks
 * `WGSLSortOrder` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_SORT_ORDERS.includes('ascending') // true
 * ```
 */
export const WGSL_SORT_ORDERS = Object.freeze(['ascending', 'descending'] as const)

/**
 * Lists the online monoid states supported by `createWGSLMonoidReduce`.
 *
 * @remarks
 * `'exp'` reduces `OnlineExp` from `WGSL_MATH`, `'moments'` reduces `OnlineMoments` from
 * `WGSL_WELFORD`, and `'compensated'` reduces `CompensatedSum` from `WGSL_COMPENSATED`.
 * `WGSLMonoid` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_MONOIDS.includes('exp') // true
 * ```
 */
export const WGSL_MONOIDS = Object.freeze(['exp', 'moments', 'compensated'] as const)

/**
 * Lists the workgroup invocation counts supported by collective fragment factories.
 *
 * @example
 * ```ts
 * WGSL_WORKGROUPS.includes(64) // true
 * ```
 */
export const WGSL_WORKGROUPS = Object.freeze([64, 128, 256] as const)

/**
 * Lists the square tile dimensions supported by `createWGSLTranspose`.
 *
 * @example
 * ```ts
 * WGSL_TILE_SIZES.includes(16) // true
 * ```
 */
export const WGSL_TILE_SIZES = Object.freeze([16, 32] as const)

/**
 * Lists the extrema selecting operations supported by `createWGSLArgReduce`.
 *
 * @example
 * ```ts
 * WGSL_ARG_REDUCE_OPERATIONS.includes('max') // true
 * ```
 */
export const WGSL_ARG_REDUCE_OPERATIONS = Object.freeze(['max', 'min'] as const)

/**
 * Maps each reduction or scan operation and element type to its finite WGSL identity literal.
 *
 * @remarks
 * `max` and `min` on floating-point elements use finite IEEE-754 extremes
 * (`±3.4028234663852886e38`), used for exclusive scan seeding and caller lane masking.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_IDENTITIES.sum.f32 // '0.0'
 * ```
 */
export const WGSL_REDUCE_IDENTITIES: Readonly<{
	readonly sum: Readonly<Record<WGSLReduceElement, string>>
	readonly max: Readonly<Record<WGSLReduceElement, string>>
	readonly min: Readonly<Record<WGSLReduceElement, string>>
	readonly and: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>
	readonly or: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>
	readonly xor: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>
	readonly mul: Readonly<Record<WGSLReduceElement, string>>
}> = Object.freeze({
	sum: Object.freeze({
		f32: '0.0',
		u32: '0u',
		i32: '0i',
		vec2f: 'vec2f(0.0)',
		vec4f: 'vec4f(0.0)',
	}),
	max: Object.freeze({
		f32: '-3.4028234663852886e38',
		u32: '0u',
		i32: 'bitcast<i32>(0x80000000u)',
		vec2f: 'vec2f(-3.4028234663852886e38)',
		vec4f: 'vec4f(-3.4028234663852886e38)',
	}),
	min: Object.freeze({
		f32: '3.4028234663852886e38',
		u32: '0xffffffffu',
		i32: '2147483647i',
		vec2f: 'vec2f(3.4028234663852886e38)',
		vec4f: 'vec4f(3.4028234663852886e38)',
	}),
	and: Object.freeze({ u32: '0xffffffffu', i32: '-1i' }),
	or: Object.freeze({ u32: '0u', i32: '0i' }),
	xor: Object.freeze({ u32: '0u', i32: '0i' }),
	mul: Object.freeze({
		f32: '1.0',
		u32: '1u',
		i32: '1i',
		vec2f: 'vec2f(1.0)',
		vec4f: 'vec4f(1.0)',
	}),
})

/**
 * Lists the W3C WGSL keywords, reserved words (§16.3), predeclared enumerants, predeclared types,
 * predeclared builtin functions (§17 and `subgroups`), and rendered entry struct names refused as
 * identifiers.
 *
 * @example
 * ```ts
 * WGSL_RESERVED_WORDS.includes('struct') // true
 * ```
 */
export const WGSL_RESERVED_WORDS: readonly string[] = Object.freeze([
	'Dispatch',
	'Invocation',
	'NULL',
	'Self',
	'abs',
	'abstract',
	'acos',
	'acosh',
	'active',
	'alias',
	'alignas',
	'alignof',
	'all',
	'any',
	'array',
	'arrayLength',
	'as',
	'asin',
	'asinh',
	'asm',
	'asm_fragment',
	'async',
	'atan',
	'atan2',
	'atanh',
	'atomic',
	'atomicAdd',
	'atomicAnd',
	'atomicCompareExchangeWeak',
	'atomicExchange',
	'atomicLoad',
	'atomicMax',
	'atomicMin',
	'atomicOr',
	'atomicStore',
	'atomicSub',
	'atomicXor',
	'attribute',
	'auto',
	'await',
	'become',
	'bgra8unorm',
	'bitcast',
	'bool',
	'break',
	'case',
	'cast',
	'catch',
	'ceil',
	'clamp',
	'class',
	'co_await',
	'co_return',
	'co_yield',
	'coherent',
	'column_major',
	'common',
	'compile',
	'compile_fragment',
	'concept',
	'const',
	'const_assert',
	'const_cast',
	'consteval',
	'constexpr',
	'constinit',
	'continue',
	'continuing',
	'cos',
	'cosh',
	'countLeadingZeros',
	'countOneBits',
	'countTrailingZeros',
	'crate',
	'cross',
	'debugger',
	'decltype',
	'default',
	'degrees',
	'delete',
	'demote',
	'demote_to_helper',
	'determinant',
	'diagnostic',
	'discard',
	'distance',
	'do',
	'dot',
	'dot4I8Packed',
	'dot4U8Packed',
	'dpdx',
	'dpdxCoarse',
	'dpdxFine',
	'dpdy',
	'dpdyCoarse',
	'dpdyFine',
	'dynamic_cast',
	'else',
	'enable',
	'enum',
	'exp',
	'exp2',
	'explicit',
	'export',
	'extends',
	'extern',
	'external',
	'extractBits',
	'f16',
	'f32',
	'faceForward',
	'fallthrough',
	'false',
	'filter',
	'final',
	'finally',
	'firstLeadingBit',
	'firstTrailingBit',
	'floor',
	'fma',
	'fn',
	'for',
	'fract',
	'frexp',
	'friend',
	'from',
	'function',
	'fwidth',
	'fwidthCoarse',
	'fwidthFine',
	'fxgroup',
	'get',
	'goto',
	'groupshared',
	'handle',
	'highp',
	'i32',
	'if',
	'impl',
	'implements',
	'import',
	'inline',
	'insertBits',
	'instanceof',
	'interface',
	'inverseSqrt',
	'layout',
	'ldexp',
	'length',
	'let',
	'log',
	'log2',
	'loop',
	'lowp',
	'macro',
	'macro_rules',
	'mat2x2',
	'mat2x2f',
	'mat2x2h',
	'mat2x3',
	'mat2x3f',
	'mat2x3h',
	'mat2x4',
	'mat2x4f',
	'mat2x4h',
	'mat3x2',
	'mat3x2f',
	'mat3x2h',
	'mat3x3',
	'mat3x3f',
	'mat3x3h',
	'mat3x4',
	'mat3x4f',
	'mat3x4h',
	'mat4x2',
	'mat4x2f',
	'mat4x2h',
	'mat4x3',
	'mat4x3f',
	'mat4x3h',
	'mat4x4',
	'mat4x4f',
	'mat4x4h',
	'match',
	'max',
	'mediump',
	'meta',
	'min',
	'mix',
	'mod',
	'modf',
	'module',
	'move',
	'mut',
	'mutable',
	'namespace',
	'new',
	'nil',
	'noexcept',
	'noinline',
	'nointerpolation',
	'non_coherent',
	'noncoherent',
	'noperspective',
	'normalize',
	'null',
	'nullptr',
	'of',
	'operator',
	'override',
	'pack2x16float',
	'pack2x16snorm',
	'pack2x16unorm',
	'pack4x8snorm',
	'pack4x8unorm',
	'pack4xI8',
	'pack4xI8Clamp',
	'pack4xU8',
	'pack4xU8Clamp',
	'package',
	'packoffset',
	'partition',
	'pass',
	'patch',
	'pixelfragment',
	'pow',
	'precise',
	'precision',
	'premerge',
	'priv',
	'private',
	'protected',
	'ptr',
	'pub',
	'public',
	'quadBroadcast',
	'quadSwapDiagonal',
	'quadSwapX',
	'quadSwapY',
	'quantizeToF16',
	'r16float',
	'r16sint',
	'r16snorm',
	'r16uint',
	'r16unorm',
	'r32float',
	'r32sint',
	'r32uint',
	'r8sint',
	'r8snorm',
	'r8uint',
	'r8unorm',
	'radians',
	'read',
	'read_write',
	'readonly',
	'ref',
	'reflect',
	'refract',
	'regardless',
	'register',
	'reinterpret_cast',
	'require',
	'requires',
	'resource',
	'restrict',
	'return',
	'reverseBits',
	'rg11b10ufloat',
	'rg16float',
	'rg16sint',
	'rg16snorm',
	'rg16uint',
	'rg16unorm',
	'rg32float',
	'rg32sint',
	'rg32uint',
	'rg8sint',
	'rg8snorm',
	'rg8uint',
	'rg8unorm',
	'rgb10a2uint',
	'rgb10a2unorm',
	'rgba16float',
	'rgba16sint',
	'rgba16snorm',
	'rgba16uint',
	'rgba16unorm',
	'rgba32float',
	'rgba32sint',
	'rgba32uint',
	'rgba8sint',
	'rgba8snorm',
	'rgba8uint',
	'rgba8unorm',
	'round',
	'sampler',
	'sampler_comparison',
	'saturate',
	'select',
	'self',
	'set',
	'shared',
	'sign',
	'sin',
	'sinh',
	'sizeof',
	'smooth',
	'smoothstep',
	'snorm',
	'sqrt',
	'static',
	'static_assert',
	'static_cast',
	'std',
	'step',
	'storage',
	'storageBarrier',
	'struct',
	'subgroupAdd',
	'subgroupAll',
	'subgroupAnd',
	'subgroupAny',
	'subgroupBallot',
	'subgroupBroadcast',
	'subgroupBroadcastFirst',
	'subgroupElect',
	'subgroupExclusiveAdd',
	'subgroupExclusiveMul',
	'subgroupInclusiveAdd',
	'subgroupInclusiveMul',
	'subgroupMax',
	'subgroupMin',
	'subgroupMul',
	'subgroupOr',
	'subgroupShuffle',
	'subgroupShuffleDown',
	'subgroupShuffleUp',
	'subgroupShuffleXor',
	'subgroupXor',
	'subroutine',
	'super',
	'switch',
	'tan',
	'tanh',
	'target',
	'template',
	'textureBarrier',
	'textureDimensions',
	'textureGather',
	'textureGatherCompare',
	'textureLoad',
	'textureNumLayers',
	'textureNumLevels',
	'textureNumSamples',
	'textureSample',
	'textureSampleBaseClampToEdge',
	'textureSampleBias',
	'textureSampleCompare',
	'textureSampleCompareLevel',
	'textureSampleGrad',
	'textureSampleLevel',
	'textureStore',
	'texture_1d',
	'texture_2d',
	'texture_2d_array',
	'texture_3d',
	'texture_cube',
	'texture_cube_array',
	'texture_depth_2d',
	'texture_depth_2d_array',
	'texture_depth_cube',
	'texture_depth_cube_array',
	'texture_depth_multisampled_2d',
	'texture_external',
	'texture_multisampled_2d',
	'texture_storage_1d',
	'texture_storage_2d',
	'texture_storage_2d_array',
	'texture_storage_3d',
	'this',
	'thread_local',
	'throw',
	'trait',
	'transpose',
	'true',
	'trunc',
	'try',
	'type',
	'typedef',
	'typeid',
	'typename',
	'typeof',
	'u32',
	'uniform',
	'union',
	'unless',
	'unorm',
	'unpack2x16float',
	'unpack2x16snorm',
	'unpack2x16unorm',
	'unpack4x8snorm',
	'unpack4x8unorm',
	'unpack4xI8',
	'unpack4xU8',
	'unsafe',
	'unsized',
	'use',
	'using',
	'var',
	'varying',
	'vec2',
	'vec2f',
	'vec2h',
	'vec2i',
	'vec2u',
	'vec3',
	'vec3f',
	'vec3h',
	'vec3i',
	'vec3u',
	'vec4',
	'vec4f',
	'vec4h',
	'vec4i',
	'vec4u',
	'virtual',
	'volatile',
	'wgsl',
	'where',
	'while',
	'with',
	'workgroup',
	'workgroupBarrier',
	'workgroupUniformLoad',
	'write',
	'writeonly',
	'yield',
])

/**
 * Holds the fragment that accumulates and merges online mean and sum-of-squared-deviations moments.
 *
 * @remarks
 * It declares `struct OnlineMoments { count: f32, mean: f32, square: f32 }` and three pure helper
 * functions: `fn emptyOnlineMoments() -> OnlineMoments`, `fn pushOnlineMoments(state: OnlineMoments,
 * value: f32) -> OnlineMoments`, and `fn mergeOnlineMoments(left: OnlineMoments, right:
 * OnlineMoments) -> OnlineMoments`. The `f32` `count` field stays exact for integer sample counts up
 * to `2^24` (`16,777,216`). Inputs are assumed finite; an `Infinity` or `NaN` value propagates `NaN`.
 * It takes neither `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding
 * and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_WELFORD.name // 'welford'
 * ```
 */
export const WGSL_WELFORD: WGSLFragment = Object.freeze({
	name: 'welford',
	source: [
		'struct OnlineMoments {',
		'\tcount: f32,',
		'\tmean: f32,',
		'\tsquare: f32,',
		'}',
		'',
		'fn emptyOnlineMoments() -> OnlineMoments {',
		'\treturn OnlineMoments(0.0, 0.0, 0.0);',
		'}',
		'',
		'fn pushOnlineMoments(state: OnlineMoments, value: f32) -> OnlineMoments {',
		'\tlet count = state.count + 1.0;',
		'\tlet delta = value - state.mean;',
		'\tlet mean = state.mean + delta / count;',
		'\tlet after = value - mean;',
		'\treturn OnlineMoments(count, mean, state.square + delta * after);',
		'}',
		'',
		'fn mergeOnlineMoments(left: OnlineMoments, right: OnlineMoments) -> OnlineMoments {',
		'\tif (left.count <= 0.0) {',
		'\t\treturn right;',
		'\t}',
		'\tif (right.count <= 0.0) {',
		'\t\treturn left;',
		'\t}',
		'\tlet count = left.count + right.count;',
		'\tlet inv = 1.0 / count;',
		'\tlet delta = right.mean - left.mean;',
		'\tlet mean = left.mean + delta * (right.count * inv);',
		'\tlet square = left.square + right.square + delta * delta * (left.count * right.count * inv);',
		'\treturn OnlineMoments(count, mean, square);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that tracks a Neumaier compensated `f32` sum and merges compensated states.
 *
 * @remarks
 * It declares `struct CompensatedSum { sum: f32, error: f32 }` and three pure helper functions:
 * `fn emptyCompensatedSum() -> CompensatedSum`, `fn pushCompensatedSum(state: CompensatedSum,
 * value: f32) -> CompensatedSum`, and `fn mergeCompensatedSum(left: CompensatedSum, right:
 * CompensatedSum) -> CompensatedSum`. Preserves low-order bits across large cancellations when the
 * final total is read as `state.sum + state.error`. Inputs are assumed finite; an `Infinity` or `NaN`
 * value propagates `NaN`. It takes neither `Invocation` nor `Dispatch`, declares no workgroup
 * storage, and reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_COMPENSATED.name // 'compensated'
 * ```
 */
export const WGSL_COMPENSATED: WGSLFragment = Object.freeze({
	name: 'compensated',
	source: [
		'struct CompensatedSum {',
		'\tsum: f32,',
		'\terror: f32,',
		'}',
		'',
		'fn emptyCompensatedSum() -> CompensatedSum {',
		'\treturn CompensatedSum(0.0, 0.0);',
		'}',
		'',
		'fn pushCompensatedSum(state: CompensatedSum, value: f32) -> CompensatedSum {',
		'\tlet total = state.sum + value;',
		'\tlet delta = select((value - total) + state.sum, (state.sum - total) + value, abs(state.sum) >= abs(value));',
		'\treturn CompensatedSum(total, state.error + delta);',
		'}',
		'',
		'fn mergeCompensatedSum(left: CompensatedSum, right: CompensatedSum) -> CompensatedSum {',
		'\tlet merged = pushCompensatedSum(left, right.sum);',
		'\treturn CompensatedSum(merged.sum, merged.error + right.error);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of deterministic 32-bit integer hashing helpers `hashWord` and `hashPair`.
 *
 * @remarks
 * It declares `fn hashWord(value: u32) -> u32` (32-bit finalizer mix) and
 * `fn hashPair(left: u32, right: u32) -> u32` (order-sensitive two-word mix). All operations use
 * wrapping `u32` arithmetic. It takes neither `Invocation` nor `Dispatch`, declares no workgroup
 * storage, and reads no binding and no uniform member.
 *
 * @example
 * ```ts
 * WGSL_HASH.name // 'hash'
 * ```
 */
export const WGSL_HASH: WGSLFragment = Object.freeze({
	name: 'hash',
	source: [
		'fn hashWord(value: u32) -> u32 {',
		'\tlet a = (value ^ (value >> 16u)) * 0x7feb352du;',
		'\tlet b = (a ^ (a >> 15u)) * 0x846ca68bu;',
		'\treturn b ^ (b >> 16u);',
		'}',
		'',
		'fn hashPair(left: u32, right: u32) -> u32 {',
		'\treturn hashWord(left ^ (hashWord(right) + 0x9e3779b9u + (left << 6u) + (left >> 2u)));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that indexes a shared-memory tile with a padded stride or XOR bank swizzle.
 *
 * @remarks
 * Declares `computeTileIndex(row, column, side)` (`row * (side + 1u) + column`) and
 * `swizzleTileIndex(row, column, side)` (`row * side + (column ^ (row & (side - 1u)))`, for
 * power-of-two `side`). Takes neither `Invocation` nor `Dispatch`, declares no workgroup storage,
 * and reads no binding or uniform member.
 *
 * @example
 * ```ts
 * WGSL_TILE.name // 'tile'
 * ```
 */
export const WGSL_TILE: WGSLFragment = Object.freeze({
	name: 'tile',
	source: [
		'fn computeTileIndex(row: u32, column: u32, side: u32) -> u32 {',
		'\treturn row * (side + 1u) + column;',
		'}',
		'',
		'fn swizzleTileIndex(row: u32, column: u32, side: u32) -> u32 {',
		'\treturn row * side + (column ^ (row & (side - 1u)));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that maps `f32` and `i32` values bijectively to order-preserving `u32` keys.
 *
 * @remarks
 * Declares `encodeFloatOrder`, `decodeFloatOrder`, `encodeSignedOrder`, and `decodeSignedOrder`.
 * `encodeFloatOrder` canonicalizes every NaN to quiet `0x7fc00000u` (`0xffc00000u` encoded) and
 * maps every non-NaN `f32` (`-Infinity < ... < -0.0 < +0.0 < ... < +Infinity`) bijectively to `u32`
 * order so wait-free `atomicMax`/`atomicMin` and integer sorts agree with IEEE-754 total order.
 * `encodeWGSLFloatOrder` and `decodeWGSLFloatOrder` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_ORDER.name // 'order'
 * ```
 */
export const WGSL_ORDER: WGSLFragment = Object.freeze({
	name: 'order',
	source: [
		'fn encodeFloatOrder(value: f32) -> u32 {',
		'\tlet raw = bitcast<u32>(value);',
		'\tlet canonical = select(raw, 0x7fc00000u, (raw & 0x7fffffffu) > 0x7f800000u);',
		'\tlet mask = select(0x80000000u, 0xffffffffu, (canonical & 0x80000000u) != 0u);',
		'\treturn canonical ^ mask;',
		'}',
		'',
		'fn decodeFloatOrder(bits: u32) -> f32 {',
		'\tlet mask = select(0xffffffffu, 0x80000000u, (bits & 0x80000000u) != 0u);',
		'\treturn bitcast<f32>(bits ^ mask);',
		'}',
		'',
		'fn encodeSignedOrder(value: i32) -> u32 {',
		'\treturn bitcast<u32>(value) ^ 0x80000000u;',
		'}',
		'',
		'fn decodeSignedOrder(bits: u32) -> i32 {',
		'\treturn bitcast<i32>(bits ^ 0x80000000u);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of error-free floating-point sum and product transformations without `fma`.
 *
 * @remarks
 * Declares `struct FloatPair { head: f32, tail: f32 }`, Knuth's 6-FLOP `computeExactSum`,
 * `computeOrderedSum` (for `abs(left) >= abs(right)`), Veltkamp's `4097.0` `splitFloat`, and
 * Dekker's `computeExactProduct`. Avoids `fma` so residuals survive software and hardware backends
 * without double rounding.
 *
 * @example
 * ```ts
 * WGSL_EFT.name // 'eft'
 * ```
 */
export const WGSL_EFT: WGSLFragment = Object.freeze({
	name: 'eft',
	source: [
		'struct FloatPair {',
		'\thead: f32,',
		'\ttail: f32,',
		'}',
		'',
		'fn computeExactSum(left: f32, right: f32) -> FloatPair {',
		'\tlet sum = left + right;',
		'\tlet delta = sum - left;',
		'\tlet error = (left - (sum - delta)) + (right - delta);',
		'\treturn FloatPair(sum, error);',
		'}',
		'',
		'fn computeOrderedSum(left: f32, right: f32) -> FloatPair {',
		'\tlet sum = left + right;',
		'\tlet error = right - (sum - left);',
		'\treturn FloatPair(sum, error);',
		'}',
		'',
		'fn splitFloat(value: f32) -> FloatPair {',
		'\tlet scaled = 4097.0 * value;',
		'\tlet head = scaled - (scaled - value);',
		'\tlet tail = value - head;',
		'\treturn FloatPair(head, tail);',
		'}',
		'',
		'fn computeExactProduct(left: f32, right: f32) -> FloatPair {',
		'\tlet product = left * right;',
		'\tlet splitLeft = splitFloat(left);',
		'\tlet splitRight = splitFloat(right);',
		'\tlet error = ((splitLeft.head * splitRight.head - product) + splitLeft.head * splitRight.tail + splitLeft.tail * splitRight.head) + splitLeft.tail * splitRight.tail;',
		'\treturn FloatPair(product, error);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of stateless Philox4x32-10 random generation, distribution sampling, and stochastic rounding.
 *
 * @remarks
 * Declares `computePhilox` (exact 10-round Random123 Philox4x32), `computeUnitFloat` (`[0, 1)`),
 * `computeOpenFloat` (23-bit `(0, 1)` never reaching `0.0` or `1.0`), `sampleNormalPair`,
 * `sampleExponential`, `sampleGumbel`, `narrowStochasticHalf`, and `narrowStochasticBFloat`.
 * `computeWGSLPhilox` is the TypeScript twin of `computePhilox`.
 *
 * @example
 * ```ts
 * WGSL_RANDOM.name // 'random'
 * ```
 */
export const WGSL_RANDOM: WGSLFragment = Object.freeze({
	name: 'random',
	source: [
		'fn multiplyHighWord(left: u32, right: u32) -> u32 {',
		'\tlet aLo = left & 0xffffu;',
		'\tlet aHi = left >> 16u;',
		'\tlet bLo = right & 0xffffu;',
		'\tlet bHi = right >> 16u;',
		'\tlet low = aLo * bLo;',
		'\tlet mid1 = aHi * bLo;',
		'\tlet mid2 = aLo * bHi;',
		'\tlet high = aHi * bHi;',
		'\tlet mid = (low >> 16u) + (mid1 & 0xffffu) + (mid2 & 0xffffu);',
		'\treturn high + (mid1 >> 16u) + (mid2 >> 16u) + (mid >> 16u);',
		'}',
		'',
		'fn computePhilox(counter: vec4u, key: vec2u) -> vec4u {',
		'\tvar state = counter;',
		'\tvar k = key;',
		'\tfor (var round = 0u; round < 10u; round += 1u) {',
		'\t\tlet hi0 = multiplyHighWord(0xd2511f53u, state.x);',
		'\t\tlet lo0 = 0xd2511f53u * state.x;',
		'\t\tlet hi1 = multiplyHighWord(0xcd9e8d57u, state.z);',
		'\t\tlet lo1 = 0xcd9e8d57u * state.z;',
		'\t\tstate = vec4u(hi1 ^ state.y ^ k.x, lo1, hi0 ^ state.w ^ k.y, lo0);',
		'\t\tk = vec2u(k.x + 0x9e3779b9u, k.y + 0xbb67ae85u);',
		'\t}',
		'\treturn state;',
		'}',
		'',
		'fn computeUnitFloat(bits: u32) -> f32 {',
		'\treturn f32(bits >> 8u) * 5.960464477539063e-8;',
		'}',
		'',
		'fn computeOpenFloat(bits: u32) -> f32 {',
		'\treturn (f32(bits >> 9u) + 0.5) * 1.1920928955078125e-7;',
		'}',
		'',
		'fn sampleNormalPair(u0: u32, u1: u32) -> vec2f {',
		'\tlet radius = sqrt(-2.0 * log(computeOpenFloat(u0)));',
		'\tlet angle = 6.283185307179586 * computeUnitFloat(u1);',
		'\treturn vec2f(radius * cos(angle), radius * sin(angle));',
		'}',
		'',
		'fn sampleExponential(bits: u32) -> f32 {',
		'\treturn -log(computeOpenFloat(bits));',
		'}',
		'',
		'fn sampleGumbel(bits: u32) -> f32 {',
		'\treturn -log(-log(computeOpenFloat(bits)));',
		'}',
		'',
		'fn narrowStochasticHalf(value: f32, random: u32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet negative = (bits >> 16u) & 0x8000u;',
		'\tlet magnitude = bits & 0x7fffffffu;',
		'\tif (magnitude > 0x7f800000u) {',
		'\t\treturn negative | 0x7e00u | ((magnitude >> 13u) & 0x3ffu);',
		'\t}',
		'\tif (magnitude >= 0x47800000u) {',
		'\t\treturn negative | 0x7c00u;',
		'\t}',
		'\tif (magnitude >= 0x38800000u) {',
		'\t\treturn negative | ((magnitude + (random & 0x1fffu) - 0x38000000u) >> 13u);',
		'\t}',
		'\tlet scaled = bitcast<f32>(magnitude) * 16777216.0;',
		'\tlet base = u32(floor(scaled));',
		'\tlet frac = scaled - f32(base);',
		'\tlet step = select(0u, 1u, frac > computeUnitFloat(random));',
		'\treturn negative | (base + step);',
		'}',
		'',
		'fn narrowStochasticBFloat(value: f32, random: u32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tif ((bits & 0x7fffffffu) > 0x7f800000u) {',
		'\t\treturn (bits >> 16u) | 0x0040u;',
		'\t}',
		'\treturn (bits + (random & 0xffffu)) >> 16u;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})
