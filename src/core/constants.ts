import type {
	WGSLFragment,
	WGSLMonoid,
	WGSLMonoidLayout,
	WGSLReduceElement,
	WGSLScalar,
	WGSLStorageElement,
} from './types.js'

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
 * body's. Programs taking `(invocation, dispatch)` parameters can adopt
 * `createWGSLReduce({ workgroup: 64, operation: 'sum', element: 'f32', reordered: true })` for
 * strided `64 / subgroup_size` folds, while `WGSL_SUM` remains frozen on the `(invocation, value)`
 * signature for sealed digests. It reads no binding and no uniform member.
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
 * so it returns `-3.4028234663852886e38` rather than `-Infinity` when every input is `-Infinity`).
 * Programs taking `(invocation, dispatch)` parameters can adopt
 * `createWGSLReduce({ workgroup: 64, operation: 'max', element: 'f32', reordered: true })` for
 * strided `64 / subgroup_size` folds, while `WGSL_PEAK` remains frozen on the `(invocation, value)`
 * signature for sealed digests. It reads no binding and no uniform member.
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
 * Declares `signByte`, `readWordByte`, `readWordHalf`, `readUnalignedWord`, `unpackSignedBytes`,
 * `unpackUnsignedBytes`, `packSignedBytes`, `unpackSignedNibbles`, `unpackUnsignedNibbles`,
 * `packNibbles`, `dotSignedBytes`, and `dotUnsignedBytes`. The `packed_4x8_integer_dot_product`
 * variant delegates `unpackSignedBytes`, `unpackUnsignedBytes`, `dotSignedBytes`, and
 * `dotUnsignedBytes` to `unpack4xI8`, `unpack4xU8`, `dot4I8Packed`, and `dot4U8Packed` with
 * bit-identical (`exact`) results. `readWGSLUnalignedWord`, `unpackWGSLSignedBytes`,
 * `unpackWGSLUnsignedBytes`, and `packWGSLSignedBytes` are its TypeScript twins.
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
		'fn readUnalignedWord(low: u32, high: u32, offset: u32) -> u32 {',
		'\tlet shift = (offset & 3u) * 8u;',
		'\treturn (low >> shift) | ((high << (31u - shift)) << 1u);',
		'}',
		'',
		'fn unpackSignedBytes(word: u32) -> vec4i {',
		'\tlet spread = vec4u(word << 24u, word << 16u, word << 8u, word);',
		'\treturn bitcast<vec4i>(spread) >> vec4u(24u);',
		'}',
		'',
		'fn unpackUnsignedBytes(word: u32) -> vec4u {',
		'\treturn vec4u(word & 0xffu, (word >> 8u) & 0xffu, (word >> 16u) & 0xffu, word >> 24u);',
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
				'fn readUnalignedWord(low: u32, high: u32, offset: u32) -> u32 {',
				'\tlet shift = (offset & 3u) * 8u;',
				'\treturn (low >> shift) | ((high << (31u - shift)) << 1u);',
				'}',
				'',
				'fn unpackSignedBytes(word: u32) -> vec4i {',
				'\treturn unpack4xI8(word);',
				'}',
				'',
				'fn unpackUnsignedBytes(word: u32) -> vec4u {',
				'\treturn unpack4xU8(word);',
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
 * Declares `OnlineExp` (`emptyOnlineExp`, `pushOnlineExp`, `mergeOnlineExp`, `finishOnlineExp`), `OnlineNorm`
 * (`emptyOnlineNorm`, `pushOnlineNorm`, `mergeOnlineNorm`, `finishOnlineNorm`), and the pure scalar
 * helpers `computeLogOnePlus`, `computeExpMinusOne`, `computeHypot`, `computeLogAddExp`,
 * `computeLogOneMinusExp`, `computeSigmoid`, and `computeSoftplus`. Uses an unprovable-zero guard bit
 * in `computeLogOnePlus` so optimizing compilers do not fold `(1.0 + value) - 1.0` to `value`, which
 * also covers `computeLogAddExp`, `computeLogOneMinusExp`, and `computeSoftplus`.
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
		'\tlet guardBit = select(0u, 1u, ((bitcast<u32>(sum) ^ bitcast<u32>(-value)) == 0xffffffffu) & (sum == -value));',
		'\tlet kept = bitcast<f32>(bitcast<u32>(sum) | guardBit);',
		'\treturn log(sum) * (value / (kept - 1.0));',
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
		'fn finishOnlineExp(state: OnlineExp) -> f32 {',
		'\treturn state.peak + log(state.mass);',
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
 * Lists the combining operations supported by `createWGSLReduce`, `createWGSLButterfly`, and `createWGSLScan`.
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
 * Lists the element types supported by `createWGSLReduce` and `createWGSLButterfly`.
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
 * Lists the partition widths supported by `createWGSLReduce`, `createWGSLButterfly`, `createWGSLMonoidReduce`, `createWGSLSort`, `createWGSLPairSort`, and `createWGSLHadamard`.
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
export const WGSL_REDUCE_WIDTHS = Object.freeze([2, 4, 8, 16, 32, 64, 128, 256] as const)

/**
 * Lists the bin counts supported by `createWGSLHistogram`.
 *
 * @remarks
 * `WGSLHistogramSize` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_HISTOGRAM_SIZES.includes(64) // true
 * ```
 */
export const WGSL_HISTOGRAM_SIZES = Object.freeze([16, 32, 64, 128, 256] as const)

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
 * Lists the online monoid states supported by `createWGSLMonoidReduce` and `createWGSLMonoidScan`.
 *
 * @remarks
 * `'exp'` uses `OnlineExp` from `WGSL_MATH`, `'moments'` uses `OnlineMoments` from
 * `WGSL_WELFORD`, `'compensated'` uses `CompensatedSum` from `WGSL_COMPENSATED`, `'affine'` uses
 * `AffineState` from `WGSL_AFFINE`, and `'decay'` uses `DecayState` from `WGSL_AFFINE`.
 * `WGSLMonoid` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_MONOIDS.includes('exp') // true
 * ```
 */
export const WGSL_MONOIDS = Object.freeze([
	'exp',
	'moments',
	'compensated',
	'affine',
	'decay',
] as const)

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
 * final total is read as `state.sum + state.error`, with an unprovable-zero guard bit in
 * `pushCompensatedSum` so optimizing compilers do not fold the error term away. Inputs are assumed
 * finite; an `Infinity` or `NaN` value propagates `NaN`. It takes neither `Invocation` nor
 * `Dispatch`, declares no workgroup storage, and reads no binding and no uniform member.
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
		'\tlet guardBit = select(0u, 1u, ((bitcast<u32>(state.sum) ^ bitcast<u32>(value)) == 0xffffffffu) & (state.sum == value));',
		'\tlet total = bitcast<f32>(bitcast<u32>(state.sum + value) | guardBit);',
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
 * `computeOrderedSum` (for `abs(left) >= abs(right)`), Veltkamp's `4097.0` `splitFloat` (exact
 * for `|value| <= 8.305646e34`), and Dekker's `computeExactProduct` (which prescales large and
 * tiny finite operands automatically so every finite `f32` product avoids intermediate overflow
 * and FTZ underflow, returning `FloatPair(product, 0.0)` on zero or non-finite products). Avoids
 * `fma` so residuals survive software and hardware backends without double rounding, and uses an
 * unprovable-zero guard bit in `computeExactSum` and `computeOrderedSum` so optimizing compilers do
 * not fold the residual away when `left` is a literal.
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
		'\tlet guardBit = select(0u, 1u, ((bitcast<u32>(left) ^ bitcast<u32>(right)) == 0xffffffffu) & (left == right));',
		'\tlet sum = bitcast<f32>(bitcast<u32>(left + right) | guardBit);',
		'\tlet delta = sum - left;',
		'\tlet error = (left - (sum - delta)) + (right - delta);',
		'\treturn FloatPair(sum, error);',
		'}',
		'',
		'fn computeOrderedSum(left: f32, right: f32) -> FloatPair {',
		'\tlet guardBit = select(0u, 1u, ((bitcast<u32>(left) ^ bitcast<u32>(right)) == 0xffffffffu) & (left == right));',
		'\tlet sum = bitcast<f32>(bitcast<u32>(left + right) | guardBit);',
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
		'\tif (product == 0.0 || (bitcast<u32>(product) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(product, 0.0);',
		'\t}',
		'\tvar a = left;',
		'\tvar b = right;',
		'\tvar rescale = 1.0;',
		'\tif (abs(a) > 8.305646e34) {',
		'\t\ta = a * 5.960464477539063e-8;',
		'\t\trescale = rescale * 16777216.0;',
		'\t} else if (abs(a) < 1.0e-20) {',
		'\t\ta = a * 16777216.0;',
		'\t\trescale = rescale * 5.960464477539063e-8;',
		'\t}',
		'\tif (abs(b) > 8.305646e34) {',
		'\t\tb = b * 5.960464477539063e-8;',
		'\t\trescale = rescale * 16777216.0;',
		'\t} else if (abs(b) < 1.0e-20) {',
		'\t\tb = b * 16777216.0;',
		'\t\trescale = rescale * 5.960464477539063e-8;',
		'\t}',
		'\tvar scaledProduct = a * b;',
		'\tif (abs(scaledProduct) > 1.7e38) {',
		'\t\ta = a * 0.5;',
		'\t\tb = b * 0.5;',
		'\t\trescale = rescale * 4.0;',
		'\t\tscaledProduct = a * b;',
		'\t} else if (abs(scaledProduct) < 1.0e-22) {',
		'\t\ta = a * 16777216.0;',
		'\t\tb = b * 16777216.0;',
		'\t\trescale = rescale * 3.552713678800501e-15;',
		'\t\tscaledProduct = a * b;',
		'\t}',
		'\tlet splitLeft = splitFloat(a);',
		'\tlet splitRight = splitFloat(b);',
		'\tlet error = ((splitLeft.head * splitRight.head - scaledProduct) + splitLeft.head * splitRight.tail + splitLeft.tail * splitRight.head) + splitLeft.tail * splitRight.tail;',
		'\treturn FloatPair(product, error * rescale);',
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

/**
 * Holds the fragment of extended-precision double-float arithmetic over `FloatPair` without `fma`.
 *
 * @remarks
 * Declares `uses: [WGSL_EFT]` (`FloatPair`, `computeExactSum`, `computeExactProduct`), executes
 * `0` `fma()` calls, and provides `normalizeDouble`, `negateDouble`, `addDouble`,
 * `subtractDouble`, `multiplyDouble`, `divideDouble`, `computeDoubleSqrt`, and `compareDouble`.
 * Uses an unprovable-zero guard bit in `addDouble`, in `computeExactSum`, and on the first two
 * quotients of `divideDouble`, so optimizing compilers fold neither the `computeExactSum` error
 * residuals nor `(a / b) * b`, and `computeExactSum` cross terms in `multiplyDouble`, holding
 * `<= 2.0` double-float ULP (`2^-47` relative error) across finite `f32` products through
 * `computeExactProduct` prescaling on hardware and software backends. Non-finite `head` values
 * propagate as `FloatPair(head, 0.0)`, `divideDouble` preserves `(±0.0, 0.0)` for finite dividends
 * over `(±Infinity, 0.0)` and yields IEEE division-by-zero non-finites at `(0.0, 0.0)`,
 * `computeDoubleSqrt` returns `NaN` for negative values, and `compareDouble` returns `0i` when
 * either operand is `NaN`. `encodeWGSLDouble`, `decodeWGSLDouble`, and `isWGSLFloatPair` are its
 * TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_DOUBLE.name // 'double'
 * ```
 */
export const WGSL_DOUBLE: WGSLFragment = Object.freeze({
	name: 'double',
	source: [
		'fn normalizeDouble(pair: FloatPair) -> FloatPair {',
		'\tlet s = computeExactSum(pair.head, pair.tail);',
		'\tif ((bitcast<u32>(s.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(s.head, 0.0);',
		'\t}',
		'\treturn s;',
		'}',
		'',
		'fn negateDouble(value: FloatPair) -> FloatPair {',
		'\treturn FloatPair(-value.head, -value.tail);',
		'}',
		'',
		'fn addDouble(left: FloatPair, right: FloatPair) -> FloatPair {',
		'\tlet aBits = bitcast<u32>(left.head);',
		'\tlet bBits = bitcast<u32>(right.head);',
		'\tlet guardBit = select(0u, 1u, ((aBits ^ bBits) == 0xffffffffu) & (left.head == right.head));',
		'\tlet aHead = bitcast<f32>(aBits | guardBit);',
		'\tlet bHead = bitcast<f32>(bBits | guardBit);',
		'\tlet s = computeExactSum(aHead, bHead);',
		'\tif ((bitcast<u32>(s.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(s.head, 0.0);',
		'\t}',
		'\tlet t = computeExactSum(left.tail, right.tail);',
		'\tlet c = s.tail + t.head;',
		'\tlet v = computeExactSum(s.head, c);',
		'\tif ((bitcast<u32>(v.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(v.head, 0.0);',
		'\t}',
		'\tlet w = t.tail + v.tail;',
		'\tlet out = computeExactSum(v.head, w);',
		'\tif ((bitcast<u32>(out.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(out.head, 0.0);',
		'\t}',
		'\treturn out;',
		'}',
		'',
		'fn subtractDouble(left: FloatPair, right: FloatPair) -> FloatPair {',
		'\treturn addDouble(left, negateDouble(right));',
		'}',
		'',
		'fn multiplyDouble(left: FloatPair, right: FloatPair) -> FloatPair {',
		'\tlet p = computeExactProduct(left.head, right.head);',
		'\tif ((bitcast<u32>(p.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(p.head, 0.0);',
		'\t}',
		'\tlet c = computeExactSum(left.head * right.tail, left.tail * right.head);',
		'\tlet tail = addDouble(c, FloatPair(left.tail * right.tail, 0.0));',
		'\treturn addDouble(p, tail);',
		'}',
		'',
		'fn divideDouble(left: FloatPair, right: FloatPair) -> FloatPair {',
		'\tif (right.head == 0.0 && right.tail == 0.0) {',
		'\t\treturn FloatPair(left.head / right.head, 0.0);',
		'\t}',
		'\tlet divisorBits = bitcast<u32>(right.head);',
		'\tlet first = left.head / right.head;',
		'\tlet firstBits = bitcast<u32>(first);',
		'\tif ((firstBits & 0x7f800000u) == 0x7f800000u || (divisorBits & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(first, 0.0);',
		'\t}',
		'\tlet firstGuard = select(0u, 1u, ((firstBits ^ divisorBits) == 0xffffffffu) & (first == right.head));',
		'\tlet q1 = bitcast<f32>(firstBits | firstGuard);',
		'\tlet r1 = subtractDouble(left, multiplyDouble(FloatPair(q1, 0.0), right));',
		'\tlet second = r1.head / right.head;',
		'\tlet secondBits = bitcast<u32>(second);',
		'\tlet secondGuard = select(0u, 1u, ((secondBits ^ divisorBits) == 0xffffffffu) & (second == right.head));',
		'\tlet q2 = bitcast<f32>(secondBits | secondGuard);',
		'\tlet r2 = subtractDouble(r1, multiplyDouble(FloatPair(q2, 0.0), right));',
		'\tlet q3 = r2.head / right.head;',
		'\tlet s = computeExactSum(q1, q2);',
		'\treturn addDouble(s, FloatPair(q3, 0.0));',
		'}',
		'',
		'fn computeDoubleSqrt(value: FloatPair) -> FloatPair {',
		'\tif (value.head == 0.0 && value.tail == 0.0) {',
		'\t\treturn FloatPair(value.head, 0.0);',
		'\t}',
		'\tif (value.head < 0.0 || (bitcast<u32>(value.head) & 0x7f800000u) == 0x7f800000u) {',
		'\t\treturn FloatPair(sqrt(value.head), 0.0);',
		'\t}',
		'\tlet s = sqrt(value.head);',
		'\tlet sq = computeExactProduct(s, s);',
		'\tlet rem = subtractDouble(value, sq);',
		'\tlet corr = rem.head / (2.0 * s);',
		'\tlet approx = computeExactSum(s, corr);',
		'\tlet rem2 = subtractDouble(value, multiplyDouble(approx, approx));',
		'\tlet corr2 = rem2.head / (2.0 * approx.head);',
		'\treturn addDouble(approx, FloatPair(corr2, 0.0));',
		'}',
		'',
		'fn compareDouble(left: FloatPair, right: FloatPair) -> i32 {',
		'\tlet a = normalizeDouble(left);',
		'\tlet b = normalizeDouble(right);',
		'\tif (a.head < b.head) {',
		'\t\treturn -1i;',
		'\t}',
		'\tif (a.head > b.head) {',
		'\t\treturn 1i;',
		'\t}',
		'\tif (a.tail < b.tail) {',
		'\t\treturn -1i;',
		'\t}',
		'\tif (a.tail > b.tail) {',
		'\t\treturn 1i;',
		'\t}',
		'\treturn 0i;',
		'}',
	].join('\n'),
	uses: Object.freeze([WGSL_EFT]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of special mathematical functions (`erf`, `erfc`, `inverseErf`, `logGamma`, `gamma`, `logBeta`, `sinc`, `sinPi`, `cosPi`, and `I_0`) without `fma`.
 *
 * @remarks
 * Declares `uses: [WGSL_EFT, WGSL_DOUBLE]`, executes `0` `fma()` calls, and provides `computeErf`,
 * `computeErfc`, `computeInverseErf`, `computeLogGamma`, `computeGamma`, `computeLogBeta`,
 * `computeSinc` (unnormalized `sin(x) / x`), `computeSinPi`, `computeCosPi`, `computeBesselZero`,
 * and `computeScaledBesselZero`, together with `scaleSpecial*` and `computeSpecial*` internal
 * helpers for FTZ-proof subnormal scaling, Cody-Waite exponential and trigonometric range
 * reduction, and `FloatPair` log-gamma and log-beta evaluation. Uses an unprovable-zero guard bit in
 * `computeSpecialReducedSin` so optimizing compilers do not merge the two constants that hold `π/2`
 * in its range reduction. Accuracy bounds: `<= 2` ULP on
 * `computeErf` (saturating to `±1.0` for `|x| >= 4.0`), `computeInverseErf` (`[-1.0, 1.0]`,
 * returning `±Infinity` at `±1.0` and runtime `NaN` for `|x| > 1.0`), `computeSinc` (`1.0` at
 * `±0.0`, `0.0` at `±Infinity`), `computeSinPi`, and `computeCosPi` (exact `0.0`/`±1.0` at integer
 * and half-integer multiples); `<= 3` ULP on `computeErfc` (`0.0` for `x >= 10.1`, `2.0` for
 * `x <= -4.0`), `computeLogGamma` (`+Infinity` at `±0.0`, `±Infinity`, and negative integers),
 * `computeGamma` (`NaN` at negative integers and `-Infinity`, `+Infinity` for `x > 35.041`),
 * `computeLogBeta` (`NaN` when `left` or `right` is non-positive or `NaN`, `-Infinity` when either
 * positive argument is `+Infinity`, supporting positive subnormals under FTZ and finite pairs up to
 * `3.4028234663852886e38`), `computeBesselZero` (`+Infinity` for `|x| > 92.0`), and
 * `computeScaledBesselZero` (`1.0` at `±0.0`, `0.0` at `±Infinity`). `computeWGSLErf`,
 * `computeWGSLErfc`, `computeWGSLInverseErf`, and `computeWGSLLogGamma` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_SPECIAL.name // 'special'
 * ```
 */
export const WGSL_SPECIAL: WGSLFragment = Object.freeze({
	name: 'special',
	source: [
		'fn scaleSpecialPowerOfTwo(value: f32, shift: i32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet signBit = bits & 0x80000000u;',
		'\tlet rawExp = i32((bits >> 23u) & 0xffu);',
		'\tlet frac = bits & 0x7fffffu;',
		'\tif (rawExp == 255i) {',
		'\t\treturn value;',
		'\t}',
		'\tvar exponent = rawExp;',
		'\tvar mant = frac | 0x800000u;',
		'\tif (rawExp == 0i) {',
		'\t\tif (frac == 0u) {',
		'\t\t\treturn value;',
		'\t\t}',
		'\t\tlet top = firstLeadingBit(frac);',
		'\t\texponent = i32(top) - 22i;',
		'\t\tmant = frac << (23u - top);',
		'\t}',
		'\tlet newExp = exponent + shift;',
		'\tif (newExp >= 255i) {',
		'\t\treturn bitcast<f32>(signBit | 0x7f800000u);',
		'\t}',
		'\tif (newExp > 0i) {',
		'\t\treturn bitcast<f32>(signBit | (u32(newExp) << 23u) | (mant & 0x7fffffu));',
		'\t}',
		'\tlet subShift = u32(1i - newExp);',
		'\tif (subShift >= 25u) {',
		'\t\treturn bitcast<f32>(signBit);',
		'\t}',
		'\tlet half = 1u << (subShift - 1u);',
		'\tlet rem = mant & ((1u << subShift) - 1u);',
		'\tlet kept = mant >> subShift;',
		'\tlet roundUp = rem > half || (rem == half && (kept & 1u) == 1u);',
		'\treturn bitcast<f32>(signBit | (kept + select(0u, 1u, roundUp)));',
		'}',
		'',
		'fn computeSpecialExpScaled(head: f32, tail: f32, scale: f32) -> f32 {',
		'\tlet kf = floor(head * 1.4426950408889634 + 0.5);',
		'\tlet k = i32(kf);',
		'\tlet r = ((head - kf * 0.693145751953125) - kf * 1.428606765330187e-6) + tail;',
		'\tlet er = 1.0 + r * (1.0 + r * (0.5 + r * (0.166666672 + r * (0.0416666679 + r * (0.00833333377 + r * (0.00138888892 + r * 0.000198412701))))));',
		'\treturn scaleSpecialPowerOfTwo(er * scale, k);',
		'}',
		'',
		'fn computeSpecialLogOnePlusSmall(delta: FloatPair) -> FloatPair {',
		'\tif (abs(delta.head) < 1.0e-12) {',
		'\t\treturn delta;',
		'\t}',
		'\tlet t = divideDouble(delta, addDouble(FloatPair(2.0, 0.0), delta));',
		'\tlet t2 = multiplyDouble(t, t);',
		'\tlet t3 = multiplyDouble(t2, t);',
		'\tlet t5 = multiplyDouble(t3, t2);',
		'\tlet t2f = t2.head;',
		'\tlet polyHigh = (t5.head * t2f) * (0.142857149 + t2f * (0.111111112 + t2f * (0.0909090936 + t2f * (0.0769230798 + t2f * 0.0666666701))));',
		'\tvar s = addDouble(t, multiplyDouble(t3, FloatPair(0.3333333432674408, -9.93410748e-9)));',
		'\ts = addDouble(s, multiplyDouble(t5, FloatPair(0.20000000298023224, -2.98023224e-9)));',
		'\ts = addDouble(s, FloatPair(polyHigh, 0.0));',
		'\treturn FloatPair(2.0 * s.head, 2.0 * s.tail);',
		'}',
		'',
		'fn computeSpecialLogPair(pair: FloatPair) -> FloatPair {',
		'\tlet bits = bitcast<u32>(pair.head);',
		'\tlet rawExp = i32((bits >> 23u) & 0xffu);',
		'\tlet frac = bits & 0x7fffffu;',
		'\tvar exponent = rawExp - 127i;',
		'\tvar m = bitcast<f32>(0x3f800000u | frac);',
		'\tvar mt = scaleSpecialPowerOfTwo(pair.tail, -exponent);',
		'\tif (rawExp == 0i) {',
		'\t\tlet top = firstLeadingBit(frac);',
		'\t\texponent = i32(top) - 149i;',
		'\t\tm = bitcast<f32>(0x3f800000u | ((frac << (23u - top)) & 0x7fffffu));',
		'\t\tmt = 0.0;',
		'\t}',
		'\tif (m > 1.41421356) {',
		'\t\tm = m * 0.5;',
		'\t\tmt = mt * 0.5;',
		'\t\texponent = exponent + 1i;',
		'\t}',
		'\tlet delta = addDouble(FloatPair(m, mt), FloatPair(-1.0, 0.0));',
		'\tlet s = computeSpecialLogOnePlusSmall(delta);',
		'\tlet ePart = multiplyDouble(FloatPair(0.6931471824645996, -1.904654299957768e-9), FloatPair(f32(exponent), 0.0));',
		'\treturn addDouble(s, ePart);',
		'}',
		'',
		'fn computeSpecialSinPiQuarter(r: f32) -> FloatPair {',
		'\tlet r2 = computeExactProduct(r, r);',
		'\tlet r3 = multiplyDouble(r2, FloatPair(r, 0.0));',
		'\tlet p1 = multiplyDouble(FloatPair(r, 0.0), FloatPair(3.1415927410125732, -8.742278012618954e-8));',
		'\tlet p3 = multiplyDouble(r3, FloatPair(-5.167712688446045, -1.1476444e-7));',
		'\tlet r2f = r2.head;',
		'\tlet tailPoly = r * r2f * r2f * (2.55016404 + r2f * (-0.599264529 + r2f * (0.0821458866 - r2f * 0.0073704309)));',
		'\treturn addDouble(addDouble(p1, p3), FloatPair(tailPoly, 0.0));',
		'}',
		'',
		'fn computeSpecialCosPiQuarterMinusOne(r: f32) -> FloatPair {',
		'\tlet r2 = computeExactProduct(r, r);',
		'\tlet p2 = multiplyDouble(r2, FloatPair(-4.934802055358887, -1.45473545e-7));',
		'\tlet r2f = r2.head;',
		'\tlet tailPoly = r2f * r2f * (4.05871201 + r2f * (-1.33526278 + r2f * (0.235330626 + r2f * (-0.0258068908 + r2f * 0.0019295743))));',
		'\treturn addDouble(p2, FloatPair(tailPoly, 0.0));',
		'}',
		'',
		'fn computeSpecialCosPiQuarter(r: f32) -> FloatPair {',
		'\treturn addDouble(FloatPair(1.0, 0.0), computeSpecialCosPiQuarterMinusOne(r));',
		'}',
		'',
		'fn computeSpecialLogAbsSinPi(magnitude: f32) -> FloatPair {',
		'\tlet m = magnitude - 2.0 * floor(magnitude * 0.5);',
		'\tlet q = u32(floor(m * 2.0 + 0.5));',
		'\tlet r = m - 0.5 * f32(q);',
		'\tlet quad = q & 3u;',
		'\tif (quad == 1u || quad == 3u) {',
		'\t\treturn computeSpecialLogOnePlusSmall(computeSpecialCosPiQuarterMinusOne(r));',
		'\t}',
		'\tvar v = computeSpecialSinPiQuarter(r);',
		'\tif (v.head < 0.0) {',
		'\t\tv = negateDouble(v);',
		'\t}',
		'\treturn computeSpecialLogPair(v);',
		'}',
		'',
		'fn computeSinPi(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag >= 0x7f800000u) {',
		'\t\treturn value - value;',
		'\t}',
		'\tlet signBit = bits & 0x80000000u;',
		'\tif (mag == 0u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag < 0x0a000000u) {',
		'\t\tlet norm = scaleSpecialPowerOfTwo(bitcast<f32>(mag), 64i);',
		'\t\tlet p = computeExactProduct(3.1415927410125732, norm);',
		'\t\tlet res = p.head + (p.tail - 8.742278012618954e-8 * norm);',
		'\t\treturn bitcast<f32>(bitcast<u32>(scaleSpecialPowerOfTwo(res, -64i)) | signBit);',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax >= 8388608.0) {',
		'\t\treturn bitcast<f32>(signBit);',
		'\t}',
		'\tlet m = ax - 2.0 * floor(ax * 0.5);',
		'\tlet q = u32(floor(m * 2.0 + 0.5));',
		'\tlet r = m - 0.5 * f32(q);',
		'\tvar outVal = 0.0;',
		'\tlet quad = q & 3u;',
		'\tif (quad == 0u) {',
		'\t\tlet p = computeSpecialSinPiQuarter(r);',
		'\t\toutVal = p.head + p.tail;',
		'\t} else if (quad == 1u) {',
		'\t\tlet p = computeSpecialCosPiQuarter(r);',
		'\t\toutVal = p.head + p.tail;',
		'\t} else if (quad == 2u) {',
		'\t\tif (r != 0.0) {',
		'\t\t\tlet p = computeSpecialSinPiQuarter(r);',
		'\t\t\toutVal = -(p.head + p.tail);',
		'\t\t}',
		'\t} else {',
		'\t\tlet p = computeSpecialCosPiQuarter(r);',
		'\t\toutVal = -(p.head + p.tail);',
		'\t}',
		'\treturn bitcast<f32>(bitcast<u32>(outVal) ^ signBit);',
		'}',
		'',
		'fn computeCosPi(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag >= 0x7f800000u) {',
		'\t\treturn value - value;',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax >= 16777216.0) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tif (ax >= 8388608.0) {',
		'\t\treturn select(1.0, -1.0, (u32(ax) & 1u) != 0u);',
		'\t}',
		'\tlet m = ax - 2.0 * floor(ax * 0.5);',
		'\tlet q = u32(floor(m * 2.0 + 0.5));',
		'\tlet r = m - 0.5 * f32(q);',
		'\tlet quad = q & 3u;',
		'\tif (quad == 0u) {',
		'\t\tlet p = computeSpecialCosPiQuarter(r);',
		'\t\treturn p.head + p.tail;',
		'\t}',
		'\tif (quad == 1u) {',
		'\t\tif (r == 0.0) {',
		'\t\t\treturn 0.0;',
		'\t\t}',
		'\t\tlet p = computeSpecialSinPiQuarter(r);',
		'\t\treturn -(p.head + p.tail);',
		'\t}',
		'\tif (quad == 2u) {',
		'\t\tlet p = computeSpecialCosPiQuarter(r);',
		'\t\treturn -(p.head + p.tail);',
		'\t}',
		'\tif (r == 0.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet p = computeSpecialSinPiQuarter(r);',
		'\treturn p.head + p.tail;',
		'}',
		'',
		'fn computeSpecialReducedSin(reduced: FloatPair) -> f32 {',
		'\tlet r = reduced.head;',
		'\tlet ar = abs(r);',
		'\tlet signBit = bitcast<u32>(r) & 0x80000000u;',
		'\tif (ar <= 0.785398163) {',
		'\t\tlet r2 = r * r;',
		'\t\tlet sBase = r + r * r2 * (-0.166666672 + r2 * (0.00833333377 + r2 * (-0.000198412701 + r2 * (2.75573188e-6 - r2 * 2.50521084e-8))));',
		'\t\tlet cApprox = 1.0 - 0.5 * r2 * (1.0 - r2 * 0.0833333358);',
		'\t\treturn sBase + reduced.tail * cApprox;',
		'\t}',
		'\tlet complement = 1.5707963705062866 - ar;',
		'\tlet guardBit = select(0u, 1u, ((bitcast<u32>(complement) ^ bitcast<u32>(r)) == 0xffffffffu) & (complement == r));',
		'\tlet u = bitcast<f32>(bitcast<u32>(complement) | guardBit) - 4.371139000186241e-8;',
		'\tlet uTail = select(-reduced.tail, reduced.tail, r < 0.0);',
		'\tlet u2 = u * u;',
		'\tlet cBase = 1.0 + u2 * (-0.5 + u2 * (0.0416666679 + u2 * (-0.00138888892 + u2 * (2.48015876e-5 - u2 * 2.75573188e-7))));',
		'\tlet sApprox = u * (1.0 - u2 * 0.166666672);',
		'\tlet magOut = cBase - uTail * sApprox;',
		'\treturn bitcast<f32>(bitcast<u32>(magOut) | signBit);',
		'}',
		'',
		'fn computeSinc(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag == 0x7f800000u) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax < 0.05) {',
		'\t\tlet x2 = value * value;',
		'\t\treturn 1.0 + x2 * (-0.166666672 + x2 * (0.00833333377 - x2 * 0.000198412701));',
		'\t}',
		'\tlet kf = floor(value * 0.3183098861837907 + 0.5);',
		'\tlet ki = i32(kf);',
		'\tlet r1 = computeExactSum(value, -kf * 3.1416015625);',
		'\tlet r2 = addDouble(r1, FloatPair(-kf * -8.907169103622437e-6, 0.0));',
		'\tlet rPair = addDouble(r2, FloatPair(-kf * -1.741103261565513e-9, 0.0));',
		'\tlet sv = computeSpecialReducedSin(rPair);',
		'\tlet s = select(sv, -sv, (ki & 1i) != 0i);',
		'\treturn s / value;',
		'}',
		'',
		'fn computeSpecialErfSmall(x: f32) -> f32 {',
		'\tlet z = 2.0 * (x * x) - 1.0;',
		'\tlet q = -0.0345312618 + z * (-0.140536085 + z * (0.0198524985 + z * (-0.00228548562 + z * (0.000217511988 + z * (-0.0000175369150 + z * (0.00000123163954 + z * -7.55237863e-8))))));',
		'\treturn x + x * q;',
		'}',
		'',
		'fn computeSpecialErfcScaled(magnitude: f32) -> f32 {',
		'\tif (magnitude <= 2.0) {',
		'\t\tlet z = (magnitude - 1.25) * 1.33333337;',
		'\t\treturn 0.367822915 + z * (-0.156616405 + z * (0.0600721650 + z * (-0.0211857520 + z * (0.00696725491 + z * (-0.00215576263 + z * (0.000624853652 + z * (-0.000175172987 + z * (0.0000558042448 + z * -0.0000142351064))))))));',
		'\t}',
		'\tlet u = 1.0 / magnitude;',
		'\tlet z = (u - 0.295) * 4.8780489;',
		'\treturn u * (0.542302787 + z * (-0.0273120534 + z * (-0.00582956802 + z * (0.00180627254 + z * (-0.000136895775 + z * (-0.0000611297219 + z * (0.0000263090988 + z * (-0.00000391786580 + z * (-0.00000104538833 + z * 5.89392187e-7)))))))));',
		'}',
		'',
		'fn computeSpecialErfcPositive(magnitude: f32) -> f32 {',
		'\tif (magnitude <= 0.5) {',
		'\t\treturn 1.0 - computeSpecialErfSmall(magnitude);',
		'\t}',
		'\tif (magnitude >= 10.1) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet ex = computeSpecialErfcScaled(magnitude);',
		'\tlet sq = computeExactProduct(magnitude, magnitude);',
		'\treturn computeSpecialExpScaled(-sq.head, -sq.tail, ex);',
		'}',
		'',
		'fn computeErf(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag == 0u) {',
		'\t\treturn value;',
		'\t}',
		'\tlet signBit = bits & 0x80000000u;',
		'\tif (mag < 0x03000000u) {',
		'\t\tlet norm = scaleSpecialPowerOfTwo(bitcast<f32>(mag), 32i);',
		'\t\tlet res = norm + norm * 0.12837916709551257;',
		'\t\treturn bitcast<f32>(bitcast<u32>(scaleSpecialPowerOfTwo(res, -32i)) | signBit);',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax >= 4.0) {',
		'\t\treturn bitcast<f32>(0x3f800000u | signBit);',
		'\t}',
		'\tif (ax <= 1.0) {',
		'\t\treturn computeSpecialErfSmall(value);',
		'\t}',
		'\tlet magOut = 1.0 - computeSpecialErfcPositive(ax);',
		'\treturn bitcast<f32>(bitcast<u32>(magOut) | signBit);',
		'}',
		'',
		'fn computeErfc(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tif (value <= -4.0) {',
		'\t\treturn 2.0;',
		'\t}',
		'\tif (value < 0.0) {',
		'\t\treturn 1.0 + computeErf(-value);',
		'\t}',
		'\treturn computeSpecialErfcPositive(value);',
		'}',
		'',
		'fn computeInverseErf(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tlet signBit = bits & 0x80000000u;',
		'\tif (mag == 0u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag < 0x01000000u) {',
		'\t\tlet norm = scaleSpecialPowerOfTwo(bitcast<f32>(mag), 32i);',
		'\t\tlet res = norm * 0.886226925452758;',
		'\t\treturn bitcast<f32>(bitcast<u32>(scaleSpecialPowerOfTwo(res, -32i)) | signBit);',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax > 1.0) {',
		'\t\treturn bitcast<f32>(0x7fc00000u | (bits & 0u));',
		'\t}',
		'\tif (ax == 1.0) {',
		'\t\treturn bitcast<f32>(0x7f800000u | signBit);',
		'\t}',
		'\tif (ax <= 0.78) {',
		'\t\tlet z = (ax * ax - 0.3042) * 3.28731108;',
		'\t\treturn value * (0.971782625 + z * (0.104686037 + z * (0.0245909821 + z * (0.00721075106 + z * (0.00234989240 + z * (0.000814040832 + z * (0.000293783407 + z * (0.000110790883 + z * (0.0000420661381 + z * (0.0000134003812 + z * (0.00000519526657 + z * (0.00000430351474 + z * 0.00000172673720))))))))))));',
		'\t}',
		'\tlet prod = computeExactProduct(1.0 - ax, 1.0 + ax);',
		'\tlet lnP = computeSpecialLogPair(prod);',
		'\tlet w = -(lnP.head + lnP.tail);',
		'\tif (w <= 2.6) {',
		'\t\tlet z = (w - 1.75) * 1.17647064;',
		'\t\treturn value * (1.31467748 + z * (0.212858319 + z * (-0.000447611732 + z * (-0.00116793381 + z * (0.000105308580 + z * (0.00000676320860 + z * (-0.00000199575629 + z * (4.82994160e-8 + z * (2.63141029e-8 + z * (-2.58559041e-9 + z * (-2.23366214e-10 + z * 5.22059444e-11)))))))))));',
		'\t}',
		'\tif (w <= 5.05) {',
		'\t\tlet z = (w - 3.85) * 0.8;',
		'\t\treturn value * (1.82436419 + z * (0.288131982 + z * (-0.0111135887 + z * (-0.000544568640 + z * (0.000318984879 + z * (-0.0000484095763 + z * (0.00000106392531 + z * (0.00000104302637 + z * (-2.12342954e-7 + z * (9.80334480e-9 + z * (4.03211198e-9 + z * -8.91356933e-10)))))))))));',
		'\t}',
		'\tlet s = sqrt(w);',
		'\tlet z = (s - 3.175) * 1.02564108;',
		'\tlet res = 3.00846004 + z * (0.979645491 + z * (0.00497440854 + z * (-0.00251659984 + z * (0.000850349606 + z * (-0.000204056749 + z * (0.0000113141559 + z * (0.0000242901242 + z * (-0.0000148406662 + z * (0.00000196516817 + z * 9.30325768e-7)))))))));',
		'\treturn bitcast<f32>(bitcast<u32>(res) | signBit);',
		'}',
		'',
		'fn computeSpecialStirlingSeries(y: FloatPair) -> FloatPair {',
		'\tlet inv = divideDouble(FloatPair(1.0, 0.0), y);',
		'\tlet inv2 = multiplyDouble(inv, inv);',
		'\tlet inv3 = multiplyDouble(inv2, inv);',
		'\tvar ser = multiplyDouble(inv, FloatPair(0.0833333358168602, -2.48352688e-9));',
		'\tser = addDouble(ser, multiplyDouble(inv3, FloatPair(-0.0027777778450399637, 6.7262186e-11)));',
		'\tlet inv2f = inv2.head;',
		'\tlet rest = (inv3.head * inv2f) * (0.000793650805 + inv2f * (-0.000595238118 + inv2f * 0.000841750833));',
		'\treturn addDouble(ser, FloatPair(rest, 0.0));',
		'}',
		'',
		'fn computeSpecialLogGammaPositive(xPair: FloatPair) -> FloatPair {',
		'\tvar y = xPair;',
		'\tvar prod = FloatPair(1.0, 0.0);',
		'\tvar steps = 0u;',
		'\twhile (y.head < 14.0) {',
		'\t\tprod = multiplyDouble(prod, y);',
		'\t\ty = addDouble(y, FloatPair(1.0, 0.0));',
		'\t\tsteps += 1u;',
		'\t}',
		'\tlet ly = computeSpecialLogPair(y);',
		'\tvar term = FloatPair(0.0, 0.0);',
		'\tif (y.head > 1.0e30) {',
		'\t\tlet ys = FloatPair(y.head * 5.421010862427522e-20, y.tail * 5.421010862427522e-20);',
		'\t\tlet ps = multiplyDouble(ys, ly);',
		'\t\tterm = subtractDouble(FloatPair(ps.head * 1.8446744073709552e19, ps.tail * 1.8446744073709552e19), y);',
		'\t} else {',
		'\t\tlet ym = addDouble(y, FloatPair(-0.5, 0.0));',
		'\t\tterm = subtractDouble(multiplyDouble(ym, ly), y);',
		'\t}',
		'\tvar res = addDouble(term, FloatPair(0.9189385175704956, 1.56343402e-8));',
		'\tif (y.head < 1.0e18) {',
		'\t\tres = addDouble(res, computeSpecialStirlingSeries(y));',
		'\t}',
		'\tif (steps > 0u) {',
		'\t\tres = subtractDouble(res, computeSpecialLogPair(prod));',
		'\t}',
		'\treturn res;',
		'}',
		'',
		'fn computeLogGamma(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag == 0x7f800000u || mag == 0u) {',
		'\t\treturn bitcast<f32>(0x7f800000u | (bits & 0u));',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\tlet lx = computeSpecialLogPair(FloatPair(bitcast<f32>(mag), 0.0));',
		'\t\treturn -(lx.head + lx.tail);',
		'\t}',
		'\tif (value <= 0.0 && value == floor(value)) {',
		'\t\treturn bitcast<f32>(0x7f800000u | (bits & 0u));',
		'\t}',
		'\tif (value == 1.0 || value == 2.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (value >= 0.5 && value < 1.0) {',
		'\t\tlet u = value - 1.0;',
		'\t\tlet z = -4.0 * u - 1.0;',
		'\t\treturn u * (-0.813123822 + z * (-0.272737086 + z * (-0.0449976847 + z * (-0.0102378204 + z * (-0.00263040932 + z * (-0.000717988994 + z * (-0.000198857451 + z * (-0.0000576094681 + z * (-0.0000220084421 + z * -0.00000661451031)))))))));',
		'\t}',
		'\tif (value > 1.0 && value <= 1.5) {',
		'\t\tlet u = value - 1.0;',
		'\t\tlet z = 4.0 * u - 1.0;',
		'\t\treturn u * (-0.393087357 + z * (0.165633813 + z * (-0.0159676671 + z * (0.00213704351 + z * (-0.000325759727 + z * (0.0000531170517 + z * (-0.00000899449515 + z * (0.00000156732563 + z * (-3.03118810e-7 + z * 5.46500623e-8)))))))));',
		'\t}',
		'\tif (value > 1.5 && value <= 2.5) {',
		'\t\tlet u = value - 2.0;',
		'\t\tlet z = 2.0 * u;',
		'\t\treturn u * (0.422784328 + z * (0.161233515 + z * (-0.0168380756 + z * (0.00257259863 + z * (-0.000461596384 + z * (0.0000903423133 + z * (-0.0000186399611 + z * (0.00000395054167 + z * (-8.64507570e-7 + z * (2.24574705e-7 + z * -5.08562046e-8))))))))));',
		'\t}',
		'\tif (value > 0.0) {',
		'\t\tlet p = computeSpecialLogGammaPositive(FloatPair(value, 0.0));',
		'\t\treturn p.head + p.tail;',
		'\t}',
		'\tlet logSp = computeSpecialLogAbsSinPi(abs(value));',
		'\tlet piTerm = subtractDouble(FloatPair(1.1447298526763916, 3.31730086e-8), logSp);',
		'\tlet pos = computeSpecialLogGammaPositive(addDouble(FloatPair(1.0, 0.0), FloatPair(-value, 0.0)));',
		'\tlet res = subtractDouble(piTerm, pos);',
		'\treturn res.head + res.tail;',
		'}',
		'',
		'fn computeSpecialGammaUnit(u: f32) -> f32 {',
		'\tlet z = 2.0 * u - 1.0;',
		'\treturn 1.0 + u * (1.0 - u) * (-0.455092311 + z * (0.0646768212 + z * (-0.0402788520 + z * (0.0110288402 + z * (-0.00411732029 + z * (0.00134206272 + z * (-0.000455378235 + z * (0.000144674050 + z * (-0.0000483887379 + z * (0.0000232627572 + z * -0.00000775970602))))))))));',
		'}',
		'',
		'fn computeSpecialGammaScaled(x: f32, prescale: bool) -> f32 {',
		'\tif (x < 1.0) {',
		'\t\tlet g = computeSpecialGammaUnit(x) / x;',
		'\t\treturn select(g, g * 5.421010862427522e-20, prescale);',
		'\t}',
		'\tif (x <= 2.0) {',
		'\t\tlet g = computeSpecialGammaUnit(x - 1.0);',
		'\t\treturn select(g, g * 5.421010862427522e-20, prescale);',
		'\t}',
		'\tlet k = u32(floor(x - 1.0));',
		'\tlet y = x - f32(k);',
		'\tvar acc = FloatPair(computeSpecialGammaUnit(y - 1.0), 0.0);',
		'\tvar scaled = false;',
		'\tif (prescale) {',
		'\t\tacc = FloatPair(acc.head * 5.421010862427522e-20, 0.0);',
		'\t\tscaled = true;',
		'\t}',
		'\tvar cur = y;',
		'\tfor (var i = 0u; i < k; i += 1u) {',
		'\t\tif (!scaled && acc.head > 1.0e24) {',
		'\t\t\tacc = FloatPair(acc.head * 5.421010862427522e-20, acc.tail * 5.421010862427522e-20);',
		'\t\t\tscaled = true;',
		'\t\t}',
		'\t\tlet p = computeExactProduct(acc.head, cur);',
		'\t\tacc = computeExactSum(p.head, p.tail + acc.tail * cur);',
		'\t\tcur = cur + 1.0;',
		'\t}',
		'\tlet res = acc.head + acc.tail;',
		'\tif (scaled && !prescale) {',
		'\t\treturn res * 1.8446744073709552e19;',
		'\t}',
		'\treturn res;',
		'}',
		'',
		'fn computeGamma(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tlet signBit = bits & 0x80000000u;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (bits == 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (bits == 0xff800000u) {',
		'\t\treturn bitcast<f32>(0x7fc00000u | (bits & 0u));',
		'\t}',
		'\tif (mag == 0u) {',
		'\t\treturn bitcast<f32>(0x7f800000u | signBit);',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\tlet norm = scaleSpecialPowerOfTwo(bitcast<f32>(mag), 32i);',
		'\t\tlet inv = 1.0 / norm;',
		'\t\treturn bitcast<f32>(bitcast<u32>(scaleSpecialPowerOfTwo(inv, 32i)) | signBit);',
		'\t}',
		'\tif (value < 0.0 && value == floor(value)) {',
		'\t\treturn bitcast<f32>(0x7fc00000u | (bits & 0u));',
		'\t}',
		'\tif (value > 0.0) {',
		'\t\tif (value > 35.041) {',
		'\t\t\treturn bitcast<f32>(0x7f800000u | (bits & 0u));',
		'\t\t}',
		'\t\treturn computeSpecialGammaScaled(value, false);',
		'\t}',
		'\tlet sp = computeSinPi(value);',
		'\tlet ax = -value;',
		'\tif (ax < 1.0) {',
		'\t\treturn 3.14159274 / (sp * computeSpecialGammaUnit(ax));',
		'\t}',
		'\tif (ax <= 30.0) {',
		'\t\tlet gAx = computeSpecialGammaScaled(ax, false);',
		'\t\tlet denom = multiplyDouble(FloatPair(sp, 0.0), computeExactProduct(ax, gAx));',
		'\t\tlet q = divideDouble(FloatPair(3.1415927410125732, -8.742278012618954e-8), denom);',
		'\t\treturn q.head + q.tail;',
		'\t}',
		'\tif (ax <= 45.0) {',
		'\t\tlet gScaled = computeSpecialGammaScaled(ax, true);',
		'\t\tlet denom = multiplyDouble(FloatPair(sp, 0.0), computeExactProduct(ax, gScaled));',
		'\t\tlet q = divideDouble(FloatPair(3.1415927410125732, -8.742278012618954e-8), denom);',
		'\t\treturn scaleSpecialPowerOfTwo(q.head + q.tail, -64i);',
		'\t}',
		'\treturn bitcast<f32>(select(0u, 0x80000000u, sp < 0.0));',
		'}',
		'',
		'fn computeSpecialLogOnePlus(r: FloatPair) -> FloatPair {',
		'\tif (r.head <= 0.41421356) {',
		'\t\treturn computeSpecialLogOnePlusSmall(r);',
		'\t}',
		'\treturn computeSpecialLogPair(addDouble(FloatPair(1.0, 0.0), r));',
		'}',
		'',
		'fn computeLogBeta(left: f32, right: f32) -> f32 {',
		'\tlet lb = bitcast<u32>(left);',
		'\tlet rb = bitcast<u32>(right);',
		'\tif ((lb & 0x7fffffffu) > 0x7f800000u || (rb & 0x7fffffffu) > 0x7f800000u) {',
		'\t\treturn left + right;',
		'\t}',
		'\tif ((lb & 0x7fffffffu) == 0u || (lb & 0x80000000u) != 0u || (rb & 0x7fffffffu) == 0u || (rb & 0x80000000u) != 0u) {',
		'\t\treturn bitcast<f32>(0x7fc00000u | (lb & 0u));',
		'\t}',
		'\tif (lb == 0x7f800000u || rb == 0x7f800000u) {',
		'\t\treturn bitcast<f32>(0xff800000u | (lb & 0u));',
		'\t}',
		'\tlet pBits = min(lb, rb);',
		'\tlet qBits = max(lb, rb);',
		'\tlet p = bitcast<f32>(pBits);',
		'\tlet q = bitcast<f32>(qBits);',
		'\tlet tiny = (pBits & 0x7f800000u) == 0u;',
		'\tvar pPair = FloatPair(p, 0.0);',
		'\tvar qPair = FloatPair(q, 0.0);',
		'\tvar lnP = FloatPair(0.0, 0.0);',
		'\tif (tiny) {',
		'\t\tlet lead = firstLeadingBit(pBits);',
		'\t\tlet norm = bitcast<f32>(((pBits << (23u - lead)) & 0x007fffffu) | 0x3f800000u);',
		'\t\tlet expShift = i32(lead) - 149i;',
		'\t\tlnP = addDouble(',
		'\t\t\tcomputeSpecialLogPair(FloatPair(norm, 0.0)),',
		'\t\t\tmultiplyDouble(FloatPair(0.6931471824645996, -1.904654299957768e-9), FloatPair(f32(expShift), 0.0)),',
		'\t\t);',
		'\t\tif (qBits >= 0x0d800000u) {',
		'\t\t\treturn -(lnP.head + lnP.tail);',
		'\t\t}',
		'\t\tif ((qBits & 0x7f800000u) == 0u) {',
		'\t\t\tpPair = FloatPair(f32(pBits), 0.0);',
		'\t\t\tqPair = FloatPair(f32(qBits), 0.0);',
		'\t\t} else {',
		'\t\t\tpPair = FloatPair(bitcast<f32>((u32(expShift + 191i) << 23u) | ((pBits << (23u - lead)) & 0x007fffffu)), 0.0);',
		'\t\t\tqPair = FloatPair(bitcast<f32>(qBits + 0x20000000u), 0.0);',
		'\t\t}',
		'\t} else if (p == 1.0 && q == 1.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet high = p >= 14.0;',
		'\tlet wide = q >= 14.0;',
		'\tvar r = FloatPair(0.0, 0.0);',
		'\tvar l1pr = FloatPair(0.0, 0.0);',
		'\tif (tiny || wide) {',
		'\t\tr = divideDouble(pPair, qPair);',
		'\t\tl1pr = computeSpecialLogOnePlus(r);',
		'\t}',
		'\tif (tiny) {',
		'\t\tlet res = subtractDouble(l1pr, lnP);',
		'\t\treturn res.head + res.tail;',
		'\t}',
		'\tvar terms = array<FloatPair, 3>(pPair, qPair, FloatPair(0.0, 0.0));',
		'\tif (q < 1.0e18) {',
		'\t\tterms[2] = computeExactSum(p, q);',
		'\t}',
		'\tvar logs: array<FloatPair, 8>;',
		'\tvar series: array<FloatPair, 6>;',
		'\tvar logMask = 0u;',
		'\tvar seriesMask = 0u;',
		'\tif (wide) {',
		'\t\tlogs[0] = r;',
		'\t\tlogs[1] = qPair;',
		'\t\tlogMask = select(2u, 3u, high);',
		'\t\tseries[0] = terms[0];',
		'\t\tseries[1] = terms[1];',
		'\t\tseries[2] = terms[2];',
		'\t\tseriesMask = select(0u, 6u, q < 1.0e18) | select(0u, 1u, high && p < 1.0e18);',
		'\t}',
		'\tvar shifted = 0u;',
		'\tlet count = select(select(3u, 1u, wide), 0u, high);',
		'\tfor (var i = 0u; i < count; i += 1u) {',
		'\t\tvar y = terms[i];',
		'\t\tvar prod = FloatPair(1.0, 0.0);',
		'\t\twhile (y.head < 14.0) {',
		'\t\t\tprod = multiplyDouble(prod, y);',
		'\t\t\ty = addDouble(y, FloatPair(1.0, 0.0));',
		'\t\t}',
		'\t\tshifted |= select(0u, 1u << i, terms[i].head < 14.0);',
		'\t\tlogMask |= 4u << i;',
		'\t\tseriesMask |= 8u << i;',
		'\t\tlogs[2u + i] = y;',
		'\t\tlogs[5u + i] = prod;',
		'\t\tseries[3u + i] = y;',
		'\t\tterms[i] = y;',
		'\t}',
		'\tlogMask |= shifted << 5u;',
		'\twhile (logMask != 0u) {',
		'\t\tlet i = firstTrailingBit(logMask);',
		'\t\tlogs[i] = computeSpecialLogPair(logs[i]);',
		'\t\tlogMask &= logMask - 1u;',
		'\t}',
		'\twhile (seriesMask != 0u) {',
		'\t\tlet i = firstTrailingBit(seriesMask);',
		'\t\tseries[i] = computeSpecialStirlingSeries(series[i]);',
		'\t\tseriesMask &= seriesMask - 1u;',
		'\t}',
		'\tlet lq = logs[1];',
		'\tif (high) {',
		'\t\tvar corr = FloatPair(0.0, 0.0);',
		'\t\tif (p < 1.0e18) {',
		'\t\t\tcorr = addDouble(corr, series[0]);',
		'\t\t}',
		'\t\tif (q < 1.0e18) {',
		'\t\t\tcorr = addDouble(corr, series[1]);',
		'\t\t\tcorr = subtractDouble(corr, series[2]);',
		'\t\t}',
		'\t\tvar res = addDouble(FloatPair(0.9189385175704956, 1.56343402e-8), corr);',
		'\t\tres = addDouble(res, multiplyDouble(addDouble(pPair, FloatPair(-0.5, 0.0)), subtractDouble(logs[0], l1pr)));',
		'\t\tres = subtractDouble(res, multiplyDouble(qPair, l1pr));',
		'\t\tres = subtractDouble(res, FloatPair(0.5 * lq.head, 0.5 * lq.tail));',
		'\t\treturn res.head + res.tail;',
		'\t}',
		'\tfor (var i = 0u; i < count; i += 1u) {',
		'\t\tlet y = terms[i];',
		'\t\tlet term = subtractDouble(multiplyDouble(addDouble(y, FloatPair(-0.5, 0.0)), logs[2u + i]), y);',
		'\t\tvar gamma = addDouble(term, FloatPair(0.9189385175704956, 1.56343402e-8));',
		'\t\tgamma = addDouble(gamma, series[3u + i]);',
		'\t\tif ((shifted & (1u << i)) != 0u) {',
		'\t\t\tgamma = subtractDouble(gamma, logs[5u + i]);',
		'\t\t}',
		'\t\tterms[i] = gamma;',
		'\t}',
		'\tif (wide) {',
		'\t\tvar diff = FloatPair(0.0, 0.0);',
		'\t\tif (r.head < 1.0e-3) {',
		'\t\t\tlet pr = multiplyDouble(pPair, r);',
		'\t\t\tlet r2 = multiplyDouble(r, r);',
		'\t\t\tlet poly = addDouble(',
		'\t\t\t\tFloatPair(0.5, 0.0),',
		'\t\t\t\taddDouble(',
		'\t\t\t\t\tmultiplyDouble(r, FloatPair(-0.3333333432674408, 9.93410748e-9)),',
		'\t\t\t\t\tmultiplyDouble(r2, FloatPair(0.25 - 0.2 * r.head, 0.0)),',
		'\t\t\t\t),',
		'\t\t\t);',
		'\t\t\tdiff = multiplyDouble(pr, poly);',
		'\t\t} else {',
		'\t\t\tdiff = subtractDouble(pPair, multiplyDouble(qPair, l1pr));',
		'\t\t}',
		'\t\tvar corr = FloatPair(0.0, 0.0);',
		'\t\tif (q < 1.0e18) {',
		'\t\t\tcorr = subtractDouble(series[1], series[2]);',
		'\t\t}',
		'\t\tvar res = addDouble(terms[0], diff);',
		'\t\tres = addDouble(res, FloatPair(0.5 * l1pr.head, 0.5 * l1pr.tail));',
		'\t\tres = subtractDouble(res, multiplyDouble(pPair, addDouble(lq, l1pr)));',
		'\t\tres = addDouble(res, corr);',
		'\t\treturn res.head + res.tail;',
		'\t}',
		'\tlet res = subtractDouble(addDouble(terms[0], terms[1]), terms[2]);',
		'\treturn res.head + res.tail;',
		'}',
		'',
		'fn computeScaledBesselZero(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif (mag == 0x7f800000u) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (ax <= 1.5) {',
		'\t\tlet z = ax * 1.33333337 - 1.0;',
		'\t\treturn 0.541165233 + z * (-0.263458073 + z * (0.126385629 + z * (-0.0486531071 + z * (0.0152392546 + z * (-0.00399184506 + z * (0.000895561709 + z * (-0.000175179142 + z * (0.0000304388795 + z * (-0.00000499506996 + z * 7.00807561e-7)))))))));',
		'\t}',
		'\tif (ax <= 3.75) {',
		'\t\tlet z = (ax - 2.625) * 0.888888896;',
		'\t\treturn 0.262444794 + z * (-0.0655643344 + z * (0.0245414320 + z * (-0.00961217470 + z * (0.00356631307 + z * (-0.00120580231 + z * (0.000366819324 + z * (-0.0000997558091 + z * (0.0000247219195 + z * (-0.00000621296840 + z * 0.00000125816814)))))))));',
		'\t}',
		'\tif (ax <= 8.0) {',
		'\t\tlet z = (ax - 5.875) * 0.470588237;',
		'\t\treturn 0.168513983 + z * (-0.0320951305 + z * (0.00924521033 + z * (-0.00299210730 + z * (0.00103014917 + z * (-0.000369814195 + z * (0.000135148104 + z * (-0.0000471700405 + z * (0.0000171751908 + z * (-0.00000841290694 + z * 0.00000274606259)))))))));',
		'\t}',
		'\tlet u = 8.0 / ax;',
		'\tlet z = 2.0 * u - 1.0;',
		'\treturn (0.402176499 + z * (0.00336055201 + z * (0.000136216084 + z * (0.0000111436439 + z * (0.00000148358868 + z * (2.93553455e-7 + z * (9.00340495e-8 + z * (4.99880137e-8 + z * (1.93552907e-8 + z * (-8.16245027e-9 + z * -7.13418746e-9)))))))))) / sqrt(ax);',
		'}',
		'',
		'fn computeBesselZero(value: f32) -> f32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet mag = bits & 0x7fffffffu;',
		'\tif (mag > 0x7f800000u) {',
		'\t\treturn value;',
		'\t}',
		'\tif ((bits & 0x7f800000u) == 0u) {',
		'\t\treturn 1.0;',
		'\t}',
		'\tlet ax = abs(value);',
		'\tif (mag == 0x7f800000u || ax > 92.0) {',
		'\t\treturn bitcast<f32>(0x7f800000u | (bits & 0u));',
		'\t}',
		'\tif (ax <= 3.75) {',
		'\t\tlet u = 0.25 * ax * ax;',
		'\t\treturn 1.0 + u * (1.0 + u * (0.25 + u * (0.027777778 + u * (0.00173611112 + u * (6.94444461e-5 + u * (1.92901238e-6 + u * (3.93675987e-8 + u * (6.15118725e-10 + u * (7.59405832e-12 + u * (7.59405832e-14 + u * (6.27608126e-16 + u * 4.35838976e-18)))))))))));',
		'\t}',
		'\tlet scaled = computeScaledBesselZero(ax);',
		'\treturn computeSpecialExpScaled(ax, 0.0, scaled);',
		'}',
	].join('\n'),
	uses: Object.freeze([WGSL_EFT, WGSL_DOUBLE]),
	variants: Object.freeze([]),
})

/**
 * Holds the dependency-free fragment of complex arithmetic (`vec2f` as real and imaginary): conjugation, multiplication, and Smith overflow-safe division.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, takes neither `Invocation` nor `Dispatch`, and
 * declares no workgroup storage. Provides `conjugateComplex`, `multiplyComplex`, and overflow-safe
 * Smith `divideComplex`. Domain boundaries: `divideComplex` prescales magnitudes `> 1.0e37` to
 * avoid intermediate overflow, returns `vec2f(0.0, 0.0)` for finite dividends over
 * `(±Infinity, ±Infinity)`, and produces IEEE division-by-zero components at `(0.0, 0.0)`.
 * `divideWGSLComplex` is the TypeScript twin of `divideComplex`.
 *
 * @example
 * ```ts
 * WGSL_COMPLEX_ALGEBRA.name // 'complexAlgebra'
 * ```
 */
export const WGSL_COMPLEX_ALGEBRA: WGSLFragment = Object.freeze({
	name: 'complexAlgebra',
	source: [
		'fn conjugateComplex(value: vec2f) -> vec2f {',
		'\treturn vec2f(value.x, -value.y);',
		'}',
		'',
		'fn multiplyComplex(left: vec2f, right: vec2f) -> vec2f {',
		'\treturn vec2f(left.x * right.x - left.y * right.y, left.x * right.y + left.y * right.x);',
		'}',
		'',
		'fn divideComplex(left: vec2f, right: vec2f) -> vec2f {',
		'\tvar a = left.x;',
		'\tvar b = left.y;',
		'\tvar c = right.x;',
		'\tvar d = right.y;',
		'\tlet denomMax = max(abs(c), abs(d));',
		'\tif (denomMax == 0.0) {',
		'\t\treturn vec2f(a / c, b / c);',
		'\t}',
		'\tlet numMax = max(abs(a), abs(b));',
		'\tif ((bitcast<u32>(c) & 0x7fffffffu) == 0x7f800000u && (bitcast<u32>(d) & 0x7fffffffu) == 0x7f800000u && (bitcast<u32>(numMax) & 0x7f800000u) != 0x7f800000u) {',
		'\t\treturn vec2f(0.0, 0.0);',
		'\t}',
		'\tif (denomMax > 1.0e37 && (bitcast<u32>(denomMax) & 0x7f800000u) != 0x7f800000u) {',
		'\t\tc = c * 0.25;',
		'\t\td = d * 0.25;',
		'\t\ta = a * 0.25;',
		'\t\tb = b * 0.25;',
		'\t} else if (numMax > 1.0e37 && (bitcast<u32>(numMax) & 0x7f800000u) != 0x7f800000u) {',
		'\t\ta = a * 0.25;',
		'\t\tb = b * 0.25;',
		'\t\tif (abs(c) >= abs(d)) {',
		'\t\t\tlet ratio = d / c;',
		'\t\t\tlet denom = c + d * ratio;',
		'\t\t\treturn vec2f(((a + b * ratio) / denom) * 4.0, ((b - a * ratio) / denom) * 4.0);',
		'\t\t}',
		'\t\tlet ratio = c / d;',
		'\t\tlet denom = d + c * ratio;',
		'\t\treturn vec2f(((a * ratio + b) / denom) * 4.0, ((b * ratio - a) / denom) * 4.0);',
		'\t}',
		'\tif (abs(c) >= abs(d)) {',
		'\t\tlet ratio = d / c;',
		'\t\tlet denom = c + d * ratio;',
		'\t\treturn vec2f((a + b * ratio) / denom, (b - a * ratio) / denom);',
		'\t}',
		'\tlet ratio = c / d;',
		'\tlet denom = d + c * ratio;',
		'\treturn vec2f((a * ratio + b) / denom, (b * ratio - a) / denom);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of complex arithmetic (`vec2f` as real and imaginary) and radix-2 FFT butterfly helpers.
 *
 * @remarks
 * Declares `uses: [WGSL_COMPLEX_ALGEBRA, WGSL_MATH, WGSL_SPECIAL]` (`conjugateComplex`,
 * `multiplyComplex`, `divideComplex`, `computeHypot`, `computeCosPi`, `computeSinPi`), executes `0`
 * `fma()` calls, declares `struct ComplexPair { even: vec2f, odd: vec2f }`, and provides
 * `computeComplexSqrt`, `computeComplexExp`, `computeComplexLog`, `computeTwiddle`, and
 * `computeRadixButterfly`. Callers compute magnitude directly with `computeHypot(value.x, value.y)`.
 * Domain boundaries: `computeComplexSqrt` prescales tiny and subnormal inputs (`2^64`, post-scaled
 * by `2^-32`) and large finite inputs (`> 1.0e37`, `0.25`, post-scaled by `2.0`), taking the
 * principal branch on the negative real axis; `computeComplexLog` prescales large finite inputs
 * (`> 2^60`, `2^-66`) and tiny nonzero inputs (`2^64`) to avoid intermediate `computeHypot` and
 * `atan2` overflow or FTZ underflow, yielding `(-Infinity, atan2)` at zero; and `computeTwiddle`
 * returns `vec2f(1.0, 0.0)` when `count == 0u`. `divideWGSLComplex` is the TypeScript twin of
 * `divideComplex`.
 *
 * @example
 * ```ts
 * WGSL_COMPLEX.name // 'complex'
 * ```
 */
export const WGSL_COMPLEX: WGSLFragment = Object.freeze({
	name: 'complex',
	source: [
		'struct ComplexPair {',
		'\teven: vec2f,',
		'\todd: vec2f,',
		'}',
		'',
		'fn computeComplexSqrt(value: vec2f) -> vec2f {',
		'\tlet bx = bitcast<u32>(value.x);',
		'\tlet by = bitcast<u32>(value.y);',
		'\tlet mx = bx & 0x7fffffffu;',
		'\tlet my = by & 0x7fffffffu;',
		'\tif (my == 0x7f800000u) {',
		'\t\treturn vec2f(abs(value.y), value.y);',
		'\t}',
		'\tif (mx == 0u && my == 0u) {',
		'\t\treturn vec2f(0.0, value.y);',
		'\t}',
		'\tvar x = value.x;',
		'\tvar y = value.y;',
		'\tvar postScale = 1.0;',
		'\tif (mx < 0x3f800000u && my < 0x3f800000u && (mx < 0x04000000u || my < 0x04000000u)) {',
		'\t\tx = scaleSpecialPowerOfTwo(x, 64i);',
		'\t\ty = scaleSpecialPowerOfTwo(y, 64i);',
		'\t\tpostScale = 2.3283064365386963e-10;',
		'\t} else if (mx < 0x7f800000u && my < 0x7f800000u && (mx > 0x7cf0bdc2u || my > 0x7cf0bdc2u)) {',
		'\t\tx = x * 0.25;',
		'\t\ty = y * 0.25;',
		'\t\tpostScale = 2.0;',
		'\t}',
		'\tlet mag = computeHypot(x, y);',
		'\tif (x >= 0.0) {',
		'\t\tlet t = sqrt(0.5 * mag + 0.5 * x);',
		'\t\treturn vec2f(t * postScale, (y / (2.0 * t)) * postScale);',
		'\t}',
		'\tlet t = sqrt(0.5 * mag - 0.5 * x);',
		'\tlet imag = select(-t, t, (by & 0x80000000u) == 0u);',
		'\treturn vec2f((abs(y) / (2.0 * t)) * postScale, imag * postScale);',
		'}',
		'',
		'fn computeComplexExp(value: vec2f) -> vec2f {',
		'\tlet scale = exp(value.x);',
		'\tif (value.y == 0.0) {',
		'\t\treturn vec2f(scale, value.y);',
		'\t}',
		'\treturn vec2f(scale * cos(value.y), scale * sin(value.y));',
		'}',
		'',
		'fn computeComplexLog(value: vec2f) -> vec2f {',
		'\tlet bx = bitcast<u32>(value.x);',
		'\tlet by = bitcast<u32>(value.y);',
		'\tlet mx = bx & 0x7fffffffu;',
		'\tlet my = by & 0x7fffffffu;',
		'\tif (mx < 0x7f800000u && my < 0x7f800000u) {',
		'\t\tif (mx > 0x5d800000u || my > 0x5d800000u) {',
		'\t\t\tlet sx = value.x * 1.3552527156068805e-20;',
		'\t\t\tlet sy = value.y * 1.3552527156068805e-20;',
		'\t\t\treturn vec2f(log(computeHypot(sx, sy)) + 45.74771499633789, atan2(sy, sx));',
		'\t\t}',
		'\t\tif (mx < 0x04000000u && my < 0x04000000u && (mx != 0u || my != 0u)) {',
		'\t\t\tlet sx = scaleSpecialPowerOfTwo(value.x, 64i);',
		'\t\t\tlet sy = scaleSpecialPowerOfTwo(value.y, 64i);',
		'\t\t\treturn vec2f(log(computeHypot(sx, sy)) - 44.361419677734375, atan2(sy, sx));',
		'\t\t}',
		'\t}',
		'\treturn vec2f(log(computeHypot(value.x, value.y)), atan2(value.y, value.x));',
		'}',
		'',
		'fn computeTwiddle(index: u32, count: u32, inverse: bool) -> vec2f {',
		'\tif (count == 0u) {',
		'\t\treturn vec2f(1.0, 0.0);',
		'\t}',
		'\tlet angle = 2.0 * f32(index % count) / f32(count);',
		'\tlet cosine = computeCosPi(angle);',
		'\tlet sine = computeSinPi(angle);',
		'\treturn vec2f(cosine, select(-sine, sine, inverse || sine == 0.0));',
		'}',
		'',
		'fn computeRadixButterfly(even: vec2f, odd: vec2f, twiddle: vec2f) -> ComplexPair {',
		'\tlet rotated = multiplyComplex(odd, twiddle);',
		'\treturn ComplexPair(even + rotated, even - rotated);',
		'}',
	].join('\n'),
	uses: Object.freeze([WGSL_COMPLEX_ALGEBRA, WGSL_MATH, WGSL_SPECIAL]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of scalar-last (`xyzw`) unit quaternion algebra, vector rotation, shortest-path slerp, and rotation matrix conversion.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, and provides `conjugateQuaternion`,
 * `invertQuaternion`, `multiplyQuaternion`, `rotateVector`, `buildAxisQuaternion`,
 * `interpolateQuaternion`, and `computeRotationMatrix`. Domain boundaries: `rotateVector`,
 * `interpolateQuaternion`, and `computeRotationMatrix` expect unit quaternions; `invertQuaternion`
 * rescales by the max component and returns `vec4f(0.0)` on a zero input; `buildAxisQuaternion`
 * returns identity `vec4f(0.0, 0.0, 0.0, 1.0)` when `axis` has zero length; and
 * `interpolateQuaternion` takes the shortest path (`dot < 0.0` flips `end`) and switches to
 * normalized linear blending when `cosTheta > 0.9995`. Takes neither `Invocation` nor `Dispatch`
 * and declares no workgroup storage. `multiplyWGSLQuaternion` and `rotateWGSLVector` are its
 * TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_QUATERNION.name // 'quaternion'
 * ```
 */
export const WGSL_QUATERNION: WGSLFragment = Object.freeze({
	name: 'quaternion',
	source: [
		'fn conjugateQuaternion(value: vec4f) -> vec4f {',
		'\treturn vec4f(-value.xyz, value.w);',
		'}',
		'',
		'fn invertQuaternion(value: vec4f) -> vec4f {',
		'\tlet scale = max(max(abs(value.x), abs(value.y)), max(abs(value.z), abs(value.w)));',
		'\tif (scale == 0.0) {',
		'\t\treturn vec4f(0.0, 0.0, 0.0, 0.0);',
		'\t}',
		'\tlet unit = value / scale;',
		'\treturn conjugateQuaternion(unit) / (dot(unit, unit) * scale);',
		'}',
		'',
		'fn multiplyQuaternion(left: vec4f, right: vec4f) -> vec4f {',
		'\treturn vec4f(',
		'\t\tleft.w * right.x + left.x * right.w + left.y * right.z - left.z * right.y,',
		'\t\tleft.w * right.y - left.x * right.z + left.y * right.w + left.z * right.x,',
		'\t\tleft.w * right.z + left.x * right.y - left.y * right.x + left.z * right.w,',
		'\t\tleft.w * right.w - left.x * right.x - left.y * right.y - left.z * right.z,',
		'\t);',
		'}',
		'',
		'fn rotateVector(rotation: vec4f, vector: vec3f) -> vec3f {',
		'\tlet t = 2.0 * cross(rotation.xyz, vector);',
		'\treturn vector + rotation.w * t + cross(rotation.xyz, t);',
		'}',
		'',
		'fn buildAxisQuaternion(axis: vec3f, angle: f32) -> vec4f {',
		'\tlet norm = length(axis);',
		'\tif (norm == 0.0) {',
		'\t\treturn vec4f(0.0, 0.0, 0.0, 1.0);',
		'\t}',
		'\tlet halfAngle = 0.5 * angle;',
		'\treturn vec4f((axis / norm) * sin(halfAngle), cos(halfAngle));',
		'}',
		'',
		'fn interpolateQuaternion(start: vec4f, end: vec4f, factor: f32) -> vec4f {',
		'\tvar cosTheta = dot(start, end);',
		'\tvar adjusted = end;',
		'\tif (cosTheta < 0.0) {',
		'\t\tcosTheta = -cosTheta;',
		'\t\tadjusted = -end;',
		'\t}',
		'\tif (cosTheta > 0.9995) {',
		'\t\tlet blended = start + factor * (adjusted - start);',
		'\t\tlet norm = length(blended);',
		'\t\treturn select(vec4f(0.0, 0.0, 0.0, 1.0), blended / norm, norm > 0.0);',
		'\t}',
		'\tlet theta = acos(min(cosTheta, 1.0));',
		'\tlet sinTheta = sin(theta);',
		'\tlet weightStart = sin((1.0 - factor) * theta) / sinTheta;',
		'\tlet weightEnd = sin(factor * theta) / sinTheta;',
		'\treturn weightStart * start + weightEnd * adjusted;',
		'}',
		'',
		'fn computeRotationMatrix(rotation: vec4f) -> mat3x3f {',
		'\tlet x2 = rotation.x + rotation.x;',
		'\tlet y2 = rotation.y + rotation.y;',
		'\tlet z2 = rotation.z + rotation.z;',
		'\tlet xx = rotation.x * x2;',
		'\tlet xy = rotation.x * y2;',
		'\tlet xz = rotation.x * z2;',
		'\tlet yy = rotation.y * y2;',
		'\tlet yz = rotation.y * z2;',
		'\tlet zz = rotation.z * z2;',
		'\tlet wx = rotation.w * x2;',
		'\tlet wy = rotation.w * y2;',
		'\tlet wz = rotation.w * z2;',
		'\treturn mat3x3f(',
		'\t\tvec3f(1.0 - (yy + zz), xy + wz, xz - wy),',
		'\t\tvec3f(xy - wz, 1.0 - (xx + zz), yz + wx),',
		'\t\tvec3f(xz + wy, yz - wx, 1.0 - (xx + yy)),',
		'\t);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of forward-mode dual-number automatic differentiation (`vec2f` as primal and tangent).
 *
 * @remarks
 * Declares `uses: [WGSL_MATH]` (`computeSigmoid`), executes `0` `fma()` calls, and provides
 * `multiplyDual`, `divideDual`, `computeDualSqrt`, `computeDualExp`, `computeDualLog`,
 * `computeDualPow`, `computeDualSin`, `computeDualCos`, `computeDualSigmoid`, `computeDualSilu`,
 * and `computeDualTanh`. Domain
 * boundaries: requires finite inputs inside each elementary function's differentiable domain
 * (`right.x != 0.0` for `divideDual`, `value.x > 0.0` for `computeDualSqrt` and `computeDualLog`,
 * `base.x > 0.0` for `computeDualPow` with every `exponent` other than `0.0` and `1.0`, matching
 * WGSL `pow`; `exponent == 0.0` returns `vec2f(1.0, 0.0)` and `exponent == 1.0` returns `base`). Takes neither `Invocation` nor `Dispatch` and declares no
 * workgroup storage.
 *
 * @example
 * ```ts
 * WGSL_DUAL.name // 'dual'
 * ```
 */
export const WGSL_DUAL: WGSLFragment = Object.freeze({
	name: 'dual',
	source: [
		'fn multiplyDual(left: vec2f, right: vec2f) -> vec2f {',
		'\treturn vec2f(left.x * right.x, left.x * right.y + left.y * right.x);',
		'}',
		'',
		'fn divideDual(left: vec2f, right: vec2f) -> vec2f {',
		'\tlet quotient = left.x / right.x;',
		'\treturn vec2f(quotient, (left.y - quotient * right.y) / right.x);',
		'}',
		'',
		'fn computeDualSqrt(value: vec2f) -> vec2f {',
		'\tlet root = sqrt(value.x);',
		'\treturn vec2f(root, value.y / (2.0 * root));',
		'}',
		'',
		'fn computeDualExp(value: vec2f) -> vec2f {',
		'\tlet primal = exp(value.x);',
		'\treturn vec2f(primal, primal * value.y);',
		'}',
		'',
		'fn computeDualLog(value: vec2f) -> vec2f {',
		'\treturn vec2f(log(value.x), value.y / value.x);',
		'}',
		'',
		'fn computeDualPow(base: vec2f, exponent: f32) -> vec2f {',
		'\tif (exponent == 0.0) {',
		'\t\treturn vec2f(1.0, 0.0);',
		'\t}',
		'\tif (exponent == 1.0) {',
		'\t\treturn base;',
		'\t}',
		'\treturn vec2f(pow(base.x, exponent), exponent * pow(base.x, exponent - 1.0) * base.y);',
		'}',
		'',
		'fn computeDualSin(value: vec2f) -> vec2f {',
		'\treturn vec2f(sin(value.x), cos(value.x) * value.y);',
		'}',
		'',
		'fn computeDualCos(value: vec2f) -> vec2f {',
		'\treturn vec2f(cos(value.x), -sin(value.x) * value.y);',
		'}',
		'',
		'fn computeDualSigmoid(value: vec2f) -> vec2f {',
		'\tlet primal = computeSigmoid(value.x);',
		'\treturn vec2f(primal, primal * (1.0 - primal) * value.y);',
		'}',
		'',
		'fn computeDualSilu(value: vec2f) -> vec2f {',
		'\tif (value.x < -104.0) {',
		'\t\treturn vec2f(0.0, 0.0);',
		'\t}',
		'\tif (value.x >= 89.0) {',
		'\t\treturn value;',
		'\t}',
		'\tlet decay = exp(-abs(value.x));',
		'\tlet inv = 1.0 / (1.0 + decay);',
		'\tlet prob = select(decay, 1.0, value.x >= 0.0) * inv;',
		'\tlet complement = select(1.0, decay, value.x >= 0.0) * inv;',
		'\treturn vec2f(value.x * prob, (prob * (1.0 + value.x * complement)) * value.y);',
		'}',
		'',
		'fn computeDualTanh(value: vec2f) -> vec2f {',
		'\tlet mag = abs(value.x);',
		'\tlet primal = select(tanh(value.x), select(-1.0, 1.0, value.x > 0.0), mag >= 10.0);',
		'\tlet decay = exp(-2.0 * mag);',
		'\tlet denom = 1.0 + decay;',
		'\tlet slope = select((4.0 * decay) / (denom * denom), 0.0, mag >= 45.0);',
		'\treturn vec2f(primal, slope * value.y);',
		'}',
	].join('\n'),
	uses: Object.freeze([WGSL_MATH]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of small dense column-major matrix inversion (`2x2`, `3x3`, `4x4`), partial-pivoted `3x3` linear solve, and `3x3` Cholesky factorization.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, and provides `invertMatrix2`, `invertMatrix3`,
 * `invertMatrix4`, `solveMatrix3`, and `factorCholesky3`. Domain boundaries: `invertMatrix2`,
 * `invertMatrix3`, `invertMatrix4`, and `solveMatrix3` require non-singular column-major matrices
 * (singular inputs produce IEEE division-by-zero non-finite entries); `factorCholesky3` reads the
 * lower triangle and diagonal and returns a lower-triangular factor `L` with runtime-masked `NaN`
 * on the diagonal when the input is not symmetric positive definite. `invertWGSLMatrix3` is the
 * TypeScript twin of `invertMatrix3`.
 *
 * @example
 * ```ts
 * WGSL_MATRIX.name // 'matrix'
 * ```
 */
export const WGSL_MATRIX: WGSLFragment = Object.freeze({
	name: 'matrix',
	source: [
		'fn invertMatrix2(matrix: mat2x2f) -> mat2x2f {',
		'\tlet det = matrix[0].x * matrix[1].y - matrix[1].x * matrix[0].y;',
		'\tlet invDet = 1.0 / det;',
		'\treturn mat2x2f(',
		'\t\tvec2f(matrix[1].y, -matrix[0].y) * invDet,',
		'\t\tvec2f(-matrix[1].x, matrix[0].x) * invDet,',
		'\t);',
		'}',
		'',
		'fn invertMatrix3(matrix: mat3x3f) -> mat3x3f {',
		'\tlet c0 = matrix[0];',
		'\tlet c1 = matrix[1];',
		'\tlet c2 = matrix[2];',
		'\tlet r0 = cross(c1, c2);',
		'\tlet r1 = cross(c2, c0);',
		'\tlet r2 = cross(c0, c1);',
		'\tlet invDet = 1.0 / dot(c0, r0);',
		'\treturn mat3x3f(',
		'\t\tvec3f(r0.x, r1.x, r2.x) * invDet,',
		'\t\tvec3f(r0.y, r1.y, r2.y) * invDet,',
		'\t\tvec3f(r0.z, r1.z, r2.z) * invDet,',
		'\t);',
		'}',
		'',
		'fn invertMatrix4(matrix: mat4x4f) -> mat4x4f {',
		'\tlet c0 = matrix[0];',
		'\tlet c1 = matrix[1];',
		'\tlet c2 = matrix[2];',
		'\tlet c3 = matrix[3];',
		'\tlet s0 = c0.x * c1.y - c1.x * c0.y;',
		'\tlet s1 = c0.x * c2.y - c2.x * c0.y;',
		'\tlet s2 = c0.x * c3.y - c3.x * c0.y;',
		'\tlet s3 = c1.x * c2.y - c2.x * c1.y;',
		'\tlet s4 = c1.x * c3.y - c3.x * c1.y;',
		'\tlet s5 = c2.x * c3.y - c3.x * c2.y;',
		'\tlet t5 = c2.z * c3.w - c3.z * c2.w;',
		'\tlet t4 = c1.z * c3.w - c3.z * c1.w;',
		'\tlet t3 = c1.z * c2.w - c2.z * c1.w;',
		'\tlet t2 = c0.z * c3.w - c3.z * c0.w;',
		'\tlet t1 = c0.z * c2.w - c2.z * c0.w;',
		'\tlet t0 = c0.z * c1.w - c1.z * c0.w;',
		'\tlet invDet = 1.0 / (s0 * t5 - s1 * t4 + s2 * t3 + s3 * t2 - s4 * t1 + s5 * t0);',
		'\tlet r0 = vec4f(',
		'\t\tc1.y * t5 - c2.y * t4 + c3.y * t3,',
		'\t\t-c1.x * t5 + c2.x * t4 - c3.x * t3,',
		'\t\tc1.w * s5 - c2.w * s4 + c3.w * s3,',
		'\t\t-c1.z * s5 + c2.z * s4 - c3.z * s3,',
		'\t);',
		'\tlet r1 = vec4f(',
		'\t\t-c0.y * t5 + c2.y * t2 - c3.y * t1,',
		'\t\tc0.x * t5 - c2.x * t2 + c3.x * t1,',
		'\t\t-c0.w * s5 + c2.w * s2 - c3.w * s1,',
		'\t\tc0.z * s5 - c2.z * s2 + c3.z * s1,',
		'\t);',
		'\tlet r2 = vec4f(',
		'\t\tc0.y * t4 - c1.y * t2 + c3.y * t0,',
		'\t\t-c0.x * t4 + c1.x * t2 - c3.x * t0,',
		'\t\tc0.w * s4 - c1.w * s2 + c3.w * s0,',
		'\t\t-c0.z * s4 + c1.z * s2 - c3.z * s0,',
		'\t);',
		'\tlet r3 = vec4f(',
		'\t\t-c0.y * t3 + c1.y * t1 - c2.y * t0,',
		'\t\tc0.x * t3 - c1.x * t1 + c2.x * t0,',
		'\t\t-c0.w * s3 + c1.w * s1 - c2.w * s0,',
		'\t\tc0.z * s3 - c1.z * s1 + c2.z * s0,',
		'\t);',
		'\treturn mat4x4f(',
		'\t\tvec4f(r0.x, r1.x, r2.x, r3.x) * invDet,',
		'\t\tvec4f(r0.y, r1.y, r2.y, r3.y) * invDet,',
		'\t\tvec4f(r0.z, r1.z, r2.z, r3.z) * invDet,',
		'\t\tvec4f(r0.w, r1.w, r2.w, r3.w) * invDet,',
		'\t);',
		'}',
		'',
		'fn solveMatrix3(matrix: mat3x3f, vector: vec3f) -> vec3f {',
		'\tvar r0 = vec4f(matrix[0].x, matrix[1].x, matrix[2].x, vector.x);',
		'\tvar r1 = vec4f(matrix[0].y, matrix[1].y, matrix[2].y, vector.y);',
		'\tvar r2 = vec4f(matrix[0].z, matrix[1].z, matrix[2].z, vector.z);',
		'\tif (abs(r1.x) > abs(r0.x)) {',
		'\t\tlet swap = r0;',
		'\t\tr0 = r1;',
		'\t\tr1 = swap;',
		'\t}',
		'\tif (abs(r2.x) > abs(r0.x)) {',
		'\t\tlet swap = r0;',
		'\t\tr0 = r2;',
		'\t\tr2 = swap;',
		'\t}',
		'\tr1 = r1 - (r1.x / r0.x) * r0;',
		'\tr2 = r2 - (r2.x / r0.x) * r0;',
		'\tif (abs(r2.y) > abs(r1.y)) {',
		'\t\tlet swap = r1;',
		'\t\tr1 = r2;',
		'\t\tr2 = swap;',
		'\t}',
		'\tr2 = r2 - (r2.y / r1.y) * r1;',
		'\tlet z = r2.w / r2.z;',
		'\tlet y = (r1.w - r1.z * z) / r1.y;',
		'\tlet x = (r0.w - r0.y * y - r0.z * z) / r0.x;',
		'\treturn vec3f(x, y, z);',
		'}',
		'',
		'fn factorCholesky3(matrix: mat3x3f) -> mat3x3f {',
		'\tlet nan = bitcast<f32>(0x7fc00000u | (bitcast<u32>(matrix[0].x) & 0u));',
		'\tlet a00 = matrix[0].x;',
		'\tif (!(a00 > 0.0)) {',
		'\t\treturn mat3x3f(vec3f(nan, 0.0, 0.0), vec3f(0.0, nan, 0.0), vec3f(0.0, 0.0, nan));',
		'\t}',
		'\tlet l00 = sqrt(a00);',
		'\tlet l10 = matrix[0].y / l00;',
		'\tlet l20 = matrix[0].z / l00;',
		'\tlet d11 = matrix[1].y - l10 * l10;',
		'\tif (!(d11 > 0.0)) {',
		'\t\treturn mat3x3f(vec3f(nan, 0.0, 0.0), vec3f(0.0, nan, 0.0), vec3f(0.0, 0.0, nan));',
		'\t}',
		'\tlet l11 = sqrt(d11);',
		'\tlet l21 = (matrix[1].z - l20 * l10) / l11;',
		'\tlet d22 = matrix[2].z - l20 * l20 - l21 * l21;',
		'\tif (!(d22 > 0.0)) {',
		'\t\treturn mat3x3f(vec3f(nan, 0.0, 0.0), vec3f(0.0, nan, 0.0), vec3f(0.0, 0.0, nan));',
		'\t}',
		'\tlet l22 = sqrt(d22);',
		'\treturn mat3x3f(vec3f(l00, l10, l20), vec3f(0.0, l11, l21), vec3f(0.0, 0.0, l22));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of 2D (`16` bits per axis) and 3D (`10` bits per axis) Morton Z-order curve bit-interleaving helpers.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls (pure integer bit operations), and provides
 * `encodeMorton2`, `decodeMorton2`, `encodeMorton3`, and `decodeMorton3`, together with
 * `spreadMorton2`, `compactMorton2`, `spreadMorton3`, and `compactMorton3`. Domain boundaries:
 * `encodeMorton2` masks each `point` component to `0..65535` and `decodeMorton2` inverts every
 * 32-bit `code`; `encodeMorton3` masks each `point` component to `0..1023` into a 30-bit code and
 * `decodeMorton3` reads the low 30 bits of `code`. `encodeWGSLMorton2`, `decodeWGSLMorton2`,
 * `encodeWGSLMorton3`, and `decodeWGSLMorton3` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_MORTON.name // 'morton'
 * ```
 */
export const WGSL_MORTON: WGSLFragment = Object.freeze({
	name: 'morton',
	source: [
		'fn spreadMorton2(value: u32) -> u32 {',
		'\tvar v = value & 0x0000ffffu;',
		'\tv = (v | (v << 8u)) & 0x00ff00ffu;',
		'\tv = (v | (v << 4u)) & 0x0f0f0f0fu;',
		'\tv = (v | (v << 2u)) & 0x33333333u;',
		'\tv = (v | (v << 1u)) & 0x55555555u;',
		'\treturn v;',
		'}',
		'',
		'fn compactMorton2(value: u32) -> u32 {',
		'\tvar v = value & 0x55555555u;',
		'\tv = (v | (v >> 1u)) & 0x33333333u;',
		'\tv = (v | (v >> 2u)) & 0x0f0f0f0fu;',
		'\tv = (v | (v >> 4u)) & 0x00ff00ffu;',
		'\tv = (v | (v >> 8u)) & 0x0000ffffu;',
		'\treturn v;',
		'}',
		'',
		'fn encodeMorton2(point: vec2u) -> u32 {',
		'\treturn spreadMorton2(point.x) | (spreadMorton2(point.y) << 1u);',
		'}',
		'',
		'fn decodeMorton2(code: u32) -> vec2u {',
		'\treturn vec2u(compactMorton2(code), compactMorton2(code >> 1u));',
		'}',
		'',
		'fn spreadMorton3(value: u32) -> u32 {',
		'\tvar v = value & 0x000003ffu;',
		'\tv = (v | (v << 16u)) & 0x030000ffu;',
		'\tv = (v | (v << 8u)) & 0x0300f00fu;',
		'\tv = (v | (v << 4u)) & 0x030c30c3u;',
		'\tv = (v | (v << 2u)) & 0x09249249u;',
		'\treturn v;',
		'}',
		'',
		'fn compactMorton3(value: u32) -> u32 {',
		'\tvar v = value & 0x09249249u;',
		'\tv = (v | (v >> 2u)) & 0x030c30c3u;',
		'\tv = (v | (v >> 4u)) & 0x0300f00fu;',
		'\tv = (v | (v >> 8u)) & 0x030000ffu;',
		'\tv = (v | (v >> 16u)) & 0x000003ffu;',
		'\treturn v;',
		'}',
		'',
		'fn encodeMorton3(point: vec3u) -> u32 {',
		'\treturn spreadMorton3(point.x) | (spreadMorton3(point.y) << 1u) | (spreadMorton3(point.z) << 2u);',
		'}',
		'',
		'fn decodeMorton3(code: u32) -> vec3u {',
		'\treturn vec3u(compactMorton3(code), compactMorton3(code >> 1u), compactMorton3(code >> 2u));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that widens and narrows scalar and packed-quad OCP FP8 `E4M3FN` and `E5M2` values in `u32` words.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls (pure integer bit operations), and provides
 * `widenE4M3`, `narrowE4M3`, `widenE4M3Quad`, `narrowE4M3Quad`, `widenE5M2`, `narrowE5M2`,
 * `widenE5M2Quad`, and `narrowE5M2Quad`. Domain boundaries: `widenE4M3` and `widenE5M2` mask `bits`
 * to `0..255`. `E4M3FN` spans subnormals `2^-9` to `7 * 2^-9` and normals up to `±448.0`, rounds
 * ties to even, flushes magnitudes `<= 2^-10` to signed zero, saturates magnitudes `>= 448.0`
 * (including `±Infinity`) to `0x7e`/`0xfe`, and encodes `NaN` as `0x7f`/`0xff` with no infinities.
 * `E5M2` spans subnormals `2^-16` to `3 * 2^-16` and normals up to `±57344.0`, rounds ties to even,
 * flushes magnitudes `<= 2^-17` to signed zero, overflows at `>= 61440.0` to `±Infinity`
 * (`0x7c`/`0xfc`), and quiets `NaN` to `0x7e`/`0xfe` while preserving the 2-bit payload.
 * `widenWGSLE4M3`, `narrowWGSLE4M3`, `widenWGSLE5M2`, and `narrowWGSLE5M2` are its TypeScript
 * twins.
 *
 * @example
 * ```ts
 * WGSL_FP8.name // 'fp8'
 * ```
 */
export const WGSL_FP8: WGSLFragment = Object.freeze({
	name: 'fp8',
	source: [
		'fn widenE4M3(bits: u32) -> f32 {',
		'\tlet byte = bits & 0xffu;',
		'\tlet signBit = (byte & 0x80u) << 24u;',
		'\tlet exponent = (byte >> 3u) & 0x0fu;',
		'\tlet fraction = byte & 0x07u;',
		'\tif (exponent == 0x0fu && fraction == 0x07u) {',
		'\t\treturn bitcast<f32>(signBit | 0x7fc00000u | (bits & 0u));',
		'\t}',
		'\tif (exponent != 0u) {',
		'\t\treturn bitcast<f32>(signBit | ((exponent + 120u) << 23u) | (fraction << 20u));',
		'\t}',
		'\tif (fraction == 0u) {',
		'\t\treturn bitcast<f32>(signBit);',
		'\t}',
		'\tlet top = firstLeadingBit(fraction);',
		'\treturn bitcast<f32>(signBit | ((top + 118u) << 23u) | ((fraction << (23u - top)) & 0x7fffffu));',
		'}',
		'',
		'fn narrowE4M3(value: f32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet signBit = (bits >> 24u) & 0x80u;',
		'\tlet magnitude = bits & 0x7fffffffu;',
		'\tif (magnitude > 0x7f800000u) {',
		'\t\treturn signBit | 0x7fu;',
		'\t}',
		'\tif (magnitude >= 0x43e00000u) {',
		'\t\treturn signBit | 0x7eu;',
		'\t}',
		'\tif (magnitude >= 0x3c800000u) {',
		'\t\treturn signBit | ((magnitude + 0x7ffffu + ((magnitude >> 20u) & 1u) - 0x3c000000u) >> 20u);',
		'\t}',
		'\tif (magnitude <= 0x3a800000u) {',
		'\t\treturn signBit;',
		'\t}',
		'\tlet shift = 141u - (magnitude >> 23u);',
		'\tlet mantissa = (magnitude & 0x7fffffu) | 0x800000u;',
		'\tlet kept = mantissa >> shift;',
		'\tlet rest = mantissa & ((1u << shift) - 1u);',
		'\tlet midpoint = 1u << (shift - 1u);',
		'\tlet up = rest > midpoint || (rest == midpoint && (kept & 1u) == 1u);',
		'\treturn signBit | (kept + select(0u, 1u, up));',
		'}',
		'',
		'fn widenE4M3Quad(word: u32) -> vec4f {',
		'\treturn vec4f(',
		'\t\twidenE4M3(word & 0xffu),',
		'\t\twidenE4M3((word >> 8u) & 0xffu),',
		'\t\twidenE4M3((word >> 16u) & 0xffu),',
		'\t\twidenE4M3(word >> 24u),',
		'\t);',
		'}',
		'',
		'fn narrowE4M3Quad(values: vec4f) -> u32 {',
		'\treturn narrowE4M3(values.x) | (narrowE4M3(values.y) << 8u) | (narrowE4M3(values.z) << 16u) | (narrowE4M3(values.w) << 24u);',
		'}',
		'',
		'fn widenE5M2(bits: u32) -> f32 {',
		'\tlet byte = bits & 0xffu;',
		'\tlet signBit = (byte & 0x80u) << 24u;',
		'\tlet exponent = (byte >> 2u) & 0x1fu;',
		'\tlet fraction = byte & 0x03u;',
		'\tif (exponent == 0x1fu) {',
		'\t\treturn bitcast<f32>(signBit | 0x7f800000u | (fraction << 21u) | (bits & 0u));',
		'\t}',
		'\tif (exponent != 0u) {',
		'\t\treturn bitcast<f32>(signBit | ((exponent + 112u) << 23u) | (fraction << 21u));',
		'\t}',
		'\tif (fraction == 0u) {',
		'\t\treturn bitcast<f32>(signBit);',
		'\t}',
		'\tlet top = firstLeadingBit(fraction);',
		'\treturn bitcast<f32>(signBit | ((top + 111u) << 23u) | ((fraction << (23u - top)) & 0x7fffffu));',
		'}',
		'',
		'fn narrowE5M2(value: f32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tlet signBit = (bits >> 24u) & 0x80u;',
		'\tlet magnitude = bits & 0x7fffffffu;',
		'\tif (magnitude > 0x7f800000u) {',
		'\t\treturn signBit | 0x7eu | ((magnitude >> 21u) & 0x03u);',
		'\t}',
		'\tif (magnitude >= 0x47700000u) {',
		'\t\treturn signBit | 0x7cu;',
		'\t}',
		'\tif (magnitude >= 0x38800000u) {',
		'\t\treturn signBit | ((magnitude + 0xfffffu + ((magnitude >> 21u) & 1u) - 0x38000000u) >> 21u);',
		'\t}',
		'\tif (magnitude <= 0x37000000u) {',
		'\t\treturn signBit;',
		'\t}',
		'\tlet shift = 134u - (magnitude >> 23u);',
		'\tlet mantissa = (magnitude & 0x7fffffu) | 0x800000u;',
		'\tlet kept = mantissa >> shift;',
		'\tlet rest = mantissa & ((1u << shift) - 1u);',
		'\tlet midpoint = 1u << (shift - 1u);',
		'\tlet up = rest > midpoint || (rest == midpoint && (kept & 1u) == 1u);',
		'\treturn signBit | (kept + select(0u, 1u, up));',
		'}',
		'',
		'fn widenE5M2Quad(word: u32) -> vec4f {',
		'\treturn vec4f(',
		'\t\twidenE5M2(word & 0xffu),',
		'\t\twidenE5M2((word >> 8u) & 0xffu),',
		'\t\twidenE5M2((word >> 16u) & 0xffu),',
		'\t\twidenE5M2(word >> 24u),',
		'\t);',
		'}',
		'',
		'fn narrowE5M2Quad(values: vec4f) -> u32 {',
		'\treturn narrowE5M2(values.x) | (narrowE5M2(values.y) << 8u) | (narrowE5M2(values.z) << 16u) | (narrowE5M2(values.w) << 24u);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of low-discrepancy quasi-random sequence samplers on the half-open unit interval `[0, 1)`.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, and provides `sampleVanDerCorput`,
 * `sampleHalton`, `samplePlastic2`, `samplePlastic3`, and `sampleSobol2`. Uses `u32` fixed-point
 * arithmetic with top-24-bit truncation scaled by `2^-24` (`(bits >> 8u) * 5.960464477539063e-8`)
 * so every output stays strictly in `[0, 1)` up to `index = 0xffffffffu`, avoiding the `1.0`
 * rounding edge of `f32(u32) * 2^-32`. Domain boundaries: `sampleHalton` returns `0.0` for
 * `base < 2u`, delegates `base == 2u` to `sampleVanDerCorput`, and clamps larger bases to
 * `bitcast<f32>(0x3f7fffffu)` (`1 - 2^-24`). `sampleWGSLHalton`, `sampleWGSLPlastic2`, and
 * `sampleWGSLSobol2` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_QUASI.name // 'quasi'
 * ```
 */
export const WGSL_QUASI: WGSLFragment = Object.freeze({
	name: 'quasi',
	source: [
		'fn sampleVanDerCorput(index: u32) -> f32 {',
		'\treturn f32(reverseBits(index) >> 8u) * 5.960464477539063e-8;',
		'}',
		'',
		'fn sampleHalton(index: u32, base: u32) -> f32 {',
		'\tif (base < 2u) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (base == 2u) {',
		'\t\treturn sampleVanDerCorput(index);',
		'\t}',
		'\tlet invBase = 1.0 / f32(base);',
		'\tvar factor = invBase;',
		'\tvar sum = 0.0;',
		'\tvar rem = index;',
		'\twhile (rem > 0u) {',
		'\t\tlet digit = rem % base;',
		'\t\tsum = sum + f32(digit) * factor;',
		'\t\trem = rem / base;',
		'\t\tfactor = factor * invBase;',
		'\t}',
		'\treturn min(sum, bitcast<f32>(0x3f7fffffu));',
		'}',
		'',
		'fn samplePlastic2(index: u32) -> vec2f {',
		'\tlet x = (0x80000000u + index * 0xc13fa9a9u) >> 8u;',
		'\tlet y = (0x80000000u + index * 0x91e10da5u) >> 8u;',
		'\treturn vec2f(f32(x), f32(y)) * 5.960464477539063e-8;',
		'}',
		'',
		'fn samplePlastic3(index: u32) -> vec3f {',
		'\tlet x = (0x80000000u + index * 0xd1b54a33u) >> 8u;',
		'\tlet y = (0x80000000u + index * 0xabc98389u) >> 8u;',
		'\tlet z = (0x80000000u + index * 0x8cb92ba7u) >> 8u;',
		'\treturn vec3f(f32(x), f32(y), f32(z)) * 5.960464477539063e-8;',
		'}',
		'',
		'fn sampleSobol2(index: u32) -> vec2f {',
		'\tlet bits0 = reverseBits(index);',
		'\tvar bits1 = 0u;',
		'\tvar direction = 0x80000000u;',
		'\tvar rem = index;',
		'\twhile (rem != 0u) {',
		'\t\tif ((rem & 1u) != 0u) {',
		'\t\t\tbits1 = bits1 ^ direction;',
		'\t\t}',
		'\t\tdirection = direction ^ (direction >> 1u);',
		'\t\trem = rem >> 1u;',
		'\t}',
		'\treturn vec2f(f32(bits0 >> 8u), f32(bits1 >> 8u)) * 5.960464477539063e-8;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of overflow-safe neural activation and gradient helpers linking `WGSL_MATH` and `WGSL_SPECIAL`.
 *
 * @remarks
 * Declares `uses: [WGSL_MATH, WGSL_SPECIAL]`, executes `0` `fma()` calls, and provides
 * `computeSilu`, `computeSiluGradient`, `computeSwiglu`, `computeSwigluGradient`, `computeGelu`,
 * `computeGeluTanh`, and `computeSigmoidGradient`. Every derivative helper computes `1 - sigmoid`
 * directly as `select(1.0, decay, x >= 0.0) / (1.0 + decay)` to prevent catastrophic cancellation,
 * and `computeGelu` evaluates `0.5 * x * computeErfc(-x / sqrt(2))` to preserve accuracy in the
 * negative tail. Notice `computeSigmoidGradient(value, grad)` expects pre-activation `value`.
 * `computeWGSLSilu`, `computeWGSLSwiglu`, `computeWGSLGelu`, and `computeWGSLGeluTanh` are the
 * TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_ACTIVATION.name // 'activation'
 * ```
 */
export const WGSL_ACTIVATION: WGSLFragment = Object.freeze({
	name: 'activation',
	source: [
		'fn computeSilu(value: f32) -> f32 {',
		'\tif (value < -104.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (value >= 89.0) {',
		'\t\treturn value;',
		'\t}',
		'\treturn value * computeSigmoid(value);',
		'}',
		'',
		'fn computeSiluGradient(value: f32, grad: f32) -> f32 {',
		'\tif (value < -104.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (value >= 89.0) {',
		'\t\treturn grad;',
		'\t}',
		'\tlet decay = exp(-abs(value));',
		'\tlet inv = 1.0 / (1.0 + decay);',
		'\tlet prob = select(decay, 1.0, value >= 0.0) * inv;',
		'\tlet complement = select(1.0, decay, value >= 0.0) * inv;',
		'\treturn grad * (prob * (1.0 + value * complement));',
		'}',
		'',
		'fn computeSwiglu(gate: f32, value: f32) -> f32 {',
		'\treturn computeSilu(gate) * value;',
		'}',
		'',
		'fn computeSwigluGradient(gate: f32, value: f32, grad: f32) -> vec2f {',
		'\tif (gate < -104.0) {',
		'\t\treturn vec2f(0.0, 0.0);',
		'\t}',
		'\tif (gate >= 89.0) {',
		'\t\treturn vec2f(grad * value, grad * gate);',
		'\t}',
		'\tlet decay = exp(-abs(gate));',
		'\tlet inv = 1.0 / (1.0 + decay);',
		'\tlet prob = select(decay, 1.0, gate >= 0.0) * inv;',
		'\tlet complement = select(1.0, decay, gate >= 0.0) * inv;',
		'\tlet dGate = grad * value * (prob * (1.0 + gate * complement));',
		'\tlet dValue = grad * (gate * prob);',
		'\treturn vec2f(dGate, dValue);',
		'}',
		'',
		'fn computeGelu(value: f32) -> f32 {',
		'\tif (value <= -14.3) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tif (value >= 14.3) {',
		'\t\treturn value;',
		'\t}',
		'\treturn 0.5 * value * computeErfc(-value * 0.707106769);',
		'}',
		'',
		'fn computeGeluTanh(value: f32) -> f32 {',
		'\tif (value > 15.0) {',
		'\t\treturn value;',
		'\t}',
		'\tif (value < -15.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet inner = 1.5957691 * (value + 0.044715 * (value * value * value));',
		'\treturn value * computeSigmoid(inner);',
		'}',
		'',
		'fn computeSigmoidGradient(value: f32, grad: f32) -> f32 {',
		'\tif (abs(value) >= 89.0) {',
		'\t\treturn 0.0;',
		'\t}',
		'\tlet decay = exp(-abs(value));',
		'\tlet inv = 1.0 / (1.0 + decay);',
		'\treturn grad * (decay * inv * inv);',
		'}',
	].join('\n'),
	uses: Object.freeze([WGSL_MATH, WGSL_SPECIAL]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that tracks and composes linear (`AffineState`) and contractive semi-log (`DecayState`) 1D affine transitions.
 *
 * @remarks
 * Declares `struct AffineState { scale: f32, shift: f32 }`, `fn emptyAffineState() -> AffineState`,
 * `fn mergeAffineState(left: AffineState, right: AffineState) -> AffineState`, `struct DecayState {
 * decay: f32, shift: f32 }`, `fn emptyDecayState() -> DecayState`, and
 * `fn mergeDecayState(left: DecayState, right: DecayState) -> DecayState`. `mergeAffineState` composes
 * `left` first and then `right` as `x -> right.scale * (left.scale * x + left.shift) + right.shift`;
 * `mergeDecayState` composes contractive (`decay <= 0`) semi-log maps `x -> exp(decay) * x + shift`
 * as `(left.decay + right.decay, exp(right.decay) * left.shift + right.shift)` while guarding
 * `left.shift == 0.0` and extreme underflow `right.decay < -104.0` against `0 * Inf` `NaN`s.
 * `computeWGSLAffine` and `computeWGSLDecay` are the TypeScript twins. It takes neither
 * `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding and no uniform
 * member.
 *
 * @example
 * ```ts
 * WGSL_AFFINE.name // 'affine'
 * ```
 */
export const WGSL_AFFINE: WGSLFragment = Object.freeze({
	name: 'affine',
	source: [
		'struct AffineState {',
		'\tscale: f32,',
		'\tshift: f32,',
		'}',
		'',
		'struct DecayState {',
		'\tdecay: f32,',
		'\tshift: f32,',
		'}',
		'',
		'fn emptyAffineState() -> AffineState {',
		'\treturn AffineState(1.0, 0.0);',
		'}',
		'',
		'fn mergeAffineState(left: AffineState, right: AffineState) -> AffineState {',
		'\treturn AffineState(right.scale * left.scale, right.scale * left.shift + right.shift);',
		'}',
		'',
		'fn emptyDecayState() -> DecayState {',
		'\treturn DecayState(0.0, 0.0);',
		'}',
		'',
		'fn mergeDecayState(left: DecayState, right: DecayState) -> DecayState {',
		'\tlet decay = left.decay + right.decay;',
		'\tif (left.shift == 0.0 || (right.decay < -104.0 && (bitcast<u32>(left.shift) & 0x7fffffffu) <= 0x7f800000u)) {',
		'\t\treturn DecayState(decay, right.shift);',
		'\t}',
		'\treturn DecayState(decay, exp(right.decay) * left.shift + right.shift);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Lists the Amsel et al. (2025) cushioned (`0.024073274`) + safety (`1.01`) quintic Polar Express polynomial triples `[a, b, c]` for stages `0..5` and the asymptotic quintic Newton-Schulz triple `[1.875, -1.25, 0.375]` for stage `>= 6`.
 *
 * @remarks
 * Evaluates `p(X) = a X + b (X X^T) X + c (X X^T)^2 X` across singular values in `[1e-3, 1.009]`.
 * Measured IEEE single-precision scalar convergence residual `|x - 1|` over `[1e-3, 1.009]`:
 * `< 2.5e-7` at 7 stages and `< 1e-7` at 8 stages, and measured Frobenius orthogonality residual
 * `||Q Q^T - I||_F ~ 4e-7..7e-7` on random `4x4`, `8x8`, and `16x16` matrices at 7 stages.
 *
 * @example
 * ```ts
 * WGSL_POLAR_COEFFICIENTS.length // 7
 * ```
 */
export const WGSL_POLAR_COEFFICIENTS: ReadonlyArray<readonly [number, number, number]> =
	Object.freeze([
		Object.freeze([7.490_273_5, -20.906_569, 15.026_56] as const),
		Object.freeze([4.119_651, -3.478_331_6, 0.756_263_7] as const),
		Object.freeze([4.119_650_4, -3.478_330_9, 0.756_263_4] as const),
		Object.freeze([3.398_542_6, -2.641_006_7, 0.559_470_36] as const),
		Object.freeze([2.306_524_5, -1.650_993_9, 0.404_885_47] as const),
		Object.freeze([1.882_003_8, -1.246_157_4, 0.364_550_47] as const),
		Object.freeze([1.875, -1.25, 0.375] as const),
	] as const)

/**
 * Lists the square matrix side lengths supported by `createWGSLPolar`.
 *
 * @example
 * ```ts
 * WGSL_POLAR_SIZES.includes(16) // true
 * ```
 */
export const WGSL_POLAR_SIZES = Object.freeze([8, 16] as const)

/**
 * Holds the fragment of quintic Polar Express matrix orthogonalization helpers for `2x2`, `3x3`, and `4x4` column-major matrices.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, and provides `computePolarCoefficients`,
 * `orthogonalizeMatrix2`, `orthogonalizeMatrix3`, and `orthogonalizeMatrix4`. Every orthogonalizer
 * returns quiet `NaN` when any element is non-finite, returns zero or subnormal matrices
 * (`maxAbs < 1.17549435e-38`) unchanged, and otherwise prescales by the maximum element magnitude before Frobenius normalization and `stages`
 * quintic Polar Express iterations (`WGSL_POLAR_COEFFICIENTS`). `computeWGSLPolar` is its
 * TypeScript twin. Takes neither `Invocation` nor `Dispatch` and declares no workgroup storage.
 *
 * @example
 * ```ts
 * WGSL_POLAR.name // 'polar'
 * ```
 */
export const WGSL_POLAR: WGSLFragment = Object.freeze({
	name: 'polar',
	source: [
		'fn computePolarCoefficients(stage: u32) -> vec3f {',
		...WGSL_POLAR_COEFFICIENTS.slice(0, 6).flatMap(([a, b, c], index) => [
			`\tif (stage == ${index}u) {`,
			`\t\treturn vec3f(${a}, ${b}, ${c});`,
			'\t}',
		]),
		...(WGSL_POLAR_COEFFICIENTS[6]
			? [
					`\treturn vec3f(${WGSL_POLAR_COEFFICIENTS[6][0]}, ${WGSL_POLAR_COEFFICIENTS[6][1]}, ${WGSL_POLAR_COEFFICIENTS[6][2]});`,
				]
			: []),
		'}',
		'',
		...[2, 3, 4].flatMap((dim) => {
			const matType = `mat${dim}x${dim}f`
			const vecType = `vec${dim}f`
			const elems = Array.from({ length: dim }, (_, c) =>
				['x', 'y', 'z', 'w'].slice(0, dim).map((comp) => `matrix[${c}u].${comp}`),
			).flat()
			const nonFiniteCond = elems
				.map((el) => `(bitcast<u32>(${el}) & 0x7f800000u) == 0x7f800000u`)
				.join(' || ')
			const absMaxExpr = elems
				.map((el) => `abs(${el})`)
				.reduce((acc, item) => `max(${acc}, ${item})`)
			const dotSumExpr = Array.from({ length: dim }, (_, c) => `dot(cur[${c}u], cur[${c}u])`).join(
				' + ',
			)
			const nanVec = `${vecType}(${Array.from({ length: dim }, () => 'nanVal').join(', ')})`
			const nanMat = `${matType}(${Array.from({ length: dim }, () => nanVec).join(', ')})`
			return [
				'',
				[
					`fn orthogonalizeMatrix${dim}(matrix: ${matType}, stages: u32) -> ${matType} {`,
					`\tif (${nonFiniteCond}) {`,
					'\t\tlet nanVal = bitcast<f32>(0x7fc00000u | (stages & 0u));',
					`\t\treturn ${nanMat};`,
					'\t}',
					`\tlet maxAbs = ${absMaxExpr};`,
					'\tif (maxAbs < 1.17549435e-38) {',
					'\t\treturn matrix;',
					'\t}',
					'\tvar cur = matrix * (1.0 / maxAbs);',
					`\tlet frob = sqrt(${dotSumExpr});`,
					'\tcur = cur * (1.0 / frob);',
					'\tfor (var stage = 0u; stage < stages; stage += 1u) {',
					'\t\tlet coeff = computePolarCoefficients(stage);',
					'\t\tlet gram = cur * transpose(cur);',
					'\t\tlet gx = gram * cur;',
					'\t\tlet g2x = gram * gx;',
					'\t\tcur = (coeff.x * cur + coeff.y * gx) + coeff.z * g2x;',
					'\t}',
					'\treturn cur;',
					'}',
				].join('\n'),
			]
		}),
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment that unpacks integer weight and scale codes from GGML `Q4_K`, `Q6_K`, and `Q5_0`/`Q5_1` quantized blocks.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, takes neither `Invocation` nor `Dispatch`, and
 * declares no workgroup storage. Provides `unpackQ4KScale` (masking `part & 7u` so shifts never
 * exceed `30` bits), `unpackQ6KQuad` (masking byte inputs with `& 0xffu` and offsetting 6-bit codes
 * by `-32`), and `unpackQ5Code` (masking `lane & 31u` and `packed & 0xffu`). `unpackWGSLQ4KScale`,
 * `unpackWGSLQ6KQuad`, and `unpackWGSLQ5Code` are its TypeScript twins.
 *
 * @example
 * ```ts
 * WGSL_QUANTIZED.name // 'quantized'
 * ```
 */
export const WGSL_QUANTIZED: WGSLFragment = Object.freeze({
	name: 'quantized',
	source: [
		'fn unpackQ4KScale(words: vec3u, part: u32) -> vec2u {',
		'\tlet index = part & 7u;',
		'\tif (index < 4u) {',
		'\t\tlet shift = index * 8u;',
		'\t\treturn vec2u((words.x >> shift) & 63u, (words.y >> shift) & 63u);',
		'\t}',
		'\tlet shift = (index - 4u) * 8u;',
		'\tlet pair = (words.z >> shift) & 0xffu;',
		'\treturn vec2u(',
		'\t\t(pair & 0xfu) | (((words.x >> (shift + 6u)) & 3u) << 4u),',
		'\t\t(pair >> 4u) | (((words.y >> (shift + 6u)) & 3u) << 4u),',
		'\t);',
		'}',
		'',
		'fn unpackQ6KQuad(first: u32, second: u32, high: u32) -> vec4i {',
		'\tlet low0 = first & 0xffu;',
		'\tlet low1 = second & 0xffu;',
		'\tlet upper = high & 0xffu;',
		'\treturn vec4i(',
		'\t\ti32((low0 & 0xfu) | ((upper & 3u) << 4u)) - 32,',
		'\t\ti32((low1 & 0xfu) | (((upper >> 2u) & 3u) << 4u)) - 32,',
		'\t\ti32((low0 >> 4u) | (((upper >> 4u) & 3u) << 4u)) - 32,',
		'\t\ti32((low1 >> 4u) | (((upper >> 6u) & 3u) << 4u)) - 32,',
		'\t);',
		'}',
		'',
		'fn unpackQ5Code(packed: u32, high: u32, lane: u32) -> u32 {',
		'\tlet index = lane & 31u;',
		'\tlet byte = packed & 0xffu;',
		'\tlet nibble = select(byte >> 4u, byte & 0xfu, index < 16u);',
		'\tlet bit = ((high >> index) & 1u) << 4u;',
		'\treturn nibble | bit;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Holds the fragment of scalar inverse-root-mean-square scale and unit or root-mean-square (RMS) normalization backward helpers.
 *
 * @remarks
 * Declares `uses: []`, executes `0` `fma()` calls, takes neither `Invocation` nor `Dispatch`, and
 * declares no workgroup storage. Provides `computeNormalizationScale` (`inverseSqrt` directly;
 * `computeWGSLNormalizationScale` is its correctly rounded oracle agreeing within `2` ULP) and
 * `computeNormalizationGradient` (`scale * (gradient - value * projection)`). Under the
 * `projection` contract, RMS backward supplies `(scale * scale / count) * sum(gain * dy * x)`
 * whereas unit (L2) normalization backward supplies `sum(y * dy)` with `count = 1.0` passed to
 * `computeNormalizationScale`.
 *
 * @example
 * ```ts
 * WGSL_NORMALIZATION.name // 'normalization'
 * ```
 */
export const WGSL_NORMALIZATION: WGSLFragment = Object.freeze({
	name: 'normalization',
	source: [
		'fn computeNormalizationScale(square: f32, count: f32, epsilon: f32) -> f32 {',
		'\treturn inverseSqrt(square / count + epsilon);',
		'}',
		'',
		'fn computeNormalizationGradient(gradient: f32, value: f32, scale: f32, projection: f32) -> f32 {',
		'\treturn scale * (gradient - value * projection);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variants: Object.freeze([]),
})

/**
 * Maps each online monoid kind in `WGSL_MONOIDS` to its WGSL state layout metadata.
 *
 * @remarks
 * Centralizes fragment tags, state helper fragments, struct type identifiers, and constructor field
 * order for `createWGSLMonoidReduce`, `createWGSLMonoidScan`, and `renderWGSLMonoidShuffle`.
 *
 * @example
 * ```ts
 * WGSL_MONOID_LAYOUTS.affine.state // 'AffineState'
 * ```
 */
export const WGSL_MONOID_LAYOUTS: Readonly<Record<WGSLMonoid, WGSLMonoidLayout>> = Object.freeze({
	exp: Object.freeze({
		tag: 'Exp',
		fragment: WGSL_MATH,
		state: 'OnlineExp',
		fields: Object.freeze(['peak', 'mass'] as const),
	}),
	moments: Object.freeze({
		tag: 'Moments',
		fragment: WGSL_WELFORD,
		state: 'OnlineMoments',
		fields: Object.freeze(['count', 'mean', 'square'] as const),
	}),
	compensated: Object.freeze({
		tag: 'Compensated',
		fragment: WGSL_COMPENSATED,
		state: 'CompensatedSum',
		fields: Object.freeze(['sum', 'error'] as const),
	}),
	affine: Object.freeze({
		tag: 'Affine',
		fragment: WGSL_AFFINE,
		state: 'AffineState',
		fields: Object.freeze(['scale', 'shift'] as const),
	}),
	decay: Object.freeze({
		tag: 'Decay',
		fragment: WGSL_AFFINE,
		state: 'DecayState',
		fields: Object.freeze(['decay', 'shift'] as const),
	}),
})
