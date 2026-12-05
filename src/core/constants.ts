import type { WGSLFragment, WGSLScalar } from './types.js'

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
 * Lists the roles a rendered program section can hold, in the order a rendered program emits them.
 *
 * @remarks
 * `enable` marks the extension directives, `struct` the uniform `struct` declaration, `dispatch`
 * the `Dispatch` entry input struct, `invocation` the `Invocation` entry input struct, `bindings`
 * the `@group`/`@binding` lines, `fragment` one linked fragment's body, and `entry` the compute
 * entry point. A `WGSLSection` carries one of these roles so a compiler message maps back to the
 * section whose text produced it.
 *
 * @example
 * ```ts
 * WGSL_SECTION_ROLES.includes('fragment') // true
 * ```
 */
export const WGSL_SECTION_ROLES = Object.freeze([
	'enable',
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
})

/**
 * Holds the fragment that reads and writes the bytes and halves packed in a `u32` word.
 *
 * @remarks
 * It declares `fn signByte(value: u32) -> i32`, which sign-extends the low byte with an arithmetic
 * shift, the text of `@orkestrel/infer`'s `signByte`; `fn readWordByte(word: u32, lane: u32) -> u32`,
 * which returns byte `lane & 3u` of `word`, byte 0 the lowest; `fn readWordHalf(word: u32, lane: u32)
 * -> u32`, which returns half `lane & 1u`, half 0 the lower; `fn unpackSignedBytes(word: u32) ->
 * vec4i`, which sign-extends the 4 bytes, byte 0 in `x`; and `fn packSignedBytes(quad: vec4i) ->
 * u32`, which keeps the low byte of each lane, `x` in byte 0, so it inverts `unpackSignedBytes`. Every
 * body is integer bit operations, it takes neither `Invocation` nor `Dispatch`, declares no
 * workgroup storage, and reads no binding and no uniform member. `unpackWGSLBytes` and
 * `packWGSLBytes` are its TypeScript twins.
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
	].join('\n'),
	uses: Object.freeze([]),
})

/**
 * Holds the fragment that widens and narrows the bfloat16 bits in the low 16 bits of a `u32`.
 *
 * @remarks
 * It declares `fn widenBFloat(bits: u32) -> f32`, which places the low 16 bits of `bits` in the top
 * half of an `f32` word, so it is exact for every pattern; and `fn narrowBFloat(value: f32) -> u32`,
 * which rounds the `f32` to the nearest bfloat16, ties to even, in the low 16 bits. `-0.0` and both
 * infinities keep their patterns, a finite value past the largest bfloat16 rounds to an infinity,
 * and a NaN keeps its sign and its top 6 fraction bits under the quiet bit `0x0040u`. Both bodies
 * are integer bit operations on `bitcast` words, so no compiler can flush a subnormal. It takes
 * neither `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding and no
 * uniform member. `widenWGSLBFloat` and `narrowWGSLBFloat` are its TypeScript twins.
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
		'\treturn bitcast<f32>((bits & 0xffffu) << 16u);',
		'}',
		'',
		'fn narrowBFloat(value: f32) -> u32 {',
		'\tlet bits = bitcast<u32>(value);',
		'\tif ((bits & 0x7fffffffu) > 0x7f800000u) {',
		'\t\treturn (bits >> 16u) | 0x0040u;',
		'\t}',
		'\treturn (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
})

/**
 * Holds the fragment that narrows an `f32` to half-precision bits and classifies `f32` values by their bit patterns.
 *
 * @remarks
 * It declares `fn narrowHalf(value: f32) -> u32`, which rounds the `f32` to the nearest IEEE 754
 * half, ties to even, in the low 16 bits: `-0.0` keeps its sign, a value under the smallest half
 * subnormal rounds to a signed zero or a subnormal, a value from `65520.0` up rounds to an infinity,
 * and a NaN keeps its sign and its top 9 fraction bits under the quiet pattern `0x7e00u`, the inverse
 * of `widenHalf`. `fn clampHalf(value: f32) -> f32` clamps a finite value or an infinity to
 * `[-65504.0, 65504.0]`, the finite half range, by replacing the bits of a magnitude past `65504.0`,
 * and returns a NaN and every value inside the range unchanged, because WGSL `clamp`, `min`, and
 * `max` give an undefined result for NaN and may flush a subnormal. `fn isFiniteFloat(value: f32) ->
 * bool` and `fn isNaNFloat(value: f32) -> bool` test `(bitcast<u32>(value) & 0x7f800000u)` and the
 * fraction, never `value != value`. Every body is integer bit operations; it takes neither
 * `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding and no uniform
 * member. `narrowWGSLHalf` is the TypeScript twin of `narrowHalf`.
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
		'fn isFiniteFloat(value: f32) -> bool {',
		'\treturn (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;',
		'}',
		'',
		'fn isNaNFloat(value: f32) -> bool {',
		'\tlet bits = bitcast<u32>(value);',
		'\treturn (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x7fffffu) != 0u;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
})

/**
 * Holds the fragment of compensated `log1p`, sigmoid, softplus, and a streaming log-sum-exp state.
 *
 * @remarks
 * It declares `struct OnlineExp { peak: f32, mass: f32 }`, the largest value seen and the sum of
 * `exp(value - peak)` over every value seen, and these functions:
 *
 * - `fn computeLogOnePlus(value: f32) -> f32` returns `value` when `1.0 + value` rounds to `1.0`,
 *   and `log(sum) * (value / (sum - 1.0))` otherwise, the text of `@orkestrel/infer`'s
 *   `computeLogOnePlus`. The compensation needs the compiler to keep `sum - 1.0`, which a Dawn
 *   vector proves.
 * - `fn computeSigmoid(value: f32) -> f32` returns `1.0 / (1.0 + exp(-value))`.
 * - `fn computeSoftplus(value: f32) -> f32` returns `value` above `20.0` and
 *   `computeLogOnePlus(exp(value))` otherwise.
 * - `fn emptyOnlineExp() -> OnlineExp` returns the lowest finite `f32`,
 *   `-3.4028234663852886e38`, and a mass of `0.0`, never `-Infinity`, which a constant expression
 *   refuses.
 * - `fn pushOnlineExp(state: OnlineExp, value: f32) -> OnlineExp` folds one value in, rescaling the
 *   mass to the larger peak.
 * - `fn mergeOnlineExp(left: OnlineExp, right: OnlineExp) -> OnlineExp` returns the other state
 *   when either mass is at most `0.0`, and otherwise rescales both masses to the larger peak.
 *
 * It takes neither `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding
 * and no uniform member.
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
		'fn computeLogOnePlus(value: f32) -> f32 {',
		'\tlet sum = 1.0 + value;',
		'\tif (sum == 1.0) {',
		'\t\treturn value;',
		'\t}',
		'\treturn log(sum) * (value / (sum - 1.0));',
		'}',
		'',
		'fn computeSigmoid(value: f32) -> f32 {',
		'\treturn 1.0 / (1.0 + exp(-value));',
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
		'\tif (state.mass <= 0.0) {',
		'\t\treturn OnlineExp(value, 1.0);',
		'\t}',
		'\tlet peak = max(state.peak, value);',
		'\treturn OnlineExp(peak, state.mass * exp(state.peak - peak) + exp(value - peak));',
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
		'\treturn OnlineExp(peak, left.mass * exp(left.peak - peak) + right.mass * exp(right.peak - peak));',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
})

/**
 * Holds the fragment that votes a `bool` across the invocations of a 64-invocation workgroup.
 *
 * @remarks
 * It declares `var<workgroup> joinShared: array<u32, 64>`, 256 bytes, and
 * `fn joinAny(invocation: Invocation, value: bool) -> bool` and
 * `fn joinAll(invocation: Invocation, value: bool) -> bool`, which return to every invocation whether
 * any or every invocation passed `true`. Its `workgroup` is 64, so `createWGSLProgram` refuses an
 * entry of another size, and every invocation must call it from uniform control flow. Each function
 * ends with `workgroupUniformLoad(&joinShared[0])` and a trailing `workgroupBarrier()`, so the
 * compiler treats the result as uniform and `if (joinAll(invocation, live)) { return; }` may precede
 * a later barrier. The default body reduces `0u`/`1u` words with `|` or `&` in a tree of halving
 * strides. The `subgroups` variant stores each subgroup's `subgroupAny` or `subgroupAll` at its first
 * invocation's index and the identity elsewhere, `0u` for any and `1u` for all, and invocation 0
 * folds the 64 entries with four accumulators in strides of 4; it makes no subgroup size assumption
 * and its result is `exact`.
 *
 * @example
 * ```ts
 * WGSL_JOIN.workgroup // 64
 * ```
 */
export const WGSL_JOIN: WGSLFragment = Object.freeze({
	name: 'joinFlags',
	source: [
		'var<workgroup> joinShared: array<u32, 64>;',
		'',
		'fn joinAny(invocation: Invocation, value: bool) -> bool {',
		'\tlet local = invocation.local_invocation_index;',
		'\tjoinShared[local] = select(0u, 1u, value);',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 32u; stride > 0u; stride = stride >> 1u) {',
		'\t\tif (local < stride) {',
		'\t\t\tjoinShared[local] = joinShared[local] | joinShared[local + stride];',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tlet result = workgroupUniformLoad(&joinShared[0u]) != 0u;',
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
		'',
		'fn joinAll(invocation: Invocation, value: bool) -> bool {',
		'\tlet local = invocation.local_invocation_index;',
		'\tjoinShared[local] = select(0u, 1u, value);',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 32u; stride > 0u; stride = stride >> 1u) {',
		'\t\tif (local < stride) {',
		'\t\t\tjoinShared[local] = joinShared[local] & joinShared[local + stride];',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tlet result = workgroupUniformLoad(&joinShared[0u]) != 0u;',
		'\tworkgroupBarrier();',
		'\treturn result;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	variant: Object.freeze({
		extension: 'subgroups',
		source: [
			'var<workgroup> joinShared: array<u32, 64>;',
			'',
			'fn joinAny(invocation: Invocation, value: bool) -> bool {',
			'\tlet local = invocation.local_invocation_index;',
			'\tlet partial = subgroupAny(value);',
			'\tjoinShared[local] = select(0u, select(0u, 1u, partial), invocation.subgroup_invocation_id == 0u);',
			'\tworkgroupBarrier();',
			'\tif (local == 0u) {',
			'\t\tvar a0 = 0u;',
			'\t\tvar a1 = 0u;',
			'\t\tvar a2 = 0u;',
			'\t\tvar a3 = 0u;',
			'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
			'\t\t\ta0 = a0 | joinShared[i];',
			'\t\t\ta1 = a1 | joinShared[i + 1u];',
			'\t\t\ta2 = a2 | joinShared[i + 2u];',
			'\t\t\ta3 = a3 | joinShared[i + 3u];',
			'\t\t}',
			'\t\tjoinShared[0u] = (a0 | a1) | (a2 | a3);',
			'\t}',
			'\tworkgroupBarrier();',
			'\tlet result = workgroupUniformLoad(&joinShared[0u]) != 0u;',
			'\tworkgroupBarrier();',
			'\treturn result;',
			'}',
			'',
			'fn joinAll(invocation: Invocation, value: bool) -> bool {',
			'\tlet local = invocation.local_invocation_index;',
			'\tlet partial = subgroupAll(value);',
			'\tjoinShared[local] = select(1u, select(0u, 1u, partial), invocation.subgroup_invocation_id == 0u);',
			'\tworkgroupBarrier();',
			'\tif (local == 0u) {',
			'\t\tvar a0 = 1u;',
			'\t\tvar a1 = 1u;',
			'\t\tvar a2 = 1u;',
			'\t\tvar a3 = 1u;',
			'\t\tfor (var i = 0u; i < 64u; i += 4u) {',
			'\t\t\ta0 = a0 & joinShared[i];',
			'\t\t\ta1 = a1 & joinShared[i + 1u];',
			'\t\t\ta2 = a2 & joinShared[i + 2u];',
			'\t\t\ta3 = a3 & joinShared[i + 3u];',
			'\t\t}',
			'\t\tjoinShared[0u] = (a0 & a1) & (a2 & a3);',
			'\t}',
			'\tworkgroupBarrier();',
			'\tlet result = workgroupUniformLoad(&joinShared[0u]) != 0u;',
			'\tworkgroupBarrier();',
			'\treturn result;',
			'}',
		].join('\n'),
	}),
	workgroup: 64,
})

/**
 * Holds the fragment that sums one `f32` per invocation within each 32-invocation row of a 256-invocation workgroup.
 *
 * @remarks
 * It declares `var<workgroup> rowShared: array<f32, 256>`, 1024 bytes, and
 * `fn sumRow(invocation: Invocation, value: f32) -> f32`. Row `r` is the 32 invocations whose
 * `local_invocation_index` runs from `32 * r` to `32 * r + 31`, for `r` from 0 to 7: `row = local >>
 * 5u` and `lane = local & 31u`. Every invocation of row `r` receives the total of its row's 32
 * values. The addition order is fixed: in each pass, lane `i` below the stride adds lane
 * `i + stride` of its own row into its own entry, with strides `16u`, `8u`, `4u`, `2u`, then `1u`,
 * and every `workgroupBarrier()` sits outside the `lane < stride` branch. Its `workgroup` is 256, so
 * `createWGSLProgram` refuses an entry of another size, and every invocation must call it from
 * uniform control flow; a trailing `workgroupBarrier()` follows the final shared read. It has no
 * `subgroups` variant and makes no subgroup size assumption. It reads no binding and no uniform
 * member.
 *
 * @example
 * ```ts
 * WGSL_ROW.workgroup // 256
 * ```
 */
export const WGSL_ROW: WGSLFragment = Object.freeze({
	name: 'sumRows',
	source: [
		'var<workgroup> rowShared: array<f32, 256>;',
		'',
		'fn sumRow(invocation: Invocation, value: f32) -> f32 {',
		'\tlet local = invocation.local_invocation_index;',
		'\tlet row = local >> 5u;',
		'\tlet lane = local & 31u;',
		'\tlet base = row * 32u;',
		'\trowShared[local] = value;',
		'\tworkgroupBarrier();',
		'\tfor (var stride = 16u; stride > 0u; stride = stride >> 1u) {',
		'\t\tif (lane < stride) {',
		'\t\t\trowShared[local] = rowShared[local] + rowShared[local + stride];',
		'\t\t}',
		'\t\tworkgroupBarrier();',
		'\t}',
		'\tlet total = rowShared[base];',
		'\tworkgroupBarrier();',
		'\treturn total;',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
	workgroup: 256,
})

/**
 * Lists the combining operations supported by `createWGSLReduce`.
 *
 * @remarks
 * `and` and `or` operate bit-wise on `u32` and `i32` values and are refused for `f32`.
 * `WGSLReduceOperation` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_OPERATIONS.includes('sum') // true
 * ```
 */
export const WGSL_REDUCE_OPERATIONS = Object.freeze(['sum', 'max', 'min', 'and', 'or'] as const)

/**
 * Lists the sort directions supported by `createWGSLBitonic`.
 *
 * @remarks
 * `WGSLBitonicOrder` derives from this list.
 *
 * @example
 * ```ts
 * WGSL_BITONIC_ORDERS.includes('ascending') // true
 * ```
 */
export const WGSL_BITONIC_ORDERS = Object.freeze(['ascending', 'descending'] as const)

/**
 * Lists the workgroup invocation counts supported by Tier 2 fragment factories.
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
 * Maps each `createWGSLReduce` operation and element scalar to its finite WGSL identity literal.
 *
 * @remarks
 * `max` and `min` on `f32` use finite IEEE-754 extremes (`±3.4028234663852886e38`) per the WGSL
 * lane-masking convention.
 *
 * @example
 * ```ts
 * WGSL_REDUCE_IDENTITIES.sum.f32 // '0.0'
 * ```
 */
export const WGSL_REDUCE_IDENTITIES: Readonly<{
	readonly sum: Readonly<Record<WGSLScalar, string>>
	readonly max: Readonly<Record<WGSLScalar, string>>
	readonly min: Readonly<Record<WGSLScalar, string>>
	readonly and: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>
	readonly or: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>
}> = Object.freeze({
	sum: Object.freeze({ f32: '0.0', u32: '0u', i32: '0i' }),
	max: Object.freeze({
		f32: '-3.4028234663852886e38',
		u32: '0u',
		i32: 'bitcast<i32>(0x80000000u)',
	}),
	min: Object.freeze({ f32: '3.4028234663852886e38', u32: '0xffffffffu', i32: '2147483647i' }),
	and: Object.freeze({ u32: '0xffffffffu', i32: '-1i' }),
	or: Object.freeze({ u32: '0u', i32: '0i' }),
})

/**
 * Lists the WGSL keywords, predeclared scalar/bitcast names, and W3C WGSL §16.3 reserved words
 * refused as custom fragment names.
 *
 * @example
 * ```ts
 * WGSL_RESERVED_WORDS.includes('struct') // true
 * ```
 */
export const WGSL_RESERVED_WORDS: readonly string[] = Object.freeze([
	'NULL',
	'Self',
	'abstract',
	'active',
	'alias',
	'alignas',
	'alignof',
	'as',
	'asm',
	'asm_fragment',
	'async',
	'attribute',
	'auto',
	'await',
	'become',
	'bitcast',
	'bool',
	'break',
	'case',
	'cast',
	'catch',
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
	'crate',
	'debugger',
	'decltype',
	'default',
	'delete',
	'demote',
	'demote_to_helper',
	'diagnostic',
	'discard',
	'do',
	'dynamic_cast',
	'else',
	'enable',
	'enum',
	'explicit',
	'export',
	'extends',
	'extern',
	'external',
	'f16',
	'f32',
	'fallthrough',
	'false',
	'filter',
	'final',
	'finally',
	'fn',
	'for',
	'friend',
	'from',
	'fxgroup',
	'get',
	'goto',
	'groupshared',
	'highp',
	'i32',
	'if',
	'impl',
	'implements',
	'import',
	'inline',
	'instanceof',
	'interface',
	'layout',
	'let',
	'loop',
	'lowp',
	'macro',
	'macro_rules',
	'match',
	'mediump',
	'meta',
	'mod',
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
	'null',
	'nullptr',
	'of',
	'operator',
	'override',
	'package',
	'packoffset',
	'partition',
	'pass',
	'patch',
	'pixelfragment',
	'precise',
	'precision',
	'premerge',
	'priv',
	'protected',
	'pub',
	'public',
	'readonly',
	'ref',
	'regardless',
	'register',
	'reinterpret_cast',
	'require',
	'requires',
	'resource',
	'restrict',
	'return',
	'self',
	'set',
	'shared',
	'sizeof',
	'smooth',
	'snorm',
	'static',
	'static_assert',
	'static_cast',
	'std',
	'struct',
	'subroutine',
	'super',
	'switch',
	'target',
	'template',
	'this',
	'thread_local',
	'throw',
	'trait',
	'true',
	'try',
	'type',
	'typedef',
	'typeid',
	'typename',
	'typeof',
	'u32',
	'union',
	'unless',
	'unorm',
	'unsafe',
	'unsized',
	'use',
	'using',
	'var',
	'varying',
	'virtual',
	'volatile',
	'wgsl',
	'where',
	'while',
	'with',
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
		'\tlet delta = right.mean - left.mean;',
		'\tlet mean = left.mean + delta * (right.count / count);',
		'\tlet square = left.square + right.square + delta * delta * (left.count * right.count / count);',
		'\treturn OnlineMoments(count, mean, square);',
		'}',
	].join('\n'),
	uses: Object.freeze([]),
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
})

/**
 * Holds the fragment that indexes a shared-memory tile with a padded stride of `side + 1u`.
 *
 * @remarks
 * It declares `fn computeTileIndex(row: u32, column: u32, side: u32) -> u32`, returning
 * `row * (side + 1u) + column` to avoid bank conflicts during column reads. It takes neither
 * `Invocation` nor `Dispatch`, declares no workgroup storage, and reads no binding and no uniform
 * member.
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
	].join('\n'),
	uses: Object.freeze([]),
})
