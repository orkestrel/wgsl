import type { WGSLProgram } from '@src/core'
import {
	collectWGSLSections,
	createWGSLArgReduce,
	createWGSLBroadcast,
	createWGSLButterfly,
	createWGSLCompact,
	createWGSLFourier,
	createWGSLFragment,
	createWGSLHadamard,
	createWGSLHistogram,
	createWGSLMonoidReduce,
	createWGSLMonoidScan,
	createWGSLPairSort,
	createWGSLPartition,
	createWGSLPermute,
	createWGSLPolar,
	createWGSLProgram,
	createWGSLReduce,
	createWGSLRadixRank,
	createWGSLScan,
	createWGSLSegmentedReduce,
	createWGSLSegmentedScan,
	createWGSLSession,
	createWGSLSort,
	createWGSLStruct,
	createWGSLTranspose,
	isWGSLError,
	WGSL_HALF,
	WGSL_JOIN,
	WGSL_PEAK,
	WGSL_PLACE,
	WGSL_SUM,
	WGSL_USAGE,
	WGSLSession,
} from '@src/core'
import { createRecorder, requireValue, waitForCondition, waitForDelay } from '@orkestrel/test'
import { describe, expect, it } from 'vitest'
import {
	createWGSLSetlike,
	wrapDeferredShaderDevice,
	WGSL_ADD_PROGRAM,
	WGSL_BARRIER_PROGRAM,
	WGSL_BFLOAT_PROGRAM,
	WGSL_BROKEN_MARKER,
	WGSL_BROKEN_PROGRAM,
	WGSL_BYTES_PROGRAM,
	WGSL_COMPOSED_PROGRAM,
	WGSL_COPY_PROGRAM,
	WGSL_COUNT_SHAPE,
	WGSL_DIAMOND_PROGRAM,
	WGSL_DIVERGENT_PROGRAM,
	WGSL_EMPTY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_FLOAT_PROGRAM,
	WGSL_GATED_PROGRAM,
	WGSL_HALF_PROGRAM,
	WGSL_JOIN_PROGRAM,
	WGSL_MATH_PROGRAM,
	WGSL_MEGA_PROGRAM,
	WGSL_ONLINE_PROGRAM,
	WGSL_PAIR_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_POINTER_PROGRAM,
	WGSL_ROW_PROGRAM,
	WGSL_SLICE_PROGRAM,
	WGSL_SPLIT_PROGRAM,
	WGSL_STORAGE_USAGE,
	WGSL_SUM_PROGRAM,
	WGSL_WIDE_PROGRAM,
	WGSLCounter,
} from '../../setup.js'

const MARKED_FRAGMENT = createWGSLFragment({
	name: 'marked',
	source: ['fn marked(value: u32) -> u32 {', '\treturn value + 1u;', '}'].join('\n'),
})
const MARKED_PROGRAM = createWGSLProgram({
	name: 'marking',
	entry: {
		name: 'main',
		size: [1, 1, 1],
		source: ['\tlet value = marked(shape.count);', '\tdestination[0] = value;'].join('\n'),
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
	uses: [MARKED_FRAGMENT],
})
const MARKED_SECTIONS = collectWGSLSections(MARKED_PROGRAM, {
	extensions: { f16: false, subgroups: false },
})
const MARKED_FRAGMENT_LINE = requireValue(
	MARKED_SECTIONS.find((section) => section.role === 'fragment'),
).line
const MARKED_ENTRY_LINE = requireValue(
	MARKED_SECTIONS.find((section) => section.role === 'entry'),
).line
const MARKED_LAST_LINE = requireValue(MARKED_SECTIONS.at(-1)).end
const BROKEN_MESSAGE = Object.freeze({
	type: 'error',
	lineNum: 17,
	linePos: 6,
	length: 3,
	offset: 0,
	message: "cannot initialize let of type 'u32' with value of type 'abstract-float'",
} as const)

const WORKGROUP_SLOTS = Object.freeze({
	destination: { access: 'read_write', element: 'u32' },
} as const)
const WORKGROUP_ENTRY = Object.freeze({
	name: 'main',
	size: [1, 1, 1],
	source: '',
} as const)
const WORKGROUP_PASS_CASES: ReadonlyArray<{
	readonly label: string
	readonly features: readonly string[]
	readonly limit: number
	readonly source: string
}> = Object.freeze([
	{
		label: '4096 f32 elements (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<f32, 4096>;',
	},
	{
		label: '8192 f16 elements (16384 bytes)',
		features: ['shader-f16'],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<f16, 8192>;',
	},
	{
		label: '2048 vec2f elements (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<vec2<f32>, 2048>;',
	},
	{
		label: '1024 vec3f elements with 16-byte array stride (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<vec3<f32>, 1024>;',
	},
	{
		label: '2048 vec3h elements with 8-byte array stride (16384 bytes)',
		features: ['shader-f16'],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<vec3<f16>, 2048>;',
	},
	{
		label: '1024 vec4f elements (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<vec4f, 1024>;',
	},
	{
		label: '4096 atomic<u32> elements (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<atomic<u32>, 4096>;',
	},
	{
		label: '341 mat3x3f elements (16368 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<mat3x3f, 341>;',
	},
	{
		label: 'nested array<array<vec3f, 4>, 256> (16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> sharedBuf: array<array<vec3f, 4>, 256>;',
	},
	{
		label: '512 aligned struct elements (16384 bytes)',
		features: ['shader-f16'],
		limit: 16_384,
		source: [
			'struct Cell { head: f16, vec: vec3f, tail: f32, }',
			'var<workgroup> sharedBuf: array<Cell, 512>;',
		].join('\n'),
	},
	{
		label: 'f32 scalar plus 4092 f32 array (16 + 16368 = 16384 bytes)',
		features: [],
		limit: 16_384,
		source: 'var<workgroup> flag: f32;\nvar<workgroup> sharedBuf: array<f32, 4092>;',
	},
	{
		label: 'commented-out huge arrays inside // and nested /* /* */ */',
		features: [],
		limit: 16_384,
		source: [
			'// var<workgroup> ignoredLine: array<f32, 10000>;',
			'/* outer /* var<workgroup> ignoredInner: array<vec4f, 5000>; */ var<workgroup> ignoredOuter: array<f32, 10000>; */',
			'/* // */ var<workgroup> liveA: array<f32, 64>;',
			'// /* unclosed block inside line comment',
			'var<workgroup> liveB: array<f32, 64>;',
		].join('\n'),
	},
	{
		label: '1536 vec4f elements (24576 bytes) under a 32768-byte limit',
		features: [],
		limit: 32_768,
		source: 'var<workgroup> sharedBuf: array<vec4f, 1536>;',
	},
	{
		label: 'conservatively skipped non-numeric or unknown types',
		features: [],
		limit: 16_384,
		source: [
			'fn dynamicLen() -> u32 { return 100000u; }',
			'var<workgroup> unknownLen: array<f32, dynamicLen()>;',
			'var<workgroup> unknownType: MissingStruct;',
		].join('\n'),
	},
])

const WORKGROUP_REJECT_CASES: ReadonlyArray<{
	readonly label: string
	readonly features: readonly string[]
	readonly limit: number
	readonly bytes: number
	readonly source: string
}> = Object.freeze([
	{
		label: '4097 f32 elements (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<f32, 4097>;',
	},
	{
		label: '8193 f16 elements (16400 > 16384)',
		features: ['shader-f16'],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<f16, 8193>;',
	},
	{
		label: '2049 vec2f elements (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<vec2f, 2049>;',
	},
	{
		label: '1025 vec3f elements with 16-byte stride (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<vec3<f32>, 1025>;',
	},
	{
		label: '2049 vec3h elements with 8-byte stride (16400 > 16384)',
		features: ['shader-f16'],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<vec3h, 2049>;',
	},
	{
		label: '1025 vec4f elements (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<vec4<f32>, 1025>;',
	},
	{
		label: '4097 atomic<u32> elements (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> sharedBuf: array<atomic<u32>, 4097>;',
	},
	{
		label: '342 mat3x3f elements (16416 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_416,
		source: 'var<workgroup> sharedBuf: array<mat3x3f, 342>;',
	},
	{
		label: 'nested array<array<vec3f, 4>, 257> (16448 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_448,
		source: 'var<workgroup> sharedBuf: array<array<vec3f, 4>, 257>;',
	},
	{
		label: '513 aligned struct elements with trailing padding (16416 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_416,
		source: [
			'struct TailPad { vec: vec4f, tail: f32, }',
			'var<workgroup> sharedBuf: array<TailPad, 513>;',
		].join('\n'),
	},
	{
		label: 'f32 scalar plus 4093 f32 array (16 + 16384 = 16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: 'var<workgroup> flag: f32;\nvar<workgroup> sharedBuf: array<f32, 4093>;',
	},
	{
		label: 'module-scope const arithmetic array length (16400 > 16384)',
		features: [],
		limit: 16_384,
		bytes: 16_400,
		source: ['const BASE: u32 = 1024u;', 'var<workgroup> sharedBuf: array<vec4f, BASE + 1u>;'].join(
			'\n',
		),
	},
	{
		label: '2049 vec4f elements (32784 > 32768)',
		features: [],
		limit: 32_768,
		bytes: 32_784,
		source: 'var<workgroup> sharedBuf: array<vec4f, 2049>;',
	},
])

const TRANSITIVE_LEAF = createWGSLFragment({
	name: 'transitiveLeaf',
	source: 'var<workgroup> leafTile: array<f32, 2048>;',
})
const TRANSITIVE_MID = createWGSLFragment({
	name: 'transitiveMid',
	source: 'var<workgroup> midTile: array<f32, 2048>;',
	uses: [TRANSITIVE_LEAF],
})
const VARIANT_BUDGET_FRAGMENT = createWGSLFragment({
	name: 'variantBudget',
	source: 'var<workgroup> variantTile: array<f32, 5000>;',
	variants: [
		{
			extensions: ['f16'],
			source: 'var<workgroup> variantTile: array<f16, 5000>;',
		},
	],
})
const EXISTING_WORKGROUP_FRAGMENTS = Object.freeze([
	WGSL_PLACE,
	WGSL_SUM,
	WGSL_PEAK,
	WGSL_JOIN,
	createWGSLReduce({ workgroup: 256, operation: 'sum', element: 'f32' }),
	createWGSLArgReduce({ workgroup: 256, operation: 'max', element: 'f32' }),
	createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true }),
	createWGSLBroadcast({ workgroup: 256, element: 'f32' }),
	createWGSLSort({ workgroup: 256, order: 'ascending', element: 'u32' }),
	createWGSLPairSort({ workgroup: 256, order: 'descending', element: 'f32' }),
	createWGSLMonoidReduce({ workgroup: 256, monoid: 'exp' }),
	createWGSLMonoidScan({ workgroup: 256, monoid: 'exp' }),
	createWGSLHadamard({ workgroup: 256 }),
	createWGSLTranspose({ tile: 32, element: 'f32' }),
	createWGSLCompact({ workgroup: 256 }),
	createWGSLPartition({ workgroup: 256 }),
	createWGSLHistogram({ workgroup: 64, bins: 256 }),
	createWGSLSegmentedScan({ workgroup: 256, element: 'f32', exclusive: true }),
	createWGSLSegmentedReduce({ workgroup: 256, operation: 'sum', element: 'f32' }),
	createWGSLRadixRank({ workgroup: 256 }),
	createWGSLPermute({ workgroup: 256, element: 'f32' }),
	createWGSLFourier({ workgroup: 256 }),
	createWGSLPolar({ tile: 16 }),
	createWGSLButterfly({ workgroup: 256, operation: 'sum', element: 'f32' }),
] as const)
const EXISTING_SETUP_PROGRAMS: readonly WGSLProgram[] = Object.freeze([
	WGSL_COPY_PROGRAM,
	WGSL_FILL_PROGRAM,
	WGSL_PAIR_PROGRAM,
	WGSL_ADD_PROGRAM,
	WGSL_EMPTY_PROGRAM,
	WGSL_PLACE_PROGRAM,
	WGSL_SUM_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_HALF_PROGRAM,
	WGSL_DIAMOND_PROGRAM,
	WGSL_COMPOSED_PROGRAM,
	WGSL_BARRIER_PROGRAM,
	WGSL_DIVERGENT_PROGRAM,
	WGSL_POINTER_PROGRAM,
	WGSL_SLICE_PROGRAM,
	WGSL_BYTES_PROGRAM,
	WGSL_BFLOAT_PROGRAM,
	WGSL_FLOAT_PROGRAM,
	WGSL_MATH_PROGRAM,
	WGSL_ONLINE_PROGRAM,
	WGSL_JOIN_PROGRAM,
	WGSL_ROW_PROGRAM,
	WGSL_SPLIT_PROGRAM,
	WGSL_GATED_PROGRAM,
	WGSL_MEGA_PROGRAM,
	WGSL_WIDE_PROGRAM,
] as const)

describe('WGSLSession', () => {
	it('creates its uniform buffer and uniform layout and borrows the device', () => {
		const counter = new WGSLCounter()
		const session = new WGSLSession(counter.device, { uniform: { size: 1024 } })
		const [uniform] = counter.buffers
		expect(session.device).toBe(counter.device)
		expect(session.status).toBe('open')
		expect(requireValue(uniform).size).toBe(1024)
		expect(requireValue(uniform).usage).toBe(WGSL_USAGE.uniform | WGSL_USAGE.destination)
		expect(counter.count('createBindGroupLayout')).toBe(1)
	})

	it('activates an extension the device reports unless the option switches it off', () => {
		const features = ['shader-f16', 'subgroups']
		expect(new WGSLSession(new WGSLCounter({ features }).device).extensions).toStrictEqual({
			f16: true,
			subgroups: true,
		})
		expect(
			new WGSLSession(new WGSLCounter({ features }).device, { extensions: { f16: false } })
				.extensions,
		).toStrictEqual({
			f16: false,
			subgroups: true,
		})
		expect(
			new WGSLSession(new WGSLCounter().device, { extensions: { subgroups: true } }).extensions,
		).toStrictEqual({
			f16: false,
			subgroups: false,
		})
	})

	it.for([
		{ label: 'a non-record options value', raw: 'bad' },
		{ label: 'a non-record extensions group', raw: { extensions: 'bad' } },
		{ label: 'a non-record uniform group', raw: { uniform: 128 } },
		{ label: 'an unknown top-level key', raw: { extra: true } },
		{ label: 'an unknown extensions key', raw: { extensions: { atomic: true } } },
		{ label: 'an unknown uniform key', raw: { uniform: { align: 256 } } },
		{ label: 'a non-boolean extension flag', raw: { extensions: { f16: 1 } } },
		{ label: 'a null uniform size', raw: { uniform: { size: null } } },
	])('refuses $label with ARGUMENT and a cause error', ({ raw }) => {
		const counter = new WGSLCounter()
		expect(() => Reflect.construct(WGSLSession, [counter.device, raw])).toThrow(
			expect.objectContaining({
				name: 'WGSLError',
				code: 'ARGUMENT',
				cause: expect.any(Error),
			}),
		)
		expect(counter.count('createBuffer')).toBe(0)
	})

	it.for([0, -4, 6, 3.5, Number.NaN])(
		'refuses an invalid uniform size %s with ARGUMENT',
		(size) => {
			const counter = new WGSLCounter()
			expect(() => createWGSLSession(counter.device, { uniform: { size } })).toThrow(
				expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT', context: { size } }),
			)
			expect(counter.count('createBuffer')).toBe(0)
		},
	)

	it('`prepare` returns one pipeline for identical text and compiles it once, concurrent or warm', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const [first, second] = await Promise.all([
			session.prepare(WGSL_FILL_PROGRAM),
			session.prepare(WGSL_FILL_PROGRAM),
		])
		const warm = await session.prepare(WGSL_FILL_PROGRAM)
		expect(requireValue(second).pipeline).toBe(requireValue(first).pipeline)
		expect(warm.pipeline).toBe(requireValue(first).pipeline)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(1)
		const other = await session.prepare(WGSL_COPY_PROGRAM)
		expect(other.pipeline).not.toBe(warm.pipeline)
		expect(counter.count('createShaderModule')).toBe(2)
	})

	it('`prepare` evicts a pending pipeline whose creation fails other than COMPILE, reusing the cached module on retry', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		counter.refuse('The pipeline layout does not match.')
		await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({
			code: 'VALIDATION',
			context: { name: 'fill' },
		})
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		expect(statement.program).toBe(WGSL_FILL_PROGRAM)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(2)
		expect(session.status).toBe('open')
	})

	it('`prepare` rejects a module the device refuses with VALIDATION and evicts it', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { error: 'Invalid ShaderModule.' })
		const session = createWGSLSession(counter.device)
		await expect(session.prepare(WGSL_BROKEN_PROGRAM)).rejects.toMatchObject({
			code: 'VALIDATION',
			context: { name: 'broken', message: 'Invalid ShaderModule.' },
		})
		await expect(session.prepare(WGSL_BROKEN_PROGRAM)).rejects.toMatchObject({ code: 'VALIDATION' })
		expect(counter.count('createShaderModule')).toBe(2)
		expect(counter.count('createComputePipelineAsync')).toBe(0)
	})

	it('`prepare` caches a COMPILE rejection carrying its line and column and stays open', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { messages: [BROKEN_MESSAGE] })
		const session = createWGSLSession(counter.device)
		const first = await session.prepare(WGSL_BROKEN_PROGRAM).then(
			() => undefined,
			(error: unknown) => error,
		)
		const second = await session.prepare(WGSL_BROKEN_PROGRAM).then(
			() => undefined,
			(error: unknown) => error,
		)
		expect(first).toMatchObject({
			code: 'COMPILE',
			context: { name: 'broken', line: 17, column: 6, message: BROKEN_MESSAGE.message },
		})
		expect(second).toBe(first)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(session.status).toBe('open')
		await expect(session.prepare(WGSL_FILL_PROGRAM)).resolves.toHaveProperty('pipeline')
	})

	it('renders the marked program with its fragment at line 17 and its entry at line 21', () => {
		expect(
			MARKED_SECTIONS.map((section) => [section.role, section.line, section.end]),
		).toStrictEqual([
			['struct', 1, 3],
			['dispatch', 5, 8],
			['invocation', 10, 12],
			['bindings', 14, 15],
			['fragment', 17, 19],
			['entry', 21, 25],
		])
	})

	it.for([
		{
			label: 'a fragment line',
			line: MARKED_FRAGMENT_LINE + 1,
			located: { role: 'fragment', local: 2, fragment: 'marked' },
		},
		{
			label: 'a fragment first line',
			line: MARKED_FRAGMENT_LINE,
			located: { role: 'fragment', local: 1, fragment: 'marked' },
		},
		{ label: 'an entry line', line: MARKED_ENTRY_LINE + 2, located: { role: 'entry', local: 3 } },
		{ label: 'the last line', line: MARKED_LAST_LINE, located: { role: 'entry', local: 5 } },
		{ label: 'a struct line', line: 1, located: { role: 'struct', local: 1 } },
		{ label: 'a bindings line', line: 15, located: { role: 'bindings', local: 2 } },
		{ label: 'line 0', line: 0, located: {} },
		{ label: 'a blank separator line', line: MARKED_FRAGMENT_LINE - 1, located: {} },
		{ label: 'a line past the text', line: MARKED_LAST_LINE + 1, located: {} },
	])(
		'`prepare` attributes a COMPILE error on $label to its section, keeping the name, line, column, and message',
		async ({ line, located }) => {
			const counter = new WGSLCounter()
			counter.shader('fn marked(', {
				messages: [
					{ type: 'error', lineNum: line, linePos: 4, length: 1, offset: 0, message: 'refused' },
				],
			})
			const session = createWGSLSession(counter.device)
			const error = await session.prepare(MARKED_PROGRAM).then(
				() => undefined,
				(caught: unknown) => caught,
			)
			expect(error).toMatchObject({ name: 'WGSLError', code: 'COMPILE' })
			expect(isWGSLError(error) ? error.context : undefined).toStrictEqual({
				name: 'marking',
				line,
				column: 4,
				message: 'refused',
				...located,
			})
			const within = `line ${line}, column 4 in the fragment`
			expect(isWGSLError(error) && error.message.includes(within)).toBe(
				Object.hasOwn(located, 'fragment'),
			)
			expect(session.status).toBe('open')
		},
	)

	it('`prepare` attributes a device error to its own module when two prepares run concurrently', async () => {
		const counter = new WGSLCounter()
		counter.shader(WGSL_BROKEN_MARKER, { error: 'Invalid ShaderModule.' })
		const session = createWGSLSession(counter.device)
		const [clean, broken] = await Promise.allSettled([
			session.prepare(WGSL_FILL_PROGRAM),
			session.prepare(WGSL_BROKEN_PROGRAM),
		])
		const [late, early] = await Promise.allSettled([
			session.prepare(WGSL_COPY_PROGRAM),
			session.prepare(WGSL_BROKEN_PROGRAM),
		])
		expect(clean?.status).toBe('fulfilled')
		expect(broken).toMatchObject({
			status: 'rejected',
			reason: { code: 'VALIDATION', context: { name: 'broken' } },
		})
		expect(late?.status).toBe('fulfilled')
		expect(early).toMatchObject({ status: 'rejected', reason: { code: 'VALIDATION' } })
	})

	it("`prepare` refuses a workgroup or a slot count past the device's limits with LIMIT", async () => {
		const narrow = createWGSLSession(
			new WGSLCounter({ limits: { maxComputeInvocationsPerWorkgroup: 32 } }).device,
		)
		await expect(narrow.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'fill', size: [64, 1, 1] },
		})
		const counter = new WGSLCounter({ limits: { maxStorageBuffersPerShaderStage: 1 } })
		await expect(
			createWGSLSession(counter.device).prepare(WGSL_COPY_PROGRAM),
		).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'copy', count: 2, limit: 1 },
		})
		expect(counter.count('createShaderModule')).toBe(0)
	})

	it('`prepare` renders each primitive with its default body when subgroups are off', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		await session.prepare(WGSL_PLACE_PROGRAM)
		await session.prepare(WGSL_SUM_PROGRAM)
		await session.prepare(WGSL_PEAK_PROGRAM)
		await session.prepare(WGSL_HALF_PROGRAM)
		const codes = counter.shaders.calls.map(([code]) => code)
		expect(codes).toHaveLength(4)
		expect(requireValue(codes[0])).toContain(WGSL_PLACE.source)
		expect(requireValue(codes[1])).toContain(WGSL_SUM.source)
		expect(requireValue(codes[2])).toContain(WGSL_PEAK.source)
		expect(requireValue(codes[3])).toContain(WGSL_HALF.source)
		expect(codes.some((code) => code.includes('enable '))).toBe(false)
	})

	it('`prepare` renders the subgroups variants of WGSL_SUM and WGSL_PEAK when the device reports subgroups', async () => {
		const counter = new WGSLCounter({ features: ['subgroups'] })
		const session = createWGSLSession(counter.device)
		await session.prepare(WGSL_SUM_PROGRAM)
		await session.prepare(WGSL_PEAK_PROGRAM)
		await session.prepare(WGSL_HALF_PROGRAM)
		const [sum, peak, half] = counter.shaders.calls.map(([code]) => code)
		expect(requireValue(sum).startsWith('enable subgroups;\n')).toBe(true)
		expect(sum).toContain(requireValue(WGSL_SUM.variants[0]).source)
		expect(sum).not.toContain(WGSL_SUM.source)
		expect(peak).toContain(requireValue(WGSL_PEAK.variants[0]).source)
		expect(peak).toContain('@builtin(subgroup_invocation_id) subgroup_invocation_id: u32,')
		expect(half).not.toContain('enable ')
	})

	it('`batch` refuses a second open batch with VALIDATION and frees the slot on submit and abort', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const first = session.batch()
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'VALIDATION' }))
		first.submit()
		const second = session.batch()
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'VALIDATION' }))
		second.abort()
		expect(session.batch().submitted).toBe(false)
		await first.execute()
	})

	it('leases staging buffers, trims the idle pool to 8, and destroys the excess after the device finishes', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const offsets = [0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
		const first = session.batch()
		const reads = offsets.map((offset) => first.read(source, offset, 16))
		first.submit()
		counter.hold()
		await first.execute()
		const ranges = await Promise.all(reads)
		const staging = counter.buffers.filter((buffer) => buffer.label === 'wgsl staging')
		expect(staging).toHaveLength(10)
		expect(new Set(ranges).size).toBe(10)
		// Retirement waits on onSubmittedWorkDone, which the hold parks, so no staging buffer is destroyed yet.
		await waitForDelay()
		expect(staging.filter((buffer) => buffer.destroyed)).toHaveLength(0)
		counter.release()
		await waitForCondition(
			'two staging buffers destroyed',
			() => staging.filter((buffer) => buffer.destroyed).length === 2,
		)
		const kept = staging.filter((buffer) => !buffer.destroyed)
		expect(kept).toHaveLength(8)
		expect(kept.every((buffer) => buffer.mapState === 'unmapped')).toBe(true)
		counter.clear()
		const second = session.batch()
		const again = offsets.map((offset) => second.read(source, offset, 16))
		await second.execute()
		expect((await Promise.all(again)).map((range) => range.byteLength)).toStrictEqual(
			offsets.map(() => 16),
		)
		expect(counter.count('createBuffer')).toBe(2)
		const targets = counter.copies.calls.map(([, , destination]) => destination)
		expect(targets.filter((target) => kept.some((buffer) => buffer === target))).toHaveLength(8)
	})

	it.for([
		{ filter: 'validation', message: 'The bind group is invalid.' },
		{ filter: 'out-of-memory', message: 'The device ran out of memory.' },
	] as const)(
		'moves to failed with VALIDATION when a submitted batch raises a $filter error',
		async ({ filter, message }) => {
			const counter = new WGSLCounter()
			const session = createWGSLSession(counter.device)
			const batch = session.batch()
			counter.raise(filter, message)
			const failure = await batch.execute().then(
				() => undefined,
				(error: unknown) => error,
			)
			expect(failure).toMatchObject({ code: 'VALIDATION', context: { filter, message } })
			expect(session.status).toBe('failed')
			expect(() => session.batch()).toThrow(
				expect.objectContaining({ code: 'VALIDATION', context: { filter, message } }),
			)
			await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toBe(failure)
		},
	)

	it('moves to failed with HOST when the device is lost', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		counter.lose({ reason: 'unknown', message: 'The adapter reset.' })
		await waitForCondition('the session fails', () => session.status === 'failed')
		expect(() => session.batch()).toThrow(
			expect.objectContaining({
				code: 'HOST',
				context: { reason: 'unknown', message: 'The adapter reset.' },
			}),
		)
	})

	it('`destroy` reports destroyed at once and waits for submitted work before releasing its buffers', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const owned = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer: owned } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const bytes = batch.read(owned, 0, 16)
		counter.hold()
		batch.submit()
		const finished = createRecorder<readonly []>()
		const ending = session.destroy().then(finished.handler)
		expect(session.status).toBe('destroyed')
		// Destroy waits on the submitted batch, whose completion the hold parks, so a yield shows it still waits.
		await waitForDelay()
		expect(finished.count).toBe(0)
		const [uniform] = counter.buffers
		expect(requireValue(uniform).destroyed).toBe(false)
		counter.release()
		await ending
		expect(finished.count).toBe(1)
		expect((await bytes).byteLength).toBe(16)
		expect(requireValue(uniform).destroyed).toBe(true)
		expect(
			counter.buffers
				.filter((buffer) => buffer.label === 'wgsl staging')
				.every((buffer) => buffer.destroyed),
		).toBe(true)
		expect(owned.destroyed).toBe(false)
		expect(counter.count('destroy')).toBe(0)
	})

	it('`destroy` aborts the open batch, returns one promise, and refuses later calls with DESTROYED', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const pending = session.batch().read(source, 0, 16)
		const ending = session.destroy()
		expect(session.destroy()).toBe(ending)
		await ending
		await expect(pending).rejects.toMatchObject({ code: 'ABORT' })
		expect(counter.count('queue.submit')).toBe(0)
		expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'DESTROYED' }))
		await expect(session.prepare(WGSL_FILL_PROGRAM)).rejects.toMatchObject({ code: 'DESTROYED' })
		expect(session.status).toBe('destroyed')
	})

	it('`prepare` skips pipeline layout and pipeline creation when `destroy` runs during shader compilation', async () => {
		const counter = new WGSLCounter()
		const compilation = Promise.withResolvers<GPUCompilationInfo>()
		const session = createWGSLSession(wrapDeferredShaderDevice(counter.device, compilation.promise))
		const preparing = session.prepare(WGSL_FILL_PROGRAM)
		const ending = session.destroy()
		compilation.resolve({ messages: [] })
		await expect(preparing).rejects.toMatchObject({ code: 'DESTROYED' })
		await ending
		expect(counter.count('createPipelineLayout')).toBe(0)
		expect(counter.count('createComputePipelineAsync')).toBe(0)
	})

	it.for([
		{ label: 'a non-record trace group', options: { trace: 'pass' } },
		{ label: 'an unknown key inside trace', options: { trace: { mode: 'pass', extra: 1 } } },
		{ label: 'an unknown trace mode', options: { trace: { mode: 'full' } } },
		{ label: 'a non-number trace capacity', options: { trace: { capacity: '16' } } },
		{ label: 'a zero trace capacity', options: { trace: { capacity: 0 } } },
		{ label: 'a negative trace capacity', options: { trace: { capacity: -4 } } },
		{ label: 'a fractional trace capacity', options: { trace: { capacity: 4.5 } } },
		{ label: 'a trace capacity above 2048', options: { trace: { capacity: 2049 } } },
	])('refuses $label with ARGUMENT', ({ options }) => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		expect(() => Reflect.construct(WGSLSession, [counter.device, options])).toThrow(
			expect.objectContaining({ name: 'WGSLError', code: 'ARGUMENT' }),
		)
		expect(counter.queries).toHaveLength(0)
	})

	it('creates and destroys one timestamp query set and resolve buffer only when traced on a timestamp device', async () => {
		const offCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const offSession = createWGSLSession(offCounter.device, { trace: { mode: 'off', capacity: 8 } })
		expect(offCounter.queries).toHaveLength(0)
		expect(offCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')).toHaveLength(0)
		await offSession.destroy()

		const plainCounter = new WGSLCounter()
		const plainSession = createWGSLSession(plainCounter.device, {
			trace: { mode: 'pass', capacity: 8 },
		})
		expect(plainCounter.queries).toHaveLength(0)
		expect(plainCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')).toHaveLength(0)
		await plainSession.destroy()

		const timedCounter = new WGSLCounter({ features: ['timestamp-query'] })
		const timedSession = createWGSLSession(timedCounter.device, {
			trace: { mode: 'pass', capacity: 8 },
		})
		expect(timedCounter.queries).toHaveLength(1)
		expect(timedCounter.queries[0]?.count).toBe(16)
		const resolveBuffers = timedCounter.buffers.filter((buffer) => buffer.label === 'wgsl trace')
		expect(resolveBuffers).toHaveLength(1)
		expect(resolveBuffers[0]?.size).toBe(128)
		expect(resolveBuffers[0]?.usage).toBe(WGSL_USAGE.query | WGSL_USAGE.source)
		await timedSession.destroy()
		expect(timedCounter.count('query.destroy')).toBe(1)
		expect(resolveBuffers[0]?.destroyed).toBe(true)
	})

	it('updates session.trace to the last settled traced batch and keeps it past destroy', async () => {
		const counter = new WGSLCounter({ features: ['timestamp-query'] })
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const buffer = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer } })
		expect(session.trace).toBeUndefined()

		const first = session.batch()
		first.encode(binding, { count: 1 }, [1, 1, 1])
		await first.execute()
		const firstTrace = requireValue(session.trace, 'first session trace')
		expect(first.trace).toBe(firstTrace)
		expect(firstTrace.dispatches).toBe(1)

		const second = session.batch()
		second.encode(binding, { count: 1 }, [1, 1, 1])
		second.encode(binding, { count: 2 }, [1, 1, 1])
		await second.execute()
		const secondTrace = requireValue(session.trace, 'second session trace')
		expect(second.trace).toBe(secondTrace)
		expect(secondTrace.dispatches).toBe(2)

		await session.destroy()
		expect(session.trace).toBe(secondTrace)
	})

	it('`destroy` destroys all leased staging buffers above the pool cap after submitted reads finish', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device, { trace: { mode: 'pass' } })
		const statement = await session.prepare(WGSL_FILL_PROGRAM)
		const owned = counter.buffer({ size: 256, usage: WGSL_STORAGE_USAGE })
		const binding = statement.bind({ destination: { buffer: owned } })
		const batch = session.batch()
		batch.encode(binding, { count: 1 }, [1, 1, 1])
		const reads = [0, 16, 32, 48, 64, 80, 96, 112, 128].map((offset) =>
			batch.read(owned, offset, 16),
		)
		counter.hold()
		batch.submit()
		const ending = session.destroy()
		await waitForDelay()
		counter.release()
		await ending
		const staging = counter.buffers.filter((buffer) => buffer.label === 'wgsl staging')
		expect(staging).toHaveLength(9)
		expect(staging.every((buffer) => buffer.destroyed)).toBe(true)
		expect((await Promise.all(reads)).every((range) => range.byteLength === 16)).toBe(true)
	})

	it('owns languages from arrays, Sets, and WebIDL setlikes and ignores unknown entries', () => {
		const arrayInput = ['subgroup_id', 'unknown_extension']
		const fromArray = createWGSLSession(new WGSLCounter().device, { languages: arrayInput })
		arrayInput.push('packed_4x8_integer_dot_product')
		expect(fromArray.languages).toStrictEqual({
			packed_4x8_integer_dot_product: false,
			subgroup_id: true,
		})
		expect(Object.isFrozen(fromArray.languages)).toBe(true)

		const setInput = new Set(['packed_4x8_integer_dot_product'])
		const fromSet = createWGSLSession(new WGSLCounter().device, { languages: setInput })
		setInput.add('subgroup_id')
		expect(fromSet.languages).toStrictEqual({
			packed_4x8_integer_dot_product: true,
			subgroup_id: false,
		})

		const setlike = createWGSLSetlike(['subgroup_id', 'packed_4x8_integer_dot_product', 'extra'])
		const fromSetlike = createWGSLSession(new WGSLCounter().device, { languages: setlike })
		expect(fromSetlike.languages).toStrictEqual({
			packed_4x8_integer_dot_product: true,
			subgroup_id: true,
		})
		expect(createWGSLSession(new WGSLCounter().device).languages).toStrictEqual({
			packed_4x8_integer_dot_product: false,
			subgroup_id: false,
		})
	})

	it.for([
		{ label: 'a string languages option', languages: 'subgroup_id' },
		{ label: 'a numeric languages option', languages: 123 },
		{ label: 'a null languages option', languages: null },
		{ label: 'a Map languages option', languages: new Map([['subgroup_id', true]]) },
		{ label: 'an array with a non-string entry', languages: ['subgroup_id', 1] },
		{ label: 'a Set with a non-string entry', languages: new Set(['subgroup_id', 1]) },
		{
			label: 'a setlike with a non-string entry',
			languages: createWGSLSetlike(['subgroup_id', 1]),
		},
		{ label: 'a sparse array languages option', languages: new Array<string>(2) },
	])('refuses invalid languages ($label) with ARGUMENT and a cause error', ({ languages }) => {
		const counter = new WGSLCounter()
		expect(() => Reflect.construct(WGSLSession, [counter.device, { languages }])).toThrow(
			expect.objectContaining({
				name: 'WGSLError',
				code: 'ARGUMENT',
				cause: expect.any(Error),
			}),
		)
		expect(counter.count('createBuffer')).toBe(0)
	})

	it('reports frozen subgroup bounds only when subgroups are active and adapterInfo reports valid bounds', () => {
		const active = createWGSLSession(
			new WGSLCounter({
				features: ['subgroups'],
				adapter: { subgroupMinSize: 32, subgroupMaxSize: 32 },
			}).device,
		)
		expect(active.subgroup).toStrictEqual({ minimum: 32, maximum: 32 })
		expect(Object.isFrozen(active.subgroup)).toBe(true)

		expect(createWGSLSession(new WGSLCounter().device).subgroup).toBeUndefined()
		expect(
			createWGSLSession(new WGSLCounter({ features: ['subgroups'] }).device, {
				extensions: { subgroups: false },
			}).subgroup,
		).toBeUndefined()
		expect(
			createWGSLSession(
				new WGSLCounter({
					features: ['subgroups'],
					adapter: { subgroupMinSize: 0, subgroupMaxSize: 32 },
				}).device,
			).subgroup,
		).toBeUndefined()
		expect(
			createWGSLSession(
				new WGSLCounter({
					features: ['subgroups'],
					adapter: { subgroupMinSize: 64, subgroupMaxSize: 32 },
				}).device,
			).subgroup,
		).toBeUndefined()
	})

	it('refuses uniform slab and struct sizes above device limits with LIMIT', async () => {
		const slabCounter = new WGSLCounter({ limits: { maxBufferSize: 512 } })
		expect(() => createWGSLSession(slabCounter.device, { uniform: { size: 1024 } })).toThrow(
			expect.objectContaining({ code: 'LIMIT', context: { size: 1024, limit: 512 } }),
		)
		expect(slabCounter.count('createBuffer')).toBe(0)

		const structCounter = new WGSLCounter({ limits: { maxUniformBufferBindingSize: 8 } })
		const session = createWGSLSession(structCounter.device)
		const wideProgram = createWGSLProgram({
			name: 'wideUniform',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: { destination: { access: 'read_write', element: 'u32' } },
			uniform: {
				name: 'shape',
				struct: createWGSLStruct('WideUniform', { a: 'u32', b: 'u32', c: 'u32' }),
			},
		})
		await expect(session.prepare(wideProgram)).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'wideUniform', size: 12, limit: 8 },
		})
		expect(structCounter.count('createShaderModule')).toBe(0)
	})

	it('`prepare` supports per-call extension disable without changing the session and never throws on true', async () => {
		const counter = new WGSLCounter({ features: ['subgroups'] })
		const session = createWGSLSession(counter.device)
		const plain = await session.prepare(WGSL_SUM_PROGRAM, { extensions: { subgroups: false } })
		const sub = await session.prepare(WGSL_SUM_PROGRAM)
		expect(plain.pipeline).not.toBe(sub.pipeline)
		expect(counter.shaders.calls[0]?.[0]).not.toContain('enable subgroups;')
		expect(counter.shaders.calls[1]?.[0]).toContain('enable subgroups;')
		expect(session.extensions.subgroups).toBe(true)

		const noSubCounter = new WGSLCounter()
		const noSubSession = createWGSLSession(noSubCounter.device)
		await expect(
			noSubSession.prepare(WGSL_SUM_PROGRAM, { extensions: { subgroups: true } }),
		).resolves.toHaveProperty('pipeline')
		expect(noSubCounter.shaders.calls[0]?.[0]).not.toContain('enable subgroups;')

		for (const malformed of [
			'bad',
			{ extra: true },
			{ extensions: 'bad' },
			{ extensions: { f16: 1 } },
			{ constants: 'bad' },
		]) {
			await expect(
				Reflect.apply(session.prepare, session, [WGSL_FILL_PROGRAM, malformed]),
			).rejects.toMatchObject({
				code: 'ARGUMENT',
				cause: expect.any(Error),
			})
		}
	})

	it.for(['f16', 'vec2h', 'vec4h'] as const)(
		'`prepare` requires active f16 for %s storage slots and enables f16 when available',
		async (element) => {
			const program = createWGSLProgram({
				name: 'halfSlot',
				entry: { name: 'main', size: [1, 1, 1], source: '' },
				slots: { values: { access: 'read_write', element } },
				uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			})
			const plainCounter = new WGSLCounter()
			await expect(createWGSLSession(plainCounter.device).prepare(program)).rejects.toMatchObject({
				code: 'VALIDATION',
				context: { name: 'halfSlot', extension: 'f16' },
			})
			expect(plainCounter.count('createShaderModule')).toBe(0)

			const f16Counter = new WGSLCounter({ features: ['shader-f16'] })
			const f16Session = createWGSLSession(f16Counter.device)
			await expect(
				f16Session.prepare(program, { extensions: { f16: false } }),
			).rejects.toMatchObject({
				code: 'VALIDATION',
				context: { name: 'halfSlot', extension: 'f16' },
			})
			await f16Session.prepare(program)
			expect(f16Counter.shaders.calls[0]?.[0].startsWith('enable f16;\n')).toBe(true)
		},
	)

	it('`prepare` specializes overrides over one shared shader module with canonical cache keys and id mapping', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const program = createWGSLProgram({
			name: 'specialized',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: { destination: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			overrides: {
				REQUIRED_U32: { element: 'u32', id: 7 },
				FLAG: { element: 'bool', value: false },
				SCALE: { element: 'f32', value: 1 },
				SHIFT: { element: 'i32', value: -2, id: 12 },
			},
		})
		const first = await session.prepare(program, {
			constants: { REQUIRED_U32: 4, FLAG: true, SCALE: 0, SHIFT: -1 },
		})
		const reordered = await session.prepare(program, {
			constants: { SHIFT: -1, SCALE: 0, FLAG: true, REQUIRED_U32: 4 },
		})
		const negZero = await session.prepare(program, {
			constants: { REQUIRED_U32: 4, FLAG: true, SCALE: -0, SHIFT: -1 },
		})
		const maxF32 = await session.prepare(program, {
			constants: { REQUIRED_U32: 4, SCALE: 3.4028234663852886e38 },
		})
		const negMaxF32 = await session.prepare(program, {
			constants: { REQUIRED_U32: 4, SCALE: -3.4028234663852886e38 },
		})
		const defaulted = await session.prepare(program, {
			constants: { REQUIRED_U32: 4 },
		})

		expect(reordered.pipeline).toBe(first.pipeline)
		expect(negZero.pipeline).not.toBe(first.pipeline)
		expect(maxF32.pipeline).not.toBe(first.pipeline)
		expect(negMaxF32.pipeline).not.toBe(maxF32.pipeline)
		expect(defaulted.pipeline).not.toBe(first.pipeline)
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(5)
		expect(counter.pipelines.calls[0]?.[0].compute.constants).toStrictEqual({
			'7': 4,
			FLAG: 1,
			SCALE: 0,
			'12': -1,
		})
		expect(Object.is(counter.pipelines.calls[1]?.[0].compute.constants?.['SCALE'], -0)).toBe(true)
		expect(counter.pipelines.calls[2]?.[0].compute.constants).toStrictEqual({
			'7': 4,
			SCALE: 3.4028234663852886e38,
		})
		expect(counter.pipelines.calls[3]?.[0].compute.constants).toStrictEqual({
			'7': 4,
			SCALE: -3.4028234663852886e38,
		})
		expect(counter.pipelines.calls[4]?.[0].compute.constants).toStrictEqual({ '7': 4 })
	})

	it('`prepare` refuses missing, undeclared, wrong-typed, and out-of-range override constants with ARGUMENT', async () => {
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const program = createWGSLProgram({
			name: 'checkedOverrides',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: { destination: { access: 'read_write', element: 'u32' } },
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			overrides: {
				REQ: { element: 'u32' },
				FLAG: { element: 'bool', value: false },
				SIGNED: { element: 'i32', value: 0 },
				REAL: { element: 'f32', value: 0 },
			},
		})
		for (const constants of [
			undefined,
			{},
			{ REQ: 1, EXTRA: 2 },
			{ REQ: true },
			{ REQ: -0 },
			{ REQ: -1 },
			{ REQ: 2 ** 32 },
			{ REQ: 1.5 },
			{ REQ: 1, FLAG: 1 },
			{ REQ: 1, SIGNED: -0 },
			{ REQ: 1, SIGNED: -(2 ** 31) - 1 },
			{ REQ: 1, SIGNED: 2 ** 31 },
			{ REQ: 1, SIGNED: 0.5 },
			{ REQ: 1, REAL: Number.NaN },
			{ REQ: 1, REAL: Number.POSITIVE_INFINITY },
			{ REQ: 1, REAL: 1e39 },
			{ REQ: 1, REAL: -1e39 },
			{ REQ: 1, REAL: 3.4028235e38 },
			{ REQ: 1, REAL: -3.4028235e38 },
		]) {
			await expect(
				Reflect.apply(session.prepare, session, [
					program,
					constants === undefined ? undefined : { constants },
				]),
			).rejects.toMatchObject({ code: 'ARGUMENT' })
		}
		expect(counter.count('createShaderModule')).toBe(0)
	})

	it('sets minBindingSize per storage element stride and caches distinct layouts across strides', async () => {
		const counter = new WGSLCounter({ features: ['shader-f16'] })
		const session = createWGSLSession(counter.device)
		counter.clear()
		const mixedSlots = createWGSLProgram({
			name: 'strided',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: {
				a: { access: 'read', element: 'f16' },
				b: { access: 'read', element: 'vec2f' },
				c: { access: 'read_write', element: 'vec4f' },
				d: { access: 'read_write', element: 'vec4h' },
			},
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
		})
		await session.prepare(mixedSlots)
		const descriptor = requireValue(counter.layouts.calls[0]?.[0])
		const entries = [...descriptor.entries]
		expect(entries.map((entry) => entry.buffer?.minBindingSize)).toStrictEqual([4, 8, 16, 8])

		const another = createWGSLProgram({
			name: 'stridedOther',
			entry: { name: 'main', size: [1, 1, 1], source: '' },
			slots: {
				a: { access: 'read', element: 'vec4f' },
				b: { access: 'read', element: 'vec2f' },
				c: { access: 'read_write', element: 'vec4f' },
				d: { access: 'read_write', element: 'vec4h' },
			},
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
		})
		await session.prepare(another)
		expect(counter.layouts.count).toBe(2)
	})

	it('allocates power-of-two staging clamped to maxBufferSize, picks best-fit idle buffers, and stabilizes at zero allocations across 20 three-read batches', async () => {
		const clampCounter = new WGSLCounter({ limits: { maxBufferSize: 300 } })
		const clampSession = createWGSLSession(clampCounter.device, { uniform: { size: 256 } })
		const smallSource = clampCounter.buffer({ size: 300, usage: WGSL_STORAGE_USAGE })
		const clampBatch = clampSession.batch()
		const clampRead = clampBatch.read(smallSource, 0, 260)
		await clampBatch.execute()
		await clampRead
		const clampedStaging = requireValue(
			clampCounter.buffers.find((buffer) => buffer.label === 'wgsl staging'),
		)
		expect(clampedStaging.size).toBe(300)

		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		const source = counter.buffer({ size: 4096, usage: WGSL_STORAGE_USAGE })
		const warmup = session.batch()
		const warmReads = [
			warmup.read(source, 0, 256),
			warmup.read(source, 0, 1024),
			warmup.read(source, 0, 4096),
		]
		await warmup.execute()
		await Promise.all(warmReads)
		const stagingSizes = counter.buffers
			.filter((buffer) => buffer.label === 'wgsl staging')
			.map((buffer) => buffer.size)
		expect(stagingSizes).toStrictEqual([256, 1024, 4096])

		counter.clear()
		for (let step = 0; step < 20; step += 1) {
			const batch = session.batch()
			const reads = [
				batch.read(source, 0, 200),
				batch.read(source, 0, 900),
				batch.read(source, 0, 3000),
			]
			await batch.execute()
			await Promise.all(reads)
		}
		expect(counter.count('createBuffer')).toBe(0)
		const firstBatchTargets = counter.copies.calls.slice(0, 3).map(([, , dest]) => dest.size)
		expect(firstBatchTargets).toStrictEqual([256, 1024, 4096])
	})

	it.for(WORKGROUP_PASS_CASES)(
		'`prepare` accepts workgroup storage within limit for $label',
		async ({ features, limit, source }) => {
			const counter = new WGSLCounter({
				features,
				limits: { maxComputeWorkgroupStorageSize: limit },
			})
			const session = createWGSLSession(counter.device)
			const fragment = createWGSLFragment({ name: 'sharedTile', source })
			const program = createWGSLProgram({
				name: 'budgetPass',
				entry: WORKGROUP_ENTRY,
				slots: WORKGROUP_SLOTS,
				uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
				uses: [fragment],
			})
			await expect(session.prepare(program)).resolves.toHaveProperty('pipeline')
			expect(counter.count('createShaderModule')).toBe(1)
			expect(counter.count('createComputePipelineAsync')).toBe(1)
		},
	)

	it.for(WORKGROUP_REJECT_CASES)(
		'`prepare` refuses workgroup storage above limit with LIMIT before shader or pipeline creation for $label',
		async ({ features, limit, bytes, source }) => {
			const counter = new WGSLCounter({
				features,
				limits: { maxComputeWorkgroupStorageSize: limit },
			})
			const session = createWGSLSession(counter.device)
			const fragment = createWGSLFragment({ name: 'sharedTile', source })
			const program = createWGSLProgram({
				name: 'budgetFail',
				entry: WORKGROUP_ENTRY,
				slots: WORKGROUP_SLOTS,
				uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
				uses: [fragment],
			})
			await expect(session.prepare(program)).rejects.toMatchObject({
				name: 'WGSLError',
				code: 'LIMIT',
				context: { name: 'budgetFail', bytes, limit },
			})
			expect(counter.count('createShaderModule')).toBe(0)
			expect(counter.count('createComputePipelineAsync')).toBe(0)
		},
	)

	it('`prepare` sums workgroup storage across transitive uses fragments before shader creation', async () => {
		const fitting = createWGSLProgram({
			name: 'transitiveFit',
			entry: WORKGROUP_ENTRY,
			slots: WORKGROUP_SLOTS,
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			uses: [TRANSITIVE_MID],
		})
		const exceeding = createWGSLProgram({
			name: 'transitiveOverflow',
			entry: WORKGROUP_ENTRY,
			slots: WORKGROUP_SLOTS,
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			uses: [
				TRANSITIVE_MID,
				createWGSLFragment({ name: 'extraWord', source: 'var<workgroup> extra: f32;' }),
			],
		})
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		await expect(session.prepare(fitting)).resolves.toHaveProperty('pipeline')
		counter.clear()
		await expect(session.prepare(exceeding)).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'transitiveOverflow', bytes: 16_400, limit: 16_384 },
		})
		expect(counter.count('createShaderModule')).toBe(0)
		expect(counter.count('createComputePipelineAsync')).toBe(0)
	})

	it('`prepare` validates workgroup storage for the selected f16 vs f32 variant', async () => {
		const program = createWGSLProgram({
			name: 'variantBudgetProgram',
			entry: WORKGROUP_ENTRY,
			slots: WORKGROUP_SLOTS,
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			uses: [VARIANT_BUDGET_FRAGMENT],
		})
		const plainCounter = new WGSLCounter()
		await expect(createWGSLSession(plainCounter.device).prepare(program)).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'variantBudgetProgram', bytes: 20_000, limit: 16_384 },
		})
		expect(plainCounter.count('createShaderModule')).toBe(0)

		const f16Counter = new WGSLCounter({ features: ['shader-f16'] })
		const f16Session = createWGSLSession(f16Counter.device)
		await expect(f16Session.prepare(program, { extensions: { f16: false } })).rejects.toMatchObject(
			{
				code: 'LIMIT',
				context: { name: 'variantBudgetProgram', bytes: 20_000, limit: 16_384 },
			},
		)
		expect(f16Counter.count('createShaderModule')).toBe(0)
		await expect(f16Session.prepare(program)).resolves.toHaveProperty('pipeline')
		expect(f16Counter.count('createShaderModule')).toBe(1)
	})

	it('`prepare` resolves override constants and defaults when checking workgroup storage budget', async () => {
		const program = createWGSLProgram({
			name: 'overrideBudget',
			entry: WORKGROUP_ENTRY,
			slots: WORKGROUP_SLOTS,
			uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
			overrides: { COUNT: { element: 'u32', value: 16 } },
			uses: [
				createWGSLFragment({
					name: 'overrideTile',
					source: 'var<workgroup> tile: array<f32, COUNT>;',
				}),
			],
		})
		const counter = new WGSLCounter()
		const session = createWGSLSession(counter.device)
		await expect(session.prepare(program)).resolves.toHaveProperty('pipeline')
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(1)

		await expect(session.prepare(program, { constants: { COUNT: 4097 } })).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'overrideBudget', bytes: 16_400, limit: 16_384 },
		})
		expect(counter.count('createShaderModule')).toBe(1)
		expect(counter.count('createComputePipelineAsync')).toBe(1)

		const freshCounter = new WGSLCounter()
		await expect(
			createWGSLSession(freshCounter.device).prepare(program, { constants: { COUNT: 4097 } }),
		).rejects.toMatchObject({
			code: 'LIMIT',
			context: { name: 'overrideBudget', bytes: 16_400, limit: 16_384 },
		})
		expect(freshCounter.count('createShaderModule')).toBe(0)
		expect(freshCounter.count('createComputePipelineAsync')).toBe(0)
	})

	it('`prepare` produces zero false refusals across existing programs and maximum-size factories', async () => {
		const counter = new WGSLCounter({ features: ['shader-f16', 'subgroups'] })
		const session = createWGSLSession(counter.device)
		const factoryPrograms = EXISTING_WORKGROUP_FRAGMENTS.map((fragment, index) =>
			createWGSLProgram({
				name: `factoryCheck${index}`,
				entry: { name: 'main', size: [fragment.workgroup ?? 64, 1, 1], source: '' },
				slots: WORKGROUP_SLOTS,
				uniform: { name: 'shape', struct: WGSL_COUNT_SHAPE },
				uses: [fragment],
			}),
		)
		const results = await Promise.all(
			[...EXISTING_SETUP_PROGRAMS, ...factoryPrograms].map((program) => session.prepare(program)),
		)
		expect(results.every((statement) => statement.pipeline !== undefined)).toBe(true)
	})
})
