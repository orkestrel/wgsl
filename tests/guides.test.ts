// The consumer-side guides-parity entry runs `@orkestrel/guide` against this repository's own
// `guides/README.md` manifest. The constants that follow are this package's own, as is the
// executed section that closes the file.

import { GuideCommand } from '@orkestrel/guide/server'
import { readInventory } from '@orkestrel/test/server'
import { createVitest } from 'vitest/node'

/** Every fence language this package's guide uses. */
const FENCE_LANGUAGES = Object.freeze(['ts', 'wgsl'])
/** The fence language whose blocks count as worked examples. */
const EXAMPLE_LANGUAGE = 'ts'
/** The one guide this package sources. */
const GUIDE_SPEC = 'guides/wgsl.md'
/** Each import specifier this package's own guide resolves against. */
const MODULES = Object.freeze({ '@orkestrel/wgsl': 'src/core', '@src/core': 'src/core' })
/** The heading whose rendered-text fence the program transcription is compared with. */
const PROGRAM_TITLE = 'Link fragments into a program'
/** Lists the fence lines whose claims the executed cases assert, so a fence that drops one fails. */
const FENCE_LINES: readonly string[] = Object.freeze([
	"const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32', past: 'i32' })",
	'shape.size // 12',
	'shape.offsets // { rows: 0, epsilon: 4, past: 8 }',
	"shape.source // 'struct Shape {\\n\\trows: u32,\\n\\tepsilon: f32,\\n\\tpast: i32,\\n}'",
	"source: 'fn square(value: f32) -> f32 { return value * value; }',",
	"'\\t\\tdestination[index] = square(source[index]);',",
	'const text = renderWGSLProgram(program, { extensions: { f16: false, subgroups: false } })',
	"source: 'fn total(value: f32) -> f32 { return subgroupAdd(value); }',",
	'resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: true }) !== undefined // true',
	'resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: false }) // undefined',
	"isWGSLStorageElement('vec4f') // true",
	"isWGSLOverrideScalar('bool') // true",
	"isWGSLLanguage('subgroup_id') // true",
	'const halfScale = await session.prepare(scaled, { constants: { ENABLED: true, SCALE: 0.5 } })',
	'const fullScale = await session.prepare(scaled, { constants: { ENABLED: true, SCALE: 1.0 } })',
	'computeWGSLGrid(70_000, 65_535) // [65535, 2, 1]',
	'computeWGSLOffset(36, 256) // 256',
	'const slab = new WGSLSlab(device, { buffer, capacity: 65_536 })',
	"const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32' })",
	'slab.write(shape, { rows: 64, epsilon: 1e-6 }) // 0',
	'slab.write(shape, { rows: 32, epsilon: 1e-6 }) // 256 on a device whose alignment is 256',
	'slab.upload()',
	'slab.clear()',
	'const session = createWGSLSession(device, { extensions: { f16: false } })',
	"source: '\\tdestination[invocation.local_invocation_index] = shape.rows;',",
	'const statement = await session.prepare(program)',
	'const buffer = device.createBuffer({ size: 256, usage: WGSL_USAGE.storage | WGSL_USAGE.source })',
	'const binding = statement.bind({ destination: { buffer } })',
	'await statement.execute(binding, { rows: 64 }, [1, 1, 1])',
	'batch.encode(binding, { rows: 32 }, [1, 1, 1])',
	'batch.encode(binding, { rows: 16 }, [1, 1, 1])',
	'const bytes = batch.read(buffer, 0, 256)',
	'await session.destroy()',
	'batch.write({ buffer: work }, new Uint32Array([1, 2, 3, 4]))',
	'batch.copy({ buffer: work, offset: 256 }, { buffer: stash }, 256)',
	'batch.clear(work, 256, 256)',
	'{ buffer: stash, offset: 0, size: 128 },',
	'{ buffer: stash, offset: 128, size: 128 },',
	'first.encode(binding, { rows: 64 }, [1, 1, 1])',
	'first.submit()',
	'const pending = second.read(buffer, 0, 256)',
	'second.abort()',
	"await pending.catch((error) => error.code) // 'ABORT'",
	"'\\tdestination[index] = sumPartials(invocation, widenHalf(source[index]));',",
	'uses: [WGSL_HALF, WGSL_SUM],',
	'encodeWGSLFloatOrder(-0) < encodeWGSLFloatOrder(0) // true',
	'decodeWGSLFloatOrder(encodeWGSLFloatOrder(-1.5)) // -1.5',
	'computeWGSLPhilox([0, 0, 0, 0], [0, 0])[0] // 0x6627e8d5',
	"WGSL_ORDER.name // 'order'",
	"WGSL_EFT.name // 'eft'",
	"WGSL_RANDOM.name // 'random'",
	"createWGSLReduce({ workgroup: 256, width: 32, operation: 'sum', element: 'f32' }).name // 'reduceSumF32256Width32'",
	"createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' }).name // 'argReduceMaxF32128'",
	"createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true }).name // 'scanExclusiveU32256'",
	"createWGSLBroadcast({ workgroup: 64, element: 'f32' }).name // 'broadcastF3264'",
	"createWGSLSort({ workgroup: 128, order: 'ascending', element: 'u32' }).name // 'sortAscendingU32128'",
	"createWGSLPairSort({ workgroup: 128, order: 'descending', element: 'f32' }).name // 'pairSortDescendingF32128'",
	"createWGSLPairSort({ workgroup: 256, width: 64, order: 'descending', element: 'f32' }).name // 'pairSortDescendingF32256Width64'",
	"createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' }).name // 'monoidReduceExp64'",
	"createWGSLTranspose({ tile: 32, element: 'f32' }).workgroup // 256",
	"createWGSLCompact({ workgroup: 256 }).name // 'compact256'",
	"createWGSLPartition({ workgroup: 256 }).name // 'partition256'",
	"createWGSLHistogram({ workgroup: 64, bins: 256 }).name // 'histogram256W64'",
	"createWGSLSegmentedScan({ workgroup: 256, element: 'f32', exclusive: true }).name // 'segmentedScanExclusiveF32256'",
	"createWGSLSegmentedReduce({ workgroup: 256, operation: 'sum', element: 'f32' }).name // 'segmentedReduceSumF32256'",
	"createWGSLRadixRank({ workgroup: 256 }).name // 'radixRank256'",
	"createWGSLPermute({ workgroup: 128, element: 'f32' }).name // 'permuteF32128'",
	"isWGSLIdentifier('reduceSum') // true",
	"isWGSLIdentifier('class') // false",
	"WGSL_WELFORD.name // 'welford'",
	"WGSL_COMPENSATED.name // 'compensated'",
	"WGSL_HASH.name // 'hash'",
	"WGSL_TILE.name // 'tile'",
	'isWGSLFloatPair({ head: 1, tail: 0 }) // true',
	'decodeWGSLDouble(encodeWGSLDouble(1.5)) // 1.5',
	'computeWGSLErf(0) // 0',
	'computeWGSLErfc(0) // 1',
	'computeWGSLInverseErf(0) // 0',
	'computeWGSLLogGamma(1) // 0',
	'divideWGSLComplex([4, 2], [1, 1]) // [3, -1]',
	'multiplyWGSLQuaternion([1, 0, 0, 0], [0, 1, 0, 0]) // [0, 0, 1, 0]',
	'rotateWGSLVector([0, 0, 0, 1], [1, 2, 3]) // [1, 2, 3]',
	'invertWGSLMatrix3([2, 0, 0, 0, 4, 0, 0, 0, 8])[0] // 0.5',
	'decodeWGSLMorton2(encodeWGSLMorton2(1, 2)) // [1, 2]',
	'decodeWGSLMorton3(encodeWGSLMorton3(1, 2, 3)) // [1, 2, 3]',
	'widenWGSLE4M3(narrowWGSLE4M3(448)) // 448',
	'widenWGSLE5M2(narrowWGSLE5M2(61_440)) // Infinity',
	'sampleWGSLHalton(1, 2) // 0.5',
	'sampleWGSLPlastic2(0) // [0.5, 0.5]',
	'sampleWGSLSobol2(1) // [0.5, 0.5]',
	"WGSL_DOUBLE.name // 'double'",
	"WGSL_SPECIAL.name // 'special'",
	"WGSL_COMPLEX.name // 'complex'",
	"WGSL_QUATERNION.name // 'quaternion'",
	"WGSL_DUAL.name // 'dual'",
	"WGSL_MATRIX.name // 'matrix'",
	"WGSL_MORTON.name // 'morton'",
	"WGSL_FP8.name // 'fp8'",
	"WGSL_QUASI.name // 'quasi'",
])

await new GuideCommand({
	root: new URL('../', import.meta.url),
	patterns: ['src/**/*.ts', 'tests/**/*.ts', 'guides/*.md', '*.md'],
	modules: MODULES,
	languages: FENCE_LANGUAGES,
	language: EXAMPLE_LANGUAGE,
	reader: readInventory,
	runner: createVitest,
}).execute(async ({ files, report, rows }) => {
	const { computeSymbolKey, createGuide, findMissingSymbols } = await import('@orkestrel/guide')
	const { requireValue } = await import('@orkestrel/test')
	const {
		computeWGSLErf,
		computeWGSLErfc,
		computeWGSLGrid,
		computeWGSLInverseErf,
		computeWGSLLogGamma,
		computeWGSLOffset,
		computeWGSLPhilox,
		createWGSLArgReduce,
		createWGSLBroadcast,
		createWGSLCompact,
		createWGSLFragment,
		createWGSLHistogram,
		createWGSLMonoidReduce,
		createWGSLPairSort,
		createWGSLPartition,
		createWGSLPermute,
		createWGSLProgram,
		createWGSLRadixRank,
		createWGSLReduce,
		createWGSLScan,
		createWGSLSegmentedReduce,
		createWGSLSegmentedScan,
		createWGSLSession,
		createWGSLSort,
		createWGSLStruct,
		createWGSLTranspose,
		decodeWGSLDouble,
		decodeWGSLFloatOrder,
		decodeWGSLMorton2,
		decodeWGSLMorton3,
		divideWGSLComplex,
		encodeWGSLDouble,
		encodeWGSLFloatOrder,
		encodeWGSLMorton2,
		encodeWGSLMorton3,
		invertWGSLMatrix3,
		isWGSLError,
		isWGSLFloatPair,
		isWGSLIdentifier,
		isWGSLLanguage,
		isWGSLOverrideScalar,
		isWGSLStorageElement,
		multiplyWGSLQuaternion,
		narrowWGSLE4M3,
		narrowWGSLE5M2,
		renderWGSLProgram,
		resolveWGSLVariant,
		rotateWGSLVector,
		sampleWGSLHalton,
		sampleWGSLPlastic2,
		sampleWGSLSobol2,
		WGSL_COMPENSATED,
		WGSL_COMPLEX,
		WGSL_DOUBLE,
		WGSL_DUAL,
		WGSL_EFT,
		WGSL_FP8,
		WGSL_HALF,
		WGSL_HASH,
		WGSL_MATRIX,
		WGSL_MORTON,
		WGSL_ORDER,
		WGSL_QUASI,
		WGSL_QUATERNION,
		WGSL_RANDOM,
		WGSL_SPECIAL,
		WGSL_SUM,
		WGSL_TILE,
		WGSL_USAGE,
		WGSL_WELFORD,
		WGSLSlab,
		widenWGSLE4M3,
		widenWGSLE5M2,
	} = await import('@src/core')
	const { createWGSLRecorder, WGSLCounter } = await import('./setup.js')
	const { describe, expect, it } = await import('vitest')
	const guideText = requireValue(files[GUIDE_SPEC], `Missing file: ${GUIDE_SPEC}`)
	const rendered = requireValue(
		createGuide(guideText)
			.fences()
			.find((fence) => fence.language === 'wgsl' && fence.title === PROGRAM_TITLE),
		`Missing wgsl fence under ${PROGRAM_TITLE}`,
	)
	// The fill program the session and batch fences prepare.
	const fill = createWGSLProgram({
		name: 'fill',
		entry: {
			name: 'main',
			size: [64, 1, 1],
			source: '\tdestination[invocation.local_invocation_index] = shape.rows;',
		},
		slots: { destination: { access: 'read_write', element: 'u32' } },
		uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
	})

	it('lists at least one guide in the manifest', () => {
		expect(report.input).toEqual([])
		expect(rows.length).toBeGreaterThan(0)
		expect(rows.map((row) => row.entry.spec)).toContain(GUIDE_SPEC)
	})

	it('opens the README with the guide tagline', () => {
		expect(report.pitch).toEqual([])
	})

	describe.for(rows)('$entry.concept', ({ entry, guide, source }) => {
		it('uses only listed fence languages', () => {
			expect(report.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('extracts a non-empty documented surface', () => {
			expect(guide.surface().length).toBeGreaterThan(0)
		})

		it('carries a summary for every documented and declared symbol', () => {
			expect(guide.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
			expect(source.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
		})

		it('re-exports every direct declaration', () => {
			expect(findMissingSymbols(source.exports(), source.surface())).toEqual([])
		})

		it('re-exports only direct declarations', () => {
			expect(findMissingSymbols(source.surface(), source.exports())).toEqual([])
		})

		it('documents every barrel export', () => {
			expect(findMissingSymbols(source.surface(), guide.surface())).toEqual([])
		})

		it('documents only barrel exports', () => {
			expect(findMissingSymbols(guide.surface(), source.surface())).toEqual([])
		})

		it('exposes no hidden module-scope declarations', () => {
			expect(source.hidden().map(computeSymbolKey)).toEqual([])
		})

		it('documents a populated method group', () => {
			expect(report.sections.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps behavioral interfaces and implementing classes in parity', () => {
			expect(report.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.declarations.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps every compared summary and signature equal to its source', () => {
			expect(report.drift.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every Surface function', () => {
			expect(report.examples.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.examples.functions.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every method', () => {
			expect(report.examples.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('imports only real exports in every ```ts fence', () => {
			expect(report.imports.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('resolves every relative link', () => {
			expect(report.links.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('links only to test files that exist', () => {
			expect(report.tests.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})
	})

	// The executed half. Every preceding check reads a name from guide or source text; these cases
	// run the guide's fences and assert what each fence's comments and rendered text claim.
	describe('flagship fences', () => {
		it('carries the fence lines the transcriptions copy', () => {
			for (const line of FENCE_LINES) expect(guideText).toContain(line)
		})

		it('lays out the struct the struct fence documents', () => {
			const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32', past: 'i32' })
			expect(shape.size).toBe(12)
			expect(shape.offsets).toStrictEqual({ rows: 0, epsilon: 4, past: 8 })
			expect(shape.source).toBe('struct Shape {\n\trows: u32,\n\tepsilon: f32,\n\tpast: i32,\n}')
		})

		it('renders the program fence to the text the guide shows', () => {
			const square = createWGSLFragment({
				name: 'square',
				source: 'fn square(value: f32) -> f32 { return value * value; }',
			})
			const program = createWGSLProgram({
				name: 'squares',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet index = invocation.local_invocation_index;',
						'\tif (index < shape.rows) {',
						'\t\tdestination[index] = square(source[index]);',
						'\t}',
					].join('\n'),
				},
				slots: {
					source: { access: 'read', element: 'f32' },
					destination: { access: 'read_write', element: 'f32' },
				},
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [square],
			})
			const text = renderWGSLProgram(program, { extensions: { f16: false, subgroups: false } })
			expect(text.trimEnd()).toBe(rendered.code.trimEnd())
		})

		it('enables subgroups and enforces linearity for the variant fence', () => {
			const total = createWGSLFragment({
				name: 'total',
				source: 'fn total(value: f32) -> f32 { return value; }',
				variants: [
					{
						extensions: ['subgroups'],
						linear: true,
						source: 'fn total(value: f32) -> f32 { return subgroupAdd(value); }',
					},
				],
			})
			expect(
				resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: true }),
			).toBeDefined()
			expect(
				resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: false }),
			).toBeUndefined()
			const program = createWGSLProgram({
				name: 'sums',
				entry: { name: 'main', size: [64, 1, 1], source: '' },
				slots: { destination: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
				uses: [total],
			})
			const active = renderWGSLProgram(program, { extensions: { f16: true, subgroups: true } })
			expect(active.startsWith('enable subgroups;\n\n')).toBe(true)
			expect(active).toContain('return subgroupAdd(value);')
			expect(active).toContain('@builtin(subgroup_size) subgroup_size: u32,')
			const inactive = renderWGSLProgram(program, { extensions: { f16: true, subgroups: false } })
			expect(inactive).not.toContain('enable ')
			expect(inactive).toContain('fn total(value: f32) -> f32 { return value; }')
		})

		it('compiles the override fence shader once and specializes two pipelines', async () => {
			expect(isWGSLStorageElement('vec4f')).toBe(true)
			expect(isWGSLOverrideScalar('bool')).toBe(true)
			expect(isWGSLLanguage('subgroup_id')).toBe(true)
			const counter = new WGSLCounter()
			const session = createWGSLSession(counter.device, { languages: ['subgroup_id'] })
			expect(session.languages.subgroup_id).toBe(true)
			const scaled = createWGSLProgram({
				name: 'scaled',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: '\tdestination[invocation.local_invocation_index] = select(0.0, SCALE, ENABLED);',
				},
				slots: { destination: { access: 'read_write', element: 'f32' } },
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
				overrides: {
					SCALE: { element: 'f32', value: 1.0 },
					ENABLED: { element: 'bool', id: 0 },
				},
			})
			const halfScale = await session.prepare(scaled, { constants: { ENABLED: true, SCALE: 0.5 } })
			const fullScale = await session.prepare(scaled, { constants: { ENABLED: true, SCALE: 1.0 } })
			expect(halfScale.pipeline).not.toBe(fullScale.pipeline)
			expect(counter.count('createShaderModule')).toBe(1)
			expect(counter.count('createComputePipelineAsync')).toBe(2)
			await session.destroy()
		})

		it('sizes the dispatch the grid fence documents', () => {
			expect(computeWGSLGrid(70_000, 65_535)).toStrictEqual([65_535, 2, 1])
			expect(computeWGSLOffset(36, 256)).toBe(256)
		})

		it('packs the slab fence at 0 and 256 and uploads it in one write', () => {
			const { device, writes } = createWGSLRecorder(256)
			const buffer = device.createBuffer({
				size: 65_536,
				usage: WGSL_USAGE.uniform | WGSL_USAGE.destination,
			})
			const slab = new WGSLSlab(device, { buffer, capacity: 65_536 })
			const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32' })
			expect(slab.write(shape, { rows: 64, epsilon: 1e-6 })).toBe(0)
			expect(slab.write(shape, { rows: 32, epsilon: 1e-6 })).toBe(256)
			slab.upload()
			expect(writes.count).toBe(1)
			const [target, , , , size] = requireValue(writes.calls[0])
			expect(target).toBe(buffer)
			expect(size).toBe(264)
			slab.clear()
			expect(slab.used).toBe(0)
		})

		it('runs the session fence warm and resolves its read to a 256-byte copy', async () => {
			const counter = new WGSLCounter()
			const { device } = counter
			const session = createWGSLSession(device, { extensions: { f16: false } })
			const statement = await session.prepare(fill)
			const buffer = device.createBuffer({
				size: 256,
				usage: WGSL_USAGE.storage | WGSL_USAGE.source,
			})
			const binding = statement.bind({ destination: { buffer } })
			await statement.execute(binding, { rows: 64 }, [1, 1, 1])
			counter.clear()
			expect((await session.prepare(fill)).pipeline).toBe(statement.pipeline)
			expect(statement.bind({ destination: { buffer } })).toBe(binding)
			const batch = session.batch()
			batch.encode(binding, { rows: 32 }, [1, 1, 1])
			batch.encode(binding, { rows: 16 }, [1, 1, 1])
			expect(counter.count('createBuffer')).toBe(0)
			expect(counter.count('createBindGroup')).toBe(0)
			expect(counter.count('createShaderModule')).toBe(0)
			expect(counter.count('createComputePipelineAsync')).toBe(0)
			expect(counter.dispatches.calls).toStrictEqual([
				[1, 1, 1],
				[1, 1, 1],
			])
			const bytes = batch.read(buffer, 0, 256)
			await batch.execute()
			expect((await bytes).byteLength).toBe(256)
			expect(counter.copies.calls.map(([source, , , , size]) => [source, size])).toStrictEqual([
				[buffer, 256],
			])
			await session.destroy()
			expect(session.status).toBe('destroyed')
		})

		it('submits the first batch at once and rejects the aborted batch read with ABORT', async () => {
			const counter = new WGSLCounter()
			const { device } = counter
			const session = createWGSLSession(device)
			const statement = await session.prepare(fill)
			const buffer = device.createBuffer({
				size: 256,
				usage: WGSL_USAGE.storage | WGSL_USAGE.source,
			})
			const binding = statement.bind({ destination: { buffer } })
			const first = session.batch()
			first.encode(binding, { rows: 64 }, [1, 1, 1])
			first.submit()
			expect(first.submitted).toBe(true)
			expect(counter.count('queue.submit')).toBe(1)
			const second = session.batch()
			expect(() => session.batch()).toThrow(expect.objectContaining({ code: 'VALIDATION' }))
			const pending = second.read(buffer, 0, 256)
			second.abort()
			const rejection: unknown = await pending.catch((error: unknown) => error)
			expect(isWGSLError(rejection)).toBe(true)
			expect(rejection).toMatchObject({ code: 'ABORT' })
			await first.execute()
			expect(second.submitted).toBe(false)
			expect(counter.count('queue.submit')).toBe(1)
		})

		it('records write, copy, clear, and coalesced span reads in the batch fence', async () => {
			const counter = new WGSLCounter()
			const { device } = counter
			const session = createWGSLSession(device)
			const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
			const work = device.createBuffer({ size: 1024, usage })
			const stash = device.createBuffer({ size: 1024, usage })
			const batch = session.batch()
			batch.write({ buffer: work }, new Uint32Array([1, 2, 3, 4]))
			batch.copy({ buffer: work, offset: 256 }, { buffer: stash }, 256)
			batch.clear(work, 256, 256)
			batch.clear(work)
			const spans = batch.read([
				{ buffer: stash, offset: 0, size: 128 },
				{ buffer: stash, offset: 128, size: 128 },
			])
			await batch.execute()
			const resolved = await spans
			expect(resolved.map((entry) => entry.byteLength)).toStrictEqual([128, 128])
			expect(counter.writes.calls.length).toBe(1)
			expect(counter.copies.calls.slice(0, 1)).toStrictEqual([[work, 256, stash, 0, 256]])
			expect(counter.clears.calls).toStrictEqual([
				[work, 256, 256],
				[work, 0, 1024],
			])
			expect(() => batch.copy({ buffer: work }, { buffer: work }, 4)).toThrow(
				expect.objectContaining({ code: 'VALIDATION' }),
			)
			await session.destroy()
		})

		it('links WGSL_HALF and WGSL_SUM and renders the subgroups variant only when active', async () => {
			const program = createWGSLProgram({
				name: 'total',
				entry: {
					name: 'main',
					size: [64, 1, 1],
					source: [
						'\tlet index = invocation.local_invocation_index;',
						'\tdestination[index] = sumPartials(invocation, widenHalf(source[index]));',
					].join('\n'),
				},
				slots: {
					source: { access: 'read', element: 'u32' },
					destination: { access: 'read_write', element: 'f32' },
				},
				uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
				uses: [WGSL_HALF, WGSL_SUM],
			})
			expect(program.fragments).toStrictEqual([WGSL_HALF, WGSL_SUM])
			const plain = renderWGSLProgram(program, { extensions: { f16: false, subgroups: false } })
			expect(plain).toContain(
				'\tdestination[index] = sumPartials(invocation, widenHalf(source[index]));',
			)
			expect(plain).toContain(WGSL_HALF.source)
			expect(plain).toContain(WGSL_SUM.source)
			expect(plain).not.toContain('enable ')
			const active = renderWGSLProgram(program, { extensions: { f16: false, subgroups: true } })
			expect(active.startsWith('enable subgroups;\n')).toBe(true)
			expect(active).toContain(requireValue(WGSL_SUM.variants[0]).source)
			expect(active).toContain(WGSL_HALF.source)
			const counter = new WGSLCounter({ features: ['subgroups'] })
			await createWGSLSession(counter.device).prepare(program)
			expect(counter.shaders.calls).toStrictEqual([[active]])
		})

		it('records batch trace counts and builds the Tier 1 and Tier 2 canon fences', async () => {
			const counter = new WGSLCounter()
			const { device } = counter
			const tracedSession = createWGSLSession(device, { trace: { mode: 'pass', capacity: 64 } })
			const statement = await tracedSession.prepare(fill)
			const buffer = device.createBuffer({
				size: 256,
				usage: WGSL_USAGE.storage | WGSL_USAGE.source,
			})
			const binding = statement.bind({ destination: { buffer } })
			const tracedBatch = tracedSession.batch()
			tracedBatch.encode(binding, { rows: 32 }, [1, 1, 1])
			await tracedBatch.execute()
			expect(tracedBatch.trace?.dispatches).toBe(1)
			expect(tracedBatch.trace?.writes).toBe(0)
			expect(tracedSession.trace?.passes.length).toBe(1)
			expect(encodeWGSLFloatOrder(-0) < encodeWGSLFloatOrder(0)).toBe(true)
			expect(decodeWGSLFloatOrder(encodeWGSLFloatOrder(-1.5))).toBe(-1.5)
			expect(computeWGSLPhilox([0, 0, 0, 0], [0, 0])[0]).toBe(0x6627e8d5)
			expect(WGSL_ORDER.name).toBe('order')
			expect(WGSL_EFT.name).toBe('eft')
			expect(WGSL_RANDOM.name).toBe('random')
			expect(
				createWGSLReduce({ workgroup: 256, width: 32, operation: 'sum', element: 'f32' }).name,
			).toBe('reduceSumF32256Width32')
			expect(createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' }).name).toBe(
				'argReduceMaxF32128',
			)
			expect(createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true }).name).toBe(
				'scanExclusiveU32256',
			)
			expect(createWGSLBroadcast({ workgroup: 64, element: 'f32' }).name).toBe('broadcastF3264')
			expect(createWGSLSort({ workgroup: 128, order: 'ascending', element: 'u32' }).name).toBe(
				'sortAscendingU32128',
			)
			expect(createWGSLPairSort({ workgroup: 128, order: 'descending', element: 'f32' }).name).toBe(
				'pairSortDescendingF32128',
			)
			expect(
				createWGSLPairSort({ workgroup: 256, width: 64, order: 'descending', element: 'f32' }).name,
			).toBe('pairSortDescendingF32256Width64')
			expect(createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' }).name).toBe(
				'monoidReduceExp64',
			)
			expect(createWGSLTranspose({ tile: 32, element: 'f32' }).workgroup).toBe(256)
			expect(createWGSLCompact({ workgroup: 256 }).name).toBe('compact256')
			expect(createWGSLPartition({ workgroup: 256 }).name).toBe('partition256')
			expect(createWGSLHistogram({ workgroup: 64, bins: 256 }).name).toBe('histogram256W64')
			expect(
				createWGSLSegmentedScan({ workgroup: 256, element: 'f32', exclusive: true }).name,
			).toBe('segmentedScanExclusiveF32256')
			expect(
				createWGSLSegmentedReduce({ workgroup: 256, operation: 'sum', element: 'f32' }).name,
			).toBe('segmentedReduceSumF32256')
			expect(createWGSLRadixRank({ workgroup: 256 }).name).toBe('radixRank256')
			expect(createWGSLPermute({ workgroup: 128, element: 'f32' }).name).toBe('permuteF32128')
			expect(isWGSLIdentifier('reduceSum')).toBe(true)
			expect(isWGSLIdentifier('class')).toBe(false)
			expect(WGSL_WELFORD.name).toBe('welford')
			expect(WGSL_COMPENSATED.name).toBe('compensated')
			expect(WGSL_HASH.name).toBe('hash')
			expect(WGSL_TILE.name).toBe('tile')
			expect(isWGSLFloatPair({ head: 1, tail: 0 })).toBe(true)
			expect(decodeWGSLDouble(encodeWGSLDouble(1.5))).toBe(1.5)
			expect(computeWGSLErf(0)).toBe(0)
			expect(computeWGSLErfc(0)).toBe(1)
			expect(computeWGSLInverseErf(0)).toBe(0)
			expect(computeWGSLLogGamma(1)).toBe(0)
			expect(divideWGSLComplex([4, 2], [1, 1])).toStrictEqual([3, -1])
			expect(multiplyWGSLQuaternion([1, 0, 0, 0], [0, 1, 0, 0])).toStrictEqual([0, 0, 1, 0])
			expect(rotateWGSLVector([0, 0, 0, 1], [1, 2, 3])).toStrictEqual([1, 2, 3])
			expect(invertWGSLMatrix3([2, 0, 0, 0, 4, 0, 0, 0, 8])[0]).toBe(0.5)
			expect(decodeWGSLMorton2(encodeWGSLMorton2(1, 2))).toStrictEqual([1, 2])
			expect(decodeWGSLMorton3(encodeWGSLMorton3(1, 2, 3))).toStrictEqual([1, 2, 3])
			expect(widenWGSLE4M3(narrowWGSLE4M3(448))).toBe(448)
			expect(widenWGSLE5M2(narrowWGSLE5M2(61_440))).toBe(Number.POSITIVE_INFINITY)
			expect(sampleWGSLHalton(1, 2)).toBe(0.5)
			expect(sampleWGSLPlastic2(0)).toStrictEqual([0.5, 0.5])
			expect(sampleWGSLSobol2(1)).toStrictEqual([0.5, 0.5])
			expect(WGSL_DOUBLE.name).toBe('double')
			expect(WGSL_SPECIAL.name).toBe('special')
			expect(WGSL_COMPLEX.name).toBe('complex')
			expect(WGSL_QUATERNION.name).toBe('quaternion')
			expect(WGSL_DUAL.name).toBe('dual')
			expect(WGSL_MATRIX.name).toBe('matrix')
			expect(WGSL_MORTON.name).toBe('morton')
			expect(WGSL_FP8.name).toBe('fp8')
			expect(WGSL_QUASI.name).toBe('quasi')
		})
	})
})
