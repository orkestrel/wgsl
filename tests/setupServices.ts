import type * as WGSLCore from '@src/core'
import type { JSHandle, LaunchOptions, Page } from 'playwright'
import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	WGSL_MAP,
	WGSL_STAGE,
	WGSL_USAGE,
} from '@src/core'
import { fileURLToPath, URL } from 'node:url'
import { chromium } from 'playwright'
import { build } from 'vite'
import {
	computeWGSLFloats,
	computeWGSLWords,
	WGSL_ADD_PROGRAM,
	WGSL_BARRIER_PROGRAM,
	WGSL_BFLOAT_PROGRAM,
	WGSL_BFLOAT_WORDS,
	WGSL_BROKEN_PROGRAM,
	WGSL_BYTES_PROGRAM,
	WGSL_BYTES_WORDS,
	WGSL_COMPOSED_PROGRAM,
	WGSL_COPY_PROGRAM,
	WGSL_DIAMOND_HALVES,
	WGSL_DIAMOND_PROGRAM,
	WGSL_DIVERGENT_PROGRAM,
	WGSL_FLOAT_PROGRAM,
	WGSL_FLOAT_WORDS,
	WGSL_GATED_PROGRAM,
	WGSL_HALF_CASES,
	WGSL_HALF_PROGRAM,
	WGSL_JOIN_CASES,
	WGSL_JOIN_PROGRAM,
	WGSL_JOIN_SEED,
	WGSL_MATH_PROGRAM,
	WGSL_MATH_VALUES,
	WGSL_MEGA_PROGRAM,
	WGSL_ONLINE_PROGRAM,
	WGSL_PEAK_PROGRAM,
	WGSL_PEAK_VALUES,
	WGSL_PLACE_PROGRAM,
	WGSL_POINTER_PROGRAM,
	WGSL_ROW_PROGRAM,
	WGSL_ROW_WORDS,
	WGSL_SLICE_PROGRAM,
	WGSL_SPLIT_PROGRAM,
	WGSL_SUM_PROGRAM,
	WGSL_SUM_VALUES,
	WGSL_SUM_WORDS,
	WGSL_TRIGONOMETRY_PROGRAM,
	WGSL_WIDE_PROGRAM,
} from './setup.js'

/** Names the page URL each `service:dawn` probe loads; a fulfilled route serves it, so it is a secure context with no server. */
export const DAWN_PAGE_URL = 'https://dawn.test/'

/** Lists the Chromium arguments a `service:dawn` launch passes, so headless Chromium exposes the hardware WebGPU adapter when available. */
export const DAWN_ARGUMENTS: readonly string[] = Object.freeze([
	'--enable-unsafe-webgpu',
	'--force_high_performance_gpu',
])

/** Lists the Chromium arguments `PLAYWRIGHT_ADAPTER=software` adds to `DAWN_ARGUMENTS`, so the page's adapter is SwiftShader on every host. */
export const DAWN_SOFTWARE_ARGUMENTS: readonly string[] = Object.freeze([
	'--use-webgpu-adapter=swiftshader',
])

/** Names the page global that holds the `@src/core` bundle `buildDawnCore` returns. */
export const DAWN_CORE = 'WGSLCore'

/** Holds a compute shader that compiles and declares no binding. */
export const DAWN_VALID_CODE = '@compute @workgroup_size(1, 1, 1)\nfn main() {\n}\n'

/** Holds a compute shader that Tint refuses, because it assigns an abstract float to a `u32`. */
export const DAWN_INVALID_CODE =
	'@compute @workgroup_size(1, 1, 1)\nfn main() {\n\tlet value: u32 = 1.5;\n}\n'

/** Holds a compute shader that copies `shape.value` from its uniform to `destination[0]`. */
export const DAWN_COPY_CODE = [
	'struct Shape {',
	'\tvalue: u32,',
	'}',
	'',
	'@group(0) @binding(0) var<storage, read_write> destination: array<u32>;',
	'@group(1) @binding(0) var<uniform> shape: Shape;',
	'',
	'@compute @workgroup_size(1, 1, 1)',
	'fn main() {',
	'\tdestination[0] = shape.value;',
	'}',
	'',
].join('\n')

/** Holds a compute shader that writes `source[0] + 1` to `destination[0]` from two storage bindings. */
export const DAWN_ALIAS_CODE = [
	'@group(0) @binding(0) var<storage, read> source: array<u32>;',
	'@group(0) @binding(1) var<storage, read_write> destination: array<u32>;',
	'',
	'@compute @workgroup_size(1, 1, 1)',
	'fn main() {',
	'\tdestination[0] = source[0] + 1u;',
	'}',
	'',
].join('\n')

/**
 * Holds the route program's inputs, which Node and the Chromium page each build through `@src/core`.
 *
 * @remarks
 * Its two values write `1.5 * 4` and `-2 * 3`, so the route's dispatches read `6` and `-6`.
 */
export const DAWN_ROUTE = Object.freeze({
	name: 'route',
	struct: { name: 'Shape', fields: { scale: 'f32', count: 'u32' } },
	fragment: {
		name: 'product',
		source: 'fn product(count: u32, scale: f32) -> f32 {\n\treturn f32(count) * scale;\n}',
	},
	entry: {
		name: 'main',
		size: [1, 1, 1],
		source: '\tdestination[0] = product(shape.count, shape.scale);',
	},
	slots: { destination: { access: 'read_write', element: 'f32' } },
	uniform: 'shape',
	values: [
		{ scale: 1.5, count: 4 },
		{ scale: -2, count: 3 },
	],
} as const)

/** Names whether Dawn admitted a plan: `accepted` when its validation scope held no error. */
export type DawnVerdict = 'accepted' | 'refused'

/** Describes the WebGPU adapter Chromium exposes to the probes. */
export interface DawnAdapter {
	/** Holds `GPUAdapterInfo.vendor`. */
	readonly vendor: string
	/** Holds `GPUAdapterInfo.architecture`. */
	readonly architecture: string
	/** Lists the adapter's features, sorted. */
	readonly features: readonly string[]
	/** Lists the WGSL language features `navigator.gpu.wgslLanguageFeatures` reports, sorted. */
	readonly languages: readonly string[]
	/** Reports the `subgroups` feature and the subgroup sizes `GPUAdapterInfo` reports. */
	readonly subgroups: {
		readonly supported: boolean
		readonly minimum: number
		readonly maximum: number
	}
}

/** Pairs the Chromium page a probe drives with its adapter and the teardown of its browser. */
export interface DawnHost {
	readonly page: Page
	readonly adapter: DawnAdapter
	destroy(): Promise<void>
}

/** Declares one buffer binding of a plan's bind group layout, mirroring `GPUBufferBindingLayout`. */
export interface DawnLayoutEntry {
	readonly type: GPUBufferBindingType
	readonly dynamic: boolean
	readonly minimum: number
}

/** Declares one buffer a plan creates: its byte size and its `WGSL_USAGE` flags. */
export interface DawnBuffer {
	readonly size: number
	readonly usage: number
}

/** Declares one buffer range a bind group entry binds, naming the buffer by its plan index. */
export interface DawnRange {
	readonly buffer: number
	readonly offset: number
	readonly size: number
}

/** Declares one bind group: its layout's plan index and one range per binding, in binding order. */
export interface DawnGroup {
	readonly layout: number
	readonly entries: readonly DawnRange[]
}

/** Declares one `setBindGroup` call: the group's plan index and its window into the plan's dynamic offsets. */
export interface DawnBound {
	readonly group: number
	readonly start: number
	readonly length: number
}

/** Declares one dispatch: one bound group per group index, in index order, and its workgroup counts. */
export interface DawnDispatch {
	readonly bound: readonly DawnBound[]
	readonly grid: WGSLCore.WGSLGrid
}

/** Declares one `queue.writeBuffer` call of `u32` words. */
export interface DawnWrite {
	readonly buffer: number
	readonly offset: number
	readonly words: readonly number[]
}

/** Declares one submission: the writes before it and the dispatches of its one compute pass. */
export interface DawnSubmission {
	readonly writes: readonly DawnWrite[]
	readonly dispatches: readonly DawnDispatch[]
}

/** Declares one read of `u32` words after every submission. */
export interface DawnRead {
	readonly buffer: number
	readonly offset: number
	readonly count: number
}

/**
 * Declares a compute program, its explicit layout, its buffers, and its submissions as data a page executes.
 *
 * @remarks
 * Every `setBindGroup` call uses the 5-argument overload over one `Uint32Array` built from
 * `offsets`. The entry point is `main`.
 */
export interface DawnPlan {
	readonly code: string
	readonly layouts: ReadonlyArray<readonly DawnLayoutEntry[]>
	readonly buffers: readonly DawnBuffer[]
	readonly groups: readonly DawnGroup[]
	readonly offsets: readonly number[]
	readonly submissions: readonly DawnSubmission[]
	readonly reads: readonly DawnRead[]
}

/** Holds a plan's first validation error, its compilation messages, and its reads in plan order. */
export interface DawnPlanResult {
	readonly error: string | undefined
	readonly messages: readonly string[]
	readonly reads: ReadonlyArray<readonly number[]>
}

/** Holds one bracketed build's validation error and the count of its compilation errors. */
export interface DawnScopeResult {
	readonly error: string | undefined
	readonly errors: number
}

/** Pairs a constant table `@src/core` mirrors with the table the page's WebGPU globals report. */
export interface DawnMirror<T> {
	readonly core: T
	readonly host: T
}

/** Holds what the route program rendered, wrote, and read on the page's device. */
export interface DawnRouteResult {
	readonly code: string
	readonly offsets: readonly number[]
	readonly alignment: number
	readonly error: string | undefined
	readonly values: readonly number[]
	readonly usage: DawnMirror<Readonly<Record<string, number>>>
	readonly map: DawnMirror<Readonly<Record<string, number>>>
	readonly stage: DawnMirror<number>
}

/**
 * Resolves the Chromium launch a `service:dawn` probe uses.
 *
 * @remarks
 * `PLAYWRIGHT_EXECUTABLE_PATH` outranks `PLAYWRIGHT_CHANNEL`, and an empty value counts as unset.
 * Default: the `chromium` channel, Playwright's full Chromium build in its headless mode.
 *
 * `PLAYWRIGHT_ADAPTER=software` adds `DAWN_SOFTWARE_ARGUMENTS` to every launch, so the run proves
 * nothing about a hardware adapter. An empty or unset value leaves the launch as it is; any other
 * value throws an `Error`. Pairing `software` with `PLAYWRIGHT_WS_ENDPOINT` throws an `Error`, as
 * the generated `configs/browsers.ts` resolver does, although a `service:dawn` run reads no endpoint.
 *
 * @param environment - The process environment carrying the operator overrides
 * @returns Headless launch options carrying `DAWN_ARGUMENTS`
 */
export function resolveDawnLaunch(environment: NodeJS.ProcessEnv): LaunchOptions {
	const adapter = environment.PLAYWRIGHT_ADAPTER
	if (adapter !== undefined && adapter.length > 0 && adapter !== 'software') {
		throw new Error('PLAYWRIGHT_ADAPTER must be software or empty')
	}
	const endpoint = environment.PLAYWRIGHT_WS_ENDPOINT
	if (adapter === 'software' && endpoint !== undefined && endpoint.length > 0) {
		throw new Error('PLAYWRIGHT_ADAPTER=software cannot be used with PLAYWRIGHT_WS_ENDPOINT')
	}
	const args = [...DAWN_ARGUMENTS, ...(adapter === 'software' ? DAWN_SOFTWARE_ARGUMENTS : [])]
	const executable = environment.PLAYWRIGHT_EXECUTABLE_PATH
	if (executable !== undefined && executable.length > 0) {
		return { headless: true, args, executablePath: executable }
	}
	const channel = environment.PLAYWRIGHT_CHANNEL
	return {
		headless: true,
		args,
		channel: channel !== undefined && channel.length > 0 ? channel : 'chromium',
	}
}

/**
 * Builds `src/core` into one IIFE that assigns its namespace to the `DAWN_CORE` global.
 *
 * @returns The bundle's JavaScript text
 */
export async function buildDawnCore(): Promise<string> {
	const result = await build({
		configFile: false,
		logLevel: 'silent',
		publicDir: false,
		root: fileURLToPath(new URL('..', import.meta.url)),
		define: { 'process.env.NODE_ENV': JSON.stringify('production') },
		build: {
			write: false,
			emptyOutDir: false,
			minify: false,
			lib: {
				entry: fileURLToPath(new URL('../src/core/index.ts', import.meta.url)),
				formats: ['iife'],
				name: DAWN_CORE,
				fileName: 'core',
			},
		},
	})
	const code = (Array.isArray(result) ? result : [result])
		.flatMap((output) => ('output' in output ? output.output : []))
		.flatMap((file) => (file.type === 'chunk' ? [file.code] : []))
		.join('\n')
	if (code.length === 0) throw new Error('The src/core build returned no chunk.')
	return code
}

/**
 * Launches Chromium, opens `DAWN_PAGE_URL`, requires a WebGPU adapter, and installs the `@src/core` bundle.
 *
 * @remarks
 * Thrown when Chromium exposes no `navigator.gpu` or no adapter, and when the bundle defines no
 * `DAWN_CORE` global; the browser closes before the error leaves.
 *
 * @param environment - The process environment `resolveDawnLaunch` reads. Default: `process.env`
 * @returns The page, its adapter, and the teardown of its browser
 */
export async function createDawnHost(
	environment: NodeJS.ProcessEnv = process.env,
): Promise<DawnHost> {
	const launch = resolveDawnLaunch(environment)
	const browser = await chromium.launch(launch)
	try {
		const page = await browser.newPage()
		await page.route(DAWN_PAGE_URL, (route) =>
			route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>dawn</title>' }),
		)
		await page.goto(DAWN_PAGE_URL)
		const adapter = await page.evaluate(async () => {
			if (!('gpu' in navigator)) return undefined
			const found =
				(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
				(await navigator.gpu.requestAdapter())
			if (found === null) return undefined
			const languages =
				'wgslLanguageFeatures' in navigator.gpu
					? [...navigator.gpu.wgslLanguageFeatures].toSorted()
					: []
			return {
				vendor: found.info.vendor,
				architecture: found.info.architecture,
				features: [...found.features].toSorted(),
				languages,
				subgroups: {
					supported: found.features.has('subgroups'),
					minimum: found.info.subgroupMinSize,
					maximum: found.info.subgroupMaxSize,
				},
			}
		})
		if (adapter === undefined) {
			throw new Error(
				`Chromium exposes no WebGPU adapter at ${DAWN_PAGE_URL} with ${(launch.args ?? []).join(' ')}: navigator.gpu is absent or requestAdapter() resolved null. Set PLAYWRIGHT_EXECUTABLE_PATH or PLAYWRIGHT_CHANNEL to a Chromium whose GPU process starts on this host, or PLAYWRIGHT_ADAPTER=software to select Chromium's software adapter.`,
			)
		}
		await page.addScriptTag({ content: await buildDawnCore() })
		const installed = await page.evaluate((name) => typeof Reflect.get(globalThis, name), DAWN_CORE)
		if (installed !== 'object') {
			throw new Error(
				`The src/core bundle defines no ${DAWN_CORE} global; it defines a ${installed}.`,
			)
		}
		return { page, adapter, destroy: () => browser.close() }
	} catch (error) {
		await browser.close()
		throw error
	}
}

/**
 * Holds one Chromium host across a probe file: `start` in `beforeAll`, `destroy` in `afterAll`.
 *
 * @example
 * ```ts
 * const suite = new DawnSuite()
 * await suite.start()
 * const { page } = await suite.host
 * await suite.destroy()
 * ```
 */
export class DawnSuite {
	#host: Promise<DawnHost> | undefined

	/** Holds the started host; thrown when `start` has not run. */
	get host(): Promise<DawnHost> {
		if (this.#host === undefined) {
			throw new Error('The Dawn suite has not started: call start() in a beforeAll hook.')
		}
		return this.#host
	}

	/** Launches the host; thrown when the suite has already started. */
	async start(): Promise<DawnHost> {
		if (this.#host !== undefined) throw new Error('The Dawn suite has already started.')
		const host = createDawnHost()
		this.#host = host
		return host
	}

	/** Closes the host's browser; a host whose start failed leaves nothing to close. */
	async destroy(): Promise<void> {
		const host = this.#host
		this.#host = undefined
		if (host === undefined) return
		const started = await host.then(
			(value) => value,
			() => undefined,
		)
		await started?.destroy()
	}
}

/**
 * Requests a fresh device from the page's adapter.
 *
 * @param page - The page whose `navigator.gpu` answers
 * @param features - The features the device requires. Default: none
 * @returns A handle to the device
 */
export async function createDawnDevice(
	page: Page,
	features: readonly GPUFeatureName[] = [],
): Promise<JSHandle<GPUDevice>> {
	return page.evaluateHandle(async (required) => {
		const adapter =
			(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
			(await navigator.gpu.requestAdapter())
		if (adapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
		return adapter.requestDevice({ requiredFeatures: [...required] })
	}, features)
}

/**
 * Executes a plan on a device inside one synchronous validation scope and reads its buffers back.
 *
 * @remarks
 * The scope spans the module, the layouts, the pipeline, the bind groups, every write, and every
 * submission, so `error` holds the first validation error any of them raised. The reads run after
 * the scope, so a refused plan still reads its buffers' contents.
 *
 * @param device - The device the plan runs on
 * @param plan - The plan to execute
 * @returns The scope's error, the compilation messages, and the reads
 */
export async function executeDawnPlan(
	device: JSHandle<GPUDevice>,
	plan: DawnPlan,
): Promise<DawnPlanResult> {
	return device.evaluate(
		async (gpu, payload) => {
			const { plan: input, usage, map, stage } = payload
			gpu.pushErrorScope('validation')
			const module = gpu.createShaderModule({ code: input.code })
			const layouts = input.layouts.map((entries) =>
				gpu.createBindGroupLayout({
					entries: entries.map((entry, binding) => ({
						binding,
						visibility: stage.compute,
						buffer: {
							type: entry.type,
							hasDynamicOffset: entry.dynamic,
							minBindingSize: entry.minimum,
						},
					})),
				}),
			)
			const pipeline = gpu.createComputePipeline({
				layout: gpu.createPipelineLayout({ bindGroupLayouts: layouts }),
				compute: { module, entryPoint: 'main' },
			})
			const buffers = input.buffers.map((buffer) =>
				gpu.createBuffer({ size: buffer.size, usage: buffer.usage }),
			)
			const groups = input.groups.map((group) => {
				const layout = layouts[group.layout]
				if (layout === undefined) {
					throw new Error(`The plan names entry ${group.layout} of ${layouts.length}.`)
				}
				return gpu.createBindGroup({
					layout,
					entries: group.entries.map((entry, binding) => {
						const buffer = buffers[entry.buffer]
						if (buffer === undefined) {
							throw new Error(`The plan names entry ${entry.buffer} of ${buffers.length}.`)
						}
						return { binding, resource: { buffer, offset: entry.offset, size: entry.size } }
					}),
				})
			})
			const offsets = Uint32Array.from(input.offsets)
			for (const submission of input.submissions) {
				for (const write of submission.writes) {
					const buffer = buffers[write.buffer]
					if (buffer === undefined) {
						throw new Error(`The plan names entry ${write.buffer} of ${buffers.length}.`)
					}
					gpu.queue.writeBuffer(buffer, write.offset, Uint32Array.from(write.words))
				}
				const encoder = gpu.createCommandEncoder()
				const pass = encoder.beginComputePass()
				pass.setPipeline(pipeline)
				for (const dispatch of submission.dispatches) {
					for (const [index, bound] of dispatch.bound.entries()) {
						const group = groups[bound.group]
						if (group === undefined) {
							throw new Error(`The plan names entry ${bound.group} of ${groups.length}.`)
						}
						pass.setBindGroup(index, group, offsets, bound.start, bound.length)
					}
					const [x, y, z] = dispatch.grid
					pass.dispatchWorkgroups(x, y, z)
				}
				pass.end()
				gpu.queue.submit([encoder.finish()])
			}
			const scope = gpu.popErrorScope()
			const [error, compilation] = await Promise.all([scope, module.getCompilationInfo()])
			const reads = await Promise.all(
				input.reads.map(async (read) => {
					const staging = gpu.createBuffer({
						size: read.count * 4,
						usage: usage.read | usage.destination,
					})
					const buffer = buffers[read.buffer]
					if (buffer === undefined) {
						throw new Error(`The plan names entry ${read.buffer} of ${buffers.length}.`)
					}
					const encoder = gpu.createCommandEncoder()
					encoder.copyBufferToBuffer(buffer, read.offset, staging, 0, read.count * 4)
					gpu.queue.submit([encoder.finish()])
					await staging.mapAsync(map.read)
					const words = [...new Uint32Array(staging.getMappedRange())]
					staging.unmap()
					staging.destroy()
					return words
				}),
			)
			for (const buffer of buffers) buffer.destroy()
			return {
				error: error?.message,
				messages: compilation.messages.map(
					(message) => `${message.type} ${message.lineNum}:${message.linePos} ${message.message}`,
				),
				reads,
			}
		},
		{ plan, usage: WGSL_USAGE, map: WGSL_MAP, stage: WGSL_STAGE },
	)
}

/**
 * Builds each source as a module and an `auto`-layout pipeline under `Promise.all`, each inside its own synchronous `pushErrorScope` and `popErrorScope` bracket.
 *
 * @param device - The device every build shares
 * @param sources - The WGSL texts, one build each, started in order
 * @returns Each build's scope error and compilation error count, in source order
 */
export async function readDawnScope(
	device: JSHandle<GPUDevice>,
	sources: readonly string[],
): Promise<readonly DawnScopeResult[]> {
	return device.evaluate(
		async (gpu, codes) =>
			Promise.all(
				codes.map(async (code) => {
					gpu.pushErrorScope('validation')
					const module = gpu.createShaderModule({ code })
					gpu.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } })
					const scope = gpu.popErrorScope()
					const [error, compilation] = await Promise.all([scope, module.getCompilationInfo()])
					return {
						error: error?.message,
						errors: compilation.messages.filter((message) => message.type === 'error').length,
					}
				}),
			),
		sources,
	)
}

/**
 * Builds each source as `readDawnScope` does, with an `await` after the push and after the build, so the concurrent brackets interleave.
 *
 * @remarks
 * Every push runs before any build, so each pop takes the innermost open scope, whichever build
 * filled it.
 *
 * @param device - The device every build shares
 * @param sources - The WGSL texts, one build each, started in order
 * @returns Each build's scope error and compilation error count, in source order
 */
export async function readDawnInterleave(
	device: JSHandle<GPUDevice>,
	sources: readonly string[],
): Promise<readonly DawnScopeResult[]> {
	return device.evaluate(
		async (gpu, codes) =>
			Promise.all(
				codes.map(async (code) => {
					gpu.pushErrorScope('validation')
					await Promise.resolve()
					const module = gpu.createShaderModule({ code })
					gpu.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } })
					await Promise.resolve()
					const scope = gpu.popErrorScope()
					const [error, compilation] = await Promise.all([scope, module.getCompilationInfo()])
					return {
						error: error?.message,
						errors: compilation.messages.filter((message) => message.type === 'error').length,
					}
				}),
			),
		sources,
	)
}

/**
 * Builds the route program in the page through the `DAWN_CORE` bundle, packs its two values with `WGSLSlab`, and dispatches it at the slab's offsets.
 *
 * @remarks
 * The page builds the program from `DAWN_ROUTE` with its own `createWGSLStruct`,
 * `createWGSLFragment`, `createWGSLProgram`, and `renderWGSLProgram`, creates its buffers from
 * `WGSL_USAGE`, and binds the uniform with `hasDynamicOffset: true` through the 5-argument
 * `setBindGroup` overload. It also reports the page's `GPUBufferUsage`, `GPUMapMode`, and
 * `GPUShaderStage` values beside the tables `@src/core` mirrors.
 *
 * @param page - A page `createDawnHost` prepared
 * @returns The rendered text, the slab offsets, the device's alignment, the scope error, the values read, and the mirrored tables
 */
export async function readDawnRoute(page: Page): Promise<DawnRouteResult> {
	return page.evaluate(
		async ({ coreName, route: input }) => {
			const wgsl: typeof WGSLCore = Reflect.get(globalThis, coreName)
			const bufferUsage: Record<string, number> = Reflect.get(globalThis, 'GPUBufferUsage')
			const mapMode: Record<string, number> = Reflect.get(globalThis, 'GPUMapMode')
			const shaderStage: Record<string, number> = Reflect.get(globalThis, 'GPUShaderStage')
			const adapter =
				(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
				(await navigator.gpu.requestAdapter())
			if (adapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
			const device = await adapter.requestDevice()
			const shape = wgsl.createWGSLStruct(input.struct.name, input.struct.fields)
			const program = wgsl.createWGSLProgram({
				name: input.name,
				entry: input.entry,
				slots: input.slots,
				uniform: { name: input.uniform, struct: shape },
				uses: [wgsl.createWGSLFragment(input.fragment)],
			})
			const code = wgsl.renderWGSLProgram(program, { extensions: { f16: false, subgroups: false } })
			const [first, second] = input.values
			device.pushErrorScope('validation')
			const uniform = device.createBuffer({
				size: 1024,
				usage: wgsl.WGSL_USAGE.uniform | wgsl.WGSL_USAGE.destination,
			})
			const slab = new wgsl.WGSLSlab(device, { buffer: uniform, capacity: 1024 })
			const placed = [slab.write(shape, first), slab.write(shape, second)].flatMap((offset) =>
				offset === undefined ? [] : [offset],
			)
			if (placed.length !== 2) throw new Error('The slab refused a write of the route values.')
			slab.upload()
			const destination = device.createBuffer({
				size: 512,
				usage: wgsl.WGSL_USAGE.storage | wgsl.WGSL_USAGE.source,
			})
			const module = device.createShaderModule({ code })
			const storage = device.createBindGroupLayout({
				entries: [{ binding: 0, visibility: wgsl.WGSL_STAGE.compute, buffer: { type: 'storage' } }],
			})
			const delivery = device.createBindGroupLayout({
				entries: [
					{
						binding: 0,
						visibility: wgsl.WGSL_STAGE.compute,
						buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: shape.size },
					},
				],
			})
			const pipeline = device.createComputePipeline({
				layout: device.createPipelineLayout({ bindGroupLayouts: [storage, delivery] }),
				compute: { module, entryPoint: program.entry.name },
			})
			const targets = [0, 256].map((offset) =>
				device.createBindGroup({
					layout: storage,
					entries: [{ binding: 0, resource: { buffer: destination, offset, size: 4 } }],
				}),
			)
			const group = device.createBindGroup({
				layout: delivery,
				entries: [{ binding: 0, resource: { buffer: uniform, offset: 0, size: shape.size } }],
			})
			const dynamic = Uint32Array.from(placed)
			const encoder = device.createCommandEncoder()
			const pass = encoder.beginComputePass()
			pass.setPipeline(pipeline)
			for (const [index, target] of targets.entries()) {
				pass.setBindGroup(0, target)
				pass.setBindGroup(1, group, dynamic, index, 1)
				pass.dispatchWorkgroups(1, 1, 1)
			}
			pass.end()
			const staging = device.createBuffer({
				size: 8,
				usage: wgsl.WGSL_USAGE.read | wgsl.WGSL_USAGE.destination,
			})
			encoder.copyBufferToBuffer(destination, 0, staging, 0, 4)
			encoder.copyBufferToBuffer(destination, 256, staging, 4, 4)
			device.queue.submit([encoder.finish()])
			const error = await device.popErrorScope()
			await staging.mapAsync(wgsl.WGSL_MAP.read)
			const values = [...new Float32Array(staging.getMappedRange())]
			staging.unmap()
			const alignment = device.limits.minUniformBufferOffsetAlignment
			device.destroy()
			return {
				code,
				offsets: placed,
				alignment,
				error: error?.message,
				values,
				usage: {
					core: { ...wgsl.WGSL_USAGE },
					host: {
						read: bufferUsage['MAP_READ'] ?? -1,
						write: bufferUsage['MAP_WRITE'] ?? -1,
						source: bufferUsage['COPY_SRC'] ?? -1,
						destination: bufferUsage['COPY_DST'] ?? -1,
						uniform: bufferUsage['UNIFORM'] ?? -1,
						storage: bufferUsage['STORAGE'] ?? -1,
						indirect: bufferUsage['INDIRECT'] ?? -1,
						query: bufferUsage['QUERY_RESOLVE'] ?? -1,
					},
				},
				map: {
					core: { ...wgsl.WGSL_MAP },
					host: { read: mapMode['READ'] ?? -1, write: mapMode['WRITE'] ?? -1 },
				},
				stage: { core: wgsl.WGSL_STAGE.compute, host: shaderStage['COMPUTE'] ?? -1 },
			}
		},
		{ coreName: DAWN_CORE, route: DAWN_ROUTE },
	)
}

/**
 * Creates the probe (a) program: a two-axis place read through `num_workgroups`, and a `lane` fragment whose `subgroups` variant packs `subgroup_size` and `subgroup_invocation_id`.
 *
 * @remarks
 * Both fragments take the `Dispatch` struct by value, and `place` also takes the `Invocation` struct. The entry's workgroup size is `[4, 1, 1]`,
 * so a `[2, 2, 1]` grid covers the places 0 to 15 once each; place `i` writes `i + 1` to
 * `destination`, and its `lane` word to `lanes`: `0` by default, and `subgroup_size << 16 |
 * subgroup_invocation_id` under the variant.
 *
 * @returns The program
 */
export function createDawnEntryProgram() {
	const place = createWGSLFragment({
		name: 'place',
		source:
			'fn place(invocation: Invocation, dispatch: Dispatch) -> u32 {\n\treturn invocation.local_invocation_index + (dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x) * 4u;\n}',
	})
	const lane = createWGSLFragment({
		name: 'lane',
		source: 'fn lane(invocation: Invocation, dispatch: Dispatch) -> u32 {\n\treturn 0u;\n}',
		variants: [
			{
				extensions: ['subgroups'],
				source:
					'fn lane(invocation: Invocation, dispatch: Dispatch) -> u32 {\n\treturn (dispatch.subgroup_size << 16u) | invocation.subgroup_invocation_id;\n}',
			},
		],
	})
	return createWGSLProgram({
		name: 'entry',
		entry: {
			name: 'main',
			size: [4, 1, 1],
			source:
				'\tlet index = place(invocation, dispatch);\n\tif (index < shape.count) {\n\t\tdestination[index] = index + 1u;\n\t\tlanes[index] = lane(invocation, dispatch);\n\t}',
		},
		slots: {
			destination: { access: 'read_write', element: 'u32' },
			lanes: { access: 'read_write', element: 'u32' },
		},
		uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
		uses: [place, lane],
	})
}

/**
 * Creates the route program from `DAWN_ROUTE` through the Node build of `@src/core`.
 *
 * @returns The program the page builds from the same inputs
 */
export function createDawnRouteProgram() {
	return createWGSLProgram({
		name: DAWN_ROUTE.name,
		entry: DAWN_ROUTE.entry,
		slots: DAWN_ROUTE.slots,
		uniform: {
			name: DAWN_ROUTE.uniform,
			struct: createWGSLStruct(DAWN_ROUTE.struct.name, DAWN_ROUTE.struct.fields),
		},
		uses: [createWGSLFragment(DAWN_ROUTE.fragment)],
	})
}

/**
 * Creates the probe (a) plan: one `[2, 2, 1]` dispatch of the entry program rendered for the given extensions, with `shape.count` set to 16.
 *
 * @param code - The rendered entry program
 * @returns The plan; its reads are the 16 `destination` words and the 16 `lanes` words
 */
export function createDawnEntryPlan(code: string): DawnPlan {
	const storage = WGSL_USAGE.storage | WGSL_USAGE.source
	return {
		code,
		layouts: [
			[
				{ type: 'storage', dynamic: false, minimum: 4 },
				{ type: 'storage', dynamic: false, minimum: 4 },
			],
			[{ type: 'uniform', dynamic: false, minimum: 4 }],
		],
		buffers: [
			{ size: 64, usage: storage },
			{ size: 64, usage: storage },
			{ size: 16, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination },
		],
		groups: [
			{
				layout: 0,
				entries: [
					{ buffer: 0, offset: 0, size: 64 },
					{ buffer: 1, offset: 0, size: 64 },
				],
			},
			{ layout: 1, entries: [{ buffer: 2, offset: 0, size: 16 }] },
		],
		offsets: [],
		submissions: [
			{
				writes: [{ buffer: 2, offset: 0, words: [16] }],
				dispatches: [
					{
						bound: [
							{ group: 0, start: 0, length: 0 },
							{ group: 1, start: 0, length: 0 },
						],
						grid: [2, 2, 1],
					},
				],
			},
		],
		reads: [
			{ buffer: 0, offset: 0, count: 16 },
			{ buffer: 1, offset: 0, count: 16 },
		],
	}
}

/**
 * Creates the probe (b) plan: `DAWN_COPY_CODE` dispatched twice through one `hasDynamicOffset` uniform binding at offsets 0 and 256.
 *
 * @remarks
 * The uniform holds 41 at byte 0 and 73 at byte 256, and its layout's `minBindingSize` is the
 * struct's 4 bytes. Each dispatch passes the shared `Uint32Array` of `[0, 256]` to
 * `setBindGroup(1, group, offsets, start, 1)` and writes to its own 256-byte-aligned storage range.
 *
 * @param size - The uniform binding's byte size: 4 binds the struct unrounded, 16 rounds it
 * @returns The plan; its reads are the two storage ranges' first words
 */
export function createDawnOffsetPlan(size: number): DawnPlan {
	return {
		code: DAWN_COPY_CODE,
		layouts: [
			[{ type: 'storage', dynamic: false, minimum: 4 }],
			[{ type: 'uniform', dynamic: true, minimum: 4 }],
		],
		buffers: [
			{ size: 512, usage: WGSL_USAGE.storage | WGSL_USAGE.source },
			{ size: 512, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination },
		],
		groups: [
			{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 4 }] },
			{ layout: 0, entries: [{ buffer: 0, offset: 256, size: 4 }] },
			{ layout: 1, entries: [{ buffer: 1, offset: 0, size }] },
		],
		offsets: [0, 256],
		submissions: [
			{
				writes: [
					{ buffer: 1, offset: 0, words: [41] },
					{ buffer: 1, offset: 256, words: [73] },
				],
				dispatches: [
					{
						bound: [
							{ group: 0, start: 0, length: 0 },
							{ group: 2, start: 0, length: 1 },
						],
						grid: [1, 1, 1],
					},
					{
						bound: [
							{ group: 1, start: 0, length: 0 },
							{ group: 2, start: 1, length: 1 },
						],
						grid: [1, 1, 1],
					},
				],
			},
		],
		reads: [
			{ buffer: 0, offset: 0, count: 1 },
			{ buffer: 0, offset: 256, count: 1 },
		],
	}
}

/**
 * Creates the probe (d) plan: `writeBuffer` 11 to uniform range R, submit, `writeBuffer` 22 to R, submit.
 *
 * @returns The plan; its reads are the first and second submissions' outputs
 */
export function createDawnReusePlan(): DawnPlan {
	return createDawnCopyPlan([
		{ writes: [{ buffer: 1, offset: 0, words: [11] }], dispatches: [createDawnCopyDispatch(0)] },
		{ writes: [{ buffer: 1, offset: 0, words: [22] }], dispatches: [createDawnCopyDispatch(1)] },
	])
}

/**
 * Creates the probe (d) control: both writes to range R, then both dispatches in one submission, so both read 22.
 *
 * @returns The plan; its reads are the two dispatches' outputs
 */
export function createDawnMergePlan(): DawnPlan {
	return createDawnCopyPlan([
		{
			writes: [
				{ buffer: 1, offset: 0, words: [11] },
				{ buffer: 1, offset: 0, words: [22] },
			],
			dispatches: [createDawnCopyDispatch(0), createDawnCopyDispatch(1)],
		},
	])
}

/**
 * Holds `DAWN_COPY_CODE` over a 16-byte uniform at a static offset and two storage ranges.
 *
 * @param submissions - Command submissions encoding copy dispatches
 * @returns The Dawn execution plan covering both storage targets
 */
export function createDawnCopyPlan(submissions: readonly DawnSubmission[]): DawnPlan {
	return {
		code: DAWN_COPY_CODE,
		layouts: [
			[{ type: 'storage', dynamic: false, minimum: 4 }],
			[{ type: 'uniform', dynamic: false, minimum: 4 }],
		],
		buffers: [
			{ size: 512, usage: WGSL_USAGE.storage | WGSL_USAGE.source },
			{ size: 16, usage: WGSL_USAGE.uniform | WGSL_USAGE.destination },
		],
		groups: [
			{ layout: 0, entries: [{ buffer: 0, offset: 0, size: 4 }] },
			{ layout: 0, entries: [{ buffer: 0, offset: 256, size: 4 }] },
			{ layout: 1, entries: [{ buffer: 1, offset: 0, size: 16 }] },
		],
		offsets: [],
		submissions,
		reads: [
			{ buffer: 0, offset: 0, count: 1 },
			{ buffer: 0, offset: 256, count: 1 },
		],
	}
}

/**
 * Dispatches the copy into storage group `target` with the uniform group at its static offset.
 *
 * @param target - Storage bind group index (`0` or `1`)
 * @returns Dispatch descriptor targeting that storage group
 */
export function createDawnCopyDispatch(target: number): DawnDispatch {
	return {
		bound: [
			{ group: target, start: 0, length: 0 },
			{ group: 2, start: 0, length: 0 },
		],
		grid: [1, 1, 1],
	}
}

/**
 * Creates the probe (e) plan: one `GPUBuffer` bound at offset 0 as the `read` slot and at offset 256 as the `read_write` slot, both 16 bytes, in one dispatch.
 *
 * @remarks
 * The buffer holds 41 at byte 0, so an admitted dispatch reads 42 at byte 256 and a refused one
 * reads 0.
 *
 * @returns The plan; its one read is the word at byte 256
 */
export function createDawnAliasPlan(): DawnPlan {
	return createDawnPairPlan(
		[{ size: 512, usage: WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination }],
		1,
	)
}

/**
 * Creates the probe (e) control: the same dispatch with the `read` slot and the `read_write` slot on two buffers.
 *
 * @returns The plan; its one read is the `read_write` buffer's word at byte 256
 */
export function createDawnSplitPlan(): DawnPlan {
	const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
	return createDawnPairPlan(
		[
			{ size: 512, usage },
			{ size: 512, usage },
		],
		2,
	)
}

/**
 * Binds `DAWN_ALIAS_CODE`'s `read` slot to the first buffer and its `read_write` slot to the last.
 *
 * @param buffers - Buffer descriptors backing the alias or split plan
 * @param count - Total buffer count (`1` for aliased, `2` for split)
 * @returns Dawn plan wiring both slots and reading back the target word
 */
export function createDawnPairPlan(buffers: readonly DawnBuffer[], count: number): DawnPlan {
	const last = count - 1
	return {
		code: DAWN_ALIAS_CODE,
		layouts: [
			[
				{ type: 'read-only-storage', dynamic: false, minimum: 4 },
				{ type: 'storage', dynamic: false, minimum: 4 },
			],
		],
		buffers,
		groups: [
			{
				layout: 0,
				entries: [
					{ buffer: 0, offset: 0, size: 16 },
					{ buffer: last, offset: 256, size: 16 },
				],
			},
		],
		offsets: [],
		submissions: [
			{
				writes: [{ buffer: 0, offset: 0, words: [41] }],
				dispatches: [{ bound: [{ group: 0, start: 0, length: 0 }], grid: [1, 1, 1] }],
			},
		],
		reads: [{ buffer: last, offset: 256, count: 1 }],
	}
}

/**
 * Infers whether Dawn admitted a plan from its validation scope.
 *
 * @param result - The plan's result
 * @returns `accepted` when the scope held no error; `refused` otherwise
 */
export function inferDawnVerdict(result: Pick<DawnPlanResult, 'error'>): DawnVerdict {
	return result.error === undefined ? 'accepted' : 'refused'
}

/**
 * Describes a plan's verdict as one line the ledger records.
 *
 * @param label - The probe the line names
 * @param result - The plan's result
 * @returns `<label>: accepted`, or `<label>: refused: <error>`
 */
export function describeDawnVerdict(label: string, result: Pick<DawnPlanResult, 'error'>): string {
	return result.error === undefined ? `${label}: accepted` : `${label}: refused: ${result.error}`
}

/**
 * Lists the extensions the probe (a) program renders under, subgroups off and on.
 *
 * @remarks
 * `f16` stays off in both, because no probe fragment carries an `f16` variant.
 */
export const DAWN_ENTRY_EXTENSIONS: Readonly<
	Record<'plain' | 'subgroups', WGSLCore.WGSLRenderOptions>
> = Object.freeze({
	plain: Object.freeze({ extensions: Object.freeze({ f16: false, subgroups: false }) }),
	subgroups: Object.freeze({ extensions: Object.freeze({ f16: false, subgroups: true }) }),
})

/** Declares one buffer a Dawn run creates: its byte size and the `u32` words written at its start. */
export interface DawnSeed {
	readonly size: number
	readonly words: readonly number[]
}

/** Declares one slot range: the run index of its buffer, its byte offset, and its byte size. */
export interface DawnSlot {
	readonly buffer: number
	readonly offset: number
	readonly size: number
}

/** Declares one dispatch: its uniform values and its workgroup counts. */
export interface DawnStep {
	readonly values: Readonly<Record<string, number>>
	readonly grid: WGSLCore.WGSLGrid
}

/** Declares one `queue.writeBuffer` call of `u32` words to a run buffer, made after a batch's first `after` dispatches and before its submission. */
export interface DawnPatch extends DawnWrite {
	readonly after: number
}

/** Declares one `batch.clear` call on a run buffer; an absent offset or size takes the batch's default. */
export interface DawnClear {
	readonly buffer: number
	readonly offset?: number
	readonly size?: number
}

/** Declares one `batch.copy` call between two run buffers. */
export interface DawnCopy {
	readonly source: number
	readonly from: number
	readonly destination: number
	readonly to: number
	readonly size: number
}

/** Declares one batch: its clears, its dispatches, an optional write made while it is open, its copies, then its reads of `u32` words. */
export interface DawnBatch {
	readonly clears?: readonly DawnClear[]
	readonly steps: readonly DawnStep[]
	readonly write?: DawnPatch
	readonly copies?: readonly DawnCopy[]
	readonly reads: readonly DawnRead[]
}

/**
 * Declares a session run as data a page executes through the `@src/core` bundle.
 *
 * @remarks
 * The run creates its buffers, prepares `program`, binds `slots` once, and executes each batch in
 * order. `alias` binds a range set the run expects the statement to refuse.
 */
export interface DawnRun {
	readonly program: WGSLCore.WGSLProgram
	readonly options?: WGSLCore.WGSLSessionOptions
	readonly prepare?: WGSLCore.WGSLPrepareOptions
	readonly buffers: readonly DawnSeed[]
	readonly slots: Readonly<Record<string, DawnSlot>>
	readonly alias?: Readonly<Record<string, DawnSlot>>
	readonly batches: readonly DawnBatch[]
}

/** Holds a caught failure's code, message, and context, as a page can return them. */
export interface DawnFailure {
	readonly code: string
	readonly message: string
	readonly context: Readonly<Record<string, unknown>> | undefined
}

/** Holds one batch's reads, the device calls it made, whether every read resolved to its own `ArrayBuffer`, and its trace when enabled. */
export interface DawnBatchResult {
	readonly reads: ReadonlyArray<readonly number[]>
	readonly calls: readonly string[]
	readonly distinct: boolean
	readonly trace?: WGSLCore.WGSLTraceRecord
}

/** Holds a run's caught failure, its batch results, the session trace when enabled, whether `'timestamp-query'` was active, and the first validation error outside the session's own scopes. */
export interface DawnRunResult {
	readonly failure: DawnFailure | undefined
	readonly batches: readonly DawnBatchResult[]
	readonly trace?: WGSLCore.WGSLTraceRecord
	readonly timestamps: boolean
	readonly error: string | undefined
}

/** Pairs the adapter's native `sin` and `cos` of one angle. */
export interface DawnTrigonometry {
	readonly sine: number
	readonly cosine: number
}

/** Holds the codes each fault contract of a session raised on a device, and what the device did after `destroy`. */
export interface DawnFaults {
	readonly second: string | undefined
	readonly late: string | undefined
	readonly aborted: string | undefined
	readonly discarded: string | undefined
	readonly alias: string | undefined
	readonly status: string
	readonly flight: readonly number[]
	readonly prepare: string | undefined
	readonly batch: string | undefined
	readonly alive: readonly number[]
	readonly calls: readonly string[]
}

/**
 * Creates a proxy over a WebGPU object that logs each method call as `<prefix><name>`.
 *
 * @remarks
 * The device's `queue` logs under `queue.`, an encoder `createCommandEncoder` returns logs under
 * `encoder.`, and a pass `beginComputePass` returns logs under `pass.`. Each call reaches the real
 * object with the real object as `this`. The page installs this function as a global, so it reads
 * nothing from module scope.
 *
 * @param target - The object to count
 * @param log - The log each call appends its name to
 * @param prefix - The prefix of each logged name
 * @returns The counting proxy
 */
export function createDawnCounter<T extends object>(target: T, log: string[], prefix: string): T {
	return new Proxy(target, {
		get: (inner, key) => {
			const value: unknown = Reflect.get(inner, key)
			if (key === 'queue' && typeof value === 'object' && value !== null) {
				return createDawnCounter(value, log, 'queue.')
			}
			if (typeof value !== 'function') return value
			return (...args: readonly unknown[]) => {
				log.push(`${prefix}${String(key)}`)
				const result: unknown = Reflect.apply(value, inner, args)
				const nested =
					key === 'createCommandEncoder' ? 'encoder.' : key === 'beginComputePass' ? 'pass.' : ''
				return nested.length > 0 && typeof result === 'object' && result !== null
					? createDawnCounter(result, log, nested)
					: result
			}
		},
	})
}

/**
 * Reads one buffer of a run by its index.
 *
 * @param buffers - The run's buffers
 * @param index - The run index
 * @returns The buffer; thrown when the run declares none at `index`
 */
export function readDawnBuffer(buffers: readonly GPUBuffer[], index: number): GPUBuffer {
	const buffer = buffers[index]
	if (buffer === undefined) throw new Error(`The run names buffer ${index} of ${buffers.length}.`)
	return buffer
}

/**
 * Creates a run's storage buffers and writes each seed's words at its start.
 *
 * @param core - The `@src/core` namespace
 * @param device - The device that creates the buffers
 * @param seeds - The buffers to create
 * @returns The buffers, in seed order
 */
export function createDawnBuffers(
	core: typeof WGSLCore,
	device: GPUDevice,
	seeds: readonly DawnSeed[],
): readonly GPUBuffer[] {
	const usage = core.WGSL_USAGE.storage | core.WGSL_USAGE.source | core.WGSL_USAGE.destination
	return seeds.map((seed) => {
		const buffer = device.createBuffer({ size: seed.size, usage })
		device.queue.writeBuffer(buffer, 0, Uint32Array.from(seed.words))
		return buffer
	})
}

/**
 * Builds the buffer ranges a statement binds from a run's slots.
 *
 * @param slots - The slots and their ranges
 * @param buffers - The run's buffers
 * @returns One buffer range per slot
 */
export function buildDawnBindings(
	slots: Readonly<Record<string, DawnSlot>>,
	buffers: readonly GPUBuffer[],
): Readonly<Record<string, GPUBufferBinding>> {
	return Object.fromEntries(
		Object.entries(slots).map(([name, slot]) => [
			name,
			{ buffer: readDawnBuffer(buffers, slot.buffer), offset: slot.offset, size: slot.size },
		]),
	)
}

/**
 * Infers the failure a page returns from a caught value.
 *
 * @param core - The `@src/core` namespace
 * @param error - The caught value
 * @returns The code, message, and context of a `WGSLError`, or code `UNKNOWN` with the value's text
 */
export function inferDawnFailure(core: typeof WGSLCore, error: unknown): DawnFailure {
	if (core.isWGSLError(error)) {
		return { code: error.code, message: error.message, context: error.context }
	}
	return { code: 'UNKNOWN', message: String(error), context: undefined }
}

/**
 * Reads the code a synchronous call throws.
 *
 * @param core - The `@src/core` namespace
 * @param call - The call to make
 * @returns The thrown failure's code, or `undefined` when the call returns
 */
export function readDawnCode(core: typeof WGSLCore, call: () => unknown): string | undefined {
	try {
		call()
		return undefined
	} catch (error) {
		return inferDawnFailure(core, error).code
	}
}

/**
 * Reads the code a promise rejects with.
 *
 * @param core - The `@src/core` namespace
 * @param promise - The promise to settle
 * @returns The rejection's code, or `undefined` when the promise fulfills
 */
export async function readDawnRejection(
	core: typeof WGSLCore,
	promise: Promise<unknown>,
): Promise<string | undefined> {
	return promise.then(
		() => undefined,
		(error: unknown) => inferDawnFailure(core, error).code,
	)
}

/**
 * Executes each batch of a run in order on one bound statement.
 *
 * @remarks
 * A batch records its `clears` first. A batch that declares a `write` encodes its first `after`
 * steps, writes the words through the session device's `queue.writeBuffer` while the batch is still
 * open, then encodes the rest. The batch records its `copies` after its steps and before its reads.
 *
 * @param session - The session whose batches run
 * @param binding - The statement's binding
 * @param batches - The batches to execute
 * @param buffers - The run's buffers
 * @param log - The live log of the device's calls
 * @returns Each batch's reads, calls, and read distinctness
 */
export async function executeDawnBatches(
	session: WGSLCore.WGSLSessionInterface,
	binding: WGSLCore.WGSLBinding<WGSLCore.WGSLSlotMap, WGSLCore.WGSLFieldMap>,
	batches: readonly DawnBatch[],
	buffers: readonly GPUBuffer[],
	log: readonly string[],
): Promise<readonly DawnBatchResult[]> {
	const results: DawnBatchResult[] = []
	for (const declared of batches) {
		const mark = log.length
		const batch = session.batch()
		for (const clear of declared.clears ?? []) {
			batch.clear(readDawnBuffer(buffers, clear.buffer), clear.offset, clear.size)
		}
		const split = declared.write?.after ?? declared.steps.length
		for (const step of declared.steps.slice(0, split)) {
			batch.encode(binding, step.values, step.grid)
		}
		if (declared.write !== undefined) {
			const { buffer, offset, words } = declared.write
			const target = readDawnBuffer(buffers, buffer)
			session.device.queue.writeBuffer(target, offset, Uint32Array.from(words))
		}
		for (const step of declared.steps.slice(split)) batch.encode(binding, step.values, step.grid)
		for (const copy of declared.copies ?? []) {
			batch.copy(
				{ buffer: readDawnBuffer(buffers, copy.source), offset: copy.from },
				{ buffer: readDawnBuffer(buffers, copy.destination), offset: copy.to },
				copy.size,
			)
		}
		const reads = declared.reads.map((read) =>
			batch.read(readDawnBuffer(buffers, read.buffer), read.offset, read.count * 4),
		)
		await batch.execute()
		const ranges = await Promise.all(reads)
		results.push({
			reads: ranges.map((range) => [...new Uint32Array(range)]),
			calls: log.slice(mark),
			distinct: new Set(ranges).size === ranges.length,
			...(batch.trace === undefined ? {} : { trace: batch.trace }),
		})
	}
	return results
}

/**
 * Executes a run on a device inside one validation scope and destroys the session and the buffers after it.
 *
 * @param core - The `@src/core` namespace
 * @param device - The device, usually a `createDawnCounter` proxy
 * @param run - The run to execute
 * @param log - The live log of the device's calls
 * @returns The caught failure, each batch's result, and the scope's error
 */
export async function executeDawnProgram(
	core: typeof WGSLCore,
	device: GPUDevice,
	run: DawnRun,
	log: readonly string[],
): Promise<DawnRunResult> {
	device.pushErrorScope('validation')
	const session = core.createWGSLSession(device, run.options)
	const buffers = createDawnBuffers(core, device, run.buffers)
	const outcome = await session
		.prepare(run.program, run.prepare)
		.then((statement) =>
			executeDawnBatches(
				session,
				statement.bind(buildDawnBindings(run.slots, buffers)),
				run.batches,
				buffers,
				log,
			),
		)
		.then(
			(batches) => ({ batches, failure: undefined }),
			(error: unknown) => ({ batches: [], failure: inferDawnFailure(core, error) }),
		)
	await session.destroy()
	const error = await device.popErrorScope()
	for (const buffer of buffers) buffer.destroy()
	return {
		...outcome,
		...(session.trace === undefined ? {} : { trace: session.trace }),
		timestamps: device.features.has('timestamp-query'),
		error: error?.message,
	}
}

/**
 * Drives every fault contract of a session on a device: a second open batch, an encode after submit, an abort with a pending read, an aliased writable slot, and `destroy` with a read in flight.
 *
 * @remarks
 * The run's first step is the dispatch every batch encodes, its `alias` slots are the refused range
 * set, its buffer 0 is the source a raw copy reads after `destroy`, and its buffer 1 is the read
 * target.
 *
 * @param core - The `@src/core` namespace
 * @param device - The device, usually a `createDawnCounter` proxy
 * @param run - The run whose program, buffers, slots, and first step the contracts use
 * @param log - The live log of the device's calls
 * @returns The code each contract raised and what the device did after `destroy`
 */
export async function readDawnFaults(
	core: typeof WGSLCore,
	device: GPUDevice,
	run: DawnRun,
	log: readonly string[],
): Promise<DawnFaults> {
	const session = core.createWGSLSession(device, run.options)
	const buffers = createDawnBuffers(core, device, run.buffers)
	const statement = await session.prepare(run.program)
	const binding = statement.bind(buildDawnBindings(run.slots, buffers))
	const [step] = run.batches.flatMap((batch) => batch.steps)
	if (step === undefined) throw new Error('The fault run declares no step.')
	const source = readDawnBuffer(buffers, 0)
	const target = readDawnBuffer(buffers, 1)
	const first = session.batch()
	const second = readDawnCode(core, () => session.batch())
	first.encode(binding, step.values, step.grid)
	await first.execute()
	const late = readDawnCode(core, () => first.encode(binding, step.values, step.grid))
	const open = session.batch()
	open.encode(binding, step.values, step.grid)
	const pending = readDawnRejection(core, open.read(target, 0, 16))
	open.abort()
	const aborted = await pending
	const discarded = await readDawnRejection(core, open.execute())
	const alias = readDawnCode(core, () =>
		statement.bind(buildDawnBindings(run.alias ?? {}, buffers)),
	)
	const reading = session.batch()
	const inflight = reading.read(target, 0, 16)
	reading.submit()
	const ending = session.destroy()
	const status = session.status
	await ending
	const flight = [...new Uint32Array(await inflight)]
	const prepare = await readDawnRejection(core, session.prepare(run.program))
	const batch = readDawnCode(core, () => session.batch())
	const staging = device.createBuffer({
		size: 16,
		usage: core.WGSL_USAGE.read | core.WGSL_USAGE.destination,
	})
	const encoder = device.createCommandEncoder()
	encoder.copyBufferToBuffer(source, 0, staging, 0, 16)
	device.queue.submit([encoder.finish()])
	await staging.mapAsync(core.WGSL_MAP.read)
	const alive = [...new Uint32Array(staging.getMappedRange())]
	staging.unmap()
	staging.destroy()
	for (const buffer of buffers) buffer.destroy()
	return {
		second,
		late,
		aborted,
		discarded,
		alias,
		status,
		flight,
		prepare,
		batch,
		alive,
		calls: [...log],
	}
}

/** Lists the functions `installDawnScenarios` installs as page globals, each under its own name. */
export const DAWN_PAGE_FUNCTIONS: ReadonlyArray<{
	readonly name: string
	toString(): string
}> = Object.freeze([
	createDawnCounter,
	readDawnBuffer,
	createDawnBuffers,
	buildDawnBindings,
	inferDawnFailure,
	readDawnCode,
	readDawnRejection,
	executeDawnBatches,
	executeDawnProgram,
	readDawnFaults,
])

/**
 * Renders the script that installs each of `DAWN_PAGE_FUNCTIONS` as a global of its own name.
 *
 * @returns The script text
 */
export function renderDawnScenarios(): string {
	return DAWN_PAGE_FUNCTIONS.map(
		(install) => `globalThis[${JSON.stringify(install.name)}] = ${install.toString()};`,
	).join('\n')
}

/**
 * Installs the Dawn scenario functions on a page `createDawnHost` prepared.
 *
 * @param page - The page that receives the globals
 */
export async function installDawnScenarios(page: Page): Promise<void> {
	await page.addScriptTag({ content: renderDawnScenarios() })
}

/**
 * Executes a run on a fresh device the page requests, through a counting proxy.
 *
 * @param page - A page `installDawnScenarios` prepared
 * @param run - The run to execute
 * @param features - The features the device requires. Default: none
 * @returns The run's result
 */
export async function evaluateDawnProgram(
	page: Page,
	run: DawnRun,
	features: readonly GPUFeatureName[] = [],
): Promise<DawnRunResult> {
	return page.evaluate(
		async ({ names, required, text }) => {
			const adapter =
				(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
				(await navigator.gpu.requestAdapter())
			if (adapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
			const device = await adapter.requestDevice({ requiredFeatures: [...required] })
			const core: typeof WGSLCore = Reflect.get(globalThis, names.core)
			const count: typeof createDawnCounter = Reflect.get(globalThis, names.count)
			const scenario: typeof executeDawnProgram = Reflect.get(globalThis, names.scenario)
			const parsed: DawnRun = JSON.parse(text)
			const languages =
				'wgslLanguageFeatures' in navigator.gpu ? [...navigator.gpu.wgslLanguageFeatures] : []
			const input: DawnRun =
				parsed.options?.languages === undefined
					? { ...parsed, options: { ...parsed.options, languages } }
					: parsed
			const log: string[] = []
			const result = await scenario(core, count(device, log, ''), input, log)
			device.destroy()
			return result
		},
		{
			names: {
				core: DAWN_CORE,
				count: createDawnCounter.name,
				scenario: executeDawnProgram.name,
			},
			required: features,
			text: JSON.stringify(run),
		},
	)
}

/**
 * Drives the fault contracts of a run on a fresh device the page requests, through a counting proxy.
 *
 * @param page - A page `installDawnScenarios` prepared
 * @param run - The run `readDawnFaults` reads
 * @returns The fault codes and what the device did after `destroy`
 */
export async function evaluateDawnFaults(page: Page, run: DawnRun): Promise<DawnFaults> {
	return page.evaluate(
		async ({ names, text }) => {
			const adapter =
				(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
				(await navigator.gpu.requestAdapter())
			if (adapter === null) throw new Error('navigator.gpu.requestAdapter() resolved null.')
			const device = await adapter.requestDevice()
			const core: typeof WGSLCore = Reflect.get(globalThis, names.core)
			const count: typeof createDawnCounter = Reflect.get(globalThis, names.count)
			const scenario: typeof readDawnFaults = Reflect.get(globalThis, names.scenario)
			const input: DawnRun = JSON.parse(text)
			const log: string[] = []
			const result = await scenario(core, count(device, log, ''), input, log)
			device.destroy()
			return result
		},
		{
			names: { core: DAWN_CORE, count: createDawnCounter.name, scenario: readDawnFaults.name },
			text: JSON.stringify(run),
		},
	)
}

/**
 * Creates a run that dispatches a single-slot primitive program once over 64 seeded words and reads them back.
 *
 * @param program - The program, whose one slot is `values` and whose uniform is `scratch`
 * @param words - The words the slot starts with
 * @param grid - The dispatch's workgroup counts
 * @param length - The `scratch.length` value
 * @returns The run; its one read is the slot's first `words.length` words, at least 6
 */
export function createDawnPrimitiveRun(
	program: WGSLCore.WGSLProgram,
	words: readonly number[],
	grid: WGSLCore.WGSLGrid,
	length: number,
): DawnRun {
	return {
		program,
		buffers: [{ size: 256, words }],
		slots: { values: { buffer: 0, offset: 0, size: 256 } },
		batches: [
			{
				steps: [{ values: { length }, grid }],
				reads: [{ buffer: 0, offset: 0, count: Math.max(6, words.length) }],
			},
		],
	}
}

/**
 * Creates a run that dispatches a single-slot probe program once over a seeded values slot of `size` bytes and reads the whole slot back.
 *
 * @param program - The program, whose one slot is `values` and whose uniform is `scratch`
 * @param words - The words the slot starts with
 * @param grid - The dispatch's workgroup counts
 * @param length - The `scratch.length` value
 * @param size - The slot's byte size, a multiple of 4
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is every word of the slot
 */
export function createDawnProbeRun(
	program: WGSLCore.WGSLProgram,
	words: readonly number[],
	grid: WGSLCore.WGSLGrid,
	length: number,
	size: number,
	subgroups: boolean,
): DawnRun {
	return {
		program,
		options: { extensions: { subgroups } },
		buffers: [{ size, words }],
		slots: { values: { buffer: 0, offset: 0, size } },
		batches: [
			{
				steps: [{ values: { length }, grid }],
				reads: [{ buffer: 0, offset: 0, count: size / 4 }],
			},
		],
	}
}

/**
 * Creates a run that writes the native `sin` and `cos` of up to 64 angles through no `@src/core` fragment.
 *
 * @param angles - The angles in radians, at most 64
 * @returns The run; its one read holds the angles, their `sin` values, and their `cos` values, each `angles.length` words
 */
export function createDawnTrigonometryRun(angles: readonly number[]): DawnRun {
	return createDawnProbeRun(
		WGSL_TRIGONOMETRY_PROGRAM,
		computeWGSLWords(angles),
		[1, 1, 1],
		angles.length,
		1024,
		false,
	)
}

/**
 * Reads the adapter's native `sin` and `cos`, so a case can measure the error a helper inherits from them.
 *
 * @param page - A page `installDawnScenarios` prepared
 * @param angles - The angles in radians, at most 64
 * @returns The native values in angle order; thrown when the run fails
 */
export async function readDawnTrigonometry(
	page: Page,
	angles: readonly number[],
): Promise<readonly DawnTrigonometry[]> {
	const result = await evaluateDawnProgram(page, createDawnTrigonometryRun(angles))
	const words = result.batches[0]?.reads[0]
	if (result.failure !== undefined || result.error !== undefined || words === undefined) {
		throw new Error(
			`The native trigonometry run failed: ${result.failure?.message ?? result.error ?? 'no read'}.`,
		)
	}
	const sines = computeWGSLFloats(words.slice(angles.length, angles.length * 2))
	const cosines = computeWGSLFloats(words.slice(angles.length * 2, angles.length * 3))
	return angles.map((_, index) => ({
		sine: sines[index] ?? Number.NaN,
		cosine: cosines[index] ?? Number.NaN,
	}))
}

/** Holds the `WGSL_PLACE` run: a `[3, 2, 1]` grid of one-invocation workgroups writes places 0 to 5 as 1 to 6. */
export const DAWN_PLACE_RUN: DawnRun = createDawnPrimitiveRun(WGSL_PLACE_PROGRAM, [], [3, 2, 1], 6)

/** Holds the `WGSL_SUM` run over the order-sensitive `WGSL_SUM_WORDS`. */
export const DAWN_SUM_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_SUM_PROGRAM,
	WGSL_SUM_WORDS,
	[1, 1, 1],
	64,
)

/** Holds the `WGSL_PEAK` run over the first 64 of `WGSL_PEAK_VALUES`. */
export const DAWN_PEAK_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_PEAK_PROGRAM,
	computeWGSLWords(WGSL_PEAK_VALUES.slice(0, 64)),
	[1, 1, 1],
	64,
)

/** Holds the `WGSL_HALF` run over the half words of `WGSL_HALF_CASES`. */
export const DAWN_HALF_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_HALF_PROGRAM,
	WGSL_HALF_CASES.map(([half]) => half),
	[1, 1, 1],
	WGSL_HALF_CASES.length,
)

/** Holds the barrier run: a `[3, 1, 1]` grid with `shape.count` 2, so places 0 and 1 write 1 and 2 loop passes and place 2 returns before its barriers, leaving its seeded 99. */
export const DAWN_BARRIER_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_BARRIER_PROGRAM,
	[7, 7, 99],
	[3, 1, 1],
	2,
)

/** Holds the divergent run: `WGSL_DIVERGENT_PROGRAM`, which the compiler refuses for a barrier past a non-uniform return. */
export const DAWN_DIVERGENT_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_DIVERGENT_PROGRAM,
	[],
	[1, 1, 1],
	2,
)

/** Holds the pointer run: `WGSL_POINTER_PROGRAM` over `WGSL_SUM_VALUES`, whose workgroup total 2080 reaches every value through the `ptr<workgroup, f32>`. */
export const DAWN_POINTER_RUN: DawnRun = createDawnPrimitiveRun(
	WGSL_POINTER_PROGRAM,
	computeWGSLWords(WGSL_SUM_VALUES),
	[1, 1, 1],
	64,
)

/**
 * Holds the slice run: one batch clears a work buffer and a readout buffer, dispatches `WGSL_SLICE_PROGRAM` twice into words 0 to 3 and 32 to 35 of the work buffer, copies three 16-byte work slices into one contiguous readout range, and reads it once.
 *
 * @remarks
 * Both buffers start filled with nonzero words. The read holds `100` to `103`, `200` to `203`, the
 * cleared work words 4 to 7, and the readout's own cleared words 12 to 15, so every zero proves a
 * clear and every nonzero word proves a copy of a dispatch's slice.
 */
export const DAWN_SLICE_RUN: DawnRun = {
	program: WGSL_SLICE_PROGRAM,
	buffers: [
		{ size: 256, words: Array.from({ length: 64 }, () => 0xeeee_eeee) },
		{ size: 256, words: Array.from({ length: 64 }, () => 0xdddd_dddd) },
	],
	slots: { destination: { buffer: 0, offset: 0, size: 256 } },
	batches: [
		{
			clears: [{ buffer: 0 }, { buffer: 1, offset: 0, size: 256 }],
			steps: [
				{ values: { base: 0, value: 100 }, grid: [1, 1, 1] },
				{ values: { base: 32, value: 200 }, grid: [1, 1, 1] },
			],
			copies: [
				{ source: 0, from: 0, destination: 1, to: 0, size: 16 },
				{ source: 0, from: 128, destination: 1, to: 16, size: 16 },
				{ source: 0, from: 16, destination: 1, to: 32, size: 16 },
			],
			reads: [{ buffer: 1, offset: 0, count: 16 }],
		},
	],
}

/**
 * Creates the diamond run: `WGSL_DIAMOND_PROGRAM` over `WGSL_DIAMOND_HALVES` with an extension switch.
 *
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is the 64 destination words
 */
export function createDawnDiamondRun(subgroups: boolean): DawnRun {
	return {
		program: WGSL_DIAMOND_PROGRAM,
		options: { extensions: { subgroups } },
		buffers: [
			{ size: 256, words: WGSL_DIAMOND_HALVES },
			{ size: 256, words: [] },
		],
		slots: {
			source: { buffer: 0, offset: 0, size: 256 },
			destination: { buffer: 1, offset: 0, size: 256 },
		},
		batches: [
			{
				steps: [{ values: { count: 64 }, grid: [1, 1, 1] }],
				reads: [{ buffer: 1, offset: 0, count: 64 }],
			},
		],
	}
}

/**
 * Creates the composed run: `WGSL_COMPOSED_PROGRAM` over `WGSL_PEAK_VALUES` in 2 workgroups with an extension switch.
 *
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is the 2 workgroup maxima
 */
export function createDawnComposedRun(subgroups: boolean): DawnRun {
	return {
		program: WGSL_COMPOSED_PROGRAM,
		options: { extensions: { subgroups } },
		buffers: [
			{ size: 512, words: computeWGSLWords(WGSL_PEAK_VALUES) },
			{ size: 256, words: [] },
		],
		slots: {
			source: { buffer: 0, offset: 0, size: 512 },
			destination: { buffer: 1, offset: 0, size: 256 },
		},
		batches: [
			{
				steps: [{ values: { count: 128 }, grid: [2, 1, 1] }],
				reads: [{ buffer: 1, offset: 0, count: 2 }],
			},
		],
	}
}

/**
 * Creates an accumulating run of `WGSL_ADD_PROGRAM`: each batch's steps add their counts to word 0.
 *
 * @param batches - The counts of each batch's dispatches
 * @param options - The session options
 * @returns The run; every batch but the last reads nothing, and the last reads word 0
 */
export function createDawnAddRun(
	batches: ReadonlyArray<readonly number[]>,
	options: WGSLCore.WGSLSessionOptions,
): DawnRun {
	const last = batches.length - 1
	return {
		program: WGSL_ADD_PROGRAM,
		options,
		buffers: [{ size: 256, words: [0] }],
		slots: { destination: { buffer: 0, offset: 0, size: 256 } },
		batches: batches.map((counts, index): DawnBatch => ({
			steps: counts.map((count): DawnStep => ({ values: { count }, grid: [1, 1, 1] })),
			reads: index === last ? [{ buffer: 0, offset: 0, count: 1 }] : [],
		})),
	}
}

/** Holds the steady run: 1 warm dispatch, 100 warm dispatches in one batch, then a read batch; word 0 ends at 101. */
export const DAWN_STEADY_RUN: DawnRun = createDawnAddRun(
	[[1], Array.from({ length: 100 }, () => 1), []],
	{},
)

/** Holds the flush run: 10 dispatches adding 1 to 10 through a 512-byte slab; word 0 ends at 55. */
export const DAWN_FLUSH_RUN: DawnRun = createDawnAddRun(
	[Array.from({ length: 10 }, (_, index) => index + 1)],
	{ uniform: { size: 512 } },
)

/**
 * Holds the long run: 300 dispatches adding 1 to 300 through a 32,768-byte slab; word 0 ends at 45150.
 *
 * @remarks
 * At a 256-byte alignment the slab holds 128 dispatches, so the batch flushes twice and submits a
 * third time.
 */
export const DAWN_LONG_RUN: DawnRun = createDawnAddRun(
	[Array.from({ length: 300 }, (_, index) => index + 1)],
	{ uniform: { size: 32_768 } },
)

/**
 * Creates a write run: one batch of `WGSL_ADD_PROGRAM` dispatches whose `queue.writeBuffer` of word 0 is made while the batch is open.
 *
 * @param counts - The counts the batch's dispatches add to word 0
 * @param after - The dispatches the batch encodes before the write
 * @param words - The words the write puts at the start of the buffer
 * @param size - The session's uniform size in bytes
 * @returns The run; its one read is word 0
 */
export function createDawnWriteRun(
	counts: readonly number[],
	after: number,
	words: readonly number[],
	size: number,
): DawnRun {
	return {
		program: WGSL_ADD_PROGRAM,
		options: { uniform: { size } },
		buffers: [{ size: 256, words: [0] }],
		slots: { destination: { buffer: 0, offset: 0, size: 256 } },
		batches: [
			{
				steps: counts.map((count): DawnStep => ({ values: { count }, grid: [1, 1, 1] })),
				write: { buffer: 0, offset: 0, words, after },
				reads: [{ buffer: 0, offset: 0, count: 1 }],
			},
		],
	}
}

/**
 * Holds the open-batch write run: the batch encodes a dispatch adding 5, the write puts 100 in word 0, and the submission follows.
 *
 * @remarks
 * The queue runs the write before the submission, so the dispatch reads 100 and word 0 ends at 105.
 */
export const DAWN_WRITE_RUN: DawnRun = createDawnWriteRun([5], 1, [100], 65_536)

/**
 * Holds the flushed write run: a 512-byte slab submits the first 2 of 4 dispatches adding 1 when the third is encoded, then the write puts 100 in word 0.
 *
 * @remarks
 * The queue runs the flushed dispatches, then the write, then the last 2 dispatches, so word 0 ends
 * at 102.
 */
export const DAWN_REWRITE_RUN: DawnRun = createDawnWriteRun([1, 1, 1, 1], 3, [100], 512)

/** Holds the pool run: 2 batches that each read 4 distinct 64-byte ranges of words 1 to 64. */
export const DAWN_POOL_RUN: DawnRun = {
	program: WGSL_ADD_PROGRAM,
	buffers: [
		{ size: 256, words: Array.from({ length: 64 }, (_, index) => index + 1) },
		{ size: 256, words: [] },
	],
	slots: { destination: { buffer: 1, offset: 0, size: 256 } },
	batches: [0, 1].map((): DawnBatch => ({
		steps: [],
		reads: [0, 64, 128, 192].map((offset) => ({ buffer: 0, offset, count: 16 })),
	})),
}

/** Holds the broken run: `WGSL_BROKEN_PROGRAM`, which the compiler refuses before any batch. */
export const DAWN_BROKEN_RUN: DawnRun = {
	program: WGSL_BROKEN_PROGRAM,
	buffers: [{ size: 256, words: [] }],
	slots: { destination: { buffer: 0, offset: 0, size: 256 } },
	batches: [],
}

/**
 * Holds the fault run: `WGSL_COPY_PROGRAM` copies 41 from buffer 0 into buffer 1, and its alias binds
 * both slots to buffer 0 over disjoint ranges.
 */
export const DAWN_FAULT_RUN: DawnRun = {
	program: WGSL_COPY_PROGRAM,
	buffers: [
		{ size: 512, words: [41] },
		{ size: 256, words: [] },
	],
	slots: {
		source: { buffer: 0, offset: 0, size: 256 },
		destination: { buffer: 1, offset: 0, size: 256 },
	},
	alias: {
		source: { buffer: 0, offset: 0, size: 16 },
		destination: { buffer: 0, offset: 256, size: 16 },
	},
	batches: [{ steps: [{ values: { count: 1 }, grid: [1, 1, 1] }], reads: [] }],
}

/** Holds the `WGSL_BYTES` run over `WGSL_BYTES_WORDS`; its read holds the 9 regions `WGSL_BYTES_PROGRAM` writes. */
export const DAWN_BYTES_RUN: DawnRun = createDawnProbeRun(
	WGSL_BYTES_PROGRAM,
	WGSL_BYTES_WORDS,
	[1, 1, 1],
	WGSL_BYTES_WORDS.length,
	1024,
	false,
)

/** Holds the `WGSL_BFLOAT` run over `WGSL_BFLOAT_WORDS`; its read holds the 3 regions `WGSL_BFLOAT_PROGRAM` writes. */
export const DAWN_BFLOAT_RUN: DawnRun = createDawnProbeRun(
	WGSL_BFLOAT_PROGRAM,
	WGSL_BFLOAT_WORDS,
	[1, 1, 1],
	WGSL_BFLOAT_WORDS.length,
	1024,
	false,
)

/** Holds the `WGSL_FLOAT` run over `WGSL_FLOAT_WORDS`; its read holds the 4 regions `WGSL_FLOAT_PROGRAM` writes. */
export const DAWN_FLOAT_RUN: DawnRun = createDawnProbeRun(
	WGSL_FLOAT_PROGRAM,
	WGSL_FLOAT_WORDS,
	[1, 1, 1],
	WGSL_FLOAT_WORDS.length,
	1024,
	false,
)

/** Holds the `WGSL_MATH` run over `WGSL_MATH_VALUES`; its read holds the 5 regions `WGSL_MATH_PROGRAM` writes. */
export const DAWN_MATH_RUN: DawnRun = createDawnProbeRun(
	WGSL_MATH_PROGRAM,
	computeWGSLWords(WGSL_MATH_VALUES),
	[1, 1, 1],
	WGSL_MATH_VALUES.length,
	1024,
	false,
)

/** Holds the `OnlineExp` run: words 0 to 2 hold `2`, `2`, and `3`, and words 4 to 15 receive the 6 states. */
export const DAWN_ONLINE_RUN: DawnRun = createDawnProbeRun(
	WGSL_ONLINE_PROGRAM,
	computeWGSLWords([2, 2, 3]),
	[1, 1, 1],
	0,
	256,
	false,
)

/** Holds the partitioned width-32 reduction run over `WGSL_ROW_WORDS`; its read holds each word's row total. */
export const DAWN_ROW_RUN: DawnRun = createDawnProbeRun(
	WGSL_ROW_PROGRAM,
	WGSL_ROW_WORDS,
	[1, 1, 1],
	256,
	1024,
	false,
)

/**
 * Creates the join run: one workgroup per `WGSL_JOIN_CASES` row, its flags first, then zeroed votes, then marks seeded with `WGSL_JOIN_SEED`.
 *
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is every word of the 2048-byte slot
 */
export function createDawnJoinRun(subgroups: boolean): DawnRun {
	const count = WGSL_JOIN_CASES.length
	return createDawnProbeRun(
		WGSL_JOIN_PROGRAM,
		[
			...WGSL_JOIN_CASES.flat(),
			...Array.from({ length: count * 2 }, () => 0),
			...Array.from({ length: count }, () => WGSL_JOIN_SEED),
		],
		[count, 1, 1],
		count,
		2048,
		subgroups,
	)
}

/** Holds the split run: `WGSL_SPLIT_PROGRAM`, which the compiler refuses inside its `splitBarrier` fragment. */
export const DAWN_SPLIT_RUN: DawnRun = createDawnPrimitiveRun(WGSL_SPLIT_PROGRAM, [], [1, 1, 1], 64)

/** Holds the gated run: `WGSL_GATED_PROGRAM`, which the compiler refuses inside its entry. */
export const DAWN_GATED_RUN: DawnRun = createDawnPrimitiveRun(WGSL_GATED_PROGRAM, [], [1, 1, 1], 64)

/**
 * Creates the 64-invocation mega-link run: `WGSL_MEGA_PROGRAM` over one workgroup, which writes 64 to each of its 64 words.
 *
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is the 64 words
 */
export function createDawnMegaRun(subgroups: boolean): DawnRun {
	return createDawnProbeRun(WGSL_MEGA_PROGRAM, [], [1, 1, 1], 64, 256, subgroups)
}

/**
 * Creates the 256-invocation mega-link run: `WGSL_WIDE_PROGRAM` over one workgroup, which writes 32 to each of its 256 words.
 *
 * @param subgroups - If `true`, leaves `subgroups` on; if `false`, switches it off
 * @returns The run; its one read is the 256 words
 */
export function createDawnWideRun(subgroups: boolean): DawnRun {
	return createDawnProbeRun(WGSL_WIDE_PROGRAM, [], [1, 1, 1], 256, 1024, subgroups)
}
