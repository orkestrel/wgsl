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

/** Names the page URL each `service:dawn` probe loads; a fulfilled route serves it, so it is a secure context with no server. */
export const DAWN_PAGE_URL = 'https://dawn.test/'

/** Lists the Chromium arguments a `service:dawn` launch passes, so headless Chromium exposes a WebGPU adapter. */
export const DAWN_ARGUMENTS: readonly string[] = Object.freeze(['--enable-unsafe-webgpu'])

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
 * @param environment - The process environment carrying the operator overrides
 * @returns Headless launch options carrying `DAWN_ARGUMENTS`
 */
export function resolveDawnLaunch(environment: NodeJS.ProcessEnv): LaunchOptions {
	const args = [...DAWN_ARGUMENTS]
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
	const browser = await chromium.launch(resolveDawnLaunch(environment))
	try {
		const page = await browser.newPage()
		await page.route(DAWN_PAGE_URL, (route) =>
			route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>dawn</title>' }),
		)
		await page.goto(DAWN_PAGE_URL)
		const adapter = await page.evaluate(async () => {
			if (!('gpu' in navigator)) return undefined
			const found = await navigator.gpu.requestAdapter()
			if (found === null) return undefined
			return {
				vendor: found.info.vendor,
				architecture: found.info.architecture,
				features: [...found.features].toSorted(),
				subgroups: {
					supported: found.features.has('subgroups'),
					minimum: found.info.subgroupMinSize,
					maximum: found.info.subgroupMaxSize,
				},
			}
		})
		if (adapter === undefined) {
			throw new Error(
				`Chromium exposes no WebGPU adapter at ${DAWN_PAGE_URL} with ${DAWN_ARGUMENTS.join(' ')}: navigator.gpu is absent or requestAdapter() resolved null. Set PLAYWRIGHT_EXECUTABLE_PATH or PLAYWRIGHT_CHANNEL to a Chromium whose GPU process starts on this host.`,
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
		const adapter = await navigator.gpu.requestAdapter()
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
			const adapter = await navigator.gpu.requestAdapter()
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
			const code = wgsl.renderWGSLProgram(program, { f16: false, subgroups: false })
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
 * Both fragments take the `Invocation` struct by value. The entry's workgroup size is `[4, 1, 1]`,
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
			'fn place(invocation: Invocation) -> u32 {\n\treturn invocation.local_invocation_index + (invocation.workgroup_id.x + invocation.workgroup_id.y * invocation.num_workgroups.x) * 4u;\n}',
	})
	const lane = createWGSLFragment({
		name: 'lane',
		source: 'fn lane(invocation: Invocation) -> u32 {\n\treturn 0u;\n}',
		variant: {
			extension: 'subgroups',
			source:
				'fn lane(invocation: Invocation) -> u32 {\n\treturn (invocation.subgroup_size << 16u) | invocation.subgroup_invocation_id;\n}',
		},
	})
	return createWGSLProgram({
		name: 'entry',
		entry: {
			name: 'main',
			size: [4, 1, 1],
			source:
				'\tlet index = place(invocation);\n\tif (index < shape.count) {\n\t\tdestination[index] = index + 1u;\n\t\tlanes[index] = lane(invocation);\n\t}',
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

// Holds `DAWN_COPY_CODE` over a 16-byte uniform at a static offset and two storage ranges.
function createDawnCopyPlan(submissions: readonly DawnSubmission[]): DawnPlan {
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

// Dispatches the copy into storage group `target` with the uniform group at its static offset.
function createDawnCopyDispatch(target: number): DawnDispatch {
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

// Binds `DAWN_ALIAS_CODE`'s `read` slot to the first buffer and its `read_write` slot to the last.
function createDawnPairPlan(buffers: readonly DawnBuffer[], count: number): DawnPlan {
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
	Record<'plain' | 'subgroups', Readonly<Record<WGSLCore.WGSLExtension, boolean>>>
> = Object.freeze({
	plain: Object.freeze({ f16: false, subgroups: false }),
	subgroups: Object.freeze({ f16: false, subgroups: true }),
})
