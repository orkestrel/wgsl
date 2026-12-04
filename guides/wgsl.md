# WGSL

> Typed WGSL compute declarations, fragment linking, and prepared batch execution on a borrowed `GPUDevice`.

`@orkestrel/wgsl` declares WGSL compute programs in TypeScript and links WGSL text an author wrote.
`createWGSLStruct` lays out a uniform struct of `u32`, `i32`, and `f32` members and renders its
`struct` declaration. `createWGSLFragment` wraps a named piece of WGSL text with the fragments it
calls, and an optional variant body that replaces it when an extension is active.
`createWGSLProgram` declares one compute entry point with its storage slots and its uniform, and
links every fragment the entry reaches, each once, in dependency order. `renderWGSLProgram` turns
the program into the WGSL text a device compiles. `WGSLSlab` packs each dispatch's uniform values
at the device's offset alignment and uploads them in one `queue.writeBuffer` call.

The package generates four kinds of text and no other: the uniform `struct` declaration, the
`@group` and `@binding` lines, the `enable` directives, and the entry declaration with its
`Invocation` input struct. Every fragment body and entry body reaches the compiler unchanged, and
the compiler is the only WGSL parser. `src/core` reads no host global: the device arrives as an
argument, and `WGSL_USAGE`, `WGSL_MAP`, and `WGSL_STAGE` mirror the WebGPU bit values the
TypeScript library declares only as types. The source is [`src/core`](../src/core).

`createWGSLSession` borrows a device and returns a `WGSLSession`. `prepare` compiles a program
once per rendered text and returns a `WGSLStatement`, whose `bind` caches one storage bind group
per set of slot ranges. `batch` opens the session's one `WGSLBatch`, which keeps a compute pass open between reads and
flushes, flushes when the slab is full, copies `read` ranges into pooled staging buffers, and
submits the remaining commands together. `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, and `WGSL_HALF` are
fragments a program can use as written. The session never requests or destroys the device.

## Surface

Every table uses `Name | Kind | Signature | Summary`, in that order.

### Types

The declarations every factory and class conforms to, from [`types.ts`](../src/core/types.ts).

| Name                     | Kind      | Signature                                                                                  | Summary                                                                                                                                        |
| ------------------------ | --------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `WGSLErrorCode`          | type      | `(typeof WGSL_ERROR_CODES)[number]`                                                        | Names the condition a `WGSLError` reports.                                                                                                     |
| `WGSLErrorOptions`       | interface | `{ code, context?, cause? }`                                                               | Configures one WGSL failure's condition, optional context, and optional cause.                                                                 |
| `WGSLScalar`             | type      | `(typeof WGSL_SCALARS)[number]`                                                            | Names a scalar type a uniform struct member holds.                                                                                             |
| `WGSLAccess`             | type      | `(typeof WGSL_ACCESSES)[number]`                                                           | Names the access mode of a storage slot.                                                                                                       |
| `WGSLExtension`          | type      | `keyof typeof WGSL_EXTENSIONS`                                                             | Names a WGSL extension a fragment variant can enable.                                                                                          |
| `WGSLGrid`               | type      | `readonly [x: number, y: number, z: number]`                                               | Holds a count on each of the x, y, and z axes: a workgroup size or a dispatch's workgroup counts.                                              |
| `WGSLFieldMap`           | type      | `Readonly<Record<string, WGSLScalar>>`                                                     | Maps each uniform struct field name to its scalar type, in declaration order.                                                                  |
| `WGSLValueMap`           | type      | `{ readonly [K in keyof F]: number; }`                                                     | Maps each field of a uniform struct to the number one dispatch writes for it.                                                                  |
| `WGSLMember`             | interface | `{ name, element, word }`                                                                  | Describes one uniform struct member: its name, its scalar type, and its offset in 32-bit words.                                                |
| `WGSLStruct`             | interface | `{ name, fields, size, offsets, members, source }`                                         | Describes a uniform struct: its fields, its byte layout, and its rendered WGSL declaration.                                                    |
| `WGSLVariant`            | interface | `{ extension, source }`                                                                    | Describes a fragment body that replaces the default body when its extension is active.                                                         |
| `WGSLFragment`           | interface | `{ name, source, uses, variant? }`                                                         | Describes a named piece of author-written WGSL text and the fragments it uses.                                                                 |
| `WGSLFragmentInput`      | interface | `{ name, source, uses?, variant? }`                                                        | Carries the input `createWGSLFragment` builds a fragment from.                                                                                 |
| `WGSLSlot`               | interface | `{ access, element }`                                                                      | Declares one storage slot of a program: its access mode and its array element type.                                                            |
| `WGSLSlotMap`            | type      | `Readonly<Record<string, WGSLSlot>>`                                                       | Maps each storage slot name of a program to its declaration, in binding order.                                                                 |
| `WGSLEntry`              | interface | `{ name, size, source }`                                                                   | Declares a program's compute entry point: its function name, its workgroup size, and its body.                                                 |
| `WGSLUniform`            | interface | `{ name, struct }`                                                                         | Declares a program's uniform: the variable name its text reads and the struct it holds.                                                        |
| `WGSLProgram`            | interface | `{ name, entry, slots, uniform, fragments }`                                               | Describes one compute program: its entry point, its slots, its uniform, and its linked fragments.                                              |
| `WGSLProgramInput`       | interface | `{ name, entry, slots, uniform, uses? }`                                                   | Carries the input `createWGSLProgram` builds a program from.                                                                                   |
| `WGSLSessionStatus`      | type      | `'open' \| 'failed' \| 'destroyed'`                                                        | Names the lifecycle status of a session.                                                                                                       |
| `WGSLBatchStatus`        | type      | `'open' \| 'submitted' \| 'aborted'`                                                       | Names the lifecycle status of a batch.                                                                                                         |
| `WGSLSessionOptions`     | interface | `{ extensions?, uniform? }`                                                                | Configures a session's extensions and its uniform slab.                                                                                        |
| `WGSLSessionInterface`   | interface | `{ device, extensions, status, prepare(), batch(), destroy() }`                            | Prepares programs on a borrowed device and opens batches of dispatches.                                                                        |
| `WGSLBinding`            | interface | `{ statement, group }`                                                                     | Holds a statement's storage bind group for one set of slot buffers.                                                                            |
| `WGSLBindingNode`        | interface | `{ next, binding }`                                                                        | Holds one level of a statement's bind cache: the next level for each slot's buffer, offset, and size, and the binding a complete path reaches. |
| `WGSLStatementInterface` | interface | `{ program, pipeline, uniform, bind(), execute() }`                                        | Runs one prepared program on its session's device.                                                                                             |
| `WGSLStatementOptions`   | interface | `{ program, pipeline, layout, uniform }`                                                   | Configures a statement: its program, its compute pipeline, its storage bind-group layout, and its uniform bind group.                          |
| `WGSLBatchInterface`     | interface | `{ submitted, encode(), read(), submit(), execute(), abort() }`                            | Records dispatches and buffer reads into one submission.                                                                                       |
| `WGSLRead`               | type      | `readonly [ staging: GPUBuffer, size: number, result: PromiseWithResolvers<ArrayBuffer> ]` | Holds one read a batch recorded: the staging buffer its copy lands in, its byte count, and the caller's promise.                               |
| `WGSLBatchOptions`       | interface | `{ slab, check, lease, restore, release, fail, track }`                                    | Configures a batch: the session's slab and the session hooks the batch reports its lifecycle to.                                               |
| `WGSLSlabOptions`        | interface | `{ buffer, capacity }`                                                                     | Configures a uniform slab: the uniform buffer it uploads to and its byte capacity.                                                             |
| `WGSLSlabInterface`      | interface | `{ capacity, used, write(), upload(), clear() }`                                           | Packs each dispatch's uniform values at aligned offsets and uploads them in one write.                                                         |

### Constants

The frozen code lists, extension map, WebGPU bit mirrors, and slab default, from
[`constants.ts`](../src/core/constants.ts).

| Name                | Kind  | Signature                                                                                                                                                                                   | Summary                                                                                                    |
| ------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `WGSL_ERROR_CODES`  | const | `readonly ["ARGUMENT", "COMPILE", "VALIDATION", "LIMIT", "HOST", "DESTROYED", "ABORT"]`                                                                                                     | Lists the condition codes a `WGSLError` carries.                                                           |
| `WGSL_ERROR_BRAND`  | const | `unique symbol`                                                                                                                                                                             | Keys the global brand a `WGSLError` carries, so another installed copy recognizes it.                      |
| `WGSL_SCALARS`      | const | `readonly ["u32", "i32", "f32"]`                                                                                                                                                            | Lists the scalar types a uniform struct member can hold.                                                   |
| `WGSL_ACCESSES`     | const | `readonly ["read", "read_write"]`                                                                                                                                                           | Lists the access modes a storage slot can declare.                                                         |
| `WGSL_EXTENSIONS`   | const | `Readonly<{ readonly f16: 'shader-f16'; readonly subgroups: 'subgroups'; }>`                                                                                                                | Maps each WGSL extension a fragment variant can enable to the device feature that admits it.               |
| `WGSL_USAGE`        | const | `Readonly<{ readonly read: 1; readonly write: 2; readonly source: 4; readonly destination: 8; readonly uniform: 64; readonly storage: 128; readonly indirect: 256; readonly query: 512; }>` | Mirrors the WebGPU `GPUBufferUsage` bit values under one-word members.                                     |
| `WGSL_MAP`          | const | `Readonly<{ readonly read: 1; readonly write: 2; }>`                                                                                                                                        | Mirrors the WebGPU `GPUMapMode` bit values under one-word members.                                         |
| `WGSL_STAGE`        | const | `Readonly<{ readonly compute: 4; }>`                                                                                                                                                        | Mirrors the WebGPU `GPUShaderStage` bit value of the compute stage.                                        |
| `WGSL_UNIFORM_SIZE` | const | `65536`                                                                                                                                                                                     | Holds the default byte capacity of a session's uniform slab.                                               |
| `WGSL_PLACE`        | const | `WGSLFragment`                                                                                                                                                                              | Holds the fragment that reads a workgroup's two-axis index from the entry input struct.                    |
| `WGSL_SUM`          | const | `WGSLFragment`                                                                                                                                                                              | Holds the fragment that sums one `f32` value from each invocation of a 64-invocation workgroup.            |
| `WGSL_PEAK`         | const | `WGSLFragment`                                                                                                                                                                              | Holds the fragment that finds the largest `f32` value across the invocations of a 64-invocation workgroup. |
| `WGSL_HALF`         | const | `WGSLFragment`                                                                                                                                                                              | Holds the fragment that widens the IEEE 754 half-precision bits in the low 16 bits of a `u32` to an `f32`. |

### Errors

The coded error and its cross-copy guard, from [`errors.ts`](../src/core/errors.ts).

| Name          | Kind     | Signature                                                       | Summary                                                 |
| ------------- | -------- | --------------------------------------------------------------- | ------------------------------------------------------- |
| `WGSLError`   | class    | `new (message: string, options: WGSLErrorOptions) => WGSLError` | Reports one WGSL failure under a stable condition code. |
| `isWGSLError` | function | `(value: unknown) => value is WGSLError`                        | Checks whether an unknown value is a WGSL error.        |

### Validators

The total guards the factories read, from [`validators.ts`](../src/core/validators.ts).

| Name              | Kind     | Signature                                    | Summary                                                                           |
| ----------------- | -------- | -------------------------------------------- | --------------------------------------------------------------------------------- |
| `isWGSLScalar`    | function | `(value: unknown) => value is WGSLScalar`    | Checks whether a value names a scalar type a uniform struct member can hold.      |
| `isWGSLAccess`    | function | `(value: unknown) => value is WGSLAccess`    | Checks whether a value names a storage slot access mode.                          |
| `isWGSLExtension` | function | `(value: unknown) => value is WGSLExtension` | Checks whether a value names a WGSL extension a fragment variant can enable.      |
| `isWGSLGrid`      | function | `(value: unknown) => value is WGSLGrid`      | Checks whether a value holds a positive safe integer count on each of three axes. |

### Helpers

The linker, the renderer, and the dispatch arithmetic, from [`helpers.ts`](../src/core/helpers.ts).

| Name                   | Kind     | Signature                                                                                | Summary                                                                                          |
| ---------------------- | -------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `collectWGSLFragments` | function | `(roots: readonly WGSLFragment[]) => readonly WGSLFragment[]`                            | Collects every fragment the roots reach, each once, in dependency order.                         |
| `renderWGSLProgram`    | function | `(program: WGSLProgram, extensions: Readonly<Record<WGSLExtension, boolean>>) => string` | Renders a program's complete WGSL text for one set of active extensions.                         |
| `computeWGSLGrid`      | function | `(total: number, limit: number) => WGSLGrid`                                             | Computes a dispatch's workgroup counts for a total: the x axis up to the limit, then the y axis. |
| `computeWGSLOffset`    | function | `(offset: number, alignment: number) => number`                                          | Computes the smallest multiple of an alignment at or above an offset.                            |

### Factories

The frozen-data factories, from [`factories.ts`](../src/core/factories.ts).

| Name                 | Kind     | Signature                                                                                             | Summary                                                                                   |
| -------------------- | -------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `createWGSLStruct`   | function | `<F extends WGSLFieldMap>(name: string, fields: F) => WGSLStruct<F>`                                  | Creates a frozen uniform struct with its scalar layout and its rendered WGSL declaration. |
| `createWGSLFragment` | function | `(input: WGSLFragmentInput) => WGSLFragment`                                                          | Creates a frozen fragment from author-written WGSL text and the fragments it uses.        |
| `createWGSLProgram`  | function | `<S extends WGSLSlotMap, F extends WGSLFieldMap>(input: WGSLProgramInput<S, F>) => WGSLProgram<S, F>` | Creates a frozen compute program and links every fragment its entry body reaches.         |
| `createWGSLSession`  | function | `(device: GPUDevice, options?: WGSLSessionOptions) => WGSLSessionInterface`                           | Creates an open session that prepares programs and runs batches on a borrowed device.     |

### Classes

The uniform slab, from [`WGSLSlab.ts`](../src/core/WGSLSlab.ts).

| Name       | Kind  | Signature                                                                | Summary                                                                                                                           |
| ---------- | ----- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `WGSLSlab` | class | `new (device: GPUDevice, options: WGSLSlabOptions) => WGSLSlabInterface` | Packs each dispatch's uniform values into one host buffer at the device's uniform offset alignment and uploads them in one write. |

### Execution

The session, its statements, and its batches, from [`WGSLSession.ts`](../src/core/WGSLSession.ts),
[`WGSLStatement.ts`](../src/core/WGSLStatement.ts), and [`WGSLBatch.ts`](../src/core/WGSLBatch.ts).

| Name            | Kind  | Signature                                                                                                                                                 | Summary                                                                                                   |
| --------------- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `WGSLSession`   | class | `new (device: GPUDevice, options?: WGSLSessionOptions) => WGSLSessionInterface`                                                                           | Prepares programs as statements on a borrowed device and opens one batch of dispatches at a time.         |
| `WGSLStatement` | class | `new <S extends WGSLSlotMap, F extends WGSLFieldMap>(session: WGSLSessionInterface, options: WGSLStatementOptions<S, F>) => WGSLStatementInterface<S, F>` | Runs one prepared program on its session's device and caches a storage bind group per set of slot ranges. |
| `WGSLBatch`     | class | `new (device: GPUDevice, options: WGSLBatchOptions) => WGSLBatchInterface`                                                                                | Records one command encoder's worth of dispatches and buffer reads, then submits them together.           |

## Methods

The public methods of each behavioral interface, one table per interface.

#### `WGSLSlabInterface`

| Method   | Returns               | Summary                                                                               |
| -------- | --------------------- | ------------------------------------------------------------------------------------- |
| `write`  | `number \| undefined` | Writes one dispatch's values and returns their byte offset, or `undefined` when full. |
| `upload` | `void`                | Uploads the written values to the slab's buffer.                                      |
| `clear`  | `void`                | Empties the slab for the next batch.                                                  |

#### `WGSLSessionInterface`

| Method    | Returns                                 | Summary                                                               |
| --------- | --------------------------------------- | --------------------------------------------------------------------- |
| `prepare` | `Promise<WGSLStatementInterface<S, F>>` | Prepares a program as a statement on the session's device.            |
| `batch`   | `WGSLBatchInterface`                    | Opens the session's one batch.                                        |
| `destroy` | `Promise<void>`                         | Releases every resource the session created, leaving the device open. |

#### `WGSLStatementInterface`

| Method    | Returns             | Summary                                                                 |
| --------- | ------------------- | ----------------------------------------------------------------------- |
| `bind`    | `WGSLBinding<S, F>` | Binds one buffer range to each slot.                                    |
| `execute` | `Promise<void>`     | Dispatches the statement once and resolves when the device finishes it. |

#### `WGSLBatchInterface`

| Method    | Returns                | Summary                                                                      |
| --------- | ---------------------- | ---------------------------------------------------------------------------- |
| `encode`  | `void`                 | Records one dispatch of a bound statement.                                   |
| `read`    | `Promise<ArrayBuffer>` | Records a copy of a buffer range and resolves to its bytes after submission. |
| `submit`  | `void`                 | Hands the recorded commands to the device queue.                             |
| `execute` | `Promise<void>`        | Submits the batch and resolves when the device finishes it.                  |
| `abort`   | `void`                 | Discards the unsubmitted commands and rejects pending reads.                 |

## Layout

Each `u32`, `i32`, and `f32` member aligns to 4 bytes and takes 4 bytes in the `uniform` address
space. Members sit in declaration order, so a struct's size is its member count times 4, and
`members[i].word` is `i`. The slab writes an `f32` member through a `Float32Array` view, which keeps
`-0` as `0x80000000` and the smallest subnormal as `0x00000001`. It writes a `u32` or `i32` member
through a `Uint32Array` view, which stores `-5` as `0xFFFFFFFB`.

## Failures

Every refusal is a `WGSLError` whose `code` is one of `WGSL_ERROR_CODES`. The factories, the
helpers, and the slab raise these codes:

- `ARGUMENT` for a malformed argument: an empty name, a field type outside `WGSL_SCALARS`, a slot
  access outside `WGSL_ACCESSES`, a variant extension outside `WGSL_EXTENSIONS`, a workgroup size
  that is not three positive safe integers, an offset or a total that is not a non-negative safe
  integer, a slab capacity that is not a positive safe multiple of 4 or passes its buffer's size, a
  slab buffer without the `uniform` and `destination` usages, a struct larger than the slab, and a
  value the struct names but the values omit.
- `VALIDATION` for a link the package refuses: two distinct fragments of one name, and a cycle,
  whose names in order sit in `context.cycle`.
- `LIMIT` for a workgroup total past `limit * limit`.

The session, its statements, and its batches add these codes:

- `ARGUMENT` for a uniform size that is not a positive safe multiple of 4, a `bind` whose slot
  names differ from the program's, a slot buffer without the `storage` usage, a storage offset off
  the device's `minStorageBufferOffsetAlignment`, a range under 4 bytes, off a multiple of 4, or
  past its buffer's end, a malformed dispatch grid, and a malformed `read` range.
- `COMPILE` for a module the compiler refuses, with `line` and `column` in `context`. The session
  caches the rejection for that text and stays `open`.
- `VALIDATION` for a second `batch()` while one is open, a call other than `abort` or `execute` on
  a submitted or aborted batch, a `read_write` slot that shares its `GPUBuffer` with another slot
  even over disjoint ranges, and a device error on a submitted batch, which moves the session to
  `failed`.
- `LIMIT` for a workgroup size or a slot count past the device's limits, a range past
  `maxStorageBufferBindingSize`, and a grid axis past `maxComputeWorkgroupsPerDimension`.
- `HOST` for a lost device, which moves the session to `failed`.
- `DESTROYED` for `prepare`, `batch`, `encode`, `read`, or `submit` after `destroy`.
- `ABORT` for an aborted signal and for each pending read of an aborted batch.

`isWGSLError` recognizes an error from another installed copy of this package through the
`WGSL_ERROR_BRAND` symbol, and refuses a plain object that carries only the brand.

## Patterns

### Declare a uniform struct

`createWGSLStruct` returns frozen data: the byte offset of each field, the member list the slab
steps, and the rendered declaration.

```ts
import { createWGSLStruct } from '@orkestrel/wgsl'

const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32', past: 'i32' })
shape.size // 12
shape.offsets // { rows: 0, epsilon: 4, past: 8 }
shape.source // 'struct Shape {\n\trows: u32,\n\tepsilon: f32,\n\tpast: i32,\n}'
```

### Link fragments into a program

A program's text reads its slots and its uniform by name, and reads the builtins through the
`invocation` parameter of its entry.

```ts
import {
	createWGSLFragment,
	createWGSLProgram,
	createWGSLStruct,
	renderWGSLProgram,
} from '@orkestrel/wgsl'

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
const text = renderWGSLProgram(program, { f16: false, subgroups: false })
```

The rendered text follows.

```wgsl
struct Shape {
	rows: u32,
}

struct Invocation {
	@builtin(local_invocation_index) local_invocation_index: u32,
	@builtin(workgroup_id) workgroup_id: vec3u,
	@builtin(num_workgroups) num_workgroups: vec3u,
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> destination: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

fn square(value: f32) -> f32 { return value * value; }

@compute @workgroup_size(64, 1, 1)
fn main(invocation: Invocation) {
	let index = invocation.local_invocation_index;
	if (index < shape.rows) {
		destination[index] = square(source[index]);
	}
}
```

### Replace a body under an extension

A variant replaces the fragment's body when `renderWGSLProgram` reads its extension as active, and
keeps its signature. An active `subgroups` variant emits `enable subgroups;` first and adds
`subgroup_invocation_id` and `subgroup_size` to the `Invocation` struct. When `f16` and
`subgroups` are both active, `enable f16;` comes first.

```ts
import { createWGSLFragment } from '@orkestrel/wgsl'

const total = createWGSLFragment({
	name: 'total',
	source: 'fn total(value: f32) -> f32 { return value; }',
	variant: {
		extension: 'subgroups',
		source: 'fn total(value: f32) -> f32 { return subgroupAdd(value); }',
	},
})
```

### Size a dispatch

`computeWGSLGrid` fills the x axis up to the device's per-axis limit, then the y axis. A program
reads its workgroup's index as
`invocation.workgroup_id.x + invocation.workgroup_id.y * invocation.num_workgroups.x`, and a
workgroup past the total finds no work.

```ts
import { computeWGSLGrid, computeWGSLOffset } from '@orkestrel/wgsl'

computeWGSLGrid(70_000, 65_535) // [65535, 2, 1]
computeWGSLOffset(36, 256) // 256
```

### Pack uniform values

`write` returns `undefined` when the next block does not fit, which is the signal to upload,
submit, and `clear` before writing again.

```ts
import { createWGSLStruct, WGSL_USAGE, WGSLSlab } from '@orkestrel/wgsl'

const buffer = device.createBuffer({
	size: 65_536,
	usage: WGSL_USAGE.uniform | WGSL_USAGE.destination,
})
const slab = new WGSLSlab(device, { buffer, capacity: 65_536 })
const shape = createWGSLStruct('Shape', { rows: 'u32', epsilon: 'f32' })
slab.write(shape, { rows: 64, epsilon: 1e-6 }) // 0
slab.write(shape, { rows: 32, epsilon: 1e-6 }) // 256 on a device whose alignment is 256
slab.upload()
slab.clear()
```

### Run a program on a session

A session prepares each program once and binds each set of slot ranges once, so a warm dispatch
creates no buffer, bind group, module, or pipeline. `statement.execute` runs one dispatch to
completion; a batch records many, and `read` resolves to a copy of the bytes the caller owns.

```ts
import { createWGSLProgram, createWGSLSession, createWGSLStruct, WGSL_USAGE } from '@orkestrel/wgsl'

const session = createWGSLSession(device, { extensions: { f16: false } })
const program = createWGSLProgram({
	name: 'fill',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: '\tdestination[invocation.local_invocation_index] = shape.rows;',
	},
	slots: { destination: { access: 'read_write', element: 'u32' } },
	uniform: { name: 'shape', struct: createWGSLStruct('Shape', { rows: 'u32' }) },
})
const statement = await session.prepare(program)
const buffer = device.createBuffer({ size: 256, usage: WGSL_USAGE.storage | WGSL_USAGE.source })
const binding = statement.bind({ destination: { buffer } })
await statement.execute(binding, { rows: 64 }, [1, 1, 1])

const batch = session.batch()
batch.encode(binding, { rows: 32 }, [1, 1, 1])
batch.encode(binding, { rows: 16 }, [1, 1, 1])
const bytes = batch.read(buffer, 0, 256)
await batch.execute()
await bytes
await session.destroy()
```

### Submit or abort a batch

`submit` hands the commands to the queue and returns at once, and `execute` also waits for the
device. `abort` discards the commands a batch has not submitted and rejects its pending reads with
`ABORT`. A session holds one open batch at a time.

```ts
import { createWGSLSession } from '@orkestrel/wgsl'

const session = createWGSLSession(device)
const first = session.batch()
first.encode(binding, { rows: 64 }, [1, 1, 1])
first.submit()
const second = session.batch()
const pending = second.read(buffer, 0, 256)
second.abort()
await pending.catch((error) => error.code) // 'ABORT'
```

### Use the primitive fragments

`WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, and `WGSL_HALF` take the entry's `invocation` parameter or
plain values, so a program lists them in `uses` and calls them by name. `WGSL_SUM` and `WGSL_PEAK`
need a 64-invocation workgroup and carry a `subgroups` variant.

```ts
import { createWGSLProgram, createWGSLStruct, WGSL_HALF, WGSL_SUM } from '@orkestrel/wgsl'

const program = createWGSLProgram({
	name: 'total',
	entry: {
		name: 'main',
		size: [64, 1, 1],
		source: [
			'\tlet index = invocation.local_invocation_index;',
			'\tdestination[index] = sum(invocation, widen(source[index]));',
		].join('\n'),
	},
	slots: {
		source: { access: 'read', element: 'u32' },
		destination: { access: 'read_write', element: 'f32' },
	},
	uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
	uses: [WGSL_HALF, WGSL_SUM],
})
```

## Tests

The Node suites prove the layout fixtures, the slab bytes, the linker, the renderer, and the
session, statement, and batch over a counting device, and the `service:dawn` suites prove them on
Chromium's WebGPU device:

- [`tests/src/core`](../tests/src/core)
- [`factories.test.ts`](../tests/src/core/factories.test.ts)
- [`helpers.test.ts`](../tests/src/core/helpers.test.ts)
- [`WGSLSlab.test.ts`](../tests/src/core/WGSLSlab.test.ts)
- [`WGSLSession.test.ts`](../tests/src/core/WGSLSession.test.ts)
- [`WGSLStatement.test.ts`](../tests/src/core/WGSLStatement.test.ts)
- [`WGSLBatch.test.ts`](../tests/src/core/WGSLBatch.test.ts)
- [`integration.test.ts`](../tests/src/core/integration.test.ts)
- [`execution.test.ts`](../tests/services/dawn/execution.test.ts)
- [`probes.test.ts`](../tests/services/dawn/probes.test.ts)
- [`setupServices.test.ts`](../tests/setupServices.test.ts)
- [`errors.test.ts`](../tests/src/core/errors.test.ts)
- [`validators.test.ts`](../tests/src/core/validators.test.ts)
- [`index.test.ts`](../tests/src/core/index.test.ts)
- [`setup.test.ts`](../tests/setup.test.ts)
- [`distribution.test.ts`](../tests/distribution.test.ts)
- [`guides.test.ts`](../tests/guides.test.ts)
