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
`Dispatch` and `Invocation` input structs. Every fragment body and entry body reaches the compiler unchanged, and
the compiler is the only WGSL parser. `src/core` reads no host global: the device arrives as an
argument, and `WGSL_USAGE`, `WGSL_MAP`, and `WGSL_STAGE` mirror the WebGPU bit values the
TypeScript library declares only as types. The source is [`src/core`](../src/core).

`createWGSLSession` borrows a device and returns a `WGSLSession`. `prepare` compiles a program
once per rendered text and returns a `WGSLStatement`, whose `bind` caches one storage bind group
per set of slot ranges. `batch` opens the session's one `WGSLBatch`, which keeps one compute pass
open across consecutive dispatches, ends it before each copy, clear, and read, flushes when the slab
is full, copies `read` ranges into pooled staging buffers, and submits the remaining commands
together. `copy` and `clear` record the `copyBufferToBuffer` and `clearBuffer` commands between
dispatches. `WGSL_PLACE`, `WGSL_SUM`,
`WGSL_PEAK`, and `WGSL_HALF` are fragments a program can use as written. The session never requests
or destroys the device. The `## Conventions` section fixes the rules every fragment follows.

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
| `WGSLSlice`              | interface | `{ buffer, offset? }`                                                                      | Locates a byte range's start inside a buffer.                                                                                                  |
| `WGSLBatchInterface`     | interface | `{ submitted, encode(), read(), copy(), clear(), submit(), execute(), abort() }`           | Records dispatches, copies, clears, and reads into one submission.                                                                             |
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
| `WGSL_PLACE`        | const | `WGSLFragment`                                                                                                                                                                              | Holds the fragment that reads a workgroup's two-axis index from the entry's `Dispatch` struct.             |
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
| `WGSLBatch`     | class | `new (device: GPUDevice, options: WGSLBatchOptions) => WGSLBatchInterface`                                                                                | Records one command encoder's worth of dispatches, copies, clears, and reads, then submits them together. |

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

| Method    | Returns                | Summary                                                                                                  |
| --------- | ---------------------- | -------------------------------------------------------------------------------------------------------- |
| `encode`  | `void`                 | Records one dispatch of a bound statement.                                                               |
| `read`    | `Promise<ArrayBuffer>` | Records a copy of a buffer range and resolves to its bytes after submission.                             |
| `copy`    | `void`                 | Records a buffer-to-buffer copy of `size` bytes from `source` to `destination` outside any compute pass. |
| `clear`   | `void`                 | Records a zero fill of a range of `buffer` outside any compute pass.                                     |
| `submit`  | `void`                 | Hands the recorded commands to the device queue.                                                         |
| `execute` | `Promise<void>`        | Submits the batch and resolves when the device finishes it.                                              |
| `abort`   | `void`                 | Discards the unsubmitted commands and rejects pending reads.                                             |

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

- `ARGUMENT` for session options that `resolveOptions` refuses, with the option fault as `cause`: an
  `options` value that is not a record, a key outside `extensions`, `uniform`, `f16`, `subgroups`,
  and `size` at its level, an extension value that is not a boolean, and a `uniform.size` that is
  `null`, not a number, or not a positive safe multiple of 4.
- `ARGUMENT` for a `bind` whose slot names differ from the program's, a slot buffer without the
  `storage` usage, a storage offset off the device's `minStorageBufferOffsetAlignment`, a range
  under 4 bytes, off a multiple of 4, or past its buffer's end, a malformed dispatch grid, and a
  malformed `read` range.
- `ARGUMENT` for a `copy` or `clear` whose slice is not an object, whose source buffer lacks the
  `source` usage, whose destination buffer lacks the `destination` usage, whose offset is not a
  non-negative safe multiple of 4, whose size is not a safe multiple of 4 and at least 4, or whose
  range passes its buffer's end, and for a `copy` whose two slices hold one buffer.
  `clear(buffer, buffer.size)` resolves a size of `0` and throws with this code.
- `COMPILE` for a module the compiler refuses, with `line` and `column` in `context`. The session
  caches the rejection for that text and stays `open`.
- `VALIDATION` for a second `batch()` while one is open, a call other than `abort` or `execute` on
  a submitted or aborted batch, `copy` and `clear` included, a `read_write` slot that shares its `GPUBuffer` with another slot
  even over disjoint ranges, and a device error on a submitted batch, which moves the session to
  `failed`.
- `LIMIT` for a workgroup size or a slot count past the device's limits, a range past
  `maxStorageBufferBindingSize`, and a grid axis past `maxComputeWorkgroupsPerDimension`.
- `HOST` for a lost device, which moves the session to `failed`.
- `DESTROYED` for `prepare`, `batch`, `encode`, `read`, `copy`, `clear`, or `submit` after
  `destroy`. A buffer destroyed outside the session reaches the device, which reports it as a
  `VALIDATION` failure on the submitted batch.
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
`invocation` and `dispatch` parameters of its entry. `Invocation` holds the per-lane builtins, and
`Dispatch` holds the workgroup builtins that stay uniform across a workgroup.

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

struct Dispatch {
	@builtin(workgroup_id) workgroup_id: vec3u,
	@builtin(num_workgroups) num_workgroups: vec3u,
}

struct Invocation {
	@builtin(local_invocation_index) local_invocation_index: u32,
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> destination: array<f32>;
@group(1) @binding(0) var<uniform> shape: Shape;

fn square(value: f32) -> f32 { return value * value; }

@compute @workgroup_size(64, 1, 1)
fn main(invocation: Invocation, dispatch: Dispatch) {
	let index = invocation.local_invocation_index;
	if (index < shape.rows) {
		destination[index] = square(source[index]);
	}
}
```

### Replace a body under an extension

A variant replaces the fragment's body when `renderWGSLProgram` reads its extension as active, and
keeps its signature. An active `subgroups` variant emits `enable subgroups;` first and adds
`subgroup_invocation_id` and `subgroup_size` to the `Invocation` struct and leaves the `Dispatch`
struct unchanged. When `f16` and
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
`dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x`, which
`WGSL_PLACE` declares as `readPlace(dispatch: Dispatch)`, and a workgroup past the total finds no
work.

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

### Copy and clear inside a batch

`copy` mirrors `GPUCommandEncoder.copyBufferToBuffer` and takes a source slice, a destination slice,
and one byte count. A slice names a buffer and an `offset` that defaults to `0`. The source buffer
needs the `source` usage, the destination buffer needs the `destination` usage, and the two must be
distinct buffers. `clear` mirrors `GPUCommandEncoder.clearBuffer` and zeroes `size` bytes from
`offset`; `offset` defaults to `0`, `size` defaults to `buffer.size - offset`, and the buffer needs
the `destination` usage. Each call ends the open compute pass, so the commands run in the order the
batch recorded them.

```ts
import { createWGSLSession, WGSL_USAGE } from '@orkestrel/wgsl'

const session = createWGSLSession(device)
const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
const work = device.createBuffer({ size: 1024, usage })
const stash = device.createBuffer({ size: 1024, usage })
const batch = session.batch()
batch.copy({ buffer: work, offset: 256 }, { buffer: stash }, 256)
batch.clear(work, 256, 256)
const bytes = batch.read(stash, 0, 256)
await batch.execute()
await bytes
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

`WGSL_PLACE` declares `readPlace(dispatch: Dispatch)`, `WGSL_SUM` declares
`sumPartials(invocation: Invocation, value: f32)` over `sumShared`, `WGSL_PEAK` declares
`peakPartials(invocation: Invocation, value: f32)` over `peakShared`, and `WGSL_HALF` declares
`widenHalf(bits: u32)`. A program lists a fragment in `uses` and calls its function by name with the
entry's `invocation` or `dispatch` parameter, or with a plain value. `WGSL_SUM` and `WGSL_PEAK` need
a 64-invocation workgroup and carry a `subgroups` variant.

```ts
import { createWGSLProgram, createWGSLStruct, WGSL_HALF, WGSL_SUM } from '@orkestrel/wgsl'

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
```

## Conventions

The package generates no statement and parses no WGSL, so these conventions bind the author of each
fragment, and the compiler is the only check. The conventions target three failures when fragments
link beside one another: a name clash, a uniformity error, and a barrier fault.

- **Isolate each fragment.** A fragment declares no `@group`, `@binding`, `@compute`,
  `@workgroup_size`, `enable`, or module-scope uniform global; the renderer emits those. A fragment
  takes value parameters only, never a `ptr<storage>` or `ptr<workgroup>` parameter.
- **Name for the reader and the linker.** Write functions as lowerCamel `{verb}{Noun}`, and avoid a
  predeclared WGSL identifier and a name a consumer's entry body uses as a local. Write structs in
  PascalCase and module constants in `UPPER_SNAKE`. Declare at most one `var<workgroup>` per
  fragment, name it for the fragment's verb stem plus `Shared`, such as `sumShared` for
  `sumPartials`, and state its byte budget in the fragment's TSDoc.
- **Take `Dispatch` for the grid and `Invocation` for the lane.** A workgroup or grid helper takes
  `dispatch: Dispatch`. A per-invocation or subgroup helper takes `invocation: Invocation` first. A
  pure value helper takes neither. Only a `variant` body reads a `subgroup_*` member.
- **Keep a variant's signature.** A variant preserves every function name, parameter type, return
  type, and helper struct layout of the default body, and its TSDoc states whether its result is
  `exact` or `reordered` against the default body.
- **Branch on `Dispatch` before a barrier, never on `Invocation`.** Never return early on an
  `Invocation` condition before `workgroupBarrier()`, `storageBarrier()`, or a `subgroup*` call.
  Compute `let live = ...;` and mask with `select` or a barrier-free `if (live)`. Reserve a
  workgroup-level early return for a `Dispatch` condition, as in `readPlace(dispatch)`.
- **Bracket shared memory and mask subgroup lanes.** End every shared-memory helper with a trailing
  `workgroupBarrier()` after its final shared read. Call each `subgroup*` operation unconditionally
  in uniform control flow, mask an inactive lane with `select(identity, value, live)`, and make no
  `subgroup_size == 32u` assumption. The identity is `0.0` for a sum, `-3.4028234663852886e38` for a
  maximum, `+3.4028234663852886e38` for a minimum, `0u` for an unsigned sum, and `0xffffffffu` for an
  unsigned minimum.
- **Bind with `let` and write literals in full.** Use `let` by default, and `var` only for a loop
  index, an accumulator, and a `var<workgroup>`. Suffix each integer literal with `u` or `i`, write
  each float literal with a decimal point as in `1.0`, and write an exact bit pattern as
  `bitcast<f32>(0x...u)`.
- **Guard numbers on the bit pattern.** Test for Inf and NaN with
  `(bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u`, never `x != x`. Guard each runtime divisor, clamp
  an `f16` staging write to `[-65504.0, 65504.0]`, and accumulate in `f32` without `fma()`. A
  compensated operation needs a Dawn vector that proves the compiler did not fold it away.
- **Stride for coalescing.** Assign adjacent `local_invocation_index` lanes to adjacent addresses.
  Add shared-memory padding only with a measured gain on a named device. Declare no `vec3` member in
  a `WGSLStruct`, because the layout allows only `u32`, `i32`, and `f32`.

The following helper follows the branch rule: it masks the lane and keeps the barrier calls in
uniform control flow.

```wgsl
fn sumLive(invocation: Invocation, value: f32, count: u32) -> f32 {
	let live = invocation.local_invocation_index < count;
	return sumPartials(invocation, select(0.0, value, live));
}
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
