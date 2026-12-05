# WGSL

> Typed WGSL compute declarations, fragment linking, and prepared batch execution on a borrowed `GPUDevice`.

`@orkestrel/wgsl` declares WGSL compute programs in TypeScript and links WGSL text an author wrote.
`createWGSLStruct` lays out a uniform struct of `u32`, `i32`, and `f32` members and renders its
`struct` declaration. `createWGSLFragment` wraps a named piece of WGSL text with the fragments it
calls and ordered conditional `variants` that replace it when their required `extensions`,
`languages`, `subgroup` bounds, and `linear` workgroup constraints hold. `createWGSLProgram`
declares one compute entry point with its storage slots (`u32`, `i32`, `f32`, `f16`, 2-lane and
4-lane vectors, and `read_write` atomics), its uniform, and its optional pipeline `overrides`, and
links every fragment the entry reaches, each once, in dependency order. `renderWGSLProgram` turns
the program into the WGSL text a device compiles for one `WGSLRenderOptions` capability set.
`WGSLSlab` packs each dispatch's uniform values at the device's offset alignment and uploads them in
one `queue.writeBuffer` call.

The package writes six structural kinds of WGSL text beside author-written bodies—`requires`
language-extension directives, `enable` extension directives, `override` pipeline-overridable
constant declarations, the uniform `struct` declaration, `@group` and `@binding` lines, and the
entry declaration with its `Dispatch` and `Invocation` input structs—plus closed-set
token-interpolated workgroup fragments (`createWGSLReduce`, `createWGSLArgReduce`, `createWGSLScan`,
`createWGSLBroadcast`, `createWGSLSort`, `createWGSLPairSort`, `createWGSLMonoidReduce`, and
`createWGSLTranspose`). Every fragment body and entry body reaches the compiler without parsing or
rewriting, and the compiler is the only WGSL parser. `src/core` reads no host global: the device and
any host WGSL `languages` arrive as arguments, and `WGSL_USAGE`, `WGSL_MAP`, and `WGSL_STAGE` mirror
the WebGPU bit values the TypeScript library declares only as types. The source is
[`src/core`](../src/core).

`createWGSLSession` borrows a device, reports its active `extensions`, `languages`, and `subgroup`
bounds, and returns a `WGSLSession`. Passing `trace` records pass and statement counts, ordered
writes, byte moves, flushes, switches, and GPU timestamps when `'timestamp-query'` is active, while
the default `'off'` mode records nothing. `prepare` accepts optional `WGSLPrepareOptions`
(`extensions` to switch off per pipeline and `constants` to specialize declared `overrides`), caches
shader modules separately from override-specialized compute pipelines, and returns a
`WGSLStatement`, whose `bind` checks that the session is open and caches one storage bind group per
set of slot ranges. `batch` opens the session's one `WGSLBatch`, which keeps one compute pass open
across consecutive dispatches, ends it before each `write`, `copy`, `clear`, `read`, and `flush`,
flushes when the slab is full or before an ordered `write`, copies single-span or coalesced
multi-span `read` ranges into pooled staging buffers, and submits the remaining commands together.
`write`, `copy`, and `clear` record ordered `writeBuffer`, `copyBufferToBuffer`, and `clearBuffer`
operations between dispatches. `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, and `WGSL_HALF` are fragments
a program can use as written, beside the Tier 1 primitives `WGSL_BYTES`, `WGSL_BFLOAT`,
`WGSL_FLOAT`, `WGSL_MATH`, `WGSL_JOIN`, `WGSL_ORDER`, `WGSL_EFT`, and `WGSL_RANDOM` (with TypeScript
host twins `widenWGSLHalf`, `narrowWGSLHalf`, `widenWGSLBFloat`, `narrowWGSLBFloat`,
`unpackWGSLBytes`, `packWGSLBytes`, `encodeWGSLFloatOrder`, `decodeWGSLFloatOrder`, and
`computeWGSLPhilox`) and the Tier 2 compute canon (`WGSL_WELFORD`, `WGSL_COMPENSATED`, `WGSL_HASH`,
`WGSL_TILE`, and the closed-set fragment factories). `resolveWGSLVariant` selects a fragment's first
matching conditional variant, `collectWGSLSections` splits a program's rendered text into
role-tagged line ranges, `renderWGSLFragment` renders one fragment for a tool or a test to compile,
and a `COMPILE` failure names the section and fragment its line falls in. The session never requests
or destroys the device. The `## Conventions` section fixes the rules every fragment follows.

## Surface

Every table uses `Name | Kind | Signature | Summary`, in that order.

### Types

The declarations every factory and class conforms to, from [`types.ts`](../src/core/types.ts).

| Name                     | Kind      | Signature                                                                                                                                                                                                                                                                                                                                                                                                                               | Summary                                                                                                                                        |
| ------------------------ | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `WGSLErrorCode`          | type      | `(typeof WGSL_ERROR_CODES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                     | Names the condition a `WGSLError` reports.                                                                                                     |
| `WGSLErrorOptions`       | interface | `{ code, context?, cause? }`                                                                                                                                                                                                                                                                                                                                                                                                            | Configures one WGSL failure's condition, optional context, and optional cause.                                                                 |
| `WGSLScalar`             | type      | `(typeof WGSL_SCALARS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                         | Names a scalar type a uniform struct member holds.                                                                                             |
| `WGSLStorageElement`     | type      | `(typeof WGSL_STORAGE_ELEMENTS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                | Names an element type a storage slot array can hold.                                                                                           |
| `WGSLOverrideScalar`     | type      | `(typeof WGSL_OVERRIDE_SCALARS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                | Names a scalar type a pipeline-overridable constant can declare.                                                                               |
| `WGSLByteSource`         | type      | `ArrayBuffer \| ArrayBufferView`                                                                                                                                                                                                                                                                                                                                                                                                        | Carries caller bytes uploaded to a GPU buffer.                                                                                                 |
| `WGSLAccess`             | type      | `(typeof WGSL_ACCESSES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                        | Names the access mode of a storage slot.                                                                                                       |
| `WGSLExtension`          | type      | `keyof typeof WGSL_EXTENSIONS`                                                                                                                                                                                                                                                                                                                                                                                                          | Names a WGSL extension a fragment variant can enable.                                                                                          |
| `WGSLLanguage`           | type      | `(typeof WGSL_LANGUAGES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                       | Names a WGSL language extension a fragment variant can require.                                                                                |
| `WGSLSectionRole`        | type      | `(typeof WGSL_SECTION_ROLES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                   | Names the role of one rendered program section.                                                                                                |
| `WGSLSection`            | interface | `{ role, name, source, line, end }`                                                                                                                                                                                                                                                                                                                                                                                                     | Locates one section of a rendered program: its role, its producer, its text, and its line range.                                               |
| `WGSLGrid`               | type      | `readonly [x: number, y: number, z: number]`                                                                                                                                                                                                                                                                                                                                                                                            | Holds a count on each of the x, y, and z axes: a workgroup size or a dispatch's workgroup counts.                                              |
| `WGSLWorkgroup`          | type      | `(typeof WGSL_WORKGROUPS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                      | Holds a workgroup invocation count supported by collective fragment factories.                                                                 |
| `WGSLTileSize`           | type      | `(typeof WGSL_TILE_SIZES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                      | Holds a square tile side length supported by `createWGSLTranspose`.                                                                            |
| `WGSLFieldMap`           | type      | `Readonly<Record<string, WGSLScalar>>`                                                                                                                                                                                                                                                                                                                                                                                                  | Maps each uniform struct field name to its scalar type, in declaration order.                                                                  |
| `WGSLValueMap`           | type      | `{ readonly [K in keyof F]: number; }`                                                                                                                                                                                                                                                                                                                                                                                                  | Maps each field of a uniform struct to the number one dispatch writes for it.                                                                  |
| `WGSLMember`             | interface | `{ name, element, word }`                                                                                                                                                                                                                                                                                                                                                                                                               | Describes one uniform struct member: its name, its scalar type, and its offset in 32-bit words.                                                |
| `WGSLStruct`             | interface | `{ name, fields, size, offsets, members, source }`                                                                                                                                                                                                                                                                                                                                                                                      | Describes a uniform struct: its fields, its byte layout, and its rendered WGSL declaration.                                                    |
| `WGSLSubgroupRange`      | interface | `{ minimum?, maximum? }`                                                                                                                                                                                                                                                                                                                                                                                                                | Bounds a subgroup size interval supported by a device or required by a fragment variant.                                                       |
| `WGSLVariant`            | interface | `{ extensions?, languages?, subgroup?, linear?, source }`                                                                                                                                                                                                                                                                                                                                                                               | Describes a conditional fragment body that replaces the default body when its requirements hold.                                               |
| `WGSLFragment`           | interface | `{ name, source, uses, variants, workgroup? }`                                                                                                                                                                                                                                                                                                                                                                                          | Describes a named piece of author-written WGSL text, its dependencies, and its conditional variants.                                           |
| `WGSLFragmentInput`      | interface | `{ name, source, uses?, variants?, workgroup? }`                                                                                                                                                                                                                                                                                                                                                                                        | Carries the input `createWGSLFragment` builds a fragment from.                                                                                 |
| `WGSLSlot`               | type      | ``{ readonly access: Extract<WGSLAccess, 'read'>; readonly element: Exclude<WGSLStorageElement, `atomic<${string}>`>; } \| { readonly access: Extract<WGSLAccess, 'read_write'>; readonly element: WGSLStorageElement; }``                                                                                                                                                                                                              | Declares one storage slot of a program: its access mode and its array element type.                                                            |
| `WGSLSlotMap`            | type      | `Readonly<Record<string, WGSLSlot>>`                                                                                                                                                                                                                                                                                                                                                                                                    | Maps each storage slot name of a program to its declaration, in binding order.                                                                 |
| `WGSLOverride`           | type      | `{ readonly element: Extract<WGSLOverrideScalar, 'bool'>; readonly value?: boolean; readonly id?: number; } \| { readonly element: Exclude<WGSLOverrideScalar, 'bool'>; readonly value?: number; readonly id?: number; }`                                                                                                                                                                                                               | Declares one pipeline-overridable constant of a program: its scalar type, optional default value, and optional numeric id.                     |
| `WGSLOverrideMap`        | type      | `Readonly<Record<string, WGSLOverride>>`                                                                                                                                                                                                                                                                                                                                                                                                | Maps each pipeline-overridable constant name of a program to its declaration, in render order.                                                 |
| `WGSLConstantMap`        | type      | `[ keyof O & string ] extends [never] ? Readonly<Record<string, never>> : { readonly [K in keyof O & string as 'value' extends keyof O[K] ? never : K]: O[K] extends infer D ? (D extends { readonly element: 'bool'; } ? boolean : number) : never; } & { readonly [K in keyof O & string as 'value' extends keyof O[K] ? K : never]?: O[K] extends infer D ? (D extends { readonly element: 'bool'; } ? boolean : number) : never; }` | Maps declared pipeline-overridable constant names of a program to element-matched specialization values.                                       |
| `WGSLEntry`              | interface | `{ name, size, source }`                                                                                                                                                                                                                                                                                                                                                                                                                | Declares a program's compute entry point: its function name, its workgroup size, and its body.                                                 |
| `WGSLUniform`            | interface | `{ name, struct }`                                                                                                                                                                                                                                                                                                                                                                                                                      | Declares a program's uniform: the variable name its text reads and the struct it holds.                                                        |
| `WGSLProgram`            | interface | `{ name, entry, slots, uniform, overrides, fragments }`                                                                                                                                                                                                                                                                                                                                                                                 | Describes one compute program: its entry point, its slots, its uniform, its overrides, and its linked fragments.                               |
| `WGSLProgramInput`       | interface | `{ name, entry, slots, uniform, overrides?, uses? }`                                                                                                                                                                                                                                                                                                                                                                                    | Carries the input `createWGSLProgram` builds a program from.                                                                                   |
| `WGSLRenderOptions`      | interface | `{ extensions?, languages?, subgroup?, linear? }`                                                                                                                                                                                                                                                                                                                                                                                       | Configures active extensions, WGSL language extensions, subgroup bounds, and workgroup linearity during rendering.                             |
| `WGSLPrepareOptions`     | interface | `{ extensions?, constants? }`                                                                                                                                                                                                                                                                                                                                                                                                           | Configures per-pipeline extension overrides and pipeline-overridable constant values during `prepare`.                                         |
| `WGSLSessionStatus`      | type      | `'open' \| 'failed' \| 'destroyed'`                                                                                                                                                                                                                                                                                                                                                                                                     | Names the lifecycle status of a session.                                                                                                       |
| `WGSLBatchStatus`        | type      | `'open' \| 'submitted' \| 'aborted'`                                                                                                                                                                                                                                                                                                                                                                                                    | Names the lifecycle status of a batch.                                                                                                         |
| `WGSLSessionOptions`     | interface | `{ extensions?, languages?, uniform?, trace? }`                                                                                                                                                                                                                                                                                                                                                                                         | Configures a session's extensions, WGSL language extensions, uniform slab, and batch tracer.                                                   |
| `WGSLSessionInterface`   | interface | `{ device, extensions, languages, subgroup, status, trace, prepare(), batch(), destroy() }`                                                                                                                                                                                                                                                                                                                                             | Prepares programs on a borrowed device and opens batches of dispatches.                                                                        |
| `WGSLBinding`            | interface | `{ statement, group }`                                                                                                                                                                                                                                                                                                                                                                                                                  | Holds a statement's storage bind group for one set of slot buffers.                                                                            |
| `WGSLBindingNode`        | interface | `{ next, binding }`                                                                                                                                                                                                                                                                                                                                                                                                                     | Holds one level of a statement's bind cache: the next level for each slot's buffer, offset, and size, and the binding a complete path reaches. |
| `WGSLStatementInterface` | interface | `{ program, pipeline, uniform, bind(), execute() }`                                                                                                                                                                                                                                                                                                                                                                                     | Runs one prepared program on its session's device.                                                                                             |
| `WGSLStatementOptions`   | interface | `{ program, pipeline, layout, uniform, check }`                                                                                                                                                                                                                                                                                                                                                                                         | Configures a statement: its program, its compute pipeline, its storage bind-group layout, its uniform bind group, and its session guard.       |
| `WGSLSlice`              | interface | `{ buffer, offset? }`                                                                                                                                                                                                                                                                                                                                                                                                                   | Locates a byte range's start inside a buffer.                                                                                                  |
| `WGSLSpan`               | interface | `{ size }`                                                                                                                                                                                                                                                                                                                                                                                                                              | Locates a bounded byte range inside a buffer for a coalesced batch read.                                                                       |
| `WGSLReadRange`          | interface | `{ offset, size }`                                                                                                                                                                                                                                                                                                                                                                                                                      | Locates one copied span inside a coalesced staging buffer.                                                                                     |
| `WGSLRead`               | interface | `{ buffer, size, ranges, resolve, reject }`                                                                                                                                                                                                                                                                                                                                                                                             | Holds one pending read a batch recorded: its staging buffer, its mapped byte size, its copied ranges, and its promise callbacks.               |
| `WGSLBatchInterface`     | interface | `{ submitted, trace, encode(), read(), write(), copy(), clear(), flush(), submit(), execute(), abort() }`                                                                                                                                                                                                                                                                                                                               | Records dispatches, writes, copies, clears, and reads into one or more submissions.                                                            |
| `WGSLBatchOptions`       | interface | `{ slab, check, lease, restore, release, fail, track, trace, queries, timestamps, record }`                                                                                                                                                                                                                                                                                                                                             | Configures a batch: the session's slab and the session hooks the batch reports its lifecycle to.                                               |
| `WGSLSlabOptions`        | interface | `{ buffer, capacity }`                                                                                                                                                                                                                                                                                                                                                                                                                  | Configures a uniform slab: the uniform buffer it uploads to and its byte capacity.                                                             |
| `WGSLSlabInterface`      | interface | `{ capacity, used, write(), upload(), clear() }`                                                                                                                                                                                                                                                                                                                                                                                        | Packs each dispatch's uniform values at aligned offsets and uploads them in one write.                                                         |
| `WGSLTraceMode`          | type      | `(typeof WGSL_TRACE_MODES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                     | Names how much a session's tracer records.                                                                                                     |
| `WGSLTraceOptions`       | interface | `{ mode?, capacity? }`                                                                                                                                                                                                                                                                                                                                                                                                                  | Configures a session's tracer.                                                                                                                 |
| `WGSLTraceCause`         | type      | `(typeof WGSL_TRACE_CAUSES)[number]`                                                                                                                                                                                                                                                                                                                                                                                                    | Names what ended a compute pass.                                                                                                               |
| `WGSLTracePass`          | interface | `{ index, dispatches, switches, cause, duration? }`                                                                                                                                                                                                                                                                                                                                                                                     | Records one compute pass of a submission: its dispatches, its pipeline switches, what ended it, and its GPU time.                              |
| `WGSLTraceStatement`     | interface | `{ name, dispatches, switches, duration? }`                                                                                                                                                                                                                                                                                                                                                                                             | Totals the dispatches of one program inside a submission.                                                                                      |
| `WGSLTraceRecord`        | interface | `{ mode, flushes, dispatches, copies, clears, writes, bytes, switches, dropped, passes, statements }`                                                                                                                                                                                                                                                                                                                                   | Holds the trace of one settled traced batch.                                                                                                   |
| `WGSLReduceOperation`    | type      | `(typeof WGSL_REDUCE_OPERATIONS)[number]`                                                                                                                                                                                                                                                                                                                                                                                               | Names the combining operation of a reduction or scan.                                                                                          |
| `WGSLReduceElement`      | type      | `(typeof WGSL_REDUCE_ELEMENTS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                 | Names an element type a reduction fragment can reduce.                                                                                         |
| `WGSLReduceWidth`        | type      | `(typeof WGSL_REDUCE_WIDTHS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                   | Holds a partition width a reduction or monoid-reduction fragment supports.                                                                     |
| `WGSLReduceInput`        | interface | `{ name?, workgroup, width?, operation, element, reordered? }`                                                                                                                                                                                                                                                                                                                                                                          | Carries the input `createWGSLReduce` builds a reduction fragment from.                                                                         |
| `WGSLArgReduceOperation` | type      | `(typeof WGSL_ARG_REDUCE_OPERATIONS)[number]`                                                                                                                                                                                                                                                                                                                                                                                           | Names the selecting operation of an arg-reduction.                                                                                             |
| `WGSLArgReduceInput`     | interface | `{ name?, workgroup, operation, element }`                                                                                                                                                                                                                                                                                                                                                                                              | Carries the input `createWGSLArgReduce` builds an index-of-extreme fragment from.                                                              |
| `WGSLScanInput`          | interface | `{ name?, workgroup, operation?, element, exclusive?, reverse?, reordered? }`                                                                                                                                                                                                                                                                                                                                                           | Carries the input `createWGSLScan` builds a workgroup scan fragment from.                                                                      |
| `WGSLBroadcastInput`     | interface | `{ name?, workgroup, element }`                                                                                                                                                                                                                                                                                                                                                                                                         | Carries the input `createWGSLBroadcast` builds a workgroup-broadcast fragment from.                                                            |
| `WGSLSortOrder`          | type      | `(typeof WGSL_SORT_ORDERS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                     | Names the sort direction of a workgroup sort or key-index pair sort.                                                                           |
| `WGSLSortInput`          | interface | `{ name?, workgroup, order, element }`                                                                                                                                                                                                                                                                                                                                                                                                  | Carries the input `createWGSLSort` builds a workgroup sort fragment from.                                                                      |
| `WGSLPairSortInput`      | interface | `{ name?, workgroup, order, element }`                                                                                                                                                                                                                                                                                                                                                                                                  | Carries the input `createWGSLPairSort` builds a workgroup key-index pair sort fragment from.                                                   |
| `WGSLMonoid`             | type      | `(typeof WGSL_MONOIDS)[number]`                                                                                                                                                                                                                                                                                                                                                                                                         | Names the online monoid state a monoid reduction merges.                                                                                       |
| `WGSLMonoidReduceInput`  | interface | `{ name?, workgroup, width?, monoid }`                                                                                                                                                                                                                                                                                                                                                                                                  | Carries the input `createWGSLMonoidReduce` builds an online monoid reduction fragment from.                                                    |
| `WGSLTransposeInput`     | interface | `{ name?, tile, element }`                                                                                                                                                                                                                                                                                                                                                                                                              | Carries the input `createWGSLTranspose` builds a tiled transpose fragment from.                                                                |

### Constants

The frozen code lists, extension and language maps, WebGPU bit mirrors, slab default, and primitive
fragments, from [`constants.ts`](../src/core/constants.ts).

| Name                         | Kind  | Signature                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Summary                                                                                                                                                                                                      |
| ---------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `WGSL_ERROR_CODES`           | const | `readonly ["ARGUMENT", "COMPILE", "VALIDATION", "LIMIT", "HOST", "DESTROYED", "ABORT"]`                                                                                                                                                                                                                                                                                                                                                                                | Lists the condition codes a `WGSLError` carries.                                                                                                                                                             |
| `WGSL_ERROR_BRAND`           | const | `unique symbol`                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Keys the global brand a `WGSLError` carries, so another installed copy recognizes it.                                                                                                                        |
| `WGSL_SCALARS`               | const | `readonly ["u32", "i32", "f32"]`                                                                                                                                                                                                                                                                                                                                                                                                                                       | Lists the scalar types a uniform struct member can hold.                                                                                                                                                     |
| `WGSL_STORAGE_ELEMENTS`      | const | `readonly ["u32", "i32", "f32", "f16", "vec2u", "vec2i", "vec2f", "vec2h", "vec4u", "vec4i", "vec4f", "vec4h", "atomic<u32>", "atomic<i32>"]`                                                                                                                                                                                                                                                                                                                          | Lists the element types a storage slot array can hold.                                                                                                                                                       |
| `WGSL_STORAGE_STRIDES`       | const | `Readonly<Record<WGSLStorageElement, number>>`                                                                                                                                                                                                                                                                                                                                                                                                                         | Maps each storage slot element type to its WGSL array stride in bytes.                                                                                                                                       |
| `WGSL_OVERRIDE_SCALARS`      | const | `readonly ["bool", "u32", "i32", "f32"]`                                                                                                                                                                                                                                                                                                                                                                                                                               | Lists the scalar types a pipeline-overridable constant can declare.                                                                                                                                          |
| `WGSL_ACCESSES`              | const | `readonly ["read", "read_write"]`                                                                                                                                                                                                                                                                                                                                                                                                                                      | Lists the access modes a storage slot can declare.                                                                                                                                                           |
| `WGSL_SECTION_ROLES`         | const | `readonly ["requires", "enable", "override", "struct", "dispatch", "invocation", "bindings", "fragment", "entry"]`                                                                                                                                                                                                                                                                                                                                                     | Lists the roles a rendered program section can hold, in the order a rendered program emits them.                                                                                                             |
| `WGSL_EXTENSIONS`            | const | `Readonly<{ readonly f16: 'shader-f16'; readonly subgroups: 'subgroups'; }>`                                                                                                                                                                                                                                                                                                                                                                                           | Maps each WGSL extension a fragment variant can enable to the device feature that admits it.                                                                                                                 |
| `WGSL_LANGUAGES`             | const | `readonly ["packed_4x8_integer_dot_product", "subgroup_id"]`                                                                                                                                                                                                                                                                                                                                                                                                           | Lists the WGSL language extensions a fragment variant can require.                                                                                                                                           |
| `WGSL_USAGE`                 | const | `Readonly<{ readonly read: 1; readonly write: 2; readonly source: 4; readonly destination: 8; readonly uniform: 64; readonly storage: 128; readonly indirect: 256; readonly query: 512; }>`                                                                                                                                                                                                                                                                            | Mirrors the WebGPU `GPUBufferUsage` bit values under one-word members.                                                                                                                                       |
| `WGSL_MAP`                   | const | `Readonly<{ readonly read: 1; readonly write: 2; }>`                                                                                                                                                                                                                                                                                                                                                                                                                   | Mirrors the WebGPU `GPUMapMode` bit values under one-word members.                                                                                                                                           |
| `WGSL_STAGE`                 | const | `Readonly<{ readonly compute: 4; }>`                                                                                                                                                                                                                                                                                                                                                                                                                                   | Mirrors the WebGPU `GPUShaderStage` bit value of the compute stage.                                                                                                                                          |
| `WGSL_UNIFORM_SIZE`          | const | `65536`                                                                                                                                                                                                                                                                                                                                                                                                                                                                | Holds the default byte capacity of a session's uniform slab.                                                                                                                                                 |
| `WGSL_TRACE_MODES`           | const | `readonly ["off", "pass", "statement"]`                                                                                                                                                                                                                                                                                                                                                                                                                                | Lists the modes a session's tracer runs in.                                                                                                                                                                  |
| `WGSL_TRACE_CAUSES`          | const | `readonly ["copy", "clear", "write", "read", "flush", "statement", "submit"]`                                                                                                                                                                                                                                                                                                                                                                                          | Lists the causes that can end a recorded compute pass in a batch trace.                                                                                                                                      |
| `WGSL_TRACE_CAPACITY`        | const | `512`                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Holds the default number of compute passes a traced batch records.                                                                                                                                           |
| `WGSL_PLACE`                 | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that reads a workgroup's two-axis index from the entry's `Dispatch` struct.                                                                                                               |
| `WGSL_SUM`                   | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that sums one `f32` value from each invocation of a 64-invocation workgroup.                                                                                                              |
| `WGSL_PEAK`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that finds the largest `f32` value across the invocations of a 64-invocation workgroup.                                                                                                   |
| `WGSL_HALF`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that widens the IEEE 754 half-precision bits in the low 16 bits of a `u32` to an `f32`.                                                                                                   |
| `WGSL_BYTES`                 | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that reads, writes, and takes dot products of bytes, nibbles, and halves packed in a `u32` word.                                                                                          |
| `WGSL_BFLOAT`                | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that widens and narrows scalar and packed-pair bfloat16 values in `u32` words.                                                                                                            |
| `WGSL_FLOAT`                 | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that narrows an `f32` to half-precision bits, clamps scalar and quad half ranges, and classifies `f32` bit patterns.                                                                      |
| `WGSL_MATH`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment of numerically stable scalar elementary helpers and streaming log-sum-exp and Euclidean norm monoids.                                                                                     |
| `WGSL_JOIN`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that votes a `bool` across the invocations of a 64-invocation workgroup.                                                                                                                  |
| `WGSL_REDUCE_OPERATIONS`     | const | `readonly ["sum", "max", "min", "and", "or", "xor", "mul"]`                                                                                                                                                                                                                                                                                                                                                                                                            | Lists the combining operations supported by `createWGSLReduce` and `createWGSLScan`.                                                                                                                         |
| `WGSL_REDUCE_ELEMENTS`       | const | `readonly ["u32", "i32", "f32", "vec2f", "vec4f"]`                                                                                                                                                                                                                                                                                                                                                                                                                     | Lists the element types supported by `createWGSLReduce`.                                                                                                                                                     |
| `WGSL_REDUCE_WIDTHS`         | const | `readonly [16, 32, 64, 128, 256]`                                                                                                                                                                                                                                                                                                                                                                                                                                      | Lists the partition widths supported by `createWGSLReduce` and `createWGSLMonoidReduce`.                                                                                                                     |
| `WGSL_SORT_ORDERS`           | const | `readonly ["ascending", "descending"]`                                                                                                                                                                                                                                                                                                                                                                                                                                 | Lists the sort directions supported by `createWGSLSort` and `createWGSLPairSort`.                                                                                                                            |
| `WGSL_MONOIDS`               | const | `readonly ["exp", "moments", "compensated"]`                                                                                                                                                                                                                                                                                                                                                                                                                           | Lists the online monoid states supported by `createWGSLMonoidReduce`.                                                                                                                                        |
| `WGSL_WORKGROUPS`            | const | `readonly [64, 128, 256]`                                                                                                                                                                                                                                                                                                                                                                                                                                              | Lists the workgroup invocation counts supported by collective fragment factories.                                                                                                                            |
| `WGSL_TILE_SIZES`            | const | `readonly [16, 32]`                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Lists the square tile dimensions supported by `createWGSLTranspose`.                                                                                                                                         |
| `WGSL_ARG_REDUCE_OPERATIONS` | const | `readonly ["max", "min"]`                                                                                                                                                                                                                                                                                                                                                                                                                                              | Lists the extrema selecting operations supported by `createWGSLArgReduce`.                                                                                                                                   |
| `WGSL_REDUCE_IDENTITIES`     | const | `Readonly<{ readonly sum: Readonly<Record<WGSLReduceElement, string>>; readonly max: Readonly<Record<WGSLReduceElement, string>>; readonly min: Readonly<Record<WGSLReduceElement, string>>; readonly and: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>; readonly or: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>; readonly xor: Readonly<Record<Exclude<WGSLScalar, 'f32'>, string>>; readonly mul: Readonly<Record<WGSLReduceElement, string>>; }>` | Maps each reduction or scan operation and element type to its finite WGSL identity literal.                                                                                                                  |
| `WGSL_RESERVED_WORDS`        | const | `readonly string[]`                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Lists the W3C WGSL keywords, reserved words (§16.3), predeclared enumerants, predeclared types, predeclared builtin functions (§17 and `subgroups`), and rendered entry struct names refused as identifiers. |
| `WGSL_WELFORD`               | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that accumulates and merges online mean and sum-of-squared-deviations moments.                                                                                                            |
| `WGSL_COMPENSATED`           | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that tracks a Neumaier compensated `f32` sum and merges compensated states.                                                                                                               |
| `WGSL_HASH`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment of deterministic 32-bit integer hashing helpers `hashWord` and `hashPair`.                                                                                                                |
| `WGSL_TILE`                  | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that indexes a shared-memory tile with a padded stride or XOR bank swizzle.                                                                                                               |
| `WGSL_ORDER`                 | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment that maps `f32` and `i32` values bijectively to order-preserving `u32` keys.                                                                                                              |
| `WGSL_EFT`                   | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment of error-free floating-point sum and product transformations without `fma`.                                                                                                               |
| `WGSL_RANDOM`                | const | `WGSLFragment`                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Holds the fragment of stateless Philox4x32-10 random generation, distribution sampling, and stochastic rounding.                                                                                             |

### Errors

The coded error and its cross-copy guard, from [`errors.ts`](../src/core/errors.ts).

| Name          | Kind     | Signature                                                       | Summary                                                 |
| ------------- | -------- | --------------------------------------------------------------- | ------------------------------------------------------- |
| `WGSLError`   | class    | `new (message: string, options: WGSLErrorOptions) => WGSLError` | Reports one WGSL failure under a stable condition code. |
| `isWGSLError` | function | `(value: unknown) => value is WGSLError`                        | Checks whether an unknown value is a WGSL error.        |

### Validators

The total guards the factories read, from [`validators.ts`](../src/core/validators.ts).

| Name                   | Kind     | Signature                                         | Summary                                                                                 |
| ---------------------- | -------- | ------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `isWGSLScalar`         | function | `(value: unknown) => value is WGSLScalar`         | Checks whether a value names a scalar type a uniform struct member can hold.            |
| `isWGSLStorageElement` | function | `(value: unknown) => value is WGSLStorageElement` | Checks whether a value names an element type a storage slot array can hold.             |
| `isWGSLOverrideScalar` | function | `(value: unknown) => value is WGSLOverrideScalar` | Checks whether a value names a scalar type a pipeline-overridable constant can declare. |
| `isWGSLAccess`         | function | `(value: unknown) => value is WGSLAccess`         | Checks whether a value names a storage slot access mode.                                |
| `isWGSLExtension`      | function | `(value: unknown) => value is WGSLExtension`      | Checks whether a value names a WGSL extension a fragment variant can enable.            |
| `isWGSLLanguage`       | function | `(value: unknown) => value is WGSLLanguage`       | Checks whether a value names a WGSL language extension a fragment variant can require.  |
| `isWGSLGrid`           | function | `(value: unknown) => value is WGSLGrid`           | Checks whether a value holds a positive safe integer count on each of three axes.       |
| `isWGSLIdentifier`     | function | `(value: unknown) => value is string`             | Checks whether a value is a non-reserved WGSL identifier starting with a letter.        |

### Helpers

The linker, variant resolver, renderer, section collector, TypeScript twins of the primitive
fragments, and dispatch arithmetic, from [`helpers.ts`](../src/core/helpers.ts).

| Name                   | Kind     | Signature                                                                                                                           | Summary                                                                                                            |
| ---------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `collectWGSLFragments` | function | `(roots: readonly WGSLFragment[]) => readonly WGSLFragment[]`                                                                       | Collects every fragment the roots reach, each once, in dependency order.                                           |
| `resolveWGSLVariant`   | function | `(fragment: WGSLFragment, options?: WGSLRenderOptions) => WGSLVariant \| undefined`                                                 | Resolves the first matching conditional variant of a fragment for one render capability set.                       |
| `collectWGSLSections`  | function | `(program: WGSLProgram, options?: WGSLRenderOptions) => readonly WGSLSection[]`                                                     | Collects the sections of a program's rendered WGSL text, each with its role, its producer, and its line range.     |
| `renderWGSLProgram`    | function | `(program: WGSLProgram, options?: WGSLRenderOptions) => string`                                                                     | Renders a program's complete WGSL text for one render capability set.                                              |
| `renderWGSLFragment`   | function | `(fragment: WGSLFragment, options?: WGSLRenderOptions) => string`                                                                   | Renders one fragment and every fragment it reaches as WGSL text a tool or a test can compile beside its own entry. |
| `widenWGSLHalf`        | function | `(bits: number) => number`                                                                                                          | Widens IEEE 754 half-precision bits to the number they hold, as `widenHalf` in `WGSL_HALF` does.                   |
| `narrowWGSLHalf`       | function | `(value: number) => number`                                                                                                         | Narrows a number to IEEE 754 half-precision bits, as `narrowHalf` in `WGSL_FLOAT` does.                            |
| `widenWGSLBFloat`      | function | `(bits: number) => number`                                                                                                          | Widens bfloat16 bits to the number they hold, as `widenBFloat` in `WGSL_BFLOAT` does.                              |
| `narrowWGSLBFloat`     | function | `(value: number) => number`                                                                                                         | Narrows a number to bfloat16 bits, as `narrowBFloat` in `WGSL_BFLOAT` does.                                        |
| `unpackWGSLBytes`      | function | `(word: number) => readonly [number, number, number, number]`                                                                       | Unpacks the 4 bytes of a `u32` word as signed integers, as `unpackSignedBytes` in `WGSL_BYTES` does.               |
| `packWGSLBytes`        | function | `(values: readonly [number, number, number, number]) => number`                                                                     | Packs 4 signed bytes into a `u32` word, as `packSignedBytes` in `WGSL_BYTES` does.                                 |
| `encodeWGSLFloatOrder` | function | `(value: number) => number`                                                                                                         | Encodes an `f32` value into an order-preserving `u32` key, as `encodeFloatOrder` in `WGSL_ORDER` does.             |
| `decodeWGSLFloatOrder` | function | `(bits: number) => number`                                                                                                          | Decodes an order-preserving `u32` key back to its `f32` value, as `decodeFloatOrder` in `WGSL_ORDER` does.         |
| `computeWGSLPhilox`    | function | `(counter: readonly [number, number, number, number], key: readonly [number, number]) => readonly [number, number, number, number]` | Computes one 10-round Random123 Philox4x32 output block, as `computePhilox` in `WGSL_RANDOM` does.                 |
| `computeWGSLGrid`      | function | `(total: number, limit: number) => WGSLGrid`                                                                                        | Computes a dispatch's workgroup counts for a total: the x axis up to the limit, then the y axis.                   |
| `computeWGSLOffset`    | function | `(offset: number, alignment: number) => number`                                                                                     | Computes the smallest multiple of an alignment at or above an offset.                                              |

### Factories

The frozen-data factories, from [`factories.ts`](../src/core/factories.ts).

| Name                     | Kind     | Signature                                                                                                                                                                      | Summary                                                                                                             |
| ------------------------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| `createWGSLStruct`       | function | `<F extends WGSLFieldMap>(name: string, fields: F) => WGSLStruct<F>`                                                                                                           | Creates a frozen uniform struct with its scalar layout and its rendered WGSL declaration.                           |
| `createWGSLFragment`     | function | `(input: WGSLFragmentInput) => WGSLFragment`                                                                                                                                   | Creates a frozen fragment from author-written WGSL text, its used fragments, and its conditional variants.          |
| `createWGSLProgram`      | function | `<S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap = Readonly<Record<never, WGSLOverride>>>(input: WGSLProgramInput<S, F, O>) => WGSLProgram<S, F, O>` | Creates a frozen compute program and links every fragment its entry body reaches.                                   |
| `createWGSLSession`      | function | `(device: GPUDevice, options?: WGSLSessionOptions) => WGSLSessionInterface`                                                                                                    | Creates an open session that prepares programs and runs batches on a borrowed device.                               |
| `createWGSLReduce`       | function | `(input: WGSLReduceInput) => WGSLFragment`                                                                                                                                     | Creates a frozen workgroup or partitioned reduction fragment for `sum`, `max`, `min`, `and`, `or`, `xor`, or `mul`. |
| `createWGSLArgReduce`    | function | `(input: WGSLArgReduceInput) => WGSLFragment`                                                                                                                                  | Creates a frozen workgroup arg-reduction fragment returning both the winning value and its index.                   |
| `createWGSLScan`         | function | `(input: WGSLScanInput) => WGSLFragment`                                                                                                                                       | Creates a frozen work-efficient workgroup prefix or suffix scan fragment for any reduction operation.               |
| `createWGSLBroadcast`    | function | `(input: WGSLBroadcastInput) => WGSLFragment`                                                                                                                                  | Creates a frozen workgroup broadcast fragment returning one selected lane's value uniformly.                        |
| `createWGSLSort`         | function | `(input: WGSLSortInput) => WGSLFragment`                                                                                                                                       | Creates a frozen workgroup bitonic sort fragment in `'ascending'` or `'descending'` order.                          |
| `createWGSLPairSort`     | function | `(input: WGSLPairSortInput) => WGSLFragment`                                                                                                                                   | Creates a frozen workgroup key-index pair sort fragment with deterministic ascending-index tie-breaking.            |
| `createWGSLMonoidReduce` | function | `(input: WGSLMonoidReduceInput) => WGSLFragment`                                                                                                                               | Creates a frozen workgroup or partitioned online monoid reduction fragment for `exp`, `moments`, or `compensated`.  |
| `createWGSLTranspose`    | function | `(input: WGSLTransposeInput) => WGSLFragment`                                                                                                                                  | Creates a frozen shared-memory tile transpose fragment linking `WGSL_TILE`.                                         |

### Classes

The uniform slab, from [`WGSLSlab.ts`](../src/core/WGSLSlab.ts).

| Name       | Kind  | Signature                                                                | Summary                                                                                                                           |
| ---------- | ----- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `WGSLSlab` | class | `new (device: GPUDevice, options: WGSLSlabOptions) => WGSLSlabInterface` | Packs each dispatch's uniform values into one host buffer at the device's uniform offset alignment and uploads them in one write. |

### Execution

The session, its statements, and its batches, from [`WGSLSession.ts`](../src/core/WGSLSession.ts),
[`WGSLStatement.ts`](../src/core/WGSLStatement.ts), and [`WGSLBatch.ts`](../src/core/WGSLBatch.ts).

| Name            | Kind  | Signature                                                                                                                                                                                                    | Summary                                                                                                           |
| --------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `WGSLSession`   | class | `new (device: GPUDevice, options?: WGSLSessionOptions) => WGSLSessionInterface`                                                                                                                              | Prepares programs as statements on a borrowed device and opens one batch of dispatches at a time.                 |
| `WGSLStatement` | class | `new <S extends WGSLSlotMap, F extends WGSLFieldMap, O extends WGSLOverrideMap = WGSLOverrideMap>(session: WGSLSessionInterface, options: WGSLStatementOptions<S, F, O>) => WGSLStatementInterface<S, F, O>` | Runs one prepared program on its session's device and caches a storage bind group per set of slot ranges.         |
| `WGSLBatch`     | class | `new (device: GPUDevice, options: WGSLBatchOptions) => WGSLBatchInterface`                                                                                                                                   | Records one command encoder's worth of dispatches, writes, copies, clears, and reads, then submits them together. |

## Methods

The public methods of each behavioral interface, one table per interface.

#### `WGSLSlabInterface`

| Method   | Returns               | Summary                                                                               |
| -------- | --------------------- | ------------------------------------------------------------------------------------- |
| `write`  | `number \| undefined` | Writes one dispatch's values and returns their byte offset, or `undefined` when full. |
| `upload` | `void`                | Uploads the written values to the slab's buffer.                                      |
| `clear`  | `void`                | Empties the slab for the next batch.                                                  |

#### `WGSLSessionInterface`

| Method    | Returns                                    | Summary                                                               |
| --------- | ------------------------------------------ | --------------------------------------------------------------------- |
| `prepare` | `Promise<WGSLStatementInterface<S, F, O>>` | Prepares a program as a statement on the session's device.            |
| `batch`   | `WGSLBatchInterface`                       | Opens the session's one batch.                                        |
| `destroy` | `Promise<void>`                            | Releases every resource the session created, leaving the device open. |

#### `WGSLStatementInterface`

| Method    | Returns                | Summary                                                                 |
| --------- | ---------------------- | ----------------------------------------------------------------------- |
| `bind`    | `WGSLBinding<S, F, O>` | Binds one buffer range to each slot.                                    |
| `execute` | `Promise<void>`        | Dispatches the statement once and resolves when the device finishes it. |

#### `WGSLBatchInterface`

| Method    | Returns                                                   | Summary                                                                                                                                            |
| --------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `encode`  | `void`                                                    | Records one dispatch of a bound statement.                                                                                                         |
| `read`    | `Promise<ArrayBuffer> \| Promise<readonly ArrayBuffer[]>` | Records a copy of a buffer range and resolves to its bytes after submission.                                                                       |
| `write`   | `void`                                                    | Uploads caller bytes into `destination`, ordered after earlier recorded commands on the batch.                                                     |
| `copy`    | `void`                                                    | Records a buffer-to-buffer copy of `size` bytes from `source` to `destination` outside any compute pass.                                           |
| `clear`   | `void`                                                    | Records a zero fill of a range of `buffer` outside any compute pass.                                                                               |
| `flush`   | `void`                                                    | Submits the commands recorded after the batch opened or after the previous flush, outside any open compute pass, and continues on a fresh encoder. |
| `submit`  | `void`                                                    | Hands the recorded commands to the device queue.                                                                                                   |
| `execute` | `Promise<void>`                                           | Submits the batch and resolves when the device finishes it.                                                                                        |
| `abort`   | `void`                                                    | Discards the unsubmitted commands and rejects pending reads.                                                                                       |

## Layout

Each `u32`, `i32`, and `f32` member aligns to 4 bytes and takes 4 bytes in the `uniform` address
space. Members sit in declaration order, so a struct's size is its member count times 4, and
`members[i].word` is `i`. The slab writes an `f32` member through a `Float32Array` view, which keeps
`-0` as `0x80000000` and the smallest subnormal as `0x00000001`. It writes a `u32` or `i32` member
through a `Uint32Array` view, which stores `-5` as `0xFFFFFFFB`. Storage slots accept every element
in `WGSL_STORAGE_ELEMENTS`, with each array stride recorded in `WGSL_STORAGE_STRIDES`.

## Failures

Every refusal is a `WGSLError` whose `code` is one of `WGSL_ERROR_CODES`. The factories, the
helpers, and the slab raise these codes:

- `ARGUMENT` for a malformed argument: an empty program or fragment name, an invalid module-scope
  WGSL identifier (struct name, `entry.name`, `uniform.name`, storage slot name, or override name;
  struct member names stay in struct scope), a field type outside `WGSL_SCALARS`, a slot access
  outside `WGSL_ACCESSES`, a storage element outside `WGSL_STORAGE_ELEMENTS`, an atomic element
  (`'atomic<u32>'` or `'atomic<i32>'`) on a `'read'` slot, a malformed pipeline override (scalar
  outside `WGSL_OVERRIDE_SCALARS`, out-of-range default, `-0` on integer overrides, or invalid or
  duplicate `@id(N)` outside `0` to `65535`), a fragment variant naming an extension outside
  `WGSL_EXTENSIONS`, a language outside `WGSL_LANGUAGES`, a `subgroup` bound outside `[4, 128]` or
  with `minimum > maximum`, a non-boolean `linear`, or none of `extensions`, `languages`,
  `subgroup`, or `linear: true`, a workgroup size that is not three positive safe integers, an
  offset or a total that is not a non-negative safe integer, a slab capacity that is not a positive
  safe multiple of 4 or passes its buffer's size, a slab buffer without the `uniform` and
  `destination` usages, a struct larger than the slab, and a value the struct names but the values
  omit.
- `ARGUMENT` for a `workgroup` that `createWGSLFragment` receives and that is not a positive safe
  integer, with the fragment's `name` and the `workgroup` in `context`.
- `ARGUMENT` for a twin helper's input outside its range: `bits` that is not an integer from `0` to
  `0xffff` for `widenWGSLHalf` and `widenWGSLBFloat`, a `value` that is not a number for
  `narrowWGSLHalf`, `narrowWGSLBFloat`, and `encodeWGSLFloatOrder`, a `word` or `bits` that is not
  an integer from `0` to `0xffffffff` for `unpackWGSLBytes` and `decodeWGSLFloatOrder`, `values`
  that is not an array of 4 integers from `-128` to `127` for `packWGSLBytes`, and a `counter` that
  is not 4 unsigned 32-bit integers or a `key` that is not 2 unsigned 32-bit integers for
  `computeWGSLPhilox`.
- `VALIDATION` for a link the package refuses: two distinct fragments of one name, and a cycle,
  whose names in order sit in `context.cycle`.
- `VALIDATION` for `createWGSLProgram` when a linked fragment declares a `workgroup` other than the
  product of `entry.size`, with the program's `name`, the `fragment` name, the `expected` count the
  fragment declares, and the `actual` product in `context`.
- `LIMIT` for a workgroup total whose two-axis grid passes `limit` on `y`, exceeds a `u32` axis
  count, or makes `x * y` exceed `2^32`.

The session, its statements, and its batches add these codes:

- `ARGUMENT` for session options that `resolveOptions` refuses (carrying the option fault as
  `cause`): an `options` value that is not a record, a key outside `extensions`, `languages`,
  `uniform`, `trace`, `f16`, `subgroups`, `size`, `mode`, and `capacity` at its level, an extension
  value that is not a boolean, a `languages` value that is neither an array of strings nor a
  `ReadonlySet<string>` setlike, a `uniform.size` that is `null` or not a number, or a `trace.mode`
  outside `WGSL_TRACE_MODES`, and for range or alignment checks (`uniform.size` not a positive safe
  multiple of 4, or `trace.capacity` outside integers 1 to 2048, thrown directly with `context`).
- `ARGUMENT` for malformed `prepare` options or invalid pipeline-overridable `constants` (unknown
  key, missing required override declared without a default `value`, boolean/numeric mismatch, or
  out-of-range numeric value).
- `ARGUMENT` for malformed collective fragment options (`createWGSLReduce`, `createWGSLArgReduce`,
  `createWGSLScan`, `createWGSLBroadcast`, `createWGSLSort`, `createWGSLPairSort`,
  `createWGSLMonoidReduce`, and `createWGSLTranspose`), a non-identifier or `WGSL_RESERVED_WORDS`
  entry in `name`, a partition `width` past `workgroup`, or bitwise operations (`'and'`, `'or'`,
  `'xor'`) paired with floating-point elements.
- `ARGUMENT` for a `bind` whose slot names differ from the program's, a slot buffer without the
  `storage` usage, a storage offset off the device's `minStorageBufferOffsetAlignment`, a range
  under `Math.max(4, stride)` or off a multiple of that element stride (from
  `WGSL_STORAGE_STRIDES`), or past its buffer's end, a malformed dispatch grid, and a malformed
  single-span or multi-span `read` range (including an empty or sparse span array).
- `ARGUMENT` for a `write`, `copy`, or `clear` whose slice is not an object, whose `bytes` is
  neither an `ArrayBuffer` nor an `ArrayBufferView`, whose source buffer lacks the `source` usage,
  whose destination buffer lacks the `destination` usage, whose offset is not a non-negative safe
  multiple of 4, whose size or `bytes.byteLength` is not a safe multiple of 4 and at least 4, or
  whose range passes its buffer's end, and for a `copy` whose two slices hold one buffer.
  `clear(buffer, buffer.size)` resolves a size of `0` and throws with this code.
- `COMPILE` for a module the compiler refuses, with `name`, `line`, `column`, and `message` in
  `context`. When `line` falls inside a `collectWGSLSections` section, `context` also holds that
  section's `role`, the 1-based `local` line within the section, and, for the `'fragment'` role,
  the `fragment` name, which the message repeats. A `line` of `0` or past the rendered text leaves
  `role`, `local`, and `fragment` out. The session caches the rejection for that text and stays
  `open`.
- `VALIDATION` for preparing a program with `f16`, `vec2h`, or `vec4h` storage slots when `f16` is
  inactive on that pipeline, a second `batch()` while one is open, a call other than `abort` or
  `execute` on a submitted or aborted batch (`write`, `copy`, `clear`, and `flush` included), a
  `read_write` slot that shares its `GPUBuffer` with another slot even over disjoint ranges, and a
  device error on a submitted batch or ordered `write`, which moves the session to `failed`.
- `LIMIT` for a `uniform.size` or staging read total past `maxBufferSize`, a uniform struct size
  past `maxUniformBufferBindingSize`, a workgroup size or a slot count past the device's limits, a
  storage slot range past `maxStorageBufferBindingSize`, and a grid axis past
  `maxComputeWorkgroupsPerDimension`.
- `HOST` for a lost device, which moves the session to `failed`.
- `DESTROYED` for `prepare`, `bind`, `batch`, `encode`, `read`, `write`, `copy`, `clear`, `flush`,
  or `submit` after `destroy`. A buffer destroyed outside the session reaches the device, which
  reports it as a `VALIDATION` failure on the submitted batch.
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
const text = renderWGSLProgram(program, { extensions: { f16: false, subgroups: false } })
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

### Select conditional variants under render capabilities

A fragment's `variants` list holds ordered conditional bodies evaluated by `resolveWGSLVariant`
against a `WGSLRenderOptions` capability set (`extensions`, `languages`, `subgroup` interval
containment, and `linear` 1D-workgroup geometry). Each variant keeps the default body's signature.
Active language requirements emit `requires` lines first in `WGSL_LANGUAGES` order, followed by
`enable` lines in `WGSL_EXTENSIONS` order. Enabling `subgroups` adds `subgroup_size` to `Dispatch`
and `subgroup_invocation_id` to `Invocation`; requiring `subgroup_id` also adds `num_subgroups` to
`Dispatch` and `subgroup_id` to `Invocation`.

```ts
import { createWGSLFragment, resolveWGSLVariant } from '@orkestrel/wgsl'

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
resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: true }) !== undefined // true
resolveWGSLVariant(total, { extensions: { subgroups: true }, linear: false }) // undefined
```

### Specialize pipeline overrides

A program's `overrides` record declares WGSL `override` constants (`bool`, `u32`, `i32`, or `f32`)
with optional default `value` and optional `@id(N)` numbers. Passing `constants` to
`session.prepare(program, options)` specializes the compute pipeline while compiling the underlying
shader module once per rendered text, and `extensions: { f16: false }` switches an active session
extension off for one pipeline. Storage slots with `f16`, `vec2h`, or `vec4h` automatically emit
`enable f16;`.

```ts
import {
	createWGSLProgram,
	createWGSLSession,
	createWGSLStruct,
	isWGSLLanguage,
	isWGSLOverrideScalar,
	isWGSLStorageElement,
} from '@orkestrel/wgsl'

isWGSLStorageElement('vec4f') // true
isWGSLOverrideScalar('bool') // true
isWGSLLanguage('subgroup_id') // true

const session = createWGSLSession(device, { languages: ['subgroup_id'] })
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
```

### Size a dispatch

`computeWGSLGrid` fills the x axis up to the device's per-axis limit, then the y axis. A program
reads its workgroup's index as
`dispatch.workgroup_id.x + dispatch.workgroup_id.y * dispatch.num_workgroups.x`, which `WGSL_PLACE`
declares as `readPlace(dispatch: Dispatch)`, and a workgroup past the total finds no work.

```ts
import { computeWGSLGrid, computeWGSLOffset } from '@orkestrel/wgsl'

computeWGSLGrid(70_000, 65_535) // [65535, 2, 1]
computeWGSLOffset(36, 256) // 256
```

### Pack uniform values

`write` returns `undefined` when the next block does not fit, which is the signal to upload, submit,
and `clear` before writing again.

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

A session exposes `extensions`, `languages`, and `subgroup` bounds, prepares each program once per
rendered text and override specialization, and binds each set of slot ranges once, so a warm
dispatch creates no buffer, bind group, module, or pipeline. `statement.execute` runs one dispatch
to completion; a batch records many, and `read` resolves to a copy of the bytes the caller owns.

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

### Write, copy, clear, and coalesce reads inside a batch

`write` uploads caller bytes into a destination slice through `GPUQueue.writeBuffer`, flushing
earlier recorded commands first so dispatches and copies observe the bytes in recording order.
`copy` mirrors `GPUCommandEncoder.copyBufferToBuffer` between two distinct buffers, and `clear`
mirrors `GPUCommandEncoder.clearBuffer` (defaulting `offset` to `0` and `size` to
`buffer.size - offset`). Passing an array of `WGSLSpan` entries to `read(spans)` copies every span
into one coalesced staging buffer and resolves to a frozen array of caller-owned `ArrayBuffer`
copies in span order. Each call ends the open compute pass so commands run in recording order.

```ts
import { createWGSLSession, WGSL_USAGE } from '@orkestrel/wgsl'

const session = createWGSLSession(device)
const usage = WGSL_USAGE.storage | WGSL_USAGE.source | WGSL_USAGE.destination
const work = device.createBuffer({ size: 1024, usage })
const stash = device.createBuffer({ size: 1024, usage })
const batch = session.batch()
batch.write({ buffer: work }, new Uint32Array([1, 2, 3, 4]))
batch.copy({ buffer: work, offset: 256 }, { buffer: stash }, 256)
batch.clear(work, 256, 256)
const spans = batch.read([
	{ buffer: stash, offset: 0, size: 128 },
	{ buffer: stash, offset: 128, size: 128 },
])
await batch.execute()
await spans
```

### Submit or abort a batch

`flush` hands commands recorded so far to the queue while keeping the batch open on a fresh encoder
so chunked workloads settle once. `submit` hands the remaining commands to the queue, maps pending
`read` staging buffers in parallel with drain, and returns at once, and `execute` waits for the
device. `abort` discards the commands a batch has not submitted, rejects its pending reads with
`ABORT`, restores unsubmitted staging buffers synchronously, and restores flushed staging buffers
after earlier submissions drain. A session holds one open batch at a time.

```ts
import { createWGSLSession } from '@orkestrel/wgsl'

const session = createWGSLSession(device)
const first = session.batch()
first.encode(binding, { rows: 64 }, [1, 1, 1])
first.flush()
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
a 64-invocation workgroup, keep `(invocation, value)` for sealed-digest parity, and carry a
`subgroups` variant that folds subgroup partials with four accumulators in strides of 4.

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

### Use the Tier 1 primitive fragments

`WGSL_BYTES` declares `signByte`, `readWordByte`, `readWordHalf`, `unpackSignedBytes`,
`packSignedBytes`, `unpackSignedNibbles`, `unpackUnsignedNibbles`, `packNibbles`, `dotSignedBytes`,
and `dotUnsignedBytes`, with an exact `packed_4x8_integer_dot_product` variant calling
`dot4I8Packed` and `dot4U8Packed`. `WGSL_BFLOAT` declares `widenBFloat`, `narrowBFloat`,
`widenBFloatPair`, and `narrowBFloatPair`, and `WGSL_FLOAT` declares `narrowHalf`, `clampHalf`,
`clampHalfQuad`, `isFiniteFloat`, and `isNaNFloat`. `WGSL_MATH` declares `computeLogOnePlus`,
`computeExpMinusOne`, `computeHypot`, `computeLogAddExp`, `computeLogOneMinusExp`, `computeSigmoid`,
`computeSoftplus`, the `OnlineExp` log-sum-exp monoid (`emptyOnlineExp`, `pushOnlineExp`,
`mergeOnlineExp`), and the `OnlineNorm` Euclidean norm monoid (`emptyOnlineNorm`, `pushOnlineNorm`,
`mergeOnlineNorm`, `finishOnlineNorm`). `WGSL_ORDER` declares `encodeFloatOrder`,
`decodeFloatOrder`, `encodeSignedOrder`, and `decodeSignedOrder` for wait-free `atomicMax` and
total-order sorting. `WGSL_EFT` declares `FloatPair`, `computeExactSum`, `computeOrderedSum`,
`splitFloat`, and `computeExactProduct` without `fma()`. `WGSL_RANDOM` declares `computePhilox`
(10-round Random123 Philox4x32), `computeUnitFloat`, `computeOpenFloat`, `sampleNormalPair`,
`sampleExponential`, `sampleGumbel`, `narrowStochasticHalf`, and `narrowStochasticBFloat`. Each of
those seven pure fragments takes neither `Invocation` nor `Dispatch` and declares no workgroup
storage. `WGSL_JOIN` sets `workgroup: 64`, declares `joinAny(invocation: Invocation, value: bool)`
and `joinAll(invocation: Invocation, value: bool)` over an 8-byte `JoinSlot` atomic-plus-flag
struct (4 barriers) with a 68-byte `linear: true` `subgroups` variant (3 barriers), and ends with
`workgroupUniformLoad(&joinShared.flag) != 0u`. The TypeScript twins compute the same values on the
host, which makes each a reference for a test that reads a buffer back.

```ts
import {
	computeWGSLPhilox,
	decodeWGSLFloatOrder,
	encodeWGSLFloatOrder,
	narrowWGSLBFloat,
	narrowWGSLHalf,
	packWGSLBytes,
	unpackWGSLBytes,
	WGSL_EFT,
	WGSL_ORDER,
	WGSL_RANDOM,
	widenWGSLBFloat,
	widenWGSLHalf,
} from '@orkestrel/wgsl'

widenWGSLHalf(0x3c00) // 1
narrowWGSLHalf(1) // 0x3c00
widenWGSLBFloat(0x3f80) // 1
narrowWGSLBFloat(1) // 0x3f80
unpackWGSLBytes(0x80ff_7f01) // [1, 127, -1, -128]
packWGSLBytes([1, 127, -1, -128]) // 0x80ff7f01
encodeWGSLFloatOrder(-0) < encodeWGSLFloatOrder(0) // true
decodeWGSLFloatOrder(encodeWGSLFloatOrder(-1.5)) // -1.5
computeWGSLPhilox([0, 0, 0, 0], [0, 0])[0] // 0x6627e8d5
WGSL_ORDER.name // 'order'
WGSL_EFT.name // 'eft'
WGSL_RANDOM.name // 'random'
```

### Inspect a program's sections and render one fragment

`collectWGSLSections` returns the rendered text's sections in `WGSL_SECTION_ROLES` order
(`requires`, `enable`, `override`, `struct`, `dispatch`, `invocation`, `bindings`, `fragment`,
`entry`), each with its `role`, the `name` of what produced it, its `source`, and its 1-based
inclusive `line` and `end` in the `renderWGSLProgram` output, so the next section starts at
`end + 2`. A compiler message at a line maps back to the section, and for a `'fragment'` role to the
fragment, that produced it. `renderWGSLFragment` renders one fragment and every fragment it reaches
with the `requires` and `enable` directives and the `Dispatch` and `Invocation` structs, and leaves
out the uniform struct, overrides, bindings, and entry, so a tool or a test compiles it beside its
own entry.

```ts
import {
	collectWGSLSections,
	createWGSLProgram,
	createWGSLStruct,
	renderWGSLFragment,
	WGSL_SUM,
} from '@orkestrel/wgsl'

const program = createWGSLProgram({
	name: 'total',
	entry: { name: 'main', size: [64, 1, 1], source: '\tlet total = sumPartials(invocation, 1.0);' },
	slots: { destination: { access: 'read_write', element: 'f32' } },
	uniform: { name: 'shape', struct: createWGSLStruct('Shape', { count: 'u32' }) },
	uses: [WGSL_SUM],
})
const options = { extensions: { f16: false, subgroups: false } }
collectWGSLSections(program, options).map((section) => [section.role, section.name])
// [['struct', 'Shape'], ['dispatch', 'Dispatch'], ['invocation', 'Invocation'], ['bindings', 'bindings'], ['fragment', 'sumPartials'], ['entry', 'main']]
renderWGSLFragment(WGSL_SUM, options).includes('@compute') // false
```

### Trace batches on a borrowed device

Passing `trace: { mode: 'pass' }` or `{ mode: 'statement' }` records compute pass, ordered write,
and statement totals in `batch.trace` and `session.trace` after the batch settles. When
`'timestamp-query'` is active on the borrowed device and timestamp readback succeeds, pass
`duration` values are populated in both modes, and statement `duration` totals are populated in
`'statement'` mode (while staying `undefined` in `'pass'` mode).

```ts
import { createWGSLSession } from '@orkestrel/wgsl'

const tracedSession = createWGSLSession(device, { trace: { mode: 'pass', capacity: 64 } })
const tracedBatch = tracedSession.batch()
tracedBatch.encode(binding, { rows: 32 }, [1, 1, 1])
await tracedBatch.execute()
tracedBatch.trace?.dispatches // 1
tracedBatch.trace?.writes // 0
tracedSession.trace?.passes.length // 1
```

### Use the Tier 2 compute canon

Static Tier 2 fragments (`WGSL_WELFORD`, `WGSL_COMPENSATED`, `WGSL_HASH`, `WGSL_TILE`) provide pure
numerical, hash, and tile-indexing helpers without workgroup guards or name parameters, while the
eight `createWGSL*` factories build workgroup and tile fragments validated by `isWGSLIdentifier` and
invocation, partition, or tile count (returning a fresh frozen fragment on each call). All eight
collective factories take `(invocation: Invocation, dispatch: Dispatch, ...)` in both their default
bodies and their conditional variants. In `createWGSLScan`, `f32` `max` and `min` scans carry
runtime `±Infinity` across neutral slots and map exclusive logical slot `0` to the finite
`WGSL_REDUCE_IDENTITIES` boundary so the base Blelloch, 1D direct, and 2D remapped variants stay
bit-identical on `±Infinity` prefixes.

```ts
import {
	createWGSLArgReduce,
	createWGSLBroadcast,
	createWGSLMonoidReduce,
	createWGSLPairSort,
	createWGSLReduce,
	createWGSLScan,
	createWGSLSort,
	createWGSLTranspose,
	isWGSLIdentifier,
	WGSL_COMPENSATED,
	WGSL_HASH,
	WGSL_TILE,
	WGSL_WELFORD,
} from '@orkestrel/wgsl'

isWGSLIdentifier('reduceSum') // true
isWGSLIdentifier('class') // false
createWGSLReduce({ workgroup: 256, width: 32, operation: 'sum', element: 'f32' }).name // 'reduceSumF32256Width32'
createWGSLArgReduce({ workgroup: 128, operation: 'max', element: 'f32' }).name // 'argReduceMaxF32128'
createWGSLScan({ workgroup: 256, element: 'u32', exclusive: true }).name // 'scanExclusiveU32256'
createWGSLBroadcast({ workgroup: 64, element: 'f32' }).name // 'broadcastF3264'
createWGSLSort({ workgroup: 128, order: 'ascending', element: 'u32' }).name // 'sortAscendingU32128'
createWGSLPairSort({ workgroup: 128, order: 'descending', element: 'f32' }).name // 'pairSortDescendingF32128'
createWGSLMonoidReduce({ workgroup: 64, monoid: 'exp' }).name // 'monoidReduceExp64'
createWGSLTranspose({ tile: 32, element: 'f32' }).workgroup // 256
WGSL_WELFORD.name // 'welford'
WGSL_COMPENSATED.name // 'compensated'
WGSL_HASH.name // 'hash'
WGSL_TILE.name // 'tile'
```

## Conventions

The package generates no statement and parses no WGSL, so these conventions bind the author of each
fragment, and the compiler is the only check. The conventions target three failures when fragments
link beside one another: a name clash, a uniformity error, and a barrier fault.

- **Isolate each fragment.** A fragment declares no `@group`, `@binding`, `@compute`,
  `@workgroup_size`, `requires`, `enable`, `override`, or module-scope uniform global; the renderer
  emits those. A fragment takes value parameters only, never a `ptr<storage>` or `ptr<workgroup>`
  parameter.
- **Name for the reader and the linker.** Write functions as lowerCamel `{verb}{Noun}`, and avoid
  every entry in `WGSL_RESERVED_WORDS` and any name a consumer's entry body uses as a local.
  `WGSL_RESERVED_WORDS` (checked through `isWGSLIdentifier`) guards module-scope WGSL names only
  (`struct` name, `entry.name`, `uniform.name`, storage slot names, override names, and factory
  stems) and never struct field names, because struct members live in their struct's own scope.
  Write structs in PascalCase and module constants in `UPPER_SNAKE`. Declare at most one
  `var<workgroup>` per fragment, name it `{stem}Shared`, where the stem is the fragment's verb stem
  or another distinct stem when the verb's own name is taken: `sumPartials` owns `sumShared` and
  `peakPartials` owns `peakShared`. State its byte budget in the fragment's TSDoc.
- **Take `Invocation` and `Dispatch` consistently.** Parameterized collective factories
  (`createWGSLReduce`, `createWGSLArgReduce`, `createWGSLScan`, `createWGSLBroadcast`,
  `createWGSLSort`, `createWGSLPairSort`, `createWGSLMonoidReduce`, and `createWGSLTranspose`) take
  `(invocation: Invocation, dispatch: Dispatch, ...)` across both their default bodies and their
  conditional variants, while `WGSL_SUM` and `WGSL_PEAK` keep `(invocation: Invocation, value: f32)`
  for sealed-digest parity (and `WGSL_JOIN` keeps `(invocation: Invocation, value: bool)`). A grid
  helper such as `WGSL_PLACE` takes `dispatch: Dispatch`, and a pure value helper takes neither.
  `Dispatch` carries `subgroup_size` under `subgroups` and `num_subgroups` under `subgroup_id`, and
  `Invocation` carries `subgroup_invocation_id` under `subgroups` and `subgroup_id` under
  `subgroup_id`. Only a conditional variant body reads a `subgroup_*` or `num_subgroups` member.
- **Keep each variant's signature and opt into reordering.** `variants` lists ordered multi-feature
  variants (`extensions`, `languages`, `subgroup` interval containment, and `linear: true` 1D-only
  guard), and `createWGSLFragment` refuses an unconstrained variant or a variant declaring
  `'subgroup_id'` or `subgroup` bounds without `'subgroups'` in `extensions`. Each variant preserves every
  function name, parameter type, return type, and caller-visible struct layout of the default body,
  and its TSDoc states whether its result is `exact` or `reordered` against the default body.
  Collective factories attach `exact` (`0` units in the last place, ULP) subgroup variants by default and attach reordered
  subgroup variants for non-associative `f32` reductions and scans only under explicit
  `reordered: true` opt-in.
- **Branch on `Dispatch` before a barrier, never on `Invocation`.** Never return early on an
  `Invocation` condition before `workgroupBarrier()`, `storageBarrier()`, or a `subgroup*` call.
  Compute `let live = ...;` and mask with `select` or a barrier-free `if (live)`. Reserve a
  workgroup-level early return for a `Dispatch` condition, as in `readPlace(dispatch)` or
  `dispatch.subgroup_size` / `dispatch.num_subgroups`.
- **Bracket shared memory and mask subgroup lanes.** End every shared-memory helper with a trailing
  `workgroupBarrier()` after its final shared read, or return through `workgroupUniformLoad` (which
  brackets both sides). Call each `subgroup*` operation unconditionally in uniform control flow,
  mask an inactive lane with `select(identity, value, live)` using `WGSL_REDUCE_IDENTITIES` (or seed
  cross-subgroup folds from lane 0 without synthetic identity constants when preserving `±Infinity`
  and `-0.0`), and make no `subgroup_size == 32u` assumption. Never call `workgroupUniformLoad` on
  an `atomic<u32>` or `atomic<i32>`: `WGSL_JOIN` uses an 8-byte
  `JoinSlot { vote: atomic<u32>, flag: u32 }` and copies the loaded atomic vote into the plain `u32`
  `flag` field before calling `workgroupUniformLoad(&joinShared.flag) != 0u`, so a caller can return
  early on its result before a later barrier.
- **Bind with `let` and write literals in full.** Use `let` by default, and `var` only for a loop
  index, an accumulator, and a `var<workgroup>`. Suffix each integer literal with `u` or `i`, write
  each float literal with a decimal point as in `1.0`, and write an exact bit pattern as
  `bitcast<f32>(0x...u)` (and `-2147483648` as `bitcast<i32>(0x80000000u)`).
- **Guard numbers on the bit pattern.** Test for Inf and NaN with
  `(bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u`, never `x != x`. Guard each runtime divisor,
  clamp an `f16` staging write to `[-65504.0, 65504.0]`, and accumulate in `f32` without `fma()`.
  Dekker's `4097.0` split (`splitFloat` and `computeExactProduct` in `WGSL_EFT`) preserves exact
  residuals without `fma()`. A compensated or error-free operation needs a Dawn vector that proves
  the compiler did not fold it away.
- **Stride for coalescing and avoid shared-memory bank conflicts.** Assign adjacent
  `local_invocation_index` lanes to adjacent addresses. Use `swizzleTileIndex` XOR swizzle on
  power-of-two `16x16` tiles (measured `1.55x` local data share, LDS, gain, as in `createWGSLTranspose({ tile: 16, ... })`)
  and `computeTileIndex` `+1` column stride padding on `32x32` or non-power-of-two/rectangular tiles
  (as in `createWGSLTranspose({ tile: 32, ... })`); add any other shared-memory padding only with a
  measured gain on a named device. Declare no `vec3` member in a `WGSLStruct` or storage slot,
  because uniform structs allow only `u32`, `i32`, and `f32`, and `WGSL_STORAGE_ELEMENTS` excludes
  3-lane vectors whose 16-byte alignment pads 12-byte values.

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
