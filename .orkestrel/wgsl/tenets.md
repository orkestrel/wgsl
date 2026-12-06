# Tenets

The architectural boundaries for `@orkestrel/wgsl`, set by the deep-round brief and reconciled across both blind lanes on 2026-12-03, with link-time amendments approved on 2026-12-05 (`D1`). A change to any tenet needs the user's word. `AGENTS.md` and the scaffold rules it points at bind wherever these tenets are silent.

## Real WGSL, TypeScript declarations

- **Every statement is WGSL text an author wrote.** TypeScript declares shapes, links fragments, and fills closed-set template slots in the package's own general-purpose primitive factories; it never synthesizes statements from an AST or translates JavaScript/TypeScript logic.
  - At link time, the package generates six structural pieces (omitting empty sections): `requires <language>;` directives where Dawn requires them (always fed from caller-supplied `WGSLSessionOptions.languages`, keeping `0` `navigator.gpu` reads in `src/core`), `enable` directives, `override` pipeline-overridable constant declarations (`WGSLProgram.overrides`, specialized through `WGSLPrepareOptions.constants`), the uniform `struct` declaration, the `@group`/`@binding` lines, and the `@compute @workgroup_size(...)` attribute with the entry input structs.
  - Built-in parameterized primitive factories (`createWGSL*` in `factories.ts`) may interpolate only closed-set tokens — element type (`WGSLScalar` or `WGSLReduceElement`, including `vec2f` and `vec4f`), combining or selecting operator and identity literal, closed-set monoid (`WGSLMonoid`), fixed workgroup, partition width, histogram size, or tile dimension (`WGSLWorkgroup` `64 | 128 | 256`, `WGSLReduceWidth` `16 | 32 | 64 | 128 | 256`, `WGSLHistogramSize` `16 | 32 | 64 | 128 | 256`, `WGSLTileSize` `16 | 32`), and a validated WGSL identifier stem — into an author-written WGSL template literal. They never transform caller source text, parse WGSL, or build an AST, and every emitted fragment body is compiled and verified by Dawn.
  - Caller-supplied function bodies, helper functions, and entry bodies arrive as WGSL strings and reach Dawn unchanged.
- **Dawn is the only WGSL parser.** Tint's compiler and `GPUShaderModule.getCompilationInfo()` validate syntax, types, and uniformity. The package reads their messages and maps them to `WGSLError` code `COMPILE`.

## Zero transpilers, parsers, patches, and generated code

- No abstract-syntax-tree or math-DSL transpiler from TypeScript or JavaScript functions to WGSL.
- No WGSL lexer, parser, or uniformity analyzer written in TypeScript.
- No runtime source patching through `.includes`, `.replace`, `.replaceAll`, or a regular expression.
- No `new Function` or `eval` code generation. The `infer-pwa` content security policy admits `wasm-unsafe-eval` and refuses `unsafe-eval` (recorded in `@orkestrel/infer` `.orkestrel/infer/tenets.md` and `infer-pwa`), and Chromium extensions refuse it too.
- No Vite plugin and no build step for `.wgsl` imports.
- No `@webgpu/types`, `typegpu`, or `webgpu` package. WebGPU types resolve from `lib.webworker.d.ts` under `configs/src/tsconfig.core.json` (`"lib": ["ESNext", "WebWorker"]`, `"types": []`). The frozen `WGSL_USAGE`, `WGSL_MAP`, and `WGSL_STAGE` constants mirror the W3C bit values that the library declares only as types.

## Borrowed device, zero host globals

- **The session borrows its `GPUDevice`.** `createWGSLSession(device, options?)` takes the device as its primary dependency. The package never requests an adapter or a device and never calls `device.destroy()`.
- **`src/core` reads no host global.** No `navigator`, no `globalThis.navigator`, no `self`, and no `GPUBufferUsage` value. The permitted-globals row for `src:core` in `@orkestrel/scaffold` `.claude/rules/workspace.md` § Typechecking and environment isolation governs, and it names no WebGPU global.
- **Limits and extensions derive from the device.** `device.limits` and `device.features` are the single source; no option duplicates them.
- **The package ships `--src core` only**, with `@orkestrel/contract` as its sole runtime dependency.

## Domain-neutral primitive bar

- **A shipped fragment references no binding and no uniform member.** It reads only its arguments and its own workgroup storage.
- A Dawn test compiles each shipped fragment alone, in a program with one scratch slot. A fragment that names a foreign binding fails that test.
- GGUF block readers, GEMV and GEMM, RoPE, attention, LoRA, AdamW, DeltaNet, top-k, routing, and every other model kernel stay in `@orkestrel/infer` or `@orkestrel/train`.

## `0`-ULP parity invariants

- **The package never rewrites fragment text.** No algebraic rewrite, no `fma` fusion, no reordering, and no constant folding.
- **Slab writes are bit-exact.** A `Float32Array` view write produces the same IEEE-754 binary32 pattern as `readFloatBits` in `@orkestrel/infer` `src/core/helpers.ts`, and a `Uint32Array` view write of `value >>> 0` produces the two's-complement pattern for `i32` and the plain pattern for `u32`.
- **Identical linked text and override constants give an identical pipeline** on the same Dawn build and driver. Any other text change is evidence only; the sealed digest decides.
- **A moved sealed digest stops the unit.** Nothing reopens it; the change is wrong.

## Safety invariants

- **An error scope never spans an `await`.** Push, issue the calls, and pop in one synchronous block, then await the popped promises.
- **One batch is open per session** at a time, held as a bound value under `typescript.md` § Bound values.
- **A writable slot never aliases another slot's range** on the same `GPUBuffer` within one dispatch; `bind` refuses the overlap with code `VALIDATION`.

## Names

- Every export carries the `WGSL` or `WGSL_` qualifier. The package exports no bare `place`, `align`, `alignOffset`, `DeviceLimits`, or `ShaderFeatures`.
- Entity members, options, and methods are one word, under `scaffold/.claude/rules/names.md`. Discriminants take named keys such as `access` and `extension`, never `type` or `kind`.
- The fixed lifecycle vocabulary binds: `abort`, `destroy`, `execute`, and `clear` carry their `names.md` meanings.
- `scaffold surface` reports `0` collisions before any milestone lands.
