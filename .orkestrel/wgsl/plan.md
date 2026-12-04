# `@orkestrel/wgsl` plan (`M0`–`M4`)

## Goal

Ship `@orkestrel/wgsl@0.0.1`, a `--src core` package that declares WGSL compute programs in TypeScript, links author-written WGSL fragments, and runs prepared statements on a borrowed `GPUDevice` (`research/architecture.md`). Then move `@orkestrel/infer`'s three WebGPU classes onto it, deleting their bespoke shader, uniform, bind-group, and staging plumbing.

## Exit criterion

The plan closes when every condition in the following list holds:

- `@orkestrel/wgsl@0.0.1` is live on npm with `prepublishOnly` green.
- Infer's `GraphicsEncoder`, `GraphicsForward`, and `GraphicsBackward` run through `@orkestrel/wgsl` with every sealed digest unmoved.
- `compilePassShader`, `buildPassUniforms`, `createPassPipeline`, and `encodePass` have 0 call sites in infer's `src/`.
- Infer `ROADMAP.md` item 12 is retired on the user's word.

## Timing truth

Infer Step 8c-1 (`s8c1`, `infer/ROADMAP.md` `#38`) lands first, in infer's `s8c1` worktree. It brings `attendBwd` collaborative tiling, `GraphicsBackward` pass coalescing and bind-group caching, and the `(3f)` relocation of `GraphicsForward` and `GraphicsBackward` to `src/core` with a borrowed `GPUDevice`. The plan sequences around it:

- `M3` rehearses the package on `GraphicsEncoder`, which stays in `infer/src/browser/encoders/` in both trees. On 2026-12-03 it holds 499 lines on infer `main` and 497 in the `s8c1` worktree.
- `M4` migrates `GraphicsForward` and `GraphicsBackward` only after `s8c1` folds. On 2026-12-03 the `s8c1` copies hold 3,399 and 5,301 lines, against 3,393 and 5,185 on infer `main`, and the worktree is still changing them.
- `M4` therefore measures against the `s8c1` fold, never against the 915.6 ms of host pass overhead Carbon reads in `0.0.1`'s `GraphicsBackward`, which `s8c1`'s pass coalescing targets.

## Repositories

- **`@orkestrel/wgsl`:** this repository, `main` at `e545997` (initial scaffold), no `node_modules` on 2026-12-03.
- **`@orkestrel/infer`:** the sibling `infer` checkout, the consumer for `M3` and `M4`; `s8c1` sits in a worktree of that checkout.
- **`@orkestrel/contract`:** `^0.0.28` on npm, the sole runtime dependency.
- **`@orkestrel/scaffold`:** `^0.0.154`, the canon.

## Pre-execution blockers

| # | Blocker | Blocks | Clears when |
| --- | --- | --- | --- |
| B1 | `@orkestrel/contract` range is `^0.0.0` (`package.json:63`) and no `node_modules` exists, so no gate can run | Every milestone | `M0` sets `^0.0.28` and runs `npm install` |
| B2 | No test project reaches a real device | `M0` Dawn probes, `M2` Dawn suite | User approved (2026-12-03): add `playwright`, `@vitest/browser-playwright`, and `service:dawn` at `M0` |
| B3 | `DESTROYED` and `ABORT` error codes | `M1` `errors.ts` | Cleared by user ruling (2026-12-03) |
| B4 | Infer's `(3e)` `KILL` wording | `M3` landing in infer | Cleared by user ruling (2026-12-03); amended in infer `.orkestrel/infer/plan.md` |
| B5 | `@orkestrel/wgsl@0.0.1` publish before `M3` `infer/main` land | `M3` landing on infer `main` | Rehearse `M3` with `swap.ts --pin`; publish `@orkestrel/wgsl@0.0.1` with OTP after `M2` |
| B6 | `s8c1` rewrites `GraphicsForward.ts` and `GraphicsBackward.ts` | `M4` | `s8c1` folds onto infer `main` with its audit closed |
| B7 | Item 12 belongs to the user (`infer/ROADMAP.md:15-16`) | `M4` close | Cleared by user ruling (2026-12-03); retired to `@orkestrel/wgsl` in `infer/ROADMAP.md` |

## Sequence

Lane hours derive from infer's commit-time pace (`infer/.orkestrel/infer/plan.md:73-76`) and include each milestone's audit. No measurement of this package exists. The reconciled column takes the midpoint between the two lanes, weighted toward Fable where `s8c1` does not shrink the work and toward Carbon where it does.

| Milestone | Holds | Fable 5.2 | Carbon | Reconciled | Riskiest part |
| --- | --- | --- | --- | --- | --- |
| `M0` | Install, test-project ruling, type probe, 6 Dawn probes, `scaffold surface` dry run | 2.0 | 0.5–1.0 | 1.5 | Headless Chromium exposing a WebGPU adapter on the lane host |
| `M1` | Types, constants, errors, validators, scalar struct, fragment, linker, program, slab writer, Node tests, guide | 6.0 | 3.0–4.0 | 4.5 | Variant rendering with one signature across `subgroups` on and off |
| `M2` | Session, statement, batch, staging pool, 4 primitives, Dawn suite, bench, state matrix | 9.5 | 4.5–5.5 | 7.5 | Dynamic-offset coalescing under flush-on-full |
| `M3` | `GraphicsEncoder` rehearsal with the digest gate | 5.0 | 2.5–3.5 | 3.5 | The entry input struct moving the embedding digest |
| `M4` | `GraphicsForward` and `GraphicsBackward` migration, plumbing removal, item 12 retired | 14.0 | 6.0–8.0 | 10.0 | Porting `PASS_SOURCES`, `MULTIPLY_PARTS`, `TRANSPOSE_PARTS`, and `BACKWARD_PASS_SOURCES` with 0 digest movement |
| Total | | 36.5 | 16.5–22.0 | 27.0 | |

## Rehearsal ladder

Each rung proves a mechanism before the next, costlier rung runs it. A rung that fails stops the ladder at that rung.

1. **Node `src:core`.** Layout tables against hand-written fixtures, slab bytes against `buildPassUniforms` output, diamond dedup, cycle refusal, variant selection, `enable` order, and a recorder `GPUDevice` for lifecycle, error-scope order, and pass coalescing.
2. **Dawn 10-line tests (`service:dawn`).** Real programs of about 10 lines of WGSL each, on a real device in Chromium.
3. **`test:bench`.** `batch.encode` against a hand-written raw loop on the same statements.
4. **`M3` `GraphicsEncoder`.** One real consumer class, one sealed digest.
5. **`M4` `GraphicsBackward` and `GraphicsForward`.** The full consumer, every sealed digest.

## `M0`: install and probes

Tasks:

1. Set `@orkestrel/contract` to `^0.0.28` in `package.json` and run `npm install`.
2. After decision owed 1, add `playwright` and `@vitest/browser-playwright` to `devDependencies`, create `tests/setupServices.ts` and `tests/services/dawn/`, and let scaffold's configuration register `service:dawn` and `test:service:dawn` (`tests/config.test.ts:1054-1066`).
3. Write a type probe in the git-ignored probe directory that compiles under `configs/src/tsconfig.core.json` and names `GPUDevice`, `GPUBufferBinding`, `GPUComputePassEncoder`, and the 5-argument `setBindGroup` overload.
4. Run 6 Dawn probes in the same directory, and record each outcome in `ledger.md`:
   - (a) An entry input struct carrying `local_invocation_index`, `workgroup_id`, and, under `enable subgroups;`, `subgroup_invocation_id` and `subgroup_size`, passed by value to a helper function.
   - (b) A dynamic uniform offset through `setBindGroup(1, group, Uint32Array, 0, 1)` with `hasDynamicOffset: true`, at offsets 0 and 256.
   - (c) Synchronous `pushErrorScope` and `popErrorScope` under `Promise.all` of 2 concurrent `prepare` calls, one valid and one invalid, with the error attributed to the invalid one.
   - (d) Slab reuse after submit: `writeBuffer` to range R, submit, `writeBuffer` to R again, submit, and read both dispatches' outputs as distinct.
   - (e) One `GPUBuffer` bound to a `read` slot and a `read_write` slot over disjoint ranges in one dispatch: Dawn's verdict rules the aliasing guard's disjoint-range case.
   - (f) The `service:dawn` route: a Vitest browser-mode project that imports `@src/core` directly, or a Node test that drives a Chromium page through `playwright`. Prefer browser mode where `tests/config.test.ts` admits it.
5. Run `npx scaffold surface` over the empty barrel.

Files: `package.json`, `package-lock.json`, `tests/setupServices.ts`, and `tests/services/dawn/`; the probe files stay in the git-ignored probe directory and leave after their outcomes are recorded.

Verification commands:

```sh
npm run format:check && npm run lint:check && npm run check
npm run test:src:core && npm run test:policy && npm run test:config
npx scaffold surface
```

Exit gates:

- `format:check`, `lint:check`, and `check` exit `0`.
- `test:src:core`, `test:policy`, and `test:config` pass with `0` failures.
- 6 of 6 Dawn probes recorded with an outcome; any outcome that contradicts a ledger ruling returns that ruling to the ledger before `M1`.
- `scaffold surface` reports `0` collisions.

## `M1`: declarations and the linker

Tasks:

1. Write `src/core/constants.ts` and `src/core/types.ts` first (`WGSL_ERROR_CODES`, `WGSL_SCALARS`, `WGSL_ACCESSES`, `WGSL_EXTENSIONS`, `WGSL_USAGE`, `WGSL_MAP`, `WGSL_STAGE`, `WGSL_UNIFORM_SIZE`, plus every `*Interface`, `*Options`, `*Input`, and `*Result` contract from `research/architecture.md`), and audit both against `AGENTS.md`, `names.md`, `writing.md`, `patterns.md`, `npm run check`, and `npx scaffold surface` before implementing classes or helpers.
2. Write `src/core/errors.ts` (`WGSLError`, `isWGSLError`), `src/core/validators.ts`, `src/core/helpers.ts` (`collectWGSLFragments`, `renderWGSLProgram`, `computeWGSLGrid`, `computeWGSLOffset`), and `src/core/factories.ts` (`createWGSLStruct`, `createWGSLFragment`, `createWGSLProgram`).
3. Write `src/core/WGSLSlab.ts` implementing `WGSLSlabInterface` in strict signature parity, tested in Node over a recorder `GPUDevice` that captures `queue.writeBuffer` bytes.
5. Export every file from `src/core/index.ts` and replace the empty-barrel assertion at `tests/src/core/index.test.ts:6`.
6. Write `guides/wgsl.md`, link it from `guides/README.md`, add `test:guides` to the `test` chain (and `test:setup` when a `tests/setup.test.ts` lands), and replace the placeholder description at `package.json:4`.

Files: `src/core/{constants,types,errors,validators,helpers,factories,WGSLSlab,index}.ts`, `tests/src/core/{errors,validators,helpers,factories,WGSLSlab,index}.test.ts`, `tests/setup.ts`, `tests/setup.test.ts`, `guides/wgsl.md`, `guides/README.md`, `README.md`, `package.json`. No `constants.test.ts` exists: `tests.md:62` forbids a test file for `constants.ts` alone, so the W3C bit values of `WGSL_USAGE`, `WGSL_MAP`, and `WGSL_STAGE`, with `WGSL_UNIFORM_SIZE`, `WGSL_EXTENSIONS`, and `WGSL_ERROR_BRAND`, are asserted in `tests/src/core/index.test.ts` (`wgsl-m1-audit` D6 ruling, 2026-12-03).

Verification commands:

```sh
npm run format:check && npm run lint:check && npm run check
npm run test:src:core && npm run test:guides && npm run test:policy && npm run test:config
npm run build && npm run test:distribution
npx scaffold surface
```

Exit gates:

- Scalar struct layouts equal hand-written fixtures for at least 3 of infer's uniform blocks (`infer/src/core/constants.ts:431-440`, `:1825-1837`, `:1902-1912`), member by member, every member a `u32` as in infer.
- `WGSLSlab` upload bytes equal `buildPassUniforms` (`infer/src/core/helpers.ts:30394-30406`) output word for word on the same 3 blocks, and on a mixed `u32`, `f32`, and `i32` block carrying `-0`, a subnormal, and a negative `i32`, because no infer block declares an `f32` or `i32` member.
- A diamond DAG renders its shared fragment exactly 1 time; a cycle throws `VALIDATION` naming the cycle path; 2 distinct fragments with one name throw `VALIDATION`.
- `enable f16;` precedes `enable subgroups;` when both are active, and neither appears when no linked fragment's active variant needs it.
- `test:src:core` reports `0` failures, with a `tests` duration of at most 300 ms.
- `test:distribution` passes, including a cross-copy `isWGSLError` case.
- `test:guides` passes; `scaffold surface` reports `0` collisions.

## `M2`: prepared execution and primitives

Tasks:

1. Audit and freeze every execution interface in `src/core/types.ts` (`WGSLSessionInterface`, `WGSLStatementInterface`, `WGSLBatchInterface`, `WGSLBinding`, options, inputs, and result types) against `AGENTS.md`, `names.md`, `writing.md`, `patterns.md`, and `npx scaffold surface` first, then implement `src/core/WGSLStatement.ts`, `src/core/WGSLBatch.ts`, and `src/core/WGSLSession.ts` with each class implementing its `*Interface` in strict parity, and add `createWGSLSession` to `factories.ts`.
2. Add `WGSL_PLACE`, `WGSL_SUM`, `WGSL_PEAK`, and `WGSL_HALF` to `constants.ts`, with infer's statements verbatim and the signatures recast onto the entry input struct.
3. Write the state matrix `tests/fixtures/matrices/session.md`: states `open`, `batched`, `failed`, and `destroyed`, against `prepare`, `batch`, `encode`, `read`, `submit`, `execute`, `abort`, and `destroy`, run by `orkestrel-matrix` from `tests/src/core/integration.test.ts`.
4. Write Node tests over a recorder `GPUDevice` and the Dawn suite under `tests/services/dawn/`.
5. Write `tests/src/core/WGSLBatch.bench.ts`: `batch.encode` against a raw loop on the same statements, plus an identical-sides calibration pair.

Dawn suite cases: a struct round trip; a diamond `WGSL_HALF` plus `WGSL_SUM` with `subgroups` off and on; a `COMPILE` error carrying line and column; 300 dispatches that cross at least 1 flush; each primitive compiled alone (4 cases); a destroyed session; aliased writable slots; `encode` after `submit`; a second open batch; `destroy` with reads in flight; a `writeBuffer` made while a batch is open.

Files: `src/core/{WGSLStatement,WGSLBatch,WGSLSession,constants,factories,index}.ts`, `tests/src/core/*.test.ts`, `tests/src/core/WGSLBatch.bench.ts`, `tests/services/dawn/*.test.ts`, `tests/fixtures/matrices/session.md`, `guides/wgsl.md`.

Verification commands:

```sh
npm run format:check && npm run lint:check && npm run check
npm run test:src:core && npm run test:guides && npm run test:policy && npm run test:config
npm run test:service:dawn
npm run test:bench
npm run prepublishOnly
```

Exit gates:

- `test:service:dawn` passes every case, and 4 of 4 primitives compile alone.
- After a statement's first use, 1,000 `encode` calls and their `submit` read `0` `createBuffer`, `0` `createBindGroup`, `0` `createShaderModule`, and `0` `createComputePipeline` or `createComputePipelineAsync` calls on a counting device.
- The identical-sides calibration ratio lies in `[0.95, 1.05]`, and the `batch.encode` median per dispatch is at most `1.15x` the raw loop median. The absolute nanoseconds per dispatch are recorded beside Carbon's 500 ns budget.
- Every matrix cell holds its ruled outcome, and `prepublishOnly` exits `0`.
- `@orkestrel/wgsl@0.0.1` publishes after decision owed 5, with the user's OTP.

## `M3`: `GraphicsEncoder` rehearsal

Tasks:

1. In an infer worktree pinned to `file:../wgsl`, port `VISION_PASS_SOURCES` to `WGSLFragment` and `WGSLProgram` declarations.
2. Replace the encoder's pipeline cache (`GraphicsEncoder.ts:68`), bind-group caches (`:69-70`), string keys (`:309-311`, `:336`), and uniform slab with one `WGSLSession` and its statements.
3. Keep `encode(image, signal?)` (`GraphicsEncoder.ts:241`) and map an aborted signal through `ABORT`.
4. After decision owed 5, land on infer `main` against `@orkestrel/wgsl@^0.0.1`. Relocating the encoder to `src/core` stays outside `M3`.

Files: `infer/src/browser/encoders/GraphicsEncoder.ts`, `infer/src/core/constants.ts` (vision sources), `infer/package.json`, `infer/guides/infer.md`, `infer/tests/src/browser/encoders/GraphicsEncoder.test.ts`.

Verification commands, run in infer:

```sh
npm run format:check && npm run lint:check && npm run check
npm run test:src:browser -- GraphicsEncoder
npm run test:guides && npx scaffold surface
```

Exit gates:

- The `ImageEmbedding` SHA-256 digest equals the pre-migration commit's on the same device and driver (`0` ULP).
- The cosine against the CPU stays `0.999997`, the reading recorded at `0.0.3` (`infer/.orkestrel/infer/plan.md:236`).
- `steadyCreateBufferCalls` reads `0`.
- The `640x480` median is at most `1.02x` the pre-migration median, interleaved on one device in a `--solo` window (`0.0.3` baseline 1,751.4 ms).
- `GraphicsEncoder.test.ts` passes 3 of 3, infer's tree-wide gates pass, and `scaffold surface` reports `0` collisions.

## `M4`: `GraphicsForward` and `GraphicsBackward`

Tasks:

1. After `s8c1` folds, port `PASS_SOURCES`, `MULTIPLY_PARTS`, `TRANSPOSE_PARTS`, and `BACKWARD_PASS_SOURCES` to `WGSLFragment` and `WGSLProgram` declarations; the `Q8_0` reader's own `@group(0) @binding(2)` (`infer/src/core/constants.ts:334`) becomes a declared slot.
2. Replace the magic entry selection (`infer/src/core/helpers.ts:23744`, `:23753-23754`) with named statements chosen at plan time.
3. Move both classes onto `WGSLSession`, `WGSLBatch`, and `batch.read`, removing the `#encoder` and `#computePass` call slots and the duplicated bind-group caches.
4. Delete `compilePassShader`, `buildPassUniforms`, `createPassPipeline`, `encodePass`, and the `readFloatBits` uniform packing, with their tests and guide rows.
5. Retire infer `ROADMAP.md` item 12 on the user's word.

Files: `infer/src/core/forwards/GraphicsForward.ts`, `infer/src/core/backwards/GraphicsBackward.ts`, `infer/src/core/{constants,helpers,types}.ts`, `infer/guides/infer.md`, `infer/ROADMAP.md`, their tests.

Verification commands, run in infer and then in train:

```sh
npm run format:check && npm run lint:check && npm run check
npm run test:src:core && npm run test:src:browser && npm run test:guides
npx scaffold surface
```

Exit gates:

- Every `0.0.1` `strict: true` sealed digest is unmoved, and backward losses are bit-equal to the `s8c1` fold on the same device.
- The whole training step median is at most `1.02x` the `s8c1` fold median, interleaved in a `--solo` window.
- A warm step reads `0` `createBuffer` and `0` `createBindGroup` calls.
- `compilePassShader`, `buildPassUniforms`, `createPassPipeline`, and `encodePass` have `0` call sites in infer's `src/`.
- Infer's and train's tree-wide gates pass, and `scaffold surface` reports `0` collisions in both.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | A moved digest in `M3` or `M4` stops the unit | None; the change is wrong |
| Dawn probes | A probe outcome contradicts a ledger ruling | The ledger rules again before the next milestone |
| Names | `scaffold surface` reports a collision | A rename inside `@orkestrel/wgsl` before landing |
| Speed | A `1.02x` gate fails on a `--solo` reading | One repair round, then a ruling under infer's "settle performance at reasonable times" decision |

## State

- **2026-12-03:** the blind deep round closed with both reports archived under `research/`, and this folder holds the reconciled design; pre-`M0` decisions 1–5 are approved in `ledger.md`.
- **2026-12-04:** `M0`, `M1`, and `M2` closed: quiet solo `test:bench` passed (`2/2`, `350.20 ns/dispatch` vs `307.20 ns` raw, `1.14x` ratio, `1.005` calibration), `prepublishOnly` exited `0`, and `scaffold surface` reported `0` collisions; awaiting `0.0.1` npm publish OTP and moving into `M3` rehearsal.
