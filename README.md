# @orkestrel/wgsl

> Typed WGSL compute declarations, fragment linking, and prepared batch execution on a borrowed `GPUDevice`.

`@orkestrel/wgsl` declares WGSL compute programs in TypeScript, links author-written fragments with
ordered conditional `variants` and pipeline `overrides`, and executes prepared batches on a borrowed
WebGPU `GPUDevice`.

## Install

Install the package from npm:

```sh
npm install @orkestrel/wgsl
```

## Capabilities

The `@orkestrel/wgsl` entry is host-independent and reads no browser or Node global:

- **Declarations and linking.** `createWGSLStruct` lays out `u32`, `i32`, and `f32` uniform structs;
  `createWGSLFragment` binds ordered conditional `variants` over `extensions`, `languages`,
  `subgroup` bounds, and `linear` workgroups; `createWGSLProgram` declares storage slots (scalars,
  `f16`, 2-lane and 4-lane vectors, and `read_write` atomics), pipeline `overrides`, and
  dependency-ordered fragment linking; `renderWGSLProgram` and `collectWGSLSections` emit WGSL text
  with compiler-error line attribution.
- **Prepared execution and batching.** `createWGSLSession` caches shader modules separately from
  override-specialized compute pipelines, reports `extensions`, `languages`, and `subgroup` bounds,
  and opens one `WGSLBatch` at a time. `WGSLBatch` keeps one compute pass open across dispatches,
  uploads aligned uniforms through `WGSLSlab`, records ordered `write`, `copy`, `clear`, and
  coalesced `read(spans)` operations over pooled staging buffers, and traces passes and GPU
  timestamps when enabled.
- **Math and compute canon.** Static Tier 1 and numerical fragments cover `WGSL_PLACE`, `WGSL_SUM`,
  `WGSL_PEAK`, `WGSL_HALF`, `WGSL_BYTES`, `WGSL_BFLOAT`, `WGSL_FLOAT`, `WGSL_MATH`, `WGSL_JOIN`,
  `WGSL_WELFORD`, `WGSL_COMPENSATED`, `WGSL_HASH`, `WGSL_TILE`, `WGSL_ORDER`, `WGSL_EFT`, and
  `WGSL_RANDOM`, paired with TypeScript host twins (`widenWGSLHalf`, `narrowWGSLHalf`,
  `widenWGSLBFloat`, `narrowWGSLBFloat`, `unpackWGSLBytes`, `packWGSLBytes`, `encodeWGSLFloatOrder`,
  `decodeWGSLFloatOrder`, and `computeWGSLPhilox`). Parameterized factories (`createWGSLReduce`,
  `createWGSLArgReduce`, `createWGSLScan`, `createWGSLBroadcast`, `createWGSLSort`,
  `createWGSLPairSort`, `createWGSLMonoidReduce`, and `createWGSLTranspose`) build exact-by-default
  workgroup collectives with explicit opt-in subgroup reordering.

## Guide

See [`guides/wgsl.md`](guides/wgsl.md) for the complete API surface, failure codes, worked patterns,
and fragment authoring conventions.

## Development

Install dependencies and run the test suites:

```sh
npm install
npm test
```
