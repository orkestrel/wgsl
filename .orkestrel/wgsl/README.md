# Campaign index (`.orkestrel/wgsl/`)

`@orkestrel/wgsl` is a `--src core` package that prepares and runs WGSL compute programs on a borrowed `GPUDevice`. Version `0.0.1` (`3200702`) is live on npm, `0.0.2` (`266d440`) holds the `@orkestrel/contract@^0.0.29` and `@orkestrel/scaffold@^0.0.155` release visit, and milestones `M0` through `M3` are closed (`GraphicsEncoder` migrated in `@orkestrel/infer` `0.0.5`, commit `70d57b7`). This folder tracks `@orkestrel/wgsl@0.0.3` (`WGSLBatch.copy`, `WGSLBatch.clear`, and `WGSLSession` `resolveOptions`) and milestone `M4` (`GraphicsForward` and `GraphicsBackward`).

## Root campaign files

- [`tenets.md`](tenets.md): non-negotiable architectural boundaries.
- [`ledger.md`](ledger.md): chronological unit and ruling entries, settled decisions, and the permanent `KILL` ledger.
- [`plan.md`](plan.md): pre-`M4` counting probes, `0.0.3`, `M4`, exit gates, stops, Track B deferrals, and state.

## Research

- [`research/architecture.md`](research/architecture.md): reconciled technical design covering `src/core` contracts, WGSL layout rules, caching mechanics, safety invariants, and the `scaffold surface` collision audit.
- [`research/fable-design.md`](research/fable-design.md): archived subjective design-round report (scheduled for deletion at `M4` close).
- [`research/carbon-design.md`](research/carbon-design.md): archived objective design-round report (scheduled for deletion at `M4` close).

When an archive and the ledger disagree, the ledger governs.

## Folder conventions

This folder follows the layout convention used across Orkestrel package campaigns:

- The root holds this index, `tenets.md`, `ledger.md`, and `plan.md`, and nothing else.
- `research/` holds designs and archived reports; a design ruling lives in `ledger.md`, and a research file points at it.
- Every file cites repository-relative tracked paths, commits, or published URLs, never machine paths or git-ignored paths, so the campaign sweep reports nothing here.
- Headings use sentence case, and dates use `YYYY-MM-DD`.
