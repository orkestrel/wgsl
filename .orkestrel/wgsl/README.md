# Campaign index (`.orkestrel/wgsl/`)

`@orkestrel/wgsl` is a `--src core` package that prepares and runs real WGSL compute programs on a borrowed `GPUDevice`. Its first consumer is `@orkestrel/infer`: milestone `M3` rehearses the package on `GraphicsEncoder` (499 lines), and milestone `M4` migrates `GraphicsForward` and `GraphicsBackward` after infer Step 8c-1 (`s8c1`) folds. The design comes from one blind deep round on 2026-12-03: Claude Fable 5.2 held the subjective lane and Gemini 4 Carbon held the objective lane, and neither read the other.

## Root campaign files

- [`tenets.md`](tenets.md): the non-negotiable architectural boundaries.
- [`ledger.md`](ledger.md): settled decisions, Track B deferrals with reopen triggers, the permanent `KILL` ledger, and the decisions owed to the user.
- [`plan.md`](plan.md): milestones `M0`–`M4` with tasks, files, commands, exit gates, lane hours, and pre-execution blockers.

## Research

- [`research/architecture.md`](research/architecture.md): the reconciled technical design, with the proposed `src/core` contracts, WGSL layout rules, caching mechanics, safety invariants, the TypeGPU comparison, and the `scaffold surface` collision audit.
- [`research/fable-design.md`](research/fable-design.md): Claude Fable 5.2's blind subjective report with its session metadata, archived word for word apart from the path substitutions its archive record lists.
- [`research/carbon-design.md`](research/carbon-design.md): Gemini 4 Carbon's blind objective report, archived the same way.

When an archive and the ledger disagree, the ledger governs.

## Folder conventions

This folder follows the layout of infer's campaign folder (`infer/.orkestrel/infer/`):

- The root holds this index, `tenets.md`, `ledger.md`, and `plan.md`, and nothing else.
- `research/` holds designs and lane reports; a design ruling lives in `ledger.md`, and a research file points at it.
- Every file cites a repository-relative path, never a machine path or a path git ignores, so the campaign sweep reports nothing here.
- Headings use sentence case, and dates use `YYYY-MM-DD`.
