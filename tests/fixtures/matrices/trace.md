# Trace

What `batch.trace` and `session.trace` report across tracer modes, device `'timestamp-query'` support, session lifecycle states, and batch settlement states.

## Reading

- A row is one rule. Every matching row fires, and two rows that can match one subject never disagree on an outcome.
- A blank condition cell matches any value. `not x` matches every value but `x`, and `a | b` matches either value.
- `mode` names whether the session opens its tracer (`off`, `pass`, or `statement`).
- `features` names whether the device exposes `'timestamp-query'` (`plain` without it, `timestamp` with it).
- `session` names the session state when `session.trace` is read (`open`, `batched`, `failed`, or `destroyed`).
- `batch` names the state of the inspected batch handle when `batch.trace` is read (`open` before `submit`, `pending` after `submit` while `onSubmittedWorkDone` is held, `settled` after settlement, `aborted` after `abort`, `faulted` after a device failure).
- `prior` names whether a settled traced batch already completed on this session before the inspected batch (`absent` or `settled`).
- `batchTrace` and `sessionTrace` report `absent` (`undefined`), `structural` (`WGSLTraceRecord` carrying counts including `writes`, `passes`, and `statements` with every `duration` `undefined`), or `timed` (`WGSLTraceRecord` with finite nanosecond `duration` values).

## Axes

| column       | part      | from                                                                                           |
| ------------ | --------- | ---------------------------------------------------------------------------------------------- |
| mode         | condition | `off`, `pass`, or `statement`                                                                  |
| features     | condition | `plain` without `'timestamp-query'`, or `timestamp` with it                                    |
| session      | condition | `open`, `batched`, `failed`, or `destroyed`                                                    |
| batch        | condition | `open`, `pending` (submitted before settlement), `settled`, `aborted`, or `faulted`            |
| prior        | condition | `absent` or `settled` before the inspected batch                                               |
| batchTrace   | outcome   | `absent` when `batch.trace` is `undefined`, `structural` when untimed, or `timed` when timed   |
| sessionTrace | outcome   | `absent` when `session.trace` is `undefined`, `structural` when untimed, or `timed` when timed |

## Rulings

| ruling                                                                                                   | from                                                            |
| -------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Reading `trace` never throws and changes no state; `session.trace` keeps the last settled traced record. | `.orkestrel/wgsl/ledger.md`, `src/core/WGSLSession.ts`          |
| Missing `'timestamp-query'` yields structural counts with every `duration` `undefined`.                  | `src/core/WGSLBatch.ts` (`#resolve`, `#time`), `WGSLSession.ts` |

## Off

| id      | mode | features | session | batch | prior | batchTrace | sessionTrace | why                                                               | state | today |
| ------- | ---- | -------- | ------- | ----- | ----- | ---------- | ------------ | ----------------------------------------------------------------- | ----- | ----- |
| trace-1 | off  |          |         |       |       | absent     | absent       | When tracing is `'off'`, neither batch nor session holds a trace. | holds |       |

## Traced plain device

| id       | mode              | features | session   | batch                                 | prior   | batchTrace | sessionTrace | why                                                                                                             | state | today |
| -------- | ----------------- | -------- | --------- | ------------------------------------- | ------- | ---------- | ------------ | --------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| trace-2  | pass \| statement | plain    | batched   | open                                  | absent  | absent     | absent       | An open batch has not settled, and no prior batch settled.                                                      | holds |       |
| trace-3  | pass \| statement | plain    | batched   | open                                  | settled | absent     | structural   | An open batch has not settled, while the session keeps its prior settled structural trace.                      | holds |       |
| trace-4  | pass \| statement | plain    | open      | pending                               | absent  | absent     | absent       | Before settlement completes, a submitted batch has not read timestamps or built its record.                     | holds |       |
| trace-5  | pass \| statement | plain    | open      | pending                               | settled | absent     | structural   | While a submitted batch is pending, the session keeps its prior settled structural trace.                       | holds |       |
| trace-6  | pass \| statement | plain    | open      | settled                               |         | structural | structural   | A settled traced batch without `'timestamp-query'` sets both `batch.trace` and `session.trace` structurally.    | holds |       |
| trace-7  | pass \| statement | plain    | open      | aborted                               | absent  | absent     | absent       | An aborted batch produces no trace, and no prior batch settled.                                                 | holds |       |
| trace-8  | pass \| statement | plain    | open      | aborted                               | settled | absent     | structural   | An aborted batch produces no trace, leaving the session's prior structural trace intact.                        | holds |       |
| trace-9  | pass \| statement | plain    | failed    | faulted \| aborted \| open \| pending | absent  | absent     | absent       | A faulted, aborted, open, or pending batch on a failed session holds no settled trace if none settled before.   | holds |       |
| trace-10 | pass \| statement | plain    | failed    | faulted \| aborted \| open \| pending | settled | absent     | structural   | A failed session keeps its last settled structural trace, while the non-settled batch stays `undefined`.        | holds |       |
| trace-11 | pass \| statement | plain    | failed    | settled                               |         | structural | structural   | Losing the device after a batch settled leaves both the settled batch's and session's structural traces intact. | holds |       |
| trace-12 | pass \| statement | plain    | destroyed | settled                               |         | structural | structural   | Destroying the session preserves both the last settled batch's and session's structural traces.                 | holds |       |
| trace-13 | pass \| statement | plain    | destroyed | faulted \| aborted \| open            | absent  | absent     | absent       | Destroying with no settled prior batch leaves both `undefined`.                                                 | holds |       |
| trace-14 | pass \| statement | plain    | destroyed | faulted \| aborted \| open            | settled | absent     | structural   | Destroying keeps the session's prior settled structural trace while non-settled batches remain `undefined`.     | holds |       |

## Traced timestamp device

| id       | mode              | features  | session   | batch                                 | prior   | batchTrace | sessionTrace | why                                                                                                         | state | today |
| -------- | ----------------- | --------- | --------- | ------------------------------------- | ------- | ---------- | ------------ | ----------------------------------------------------------------------------------------------------------- | ----- | ----- |
| trace-15 | pass \| statement | timestamp | batched   | open                                  | absent  | absent     | absent       | An open batch has not settled, and no prior batch settled.                                                  | holds |       |
| trace-16 | pass \| statement | timestamp | batched   | open                                  | settled | absent     | timed        | An open batch has not settled, while the session keeps its prior settled timed trace.                       | holds |       |
| trace-17 | pass \| statement | timestamp | open      | pending                               | absent  | absent     | absent       | Before settlement completes, a submitted batch has not read timestamps or built its record.                 | holds |       |
| trace-18 | pass \| statement | timestamp | open      | pending                               | settled | absent     | timed        | While a submitted batch is pending, the session keeps its prior settled timed trace.                        | holds |       |
| trace-19 | pass \| statement | timestamp | open      | settled                               |         | timed      | timed        | A settled traced batch with `'timestamp-query'` sets both `batch.trace` and `session.trace` with durations. | holds |       |
| trace-20 | pass \| statement | timestamp | open      | aborted                               | absent  | absent     | absent       | An aborted batch produces no trace, and no prior batch settled.                                             | holds |       |
| trace-21 | pass \| statement | timestamp | open      | aborted                               | settled | absent     | timed        | An aborted batch produces no trace, leaving the session's prior timed trace intact.                         | holds |       |
| trace-22 | pass \| statement | timestamp | failed    | faulted \| aborted \| open \| pending | absent  | absent     | absent       | A faulted, aborted, open, or pending batch on a failed session holds no settled trace if none settled.      | holds |       |
| trace-23 | pass \| statement | timestamp | failed    | faulted \| aborted \| open \| pending | settled | absent     | timed        | A failed session keeps its last settled timed trace, while the non-settled batch stays `undefined`.         | holds |       |
| trace-24 | pass \| statement | timestamp | failed    | settled                               |         | timed      | timed        | Losing the device after a batch settled leaves both the settled batch's and session's timed traces intact.  | holds |       |
| trace-25 | pass \| statement | timestamp | destroyed | settled                               |         | timed      | timed        | Destroying the session preserves both the last settled batch's and session's timed traces.                  | holds |       |
| trace-26 | pass \| statement | timestamp | destroyed | faulted \| aborted \| open            | absent  | absent     | absent       | Destroying with no settled prior batch leaves both `undefined`.                                             | holds |       |
| trace-27 | pass \| statement | timestamp | destroyed | faulted \| aborted \| open            | settled | absent     | timed        | Destroying keeps the session's prior settled timed trace while non-settled batches remain `undefined`.      | holds |       |
