# Session

What state a `WGSLSession`, its prepared statement, and the batch it opened last reach after each session call, statement call, batch call, or device loss, and what that call returns.

## Reading

- A row is one rule. Every matching row fires, and two rows that can match one subject never disagree on an outcome.
- A blank condition cell matches any value. `not x` matches every value but `x`, and `a | b` matches either value.
- `from` and `to` name the session's state. `open`, `failed`, and `destroyed` are the values `session.status` reports. `batched` is an `open` session that holds an open batch, so `session.batch()` refuses with `VALIDATION`.
- The batch events act on the batch the session's last `batch()` call returned. The fixture opens, encodes, and executes one batch before it arranges any state, so that handle always exists.
- `last` names how that handle stands before the event: `open` until it ends, `settled` after a submission the device finished cleanly, `faulted` after a submission the device refused, and `aborted` after `abort`. In `batched` it is always `open`.
- `device` names whether the counting device raises a `validation` error at the event's next `queue.submit`.
- `lose` resolves the device's `lost` promise. It is the device's event, not a session call.
- `to` and `result` are read after every promise the event started has settled.
- `result` is `accepted` when the call returns or resolves, `failure` when it throws or rejects with the very failure the session recorded, and the error code otherwise.
- The fixture's batches fit the session's uniform slab, so `encode` never flushes; `WGSLBatch.test.ts` covers the flush.

## Axes

| column | part      | from                                                                                                                                                                                         |
| ------ | --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| from   | condition | `session.status` before the event, read as `batched` while `session.batch()` refuses with `VALIDATION`                                                                                       |
| event  | condition | the session call (`prepare`, `batch`, `destroy`), the statement call (`bind`), the batch call (`encode`, `read`, `write`, `copy`, `clear`, `flush`, `submit`, `execute`, `abort`), or `lose` |
| device | condition | `sound`, or `faulted` when `WGSLCounter.raise` puts a `validation` error into the next `queue.submit`                                                                                        |
| last   | condition | how the batch the session opened last stands: `open`, `settled`, `faulted`, or `aborted`                                                                                                     |
| to     | outcome   | `session.status` after the event settles, read as `batched` while `session.batch()` refuses with `VALIDATION`                                                                                |
| result | outcome   | `accepted`, `failure` for the session's recorded failure by identity, or the thrown `WGSLError` code                                                                                         |

## Rulings

| ruling                                                                                                            | from                                           |
| ----------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| The matrix covers `open`, `batched`, `failed`, and `destroyed` against every session, statement, and batch call.  | `.orkestrel/wgsl/plan.md` `0.0.6`              |
| A failed or destroyed session refuses before a statement reads its binding cache or a batch reads its own status. | `WGSLStatement` `#check`, `WGSLBatch` `#check` |

## Open

| id         | from | event   | device | last        | to        | result     | why                                                                          | state | today |
| ---------- | ---- | ------- | ------ | ----------- | --------- | ---------- | ---------------------------------------------------------------------------- | ----- | ----- |
| session-1  | open | prepare |        |             | open      | accepted   | An open session prepares a statement and holds no batch.                     | holds |       |
| session-60 | open | bind    |        |             | open      | accepted   | An open session binds a statement and holds no batch.                        | holds |       |
| session-2  | open | batch   |        |             | batched   | accepted   | An open session opens one batch.                                             | holds |       |
| session-3  | open | encode  |        |             | open      | VALIDATION | The last batch has ended, so it takes no more dispatches.                    | holds |       |
| session-4  | open | read    |        |             | open      | VALIDATION | The last batch has ended, so it takes no more reads.                         | holds |       |
| session-56 | open | write   |        |             | open      | VALIDATION | The last batch has ended, so it takes no more writes.                        | holds |       |
| session-44 | open | copy    |        |             | open      | VALIDATION | The last batch has ended, so it takes no more copies.                        | holds |       |
| session-45 | open | clear   |        |             | open      | VALIDATION | The last batch has ended, so it takes no more clears.                        | holds |       |
| session-52 | open | flush   |        |             | open      | VALIDATION | The last batch has ended, so it flushes nothing more.                        | holds |       |
| session-5  | open | submit  |        |             | open      | VALIDATION | The last batch has ended, so it submits nothing again.                       | holds |       |
| session-6  | open | execute |        | aborted     | open      | ABORT      | Executing an aborted handle replays its abort.                               | holds |       |
| session-7  | open | execute |        | not aborted | open      | accepted   | Executing a settled handle replays its clean settlement.                     | holds |       |
| session-8  | open | abort   |        |             | open      | accepted   | Aborting an ended batch returns without throwing.                            | holds |       |
| session-9  | open | destroy |        |             | destroyed | accepted   | Destroying an open session resolves after its work and releases its buffers. | holds |       |
| session-10 | open | lose    |        |             | failed    | accepted   | A lost device fails the session with code HOST.                              | holds |       |

## Batched

| id         | from    | event   | device  | last | to        | result     | why                                                                               | state | today |
| ---------- | ------- | ------- | ------- | ---- | --------- | ---------- | --------------------------------------------------------------------------------- | ----- | ----- |
| session-11 | batched | prepare |         |      | batched   | accepted   | Preparing a statement leaves the open batch open.                                 | holds |       |
| session-61 | batched | bind    |         |      | batched   | accepted   | Binding a statement leaves the open batch open.                                   | holds |       |
| session-12 | batched | batch   |         |      | batched   | VALIDATION | A session holds one open batch at a time.                                         | holds |       |
| session-13 | batched | encode  |         |      | batched   | accepted   | The open batch records a dispatch.                                                | holds |       |
| session-14 | batched | read    |         |      | batched   | accepted   | The open batch records a read that resolves after its submission.                 | holds |       |
| session-57 | batched | write   |         |      | batched   | accepted   | The open batch records an ordered buffer write outside any compute pass.          | holds |       |
| session-46 | batched | copy    |         |      | batched   | accepted   | The open batch records a buffer-to-buffer copy outside any compute pass.          | holds |       |
| session-47 | batched | clear   |         |      | batched   | accepted   | The open batch records a zero fill outside any compute pass.                      | holds |       |
| session-53 | batched | flush   |         |      | batched   | accepted   | The open batch flushes its recorded commands and keeps its open handle.           | holds |       |
| session-15 | batched | submit  | sound   |      | open      | accepted   | A submission the sound device finishes frees the batch slot.                      | holds |       |
| session-16 | batched | submit  | faulted |      | failed    | accepted   | Submit returns at once, and the device fault it carried fails the session.        | holds |       |
| session-17 | batched | execute | sound   |      | open      | accepted   | Execute submits, waits for the sound device, and frees the batch slot.            | holds |       |
| session-18 | batched | execute | faulted |      | failed    | VALIDATION | Execute rejects with the device fault, and the session records it as its failure. | holds |       |
| session-19 | batched | abort   |         |      | open      | accepted   | Abort discards the commands and frees the batch slot.                             | holds |       |
| session-20 | batched | destroy |         |      | destroyed | accepted   | Destroy aborts the open batch before it releases the session's buffers.           | holds |       |
| session-21 | batched | lose    |         |      | failed    | accepted   | A lost device fails the session with the batch still open.                        | holds |       |

## Failed

| id         | from   | event   | device | last            | to        | result   | why                                                                       | state | today |
| ---------- | ------ | ------- | ------ | --------------- | --------- | -------- | ------------------------------------------------------------------------- | ----- | ----- |
| session-22 | failed | prepare |        |                 | failed    | failure  | A failed session rejects every prepare with its recorded failure.         | holds |       |
| session-62 | failed | bind    |        |                 | failed    | failure  | A failed session refuses every bind with its recorded failure.            | holds |       |
| session-23 | failed | batch   |        |                 | failed    | failure  | A failed session refuses to open a batch with its recorded failure.       | holds |       |
| session-24 | failed | encode  |        |                 | failed    | failure  | The session refuses the dispatch before the batch reads its own status.   | holds |       |
| session-25 | failed | read    |        |                 | failed    | failure  | The session refuses the read before the batch reads its own status.       | holds |       |
| session-58 | failed | write   |        |                 | failed    | failure  | The session refuses the write before the batch reads its own status.      | holds |       |
| session-48 | failed | copy    |        |                 | failed    | failure  | The session refuses the copy before the batch reads its own status.       | holds |       |
| session-49 | failed | clear   |        |                 | failed    | failure  | The session refuses the clear before the batch reads its own status.      | holds |       |
| session-54 | failed | flush   |        |                 | failed    | failure  | The session refuses the flush before the batch reads its own status.      | holds |       |
| session-26 | failed | submit  |        |                 | failed    | failure  | The session refuses the submission before the batch reads its own status. | holds |       |
| session-27 | failed | execute |        | settled         | failed    | accepted | Executing a settled handle replays its clean settlement.                  | holds |       |
| session-28 | failed | execute |        | aborted         | failed    | ABORT    | Executing an aborted handle replays its abort.                            | holds |       |
| session-29 | failed | execute |        | open \| faulted | failed    | failure  | Executing an open or faulted handle replays the recorded failure.         | holds |       |
| session-30 | failed | abort   |        |                 | failed    | accepted | Abort never throws, and the failure stays recorded.                       | holds |       |
| session-31 | failed | destroy |        |                 | destroyed | accepted | A failed session still destroys and releases its buffers.                 | holds |       |
| session-32 | failed | lose    |        |                 | failed    | accepted | A later loss keeps the first recorded failure.                            | holds |       |

## Destroyed

| id         | from      | event   | device | last            | to        | result    | why                                                                       | state | today |
| ---------- | --------- | ------- | ------ | --------------- | --------- | --------- | ------------------------------------------------------------------------- | ----- | ----- |
| session-33 | destroyed | prepare |        |                 | destroyed | DESTROYED | A destroyed session rejects every prepare.                                | holds |       |
| session-63 | destroyed | bind    |        |                 | destroyed | DESTROYED | A destroyed session refuses every bind.                                   | holds |       |
| session-34 | destroyed | batch   |        |                 | destroyed | DESTROYED | A destroyed session refuses to open a batch.                              | holds |       |
| session-35 | destroyed | encode  |        |                 | destroyed | DESTROYED | The session refuses the dispatch before the batch reads its own status.   | holds |       |
| session-36 | destroyed | read    |        |                 | destroyed | DESTROYED | The session refuses the read before the batch reads its own status.       | holds |       |
| session-59 | destroyed | write   |        |                 | destroyed | DESTROYED | The session refuses the write before the batch reads its own status.      | holds |       |
| session-50 | destroyed | copy    |        |                 | destroyed | DESTROYED | The session refuses the copy before the batch reads its own status.       | holds |       |
| session-51 | destroyed | clear   |        |                 | destroyed | DESTROYED | The session refuses the clear before the batch reads its own status.      | holds |       |
| session-55 | destroyed | flush   |        |                 | destroyed | DESTROYED | The session refuses the flush before the batch reads its own status.      | holds |       |
| session-37 | destroyed | submit  |        |                 | destroyed | DESTROYED | The session refuses the submission before the batch reads its own status. | holds |       |
| session-38 | destroyed | execute |        | settled         | destroyed | accepted  | Executing a settled handle replays its clean settlement.                  | holds |       |
| session-39 | destroyed | execute |        | aborted         | destroyed | ABORT     | Executing an aborted handle replays its abort.                            | holds |       |
| session-40 | destroyed | execute |        | open \| faulted | destroyed | failure   | Executing a faulted handle replays the failure the session recorded.      | holds |       |
| session-41 | destroyed | abort   |        |                 | destroyed | accepted  | Abort never throws.                                                       | holds |       |
| session-42 | destroyed | destroy |        |                 | destroyed | accepted  | A second destroy returns the first destroy's promise.                     | holds |       |
| session-43 | destroyed | lose    |        |                 | destroyed | accepted  | A loss after destroy leaves the session destroyed.                        | holds |       |
