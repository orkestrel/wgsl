# Guides

A dual-axis index into this repository's guides, by concept and by directory.

## By concept

| Concept | Spec                 | Source                    | Tests                                 |
| ------- | -------------------- | ------------------------- | ------------------------------------- |
| WGSL    | [`wgsl.md`](wgsl.md) | [`src/core`](../src/core) | [`tests/src/core`](../tests/src/core) |

## By directory

| Directory  | Guide                |
| ---------- | -------------------- |
| `src/core` | [`wgsl.md`](wgsl.md) |

## Mirrored dependency guides

[`wgsl.md`](wgsl.md) is the only guide sourced here. [`guide.md`](guide.md) and
[`scaffold.md`](scaffold.md) are byte-identical mirrors of the guides for `@orkestrel/guide`,
which powers the guides-parity suite in [`tests/guides.test.ts`](../tests/guides.test.ts), and
`@orkestrel/scaffold`, which supplies the shared file set and the audit verbs. Each documents its
own package's surface, so its relative links address the upstream tree. Refresh a mirror from its
own repository rather than editing it here.
