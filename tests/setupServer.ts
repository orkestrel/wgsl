import type { TLACase } from '@orkestrel/test'
import { resolveRoot } from '@orkestrel/test'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

/** Resolves the workspace root directory for citation checks in `tests/tree.test.ts`. */
export const WORKSPACE_ROOT: string = fileURLToPath(resolveRoot(import.meta))

/** Resolves the directory containing tracked TLA-ts specifications. */
export const TLA_FIXTURES_DIRECTORY: string = join(import.meta.dirname, 'fixtures', 'tla')

/** Lists the bounded TLA-ts specifications and their planted negative controls. */
export const TLA_CASES: readonly TLACase[] = Object.freeze([
	Object.freeze({
		name: 'sessionCompileDestroy',
		subjects: Object.freeze(['src/core/WGSLSession.ts']),
		deadlock: false,
		invariants: Object.freeze([
			'noLayoutOrPipelineAfterDestroy',
			'noReadyCacheLeakAfterDestroy',
			'noStatementAfterDestroy',
		]),
		states: 64,
		controls: Object.freeze([
			Object.freeze({
				target: 'noLayoutOrPipelineAfterDestroy',
				from: "if (state.lifecycle !== 'open') {\n\t\tstate.phase = 'rejected'\n\t\treturn\n\t}\n\tstate.layoutAt = state.lifecycle",
				to: 'state.layoutAt = state.lifecycle',
			}),
			Object.freeze({
				target: 'noReadyCacheLeakAfterDestroy',
				from: "if (state.lifecycle !== 'destroyed') {\n\t\tstate.readyCached = true\n\t}",
				to: 'state.readyCached = true',
			}),
			Object.freeze({
				target: 'noStatementAfterDestroy',
				from: "if (state.lifecycle !== 'open') {\n\t\tstate.phase = 'rejected'\n\t\treturn\n\t}\n\tstate.statementAt = state.lifecycle",
				to: 'state.statementAt = state.lifecycle',
			}),
		]),
	}),
	Object.freeze({
		name: 'stagingPoolLifecycle',
		subjects: Object.freeze(['src/core/WGSLSession.ts', 'src/core/WGSLBatch.ts']),
		deadlock: false,
		invariants: Object.freeze(['noDoubleLease', 'noDestroyWhileLeased', 'noDoubleDestroy']),
		states: 256,
		controls: Object.freeze([
			Object.freeze({
				target: 'noDoubleLease',
				from: "if (state.b1 === 'idle') {\n\t\tstate.b1 = 'leased'\n\t\tstate.b1Leases = 1\n\t}",
				to: "state.b1Leases = state.b1 === 'idle' ? 1 : 2\n\tstate.b1 = 'leased'",
			}),
			Object.freeze({
				target: 'noDestroyWhileLeased',
				from: "if (state.b1 === 'leased' || state.b1 === 'flushed') return\n\tstate.b1InPool = false",
				to: 'state.b1InPool = false',
			}),
			Object.freeze({
				target: 'noDoubleDestroy',
				from: 'if (!state.b1InPool) return',
				to: "if (state.b1 === 'leased' || state.b1 === 'flushed') return",
			}),
		]),
	}),
])
