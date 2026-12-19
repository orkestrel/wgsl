// Traces: src/core/WGSLSession.ts:368-379
// Traces: src/core/WGSLSession.ts:1187-1258
// Traces: src/core/WGSLSession.ts:1332-1370

interface SessionCompileDestroyState {
	lifecycle: 'open' | 'failed' | 'destroyed'
	phase: 'idle' | 'module' | 'layout' | 'pipeline' | 'returned' | 'rejected'
	layoutAt: 'none' | 'open' | 'failed' | 'destroyed'
	readyCached: boolean
	statementAt: 'none' | 'open' | 'failed' | 'destroyed'
}

const state: SessionCompileDestroyState = {
	lifecycle: 'open',
	phase: 'idle',
	layoutAt: 'none',
	readyCached: false,
	statementAt: 'none',
}

export function startPrepare(): void {
	if (state.lifecycle !== 'open' || state.phase !== 'idle') return
	state.phase = 'module'
}

export function finishModule(): void {
	if (state.phase !== 'module') return
	if (state.lifecycle !== 'open') {
		state.phase = 'rejected'
		return
	}
	state.layoutAt = state.lifecycle
	state.phase = 'layout'
}

export function finishLayout(): void {
	if (state.phase !== 'layout') return
	if (state.lifecycle !== 'open') {
		state.phase = 'rejected'
		return
	}
	state.phase = 'pipeline'
}

export function finishPipeline(): void {
	if (state.phase !== 'pipeline') return
	if (state.lifecycle !== 'destroyed') {
		state.readyCached = true
	}
	if (state.lifecycle !== 'open') {
		state.phase = 'rejected'
		return
	}
	state.statementAt = state.lifecycle
	state.phase = 'returned'
}

export function failDevice(): void {
	if (state.lifecycle !== 'open') return
	state.lifecycle = 'failed'
}

export function destroySession(): void {
	if (state.lifecycle === 'destroyed') return
	state.lifecycle = 'destroyed'
	state.readyCached = false
}

export function noLayoutOrPipelineAfterDestroy(): boolean {
	return state.layoutAt !== 'destroyed'
}

export function noReadyCacheLeakAfterDestroy(): boolean {
	return state.lifecycle !== 'destroyed' || !state.readyCached
}

export function noStatementAfterDestroy(): boolean {
	return state.statementAt !== 'destroyed'
}
