// Traces: src/core/WGSLSession.ts:1259-1331
// Traces: src/core/WGSLSession.ts:1354-1370
// Traces: src/core/WGSLBatch.ts:296-336
// Traces: src/core/WGSLBatch.ts:712-742
// Traces: src/core/WGSLBatch.ts:814-818

interface StagingPoolLifecycleState {
	b1: 'idle' | 'leased' | 'flushed' | 'destroyed'
	b2: 'idle' | 'leased' | 'flushed' | 'destroyed'
	b1InPool: boolean
	b1Leases: 0 | 1 | 2
	b1Destroys: 0 | 1 | 2
	batch: 'none' | 'open' | 'submitted' | 'aborted' | 'done'
	retireState: 'none' | 'idle' | 'leased' | 'flushed' | 'destroyed'
}

const state: StagingPoolLifecycleState = {
	b1: 'idle',
	b2: 'idle',
	b1InPool: true,
	b1Leases: 0,
	b1Destroys: 0,
	batch: 'none',
	retireState: 'none',
}

export function openBatch(): void {
	if (state.batch !== 'none' && state.batch !== 'done') return
	state.batch = 'open'
}

export function leaseB1(): void {
	if (state.batch !== 'open' || !state.b1InPool) return
	if (state.b1 === 'idle') {
		state.b1 = 'leased'
		state.b1Leases = 1
	}
}

export function leaseB2(): void {
	if (state.batch !== 'open' || state.b2 !== 'idle') return
	state.b2 = 'leased'
}

export function flushBatch(): void {
	if (state.batch !== 'open') return
	if (state.b1 === 'leased') state.b1 = 'flushed'
	if (state.b2 === 'leased') state.b2 = 'flushed'
}

export function abortBatch(): void {
	if (state.batch !== 'open') return
	state.batch = 'aborted'
	if (state.b1 === 'leased') {
		state.b1 = 'idle'
		state.b1Leases = 0
	}
	if (state.b2 === 'leased') state.b2 = 'idle'
}

export function submitBatch(): void {
	if (state.batch !== 'open') return
	state.batch = 'submitted'
	if (state.b1 === 'leased') state.b1 = 'flushed'
	if (state.b2 === 'leased') state.b2 = 'flushed'
}

export function drainBatch(): void {
	if (state.batch !== 'submitted' && state.batch !== 'aborted') return
	if (state.b1 === 'flushed') {
		state.b1 = 'idle'
		state.b1Leases = 0
	}
	if (state.b2 === 'flushed') state.b2 = 'idle'
	state.batch = 'done'
}

export function retireB1(): void {
	if (!state.b1InPool) return
	if (state.b1 === 'leased' || state.b1 === 'flushed') return
	state.b1InPool = false
	state.retireState = state.b1
	state.b1 = 'destroyed'
	state.b1Destroys = state.b1Destroys === 0 ? 1 : 2
}

export function noDoubleLease(): boolean {
	return state.b1Leases < 2
}

export function noDestroyWhileLeased(): boolean {
	return state.retireState !== 'leased' && state.retireState !== 'flushed'
}

export function noDoubleDestroy(): boolean {
	return state.b1Destroys < 2
}
