import type { MatrixCase, MatrixTransitionOptions } from '@orkestrel/test'
import {
	appendMatrixConflict,
	dropMatrixRow,
	filterMatrixDistinct,
	filterMatrixRows,
	replaceMatrixOutcome,
	replaceMatrixWhy,
	scanMatrix,
	scanMatrixCases,
	scanMatrixIdle,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixTransitions,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { readMatrix } from '@orkestrel/test/server'
import { WGSL_TRACE_MODES } from '@src/core'
import { beforeAll, describe, expect, it } from 'vitest'
import {
	collectWGSLSessionCases,
	collectWGSLTraceCases,
	createWGSLSessionFixture,
	WGSL_SESSION_ARRANGEMENTS,
	WGSL_SESSION_DEVICES,
	WGSL_SESSION_EVENTS,
	WGSL_SESSION_GUARDS,
	WGSL_SESSION_HANDLES,
	WGSL_SESSION_STATES,
	WGSL_SESSION_STATUSES,
	WGSL_TRACE_BATCHES,
	WGSL_TRACE_FEATURES,
	WGSL_TRACE_OUTCOMES,
	WGSL_TRACE_PRIORS,
	WGSL_TRACE_SESSIONS,
} from '../../setup.js'

const MATRIX = readMatrix(new URL('../../fixtures/matrices/', import.meta.url), 'session')
const TRACE_MATRIX = readMatrix(new URL('../../fixtures/matrices/', import.meta.url), 'trace')
const TRACE_OBSERVED = Promise.withResolvers<readonly MatrixCase[]>()
const TRANSITIONS: MatrixTransitionOptions = Object.freeze({
	states: WGSL_SESSION_STATES,
	events: WGSL_SESSION_EVENTS,
	initial: ['open'],
	terminal: ['destroyed'],
	guards: WGSL_SESSION_GUARDS,
})
// Grounds each rationale that names a device fault in the device column, and each replay in the handle column.
const SPOKEN: ReadonlyArray<readonly [pattern: RegExp, fields: readonly string[]]> = Object.freeze([
	[/\bdevice fault/iu, ['device']],
	[/\breplays\b/iu, ['last']],
])
const OBSERVED = Promise.withResolvers<readonly MatrixCase[]>()

describe('session matrix', () => {
	beforeAll(async () => {
		OBSERVED.resolve(filterMatrixDistinct(await collectWGSLSessionCases()))
	})

	describe('structure', () => {
		it('carries no structural finding or witnessed conflict', () => {
			const findings = scanMatrix(MATRIX)
			expect(findings).toStrictEqual([])
			expect(MATRIX.rows).toHaveLength(55)
		})

		it('rules every state, event, device, and handle cell once, reachable from open, with destroyed terminal', () => {
			const ruled = scanMatrixTransitions(MATRIX, { ...TRANSITIONS, time: 'ruled' })
			const today = scanMatrixTransitions(MATRIX, { ...TRANSITIONS, time: 'today' })
			expect(ruled).toStrictEqual([])
			expect(today).toStrictEqual([])
		})

		it('lists every state, event, device guard, and handle guard the catalogs declare', () => {
			const findings = [
				...scanMatrixUnlisted(MATRIX, 'from', WGSL_SESSION_STATUSES),
				...scanMatrixUnlisted(MATRIX, 'from', WGSL_SESSION_STATES),
				...scanMatrixUnlisted(MATRIX, 'event', WGSL_SESSION_EVENTS),
				...scanMatrixUnlisted(MATRIX, 'device', WGSL_SESSION_DEVICES),
				...scanMatrixUnlisted(MATRIX, 'last', WGSL_SESSION_HANDLES),
			]
			expect(findings).toStrictEqual([])
		})

		it('grounds each device fault and each replay rationale in the column it names', () => {
			const findings = scanMatrixSpoken(MATRIX, SPOKEN)
			expect(findings).toStrictEqual([])
		})
	})

	describe('real sessions on a counting device', () => {
		it.for(WGSL_SESSION_ARRANGEMENTS)(
			'reaches $from with a $last last batch through its steps',
			async ({ from, steps }) => {
				const fixture = await createWGSLSessionFixture()
				for (const [event, device] of steps) await fixture.perform(event, device)
				expect(fixture.read()).toBe(from)
			},
		)

		it('reaches every matrix state and no other across the observed cases', async () => {
			const cases = await OBSERVED.promise
			const states = new Set(cases.map(({ observed }) => observed['to']))
			expect([...states].toSorted()).toStrictEqual([...WGSL_SESSION_STATES].toSorted())
		})

		it('matches every observed state and result to the matrix, ruled and today', async () => {
			const cases = await OBSERVED.promise
			const ruled = scanMatrixCases(MATRIX, cases, 'ruled')
			const today = scanMatrixCases(MATRIX, cases, 'today')
			expect(cases).toHaveLength(
				WGSL_SESSION_ARRANGEMENTS.length * WGSL_SESSION_EVENTS.length * WGSL_SESSION_DEVICES.length,
			)
			expect(ruled).toStrictEqual([])
			expect(today).toStrictEqual([])
		})

		it('answers every observed subject with a state and a result', async () => {
			const subjects = (await OBSERVED.promise).map(({ subject }) => subject)
			const findings = [
				...scanMatrixSilent(MATRIX, subjects, 'to'),
				...scanMatrixSilent(MATRIX, subjects, 'result'),
			]
			expect(findings).toStrictEqual([])
		})

		it('reaches every row from at least one observed subject', async () => {
			const subjects = (await OBSERVED.promise).map(({ subject }) => subject)
			const findings = scanMatrixIdle(MATRIX, subjects)
			expect(findings).toStrictEqual([])
		})
	})

	describe('planted faults', () => {
		it('catches a conflicting duplicate row', () => {
			const conflicted = appendMatrixConflict(MATRIX, 'session-12', 'result', 'accepted')
			expect(scanMatrix(conflicted).map(({ rule }) => rule)).toContain('conflict')
		})

		it('catches a dropped cell, an unreachable state, a deadlock, and a terminal exit', () => {
			const dropped = dropMatrixRow(MATRIX, 'session-26')
			const unreachable = replaceMatrixOutcome(MATRIX, 'session-2', 'to', 'open')
			const deadlocked = replaceMatrixOutcome(MATRIX, 'session-31', 'to', 'failed')
			const escaped = replaceMatrixOutcome(MATRIX, 'session-42', 'to', 'open')
			for (const matrix of [dropped, unreachable, deadlocked, escaped]) {
				expect(scanMatrixTransitions(matrix, TRANSITIONS).map(({ rule }) => rule)).toContain(
					'transition',
				)
			}
		})

		it.for(['lose', 'copy', 'clear'])('catches the matrix omitting the %s event', (event) => {
			const silent = filterMatrixRows(MATRIX, (row) =>
				row.checks.every((check) => check.value !== event),
			)
			expect(scanMatrixUnlisted(silent, 'event', WGSL_SESSION_EVENTS)).toHaveLength(1)
		})

		it('catches a corrupted outcome, an uncovered subject, and a dead row', async () => {
			const cases = await OBSERVED.promise
			const subjects = cases.map(({ subject }) => subject)
			const corrupted = replaceMatrixOutcome(MATRIX, 'session-12', 'result', 'accepted')
			const uncovered = dropMatrixRow(MATRIX, 'session-40')
			const settled = subjects.filter((subject) => subject['last'] !== 'aborted')
			expect(scanMatrixCases(corrupted, cases).length).toBeGreaterThan(0)
			expect(scanMatrixCases(uncovered, cases).length).toBeGreaterThan(0)
			expect(scanMatrixSilent(uncovered, subjects, 'result').length).toBeGreaterThan(0)
			expect(
				scanMatrixIdle(MATRIX, settled)
					.map(({ id }) => id)
					.toSorted(),
			).toStrictEqual(['session-28', 'session-39', 'session-6'])
		})

		it('catches a rationale that names a device fault without reading the device', () => {
			const ungrounded = replaceMatrixWhy(
				MATRIX,
				'session-3',
				'The device fault ended the last batch, so it takes no more dispatches.',
			)
			expect(scanMatrixSpoken(ungrounded, SPOKEN).map(({ id }) => id)).toStrictEqual(['session-3'])
		})
	})
})

describe('trace matrix', () => {
	beforeAll(async () => {
		TRACE_OBSERVED.resolve(filterMatrixDistinct(await collectWGSLTraceCases()))
	})

	it('carries no structural finding or witnessed conflict', () => {
		expect(scanMatrix(TRACE_MATRIX)).toStrictEqual([])
		expect(TRACE_MATRIX.rows).toHaveLength(27)
	})

	it('lists every mode, feature, session state, batch state, and prior cell the condition axes declare', () => {
		const findings = [
			...scanMatrixUnlisted(TRACE_MATRIX, 'mode', WGSL_TRACE_MODES),
			...scanMatrixUnlisted(TRACE_MATRIX, 'features', WGSL_TRACE_FEATURES),
			...scanMatrixUnlisted(TRACE_MATRIX, 'session', WGSL_TRACE_SESSIONS),
			...scanMatrixUnlisted(TRACE_MATRIX, 'batch', WGSL_TRACE_BATCHES),
			...scanMatrixUnlisted(TRACE_MATRIX, 'prior', WGSL_TRACE_PRIORS),
		]
		expect(findings).toStrictEqual([])
	})

	it('matches every observed trace cell and leaves no silent subject or dead row', async () => {
		const cases = await TRACE_OBSERVED.promise
		const subjects = cases.map(({ subject }) => subject)
		expect(scanMatrixCases(TRACE_MATRIX, cases, 'ruled')).toStrictEqual([])
		expect(scanMatrixCases(TRACE_MATRIX, cases, 'today')).toStrictEqual([])
		expect(scanMatrixSilent(TRACE_MATRIX, subjects, 'batchTrace')).toStrictEqual([])
		expect(scanMatrixSilent(TRACE_MATRIX, subjects, 'sessionTrace')).toStrictEqual([])
		expect(scanMatrixIdle(TRACE_MATRIX, subjects)).toStrictEqual([])
		expect(
			[...new Set(cases.map(({ observed }) => observed['batchTrace']))].toSorted(),
		).toStrictEqual([...WGSL_TRACE_OUTCOMES].toSorted())
		expect(
			[...new Set(cases.map(({ observed }) => observed['sessionTrace']))].toSorted(),
		).toStrictEqual([...WGSL_TRACE_OUTCOMES].toSorted())
	})
})
