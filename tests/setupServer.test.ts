import { existsSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { TLA_CASES, TLA_FIXTURES_DIRECTORY, WORKSPACE_ROOT } from './setupServer.js'

describe('setupServer', () => {
	it('points at existing workspace and TLA fixture directories with frozen cases', () => {
		expect(existsSync(WORKSPACE_ROOT)).toBe(true)
		expect(existsSync(TLA_FIXTURES_DIRECTORY)).toBe(true)
		expect(Object.isFrozen(TLA_CASES)).toBe(true)
		expect(TLA_CASES.length).toBeGreaterThan(0)
	})
})
